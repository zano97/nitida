"""
Visualization API routes: Plotly JSON plots + figure/data export.

Every plot endpoint builds a plotly.graph_objects.Figure on the server and
returns the result of ``fig.to_dict()`` as JSON. The frontend feeds that JSON
directly into ``<Plot data={...} layout={...} config={...}>`` so 100% of the
legacy visual fidelity is preserved without reimplementing any Plotly logic
in TypeScript.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import math
import re
from typing import Any, Dict, List, Literal, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from pydantic import model_validator

from api.routes_map import map_table
from core.fitting import compute_fwhm
from core.preprocess import Preprocessing, Processed
from models.schemas import (
    SpectrumPlotRequest,
    FitPlotRequest,
    HeatmapPlotRequest,
    Surface3DPlotRequest,
    ProfileCutPlotRequest,
    FittedSpectrumRequest,
    ExportFigureRequest,
    ExportDataRequest,
    FontSizes,
)
from services.fit_report import CONDITIONS_SHEET, fit_columns, map_conditions, plain_text, write_conditions
from services.fitting_service import curves, pixel_at, processed_spectrum
from services.map_service import map_preprocessing, pixel_popt
from utils.latex import format_latex_for_plotly

router = APIRouter()
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants & helpers
# ---------------------------------------------------------------------------

HEATMAP_COLORSCALES: Dict[str, str] = {
    "Viridis": "Viridis",
    "Plasma": "Plasma",
    "Inferno": "Inferno",
    "Turbo": "Turbo",
    "RdYlGn": "RdYlGn",
    "Spectral": "Spectral",
    "Blues": "Blues",
    "Reds": "Reds",
    "Jet": "Jet",
}

SURFACE_COLORSCALES: Dict[str, str] = {
    "Viridis": "Viridis",
    "Plasma": "Plasma",
    "Inferno": "Inferno",
    "Turbo": "Turbo",
    "Blues": "Blues",
    "Greys": "Greys",
}

CAMERA_PRESETS: Dict[str, Dict[str, float]] = {
    "Publication (45°)": {"x": 1.5, "y": 1.5, "z": 1.2},
    "Top": {"x": 0.0, "y": -0.01, "z": 2.5},        # x to the right, y up, like the 2D map: from exactly above any side is up
    "Side": {"x": 2.5, "y": 0.0, "z": 0.5},
    "Front": {"x": 0.0, "y": 2.5, "z": 0.5},
    "Isometric": {"x": 1.8, "y": 1.8, "z": 1.8},
}

PLOTLY_CONFIG: Dict[str, Any] = {
    "displaylogo": False,
    "responsive": True,
    # Box / lasso selection does nothing on these plots and leaves marks behind.
    "modeBarButtonsToRemove": ["sendDataToCloud", "select2d", "lasso2d"],
    "toImageButtonOptions": {"format": "png", "scale": 2},
    "edits": {"annotationPosition": True, "annotationTail": True},
}


def _smart_default_colorscale(parameter: str) -> str:
    p = parameter.lower()
    if "width" in p or "fwhm" in p:
        return "Blues"
    if "intensity" in p or "amplitude" in p or "amp" in p:
        return "Reds"
    if "position" in p or "pos" in p or "shift" in p:
        return "RdYlGn"
    return "Viridis"


def _resolve_fonts(fonts: Optional[FontSizes]) -> FontSizes:
    return fonts or FontSizes()


def _fmt(text: Optional[str]) -> str:
    return format_latex_for_plotly(text or "")


def _title(user_text: Optional[str], fonts: FontSizes) -> Optional[Dict[str, Any]]:
    """Only what the user typed: the axes and the colour bar say what is shown."""
    return dict(text=_fmt(user_text), font_size=fonts.title, x=0.5) if user_text else None


def _label(user_text: Optional[str], default: str) -> str:
    """A label the user typed is LaTeX-like ("I_D/I_G" -> subscripts). A default built from a
    parameter name is an identifier and must stay literal: "peak1_pos" rendered as "peak1ₚos"."""
    if user_text:
        return _fmt(user_text)
    return default.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _spectrum_at(session, x: Optional[float], y: Optional[float], processed: bool,
                 whole_range: bool = False) -> Processed:
    """The spectrum of a pixel (the working one by default), raw or as it gets fitted."""
    pixel = pixel_at(session, x, y)
    if not processed:
        return Processed(*session.spectra.spectrum(pixel), None)
    prep = Preprocessing.from_session(session)
    return processed_spectrum(session, pixel, prep._replace(crop=None) if whole_range else prep)


# ---------------------------------------------------------------------------
# Colorscales + camera presets (metadata)
# ---------------------------------------------------------------------------

@router.get("/colorscales")
async def get_colorscales():
    return {
        "heatmap": list(HEATMAP_COLORSCALES.keys()),
        "surface": list(SURFACE_COLORSCALES.keys()),
        "smart_defaults": {
            "position": "RdYlGn",
            "width": "Blues",
            "intensity": "Reds",
            "default": "Viridis",
        },
    }


@router.get("/camera-presets")
async def get_camera_presets():
    return {"presets": CAMERA_PRESETS}


# ---------------------------------------------------------------------------
# Spectrum plot
# ---------------------------------------------------------------------------

def _spectrum_figure(session, body: SpectrumPlotRequest) -> go.Figure:
    """To look at, not to publish: the page names it and gives it its own fonts."""
    spectrum = _spectrum_at(session, body.x, body.y, body.show_processed, body.whole_range)
    fig = go.Figure(go.Scatter(
        x=spectrum.shift, y=spectrum.intensity, mode="lines",
        name="Spectrum", meta={"role": "data"},
        line=dict(color="#1f77b4", width=2),
    ))
    fig.update_layout(
        xaxis_title=_fmt("Raman shift (cm^-1)"), yaxis_title="Intensity (a.u.)", hovermode="x unified",
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=70, r=30, t=40, b=60),
    )
    return fig


@router.post("/spectrum-plot")
async def spectrum_plot(request: Request, body: SpectrumPlotRequest):
    return _figure_response(_spectrum_figure(request.state.session, body))


# ---------------------------------------------------------------------------
# Fit plot (single spectrum with components + residuals)
# ---------------------------------------------------------------------------

_BACKGROUND_NAMES = {
    "polynomial": "Polynomial Background",
    "arPLS": "arPLS Background",
    "rolling_ball": "Rolling-ball Background",
    "rubberband": "Rubberband Background",
    "SNIP": "SNIP Background",
}


def _build_fit_figure(spectrum: Processed, popt: np.ndarray, peak_shape: str,
                      body: FitPlotRequest, background_method: Optional[str] = None) -> go.Figure:
    """The fit over the spectrum it was run on, with its peaks and residuals.

    With a background everything is drawn on the ORIGINAL scale: the data are the
    corrected spectrum plus the background, the total is background + fit, and the
    peaks rise from the background. So dots - Total Fit is always the residual the
    fit minimised.

    Every trace says what it is in ``meta.role`` (data, fit, background, peak, floor,
    residual), and a peak which one in ``meta.peak`` and where the total is above its
    centre in ``meta.top``: the interface restyles, renames and numbers them, and must
    not depend on their display names.
    """
    fonts = _resolve_fonts(body.fonts)
    raman_shift, intensity = spectrum.shift, spectrum.intensity
    fitted, components = curves(raman_shift, peak_shape, popt)
    has_bg = spectrum.background is not None
    background_curve = spectrum.background if has_bg else np.zeros_like(intensity)
    y_data = background_curve + intensity
    y_fit_total = background_curve + fitted
    # The peaks rise from the floor the total sits on: background plus the fitted
    # baseline. Without the latter a peak could stick out above the total.
    base_level = background_curve + float(popt[-1])

    # Colorblind-safe palette (Okabe-Ito) for peak fills
    PEAK_FILLS = [
        "rgba(0,114,178,0.35)",    # Blue
        "rgba(230,159,0,0.35)",    # Orange
        "rgba(86,180,233,0.35)",   # Sky Blue
        "rgba(204,121,167,0.35)",  # Reddish Purple
        "rgba(213,94,0,0.35)",     # Vermillion
        "rgba(0,158,115,0.35)",    # Bluish Green
        "rgba(240,228,66,0.35)",   # Yellow
        "rgba(100,100,100,0.35)",  # Gray
        "rgba(180,120,200,0.35)",  # Purple
        "rgba(0,180,180,0.35)",    # Cyan
    ]

    # With residuals the figure is a 2-row shared-x subplot (fit on top, residual
    # strip below). Without them it stays the plain single-row figure: go.Figure
    # rejects row=/col= on a non-subplot figure, hence the empty kwargs.
    if body.show_residuals:
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                            row_heights=[0.75, 0.25], vertical_spacing=0.03)
        main: Dict[str, Any] = dict(row=1, col=1)
    else:
        fig = go.Figure()
        main = {}

    # ── 1. Background (gray filled area) ─────────────────────────────────
    if has_bg:
        fig.add_trace(go.Scatter(
            x=raman_shift.tolist(), y=background_curve.tolist(),
            fill="tozeroy",
            fillcolor="rgba(220,220,220,0.5)",
            line=dict(color="rgba(100,100,100,1.0)", width=2.5, dash="dot"),
            name=_BACKGROUND_NAMES.get(background_method, "Background"), legendrank=900,
            meta={"role": "background"},
            hovertemplate="<b>Background:</b> %{y:.1f}<extra></extra>",
        ), **main)

    # ── 2. Individual peaks (filled from background level, NOT stacked) ──
    if body.show_components:
        for i, component in enumerate(components):
            y_peak = base_level + component
            color_idx = i % len(PEAK_FILLS)
            edge_color = PEAK_FILLS[color_idx].replace("0.35", "0.9")
            position = float(popt[4 * i + 1])
            fwhm = compute_fwhm(peak_shape, float(popt[4 * i + 2]))

            # Invisible baseline trace (for fill='tonexty')
            fig.add_trace(go.Scatter(
                x=raman_shift.tolist(), y=base_level.tolist(),
                mode="lines", line=dict(width=0),
                showlegend=False, hoverinfo="skip",
                meta={"role": "floor", "peak": i + 1},
            ), **main)
            # Peak with fill from baseline
            fig.add_trace(go.Scatter(
                x=raman_shift.tolist(), y=y_peak.tolist(),
                fill="tonexty",
                fillcolor=PEAK_FILLS[color_idx],
                mode="lines",
                line=dict(color=edge_color, width=2.5, dash="dash"),
                name=f"Peak {i + 1}", legendrank=10 + i,
                meta={"role": "peak", "peak": i + 1,
                      "top": [position, float(np.interp(position, raman_shift, y_fit_total))]},
                hovertemplate=(
                    f"<b>Peak {i + 1}:</b> %{{y:.1f}}<br>"
                    f"<b>Pos:</b> {position:z.1f} cm⁻¹, <b>FWHM:</b> {fwhm:.1f} cm⁻¹<extra></extra>"
                ),
            ), **main)

    # ── 3. Experimental data (black dots, on ORIGINAL scale) ─────────────
    fig.add_trace(go.Scatter(
        x=raman_shift.tolist(), y=y_data.tolist(),
        mode="markers",
        name="Experimental Data", legendrank=1, meta={"role": "data"},
        marker=dict(size=4, color="black", opacity=0.6, symbol="circle"),
        hovertemplate="<b>Data:</b> %{y:.1f}<extra></extra>",
    ), **main)

    # ── 4. Total Fit (thick vermillion line, on top) ─────────────────────
    fig.add_trace(go.Scatter(
        x=raman_shift.tolist(), y=y_fit_total.tolist(),
        mode="lines",
        name="Total Fit", legendrank=2, meta={"role": "fit"},
        line=dict(color="rgb(213,94,0)", width=3.5),
        hovertemplate="<b>Fit:</b> %{y:.1f}<extra></extra>",
    ), **main)

    # ── 5. Residuals (data − fit) in the bottom strip ────────────────────
    residual_lim = 1.0
    if body.show_residuals:
        residuals = intensity - fitted
        finite = residuals[np.isfinite(residuals)]
        peak_abs = float(np.max(np.abs(finite))) if finite.size else 0.0
        residual_lim = peak_abs * 1.15 if peak_abs > 0 else 1.0
        fig.add_trace(go.Scatter(
            x=raman_shift.tolist(),
            y=[float(v) if np.isfinite(v) else None for v in residuals],
            mode="lines",
            name="Residuals", meta={"role": "residual"},
            showlegend=False,
            line=dict(color="rgb(0,114,178)", width=1.5),   # Okabe-Ito blue
            fill="tozeroy",
            fillcolor="rgba(0,114,178,0.15)",
            hovertemplate="<b>Residual:</b> %{y:.1f}<extra></extra>",
        ), row=2, col=1)
        fig.add_hline(y=0, line=dict(color="#000000", width=1, dash="dash"), row=2, col=1)

    # ── Layout (publication quality) ─────────────────────────────────────
    title = body.title or "Raman Spectrum Deconvolution"
    x_label = body.x_label or "Raman Shift (cm⁻¹)"
    y_label = body.y_label or "Intensity (a.u.)"

    axis_font = dict(size=fonts.axes, family="Arial, sans-serif", color="#000000")
    tick_font = dict(size=fonts.ticks, family="Arial, sans-serif", color="#000000")
    grid = dict(gridcolor="#E0E0E0", showgrid=True)

    # In the 2-row layout `xaxis` is the (tick-less) top axis shared with row 2,
    # so the x title lives on `xaxis2` — the bottom one — instead.
    top_xaxis: Dict[str, Any] = dict(tickfont=tick_font, **grid)
    if not body.show_residuals:
        top_xaxis["title"] = dict(text=_fmt(x_label), font=axis_font)

    fig.update_layout(
        title=dict(
            text=_fmt(title), x=0.5, xanchor="center",
            font=dict(size=fonts.title, family="Arial, sans-serif", color="#000000"),
        ),
        xaxis=top_xaxis,
        yaxis=dict(
            title=dict(text=_fmt(y_label), font=axis_font),
            tickfont=tick_font,
            # The data fill the plot: the gray area under the background would
            # otherwise pull the axis down to zero and flatten the peaks.
            range=_padded_range(y_data, y_fit_total, *([background_curve] if has_bg else []),
                                *([base_level] if body.show_components else [])),
            **grid,
        ),
        legend=dict(
            x=1.02, y=1, xanchor="left", yanchor="top",
            traceorder="normal",     # with fills between curves Plotly would reverse it
            bgcolor="rgba(255,255,255,0.95)",
            bordercolor="#000000", borderwidth=1.5,
            font=dict(size=fonts.legend, family="Arial, sans-serif", color="#000000"),
        ),
        plot_bgcolor="rgba(255,255,255,1)",
        paper_bgcolor="rgba(255,255,255,1)",
        hovermode="x unified",
        height=720 if body.show_residuals else 600,
        margin=dict(l=70, r=180, t=80, b=60),
    )

    if body.show_residuals:
        # The frontend theme only restyles xaxis/yaxis, so row 2 must carry its
        # own fonts/grid explicitly. Symmetric range keeps the zero line centred.
        fig.update_layout(
            xaxis2=dict(
                title=dict(text=_fmt(x_label), font=axis_font),
                tickfont=tick_font,
                zeroline=False,
                **grid,
            ),
            yaxis2=dict(
                title=dict(text=_fmt("Residual"), font=axis_font),
                tickfont=tick_font,
                zeroline=True, zerolinecolor="#000000", zerolinewidth=1,
                range=[-residual_lim, residual_lim],
                **grid,
            ),
        )

    return fig


def _padded_range(*curves_shown: np.ndarray) -> List[float]:
    values = np.concatenate([np.asarray(c, dtype=float) for c in curves_shown])
    values = values[np.isfinite(values)]
    low, high = (float(values.min()), float(values.max())) if values.size else (0.0, 1.0)
    pad = 0.06 * (high - low) or 1.0
    return [low - pad, high + pad]


def _figure_response(fig: go.Figure) -> Dict[str, Any]:
    return {**fig.to_dict(), "config": PLOTLY_CONFIG}


@router.post("/fit-plot")
async def fit_plot(request: Request, body: FitPlotRequest):
    """The stored fit on the very spectrum it was run on, whatever changed since."""
    session = request.state.session
    if session.fit_params is None:
        raise HTTPException(status_code=400, detail="No fit results available")
    background = session.fit_info["conditions"]["preprocessing"]["background"]
    return _figure_response(_build_fit_figure(session.fit_spectrum, session.fit_params, session.fitted_shape, body,
                                              background and background["method"]))


# ---------------------------------------------------------------------------
# Fitted spectrum at a specific coordinate (for "View spectrum at point")
# ---------------------------------------------------------------------------

@router.post("/fitted-spectrum-plot")
async def fitted_spectrum_plot(request: Request, body: FittedSpectrumRequest):
    """A pixel of the map: raw, prepared as for the fit, or with its own fit."""
    session = request.state.session
    pixel = pixel_at(session, body.x, body.y)
    has_map = session.map_results is not None
    if body.mode == "original":
        spectrum = _spectrum_at(session, body.x, body.y, processed=False)
    else:
        spectrum = processed_spectrum(session, pixel, map_preprocessing(session))

    fig = go.Figure(go.Scatter(x=spectrum.shift, y=spectrum.intensity, mode="lines", name="Spectrum",
                               meta={"role": "data"}, line=dict(color="#1f77b4", width=2)))
    if body.mode == "fitted":
        # Values being edited in the interface, else the ones of this pixel.
        popt = body.popt_override if body.popt_override and None not in body.popt_override else None
        if popt is None:
            popt = pixel_popt(session, pixel) if has_map else session.fit_params
        if popt is not None:
            shape = session.map_shape if has_map else session.fitted_shape
            fitted, components = curves(spectrum.shift, shape, popt)
            fig.add_trace(go.Scatter(x=spectrum.shift, y=fitted, mode="lines", name="Fit",
                                     meta={"role": "fit"}, line=dict(color="#d62728", width=2.5)))
            for i, component in enumerate(components, 1):
                fig.add_trace(go.Scatter(x=spectrum.shift, y=component + float(popt[-1]), mode="lines",
                                         name=f"Peak {i}", meta={"role": "peak", "peak": i},
                                         line=dict(width=1.2, dash="dot"), opacity=0.8))
        elif has_map:
            fig.add_annotation(
                text=f"No fit for this pixel: {session.map_failed.get(pixel, 'it has no result')}",
                x=0.5, y=1.0, xref="paper", yref="paper", yanchor="bottom", showarrow=False)

    title_map = {"original": "Original Spectrum", "processed": "Processed Spectrum", "fitted": "Fitted Spectrum"}
    fig.update_layout(
        title=title_map.get(body.mode, "Spectrum"),
        xaxis_title=_fmt("Raman shift (cm^-1)"),
        yaxis_title=_fmt("Intensity (a.u.)"),
        height=500, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    return _figure_response(fig)


# ---------------------------------------------------------------------------
# Heatmap plot
# ---------------------------------------------------------------------------

def _smoothed(z: np.ndarray, zoom: int = 1) -> np.ndarray:
    """A smoother picture of a grid; pixels without a value stay empty."""
    from scipy import ndimage
    missing = ~np.isfinite(z)
    filled = np.where(missing, np.nanmean(z) if not missing.all() else 0.0, z)
    if zoom == 1:
        out = ndimage.gaussian_filter(filled, sigma=1.0)
    else:
        out = ndimage.zoom(filled, zoom, order=3)
        rows, columns = (np.rint(np.linspace(0, n - 1, m)).astype(int) for n, m in zip(z.shape, out.shape))
        missing = missing[np.ix_(rows, columns)]
    return np.where(missing, np.nan, out)


def _at_the_mouse(quantity: str) -> str:
    return "x %{x:.3~f}, y %{y:.3~f} μm<br>" + quantity + ": %{z:.5~g}<extra></extra>"


def _build_heatmap_figure(session, body: HeatmapPlotRequest) -> go.Figure:
    pivot = map_table(session, body.parameter, body.hide_noise)
    x_vals = np.asarray(pivot.columns, dtype=float)
    y_vals = np.asarray(pivot.index, dtype=float)
    z = pivot.to_numpy(dtype=float)
    if body.interpolation == "Smooth (Bicubic)":
        z = _smoothed(z, zoom=3)
        x_vals = np.linspace(x_vals.min(), x_vals.max(), z.shape[1])
        y_vals = np.linspace(y_vals.min(), y_vals.max(), z.shape[0])
    elif body.interpolation == "Smooth (Gaussian)":
        z = _smoothed(z)

    colorscale = HEATMAP_COLORSCALES.get(body.colorscale, _smart_default_colorscale(body.parameter))

    fonts = _resolve_fonts(body.fonts)
    colorbar_label = _label(body.colorbar_label, body.parameter)

    fig = go.Figure(data=go.Heatmap(
        x=x_vals, y=y_vals, z=z,
        colorscale=colorscale,
        zmin=body.min_val, zmax=body.max_val,
        hovertemplate=_at_the_mouse(colorbar_label) if body.show_values else None,
        colorbar=dict(title=dict(text=colorbar_label, side="right", font_size=fonts.colorbar), tickfont_size=fonts.ticks),
    ))

    axis = dict(tickfont_size=fonts.ticks, showgrid=False, zeroline=False,
                constrain="domain")     # equal scales make the axes shorter, not the map smaller than them
    fig.update_layout(
        font_family="Arial",
        title=_title(body.title, fonts),
        xaxis=dict(axis, title=dict(text=_fmt(body.x_label or "X Position (μm)"), font_size=fonts.axes),
                   scaleanchor=None if body.free_zoom else "y", scaleratio=1),
        yaxis=dict(axis, title=dict(text=_fmt(body.y_label or "Y Position (μm)"), font_size=fonts.axes)),
        height=800,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=80, r=80, t=70 if body.title else 40, b=60),
    )
    return fig


@router.post("/heatmap-plot")
async def heatmap_plot(request: Request, body: HeatmapPlotRequest):
    return _figure_response(_build_heatmap_figure(request.state.session, body))


# ---------------------------------------------------------------------------
# 3D surface plot
# ---------------------------------------------------------------------------

def _build_surface_figure(session, body: Surface3DPlotRequest) -> go.Figure:
    pivot = map_table(session, body.parameter, body.hide_noise)
    x_vals = np.asarray(pivot.columns, dtype=float)
    y_vals = np.asarray(pivot.index, dtype=float)
    z = pivot.values.astype(float)

    # Optional downsampling
    if body.downsample:
        total = z.size
        if total > body.max_points:
            factor = int(np.ceil(np.sqrt(total / body.max_points)))
            z = z[::factor, ::factor]
            x_vals = x_vals[::factor]
            y_vals = y_vals[::factor]

    # Pixels without a value stay NaN: plotly leaves a hole there.
    valid = z[np.isfinite(z)]
    auto_cmin = float(np.min(valid)) if len(valid) > 0 else 0.0
    auto_cmax = float(np.max(valid)) if len(valid) > 0 else 1.0

    colorscale = SURFACE_COLORSCALES.get(body.colorscale, "Viridis")
    contours = None
    if body.show_contours:
        contours = dict(
            z=dict(show=True, usecolormap=True, highlightcolor="rgba(50,50,50,0.6)",
                   project_z=True, width=1.5),
        )

    surface = go.Surface(
        x=x_vals, y=y_vals, z=z,
        colorscale=colorscale,
        cmin=body.cmin if body.cmin is not None else auto_cmin,
        cmax=body.cmax if body.cmax is not None else auto_cmax,
        opacity=body.opacity,
        contours=contours,
        hovertemplate=_at_the_mouse(_label(body.z_label, body.parameter)),
        lighting=dict(ambient=1.0, diffuse=0.0, specular=0.0, roughness=0.0, fresnel=0.0),
    )

    fig = go.Figure(data=[surface])

    fonts = _resolve_fonts(body.fonts)
    labels = {
        "x": (_fmt(body.x_label or "X Position (μm)"), body.x_range),
        "y": (_fmt(body.y_label or "Y Position (μm)"), body.y_range),
        "z": (_label(body.z_label, body.parameter), body.z_range),
    }
    camera_eye = body.camera_eye or CAMERA_PRESETS.get(body.camera_preset, CAMERA_PRESETS["Publication (45°)"])
    fig.update_layout(
        font_family="Arial",
        title=_title(body.title, fonts),
        scene=dict(
            {f"{axis}axis": dict(title=dict(text=text, font_size=fonts.axes), tickfont_size=fonts.ticks,
                                 backgroundcolor="rgb(250,250,250)", gridcolor="rgb(220,220,220)", range=limits)
             for axis, (text, limits) in labels.items()},
            camera=dict(eye=camera_eye), aspectmode="manual", aspectratio=dict(x=1, y=1, z=0.7),
        ),
        paper_bgcolor="white", height=720, margin=dict(l=10, r=10, t=80 if body.title else 40, b=10),
    )
    return fig


@router.post("/surface-plot")
async def surface_plot(request: Request, body: Surface3DPlotRequest):
    return _figure_response(_build_surface_figure(request.state.session, body))


# ---------------------------------------------------------------------------
# Profile cut plot
# ---------------------------------------------------------------------------

@router.post("/profile-cut-plot")
async def profile_cut_plot(request: Request, body: ProfileCutPlotRequest):
    """The values of one line of pixels, or the mean of each line of the map."""
    table = map_table(request.state.session, body.parameter, body.hide_noise).sort_index(axis=0).sort_index(axis=1)
    along_y = body.mode in ("vertical", "mean_x")
    if body.mode in ("vertical", "horizontal"):
        if body.coord is None:
            raise HTTPException(status_code=400, detail=f"coord required for {body.mode} cut")
        lines = table if along_y else table.T
        profile = lines.iloc[:, np.abs(np.asarray(lines.columns, dtype=float) - body.coord).argmin()]
    else:
        # Only the pixels in the area and between the values the user chose.
        def between(values, limits):
            low, high = sorted(limits) if limits else (-np.inf, np.inf)
            return (np.asarray(values, dtype=float) >= low) & (np.asarray(values, dtype=float) <= high)

        kept = (between(table.index, body.y_range)[:, None] & between(table.columns, body.x_range)
                & between(table, (-np.inf if body.value_min is None else body.value_min,
                                  np.inf if body.value_max is None else body.value_max)))
        profile = table.where(kept).mean(axis=1 if along_y else 0)

    fig = go.Figure(go.Scatter(
        x=np.asarray(profile.index, dtype=float), y=profile.to_numpy(dtype=float),
        mode="lines+markers", line=dict(color="#1f77b4", width=2), marker_size=5,
    ))
    fig.update_layout(
        xaxis_title="Y Position (μm)" if along_y else "X Position (μm)", yaxis_title=_label(body.y_label, body.parameter),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    return _figure_response(fig)


# ---------------------------------------------------------------------------
# Export figure (PNG / SVG / HTML)
# ---------------------------------------------------------------------------

@router.post("/export-figure")
async def export_figure(body: ExportFigureRequest):
    """The very figure on the screen, with the user's style and zoom, as a page that can be zoomed.
    Images are made by the interface (lib/plotlyExport.ts)."""
    try:
        figure = go.Figure({"data": body.data, "layout": body.layout})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"This is no figure: {exc}")
    # With everything inside: it opens without internet too.
    page = figure.to_html(include_plotlyjs=True, full_html=True, config=body.config)
    return Response(content=page, media_type="text/html",
                    headers={"Content-Disposition": 'attachment; filename="nitida_figure.html"'})


# ---------------------------------------------------------------------------
# Export data (CSV / XLSX / JSON)
# ---------------------------------------------------------------------------

# Map results that are not a number per pixel (popt_json = the comma-joined raw
# fit vector, kept only so a pixel can be re-fitted) — never exported as a column.
_NON_TABULAR_RESULTS = frozenset({"popt_json"})
_WIDE_SHEET_NAME = "All parameters"
_SHEET_ROWS, _SHEET_COLUMNS = 1_048_576, 16_384        # what a sheet of Excel holds, headings included
_XLSX_MEDIA_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def _numeric_map_pivots(map_results: Dict[str, pd.DataFrame],
                        parameters: Optional[List[str]] = None) -> Dict[str, pd.DataFrame]:
    """Exportable pivots (index = y, columns = x) as float frames, in the order the
    analysis produced them: peakN_pos/amp/fwhm[/eta] …, fit statistics, band ratios,
    then the user's custom parameters — the same order as the parameter dropdowns.

    `parameters` (optional) restricts the selection; an unknown name is a 404.
    Anything that is not numeric per pixel is skipped instead of failing the export.
    """
    if parameters:
        missing = [name for name in parameters if name not in map_results]
        if missing:
            raise HTTPException(status_code=404,
                                detail=f"Parameter '{missing[0]}' not found")
        wanted = set(parameters)
    else:
        wanted = None

    pivots: Dict[str, pd.DataFrame] = {}
    for name, pivot in map_results.items():
        if name in _NON_TABULAR_RESULTS or (wanted is not None and name not in wanted):
            continue
        try:
            pivots[str(name)] = pivot.astype(float)
        except (ValueError, TypeError):
            continue
    return pivots


# The first two columns of the wide table. They always mean "pixel position".
_COORDINATE_COLUMNS = ("x", "y")


def _wide_parameter_titles(names: List[str]) -> Dict[str, str]:
    """Column title of every parameter in the wide table (parameter name → title).

    Custom parameter names are user-typed, so one can be called "x" or "y" — it used
    to silently REPLACE the coordinate column of the same name. The coordinates win:
    a colliding parameter (compared case-insensitively, a table with both "x" and
    "X" is just as ambiguous) becomes "x (parameter)". Should that title be another
    parameter's name too, it becomes "x (parameter 2)", "x (parameter 3)", … —
    deterministic, and every other parameter keeps its exact name.
    """
    reserved = {c.lower() for c in _COORDINATE_COLUMNS}
    taken = {name for name in names if name.lower() not in reserved}
    titles: Dict[str, str] = {}
    for name in names:
        if name.lower() not in reserved:
            titles[name] = name
            continue
        candidate = f"{name} (parameter)"
        n = 2
        while candidate in taken:
            candidate = f"{name} (parameter {n})"
            n += 1
        taken.add(candidate)
        titles[name] = candidate
    return titles


def _map_results_wide_table(pivots: Dict[str, pd.DataFrame], spectra=None) -> pd.DataFrame:
    """One row per map pixel: x, y, then one column per parameter.

    Rows run y-major (every x of the first y, then the next y …), i.e. the reading
    order of the heatmap grid. A pixel without a value (failed fit, 0/0 ratio) keeps
    its row with an empty (NaN) cell. A place of the grid where nothing was measured
    (``spectra``, the ``SpectraIndex`` of the data, knows them) has no row: an area
    measured at an angle has almost as many columns and lines as pixels.

    "x" and "y" are always the coordinates; a parameter with one of those names is
    retitled by `_wide_parameter_titles` (CSV, XLSX "All parameters" sheet and JSON
    all come from this one frame).
    """
    x_col, y_col = _COORDINATE_COLUMNS
    if not pivots:
        return pd.DataFrame(columns=[x_col, y_col])
    template = next(iter(pivots.values()))
    ys = np.asarray(template.index, dtype=float)
    xs = np.asarray(template.columns, dtype=float)
    columns: Dict[str, np.ndarray] = {
        x_col: np.tile(xs, len(ys)),
        y_col: np.repeat(ys, len(xs)),
    }
    titles = _wide_parameter_titles(list(pivots))
    for name, pivot in pivots.items():
        # Every pivot shares the analysis grid; reindex is a no-op then, and keeps
        # the rows aligned (NaN-filled) should one ever differ.
        aligned = pivot.reindex(index=template.index, columns=template.columns)
        columns[titles[name]] = aligned.to_numpy(dtype=float).ravel()
    if spectra is not None and np.array_equal(spectra.xs, xs) and np.array_equal(spectra.ys, ys):
        measured = np.sort(spectra.iy * len(xs) + spectra.ix)
        columns = {name: column[measured] for name, column in columns.items()}
    return pd.DataFrame(columns)


def _safe_sheet_name(name: str, used: set) -> str:
    """A legal, unique Excel sheet title for a (user-typed) parameter name.

    Excel forbids [ ] : * ? / \\ in titles, caps them at 31 characters, rejects a
    leading/trailing apostrophe and the reserved name "History", and compares
    titles case-insensitively. A custom parameter called "I_D/I_G" used to crash
    the whole XLSX export. `used` holds the lower-cased titles taken so far.
    """
    cleaned = re.sub(r"[\[\]:*?/\\]", "_", str(name)).strip().strip("'").strip()
    if not cleaned:
        cleaned = "parameter"
    if cleaned.lower() == "history":
        cleaned = "History_"
    candidate = cleaned[:31]
    n = 2
    while candidate.lower() in used:
        suffix = f"_{n}"
        candidate = cleaned[:31 - len(suffix)] + suffix
        n += 1
    used.add(candidate.lower())
    return candidate


def _attachment(filename: str) -> Dict[str, str]:
    """Content-Disposition with a header-safe file name (HTTP headers are latin-1;
    a parameter named e.g. "Γ_G" or "I_D/I_G" must not break the response)."""
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", filename).strip("_") or "nitida_export"
    return {"Content-Disposition": f'attachment; filename="{safe}"'}


class ExportDataBody(ExportDataRequest):
    """ExportDataRequest plus the CSV dialect the caller asks for.

    Only this route reads these fields, so they live here rather than in
    models/schemas.py. The dialect defaults ARE today's file — comma delimiter, point
    decimal — so a script (or an older frontend) that omits them gets exactly the
    bytes it always got, down to the absent byte-order mark (see _csv_response);
    only a client that knows its user's Excel speaks decimal-comma opts in.
    Excel's list separator is ";" precisely when its decimal mark is ",", so the
    two always travel together: ";" with "1.5" would split into columns but land
    every number in the sheet as TEXT.
    """
    delimiter: Literal[",", ";", "\t"] = ","
    decimal: Literal[".", ","] = "."
    # The user's peak names, for the "Fit conditions" sheet of the workbook.
    labels: Optional[List[Optional[str]]] = None

    @model_validator(mode="after")
    def _dialect_is_unambiguous(self):
        if self.delimiter == self.decimal:
            raise ValueError(
                "delimiter and decimal must differ — a file that uses ',' for both "
                "cannot be read back."
            )
        return self

    @property
    def is_default_dialect(self) -> bool:
        return self.delimiter == "," and self.decimal == "."


def _csv_response(text: str, filename: str, body: "ExportDataBody") -> Response:
    """The CSV bytes, with a byte-order mark only when the dialect is not the default.

    Windows Excel assumes the local ANSI code page for a CSV that has none, so a
    parameter named "Γ_G" arrives as mojibake — but a BOM is not free either:
    stdlib `csv.DictReader` then reports the first column as "\ufeffx" and R's
    read.csv as "ï..x", and pandas only skips it because our own importer asks for
    utf-8-sig. The default comma file is what every existing script already reads,
    so it keeps arriving byte for byte as before; a caller that asks for ";" + ","
    is aiming at a spreadsheet and gets the mark it needs. utils/fitExport.ts
    applies the same rule to the client-side fit CSV.
    """
    encoding = "utf-8" if body.is_default_dialect else "utf-8-sig"
    return Response(
        content=text.encode(encoding),
        media_type="text/csv",
        headers=_attachment(filename),
    )


@router.post("/export-data")
async def export_data(request: Request, body: ExportDataBody):
    """Tabular export of the map results.

    * csv + scope "current": the y×x grid of ONE parameter (unchanged).
    * csv + scope "all": ONE wide table — x, y, then every parameter.
    * excel: first sheet "All parameters" (the same wide table), then "Fit conditions"
      (how the map was fitted), then one y×x grid sheet per parameter, when the pixels
      make a grid.
    * json: the wide table as {"columns": [...], "rows": [{...}, …]} (NaN → null).
    """
    session = request.state.session
    if session.map_results is None:
        raise HTTPException(status_code=400, detail="No map results available")
    return await asyncio.to_thread(_export_data, request, session, body)


def _export_data(request: Request, session, body: ExportDataBody) -> Response:
    fmt = body.format.value

    if fmt == "csv" and body.scope == "current":
        exportable = [k for k in session.map_results if k not in _NON_TABULAR_RESULTS]
        param = body.parameter or (exportable[0] if exportable else None)
        if param is None or param not in session.map_results:
            raise HTTPException(status_code=404, detail=f"Parameter '{param}' not found")
        buf = io.StringIO()
        session.map_results[param].to_csv(buf, sep=body.delimiter, decimal=body.decimal)
        return _csv_response(buf.getvalue(), f"nitida_map_{param}.csv", body)

    pivots = _numeric_map_pivots(session.map_results, body.parameters)
    if not pivots:
        raise HTTPException(status_code=400, detail="No numeric map parameters to export")
    wide = _map_results_wide_table(pivots, session.spectra)

    if fmt == "csv":
        buf = io.StringIO()
        wide.to_csv(buf, index=False, na_rep="", sep=body.delimiter, decimal=body.decimal)
        return _csv_response(buf.getvalue(), "nitida_map_all_parameters.csv", body)

    if fmt == "excel":
        if len(wide) >= _SHEET_ROWS:
            raise HTTPException(
                status_code=400,
                detail=f"The map has {len(wide):,} pixels, more than an Excel sheet can hold. Use the CSV export.")
        rows, columns = next(iter(pivots.values())).shape
        is_grid = 2 * len(wide) >= rows * columns and columns < _SHEET_COLUMNS
        buf = io.BytesIO()
        try:
            with pd.ExcelWriter(buf, engine="openpyxl") as writer:
                wide.to_excel(writer, sheet_name=_WIDE_SHEET_NAME, index=False)
                writer.sheets[_WIDE_SHEET_NAME].freeze_panes = "C2"
                plain_text(writer.sheets[_WIDE_SHEET_NAME][1])
                fit_columns(writer.sheets[_WIDE_SHEET_NAME], rows=1)
                used = {_WIDE_SHEET_NAME.lower()}
                if session.map_info is not None:
                    used.add(CONDITIONS_SHEET.lower())
                    write_conditions(writer.book.create_sheet(CONDITIONS_SHEET), *map_conditions(
                        session, body.labels or [], str(request.app.version)))
                for name, pivot in pivots.items() if is_grid else ():
                    pivot.to_excel(writer, sheet_name=_safe_sheet_name(name, used))
        except ImportError as exc:  # openpyxl missing from the bundle
            logger.exception("XLSX export unavailable")
            raise HTTPException(
                status_code=500,
                detail=f"Excel export is unavailable in this build ({exc}). "
                       "Use the CSV export instead.",
            )
        return Response(
            content=buf.getvalue(),
            media_type=_XLSX_MEDIA_TYPE,
            headers=_attachment("nitida_map_all_parameters.xlsx"),
        )

    if fmt == "json":
        names = list(wide.columns)
        # NaN/inf are not valid JSON → null (explicit loop: DataFrame.where(…, None)
        # behaves differently across pandas versions).
        rows = [
            {name: (value if math.isfinite(value) else None) for name, value in zip(names, row)}
            for row in wide.to_numpy(dtype=float).tolist()
        ]
        payload = {"columns": names, "rows": rows}
        return Response(
            content=json.dumps(payload, indent=2, allow_nan=False).encode("utf-8"),
            media_type="application/json",
            headers=_attachment("nitida_map_all_parameters.json"),
        )

    raise HTTPException(status_code=400, detail=f"Unsupported format '{body.format}'")
