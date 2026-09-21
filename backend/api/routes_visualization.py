"""
Visualization API routes: Plotly JSON plots + figure/data export.

Every plot endpoint builds a plotly.graph_objects.Figure on the server and
returns the result of ``fig.to_dict()`` as JSON. The frontend feeds that JSON
directly into ``<Plot data={...} layout={...} config={...}>`` so 100% of the
legacy visual fidelity is preserved without reimplementing any Plotly logic
in TypeScript.
"""

from __future__ import annotations

import io
import logging
import os
import re
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from pydantic import model_validator

from models.schemas import (
    SpectrumPlotRequest,
    BackgroundPlotRequest,
    FitPlotRequest,
    HeatmapPlotRequest,
    Surface3DPlotRequest,
    ProfileCutPlotRequest,
    FittedSpectrumRequest,
    ExportFigureRequest,
    ExportDataRequest,
    FontSizes,
)
from core.background import subtract_background
from core.peak_detection import remove_cosmic_rays
from core.fitting import (
    multi_lorentzian, lorentzian,
    multi_peak, _single_peak, compute_fwhm,
    LMFIT_AVAILABLE,
)
from api.routes_data import get_spectrum_from_point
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
    "Top": {"x": 0.0, "y": 0.0, "z": 2.5},
    "Side": {"x": 2.5, "y": 0.0, "z": 0.5},
    "Front": {"x": 0.0, "y": 2.5, "z": 0.5},
    "Isometric": {"x": 1.8, "y": 1.8, "z": 1.8},
}

PLOTLY_CONFIG: Dict[str, Any] = {
    "displaylogo": False,
    "responsive": True,
    "modeBarButtonsToRemove": ["sendDataToCloud"],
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


def _label(user_text: Optional[str], default: str) -> str:
    """A label the user typed is LaTeX-like ("I_D/I_G" -> subscripts). A default built from a
    parameter name is an identifier and must stay literal: "peak1_pos" rendered as "peak1ₚos"."""
    if user_text:
        return _fmt(user_text)
    return default.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _get_working_spectrum(session, x: Optional[float], y: Optional[float], apply_processing: bool) -> Tuple[np.ndarray, np.ndarray]:
    """Fetch the spectrum at (x, y) and optionally apply background + crop + cosmic removal."""
    if session.data is None:
        raise HTTPException(status_code=400, detail="No data loaded")

    if x is None or y is None:
        if session.custom_sample_coords:
            x, y = session.custom_sample_coords
        else:
            first = session.data.iloc[0]
            x, y = float(first["x"]), float(first["y"])

    point = get_spectrum_from_point(session.data, x, y)
    if point.empty:
        raise HTTPException(status_code=404, detail=f"No spectrum at ({x}, {y})")

    raman_shift = point["Raman_shift"].values.astype(float)
    intensity = point["Intensity"].values.astype(float)

    if not apply_processing:
        return raman_shift, intensity

    if getattr(session, 'cosmic_ray_removal', True):
        raman_shift, intensity = remove_cosmic_rays(raman_shift, intensity)

    if session.background_subtracted and session.background_params:
        bg = dict(session.background_params)
        method = bg.pop("method", "polynomial")
        if method not in (None, "None", "none"):
            excluded = session.excluded_regions or None
            _, intensity = subtract_background(
                raman_shift, intensity, method=method,
                exclude_regions=excluded, **bg,
            )

    if session.crop_min is not None and session.crop_max is not None:
        mask = (raman_shift >= session.crop_min) & (raman_shift <= session.crop_max)
        raman_shift = raman_shift[mask]
        intensity = intensity[mask]

    return raman_shift, intensity


def _apply_base_layout(fig: go.Figure, title: str, x_label: str, y_label: str, fonts: FontSizes) -> None:
    fig.update_layout(
        title=dict(text=_fmt(title), font=dict(size=fonts.title, family="Arial")),
        xaxis=dict(
            title=dict(text=_fmt(x_label), font=dict(size=fonts.axes, family="Arial")),
            tickfont=dict(size=fonts.ticks, family="Arial"),
        ),
        yaxis=dict(
            title=dict(text=_fmt(y_label), font=dict(size=fonts.axes, family="Arial")),
            tickfont=dict(size=fonts.ticks, family="Arial"),
        ),
        legend=dict(font=dict(size=fonts.legend, family="Arial")),
        hovermode="x unified",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=70, r=30, t=70, b=60),
    )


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

@router.post("/spectrum-plot")
async def spectrum_plot(request: Request, body: SpectrumPlotRequest):
    session = request.state.session
    raman_shift, intensity = _get_working_spectrum(session, body.x, body.y, apply_processing=body.show_processed)
    fonts = _resolve_fonts(body.fonts)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=raman_shift, y=intensity, mode="lines",
        name="Spectrum",
        line=dict(color="#1f77b4", width=2),
    ))

    title = body.title or ("Processed Spectrum" if body.show_processed else "Raman Spectrum")
    x_label = body.x_label or "Raman shift (cm^-1)"
    y_label = body.y_label or "Intensity (a.u.)"
    _apply_base_layout(fig, title, x_label, y_label, fonts)
    fig.update_layout(height=500)

    result = fig.to_dict()
    result["config"] = PLOTLY_CONFIG
    return result


# ---------------------------------------------------------------------------
# Background preview — 3 panels
# ---------------------------------------------------------------------------

@router.post("/background-plot")
async def background_plot(request: Request, body: BackgroundPlotRequest):
    session = request.state.session
    raman_shift, intensity_original = _get_working_spectrum(session, body.spectrum_x, body.spectrum_y, apply_processing=False)
    if getattr(session, 'cosmic_ray_removal', True):
        raman_shift, intensity_original = remove_cosmic_rays(raman_shift, intensity_original)

    params = body.params.model_dump()
    method = params.pop("method", "polynomial")
    excluded = [tuple(r) for r in body.excluded_regions] if body.excluded_regions else None

    if method in (None, "None", "none"):
        background = np.zeros_like(intensity_original)
        subtracted = intensity_original.copy()
    else:
        try:
            background, subtracted = subtract_background(
                raman_shift, intensity_original, method=method,
                exclude_regions=excluded, **params,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Background error: {exc}")

    # Single overlaid chart (original + background + corrected)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=raman_shift, y=intensity_original, mode="lines",
        name="Original", line=dict(color="#1f77b4", width=1.5),
    ))
    fig.add_trace(go.Scatter(
        x=raman_shift, y=background, mode="lines",
        name="Background", line=dict(color="#ff7f0e", width=2, dash="dash"),
    ))
    fig.add_trace(go.Scatter(
        x=raman_shift, y=subtracted, mode="lines",
        name="Corrected", line=dict(color="#2ca02c", width=2),
    ))

    # Red shading for excluded regions
    if excluded:
        for start, end in excluded:
            fig.add_vrect(x0=start, x1=end, fillcolor="rgba(220,0,0,0.15)", line_width=0)

    fig.update_layout(
        xaxis_title=_fmt("Raman shift (cm^-1)"),
        yaxis_title=_fmt("Intensity (a.u.)"),
        height=450,
        margin=dict(l=60, r=30, t=40, b=50),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=True,
        legend=dict(orientation="h", y=1.05, xanchor="center", x=0.5),
        hovermode="x unified",
    )

    metrics = {
        "original_max": float(np.max(intensity_original)),
        "background_max": float(np.max(background)),
        "corrected_max": float(np.max(subtracted)),
    }
    result = fig.to_dict()
    result["config"] = PLOTLY_CONFIG
    result["metrics"] = metrics
    return result


# ---------------------------------------------------------------------------
# Fit plot (single spectrum with components + residuals)
# ---------------------------------------------------------------------------

def _build_fit_figure(raman_shift: np.ndarray, intensity: np.ndarray, popt: np.ndarray, num_peaks: int,
                      body: FitPlotRequest, show_residuals: bool,
                      original_intensity: np.ndarray = None,
                      background_curve: np.ndarray = None,
                      peak_shape: str = "lorentzian") -> go.Figure:
    """Build a publication-quality fit figure matching the legacy Streamlit style.

    When background subtraction was applied:
      - Data shown = original (with background)
      - Total Fit  = background + fit_on_subtracted
      - Peaks fill from background level upward (not from y=0)
    """
    fonts = _resolve_fonts(body.fonts)
    fitted = multi_peak(raman_shift, peak_shape, *popt)
    has_bg = original_intensity is not None and background_curve is not None

    # Decide what to display
    y_data = original_intensity if has_bg else intensity
    y_fit_total = (background_curve + fitted) if has_bg else fitted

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
    if show_residuals:
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                            row_heights=[0.75, 0.25], vertical_spacing=0.03)
        main: Dict[str, Any] = dict(row=1, col=1)
    else:
        fig = go.Figure()
        main = {}

    # ── 1. Polynomial background (gray filled area) ──────────────────────
    if has_bg:
        fig.add_trace(go.Scatter(
            x=raman_shift.tolist(), y=background_curve.tolist(),
            fill="tozeroy",
            fillcolor="rgba(220,220,220,0.5)",
            line=dict(color="rgba(100,100,100,1.0)", width=2.5, dash="dot"),
            name="Polynomial Background",
            hovertemplate="<b>Background:</b> %{y:.1f}<extra></extra>",
        ), **main)

    # ── 2. Individual peaks (filled from background level, NOT stacked) ──
    if body.show_components:
        global_baseline = float(popt[-1]) if len(popt) > num_peaks * 4 else 0.0
        # Peaks must rise from the SAME floor the Total Fit sits on. The total is
        # background_curve + multi_peak (which includes the global baseline popt[-1]),
        # so the per-peak floor must include global_baseline too — otherwise, when
        # that baseline is negative, a single peak visually exceeds the total fit.
        base_level = (background_curve + global_baseline) if has_bg else np.ones_like(raman_shift) * global_baseline

        for i in range(num_peaks):
            a = float(popt[i * 4])
            b_pos = float(popt[i * 4 + 1])
            c_w = float(popt[i * 4 + 2])
            d_w = float(popt[i * 4 + 3])

            # Pure peak shape for the selected model (no baseline offsets)
            pure_shape = _single_peak(raman_shift, peak_shape, a, b_pos, c_w, d_w)
            y_peak = base_level + pure_shape

            color_idx = i % len(PEAK_FILLS)
            edge_color = PEAK_FILLS[color_idx].replace("0.35", "0.9")
            fwhm = compute_fwhm(peak_shape, c_w, d_w)

            # Invisible baseline trace (for fill='tonexty')
            fig.add_trace(go.Scatter(
                x=raman_shift.tolist(), y=base_level.tolist(),
                mode="lines", line=dict(width=0),
                showlegend=False, hoverinfo="skip",
            ), **main)
            # Peak with fill from baseline
            fig.add_trace(go.Scatter(
                x=raman_shift.tolist(), y=y_peak.tolist(),
                fill="tonexty",
                fillcolor=PEAK_FILLS[color_idx],
                mode="lines",
                line=dict(color=edge_color, width=2.5, dash="dash"),
                name=f"Peak {i + 1}",
                hovertemplate=(
                    f"<b>Peak {i + 1}:</b> %{{y:.1f}}<br>"
                    f"<b>Pos:</b> {b_pos:.1f} cm⁻¹<extra></extra>"
                ),
            ), **main)

    # ── 3. Experimental data (black dots, on ORIGINAL scale) ─────────────
    fig.add_trace(go.Scatter(
        x=raman_shift.tolist(), y=y_data.tolist(),
        mode="markers",
        name="Experimental Data",
        marker=dict(size=4, color="black", opacity=0.6, symbol="circle"),
        hovertemplate="<b>Data:</b> %{y:.1f}<extra></extra>",
    ), **main)

    # ── 4. Total Fit (thick vermillion line, on top) ─────────────────────
    fig.add_trace(go.Scatter(
        x=raman_shift.tolist(), y=y_fit_total.tolist(),
        mode="lines",
        name="Total Fit",
        line=dict(color="rgb(213,94,0)", width=3.5),
        hovertemplate="<b>Fit:</b> %{y:.1f}<extra></extra>",
    ), **main)

    # ── 5. Residuals (data − fit) in the bottom strip ────────────────────
    # `intensity` is the processed (bg-subtracted) spectrum the optimiser saw, so
    # intensity − fitted is the residual in BOTH branches (with a background,
    # y_data − y_fit_total = (orig − bg) − fitted = the same thing) and matches
    # FitResultResponse.residuals.
    residual_lim = 1.0
    if show_residuals:
        residuals = np.asarray(intensity, dtype=float) - np.asarray(fitted, dtype=float)
        finite = residuals[np.isfinite(residuals)]
        peak_abs = float(np.max(np.abs(finite))) if finite.size else 0.0
        residual_lim = peak_abs * 1.15 if peak_abs > 0 else 1.0
        fig.add_trace(go.Scatter(
            x=raman_shift.tolist(),
            y=[float(v) if np.isfinite(v) else None for v in residuals],
            mode="lines",
            name="Residuals",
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
    if not show_residuals:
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
            **grid,
        ),
        legend=dict(
            x=1.02, y=1, xanchor="left", yanchor="top",
            bgcolor="rgba(255,255,255,0.95)",
            bordercolor="#000000", borderwidth=1.5,
            font=dict(size=fonts.legend, family="Arial, sans-serif", color="#000000"),
        ),
        plot_bgcolor="rgba(255,255,255,1)",
        paper_bgcolor="rgba(255,255,255,1)",
        hovermode="x unified",
        height=720 if show_residuals else 600,
        margin=dict(l=70, r=180, t=80, b=60),
    )

    if show_residuals:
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


def _raw_fit_spectrum(session) -> Tuple[np.ndarray, np.ndarray]:
    """The spectrum the fitting routes subtract the background from: the user-picked
    sample, else the map centre (NOT _get_working_spectrum(None, None), which falls
    back to the FIRST pixel), with cosmic rays already removed — so the overlaid
    background is exactly the one the fit used."""
    from api.routes_fitting import _despiked_point_spectrum

    raman_shift, intensity = _despiked_point_spectrum(session)
    if raman_shift is None:
        return np.array([]), np.array([])
    return raman_shift, intensity


def _fit_plot_inputs(session) -> Tuple[np.ndarray, np.ndarray, np.ndarray,
                                       Optional[np.ndarray], Optional[np.ndarray]]:
    """Arrays the fit figure is built from, shared by /fit-plot and /export-figure
    so the exported figure is the same one the Fit page shows.

    Returns (raman_shift, intensity, popt, original_intensity, background_curve);
    the last two are None when no background subtraction is active.

    Everything derives from the spectrum the optimiser actually saw, so the figure
    is self-consistent: dots − Total Fit == the residual panel == the residuals the
    fit endpoint reports. (It used to be rebuilt through the viz pipeline, which
    with no user-picked sample reads the FIRST pixel while the fit runs on the map
    CENTRE.)
    """
    # Local import keeps module import order independent; routes_fitting does not
    # import this module, so there is no cycle.
    from api.routes_fitting import _get_working_spectrum as _fit_target_spectrum

    if session.data is None:
        raise HTTPException(status_code=400, detail="No data loaded")

    raman_shift, intensity = _fit_target_spectrum(session)
    if raman_shift is None or len(raman_shift) == 0:
        raise HTTPException(status_code=404, detail="No spectrum available at the fitted point")
    raman_shift = np.asarray(raman_shift, dtype=float)
    intensity = np.asarray(intensity, dtype=float)
    popt = np.asarray(session.fit_params, dtype=float)

    original_intensity = None
    background_curve = None

    if session.background_subtracted and session.background_params:
        bg = dict(session.background_params)
        method = bg.pop("method", "polynomial")
        if method not in (None, "None", "none"):
            # The background that was subtracted before fitting: same raw spectrum,
            # same params, same crop as the fitting route.
            raw_rs, raw_int = _raw_fit_spectrum(session)
            if len(raw_rs):
                bg_curve, _ = subtract_background(
                    raw_rs, raw_int, method=method,
                    exclude_regions=session.excluded_regions or None, **bg,
                )
                bg_curve = np.asarray(bg_curve, dtype=float)
                if session.crop_min is not None and session.crop_max is not None:
                    mask = (raw_rs >= session.crop_min) & (raw_rs <= session.crop_max)
                    bg_curve = bg_curve[mask]
                # Only overlay it when it lines up with the fitted axis; otherwise
                # fall back to the plain processed view instead of a 500.
                if len(bg_curve) == len(raman_shift):
                    background_curve = bg_curve
                    # Fitted data put back on the original intensity scale.
                    original_intensity = bg_curve + intensity

    return raman_shift, intensity, popt, original_intensity, background_curve



@router.post("/fit-plot")
async def fit_plot(request: Request, body: FitPlotRequest):
    session = request.state.session
    if session.fit_params is None or session.num_peaks == 0:
        raise HTTPException(status_code=400, detail="No fit results available")

    raman_shift, intensity, popt, original_intensity, background_curve = _fit_plot_inputs(session)

    fig = _build_fit_figure(
        raman_shift, intensity, popt, session.num_peaks, body,
        show_residuals=body.show_residuals,
        original_intensity=original_intensity,
        background_curve=background_curve,
        peak_shape=getattr(session, 'peak_shape', 'lorentzian'),
    )
    result = fig.to_dict()
    result["config"] = PLOTLY_CONFIG
    return result


# ---------------------------------------------------------------------------
# Fitted spectrum at a specific coordinate (for "View spectrum at point")
# ---------------------------------------------------------------------------

@router.post("/fitted-spectrum-plot")
async def fitted_spectrum_plot(request: Request, body: FittedSpectrumRequest):
    session = request.state.session
    if session.data is None:
        raise HTTPException(status_code=400, detail="No data loaded")

    point = get_spectrum_from_point(session.data, body.x, body.y)
    if point.empty:
        raise HTTPException(status_code=404, detail=f"No spectrum at ({body.x}, {body.y})")

    raman_shift = point["Raman_shift"].values.astype(float)
    intensity = point["Intensity"].values.astype(float)

    if body.mode in ("processed", "fitted"):
        if getattr(session, 'cosmic_ray_removal', True):
            raman_shift, intensity = remove_cosmic_rays(raman_shift, intensity)
        if session.background_subtracted and session.background_params:
            bg = dict(session.background_params)
            method = bg.pop("method", "polynomial")
            if method not in (None, "None", "none"):
                excluded = session.excluded_regions or None
                _, intensity = subtract_background(
                    raman_shift, intensity, method=method,
                    exclude_regions=excluded, **bg,
                )
        if session.crop_min is not None and session.crop_max is not None:
            mask = (raman_shift >= session.crop_min) & (raman_shift <= session.crop_max)
            raman_shift = raman_shift[mask]
            intensity = intensity[mask]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=raman_shift, y=intensity, mode="lines", name="Spectrum",
                             line=dict(color="#1f77b4", width=2)))

    if body.mode == "fitted":
        popt = np.asarray(body.popt_override or session.fit_params or [], dtype=float)
        num_peaks = body.num_peaks
        peak_shape = getattr(session, 'peak_shape', 'lorentzian')
        if len(popt) >= num_peaks * 4 + 1:
            fitted = multi_peak(raman_shift, peak_shape, *popt)
            global_baseline = popt[-1]
            fig.add_trace(go.Scatter(x=raman_shift, y=fitted, mode="lines", name="Fit",
                                     line=dict(color="#d62728", width=2.5)))
            for i in range(num_peaks):
                amp = float(popt[i * 4])
                pos = float(popt[i * 4 + 1])
                c = float(popt[i * 4 + 2])
                d = float(popt[i * 4 + 3])
                # Show pure peak shape from global baseline level
                pure = _single_peak(raman_shift, peak_shape, amp, pos, c, d) + global_baseline
                fig.add_trace(go.Scatter(x=raman_shift, y=pure, mode="lines",
                                         name=f"Peak {i + 1}",
                                         line=dict(width=1.2, dash="dot"), opacity=0.8))

    title_map = {"original": "Original Spectrum", "processed": "Processed Spectrum", "fitted": "Fitted Spectrum"}
    fig.update_layout(
        title=title_map.get(body.mode, "Spectrum"),
        xaxis_title=_fmt("Raman shift (cm^-1)"),
        yaxis_title=_fmt("Intensity (a.u.)"),
        height=500, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    result = fig.to_dict()
    result["config"] = PLOTLY_CONFIG
    return result


# ---------------------------------------------------------------------------
# Heatmap plot
# ---------------------------------------------------------------------------

def _build_heatmap_figure(session, body: HeatmapPlotRequest) -> go.Figure:
    if session.map_results is None:
        raise HTTPException(status_code=400, detail="No map results available")
    if body.parameter not in session.map_results:
        raise HTTPException(status_code=404, detail=f"Parameter '{body.parameter}' not found")

    pivot = session.map_results[body.parameter]
    z = pivot.values.astype(float)

    # Bundled-only diagnostic: log the session and map_results object ids
    # so we can cross-check against the [refit-write] log and confirm the
    # heatmap reader is looking at the SAME object the refit writer mutated.
    # Nuitka-compiled apps have had documented cases where a module gets
    # initialised twice, spawning duplicate singletons — this log will
    # reveal if that's happening here.
    if os.environ.get("SPECTRA_BUNDLED"):
        try:
            ys, xs = pivot.shape
            center = float(pivot.iloc[ys // 2, xs // 2])
            print(
                f"[heatmap-read] sid={id(session):x} mid={id(session.map_results):x} "
                f"{body.parameter} shape=({ys},{xs}) center={center}",
                flush=True,
            )
        except Exception:  # noqa: BLE001
            pass
    x_vals = np.asarray(pivot.columns, dtype=float)
    y_vals = np.asarray(pivot.index, dtype=float)

    # Interpolation
    if body.interpolation == "Smooth (Bicubic)":
        from scipy.ndimage import zoom
        z_clean = np.nan_to_num(z, nan=float(np.nanmean(z)) if np.any(~np.isnan(z)) else 0.0)
        z = zoom(z_clean, 3, order=3)
        x_vals = np.linspace(x_vals.min(), x_vals.max(), z.shape[1])
        y_vals = np.linspace(y_vals.min(), y_vals.max(), z.shape[0])
    elif body.interpolation == "Smooth (Gaussian)":
        from scipy.ndimage import gaussian_filter
        z_clean = np.nan_to_num(z, nan=float(np.nanmean(z)) if np.any(~np.isnan(z)) else 0.0)
        z = gaussian_filter(z_clean, sigma=1.0)

    colorscale = HEATMAP_COLORSCALES.get(body.colorscale, _smart_default_colorscale(body.parameter))

    fonts = _resolve_fonts(body.fonts)
    colorbar_label = _label(body.colorbar_label, body.parameter)

    fig = go.Figure(data=go.Heatmap(
        x=x_vals, y=y_vals, z=z,
        colorscale=colorscale,
        zmin=body.min_val, zmax=body.max_val,
        hovertemplate=(
            "x: %{x}<br>y: %{y}<br>"
            + colorbar_label + ": %{z:.4g}<extra></extra>"
        ) if body.show_values else None,
        colorbar=dict(
            title=dict(text=colorbar_label, font=dict(size=fonts.colorbar, family="Arial")),
            tickfont=dict(size=fonts.ticks, family="Arial"),
        ),
    ))

    title = _label(body.title, body.parameter)
    x_label = body.x_label or "X Position (μm)"
    y_label = body.y_label or "Y Position (μm)"

    fig.update_layout(
        title=dict(text=title, font=dict(size=fonts.title, family="Arial"), x=0.5),
        xaxis=dict(
            title=dict(text=_fmt(x_label), font=dict(size=fonts.axes, family="Arial")),
            tickfont=dict(size=fonts.ticks, family="Arial"),
            showgrid=body.show_grid, zeroline=False,
            scaleanchor=None if body.free_zoom else "y",
            scaleratio=1,
        ),
        yaxis=dict(
            title=dict(text=_fmt(y_label), font=dict(size=fonts.axes, family="Arial")),
            tickfont=dict(size=fonts.ticks, family="Arial"),
            showgrid=body.show_grid, zeroline=False,
        ),
        height=800 if body.high_res else 600,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=80, r=80, t=70, b=60),
    )
    return fig


@router.post("/heatmap-plot")
async def heatmap_plot(request: Request, body: HeatmapPlotRequest):
    session = request.state.session
    fig = _build_heatmap_figure(session, body)
    result = fig.to_dict()
    result["config"] = PLOTLY_CONFIG
    return result


# ---------------------------------------------------------------------------
# 3D surface plot
# ---------------------------------------------------------------------------

def _build_surface_figure(session, body: Surface3DPlotRequest) -> go.Figure:
    if session.map_results is None:
        raise HTTPException(status_code=400, detail="No map results available")
    if body.parameter not in session.map_results:
        raise HTTPException(status_code=404, detail=f"Parameter '{body.parameter}' not found")

    pivot = session.map_results[body.parameter]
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

    # Compute colorbar range from valid data BEFORE NaN replacement
    valid = z[~np.isnan(z)] if np.isnan(z).any() else z.ravel()
    auto_cmin = float(np.min(valid)) if len(valid) > 0 else 0.0
    auto_cmax = float(np.max(valid)) if len(valid) > 0 else 1.0

    # Replace NaN with mean for stable 3D rendering (Surface doesn't support NaN)
    if np.isnan(z).any():
        mean_val = float(np.nanmean(z)) if np.any(~np.isnan(z)) else 0.0
        z = np.where(np.isnan(z), mean_val, z)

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
        lighting=dict(ambient=1.0, diffuse=0.0, specular=0.0, roughness=0.0, fresnel=0.0),
    )

    fig = go.Figure(data=[surface])

    fonts = _resolve_fonts(body.fonts)
    title = _label(body.title, body.parameter)
    x_label = body.x_label or "X Position (μm)"
    y_label = body.y_label or "Y Position (μm)"
    z_label = _label(body.z_label, body.parameter)

    camera_eye = body.camera_eye or CAMERA_PRESETS.get(body.camera_preset, CAMERA_PRESETS["Publication (45°)"])

    scene_dict: Dict[str, Any] = dict(
        xaxis=dict(
            title=dict(text=_fmt(x_label), font=dict(size=fonts.axes, family="Arial")),
            tickfont=dict(size=fonts.ticks, family="Arial"),
            backgroundcolor="rgb(250,250,250)", gridcolor="rgb(220,220,220)",
        ),
        yaxis=dict(
            title=dict(text=_fmt(y_label), font=dict(size=fonts.axes, family="Arial")),
            tickfont=dict(size=fonts.ticks, family="Arial"),
            backgroundcolor="rgb(250,250,250)", gridcolor="rgb(220,220,220)",
        ),
        zaxis=dict(
            title=dict(text=z_label, font=dict(size=fonts.axes, family="Arial")),
            tickfont=dict(size=fonts.ticks, family="Arial"),
            backgroundcolor="rgb(250,250,250)", gridcolor="rgb(220,220,220)",
        ),
        camera=dict(eye=camera_eye),
        aspectmode="manual",
        aspectratio=dict(x=1, y=1, z=0.7),
    )
    if body.x_range:
        scene_dict["xaxis"]["range"] = body.x_range
    if body.y_range:
        scene_dict["yaxis"]["range"] = body.y_range
    if body.z_range:
        scene_dict["zaxis"]["range"] = body.z_range

    fig.update_layout(
        title=dict(text=title, font=dict(size=fonts.title, family="Arial"), x=0.5),
        scene=scene_dict,
        paper_bgcolor="white", font=dict(family="Arial"),
        height=720, margin=dict(l=10, r=10, t=80, b=10),
    )
    return fig


@router.post("/surface-plot")
async def surface_plot(request: Request, body: Surface3DPlotRequest):
    session = request.state.session
    fig = _build_surface_figure(session, body)
    result = fig.to_dict()
    result["config"] = PLOTLY_CONFIG
    return result


# ---------------------------------------------------------------------------
# Profile cut plot
# ---------------------------------------------------------------------------

@router.post("/profile-cut-plot")
async def profile_cut_plot(request: Request, body: ProfileCutPlotRequest):
    session = request.state.session
    if session.map_results is None:
        raise HTTPException(status_code=400, detail="No map results available")
    if body.parameter not in session.map_results:
        raise HTTPException(status_code=404, detail=f"Parameter '{body.parameter}' not found")

    pivot = session.map_results[body.parameter]
    x_vals = np.asarray(pivot.columns, dtype=float)   # columns → X coords
    y_vals = np.asarray(pivot.index, dtype=float)     # index   → Y coords
    z_raw = pivot.values.astype(float)                # shape (len(y), len(x))

    # The pivot's index/columns are not guaranteed to be sorted ascending.
    # RegularGridInterpolator and np.mean don't care about order, but we want
    # the plotted line to be drawn in the natural left-to-right direction,
    # so normalize to sorted-ascending axes.
    x_sort = np.argsort(x_vals)
    y_sort = np.argsort(y_vals)
    x_vals_s = x_vals[x_sort]
    y_vals_s = y_vals[y_sort]
    z_sorted = z_raw[np.ix_(y_sort, x_sort)]

    mode = body.mode
    axis_coord: np.ndarray
    values: np.ndarray
    axis_label: str

    # Decide which path to take.
    if mode in ("vertical", "horizontal"):
        # Real-coordinate single-line cut with interpolation.
        from scipy.interpolate import RegularGridInterpolator
        # Use NaN for out-of-bounds / missing so the line has visible gaps
        # instead of a misleading drop to zero.
        z_for_interp = np.where(np.isnan(z_sorted), np.nan, z_sorted)
        interp = RegularGridInterpolator(
            (y_vals_s, x_vals_s), z_for_interp,
            method="linear", bounds_error=False, fill_value=np.nan,
        )
        n = max(2, int(body.num_samples))
        if mode == "vertical":
            if body.coord is None:
                raise HTTPException(status_code=400, detail="coord required for vertical cut")
            y_samples = np.linspace(y_vals_s.min(), y_vals_s.max(), n)
            pts = np.column_stack([y_samples, np.full_like(y_samples, float(body.coord))])
            values = np.asarray(interp(pts), dtype=float)
            axis_coord = y_samples
            axis_label = "Y Position (μm)"
        else:  # horizontal
            if body.coord is None:
                raise HTTPException(status_code=400, detail="coord required for horizontal cut")
            x_samples = np.linspace(x_vals_s.min(), x_vals_s.max(), n)
            pts = np.column_stack([np.full_like(x_samples, float(body.coord)), x_samples])
            values = np.asarray(interp(pts), dtype=float)
            axis_coord = x_samples
            axis_label = "X Position (μm)"

    elif mode in ("mean_x", "mean_y"):
        # Build a mask of pixels to include in the mean. Start with all-True
        # and progressively exclude anything that falls outside the optional
        # ROI / value thresholds. This lets the user trim noisy borders or
        # outlier hot-spots without touching the underlying map data.
        mask = np.ones_like(z_sorted, dtype=bool)

        if body.x_range is not None and len(body.x_range) == 2:
            xlo, xhi = float(body.x_range[0]), float(body.x_range[1])
            if xlo > xhi:
                xlo, xhi = xhi, xlo
            x_keep = (x_vals_s >= xlo) & (x_vals_s <= xhi)
            mask &= x_keep[np.newaxis, :]

        if body.y_range is not None and len(body.y_range) == 2:
            ylo, yhi = float(body.y_range[0]), float(body.y_range[1])
            if ylo > yhi:
                ylo, yhi = yhi, ylo
            y_keep = (y_vals_s >= ylo) & (y_vals_s <= yhi)
            mask &= y_keep[:, np.newaxis]

        if body.value_min is not None:
            mask &= ~(z_sorted < float(body.value_min))
        if body.value_max is not None:
            mask &= ~(z_sorted > float(body.value_max))

        # NaNs are always excluded (nanmean already ignores them, but an
        # explicit mask makes the axis-length short-circuit below correct).
        mask &= ~np.isnan(z_sorted)

        z_masked = np.where(mask, z_sorted, np.nan)

        with np.errstate(all="ignore"):
            if mode == "mean_x":
                # Profile as a function of Y: for each Y, average across X.
                values = np.nanmean(z_masked, axis=1)
                axis_coord = y_vals_s
                axis_label = "Y Position (μm)"
            else:  # mean_y
                values = np.nanmean(z_masked, axis=0)
                axis_coord = x_vals_s
                axis_label = "X Position (μm)"

    elif body.points and len(body.points) >= 2:
        # Legacy path-through-points mode (kept for backward compatibility).
        from scipy.interpolate import RegularGridInterpolator
        z_for_interp = np.where(np.isnan(z_sorted), np.nan, z_sorted)
        interp = RegularGridInterpolator(
            (y_vals_s, x_vals_s), z_for_interp,
            method="linear", bounds_error=False, fill_value=np.nan,
        )
        distances = [0.0]
        total = 0.0
        for i in range(1, len(body.points)):
            dx = body.points[i][0] - body.points[i - 1][0]
            dy = body.points[i][1] - body.points[i - 1][1]
            total += float(np.sqrt(dx * dx + dy * dy))
            distances.append(total)
        sample_distances = np.linspace(0, total, body.num_samples)
        sample_values = []
        for sd in sample_distances:
            for i in range(1, len(distances)):
                if sd <= distances[i]:
                    denom = distances[i] - distances[i - 1]
                    frac = (sd - distances[i - 1]) / denom if denom > 0 else 0
                    x = body.points[i - 1][0] + frac * (body.points[i][0] - body.points[i - 1][0])
                    y = body.points[i - 1][1] + frac * (body.points[i][1] - body.points[i - 1][1])
                    sample_values.append(float(interp((y, x))))
                    break
        values = np.asarray(sample_values, dtype=float)
        axis_coord = sample_distances
        axis_label = "Distance (μm)"

    else:
        raise HTTPException(
            status_code=400,
            detail="Provide mode ∈ {vertical, horizontal, mean_x, mean_y} with coord, or legacy points",
        )

    # Drop fully-NaN prefix/suffix so the trace starts/ends at real data,
    # but keep interior NaNs as gaps (Plotly draws a break).
    if np.all(np.isnan(values)):
        # Nothing to plot — still return a valid empty figure.
        axis_coord = np.asarray([], dtype=float)
        values = np.asarray([], dtype=float)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=axis_coord, y=values, mode="lines",
        line=dict(color="#1f77b4", width=2),
        connectgaps=False,
    ))
    title = _label(body.title, f"Profile cut — {body.parameter}")
    x_label = body.x_label or axis_label
    y_label = _label(body.y_label, body.parameter)
    fig.update_layout(
        title=title,
        xaxis_title=_fmt(x_label), yaxis_title=y_label,
        height=400, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    result = fig.to_dict()
    result["config"] = PLOTLY_CONFIG
    return result


# ---------------------------------------------------------------------------
# Export figure (PNG / SVG / HTML)
# ---------------------------------------------------------------------------

def _figure_for_export(session, plot_type: str, body: Dict[str, Any]) -> go.Figure:
    if plot_type == "heatmap":
        req = HeatmapPlotRequest(**body)
        return _build_heatmap_figure(session, req)
    if plot_type == "surface":
        req = Surface3DPlotRequest(**body)
        return _build_surface_figure(session, req)
    if plot_type == "fit" or plot_type == "publication_fit":
        if session.fit_params is None or session.num_peaks == 0:
            raise HTTPException(status_code=400, detail="No fit results")
        raman_shift, intensity, popt, original_intensity, background_curve = _fit_plot_inputs(session)
        req = FitPlotRequest(**body)
        # "publication_fit" (server-only variant) stays residual-free.
        return _build_fit_figure(raman_shift, intensity, popt, session.num_peaks, req,
                                 show_residuals=(plot_type == "fit" and req.show_residuals),
                                 original_intensity=original_intensity,
                                 background_curve=background_curve,
                                 peak_shape=getattr(session, 'peak_shape', 'lorentzian'))
    if plot_type == "spectrum":
        req = SpectrumPlotRequest(**body)
        raman_shift, intensity = _get_working_spectrum(session, req.x, req.y, apply_processing=req.show_processed)
        fonts = _resolve_fonts(req.fonts)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=raman_shift, y=intensity, mode="lines",
                                 line=dict(color="#1f77b4", width=2)))
        _apply_base_layout(fig, req.title or "Spectrum",
                           req.x_label or "Raman shift (cm^-1)",
                           req.y_label or "Intensity (a.u.)", fonts)
        return fig
    raise HTTPException(status_code=400, detail=f"Unknown plot_type '{plot_type}'")


@router.post("/export-figure")
async def export_figure(request: Request, body: ExportFigureRequest):
    session = request.state.session
    try:
        fig = _figure_for_export(session, body.plot_type, body.request_body)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not rebuild figure: {exc}")

    filename = f"nitida_{body.plot_type}.{body.format.value}"
    if body.format.value == "html":
        html = fig.to_html(include_plotlyjs="cdn", full_html=True)
        return Response(
            content=html,
            media_type="text/html",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )
    try:
        img_bytes = fig.to_image(format=body.format.value, width=body.width,
                                 height=body.height, scale=body.scale, engine="kaleido")
    except Exception as exc:
        raise HTTPException(status_code=500,
                            detail=f"Image export failed (is kaleido installed?): {exc}")
    media = "image/png" if body.format.value == "png" else "image/svg+xml"
    return Response(
        content=img_bytes,
        media_type=media,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# ---------------------------------------------------------------------------
# Export data (CSV / XLSX / JSON)
# ---------------------------------------------------------------------------

# Map results that are not a number per pixel (popt_json = the comma-joined raw
# fit vector, kept only so a pixel can be re-fitted) — never exported as a column.
_NON_TABULAR_RESULTS = frozenset({"popt_json"})
_WIDE_SHEET_NAME = "All parameters"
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


def _map_results_wide_table(pivots: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per map pixel: x, y, then one column per parameter.

    Rows run y-major (every x of the first y, then the next y …), i.e. the reading
    order of the heatmap grid. A pixel without a value (failed fit, 0/0 ratio, hole
    in a non-rectangular map) keeps its row with an empty (NaN) cell.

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

    Only this route reads these two fields, so they live here rather than in
    models/schemas.py. The defaults ARE today's file — comma delimiter, point
    decimal — so a script (or an older frontend) that omits them gets exactly the
    bytes it always got, down to the absent byte-order mark (see _csv_response);
    only a client that knows its user's Excel speaks decimal-comma opts in.
    Excel's list separator is ";" precisely when its decimal mark is ",", so the
    two always travel together: ";" with "1.5" would split into columns but land
    every number in the sheet as TEXT.
    """
    delimiter: Literal[",", ";", "\t"] = ","
    decimal: Literal[".", ","] = "."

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
    * excel: first sheet "All parameters" (the same wide table), then one y×x grid
      sheet per parameter.
    * json: the wide table as {"columns": [...], "rows": [{...}, …]} (NaN → null).
    """
    session = request.state.session
    if session.map_results is None:
        raise HTTPException(status_code=400, detail="No map results available")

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
    wide = _map_results_wide_table(pivots)

    if fmt == "csv":
        buf = io.StringIO()
        wide.to_csv(buf, index=False, na_rep="", sep=body.delimiter, decimal=body.decimal)
        return _csv_response(buf.getvalue(), "nitida_map_all_parameters.csv", body)

    if fmt == "excel":
        buf = io.BytesIO()
        try:
            with pd.ExcelWriter(buf, engine="openpyxl") as writer:
                wide.to_excel(writer, sheet_name=_WIDE_SHEET_NAME, index=False)
                writer.sheets[_WIDE_SHEET_NAME].freeze_panes = "C2"
                used = {_WIDE_SHEET_NAME.lower()}
                for name, pivot in pivots.items():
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
        import json
        import math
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
