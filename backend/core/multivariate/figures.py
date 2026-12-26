"""
Plotly figures of the results. What a figure shows is in the artifact of the method, and
every marker carries the number of its pixel first in ``customdata``. They have no title: the
page says beside them what they are.
"""

from __future__ import annotations

import html
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from core.multivariate import percent

Artifact = Dict[str, Any]

# Okabe and Ito: can be told apart by colour-blind readers.
COLOURS = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9",
           "#F0E442", "#999999", "#111111", "#8E44AD", "#17A589", "#B03A2E"]
_IN_NO_CLUSTER = "#bdbdbd"
_MOST_MAPS = 12
_MOST_NAMES, _LONGEST_NAME = 40, 24     # more cannot be read under an axis or beside a marker

_X, _Y = "x (μm)", "y (μm)"


def _colour(number: int) -> str:
    return COLOURS[number % len(COLOURS)]


def numbers(values) -> list:
    """Nested lists for JSON, which has no NaN: a missing value is null."""
    array = np.asarray(values, dtype=float)
    return np.where(np.isfinite(array), array, None).tolist()


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

_AXIS = dict(showgrid=True, gridcolor="#eee", zeroline=False, linecolor="#ccc", mirror=True)


def _chart(traces, x: str = "", y: str = "", **layout) -> go.Figure:
    return go.Figure(traces, dict(
        margin=layout.pop("margin", dict(t=40, b=50, l=60, r=30)), plot_bgcolor="white", paper_bgcolor="white",
        xaxis=dict(_AXIS, title=x) | layout.pop("xaxis", {}), yaxis=dict(_AXIS, title=y) | layout.pop("yaxis", {}),
        legend=dict(orientation="h", y=-0.18, x=0.5, xanchor="center"), **layout))


def _plain(name: str) -> str:
    """A name that is not ours: Plotly reads "<b>" in a text as bold."""
    return html.escape(name, quote=False)


def _short(name: str) -> str:
    return _plain(name if len(name) <= _LONGEST_NAME else name[:_LONGEST_NAME - 1].rstrip() + "…")


def _marks(a: Artifact) -> Tuple[list, str]:
    """``customdata`` of every row, and how the hover box calls the spectrum."""
    pixels, index = a["pixels"], a["index"]
    if index is None and a["called"]:
        return ([[pixel, _plain(a["called"][pixel])] for pixel in pixels.tolist()],
                "spectrum #%{customdata[0]} · %{customdata[1]}")
    if index is None:
        return pixels[:, None].tolist(), "spectrum #%{customdata[0]}"
    x, y = index.xs[index.ix[pixels]].round(3), index.ys[index.iy[pixels]].round(3)
    return [list(row) for row in zip(pixels.tolist(), x.tolist(), y.tolist())], "(%{customdata[1]}, %{customdata[2]})"


def _beside(a: Artifact) -> List[str]:
    """What is written beside the markers of a few spectra that have no place: which spectrum it is."""
    pixels = a["pixels"].tolist()
    if a["index"] is not None or len(pixels) > _MOST_NAMES:
        return []
    return [_short(a["called"][pixel]) if a["called"] else f"#{pixel}" for pixel in pixels]


def _sides(columns: np.ndarray, beside: List[str]) -> List[str]:
    """Where each name goes: above its marker, or below it if another marker is close above."""
    # In the pixels of a usual chart, whose two axes have the same scale.
    x, y = columns * min(800 / (np.ptp(columns[0]) or 1), 250 / (np.ptp(columns[1]) or 1))
    width = 7 * np.array([len(name) for name in beside])
    higher = y - y[:, None]
    near = (np.abs(x - x[:, None]) < (width + width[:, None]) / 2) & (higher > 0) & (higher < 24)
    return np.where(near.any(axis=1), "bottom center", "top center").tolist()


def _room(values: np.ndarray, above: float = 0.08) -> dict:
    """The range of an axis with room for what is written beside the markers."""
    low, high = values.min(), values.max()
    span = (high - low) or 1.0
    return dict(range=[float(low - 0.08 * span), float(high + above * span)])


def _along_the_file(a: Artifact) -> dict:
    """The axis of spectra that have no place: one after the other, with their names if they have a few."""
    names = a["called"] or ()
    if not 0 < len(names) <= _MOST_NAMES:
        return dict(title="Spectrum #")
    return dict(tickvals=list(range(len(names))), ticktext=[_short(name) for name in names], automargin=True)


def _scatter(a: Artifact, dimensions: int = 2, names: Optional[Sequence[str]] = None,
             groups: Sequence[Tuple[str, str, np.ndarray]] = ()) -> go.Figure:
    """A marker per spectrum, with a trace per group: ``(name, colour, rows)``."""
    marks, called = _marks(a)
    columns, names = a["scores"][:, :dimensions].T, list(names or a["score_names"])[:dimensions]
    alone = len(columns) == 1                   # one number only: along the spectra
    if alone:
        columns, names = np.array([a["pixels"], columns[0]]), ["Spectrum #", names[0]]
    axes = "xyz"[:len(columns)]
    solid = len(columns) == 3
    kind = go.Scatter3d if solid else go.Scatter
    hover = "<br>".join([called, *(f"{name.split(' (')[0]}: %{{{axis}:.4g}}" for axis, name in zip(axes, names))])
    beside = [] if alone else _beside(a)        # alone: they are under the axis
    size = (3 if solid else 5) if not beside else (5 if solid else 9)
    sides = ["top center"] * len(beside) if solid else _sides(columns, beside) if beside else []

    def trace(rows, marker, **more):
        if beside:
            more.update(mode="markers+text", text=[beside[row] for row in rows], textposition=[sides[row] for row in rows],
                        textfont=dict(size=11), **({} if solid else dict(cliponaxis=False)))
        return kind({axis: values[rows].tolist() for axis, values in zip(axes, columns)}, **{"mode": "markers", **more},
                    marker=dict(size=size, opacity=0.85, line=dict(width=0), **marker),
                    customdata=[marks[row] for row in rows], hovertemplate=hover + "<extra>%{fullData.name}</extra>")

    everyone = np.arange(len(a["pixels"]))
    if groups:
        traces = [trace(everyone[rows], dict(color=colour), name=name) for name, colour, rows in groups]
    elif a["index"] is None:
        traces = [trace(everyone, dict(color=COLOURS[0]), name="", showlegend=False)]
    else:                                       # coloured by the place, to find it again on the map
        traces = [trace(everyone, dict(color=[mark[2] for mark in marks], colorscale="Viridis",
                                       colorbar=dict(title=_Y, thickness=12)), name="", showlegend=False)]
    if alone:
        return _chart(traces, y=names[1], xaxis=_along_the_file(a))
    if not solid:
        across, up = (_room(columns[0]), _room(columns[1], above=0.14)) if beside else ({}, {})
        return _chart(traces, *names, xaxis=across, yaxis=dict(up, scaleanchor="x", scaleratio=1))
    grey = dict(backgroundcolor="white", gridcolor="#ddd")
    # From a little further away than usual, and lower: the names of the axes stay in the picture.
    camera = dict(eye=dict(x=1.45, y=1.45, z=1.45), center=dict(x=0, y=0, z=-0.18))
    return _chart(traces, margin=dict(t=40, b=0, l=0, r=0),
                  scene={f"{axis}axis": dict(grey, title=name) for axis, name in zip(axes, names)} | {"camera": camera})


def _picture(a: Artifact, values) -> list:
    """Values of the rows at their places on the map, null where there is no spectrum."""
    index, pixels = a["index"], a["pixels"]
    picture = np.full((len(index.ys), len(index.xs)), np.nan)
    picture[index.iy[pixels], index.ix[pixels]] = values
    return numbers(picture)


def _heatmap(a: Artifact, values, name: str, **more) -> go.Heatmap:
    # The page tells by the name of the trace that a click was on the map.
    return go.Heatmap(x=a["index"].xs.tolist(), y=a["index"].ys.tolist(), z=_picture(a, values), name=name,
                      hovertemplate="(%{x:.6~g}, %{y:.6~g})<br>" + name + ": %{z:.4g}<extra></extra>", **more)


def _score_maps(a: Artifact) -> go.Figure:
    """A map per component. Each has a scale of its own: their sizes cannot be compared."""
    every = a["scores"].shape[1]
    count = min(every, _MOST_MAPS)
    columns = min(count, 3 if count != 4 else 2)
    rows = -(-count // columns)
    figure = make_subplots(rows, columns, subplot_titles=a["score_names"][:count],
                           horizontal_spacing=0.14 / columns, vertical_spacing=0.24 / rows)
    for number in range(count):
        row, column = number // columns + 1, number % columns + 1
        axis = "" if number == 0 else str(number + 1)
        (_left, right), (bottom, top) = figure.layout[f"xaxis{axis}"].domain, figure.layout[f"yaxis{axis}"].domain
        bar = dict(thickness=10, x=right, xanchor="left", y=(bottom + top) / 2, len=top - bottom)
        figure.add_trace(_heatmap(a, a["scores"][:, number], a["score_names"][number], colorscale="Viridis",
                                  colorbar=bar), row, column)
        # Every map has the same places: the numbers beside the others would lie on the colour bar before them.
        figure.update_yaxes(scaleanchor=f"x{axis}", scaleratio=1, constrain="domain", showticklabels=column == 1, row=row, col=column)
    figure.update_xaxes(constrain="domain", showgrid=False, linecolor="#ccc", mirror=True)
    figure.update_yaxes(showgrid=False, linecolor="#ccc", mirror=True)
    figure.update_xaxes(title=_X, row=rows)
    figure.update_yaxes(title=_Y, col=1)
    if count < every:
        figure.update_layout(title=dict(text=f"The first {count} of {every}", x=0.05, xanchor="left", font=dict(size=14)))
    return figure.update_layout(height=114 + 250 * rows, margin=dict(t=64, b=50, l=60, r=60),
                                plot_bgcolor="white", paper_bgcolor="white")


def _amounts(a: Artifact) -> go.Figure:
    """What the maps show, for spectra that have no place: one after the other."""
    marks, called = _marks(a)
    return _chart([go.Scatter(x=a["pixels"].tolist(), y=column.tolist(), name=name, mode="lines+markers",
                              line=dict(color=_colour(number), width=1.8), customdata=marks,
                              hovertemplate=f"{called}<br>{name}: %{{y:.4g}}<extra></extra>")
                   for number, (name, column) in enumerate(zip(a["score_names"], a["scores"].T))],
                  y="Amount", xaxis=_along_the_file(a))


def _curves(a: Artifact, curves, names: Sequence[str], y: str, more=None) -> go.Figure:
    """A line per row of ``curves`` over the features. ``more``: another number for the hover box."""
    spectrum = a["feature_kind"] == "shift"
    x = a["names"] if a["feature_kind"] == "param" else a["feature_axis"].tolist()
    traces = [go.Scatter(
        x=x, y=numbers(curve), name=name, mode="lines" if spectrum else "lines+markers",
        line=dict(color=_colour(number), width=1.8), customdata=None if more is None else numbers(more[number]),
        hovertemplate=("%{x}<br>" if a["feature_kind"] == "param" else "%{x:.6~g} cm⁻¹<br>")
        + ("" if more is None else "mean: %{customdata:.5g}<br>") + "%{y:.4g}",
    ) for number, (name, curve) in enumerate(zip(names, curves))]
    return _chart(traces, _FEATURE[a["feature_kind"]], y)


_FEATURE = {"shift": "Raman shift (cm⁻¹)", "band": "Centre of the band (cm⁻¹)", "param": ""}


# ---------------------------------------------------------------------------
# PCA, pure spectra, embeddings
# ---------------------------------------------------------------------------

def _scree(a: Artifact) -> go.Figure:
    share, total = (100 * np.asarray(a[key]) for key in ("explained_variance_ratio", "cumulative_evr"))
    number = list(range(1, len(share) + 1))
    return _chart([
        go.Bar(x=number, y=share.tolist(), name="Each component", marker_color=COLOURS[0],
               hovertemplate="PC%{x}: %{y:.3g} %<extra></extra>"),
        go.Scatter(x=number, y=total.tolist(), name="Together with those before (right axis)", yaxis="y2",
                   mode="lines+markers", line=dict(color=COLOURS[3], width=2), marker=dict(size=7),
                   hovertemplate="PC1 to PC%{x}: %{y:.4g} %<extra></extra>"),
    ], "Principal component", "Explained variance (%)", bargap=0.25, xaxis=dict(dtick=1),
        yaxis=dict(rangemode="tozero"), yaxis2=dict(title="Sum (%)", overlaying="y", side="right", range=[0, 105],
                                                    showgrid=False, linecolor="#ccc"))


def _component_names(a: Artifact) -> List[str]:
    """With the variance they explain, for the axes."""
    return [f"{name} ({percent(share)})" for name, share in zip(a["score_names"], a["explained_variance_ratio"])]


# ---------------------------------------------------------------------------
# Clusters
# ---------------------------------------------------------------------------

def _clusters(a: Artifact) -> List[Tuple[int, str, str]]:
    """``(number, name, colour)`` of every cluster, the spectra in none of them last."""
    found = [(number, f"Cluster {number}", _colour(number - 1)) for number in range(1, len(a["sizes"]) + 1)]
    return found + ([(-1, "Not assigned", _IN_NO_CLUSTER)] if (a["labels"] < 0).any() else [])


def _cluster_map(a: Artifact) -> go.Figure:
    clusters = _clusters(a)
    if clusters[-1][0] < 0:
        clusters = [(0, *clusters[-1][1:]), *clusters[:-1]]     # next to the first one, on the scale of the colours
    values = np.maximum(a["labels"], 0)
    count = len(clusters)
    steps = [[edge / count, colour] for step, (_n, _name, colour) in enumerate(clusters) for edge in (step, step + 1)]
    heatmap = _heatmap(a, values, "Clusters", colorscale=steps, zmin=clusters[0][0] - 0.5, zmax=clusters[-1][0] + 0.5,
                       colorbar=dict(tickvals=[n for n, *_ in clusters], ticktext=[name for _n, name, _c in clusters],
                                     thickness=14))
    called = {number: name for number, name, _colour in clusters}
    heatmap.text = [[called.get(value, "") for value in row] for row in heatmap.z]
    heatmap.hovertemplate = "(%{x:.6~g}, %{y:.6~g})<br>%{text}<extra></extra>"
    return _chart(heatmap, _X, _Y, xaxis=dict(constrain="domain"),
                  yaxis=dict(scaleanchor="x", scaleratio=1, constrain="domain"))


def _cluster_scatter(a: Artifact) -> go.Figure:
    return _scatter(a, groups=[(name, colour, a["labels"] == number) for number, name, colour in _clusters(a)])


def _cluster_means(a: Artifact) -> go.Figure:
    names = [name for number, name, _colour in _clusters(a) if number > 0]
    means = a["means"]
    if a["feature_kind"] != "param":
        return _curves(a, means, names, "Mean intensity")
    # Positions, heights and FWHMs have no common scale.
    spread = np.where(a["overall_deviation"] > 0, a["overall_deviation"], np.nan)
    return _curves(a, (means - a["overall_mean"]) / spread, names,
                   "Difference from the mean of all (standard deviations)", more=means)


def _sweep(a: Artifact) -> go.Figure:
    tried = a["sweep"]
    k = [entry["k"] for entry in tried]
    traces = [go.Scatter(x=k, y=[entry["silhouette"] for entry in tried], mode="lines+markers",
                         name="Silhouette (the higher, the better)", line=dict(color=COLOURS[0], width=2))]
    second = {}
    if a["criterion"]:
        traces.append(go.Scatter(x=k, y=[entry["criterion"] for entry in tried], mode="lines+markers", yaxis="y2",
                                 name=f"{a['criterion']} (right axis)", line=dict(color=COLOURS[3], width=2)))
        second = dict(yaxis2=dict(title=a["criterion"], overlaying="y", side="right", showgrid=False, linecolor="#ccc"))
    return _chart(traces, "Number of clusters", "Silhouette", xaxis=dict(dtick=1), **second)


# ---------------------------------------------------------------------------
# Classes
# ---------------------------------------------------------------------------

def _confusion(key: str) -> Callable[[Artifact], go.Figure]:
    def draw(a: Artifact) -> go.Figure:
        counts = np.array(a[key])
        total = counts.sum(axis=1, keepdims=True)
        share = 100 * counts / total
        text = [[f"{percent(count / n)}<br>({count} of {n})" for count in row]
                for row, (n,) in zip(counts.tolist(), total.tolist())]
        names = [_plain(name) for name in a["classes"]]
        heatmap = go.Heatmap(x=names, y=names, z=share.tolist(), text=text, texttemplate="%{text}",
                             colorscale="Blues", zmin=0, zmax=100, colorbar=dict(title="%", thickness=12),
                             hovertemplate="%{y} taken for %{x}: %{text}<extra></extra>")
        return _chart(heatmap, "Predicted class", "True class", xaxis=dict(type="category"),
                      yaxis=dict(type="category", autorange="reversed"))
    return draw


def _importance(a: Artifact) -> go.Figure:
    pls = "vip_scores" in a
    values = np.array(a["vip_scores"] if pls else a["feature_importance"])
    x = a["names"] if a["feature_kind"] == "param" else a["feature_axis"].tolist()
    bars = go.Bar(x=x, y=values.tolist(), hovertext=a["names"], hovertemplate="%{hovertext}<br>%{y:.4g}<extra></extra>",
                  marker_color=np.where(pls & (values > 1), COLOURS[2], COLOURS[5]).tolist(), marker_line_width=0)
    figure = _chart(bars, _FEATURE[a["feature_kind"]], "Importance (VIP)" if pls else "Importance",
                    bargap=0 if a["feature_kind"] == "shift" else 0.1)
    if pls:
        figure.add_hline(y=1, line_dash="dash", line_color="#E53935", annotation_text="more important than the average",
                         annotation_position="top right", annotation_bgcolor="rgba(255,255,255,0.85)")
    return figure


def _class_scatter(a: Artifact) -> go.Figure:
    return _scatter(a, groups=[(_plain(name), a["colours"][number], a["truth"] == number)
                               for number, name in enumerate(a["classes"])])


def _rmsecv(a: Artifact) -> go.Figure:
    values = a["rmsecv_per_k"]
    line = go.Scatter(x=list(range(1, len(values) + 1)), y=values, mode="lines+markers",
                      line=dict(color=COLOURS[0], width=2), marker=dict(size=7),
                      hovertemplate="%{x}: %{y:.4g}<extra></extra>")
    return _chart(line, "Latent variables", "Error of the cross-validation (RMSECV)", xaxis=dict(dtick=1))


def _permutation(a: Artifact) -> go.Figure:
    null = [100 * value for value in a["permutation_null"]]
    figure = _chart(go.Histogram(x=null, nbinsx=30, marker_color=COLOURS[5], opacity=0.8,
                                 hovertemplate="%{x} %: %{y} times<extra></extra>"),
                    "Accuracy with shuffled classes (%)", "How often")
    figure.add_vline(x=100 * a["cv_accuracy"], line_dash="dash", line_color="#E53935",
                     annotation_text=f"true classes: {percent(a['cv_accuracy'])}", annotation_position="top left")
    return figure


# ---------------------------------------------------------------------------
# All of them
# ---------------------------------------------------------------------------

# view -> (how it is drawn, what the result must have for it)
_VIEWS: Dict[str, Tuple[Callable[[Artifact], go.Figure], Callable[[Artifact], bool]]] = {
    # PCA
    "scores_scatter": (lambda a: _scatter(a, names=_component_names(a)), lambda a: a["kind"] == "pca"),
    "scores_scatter_3d": (lambda a: _scatter(a, 3, names=_component_names(a)),
                          lambda a: a["kind"] == "pca" and a["scores"].shape[1] >= 3),
    "spatial_score_map": (_score_maps, lambda a: a["kind"] == "pca" and a["index"] is not None),
    "scree": (_scree, lambda a: a["kind"] == "pca"),
    "loadings": (lambda a: _curves(a, a["loadings"].T, a["score_names"], "Loading"),
                 lambda a: a["kind"] == "pca"),
    # NMF, VCA, MCR-ALS
    "abundance_map": (_score_maps, lambda a: a["kind"] == "mixture" and a["index"] is not None),
    "abundances": (_amounts, lambda a: a["kind"] == "mixture" and a["index"] is None),
    "endmembers": (lambda a: _curves(a, a["H"], a["score_names"], "Intensity (maximum = 1)"),
                   lambda a: a["kind"] == "mixture"),
    # UMAP, t-SNE
    "embedding": (_scatter, lambda a: a["kind"] == "embedding"),
    "embedding_3d": (lambda a: _scatter(a, 3),
                     lambda a: a["kind"] == "embedding" and a["scores"].shape[1] >= 3),
    "spatial_embedding_map": (_score_maps, lambda a: a["kind"] == "embedding" and a["index"] is not None),
    # Clusters
    "spatial_map": (_cluster_map, lambda a: a["kind"] == "clusters" and a["index"] is not None),
    "source_scatter": (_cluster_scatter, lambda a: a["kind"] == "clusters"),
    "centroid_spectra": (_cluster_means, lambda a: a["kind"] == "clusters"),
    "k_sweep": (_sweep, lambda a: a["kind"] == "clusters" and bool(a["sweep"])),
    # Classes
    "confusion_cv": (_confusion("confusion_cv"), lambda a: a["kind"] == "classes"),
    "scores": (_class_scatter, lambda a: a["kind"] == "classes" and "scores" in a),
    "vip": (_importance, lambda a: a["kind"] == "classes" and ("vip_scores" in a or a["feature_importance"] is not None)),
    "confusion_train": (_confusion("confusion_train"), lambda a: a["kind"] == "classes"),
    "rmsecv": (_rmsecv, lambda a: a["kind"] == "classes" and "rmsecv_per_k" in a),
    "permutation": (_permutation, lambda a: a["kind"] == "classes" and bool(a["permutation_null"])),
}


def views_of(a: Artifact) -> List[str]:
    """What can be drawn of this result, in the order of the tabs."""
    return [view for view, (_draw, possible) in _VIEWS.items() if possible(a)]


def draw(a: Artifact, view: str) -> Optional[go.Figure]:
    return _VIEWS[view][0](a) if view in views_of(a) else None
