"""
Excel output of the Multivariate page: a row per spectrum with what the method found for it, the
curves of the components or groups, how the method was tested, and how the result was made.
"""

from __future__ import annotations

import io
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from core.multivariate.feature_builder import FeatureMatrix
from core.multivariate.figures import numbers
from services.fit_report import Section, append, bold_row, cell, fit_columns, plain_text, write_sections
from services.fitting_service import now_utc

Table = Tuple[str, List[str], Iterable[Sequence[Any]]]          # title, header, rows


# ---------------------------------------------------------------------------
# How a result was made
# ---------------------------------------------------------------------------

PREPROCESSING = {
    "none": "none", "total_area": "total area", "max": "maximum", "vector": "vector norm", "snv": "SNV", "msc": "MSC",
    "autoscale": "autoscale", "pareto": "Pareto",
}

# What every method works with: the name in a request, and the one on the page (components/mva/methods.ts).
_COMPONENTS = {"n_components": "Number of components"}
_CLUSTERS = {"k": "Number of clusters"}
_COST = {"C": "C (cost of an error)"}
OPTIONS: Dict[str, Dict[str, str]] = {
    "pca": _COMPONENTS,
    "nmf": {**_COMPONENTS, "nmf_init": "Start", "nmf_beta_loss": "Beta loss", "nmf_max_iter": "Most iterations"},
    "vca": _COMPONENTS,
    "mcr": {**_COMPONENTS, "mcr_max_iter": "Most iterations", "mcr_tol_err": "Tolerance"},
    "umap": {"umap_n_neighbors": "Neighbours", "umap_min_dist": "Minimum distance", "n_components": "Dimensions"},
    "tsne": {"tsne_perplexity": "Perplexity", "n_components": "Dimensions", "tsne_init": "Start"},
    "kmeans": _CLUSTERS,
    "gmm": {**_CLUSTERS, "gmm_covariance_type": "Covariance"},
    "agglomerative": {**_CLUSTERS, "agglomerative_linkage": "Linkage"},
    "hdbscan": {"hdbscan_min_cluster_size": "Spectra in the smallest cluster", "hdbscan_min_samples": "Neighbours",
                "hdbscan_metric": "Distance"},
    "spectral": _CLUSTERS,
    "plsda": {"n_components": "Latent variables"},
    "svm": {"kernel": "Kernel", **_COST},
    "random_forest": {"n_estimators": "Trees", "max_depth": "Depth of a tree", "min_samples_leaf": "Spectra per leaf"},
    "logistic_regression": {**_COST, "penalty": "Penalty", "max_iter": "Most iterations"},
    "knn": {"n_neighbors": "Neighbours", "weights": "Votes", "metric": "Distance"},
    "gradient_boosting": {"n_estimators": "Trees", "learning_rate": "Learning rate", "max_depth": "Depth of a tree"},
    "correlation": {"method": "Method", "fdr_correction": "Correction for many tests"},
}
VALIDATION = {"cv_folds": "Folds of the cross-validation", "cv_repeats": "Repeats", "permutation_test": "Permutations"}
VALUES = {
    "nndsvd": "From the data (NNDSVD)", "nndsvda": "From the data (NNDSVDa: the mean instead of every zero)",
    "kullback-leibler": "Kullback–Leibler", "pca": "PCA", "diag": "Diagonal",
    "rbf": "RBF", "poly": "Polynomial", "l1": "L1", "l2": "L2", "uniform": "All count the same",
    "distance": "Closer ones count more",
    "pearson": "Pearson (linear)", "spearman": "Spearman (rank)", "kendall": "Kendall τ",
    "bh": "Benjamini–Hochberg (q values)",
}
EMPTY = {"max_depth": "no limit", "hdbscan_min_samples": "as the smallest cluster"}


def said(value: str) -> str:
    """A choice as the page writes it."""
    return VALUES.get(value, value.capitalize())


def made_with(title: str, method: str, body, matrix: FeatureMatrix, source: Optional[Dict[str, Any]],
              more: Sequence[Tuple[str, Any]] = ()) -> List[Section]:
    """Everything that is needed to make a result again. ``body`` is the request, ``source`` the
    result whose scores were used instead of the features."""
    prepared, *others, features = source["made_with"] if source else matrix.made_of
    settings = [("Made from", f"the scores of {source['title']}")] if source else [
        ("Normalisation of every spectrum", PREPROCESSING[body.preprocessing.row_norm]),
        ("Scaling of every feature", PREPROCESSING[body.preprocessing.scaling])]
    chosen = {**body.model_dump(), **getattr(body, method, body).model_dump()}
    for name, label in {**OPTIONS[method], **(VALIDATION if "cv_folds" in chosen else {})}.items():
        value = chosen[name]
        settings.append((label, EMPTY[name] if value is None else said(value) if isinstance(value, str) else value))
    if chosen.get("k_sweep_enabled") and "k" in OPTIONS[method]:
        settings.append(("Numbers of clusters tried", f"{body.k_min} to {body.k_max}"))
    return [prepared, *others, (f"Settings of {title}", [*settings, *more]), features]


# ---------------------------------------------------------------------------
# The sheets
# ---------------------------------------------------------------------------

def result_workbook(artifact: Dict[str, Any], data_name: Optional[str], app_version: str) -> bytes:
    from openpyxl import Workbook

    book = Workbook()
    book.remove(book.active)
    for title, header, rows in (*_spectra(artifact), *_correlations(artifact), *_curves(artifact), *_checks(artifact)):
        _table(book.create_sheet(title), header, rows)

    about = book.create_sheet("About")
    result: List[Tuple[str, Any]] = [("Method", artifact["title"]), ("Data file", data_name),
                                     *((fact["label"], fact["value"]) for fact in artifact["facts"])]
    if artifact["kind"] == "pca":
        result += [(f"Variance explained by {name} (%)", 100 * share)
                   for name, share in zip(artifact["score_names"], artifact["explained_variance_ratio"])]
    result += [*(("Note", note) for note in artifact["notes"]), ("Exported at (UTC)", now_utc()), ("App version", app_version)]
    write_sections(about, [("Result", result), *artifact["made_with"]])
    fit_columns(about, widest=90)

    buffer = io.BytesIO()
    book.save(buffer)
    return buffer.getvalue()


def _table(sheet, header: Sequence[str], rows: Iterable[Sequence[Any]]) -> None:
    append(sheet, header)
    for row in rows:
        sheet.append(row)
    for row in sheet.iter_rows():
        plain_text(row)                         # a class called "=A"
    bold_row(sheet, 1)
    sheet.freeze_panes = "A2"
    fit_columns(sheet)


def _spectra(a: Dict[str, Any]) -> Iterator[Table]:
    """A row per spectrum."""
    if a["kind"] == "correlation":
        return
    pixels, index = a["pixels"], a["index"]
    columns: List[Tuple[str, Sequence[Any]]] = [("Spectrum", pixels.tolist())]
    if index is not None:
        columns += [("x (µm)", numbers(index.xs[index.ix[pixels]])), ("y (µm)", numbers(index.ys[index.iy[pixels]]))]
    elif a["called"]:
        columns.append(("Name", [cell(a["called"][pixel]) for pixel in pixels]))
    if a["kind"] == "clusters":
        columns.append(("Cluster", [int(label) if label > 0 else None for label in a["labels"]]))
    if a["kind"] == "classes":
        columns.append(("Class", [cell(a["classes"][number]) for number in a["truth"]]))
    if "scores" in a:
        columns += list(zip(a["score_names"], numbers(np.asarray(a["scores"]).T)))
    yield "Spectra", [name for name, _values in columns], zip(*(values for _name, values in columns))


def _correlations(a: Dict[str, Any]) -> Iterator[Table]:
    """A row per feature and a column for each quantity it was compared with."""
    if a["kind"] != "correlation":
        return
    first = (("Feature", [cell(name) for name in a["features"]]) if a["axis"] is None else
             ("Raman shift (cm⁻¹)", numbers(a["axis"])))
    for title, table in (("Correlation (r)", a["r"]), ("p values", a["p"]), ("q values", a["q"])):
        if table is not None:
            yield title, [first[0], *a["targets"]], ([name, *row] for name, row in zip(first[1], numbers(table)))


def _curves(a: Dict[str, Any]) -> Iterator[Table]:
    """A row per feature."""
    if a["kind"] == "pca":
        title, names, curves = "Loadings", a["score_names"], a["loadings"].T
    elif a["kind"] == "mixture":
        title, names, curves = "Pure spectra", a["score_names"], a["H"]
    elif a["kind"] == "clusters":
        title, names, curves = "Cluster means", [f"Cluster {number}" for number in range(1, len(a["means"]) + 1)], a["means"]
    elif a.get("vip_scores") is not None or a.get("feature_importance") is not None:
        title, names, curves = "Importance", ["Importance"], [a["vip_scores"] if "vip_scores" in a else a["feature_importance"]]
    else:
        return
    spectrum = a["feature_kind"] == "shift"
    first = ("Raman shift (cm⁻¹)", numbers(a["feature_axis"])) if spectrum else ("Feature", [cell(name) for name in a["names"]])
    yield title, [first[0], *names], zip(first[1], *numbers(curves))


def _checks(a: Dict[str, Any]) -> Iterator[Table]:
    """The numbers behind the figures that say how far a result can be trusted."""
    if a["kind"] == "clusters" and a["sweep"]:
        criterion = [a["criterion"]] if a["criterion"] else []
        yield "Numbers of clusters", ["Clusters", "Silhouette", *criterion], (
            [tried["k"], tried["silhouette"], *([tried["criterion"]] if criterion else [])] for tried in a["sweep"])
    if a["kind"] == "classes":
        for title, counts in (("Cross-validation", a["confusion_cv"]), ("Training", a["confusion_train"])):
            yield title, ["True class", *(f"Taken for {name}" for name in a["classes"])], (
                [cell(name), *row] for name, row in zip(a["classes"], counts))
        if "rmsecv_per_k" in a:
            yield "RMSECV", ["Latent variables", "RMSECV"], enumerate(numbers(a["rmsecv_per_k"]), 1)
        if a["permutation_null"]:
            yield "Permutations", ["Permutation", "Share of right answers"], enumerate(a["permutation_null"], 1)
