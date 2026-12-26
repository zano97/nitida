"""
Routes of the Multivariate page: the features, the methods that work on them in the
background, and what is shown of their results. The numbers are made in
``services/mva_service`` and ``core/multivariate``.

Plain ``def`` routes: FastAPI runs them in a thread, so that a large map does not stop
the rest of the program.
"""

from __future__ import annotations

import re
from importlib.util import find_spec
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.routing import APIRoute

from core.expressions import ExpressionError
from core.multivariate import MvaError, percent
from core.multivariate.clustering import run_clustering
from core.multivariate.correlation import FEWEST_VALUES, correlate_features, correlate_targets
from core.multivariate.decomposition import run_mcr, run_nmf, run_pca, run_vca
from core.multivariate.embedding import run_tsne, run_umap
from core.multivariate.feature_builder import FeatureMatrix, check_names
from core.multivariate.figures import COLOURS, draw, numbers, views_of
from core.multivariate.preprocessing import Preprocess
from core.multivariate.supervised import AS_PREPARED, by_chance, run_classifier
from models.schemas import (
    ClusteringRequest, CorrelationRequest, DecompositionRequest, EmbeddingRequest, FeatureMatrixRequest,
    FeatureMatrixSummary, MvaCorrelation, MvaJobResponse, MvaJobStatus, MvaModelSummary, MvaPoint, MvaPreprocessing,
    MvaRequest, PCARequest, PLSDARequest,
)
from services import mva_service
from services.fit_report import XLSX_MIME
from services.mva_report import PREPROCESSING, made_with, result_workbook, said
from services.mva_service import Gone, Report
from utils.ascii_json import AsciiJSON


class _Route(APIRoute):
    """What the user can change arrives as a sentence, and what is not there any more as a 404."""

    def get_route_handler(self) -> Callable:
        handler = super().get_route_handler()

        async def handle(request: Request):
            try:
                return await handler(request)
            except Gone as exc:
                raise HTTPException(404, str(exc)) from exc
            except (MvaError, ExpressionError) as exc:
                raise HTTPException(400, str(exc)) from exc
        return handle


router = APIRouter(route_class=_Route)


# ---------------------------------------------------------------------------
# The data
# ---------------------------------------------------------------------------

@router.get("/capabilities")
def get_capabilities():
    """The methods that need a library of their own."""
    return {name: find_spec(name) is not None for name in ("umap", "pymcr", "hdbscan")}


@router.get("/reference-spectrum")
def get_reference_spectrum(request: Request):
    """The mean of all spectra, to choose bands on."""
    spectra = mva_service.spectra_of(request.state.session)
    return {"shifts": spectra.shift.tolist(), "intensities": spectra.intensity.mean(axis=0).tolist()}


@router.get("/positions")
def get_positions(request: Request):
    """Where every pixel of a map is, by pixel number."""
    index = mva_service.map_index(request.state.session)
    if index is None:
        return {"x": None, "y": None}
    return {"x": index.xs[index.ix].tolist(), "y": index.ys[index.iy].tolist()}


@router.get("/values")
def get_values(request: Request, parameter: str):
    """A map parameter by pixel number, to make classes of it."""
    return {"values": numbers(mva_service.map_values(request.state.session, parameter))}


@router.post("/feature-matrix/build", response_model=FeatureMatrixSummary)
def build_feature_matrix(request: Request, body: FeatureMatrixRequest):
    session = request.state.session
    matrix_id, matrix = mva_service.build_features(session, body)
    return FeatureMatrixSummary(
        feature_matrix_id=matrix_id, n_rows=matrix.n_rows, n_cols=matrix.n_cols,
        has_xy=mva_service.map_index(session) is not None, n_left_out=len(matrix.left_out),
        left_out=mva_service.reasons(matrix.left_out), notes=matrix.notes)


# ---------------------------------------------------------------------------
# Running a method
# ---------------------------------------------------------------------------

_TITLES = {
    "pca": "PCA", "nmf": "NMF", "vca": "VCA", "mcr": "MCR-ALS", "umap": "UMAP", "tsne": "t-SNE",
    "kmeans": "k-means", "gmm": "Gaussian mixture", "agglomerative": "hierarchical", "hdbscan": "HDBSCAN",
    "spectral": "spectral", "plsda": "PLS-DA", "svm": "SVM", "random_forest": "random forest",
    "logistic_regression": "logistic regression", "knn": "nearest neighbours", "gradient_boosting": "gradient boosting",
    "correlation": "correlation",
}
_FEATURE = {"shift": "Raman shift", "band": "band", "param": "peak parameter"}


def _fact(label: str, value: str) -> Dict[str, str]:
    return {"label": label, "value": value}


def _count(number: int, what: str) -> str:
    return f"{number} {what}{'s' if number != 1 else ''}"


def _check_row_norm(matrix: FeatureMatrix, preprocessing: MvaPreprocessing) -> None:
    if matrix.feature_kind == "param" and preprocessing.row_norm != "none":
        raise MvaError("Peak parameters have different units, so they cannot be normalised together. "
                       "Choose no normalisation, and Autoscale to compare them.")


def _have_different_units(matrix: FeatureMatrix) -> bool:
    if matrix.feature_kind != "param" or matrix.n_cols == 1:
        return False
    chosen = matrix.request.peak_params
    quantities = {re.sub(r"^peak\d+_|_p\d+_p\d+$", "", name) for name in chosen.parameters}
    return len(quantities) > 1 or bool(chosen.derived)          # nobody knows the unit of a formula


def _prepared(matrix: FeatureMatrix, preprocessing: MvaPreprocessing) -> np.ndarray:
    return Preprocess(preprocessing.row_norm, preprocessing.scaling).fit_transform(matrix.X)


def _start(request: Request, body: MvaRequest, matrix_id: str, matrix: FeatureMatrix, kind: str, method: str,
           compute: Callable[[Report], Dict[str, Any]], *, source: Optional[Dict[str, Any]] = None,
           prefix: str = "", settings: Sequence[Tuple[str, Any]] = (), of_map: bool = False) -> Dict[str, str]:
    """``compute`` in the background. What is known of the rows and the features is added to its result.
    ``settings``: those that the request does not say in words. ``of_map``: it reads the map."""
    session, preprocessing = request.state.session, body.preprocessing
    index = mva_service.map_index(session)
    facts, notes = [_fact("Data", f"{matrix.n_rows} spectra, {_count(matrix.n_cols, _FEATURE[matrix.feature_kind])}")], []
    if source is None:
        _check_row_norm(matrix, preprocessing)
        steps = [PREPROCESSING[step] for step in (preprocessing.row_norm, preprocessing.scaling) if step != "none"]
        facts.append(_fact("Normalisation and scaling", ", then ".join(steps) or "none"))
        if kind != "correlation" and preprocessing.scaling == "none" and _have_different_units(matrix):
            notes.append("The parameters have different units and were not scaled: the one with the largest numbers "
                         "decides. " + ("Use parameters with the same unit, for example only heights."
                                        if kind == "mixture" else "Choose Autoscale to give all of them the same weight."))
    else:
        facts.append(_fact("Made from", f"the {source['title']} result ({', '.join(source['score_names'])})"))

    conditions = made_with(_TITLES[method], method, body, matrix, source, settings)

    def complete(report: Report) -> Dict[str, Any]:
        result = compute(report)
        artifact = {
            "pixels": matrix.pixels, "left_out": matrix.left_out, **result, "kind": kind, "title": _TITLES[method],
            "index": index, "called": session.data_metadata.get("spectrum_names"),
            "feature_axis": matrix.feature_axis, "feature_kind": matrix.feature_kind,
            "names": matrix.names, "facts": facts + result.get("facts", []), "notes": notes + result["notes"],
            "made_with": conditions,
        }
        return {**artifact, "views": views_of(artifact)}

    return {"job_id": mva_service.start_job(session, matrix_id, matrix, prefix + method, complete, of_map)}


@router.get("/status/{job_id}", response_model=MvaJobStatus)
def get_job_status(request: Request, job_id: str):
    return mva_service.job_of(request.state.session, job_id)


@router.post("/stop/{job_id}")
def stop_job(request: Request, job_id: str):
    return {"stopped": mva_service.stop_job(request.state.session, job_id)}


@router.post("/pca/run", response_model=MvaJobResponse)
def post_pca_run(request: Request, body: PCARequest):
    matrix = mva_service.features_of(request.state.session, body.feature_matrix_id)

    def compute(report: Report):
        report("Computing the components")
        result = run_pca(_prepared(matrix, body.preprocessing), body.n_components,
                         autoscaled=body.preprocessing.scaling == "autoscale")
        facts = [_fact("Explained variance", f"{percent(result['cumulative_evr'][-1], 4)} with "
                                             f"{_count(result['n_components'], 'component')}"),
                 _fact("Components that explain more than chance", f"{result['broken_stick_k']} (broken-stick rule)")]
        if result["kaiser_k"] is not None:
            facts.append(_fact("Components that explain more than one feature", f"{result['kaiser_k']} (Kaiser rule)"))
        return {**result, "facts": facts}

    return _start(request, body, body.feature_matrix_id, matrix, "pca", "pca", compute)


@router.post("/decomposition/run", response_model=MvaJobResponse)
def post_decomposition_run(request: Request, body: DecompositionRequest):
    session, title = request.state.session, _TITLES[body.method]
    matrix = mva_service.features_of(session, body.feature_matrix_id)
    if body.preprocessing.row_norm == "snv":
        raise MvaError(f"SNV makes a part of every spectrum negative, and {title} looks for amounts and spectra "
                       f"that are not. Choose another normalisation.")
    # Spectra whose features were centred or divided are no longer sums of pure spectra.
    used = {"preprocessing": body.preprocessing.model_copy(update={"scaling": "none"})}
    if body.nmf_beta_loss != "frobenius" and body.nmf_init == "nndsvd":
        used["nmf_init"] = "nndsvda"        # this loss cannot move away from an exact zero
    unscaled = body.model_copy(update=used)
    index = mva_service.map_index(session)

    def called(row: int) -> str:
        pixel = matrix.pixels[row]
        if index is None:
            return " ".join(filter(None, [f"#{pixel}", session.spectrum_name(pixel)]))
        return "({:.6g}, {:.6g})".format(*index.coords(pixel))

    def compute(report: Report):
        X = _prepared(matrix, unscaled.preprocessing)
        report(f"Looking for {body.n_components} pure spectra")
        if body.method == "nmf":
            result = run_nmf(X, body.n_components, init=unscaled.nmf_init, beta_loss=body.nmf_beta_loss,
                             max_iter=body.nmf_max_iter)
        elif body.method == "vca":
            result = run_vca(X, body.n_components)
        else:
            result = run_mcr(X, body.n_components, max_iter=body.mcr_max_iter, tolerance=body.mcr_tol_err, report=report)
        facts = [_fact("Share of the signal", ", ".join(
                    f"{name} {percent(share)}" for name, share in zip(result["score_names"], result["share"]))),
                 _fact("Not described by the components", f"{result['lof_percent']:.3g} % (lack of fit)")]
        if body.method == "vca":
            facts.append(_fact("Purest spectra", ", ".join(
                f"{name} {called(row)}" for name, row in zip(result["score_names"], result["purest_rows"]))))
        if body.preprocessing.scaling != "none":
            result["notes"].append("The scaling of the features was not used: a mixture is a sum of spectra only "
                                   "with their own intensities.")
        return {**result, "facts": facts}

    return _start(request, unscaled, body.feature_matrix_id, matrix, "mixture", body.method, compute)


@router.post("/embedding/run", response_model=MvaJobResponse)
def post_embedding_run(request: Request, body: EmbeddingRequest):
    matrix = mva_service.features_of(request.state.session, body.feature_matrix_id)

    def compute(report: Report):
        X = _prepared(matrix, body.preprocessing)
        if body.method == "umap":
            return run_umap(X, n_neighbors=body.umap_n_neighbors, min_dist=body.umap_min_dist,
                            n_components=body.n_components, report=report)
        report("t-SNE is running")
        return run_tsne(X, perplexity=body.tsne_perplexity, init=body.tsne_init, n_components=body.n_components)

    return _start(request, body, body.feature_matrix_id, matrix, "embedding", body.method, compute)


@router.post("/clustering/run", response_model=MvaJobResponse)
def post_clustering_run(request: Request, body: ClusteringRequest):
    matrix_id, matrix, source = mva_service.source_of(request.state.session, body)

    def compute(report: Report):
        report("Grouping the spectra")
        X = source["scores"] if source else _prepared(matrix, body.preprocessing)
        result = run_clustering(
            X, body.algorithm, k=body.k, sweep=(body.k_min, body.k_max) if body.k_sweep_enabled else None,
            covariance=body.gmm_covariance_type, linkage=body.agglomerative_linkage,
            min_cluster_size=body.hdbscan_min_cluster_size, min_samples=body.hdbscan_min_samples,
            metric=body.hdbscan_metric, report=report)
        labels, quality = result["labels"], result["metrics"]["silhouette"]
        facts = [*result["facts"],
                 _fact("Clusters", ", ".join(f"{number}: {size} spectra" if number == 1 else f"{number}: {size}"
                                             for number, size in enumerate(result["sizes"], 1)))]
        if (alone := int(np.sum(labels < 0))):
            facts.append(_fact("Not assigned", f"{alone} spectra ({percent(alone / len(labels))})"))
        if quality is not None:
            facts.append(_fact("Silhouette", f"{quality:z.2f} (1: clusters far apart, 0: touching each other)"))
        if source:
            result.update(scores=source["scores"], score_names=source["score_names"])
        return {**result, "facts": facts,
                "means": np.array([matrix.X[labels == number].mean(axis=0) for number in range(1, labels.max() + 1)]),
                "overall_mean": matrix.X.mean(axis=0), "overall_deviation": matrix.X.std(axis=0)}

    return _start(request, body, matrix_id, matrix, "clusters", body.algorithm, compute, source=source, prefix="cluster_")


@router.post("/plsda/run", response_model=MvaJobResponse)
def post_plsda_run(request: Request, body: PLSDARequest):
    """PLS-DA and the other classifiers."""
    session = request.state.session
    matrix = mva_service.features_of(session, body.feature_matrix_id)
    names = [group.name.strip() for group in body.classes]
    rows, truth, unused = mva_service.class_rows(session, matrix, names, [group.row_ids for group in body.classes])
    params = {} if body.method == "plsda" else getattr(body, body.method).model_dump()

    def compute(report: Report):
        result = run_classifier(
            matrix.X[rows], truth, names, body.method, row_norm=body.preprocessing.row_norm,
            scaling=body.preprocessing.scaling, n_components=body.n_components, params=params, folds=body.cv_folds,
            repeats=body.cv_repeats, permutations=body.permutation_test, report=report)
        largest = names[int(np.argmax(result["sizes"]))]
        times = f", repeated {body.cv_repeats} times" if body.cv_repeats > 1 else ""
        facts = [
            _fact("Classes", ", ".join(f"{name}: {size}" for name, size in zip(names, result["sizes"]))),
            _fact("Right for spectra it had not seen",
                  f"{percent(result['cv_accuracy'])} ({body.cv_folds} folds{times})"),
            _fact(f"Right by always answering '{largest}'", percent(result['largest_share'])),
            _fact("Right for the spectra it learned from", percent(result['train_accuracy'])),
        ]
        if result["permutation_p_value"] is not None:
            facts.append(_fact("Permutation test", f"p = {result['permutation_p_value']:.2g} "
                                                   f"({body.permutation_test} times with the classes shuffled)"))
        if body.method == "plsda":
            best = int(np.argmin(result["rmsecv_per_k"])) + 1
            facts.append(_fact("Smallest error", f"with {_count(best, 'latent variable')}"))
        notes = result["notes"]
        if (p := by_chance(result)) > 0.05:
            notes.append(f"With these {len(truth)} spectra it is not clearly better than always answering '{largest}' (p = {p:.2g}).")
        if unused:
            notes.append(f"{unused} of the chosen spectra have no features and were not used.")
        if mva_service.map_index(session) is not None:
            notes.append("Neighbouring pixels are often alike. On another sample the share of right answers can be lower.")
        return {**result, "facts": facts, "pixels": matrix.pixels[rows], "truth": truth,
                "colours": [group.color or COLOURS[number % len(COLOURS)] for number, group in enumerate(body.classes)]}

    settings = [] if body.method in AS_PREPARED else [
        ("Before the classifier", "every feature centred, then all of them divided by one number, the standard deviation "
                                  "of the table (both from the spectra it learns from)")]
    return _start(request, body, body.feature_matrix_id, matrix, "classes", body.method, compute, settings=settings)


@router.post("/correlation/run", response_model=MvaJobResponse)
def post_correlation_run(request: Request, body: CorrelationRequest):
    """The features against quantities of the map, or against each other."""
    session = request.state.session
    matrix_id, matrix, source = mva_service.source_of(session, body)
    names = [target.name.strip() or target.value for target in body.targets]
    check_names(names)
    # The scaling of a feature changes no correlation; what is done to every spectrum does.
    unscaled = body.model_copy(update={"preprocessing": body.preprocessing.model_copy(update={"scaling": "none"})})

    def compute(report: Report):
        report("Comparing the features")
        features, called = (source["scores"], source["score_names"]) if source else (
            _prepared(matrix, unscaled.preprocessing), matrix.names)
        notes = []
        if names:
            notes += mva_service.map_notes(session)
            targets = np.column_stack([mva_service.map_values(session, target.value)[matrix.pixels] for target in body.targets])
            r, p, q, used = correlate_targets(features, targets, names, body.method, report)
            few = [name for name, count in zip(names, used) if count < FEWEST_VALUES]
            if few:
                listed = ", ".join(few) if len(few) <= 6 else f"{', '.join(few[:5])} and {len(few) - 5} more"
                notes.append(f"Not compared, because fewer than {FEWEST_VALUES} of these pixels have a value: {listed}.")
        else:
            r, p, q = correlate_features(features, body.method, report)
            used = [len(features)] * len(called)
        if mva_service.map_index(session) is not None:
            notes.append("Neighbouring pixels are often alike, so the p values look better than they are.")
        return {"features": called, "axis": matrix.feature_axis if matrix.feature_kind == "shift" and not source else None,
                "targets": names or called, "r": r, "p": p, "q": q if body.fdr_correction == "bh" else None, "used": used,
                "facts": [_fact("Method", said(body.method))], "notes": notes}

    formulas = session.custom_parameter_expressions
    compared = [(f"Compared with {name}", formulas.get(target.value, target.value)) for name, target in zip(names, body.targets)]
    return _start(request, unscaled, matrix_id, matrix, "correlation", "correlation", compute, source=source,
                  settings=compared or [("Compared with", "each other")], of_map=bool(names))


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

@router.get("/model/{model_id}", response_model=MvaModelSummary)
def get_model(request: Request, model_id: str):
    artifact = mva_service.model_of(request.state.session, model_id)["artifact"]
    return {name: artifact[name] for name in MvaModelSummary.model_fields}


@router.get("/correlation/{model_id}", response_model=MvaCorrelation)
def get_correlation(request: Request, model_id: str):
    a = mva_service.model_of(request.state.session, model_id)["artifact"]
    if a["kind"] != "correlation":
        raise Gone("This result has no correlations.")
    return {"feature_names": a["features"], "target_names": a["targets"], "n": a["used"],
            **{name: None if a[key] is None else numbers(a[key]) for name, key in (
                ("feature_axis", "axis"), ("correlation", "r"), ("p_values", "p"), ("q_values", "q"))}}


@router.get("/figure/{model_id}")
def get_figure(request: Request, model_id: str, view: str):
    figure = draw(mva_service.model_of(request.state.session, model_id)["artifact"], view)
    if figure is None:
        raise Gone("This result has no such figure.")
    return AsciiJSON(figure.to_dict())


@router.post("/model/{model_id}/export")
def export_model(request: Request, model_id: str):
    """The numbers of a result as an Excel workbook."""
    session = request.state.session
    artifact = mva_service.model_of(session, model_id)["artifact"]
    name = f"nitida_{artifact['title'].replace(' ', '_')}.xlsx"
    return Response(result_workbook(artifact, session.data_name, str(request.app.version)), media_type=XLSX_MIME,
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


@router.get("/model/{model_id}/pixel/{pixel}", response_model=MvaPoint)
def get_pixel(request: Request, model_id: str, pixel: int):
    """The spectrum of a pixel, and what the method made of it."""
    session = request.state.session
    artifact = mva_service.model_of(session, model_id)["artifact"]
    shift, intensity = mva_service.spectrum_of(session, pixel)
    values: List[Dict[str, Any]] = []
    left_out = None
    row = np.flatnonzero(artifact["pixels"] == pixel)
    if not len(row):
        left_out = artifact["left_out"].get(pixel, "it is in none of the classes")
    elif artifact["kind"] == "clusters":
        number = int(artifact["labels"][row[0]])
        values.append({"name": "Cluster", "value": str(number) if number > 0 else "not assigned"})
    else:
        if artifact["kind"] == "classes":
            values.append({"name": "Class", "value": artifact["classes"][artifact["truth"][row[0]]]})
        if "scores" in artifact:
            values += [{"name": name, "value": float(value)}
                       for name, value in zip(artifact["score_names"], artifact["scores"][row[0]])]
    return {"shifts": shift.tolist(), "intensities": intensity.tolist(), "values": values, "left_out": left_out}
