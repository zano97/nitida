"""Multivariate analysis API routes.

Endpoints are grouped by concern:
  - GET  /capabilities                — what optional deps are installed
  - POST /feature-matrix/build        — build X from current spectra
  - GET  /reference-spectrum          — mean/median/pixel spectrum for drawing
  - POST /pca/run, /decomposition/run,
         /embedding/run, /clustering/run,
         /plsda/run                   — async jobs (job_id)
  - POST /correlation/compute         — sync
  - GET  /status/{job_id}             — poll a job
  - GET  /models                      — list active models in session
  - DELETE /models/{id}               — free memory
  - GET  /arrays/{id}/{name}          — binary/json array export for big plots
  - GET  /figure/{id}?view=...        — server-rendered Plotly JSON for small plots

Heavy jobs run in a background thread (sklearn releases the GIL for BLAS
ops, so threads are sufficient and match the existing map-analysis pattern).
"""

from __future__ import annotations

import hashlib
import json
import threading
import uuid
from typing import Any, Dict, List, Optional

import numpy as np
import plotly.graph_objects as go
from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import JSONResponse

from models.schemas import (
    MvaCapabilitiesResponse,
    FeatureMatrixRequest,
    FeatureMatrixSummary,
    PCARequest,
    DecompositionRequest,
    EmbeddingRequest,
    ClusteringRequest,
    CorrelationRequest,
    PLSDARequest,
    MvaJobResponse,
    MvaJobStatus,
    MvaModelSummary,
    ReferenceSpectrumResponse,
    MvaPreprocessing,
)

from core.multivariate import (
    capabilities as mva_capabilities,
    OptionalDependencyMissing,
    build_full_spectra,
    build_bands_uniform,
    build_bands_custom,
    build_bands_keypoints,
    build_peak_params,
    run_pca,
    run_nmf,
    run_vca,
    run_mcr_als,
    run_umap,
    run_tsne,
    run_kmeans,
    run_gmm,
    run_agglomerative,
    run_hdbscan,
    run_spectral,
    sweep_k,
    run_plsda,
    run_classifier,
    hotelling_t2,
    q_residuals,
    kaiser_k,
    broken_stick_k,
    expression_is_safe,
)
from core.multivariate.preprocessing import apply_preprocessing, validate_for_method
from services.mva_service import build_mva_spectra_view, data_mode_of


router = APIRouter()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sess(request: Request):
    return request.state.session


def _hash(obj: Any) -> str:
    return hashlib.sha1(
        json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()


def _get_feature_matrix(session, fm_id: str):
    fm = session.mva_feature_matrices.get(fm_id)
    if fm is None:
        raise HTTPException(404, f"Feature matrix '{fm_id}' not found or has been invalidated.")
    return fm


def _get_model_entry(session, model_id: str):
    entry = session.get_mva_registry().get(model_id)
    if entry is None:
        raise HTTPException(404, f"Model '{model_id}' not found or has been invalidated.")
    return entry


def _apply_pre_for_method(X: np.ndarray, pre: MvaPreprocessing, method: str) -> np.ndarray:
    warnings = validate_for_method(method, pre.scaling, pre.row_norm)
    needs_nonneg = method in {"nmf", "vca", "mcr"}
    effective_scaling = pre.scaling
    effective_enforce_nonneg = pre.enforce_nonneg
    if warnings and needs_nonneg:
        # Don't fail — gracefully coerce to a valid pipeline so the user
        # actually gets a result. The frontend hint already nudges them to
        # "none" but if they forgot, we do it on their behalf here.
        effective_scaling = "none"
        effective_enforce_nonneg = True
    X_t, _ = apply_preprocessing(
        X,
        scaling=effective_scaling,
        row_norm=pre.row_norm,
        nan_policy=pre.nan_policy,
        enforce_nonneg=effective_enforce_nonneg or needs_nonneg,
    )
    return X_t


def _job_update(session, job_id: str, **fields):
    job = session.mva_jobs.setdefault(job_id, {"status": "pending", "progress": 0.0})
    job.update(fields)


def _spawn_job(session, target, *args, **kwargs) -> str:
    job_id = str(uuid.uuid4())
    session.mva_jobs[job_id] = {
        "status": "running",
        "progress": 0.0,
        "message": "Queued",
        "result": None,
        "error": None,
    }

    def _runner():
        try:
            res = target(job_id, *args, **kwargs)
            _job_update(session, job_id, status="completed", progress=1.0, result=res)
        except OptionalDependencyMissing as dep:
            _job_update(session, job_id, status="error", error=str(dep))
        except Exception as exc:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            _job_update(session, job_id, status="error", error=str(exc))

    threading.Thread(target=_runner, daemon=True).start()
    return job_id


# ---------------------------------------------------------------------------
# Capabilities + reference spectrum
# ---------------------------------------------------------------------------


@router.get("/capabilities", response_model=MvaCapabilitiesResponse)
async def get_capabilities():
    return MvaCapabilitiesResponse(**mva_capabilities())


@router.get("/reference-spectrum", response_model=ReferenceSpectrumResponse)
async def get_reference_spectrum(request: Request, kind: str = "mean", index: Optional[int] = None):
    session = _sess(request)
    view = build_mva_spectra_view(session)
    if kind == "median":
        spec = np.nanmedian(view.spectra, axis=0)
    elif kind == "pixel":
        if index is None or index < 0 or index >= len(view.spectra):
            raise HTTPException(400, "Invalid pixel index.")
        spec = view.spectra[int(index)]
    else:
        spec = np.nanmean(view.spectra, axis=0)
    return ReferenceSpectrumResponse(
        shifts=view.common_shifts.tolist(),
        intensities=np.nan_to_num(spec, nan=0.0).astype(float).tolist(),
        kind=kind,
    )


# ---------------------------------------------------------------------------
# Feature matrix
# ---------------------------------------------------------------------------


@router.post("/feature-matrix/build", response_model=FeatureMatrixSummary)
async def build_feature_matrix(request: Request, body: FeatureMatrixRequest):
    session = _sess(request)
    if session.data is None:
        raise HTTPException(400, "No dataset is loaded.")

    view = build_mva_spectra_view(session)

    if body.mode == "full_spectra":
        fm = build_full_spectra(view)
    elif body.mode == "bands":
        if body.bands is None:
            raise HTTPException(400, "Missing 'bands' options.")
        b = body.bands
        if b.submode == "uniform":
            if not all(v is not None for v in (b.uniform_start, b.uniform_stop, b.uniform_width)):
                raise HTTPException(400, "Uniform bins require start, stop, and width.")
            fm = build_bands_uniform(
                view, float(b.uniform_start), float(b.uniform_stop), float(b.uniform_width),
                aggregator=b.aggregator,
            )
        elif b.submode == "custom":
            if not b.custom:
                raise HTTPException(400, "At least one custom bin is required.")
            fm = build_bands_custom(
                view,
                [{"id": r.id, "min": r.min, "max": r.max, "name": r.name} for r in b.custom],
                aggregator=b.aggregator,
            )
        elif b.submode == "keypoints":
            if not b.keypoints:
                raise HTTPException(400, "At least one keypoint is required.")
            fm = build_bands_keypoints(
                view,
                [{"shift": kp.shift, "tolerance": kp.tolerance} for kp in b.keypoints],
                aggregator=b.aggregator,
            )
        else:
            raise HTTPException(400, f"Unknown bands submode: {b.submode!r}")
    elif body.mode == "peak_params":
        if body.peak_params is None or not body.peak_params.parameters:
            raise HTTPException(400, "Select at least one peak parameter.")
        if not session.map_results:
            raise HTTPException(
                400,
                "Peak-parameter features require map fit results. Run Map Analysis first.",
            )
        # Validate derived expressions against the subset of parameters
        if body.peak_params.derived:
            allowed = set(body.peak_params.parameters) | set(session.map_results.keys())
            for d in body.peak_params.derived:
                if not expression_is_safe(d.expression, allowed):
                    raise HTTPException(400, f"Unsafe or invalid expression for '{d.name}'.")
        fm = build_peak_params(
            session.map_results,
            body.peak_params.parameters,
            derived=[d.model_dump() for d in (body.peak_params.derived or [])],
        )
    else:
        raise HTTPException(400, f"Unknown feature mode: {body.mode!r}")

    # Remember the parent signature for cascading invalidation.
    fm._preprocess_signature = view.preprocess_signature  # type: ignore[attr-defined]
    fm_id = str(uuid.uuid4())
    session.mva_feature_matrices[fm_id] = fm

    feature_axis = (
        fm.feature_axis.tolist()
        if fm.feature_kind != "param"
        else [str(x) for x in list(fm.feature_axis)]
    )
    has_xy = fm.xy is not None

    return FeatureMatrixSummary(
        feature_matrix_id=fm_id,
        signature=fm.signature,
        n_rows=int(fm.X.shape[0]),
        n_cols=int(fm.X.shape[1]),
        nan_row_count=int(np.sum(~fm.row_mask)),
        feature_axis=feature_axis,
        feature_kind=fm.feature_kind,
        preprocess_signature=view.preprocess_signature,
        data_mode=data_mode_of(session),
        has_xy=has_xy,
    )


# ---------------------------------------------------------------------------
# Job helpers (status, result, models)
# ---------------------------------------------------------------------------


@router.get("/status/{job_id}", response_model=MvaJobStatus)
async def get_job_status(request: Request, job_id: str):
    session = _sess(request)
    job = session.mva_jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "Job not found.")
    return MvaJobStatus(job_id=job_id, **job)


@router.get("/models", response_model=List[MvaModelSummary])
async def list_models(request: Request):
    session = _sess(request)
    return [MvaModelSummary(**e) for e in session.get_mva_registry().list()]


@router.delete("/models/{model_id}")
async def delete_model(request: Request, model_id: str):
    session = _sess(request)
    if not session.get_mva_registry().delete(model_id):
        raise HTTPException(404, "Model not found.")
    return {"ok": True}


# ---------------------------------------------------------------------------
# PCA
# ---------------------------------------------------------------------------


def _register_artifact(session, method: str, fm_sig: str, model_sig: str, artifact: Dict[str, Any]) -> Optional[str]:
    live = fm_sig in {fm.signature for fm in session.mva_feature_matrices.values()}
    return session.get_mva_registry().put(
        method=method,
        feature_matrix_sig=fm_sig,
        model_sig=model_sig,
        artifact=artifact,
        feature_matrix_is_live=live,
    )


@router.post("/pca/run", response_model=MvaJobResponse)
async def post_pca_run(request: Request, body: PCARequest):
    session = _sess(request)
    fm = _get_feature_matrix(session, body.feature_matrix_id)

    def _task(job_id: str):
        _job_update(session, job_id, status="running", progress=0.1, message="Preprocessing")
        X = _apply_pre_for_method(fm.X, body.preprocessing, method="pca")
        _job_update(session, job_id, progress=0.4, message="Fitting PCA")
        res = run_pca(X, body.n_components, body.svd_solver, body.random_state)
        # Diagnostics
        res["hotelling_t2"] = hotelling_t2(res["scores"], res["singular_values"]).astype(np.float32)
        res["q_residuals"] = q_residuals(
            X - res["mean"], res["scores"], res["loadings"]
        ).astype(np.float32)
        res["kaiser_k"] = kaiser_k(res["explained_variance"])
        res["broken_stick_k"] = broken_stick_k(res["explained_variance"])
        # Persist row_ids & xy for spatial maps
        res["row_ids"] = fm.row_ids.astype(np.int64)
        res["xy"] = fm.xy.astype(np.float32) if fm.xy is not None else None
        res["feature_axis"] = fm.feature_axis
        res["feature_kind"] = fm.feature_kind
        res["preprocessing"] = body.preprocessing.model_dump()
        _job_update(session, job_id, progress=0.9, message="Saving")
        model_id = _register_artifact(
            session, "pca", fm.signature,
            _hash([fm.signature, body.model_dump()]), res,
        )
        if model_id is None:
            raise RuntimeError("Feature matrix was invalidated before PCA completed.")
        return {"model_id": model_id, "method": "pca",
                "n_components": res["n_components"],
                "explained_variance_ratio": res["explained_variance_ratio"].tolist(),
                "cumulative_evr": res["cumulative_evr"].tolist(),
                "kaiser_k": res["kaiser_k"],
                "broken_stick_k": res["broken_stick_k"]}

    job_id = _spawn_job(session, _task)
    return MvaJobResponse(job_id=job_id)


# ---------------------------------------------------------------------------
# NMF / VCA / MCR dispatcher
# ---------------------------------------------------------------------------


@router.post("/decomposition/run", response_model=MvaJobResponse)
async def post_decomposition_run(request: Request, body: DecompositionRequest):
    session = _sess(request)
    fm = _get_feature_matrix(session, body.feature_matrix_id)

    if body.method not in {"nmf", "vca", "mcr"}:
        raise HTTPException(400, f"Unknown decomposition method: {body.method!r}")

    def _task(job_id: str):
        _job_update(session, job_id, status="running", progress=0.1, message="Preprocessing")
        X = _apply_pre_for_method(fm.X, body.preprocessing, method=body.method)
        if body.method == "nmf":
            _job_update(session, job_id, progress=0.4, message="Running NMF")
            res = run_nmf(
                X, body.n_components,
                init=body.nmf_init, solver=body.nmf_solver,
                beta_loss=body.nmf_beta_loss, max_iter=body.nmf_max_iter,
                alpha_W=body.nmf_alpha_W, alpha_H=body.nmf_alpha_H,
                l1_ratio=body.nmf_l1_ratio, random_state=body.random_state,
            )
        elif body.method == "vca":
            _job_update(session, job_id, progress=0.4, message="Running VCA")
            res = run_vca(X, body.n_components, snr_input=body.vca_snr_input)
        else:
            _job_update(session, job_id, progress=0.4, message="Running MCR-ALS")
            res = run_mcr_als(X, body.n_components,
                              max_iter=body.mcr_max_iter, tol_err=body.mcr_tol_err)

        res["row_ids"] = fm.row_ids.astype(np.int64)
        res["xy"] = fm.xy.astype(np.float32) if fm.xy is not None else None
        res["feature_axis"] = fm.feature_axis
        res["feature_kind"] = fm.feature_kind
        res["preprocessing"] = body.preprocessing.model_dump()

        _job_update(session, job_id, progress=0.95, message="Saving")
        model_id = _register_artifact(
            session, body.method, fm.signature,
            _hash([fm.signature, body.model_dump()]), res,
        )
        if model_id is None:
            raise RuntimeError("Feature matrix was invalidated.")
        summary = {"model_id": model_id, "method": body.method,
                   "n_components": int(res.get("n_components", body.n_components))}
        if body.method == "nmf":
            summary["reconstruction_error"] = res["reconstruction_error"]
        if body.method == "mcr":
            summary["lof_percent"] = res["lof_percent"]
        if body.method == "vca":
            summary["snr_db"] = res["snr_db"]
        return summary

    job_id = _spawn_job(session, _task)
    return MvaJobResponse(job_id=job_id)


# ---------------------------------------------------------------------------
# UMAP / t-SNE
# ---------------------------------------------------------------------------


@router.post("/embedding/run", response_model=MvaJobResponse)
async def post_embedding_run(request: Request, body: EmbeddingRequest):
    session = _sess(request)
    fm = _get_feature_matrix(session, body.feature_matrix_id)

    def _task(job_id: str):
        _job_update(session, job_id, status="running", progress=0.1, message="Preprocessing")
        X = _apply_pre_for_method(fm.X, body.preprocessing, method=body.method)
        _job_update(session, job_id, progress=0.4, message=f"Running {body.method.upper()}")
        if body.method == "umap":
            # IMPORTANT: do NOT forward `body.random_state` to UMAP. Passing
            # any non-None seed causes UMAP to silently override n_jobs → 1
            # for reproducibility, which disables pynndescent's parallelism
            # and makes UMAP 10–20× slower. Interactive users overwhelmingly
            # prefer a fast (non-deterministic) UMAP. If strict reproducibility
            # is ever needed, expose it as a dedicated "deterministic" flag
            # and forward the seed only when that flag is explicitly on.
            res = run_umap(
                X, n_neighbors=body.umap_n_neighbors, min_dist=body.umap_min_dist,
                metric=body.umap_metric, n_components=body.umap_n_components,
                random_state=None,
                pca_preprocess=body.pca_preprocess, n_pcs=body.n_pcs,
            )
        elif body.method == "tsne":
            res = run_tsne(
                X, perplexity=body.tsne_perplexity,
                learning_rate=body.tsne_learning_rate,
                init=body.tsne_init, n_components=body.tsne_n_components,
                random_state=body.random_state,
                pca_preprocess=body.pca_preprocess, n_pcs=body.n_pcs,
            )
        else:
            raise HTTPException(400, f"Unknown embedding method: {body.method!r}")

        res["row_ids"] = fm.row_ids.astype(np.int64)
        res["xy"] = fm.xy.astype(np.float32) if fm.xy is not None else None
        res["preprocessing"] = body.preprocessing.model_dump()

        _job_update(session, job_id, progress=0.95, message="Saving")
        model_id = _register_artifact(
            session, body.method, fm.signature,
            _hash([fm.signature, body.model_dump()]), res,
        )
        if model_id is None:
            raise RuntimeError("Feature matrix was invalidated.")
        return {"model_id": model_id, "method": body.method,
                "n_components": int(res.get("n_components", 2))}

    job_id = _spawn_job(session, _task)
    return MvaJobResponse(job_id=job_id)


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------


def _cluster_source_X(session, body: ClusteringRequest, fm) -> np.ndarray:
    """Resolve the X used for clustering based on source_kind.

    When the user picks a non-X source, we don't trust their label blindly —
    different models carry different arrays (PCA -> 'scores', NMF -> 'W',
    UMAP/t-SNE -> 'embedding'). We just look for the first array that makes
    sense on the artifact.
    """
    if body.source_kind == "X":
        X = _apply_pre_for_method(fm.X, body.preprocessing, method="kmeans")
        return X
    if body.source_kind in {"pca", "umap", "tsne"}:
        if not body.source_model_id:
            raise HTTPException(400, f"source_model_id is required for source_kind={body.source_kind!r}.")
        entry = _get_model_entry(session, body.source_model_id)
        artifact = entry["artifact"]
        Z = None
        for key in ("embedding", "scores", "W"):
            if key in artifact:
                Z = np.asarray(artifact[key], dtype=np.float32)
                break
        if Z is None:
            raise HTTPException(
                400,
                "Source model has no embedding/scores array to cluster on.",
            )
        if body.n_dims and body.n_dims < Z.shape[1]:
            Z = Z[:, : body.n_dims]
        return Z
    raise HTTPException(400, f"Unknown source_kind: {body.source_kind!r}")


@router.post("/clustering/run", response_model=MvaJobResponse)
async def post_clustering_run(request: Request, body: ClusteringRequest):
    session = _sess(request)
    fm = _get_feature_matrix(session, body.feature_matrix_id)

    def _task(job_id: str):
        _job_update(session, job_id, status="running", progress=0.1, message="Preparing X")
        X = _cluster_source_X(session, body, fm)
        algo = body.algorithm
        params = {}
        if algo == "kmeans":
            params = {"random_state": body.random_state, "n_init": body.kmeans_n_init}
        elif algo == "gmm":
            params = {"covariance_type": body.gmm_covariance_type, "random_state": body.random_state}
        elif algo == "agglomerative":
            params = {"linkage": body.agglomerative_linkage, "metric": body.agglomerative_metric}
        elif algo == "hdbscan":
            params = {
                "min_cluster_size": body.hdbscan_min_cluster_size,
                "min_samples": body.hdbscan_min_samples,
                "metric": body.hdbscan_metric,
            }
        elif algo == "spectral":
            params = {
                "affinity": body.spectral_affinity,
                "n_neighbors": body.spectral_n_neighbors,
                "random_state": body.random_state,
            }
        else:
            raise HTTPException(400, f"Unknown clustering algorithm: {algo!r}")

        sweep = None
        if body.k_sweep_enabled and algo in {"kmeans", "gmm", "agglomerative", "spectral"}:
            _job_update(session, job_id, progress=0.4, message="Sweeping k")
            sweep = sweep_k(X, algo, body.k_min, body.k_max, **params)

        _job_update(session, job_id, progress=0.7, message=f"Running {algo}")
        if algo == "kmeans":
            res = run_kmeans(X, body.k or 3, **params)
        elif algo == "gmm":
            res = run_gmm(X, body.k or 3, **params)
        elif algo == "agglomerative":
            res = run_agglomerative(X, body.k or 3, **params)
        elif algo == "hdbscan":
            res = run_hdbscan(X, **params)
        else:  # spectral
            res = run_spectral(X, body.k or 3, **params)

        res["sweep"] = sweep
        res["row_ids"] = fm.row_ids.astype(np.int64)
        res["xy"] = fm.xy.astype(np.float32) if fm.xy is not None else None
        res["preprocessing"] = body.preprocessing.model_dump()
        res["source_kind"] = body.source_kind
        res["source_model_id"] = body.source_model_id

        # Persist a copy of the source-model coordinates (scores or embedding)
        # so the /figure view "source_scatter" can render them coloured by the
        # cluster labels — lets the user see *how* the clusters sit in the
        # reduced space, not just where they are geographically.
        if body.source_kind != "X" and body.source_model_id:
            src_entry = session.get_mva_registry().get(body.source_model_id)
            if src_entry is not None:
                src_art = src_entry["artifact"]
                if "scores" in src_art:
                    res["source_scores"] = np.asarray(src_art["scores"], dtype=np.float32)
                    res["source_kind_label"] = "PC"
                    ev = src_art.get("explained_variance_ratio")
                    if ev is not None:
                        res["source_evr"] = np.asarray(ev, dtype=np.float32)
                elif "embedding" in src_art:
                    res["source_scores"] = np.asarray(src_art["embedding"], dtype=np.float32)
                    res["source_kind_label"] = (src_art.get("method") or "DIM").upper() + "-"
                elif "W" in src_art:
                    res["source_scores"] = np.asarray(src_art["W"], dtype=np.float32)
                    res["source_kind_label"] = "C"
        elif body.source_kind == "X":
            # For direct-on-X clustering there's no reduced space; we still
            # want a 2D view, so do a tiny PCA on the labels axis just for
            # visualization. Keep it cheap — randomized SVD, only 2 comps.
            try:
                from sklearn.decomposition import PCA as _PCA
                proj = _PCA(n_components=2, svd_solver="randomized",
                            random_state=body.random_state).fit_transform(X)
                res["source_scores"] = proj.astype(np.float32)
                res["source_kind_label"] = "PC"
            except Exception:
                pass

        _job_update(session, job_id, progress=0.95, message="Saving")
        model_id = _register_artifact(
            session, f"cluster_{algo}", fm.signature,
            _hash([fm.signature, body.model_dump()]), res,
        )
        if model_id is None:
            raise RuntimeError("Feature matrix was invalidated.")
        return {"model_id": model_id, "method": f"cluster_{algo}",
                "metrics": res.get("metrics"),
                "noise_fraction": res.get("noise_fraction", None),
                "n_clusters": int(len(set(res["labels"].tolist())) - (1 if -1 in res["labels"].tolist() else 0))}

    job_id = _spawn_job(session, _task)
    return MvaJobResponse(job_id=job_id)


# ---------------------------------------------------------------------------
# Correlation (sync)
# ---------------------------------------------------------------------------


def _finite_matrix(a) -> list:
    """Matrix → nested lists with NaN/±Inf replaced by None.

    Correlations on map-fit parameters routinely produce NaN (e.g. a constant
    parameter makes Pearson's r undefined). Starlette's JSONResponse uses
    json.dumps(allow_nan=False), so a single NaN made the whole request 500
    AFTER the computation succeeded — the UI spinner finished and no result
    ever appeared. None serialises to null: the heatmap shows a gap and the
    top-correlations table already skips non-finite entries.
    """
    arr = np.asarray(a, dtype=np.float64)
    out = arr.astype(object)
    out[~np.isfinite(arr)] = None
    return out.tolist()


@router.post("/correlation/compute")
async def post_correlation(request: Request, body: CorrelationRequest):
    session = _sess(request)
    fm = _get_feature_matrix(session, body.feature_matrix_id)
    X_source = _apply_pre_for_method(fm.X, body.preprocessing, method="pca")

    if body.feature_source_kind == "pca":
        if not body.feature_source_model_id:
            raise HTTPException(400, "feature_source_model_id required for reduction-model source.")
        entry = _get_model_entry(session, body.feature_source_model_id)
        src_art = entry["artifact"]
        # Be tolerant to the actual method: any reduction model carries
        # `scores` (PCA), `W` (NMF), or `embedding` (UMAP/t-SNE) — use
        # whichever is present.
        src_method = entry.get("method", "pca")
        if "scores" in src_art:
            X_source = np.asarray(src_art["scores"], dtype=np.float32)
            prefix = "PC"
        elif "W" in src_art:
            X_source = np.asarray(src_art["W"], dtype=np.float32)
            prefix = "C"
        elif "embedding" in src_art:
            X_source = np.asarray(src_art["embedding"], dtype=np.float32)
            prefix = (src_method or "D").upper().replace("_ALS", "") + "-"
        else:
            raise HTTPException(400, "Source model has no scores/embedding/W to correlate on.")
        feature_names = [f"{prefix}{i+1}" for i in range(X_source.shape[1])]
    elif body.feature_source_kind == "X_subset":
        # Use supplied cols (either indices or column names)
        axis = fm.feature_axis
        if body.feature_cols:
            if all(isinstance(c, int) for c in body.feature_cols):
                idx = list(body.feature_cols)
            else:
                mapping = {str(v): i for i, v in enumerate(axis)}
                idx = [mapping[str(c)] for c in body.feature_cols if str(c) in mapping]
            X_source = X_source[:, idx]
            feature_names = [str(axis[i]) for i in idx]
        else:
            feature_names = [str(v) for v in axis]
    else:
        feature_names = [str(v) for v in fm.feature_axis]

    # Build target vectors
    import asteval as _ast
    symtable: Dict[str, Any] = {}
    # Make every parameter name available if peak_params mode
    for i, name in enumerate(feature_names):
        symtable[str(name)] = X_source[:, i]
    if session.map_results:
        for k, v in session.map_results.items():
            try:
                symtable.setdefault(str(k), np.asarray(v, dtype=np.float64))
            except Exception:
                pass
    # Math constants
    for name, val in {
        "pi": np.pi, "e": np.e, "sqrt": np.sqrt, "log": np.log,
        "log10": np.log10, "exp": np.exp, "abs": np.abs, "min": np.minimum,
        "max": np.maximum, "pow": np.power, "sin": np.sin, "cos": np.cos,
    }.items():
        symtable[name] = val
    aev = _ast.Interpreter(usersyms=symtable, minimal=True)

    target_names: List[str] = []
    target_arrays: List[np.ndarray] = []
    for t in body.targets:
        if t.kind == "raw_column":
            if t.value not in symtable:
                raise HTTPException(400, f"Unknown target column: {t.value!r}")
            arr = np.asarray(symtable[t.value], dtype=np.float64)
        else:
            if not expression_is_safe(t.value, symtable.keys()):
                raise HTTPException(400, f"Unsafe target expression: {t.name}")
            arr = np.asarray(aev(t.value), dtype=np.float64)
            if aev.error:
                msgs = "; ".join(e.get_error()[1] for e in aev.error)
                raise HTTPException(400, f"Target '{t.name}' failed: {msgs}")
            aev.error = []
        if arr.shape[0] != X_source.shape[0]:
            raise HTTPException(400, f"Target '{t.name}' length mismatch ({arr.shape[0]} vs {X_source.shape[0]}).")
        target_names.append(t.name)
        target_arrays.append(arr)

    if not target_arrays:
        # No explicit targets: compute full feature-feature correlation.
        from scipy.stats import pearsonr, spearmanr, kendalltau
        n_feat = X_source.shape[1]
        corr = np.zeros((n_feat, n_feat), dtype=np.float32)
        pval = np.ones_like(corr)
        for i in range(n_feat):
            for j in range(n_feat):
                if i == j:
                    corr[i, j] = 1.0
                    pval[i, j] = 0.0
                    continue
                a, b = X_source[:, i], X_source[:, j]
                ok = np.isfinite(a) & np.isfinite(b)
                if ok.sum() < 3:
                    continue
                if body.method == "spearman":
                    r, p = spearmanr(a[ok], b[ok])
                elif body.method == "kendall":
                    r, p = kendalltau(a[ok], b[ok])
                else:
                    r, p = pearsonr(a[ok], b[ok])
                corr[i, j] = float(r)
                pval[i, j] = float(p)
        return JSONResponse({
            "feature_names": feature_names,
            "target_names": feature_names,
            "correlation": _finite_matrix(corr),
            "p_values": _finite_matrix(pval),
            "q_values": None,
        })

    # Targets-vs-features correlation
    from scipy.stats import pearsonr, spearmanr, kendalltau
    method = body.method
    T = np.column_stack(target_arrays)
    corr = np.zeros((X_source.shape[1], T.shape[1]), dtype=np.float32)
    pval = np.ones_like(corr)
    for j in range(T.shape[1]):
        for i in range(X_source.shape[1]):
            a, b = X_source[:, i], T[:, j]
            ok = np.isfinite(a) & np.isfinite(b)
            if ok.sum() < 3:
                continue
            if method == "spearman":
                r, p = spearmanr(a[ok], b[ok])
            elif method == "kendall":
                r, p = kendalltau(a[ok], b[ok])
            else:
                r, p = pearsonr(a[ok], b[ok])
            corr[i, j] = float(r)
            pval[i, j] = float(p)

    q_values = None
    if body.fdr_correction == "bh":
        # Benjamini-Hochberg on flattened p-values
        flat = pval.ravel()
        ranked = np.argsort(flat)
        ranks = np.argsort(ranked).astype(np.float64) + 1.0
        m = len(flat)
        q = flat * m / ranks
        # enforce monotonicity
        q_sorted = q[ranked]
        q_adj = np.minimum.accumulate(q_sorted[::-1])[::-1]
        q_flat = np.empty_like(q_adj)
        q_flat[ranked] = np.clip(q_adj, 0, 1)
        q_values = _finite_matrix(q_flat.reshape(pval.shape))

    return JSONResponse({
        "feature_names": feature_names,
        "target_names": target_names,
        "correlation": _finite_matrix(corr),
        "p_values": _finite_matrix(pval),
        "q_values": q_values,
    })


# ---------------------------------------------------------------------------
# PLS-DA
# ---------------------------------------------------------------------------


@router.post("/plsda/run", response_model=MvaJobResponse)
async def post_plsda_run(request: Request, body: PLSDARequest):
    session = _sess(request)
    fm = _get_feature_matrix(session, body.feature_matrix_id)

    def _task(job_id: str):
        _job_update(session, job_id, status="running", progress=0.1, message="Preparing labels")
        # Build label vector by row_id
        row_to_label: Dict[int, str] = {}
        for c in body.classes:
            for rid in c.row_ids:
                row_to_label[int(rid)] = c.name
        row_ids = fm.row_ids.tolist()
        mask = [r in row_to_label for r in row_ids]
        labels = [row_to_label[r] for r, m in zip(row_ids, mask) if m]
        if not labels:
            raise HTTPException(400, "No labels overlap with the current feature matrix rows.")
        X_sub = fm.X[np.asarray(mask, dtype=bool)]

        _job_update(session, job_id, progress=0.2, message="Preprocessing")
        X_t = _apply_pre_for_method(X_sub, body.preprocessing, method="plsda")

        method = (body.method or "plsda").lower()
        _job_update(session, job_id, progress=0.5, message=f"Fitting {method.upper()}")
        if method == "plsda":
            res = run_plsda(
                X_t, labels,
                n_components=body.n_components,
                scaling="none",  # already applied upstream
                cv_folds=body.cv_folds,
                cv_stratified=body.cv_stratified,
                cv_repeats=body.cv_repeats,
                permutation_test=body.permutation_test,
                random_state=body.random_state,
            )
        else:
            res = run_classifier(
                X_t, labels,
                method=method,
                params=dict(body.classifier_params or {}),
                scaling="none",
                cv_folds=body.cv_folds,
                cv_stratified=body.cv_stratified,
                cv_repeats=body.cv_repeats,
                permutation_test=body.permutation_test,
                random_state=body.random_state,
            )
        # Persist fm context
        res["row_ids_used"] = np.asarray([r for r, m in zip(row_ids, mask) if m], dtype=np.int64)
        res["feature_axis"] = fm.feature_axis
        res["feature_kind"] = fm.feature_kind
        res["preprocessing"] = body.preprocessing.model_dump()

        _job_update(session, job_id, progress=0.95, message="Saving")
        model_id = _register_artifact(
            session, method, fm.signature,
            _hash([fm.signature, body.model_dump()]), res,
        )
        if model_id is None:
            raise RuntimeError("Feature matrix was invalidated.")
        return {
            "model_id": model_id, "method": method,
            "train_accuracy": res["train_accuracy"],
            "cv_accuracy": res["cv_accuracy"],
            "permutation_p_value": res.get("permutation_p_value"),
            "classes": res["classes"],
        }

    job_id = _spawn_job(session, _task)
    return MvaJobResponse(job_id=job_id)


# ---------------------------------------------------------------------------
# Array + figure export
# ---------------------------------------------------------------------------


def _array_to_list(arr) -> Any:
    if arr is None:
        return None
    if hasattr(arr, "tolist"):
        return arr.tolist()
    return list(arr)


@router.get("/arrays/{model_id}/{name}")
async def get_array(request: Request, model_id: str, name: str, format: str = "json"):
    session = _sess(request)
    entry = _get_model_entry(session, model_id)
    artifact = entry["artifact"]
    if name not in artifact:
        raise HTTPException(404, f"Array '{name}' not found on model {model_id}.")
    val = artifact[name]
    if format == "msgpack":
        try:
            import msgpack
        except Exception:
            raise HTTPException(501, "msgpack is not installed on the server.")
        arr = np.asarray(val)
        payload = msgpack.packb({
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "data": arr.astype(np.float32).tobytes(),
        })
        return Response(content=payload, media_type="application/msgpack")
    return JSONResponse({"data": _array_to_list(val)})


@router.get("/model/{model_id}/layout")
async def get_model_layout(request: Request, model_id: str):
    """Return just the spatial layout (xy array) of a model.

    The frontend uses this once when opening the PointInspector to draw a
    mini spatial map, then highlights the clicked marker on top of it
    without further round-trips.
    """
    session = _sess(request)
    entry = _get_model_entry(session, model_id)
    artifact = entry["artifact"]
    xy = artifact.get("xy")

    # Fallback: if the artifact itself doesn't carry xy (stale model, older
    # code path, subset runs like PLS-DA), fall back to the current session's
    # spectra-view xy. The session xy is always in sync with the loaded data,
    # so as long as the data is a map the mini-map has something to draw.
    if xy is None:
        try:
            view = build_mva_spectra_view(session)
            if view.xy is not None and view.xy.size > 0:
                xy = view.xy
        except Exception:
            pass

    if xy is None:
        return JSONResponse({"xy": None, "has_xy": False, "n_points": 0})
    xy_arr = np.asarray(xy, dtype=np.float32)
    if xy_arr.size == 0:
        return JSONResponse({"xy": None, "has_xy": False, "n_points": 0})
    return JSONResponse({
        "xy": xy_arr.tolist(),
        "has_xy": True,
        "n_points": int(xy_arr.shape[0]),
    })


@router.get("/model/{model_id}/point")
async def get_model_point(request: Request, model_id: str, marker: int):
    """Return the preprocessed spectrum + metadata for a given marker index.

    Used by the frontend PointInspector: when the user clicks a marker on a
    PCA/UMAP/t-SNE/cluster scatter, we look up the underlying row_id in the
    model artifact and pull the matching spectrum from the preprocessed
    MvaSpectraView, so the inspector always shows the same data that went
    into the analysis (not the raw spectrum).
    """
    session = _sess(request)
    entry = _get_model_entry(session, model_id)
    artifact = entry["artifact"]
    row_ids = np.asarray(artifact.get("row_ids"), dtype=np.int64)
    if row_ids is None or len(row_ids) == 0:
        raise HTTPException(400, "Model has no row mapping.")
    if marker < 0 or marker >= len(row_ids):
        raise HTTPException(400, f"marker index out of range (0..{len(row_ids)-1}).")
    row_id = int(row_ids[marker])

    # Fetch spectrum from the preprocessed view (matches what the analysis saw).
    view = build_mva_spectra_view(session)
    if row_id < 0 or row_id >= view.spectra.shape[0]:
        raise HTTPException(500, f"row_id {row_id} is out of range for the spectra view.")
    spec = view.spectra[row_id]

    xy = None
    if view.xy is not None:
        xy = [float(view.xy[row_id, 0]), float(view.xy[row_id, 1])]

    # Context from the artifact: PCA score, cluster label, etc.
    extras: Dict[str, Any] = {}
    if "scores" in artifact:
        extras["scores"] = [float(s) for s in np.asarray(artifact["scores"])[marker].tolist()]
    if "embedding" in artifact:
        extras["embedding"] = [float(s) for s in np.asarray(artifact["embedding"])[marker].tolist()]
    if "labels" in artifact:
        extras["label"] = int(np.asarray(artifact["labels"])[marker])
    if "W" in artifact:
        extras["abundance"] = [float(s) for s in np.asarray(artifact["W"])[marker].tolist()]

    return JSONResponse({
        "marker": int(marker),
        "row_id": row_id,
        "xy": xy,
        "shifts": view.common_shifts.astype(float).tolist(),
        "intensities": np.nan_to_num(spec, nan=0.0).astype(float).tolist(),
        "method": artifact.get("method") or entry.get("method"),
        **extras,
    })


@router.get("/model/{model_id}/point-by-xy")
async def get_model_point_by_xy(request: Request, model_id: str, x: float, y: float):
    """Same as /point but indexed by spatial coordinates (clicked on heatmap).

    We find the nearest marker whose (x, y) matches the clicked pixel.
    """
    session = _sess(request)
    entry = _get_model_entry(session, model_id)
    artifact = entry["artifact"]
    xy = artifact.get("xy")
    if xy is None:
        raise HTTPException(400, "Model has no spatial coordinates.")
    xy_arr = np.asarray(xy, dtype=np.float32)
    d2 = (xy_arr[:, 0] - float(x)) ** 2 + (xy_arr[:, 1] - float(y)) ** 2
    marker = int(np.argmin(d2))
    return await get_model_point(request, model_id, marker)


def _backfill_artifact_xy(session, artifact: Dict[str, Any]) -> Dict[str, Any]:
    """If an artifact is missing spatial coordinates but the session has a map
    loaded, inject the view's xy so downstream figure builders can render
    spatial maps. We only do it when the row counts agree — otherwise it
    would align the wrong spectra to the wrong pixels.
    """
    if artifact.get("xy") is not None:
        return artifact
    try:
        view = build_mva_spectra_view(session)
    except Exception:
        return artifact
    if view.xy is None or view.xy.size == 0:
        return artifact

    # Figure out how many rows the artifact is expecting.
    n_artifact = None
    for key in ("scores", "embedding", "W", "labels", "abundances", "C"):
        if key in artifact:
            n_artifact = int(np.asarray(artifact[key]).shape[0])
            break
    if n_artifact is None:
        return artifact

    # Prefer row_ids if the artifact carries them — pick the matching rows
    # from the view. Otherwise only backfill when row counts are identical.
    row_ids = artifact.get("row_ids")
    if row_ids is not None:
        row_ids_arr = np.asarray(row_ids, dtype=np.int64)
        if row_ids_arr.shape[0] == n_artifact and row_ids_arr.max() < view.xy.shape[0]:
            artifact = {**artifact, "xy": view.xy[row_ids_arr]}
            return artifact
    if view.xy.shape[0] == n_artifact:
        artifact = {**artifact, "xy": view.xy.astype(np.float32)}
    return artifact


@router.get("/figure/{model_id}")
async def get_figure(request: Request, model_id: str, view: str = "scree"):
    session = _sess(request)
    entry = _get_model_entry(session, model_id)
    artifact = entry["artifact"]
    method = entry["method"]

    # If the artifact doesn't carry xy but the session does, inject it so
    # abundance_map / spatial_map / spatial_score_map / spatial_embedding_map
    # all work even for models saved without xy (e.g. rebuilt sessions).
    artifact = _backfill_artifact_xy(session, artifact)

    fig: Optional[go.Figure] = None

    if method == "pca":
        fig = _pca_figure(artifact, view)
    elif method == "nmf":
        fig = _nmf_figure(artifact, view)
    elif method in {"vca", "mcr_als", "mcr"}:
        fig = _endmember_figure(artifact, view)
    elif method in {"umap", "tsne"}:
        fig = _embedding_figure(artifact, view)
    elif method.startswith("cluster_"):
        fig = _cluster_figure(artifact, view, method)
    elif method in {"plsda", "svm", "random_forest", "logistic_regression", "knn", "gradient_boosting"}:
        fig = _plsda_figure(artifact, view)

    if fig is None:
        raise HTTPException(400, f"View '{view}' not supported for method '{method}'.")
    return JSONResponse(fig.to_dict())


# ---- Figure builders ----


def _empty_spatial_figure(title: str, message: str = "No spatial coordinates for this model") -> go.Figure:
    """A small Plotly figure shown instead of a real spatial map when xy is absent.

    Having a figure-shaped response (rather than a 400) keeps the frontend
    tab structure simple — the tab is always present, the user sees a
    helpful notice if the data doesn't carry coordinates.
    """
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper", yref="paper", x=0.5, y=0.5,
        showarrow=False, font=dict(size=14, color="#64748b"),
    )
    fig.update_layout(
        title=dict(text=title, x=0.02, xanchor="left", font=dict(size=14)),
        margin=dict(t=46, b=20, l=20, r=20),
        plot_bgcolor="#f8fafc", paper_bgcolor="white",
        xaxis=dict(visible=False), yaxis=dict(visible=False),
    )
    return fig


def _layout_defaults(title: str) -> dict:
    return dict(
        title=dict(text=title, x=0.02, xanchor="left", font=dict(size=14)),
        margin=dict(t=46, b=50, l=60, r=30),
        plot_bgcolor="white",
        paper_bgcolor="white",
        xaxis=dict(showgrid=True, gridcolor="#eee", zeroline=False, linecolor="#ccc", mirror=True),
        yaxis=dict(showgrid=True, gridcolor="#eee", zeroline=False, linecolor="#ccc", mirror=True),
        legend=dict(orientation="h", y=-0.18, x=0.5, xanchor="center"),
    )


# Okabe–Ito categorical palette (colour-blind friendly).
_CATEGORICAL = [
    "#0072B2", "#E69F00", "#009E73", "#D55E00",
    "#CC79A7", "#56B4E9", "#F0E442", "#999999",
    "#111111", "#8E44AD", "#17A589", "#B03A2E",
]


def _point_customdata(artifact: Dict[str, Any]) -> tuple[np.ndarray, bool]:
    """Per-point hover/click metadata packed as (n, k) array.

    Layout:
      col 0 = marker_index (always 0..n-1, the Plotly pointIndex for click)
      col 1 = row_id (original spectrum index in the data)
      col 2 = x (NaN if no map)
      col 3 = y (NaN if no map)
    Returns (array, has_xy).
    """
    # Resolve n from whichever array the artifact actually carries.
    for k in ("scores", "embedding", "W", "labels"):
        if k in artifact:
            n = int(np.asarray(artifact[k]).shape[0])
            break
    else:
        n = 0
    marker = np.arange(n, dtype=np.int64)
    row_ids = np.asarray(artifact.get("row_ids", marker), dtype=np.int64)
    xy = artifact.get("xy")
    if xy is not None and len(xy) == n:
        xy_arr = np.asarray(xy, dtype=np.float32)
        cd = np.column_stack([marker, row_ids, xy_arr[:, 0], xy_arr[:, 1]])
        return cd, True
    cd = np.column_stack([marker, row_ids,
                          np.full(n, np.nan, dtype=np.float32),
                          np.full(n, np.nan, dtype=np.float32)])
    return cd, False


def _hover_point(has_xy: bool, extras: str = "") -> str:
    if has_xy:
        base = "marker=%{customdata[0]}<br>row=%{customdata[1]}<br>x=%{customdata[2]:.2f}  y=%{customdata[3]:.2f}"
    else:
        base = "marker=%{customdata[0]}<br>row=%{customdata[1]}"
    if extras:
        base = extras + "<br>" + base
    return base + "<extra></extra>"


def _feature_axis_x(a: Dict[str, Any], p: int) -> list:
    axis = a.get("feature_axis")
    if a.get("feature_kind") == "param":
        return [str(v) for v in (axis if axis is not None else range(p))]
    if axis is None:
        return list(range(p))
    try:
        return [float(v) for v in axis]
    except (TypeError, ValueError):
        return [str(v) for v in axis]


def _pca_figure(a: Dict[str, Any], view: str) -> Optional[go.Figure]:
    if view == "scree":
        evr = np.asarray(a["explained_variance_ratio"])
        cum = np.asarray(a["cumulative_evr"])
        k = list(range(1, len(evr) + 1))
        fig = go.Figure()
        fig.add_trace(go.Bar(x=k, y=evr * 100, name="EVR (%)", marker_color=_CATEGORICAL[0]))
        fig.add_trace(go.Scatter(x=k, y=cum * 100, mode="lines+markers", name="Cumulative (%)",
                                 line=dict(color=_CATEGORICAL[3], width=2),
                                 marker=dict(size=7), yaxis="y2"))
        lay = _layout_defaults("Scree plot")
        lay.update(
            xaxis=dict(lay["xaxis"], title="Principal component", dtick=1),
            yaxis=dict(lay["yaxis"], title="Explained variance (%)", rangemode="tozero"),
            yaxis2=dict(title="Cumulative (%)", overlaying="y", side="right",
                        range=[0, 105], showgrid=False, linecolor="#ccc"),
            bargap=0.25,
        )
        fig.update_layout(**lay)
        return fig
    if view == "loadings":
        loadings = np.asarray(a["loadings"])
        x = _feature_axis_x(a, loadings.shape[1])
        fig = go.Figure()
        for i, row in enumerate(loadings):
            fig.add_trace(go.Scatter(
                x=x, y=row, mode="lines", name=f"PC{i+1}",
                line=dict(color=_CATEGORICAL[i % len(_CATEGORICAL)], width=1.8),
                hovertemplate="PC%d<br>%s=%%{x}<br>loading=%%{y:.4f}<extra></extra>" % (
                    i + 1, "shift" if a.get("feature_kind") != "param" else "feature"),
            ))
        lay = _layout_defaults("Loadings")
        xlabel = "Feature" if a.get("feature_kind") == "param" else "Raman shift (cm⁻¹)"
        lay.update(xaxis=dict(lay["xaxis"], title=xlabel),
                   yaxis=dict(lay["yaxis"], title="Loading coefficient"))
        fig.update_layout(**lay)
        return fig
    if view == "scores_scatter":
        scores = np.asarray(a["scores"])
        evr = np.asarray(a.get("explained_variance_ratio", []))
        if scores.shape[1] < 2:
            y = np.zeros(scores.shape[0])
            y_label = "PC1 (singleton)"
        else:
            y = scores[:, 1]
            y_label = f"PC2 ({evr[1]*100:.1f}% var)" if len(evr) >= 2 else "PC2"
        x_label = f"PC1 ({evr[0]*100:.1f}% var)" if len(evr) >= 1 else "PC1"
        cd, has_xy = _point_customdata(a)
        # If spatial info is available, colour markers by map-Y so the user
        # can visually link PCA space to map space: "markers high on the Y
        # gradient come from the top of the map." If no xy, colour by row id.
        marker_kwargs: Dict[str, Any] = dict(size=5, opacity=0.8, line=dict(width=0))
        if has_xy:
            # On map data: colour markers by map-Y so the PCA/embedding space
            # reads as a gradient that matches the sample geometry.
            marker_kwargs["color"] = cd[:, 3].tolist()
            marker_kwargs["colorscale"] = "Viridis"
            marker_kwargs["colorbar"] = dict(title="Y (µm)", thickness=12)
        else:
            # Collection / single: no spatial info, plain categorical colour.
            marker_kwargs["color"] = _CATEGORICAL[0]
        fig = go.Figure(go.Scatter(
            x=scores[:, 0], y=y, mode="markers",
            marker=marker_kwargs,
            showlegend=False,
            customdata=cd,
            hovertemplate=_hover_point(has_xy, "PC1=%{x:.3f}  PC2=%{y:.3f}"),
        ))
        lay = _layout_defaults("PCA score scatter")
        lay.update(xaxis=dict(lay["xaxis"], title=x_label),
                   yaxis=dict(lay["yaxis"], title=y_label, scaleanchor="x", scaleratio=1))
        fig.update_layout(**lay)
        return fig
    if view == "scores_scatter_3d":
        scores = np.asarray(a["scores"])
        if scores.shape[1] < 3:
            return None
        evr = np.asarray(a.get("explained_variance_ratio", []))
        cd, has_xy = _point_customdata(a)
        marker_kwargs: Dict[str, Any] = dict(size=3, opacity=0.85, line=dict(width=0))
        if has_xy:
            marker_kwargs["color"] = cd[:, 3].tolist()
            marker_kwargs["colorscale"] = "Viridis"
            marker_kwargs["colorbar"] = dict(title="Y (µm)", thickness=12)
        else:
            marker_kwargs["color"] = _CATEGORICAL[0]
        fig = go.Figure(go.Scatter3d(
            x=scores[:, 0], y=scores[:, 1], z=scores[:, 2],
            mode="markers", marker=marker_kwargs, showlegend=False,
            customdata=cd,
            hovertemplate=_hover_point(has_xy,
                "PC1=%{x:.3f}  PC2=%{y:.3f}  PC3=%{z:.3f}"),
        ))
        lay = _layout_defaults("PCA scores (3D)")
        lay["scene"] = dict(
            xaxis=dict(title=f"PC1 ({evr[0]*100:.1f}% var)" if len(evr) >= 1 else "PC1",
                       backgroundcolor="white", gridcolor="#eee"),
            yaxis=dict(title=f"PC2 ({evr[1]*100:.1f}% var)" if len(evr) >= 2 else "PC2",
                       backgroundcolor="white", gridcolor="#eee"),
            zaxis=dict(title=f"PC3 ({evr[2]*100:.1f}% var)" if len(evr) >= 3 else "PC3",
                       backgroundcolor="white", gridcolor="#eee"),
        )
        # 3D scenes don't use the cartesian xaxis/yaxis we set in _layout_defaults
        lay.pop("xaxis", None); lay.pop("yaxis", None)
        fig.update_layout(**lay)
        return fig

    if view == "spatial_score_map":
        xy = a.get("xy")
        if xy is None:
            return _empty_spatial_figure("Spatial PC1 map")
        scores = np.asarray(a["scores"])
        xs = np.asarray(xy)[:, 0]
        ys = np.asarray(xy)[:, 1]
        pc_idx = 0
        ux = np.unique(xs)
        uy = np.unique(ys)
        Z = np.full((len(uy), len(ux)), np.nan, dtype=np.float32)
        x_idx = {v: i for i, v in enumerate(ux)}
        y_idx = {v: i for i, v in enumerate(uy)}
        for k in range(len(scores)):
            Z[y_idx[ys[k]], x_idx[xs[k]]] = scores[k, pc_idx]
        fig = go.Figure(go.Heatmap(
            x=ux, y=uy, z=Z, colorscale="Viridis",
            colorbar=dict(title=f"PC{pc_idx+1}", thickness=14),
            hovertemplate="x=%{x:.1f}<br>y=%{y:.1f}<br>score=%{z:.3f}<extra></extra>",
        ))
        lay = _layout_defaults(f"Spatial PC{pc_idx+1} map")
        lay.update(xaxis=dict(lay["xaxis"], title="X (µm)", constrain="domain"),
                   yaxis=dict(lay["yaxis"], title="Y (µm)", scaleanchor="x", scaleratio=1))
        fig.update_layout(**lay)
        return fig
    return None


def _spectra_figure(matrix: np.ndarray, a: Dict[str, Any], title: str, name_prefix: str = "C") -> go.Figure:
    x = _feature_axis_x(a, matrix.shape[1])
    fig = go.Figure()
    for i, row in enumerate(matrix):
        fig.add_trace(go.Scatter(
            x=x, y=row, mode="lines", name=f"{name_prefix}{i+1}",
            line=dict(color=_CATEGORICAL[i % len(_CATEGORICAL)], width=1.8),
        ))
    lay = _layout_defaults(title)
    xlabel = "Feature" if a.get("feature_kind") == "param" else "Raman shift (cm⁻¹)"
    lay.update(xaxis=dict(lay["xaxis"], title=xlabel),
               yaxis=dict(lay["yaxis"], title="Intensity (a.u.)"))
    fig.update_layout(**lay)
    return fig


def _nmf_figure(a: Dict[str, Any], view: str) -> Optional[go.Figure]:
    if view == "endmembers":
        return _spectra_figure(np.asarray(a["H"]), a, "NMF endmember spectra")
    if view == "abundance_map":
        return _abundance_map(np.asarray(a["W"]), a.get("xy"), title_prefix="NMF abundance")
    return None


def _endmember_figure(a: Dict[str, Any], view: str) -> Optional[go.Figure]:
    if view == "endmembers":
        if "endmembers" in a:
            H = np.asarray(a["endmembers"])
        elif "ST" in a:
            H = np.asarray(a["ST"])
        else:
            return None
        return _spectra_figure(H, a, "Endmember spectra")
    if view == "abundance_map":
        W = a.get("abundances")
        if W is None:
            W = a.get("C")
        if W is None:
            return _empty_spatial_figure("Abundance maps", "No abundance matrix on this model.")
        return _abundance_map(np.asarray(W), a.get("xy"), title_prefix="Abundance maps")
    return None


def _abundance_map(W: np.ndarray, xy, title_prefix: str) -> Optional[go.Figure]:
    if xy is None:
        return _empty_spatial_figure(title_prefix, "No spatial coordinates — cannot draw abundance maps.")
    W = np.asarray(W)
    # xy is stored as [x, y] per row (same convention as PCA spatial_score_map
    # and UMAP spatial_embedding_map), so use column 0 for the horizontal
    # axis and column 1 for the vertical axis — no swap.
    xs = np.asarray(xy)[:, 0]
    ys = np.asarray(xy)[:, 1]
    ux = np.unique(xs); uy = np.unique(ys)
    x_idx = {v: i for i, v in enumerate(ux)}
    y_idx = {v: i for i, v in enumerate(uy)}
    from plotly.subplots import make_subplots
    k = W.shape[1]
    fig = make_subplots(
        rows=1, cols=k,
        subplot_titles=[f"C{i+1}" for i in range(k)],
        horizontal_spacing=0.06,
    )
    for c in range(k):
        Z = np.full((len(uy), len(ux)), np.nan, dtype=np.float32)
        for i in range(len(W)):
            Z[y_idx[ys[i]], x_idx[xs[i]]] = W[i, c]
        fig.add_trace(
            go.Heatmap(
                x=ux, y=uy, z=Z, colorscale="Viridis",
                showscale=(c == k - 1),
                colorbar=dict(thickness=12),
                hovertemplate="x=%{x:.2f}<br>y=%{y:.2f}<br>value=%{z:.3f}<extra></extra>",
            ),
            row=1, col=c + 1,
        )
        fig.update_xaxes(title_text="X", row=1, col=c + 1, showgrid=False,
                         linecolor="#ccc", mirror=True)
        fig.update_yaxes(title_text="Y" if c == 0 else "", row=1, col=c + 1,
                         scaleanchor=f"x{c+1}", scaleratio=1, showgrid=False,
                         linecolor="#ccc", mirror=True)
    fig.update_layout(
        title=dict(text=title_prefix, x=0.02, xanchor="left", font=dict(size=14)),
        margin=dict(t=50, b=40, l=50, r=30),
        plot_bgcolor="white", paper_bgcolor="white",
    )
    return fig


def _embedding_figure(a: Dict[str, Any], view: str) -> Optional[go.Figure]:
    emb = np.asarray(a["embedding"])
    method = (a.get("method") or "").upper()
    cd, has_xy = _point_customdata(a)

    def _marker(size: int) -> Dict[str, Any]:
        m: Dict[str, Any] = dict(size=size, opacity=0.85, line=dict(width=0))
        if has_xy:
            m["color"] = cd[:, 3].tolist()
            m["colorscale"] = "Viridis"
            m["colorbar"] = dict(title="Y (µm)", thickness=12)
        else:
            m["color"] = _CATEGORICAL[0]
        return m

    if view == "embedding":
        fig = go.Figure(go.Scatter(
            x=emb[:, 0], y=emb[:, 1] if emb.shape[1] > 1 else np.zeros(emb.shape[0]),
            mode="markers", marker=_marker(5), showlegend=False,
            customdata=cd,
            hovertemplate=_hover_point(has_xy, f"{method}-1=%{{x:.3f}}  {method}-2=%{{y:.3f}}"),
        ))
        lay = _layout_defaults(f"{method} embedding")
        lay.update(xaxis=dict(lay["xaxis"], title=f"{method}-1"),
                   yaxis=dict(lay["yaxis"], title=f"{method}-2", scaleanchor="x", scaleratio=1))
        fig.update_layout(**lay)
        return fig

    if view == "embedding_3d":
        if emb.shape[1] < 3:
            return None
        fig = go.Figure(go.Scatter3d(
            x=emb[:, 0], y=emb[:, 1], z=emb[:, 2],
            mode="markers", marker=_marker(3), showlegend=False,
            customdata=cd,
            hovertemplate=_hover_point(
                has_xy, f"{method}-1=%{{x:.3f}}  {method}-2=%{{y:.3f}}  {method}-3=%{{z:.3f}}"),
        ))
        lay = _layout_defaults(f"{method} embedding (3D)")
        lay["scene"] = dict(
            xaxis=dict(title=f"{method}-1", backgroundcolor="white", gridcolor="#eee"),
            yaxis=dict(title=f"{method}-2", backgroundcolor="white", gridcolor="#eee"),
            zaxis=dict(title=f"{method}-3", backgroundcolor="white", gridcolor="#eee"),
        )
        lay.pop("xaxis", None); lay.pop("yaxis", None)
        fig.update_layout(**lay)
        return fig

    if view == "spatial_embedding_map":
        # Project the first embedding component back onto the sample grid so
        # the user sees how the UMAP/t-SNE 1st dimension varies in space.
        xy = a.get("xy")
        if xy is None:
            return _empty_spatial_figure(f"Spatial {method}-1 map")
        xs = np.asarray(xy)[:, 0]
        ys = np.asarray(xy)[:, 1]
        ux = np.unique(xs); uy = np.unique(ys)
        x_idx = {v: i for i, v in enumerate(ux)}
        y_idx = {v: i for i, v in enumerate(uy)}
        Z = np.full((len(uy), len(ux)), np.nan, dtype=np.float32)
        for k in range(emb.shape[0]):
            Z[y_idx[ys[k]], x_idx[xs[k]]] = emb[k, 0]
        fig = go.Figure(go.Heatmap(
            x=ux, y=uy, z=Z, colorscale="Viridis",
            colorbar=dict(title=f"{method}-1", thickness=14),
            hovertemplate="x=%{x:.1f}<br>y=%{y:.1f}<br>"
                          f"{method}-1=%{{z:.3f}}<extra></extra>",
        ))
        lay = _layout_defaults(f"Spatial {method}-1 map")
        lay.update(xaxis=dict(lay["xaxis"], title="X (µm)", constrain="domain"),
                   yaxis=dict(lay["yaxis"], title="Y (µm)", scaleanchor="x", scaleratio=1))
        fig.update_layout(**lay)
        return fig

    return None


def _discrete_colorscale(n_classes: int, with_noise: bool):
    """Build a Plotly discrete colorscale with `n_classes` bands.

    If with_noise=True the first band (label -1) is gray.
    Returns (colorscale, zmin, zmax, tick_vals, tick_text).
    """
    if n_classes <= 0:
        return None, -1, 0, [], []
    palette = _CATEGORICAL
    labels = list(range(n_classes))
    colors = [palette[i % len(palette)] for i in labels]
    if with_noise:
        labels = [-1] + labels
        colors = ["#9e9e9e"] + colors
    n = len(labels)
    steps = []
    for i, c in enumerate(colors):
        steps.append([i / n, c])
        steps.append([(i + 1) / n, c])
    zmin = min(labels) - 0.5
    zmax = max(labels) + 0.5
    return steps, zmin, zmax, labels, [str(l) if l != -1 else "noise" for l in labels]


def _cluster_figure(a: Dict[str, Any], view: str, method: str) -> Optional[go.Figure]:
    labels = np.asarray(a["labels"])
    uniq = sorted(set(labels.tolist()))
    has_noise = -1 in uniq
    n_real = len([l for l in uniq if l != -1])

    if view == "spatial_map":
        xy = a.get("xy")
        if xy is None:
            return _empty_spatial_figure("Spatial clusters", "No spatial coordinates for this clustering run.")
        # xy is stored as [x, y] per row (same as PCA / UMAP spatial maps).
        # Horizontal axis = column 0, vertical axis = column 1 — no swap.
        xs = np.asarray(xy)[:, 0]
        ys = np.asarray(xy)[:, 1]
        ux = np.unique(xs); uy = np.unique(ys)
        x_idx = {v: i for i, v in enumerate(ux)}
        y_idx = {v: i for i, v in enumerate(uy)}
        Z = np.full((len(uy), len(ux)), np.nan, dtype=np.float32)
        for k in range(len(labels)):
            Z[y_idx[ys[k]], x_idx[xs[k]]] = float(labels[k])
        scale, zmin, zmax, tick_vals, tick_text = _discrete_colorscale(n_real, has_noise)
        fig = go.Figure(go.Heatmap(
            x=ux, y=uy, z=Z,
            colorscale=scale or "Viridis",
            zmin=zmin, zmax=zmax,
            colorbar=dict(
                title=dict(text="Cluster"),
                tickmode="array",
                tickvals=tick_vals,
                ticktext=tick_text,
                thickness=14,
            ),
            hovertemplate="x=%{x:.1f}<br>y=%{y:.1f}<br>cluster=%{z}<extra></extra>",
        ))
        lay = _layout_defaults(f"Spatial clusters ({method.replace('cluster_','').upper()})")
        lay.update(xaxis=dict(lay["xaxis"], title="X (µm)", constrain="domain"),
                   yaxis=dict(lay["yaxis"], title="Y (µm)", scaleanchor="x", scaleratio=1))
        fig.update_layout(**lay)
        return fig

    if view == "source_scatter":
        src = a.get("source_scores")
        if src is None:
            return None
        src = np.asarray(src)
        if src.shape[1] < 1:
            return None
        y = src[:, 1] if src.shape[1] >= 2 else np.zeros(src.shape[0])
        prefix = a.get("source_kind_label") or "PC"
        # Build a categorical colour array mapping cluster label -> palette.
        cats = sorted(uniq)
        label_color = {
            c: ("#9e9e9e" if c == -1 else _CATEGORICAL[int(c) % len(_CATEGORICAL)])
            for c in cats
        }
        colors = [label_color[int(l)] for l in labels]
        cd, has_xy = _point_customdata(a)
        fig = go.Figure(go.Scatter(
            x=src[:, 0], y=y, mode="markers",
            marker=dict(size=5, color=colors, opacity=0.85, line=dict(width=0)),
            customdata=cd, showlegend=False,
            hovertemplate=_hover_point(
                has_xy, f"{prefix}1=%{{x:.3f}}  {prefix}2=%{{y:.3f}}  cluster=%{{customdata[0]}}"),
        ))
        # Add a dummy trace per cluster for a colour-legend.
        for c in cats:
            name = "noise" if c == -1 else f"cluster {c}"
            fig.add_trace(go.Scatter(
                x=[None], y=[None], mode="markers",
                marker=dict(size=8, color=label_color[c]),
                name=name, showlegend=True,
            ))
        lay = _layout_defaults(f"Reduced space coloured by cluster ({method.replace('cluster_','').upper()})")
        lay.update(
            xaxis=dict(lay["xaxis"], title=f"{prefix}1"),
            yaxis=dict(lay["yaxis"], title=f"{prefix}2", scaleanchor="x", scaleratio=1),
        )
        fig.update_layout(**lay)
        return fig

    if view == "centroid_spectra":
        C = np.asarray(a.get("centroids"))
        if C.size == 0:
            return None
        x = _feature_axis_x(a, C.shape[1])
        fig = go.Figure()
        real_clusters = [l for l in uniq if l != -1]
        for i, row in enumerate(C):
            label = real_clusters[i] if i < len(real_clusters) else i
            fig.add_trace(go.Scatter(
                x=x, y=row, mode="lines",
                name=f"Cluster {label}",
                line=dict(color=_CATEGORICAL[int(label) % len(_CATEGORICAL)], width=1.8),
            ))
        lay = _layout_defaults("Cluster centroid spectra")
        xlabel = "Feature" if a.get("feature_kind") == "param" else "Raman shift (cm⁻¹)"
        lay.update(xaxis=dict(lay["xaxis"], title=xlabel),
                   yaxis=dict(lay["yaxis"], title="Intensity (a.u.)"))
        fig.update_layout(**lay)
        return fig

    if view == "k_sweep":
        sweep = a.get("sweep")
        if not sweep:
            return None
        fig = go.Figure()
        ks = [row["k"] for row in sweep]
        sils = [row.get("silhouette") for row in sweep]
        fig.add_trace(go.Scatter(x=ks, y=sils, mode="lines+markers", name="Silhouette",
                                 line=dict(color=_CATEGORICAL[0], width=2)))
        extra = None; extra_name = None
        if "inertia" in sweep[0]:
            extra = [row.get("inertia") for row in sweep]; extra_name = "Inertia"
        elif "bic" in sweep[0]:
            extra = [row.get("bic") for row in sweep]; extra_name = "BIC"
        if extra is not None:
            fig.add_trace(go.Scatter(x=ks, y=extra, mode="lines+markers", name=extra_name,
                                     line=dict(color=_CATEGORICAL[3], width=2), yaxis="y2"))
        lay = _layout_defaults("k sweep")
        lay.update(
            xaxis=dict(lay["xaxis"], title="k", dtick=1),
            yaxis=dict(lay["yaxis"], title="Silhouette"),
        )
        if extra is not None:
            lay["yaxis2"] = dict(title=extra_name, overlaying="y", side="right",
                                 showgrid=False, linecolor="#ccc")
        fig.update_layout(**lay)
        return fig
    return None


def _plsda_figure(a: Dict[str, Any], view: str) -> Optional[go.Figure]:
    if view == "rmsecv":
        if "rmsecv_per_k" not in a:
            return None
        vals = a["rmsecv_per_k"]
        fig = go.Figure(go.Scatter(
            x=list(range(1, len(vals) + 1)), y=vals, mode="lines+markers",
            line=dict(color=_CATEGORICAL[0], width=2), marker=dict(size=7),
        ))
        lay = _layout_defaults("RMSECV vs n_components")
        lay.update(xaxis=dict(lay["xaxis"], title="n_components", dtick=1),
                   yaxis=dict(lay["yaxis"], title="RMSECV"))
        fig.update_layout(**lay)
        return fig
    if view == "vip":
        vip = a.get("vip_scores")
        if vip is None:
            vip = a.get("feature_importance")
        if vip is None:
            return None
        vip = np.asarray(vip, dtype=np.float32)
        is_pls = "vip_scores" in a
        threshold = 1.0 if is_pls else None
        if is_pls:
            colors = [_CATEGORICAL[2] if v > 1 else _CATEGORICAL[5] for v in vip]
        else:
            # Highlight the top quartile.
            if len(vip) > 0:
                q = float(np.quantile(vip, 0.75))
                colors = [_CATEGORICAL[2] if v > q else _CATEGORICAL[5] for v in vip]
            else:
                colors = [_CATEGORICAL[5]]
        x = _feature_axis_x(a, len(vip))
        fig = go.Figure(go.Bar(x=list(range(len(vip))), y=vip, marker_color=colors,
                               customdata=[[str(xv)] for xv in x],
                               hovertemplate="index %{x}<br>feature=%{customdata[0]}<br>importance=%{y:.4f}<extra></extra>"))
        if threshold is not None:
            fig.add_hline(y=threshold, line_dash="dash", line_color="#E53935",
                          annotation_text="VIP = 1", annotation_position="top right")
        lay = _layout_defaults("VIP scores" if is_pls else "Feature importance")
        lay.update(xaxis=dict(lay["xaxis"], title="Feature index"),
                   yaxis=dict(lay["yaxis"], title="VIP" if is_pls else "Importance"),
                   bargap=0.1)
        fig.update_layout(**lay)
        return fig
    if view == "confusion_train":
        return _confusion_fig(a["confusion_train"], a["classes"], "Confusion matrix (train)")
    if view == "confusion_cv":
        return _confusion_fig(a["confusion_cv"], a["classes"], "Confusion matrix (CV)")
    if view == "scores":
        if "scores" not in a:
            return None
        scores = np.asarray(a["scores"])
        fig = go.Figure(go.Scatter(
            x=scores[:, 0], y=scores[:, 1] if scores.shape[1] > 1 else np.zeros(scores.shape[0]),
            mode="markers",
            marker=dict(size=6, color=_CATEGORICAL[0], opacity=0.8, line=dict(width=0)),
            showlegend=False,
            hovertemplate="LV1=%{x:.3f}<br>LV2=%{y:.3f}<extra></extra>",
        ))
        lay = _layout_defaults("PLS-DA scores")
        lay.update(xaxis=dict(lay["xaxis"], title="Latent variable 1"),
                   yaxis=dict(lay["yaxis"], title="Latent variable 2",
                              scaleanchor="x", scaleratio=1))
        fig.update_layout(**lay)
        return fig
    if view == "permutation":
        null = a.get("permutation_null", [])
        if not null:
            return None
        fig = go.Figure(go.Histogram(
            x=null, nbinsx=30, marker_color=_CATEGORICAL[5], opacity=0.8,
        ))
        obs = a["cv_accuracy"]
        pval = a.get("permutation_p_value")
        fig.add_vline(x=obs, line_dash="dash", line_color="#E53935",
                      annotation_text=f"observed = {obs:.3f}" + (f" (p={pval:.3f})" if pval is not None else ""),
                      annotation_position="top right")
        lay = _layout_defaults("Permutation test — null distribution")
        lay.update(xaxis=dict(lay["xaxis"], title="CV accuracy"),
                   yaxis=dict(lay["yaxis"], title="Count"))
        fig.update_layout(**lay)
        return fig
    return None


def _confusion_fig(cm, classes, title):
    fig = go.Figure(go.Heatmap(
        z=cm, x=classes, y=classes, colorscale="Blues",
        text=cm, texttemplate="%{text}",
        colorbar=dict(thickness=12),
        hovertemplate="true=%{y}<br>predicted=%{x}<br>count=%{z}<extra></extra>",
    ))
    lay = _layout_defaults(title)
    lay.update(xaxis=dict(lay["xaxis"], title="Predicted"),
               yaxis=dict(lay["yaxis"], title="True",
                          autorange="reversed", scaleanchor="x", scaleratio=1))
    fig.update_layout(**lay)
    return fig
