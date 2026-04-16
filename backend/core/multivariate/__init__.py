"""Multivariate / chemometric analysis package.

Public entry points are re-exported here so consumers can do:

    from core.multivariate import build_feature_matrix, run_pca, ...

without having to know the submodule layout.
"""

from .optional_deps import capabilities, is_available, OptionalDependencyMissing
from .feature_builder import (
    FeatureMatrix,
    MvaSpectraView,
    build_full_spectra,
    build_bands_uniform,
    build_bands_custom,
    build_bands_keypoints,
    build_peak_params,
    common_shift_grid,
)
from .preprocessing import apply_preprocessing, validate_for_method
from .decomposition import run_pca, run_nmf, run_vca, run_mcr_als
from .embedding import run_umap, run_tsne, precondition_pca
from .clustering import (
    run_kmeans,
    run_gmm,
    run_agglomerative,
    run_hdbscan,
    run_spectral,
    sweep_k,
)
from .supervised import run_plsda, run_classifier, compute_vip
from .metrics import (
    silhouette,
    davies_bouldin,
    calinski_harabasz,
    kaiser_k,
    broken_stick_k,
    hotelling_t2,
    q_residuals,
)
from .validation import (
    expression_is_safe,
    validate_n_components,
    validate_class_labels,
)
from .registry import ModelRegistry

__all__ = [
    "capabilities",
    "is_available",
    "OptionalDependencyMissing",
    "FeatureMatrix",
    "MvaSpectraView",
    "build_full_spectra",
    "build_bands_uniform",
    "build_bands_custom",
    "build_bands_keypoints",
    "build_peak_params",
    "common_shift_grid",
    "apply_preprocessing",
    "validate_for_method",
    "run_pca",
    "run_nmf",
    "run_vca",
    "run_mcr_als",
    "run_umap",
    "run_tsne",
    "precondition_pca",
    "run_kmeans",
    "run_gmm",
    "run_agglomerative",
    "run_hdbscan",
    "run_spectral",
    "sweep_k",
    "run_plsda",
    "run_classifier",
    "compute_vip",
    "silhouette",
    "davies_bouldin",
    "calinski_harabasz",
    "kaiser_k",
    "broken_stick_k",
    "hotelling_t2",
    "q_residuals",
    "expression_is_safe",
    "validate_n_components",
    "validate_class_labels",
    "ModelRegistry",
]
