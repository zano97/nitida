"""PLS-DA — supervised classification via PLS regression on one-hot y.

We use `sklearn.cross_decomposition.PLSRegression`, compute VIP scores
manually (sklearn doesn't expose them), and run stratified CV + an optional
permutation test for significance.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .optional_deps import require
from .validation import validate_class_labels, validate_cv_folds, validate_n_components


# ---------------------------------------------------------------------------
# Generic classifier — SVM / RF / LR / kNN / Gradient Boosting
# ---------------------------------------------------------------------------


def _build_classifier(method: str, params: Dict[str, Any], random_state: int):
    """Return an unfitted sklearn classifier keyed by `method`.

    Keeps everything in one place so the API layer has only a single entry
    point and the frontend can add methods just by extending the switch.
    """
    require("sklearn")
    if method == "svm":
        from sklearn.svm import SVC
        return SVC(
            kernel=params.get("kernel", "rbf"),
            C=float(params.get("C", 1.0)),
            gamma=params.get("gamma", "scale"),
            probability=False,
            random_state=random_state,
        )
    if method == "random_forest":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(
            n_estimators=int(params.get("n_estimators", 200)),
            max_depth=params.get("max_depth") or None,
            min_samples_leaf=int(params.get("min_samples_leaf", 1)),
            random_state=random_state,
            n_jobs=-1,
        )
    if method == "logistic_regression":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(
            C=float(params.get("C", 1.0)),
            penalty=params.get("penalty", "l2"),
            solver=params.get("solver", "lbfgs"),
            max_iter=int(params.get("max_iter", 500)),
            multi_class="auto",
            random_state=random_state,
            n_jobs=None,
        )
    if method == "knn":
        from sklearn.neighbors import KNeighborsClassifier
        return KNeighborsClassifier(
            n_neighbors=int(params.get("n_neighbors", 5)),
            weights=params.get("weights", "uniform"),
            metric=params.get("metric", "minkowski"),
            n_jobs=-1,
        )
    if method == "gradient_boosting":
        from sklearn.ensemble import GradientBoostingClassifier
        return GradientBoostingClassifier(
            n_estimators=int(params.get("n_estimators", 100)),
            learning_rate=float(params.get("learning_rate", 0.1)),
            max_depth=int(params.get("max_depth", 3)),
            random_state=random_state,
        )
    raise ValueError(f"Unknown classifier method: {method!r}")


def _extract_feature_importance(model, n_features: int) -> Optional[np.ndarray]:
    """Best-effort importance extraction — supports tree, linear, PLS, etc."""
    if hasattr(model, "feature_importances_"):
        return np.asarray(model.feature_importances_, dtype=np.float32)
    if hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=np.float32)
        if coef.ndim == 1:
            return np.abs(coef)
        # Multi-class: aggregate magnitudes across classes.
        return np.mean(np.abs(coef), axis=0).astype(np.float32)
    return None


def run_classifier(
    X: np.ndarray,
    labels: Sequence[str],
    *,
    method: str,
    params: Dict[str, Any],
    scaling: str = "autoscale",
    cv_folds: int = 5,
    cv_stratified: bool = True,
    cv_repeats: int = 1,
    permutation_test: Optional[int] = None,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Fit an arbitrary sklearn classifier with CV + optional permutation test.

    Returns a unified artifact shaped like the PLS-DA result so the frontend
    result view can render VIP/importance, confusion matrices and the
    permutation null from the same code path.
    """
    require("sklearn")
    from sklearn.model_selection import (
        StratifiedKFold, KFold, RepeatedStratifiedKFold, RepeatedKFold,
    )
    from sklearn.preprocessing import StandardScaler

    X = np.asarray(X, dtype=np.float32)
    labels = list(labels)
    if len(labels) != X.shape[0]:
        raise ValueError(
            f"Number of labels ({len(labels)}) does not match samples ({X.shape[0]})."
        )
    classes = validate_class_labels(labels, min_per_class=2)
    from collections import Counter
    counts = Counter(labels)
    validate_cv_folds([counts[c] for c in classes], cv_folds)

    # Preprocessing
    if scaling == "autoscale":
        X_t = StandardScaler().fit_transform(X)
    elif scaling == "mean_center":
        X_t = X - X.mean(axis=0, keepdims=True)
    else:
        X_t = X.copy()

    y_idx = np.array([classes.index(l) for l in labels], dtype=np.int64)

    # Fit full model
    model = _build_classifier(method, params, random_state)
    model.fit(X_t, y_idx)
    train_pred_idx = model.predict(X_t)
    train_pred = [classes[int(i)] for i in train_pred_idx]
    train_acc = float(np.mean([a == b for a, b in zip(labels, train_pred)]))

    # CV
    def _splitter():
        if cv_stratified:
            if cv_repeats > 1:
                return RepeatedStratifiedKFold(n_splits=cv_folds, n_repeats=cv_repeats, random_state=random_state)
            return StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
        if cv_repeats > 1:
            return RepeatedKFold(n_splits=cv_folds, n_repeats=cv_repeats, random_state=random_state)
        return KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    cv_preds = np.empty(len(labels), dtype=object)
    for train, test in _splitter().split(X_t, y_idx):
        m = _build_classifier(method, params, random_state)
        m.fit(X_t[train], y_idx[train])
        pred_idx = m.predict(X_t[test])
        for ti, pi in zip(test, pred_idx):
            cv_preds[ti] = classes[int(pi)]

    def _confusion(truth: Sequence[str], pred: Sequence[Any]) -> List[List[int]]:
        idx = {c: i for i, c in enumerate(classes)}
        cm = [[0 for _ in classes] for _ in classes]
        for t, p_ in zip(truth, pred):
            if p_ is None:
                continue
            cm[idx[t]][idx[p_]] += 1
        return cm

    confusion_train = _confusion(labels, train_pred)
    confusion_cv = _confusion(labels, list(cv_preds))
    cv_acc = float(np.mean([a == b for a, b in zip(labels, cv_preds) if b is not None]))

    # Feature importance (best-effort)
    fi = _extract_feature_importance(model, X_t.shape[1])

    # Permutation test on CV accuracy
    perm_p = None
    perm_null: List[float] = []
    if permutation_test and permutation_test > 0:
        rng = np.random.default_rng(random_state)
        splits = list(_splitter().split(X_t, y_idx))  # reuse the same folds
        for _ in range(int(permutation_test)):
            y_perm = rng.permutation(y_idx)
            accs = []
            for train, test in splits:
                m = _build_classifier(method, params, random_state)
                m.fit(X_t[train], y_perm[train])
                pr = m.predict(X_t[test])
                accs.append(float(np.mean(pr == y_perm[test])))
            perm_null.append(float(np.mean(accs)))
        perm_null_arr = np.asarray(perm_null, dtype=np.float32)
        perm_p = float((perm_null_arr >= cv_acc).mean())

    return {
        "method": method,
        "classes": classes,
        "train_accuracy": train_acc,
        "cv_accuracy": cv_acc,
        "confusion_train": confusion_train,
        "confusion_cv": confusion_cv,
        "feature_importance": fi,
        "permutation_p_value": perm_p,
        "permutation_null": perm_null,
        "scaling": scaling,
        "cv_folds": int(cv_folds),
        "cv_stratified": bool(cv_stratified),
        "cv_repeats": int(cv_repeats),
        "random_state": int(random_state),
    }


# ---------------------------------------------------------------------------
# One-hot helpers
# ---------------------------------------------------------------------------


def _one_hot(labels: Sequence[str], classes: Sequence[str]) -> np.ndarray:
    idx = {c: i for i, c in enumerate(classes)}
    Y = np.zeros((len(labels), len(classes)), dtype=np.float32)
    for r, lbl in enumerate(labels):
        Y[r, idx[lbl]] = 1.0
    return Y


# ---------------------------------------------------------------------------
# VIP scores
# ---------------------------------------------------------------------------


def compute_vip(pls_model) -> np.ndarray:
    """Variable Importance in Projection for a fitted PLSRegression."""
    T = pls_model.x_scores_          # (n, A)
    W = pls_model.x_weights_         # (p, A)
    Q = pls_model.y_loadings_        # (q, A)

    p = W.shape[0]
    # SS per component: diag( (T^T T) (Q^T Q) )
    tTt = np.sum(T ** 2, axis=0)      # (A,)
    qTq = np.sum(Q ** 2, axis=0)      # (A,)
    ss = tTt * qTq                    # (A,)
    total_ss = float(np.sum(ss)) or 1e-12
    w_norm = W / (np.linalg.norm(W, axis=0, keepdims=True) + 1e-12)
    # VIP_j = sqrt( p * sum_a (w_norm[j,a]^2 * ss[a]) / total_ss )
    vip = np.sqrt(p * (w_norm ** 2 @ ss) / total_ss)
    return vip.astype(np.float32)


# ---------------------------------------------------------------------------
# Core runner
# ---------------------------------------------------------------------------


def run_plsda(
    X: np.ndarray,
    labels: Sequence[str],
    *,
    n_components: int,
    scaling: str = "autoscale",
    cv_folds: int = 5,
    cv_stratified: bool = True,
    cv_repeats: int = 1,
    permutation_test: Optional[int] = None,
    random_state: int = 42,
) -> Dict[str, Any]:
    require("sklearn")
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.model_selection import (
        StratifiedKFold,
        KFold,
        RepeatedStratifiedKFold,
        RepeatedKFold,
    )
    from sklearn.preprocessing import StandardScaler

    X = np.asarray(X, dtype=np.float32)
    labels = list(labels)
    if len(labels) != X.shape[0]:
        raise ValueError(
            f"Number of labels ({len(labels)}) does not match samples ({X.shape[0]})."
        )
    classes = validate_class_labels(labels, min_per_class=2)
    # Count per class for CV validation
    from collections import Counter
    counts = Counter(labels)
    validate_cv_folds([counts[c] for c in classes], cv_folds)
    n, p = X.shape
    k = validate_n_components(n, p, n_components, cap=min(50, len(classes) + 20))

    # --- Preprocessing ---
    if scaling == "autoscale":
        scaler = StandardScaler()
        X_t = scaler.fit_transform(X)
    elif scaling == "mean_center":
        X_t = X - X.mean(axis=0, keepdims=True)
    else:
        X_t = X.copy()

    Y = _one_hot(labels, classes)
    y_idx = np.array([classes.index(l) for l in labels], dtype=np.int64)

    # --- Fit full model ---
    full = PLSRegression(n_components=k, scale=False)
    full.fit(X_t, Y)
    scores = np.asarray(full.x_scores_, dtype=np.float32)
    loadings = np.asarray(full.x_loadings_, dtype=np.float32)
    vip = compute_vip(full)

    # Training confusion
    y_pred_train = classes.__getitem__
    train_pred_idx = np.argmax(full.predict(X_t), axis=1)
    train_pred = [classes[i] for i in train_pred_idx]

    # --- CV ---
    def _make_splitter():
        if cv_stratified:
            if cv_repeats > 1:
                return RepeatedStratifiedKFold(
                    n_splits=cv_folds, n_repeats=cv_repeats, random_state=random_state
                )
            return StratifiedKFold(
                n_splits=cv_folds, shuffle=True, random_state=random_state
            )
        if cv_repeats > 1:
            return RepeatedKFold(
                n_splits=cv_folds, n_repeats=cv_repeats, random_state=random_state
            )
        return KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    splitter = _make_splitter()
    cv_preds = np.empty(n, dtype=object)
    # Metrics vs n_components
    rmsecv_per_k: List[float] = []
    for kk in range(1, k + 1):
        errs = []
        for train, test in splitter.split(X_t, y_idx):
            m = PLSRegression(n_components=kk, scale=False)
            m.fit(X_t[train], Y[train])
            pred = m.predict(X_t[test])
            errs.append(np.mean((pred - Y[test]) ** 2))
            if kk == k:
                pred_idx = np.argmax(pred, axis=1)
                for ti, pi in zip(test, pred_idx):
                    cv_preds[ti] = classes[pi]
        rmsecv_per_k.append(float(np.sqrt(np.mean(errs))))

    # Confusion matrices
    def _confusion(truth: Sequence[str], pred: Sequence[str]) -> List[List[int]]:
        idx = {c: i for i, c in enumerate(classes)}
        cm = [[0 for _ in classes] for _ in classes]
        for t, p_ in zip(truth, pred):
            if p_ is None:
                continue
            cm[idx[t]][idx[p_]] += 1
        return cm

    confusion_train = _confusion(labels, train_pred)
    confusion_cv = _confusion(labels, list(cv_preds))

    cv_acc = float(np.mean([a == b for a, b in zip(labels, cv_preds) if b is not None]))
    train_acc = float(np.mean([a == b for a, b in zip(labels, train_pred)]))

    # --- Permutation test (on Q² approximated by CV accuracy) ---
    perm_p = None
    perm_null: List[float] = []
    if permutation_test and permutation_test > 0:
        rng = np.random.default_rng(random_state)
        for _ in range(int(permutation_test)):
            perm_labels = rng.permutation(labels)
            perm_Y = _one_hot(list(perm_labels), classes)
            # Simple CV accuracy over one split for speed
            split = next(iter(_make_splitter().split(X_t, [classes.index(l) for l in perm_labels])))
            train, test = split
            m = PLSRegression(n_components=k, scale=False)
            m.fit(X_t[train], perm_Y[train])
            pred_idx = np.argmax(m.predict(X_t[test]), axis=1)
            pred = [classes[i] for i in pred_idx]
            acc = float(np.mean([classes[i] == p_ for i, p_ in zip(
                [classes.index(l) for l in np.array(perm_labels)[test]], pred
            )]))
            perm_null.append(acc)
        perm_null_arr = np.asarray(perm_null, dtype=np.float32)
        # One-sided p-value: fraction of null >= observed
        perm_p = float((perm_null_arr >= cv_acc).mean())

    return {
        "method": "plsda",
        "classes": classes,
        "n_components": int(k),
        "scores": scores,
        "loadings": loadings,
        "vip_scores": vip,
        "confusion_train": confusion_train,
        "confusion_cv": confusion_cv,
        "train_accuracy": train_acc,
        "cv_accuracy": cv_acc,
        "rmsecv_per_k": rmsecv_per_k,
        "permutation_p_value": perm_p,
        "permutation_null": perm_null,
        "scaling": scaling,
        "cv_folds": int(cv_folds),
        "cv_stratified": bool(cv_stratified),
        "cv_repeats": int(cv_repeats),
        "random_state": int(random_state),
    }
