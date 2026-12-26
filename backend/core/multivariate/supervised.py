"""
Learning to tell classes of spectra apart, and testing it on spectra it has not seen.

Whatever comes from the data is learned from the training spectra only, the preprocessing
as well: with one mean taken over all spectra the test already knows a part of the answer.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence

import numpy as np
from scipy.special import bdtrc

from core.multivariate import LIBRARIES, MvaError, check_range
from core.multivariate.decomposition import MAX_COMPONENTS, fewer_note
from core.multivariate.embedding import SEED
from core.multivariate.preprocessing import Preprocess

Report = Callable[[str], None]

# These take the features as they were prepared. For the others every feature is centred, and the table divided by one
# number: the penalty of an SVM and the thresholds of a tree would mean something else for every unit of the intensity.
AS_PREPARED = ("plsda", "knn")              # the angle between two spectra needs their zero


class LatentVariable(NamedTuple):
    weight: np.ndarray          # its direction, with a length of 1
    score: np.ndarray           # of every training spectrum
    loading: np.ndarray         # what a spectrum with a score of 1 contains of it
    answer: np.ndarray          # what a score of 1 adds to the answer for every class


class PlsDa:
    """PLS regression on one column per class; the class with the highest answer wins.

    Every latent variable is the direction that follows the classes most in what the ones before it
    have left of the table. The one of scikit-learn does not stop when nothing left does: it goes on
    with the rounding errors, which spoil the others, or divides by zero.
    """

    def __init__(self, n_components: int, n_classes: int):
        self.n_components, self.n_classes = n_components, n_classes

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PlsDa":
        members = np.eye(self.n_classes)[y]
        self._middle, self._share = X.mean(axis=0), members.mean(axis=0)
        left, members = X - self._middle, members - self._share
        # Less than this is rounding errors. Every feature has its own: a ratio next to a large area counts too.
        nothing = 1e-9 * np.linalg.norm(X, axis=0)[:, None] * np.linalg.norm(members)
        self.latent: List[LatentVariable] = []
        while len(self.latent) < self.n_components:
            shared = left.T @ members
            if np.all(np.abs(shared) <= nothing):
                break
            weight = np.linalg.svd(shared, full_matrices=False)[0][:, 0]
            weight = weight * np.sign(weight[np.abs(weight).argmax()])      # it and its mirror image are the same
            score = left @ weight
            size = score @ score
            self.latent.append(LatentVariable(weight, score, score @ left / size, score @ members / size))
            left -= np.outer(score, self.latent[-1].loading)
        return self

    def answers(self, X: np.ndarray) -> np.ndarray:
        """(latent variables used, spectrum, class), from none of them to all."""
        left, answers = X - self._middle, [np.tile(self._share, (len(X), 1))]
        for latent in self.latent:
            score = left @ latent.weight
            left -= np.outer(score, latent.loading)
            answers.append(answers[-1] + np.outer(score, latent.answer))
        return np.array(answers)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.answers(X)[-1].argmax(axis=1)

    def scores(self) -> np.ndarray:
        return np.column_stack([latent.score for latent in self.latent])

    def vip(self) -> np.ndarray:
        """Variable importance in projection: the mean of its squares is 1."""
        explained = [np.sum(latent.score ** 2) * np.sum(latent.answer ** 2) for latent in self.latent]
        squares = np.array([latent.weight for latent in self.latent]) ** 2
        return np.sqrt(squares.shape[1] * np.average(squares, axis=0, weights=explained))


def _classifier(method: str, n_components: int, n_classes: int, params: Dict[str, Any]):
    if method == "plsda":
        return PlsDa(n_components, n_classes)
    if method == "svm":
        with LIBRARIES:
            from sklearn.svm import SVC
        return SVC(kernel=params["kernel"], C=params["C"], random_state=SEED)
    if method == "random_forest":
        with LIBRARIES:
            from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(params["n_estimators"], max_depth=params["max_depth"],
                                      min_samples_leaf=params["min_samples_leaf"], random_state=SEED, n_jobs=-1)
    if method == "logistic_regression":
        with LIBRARIES:
            from sklearn.linear_model import LogisticRegression
        return LogisticRegression(alpha=1.0 / params["C"], l1_ratio=1.0 if params["penalty"] == "l1" else 0.0,
                                  max_iter=params["max_iter"], random_state=SEED)
    if method == "knn":
        with LIBRARIES:
            from sklearn.neighbors import KNeighborsClassifier
        return KNeighborsClassifier(params["n_neighbors"], weights=params["weights"], metric=params["metric"])
    with LIBRARIES:
        from sklearn.ensemble import GradientBoostingClassifier
    # All of a thousand features at every branch would take minutes for a result that is no better.
    return GradientBoostingClassifier(n_estimators=params["n_estimators"], learning_rate=params["learning_rate"],
                                      max_depth=params["max_depth"], max_features="sqrt", random_state=SEED)


class Trained:
    """The preprocessing and the classifier, learned from the same spectra."""

    def __init__(self, X: np.ndarray, y: np.ndarray, row_norm: str, scaling: str, model, unit_free: bool):
        self._prepare = Preprocess(row_norm, scaling).fit(X)
        self._middle, self._size = 0.0, 1.0
        if unit_free:
            table = self._prepare.transform(X)
            self._middle, self._size = table.mean(axis=0), np.sqrt(table.var(axis=0).mean())
        self.model = model.fit(self.table(X), y)
        if hasattr(self.model, "n_jobs"):
            self.model.n_jobs = 1               # threads add up the votes of a forest in any order, which can decide a tie

    def table(self, X: np.ndarray) -> np.ndarray:
        return (self._prepare.transform(X) - self._middle) / self._size

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(self.table(X))


def _splits(y: np.ndarray, folds: int, repeats: int):
    """Every class has its share in every fold; every repeat puts each spectrum in one of them."""
    with LIBRARIES:
        from sklearn.model_selection import RepeatedStratifiedKFold

    return RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=SEED).split(np.zeros(len(y)), y)


def _importance(trained: Trained, X: np.ndarray) -> Optional[np.ndarray]:
    """How much a feature counts in the decision, for the methods that can tell."""
    model = trained.model
    if hasattr(model, "feature_importances_"):
        return np.nan_to_num(model.feature_importances_)        # not a number when no branch tells anything apart
    if hasattr(model, "coef_"):             # for a change of the feature by its own deviation
        return np.abs(model.coef_).mean(axis=0) * trained.table(X).std(axis=0)
    return None


_LIMITS = {
    "C": (1e-5, 1e5, "C"),
    "n_estimators": (1, 5000, "The number of trees"),
    "max_depth": (1, 1000, "The depth of a tree"),
    "min_samples_leaf": (1, 1000, "The number of spectra per leaf"),
    "learning_rate": (1e-4, 10, "The learning rate"),
    "max_iter": (1, 100_000, "The number of iterations"),
}


def _check(method: str, sizes: Sequence[int], classes: Sequence[str], n_features: int, n_components: int,
           params: Dict[str, Any], folds: int, repeats: int, permutations: int) -> None:
    smallest = int(np.argmin(sizes))
    if sizes[smallest] < 2:
        raise MvaError(f"The class '{classes[smallest]}' needs at least 2 spectra.")
    if not 2 <= folds <= sizes[smallest]:
        raise MvaError(f"The number of folds can be from 2 to {sizes[smallest]}, the number of spectra of the "
                       f"smallest class ('{classes[smallest]}').")
    check_range(repeats, 1, 100, "The number of repeats")
    check_range(permutations, 0, 10_000, "The number of permutations")
    for name, limits in _LIMITS.items():
        if params.get(name) is not None:
            check_range(params[name], *limits)
    n = sum(sizes)
    training = n - -(-n // folds)               # without the largest fold
    if method == "plsda":
        check_range(n_components, 1, min(training - 1, n_features, MAX_COMPONENTS),
                    "With these spectra and features the number of latent variables")
    if method == "knn":
        check_range(params["n_neighbors"], 1, training, "With these classes and folds the number of neighbours")


def by_chance(result: Dict[str, Any]) -> float:
    """How likely it is to be right as often as in the cross-validation by always giving the most frequent class."""
    spectra = sum(result["sizes"])
    return float(bdtrc(round(result["cv_accuracy"] * spectra) - 1, spectra, result["largest_share"]))


def run_classifier(
    X: np.ndarray, y: np.ndarray, classes: Sequence[str], method: str, *, row_norm: str = "none",
    scaling: str = "none", n_components: int = 3, params: Optional[Dict[str, Any]] = None, folds: int = 5,
    repeats: int = 1, permutations: int = 0, report: Report = lambda message: None,
) -> Dict[str, Any]:
    """``y[i]`` is the number of the class of row ``i`` in ``classes``."""
    params = params or {}
    sizes = np.bincount(y, minlength=len(classes)).tolist()
    _check(method, sizes, classes, X.shape[1], n_components, params, folds, repeats, permutations)

    def learn(rows, truth) -> Trained:
        return Trained(X[rows], truth[rows], row_norm, scaling,
                       _classifier(method, n_components, len(classes), params), unit_free=method not in AS_PREPARED)

    def predictions(truth: np.ndarray, what: str, watch=lambda trained, test: None) -> np.ndarray:
        """(repeat, spectrum): the class given by a model that has not seen the spectrum."""
        predicted = np.empty((repeats, len(y)), dtype=int)
        for number, (train, test) in enumerate(_splits(truth, folds, repeats)):
            report(f"{what}, model {number + 1} of {folds * repeats}")      # this is also where it is stopped
            trained = learn(train, truth)
            predicted[number // folds, test] = trained.predict(X[test])
            watch(trained, test)
        return predicted

    def confusion(predicted: np.ndarray) -> List[List[int]]:
        counts = np.zeros((len(classes), len(classes)), dtype=int)
        np.add.at(counts, (np.broadcast_to(y, predicted.shape), predicted), 1)
        return counts.tolist()

    errors = np.zeros(n_components)

    def add_errors(trained: Trained, test: np.ndarray) -> None:
        wrong = trained.model.answers(trained.table(X[test])) - np.eye(len(classes))[y[test]]
        squares = np.sum(wrong ** 2, axis=(1, 2))
        # The first one is the error without any; more than there are change nothing.
        errors[:] += np.pad(squares, (0, n_components + 1 - len(squares)), mode="edge")[1:]

    predicted = predictions(y, "Cross-validation", *([add_errors] if method == "plsda" else []))
    accuracy = float(np.mean(predicted == y))

    null: List[float] = []
    rng = np.random.default_rng(SEED)
    for number in range(permutations):
        shuffled = rng.permutation(y)
        null.append(float(np.mean(predictions(shuffled, f"Permutation {number + 1} of {permutations}") == shuffled)))

    report("Learning from all the spectra")
    final = learn(slice(None), y)
    seen = final.predict(X)
    result: Dict[str, Any] = {
        "classes": list(classes), "sizes": sizes,
        "cv_accuracy": accuracy, "train_accuracy": float(np.mean(seen == y)),
        "largest_share": max(sizes) / len(y),
        "confusion_cv": confusion(predicted), "confusion_train": confusion(seen[None]),
        "permutation_null": null,
        # The true classes are one of the possible orders: p is never 0.
        "permutation_p_value": (sum(value >= accuracy for value in null) + 1) / (permutations + 1) if null else None,
        "notes": [],
    }
    if method == "plsda":
        used = len(final.model.latent)
        if not used:
            raise MvaError("The classes have the same mean in every feature: PLS-DA cannot tell them apart.")
        result.update(
            scores=final.model.scores(), vip_scores=final.model.vip().tolist(),
            score_names=[f"Latent variable {j + 1}" for j in range(used)],
            rmsecv_per_k=np.sqrt(errors / (repeats * len(y) * len(classes))).tolist(),
            notes=fewer_note("Latent variables", used, n_components, "nothing else in the features follows the classes"))
    else:
        importance = _importance(final, X)
        result["feature_importance"] = None if importance is None else importance.tolist()
    if method == "logistic_regression" and np.max(final.model.n_iter_) >= params["max_iter"]:
        result["notes"].append("Logistic regression was still improving when it stopped: allow more iterations.")
    return result
