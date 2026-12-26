"""
PLS-DA and the other classifiers: the share of right answers on the screen is the one for
spectra that had no part in anything the model learned.
"""
import re

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from core.multivariate import MvaError
from core.multivariate.preprocessing import Preprocess
from core.multivariate.supervised import PlsDa, Trained, _classifier, by_chance, run_classifier
from tests.test_multivariate_data import SHIFT, band, build, figure, fit_map, height, load, load_layout, run

METHODS = {
    "plsda": {},
    "svm": {"kernel": "rbf", "C": 1.0},
    "random_forest": {"n_estimators": 40, "max_depth": None, "min_samples_leaf": 1},
    "logistic_regression": {"C": 1.0, "penalty": "l2", "max_iter": 500},
    "knn": {"n_neighbors": 3, "weights": "uniform", "metric": "euclidean"},
    "gradient_boosting": {"n_estimators": 20, "learning_rate": 0.1, "max_depth": 3},
}
NAMES = ["silicon", "graphene", "sulfide"]


def classes(sizes=(24, 20, 16), distance=1.0, features=40, seed=0):
    """One spectrum with noise; the classes differ in the first features, one feature each."""
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(len(sizes)), sizes)
    X = 100.0 + 30.0 * np.sin(np.arange(features)) + rng.normal(0.0, 1.0, (len(y), features))
    X[:, :4] += distance * 4.0 * np.eye(len(sizes), 4)[y]
    order = rng.permutation(len(y))
    return X[order], y[order]


def folds_of(X, y, folds=5, repeats=1):
    return list(RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=42).split(X, y))


# ---------------------------------------------------------------------------
# What is tested has not been seen
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("method", METHODS)
def test_preprocessing_and_model_learn_from_the_training_spectra_only(method, monkeypatch):
    X, y = classes()
    fitted = []
    monkeypatch.setattr(Preprocess, "fit",
                        lambda self, rows, original=Preprocess.fit: fitted.append(len(rows)) or original(self, rows))
    run_classifier(X, y, NAMES, method, params=METHODS[method], scaling="autoscale", row_norm="msc", folds=4,
                   repeats=2, permutations=3)
    folds = [len(train) for train, _test in folds_of(X, y, 4)]
    assert len(fitted) == 4 * 2 * (1 + 3) + 1                       # every permutation is a whole cross-validation
    assert sorted(fitted[:4]) == sorted(folds) and max(fitted[:-1]) == max(folds) < len(X)
    assert fitted[-1] == len(X)                                     # the model that is shown, not tested


def test_the_predictions_are_those_of_an_independent_calculation():
    X, y = classes(distance=0.4)
    result = run_classifier(X, y, NAMES, "knn", params=METHODS["knn"], scaling="autoscale", folds=5)
    expected = cross_val_predict(make_pipeline(StandardScaler(), KNeighborsClassifier(3)), X, y, cv=folds_of(X, y))
    table = [[int(np.sum((y == true) & (expected == predicted))) for predicted in range(3)] for true in range(3)]
    assert result["confusion_cv"] == table
    assert result["cv_accuracy"] == pytest.approx(np.mean(expected == y)) and result["cv_accuracy"] < 0.95


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("scaling", ["none", "autoscale"])
def test_random_classes_are_guessed_as_often_as_by_chance(method, scaling):
    """More features than spectra: the training spectra are learned by heart, the others are not."""
    shares, trained = [], []
    for seed in range(6):
        X = np.random.default_rng(seed).normal(100.0, 1.0, (40, 150))
        y = np.random.default_rng(100 + seed).permutation(np.repeat([0, 1], 20))
        result = run_classifier(X, y, NAMES[:2], method, params=METHODS[method], scaling=scaling, folds=5)
        shares.append(result["cv_accuracy"])
        trained.append(result["train_accuracy"])
    assert np.mean(shares) == pytest.approx(0.5, abs=0.12)
    assert np.mean(trained) > 0.75


@pytest.mark.parametrize("method", METHODS)
def test_classes_that_differ_are_told_apart(method):
    X, y = classes(distance=6.0)
    result = run_classifier(X, y, NAMES, method, params=METHODS[method], n_components=2)
    assert result["cv_accuracy"] > 0.95 and result["sizes"] == [24, 20, 16]
    assert result["largest_share"] == pytest.approx(24 / 60)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("unit", [1e-4, 1e4])
def test_the_unit_of_the_intensity_changes_no_answer(method, unit):
    X, y = classes(distance=0.5)
    params = METHODS[method]
    if method == "svm":
        params = {"kernel": "linear", "C": 0.1}
    one, other = (run_classifier(X * factor, y, NAMES, method, params=params) for factor in (1.0, unit))
    assert one["confusion_cv"] == other["confusion_cv"] and one["confusion_train"] == other["confusion_train"]


# ---------------------------------------------------------------------------
# Repeats and permutations
# ---------------------------------------------------------------------------

def test_every_repeat_counts():
    X, y = classes(distance=0.4)
    result = run_classifier(X, y, NAMES, "knn", params=METHODS["knn"], folds=5, repeats=4)
    counts = np.array(result["confusion_cv"])
    assert counts.sum(axis=1).tolist() == [4 * 24, 4 * 20, 4 * 16]
    assert result["cv_accuracy"] == pytest.approx(np.trace(counts) / counts.sum())
    by_repeat = [run_classifier(X, y, NAMES, "knn", params=METHODS["knn"], folds=5)["cv_accuracy"]]
    assert result["cv_accuracy"] != by_repeat[0]                    # the other three are not the first one again


@pytest.mark.parametrize("method", ["plsda", "knn"])
def test_the_permutation_test_counts_the_true_classes_as_one_of_the_orders(method):
    X, y = classes(sizes=(15, 15), distance=0.35)
    result = run_classifier(X, y, NAMES[:2], method, params=METHODS[method], n_components=1, permutations=60)
    null = np.array(result["permutation_null"])
    assert len(null) == 60 and np.mean(null) == pytest.approx(0.5, abs=0.06)
    assert result["permutation_p_value"] == (np.sum(null >= result["cv_accuracy"]) + 1) / 61
    # A null distribution made of single folds of 6 spectra has steps of 1/6; the whole one of 1/30.
    assert np.allclose(null * 30, np.round(null * 30)) and not np.allclose(null * 6, np.round(null * 6))


def test_the_smallest_p_value_is_one_of_the_orders():
    X, y = classes(sizes=(12, 12), distance=4.0)
    result = run_classifier(X, y, NAMES[:2], "knn", params=METHODS["knn"], permutations=19)
    assert result["cv_accuracy"] == 1.0 and result["permutation_p_value"] == pytest.approx(1 / 20)


# ---------------------------------------------------------------------------
# PLS-DA
# ---------------------------------------------------------------------------

def pls(count):
    """scikit-learn stops looking for the direction after 0.1 % when there are more than two classes."""
    return PLSRegression(count, scale=False, tol=1e-22, max_iter=100_000)


def test_pls_answers_are_those_of_a_model_with_as_many_latent_variables():
    X, y = classes(distance=0.6)
    members = np.eye(3)[y]
    model = PlsDa(5, 3).fit(X[:40], y[:40])
    answers = model.answers(X[40:])
    np.testing.assert_allclose(answers[0], np.tile(members[:40].mean(axis=0), (20, 1)))
    for count in range(1, 6):
        alone = pls(count).fit(X[:40], members[:40])
        np.testing.assert_allclose(answers[count], alone.predict(X[40:]), atol=1e-9)
    np.testing.assert_allclose(model.scores(), alone.x_scores_, atol=1e-8)


def test_the_error_of_the_cross_validation_is_the_one_of_separate_models():
    X, y = classes(distance=0.6)
    members = np.eye(3)[y]
    result = run_classifier(X, y, NAMES, "plsda", n_components=4, folds=5, repeats=2)
    for count in range(1, 5):
        wrong = [pls(count).fit(X[train], members[train]).predict(X[test]) - members[test]
                 for train, test in folds_of(X, y, 5, 2)]
        expected = np.sqrt(np.mean(np.concatenate(wrong) ** 2))
        assert result["rmsecv_per_k"][count - 1] == pytest.approx(expected, rel=1e-9)


def test_vip_is_high_where_the_classes_differ():
    X, y = classes(distance=2.0)
    vip = np.array(run_classifier(X, y, NAMES, "plsda", n_components=2)["vip_scores"])
    assert np.mean(vip ** 2) == pytest.approx(1.0)
    assert set(np.flatnonzero(vip > 1.0)) == {0, 1, 2}
    np.testing.assert_allclose(PlsDa(1, 3).fit(X, y).vip(), np.sqrt(40) * np.abs(pls(1).fit(X, np.eye(3)[y]).x_weights_[:, 0]))


@pytest.mark.parametrize("scaling", ["none", "autoscale", "pareto"])
@pytest.mark.parametrize("more", [
    lambda first, second: second - first, lambda first, second: first, lambda first, second: np.full(len(first), 6.0),
], ids=["difference", "the same", "fixed"])
def test_a_feature_that_follows_from_the_others_changes_nothing(more, scaling):
    """Two positions and their distance, or a FWHM that was fixed in the fit: with a latent variable
    for each the third one was made of rounding errors, and the answers with it."""
    rng = np.random.default_rng(3)
    y = np.repeat([0, 1], 40)
    X = np.column_stack([383.0 + 0.4 * y, 408.0 - 0.4 * y]) + rng.normal(0.0, 0.15, (80, 2))
    alone = run_classifier(X, y, NAMES[:2], "plsda", scaling=scaling, n_components=2)
    result = run_classifier(np.column_stack([X, more(*X.T)]), y, NAMES[:2], "plsda", scaling=scaling, n_components=3)
    assert alone["cv_accuracy"] > 0.95 and alone["notes"] == []
    assert result["confusion_cv"] == alone["confusion_cv"] and result["confusion_train"] == alone["confusion_train"]
    assert result["rmsecv_per_k"][1:] == pytest.approx([alone["rmsecv_per_k"][1]] * 2)
    assert result["score_names"] == ["Latent variable 1", "Latent variable 2"] and result["scores"].shape == (80, 2)
    assert result["notes"] == ["Latent variables used: 2 instead of 3, because nothing else in the features follows the classes."]


def test_a_model_with_nothing_to_learn_knows_the_sizes_of_the_classes():
    """One feature in whole numbers: in some orders of a permutation test both classes have the same mean."""
    X, y = np.array([[1.0], [4.0], [2.0], [3.0], [2.5]]), np.array([0, 0, 1, 1, 1])
    np.testing.assert_allclose(PlsDa(1, 2).fit(X, y).answers(X), np.tile([0.4, 0.6], (1, 5, 1)))
    X, y = np.arange(16.0)[:, None], np.repeat([0, 1], 8)
    result = run_classifier(X, y, NAMES[:2], "plsda", n_components=1, folds=4, permutations=200)
    assert result["cv_accuracy"] > 0.8 and result["permutation_p_value"] < 0.02
    assert np.mean(result["permutation_null"]) == pytest.approx(0.5, abs=0.06)


def test_pls_stops_when_nothing_else_follows_the_classes():
    """The second feature has nothing to do with the first one, nor with the classes."""
    X = np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]] * 4)
    y = np.array([1, 1, 0, 0] * 3 + [0, 0, 0, 0])
    model = PlsDa(2, 2).fit(X, y)
    assert model.scores().shape == (16, 1)
    np.testing.assert_allclose(model.vip(), [np.sqrt(2.0), 0.0], atol=1e-12)
    np.testing.assert_allclose(model.answers(X)[-1][:, 1], np.where(X[:, 0] > 0, 0.75, 0.0), atol=1e-12)


def test_a_small_feature_next_to_a_large_one_is_not_a_rounding_error():
    """Without scaling: an area that says nothing about the classes, and a ratio that differs between them."""
    rng = np.random.default_rng(5)
    y = np.repeat([0, 1], 20)
    X = np.column_stack([rng.normal(5e8, 1e8, 40), 0.01 + 0.001 * y + rng.normal(0, 1e-4, 40)])
    result = run_classifier(X, y, NAMES[:2], "plsda", n_components=2, scaling="none")
    assert result["cv_accuracy"] == 1.0 and result["notes"] == []


def test_the_same_spectra_in_both_classes_are_explained():
    X, _y = classes()
    with pytest.raises(MvaError) as error:
        run_classifier(np.tile(X, (2, 1)), np.repeat([0, 1], len(X)), NAMES[:2], "plsda")
    assert str(error.value) == "The classes have the same mean in every feature: PLS-DA cannot tell them apart."


def test_a_forest_adds_up_its_votes_in_the_same_order_every_time():
    """Parts of a vote do not add up to the same last digit in every order, and that can decide a tie."""
    X, y = np.random.default_rng(3).normal(size=(120, 20)), np.arange(120) % 2
    forest = Trained(X, y, "none", "none", _classifier("random_forest", 1, 2, {**METHODS["random_forest"], "min_samples_leaf": 5}), False)
    votes = [forest.model.predict_proba(np.tile(X, (30, 1))) for _ in range(20)]
    assert all(np.array_equal(again, votes[0]) for again in votes)


@pytest.mark.parametrize("method, params", [
    ("random_forest", METHODS["random_forest"]), ("gradient_boosting", METHODS["gradient_boosting"]),
    ("logistic_regression", METHODS["logistic_regression"]), ("svm", {"kernel": "linear", "C": 1.0}),
    ("logistic_regression", {"C": 1.0, "penalty": "l1", "max_iter": 5000}),
])
def test_the_importance_points_to_the_features_that_differ(method, params):
    X, y = classes(distance=3.0)
    X[:, 1] *= 1000.0                                               # another unit makes no feature more important
    result = run_classifier(X, y, NAMES, method, params=params, scaling="autoscale")
    assert set(np.argsort(result["feature_importance"])[-3:]) == {0, 1, 2}


def test_when_nothing_tells_the_classes_apart_no_feature_is_important():
    """Every branch of a tree is as bad as the others: the importance was not a number, and the figure an error."""
    X, _y = classes()
    result = run_classifier(np.tile(X, (2, 1)), np.repeat([0, 1], len(X)), NAMES[:2], "gradient_boosting",
                            params=METHODS["gradient_boosting"])
    assert result["feature_importance"] == [0.0] * X.shape[1]


def test_methods_without_an_importance_do_not_invent_one():
    X, y = classes()
    for method in ("svm", "knn"):
        assert run_classifier(X, y, NAMES, method, params=METHODS[method])["feature_importance"] is None


# ---------------------------------------------------------------------------
# What cannot be computed is explained
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("method, options, sentence", [
    ("plsda", dict(folds=17), "The number of folds can be from 2 to 16, the number of spectra of the smallest class "
                              "('sulfide')."),
    ("plsda", dict(n_components=0), "With these spectra and features the number of latent variables can be from 1 to 40."),
    ("knn", dict(params={"n_neighbors": 50, "weights": "uniform", "metric": "euclidean"}),
     "With these classes and folds the number of neighbours can be from 1 to 48."),
    ("svm", dict(params={"kernel": "rbf", "C": 0.0}), "C can be from 1e-05 to 100000."),
    ("plsda", dict(repeats=0), "The number of repeats can be from 1 to 100."),
    ("random_forest", dict(params={**METHODS["random_forest"], "max_depth": 0}),
     "The depth of a tree can be from 1 to 1000."),
])
def test_limits_are_told_in_words(method, options, sentence):
    X, y = classes()
    with pytest.raises(MvaError) as error:
        run_classifier(X, y, NAMES, method, **{"params": METHODS[method], **options})
    assert str(error.value) == sentence


def test_the_largest_number_of_neighbours_and_latent_variables_works():
    X, y = classes(sizes=(5, 4, 4), features=30)
    for method, limit in (("knn", 9), ("plsda", 8)):
        params = {"n_neighbors": limit, "weights": "uniform", "metric": "euclidean"}
        run_classifier(X, y, NAMES, method, params=params, n_components=limit, folds=4)
        with pytest.raises(MvaError, match=f"to {limit}"):
            run_classifier(X, y, NAMES, method, params={**params, "n_neighbors": limit + 1}, n_components=limit + 1, folds=4)


class Stopped(Exception):
    pass


@pytest.mark.parametrize("method", ["plsda", "knn"])
def test_the_page_can_follow_every_model_and_stop_before_the_next_one(method):
    X, y = classes()
    options = dict(params={"n_neighbors": 5, "weights": "uniform", "metric": "euclidean"}, folds=3, repeats=2, permutations=1)
    said = []
    run_classifier(X, y, NAMES, method, **options, report=said.append)
    assert said == [*(f"Cross-validation, model {number} of 6" for number in range(1, 7)),
                    *(f"Permutation 1 of 1, model {number} of 6" for number in range(1, 7)), "Learning from all the spectra"]
    for last in (4, 9):
        heard = []

        def report(message):
            heard.append(message)
            if len(heard) == last:
                raise Stopped()

        with pytest.raises(Stopped):
            run_classifier(X, y, NAMES, method, **options, report=report)
        assert heard == said[:last]


# ---------------------------------------------------------------------------
# Through the page
# ---------------------------------------------------------------------------

@pytest.fixture
def matrix(client):
    """The map of 5 x 4 pixels, with the pixel 6 left out."""
    load_layout(client, "row by row", replaced={(-2.0, 13.0): np.full(len(SHIFT), 100.0)})
    return build(client)["feature_matrix_id"]


def request(matrix, **more):
    halves = [{"name": "low", "color": "#112233", "row_ids": list(range(10))},
              {"name": "high", "color": "#445566", "row_ids": list(range(10, 20))}]
    return {"feature_matrix_id": matrix, "classes": halves, "cv_folds": 3, "n_components": 2, **more}


def test_the_page_says_what_the_numbers_are(client, matrix):
    result = run(client, "plsda", **request(matrix, cv_repeats=2, permutation_test=9))
    facts = {fact["label"]: fact["value"] for fact in result["facts"]}
    assert facts["Data"] == "19 spectra, 101 Raman shifts" and facts["Normalisation and scaling"] == "none"
    assert facts["Classes"] == "low: 9, high: 10"
    assert facts["Right for spectra it had not seen"].endswith("% (3 folds, repeated 2 times)")
    assert facts["Right by always answering 'high'"] == "52.6 %"
    assert facts["Permutation test"].endswith("(9 times with the classes shuffled)")
    assert "1 of the chosen spectra have no features and were not used." in result["notes"]
    assert result["views"] == ["confusion_cv", "scores", "vip", "confusion_train", "rmsecv", "permutation"]


def test_a_result_that_can_be_chance_says_so(client):
    """Four right answers of six are no result, and what such classes differ in is noise."""
    noise = np.random.default_rng(5)
    for spectra, apart in ((6, 0.0), (6, 40.0), (3, 40.0)):
        shift = np.arange(300.0, 360.0)
        table = 100 + noise.normal(0, 1, (len(shift), 2 * spectra)) + np.outer(band(330.0, 6.0, apart, shift), np.arange(2 * spectra) < spectra)
        load(client, "\n".join("\t".join(map(str, row)) for row in np.column_stack([shift, table]).round(3)).encode())
        halves = [{"name": name, "row_ids": rows.tolist()} for name, rows in zip(("thin", "thick"), np.arange(2 * spectra).reshape(2, -1))]
        result = run(client, "plsda", feature_matrix_id=build(client)["feature_matrix_id"], classes=halves, cv_folds=3, n_components=1)
        said = [note for note in result["notes"] if "clearly better" in note]
        text = client.post("/api/assistant/run", json={"function": "describe_groups"}).json()["text"]
        if apart:                       # all right: 1 in 64 by chance for six spectra, 1 in 4096 for twelve
            assert said == [] and "What the classes differ in most: 3" in text
        else:
            assert re.fullmatch(r"With these 12 spectra it is not clearly better than always answering 'thin' \(p = [\d.]+\)\.", said[0])
            assert "differ in most" not in text and "not clearly better than always answering 'thin'" in text


@pytest.mark.parametrize("right, sizes, p", [(4, (3, 3), 22 / 64), (6, (3, 3), 1 / 64), (0, (3, 3), 1.0), (90, (90, 10), 0.583)])
def test_the_chance_of_so_many_right_answers(right, sizes, p):
    result = {"sizes": list(sizes), "cv_accuracy": right / sum(sizes), "largest_share": max(sizes) / sum(sizes)}
    assert by_chance(result) == pytest.approx(p, abs=1e-3)


def test_one_latent_variable_is_shown_along_the_spectra(client):
    """What is left of a height and a FWHM that was fixed."""
    load_layout(client, "row by row")
    fit_map(client)
    fixed = build(client, mode="peak_params", peak_params={
        "parameters": ["peak1_amp"], "derived": [{"name": "fixed", "expression": "0 * peak1_amp + 6"}]})
    result = run(client, "plsda", **request(fixed["feature_matrix_id"]))
    facts = {fact["label"]: fact["value"] for fact in result["facts"]}
    assert facts["Smallest error"] == "with 1 latent variable"
    chart = figure(client, result["model_id"], "scores")
    assert chart["layout"]["xaxis"]["title"]["text"] == "Spectrum #"
    assert chart["layout"]["yaxis"]["title"]["text"] == "Latent variable 1"
    assert len(figure(client, result["model_id"], "rmsecv")["data"][0]["y"]) == 2


def test_the_figures_show_the_classes(client, matrix):
    model = run(client, "plsda", **request(matrix))["model_id"]
    low, high = figure(client, model, "scores")["data"]
    assert [low["name"], high["name"]] == ["low", "high"] and low["marker"]["color"] == "#112233"
    assert {pixel for pixel, *_place in low["customdata"]} == set(range(10)) - {6}
    vip = figure(client, model, "vip")["data"][0]
    assert vip["x"] == pytest.approx(list(SHIFT))                   # the Raman shift, not the number of the feature
    share = figure(client, model, "confusion_cv")["data"][0]
    assert share["x"] == share["y"] == ["low", "high"]
    assert [sum(row) for row in share["z"]] == pytest.approx([100.0, 100.0])


@pytest.mark.parametrize("groups, sentence", [
    ([("a", [0, 1, 2])], "Define at least two classes."),
    ([("a", [0, 1, 2]), ("a", [3, 4, 5])], "Two classes are called 'a'. Give them different names."),
    ([("a", [0, 1, 2]), (" ", [3, 4, 5])], "Give every class a name."),
    ([("a", [0, 1, 2]), ("b", [])], "The class 'b' has no spectra."),
    ([("a", [0, 1, 2]), ("b", [2, 3, 4])], "Spectrum #2 is in two classes, 'a' and 'b'."),
    ([("a", [0, 1, 2]), ("b", [18, 19, 20])], "The spectra are numbered from 0 to 19: 20 in 'b' is not one of them."),
])
def test_classes_that_cannot_be_used_are_explained(client, matrix, groups, sentence):
    reply = client.post("/api/mva/plsda/run", json=request(
        matrix, classes=[{"name": name, "row_ids": pixels} for name, pixels in groups]))
    assert reply.status_code == 400 and reply.json()["detail"] == sentence


def test_a_class_of_left_out_spectra_is_explained(client, matrix):
    halves = [{"name": "a", "row_ids": [0, 1, 2]}, {"name": "b", "row_ids": [5, 6]}]
    assert run(client, "plsda", "error", **request(matrix, classes=halves, cv_folds=2)) == \
        "The class 'b' needs at least 2 spectra."


def test_every_method_of_the_page_runs_on_peak_parameters(client):
    """Also the logistic regression, which failed with every setting."""
    places = load_layout(client, "from the top")
    fit_map(client)
    matrix = build(client, mode="peak_params", peak_params={"parameters": ["peak1_amp", "peak2_amp", "peak1_fwhm"]})
    tall = [height(*place) > 400 for place in places]
    groups = [{"name": name, "row_ids": [p for p, t in enumerate(tall) if t == wanted]}
              for name, wanted in (("small", False), ("tall", True))]
    for method in METHODS:
        result = run(client, "plsda", **request(matrix["feature_matrix_id"], classes=groups, method=method,
                                                n_components=1, preprocessing={"scaling": "autoscale"}))
        assert "confusion_cv" in result["views"]
        assert ("vip" in result["views"]) == (method not in ("svm", "knn"))
        for view in result["views"]:
            assert figure(client, result["model_id"], view)["data"]
