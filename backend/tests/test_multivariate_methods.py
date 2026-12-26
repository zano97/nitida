"""
The methods of the multivariate page against answers that are known: formulas written
out, independent implementations, and mixtures and groups that were made for the test.
"""
import itertools
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_samples

from core.multivariate import MvaError, clustering
from core.multivariate.clustering import run_clustering
from core.multivariate.correlation import correlate_features, correlate_targets
from core.multivariate.decomposition import run_mcr, run_nmf, run_pca, run_vca
from core.multivariate.embedding import run_tsne, run_umap
from core.multivariate.preprocessing import Preprocess
from tests.test_multivariate_data import band

SHIFT = np.linspace(300.0, 1700.0, 281)
PURE = np.array([
    band(520, 20, shift=SHIFT) + band(950, 60, 0.3, SHIFT),
    band(384, 25, 0.8, SHIFT) + band(406, 25, 1.0, SHIFT),
    band(1350, 60, shift=SHIFT) + band(1580, 50, 0.8, SHIFT),
])
UNITS = [1e-6, 1.0, 1e6]


def sentence(function, *args, **options):
    with pytest.raises(MvaError) as error:
        function(*args, **options)
    return str(error.value)


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

@pytest.fixture
def table():
    """Spectra of different thickness on different backgrounds."""
    rng = np.random.default_rng(3)
    return 40.0 + rng.uniform(5, 50, (30, 1)) + rng.uniform(20, 200, (30, 1)) * PURE[0] + rng.normal(0, 1, (30, 281))


ROWS = {
    "total_area": lambda row: row / np.sum(np.abs(row)),
    "max": lambda row: row / np.max(np.abs(row)),
    "vector": lambda row: row / np.sqrt(np.sum(row ** 2)),
    "snv": lambda row: (row - np.mean(row)) / np.std(row, ddof=1),
}
COLUMNS = {
    "none": lambda column: column,
    "autoscale": lambda column: (column - np.mean(column)) / np.std(column, ddof=1),
    "pareto": lambda column: (column - np.mean(column)) / np.sqrt(np.std(column, ddof=1)),
}


@pytest.mark.parametrize("row_norm", ROWS)
@pytest.mark.parametrize("scaling", COLUMNS)
def test_first_every_spectrum_then_every_feature(table, row_norm, scaling):
    rows = np.array([ROWS[row_norm](row) for row in table])
    with np.errstate(invalid="ignore"):         # the maximum is 1 in every spectrum: 0 / 0 at its place
        expected = np.nan_to_num([COLUMNS[scaling](column) for column in rows.T]).T
    np.testing.assert_allclose(Preprocess(row_norm, scaling).fit_transform(table), expected, rtol=1e-9, atol=1e-9)


def test_msc_removes_offset_and_slope_against_the_mean_spectrum(table):
    mean = table.mean(axis=0)
    expected = []
    for row in table:
        slope, offset = np.polyfit(mean, row, 1)
        expected.append((row - offset) / slope)
    np.testing.assert_allclose(Preprocess("msc").fit_transform(table), expected, rtol=1e-9)


@pytest.mark.parametrize("row_norm", ["none", "msc", "snv"])
def test_new_spectra_are_treated_with_what_was_learned(table, row_norm):
    """Nothing of the last five spectra may be in the numbers of the first ones, nor in the scale."""
    prepared = Preprocess(row_norm, "autoscale").fit(table[:25])
    alone = prepared.transform(table[25:26])
    np.testing.assert_allclose(prepared.transform(table[25:])[0], alone[0])
    rows = np.vstack([Preprocess(row_norm).fit(table[:25]).transform(table[:25])])
    np.testing.assert_allclose(prepared.transform(table[:25]), (rows - rows.mean(axis=0)) / rows.std(axis=0, ddof=1))


def test_what_is_the_same_everywhere_stays_zero_and_does_not_become_noise(table):
    constant = table.copy()
    constant[:, 7] = 1e6 + np.random.default_rng(0).normal(0, 1e-9, 30)         # but for rounding errors
    scaled = Preprocess("none", "autoscale").fit_transform(constant)
    assert np.all(scaled[:, 7] == 0) and np.isfinite(scaled).all()
    table[4] = 250.0
    assert np.all(Preprocess("snv").fit_transform(table)[4] == 0)
    table[4] = 0.0
    for row_norm in ("total_area", "max", "vector"):
        assert np.all(Preprocess(row_norm).fit_transform(table)[4] == 0)


@pytest.mark.parametrize("unit", UNITS)
@pytest.mark.parametrize("row_norm, scaling", [("snv", "none"), ("vector", "autoscale"), ("none", "autoscale")])
def test_counts_or_counts_per_second_are_the_same_after_scaling(table, unit, row_norm, scaling):
    one, other = (Preprocess(row_norm, scaling).fit_transform(table * factor) for factor in (1.0, unit))
    np.testing.assert_allclose(other, one, rtol=1e-7, atol=1e-7)


def test_a_preprocessing_that_makes_no_sense_is_explained(table):
    noise = np.random.default_rng(5).normal(0, 1, (30, 281))
    assert sentence(Preprocess("msc").fit, noise).endswith("have nothing in common with it. Use SNV instead.")
    assert sentence(Preprocess("max").fit, np.outer([1.0, 2.0, 3.0], PURE[0])) == \
        "After this preprocessing all spectra are the same: there is nothing left to compare."


# ---------------------------------------------------------------------------
# PCA
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("shape", [(60, 25), (25, 60)])
def test_pca_is_the_one_of_an_independent_implementation(shape):
    X = np.random.default_rng(1).normal(10.0, 1.0, shape) @ np.diag(np.linspace(1, 4, shape[1]))
    result, expected = run_pca(X, 6), PCA(6, svd_solver="full").fit(X)
    sign = np.sign(np.sum(result["loadings"].T * expected.components_, axis=1))
    np.testing.assert_allclose(result["loadings"].T, expected.components_ * sign[:, None], atol=1e-10)
    np.testing.assert_allclose(result["scores"], expected.transform(X) * sign, atol=1e-9)
    np.testing.assert_allclose(result["explained_variance_ratio"], expected.explained_variance_ratio_)
    np.testing.assert_allclose(result["cumulative_evr"], np.cumsum(expected.explained_variance_ratio_))
    largest = np.argmax(np.abs(result["loadings"]), axis=0)
    assert np.all(result["loadings"][largest, range(6)] > 0)                    # the sign is always the same one


def test_all_components_together_are_the_data():
    X = np.random.default_rng(2).normal(5.0, 1.0, (12, 30))
    result = run_pca(X, 11)
    np.testing.assert_allclose(result["scores"] @ result["loadings"].T + X.mean(axis=0), X, atol=1e-10)
    assert result["cumulative_evr"][-1] == pytest.approx(1.0)


@pytest.mark.parametrize("components", [2, 5, 20])
def test_the_broken_stick_does_not_depend_on_how_many_components_are_shown(components):
    """Two strong directions in noise of 30 features."""
    rng = np.random.default_rng(4)
    X = rng.normal(0, 1, (200, 30)) + rng.normal(0, 9, (200, 1)) * np.eye(30)[3] + rng.normal(0, 7, (200, 1)) * np.eye(30)[8]
    result = run_pca(X, components)
    assert result["broken_stick_k"] == 2
    share = PCA(30).fit(X).explained_variance_ratio_
    expected = [sum(1 / i for i in range(k, 31)) / 30 for k in range(1, 31)]
    assert [bool(a > b) for a, b in zip(share[:3], expected)] == [True, True, False]


def test_a_feature_that_is_the_same_everywhere_is_no_piece_of_the_stick():
    """A FWHM that was fixed in the fit: with it the rule believed in two components, without it in none."""
    first, second = np.random.default_rng(0).normal(size=(2, 200))
    X = Preprocess("none", "autoscale").fit_transform(np.column_stack([first, 0.4 * first + second, np.full(200, 6.0)]))
    assert run_pca(X[:, :2], 2)["broken_stick_k"] == run_pca(X, 2)["broken_stick_k"] == 0


def test_the_kaiser_rule_is_only_told_for_features_with_a_variance_of_1(table):
    assert run_pca(table, 3)["kaiser_k"] is None
    scaled = Preprocess("none", "autoscale").fit_transform(table)
    assert run_pca(scaled, 3, autoscaled=True)["kaiser_k"] == np.sum(PCA().fit(scaled).explained_variance_ > 1)


def test_pca_has_no_more_components_than_there_are():
    X = np.random.default_rng(0).normal(size=(5, 30))
    assert sentence(run_pca, X, 5) == "With these features the number of components can be from 1 to 4."
    assert sentence(run_pca, X[:, :1], 2) == "With these features the number of components has to be 1."


@pytest.mark.parametrize("scaling", ["none", "autoscale"])
def test_pca_shows_no_component_made_of_rounding_errors(scaling):
    """Two positions and their distance: a map of the third component would be a picture of nothing."""
    first, second = np.random.default_rng(0).normal([383.0, 408.0], 0.02, (50, 2)).T
    X = Preprocess("none", scaling).fit_transform(np.column_stack([first, second, second - first]))
    result = run_pca(X, 3)
    assert result["scores"].shape == (50, 2) and result["loadings"].shape == (3, 2)
    assert result["score_names"] == ["PC1", "PC2"] and result["n_components"] == 2
    assert result["notes"] == ["Components used: 2 instead of 3, because the others explain nothing."]
    np.testing.assert_allclose(result["scores"] @ result["loadings"].T + X.mean(axis=0), X, atol=1e-9)
    assert run_pca(X, 2)["notes"] == []


# ---------------------------------------------------------------------------
# Pure spectra of a mixture
# ---------------------------------------------------------------------------

def mixture(n=300, noise=0.01, thickness=(1.0, 1.0), empty=0, seed=0):
    """Amounts of the three pure spectra that sum to the thickness, with a few pure pixels."""
    rng = np.random.default_rng(seed)
    amounts = rng.dirichlet([0.5] * 3, n) * rng.uniform(*thickness, (n, 1))
    amounts[:3] = np.eye(3)
    amounts[n - empty:] = 0.0
    return amounts @ PURE + rng.normal(0, noise, (n, len(SHIFT))), amounts


def recovered(result, amounts):
    """The worst agreement of a spectrum (cosine) and of an amount (correlation) with the true ones."""
    found = result["H"] / np.linalg.norm(result["H"], axis=1, keepdims=True)
    alike = found @ (PURE / np.linalg.norm(PURE, axis=1, keepdims=True)).T
    order = max(itertools.permutations(range(3)), key=lambda order: sum(alike[order[j], j] for j in range(3)))
    return min(alike[order[j], j] for j in range(3)), min(
        np.corrcoef(result["scores"][:, order[j]], amounts[:, j])[0, 1] for j in range(3))


UNMIXING = {"nmf": run_nmf, "vca": run_vca, "mcr": run_mcr}


@pytest.mark.parametrize("method", UNMIXING)
@pytest.mark.parametrize("sample", [
    dict(noise=0.0), dict(), dict(noise=0.03), dict(thickness=(0.2, 1.0)), dict(empty=60), dict(empty=60, noise=0.0),
], ids=["no noise", "1 % noise", "3 % noise", "different thickness", "empty pixels", "empty pixels, no noise"])
def test_the_pure_spectra_and_their_amounts_are_found(method, sample):
    X, amounts = mixture(**sample)
    result = UNMIXING[method](X, 3)
    spectra, concentrations = recovered(result, amounts)
    assert spectra > 0.99 and concentrations > 0.99
    assert result["scores"].min() >= 0 and result["H"].max(axis=1) == pytest.approx([1.0] * 3)
    signal = result["scores"].sum(axis=0) * np.abs(result["H"]).sum(axis=1)
    assert list(signal) == sorted(signal, reverse=True) and result["share"] == pytest.approx(signal / signal.sum())


@pytest.mark.parametrize("method", UNMIXING)
@pytest.mark.parametrize("unit", UNITS)
def test_the_unit_of_the_intensity_changes_only_the_amounts(method, unit):
    X, _amounts = mixture()
    one, other = UNMIXING[method](X, 3), UNMIXING[method](X * unit, 3)
    np.testing.assert_allclose(other["H"], one["H"], rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(other["scores"], one["scores"] * unit, rtol=1e-4, atol=1e-6 * unit)
    assert other["lof_percent"] == pytest.approx(one["lof_percent"])


@pytest.mark.parametrize("method", UNMIXING)
def test_the_lack_of_fit_is_what_the_components_do_not_describe(method):
    """Of the same data for all three, also where NMF cannot use them: the user compares the methods by it."""
    X, _amounts = mixture(noise=0.05)
    result = UNMIXING[method](X, 3)
    missing = np.linalg.norm(X - result["scores"] @ result["H"]) / np.linalg.norm(X)
    assert result["lof_percent"] == pytest.approx(100 * missing) and 5 < result["lof_percent"] < 50


@pytest.mark.parametrize("order", itertools.permutations(range(3)))
def test_vca_names_the_pixel_where_each_component_is_pure(order):
    """The components come with the largest contribution first, and not in the order in which they were found."""
    X, amounts = mixture(noise=0.0)
    amounts *= np.array([1.0, 0.6, 0.3])[list(order)]
    result = run_vca(amounts @ PURE, 3)
    assert set(result["purest_rows"]) == {0, 1, 2}
    for spectrum, row in zip(result["H"], result["purest_rows"]):
        np.testing.assert_allclose(spectrum, PURE[row] / PURE[row].max(), atol=1e-6)


@pytest.mark.parametrize("n_components", [4, 5, 6])
def test_mcr_finds_the_best_fit(n_components):
    """Least squares with the negative values set to zero afterwards got worse from step to step with spectra
    like these, of which a background took a little too much, and stopped at 1.6 times the error."""
    rng = np.random.default_rng(1)
    pure = np.array([band(place, width, size, SHIFT) for place, width, size in (
        (888, 42, 1), (1056, 49, 1), (1140, 105, 0.5), (1364, 210, 0.4), (1462, 70, 0.3))])
    X = rng.dirichlet(np.ones(5), 150) @ pure + rng.normal(0, 0.01, (150, len(SHIFT))) - 0.05 * rng.random((150, 1))
    steps = []
    result = run_mcr(X, n_components, max_iter=1000, report=steps.append)
    assert result["notes"] == [] and result["lof_percent"] <= run_nmf(X, n_components, max_iter=5000)["lof_percent"] * 1.01
    assert steps[:2] == ["MCR-ALS: step 1 of at most 1000", "MCR-ALS: step 2 of at most 1000"]


def test_mcr_is_not_worse_than_what_it_starts_from():
    X, amounts = mixture(noise=0.05, thickness=(0.2, 1.0))
    start, result = run_vca(X, 3), run_mcr(X, 3)
    assert result["lof_percent"] <= start["lof_percent"] + 0.05 and recovered(result, amounts)[0] > recovered(start, amounts)[0]
    assert result["H"].min() >= 0


@pytest.mark.parametrize("options", [dict(init="random"), dict(init="nndsvda", beta_loss="kullback-leibler", max_iter=2000)])
def test_the_other_ways_of_nmf_find_the_same_spectra(options):
    X, amounts = mixture()
    assert min(recovered(run_nmf(X, 3, **options), amounts)) > 0.98


def test_a_method_that_stopped_too_early_says_so():
    X, _amounts = mixture(noise=0.05)
    assert run_nmf(X, 3)["notes"][1:] == [] and run_mcr(X, 3)["notes"] == []
    for name, run in (("NMF", run_nmf), ("MCR-ALS", run_mcr)):
        assert run(X, 3, max_iter=2)["notes"][-1] == (
            f"{name} was still improving when it stopped after 2 iterations: allow more of them, or use fewer components.")


def test_numbers_below_zero_that_nmf_cannot_use_are_told():
    X, _amounts = mixture(noise=0.0)
    assert run_nmf(X, 3)["notes"] == []
    X[0, :100] = -5.0
    assert run_nmf(X, 3)["notes"][0] == ("NMF works on positive numbers: 0.12 % of the values were below zero and "
                                         "were set to zero.")


def test_a_mixture_has_at_least_two_components():
    X, _amounts = mixture(n=4)
    for run in UNMIXING.values():
        assert sentence(run, X, 1) == "With these features the number of components can be from 2 to 4."
        assert sentence(run, X[:, :1], 2) == "This method needs at least 2 spectra and 2 features."


# ---------------------------------------------------------------------------
# UMAP, t-SNE and clusters
# ---------------------------------------------------------------------------

def groups(sizes=(60, 40, 25), noise=0.05, seed=0):
    """Spectra of three kinds in a random order, and the kind of each."""
    rng = np.random.default_rng(seed)
    kind = rng.permutation(np.repeat([0, 1, 2], sizes))
    X = (0.1 + 0.7 * np.eye(3)[kind]) * rng.normal(1, 0.1, (len(kind), 1)) @ PURE + rng.normal(0, noise, (len(kind), 281))
    return 1000.0 * X, kind


def check_embedding(function, **options):
    X, kind = groups()
    flat = function(X, **options)
    assert flat["scores"].shape == (125, 2)
    found = KMeans(3, n_init=5, random_state=0).fit_predict(flat["scores"])
    assert adjusted_rand_score(kind, found) == 1.0
    np.testing.assert_array_equal(function(X, **options)["scores"], flat["scores"])         # the same picture again
    assert function(X, n_components=3, **options)["scores"].shape == (125, 3)
    (fact,) = flat["facts"]
    assert fact["label"] == "Worked on" and fact["value"].startswith("the first 50 principal components, 9")


def test_umap_keeps_groups_together_and_repeats_itself(capfd):
    check_embedding(run_umap)
    assert capfd.readouterr().out == ""
    X, _kind = groups()
    assert sentence(run_umap, X[:20], n_neighbors=20) == "With 20 spectra the number of neighbours can be from 2 to 19."
    assert sentence(run_umap, X, min_dist=2) == "The minimum distance can be from 0 to 1."
    assert sentence(run_umap, X[:5], n_components=3) == "UMAP in 3 dimensions needs at least 6 spectra."
    assert np.isfinite(run_umap(X[:20], n_neighbors=19)["scores"]).all()


def test_two_umaps_never_run_at_the_same_time(monkeypatch):
    """numba would end the whole program, with everything that is loaded in it."""
    import umap
    running, most, may_end = [], [], threading.Event()

    class Slow:
        def __init__(self, **_options):
            pass

        def fit_transform(self, table):
            running.append(1)
            most.append(len(running))
            may_end.wait(10)
            running.pop()
            return table[:, :2]

    def until(condition):
        limit = time.monotonic() + 10
        while not condition() and time.monotonic() < limit:
            time.sleep(0.005)

    monkeypatch.setattr(umap, "UMAP", Slow)
    first, second, third = [], [], []
    with ThreadPoolExecutor(3) as pool:
        jobs = [pool.submit(run_umap, groups()[0], report=first.append)]
        until(lambda: running)
        jobs += [pool.submit(run_umap, groups()[0], report=said.append) for said in (second, third)]
        until(lambda: second and third)
        may_end.set()
        assert all(job.result()["scores"].shape == (125, 2) for job in jobs)
    assert most == [1, 1, 1]
    assert [len(first), len(second), len(third)] == [1, 2, 2]
    assert second[0] == "Waiting for the end of another UMAP"


def test_tsne_keeps_groups_together_and_repeats_itself():
    check_embedding(run_tsne)
    X, _kind = groups()
    assert sentence(run_tsne, X[:40]) == "With 40 spectra the perplexity can be from 1 to 13."
    assert sentence(run_tsne, X[:4]) == "t-SNE needs at least 5 spectra."
    assert np.isfinite(run_tsne(X[:40], perplexity=13)["scores"]).all()


@pytest.mark.parametrize("more", [[], [2.0], [0.0]], ids=["alone", "and its double", "and a fixed one"])
def test_tsne_of_a_single_feature_says_that_it_cannot_start_from_pca(more):
    """The rounding errors in the second dimension would decide what the picture looks like."""
    X = np.random.default_rng(0).random((40, 1)) * [1.0, *more]
    assert sentence(run_tsne, X, perplexity=5) == ("t-SNE in 2 dimensions starts from 2 components of PCA, "
                                                   "and these features have only 1. Choose the random start.")
    assert np.isfinite(run_tsne(X, perplexity=5, init="random")["scores"]).all()


CLUSTERING = {
    "kmeans": {}, "spectral": {}, "hdbscan": {"min_cluster_size": 10},
    **{f"gmm, {name}": {"covariance": name} for name in ("full", "tied", "diag", "spherical")},
    **{f"agglomerative, {name}": {"linkage": name} for name in ("ward", "average", "complete")},
    "hdbscan, manhattan": {"min_cluster_size": 10, "metric": "manhattan"},
}


@pytest.mark.parametrize("unit", UNITS)
@pytest.mark.parametrize("name", CLUSTERING)
def test_known_groups_are_found_whatever_the_unit(name, unit):
    X, kind = groups()
    result = run_clustering(X * unit, name.split(",")[0], **CLUSTERING[name])
    labels = result["labels"]
    known = labels > 0
    assert adjusted_rand_score(kind[known], labels[known]) == 1.0 and known.mean() > 0.95
    assert result["sizes"] == [int(np.sum(labels == number)) for number in (1, 2, 3)]
    assert result["sizes"] == sorted(result["sizes"], reverse=True)             # 1 is the largest


def test_a_single_far_spectrum_is_noise_for_hdbscan_only():
    X, _kind = groups()
    X[17] = 3000.0 * band(800, 30, shift=SHIFT)
    result = run_clustering(X, "hdbscan", min_cluster_size=10)
    assert result["labels"][17] == -1 and sum(result["sizes"]) == np.sum(result["labels"] > 0)
    assert -1 not in run_clustering(X, "kmeans", k=4)["labels"]


def test_the_manhattan_distance_is_the_one_between_the_features():
    """Between the principal components it is another one, and 15 of these spectra would be in no group."""
    X, kind = groups(noise=0.1)
    labels = run_clustering(X, "hdbscan", min_cluster_size=10, metric="manhattan")["labels"]
    assert adjusted_rand_score(kind, labels) == 1.0


@pytest.mark.parametrize("name", CLUSTERING)
def test_the_silhouette_is_the_one_of_the_definition(name):
    """The user compares the methods by it: it is measured on the features, whatever a method works on."""
    X = groups()[0][:, ::8]
    result = run_clustering(X, name.split(",")[0], sweep=(2, 4), **CLUSTERING[name])
    labels = result["labels"]
    known = labels > 0
    expected = silhouette_samples(X[known], labels[known]).mean()
    assert result["metrics"]["silhouette"] == pytest.approx(expected, abs=1e-6)
    for entry in result["sweep"]:
        if entry["k"] == 3:
            assert entry["silhouette"] == pytest.approx(expected, abs=1e-6)


def test_the_silhouette_of_a_sample_has_a_spectrum_of_every_group(monkeypatch):
    """With one of two groups missing there is nothing to compare, and a single bright spectrum is easily missed."""
    monkeypatch.setattr(clustering, "SAMPLE", 60)
    X, kind = groups()
    X[17] = 30_000.0 * band(800, 30, shift=SHIFT)
    alone = np.where(np.arange(len(X)) == 17, 2, 1)
    assert 0.9 < clustering.silhouette(X, alone) < 1.0
    assert run_clustering(X, "kmeans", k=2)["sizes"] == [len(X) - 1, 1]
    X, labels = groups()[0], kind + 1
    whole = silhouette_samples(X, labels).mean()
    assert clustering.silhouette(X, labels) == pytest.approx(whole, abs=0.05)
    assert clustering.silhouette(X, labels) == clustering.silhouette(X, labels)
    assert clustering.silhouette(X, np.arange(len(X)) + 1) is None and clustering.silhouette(X, np.ones(len(X))) is None


@pytest.mark.parametrize("algorithm, criterion", [("kmeans", "Inertia"), ("gmm", "BIC"), ("agglomerative", None), ("spectral", None)])
def test_the_sweep_finds_the_number_of_groups(algorithm, criterion):
    X, _kind = groups()
    steps = []
    result = run_clustering(X, algorithm, k=2, sweep=(2, 6), report=steps.append)
    assert [entry["k"] for entry in result["sweep"]] == [2, 3, 4, 5, 6] and result["criterion"] == criterion
    assert max(result["sweep"], key=lambda entry: entry["silhouette"])["k"] == 3
    assert steps == [*(f"Trying {k} clusters" for k in range(2, 7)), "Grouping the spectra"]
    if algorithm == "gmm":
        assert min(result["sweep"], key=lambda entry: entry["criterion"])["k"] == 3
    assert len(result["sizes"]) == 2


@pytest.mark.parametrize("extra", [lambda one, other: np.full(120, 5.0), lambda one, other: other - one],
                         ids=["a FWHM that was fixed", "the distance"])
def test_a_feature_that_says_nothing_new_does_not_change_the_number_of_groups(extra):
    """The BIC counts the numbers that a group needs: with a dimension that does not exist it finds fewer groups."""
    rng = np.random.default_rng(1)
    kind = rng.permutation(np.repeat([0, 1, 2], 40))
    one, other = np.array([[383.0, 383.9, 384.2], [404.0, 404.2, 405.1]])[:, kind] + rng.normal(0, 0.2, (2, 120))
    X = Preprocess(scaling="autoscale").fit_transform(np.column_stack([one, other, extra(one, other)]))
    result = run_clustering(X, "gmm", sweep=(2, 6))
    assert min(result["sweep"], key=lambda entry: entry["criterion"])["k"] == 3
    assert adjusted_rand_score(kind, result["labels"]) > 0.9
    assert result["score_names"] == ["PC1", "PC2"] and result["scores"].shape == (120, 2) and result["notes"] == []


def test_clusterings_that_cannot_work_are_explained():
    X, _kind = groups(sizes=(4, 3, 3))
    for k in (1, 10):
        assert sentence(run_clustering, X, "kmeans", k=k) == "With 10 spectra the number of clusters can be from 2 to 9."
    assert sentence(run_clustering, X, "kmeans", k=3, sweep=(2, 12)) == \
        "With 10 spectra the number of clusters can be from 2 to 9."
    assert sentence(run_clustering, X, "kmeans", k=3, sweep=(6, 4)) == \
        "The numbers of clusters to try must go from a smaller to a larger one."
    assert sentence(run_clustering, X, "hdbscan", min_cluster_size=8) == \
        "With 10 spectra the size of the smallest cluster can be from 2 to 5."
    assert sentence(run_clustering, np.random.default_rng(0).normal(size=(60, 5)), "hdbscan", min_cluster_size=30) == \
        "HDBSCAN found no cluster of at least 30 spectra. Try a smaller size, or a method that is told the number of clusters."
    assert sentence(run_clustering, np.zeros((12_001, 2)), "agglomerative", k=3) == \
        "Hierarchical clustering works for up to 12000 spectra. Use k-means or HDBSCAN."


# ---------------------------------------------------------------------------
# Correlation
# ---------------------------------------------------------------------------

PAIR = {"pearson": stats.pearsonr, "spearman": stats.spearmanr, "kendall": stats.kendalltau}


@pytest.fixture
def quantities():
    """8 features and 3 targets of 40 pixels, with ties; the second target is not known everywhere."""
    rng = np.random.default_rng(6)
    features = rng.normal(0, 1, (40, 8)).round(1)
    targets = np.column_stack([features[:, 0] + rng.normal(0, 0.5, 40), -features[:, 1], rng.normal(0, 1, 40)])
    targets[[3, 10, 11], 1] = np.nan
    return features, targets


@pytest.mark.parametrize("method", PAIR)
def test_the_correlation_is_the_one_of_every_pair_alone(quantities, method):
    features, targets = quantities
    r, p, q, used = correlate_targets(features, targets, ["a", "b", "c"], method)
    assert used == [40, 37, 40]
    for i, j in itertools.product(range(8), range(3)):
        known = np.isfinite(targets[:, j])
        expected = PAIR[method](features[known, i], targets[known, j])
        assert r[i, j] == pytest.approx(expected.statistic, abs=1e-12)
        assert p[i, j] == pytest.approx(expected.pvalue, rel=1e-6, abs=1e-15)
    assert r[1, 1] == pytest.approx(-1.0) and p[1, 1] < 1e-8
    np.testing.assert_allclose(q, stats.false_discovery_control(p.ravel()).reshape(p.shape))


@pytest.mark.parametrize("method", PAIR)
def test_features_are_compared_with_each_other_once(quantities, method):
    features, _targets = quantities
    r, p, q = correlate_features(features, method)
    np.testing.assert_allclose(r, r.T)
    np.testing.assert_allclose(np.diag(r), 1.0)
    assert np.isnan(np.diag(p)).all() and np.isnan(np.diag(q)).all()
    pairs = np.triu_indices(8, 1)                                               # 28 tests, not 56 or 64
    np.testing.assert_allclose(q[pairs], stats.false_discovery_control(p[pairs]))
    np.testing.assert_allclose(q, q.T)
    np.testing.assert_allclose(r[pairs], [PAIR[method](features[:, i], features[:, j]).statistic for i, j in zip(*pairs)])


@pytest.mark.parametrize("method", PAIR)
def test_a_constant_has_no_correlation_and_is_no_test(quantities, method):
    features, targets = quantities
    features[:, 5] = 1e6
    r, p, q, _used = correlate_targets(features, targets, ["a", "b", "c"], method)
    assert np.isnan(r[5]).all() and np.isnan(p[5]).all() and np.isnan(q[5]).all()
    others = np.delete(np.arange(8), 5)
    np.testing.assert_allclose(q[others], stats.false_discovery_control(p[others].ravel()).reshape(7, 3))


@pytest.mark.parametrize("method", ["spearman", "kendall"])
def test_a_few_values_in_the_same_order_may_well_be_chance(method):
    """Five of them are once in 60 times: with the formula for many values Spearman's p would be 0."""
    for n in range(3, 13):
        order = np.arange(n, dtype=float)[:, None]
        r, p, _q, _used = correlate_targets(np.hstack([order ** 3, -order]), order, ["a"], method)
        assert r[:, 0] == pytest.approx([1.0, -1.0]) and p[:, 0] == pytest.approx(2.0 / math.factorial(n))


def test_the_p_of_a_few_ranks_is_counted_over_all_their_orders():
    rng = np.random.default_rng(8)
    features = np.column_stack([rng.normal(0, 1, (6, 3)), rng.integers(0, 3, (6, 3)), np.ones(6)])       # with ties, and a constant
    targets = np.column_stack([rng.normal(0, 1, 6), [0.0, 1.0, 1.0, 2.0, 2.0, 2.0]])
    r, p, _q, _used = correlate_targets(features, targets, ["a", "b"], "spearman")
    for i, j in itertools.product(range(6), range(2)):
        chance = [abs(stats.spearmanr(features[list(order), i], targets[:, j]).statistic) for order in itertools.permutations(range(6))]
        assert p[i, j] == pytest.approx(np.mean(np.array(chance) >= abs(r[i, j]) - 1e-9)), (i, j)
    assert np.isnan(r[6]).all() and np.isnan(p[6]).all()


@pytest.mark.parametrize("method", PAIR)
def test_that_a_quantity_agrees_with_itself_is_no_finding(quantities, method):
    """Chosen as features and as what to compare with: these pairs would make the others look better than they are."""
    features, _targets = quantities
    r, p, q, _used = correlate_targets(features, features, list("abcdefgh"), method)
    _r, alone, corrected = correlate_features(features, method)
    np.testing.assert_allclose(np.diag(r), 1.0)
    np.testing.assert_allclose(p, alone)
    np.testing.assert_allclose(q, corrected)


def test_a_quantity_with_too_few_values_does_not_stop_the_others(quantities):
    features, targets = quantities
    targets[2:, 1] = np.nan
    *found, used = correlate_targets(features, targets, ["a", "strain", "c"], "pearson")
    *others, _used = correlate_targets(features, targets[:, [0, 2]], ["a", "c"], "pearson")
    assert used == [40, 2, 40]
    for table, expected in zip(found, others):
        assert np.isnan(table[:, 1]).all()
        np.testing.assert_allclose(table[:, [0, 2]], expected)


def test_correlations_that_cannot_be_computed_are_explained(quantities):
    features, targets = quantities
    targets[2:, 1] = np.nan
    assert sentence(correlate_targets, features, targets[:, 1:2], ["strain"], "pearson") == \
        "None of the chosen quantities has a value in at least 3 of these pixels."
    assert sentence(correlate_features, np.zeros((5, 101)), "pearson") == \
        ("There are 101 features, too many to compare with each other (100 at most). Choose what to compare them with, "
         "or use bands as features.")
