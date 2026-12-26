"""
The results of the Multivariate page in words: what sets the groups apart, what each component
stands for, and how far a result can be trusted.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.signal import find_peaks
from scipy.stats import rankdata

from ai import facts, glossary
from ai.facts import CM, Screen, number
from ai.question import About, plain
from ai.references import ROUSSEEUW
from ai.writing import Report, escape
from core.expressions import identifier, names_used
from core.multivariate.supervised import by_chance
from services.map_service import tables_above_noise, visible_parameters

Artifact = Dict[str, Any]

_KINDS = {"pca": "pca", "nmf": "mixture", "vca": "mixture", "mcr": "mixture", "umap": "embedding", "tsne": "embedding"}
# The methods, by the names they have on the server, as people write them.
_METHODS = {
    "cluster_gmm": r"gaussian mixtures?|gmm|mi(?:s|sc)tur[ae] (?:di )?gaussian\w*|gau(?:ss|ß)\w* misch\w*|melange gaussien|mezcla gaussiana",
    "cluster_spectral": r"spectral clustering|clustering spettrale|spektral\w* cluster\w*",
    "cluster_kmeans": r"k-?means|k-?medie", "cluster_hdbscan": r"h?dbscan",
    "cluster_agglomerative": r"hierar\w*|gerarchic\w*|jerarquic\w*|agglomerat\w*|dendrogram\w*|ward",
    "nmf": r"nmf|non-?negative\w*", "mcr": r"mcr\w*", "vca": r"vca", "umap": r"umap", "tsne": r"t-?sne", "plsda": r"pls-?da",
    "svm": r"svm|support[ -]vector\w*", "random_forest": r"random forests?|forest|foresta casuale", "knn": r"k-?nn|nearest neighbou?rs?",
    "logistic_regression": r"logistic\w*|logistisch\w*|regressione logistica", "gradient_boosting": r"(?:gradient )?boosting",
    "pca": r"pca|principal components?|component[ei] principal[ei]|hauptkomponent\w*|composantes? principales?|componentes? principales?",
}
# Then the words that say what kind of result it is, the most particular ones first.
_WORDS = (
    (("pca",), r"loadings?|variance|varianza|varianz"),
    (("mixture",), r"pure|pur[iaeo]s?|rein\w*|endmembers?|mixtures?|miscel\w*|mischung\w*|melange|mezcla"),
    (("embedding",), r"embedding"),
    (("classes",), r"class\w*|klass\w*|clas[ei]\w*|confusion\w*|accura\w*|genauigkeit|precision"),
    (("clusters",), r"cluster\w*|group\w*|grupp\w*|grup[oi]\w*|regions?|regioni|zon[ae]s?"),
    (("pca", "mixture"), r"components?|component[ei]s?|komponent\w*|composantes?|scores?"),
)
# "Which flake is different from the others?" The groups that were found say it, classes that the user has made do not.
_DIFFERENT = (r"differ\w*|divers\w*|unterschied\w*|unterscheid\w*|anders\w*|distint\w*|diferen\w*|simil\w*|ahnlich\w*|pareci\w*"
              r"|semblable\w*|(?:look|looks) (?:the same|alike)|assomigli\w*|outliers?|anomal\w*")
_FIGURES = {"pca": ("spatial_score_map", "loadings"), "mixture": ("endmembers",), "embedding": ("embedding",),
            "classes": ("confusion_cv",), "clusters": ("spatial_map", "centroid_spectra")}


def results(session) -> List[Dict[str, Any]]:
    """The groups and components of the Multivariate page, the newest first."""
    return [result for result in reversed(session.get_mva_registry().list()) if result["method"] != "correlation"]


def _kind(result: Dict[str, Any]) -> str:
    return _KINDS.get(result["method"], "clusters" if result["method"].startswith("cluster_") else "classes")


def _asked(question: str, there: Sequence[Dict[str, Any]]) -> Tuple[Dict[str, Any], bool]:
    """The result a question is about, and whether it is what was asked for; without a word about it, the newest one."""
    says = lambda words: re.search(rf"\b(?:{words})\b", plain(question), re.I)
    if method := next((method for method, words in _METHODS.items() if says(words)), ""):
        result = next((r for r in there if r["method"] == method), None)
        return result or next((r for r in there if _kind(r) == _kind({"method": method})), there[0]), result is not None
    if kinds := next((kinds for kinds, words in _WORDS if says(words)), ()):
        result = next((r for r in there if _kind(r) in kinds), None)
        return result or there[0], result is not None
    if says(_DIFFERENT):
        return min(there, key=lambda r: ("clusters", "pca", "mixture", "embedding", "classes").index(_kind(r))), True
    return there[0], True


def describe_groups(session, screen: Screen, about: About, report: Report, question: str = "") -> None:
    there = results(session)
    chosen, as_asked = next(((r, True) for r in there if r["model_id"] == about.parameter), None) or _asked(question, there)
    if about.parameter not in ("", chosen["model_id"]):
        report.say("**That result is not there any more.** This is another one:")
    elif not as_asked:
        report.say("There is no such result on the Multivariate page yet. This is the closest one there:")
    a = session.get_mva_registry().get(chosen["model_id"])["artifact"]
    names = facts.map_names(session, screen) if facts.has_map(session) else []
    term = glossary.find(a["title"]) or glossary.find(f"{a['title']} clustering")
    report.say(f"**{headline(a)}**{report.cite(*term.sources, note=term.name) if term else ''}")
    _WRITE[a["kind"]](session, names, a, report)

    data = {fact["label"]: fact["value"] for fact in a["facts"]}
    done = data.get("Normalisation and scaling")
    report.say(f"Calculated from {data['Data']}" + (f"; normalisation and scaling: {done}" if done else "")
               + (f"; {len(a['left_out'])} spectra had to be left out" if a["left_out"] else "") + ".",
               *(escape(note) for note in a["notes"]))
    view = next(view for view in (*_FIGURES[a["kind"]], *a["views"]) if view in a["views"])
    report.figure = {"kind": "groups", "model": chosen["model_id"], "view": view}
    report.act("open", "Open the Multivariate page", page="/multivariate")
    offered = {chosen["method"]}
    for other in there:
        if other["method"] not in offered and len(offered) < 5:
            offered.add(other["method"])
            title = session.get_mva_registry().get(other["model_id"])["artifact"]["title"]
            report.offer("describe_groups", title, About(parameter=other["model_id"]))


def headline(a: Artifact) -> str:
    title, count = escape(a["title"]), len(a["pixels"])
    if title in ("hierarchical", "spectral"):
        title += " clustering"
    if title not in ("t-SNE", "k-NN"):
        title = title[0].upper() + title[1:]
    if a["kind"] == "clusters":
        return f"{title}: {len(a['sizes'])} cluster{'s' * (len(a['sizes']) != 1)} in {count} spectra."
    if a["kind"] == "pca":
        return (f"PCA: the first {a['n_components']} components hold {a['cumulative_evr'][-1]:.0%} of what differs between "
                f"the {count} spectra." if a["n_components"] > 1 else
                f"PCA: the first component holds {a['cumulative_evr'][-1]:.0%} of what differs between the {count} spectra.")
    if a["kind"] == "mixture":
        return (f"{title}: {a['n_components']} pure spectr{'um' if a['n_components'] == 1 else 'a'} in different amounts "
                f"describe{'s' * (a['n_components'] == 1)} the {count} spectra; {a['lof_percent']:.1f}% of the signal is left over.")
    if a["kind"] == "embedding":
        return f"{title}: a picture in which similar spectra lie close to each other."
    return f"{title}: right for {a['cv_accuracy']:.0%} of the spectra it had not seen."


# ---------------------------------------------------------------------------
# One kind of result each
# ---------------------------------------------------------------------------

def _clusters(session, names: Sequence[str], a: Artifact, report: Report) -> None:
    pieces = _in_one_piece(a)
    if "noise" in pieces:
        report.say(pieces)
    rows = []
    for i, size in enumerate(a["sizes"][:10]):
        rows.append([f"Cluster {i + 1}", _members(a, i + 1) or f"{size} ({size / len(a['labels']):.0%})", _different(a, a["means"][i])])
    report.table(["", "Spectra", "Against the average of all spectra"], rows)
    alone = int(np.sum(a["labels"] < 0))
    if alone:
        report.say(f"{alone} spectra are in no cluster.")

    quality = a["metrics"]["silhouette"]
    if quality is not None:
        says = ("the clusters are far apart" if quality > 0.7 else "the clusters are clearly apart" if quality > 0.5
                else "the clusters overlap in part" if quality > 0.25
                else "the clusters touch each other: where one ends and the next begins is arbitrary")
        report.say(f"Silhouette {quality:z.2f}{report.cite(ROUSSEEUW, note='Silhouette')}: {says}.")
    if "noise" not in pieces:
        report.say(pieces)

    medians = _medians(session, names, a)
    if medians:
        table = list(medians.values())
        report.say("What the fitted map says about these clusters (medians):")
        report.table(["", *(f"Cluster {i + 1}" for i in range(len(table[0]) - 1))], table)
        if any("–" in row for row in table):
            report.say("–: in most of these spectra the peak is not taller than the noise.")
    own = {identifier(name): text for name, text in session.custom_parameter_expressions.items()}
    if not all(_of_positions(formula, own) for formula in (*medians, *_made_of(a))):
        report.say(facts.low_baselines(session.map_info))


def _made_of(a: Artifact) -> List[str]:
    """The formulas of the features that the map fitted."""
    formulas = dict(a["made_with"][-1][1])
    return [formulas[name] for name in a["names"]] if a["feature_kind"] == "param" else []


def _of_positions(formula: str, own: Dict[str, str]) -> bool:
    """Whether it has no height and no FWHM in it. ``own``: the formulas of the user's parameters, which it may be made of."""
    return all(re.fullmatch(r"peak\d+_pos", name) or name in own and _of_positions(own[name], own) for name in names_used(formula))


def _members(a: Artifact, group: int) -> str:
    """The spectra of a group one by one, where they are a few and have no place on a map."""
    if a["index"] is not None or len(a["pixels"]) > 40:
        return ""
    return ", ".join(escape(a["called"][pixel]) if a["called"] else f"#{pixel}" for pixel in a["pixels"][a["labels"] == group])


def _pca(session, names: Sequence[str], a: Artifact, report: Report) -> None:
    real = a["broken_stick_k"]
    if not real:
        report.say("None of them varies more than chance would make it: the spectra may differ by their noise only.")
    elif real < a["n_components"]:
        report.say(f"Only {'the first one varies' if real == 1 else f'the first {real} vary'} more than chance would make "
                   f"{'it' if real == 1 else 'them'} (broken-stick rule); the others may be noise.")
    else:
        report.say("All of these vary more than chance would make them (broken-stick rule).")
    rows = []
    for j in range(min(a["n_components"], 6)):
        loading = a["loadings"][:, j]
        rows.append([a["score_names"][j], f"{a['explained_variance_ratio'][j]:.1%}", _places(a, loading), _places(a, -loading),
                     _follows(session, names, a, a["scores"][:, j])])
    report.table(["", "Share", "Rises with", "Falls with", "On the map"], rows)


def _mixture(session, names: Sequence[str], a: Artifact, report: Report) -> None:
    report.table(["", "Share of the signal", "Its strongest places", "On the map"],
                 [[a["score_names"][j], f"{a['share'][j]:.0%}", _places(a, a["H"][j], 5),
                   _follows(session, names, a, a["scores"][:, j])] for j in range(a["n_components"])])


def _embedding(session, names: Sequence[str], a: Artifact, report: Report) -> None:
    report.say("Spectra that lie close to each other are alike. The distance between far groups, the size of a group and the "
               "two axes mean nothing. To count and describe the groups, run a clustering on the same features.")


def _classes(session, names: Sequence[str], a: Artifact, report: Report) -> None:
    classes, sizes = [escape(name) for name in a["classes"]], a["sizes"]
    report.say(f"Always answering “{classes[int(np.argmax(sizes))]}” would be right for {a['largest_share']:.0%}.")
    p = a["permutation_p_value"]
    if p is not None:
        report.say(f"With the classes shuffled it is as good in {p:.1%} of the trials (p = {p:.2g}): "
                   + ("the classes are really different." if p <= 0.05 else
                      "so the difference between the classes may be chance."))
    counts = np.array(a["confusion_cv"], dtype=float)
    share = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    report.table(["Class", "Spectra", "Recognised", "Most often taken for"],
                 [[classes[i], str(sizes[i]), f"{share[i, i]:.0%}", _taken_for(classes, share[i], i)] for i in range(len(classes))])
    weight = a.get("vip_scores") or a.get("feature_importance")
    # Of classes that are not told apart this would be the noise.
    if weight is not None and (by_chance(a) if p is None else p) <= 0.05:
        report.say(f"What the classes differ in most: {_places(a, np.asarray(weight), 5)}.")


def _taken_for(classes: Sequence[str], share: np.ndarray, own: int) -> str:
    others = np.where(np.arange(len(share)) == own, -1.0, share)
    return f"{classes[int(np.argmax(others))]} ({others.max():.0%})" if others.max() > 0 else "–"


_WRITE = {"clusters": _clusters, "pca": _pca, "mixture": _mixture, "embedding": _embedding, "classes": _classes}


# ---------------------------------------------------------------------------
# Features in words
# ---------------------------------------------------------------------------

def _tops(axis: np.ndarray, curve: np.ndarray, most: int) -> List[int]:
    """The highest tops of a curve over the Raman shift, in the order of the axis."""
    if not len(curve) or curve.max() <= 0:
        return []
    tops, _ = find_peaks(np.r_[-np.inf, curve, -np.inf], height=0.2 * curve.max(), prominence=0.2 * curve.max())
    return sorted(sorted(tops - 1, key=lambda i: -curve[i])[:most])


def _places(a: Artifact, weight: np.ndarray, most: int = 3) -> str:
    """Where a weight is largest: "384, 409 cm⁻¹", or the names of the features."""
    if a["feature_kind"] == "shift":
        tops = _tops(a["feature_axis"], weight, most)
        return ", ".join(number(a["feature_axis"][i], 0) for i in tops) + CM if tops else "–"
    best = [i for i in np.argsort(-weight)[:most] if weight[i] > 0.2 * np.abs(weight).max()]
    return ", ".join(escape(a["names"][i]) for i in best) or "–"


def _different(a: Artifact, mean: np.ndarray) -> str:
    """How the average of a group differs from the average of all."""
    whole, apart = a["overall_mean"], mean - a["overall_mean"]
    if a["feature_kind"] == "shift":
        factor = float(mean @ whole / (whole @ whole)) if np.any(whole) else 1.0
        if np.sum((mean - factor * whole) ** 2) < 0.1 * np.sum(apart ** 2):
            return f"the same shape, {factor:.2g} times as strong"
        size = 0.2 * np.abs(apart).max()
        parts = [f"{word} at " + ", ".join(number(a["feature_axis"][i], 0) for i in tops) + CM
                 for word, sign in (("stronger", 1), ("weaker", -1))
                 if (tops := [i for i in _tops(a["feature_axis"], sign * apart, 3) if sign * apart[i] > size])]
        return "; ".join(parts) or "–"
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(a["overall_deviation"] > 0, apart / a["overall_deviation"], 0.0)
    best = [i for i in np.argsort(-np.abs(z))[:3] if abs(z[i]) >= 0.3]
    parts = []
    for i in best:
        pair = [mean[i], whole[i]]
        own, usual = facts.alike(pair) if re.search(r"position|FWHM|distance", a["names"][i]) else map(facts.size, pair)
        parts.append(f"{escape(a['names'][i])} {own} instead of {usual}")
    return "; ".join(parts) or "about the same"


# ---------------------------------------------------------------------------
# On the map
# ---------------------------------------------------------------------------

def _parameters(session, names: Sequence[str], a: Artifact) -> List[Tuple[str, str, str, np.ndarray]]:
    """(parameter, label, unit, values of the rows) of what the map fitted."""
    if not facts.has_map(session) or a["feature_kind"] == "param":
        return []
    found, clear, index = [], tables_above_noise(session), session.spectra
    for parameter in visible_parameters(session):
        if not re.fullmatch(r"peak\d+_(pos|amp|fwhm)", parameter):
            continue
        values = facts.map_table(session, parameter, clear)[0].to_numpy(dtype=float)[index.iy, index.ix][a["pixels"]]
        if np.isfinite(values).sum() >= 10 and np.nanstd(values) > 0:
            found.append((parameter, *facts.parameter_label(parameter, names), values))
    return found


def _follows(session, names: Sequence[str], a: Artifact, score: np.ndarray) -> str:
    """The fitted parameter that rises and falls with a component; else whether it has a pattern at all."""
    best = ("", 0.0)
    for _, label, _, values in _parameters(session, names, a):
        both = np.isfinite(values)
        rho = float(np.corrcoef(rankdata(score[both]), rankdata(values[both]))[0, 1])
        if abs(rho) > abs(best[1]):
            best = (label, rho)
    if abs(best[1]) >= 0.6:
        return f"{'follows' if best[1] > 0 else 'opposite to'} {escape(best[0])} ({best[1]:+.2f})"
    if a["index"] is None:
        return "–"
    table = np.full((len(a["index"].ys), len(a["index"].xs)), np.nan)
    table[a["index"].iy[a["pixels"]], a["index"].ix[a["pixels"]]] = rankdata(score)
    return {"clear": "a clear pattern", "weak": "a weak pattern", "none": "no pattern: probably noise",
            "few": "too few spectra to see a pattern"}[facts.spatial_order(table)[1]]


def _medians(session, names: Sequence[str], a: Artifact) -> Dict[str, List[str]]:
    """The fitted parameters in which the groups differ most, a column for every group; "–" where the peak is lost in the noise."""
    count = min(len(a["sizes"]), 6)
    ranked = []
    for parameter, label, unit, values in _parameters(session, names, a):
        mine = [values[(a["labels"] == g + 1) & np.isfinite(values)] for g in range(count)]
        there = np.isfinite(values) & (a["labels"] > 0)
        ranks, labels = rankdata(values[there]), a["labels"][there]
        between = sum(np.sum(labels == g) * (ranks[labels == g].mean() - ranks.mean()) ** 2 for g in np.unique(labels))
        share = between / np.sum((ranks - ranks.mean()) ** 2)
        seen = [len(m) >= 0.5 * size for m, size in zip(mine, a["sizes"])]
        if share >= 0.25 and sum(seen) > 1:
            medians = [float(np.median(m)) for m, there_ in zip(mine, seen) if there_]
            texts = iter(facts.alike(medians) if unit else map(facts.size, medians))
            ranked.append((share, parameter,
                           [escape(label) + (f" ({unit.strip()})" if unit else ""), *(next(texts) if there_ else "–" for there_ in seen)]))
    return {parameter: row for _, parameter, row in sorted(ranked, key=lambda item: -item[0])[:4]}


def _in_one_piece(a: Artifact) -> str:
    """Whether neighbouring pixels are in the same group more often than by chance."""
    if a["index"] is None or not len(a["sizes"]):
        return ""
    table = np.zeros((len(a["index"].ys), len(a["index"].xs)), dtype=int)
    table[a["index"].iy[a["pixels"]], a["index"].ix[a["pixels"]]] = a["labels"]
    pairs = [(table[1:], table[:-1]), (table[:, 1:], table[:, :-1])]
    one, other = (np.concatenate([pair[side].ravel() for pair in pairs]) for side in (0, 1))
    both = (one > 0) & (other > 0)
    shares = np.array(a["sizes"]) / sum(a["sizes"])
    chance = float(np.sum(shares ** 2))
    if both.sum() < 20 or chance > 0.99:
        return ""
    more = (float(np.mean(one[both] == other[both])) - chance) / (1 - chance)
    # 3 standard deviations of shuffled pixels.
    by_chance = 3 * math.sqrt((chance - 2 * np.sum(shares ** 3) + chance ** 2) / both.sum()) / (1 - chance)
    return ("On the map each cluster is made of connected areas." if more >= max(0.35, by_chance)
            else "On the map the clusters are connected only in part." if more >= max(facts.FAINT, by_chance)
            else "**On the map the clusters are scattered like noise**: neighbouring pixels are in the same one only as often as by chance.")
