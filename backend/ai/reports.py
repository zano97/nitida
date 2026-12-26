"""
What the assistant can do: one function per question, each with a result written by the program.

A result is Markdown with a figure to draw, buttons, and the papers it stands on. Nothing in it
comes from a language model, so no number and no paper can be made up.
"""

from __future__ import annotations

import asyncio
import itertools
import math
import re
from typing import Any, Callable, Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from ai import bands, facts, glossary, howto, literature, peak_lookup
from ai.facts import CM, Screen, number
from ai.groups import describe_groups, headline, results
from ai.materials import Asked, asked
from ai.peak_names import meaning
from ai.peak_papers import Told
from ai.question import About, mentioned, plain
from ai.references import BAEK, KNEEN, MARQUARDT, Reference, RYAN, WERTHEIM
from ai.writing import Report, escape, formula, listed, lowered
from core.expressions import identifier
from core.preprocess import Preprocessing
from services.fitting_service import fit_is_stale
from services.map_service import map_is_stale, own_formulas, tables_above_noise, visible_parameters


# ---------------------------------------------------------------------------
# The fit
# ---------------------------------------------------------------------------

_WHAT = {"pos": "position", "fwhm": "FWHM", "amp": "height", "area": "area"}


def list_values(session, screen: Screen, about: About, report: Report) -> None:
    names, peaks = facts.fit_names(session, screen), session.fit_info["peaks"]
    order = sorted(range(len(peaks)), key=lambda i: peaks[i]["position"])
    asked = [i for i in about.peaks if i < len(peaks)]
    bold = [f"**{escape(name)}**" for name in names]

    if about.place is not None:
        closest = min(order, key=lambda i: abs(peaks[i]["position"] - about.place))
        report.say(f"**No peak was fitted at {number(about.place, 1)}{CM}.** The closest one is {bold[closest]} at "
                   f"{number(peaks[closest]['position'], 1)}{CM}.{_band_there(about.place, screen, report, about.materials)}")
        _offer_peak(session, report, about.place)
    elif about.quantity in ("distance", "ratio"):
        if pair := _pair(peaks, asked, about, screen):
            a, b = (peaks[i] for i in pair)
            if about.quantity == "distance":
                apart = f"**{number(abs(b['position'] - a['position']))}{CM}**"
                report.say(f"{bold[pair[0]]} and {bold[pair[1]]} are {apart} apart.")
            else:
                report.say(f"The height ratio {bold[pair[0]]} / {bold[pair[1]]} is **{_ratio(a, b, 'amplitude')}**; "
                           f"the ratio of the areas is {_ratio(a, b, 'area')}.")
    elif about.quantity and asked:
        for i in asked:
            report.say(f"The {_WHAT[about.quantity]} of {bold[i]} is **{facts.of_peak(peaks[i], about.quantity)}**.")
            _over_the_map(session, screen, report, i, about.quantity)
    elif about.quantity in ("fwhm", "amp", "area") and len(peaks) > 1:
        key = {"fwhm": "fwhm", "amp": "amplitude", "area": "area"}[about.quantity]
        ranked = sorted(order, key=lambda i: -peaks[i][key])
        most, least = {"fwhm": ("widest", "narrowest"), "amp": ("highest", "lowest"), "area": ("largest", "smallest")}[about.quantity]
        value = lambda i: facts.of_peak(peaks[i], about.quantity)
        report.say(f"The {most} peak is {bold[ranked[0]]} ({value(ranked[0])}), the {least} is {bold[ranked[-1]]} ({value(ranked[-1])}).")

    report.say(_only_noise([(names[i], peaks[i]["position"]) for i in order if peaks[i].get("above_noise") is False]),
               facts.low_baseline(session))
    _table_of_peaks(session, names, report, asked)
    steps = [f"{escape(names[a])} to {escape(names[b])} {number(peaks[b]['position'] - peaks[a]['position'])}"
             for a, b in zip(order, order[1:])]
    if steps:
        report.say(f"Distances ({CM.strip()}): {'; '.join(steps)}.")
    if 2 <= len(peaks) <= 4:
        ratios = [f"{escape(names[a])} / {escape(names[b])} = {_ratio(peaks[a], peaks[b], 'amplitude')}"
                  for i, a in enumerate(order) for b in order[i + 1:]]
        report.say(f"Height ratios: {'; '.join(ratios)}.")
    report.say(_which_spectrum(session), _old_map(session) if report.quotes_map else "")
    if asked and about.quantity in facts.QUANTITIES and (there := facts.on_the_map(session, asked[0])) is not None:
        report.offer("show_map", f"Show {facts.map_names(session, screen)[there]} · {_WHAT[about.quantity]} on the map",
                     About((there,), quantity=about.quantity))
    report.offer("identify_peaks", "What are these peaks?")
    report.offer("check_fit", "Can this fit be trusted?")


def _pair(peaks: Sequence[Dict[str, Any]], asked: Sequence[int], about: About, screen: Screen) -> Optional[Tuple[int, int]]:
    """The two peaks of a distance or of a ratio: those of the question, else those whose distance or ratio says something about
    the material (D/G, E2g to A1g), else the only two there are."""
    if len(asked) > 1:
        return asked[0], asked[1]
    materials = [material for name in (*about.materials, screen.material) for material in bands.named_in(name)]
    matches = facts.bands_of(peaks, materials)
    for material in materials:
        for reading in material.readings:
            if reading.kind == about.quantity and (pair := bands.reading(matches, material, reading)) and set(asked) <= set(pair):
                return pair
    if len(peaks) == 2:
        return (0, 1) if peaks[0]["position"] < peaks[1]["position"] else (1, 0)
    return None


def _ratio(a: Dict[str, Any], b: Dict[str, Any], what: str) -> str:
    return facts.size(a[what] / b[what]) if b[what] else "not defined"


def _table_of_peaks(session, names: Sequence[str], report: Report, asked: Sequence[int] = ()) -> None:
    peaks = session.fit_info["peaks"]
    stuck = {(i, limit) for i, peak in enumerate(peaks) for limit in facts.at_limit(peak)}

    def row(i: int) -> List[str]:
        value = lambda quantity, limit: (facts.of_peak(peaks[i], quantity).replace(CM, "")
                                         + (" \\*" if (i, limit) in stuck else ""))
        cells = [escape(names[i]), value("pos", "position"), value("fwhm", "fwhm"), value("amp", "amplitude"), value("area", "")]
        return [f"**{cell}**" for cell in cells] if i in asked and len(peaks) > 1 else cells

    report.table(["Peak", f"Position ({CM.strip()})", f"FWHM ({CM.strip()})", "Height", "Area"], map(row, range(len(peaks))))
    if stuck:
        report.say("\\* This value stopped at its limit: it is not a measured value.")


def _which_spectrum(session, stale: bool = True) -> str:
    """``stale``: say it when the data changed after the fit."""
    at = facts.fitted_place(session)
    return (f"Fit of the spectrum {at}." if at else "") + (
        " **The background, the crop or the chosen spectrum changed after this fit: fit again.**" if stale and fit_is_stale(session) else "")


def _old_map(session) -> str:
    return "**The background or the crop changed after this map: run it again.**" if map_is_stale(session) else ""


def _over_the_map(session, screen: Screen, report: Report, peak: int, quantity: str) -> None:
    if quantity in facts.QUANTITIES and (there := facts.on_the_map(session, peak)) is not None:
        names = facts.map_names(session, screen)
        if found := facts.pattern(session, f"peak{there + 1}_{quantity}", names):
            report.say(f"On the map its median is {found.middle}, and 90% of the pixels are between {found.spread('and')}.", found.without,
                       *_at_limits(session, found, names, report))
            report.quotes_map = True


def _at_limits(session, found: facts.Pattern, names: Sequence[str], report: Report) -> Tuple[str, str]:
    stopped, low = facts.stopped_at_limits(session, [found.parameter], names, np.isfinite(found.ranks))
    return escape(stopped), report.once(low)


def _band_there(position: float, screen: Screen, report: Report, materials: Sequence[str] = ()) -> str:
    """" 2LA of MoS₂ belongs there (454–460 cm⁻¹) [1]." for a signal that no peak describes. Silicon is under many samples."""
    sample = [material for name in (*materials, screen.material) for material in bands.named_in(name)]
    for material, band, _ in bands.match(sample, [position]) or [m for m in bands.match(bands.SUBSTRATES, [position]) if m.band.always]:
        where = f"({band.place}{CM}){_cite_band(report, material, band)}"
        return (f" {escape(band.name)} of {formula(material.name)} belongs there {where}." if material in sample
                else f" {material.name.capitalize()} has a band there {where}: it can be the substrate.")
    return ""


def _offer_peak(session, report: Report, at: float, fwhm: Optional[float] = None) -> None:
    low, high = facts.range_in_use(session)
    if low <= at <= high:
        report.act("add_peak", f"Add a peak at {number(at, 1)}{CM}", position=at, width=fwhm)


def _open(report: Report, pages: Iterable[str]) -> None:
    for page in dict.fromkeys(pages):
        if page == howto.WORKSPACES:
            report.act("workspaces", "Show the workspaces")
        else:
            report.act("open", f"Open the {page[1:].capitalize() or 'Data'} page", page=page)


def check_fit(session, screen: Screen, about: About, report: Report) -> None:
    names, info = facts.fit_names(session, screen, numbered=True), session.fit_info
    answer, found = facts.verdict(session, names)
    report.say({"yes": "**Yes, this fit can be trusted.**", "partly": "**Partly: look at these points first.**",
                "no": "**Not yet: this has to be solved first.**"}[answer])
    report.bullets([escape(finding.text) + (_band_there(finding.add[0], screen, report) if finding.add else "") for finding in found]
                   or ["No signal is left over.", "No position, FWHM or height stopped at a limit.",
                       "All the peaks are taller than the noise."])
    report.say(f"{facts.model_words(info['spec'])}. R² {info['r_squared']:z.4f}.", _which_spectrum(session, stale=False))
    for finding in found:
        if finding.add:
            _offer_peak(session, report, *finding.add)
    _open(report, [finding.page for finding in found])
    report.figure = {"kind": "fit"}
    report.offer("list_values", "Show the values")


# ---------------------------------------------------------------------------
# What the peaks are
# ---------------------------------------------------------------------------

async def _look(session, *looks: Callable[[Any], Any]) -> List[Any]:
    """What each of them says about the analysis. Another thread may hold the lock: the other requests must not wait for it."""
    def locked() -> List[Any]:
        with session.lock:
            return [look(session) for look in looks]
    return await asyncio.to_thread(locked)


async def identify_peaks(session, screen: Screen, about: About, report: Report) -> None:
    # "Which of them are from Si?": the material of the question first, then the one of the page.
    named = list(dict.fromkeys(filter(None, (*about.materials, screen.material.strip()))))
    # Papers are asked about one of them: the first that is not in the table, else the sample.
    material = next((name for name in named if not bands.named_in(name)), screen.material.strip() or "".join(named[:1]))
    screen = screen._replace(material=" / ".join(named))
    names, peaks, (low, high), which, positions, left = await _look(
        session, lambda s: facts.fit_names(s, screen), lambda s: s.fit_info["peaks"], facts.range_in_use, _which_spectrum,
        facts.clear_positions, facts.left_over)
    asked = [i for i in about.peaks if i < len(peaks)] or list(range(len(peaks)))
    unsure = _only_noise([(names[i], peaks[i]["position"]) for i in asked if math.isnan(positions[i])])
    asked = [i for i in asked if not math.isnan(positions[i])]
    materials = _sample(screen, positions)
    others = [m for m in _fitting(positions, low, high) if m not in materials]
    if not material:
        _ask_material(positions, low, high, report)
        if not others:
            report.say(unsure)
            report.say(_stopped(names, peaks, asked))
            return
        materials = others[:1]
        report.say(f"If it is {formula(materials[0].name)}:")
    if material and not materials and sum(match.band.always for match in bands.match(others[:1], positions)) > 1:
        materials = others[:1]
        report.say(f"The program has no reference values for {formula(material)}. These peaks are where {formula(materials[0].name)} "
                   f"has its bands:")

    found = {match.peak: match for match in bands.match(materials, positions)}
    beside = _beside(materials, found, positions, low, high)
    look_up = [i for i in asked if i not in found and not (materials and i in beside)] if material and about.place is None else []
    if materials and (rest := [i for i in asked if i not in look_up]):
        rows = []
        for i in rest:
            own, other = found.get(i), beside.get(i)
            what = [f"**{escape(own.band.name)}** of {formula(own.material.name)}: {own.band.what}"] if own else []
            if other:
                what.append(f"{'or' if own else 'perhaps'} **{escape(other.band.name)}** of {formula(other.material.name)}: "
                            f"the substrate, or another part of the sample")
            rows.append([escape(names[i]), f"{positions[i]:z.1f}", "; ".join(what) or "not in the table of the program",
                         "; ".join(f"{m.band.place}{_cite_band(report, m.material, m.band)}" for m in (own, other) if m) or "–"])
        report.table(["Peak", f"Position ({CM.strip()})", "What it is", f"In the papers ({CM.strip()})"], rows)
        lost = [peak["position"] for peak, position in zip(peaks, positions) if math.isnan(position)]
        there = {(match.material.name, match.band.name) for match in (*found.values(), *bands.match(materials, lost))}
        absent = [f"{escape(band.name)} of {formula(known.name)} ({band.place}{CM})"
                  for known in materials for band in known.bands
                  if band.always and low <= (band.low + band.high) / 2 <= high and (known.name, band.name) not in there]
        if absent and not about.peaks:
            report.say(f"Expected in this range and not fitted: {', '.join(absent)}.")

    report.say(unsure)
    for other in dict.fromkeys(match.material for match in beside.values()) if not materials else ():
        there_ = [beside[i] for i in asked if i in beside and beside[i].material is other]
        if there_:
            where = listed([f"{escape(names[m.peak])} at {number(positions[m.peak], 1)}{CM}" for m in there_])
            report.say(f"{where} {'is' if len(there_) == 1 else 'are'} where {formula(other.name)} has {'a band' if len(there_) == 1 else 'bands'} "
                       f"({', '.join(m.band.place for m in there_)}{CM}){''.join(_cite_band(report, *m[:2]) for m in there_)}: "
                       f"it can be the substrate, or another part of the sample.")
    if about.place is not None and not about.peaks:
        report.say(f"No peak was fitted at {number(about.place, 1)}{CM}.{_band_there(about.place, screen, report)}")
        _offer_peak(session, report, about.place)
    if left.share and not about.peaks:
        report.say(f"There is also a signal at {number(left.at, 1)}{CM} that no peak describes.{_band_there(left.at, screen, report)}")
        _offer_peak(session, report, left.at, round(left.width, 1))
    if look_up:
        peaks_ = [(escape(names[i]), positions[i]) for i in look_up]
        where = [f"{name} at {number(position, 1)}{CM}" for name, position in peaks_]
        await _in_papers(session, material, peaks_, screen, report, f"{listed(where)} {'is' if len(where) == 1 else 'are'} not in the table of the program"
                         if materials else f"The program has no reference values for {formula(material)}")
    report.say(_stopped(names, peaks, asked))
    report.say(which)
    report.offer("describe_sample", "What does this say about the sample?")
    report.offer("check_fit", "Can this fit be trusted?")


def _beside(materials: Sequence[bands.Material], found: Dict[int, bands.Match], positions: Sequence[float], low: float,
            high: float) -> Dict[int, bands.Match]:
    """What else a peak can be: the substrate, a second material that is there with all the bands it always has."""
    beside: Dict[int, bands.Match] = {}
    for other in bands.candidates(positions, low, high):
        there = bands.match([other], positions)
        # One band says little when the sample is not in the table: carbon and polystyrene both have one at 1583.
        if other in materials or not (materials or other in bands.SUBSTRATES or len(there) > 1):
            continue
        for match in there:
            own, at = found.get(match.peak), positions[match.peak]
            # The sapphire below MoS2 is nearer to 418 than the weak band of MoS2 at 420.
            if (match.band.always and other in bands.SUBSTRATES and not own.band.always and bands.unlike(match.band, at) < bands.unlike(own.band, at)
                    if own else match.band.always or materials or other not in bands.SUBSTRATES):
                beside.setdefault(match.peak, match)
    return beside


def _only_noise(peaks: Sequence[Tuple[str, float]]) -> str:
    """What is said, in place of a name, about the peaks that are not taller than the noise."""
    if not peaks:
        return ""
    where, one = listed([f"{escape(name)} at {number(position, 1)}{CM}" for name, position in peaks]), len(peaks) == 1
    return (f"{where} {'is' if one else 'are'} not taller than the noise. {'It' if one else 'They'} may not be real: "
            f"leave {'it' if one else 'them'} out and compare.")


def _stopped(names: Sequence[str], peaks: Sequence[Dict[str, Any]], which: Iterable[int], quantity: str = "position") -> str:
    """What is said about peaks whose place, or whose height, is that of a limit: nobody measured it."""
    stuck = [escape(names[i]) for i in dict.fromkeys(which) if quantity in facts.at_limit(peaks[i])]
    if not stuck:
        return ""
    one, what = len(stuck) == 1, "height" if quantity == "amplitude" else quantity
    return (f"The {what} of {listed(stuck)} stopped at {'its limit' if one else 'their limits'}: {'it is' if one else 'they are'} not "
            f"measured, and what is said here about {'this peak' if one else 'these peaks'} is uncertain.")


def _clear(positions: Sequence[float]) -> List[int]:
    """The peaks that are taller than the noise."""
    return [i for i, position in enumerate(positions) if not math.isnan(position)]


def _cite_band(report: Report, material: bands.Material, band: bands.Band) -> str:
    return report.cite(*band.sources, note=f"{formula(material.name)}, {band.name}: {band.place}{CM}")


def _sample(screen: Screen, positions: Sequence[float]) -> List[bands.Material]:
    return bands.present(bands.named_in(screen.material), positions)


def _ask_material(positions: Sequence[float], low: float, high: float, report: Report) -> None:
    fitting = _fitting(positions, low, high)[:3]
    if fitting:
        report.say("**Which material is it?** These peaks are where the program knows the bands of "
                   f"{listed([formula(material.name) for material in fitting], 'or')}. Choose it, or write another one above.")
        for material in fitting:
            report.act("set_material", lowered(material.name), material=material.name)
    else:
        report.say("**Which material is it?** Write it in the field above: the program looks the peaks up in its table "
                   "of reference values and in papers.")


def _fitting(positions: Sequence[float], low: float, high: float) -> List[bands.Material]:
    """The materials that explain as many of these peaks as any other."""
    found = bands.candidates(positions, low, high)
    explained = [len(bands.match([material], positions)) for material in found]
    return [material for material, count in zip(found, explained) if count == max(explained)]


async def _in_papers(session, material: str, peaks: Sequence[Tuple[str, float]], screen: Screen, report: Report, why: str) -> None:
    """What papers call the peaks at these places, with the papers and how many of them agree. ``why`` they are searched."""
    look_up, positions = peak_lookup.of(material, session.papers_read), [position for _, position in peaks]
    if not look_up.material.names:
        report.say(f"{why}, and papers can be searched only with the name of a material.")
        return
    problem = ""
    if screen.papers and not screen.known_only:
        try:
            await look_up.in_abstracts(positions)
        except literature.LiteratureUnavailable as reason:
            problem = str(reason)
    searched = [position for position in positions if look_up.knows(position)]
    if len(searched) < len(positions) and not screen.papers:
        report.act("search_papers", _SEARCH)
    if not searched:
        report.say(f"{why}. **Papers were not searched.** {problem}")
        report.failed = problem
        return
    report.looked_up.append(material)
    unread, rows = look_up.unread(searched), []
    if unread:
        report.unread.append({"material": material, "positions": unread, "searched": searched})
    for name, position in peaks:
        told = look_up.told(position)
        papers = "".join(report.cite(quote.reference, note=quote.text) for quote in told.quotes)
        if told.standing in ("one paper", "mentioned", "nothing") and position in searched and position not in unread:
            papers += f" [Search Google Scholar]({peak_lookup.google_scholar(material, position)})"
        what = _what_papers_say(told, position in unread, look_up.material.below) if position in searched or told.quotes else "not searched"
        rows.append([name, f"{position:z.1f}", what, papers.strip() or "–"])
    report.say(f"{why}, so papers about {formula(material)} were searched:")
    report.table(["Peak", f"Position ({CM.strip()})", "What papers call it", "Papers"], rows)
    articles = sum(reading.full for reading in look_up.readings)
    read = [f"{count} {what}{'s' * (count != 1)} ({where})" for count, what, where in (
        (len(look_up.readings) - articles, "abstract", " and ".join(look_up.catalogues)), (articles, "open article", "PubMed Central")) if count]
    report.say("A name in bold stands in at least two papers. That does not prove that it is the peak of your sample."
               if any("**" in what for *_, what, _ in rows) else "",
               f"Read about {formula(material)} until now: {listed(read)}." if read else "",
               f"**Not every peak was searched.** {problem}" if len(searched) < len(positions) else "")


_SEARCH = "Search papers on the internet"


def _what_papers_say(told: Told, unread: bool, below: Iterable[str]) -> str:
    """In a cell of the table. ``unread``: only the abstracts were searched until now."""
    papers = lambda count: "one paper" if count == 1 else f"{count} papers"

    def counted(votes: Iterable[Tuple[str, str, int]], bold: bool = False) -> str:
        """"**stretching** (4 papers), **Ag mode** (3)"."""
        words = [(escape(_spoken(kind, name)), count) for kind, name, count in sorted(votes, key=lambda vote: -vote[2])]
        return ", ".join((f"**{word}**" if bold else word) + f" ({papers(count) if i == 0 else count})" for i, (word, count) in enumerate(words))

    if told.standing == "agreed":
        votes = {kind: (kind, name, told.votes[kind][name]) for kind, name in told.names.items()}
        if "bond" in votes and re.search("(?:ing|ion)$", votes.get("motion", ("", "", 0))[1]):
            (_, bond, few), (_, motion, many) = votes["bond"], votes["motion"]
            if 2 * min(few, many) >= max(few, many):                                       # "C–C stretching (5 papers)", not "stretching (6 papers), C–C (5)"
                votes = {kind: vote for kind, vote in votes.items() if kind != "bond"} | {"motion": ("motion", f"{bond} {motion}", min(few, many))}
        return counted(votes.values(), bold=True)
    if told.standing == "disagree":
        return "not agreed: " + counted((kind, name, count) for kind in told.names for name, count in told.votes[kind].items() if count > 1)
    if told.standing == "other material":
        if told.other in below:
            return f"**{formula(told.other)}**, the other material of your sample ({papers(told.others)})"
        return f"perhaps **{formula(told.other)}**: {papers(told.others)} name{'s' if told.others == 1 else ''} it in the sentence about this place"
    if told.standing == "one paper":
        return ", ".join(dict.fromkeys(f"{escape(_spoken(meaning(quote.name)[0], quote.name))} (one paper)" for quote in told.quotes if quote.name))
    if told.standing == "mentioned":
        return "papers give a number near it, but no name"
    return "not in the abstracts" if unread else "nothing found; the peak can be right all the same"


def _spoken(kind: str, name: str) -> str:
    """"Ag" alone is silver."""
    if kind in ("symmetry", "band") and not re.search(r"mode|band|phonon", name):
        return f"{name} {'mode' if kind == 'symmetry' else 'band'}"
    return re.sub(r"(?<=[\w+])-(?=[A-Z])", "–", name) if kind in ("bond", "motion") else name


async def compare_material(session, screen: Screen, about: About, report: Report) -> None:
    positions, names, peaks, (low, high) = await _look(
        session, facts.clear_positions, lambda s: facts.fit_names(s, screen), lambda s: s.fit_info["peaks"], facts.range_in_use)
    own = _sample(screen, positions)
    asked = ([name for name in about.materials if name not in {m.name for m in own}] or list(about.materials)
             or ([] if own or not screen.material.strip() else [screen.material]))
    known = [m for name in asked for m in bands.present(bands.named_in(name), positions)]
    unknown = [name for name in asked if not bands.named_in(name)]
    wanted = known or ([] if unknown else own[:1])
    stopped = _stopped(names, peaks, _clear(positions))
    if not wanted and not unknown:
        _ask_material(positions, low, high, report)
        report.say(stopped)
        return
    for material in dict.fromkeys(wanted[:3] + (own[:1] if known else [])):
        _compare(material, positions, names, low, high, report)
    there = [(escape(name), position) for name, position in zip(names, positions) if not math.isnan(position)]
    if not there:
        report.say("None of the fitted peaks is taller than the noise.")
    for name in unknown[:2] if there else ():
        await _in_papers(session, name, there, screen, report, f"The program has no reference values for {formula(name)}")
    if unknown[2:] and there:
        report.say(f"Papers are searched for two materials at a time: ask again about {listed([formula(name) for name in unknown[2:]])}.")
    report.say(stopped)
    most = max((len(bands.match([m], positions)) for m in wanted), default=0)
    others = [m for m in _fitting(positions, low, high) if m not in wanted and m not in own and len(bands.match([m], positions)) >= most][:2]
    if others:
        report.say(f"The peaks also fit {listed([formula(m.name) for m in others])}.")
        for other in others:
            report.offer("compare_material", f"Compare with {lowered(other.name)}", About(materials=(other.name,)))


def _compare(material: bands.Material, positions, names, low: float, high: float, report: Report) -> None:
    there = {match.band.name: match.peak for match in bands.match([material], positions)}
    visible = [band for band in material.bands if low <= (band.low + band.high) / 2 <= high]
    needed = [band for band in visible if band.always]
    seen = [band for band in needed if band.name in there]
    strong = sum(band.always for band in material.bands)
    name = formula(material.name)
    title = f"**{name.capitalize() if name.islower() else name}: "
    if not needed:
        report.say(f"{title}it cannot be told.** Its bands are outside the range in use, {number(low, 0)} to {number(high, 0)}{CM}.")
        return
    if not seen:
        report.say(f"{title}no.** None of the bands it always has in this range is there.")
    elif len(seen) < len(needed):
        report.say(f"{title}only in part.** {len(seen)} of the {len(needed)} bands it always has in this range are there.")
    elif len(needed) == 1 and strong > 1:
        report.say(f"{title}this range is not enough to tell.** Only one of its {strong} strong bands is in it, and a peak is near.")
    elif len(needed) == 1:
        report.say(f"{title}a peak is where its band is.**")
    else:
        report.say(f"{title}the peaks fit.** Every band it always has in this range is there.")
    rows = []
    for band in visible:
        if band.name in there:
            at = positions[there[band.name]]
            rows.append([escape(band.name), f"{band.place}{_cite_band(report, material, band)}", f"{at:.1f} ({escape(names[there[band.name]])})",
                         _apart(band, at)])
        elif band.always:
            rows.append([escape(band.name), f"{band.place}{_cite_band(report, material, band)}", "no peak", "–"])
    report.table(["Band", f"In the papers ({CM.strip()})", f"Here ({CM.strip()})", "Difference"], rows)
    explained = {match.peak for match in bands.match([material, bands.SILICON], positions)}
    rest = [f"{escape(name)} at {number(position, 1)}{CM}" for i, (name, position) in enumerate(zip(names, positions))
            if i not in explained and not math.isnan(position)]
    if seen and rest:
        report.say(f"No band in the table is near {listed(rest)}.")


def _apart(band: bands.Band, position: float) -> str:
    """"1.8 lower" than the values in the papers."""
    away = bands.away(band, position)
    if abs(away) < 0.05:
        return "none"
    return f"{max(abs(away), 0.1):.1f} {'lower' if away < 0 else 'higher'}"


# What a sample often lies on: "how many layers are on the sapphire?" is about what lies there.
_UNDER = frozenset({"SiO2", "silica glass", "mica", "PDMS", "PMMA", "PET", *(material.name for material in bands.SUBSTRATES)})


def describe_sample(session, screen: Screen, about: About, report: Report) -> None:
    named = [name for name in about.materials if name not in _UNDER] or ([] if screen.material.strip() else about.materials)
    if named:                                               # "how many layers of WS2?", whatever the page says
        screen = screen._replace(material=" / ".join(named))
    positions = facts.clear_positions(session)
    names, peaks = facts.fit_names(session, screen), session.fit_info["peaks"]
    materials = _sample(screen, positions)
    if not materials:
        if screen.material.strip():
            report.say(f"The program has no reference values for {formula(screen.material)}. Papers can tell what its peaks "
                       f"depend on.")
            report.offer("find_papers", "Search papers", About(words="strain layers defects"))
        else:
            _ask_material(positions, *facts.range_in_use(session), report)
            report.say(_stopped(names, peaks, _clear(positions)))
        return
    matches = bands.match(materials, positions)
    for material in materials:
        for reading in material.readings:
            _read(session, screen, matches, material, reading, report)
    seen = [match for match in matches if match.band.always]
    if seen:
        report.table(["Band", f"Here ({CM.strip()})", f"In the papers ({CM.strip()})", "Difference"], [
            [f"{escape(match.band.name)} of {formula(match.material.name)}", f"{positions[match.peak]:.1f}",
             match.band.place + _cite_band(report, match.material, match.band),
             _apart(match.band, positions[match.peak])] for match in seen])
    report.say(_stopped(names, peaks, [match.peak for match in matches]))
    ratios = [bands.reading(matches, material, reading) or () for material in materials for reading in material.readings
              if reading.kind == "ratio"]
    report.say(_stopped(names, peaks, sorted(set().union(*ratios)), "amplitude"), facts.low_baseline(session) if any(ratios) else "")
    for material in dict.fromkeys(match.material for match in seen):
        if material.effects:
            report.say(f"What changes the bands of {formula(material.name)}:")
            report.bullets(f"{effect.cause} {effect.does}{report.cite(*effect.sources, note=f'{effect.cause} {effect.does}')}"
                           for effect in material.effects)
    if not matches:
        report.say(f"None of the fitted peaks is where {listed([formula(m.name) for m in materials])} has its bands.",
                   _stopped(names, peaks, _clear(positions)))
        report.offer("compare_material", "Compare the peaks with the reference values")
    else:
        report.say("A spectrometer that is out of calibration moves all the peaks by the same amount: check it on a known "
                   "line before reading small differences.")
    report.say(_which_spectrum(session), _old_map(session) if report.quotes_map else "")
    report.offer("check_fit", "Can this fit be trusted?")
    if facts.has_map(session):
        report.offer("describe_maps", "What changes over the map?")


def _read(session, screen: Screen, matches, material: bands.Material, reading: bands.Reading, report: Report, summary: bool = False) -> None:
    """The number of layers from a distance, the disorder from a ratio: here and over the map. ``summary``: the notes of the
    map are there too."""
    value = facts.read_from_fit(session, matches, material, reading)
    if value is None:
        return
    unit = CM if reading.kind == "distance" else ""
    text = number(value, 1) if unit else facts.size(value)
    report.say(f"**{reading.what}: {text}{unit}** – {reading.says(value)}{report.cite(*reading.sources, note=reading.what)}.")
    if not facts.has_map(session):
        return
    on_map = facts.bands_of(session.map_info["reference"]["peaks"], bands.named_in(screen.material))
    if (there := facts.read_from_map(session, on_map, material, reading, summary)) is None:
        return
    report.quotes_map = True
    values, lost, (stopped, baseline) = there
    left_out = facts.left_out(lost, f"{escape(reading.first)} or {escape(reading.second)}" if unit else escape(reading.second))
    if not len(values):
        report.say("On the map there is no pixel where both can be measured.", left_out)
        return
    low, middle, high = np.quantile(values, [0.05, 0.5, 0.95])
    show = (lambda v: number(v, 1)) if unit else facts.size
    share, below = [], -np.inf
    for level in reading.levels:
        part = float(np.mean((values > below) & (values <= level.upto)))
        below = level.upto
        if part >= 0.005:
            share.append(f"{part:.0%} like {level.like}")
    report.say(f"On the map its median is {show(middle)}{unit}, and 90% of the pixels are between {show(low)} and {show(high)}. "
               f"Pixels: {', '.join(share)}; the border{'s are' if len(reading.levels) > 2 else ' is'} at "
               f"{listed([show(level.upto) for level in reading.levels[:-1]])}{unit}.", left_out, escape(stopped), report.once(baseline))


# ---------------------------------------------------------------------------
# The map
# ---------------------------------------------------------------------------

def describe_maps(session, screen: Screen, about: About, report: Report) -> None:
    names, above_noise = facts.map_names(session, screen), tables_above_noise(session)
    found = facts.patterns(session, names, above_noise)
    told = sorted(found, key=lambda p: -p.order)[:12]
    clear, kinds = [p for p in told if p.kind == "clear"], {p.kind for p in told}
    if clear:
        report.say(f"**{listed([escape(p.label) for p in clear[:3]])} change{'s' if len(clear) == 1 else ''} from place to "
                   f"place**; the pattern is clear.")
    elif "weak" in kinds:
        report.say("**The sample is almost uniform**: the maps show only weak patterns.")
    elif "none" in kinds:
        report.say("**The sample looks uniform**: the values differ from pixel to pixel without a pattern.")
    elif "few" in kinds:
        report.say("**There are too few spectra to see a pattern**: the table says how much the values differ.")
    else:
        report.say("**The values are the same everywhere.**" if kinds else "**This map has no values.**")
    if told:
        report.table(["Quantity", "Median", "90% of the pixels", "Pattern"],
                     [[escape(p.label), p.middle, p.spread(), p.how] for p in told])
    if len(told) < len(found):
        report.say(f"The other {len(found) - len(told)} maps have less of a pattern than these.")
    together = facts.related(found, session)
    if together:
        report.say("Over the map:")
        report.bullets(f"{escape(a)} and {escape(b)} {'rise together' if rho > 0 else 'go opposite ways'} "
                       f"(rank correlation {rho:+.2f})" for a, b, rho in together)
    report.say(" ".join(escape(line) for line in facts.map_notes(session, names, above_noise)))
    for p in (clear or told)[:4]:
        report.offer("show_map", f"Show {p.label}", _by_its_peaks(p.parameter))


def _by_its_peaks(parameter: str) -> About:
    """A map of the fitted peaks by the peaks and not by their numbers: after another map they are found again by their places."""
    if one := re.fullmatch(r"peak(\d+)_(pos|fwhm|amp)", parameter):
        return About((int(one[1]) - 1,), quantity=one[2])
    if two := facts.RATIO.fullmatch(parameter):
        return About((int(two[1]) - 1, int(two[2]) - 1), quantity="ratio")
    return About(parameter=parameter)


def show_map(session, screen: Screen, about: About, report: Report, question: str = "") -> None:
    names, clear = facts.map_names(session, screen), tables_above_noise(session)
    chosen = _wanted_map(session, screen, names, about, question, report, clear)
    if not chosen:
        return
    found, (table, lost) = facts.pattern(session, chosen, names, clear), facts.map_table(session, chosen, clear)
    if not found:
        report.say(f"**{escape(facts.parameter_label(chosen, names)[0])} has no values on the map.**", facts.left_out(lost, "the peak"))
    else:
        values = table.to_numpy(dtype=float)
        at = lambda index: facts.place(float(table.columns[index[1]]), float(table.index[index[0]]))
        highest, lowest = (np.unravel_index(pick(values), values.shape) for pick in (np.nanargmax, np.nanargmin))
        report.say(f"**{escape(found.label)}**: median {found.middle}, 90% of the pixels between {found.spread('and')}.", escape(found.without),
                   *_at_limits(session, found, names, report))
        report.say(f"Pattern: {found.how}. The highest value, {found.text(values[highest])}, is at {at(highest)}; the lowest, "
                   f"{found.text(values[lowest])}, at {at(lowest)}.")
        report.figure = {"kind": "map", "parameter": chosen, "hide_noise": lost > 0,
                         "label": found.label + (f" ({found.unit.strip()})" if found.unit else "")}
        report.act("show_on_map", "Open it on the Map page", parameter=chosen, hide_noise=lost > 0)
    report.say(_old_map(session))
    own, (peak, _, quantity) = own_formulas(session), chosen.partition("_")
    others = [p for p in visible_parameters(session)
              if p != chosen and (p in own or p.startswith(f"{peak}_") or p.endswith(f"_{quantity}")) and not p.endswith("_eta")]
    for parameter in others[:6]:
        report.offer("show_map", facts.parameter_label(parameter, names)[0], _by_its_peaks(parameter))


# The maps that belong to no peak, as people ask for them.
_OTHER_MAPS = (
    ("r_squared", r"\br ?\^?2\b|\br[ -](?:squared|quadr|carre|cuadr)|goodness|(?:quality|qualita|gute|qualite|calidad) (?:of the |del |des |du )?fit"),
    ("fit_redchi", r"\bchi\b|(?<!\w)χ ?\^?2?(?!\w)|redchi"),
    ("noise", r"(?<!above )(?<!above the )(?<!without )(?<!without the )(?<!than the )\bnoise|(?<!sopra il )(?<!senza )(?<!senza il )\brumore"
              r"|(?<!uber dem )(?<!ohne )rauschen|(?<!sans )\bbruit\b|(?<!sin )\bruido"),
)
_NO_MAPS = ("strain", "doping", "defects", "disorder", "temperature", "layers", "monolayer", "bilayer", "pressure", "stacking",
            "oxidation", "degradation", "grain size", "crystallite size", "grain boundaries", "luminescence")
_AREA = {"lorentzian": "pi / 2 * {0}_amp * {0}_fwhm", "gaussian": "sqrt(pi / (4 * log(2))) * {0}_amp * {0}_fwhm",
         "voigt": "({0}_eta * pi / 2 + (1 - {0}_eta) * sqrt(pi / (4 * log(2)))) * {0}_amp * {0}_fwhm"}


def _wanted_map(session, screen: Screen, names: Sequence[str], about: About, question: str, report: Report,
                clear: Dict[str, np.ndarray]) -> str:
    """The map a question asks for; else the one with the clearest pattern, and it says so. Empty where it has to ask back."""
    parameters = visible_parameters(session)
    if about.parameter in parameters:
        return about.parameter
    if about.parameter:
        report.say(f"**The map “{escape(about.parameter)}” is not there any more**: it was calculated from the map before this one. "
                   "Another one instead:")
    if own := mentioned(question, own_formulas(session)):
        return own
    peaks, asked = session.map_info["reference"]["peaks"], [i for i in about.peaks if i < len(names)]
    if not asked and about.place is not None:
        asked = [min(range(len(names)), key=lambda i: abs(peaks[i]["position"] - about.place))]
        report.say(f"**No peak of the map is at {number(about.place, 1)}{CM}.**{_band_there(about.place, screen, report, about.materials)} "
                   f"The closest one is {escape(names[asked[0]])}, at {number(peaks[asked[0]]['position'], 1)}{CM}:")
        about = about._replace(quantity={"distance": "pos", "ratio": "amp"}.get(about.quantity, about.quantity))
    if not asked and (other := next((parameter for parameter, words in _OTHER_MAPS if re.search(words, plain(question), re.I)), "")):
        return other
    if not asked and not about.quantity and (topic := next((topic for topic in _NO_MAPS if topic in about.words), "")):
        report.say(f"**No map shows the {topic} directly.** This is the one with the clearest pattern:")
    if asked and not about.quantity:                        # "the map of D" is the one of its height
        about = about._replace(quantity="amp")

    def made(expression: str, title: str, word: str) -> str:
        """The map with this formula; else the button that makes it."""
        there = next((n for n, text in session.custom_parameter_expressions.items() if text.replace(" ", "") == expression.replace(" ", "")), "")
        if there not in parameters:
            taken = {identifier(name) for name in session.map_results}
            report.say(f"There is no map of this {word} yet: the button makes it. The closest one there is:")
            report.act("add_map", f"Make the map of {title}", expression=expression,
                       name=next(name for name in (title, *(f"{title} ({n})" for n in range(2, 99))) if identifier(name) not in taken))
        return there

    if about.quantity in ("distance", "ratio") and len(names) == 1:
        what = "pos" if about.quantity == "distance" else "amp"
        report.say(f"**The map has one peak only**, and a {about.quantity} needs two. This is its {_WHAT[what]}:")
        about = about._replace(quantity=what)
    elif about.quantity in ("distance", "ratio"):
        if not (pair := _pair(peaks, asked, about, screen)):
            _which_two(names, peaks, asked, about.quantity, report)
            return ""
        what, sign = ("pos", "-") if about.quantity == "distance" else ("amp", "/")
        first, second = sorted(pair, key=lambda i: -peaks[i]["position"]) if about.quantity == "distance" else pair
        if (name := f"ratio_p{first + 1}_p{second + 1}") in parameters and about.quantity == "ratio":
            return name
        if there := made(f"peak{first + 1}_{what} {sign} peak{second + 1}_{what}",
                         f"{names[first]} {'−' if sign == '-' else '/'} {names[second]}", about.quantity):
            return there
        if sign == "/" and (name := f"ratio_p{second + 1}_p{first + 1}") in parameters:                     # the same, upside down
            return name
        asked, about = list(pair), about._replace(quantity=what)
    elif about.quantity == "area":
        asked = asked[:1] or [max(range(len(names)), key=lambda i: peaks[i]["amplitude"])]
        if there := made(_AREA[session.map_info["spec"]["peak_shape"]].format(f"peak{asked[0] + 1}"), f"{names[asked[0]]} area", "area"):
            return there
        about = about._replace(quantity="amp")
    quantity = about.quantity if about.quantity in facts.QUANTITIES else ""
    fitting = [f"peak{i + 1}_{q}" for i in (asked or range(len(names))) for q in ([quantity] if quantity else facts.QUANTITIES)]
    fitting = [p for p in fitting if p in parameters]
    if len(fitting) == 1:
        return fitting[0]
    found = [p for parameter in fitting if (p := facts.pattern(session, parameter, names, clear))]
    return max(found, key=lambda p: p.order).parameter if found else next(iter(fitting or parameters))


def _which_two(names: Sequence[str], peaks: Sequence[Dict[str, Any]], asked: Sequence[int], quantity: str, report: Report) -> None:
    """Ask back, with a button for the pairs of the tallest peaks. They are in the order of the ratios that every map has."""
    tallest = sorted(range(len(peaks)), key=lambda i: (i not in asked, -peaks[i]["amplitude"]))
    pairs = [pair for pair in itertools.combinations(sorted(tallest[:7 if asked else 4]), 2) if set(asked) <= set(pair)]
    a, b = (escape(names[i]) for i in pairs[0])
    report.say(f"**The {quantity} of which two peaks?** Choose them here, or ask for example for the {quantity} of {a} and {b}.")
    for pair in pairs:
        one, other = (names[i] for i in sorted(pair, key=lambda i: -peaks[i]["position"] if quantity == "distance" else i))
        report.offer("show_map", f"{one} {'−' if quantity == 'distance' else '/'} {other}", About(pair, quantity=quantity))


# ---------------------------------------------------------------------------
# Figures, data
# ---------------------------------------------------------------------------

def show_spectrum(session, screen: Screen, about: About, report: Report) -> None:
    if facts.has_fit(session):
        info = session.fit_info
        report.say(f"**The spectrum with its fit**: {facts.model_words(info['spec'])}, R² {info['r_squared']:z.4f}.", _which_spectrum(session))
        report.figure = {"kind": "fit"}
        report.offer("list_values", "Show the values")
        report.offer("check_fit", "Can this fit be trusted?")
    else:
        report.say("**The spectrum**, as it is prepared now. No peaks have been fitted yet.")
        report.figure = {"kind": "spectrum"}
        report.act("open", "Open the Fit page", page="/fit")


def describe_data(session, screen: Screen, about: About, report: Report) -> None:
    spectra = session.spectra
    shift, _ = spectra.spectrum(0)
    prep = Preprocessing.from_session(session)
    rows = []
    if session.data_mode == "map":
        rows.append(["Map", f"{len(spectra)} pixels: {len(spectra.xs)} along x ({number(spectra.xs[0])} to {number(spectra.xs[-1])} µm), "
                            f"{len(spectra.ys)} along y ({number(spectra.ys[0])} to {number(spectra.ys[-1])} µm)"])
    else:
        rows.append(["Spectra", f"{len(spectra)}"])
    rows.append(["Raman shift", f"{number(shift[0], 1)} to {number(shift[-1], 1)}{CM}, {len(shift)} points"])
    rows.append(["Cosmic rays", "removed" if prep.cosmic_rays else "not removed"])
    rows.append(["Background", f"subtracted: {_method(prep, report)}" if prep.method else "not subtracted"])
    if prep.method and prep.excluded_regions:
        rows.append(["Left out of the background", "; ".join(f"{number(a, 1)}–{number(b, 1)}" for a, b in prep.excluded_regions) + CM])
    rows.append(["Part in use", f"{number(prep.crop[0], 1)} to {number(prep.crop[1], 1)}{CM}" if prep.crop else "all of it"])
    rows.append(["Fitted", facts.model_words(session.fit_info["spec"]) if facts.has_fit(session) else "not yet"])
    if session.data_mode == "map":
        info = session.map_info
        rows.append(["Map of the fit", f"{info['pixels_fitted']} of {info['pixels']} pixels" if facts.has_map(session) else "not yet"])
    report.table(["File", escape(session.data_name or "–")], rows)
    report.offer("show_spectrum", "Show the spectrum")
    if not prep.method:
        report.act("open", "Open the Background page", page="/background")


_METHODS: Dict[str, Tuple[str, Tuple[Reference, ...], Callable[[Dict[str, Any]], str]]] = {
    "SNIP": ("SNIP", (RYAN,), lambda p: f"{p['iterations']} iterations" + (f", smoothed over {p['window_size']} points" if p.get("smoothing") else "")),
    "arPLS": ("arPLS", (BAEK,), lambda p: f"λ {p['lambda_val']:g}, up to {p['iterations']} iterations"),
    "rolling_ball": ("rolling ball", (KNEEN,), lambda p: f"window of {p['window_size']} points, {p['iterations']} times"),
    "rubberband": ("rubberband", (), lambda p: f"{p['num_points']} points"),
    "polynomial": ("polynomial", (), lambda p: f"degree {p['degree']}"),
}


def _method(prep: Preprocessing, report: Report) -> str:
    """"SNIP [1] (30 iterations, smoothed over 50 points)", with the paper to cite."""
    name, papers, settings = _METHODS[prep.method]
    return f"{name}{report.cite(*papers, note=f'The {name} background')} ({settings(prep.background)})"


# ---------------------------------------------------------------------------
# Papers, words
# ---------------------------------------------------------------------------

def _asked_together(materials: Sequence[str]) -> Asked:
    """Each name for itself: "graphene hBN" is the name of nothing."""
    each = [asked(one) for one in materials]
    return each[0]._replace(names=tuple(dict.fromkeys(name for one in each for name in one.names)),
                            kinds=tuple(dict.fromkeys(kind for one in each for kind in one.kinds)))


async def find_papers(session, screen: Screen, about: About, report: Report) -> None:
    material, words = " ".join(about.materials) or screen.material, about.words
    all_, clear = await _look(session, lambda s: [peak["position"] for peak in s.fit_info["peaks"]] if facts.has_fit(s) else [],
                              lambda s: facts.clear_positions(s) if facts.has_fit(s) else [])
    wanted = [all_[i] for i in about.peaks if i < len(all_)]
    if not wanted and about.place is not None:              # "papers about the peak at 450", which was not fitted
        wanted = [about.place]
    if not material.strip() and not words:
        report.failed = "Write what the papers should be about."
        report.say("**What should the papers be about?** Write the material in the field above, or ask for example "
                   "“papers about strain in MoS₂”.")
        return
    named = _asked_together(about.materials or [material])
    searched = _searched(named, words)
    if not searched:
        report.failed = f"“{material}” is no material that the program recognises. Write its formula or its name."
        report.say(f"**Papers can be searched only with the name of a material**, and “{escape(material)}” is none that the program recognises. "
                   "Write its formula or its name, or ask for example “papers about strain in MoS₂”.")
        return
    # The peaks of this sample say nothing about another material.
    page = asked(screen.material)
    if not wanted and (not about.materials or not page.names or {*named.names} & {*page.names, *page.layers}):
        near = [position for position in clear if not math.isnan(position)]
    else:
        near = wanted
    near = sorted(near[:peak_lookup.MOST_PEAKS]) if named.names and not words else []
    with_peaks = lambda near: f" with peaks near {_near(near)}" if near else ""
    if not screen.papers:
        report.say(f"**Papers were not searched.** They would be searched for {searched}{with_peaks(near)}.")
        report.act("search_papers", _SEARCH)
        report.failed = "The search for papers on the internet is switched off."
        return
    report.act("search_again", "Change the search", material=material, words=words)
    # Until papers are found: everything; the first material; its first word, or the material without the peaks nobody asked for.
    first = asked(about.materials[0]) if about.materials else named
    ways = [(named, words, False, near), (first, words, False, near)]
    if words or not wanted:
        ways.append((first, words.split()[0] if words else "", bool(words), []))
    papers, tried = [], {}
    try:
        for one, word, loose, places in ways:
            query = peak_lookup.abstracts_query(one, places) if places else literature.query_for(one, word, loose=loose)
            if not papers and query not in tried:
                tried[query], near = (_searched(one, word, loose=loose), with_peaks(places)), places
                papers, _ = await literature.search(query)
    except literature.LiteratureUnavailable as problem:
        report.say(f"**Papers cannot be searched now.** {problem}")
        report.failed = f"Papers cannot be searched now. {problem}"
        return
    (_, peaks), *wider = tried.values()
    if not papers:
        other = "Try fewer or other words." if words else "Try words instead, for example strain or doping."
        report.say(f"**No papers were found for {searched}**{peaks}{''.join(f', nor for {what}{where}' for what, where in wider)}. {other}")
        report.failed = f"No papers were found for {words or material}{peaks}. {other}"
        return
    what, where = wider[-1] if wider else (searched, peaks)
    report.say(f"Nothing was found for {searched}{peaks}." if wider else "", f"Papers found for **{what}**{where}:")
    lines = []
    for paper in papers[:6]:
        told = literature.telling(paper, words) if words else literature.telling(paper, "Raman", near, 1)
        cited = report.cite(paper.reference, note=" ".join(told))
        quoted = " ".join(f"“{escape(sentence)}”" for sentence in told)
        where = ", ".join(escape(part) for part in (paper.reference.short, paper.reference.journal) if part)
        lines.append(f"**{escape(paper.title)}**{cited}  \n  {where}  \n  {quoted}")
    report.bullets(lines)


def _searched(named: Asked, words: str, loose: bool = False) -> str:
    """What the query of a search asks for: "MoS₂ and WS₂, monolayer, strain"."""
    names = " or ".join(filter(None, (" and ".join(formula(name[0]) for name in named.names), *(formula(name[0]) for name in named.layers))))
    kinds = [] if loose or not names else [escape(kind.strip("()").partition(" OR ")[0]) for kind in named.kinds]
    return ", ".join(filter(None, (names, *kinds, escape(words))))


def _near(positions: Sequence[float]) -> str:
    return f"{listed([number(p, 0) for p in positions])}{CM}"


def explain_word(session, screen: Screen, about: About, report: Report, question: str = "") -> None:
    term = glossary.find(question)
    if term is None:
        report.say("**This word is not in the glossary of the program.** It explains the words of the fit, of the "
                   "background methods, of the maps and of the multivariate methods: for example FWHM, R², arPLS or PCA.")
        return
    report.say(f"**{escape(term.name)}** – {escape(term.means)}{report.cite(*term.sources, note=term.name)}")


def nothing(session, screen: Screen, about: About, report: Report, question: str = "") -> None:
    tasks = howto.asked(question)
    for task in tasks:
        report.say(howto.TASKS[task].how)
    if "add_peak" in tasks and about.place is not None and session.data is not None:
        _offer_peak(session, report, about.place)
    _open(report, [page for task in tasks for page in howto.TASKS[task].pages])
    if not tasks:
        report.say("This is not something the program can work out from your data. It can answer these questions:")
        for function in cards(session):
            report.offer(function, FUNCTIONS[function].label)


# ---------------------------------------------------------------------------
# The summary
# ---------------------------------------------------------------------------

def write_summary(session, screen: Screen, about: About, report: Report) -> None:
    spectra, prep = session.spectra, Preprocessing.from_session(session)
    title = formula(screen.material) if screen.material.strip() else escape(session.data_name or "the sample")
    report.parts.append(f"### Raman analysis of {title}")
    data = f"File {escape(session.data_name or '–')}: "
    data += (f"a map of {len(spectra.xs)} × {len(spectra.ys)} positions with {len(spectra)} spectra" if session.data_mode == "map"
             else "one spectrum" if len(spectra) == 1 else f"{len(spectra)} spectra")
    shown = "–".join(number(v, 1) for v in facts.range_in_use(session))
    report.say(f"**Data.** {data}. Range analysed: {shown}{CM}.")
    report.say(f"**Preparation.** Cosmic rays were {'removed' if prep.cosmic_rays else 'not removed'}. The background was "
               + (f"subtracted with {_method(prep, report)}." if prep.method else "not subtracted."))
    if facts.has_fit(session):
        info, names = session.fit_info, facts.fit_names(session, screen)
        spec = info["spec"]
        shape = report.cite(WERTHEIM, note="Pseudo-Voigt line shape") if spec["peak_shape"] == "voigt" else ""
        at = facts.fitted_place(session)
        report.say(f"**Fit.** {facts.model_words(spec)}{shape}, least squares"
                   f"{report.cite(MARQUARDT, note='Least-squares fit')}" + (f", spectrum {at}" if at else "") + f". R² {info['r_squared']:z.4f}.")
        _table_of_peaks(session, names, report)
        positions = facts.clear_positions(session)
        materials = _sample(screen, positions)
        matches = bands.match(materials, positions)
        if matches:
            report.say("**Assignment.** " + "; ".join(
                f"{number(info['peaks'][m.peak]['position'], 1)}{CM}: {escape(m.band.name)} of {formula(m.material.name)}, {m.band.what}"
                + _cite_band(report, m.material, m.band) for m in matches) + ".")
        for material in materials:
            for reading in material.readings:
                _read(session, screen, matches, material, reading, report, summary=True)
        answer, found = facts.verdict(session, names)
        report.say(f"**Quality.** {dict(yes='The fit can be trusted.', partly='The fit can be trusted in part.', no='The fit cannot be trusted yet.')[answer]}",
                   " ".join(escape(finding.text) for finding in found))
        report.figure = {"kind": "fit"}
    else:
        report.say("**Fit.** No peaks have been fitted yet.")
    if facts.has_map(session):
        names, clear = facts.map_names(session, screen), tables_above_noise(session)
        report.say(f"**Map.** {facts.model_words(session.map_info['spec'])} on every spectrum.",
                   " ".join(escape(line) for line in facts.map_notes(session, names, clear)))
        patterns = facts.patterns(session, names, clear)
        found = sorted((p for p in patterns if p.kind in ("clear", "weak")), key=lambda p: -p.order)[:4]
        if found:
            report.bullets(f"{escape(p.label)}: median {p.middle}, {p.spread()}; pattern {p.how}" for p in found)
        elif any(p.kind == "none" for p in patterns):
            report.say("No quantity has a pattern on the map: the sample looks uniform.")
        elif patterns:
            report.say("The map has too few spectra to see a pattern.")
    if calculated := results(session):
        newest = {}
        for result in calculated:
            newest.setdefault(result["method"], result["model_id"])
        report.say("**Multivariate analysis.** " + " ".join(
            headline(session.get_mva_registry().get(model)["artifact"]) for model in list(newest.values())[:4]))
        report.offer("describe_groups", "What the clusters mean")
    report.offer("find_papers", "Find papers on this material")


# ---------------------------------------------------------------------------
# Choosing and running
# ---------------------------------------------------------------------------

class Function(NamedTuple):
    label: str                          # on its button
    write: Callable[..., Any]
    needs: str = ""                     # "data" | "fit" | "map" | "groups"
    reads: bool = False                 # it looks for its own words in the question


FUNCTIONS: Dict[str, Function] = {
    "check_fit": Function("Can this fit be trusted?", check_fit, "fit"),
    "identify_peaks": Function("What are these peaks?", identify_peaks, "fit"),
    "describe_sample": Function("What do they say about the sample?", describe_sample, "fit"),
    "list_values": Function("Positions, widths, ratios", list_values, "fit"),
    "compare_material": Function("Is it this material?", compare_material, "fit"),
    "describe_maps": Function("What does the map say?", describe_maps, "map"),
    "show_map": Function("Show a map", show_map, "map", reads=True),
    "describe_groups": Function("Clusters and components", describe_groups, "groups", reads=True),
    "find_papers": Function("Find papers", find_papers),
    "write_summary": Function("Write a summary", write_summary, "data"),
    "show_spectrum": Function("Show the spectrum", show_spectrum, "data"),
    "describe_data": Function("The data and how they were prepared", describe_data, "data"),
    "explain_word": Function("Explain a word", explain_word, reads=True),
    "none": Function("What can I ask?", nothing, reads=True),
}
CARDS = tuple(FUNCTIONS)[:10]           # the questions the page shows to be clicked


def possible(session, function: str) -> bool:
    """Whether the loaded spectra can have what it is about: without positions there is never a map."""
    never = () if session.data is None else {"map": (), "collection": ("map",), "single": ("map", "groups")}[session.data_mode]
    return FUNCTIONS[function].needs not in never


def instead(session, function: str) -> str:
    """What answers the same question about the loaded spectra: where they differ is read on a map, and which of them
    differ, if they have no positions, in the results of the Multivariate page."""
    return "describe_groups" if function == "describe_maps" and session.data is not None and session.data_mode == "collection" \
        else function


def cards(session) -> List[str]:
    return [name for name in CARDS if possible(session, name)]


def missing(session, needs: str, report: Report) -> bool:
    """Say what has to be done first, with the button that leads there."""
    if needs and session.data is None:
        report.say("**No file is loaded.** Load one on the Data page, then ask again.")
        report.act("open", "Open the Data page", page="/")
    elif needs == "fit" and not facts.has_fit(session):
        report.say("**No peaks have been fitted yet.** Set them on the Fit page and fit a spectrum, then ask again.")
        report.act("open", "Open the Fit page", page="/fit")
    elif needs == "map" and session.data_mode != "map":
        report.say("**There is no map**: " + ("the file has one spectrum." if session.data_mode == "single" else
                                              "the spectra of this file have no positions."))
    elif needs == "map" and not facts.has_map(session):
        report.say("**No map has been calculated yet.** Run it on the Map page, then ask again.")
        report.act("open", "Open the Map page", page="/map")
    elif needs == "groups" and session.data_mode == "single":
        report.say("**There is one spectrum only**: clusters and components need several spectra.")
    elif needs == "groups" and not results(session):
        report.say("**Nothing has been calculated on the Multivariate page yet.** Run a method there, for example PCA or "
                   "k-means, then ask again.")
        report.act("open", "Open the Multivariate page", page="/multivariate")
    else:
        return False
    return True
