"""
The assistant: a question, or a click on one of its buttons, becomes one function of ``reports``.
The result is kept with the analysis, like the fit and the map it was read from.

Reading whole articles takes about 20 seconds: it goes on in the background, and then the result is
written again in its place. What was read of them is kept with the analysis too.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import uuid
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from ai import chooser, facts, howto, literature, peak_lookup, reports
from ai.facts import Screen
from ai.literature import LiteratureUnavailable
from ai.question import About, read
from core.preprocess import Preprocessing
from services.fitting_service import fit_is_stale, now_utc
from services.map_service import map_is_stale

MOST_MESSAGES = 200


class NotAnswered(Exception):
    """Papers were not found or could not be searched, and the result this one was asked instead of says more. The text is for the user."""


# Below this probability the user chooses between the likely functions. Of 5232 questions of writers it
# had not learned from, 93 % were above it, and 96.5 % of those were understood (training/chooser).
SURE = 0.5

logger = logging.getLogger(__name__)


def _peaks(session, function: str, screen: Screen) -> Tuple[List[str], List[float]]:
    """The names and the positions that a question can speak of: of the fit or, for the map, of the map."""
    if reports.FUNCTIONS[function].needs == "map" and facts.has_map(session):
        names, peaks = facts.map_names(session, screen), session.map_info["reference"]["peaks"]
    elif facts.has_fit(session):
        names, peaks = facts.fit_names(session, screen), session.fit_info["peaks"]
    else:
        return [], []
    return names, [peak["position"] for peak in peaks]


def _about(session, function: str, screen: Screen, question: str, about: Optional[About], instead_of: str) -> About:
    """What to look at. A question that goes on from another one ("and its width?") takes the peaks of the result before it;
    the same question asked again, those it had. After another fit they are found by their positions, or are gone."""
    names, positions = _peaks(session, function, screen)
    before = next((m for m in reversed(session.chat_history) if not instead_of or m["id"] == instead_of), None)
    same, gone = [], None
    for place in before["places"] if before else ():
        closest = min(range(len(positions)), key=lambda i: abs(positions[i] - place), default=None)
        if closest is None or abs(positions[closest] - place) > max(10.0, 0.02 * place):
            gone = place if gone is None else gone
        elif closest not in same:                           # two of them can be one peak by now
            same.append(closest)
    if about is None:
        previous = About.from_json(before["about"])._replace(peaks=tuple(same)) if before else None
        return read(question, names, positions, previous, screen.material)
    if not instead_of or not before or about.peaks != About.from_json(before["about"]).peaks:
        return about
    return about._replace(peaks=tuple(same)) if gone is None else about._replace(peaks=(), place=gone)


_answering: Dict[str, List[str]] = {}       # by the analysis


@contextlib.contextmanager
def _working_on(session, question: str):
    now = _answering.setdefault(session.id, [])
    now.append(question)
    try:
        yield
    finally:
        now.remove(question)
        if not now:
            _answering.pop(session.id, None)


def answering(session) -> Optional[str]:
    """What is being answered now: a page that was left and opened again can wait for the result."""
    return next(iter(_answering.get(session.id, ())), None)


async def ask(session, question: str, screen: Screen) -> Dict[str, Any]:
    """The result of the function that answers the question, or the functions that may when it is not clear."""
    likely = [(reports.instead(session, name), sure) for name, sure in await asyncio.to_thread(chooser.choose, question)]
    others = list(dict.fromkeys(name for name, _ in likely[:3] if name != "none" and reports.possible(session, name)))
    if await asyncio.to_thread(howto.asked, question):      # "how do I add a peak?" is about the program, not about the data
        chosen = "none"
    elif likely and likely[0][1] >= SURE:
        chosen = likely[0][0]
    else:
        return {"message": None, "guesses": others}
    return {"message": await run(session, chosen, screen, question, others=[name for name in others if name != chosen]), "guesses": []}


async def run(session, function: str, screen: Screen, question: str = "", about: Optional[About] = None,
              others: Sequence[str] = (), instead_of: str = "") -> Dict[str, Any]:
    """Run a function and keep its result. ``about`` comes with a button, else it is read in the question.
    ``others`` are what the question may have meant; the result takes the place of the one ``instead_of``.
    Raises ``NotAnswered``."""
    def keep(message: Dict[str, Any], papers: List[Dict[str, Any]]) -> None:
        with session.lock:
            kept = [other for other in session.chat_history if not instead_of or other["id"] != instead_of]
            session.chat_history = [*kept, message][-MOST_MESSAGES:]
            _keep_papers(session, papers)

    with _working_on(session, question or reports.FUNCTIONS[function].label):
        literature.allow()
        message = await _result(session, function, screen, question, about, others, instead_of)
        _give_up(session, instead_of)
        await asyncio.to_thread(keep, message, _read_of(session, message))
    return {**message, "current": True, "reading": None}


async def _result(session, function: str, screen: Screen, question: str, about: Optional[About], others: Sequence[str],
                  instead_of: str = "") -> Dict[str, Any]:
    chosen, report = reports.FUNCTIONS[function], reports.Report()

    def prepare():
        with session.lock:
            subject, (_, positions) = _about(session, function, screen, question, about, instead_of), _peaks(session, function, screen)
            return (subject, [positions[i] for i in subject.peaks if i < len(positions)], _stamp(session),
                    not reports.missing(session, chosen.needs, report))

    def write() -> None:
        with session.lock:
            chosen.write(session, screen, subject, report, **more)

    # A fit or a map may hold the lock for a while: the other requests must not wait for it.
    subject, places, stamp, ready = await asyncio.to_thread(prepare)
    more = {"question": question} if chosen.reads else {}
    if ready and inspect.iscoroutinefunction(chosen.write):
        await chosen.write(session, screen, subject, report, **more)
    elif ready:
        await asyncio.to_thread(write)
    if instead_of and report.failed:
        raise NotAnswered(report.failed)
    return {"id": uuid.uuid4().hex, "at": now_utc(), "question": question, "function": function,
            "about": subject.to_json(), "places": places, "others": list(others), "material": screen.material,
            **report.to_json(), "problem": "", "stamp": stamp}


def _read_of(session, message: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [peak_lookup.of(material, session.papers_read).to_json() for material in message["looked_up"]]


def _keep_papers(session, read_now: Sequence[Dict[str, Any]] = ()) -> None:
    """What was read about a material stays with the analysis as long as a result speaks of it."""
    needed = {material for message in (*session.chat_history, *(m for _, m in session.removed_answers)) for material in message["looked_up"]}
    papers = {one["material"]: one for one in (*session.papers_read, *read_now)}
    session.papers_read = [one for material, one in papers.items() if material in needed]


def _stamp(session) -> Dict[str, Any]:
    """Which data, fit and map a result was read from, as JSON."""
    prepared = None if session.data is None else [Preprocessing.from_session(session).describe(), session.working_coords()]
    return json.loads(json.dumps({
        "file": session.data_name, "prepared": prepared,
        # The time has seconds only. An answer about a fit says when the background was changed after it.
        "fit": [session.fit_info["fit_context"]["fitted_at"], session.fit_info["redchi"], fit_is_stale(session)] if facts.has_fit(session) else None,
        "map": [session.map_info["fitted_at"], session.map_results_version, map_is_stale(session)] if facts.has_map(session) else None}))


def history(session) -> List[Dict[str, Any]]:
    """Every result, with ``current``: its numbers and its figure are those of the analysis as it is now."""
    readings = dict(_readings)                              # first: one that ends now has its result in the messages
    with session.lock:
        now, messages = _stamp(session), list(session.chat_history)
        groups = {result["model_id"] for result in reports.results(session)}
    return [{**message, "current": _same(message, now, groups),
             "reading": reading.progress if (reading := readings.get((session.id, message["id"]))) else None} for message in messages]


def _same(message: Dict[str, Any], now: Dict[str, Any], groups: Set[str]) -> bool:
    needs = reports.FUNCTIONS[message["function"]].needs if message["function"] in reports.FUNCTIONS else ""
    then, figure = message["stamp"], (message.get("figure") or {}).get("kind")
    if needs == "groups":                                   # a result never changes: it is there or not
        return message["figure"]["model"] in groups if figure else not groups
    parts = {"": (), "fit": ("file", "fit"), "map": ("file", "map"), "data": ("file", "prepared", "fit", "map")}[needs]
    also = [part for part, there in (("fit", figure == "fit"), ("map", figure == "map" or message.get("quotes_map"))) if there]
    return all(then[part] == now[part] for part in (*parts, *also))


def forget(session, message: Optional[str] = None) -> None:
    """One result, or all of them."""
    with session.lock:
        gone = [(place, m) for place, m in enumerate(session.chat_history) if message is None or m["id"] == message]
        session.chat_history = [] if message is None else [m for m in session.chat_history if m["id"] != message]
        session.removed_answers = gone
        _keep_papers(session)
    for _, one in gone:
        _give_up(session, one["id"])


def bring_back(session) -> bool:
    """The results that were removed last, in their places. False: there are none."""
    with session.lock:
        removed, session.removed_answers = session.removed_answers, []
        messages = list(session.chat_history)
        for place, message in removed:
            messages.insert(place, message)
        session.chat_history = messages[-MOST_MESSAGES:]
    return bool(removed)


# ---------------------------------------------------------------------------
# Whole articles about the peaks that the abstracts did not explain
# ---------------------------------------------------------------------------

class _Reading:
    def __init__(self) -> None:
        self.progress = {"read": 0, "of": 0}            # articles; "of" is 0 while they are searched
        self.articles: Optional[asyncio.Task] = None    # what the Stop button ends
        self.task: Optional[asyncio.Task] = None        # the articles, and then the result written again


_readings: Dict[Tuple[str, str], _Reading] = {}         # by the analysis and the result: a copy of an analysis has the same results


def read_articles(session, message: str, screen: Screen) -> bool:
    """Start reading for a result, or go on. False: there is no such result, or nothing to read for it."""
    result = next((m for m in session.chat_history if m["id"] == message), None)
    if result is None or not result["unread"] or not screen.papers:
        return False
    if (session.id, message) not in _readings:
        literature.allow()
        reading = _readings[session.id, message] = _Reading()
        # The page may be about another material by now.
        reading.task = asyncio.create_task(_read_articles(session, result, screen._replace(material=result["material"]), reading))
    return True


async def stop_reading(session, message: str) -> None:
    """No article more: the result is written again with those that were read."""
    if reading := _readings.get((session.id, message)):
        if reading.articles:
            reading.articles.cancel()
        await asyncio.wait([reading.task], timeout=5)


def _give_up(session, message: str) -> None:
    """The result is gone."""
    if (reading := _readings.pop((session.id, message), None)) and reading.task:
        reading.task.get_loop().call_soon_threadsafe(reading.task.cancel)


async def _read_articles(session, result: Dict[str, Any], screen: Screen, reading: _Reading) -> None:
    """``problem``, in the result, says why something could not be read."""
    again, problem = result, ""
    try:
        with session.in_use():
            try:
                reading.articles = asyncio.create_task(_look_up(session, result, reading))
                try:
                    await reading.articles
                except asyncio.CancelledError:
                    if asyncio.current_task().cancelling():     # not the Stop button
                        raise
                except LiteratureUnavailable as why:
                    problem = f"Not every article could be read. {why}"
                if (reading.progress["read"] or not problem) and await asyncio.to_thread(_is_wanted, session, result):
                    again = await _result(session, result["function"], screen._replace(known_only=True), result["question"],
                                          About.from_json(result["about"]), result["others"])
            except Exception:
                logger.exception("The articles for a result could not be read")
                again, problem = result, "The articles could not be read, because of an error in the program."
            await asyncio.to_thread(_replace, session, result, {**again, "id": result["id"], "at": result["at"], "problem": problem},
                                    _read_of(session, again))
            session.request_save()
    finally:
        if _readings.get((session.id, result["id"])) is reading:    # not a newer one
            del _readings[session.id, result["id"]]


async def _look_up(session, result: Dict[str, Any], reading: _Reading) -> None:
    """Raises ``LiteratureUnavailable`` when something could not be read about one of the materials."""
    problems: List[str] = []
    for wanted in result["unread"]:
        before = dict(reading.progress)

        async def moved(read: int, of: int) -> None:
            reading.progress = {"read": before["read"] + read, "of": before["of"] + of}
            if not await asyncio.to_thread(_is_wanted, session, result):
                reading.articles.cancel()

        look_up = peak_lookup.of(wanted["material"], session.papers_read)
        try:
            await look_up.in_abstracts(wanted["searched"])          # they are known, and nothing is asked
            await look_up.in_articles(wanted["positions"], moved)
        except LiteratureUnavailable as why:
            problems.append(str(why))
    if problems:
        raise LiteratureUnavailable(" ".join(dict.fromkeys(problems)))


def _is_wanted(session, result: Dict[str, Any]) -> bool:
    """It is still there, and the analysis is the one it was read from."""
    with session.lock:
        return (not session.deleted and any(one["id"] == result["id"] for one in session.chat_history)
                and _same(result, _stamp(session), set()))


def _replace(session, old: Dict[str, Any], new: Dict[str, Any], papers: Sequence[Dict[str, Any]]) -> None:
    with session.lock:
        if _is_wanted(session, old) and _same(old, new["stamp"], set()):
            session.chat_history = [new if one["id"] == old["id"] else one for one in session.chat_history]
            _keep_papers(session, papers)
