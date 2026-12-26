"""
Peaks looked up in papers: in abstracts at once, in whole open articles when the user asks for it.

An abstract seldom says what a peak is called, an article often does (training/peaks has the numbers).
What was read stays in the memory, and with the analysis that asked for it: the same peaks are never
looked up twice, and a peak that had a name still has it when the program is started again.
"""

from __future__ import annotations

import asyncio
import collections
import json
import logging
import re
from typing import Any, Awaitable, Callable, Dict, Iterable, List, Optional, Sequence, Set
from xml.etree import ElementTree

import httpx

from ai import article, literature
from ai.chemistry import is_compound
from ai.literature import LiteratureUnavailable, OpenArticle, Paper, any_of, term, with_its_metal
from ai.materials import Asked, asked, plain
from ai.peak_papers import Reading, Told, judge, read

MOST_PEAKS = 10                             # in one search
MOST_ARTICLES = 8                           # in one round
ROUNDS = 2                                  # of articles; the second one only for the peaks that the first left open
AT_ONCE = 3                                 # articles on their way

logger = logging.getLogger(__name__)

Progress = Callable[[int, int], Awaitable[None]]        # (articles read, articles found so far)


async def _untold(read: int, of: int) -> None:
    pass


class LookUp:
    """What was read about one material."""

    def __init__(self, typed: str) -> None:
        self.typed = typed
        self.material: Asked = asked(typed)
        self.readings: List[Reading] = []
        self.catalogues: List[str] = []                 # those that answered
        self._articles: Set[str] = set()                # the numbers of the articles that need not be fetched again
        self._in_abstracts: Set[int] = set()            # the places that were looked up, in cm-1
        self._in_reserve: Set[int] = set()              # in the second catalogue, which knows fewer papers, while the first said no
        self._in_articles: Set[int] = set()
        self._searching, self._reading = asyncio.Lock(), asyncio.Lock()

    def told(self, position: float) -> Told:
        return judge(self.readings, self.material, position)

    def unread(self, positions: Sequence[float]) -> List[float]:
        """The peaks for which reading whole articles may help."""
        return [p for p in positions if not _is_in(self._in_articles, p) and self._is_open(p)]

    def knows(self, position: float) -> bool:
        """What abstracts say about this place."""
        return _is_in(self._in_abstracts | self._in_reserve, position)

    def _is_open(self, position: float) -> bool:
        return self.told(position).standing not in ("agreed", "disagree")

    async def in_abstracts(self, positions: Sequence[float]) -> None:
        """Raises ``LiteratureUnavailable``."""
        async with self._searching:
            still_no = literature.said_no(literature.OPENALEX)
            for some in _tens([p for p in positions if not _is_in(self._in_abstracts, p) and not (still_no and _is_in(self._in_reserve, p))]):
                papers, catalogue = await literature.search(abstracts_query(self.material, some))
                for reading in await asyncio.to_thread(_read_abstracts, papers, self.material):
                    self._add(reading)
                if catalogue not in self.catalogues:
                    self.catalogues.append(catalogue)
                (self._in_reserve if literature.said_no(literature.OPENALEX) else self._in_abstracts).update(map(round, some))

    async def in_articles(self, positions: Sequence[float], progress: Progress = _untold) -> None:
        """Raises ``LiteratureUnavailable``; what was read until then is kept, also when the task is cancelled."""
        async with self._reading:
            done = found = 0
            came: Dict[str, bool] = {}

            async def fetch(hit: OpenArticle) -> None:
                nonlocal done
                async with at_once:
                    came[hit.number] = await self._fetch(hit)
                    done += 1
                    await progress(done, found)

            for some in _tens([p for p in positions if not _is_in(self._in_articles, p)]):
                looked_for: List[float] = []
                hits: List[OpenArticle] = []
                for _ in range(ROUNDS):
                    left = [p for p in some if self._is_open(p)]
                    if left and left != looked_for:
                        hits, looked_for = self._about_it_first(await literature.open_articles(articles_query(self.material, left))), left
                    new = [hit for hit in hits if hit.number not in self._articles][:MOST_ARTICLES] if left else []
                    if not new:
                        break
                    found, at_once = found + len(new), asyncio.Semaphore(AT_ONCE)
                    await progress(done, found)
                    async with asyncio.TaskGroup() as group:            # cancelled together with this task
                        for hit in new:
                            group.create_task(fetch(hit))
                    if not any(came[hit.number] for hit in new):
                        break
                if missing := list(came.values()).count(False):
                    literature.may_ask()
                    raise LiteratureUnavailable(f"PubMed Central, which keeps the open articles, did not send {missing} of {len(came)}.")
                self._in_articles.update(map(round, some))

    def _about_it_first(self, hits: Iterable[OpenArticle]) -> List[OpenArticle]:
        """The words were found anywhere in the text: the material can be an ingredient, or stand in the list of the references."""
        return sorted(hits, key=lambda hit: (not self.material.pattern.search(plain(hit.title)), not _OF_SPECTRA.search(hit.title)))

    async def _fetch(self, hit: OpenArticle) -> bool:
        """False without an answer: the article can be asked for again."""
        try:
            xml = await literature.article_xml(hit.number)
            reading = await asyncio.to_thread(_read_article, xml, hit, self.material) if xml is not None else None
        except (httpx.HTTPError, ElementTree.ParseError, literature.SwitchedOff) as problem:    # the page of a proxy is no answer either
            logger.info("%s: %r", hit.number, problem)
            return False
        if reading:
            self._add(reading)
        self._articles.add(hit.number)
        return True

    def _add(self, reading: Reading) -> None:
        """An abstract and its article, or a preprint and its paper, are one; the article says more."""
        i = next((i for i, other in enumerate(self.readings) if other.reference.is_work_of(reading.reference)), None)
        if i is None:
            self.readings.append(reading)
        elif reading.full:      # the catalogue knows the volume and the pages better than the file of the article
            self.readings[i] = reading._replace(reference=self.readings[i].reference.or_paper(reading.reference))

    # What an analysis keeps on the disk

    def to_json(self) -> Dict[str, Any]:
        return json.loads(json.dumps({"format": _FORMAT, "material": self.typed, "readings": self.readings, "catalogues": self.catalogues,
                                      **{name: sorted(getattr(self, name)) for name in _DONE}}))

    def add(self, saved: Dict[str, Any]) -> None:
        """What was read in an earlier run of the program."""
        if saved["format"] == _FORMAT and not all(set(saved[name]) <= getattr(self, name) for name in _DONE):
            for reading in saved["readings"]:
                self._add(Reading.from_json(reading))
            self.catalogues += [name for name in saved["catalogues"] if name not in self.catalogues]
            for name in _DONE:
                getattr(self, name).update(saved[name])


_OF_SPECTRA = re.compile(r"raman|phonon|vibration", re.I)
_FORMAT = 1
_DONE = ("_articles", "_in_abstracts", "_in_reserve", "_in_articles")


def _tens(positions: Sequence[float]) -> List[Sequence[float]]:
    return [positions[i:i + MOST_PEAKS] for i in range(0, len(positions), MOST_PEAKS)]


def _is_in(places: Set[int], position: float) -> bool:
    """Another fit of the same peak asks for the same papers."""
    return any(round(position) + away in places for away in (-1, 0, 1))


def _read_abstracts(papers: Iterable[Paper], material: Asked) -> List[Reading]:
    return [read(article.from_abstract(paper.reference, paper.sentences), material, paper.citations) for paper in papers]


def _read_article(xml: bytes, hit: OpenArticle, material: Asked) -> Optional[Reading]:
    try:
        return read(article.read(xml, hit.number), material, hit.citations)
    except ElementTree.ParseError:
        raise
    except Exception:                       # whatever is odd in one article, the others can be read
        logger.exception("%s cannot be read", hit.number)
        return None


# ---------------------------------------------------------------------------
# The words of the searches
# ---------------------------------------------------------------------------

def abstracts_query(material: Asked, positions: Sequence[float]) -> str:
    """(MoS2 OR "MoS 2") AND Raman AND (383 OR 382 OR 384 OR 385 OR 380)."""
    # The nearest wavenumbers and the nearest round ones: that is how papers write the place of a peak.
    places = dict.fromkeys(n for p in positions for n in (round(p), round(p) - 1, round(p) + 1, *_rounded(p)))
    named = [any_of(map(term, name)) for name in material.names]
    return " AND ".join([*named, *material.kinds, "Raman", f"({' OR '.join(map(str, places))})"])


def articles_query(material: Asked, positions: Sequence[float]) -> str:
    """MoS2 AND Raman AND ("380 cm" OR "382 cm" OR "383 cm"). Europe PMC drops small digits: "NaNO₃" would find "nano"."""
    places = dict.fromkeys(n for p in positions for n in sorted({*range(round(p) - 2, round(p) + 3), *_rounded(p)}))
    # The whole text is searched, with the names of its authors: "CaO" is one of them.
    written = lambda way: with_its_metal(way) if re.fullmatch(r"[^\W_]+(?:-[^\W_]+)*", way) else term(way)
    named = [any_of(map(written, name)) for name in material.names]
    return " AND ".join([*named, *material.kinds, "Raman", "(" + " OR ".join(f'"{n} cm"' for n in places) + ")"])


def _rounded(position: float) -> List[int]:
    return [5 * round(position / 5), 10 * round(position / 10)]


# ---------------------------------------------------------------------------
# The materials that were looked up
# ---------------------------------------------------------------------------

_MOST_MATERIALS = 20
_look_ups: "collections.OrderedDict[str, LookUp]" = collections.OrderedDict()


def of(typed: str, saved: Iterable[Dict[str, Any]] = ()) -> LookUp:
    """The same one each time a material is asked for, with what the analysis has ``saved`` of it."""
    key = _key(typed)
    if key not in _look_ups:
        _look_ups[key] = LookUp(typed)
    _look_ups.move_to_end(key)
    while len(_look_ups) > _MOST_MATERIALS:
        _look_ups.popitem(last=False)
    for one in saved:
        if _key(one["material"]) == key:
            _look_ups[key].add(one)
    return _look_ups[key]


def _key(typed: str) -> str:
    return " ".join(plain(typed).split())


def google_scholar(typed: str, position: float) -> str:
    """The address of a search that also knows the papers that are not open."""
    said = [next(filter(is_compound, name), name[-1]) for name in asked(typed).names]
    names = " ".join(f'"{name}"' if " " in name else name for name in said)
    return str(httpx.URL("https://scholar.google.com/scholar", params={"q": f'{names} Raman "{round(position)} cm-1"'}))
