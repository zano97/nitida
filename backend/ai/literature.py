"""
The open catalogues of papers, and the open articles of PubMed Central.

Papers are found with OpenAlex, or with Europe PMC when that is busy; articles that can be read in
full with Europe PMC. None of them needs an account. Only the words of a search leave this computer:
the material, the positions of the peaks, what the user typed.
"""

from __future__ import annotations

import asyncio
import collections
import contextvars
import functools
import html
import json
import logging
import re
import ssl
import time
import unicodedata
from typing import Any, Callable, Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple

import certifi
import httpx

from ai.article import FORMULA_APART
from ai.chemistry import ELEMENTS, elements, is_compound
from ai.materials import SPELT, Asked
from ai.peak_names import numbers
from ai.references import Reference

OPENALEX = "https://api.openalex.org/works"
EUROPE_PMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
ARTICLES = "https://pmc-oa-opendata.s3.amazonaws.com"
# Seconds between two requests, whoever asks: what a service wants, or what it has never refused.
PAUSE = {OPENALEX: 5.0, EUROPE_PMC: 10.0, ARTICLES: 1.0}
LONGEST_WAIT = 30.0                         # for a service that said no
LONGEST_ANSWER = 30.0
LARGEST = 4_000_000                         # bytes; of 1281 articles one was larger, a book of posters
CLIENT = "Nitida/2"
_FIELDS = ("id,doi,display_name,publication_year,cited_by_count,authorships,primary_location,biblio,"
           "abstract_inverted_index")

logger = logging.getLogger(__name__)


class LiteratureUnavailable(Exception):
    """The text is for the user."""


class SwitchedOff(LiteratureUnavailable):
    def __init__(self) -> None:
        super().__init__("The search for papers on the internet was switched off.")


class Paper(NamedTuple):
    reference: Reference
    citations: int
    sentences: Tuple[str, ...]            # of the abstract

    @property
    def title(self) -> str:
        return self.reference.title

    @property
    def url(self) -> str:
        return self.reference.link


# ---------------------------------------------------------------------------
# Asking
# ---------------------------------------------------------------------------

_free_at: Dict[str, float] = {}             # when a service may be asked again, in time.monotonic()
_queues: Dict[str, asyncio.Lock] = collections.defaultdict(asyncio.Lock)


class _TooLarge(Exception):
    pass


@functools.lru_cache(maxsize=1)
def _trusted() -> ssl.SSLContext:
    """With the certificates of this computer: an antivirus or an institute may read along with its own one."""
    context = ssl.create_default_context()
    context.load_verify_locations(certifi.where())
    return context


def said_no(service: str) -> bool:
    """And it is still too early to ask again."""
    return _free_at.get(service, 0.0) - time.monotonic() > LONGEST_WAIT


_times_off = 0                              # how often the user has switched the search off
_allowed_at: "contextvars.ContextVar[int]" = contextvars.ContextVar("allowed_at", default=-1)


def allow() -> None:
    """What this task does from here on may ask the internet, until the search is switched off."""
    _allowed_at.set(_times_off)


def switch_off() -> None:
    """Whatever waits for its turn now, for any analysis, asks for nothing more."""
    global _times_off
    _times_off += 1


def may_ask() -> None:
    """Raises ``SwitchedOff``."""
    if _allowed_at.get() not in (-1, _times_off):
        raise SwitchedOff


async def _turn(service: str) -> None:
    """One request after the other; who gives up leaves the queue."""
    async with _queues[service]:
        may_ask()
        while (wait := _free_at.get(service, 0.0) - time.monotonic()) > 0:
            if said_no(service):
                raise httpx.RequestError(f"{service} is left alone for another {wait:.0f} s")
            await asyncio.sleep(min(wait, 0.5))
            may_ask()
        _free_at[service] = time.monotonic() + PAUSE[service]


async def _get(service: str, path: str = "", **params: Any) -> bytes:
    """Waits for its turn. Raises ``httpx.HTTPError`` without an answer, ``_TooLarge``, ``SwitchedOff``."""
    await _turn(service)
    # OpenAlex wants an address for questions about a program; it is the one of Nitida, not of the user.
    client = f"{CLIENT} (mailto:support.nitida@gmail.com)" if service == OPENALEX else CLIENT
    try:
        async with (asyncio.timeout(LONGEST_ANSWER),
                    httpx.AsyncClient(timeout=httpx.Timeout(LONGEST_ANSWER, connect=8.0), headers={"User-Agent": client}, verify=_trusted()) as http,
                    http.stream("GET", service + path, params=params or None) as reply):
            # The 403 of an article is about this article.
            if reply.status_code == 429 or (reply.status_code in (401, 403) and service != ARTICLES):
                _free_at[service] = time.monotonic() + _rest(reply)
            reply.raise_for_status()
            if reply.headers.get("Content-Encoding", "gzip").lower() not in ("gzip", "deflate", "identity"):
                raise httpx.DecodingError(f"{path} was packed more than once")           # a thousand times larger each time
            body = bytearray()
            async for part in reply.aiter_bytes():
                body += part
                if len(body) > LARGEST:
                    raise _TooLarge(f"{path} is larger than {LARGEST} bytes")
            return bytes(body)
    except (httpx.HTTPError, _TooLarge):
        raise
    except Exception as problem:            # it took too long; a proxy or a certificate of this computer that httpx cannot use
        raise httpx.RequestError(repr(problem)) from problem


def _rest(refusal: httpx.Response) -> float:
    """How many seconds a service that said no is left alone."""
    wanted = refusal.headers.get("Retry-After", "")
    return min(float(wanted), 1800.0) if wanted.isdigit() else 60.0 if refusal.status_code == 429 else 1800.0


class Found(NamedTuple):
    papers: List[Paper]
    catalogue: str                          # that answered


async def search(query: str) -> Found:
    """Up to 50 papers with an abstract, the most relevant first."""
    strange, reached = "", False
    for name, catalogue in (("OpenAlex", _openalex), ("Europe PMC", _europe_pmc)):
        try:
            return Found(_once(await catalogue(query)), name)
        except SwitchedOff:
            raise
        except httpx.HTTPError as problem:
            logger.info("%s did not answer: %r", name, problem)
            reached = isinstance(problem, httpx.HTTPStatusError)            # the last one that was asked just now
        except Exception:                   # an answer that makes no sense
            logger.exception("The answer of %s cannot be read", name)
            strange = name
    raise LiteratureUnavailable(f"{strange} sent an answer that the program cannot read. Try again later." if strange else
                                "The catalogues of papers are out of order or busy at the moment. Try again later." if reached else
                                "The catalogues of papers cannot be reached. Check the internet connection, or try again later.")


class OpenArticle(NamedTuple):
    number: str                             # "PMC1234567"
    citations: int
    title: str = ""


async def open_articles(query: str) -> List[OpenArticle]:
    """Articles that anybody may read and quote (CC BY), with these words anywhere in their text. Not the retracted ones."""
    try:
        found = json.loads(await _get(EUROPE_PMC, query=f'{query} AND OPEN_ACCESS:Y AND LICENSE:"cc by"', format="json",
                                      pageSize=100, resultType="lite"))
        hits = [OpenArticle(work["pmcid"], _count(work.get("citedByCount")), tidy(html.unescape(str(work.get("title") or ""))))
                for work in found["resultList"]["result"]
                if re.fullmatch(r"PMC\d+", work.get("pmcid") or "") and "retract" not in (work.get("pubType") or "").lower()]
        return list({hit.number: hit for hit in hits}.values())
    except SwitchedOff:
        raise
    except httpx.HTTPError as problem:
        logger.info("Europe PMC did not answer: %r", problem)
    except Exception:
        logger.exception("The answer of Europe PMC cannot be read")
    raise LiteratureUnavailable("Europe PMC, which finds the open articles, did not answer.")


async def article_xml(number: str) -> Optional[bytes]:
    """``None`` when it is not there, or too large. Raises ``httpx.HTTPError`` when there is no answer."""
    for version in (1, 2, 3):                                   # a few have no first version
        try:
            return await _get(ARTICLES, f"/{number}.{version}/{number}.{version}.xml")
        except httpx.HTTPStatusError as problem:
            if problem.response.status_code != 404:
                raise
        except _TooLarge:
            return None
    return None


# ---------------------------------------------------------------------------
# The words of a search
# ---------------------------------------------------------------------------

def query_for(material: Asked, words: str = "", loose: bool = False) -> str:
    """"MoS2/WS2 on SiO2", "strain" -> (MoS2 OR WS2) AND strain AND Raman. ``loose`` leaves out "monolayer"."""
    first = [any_of(map(term, name)) for name in material.names]
    ways = [f"({' AND '.join(first)})" if len(first) > 1 else first[0]] if first else []
    ways += [term(way) for name in material.layers for way in name]
    wanted = [any_of(ways), *([] if loose else material.kinds)] if ways else []
    wanted += [term(word) for word in _words(words) if word.lower() != "raman"] + ["Raman"]
    return " AND ".join(wanted)


def _words(text: str) -> List[str]:
    found = re.findall(r"[^\W_]+(?:[-.\u2010-\u2015][^\W_]+)*", unicodedata.normalize("NFKC", text))              # "Mo0.5W0.5S2" is one
    return [word for word in found if word.upper() not in ("AND", "OR", "NOT")]


def any_of(words: Iterable[str]) -> str:
    words = list(dict.fromkeys(words))
    return f"({' OR '.join(words)})" if len(words) > 1 else words[0]


# Of the abstracts found for "CdS" most are about carbon dots (CDs); GaS is gas, TiN is tin.
_TAKEN_FOR_A_WORD = {"CdS", "CoS", "GaP", "GaS", "PbS", "TiN"}


def with_its_metal(formula: str) -> str:
    """"GaS" -> (GaS AND gallium), as a catalogue does not know capitals. Formulas with digits stay as they are."""
    if not re.fullmatch(r"(?:[A-Z][a-z]?){2}", formula) or not is_compound(formula):
        return formula
    metal = ELEMENTS[elements(formula)[0]]
    return f"({formula} AND {any_of((metal, SPELT.get(metal, metal)))})"


def term(word: str) -> str:
    """The digits of a formula are often cut off in the catalogue: "MoS 2". Brackets, commas and points stand inside quotes."""
    if word in _TAKEN_FOR_A_WORD:
        return with_its_metal(word)
    if not re.fullmatch(r"[^\W_]+(?:-[^\W_]+)*", word):
        return '"' + " ".join(word.replace('"', " ").split()) + '"'
    split = re.sub(r"(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])", " ", word)
    return f'({word} OR "{split}")' if split != word and "-" not in word else word


# ---------------------------------------------------------------------------
# What a catalogue answers
# ---------------------------------------------------------------------------

async def _openalex(query: str) -> List[Paper]:
    found = json.loads(await _get(OPENALEX, **{"search.title_and_abstract": query, "filter": "has_abstract:true",
                                               "per_page": 50, "select": _FIELDS}))

    def paper(work: Dict[str, Any]) -> Optional[Paper]:
        index = work.get("abstract_inverted_index") or {}
        words = sorted((place, word) for word, places in index.items() for place in places)
        biblio = work.get("biblio") or {}
        return _paper(
            title=work.get("display_name"), abstract=" ".join(word for _, word in words),
            authors=[_family_first((a.get("author") or {}).get("display_name") or "") for a in work.get("authorships") or []],
            journal=((work.get("primary_location") or {}).get("source") or {}).get("display_name"),
            year=work.get("publication_year"), volume=biblio.get("volume"), issue=biblio.get("issue"),
            pages=_pages(biblio.get("first_page"), biblio.get("last_page")),
            doi=work.get("doi"), url=work.get("id"), citations=work.get("cited_by_count"))
    return _each(found["results"], paper)


async def _europe_pmc(query: str) -> List[Paper]:
    """Fewer physics journals, but open when the other one is busy."""
    found = json.loads(await _get(EUROPE_PMC, query=f"TITLE_ABS:({query})", resultType="core", format="json", pageSize=50))

    def paper(work: Dict[str, Any]) -> Optional[Paper]:
        issue = work.get("journalInfo") or {}
        people = (work.get("authorList") or {}).get("author") or []
        return _paper(
            title=(work.get("title") or "").rstrip("."), abstract=work.get("abstractText"),
            authors=[f"{p['lastName']}, {p.get('firstName') or ' '.join(p.get('initials') or '')}".rstrip(", ") for p in people if p.get("lastName")],
            journal=_journal((issue.get("journal") or {}).get("title") or "") or (work.get("bookOrReportDetails") or {}).get("publisher"),  # a preprint
            year=int(work["pubYear"]) if str(work.get("pubYear", "")).isdigit() else None,
            volume=issue.get("volume"), issue=issue.get("issue"), pages=work.get("pageInfo"),
            doi=work.get("doi"), url=f"https://europepmc.org/article/{work.get('source')}/{work.get('id')}",
            citations=work.get("citedByCount"))
    return _each(found["resultList"]["result"], paper)


def _once(papers: Sequence[Paper]) -> List[Paper]:
    """A preprint and its paper are one, in the place of the first of them."""
    works: List[Paper] = []
    for paper in papers:
        i = next((i for i, other in enumerate(works) if other.reference.is_work_of(paper.reference)), None)
        if i is None:
            works.append(paper)
        elif works[i].reference.or_paper(paper.reference) is paper.reference:
            works[i] = paper
    return works


def _each(works: Sequence[Dict[str, Any]], paper: Callable[[Dict[str, Any]], Optional[Paper]]) -> List[Paper]:
    """An odd record costs that paper, not the others. Raises ``ValueError`` when all of them are odd."""
    papers = []
    for work in works:
        try:
            papers.append(paper(work))
        except Exception:
            logger.exception("A record of a catalogue cannot be read")
    if works and not papers:
        raise ValueError("no record can be read")
    return [paper for paper in papers if paper]


def _count(number: Any) -> int:
    return max(0, number) if isinstance(number, int) else 0


_GROUP = re.compile(r"\b(?:collaboration|consortium|group|team|network|project|committee|society|institute|association)\b", re.I)
_YOUNGER = re.compile(r"(?:Jr|Sr)\.?|I{2,3}|IV")
_PARTICLE = re.compile(r"^(?:de|del|della|di|da|do|dos|du|la|le|van|von|der|den|ter|ten|el|al|bin|ibn)$", re.I)


def _family_first(name: str) -> str:
    """"Laurens van der Maaten" -> "van der Maaten, Laurens", "Robert Smith Jr." -> "Smith Jr., Robert"; a collaboration stays as it is."""
    words = re.sub(r",(?=\s*(?:Jr|Sr|I{2,3}|IV)\b)", "", name).split()
    if len(words) < 2 or "," in " ".join(words) or _GROUP.search(name):
        return " ".join(words)
    start = len(words) - (2 if len(words) > 2 and _YOUNGER.fullmatch(words[-1]) else 1)
    while start > 1 and _PARTICLE.match(words[start - 1]):
        start -= 1
    return f"{' '.join(words[start:])}, {' '.join(words[:start])}"


_SMALL = frozenset("a an and at by de der des di du et for für in la le npj of on the to und with y zur".split())


def _journal(name: str) -> str:
    """From the catalogue of a library: "Advanced science (Weinheim, Germany)", "Langmuir : the ACS journal of surfaces" ->
    "Advanced Science", "Langmuir"."""
    name = " ".join(name[:300].split()).replace("(International ed. in English)", "International Edition")
    name = re.sub(r"\s+[:=]\s.*|\s*\([^()]*,[^()]*\)\s*$|\.\s*$", "", name)
    name = re.sub(r"\.\s+((?:(?:Part|Section|Series)\s+)?[A-Z])(?:,.*)?$", r" \1", name)      # "Journal of physical chemistry. C, Nanomaterials"
    return " ".join(word[0].upper() + word[1:] if word.islower() and word not in _SMALL else word for word in name.replace(". ", ": ").split())


def _pages(first: Optional[str], last: Optional[str]) -> str:
    return "-".join(dict.fromkeys(page for page in (first, last) if page))


def _paper(title: Optional[str], abstract: Optional[str], authors: Sequence[str], journal: Optional[str], year: Optional[int],
           volume: Optional[str], issue: Optional[str], pages: Optional[str], doi: Optional[str], url: Optional[str],
           citations: Optional[int]) -> Optional[Paper]:
    clean = lambda text: tidy(html.unescape(whole(str(text or ""))))
    if not (title := clean(title)):
        return None
    return Paper(
        Reference("; ".join(whole(author) for author in authors if author), title, clean(journal), year,
                  *(whole(str(part or "")) for part in (volume, issue, pages)),
                  re.sub(r"^https?://(?:dx\.)?doi\.org/", "", whole(doi or "")), url if (url or "").startswith("https://") else ""),
        _count(citations), tuple(_sentences(clean(abstract))))


def whole(text: str) -> str:
    """Without halves of characters, which JSON can carry and no file can hold."""
    return text.encode("utf-8", "replace").decode("utf-8")


_MINUS = "[-\u2010-\u2015\u2212\u207b]"
_POWER = rf"{_MINUS}\s*[1\u00b9]"
_UNIT = re.compile(rf"\s*\bcm\s*(?:\^?\s*\{{+\s*{_POWER}\s*\}}+|\(\s*{_POWER}\s*\)|\^?\s*{_POWER}(?!\d))")
# The symmetry of a mode, taken apart by its subscripts: "E 2 g 1", "A 1g", "E1 2 g".
_SYMMETRY = re.compile(r"\b([ABEFT])((?:\s?\d){0,2})\s?([gu])(\s?\d)?\b")
_FORMULA_APART = re.compile(FORMULA_APART)
_LONGEST_TEXT = 20_000                      # characters: four times a long abstract


def tidy(text: str) -> str:
    """Without the remains of the typesetting: <sub>, $A_{1g}$, "cm(-1)", "cm ⁻ 1"."""
    text = re.sub(r"\s+", " ", text)[:_LONGEST_TEXT]
    text = re.sub(r"<h\d>[^<>]{0,80}</h\d>", " ", text)                 # "Results"
    text = re.sub(r"</?[A-Za-z][\w:-]{0,20}(?:\s[^<>]{0,200})?/?>", "", text)                 # not "T < 10 K and x > 0.5"
    text = _UNIT.sub(" cm-1", text)
    text = re.sub(r"\\(?:rm|mathrm|mathit|text|it|bf)\b|[${}_^\\]", "", text)
    for taken_apart in (_SYMMETRY, _FORMULA_APART):
        text = taken_apart.sub(lambda m: re.sub(r"\s", "", m.group()), text)
    text = re.sub(r"^\s*abstract[\s:.]+", "", re.sub(r"\s+", " ", text), flags=re.I)
    return re.sub(r"\s+([,.;)])", r"\1", text).strip()


def _sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])(?<!al\.)(?<!e\.g\.)(?<!i\.e\.)(?<!Fig\.)(?<!ca\.)(?<!vs\.)\s+(?=[A-Z(\[\u201c\"])", text)
    return [part.strip() for part in parts if part.strip()]


def telling(paper: Paper, words: str = "", positions: Sequence[float] = (), most: int = 2, longest: int = 300) -> List[str]:
    """The sentences of an abstract that answer a search: they contain its words, one of its peaks, or a result."""
    stems = [word.lower()[:6] for word in _words(words)]

    def worth(sentence: str) -> float:
        there = [number.value for number in numbers(sentence) if number.kind != "range"] if positions else []
        return (sum(stem in sentence.lower() for stem in stems)
                + sum(min((abs(value - position) for value in there), default=99.0) < 3 for position in positions)
                + 0.5 * bool(re.search(r"cm-1|%|\bwe (?:find|show|observe)", sentence)))

    best = sorted(range(len(paper.sentences)), key=lambda i: (-worth(paper.sentences[i]), i))[:most]
    return [s if len(s) <= longest else s[:longest].rsplit(" ", 1)[0] + " …" for s in (paper.sentences[i] for i in sorted(best))]
