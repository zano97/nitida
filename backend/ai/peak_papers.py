"""
What papers call the peaks of a material.

An article is read once for a material: every number that can be a peak becomes a ``Claim``, with the
name its sentence gives it and the other materials the sentence names. Then the articles vote. A name
counts when two of them give it, and a sentence that is also about another material has no vote:
that material is shown instead.
"""

from __future__ import annotations

import collections
import math
import re
from typing import Dict, List, NamedTuple, Pattern, Sequence, Set, Tuple

from ai.article import Article, Passage, show
from ai.materials import Asked, Other, also_called, beside, others, plain, short_names
from ai.peak_names import BOND, WORTH, Name, Number, amino_acid, is_carbon, meaning, names, numbers, of_a_metal, pair, places, what_vibrates
from ai.references import Reference


def near(position: float) -> float:
    """How far apart two values of the same peak can be: strain, temperature, calibration, laser."""
    return max(6.0, 0.006 * position)


# ---------------------------------------------------------------------------
# Reading an article
# ---------------------------------------------------------------------------

class Claim(NamedTuple):
    """A number of an article that can be a peak of the material."""
    place: float                            # cm-1
    name: str                               # what the sentence calls it; "" when it does not
    sure: float                             # how surely that name belongs to it, 0 to 1
    about: float                            # how surely it is a peak of the material, 0 to 1
    others: Tuple[Tuple[str, str], ...]     # the other materials of the sentence, (written, shown)
    closer: Tuple[str, ...]                 # those (shown) that stand closer to the number than the material: it can be their peak
    kind: str                               # of the passage: "abstract" | "text" | "caption" | "row"
    text: str                               # the sentence, at most 300 characters around the number and its name


class Reading(NamedTuple):
    """What an article says about the peaks of a material. Lists and texts only: it is saved with the analysis."""
    reference: Reference
    full: bool
    weight: float                           # 0.85 to 1: how often it is cited
    claims: List[Claim]
    beside: Tuple[str, ...]                 # what it writes next to the name of the material: "calcite (CaCO3)"

    @classmethod
    def from_json(cls, saved: Sequence) -> "Reading":
        reference, full, weight, claims, next_to = saved
        return cls(Reference(*reference), full, weight, [
            Claim(place, name, sure, about, tuple(map(tuple, others_)), tuple(closer), kind, text)
            for place, name, sure, about, others_, closer, kind, text in claims], tuple(next_to))


def read(article: Article, material: Asked, citations: int = 0) -> Reading:
    mine, short = also_called(article.passages, material.pattern), short_names(article.passages, material.pattern)
    naming = _Naming(article, material, mine, short)
    claims: List[Claim] = []
    next_to: Set[str] = set()
    for passage in article.passages:
        text = plain(passage.text)
        if passage.kind != "row":
            next_to |= beside(text, material.pattern)
        found, called = _of_a_row(passage) if passage.kind == "row" else _of_a_sentence(passage, mine)
        if not found:
            continue
        sentence = naming.of(passage, text)
        for i, number in enumerate(found):
            if number.kind != "measured":
                continue
            name, sure = called.get(i, (None, 0.0))
            if name and (name.kind in ("drawn", "denied")                   # a picture: there is a name, but not to be read
                         or name.kind == "group" and mine.search(name.text)):            # "the tryptophan band": it was asked for
                name, sure = None, 0.0
            about, there, closer = sentence.about(len(plain(passage.text[:number.start])), _of_something_else(name, material) if name else "")
            start, end = (min(number.start, name.start), max(number.end, name.end)) if name and passage.kind != "row" else number[1:3]
            start, end = (start, end) if end - start <= 240 else number[1:3]
            claims.append(Claim(
                number.value, name.text if name else "", round(sure * WORTH.get(name.kind, 1.0), 2) if name else 0.0,
                about, there, closer, passage.kind, _quoted(passage, start, end)))
    return Reading(article.reference, article.full, 0.85 + 0.15 * min(1.0, math.log10(1 + citations) / 2), claims, tuple(sorted(next_to)))


def _quoted(passage: Passage, start: int, end: int) -> str:
    """The sentence of a peak; of a table the row, with the caption."""
    text, (start, end) = show(passage.text), (len(show(passage.text[:place])) for place in (start, end))
    if passage.kind != "row":
        return _shorten(text, start, end, 300)
    caption = show(passage.around)
    caption = caption if len(caption) <= 100 else caption[:100].rsplit(" ", 1)[0] + " …"
    return f"Table: {caption + ' | ' if caption else ''}{_shorten(text, start, end, 290 - len(caption))}"


def _of_something_else(name: Name, material: Asked) -> str:
    """"The phenylalanine band" is none of a mineral, "Ni–O" none of Cr2O3 and "phosphate" none of collagen. "Mo–O" can be one of MoS2: it is oxidised."""
    if acid := amino_acid(name.text):
        return "" if acid in material.kin else acid
    what, atoms = what_vibrates(name.text)
    return what if atoms and material.atoms and not atoms & material.atoms else ""


Called = Dict[int, Tuple[Name, float]]


def _of_a_sentence(passage: Passage, mine: Pattern[str]) -> Tuple[List[Number], Called]:
    text = passage.text
    found = numbers(text)
    if not found:
        return [], {}
    peak = re.compile(r"\s+(?:sp3\s+|Raman\s+|characteristic\s+)?(?:peak|band|line|signal)s?\b")
    own = [(m.start(), its_peak.end()) for m in mine.finditer(text) if (its_peak := peak.match(text, m.end()))]
    rows = collections.Counter(number.group for number in found)
    return found, pair(text, found, names(text, 2 in rows.values()), own)


def _of_a_row(passage: Passage) -> Tuple[List[Number], Called]:
    """The name is in the same cell, in the header of the column, or in another cell of the row."""
    text, (start, end) = passage.text, passage.number
    found = [number._replace(start=start + number.start, end=start + number.end)
             for number in places(text[start:end]) if not re.match(r"\s*nm\b", text[start + number.end:end])][:12]
    called = names(text) if found else []
    if here := [name for name in called if start <= name.start < end]:
        return found, pair(text, found, here)
    if header := names(passage.column + ("" if re.search("mode|band|peak", passage.column) else " mode")):
        return found, {i: (header[0], 0.95) for i in range(len(found))}
    rest = [name for name in called if any(first <= name.start < last for first, last in passage.cells)]
    if len(found) == 1 and sorted(name.kind for name in rest if name.kind in ("bond", "motion")) == ["bond", "motion"]:
        bond, motion = sorted((name for name in rest if name.kind in ("bond", "motion")), key=lambda name: name.kind)
        if not _WHAT_MOVES.search(motion.text):                                 # "Bond: Si–O; Mode: symmetric stretching"
            rest = [motion._replace(text=f"{bond.text} {motion.text[0].lower()}{motion.text[1:]}"), *(name for name in rest if name not in (bond, motion))]
    if len(rest) == len(found) > 1:
        return found, {i: (name, 0.9) for i, name in enumerate(rest)}
    if rest:
        closest = min(rest, key=lambda name: abs(name.start - start))
        return found, {i: (closest, 0.9 if len(found) < 3 else 0.5) for i in range(len(found))}
    return found, {}


# ---------------------------------------------------------------------------
# Of which material a number is
# ---------------------------------------------------------------------------

_HOW = re.compile(r"(?P<infrared>\b(?:FT-?IR|IR|ATR|[Ii]nfrared|DRIFTS?|[Tt]ransmittance|[Aa]bsorption (?:band|peak|line)s?)\b)|(?P<raman>[Rr]aman|SERS|[Pp]honon)")


# "Calcite has bands at 284 and 1086 cm-1, whereas dolomite shows 299 and 1097 cm-1": what is said of one is not said of the other.
_NEXT_CLAUSE = re.compile(r";|,?\s(?:whereas|while|whilst|but|however|although|though|(?:in|by) contrast|compared (?:to|with)|unlike)\b", re.I)
_TWO_CLAUSES = re.compile(r"(?:Whereas|While|Whilst|Although|Though|Unlike|In contrast to|Compared (?:to|with))\b[^,]*?\d[^,]*?cm-1(?:\s?\([^)]*\))?,")
_OF_IT = re.compile(r"\b(?:of|for|in|from|due to|to|by)\s+(?:the\s+|an?\s+)?(?:[\w-]+\s+){0,2}$")


class _Sentence(NamedTuple):
    """Where a sentence names materials, and how sure it is that it speaks of the one that was asked for."""
    text: str
    kind: str
    mine: List[int]
    others: List[Other]
    sure: float
    infrared: float                         # what a number counts when no word before or after it says how it was measured

    def about(self, place: int, of_what: str) -> Tuple[float, Tuple[Tuple[str, str], ...], Tuple[str, ...]]:
        """For the number at ``place``: how surely it is a peak of the material, the other materials, and those that are closer to it."""
        there = self.others + ([Other(place, of_what, of_what)] if of_what else [])
        start, end = self._clause(place)
        mine = [at for at in self.mine if start <= at < end]
        same_clause = [other for other in there if start <= other.at < end]
        if not mine and not same_clause:
            mine, same_clause = self.mine, there
        elif not mine or not same_clause:
            there = same_clause
        nearest = min((self._away(at, place) for at in mine), default=math.inf)
        closer = tuple(dict.fromkeys(other.shown for other in same_clause if self._away(other.at, place) < nearest))
        words = [(m.start(), bool(m["infrared"])) for m in _HOW.finditer(self.text)] if self.kind != "row" else []
        before, after = [word for word in words if word[0] < place], [word for word in words if word[0] > place]
        measured = (0.15 if (before[-1] if before else after[0])[1] else 1.0) if words else self.infrared
        return self.sure * measured * (0.6 if self.mine and closer else 1.0), tuple(dict.fromkeys((other.written, other.shown) for other in there)), closer

    def _clause(self, place: int) -> Tuple[int, int]:
        """The part of the sentence that a number stands in."""
        if self.kind == "row":
            return 0, len(self.text) + 1
        ends = [m.start() for m in _NEXT_CLAUSE.finditer(self.text)] + ([m.end()] if (m := _TWO_CLAUSES.match(self.text)) else [])
        return max((end for end in ends if end <= place), default=0), min((end for end in ends if end > place), default=len(self.text) + 1)

    def _away(self, at: int, place: int) -> int:
        """How far a name is from a number. One that comes later belongs to it only as "of dolomite"."""
        if at <= place or self.kind == "row":
            return abs(at - place)
        start = max((m.start() for m in re.finditer(r"(?<!\S)\S", self.text[:at])), default=0)
        return at - place + (0 if _OF_IT.search(self.text[max(0, start - 60):start]) else 40)


class _Naming:
    """Which materials the paragraphs of an article name."""

    def __init__(self, article: Article, material: Asked, mine: Pattern[str], short: Dict[str, str]) -> None:
        self.mine, self.kin, self.short = mine, material.kin, short
        self.in_title = bool(mine.search(plain(article.reference.title)))
        self.in_abstract = bool(mine.search(plain(article.abstract)))
        self._paragraphs: Dict[str, Tuple[str, List[int], List[Other], float]] = {}

    def _named(self, text: str) -> Tuple[List[int], List[Other]]:
        return [sum(m.span()) // 2 for m in self.mine.finditer(text)], others(text, self.mine, self.kin, self.short)

    def of(self, passage: Passage, text: str) -> _Sentence:
        here, there = self._named(text)
        if passage.around not in self._paragraphs:
            whole = plain(passage.around)
            how = {m.lastgroup for m in _HOW.finditer(whole)} or {m.lastgroup for m in _HOW.finditer(passage.heading)}
            self._paragraphs[passage.around] = whole, *self._named(whole), 0.1 if how == {"infrared"} else 1.0
        around, mine, foreign, infrared = self._paragraphs[passage.around]
        if passage.kind == "row":
            how = {m.lastgroup for m in _HOW.finditer(passage.column)} or {m.lastgroup for m in _HOW.finditer(text)}
            infrared = 0.15 if how == {"infrared"} or "INS" in passage.column else 1.0
        sure = 1.0
        if not here:
            sure = (0.85 if mine and not foreign else 0.8 if self.in_title else 0.6 if mine else 0.35 if self.in_abstract else 0.1) * (0.4 if there else 1.0)
            if not there and foreign:
                # The sentence names no material: it speaks of the one that was named last.
                start = around.find(text) if passage.kind != "row" else len(around)
                last = max((at for at in (*mine, *(other.at for other in foreign)) if at < start), default=None)
                if last is not None:
                    first = max(around.rfind(". ", 0, last), 0)
                    if any(at >= first for at in mine if at < start):
                        sure = max(sure, 0.85)
                    else:
                        there = [Other(-10_000, *other[1:]) for other in foreign if first <= other.at < start]
        return _Sentence(text, passage.kind, here, there, sure, infrared)


# ---------------------------------------------------------------------------
# The vote
# ---------------------------------------------------------------------------

LEAST = 0.12                                # below this a sentence is not worth showing
_CARBON = "graphitic carbon"


class Quote(NamedTuple):
    text: str
    name: str
    reference: Reference
    full: bool                              # from the full text, not from the abstract


class Told(NamedTuple):
    """What the papers say about one place."""
    standing: str                           # "agreed" | "disagree" | "other material" | "one paper" | "mentioned" | "nothing"
    names: Dict[str, str]                   # the names that count, by kind: {"symmetry": "E2g", "motion": "stretching"}
    votes: Dict[str, Dict[str, int]]        # all the names, with the number of papers
    other: str                              # the material that sentences about this place name besides the one asked for
    others: int                             # in how many papers
    quotes: List[Quote]


class _Said(NamedTuple):
    value: float
    claim: Claim
    reading: Reading
    name: str


def judge(readings: Sequence[Reading], material: Asked, position: float) -> Told:
    times = collections.Counter(word for reading in readings for word in reading.beside)
    same = {word for word, count in times.items() if count >= max(2, 0.34 * max(times.values()))}
    foreign = lambda said: {shown for written, shown in said.claim.others if written not in same}
    closer = lambda said: foreign(said) & set(said.claim.closer)

    told = [[_Said(value, claim, reading, claim.name) for claim in reading.claims if (value := _value(claim, reading, position)) >= LEAST]
            for reading in readings]
    clean = _one_of_each([[said for said in there if not foreign(said) and not _is_of_carbon(said, material)] for there in told])     # without another material
    every = _one_of_each(told)
    clean = [said._replace(name="") if _is_a_test(said) else said for said in clean]
    # What burns leaves carbon: its G band is no reason to doubt the C=C of the plastic itself.
    itself = "C" in material.atoms and any(said.name for said in clean)
    besides = {id(said): (set() if itself else {_CARBON}) if _is_of_carbon(said, material) else closer(said) for said in every}
    if not clean:                           # "WO3 and MoO3 have a band at 820 cm-1": it can be read, but it has no vote
        clean = [said._replace(name="") for said in every if not besides[id(said)]]
    times = collections.Counter(name for names_ in besides.values() for name in names_)
    other, others_ = min(times.items(), key=lambda item: (-item[1], item[0]), default=("", 0))

    votes: Dict[str, Dict[str, List[_Said]]] = {}
    for said in clean:
        if said.name:
            kind, name = meaning(said.name)
            votes.setdefault(kind, {}).setdefault(name, []).append(said)
            if kind == "motion" and (bond := _bond(said)):
                votes.setdefault("bond", {}).setdefault(bond, []).append(said)
            if kind == "motion" and (acid := amino_acid(said.name)):
                votes.setdefault("group", {}).setdefault(acid, []).append(said)
    votes = {kind: _with_the_general(by_name, kind) for kind, by_name in votes.items()}
    if "bond" in votes:
        votes["bond"] = _one_way_to_write(votes["bond"])
    bending = votes.get("motion", {}).get("bending", [])
    if 2 * sum("deform" in said.name.lower() for said in bending) > len(bending):           # one vibration: the word that most papers use
        votes["motion"]["deformation"] = votes["motion"].pop("bending")
    for motion, voters in list(votes.get("motion", {}).items()):                             # a C–H bending is of the C–H, also in a ring
        if 2 * sum(bool(re.search(r"\bring\b", said.name, re.I)) and "H" not in _atoms(_bond(said)).split() for said in voters) > len(voters):
            votes["motion"][f"ring {motion}"] = votes["motion"].pop(motion)
    count: Dict[str, str] = {}
    agree = True
    for kind, by_name in votes.items():
        first, *rest = sorted(by_name, key=lambda name: (-len(by_name[name]), -sum(said.value for said in by_name[name])))
        most = len(by_name[first])
        moving = collections.Counter(_atoms(bond) for bond in map(_bond, by_name[first]) if bond) if kind == "motion" else {}
        if most < 2 or most < others_ or len(moving) > 1 and max(moving.values()) < 2:
            continue                        # "C–N stretching" and "C–H stretching" are not the same vibration
        if not any(said.claim.about >= 0.8 for said in by_name[first]):
            continue                        # none of them names the material itself
        if kind == "bond" and (motion := _what_more_say(first, by_name[first], votes.get("motion", {}))):
            count["motion"], agree = motion, False
            continue
        same = (lambda name: _atoms(name) == _atoms(first)) if kind == "bond" else (
            lambda name: _says_less(name, first, kind) or _says_less(first, name, kind) or any("skeletal" in one for one in (name, first)))    # a skeleton stretches, bends, breathes
        if kind == "bond" and any(len(by_name[name]) == most and same(name) for name in rest):
            continue                        # as many papers write C–C as C=C
        count[kind] = first
        # "The A1(TO) and E(TO) modes at 516 cm-1" are two names for one peak: who writes the second writes the first too, or the other way round.
        with_ = lambda name, voters: 2 * sum(name in _NUMBERED.sub("", said.claim.text) for said in voters) > len(voters)
        both = lambda name: with_(name, by_name[first]) or with_(first, by_name[name])
        agree &= not any(len(by_name[name]) >= max(2, most / 2) and not same(name) and not both(name) for name in rest)

    standing = ("agreed" if count and agree else "disagree" if count else "other material" if others_ > 1 or other == _CARBON and not any(said.name for said in clean)
                else "one paper" if any(said.name and said.value >= 0.3 for said in clean) else "mentioned" if clean else "nothing")
    if standing == "other material":
        shown = sorted((said for said in every if other in besides[id(said)]), key=lambda said: -said.value)
    else:
        counted = {id(said) for kind, name in count.items() for said in votes[kind][name]}
        shown = sorted(clean, key=lambda said: (standing == "one paper" and not said.name,          # the sentence with the name is shown
                                                -said.value * (1.0 if id(said) in counted or not count else 0.55)))
    return Told(standing, count, {kind: {name: len(papers) for name, papers in by_name.items()} for kind, by_name in votes.items()}, other, others_,
                [Quote(said.claim.text, said.name, said.reading.reference, said.reading.full) for said in shown[:3]])


def _value(claim: Claim, reading: Reading, position: float) -> float:
    away = abs(claim.place - position) / near(position)
    return 0.0 if away > 1 else ((1 - 0.5 * away) * (0.3 + 0.7 * claim.sure) * claim.about * reading.weight
                                 * (0.95 if claim.kind == "caption" else 1.0))


def _shorten(text: str, start: int, end: int, longest: int) -> str:
    """At most ``longest`` characters around the ones from ``start`` to ``end``, in whole words."""
    if len(text) <= longest:
        return text
    room = longest - 4 - (end - start)
    if room < 0:
        end, room = start + longest - 4, 0
    first = max(0, start - room // 2)
    last = min(len(text), first + (end - start) + room)
    first = max(0, last - (end - start) - room)
    if first and 0 <= text.find(" ", first) < start:
        first = text.find(" ", first) + 1
    if last < len(text) and text.rfind(" ", end, last) > 0:
        last = text.rfind(" ", end, last)
    return ("… " if first else "") + text[first:last].strip() + (" …" if last < len(text) else "")


def _one_of_each(told: Sequence[List[_Said]]) -> List[_Said]:
    """The best sentence of each paper. Two versions of one text, and two papers of one group, are one."""
    best = sorted((max(there, key=lambda said: said.value) for there in told if there), key=lambda said: -said.value)
    chosen: List[_Said] = []
    for said in best:
        if not any(_alike(said.claim.text, one.claim.text) or _one_group(said.reading.reference, one.reading.reference) for one in chosen):
            chosen.append(said)
    return chosen


def _alike(one: str, other: str) -> bool:
    """The same sentence in two papers, or in an abstract and its article."""
    a, b = set(re.findall(r"\w+", one.lower())), set(re.findall(r"\w+", other.lower()))
    shorter, longer = sorted((a, b), key=len)
    return len(a & b) > 0.8 * len(shorter) and all(word in longer for word in shorter if len(word) > 1 and word.isdigit())


def _one_group(one: Reference, other: Reference) -> bool:
    """Half of the authors are the same."""
    a, b = ({(family.strip().lower(), given.strip()[:1].lower()) for family, _, given in (author.partition(",") for author in reference.authors.split(";"))
             if family.strip()} for reference in (one, other))
    return len(a & b) >= 0.5 * min(len(a), len(b)) > 0


def _is_a_test(said: _Said) -> bool:
    """"The films were subjected to stretching": not a vibration."""
    name = re.escape(said.name)
    return said.name.lower() in ("stretching", "stretch", "bending", "twisting", "shear", "shearing", "deformation") and bool(
        re.search(rf"(?:subjected to|under|during|upon|after|before|uniaxial(?:ly)?|biaxial(?:ly)?|mechanical(?:ly)?|tensile|cold)\s+(?:the\s+)?{name}\b"
                  rf"|{name}\s+(?:ratio|rate|force|direction|speed|test|temperature)s?\b", said.claim.text, re.I))


# "1592 cm-1, the E2g mode of the graphitic (G) band"
_SAYS_CARBON = re.compile(r"\b[Gg]raphit|\([DG]\)|\b[DG][- ]?(?:and [DG][- ]?)?(?:band|peak)s?\b")


def _is_of_carbon(said: _Said, material: Asked) -> bool:
    """A D or G band in a paper about something else."""
    if not said.name or material.is_carbon:
        return False
    name = meaning(said.name)[1]
    return is_carbon(name) or name in ("A1g", "E2g") and 1250 < said.claim.place < 1650 and bool(_SAYS_CARBON.search(said.claim.text))


# "C–OH", "CN", "δ(CNC)", "CH3", "carbonyl"
_WHAT_MOVES = re.compile(rf"(?<![\w-])(?P<bond>{BOND})(?![a-z])|\b(?P<letters>[CNOSP][CHNOS][CHNOS]?)\b|\b(?P<hydrogens>[CN])H[23]\b|\b(?P<group>(?i:carbonyl|hydroxyl|nitrile|methyl(?:ene)?))\b")
_BOND_OF = {"carbonyl": "C=O", "hydroxyl": "O-H", "nitrile": "C≡N", "methyl": "C-H", "methylene": "C-H"}


def _bond(said: _Said) -> str:
    """What moves, when the paper writes it: "O–W–O bending", "stretching of the CH3 groups"."""
    name, text = re.escape(said.name), said.claim.text
    before = re.search(rf"(\S+(?:\s+bonds?)?)\s+{name}", text)
    after = re.search(rf"{name}\s+(?:(?:modes?|vibrations?|motions?)\s+)?(?:(?:of|in|from)\s+(?:the\s+|an?\s+)?|\()(\S+)", text)
    if not (found := _WHAT_MOVES.search(" | ".join([said.name, *(word[1] for word in (before, after) if word)]))):
        return ""
    if found["bond"]:
        bond = re.sub(r"[-\u2010-\u2015\u2212\u2500]", "-", re.sub(r"\(=?([ONS])\)|[\s()]", r"\1", found["bond"]))
        return re.sub(r"(?<=C)(?:H[23]|OO)|(?<=[ON])H2?(?=-|$)", "", bond) if len(re.findall("[A-Z]", bond)) > 2 else bond
    if letters := found["letters"]:                     # "CN" is C–N or C≡N, a hydrogen has only one bond
        return f"{letters[0]}-H" if letters[1:] == "H" else letters
    return f"{found['hydrogens']}-H" if found["hydrogens"] else _BOND_OF[found["group"].lower()]


def _one_way_to_write(bonds: Dict[str, List[_Said]]) -> Dict[str, List[_Said]]:
    """"O–W–O", "W–O–W" and "O–W" in three papers: all three speak of W–O. When most papers write it in one way, that way stays.
    Who writes "CN" speaks for the C≡N of the others."""
    out, by_atoms = dict(bonds), {}
    for letters in [bond for bond in bonds if bond.isalpha()]:
        signed = sorted((bond for bond in out if bond != letters and re.sub(r"\W", "", bond) in (letters, letters[::-1])), key=lambda bond: -len(out[bond]))
        if len(signed) == 1 or signed and len(out[signed[0]]) > len(out[signed[1]]):
            out[signed[0]] = out[signed[0]] + out.pop(letters)
    bonds = dict(out)
    for bond in bonds:
        by_atoms.setdefault(_atoms(bond), []).append(bond)
    for atoms, ways in by_atoms.items():
        papers = sorted((len(bonds[way]) for way in ways), reverse=True)
        if len(ways) > 1 and of_a_metal(atoms) and papers[0] == papers[1]:
            shortest = min(ways, key=lambda way: (len(way), way))
            pair = re.match(r"[A-Z][a-z]?\W[A-Z][a-z]?", re.sub(r"[^A-Za-z=≡-]", "", shortest))
            out[pair[0] if pair else shortest] = [said for way in ways for said in out.pop(way)]
    return out


def _atoms(bond: str) -> str:
    return " ".join(sorted(set(re.findall(r"[A-Z][a-z]?", bond))))


_NUMBERED = re.compile(r"(?<=\()\d(?=[TL]O)|(?<=[TL]O)\d(?=\))|\s")               # "A1(3TO)", "A1 (TO3)"
_A_BENDING = ("scissoring", "rocking", "wagging", "twisting")


def _what_more_say(bond: str, voters: List[_Said], motions: Dict[str, List[_Said]]) -> str:
    """Two papers say that the C–H bends, four that something stretches: C–O, C–C, the ring. Then it is no peak of the C–H."""
    motion = max(motions, key=lambda name: len(motions[name]), default="")
    those = motions.get(motion, [])
    others = {_atoms(other) for other in map(_bond, those) if other} - {_atoms(bond)}
    return motion if others and len(those) > len(voters) and not {id(said) for said in voters} & {id(said) for said in those} else ""


def _says_less(one: str, other: str, kind: str) -> bool:
    """One paper writes Bg, the other B1g; one "bending", the other "scissoring". But A1g and A2g are two."""
    if kind == "motion":
        one, other = one.removeprefix("ring "), other.removeprefix("ring ")
        return one in ("bending", "deformation") and other in _A_BENDING
    a, b = (re.fullmatch(r"([ABEF])([1-3]?)([gu]?)(['″]?[12]?)(\(.*\))?", name) for name in (one, other))
    return bool(a and b and one != other and a[1] == b[1] and all(x == y or not x for x, y in zip(a.groups()[1:], b.groups()[1:])))


def _with_the_general(votes: Dict[str, List[_Said]], kind: str) -> Dict[str, List[_Said]]:
    """A paper that writes "Bg" also speaks for the B1g of another one. The name that more of them write stays."""
    out = dict(votes)
    for name in sorted(votes, key=len):
        if name in out and (more := [other for other in out if _says_less(name, other, kind)]):
            exact = max(more, key=lambda other: (len(out[other]), other))
            both = out[name] + out[exact]
            stays = exact if len(out[exact]) >= max(2, len(out[name])) else name
            del out[name], out[exact]
            out[stays] = both
    return out
