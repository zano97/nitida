"""
What a question is about: which peaks, which quantity, which material, what to search papers for.

The model only chooses the function. These rules read the rest, in English, Italian, German,
French and Spanish: the names and the positions of the peaks are known, so nothing is guessed.
"""

from __future__ import annotations

import difflib
import re
import unicodedata
from typing import Any, Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple

from ai import bands


class About(NamedTuple):
    peaks: Tuple[int, ...] = ()         # in the order of the question: "D/G" is D first
    place: Optional[float] = None       # cm-1 where the question sees a peak and none was fitted
    quantity: str = ""                  # "pos" | "fwhm" | "amp" | "area" | "distance" | "ratio"
    parameter: str = ""                 # a map, by the name it has on the server
    materials: Tuple[str, ...] = ()     # those the question names: "WS2"
    words: str = ""                     # in English, to search papers

    def to_json(self) -> Dict[str, Any]:
        return {key: list(value) if isinstance(value, tuple) else value
                for key, value in self._asdict().items() if value not in ((), None, "")}

    @classmethod
    def from_json(cls, given: Dict[str, Any]) -> "About":
        known = {key: value for key, value in given.items() if key in cls._fields and value is not None}
        return cls(**{**known, "peaks": tuple(known.get("peaks") or ()), "materials": tuple(known.get("materials") or ())})


class Mention(NamedTuple):
    """Where a question speaks of a peak: which one, or the place in cm-1 where none was fitted."""
    start: int
    end: int
    peak: Optional[int]
    place: Optional[float] = None


def plain(text: str) -> str:
    """Without accents, subscripts and typographic signs: "E₂g à 383 cm⁻¹" -> "E2g a 383 cm-1"."""
    letters = unicodedata.normalize("NFD", unicodedata.normalize("NFKC", text))
    text = "".join(letter for letter in letters if not unicodedata.combining(letter))
    return re.sub("[\u2010-\u2015\u2212\u207b]", "-", text).replace("\u2019", "'")


def read(question: str, names: Sequence[str] = (), positions: Sequence[float] = (),
         previous: Optional[About] = None, material: str = "") -> About:
    """``material``: what the page says the sample is. A band of it that no peak is named after is found by its place, as "the
    peak at 2700" is: "2D/G" is no question about the only two peaks of a fit without 2D."""
    text = plain(question)
    places, materials = _bands(question, material, names), _materials(question, names)
    sample = _without_support(text, [*names, *places])
    if not _materials(sample, names):                       # "the strain of my flakes on silicon"
        materials = ()
    named = [Mention(start, end, i) if i < len(names) else _at(start, end, list(places.values())[i - len(names)], positions)
             for start, end, i in _peaks(sample, names, list(places))]
    missing = [one for one in named if one.peak is None][:1]
    said = missing or named or [_at(*one, positions) for one in _places(text, positions)]
    line = _line_of_a_material(_off_the_wafer(sample), positions)
    quantity = _quantity(text, named, any(one.peak is not None for one in said or line))
    if not missing and len({one[2:] for one in said}) < 2:
        both = _two_mentions(text, named, line, positions, quantity in ("distance", "ratio"))
        if len(both) > 1 and (of_both := _quantity(text, both, True)) in ("distance", "ratio"):                    # "A1g and the peak at 520"
            quantity, said = of_both, [one for one in both if one.peak is None][:1] or both
    said = said or line
    peaks = tuple(dict.fromkeys(one.peak for one in said if one.peak is not None))
    place = next((one.place for one in said if one.peak is None), None) if len(peaks) < 2 else None
    limits = [bool(_LIMIT.search(text[:n.start()])) for n in re.finditer(r"(?<![\w.])\d{2,4}(?:\.\d+)?(?![\w.])", text)
              if any(abs(float(n[0]) - positions[i]) < 0.05 * positions[i] for i in peaks if i < len(positions))]
    height, high = (re.search(dict(words)["amp"], text, re.I) for words in (_NOUNS, _ADJECTIVES))
    if quantity in ("", "amp") and not height and (limits and named and not high or any(limits)):
        quantity = "pos"                                    # "E2g sits at 383", "where is A1g higher than 404?"; not "how high is A1g at 403?"
    if previous and not peaks and place is None and _FOLLOWS.search(text):
        peaks, quantity = previous.peaks, quantity or previous.quantity
    return About(peaks, place, quantity, materials=materials, words=_words(sample, [*names, *places], materials))


# ---------------------------------------------------------------------------
# Peaks
# ---------------------------------------------------------------------------

_PEAK = r"(?:peaks?|picc[oh]i?|pics?|picos?|bands?|band[ae]|banden|bandas|modes?|mod[oi])"
_AND = r"\s*(?:,|and|or|e|o|und|oder|et|ou|y|&|/|-)\s*"
_NUMBERED = re.compile(rf"\b(?:{_PEAK}\s*(?:n[.°o]*|no\.|number|numero|nummer|#)?\s*|[pP]|#)(\d{{1,2}}(?:{_AND}(?:{_PEAK}\s*)?[pP#]?\d{{1,2}})*)(?![\d.,]*\d|[^\W\d_])", re.I)
_ORDINALS = (
    r"first|prim[oa]|erste[rns]?|premi[a-z]+|primer[oa]?", r"second[oa]?|zweite[rns]?|deuxieme|segund[oa]",
    r"third|terz[oa]|dritte[rns]?|troisieme|tercer[oa]?", r"fourth|quart[oa]|vierte[rns]?|quatrieme|cuart[oa]",
    r"fifth|quint[oa]|funfte[rns]?|cinquieme", r"sixth|sest[oa]|sechste[rns]?|sixieme|sext[oa]",
    r"seventh|settim[oa]|siebte[rns]?|septieme|septim[oa]", r"eighth|ottav[oa]|achte[rns]?|huitieme|octav[oa]",
    r"ninth|non[oa]|neunte[rns]?|neuvieme|noven[oa]", r"tenth|decim[oa]|zehnte[rns]?|dixieme",
)
_LAST = r"last|ultim[oa]|letzte[rns]?|derni[a-z]+"
_THE = r"(?:the|il|lo|la|le|el|der|die|das|den|dem|des|du|del|della|dello|al|alla)"
_ORDER = rf"(?:(\d{{1,2}})\s?(?:st|nd|rd|th|°|º|ª|\.|e|er|eme|o|a)|({'|'.join(f'(?:{o})' for o in _ORDINALS)})|({_LAST}))"
# "the third peak", "the third one", "il terzo?"; not "show me the map first".
_ORDINAL = re.compile(rf"\b{_ORDER}\s+(?:{_PEAK}|one)\b", re.I)
_ORDINAL_ALONE = re.compile(rf"\b(?:{_THE}\s+|l'\s?){_ORDER}(?=\s*(?:[?.,;!)]|$))", re.I)


def _peaks(text: str, names: Sequence[str], known: Sequence[str] = ()) -> List[Tuple[int, int, int]]:
    """The peaks a question names, by name or by number, in its order: ``(start, end, peak)``. The ``known`` bands that no peak
    is named after are counted on after the peaks."""
    found: List[Tuple[int, int, int]] = []
    free = lambda start, end: all(end <= a or start >= b for a, b, _ in found)

    def by_name(name: str, i: int) -> None:
        # Two letters in a question that is all in capitals say nothing: "DOVE SI TROVA LA BANDA G?".
        for match in _named(name).finditer(text.lower() if text.isupper() and _is_a_word(name) else text):
            if free(*match.span()):
                found.append((*match.span(), i))

    # "2D" before "D", "A1g (2)" before "A1g".
    every = [*names, *known]
    for i in sorted(range(len(every)), key=lambda i: -len(every[i])):
        if every[i] != f"Peak {i + 1}":
            by_name(every[i], i)
    # "TO" is "TO (3C)" where no other peak is a TO.
    short = [name.partition("(")[0].strip() for name in every]
    for i, name in enumerate(short):
        if name and name != every[i].strip() and short.count(name) == 1:
            by_name(name, i)
    number_ = lambda i: [i] if 0 <= i < len(names) else []
    for match in _NUMBERED.finditer(text):
        if free(*match.span(1)):
            found += [(match.start(1) + n.start(), match.start(1) + n.end(), i)
                      for n in re.finditer(r"\d+", match.group(1)) for i in number_(int(n.group()) - 1)]
    for match in (*_ORDINAL.finditer(text), *_ORDINAL_ALONE.finditer(text)):
        number, word, last = match.groups()
        if free(*match.span()):
            found += [(*match.span(), i) for i in number_(len(names) - 1 if last else int(number) - 1 if number else next(
                i for i, forms in enumerate(_ORDINALS) if re.fullmatch(forms, word, re.I)))]
    return sorted(found)


# After a name: "E2g's width" is the one of E2g, "D' width" not the one of D.
_ENDS = r"(?!\w|'(?!s\b))"
_STRENGTH = r"(?:I[\s_]*\(?\s*)?"


def _named(name: str) -> "re.Pattern[str]":
    """"E2g" as people type it: "e 2g", "E_2g", "I(E2g)", "l'E2g". One letter alone has to be a capital
    one, or to stand next to a word that says what it is: "g band", "d/g"."""
    # "E2(high)" is also "E2 high", but "A1g (2)" not "A1g 2".
    letters = [re.escape(letter) for letter in re.sub(r"\((?=[^\W\d])([^()]*)\)", "\ue000\\1\ue001", plain(name)) if not letter.isspace()]
    core = "[ _]?".join(letters).replace("\ue000", r"\(?").replace("\ue001", r"\)?")
    if len(letters) == 1:
        pattern = (rf"(?<!\w){_STRENGTH}{core}{_ENDS}|(?<=')(?:{core})(?=')|(?i:(?<!\w){core}(?=[ -]{_PEAK}\b)"
                   rf"|\b{_PEAK}\s+{core}{_ENDS}|(?<!\w){_STRENGTH}{core}\)?(?=\s*/\s*i?\(?\w)|(?<=/)\s?{_STRENGTH}{core}{_ENDS})")
        return re.compile(pattern)
    if _is_a_word(name):
        return _named_like_a_word(name, core)
    pattern = rf"(?<!\w){_STRENGTH}{core}{_ENDS}|(?<=')(?:{core})(?=')"
    if name == "2D":                                        # "2D map", "mappa 2D dell'altezza", "map of G in 2D"; but "mappa 2D/G"
        pattern = rf"(?!{_FLAT})(?:{pattern})(?!\s*-?\s*(?:maps?|mapp|material|crystal|crist|kristall|karte|plot|view|vista|heat|image|immagin|bild))"
    return re.compile(pattern, re.I)


_FLAT = (r"(?:(?<=\bin )|(?<=\ben )" + "".join(rf"|(?<=\b{word} )" for word in (
             "mappa", "mapa", "carte", "karte", "vista", "vue", "ansicht", "grafico", "immagine", "image", "bild", "heatmap", "plot"))
         + r")2 ?D(?=\s*(?:$|[?.!,;:]|(?:d[eiu]|del|della|dello|dell|dei|des|der|von|of|for|per|fur|con|with)\b))")
_MEASURED = rf"(?:{_PEAK}|lines?|linien?|raies?|phonons?|maps?|width|height|position|intensity|area|fwhm|ratio|distance|shift|signal)"
# "The SI" is the supporting information of an article.
_ITS_ARTICLE = r"(?:(?:the|my|our)\s+(?-i:(?!SI\b))|(?:il|del|dal|al|sul|nel|el|le|du|au|dem|des|vom|beim|(?:mein|unser)(?:em|es)?)\s+)"


def _is_a_word(name: str) -> bool:
    """Whether the name of a peak is a small word too: Si, Se and Al, LO and TO, LA and TA."""
    word = plain(name).replace(" ", "").lower()
    return len(word) > 1 and (word in _SMALL_WORDS or word in ("ta", "te"))


def _named_like_a_word(name: str, core: str) -> "re.Pattern[str]":
    """"Quanto si distanziano...", "lo spettro", "la banda G", "close to peak 2": such a name counts written as it is, but "Si"
    not where a sentence begins; in small letters, where it cannot be the word: "si peak", "the lo", "to/lo", "I(Si)"."""
    first, rest = core[0].upper(), core[1:].lower()
    written = (rf"(?:(?<=[\w,;:]\s)|(?<=[/(\"'-]))I?{first}{rest}{_ENDS}|(?<![\w'])I?{first}{rest}(?=\s(?:and|und|&)\s)"
               + (rf"|(?<![\w'])I?{core}{_ENDS}" if name.isupper() else ""))                           # "the SI" of an article is no Si
    sure = [rf"\b{_ITS_ARTICLE}{core}(?![\w'-])", rf"(?<!\w)I\s?[_(]\s?{core}{_ENDS}",
            rf"(?<![\w'/]){core}(?=\s?/\s?(?!no?\b)\w)", rf"(?<=\w/){core}{_ENDS}", rf"(?<=\w / ){core}{_ENDS}", rf"(?<='){core}(?=')"]
    if core.lower() in ("s[ _]?i", "s[ _]?e", "t[ _]?e"):
        sure.append(rf"(?<![\w']){core}(?=[ -]{_MEASURED}\b)")
    if core.lower() in ("l[ _]?o", "t[ _]?o", "l[ _]?a", "t[ _]?a"):                                                   # "lo-to splitting"
        sure += [rf"(?<![\w'-]){core}(?=-(?:[lt][oa])\b)", rf"(?<=\b[lt][oa]-){core}{_ENDS}"]
    return re.compile(f"{written}|(?i:{'|'.join(sure)})")


def mentioned(question: str, names: Iterable[str]) -> str:
    """The longest of these names that a question contains; one of a single letter only as "the map of x"."""
    text = plain(question)
    there = (name for name in sorted(names, key=len, reverse=True)
             if (_named(name) if len(plain(name).replace(" ", "")) > 1 else
                 re.compile(rf"\b(?:paramet\w+|(?:map|mappa|karte|carte|mapa) (?:of|di|del|von|de))\s+{re.escape(plain(name))}(?!\w)", re.I)).search(text))
    return next(there, "")


# "The G band", "D/G", "I(2D)/I(G)": they are bands of carbon in whatever sample. "2D" alone is a flat material or a picture.
_OF_CARBON = re.compile(rf"(?<!\w)(?:(?i:{_PEAK})\s+(?:2?D|G)(?!\w)|(?:2?D|G)[ -](?i:{_PEAK})\b|(?:I[\s_]*\(?)?(?:2?D\)?\s*/\s*(?:I[\s_]*\(?)?G"
                        r"|G\)?\s*/\s*(?:I[\s_]*\(?)?2?D)(?!\w))")


def _bands(question: str, material: str, names: Sequence[str]) -> Dict[str, float]:
    """The bands of the materials of the question and of the page that no peak is named after, and their places. One that is
    called with a plain word is none: "is it diamond?"."""
    text = plain(question)
    there = [*bands.named_in(text, sentence=True), *bands.named_in(material),
             *(bands.named_in("graphene") if _OF_CARBON.search(text) else ())]
    return {band.name: (band.low + band.high) / 2 for one in reversed(there) for band in one.bands
            if band.name not in names and not re.match(r"[a-z]{3}", band.name)}


def _closest(positions: Sequence[float], value: float) -> Optional[int]:
    """The peak that is at this place."""
    closest = min(range(len(positions)), key=lambda i: abs(positions[i] - value), default=None)
    return closest if closest is not None and abs(positions[closest] - value) <= max(10.0, 0.02 * value) else None


def _at(start: int, end: int, value: float, positions: Sequence[float]) -> Mention:
    closest = _closest(positions, value)
    return Mention(start, end, closest, value if closest is None else None)


def _two_mentions(text: str, named: Sequence[Mention], line: Sequence[Mention], positions: Sequence[float], sure: bool) -> List[Mention]:
    """The peaks of a distance or of a ratio, however each of them is said: "from E2g to the silicon line", "A1g and the peak at
    520", "ratio 408/385". In the order of the question, each of them once. ``sure``: it does ask for a distance or a ratio."""
    others = [*named, *line]
    numbers = [_at(*one, positions) for one in _places(text, positions, sure or bool(others), [one.end for one in others])]
    every = sorted([*others, *(one for one in numbers if all(one.end <= other.start or one.start >= other.end for other in others))])
    return list({one[2:]: one for one in reversed(every)}.values())[::-1]


_WAFER = r"(?:wafern?|substrat\w*|sustratos?|oblea)"
_SUPPORT = re.compile(
    r"(?P<sample>\S+)(?P<on>\s*/\s*|\s+(?:on|onto|su|sul|sullo|auf|sur|sobre)\s+(?:(?:the|an?|il|lo|un[ao]?|einem|dem|der|le|la|el)\s+)?)"
    rf"(?P<below>(?:(?:SiO_?2|silica|oxide|ossido)\s*(?:/|on|su)\s*)?(?:{_WAFER}\s+(?:d[ie]|of|en|aus)\s+)?"
    rf"(?:silicon|silicio|silizium|silicium|Si|sapphire|zaffiro|saphir|zafiro|hBN|h-BN|quartz|quarzo|quarz|cuarzo){_WAFER}?\b(?:[ -]{_WAFER}\b)?)", re.I)
_LIES_THERE = re.compile(r"(?:(?:mono|bi|tri)?(?:layer|strat|schicht)|flake|film|sheet|crystal|sample|fiocc|scagli|campion|cristall|flock|probe|couche|echantillon|capa|muestra|deposit|grown|transferred|exfoliated|cresciut|trasferit|esfoliat)", re.I)


def _without_support(text: str, names: Sequence[str]) -> str:
    """"MoS2 on SiO2/Si": the silicon there is what the sample lies on, and not the peak with this name. As long as before."""
    def blank(match: "re.Match[str]") -> str:
        sample = match["sample"].strip("(,;:")
        slash = "/" in match["on"]
        if _peaks(sample, names) or not (_materials(sample, names) or not slash and (
                _LIES_THERE.match(sample) or _materials(text[:match.start()], names))):
            return match.group()                            # "E2g/Si", "rapporto E2g su Si", "papers on silicon"
        wafer = re.search(_WAFER, match["below"], re.I)     # stays: "papers about MoS2 on silicon substrates"
        return match["sample"] + match["on"] + (wafer.group().rjust(wafer.end()) if wafer else "").ljust(len(match["below"]))
    return _SUPPORT.sub(blank, text)


_ITS_LINE = rf"(?:{_PEAK}|lines?|rig(?:a|he)|linien?|raies?|lineas?|signals?|segnal[ei]|signale?)"
_LINE_AFTER = re.compile(rf"[\s-]*(?:{_WAFER}[\s-]+)?(?:raman[\s-]*)?{_ITS_LINE}\b", re.I)
_LINE_BEFORE = re.compile(rf"\b{_ITS_LINE}\s+(?:raman\s+)?(?:(?:of|di|del|dello|de|du|von|vom|des)\s+)(?:(?:the|el|lo|le)\s+)?$", re.I)


def _line_of_a_material(text: str, positions: Sequence[float]) -> List[Mention]:
    """"The silicon line", of a material that has only one strong band: its peak. Where no peak is at it, the place where it
    should be, if the question speaks of a line and not only of the material."""
    for (start, end), material in bands.where_named(text, sentence=True):
        strong = [band for band in material.bands if band.always]
        if len(strong) != 1:
            continue
        after, before = _LINE_AFTER.match(text, end), _LINE_BEFORE.search(text[:start])
        start, end = before.start() if before else start, after.end() if after else end
        peak = next((match.peak for match in bands.match([material], positions) if match.band is strong[0]), None)
        if peak is not None:
            return [Mention(start, end, peak)]
        if positions and (after or before):
            return [Mention(start, end, None, (strong[0].low + strong[0].high) / 2)]
    return []


def _off_the_wafer(text: str) -> str:
    """"Which peak is widest on the silicon wafer?", "the peaks on silicon": where they are, and not the line of silicon."""
    def blank(match: "re.Match[str]") -> str:
        lies_there = "/" not in match["on"] and (re.search(_WAFER, match["below"], re.I) or _WHAT_LIES_THERE.search(match["sample"]))
        if not lies_there or _LINE_AFTER.match(text, match.end()):                                                   # "on the silicon peak"
            return match.group()
        return match["sample"] + match["on"] + " " * len(match["below"])
    return _SUPPORT.sub(blank, text)


# Before a number: "below 519", "piu alto di 405", "superieur a 403".
_LIMIT = re.compile(
    r"(?:\b(?:below|under|above|over|beyond|than|sotto|sopra|oltre|unter|unterhalb|uber|oberhalb|als|sous|dessous|dessus|dela|bajo|debajo|encima"
    r"|abaixo|acima)\b|[<>]=?|\b(?:piu|mas|mais|plus|moins|meno|menos|(?:maggior|minor|superior|inferior|mayor|menor|maior|superieur|inferieur)\w*)\s+"
    r"(?:\w+\s+)?(?:d[ie]|que|a)\b)\s*(?:(?:the|i|il|a|de|di|do|von|to)\s+)?$", re.I)
_AT = r"(?:at|a|bei|um|around|about|near|circa|ca|ungefahr|environ|vers|verso|cerca de|intorno a|vicino a)"
_OF = r"(?:al|ai|en|to|of|di|dei|del|de|von)"
# After a number: "annealed at 500 °C", "a 100x objective", "a 1800 l/mm grating", "60 s".
_NO_SHIFT = (r"nm|[uμ]m|mm\b|%|°|k(?:elvin)?\b|c\b(?!-)|celsius|degrees?\b|gradi\b|grad\b|degres?\b|grados\b|x\b|[a-z.]*\s*/\s*mm\b"
             r"|[uμmk]?w\b|[mk]?v\b|[gmk]?pa\b|m?bar\b|torr\b|rpm\b|m?s\b|sec\w*|min(?:ut\w*)?\b|h(?:ours?|rs?)?\b|or[ae]\b|stunden?\b|heures?\b|horas?\b"
             r"|px\b|pixels?|spe[ck]tr|spettr|espectr|punt[io]s?\b|points?\b|punkte|counts?\b|cps\b|cuentas|conteggi|coups")
_PLACE = re.compile(rf"(?:(\b{_AT}|~)\s*|\b(?:{_OF}|{_PEAK})\s*)?(?<![\d.,])(\d{{2,4}}(?:[.,]\d+)?)(?![\d]*[.,]?\d)"
                    rf"\s*(?:(cm\s*\^?-?\s*1?|/cm)|({_NO_SHIFT}))?", re.I)
_A_PEAK_AT = re.compile(rf"\b{_PEAK}\s*(?:(?:{_AT}|{_OF}|~)\s*)?$", re.I)
_LINE = re.compile(r"\s*(?:line|riga|linie|raie|linea)\b", re.I)
_A_PEAK = re.compile(rf"\s*{_PEAK}\b", re.I)
_ALSO = r"\s*(?:,|/|&|\b(?:and|or|ed?|o|und|oder|et|ou|y)\b)\s*"
_AND_THIS_ONE = re.compile(_ALSO, re.I)
_AND_THE_OTHER = re.compile(rf"(?:{_ALSO}|\s*(?:-|\b(?:to|from|al?|dal?|zu|von|vom|bis|au)\b)\s*)(?:(?:the|il|lo|la|le|el|der|die|das|dem|den)\s+)?", re.I)
_CM = r"(?:\s*cm\s*\^?-?\s*1?)?"
_RANGE = re.compile(rf"\b(?:between|tra|fra|zwischen|entre)\s+\d+(?:[.,]\d+)?{_CM}\s+(?:and|e|und|et|y)\s+\d+(?:[.,]\d+)?{_CM}"
                    rf"|\b(?:from|dal?|von|vom|de|du|desde)\s+\d+(?:[.,]\d+)?{_CM}\s+(?:to|al?|bis|au|hasta)\s+\d+(?:[.,]\d+)?{_CM}"
                    rf"|(?<![\w.])\d{{2,4}}(?:[.,]\d+)?{_CM}\s?-\s?\d{{2,4}}(?:[.,]\d+)?{_CM}", re.I)
_LASERS = {442.0, 457.0, 458.0, 473.0, 488.0, 514.0, 514.5, 532.0, 633.0, 638.0, 660.0, 785.0, 830.0, 1064.0}


def _places(text: str, positions: Sequence[float] = (), two: bool = False, after: Sequence[int] = ()) -> List[Tuple[int, int, float]]:
    """The Raman shifts in a question, and from where to where they are said: "the peak at 420", "420 cm-1", "the 520 line", "the
    peaks at 385 and 408"; not "532 nm", "at 532", "papers of 2015", "between 380 and 420 cm-1" or "above 500 cm-1".

    In a question about ``two`` peaks also a bare number: beside the other one, that ends at one of ``after`` ("A1g and 520"), or
    where a peak is ("between 385 and 408")."""
    found: List[Tuple[int, int, float]] = []
    if not two:
        text = _RANGE.sub(lambda match: " " * len(match.group()), text)
    for match in _PLACE.finditer(text):
        value = float(match[2].replace(",", "."))
        before, behind = _A_PEAK_AT.search(text[:match.start(2)]), _A_PEAK.match(text, match.end()) or _LINE.match(text, match.end())
        a_number = not match[4] and value not in _LASERS and not 1900 <= value <= 2100
        ends = [end for end in (*after, *(end for _, end, _ in found[-1:])) if end <= match.start(2)]
        joined = any((_AND_THE_OTHER if two else _AND_THIS_ONE).fullmatch(text[end:match.start(2)]) for end in ends)
        said = (match[3] or not match[4] and (before or behind and (value not in _LASERS or _A_PEAK.match(text, match.end())))
                or a_number and (match.start(2) > match.start() or joined or two and _closest(positions, value) is not None))
        a_limit = _LIMIT.search(text[:match.start()]) and (two or _closest(positions, value) is None)                       # "zones below 383"
        if said and 50.0 <= value <= 5000.0 and not a_limit:
            found.append((before.start() if before else match.start(), (behind or match).end(), value))
    return found


# ---------------------------------------------------------------------------
# Quantities
# ---------------------------------------------------------------------------

_NOUNS = (
    ("ratio", r"\bratios?\b|\brapport[oi]?\b|verhaltnis|cociente|proporcion|\bquotient"),
    ("distance", r"distan|separat|separaz|separac|splitting|\bdifferen(?:ces?|z[ae]?|zen)\b|\bdiferencias?\b|\babstand|\becart|\bgap\b|spacing|\bapart\b|\blontan|unterschied(?:e|en|es|s)?\b"),
    ("area", r"\bareas?\b|\baree\b|flache|\baires?\b|integra(?:l|ted)"),
    ("fwhm", r"fwhm|widt?h|witdh|larghezz|breite|largeur|anchur|\bancho\b|allarg|\belargi|ensanch|broaden"),
    ("pos", r"(?<!com)(?<!de)(?<!ex)(?<!es)(?<!op)(?<!dis)(?<!pro)(?<!im)(?<!er)posi(?:[tzc]ion|cao|coes)|\blage\b|\bpos\b|wavenumber|frequen(?:c(?:y|ies|es?)|z(?:a|e|en)?|ties?)\b|frecuencia|numero d'onda|wellenzahl"
            r"|(?:red|blue)-?shift|(?:il|le|el|nach|al) (?:ross[oi]|blu|rouge|bleu|rojo|azul|rot|blau)\b|\bshift|\bspost|verschieb|verschob|\bdeplac|\bdecal|\bdesplaz|\bcorrimiento|\bcent(?:er|re|ro)s?\b|zentrum"),
    ("amp", r"height|intens|altezz|ampiezz|amplitud|(?:\b|peak|banden?|signal|linien)hohen?\b|hauteur|altura"),
)
_ADJECTIVES = (
    ("fwhm", r"\bwide|\bbroad|\bnarrow|\bsharp|\bscharf|\blarg(?:o|a|hi|he)\b|\blarge\b|\bstrett|\bbreit|\bschmal|\betroit|\bestrech|\banch[oa]s?\b"),
    ("amp", r"\btall|\bhigh|\bstrong|\bweak|\bbright|\balt[oaie]\b|\bfort[ei]?\b|\bdebol|\bhoch|\bhoh|\bhochst|\bstark|\bstarker|\bschwach|\bhaut|\bfaible|\bfuerte|\bdebil"),
)
# "The peaks on silicon", "is widest on silicon", "the strain on silicon": what lies on it.
_WHAT_LIES_THERE = re.compile("|".join((r"^(?:peaks|picchi|pics|picos|bands|bande|banden|bandas|modes|modi|moden|modos)$",
                                        r"strain|stress|tension|deformaz|verspann|doping|drogagg|dotier", *(words for _, words in _ADJECTIVES))), re.I)
# "Where is little D?": how much of a peak there is.
_AMOUNT = r"\b(?:much|little|more|less|most|least|lots?|tant[oa]|molt[oa]|poc[oa]|piu|meno|viel|wenig|mehr|weniger|beaucoup|peu|plus|moins|much[oa]|mas|menos)\b"
_SPELLED = {"position": "pos", "posizione": "pos", "posicion": "pos", "frequenza": "pos", "intensity": "amp", "intensita": "amp",
            "intensitat": "amp", "intensidad": "amp", "height": "amp", "altezza": "amp", "hauteur": "amp", "larghezza": "fwhm",
            "width": "fwhm", "breite": "fwhm", "largeur": "fwhm", "anchura": "fwhm", "distance": "distance", "distanza": "distance",
            "abstand": "distance", "distancia": "distance", "rapporto": "ratio", "verhaltnis": "ratio"}
_AN_ARTICLE = r"(?:(?:the|il|lo|la|le|el|der|die|das|dem|den)\s+|l'\s?)?"
_OVER = re.compile(rf"\s*\)?\s*(?:/|:|over|su|sul|sulla|sur|sobre|entre|uber|zu|vs\.?|to|divis[oa](?: per)?|divided by|durch)\s*{_AN_ARTICLE}(?:I[\s_]*)?\(?\s*", re.I)
_BETWEEN = re.compile(rf"\b(?:tra|fra|between|zwischen|entre)\s+{_AN_ARTICLE}$", re.I)
_FROM = re.compile(rf"\b(?:from|da|dal|dalla|dall'|von|vom|de|du|desde)\s*{_AN_ARTICLE}$", re.I)
_TO = re.compile(rf"\s+(?:to|a|al|alla|all'|au|zu|zum|zur|bis|hasta|jusqu'a)\s*{_AN_ARTICLE}", re.I)

# Phrases with the word of a quantity that are about something else: "in which area of the map", "the signal-to-noise ratio of G".
_OUR = r"(?:(?:the|this|my|la|il|lo|le|el|der|dem|den|questa|questo)\s+|l'\s?)?"
_THE_SAMPLE = (r"(?:maps?|mapp[ae]|mapas?|karten?|cartes?|samples?|campion[ei]|proben?|echantillons?|muestras?|flakes?|films?|fiocc\w+|scagli\w+"
               r"|crystals?|cristall[oi]|kristalls?|cristal|scans?|images?|immagin[ei]|bild(?:e?s)?)")
_NO_QUANTITY = re.compile(
    r"\bpar rapport (?:aux?|a)\b|(?:\brapporto\s+)?\bsegnale\W{1,3}(?:su\W)?rumore|(?:\brelacion\s+)?\bsenal\W{1,3}(?:a\W)?ruido"
    r"|(?:\brapport\s+)?\bsignal\W{1,3}(?:(?:to|sur|a|zu)\W{1,2})?(?:noise|rausch\w*|bruit)(?:\W?(?:ratio|verhaltnis\w*))?"
    rf"|\b(?:areas?|aree|flachen?|cent(?:er|re|ro)|zentrum)\s+(?:of|on|in|d[ei]l(?:la)?|dell'|d[ei]|nel(?:la)?|nell'|sull?a?|sull'|du|de|der|des|auf|sur)\s*{_OUR}{_THE_SAMPLE}\b"
    rf"|\b(?:positions?|posizion[ei]|posicion(?:es)?)\s+(?:of|del(?:la)?|dell'|du|de|der|des)\s*{_OUR}{_THE_SAMPLE}\b"
    r"|\b(?:in|en|auf|an)\s(?:which|what|quale?|quali|che|que|this|that|the|welche[rnm]?|der|den|einer?)\s+(?:areas?|aree|flachen?)\b|\b(?:which areas|quali aree|que areas)\b"
    r"|\b(?:areas?|aree|flachen?)\s+(?:where|with|in which|in cui|dove|con|donde|en (?:el|la|las) que|wo|mit|in de(?:r|nen))\b|\boberflache\w*", re.I)


_FAR = re.compile(r"\bfar\b|\bweit\b|\bentfernt|\bauseinander|\bloin\b|\beloign|\blejos\b|\balejad", re.I)
_RELATIVE = re.compile(r"\brelativ(?:e|ely) to\b|\brelativ zu|\bnormali[sz]\w+ (?:to|by|on|with|a|al|su|sul|con|par|sur|por)\b|\bnormiert (?:auf|mit)\b|\bbezogen auf\b"
                       r"|\brispetto a|\brelativ\w+ a|\bpar rapport a|\b(?:con )?respecto a|\bdivis[oa] per\b|\bdivided by\b", re.I)


def _quantity(text: str, named: Sequence[Mention], peaks: bool) -> str:
    """Nouns say it best: "where is the width of the strongest peak largest?" is about the width."""
    for start, end, *_ in named:                            # "E2(high)" is no height
        text = text[:start] + " " * (end - start) + text[end:]
    text = _NO_QUANTITY.sub(lambda match: " " * len(match.group()), text)
    low = text.lower()
    found = [(match.start(), what) for what, pattern in _NOUNS if (match := re.search(pattern, low))]
    kinds = {what for _, what in found}
    for first in ("ratio", "distance"):                     # "ratio of the heights", "distance of the positions"
        if first in kinds:
            return first
    if "fwhm" in kinds and kinds <= {"fwhm", "amp"} and re.search(r"meta altezza|mi-hauteur|media altura", low):
        return "fwhm"
    pair = len(named) == 2 and named[0][2:] != named[1][2:]
    before, between = (text[:named[0].start], text[named[0].end:named[1].start]) if pair else ("", "")
    if found:
        what = min(found)[1]                                # "the height of A1g relative to the silicon line"
        return {"amp": "ratio", "area": "ratio", "pos": "distance"}.get(what, what) if pair and _RELATIVE.search(between) else what
    for word in re.findall(r"[a-z]{5,}", low):              # "posizone", "intesity"; not "instance" for a distance
        if (close := difflib.get_close_matches(word, _SPELLED, n=1, cutoff=0.87)) and close[0][0] == word[0]:
            return _SPELLED[close[0]]
    if pair and _FAR.search(low):
        return "distance"
    if pair and _FROM.search(before) and _TO.fullmatch(between):
        return "distance"                                   # "from E2g to A1g"
    if pair and _OVER.fullmatch(between):
        return "ratio"
    if found := next((what for what, pattern in _ADJECTIVES if re.search(pattern, low)), ""):
        return found                                        # "which is the highest between D and G?"
    if pair and _BETWEEN.search(before):
        return "distance"
    return "amp" if peaks and re.search(_AMOUNT, low) else ""


# "Su" is also Italian for "about", and "son" Spanish for "are": they mean "its" before a quantity only.
_FOLLOWS = re.compile(
    r"^\s*(?:and|e|ed|und|et|y|what about|how about)\b(?!.*\b(?:peaks|picchi|pics|picos)\b)|\b(?:its|sua|suo|seine?|ihre?)\b"
    r"|\bsu\s+(?:anch|posicion|altura|intensidad|area\b|distancia|amplitud|frecuencia|forma\b)"
    r"|\b(?:son|sa)\s+(?:large|posit|haut|intens|aire\b|amplit|frequen|dist|ecart|forme\b)", re.I)


# ---------------------------------------------------------------------------
# Materials and words
# ---------------------------------------------------------------------------

_ELEMENTS = frozenset("""H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr
    Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir
    Pt Au Hg Tl Pb Bi Th U""".split())
_FORMULA = re.compile(r"(?<![\w])(?:[A-Z][a-z]?\d*(?:\.\d+)?){2,}(?![\w])|(?<!\w)C(?:60|70)(?!\w)")


# Materials that the reference table does not have, for the search of papers.
_OTHER_MATERIALS = tuple((name, re.compile(rf"(?<!\w)(?:{pattern})(?!\w)", re.I)) for name, pattern in (
    ("graphene oxide", r"(?-i:r?GO)|(?:reduced )?graphene oxide|ossido di grafene|grafene ossido|graphenoxid|oxyde de graphene|oxido de grafeno"),
    ("perovskite", r"perovs?kit\w*|perowskit\w*"),
    ("carbon nanotubes", r"(?:s|m|d)?w?cnts?|nanotub\w*(?: (?:di|de) carbon\w*)?|carbon nanotub\w*|(?:kohlenstoff)?-?nanoro?e?hr\w*"),
    ("amorphous carbon", r"amorphous carbon|carbonio amorfo|amorpher kohlenstoff|carbone amorphe|carbono amorfo|dlc|diamond-?like carbon"),
    ("carbon black", r"carbon black|nerofumo|\bruss\b|noir de carbone|negro de humo"),
    ("fullerene", r"fulleren\w*|fullerene"), ("MXene", r"mxenes?"), ("germanium", r"germani(?:um|o)"),
    ("silicon nitride", r"silicon nitride|nitruro di silicio|siliciumnitrid|nitrure de silicium|nitruro de silicio"),
    ("silica glass", r"silica|silice|glass|vetro|glas|verre|vidrio"), ("lithium niobate", r"lithium niobate|niobato di litio|lithiumniobat"),
    ("barium titanate", r"barium titanate|titanato di bario|bariumtitanat"), ("ceria", r"ceria|cerium oxide|ossido di cerio"),
    ("zirconia", r"zirconi\w+|zirkon\w*"), ("hematite", r"h?a?ematit\w*|ematit\w*"), ("magnetite", r"magnetit\w*"),
    ("goethite", r"goethit\w*"), ("rust", r"rust|ruggine|rost|rouille|oxido de hierro"), ("aragonite", r"aragonit\w*"),
    ("dolomite", r"dolomit\w*"), ("gypsum", r"gypsum|gesso|gips|gypse|yeso"), ("talc", r"talc[o]?|talkum?"),
    ("olivine", r"olivin\w*"), ("feldspar", r"feldspa\w*|feldspat\w*"), ("garnet", r"garnet\w*|granat[oi]?|grenat"),
    ("mica", r"mica|glimmer|muscovit\w*"), ("sulfur", r"sul(?:f|ph)ur|zolfo|schwefel|soufre|azufre"),
    ("polystyrene", r"polyst\w+|polistirene|polistirolo|poliestireno"), ("polyethylene", r"poly(?:ethyl|athyl|aethyl)\w+|polietilen\w*|hdpe|ldpe"),
    ("polypropylene", r"polyprop\w+|polipropilen\w*"), ("PET", r"pet\b|polyethylene terephthalate"), ("PMMA", r"pmma|plexiglas\w*"),
    ("PDMS", r"pdms"), ("nylon", r"nylon|polyamid\w*|poliammid\w*"), ("cellulose", r"cellulos\w*|zellulose|celulosa"),
    ("lignin", r"lignin\w*"), ("protein", r"protein\w*|protei\w+"), ("lipid", r"lipid\w*|lipidi"), ("DNA", r"dna|dns"),
    ("ice", r"ice|ghiaccio|glace|hielo"), ("water", r"water|acqua|wasser|eau|agua"),
))


# "Non sono mica di MoS2", "è mica grafene?": Italian for "at all" and "by any chance".
_NOT_A_MINERAL = re.compile(r"(?:\bnon(?:\s+[\w'\u2019]+){1,3}?|(?<!\S)(?:è|e'))\s+mica\b(?!\s*(?:[?.!,;:]|$))|^\s*mica\s+(?=(?:è|e'|sono|ha|hai)\s)", re.I)


def _materials(question: str, names: Sequence[str]) -> Tuple[str, ...]:
    """The materials a question names, in its order; a formula also when the reference table does not have it."""
    text, found = plain(_NOT_A_MINERAL.sub(" ", question)), []
    for name, pattern in _OTHER_MATERIALS:
        if match := pattern.search(text):
            found.append((match.start(), name))
            text = pattern.sub(lambda match: " " * len(match.group()), text)
    found += [(start, bands.asked_for(material, text)) for (start, _), material in bands.where_named(text, sentence=True)]
    for match in _FORMULA.finditer(text):
        word = match.group()
        symbols = re.findall(r"[A-Z][a-z]?", word)
        # "SNIP" and "CSV" are made of element symbols as well.
        if (all(s in _ELEMENTS for s in symbols) and not (word.isupper() and word.isalpha()) and word not in names
                and not bands.named_in(word)):
            found.append((match.start(), word))
    return tuple(dict.fromkeys(name for _, name in sorted(found)))


_TOPICS = (
    ("strain", r"strain|stress|tensi[oe]|deformaz|sforz|verspann|dehnung|contraint|stretch|\bstir(?:a|are|ato)\b|\bzieh"),
    ("doping", r"\bdop|drog|dotier"),
    ("defects", r"defect|difett|defekt|defaut|defecto|vacanc|vacanz|impur"),
    ("disorder", r"disord|unordnung|desord"),
    ("temperature", r"temperatur|\bheat(?!\s?-?map|\s?-?mpa)|\bcald|riscald|\bwarm|erwarm|chauff|chaleur|\bcalor|thermal|termic"),
    ("monolayer", r"mono-?(?:layer|strat|couche|capa|lage)|single[- ]layer|einlag"),
    ("bilayer", r"bi-?(?:layer|strat|couche|capa|lage)|double[- ]layer|doppi[oa] strat"),
    ("layers", r"(?<!mono)(?<!mono-)(?<!single)(?<!single.)(?<!bi)(?<!double.)layer|\bstrat[oi]\b|schicht|\bcouche|\bcapas?\b|thickness|spessor|\bdicke"
               r"|epaisseur|espesor|lagen(?:an)?zahl|zahl der (?:atom)?lagen|wie ?viele (?:atom)?lagen|atomlagen"),
    ("twisted", r"twist|moir"),
    ("stacking", r"stacking|impilament|stapel|empilement|apilamiento"),
    ("interlayer", r"interlayer|interstrat|shear mode|breathing mode"),
    ("splitting", r"splitting|separation|separazion|separacion|frequency difference"),
    ("softening", r"soften|weicher|ammorbid|rammoll"),
    ("oxidation", r"oxidat|oxidi|ossidaz|ossidat"),
    ("degradation", r"degrad|invecchia|\baging|alterung|vieilliss|envejec"),
    ("pressure", r"\bpressur|\bpression|\bdruck|\bpresion"),
    ("laser power", r"\bpower|potenza|leistung|puissance|potencia"),
    ("excitation wavelength", r"excitation|eccitazion|anregung|excitacion|lunghezza d'onda|wavelength|\blaser"),
    ("resonance", r"re?isonan|resonan"),
    ("luminescence", r"luminesc|lumineszen"),
    ("substrate", r"substrat|sustrato"),
    ("annealing", r"anneal|ricottur|tempern|recuit|recocid"),
    ("linewidth", r"linewidth|broaden|width|larghezz|allarg|breite|largeur|anchur|\bnarrow|\bstrett|\bschmal|\betroit"),
    ("polarization", r"polari[sz]"),
    ("grain boundaries", r"grain[- ]boundar|\bbord[oi] d(?:i|ei) gran[oi]\b|korngrenz|\bjoints? de grain|\blimites? de grano"),
    ("grain size", r"(?<!joint de )(?<!joints de )\bgrain(?![- ]boundar)|"
                   r"(?<!bordi di )(?<!bordo di )(?<!bordi dei )(?<!limites de )(?<!limite de )\bgran[oi]\b|korngr(?!enz)"),
    ("crystallite size", r"crystallite|cristallit|kristallit"),
    ("amorphous", r"amorph|amorf"),
    ("phase transition", r"phase transition|transizion\w* di fase|phasenubergang|transition de phase|transicion de fase"),
    ("edges", r"\bedge|\bbord[oi]\b(?! d(?:i|ei) gran)|\brand|\bkante|\bbords?\b|\bbordes?\b"),
    ("heterostructure", r"hetero|etero"),
    ("nanoparticles", r"nanopart|nanoteilchen"),
    ("nanowires", r"nanowire|nanofil|nanodraht|nanohilo"),
    ("thin film", r"thin film|film sottil|dunnschicht|dunne schicht|couche mince|pelicula"),
    ("CVD", r"\bcvd\b|chemical vapou?r"),
    ("exfoliation", r"exfol|esfol"),
    ("intercalation", r"intercal|interkal"),
    ("irradiation", r"irradiat|irragg|bestrahl|irradiac"),
    ("charge density wave", r"charge density wave|\bcdw\b|onda di densita"),
    ("superconductivity", r"supercond|supraleit|supracond"),
    ("magnetism", r"magnet[io]"),
    ("exciton", r"ex[cz]iton|eccitone"),
    ("plasmon", r"plasmon"),
    ("infrared", r"infrar|infraross|infrarot|infrarouge|infrarroj"),
    ("SERS", r"\bsers\b|surface[- ]enhanced"),
    ("tip-enhanced", r"\bters\b|tip[- ]enhanced"),
    ("calibration", r"calibra|kalibr|etalonn"),
    ("batteries", r"batter|accumulat|\bakku"),
    ("solar cells", r"solar|fotovolta|photovolta"),
    ("sensors", r"sensor|capteur"),
    ("catalysis", r"cataly|catali|kataly"),
)
_SMALL_WORDS = frozenset("""
    a about above after all also am an and any are as at be because been between but by can could do does done during each
    explain find for from get give good happen happens has have how i if in into is it its know like list literature look
    make many me more most much my need no not of on or other our out paper papers article articles publication publications
    please reference references report reported say says science scientific search see should show so some something source
    sources study studies tell than that the their them there these they thing this those to under up use used using very
    want was we were what when where which who why will with work would you your
    heatmap heatmaps al alcuni all alla alle anche articoli dell nell sull dall articolo bibliografia c'e cerca cercami che chi ci ci sono citazioni come con cosa
    da dal dalla dammi degli dei del della delle di dimmi dove e ecco ed fa fammi fonti gli ha hai ho i il in io la le lei
    letteratura li lo ma mi mia mio mostra ne nei nel nella nelle non o ogni perche pero piu puo pubblicazioni qualche quale
    quali quando quanto quello questa queste questi questo riferimenti se sei si sia sono spiega spiegami su sul sulla sulle
    trova trovami tra un una uno va voglio vuol dire
    aber als am an andert artikel auch auf aus bei beim bitte das dass dazu dem den der des die diese diesem dieser dieses dir
    ein eine einem einen einer einfluss es finde fur gibt haben hat ich im ist kann literatur man mein meine mich mir mit nach nicht
    oder ohne quellen sich sie sind so sucht suche uber um und uns verandert von vor warum was welche welcher welches wenn
    wie wird wissenschaftliche wo wozu zu zum zur
    articles au aux avec bibliographie ce ces cette cherche dans de des dis donne du effet elle est et etre explique faire il ils
    je la le les leur litterature mais me moi mon montre ne nous on ont ou par pas pour pourquoi publications qu que quel
    quelle quelles quels qui quoi sa ses si son sont sous sur trouve tu un une veux vous y
    al algo articulo articulos busca como con cual cuales cuando de del dime donde el ella en encuentra es esta estan este
    efecto esto estos explica hay influencia la literatura las lo los mas me mi muestra no o para pero por porque publicaciones que quiero se ser si sobre
    son su sus un una unos y yo
    raman spectrum spectra spectroscopy spettro spettri spettroscopia spektrum spektren spectre spectres espectro espectros
    sample campione probe echantillon muestra peak peaks picco picchi pic pics pico picos band bands banda bande bandas mode
    modes modo modi position positions posizione posizioni posicion height altezza hohe hauteur altura intensity intensita
    wafer wafers wafern change changes changing cambia cambiano cambiare shift shifts sposta spostano spostamento verschiebt verschiebung deplace
    increase increases decrease decreases aumenta diminuisce cm dovuto causa cause caused reason motivo grund raison
    effect effects effetto effetti influence influenza really davvero wirklich vraiment recent recenti recente neue neuen nouveaux nuevos best migliori important importanti
""".split())


# What follows is the subject: "papers about bolometers", "articoli sui bolometri".
_SUBJECT = re.compile(r"\b(?:about|on|regarding|concerning|su|sul|sulla|sullo|sui|sugli|sulle|riguardo|uber|zu|zum|zur|sur|sobre|acerca de)\s+((?:[^?.,;:!]|(?<=\w)\.(?=\w))+)")


def _words(text: str, names: Sequence[str], materials: Sequence[str]) -> str:
    """"cerca articoli sul drogaggio del grafene" -> "doping". The material is searched on its own."""
    low = text.lower()
    found = [topic for topic, pattern in _TOPICS if re.search(pattern, low)]
    # Words that go with others: "the width of A1g with doping", "laser power".
    if len(found) > 1 and "linewidth" in found and not re.search(r"linewidth|broaden|allarg|narrow", low):
        found.remove("linewidth")
    if "laser power" in found and "excitation wavelength" in found and not re.search(r"excit|eccit|anreg|wavelength|lunghezza", low):
        found.remove("excitation wavelength")
    named = [name for i, name in enumerate(names) if name != f"Peak {i + 1}" and len(name) > 1 and _named(name).search(text)
             and not {material.name for material in bands.named_in(name)} & set(materials)]                     # "Si" is silicon

    rest = text
    for _, pattern in _OTHER_MATERIALS:                     # first: "GO" is one in capitals only
        rest = pattern.sub(" ", rest)
    rest = " ".join(match.group(1) for match in _SUBJECT.finditer(rest.lower()))
    for _, pattern in _TOPICS:
        rest = re.sub(rf"\w*(?:{pattern})\w*", " ", rest)
    for material in bands.MATERIALS:
        rest = re.sub(rf"(?<!\w)(?:{material.written}{'|' + material.family if material.family else ''})(?!\w)", " ", rest, flags=re.I)
    for name in named:
        rest = _named(name).sub(" ", rest)
    for material in materials:
        rest = rest.replace(material.lower(), " ")
    others = [word for word in re.findall(r"[a-z]{2,}(?:-[a-z]{2,})*", rest) if len(word) > 2 and word not in _SMALL_WORDS][:3]
    # "RBM", "2H", "LA(M)": names that the author writes in capitals.
    signs = [word for word in re.findall(r"(?<!\w)(?:[A-Z]{2,5}\d?|[123][HTR]'?|[A-Z]{2}\([A-ZΓ]\))(?!\w)", text)
             if word not in names and word not in _NO_SUBJECT and word.lower() not in _SMALL_WORDS and word not in materials
             and not bands.named_in(word)]
    said = " ".join(found).lower()
    others = [word for word in others if word not in {sign.lower() for sign in signs}]
    return " ".join(dict.fromkeys([*named, *found, *(word for word in (*others, *signs) if word.lower() not in said)]))


_NO_SUBJECT = frozenset("DOI PDF ARXIV OK FWHM ID IG CSV PHD PI TMD TMDS II III IV XRD".split())
