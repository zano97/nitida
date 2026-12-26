"""
Which peak a sentence of a paper names: "the E2g and A1g modes at 383 and 408 cm-1" -> 383 is E2g, 408 is A1g.

The names are the general ones of vibrations: symmetries, phonon branches, bands of carbon, bonds,
motions. Nothing here knows what a peak should be called.
"""

from __future__ import annotations

import re
from typing import Dict, FrozenSet, Hashable, List, NamedTuple, Optional, Sequence, Set, Tuple

from ai.article import MODE, show

_MINUS = "[-\u2010-\u2015\u2212\u207b\ufe63\uff0d]"
_ABOUT = r"[~∼≈≃]"


# ---------------------------------------------------------------------------
# The numbers that are places of peaks
# ---------------------------------------------------------------------------

class Number(NamedTuple):
    value: float
    start: int
    end: int
    group: int = 0                  # "386 and 405 cm-1" is one group
    kind: str = "measured"          # or "calculated", or "range": no place of a peak, but a name can belong to it


# As wide as the values that papers give for one peak: "1614–1618 cm-1".
_NARROW = 12.0


_NUMBER = re.compile(r"(?<![\d.,A-Za-z^])(?<![^\d\s]/)(\d{2,4}(?:\.\d+)?)(?![\d^])")
_ERROR = r"(?:\(\d{1,2}\)|(?:±|\+/-)\s*[\d.]+)?"
_HAS_UNIT = re.compile(rf"^\s*{_ERROR}\s*(?:\((?:(?!cm-1)[^()]){{1,40}}\)|\))?\s*cm-1")
_AND = re.compile(rf"^\s*{_ERROR}\s*(?:cm-1)?\s*(?:\([^()]{{0,70}}\)|\[[^\[\]]{{0,70}}\])?\s*(?:,\s*and|, or|,|;|and|&|or|/|as well as)"
                  rf"\s*(?:(?:at|near|around|about|approximately|from|between)\s+)?{_ABOUT}?\s*$")
# "at 383 and the A1g mode at 408 cm-1"
_AND_THE = re.compile(rf"^\s*(?:\([^()]{{0,40}}\)\s*)?(?:,\s*and|,|;|and|&|,?\s*while)\s+(?:[^\s\d;.,][^\s;.,]*\s+){{1,7}}(?:at|near|around|about)\s*{_ABOUT}?\s*$")
_ROUGHLY = r"(?:about|around|only|approximately|nearly|up to)?"
_AT = re.compile(rf"\b(?:at|near|around)\s*{_ROUGHLY}\s*{_ABOUT}?\s*$")
_TO = re.compile(rf"^\s*(?:cm-1)?\s*(?:{_MINUS}|to|~|∼|through)\s*{_ROUGHLY}\s*{_ABOUT}?\s*$")
_BETWEEN = re.compile(rf"\b(?:between|from)\s*{_ROUGHLY}\s*{_ABOUT}?\s*$", re.I)
_ONLY_AND = re.compile(rf"^\s*(?:cm-1)?\s*(?:and|&)\s*{_ROUGHLY}\s*{_ABOUT}?\s*$")
# "a shift of 5 cm-1", "a width of 12 cm-1", "below 300 cm-1"
_OF = rf"(?:\s+\w+){{0,3}}?\s+(?:of|by|is|was|to be|are|between|from|over)\s*{_ROUGHLY}\s*[~∼≈≃<>]?\s*$"
_CHANGE = re.compile(r"(?:resolution|width|fwhm|linewidth|broadening|difference|separation|splitting|spacing|distance|shift(?:ed|s)?"
                     rf"|(?:red|blue|up|down)-?shift(?:ed|s)?|increas\w+|decreas\w+|soften\w*|stiffen\w*|coefficient|cut-?off|gap){_OF}", re.I)
_LIMIT = re.compile(rf"(?:range|region|window|absorption){_OF}|\b(?:by|between|from|below|above|than|least|within)\s*(?:about|around|approximately)?\s*[~∼≈≃<>]?\s*$", re.I)
_PEAK_SHIFT = re.compile(r"\b(?:peak|mode|band)s?\b[^.;]{0,25}(?:shift\w*)\s+(?:of|is|was|are)\s*$"
                         r"|\bRaman\s+shifts?\s+(?:\w+\s+)?(?:of|is|was|are|were)\s*(?:about|around|approximately)?\s*[~∼≈≃]?\s*$")
# "the FWHM of the 2D band was about 74, 80 and"
_WIDTH_OF = re.compile(
    r"\b(?:fwhm|(?:line-?|band-?)?widths?|half[- ]maximum|resolution|separation|difference|splitting|spacing|distance)\b"
    r"(?:\s*\([^()]{1,12}\))?\s+(?:values? |in \w+ )?(?:of|between|for)\b(?:(?!\b(?:is|was|are|were)\b)[^,;]){0,110}"
    r"\b(?:is|was|are|were|equals|reaches)\s*(?:about|around|only|approximately|nearly|up to|as \w+ as|(?:with)?in the range(?: of| from)?)?\s*[~∼≈≃<>]?\s*"
    r"(?:\d+(?:\.\d+)?\s*(?:±\s*[\d.]+\s*)?(?:cm-1)?\s*(?:,|and|to|or)\s*)*$", re.I)
_SIZE = r"\b(?:fwhm|(?:line-?|band-?|peak-?)?widths?|half[- ]maxim\w+|resolutions?|separations?|differences?|splittings?|spacings?|distances?|gaps?|broadenings?)"
# "the width (155 cm-1)"
_SIZE_IS = re.compile(rf"{_SIZE}\s*[(\[=:,~∼≈≃]*\s*$", re.I)
# Only a small number is a size here: "the separation of the two modes, 25 cm-1", "is upshifted 12 cm-1", "20 cm-1 below"
_SMALL = 100
# "the width of the 2D peak (72.6 cm-1)"
_WIDTH_BEFORE = re.compile(rf"\b(?:fwhm|(?:line-?|band-?)?widths?)\s+of\s+[^,;()]{{1,40}}\(\s*{_ABOUT}?\s*$", re.I)
_SIZE_BEFORE = re.compile(rf"(?:{_SIZE}|(?<!Raman )\b(?:(?:red|blue|up|down)[- ]?)?shift(?:s|ed)?)\b(?:(?!\b(?:at|near|around|locat\w+|found|observed|cent(?:er|r)ed|appear\w*"
                          r"|Raman|peaks?|bands?|lines?)\b(?!\s+of\b))(?:ca\.|[^.;])){0,70}$", re.I)
_RATE = re.compile(rf"^\s*{_ERROR}\s*\)?\s*cm-1\s*(?:/\s*(?:%|K\b|°|[GM]Pa|kbar|T\b|m?eV|nm|V\b|x\b)|per\b)")
_SIZE_AFTER = re.compile(rf"^\s*{_ERROR}\s*\)?\s*cm-1\s*(?:(?:in\s+)?(?:(?:to|towards?)\s+)?(?:(?:full|spectral|total|large|small|strong|slight)\s+)?"
                         rf"(?:below|above|higher|lower|apart|wide|broad(?:er)?|narrow(?:er)?|away|smaller|larger|(?:red|blue|up|down)[- ]?shift\w*|shifts?|steps?|{_SIZE})\b)", re.I)

# "the calculated A1g frequency is 352", "was predicted at 351", "DFT places it at 251"; not "on the basis of calculations the peak at 352"
_WORKED_OUT = (r"\b(?:calculated|computed|predicted|theoretical|simulated)\s+(?:(?!(?:as|for|by|from|according|over|with|using|to|of|the|in|at|on|and)\b)[^\s,;()]+\s+){0,3}?"
               r"(?:frequenc|value|wavenumber|mode|peak|band|position|shift|line|phonon|one|spectr|result)\w*"
               r"|\b(?:is|are|was|were|be|been)\s+(?:\w+ly\s+)?(?:calculated|computed|predicted|simulated)\s+(?:to be|(?:to\s+\w+\s+)?(?:at|near|around|between))\b"
               r"|\b(?:DFT|DFPT|calculations?|(?<!group )theory|simulations?|(?:vibrational|normal[- ]mode) analysis)\s+(?:\w+\s+)?(?:predict|give|yield|place|put|locate)\w*")
_MEASURED = r"\b(?:measured|experiment\w*|exp\.|observed|found|recorded|detected|seen|appear\w*)"
# "408 cm-1 (calculated: 412 cm-1)": the word belongs to the number behind it
_THE_NEXT_IS = rf"(?:\s+(?:values?|at|to be|as|is))?\s*[:=,]?\s*{_ABOUT}?\s*"
_HOW_KNOWN = re.compile(rf"(?P<not>{_WORKED_OUT}|[(\[,;]\s*(?:calculated|calc\.|computed|predicted|theoretical|theory|simulated|DFT){_THE_NEXT_IS}$)|{_MEASURED}", re.I)
_HOW_KNOWN_AFTER = re.compile(r"^\s*cm-1\s*[(\[]?\s*(?:(?P<not>calculat|calc\.|comput|predict|theor|simulat|DFT)|exp|measured|observed|(?:has|have|was|were) (?:been )?(?:reported|observed|found))"
                              rf"(?!\w*\.?{_THE_NEXT_IS}\d)", re.I)


_MOVE = r"(?<!Raman )\b(?:soften|shift|mov|decreas|increas|chang|evolv|drift|downshift|upshift|blueshift|redshift)\w*"
_MOVES_FROM = re.compile(rf"{_MOVE}\s+(?:of\s+(?:[^\s.;,]+\s+){{1,6}}|[\w-]+\s+)?from\s*{_ROUGHLY}\s*{_ABOUT}?\s*$", re.I)


def _is_calculated(text: str, start: int, end: int) -> bool:
    last = _HOW_KNOWN_AFTER.match(text[end:end + 40])
    if last is None:
        for last in _HOW_KNOWN.finditer(text, max(0, start - 200), start):
            pass
    return bool(last and last["not"])


def _is_a_size(text: str, value: float, start: int, end: int) -> bool:
    before = text[max(0, start - 180):start]
    if _PEAK_SHIFT.search(before[-90:]):
        return bool(_WIDTH_OF.search(before))
    one = re.fullmatch(r"[\d.]+", text[start:end]) and not (value >= _SMALL and _MOVES_FROM.search(before))
    return bool(_WIDTH_OF.search(before) or _CHANGE.search(before[-90:]) and not _MOVES_FROM.search(before) or one and _LIMIT.search(before[-90:]) or _SIZE_IS.search(before[-90:]) or _RATE.match(text[end:end + 40])
                or value < _SMALL and (_WIDTH_BEFORE.search(before[-90:]) or _SIZE_BEFORE.search(before[-110:]) or _SIZE_AFTER.match(text[end:end + 60])))


def places(text: str) -> List[Number]:
    """Every number that can be a wavenumber. "1000–1200" and "between 1000 and 1200" are one, a range; "1635/1628" is one place."""
    found: List[Number] = []
    for m in _NUMBER.finditer(text):
        if re.search(r"(?:±|\+/-)\s*$|(?<![\w.,])[1-4] $", text[max(0, m.start() - 6):m.start()]):         # "807 ± 12", "1 580"
            continue
        value, last = float(m[1]), found[-1] if found else None
        between = text[last.end:m.start(1)] if last else ""
        # "shifts from 806 to 793 cm-1": the peak was at both
        moved = last and _NARROW < abs(value - last.value) <= 0.15 * value and _MOVES_FROM.search(text[max(0, last.start - 110):last.start])
        if last and re.fullmatch(rf"\s*{_ABOUT}\s*", between) and re.search(rf"{_ABOUT}\s*$", text[:last.start]):
            found.append(Number(value, m.start(1), m.end(1)))
        elif last and not moved and last.kind != "range" and (between == "/" and abs(value - last.value) <= _NARROW or _TO.match(between) or _ONLY_AND.match(between) and _BETWEEN.search(text[max(0, last.start - 40):last.start])):
            found[-1] = Number((last.value + value) / 2, last.start, m.end(1), kind="range" if abs(value - last.value) > _NARROW else "measured")
        else:
            found.append(Number(value, m.start(1), m.end(1)))
    return found


def numbers(text: str) -> List[Number]:
    """The places of peaks in a sentence, and the ranges. Not a width, not a shift."""
    found = places(text)
    has_unit, linked = [False] * len(found), [False] * len(found)
    for i in range(len(found) - 1, -1, -1):                     # "386 and 405 cm-1": the unit is for both
        end = found[i].end
        has_unit[i] = bool(_HAS_UNIT.match(text[end:]))
        if i + 1 < len(found) and has_unit[i + 1]:
            between = text[end:found[i + 1].start]
            if _AND.match(between) or _TO.match(between):
                has_unit[i] = True
                # "383 and 408 cm-1 and at 356 and 418 cm-1" are two lists
                linked[i] = not (re.search(r"cm-1.*\b(?:and|or)\s+(?:at|near|around|from|between)\b|cm-1\s*\(.*[A-Za-z]{2}.*\)\s*,?\s*(?:and|or)\b", between) and i and re.search(r"\b(?:and|or)\b|&", text[found[i - 1].end:found[i].start])
                                 and _AND.match(text[found[i - 1].end:found[i].start]))
            elif _AND_THE.match(between) and _AT.search(text[max(0, found[i].start - 40):found[i].start]):
                has_unit[i] = True
    out, group, size = [], 0, 0.0
    for i, (value, start, end, _, kind) in enumerate(found):
        group += i > 0 and not linked[i - 1]
        if not has_unit[i]:
            continue
        if _is_a_size(text, value, start, end) or value < _SMALL and abs(value - size) < 0.25 * size:       # "62.1 cm-1 for one and 62.9 cm-1"
            size = value
            continue
        out.append(Number(value, start, end, group, "calculated" if kind != "range" and _is_calculated(text, start, end) else kind))
    return out


# ---------------------------------------------------------------------------
# The names
# ---------------------------------------------------------------------------

class Name(NamedTuple):
    text: str
    kind: str                       # "symmetry" | "sum" | "carbon" | "branch" | "number" | "order" | "motion" | "plane" | "bond" | "group" | "first" | "drawn" | "denied"
    start: int
    end: int
    group: int                      # "E2g and A1g" is one group


_PRIME = "['′’″*]"
_MODE_WORD = r"(?:mode|phonon|symmetr|vibration)"
_CHARGE = "(?:[¹²³⁴⁵⁶⁷⁸]?[⁺⁻]|[+])?"
_ATOM = rf"(?:C(?:H[23]|OO)|[ONS]H|NH2|[A-Z][a-z]?\d?){_CHARGE}(?:\(=?[ONS]\))?"                    # also "W⁵⁺", "C(O)", "CH3"
BOND = rf"{_ATOM}(?:\s?[-\u2010-\u2015\u2212\u2500=≡]\s?\(?{_ATOM}\)?\d?){{1,3}}"
_MORE_SYMMETRIES = rf"(?:\s?(?:,\s*and|,|and|&|/|or)\s?(?:the\s+)?[ABEFT]{MODE}?\d?[gu]?[¹²³⁴⁵⁶⁷⁸⁹⁰]*(?:\s?\((?:TO|LO|high|low|\d)\))?){{0,5}}"      # "E1, A1 and E2 modes"
_BRANCH = r"(?:LA|TA|ZA|LO|TO|ZO)\b(?:\s?\([A-ZΓ]['′]?\))?"
# "phenyl ring skeletal (C=C) " of a stretching
_WHERE = (r"(?:(?:(?i:benzene|phenyl|aromatic|heteroaromatic|heterocyclic|pyrrole|pyridine|pyrimidine|imidazole|indole|thiophene|furan|triazine|porphyrin"
          r"|sterol|steroid)\s+)?(?i:rings?)\s+)?(?:(?i:skeletal|backbone|chain|framework|network)\s+)?(?:\([A-Z][\w\u2010-\u2015\u2212=≡-]{1,14}\)\s+)?")
# The first that fits counts. What follows "_" only tells the patterns of one kind apart.
_NAMES = {
    # E2g¹, A1′, A1g(2)
    "symmetry": rf"\b[ABEFT]{MODE}(?:[1-3]?[gu][¹²³⁴⁵⁶⁷⁸⁹⁰]*|[12]?['″]+[12]?)(?:\s?\((?:\d|TO|LO)\)|[₁₂₃₄]|\^\d|-\d)?",
    "symmetry_polar": r"\b(?:[ABE][12]?|[FT]2)[¹²³⁴⁵⁶⁷⁸⁹⁰]*\s?\((?:\d?(?:TO|LO|TA|LA)\d?(?:\s?[+,/]\s?\d?(?:TO|LO)\d?)?|high|low)\)"
                      rf"|\b[ABE][12]?\s(?:[TL]O(?=\s*(?:[,(/]|and\b|{_MODE_WORD}|peak|band))|(?i:longitudinal|transverse)[- ](?i:optical)\b(?:\s?\([TL]O\))?)",
    "symmetry_plain": r"\b[ABE]g\b(?:\s?\((?:\d|[TL]O)\))?",              # counted only next to other symmetries: "Ag" is silver
    "symmetry_said": rf"\b[AB][gu]\b(?=\s*(?:\(\d\)\s*)?(?:{_MODE_WORD}|peak|band|\+|and [AB]g))|\b[AB]\d?[gu]\b(?=\))"
                     rf"|\b(?:[AB][12]|E[12]?)[¹²³⁴⁵⁶⁷⁸⁹⁰]*(?={_MORE_SYMMETRIES}\s*(?:\(\d\)\s*)?(?:[Rr]aman\s+)?{_MODE_WORD}|\)"
                     r"|\s*\([~∼≈]?\s*\d{2,4}(?:\.\d)?\s*cm-1)",
    "branch": rf"\b(?:[1-3]-?)?F?{_BRANCH}(?:\s?[+-]\s?[23]?{_BRANCH})?",
    "branch_said": r"\b(?i:longitudinal|transvers(?:e|al))(?:[- ](?i:optic(?:al)?|acoustic(?:al)?)\b(?:\s?\([TL][AO]\))?"
                   r"|(?=\s*(?:and|or|,|/)\s*(?i:longitudinal|transvers(?:e|al))[- ](?i:optic|acoustic)))",
    "carbon": rf"(?<![\w-])(?:2D{_PRIME}?|D\s?\+\s?G|D\s?\+\s?D{_PRIME}|[DG]{_PRIME}?|G\*|RBM)(?!\w|-(?!\s|(?:band|peak|mode|line)s?\b)|\s?\d|\s+(?:material|layer|crystal"
              r"|semicond|nano|struct|perov|TMD|van|system|dimension|electron|hetero|flake|sheet|film|lattice|magnet))",
    # ν1, v3(SO4²⁻); Δν1 is a shift
    "number": rf"(?<![Δ∆])(?<![Δ∆]\s)(?:[νυ]\s?[₁-₄1-4](?!\d)|\bv[₁-₄1-4]\b)(?:\s?\([A-Za-z]\w*(?:[⁺⁻+]|{_MINUS})?\))?",
    "motion": r"\b(?i:(?:totally |fully )?(?:a?symmetrical|a?symmetric|antisymmetric|in[- ]plane|out[- ]of[- ]plane|triply degenerate"
              rf"|doubly degenerate)\s+)?(?:[A-Z][a-z]?(?=[A-Z\d\u2010-\u2015\u2212=≡-])[\w\u2010-\u2015\u2212=≡-]{{1,14}}\s+)?{_WHERE}(?i:stretchings?|stretch(?:es)?|elongation|bendings?|breathing|scissoring"
              r"|rocking|wagging|twisting|torsional|deformations?|librational|pinch|squash\w*|shear(?:ing)?|skeletal|tensile(?=\s+vibration))\b"
              r"|\b(?:[A-Z][a-z]?(?=[A-Z\d\u2010-\u2015\u2212=≡-])[\w\u2010-\u2015\u2212=≡-]{1,14})\s+(?:bend|rock|wag|twist)(?=\s*(?:[,;.)]|mode|vibration|and\b|at\b|of\b))"
              r"|\b(?i:(?:external |internal |rigid[- ])?(?:lattice|translational|rotational|librational) (?:mode|vibration|phonon)s?"
              r"|external (?:mode|vibration|phonon)s?)",
    "motion_letter": r"(?<![Δ∆])[νυδ](?:a?s|as?ym)?\s?\(\s?(?:[A-Z][a-z]?[\d₀-₉]{0,2}(?:\d?[⁺⁻]|[¹²³⁴⁵⁶⁷⁸]?[⁺⁻])?\s?[-\u2010-\u2015\u2212\u2500=≡,/]?\s?){1,6}\)",
    "motion_both": r"\b(?i:(?:asymmetric|antisymmetric|symmetric)(?:al)?)\b(?=\s*(?:,|and|or|/)\s*(?:the\s+)?(?i:asymmetric|antisymmetric|symmetric)(?:al)?"
                   r"\s+(?:[A-Z][\w\u2010-\u2015\u2212=≡-]*\s+)?(?i:stretch|bend|deform|tensile))",
    "drawn": rf"\[formula\](?=\s*(?:\([^()]*\)\s*)?(?:,|and|&|or)?\s*(?:the\s+)?(?:[ABEFT]{MODE}|(?:Raman|vibrational|phonon)?\s*"
             r"(?:mode|peak|band|phonon|vibration|symmetr)))",
    "plane": r"\b(?i:in-plane|out-of-plane)\b",
    "order": r"\b(?i:two-magnon|2-magnon|magnon|(?:first |second )?overtones?|second[- ]order|two-phonon|2-phonon|multi-?phonon|combination (?:mode|band)s?"
             r"|second harmonic(?! (?:generation|imaging|signal))|defect-(?:induced|activated)|disorder-(?:induced|activated))\b",
    "order_twice": rf"\b2(?:[ABEFT]{MODE}[1-3]?[gu](?:\([A-ZΓ]\))?|[νυ][₁-₄1-4]|[νυ]\([^()\s]{{1,8}}\))(?!\w)",
    # "2M (1490 cm-1)", "1490 cm-1 (2M)", but not "in 2M NaOH"
    "order_short": rf"\b(?:[12]P|2M)\b(?=\s*(?:\(\s*{_ABOUT}?\s*\d{{3,4}}|(?:Raman\s+)?(?:peak|band|mode|line|scattering|phonon|magnon)))|(?<=cm-1 \()(?:[12]P|2M)(?=\))",
    "first": r"\b(?i:first[- ]order|one-phonon|(?:(?:transverse|longitudinal|zone[- ]cent(?:er|re)d?|crystalline)\s+)?optical (?:phonon|mode|branch)s?)\b",
    "bond": rf"(?<![\w-]){BOND}(?![\w-])",
    "group": r"\b[Aa]mide\s(?:I{1,3}|IV|V|A|B)\b|\b(?i:phosphate|sul(?:f|ph)ate|carbonate|nitrate|carbonyl|hydroxyl|methyl(?:ene)?|phenyl"
             r"|aromatic ring|phenylalanine|tyrosine|tryptophan|(?:hydroxy)?proline)\b|\b(?:Phe|Tyr|Trp|Hyp)\b",
}
_NAME = re.compile("|".join(f"(?P<{kind}>{pattern})" for kind, pattern in _NAMES.items()))
# How much a name says, the best first; and what the vague ones are worth.
_RANK = {"sum": 0, "symmetry": 0, "carbon": 0, "branch": 1, "number": 1, "order": 2, "motion": 3, "plane": 4, "bond": 5, "group": 6, "first": 7, "drawn": 8, "denied": 8}
WORTH = {"plane": 0.9, "bond": 0.85, "group": 0.7, "first": 0.7}

_KIND_OF_PEAK = (r"(?:(?:Raman|infrared|IR)[- ]active\s+)?(?:(?:vibration(?:al)?|phonon)\s+)?"
                 r"(?:mode|band|peak|phonon|vibration|symmetry|symmetries)s?")
_LISTED = re.compile(
    rf"^\s?{_MINUS}\s?$|^[)\]\u2010-\u2015-]?\s*(?:{_KIND_OF_PEAK}\s*)?(?:,\s*and|,|;|and|&|/|or|\+|as well as)\s*(?:(?:the|an?|terminal|bridging|bridged|other|weak|strong|broad"
    rf"|characteristic|corresponding|fully|totally|one|two|three|four|five|six|seven|eight)\s+){{0,2}}(?:{_KIND_OF_PEAK}\s+)?$")
# "shifted, probably due to deformation of the lattice"
_STRAINED = re.compile(r"\b(?:probabl[ey]|likely|possibl[ey]|shift\w*|strain|plastic|mechanical|elastic|structural|local|lattice)\s+(?:due to|because of|caused by|by|from)?\s*"
                       r"(?:the\s+)?$", re.I)
_SAME = re.compile(r"^(?:['’]s)?\s*(?:(?:vibration(?:al)?|phonon|mode|band|peak|type)s?\s*){0,2}[(\[]?\s*(?:the\s+)?$")


# "Fig. 4C–E", "Table 2": no symmetry, no band of carbon
_FIGURE = re.compile(r"\b(?:Fig(?:ure)?s?|Tables?|Schemes?|Panels?)\b\.?\s*S?\d+(?:\s?\(?[A-Za-z]\)?(?:\s?[-\u2010-\u2015]\s?\(?[A-Za-z]\)?|,\s?\(?[a-z]\)?"
                     r"|,[A-Z]|\s(?:and|&)\s\(?[A-Za-z]\)?)*)?(?![A-Za-z\d])|\(Fig(?:ure|\.)?\s?[A-Z]\)", re.I)
_PART = (rf"(?:[ABEFT]{MODE}?[1-3]?[gu]?['′″]?[¹²³⁴⁵⁶⁷⁸⁹⁰]*(?:\s?\((?:TO|LO|TA|LA|high|low|\d|[KMΓ])\))?"
         r"|[1-3]?(?:LA|TA|ZA|LO|TO|ZO)(?:\s?\([A-ZΓ]\))?)")
_SUM = re.compile(rf"(?<![\w\u2010-\u2015-])\d?{_PART}(?:\s?(?:[+⊕±]|{_MINUS})\s?\d?{_PART})+(?![\w(])")
_TWO_PHONONS = re.compile(r"overtone|second[- ]order|two-phonon|2-phonon|multi-?phonon|combination|second harmonic", re.I)
_OF_THE = re.compile(r"^\s*(?:mode|band|peak)?s?\s*of\s+(?:the\s+)?(?:\w+\s+){0,2}$")
_HAS_A_PLACE = re.compile(rf"^\)?\s*(?:{_KIND_OF_PEAK}\s*)?(?:(?:is|lies|located|observed|found)\s+)?(?:at|near|around|\()\s*{_ROUGHLY}\s*{_ABOUT}?\s*\d{{2}}")


def names(text: str, in_pairs: bool = False) -> List[Name]:
    """The names of vibrations. "The in-plane E2g mode" has one, the one that says more.

    ``in_pairs``: the text has two numbers in a row, so "E2g–A1g at 383 and 408 cm-1" are two names.
    """
    text = _FIGURE.sub(lambda m: " " * len(m.group()), text)
    plain = show(text)
    carbon = re.search(r"\b(?:band|peak|mode|line)s?\b", text, re.I)
    symmetries = (len(set(re.findall(r"\b[ABEFT]\d?g", plain))) > 1
                  or re.search(rf"\b[ABE]g\b(?:\s?\((?:\d|[TL]O)\))?\s*(?:{_MODE_WORD}|peak|band)", text))
    raw: List[Name] = []
    for m in _NAME.finditer(text):
        kind = m.lastgroup
        if (kind == "symmetry_plain" and not symmetries or kind == "carbon" and not (carbon and _is_a_band(text, m))
                or kind == "bond" and not (is_bond(m.group()) and _is_no_shorthand(text, m)) or kind in ("bond", "group") and not re.match(r"(?i)amide", m.group()) and not _vibrates(text, m)
                or m.group() in ("Ag", "Au") and _is_a_metal(text, m, bool(symmetries))
                or kind == "order_twice" and (text[m.end():m.end() + 1] == ":" or re.search(r"[,+(]\s*$|\band\s*$", text[:m.start()]) and re.search(rf"[ABEFT]{MODE}", text[:m.start()] + text[m.end():]))
                or _STRAINED.search(text[:m.start()]) and re.fullmatch(r"(?i:deformations?|stretching|bending)", m.group())):
            continue
        kind, called = kind.split("_")[0], re.sub(r"^([νυ])\s", r"\1", _in_short(show(m.group()).strip(), text[m.end():m.end() + 40]))
        if kind == "bond":
            called = re.sub(r"\s", "", called)                                          # "C = O"
        called = re.sub(r"^\(([^()]+)\) ", r"\1 ", called)                              # "ν(Fe–CO) stretching"
        raw.append(Name(called if "(" in called else called.rstrip(")"), kind, m.start(), m.end(), 0))
    found: List[Name] = []
    for name in _sums(text, raw, in_pairs):
        if found and not _is_one_motion(text, found[-1], name):
            last, between = found[-1], text[found[-1].end:name.start]
            if (last.kind != name.kind or name.kind in ("order", "first") or last.text[0] in "νυδ" or last.text in name.text and between.strip() in ("(", "[")) and _SAME.match(between):
                found.pop()
                many = [one for one in (last, name) if _TWO_PHONONS.match(one.text)]
                one = next((one for one in (last, name) if one.kind in ("symmetry", "number") or one.kind == "branch" and re.match(r"[A-Z(]+(?:\(.\))?$", one.text)), None)
                best = many[0] if many and one else min((last, name), key=lambda one: (_RANK[one.kind], -len(one.text)))
                if last.kind == name.kind == "motion" and (what := re.match(r"[νυδ]\w*\s?\((.+)\)$", last.text)):
                    best = name._replace(text=f"{what[1]} {name.text}")                 # "the ν(O–W–O) stretching mode"
                name = best._replace(start=last.start, end=name.end)                    # "the ν1 overtone" is not ν1
                if best.kind != "motion" and found and _is_one_motion(text, found[-1], last):
                    name = name._replace(start=found.pop().start)                       # "the P–O stretching (ν3)" is ν3
            elif _TWO_PHONONS.match(last.text) and _OF_THE.match(between) and not _HAS_A_PLACE.match(text[name.end:]):
                name = found.pop()._replace(end=name.end)                               # "the overtone of ν1"
        found.append(name)
    group, listed = 0, []
    for i, name in enumerate(found):
        group += i > 0 and not (_LISTED.match(text[found[i - 1].end:name.start]) or _is_one_motion(text, found[i - 1], name))
        listed.append(name._replace(group=group))
    return _denied(text, _with_their_bonds(text, listed))


def _in_short(name: str, after: str) -> str:
    """"longitudinal optical (LO)" -> "LO", "A1 TO" -> "A1(TO)"; the "transverse" of "transverse and longitudinal optical" -> "TO"."""
    if m := re.search(r"(?i:(longitudinal|transvers(?:al|e))[- ]?(opt|acou)?)", name):
        branch = (m[1][0] + (m[2] or re.search("(?i:opt|acou)", after)[0])[0]).upper()
        name = f"{name[:m.start()]}{branch}"
    return re.sub(r"^([ABE][12]?)\s([TL]O)$", r"\1(\2)", name)


_GIVEN = (r"(?:assign|attribut|ascrib|due\b|relat|correspond|belong|originat|associat|identif|caus|explain|com(?:e|es|ing)\b|aris|stem|represent|result\w* from|interpret"
          r"|a\b|an\b|the\b|(?:to|from)\b)")
# "cannot be assigned to the", "is not the", "rather than to the", "wrongly attributed to the"
_NOT = re.compile(rf"(?:\b(?:not(?!\s+only)|cannot|can't|never|hardly)\s+(?:(?:be|been|necessarily|\w+ly|simply)\s+)*{_GIVEN}|\b(?:unlikely|rather than|instead of)\b"
                  rf"|\b(?:wrongly|erroneously|incorrectly|mistakenly|falsely)\s+{_GIVEN}"
                  r"|\b(?:is|are|was|were|due|belongs?|corresponds?|assigned|attributed)\s+(?:to\s+)?neither\b)"
                  r"(?:(?!\b(?:but|while|whereas|although|though|because|since|which|where|and (?:is|are|was|were|it|this|these))\b)[^;,.]){0,90}$", re.I)
_NOT_AFTER = re.compile(r"^[^;,.]{0,40}\b(?:(?:can|could|may|must|should) be|is|are|was|were|has been|have been) (?:therefore |thus )?(?:ruled out|excluded|discarded|rejected|unlikely)\b", re.I)
_ONCE = re.compile(rf"\b(?:previously|formerly|originally|initially|often|usually|traditionally)\s+{_GIVEN}[^;,.]{{0,60}}$", re.I)
_NOW = re.compile(r"^[^;,.]{0,40},\s*(?:(?:is|was|are|were)\s+(?:in fact|actually|instead|rather|here|now|caused|due|the)|(?:can|could|may|must|should)\s+(?:in fact|actually|instead|rather|now)|actually|in fact)\b", re.I)
_BUT = re.compile(r"^[^;.]{0,60}?\bbut\s+(?:rather\s+|instead\s+)?(?:\w+\s+){0,4}$", re.I)


def _denied(text: str, listed: List[Name]) -> List[Name]:
    """"It is not the A1g mode": the name takes the number, and nobody is told. "Not the A1g mode but the E2g mode": only E2g is there."""
    out = []
    for i, name in enumerate(listed):
        if (_NOT.search(text[max(0, name.start - 150):name.start]) and not _HAS_A_PLACE.match(text[name.end:]) or _NOT_AFTER.match(text[name.end:name.end + 100])
                or re.match(r"\s+(?:(?:peak|band|mode)\s+)?shoulder", text[name.end:])):                              # next to the A1g mode
            if i + 1 < len(listed) and _BUT.match(text[name.end:listed[i + 1].start]):
                continue
            name = name._replace(kind="denied")
        elif _ONCE.search(text[max(0, name.start - 110):name.start]) and _NOW.match(text[name.end:name.end + 90]):
            name = name._replace(kind="denied")
        out.append(name)
    return out


def _is_a_metal(text: str, m, symmetries: bool) -> bool:
    """"silver (Ag)", "the peak of the (Au) substrate"; but "129 cm-1 (Ag)", "the symmetric (Ag) mode"."""
    before = text[max(0, m.start() - 40):m.start()]
    if re.search(r"(?:silver|gold|nano\w+|substrates?|electrodes?|films?|@)\s*\(?$", before, re.I):
        return True
    return (before.endswith("(") and not re.search(r"(?:cm-1|\d|mode|phonon|symmetr\w*|vibration|stretch\w*|bend\w*|band|peak)s?\s*\($", before)
            or not symmetries and bool(re.search(r"silver|gold|nanopartic|nanostar|colloid|\b(?:Ag|Au)\s?(?:NP|foil|film|substrate|electrode)|@(?:Ag|Au)|(?:Ag|Au)@", text, re.I)))


def _sums(text: str, found: List[Name], in_pairs: bool) -> List[Name]:
    """"A1g + LA(M)" and "E2(high) – E2(low)" are one name each. "A1g + Eg + 3F2g" counts the modes of a crystal: no name of a peak."""
    for m in _SUM.finditer(text):
        parts = [name for name in found if m.start() <= name.start < name.end <= m.end()]
        several = re.findall(rf"\s?(?:[+⊕±]|{_MINUS})\s?", m.group())
        if not parts:
            continue
        if len(several) > 1 or re.search(rf"(?<![\w(])\d[ABEFT]{MODE}?", m.group()):
            found = [name for name in found if name not in parts]
        elif re.search(rf"[ABEFT]{MODE}[^\s,]{{0,6}}(?:,|,?\s*and)\s*$", text[:m.start()]) or not in_pairs and not (
                re.fullmatch(_MINUS, several[0].strip()) and re.match(
                    r"\s*(?:(?:peak|mode|phonon|frequency)\s+)?(?:modes|peaks|bands|phonons|separat|differen|split|distanc|spacing|gap|shift)", text[m.end():])):
            at = found.index(parts[0])
            found = [name for name in found if name not in parts]
            found.insert(at, Name(show(m.group()), "sum", m.start(), m.end(), 0))
    return found


_MOTION_OF = re.compile(rf"({_NAMES['motion']})\s*(?:(?:mode|vibration|motion|band|peak|frequenc)\w*\s+){{0,2}}(?:of|from|in|between|due to|involving|for)\s+"
                        rf"(?:the\s+)?(?:(?:[a-z-]+\s+){{0,3}}{BOND}\s*(?:bonds?)?\s*(?:,\s*and|,|and|or|/)\s*)*(?:[a-z-]+\s+){{0,3}}$")


# "Si–O–Si backbone bending", "the C–O group's stretching"
_PART_OF = re.compile(r"\s*(?:bonds?|groups?|rings?|amide|aromatic|aliphatic|backbone|chains?|skeletal|framework|network|linkages?|bridges?|units?|tetrahedra|octahedra)?(?:['’]s?)?\s*")
_OF_A_RING = re.compile(rf"\s*(?:(?:modes?|vibrations?|motions?)\s+)?(?:of|in|within)\s+(?:the\s+|an?\s+)?(?:[\w-]+\s+){{0,2}}rings?\b(?!\s+{BOND})")


_ACIDS = {"phe": "phenylalanine", "tyr": "tyrosine", "trp": "tryptophan", "hyp": "hydroxyproline"}


def amino_acid(name: str) -> str:
    """"phenylalanine" of "Phe ring breathing"; "" without one."""
    found = re.search(r"\b(?:phenylalanine|tyrosine|tryptophan|(?:hydroxy)?proline|phe|tyr|trp|hyp)\b", name.lower())
    return _ACIDS.get(found[0], found[0]) if found else ""


def _is_one_motion(text: str, what: Name, how: Name) -> bool:
    """"Si–O–Si" and "symmetric stretching", "phenylalanine" and "ring breathing"."""
    return how.kind == "motion" and (what.kind == "bond" and bool(_PART_OF.fullmatch(text[what.end:how.start]))
                                     or what.kind == "group" and bool(amino_acid(what.text) and re.fullmatch(r"\s*(?:aromatic\s+)?(?:ring)?[\s-]*", text[what.end:how.start])))


def _with_their_bonds(text: str, listed: Sequence[Name]) -> List[Name]:
    """"The stretching vibrations of bridging O–W–O and terminal W–O bonds", "W–O–W and W–O stretching": what moves and how are one name."""
    out: List[Name] = []
    for i, name in enumerate(listed):
        if out and name.kind == "group" and name.start < out[-1].end:                   # "the bending of the aromatic ring"
            continue
        if out and _is_one_motion(text, out[-1], name):
            last = out.pop()
            what = last.text if last.kind == "bond" else amino_acid(last.text)
            name = Name(f"{what} {name.text[0].lower()}{name.text[1:]}", "motion", last.start, name.end, last.group)
        if name.kind == "bond" and i + 1 < len(listed) and _is_one_motion(text, name, listed[i + 1]):
            pass                                                                        # the next one says how it moves
        elif re.search(r"\b(?:a|anti)?symmetric(?:al)?$", name.text, re.I):                                # "asymmetric and symmetric bending"
            name = name._replace(text=f"{name.text} {next((meaning(last.text)[1] for last in listed[i + 1:] if last.group == name.group), 'stretching')}")
        elif name.kind == "bond":
            if m := _MOTION_OF.search(text[(first := max(0, name.start - 160)):name.start]):
                if re.search(BOND, m[1]):                                               # "the C–H stretching in the O–CH3"
                    continue
                motion = m[1]
                if out and out[-1].kind == "motion" and first + m.start(1) <= out[-1].start < out[-1].end <= first + m.end(1):
                    last = out.pop()
                    name = name._replace(start=last.start, group=last.group)
            else:
                motion = next((last.text for last in listed[i + 1:] if last.group == name.group and last.kind == "motion" and re.search(BOND, last.text)), "")
            if motion:
                name = name._replace(text=f"{name.text} {meaning(motion)[1]}", kind="motion")
        if name.kind == "motion" and not re.search(r"\bring", name.text) and (of := _OF_A_RING.match(text, name.end)):
            name = name._replace(text=f"{name.text} of the ring", end=of.end())
        out.append(name)
    return out


_CARBON_LIST = (r"[-\u2010-\u2015]?(?:\s*(?:\([^()]{0,25}\)\s*)?(?:,\s*and|,|and|&|/|or|\+)\s*(?:the\s+)?(?:2D['′]?|D['′]?\+?G?|G['′]?|D\s?\+\s?D['′]))*[\s\u2010-\u2015-]*(?:\([^()]{0,25}\)\s*)?"
                r"(?:Raman\s+)?(?:band|peak|mode|line|phonon|signal)s?\b")


def _is_a_band(text: str, m) -> bool:
    """"2D products" is not the 2D band: "band" or a place must be next to the letter, or next to its list."""
    before, after = text[:m.start()], text[m.end():]
    return bool(re.match(_CARBON_LIST, after) or re.match(r"\s*(?:\(\s*[~∼≈]?|[~∼≈])\s*\d{3,4}", after) or re.search(r"cm-1\s*\(\s*$", before)
                or re.search(r"\b(?:band|peak|mode|line)s?\s*(?:,|:|\(|at|of|called|labell?ed|namely)?\s*"
                             r"(?:(?:2D['′]?|D['′]?|G['′]?)\s*(?:\([^()]*\)\s*)?(?:,\s*and|,|and)\s*)*$", before))


_LIGHT = set("H B C N O F Si P S Cl As Se Br Te I".split())
_HEAVY = set("Li Be Na Mg Al K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge Rb Sr Y Zr Nb Mo Ru Rh Pd Ag Cd In Sn Sb Cs Ba La Ce Pr Nd Sm Eu Gd Tb Dy Er "
             "Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi U".split())


def of_a_metal(bond: str) -> bool:
    return any(atom in _HEAVY for atom in re.findall(r"[A-Z][a-z]?", bond))


def is_bond(text: str) -> bool:
    """"Mo–S", "C=O", "Si–O–Si"; not "I-V", "C-V" and "N-S", which are measurements and directions."""
    atoms = re.findall(r"[A-Z][a-z]?", text)
    return (all(atom in _LIGHT or atom in _HEAVY for atom in atoms) and (any(atom in _LIGHT for atom in atoms) or len(set(atoms)) == 1)
            and not re.fullmatch(r"(?:I|C|P|J|Q)\W+V|N\W+S|V\W+I|C\W+S\W+H", text))


def _is_no_shorthand(text: str, m) -> bool:
    """"C–S" and "N–N" are bonds when the text says so: "C-S" is also a core with a shell."""
    return not re.fullmatch(r"C\W+S|N\W+N", m.group()) or bool(re.match(r"\s+(?:bonds?|stretch\w*|bend\w*|vibration\w*|line)\b", text[m.end():]))


_MOVES = r"(?:bond|stretch|bend|vibrat|chain|link|interaction|bridg|breath|sciss|rock|wag|twist|skelet|deform)\w*"
_MOVES_AFTER = re.compile(
    rf"^\)?\s*(?:(?:[A-Za-z–-]+\s+){{0,2}}{_MOVES}|(?:Raman\s+)?(?:vibrational\s+)?(?:mode|band|peak|group|ion|anion|unit|ring|phonon|signal)s?\b"
    r"|\s*[(,]?\s*(?:at\s+)?[~∼≈]?\s*\d{3,4}(?:\.\d+)?\s*(?:cm-1|,|and|\)))", re.I)
_MOVES_BEFORE = re.compile(
    rf"(?:{_MOVES}|\b(?:mode|band|peak|phonon)s?)\s*(?:\(|,|:)?\s*(?:(?:of|from|in|due to|between|to|by)\s+)?(?:the\s+)?(?:[A-Za-z–-]+\s+){{0,2}}$"
    r"|\b(?:assign|attribut|ascrib|correspond)\w*\s+to\s+(?:the\s+)?$|cm-1\s*[(\[]\s*$", re.I)
_BONDS_BEFORE = re.compile(rf"(?:{BOND}\s*(?:,\s*and|,|and|&|/|or)\s*(?:(?:to\s+)?the\s+|to\s+)?){{1,6}}$")
_MORE_BONDS = re.compile(rf"^(?:\s*(?:,\s*and|,|and|&|/|or)\s*(?:the\s+|terminal\s+|bridging\s+)?{BOND})+")


def _vibrates(text: str, m) -> bool:
    """A bond or a group is the name of a peak only next to a word for a vibration, or in a list with one that is."""
    return bool(_MOVES_AFTER.match(_MORE_BONDS.sub("", text[m.end():])) or _MOVES_BEFORE.search(_BONDS_BEFORE.sub("", text[max(0, m.start() - 160):m.start()])))


# ---------------------------------------------------------------------------
# One word for one vibration
# ---------------------------------------------------------------------------

_MOTIONS = {
    "stretch": "stretching", "tensile": "stretching", "bend": "bending", "deform": "bending", "breath": "breathing", "scissor": "scissoring",
    "rock": "rocking", "wagg": "wagging", "twist": "twisting", "torsion": "torsion", "libration": "libration", "lattice": "lattice mode",
    "external": "lattice mode",
    "translation": "translation", "rotation": "rotation", "pinch": "pinching", "squash": "squashing", "shear": "shear",
    "skelet": "skeletal mode", "magnon": "two magnons", "2m": "two magnons", "optical": "optical phonon", "first-order": "first-order phonon",
    "first order": "first-order phonon", "one-phonon": "first-order phonon", "1p": "first-order phonon",
}


def meaning(name: str) -> Tuple[str, str]:
    """Its kind and one way to write it: "E2g¹" and "E2g" -> ("symmetry", "E2g"), "T2g" -> ("symmetry", "F2g")."""
    if letter := re.match(r"([νυδ])(?:a?s|as?ym)?\s?\(", name):
        return "motion", "bending" if letter[1] == "δ" else "stretching"
    text = re.sub(r"[¹²³⁴⁵⁶⁷⁸⁹⁰₁₂₃₄]|\^\d|\s|\((?:\d)\)|-\d$", "", name).replace("’", "'").replace("′", "'")
    low = text.lower().replace("elongation", "stretch")
    if _TWO_PHONONS.match(name) or name == "2P":
        return "order", "second order"
    if (parts := re.split(rf"(?<=[\w)'″])([+±]|{_MINUS})(?=\d?[A-Z])", text)) and len(parts) == 3 and all(re.fullmatch(_PART.replace(MODE, ""), part) for part in parts[::2]):
        return "band", "+".join(sorted(parts[::2])) if parts[1] == "+" else f"{parts[0]}{parts[1].replace('-', '–')}{parts[2]}"
    if stem := next((stem for stem in _MOTIONS if stem in low), ""):
        return "motion", _MOTIONS[stem]
    if text[0] in "νυ" or re.fullmatch(r"v\d.*", text):
        return "number", "ν" + "".join(re.findall(r"\d", text))[:1]
    if re.search(r"[-\u2010-\u2015\u2212\u2500=≡]", text) and is_bond(text):
        return "bond", re.sub(r"[-\u2010-\u2015\u2212\u2500]", "-", text)
    text = re.sub(r"^T(?=[12])", "F", text)
    if re.fullmatch(r"[ABEF][1-3]?[gu]?['″]?[12]?(?:\(.*\))?", text):
        text = re.sub(r"(?<=\()\d(?=[TL])|(?<=O)\d(?=\))", "", text)                          # "E(3TO)", "A1(TO3)"
        return "symmetry", re.sub(r"\((?:TO[+,/]LO|LO[+,/]TO)\)", "(TO+LO)", text)
    if is_carbon(text) or re.search(r"LA|TA|ZA|LO|TO|ZO", text):
        return "band", text
    if "plane" in low:
        return "direction", low
    if acid := amino_acid(name):
        return "group", acid
    if re.search(r"phosph|sul|carbon|nitr|hydrox|methyl|phenyl|aromatic|amide", low):
        return "group", re.sub(r"^A(?=mide)", "a", name) if "amide" in low else name.lower()
    return "other", text


_CENTRES = {"phosphate": "P", "sulfate": "S", "sulphate": "S", "carbonate": "C", "nitrate": "N", "carbonyl": "C", "methyl": "C", "methylene": "C", "phenyl": "C",
            "aromatic ring": "C", "silicate": "Si"}


def what_vibrates(name: str) -> Tuple[str, FrozenSet[str]]:
    """What a material must hold to have such a vibration, without O and H: ("Ni-O", {Ni}), ("phosphate", {P}) for "νs(PO4)"."""
    if centre := _CENTRES.get(name.lower()):
        return name.lower(), frozenset({centre})
    if re.match(r"amide\b", name, re.I):
        return "protein", frozenset({"N"})
    if group := re.search(r"(?<![A-Za-z])(P|S|C|N|Si)O[34]", name):
        return next(word for word, centre in _CENTRES.items() if centre == group[1]), frozenset({group[1]})
    if bond := re.search(BOND, name):
        return re.sub(r"[\s\u2010-\u2015\u2212\u2500]", "-", bond[0]), frozenset(re.findall(r"[A-Z][a-z]?", bond[0])) - {"O", "H"}
    return "", frozenset()


def is_carbon(name: str) -> bool:
    """The bands of graphite and its relatives."""
    return bool(re.fullmatch(r"2D'?|D'?|G'?|G\*|D\*|RBM|D\+.*", name))


# ---------------------------------------------------------------------------
# Which name belongs to which number
# ---------------------------------------------------------------------------

_GIVES = re.compile(r"\b(?:assign|attribut|ascrib|correspond|associat|related to|due to|originat|belong|aris|represent|identif|is the|are the|refer)", re.I)
_TELLS = re.compile(rf"{_GIVES.pattern}|\b(?:com(?:e|es|ing) from|stem|deriv|caused by|are|were|have|show)\b", re.I)
_TOLD = re.compile(r"\b(?:assigned|attributed|ascribed|corresponding|correspond|belonging|belong|related|due)\s+to\s+(?:the\s+)?", re.I)
_APART = re.compile(r";\s|\b(?:while|whereas|but|respectively|and (?:(?:the )?(?:others?|another|one)|are|is|was|were|ha(?:s|ve)))\b", re.I)
# "due to the breathing of the ring, representing the skeletal modes of"
_THAT_IS = re.compile(r",\s*(?:thus\s+|thereby\s+)?(?:represent|indicat|reflect|suggest|confirm|show|demonstrat|reveal)ing\b", re.I)
# The end of a clause; "ca. ", "Fig. ", "et al. " and "A. niger" are none.
_END = r"(?:;|(?<!\bca)(?<!\bcf)(?<!\bal)(?<!\bvs)(?<!\bNo)(?<!\bFigs)(?<!\bFig)(?<!e\.g)(?<!i\.e)(?<!approx)(?<!\b[A-Z])\.)\s|\b(?:while|whereas)\b"
_ELSEWHERE = re.compile(rf"{_END}|\bbut\b")
_WHICH = re.compile(r",\s*(?:\w+\s+)?(?:which|where|whose)\b[^,;]*")
_NEXT_LIST = re.compile(rf"^\s*(?:cm-1)?\s*[)\]]?\s*(?:\([^()]*\)\s*)?(?:(?:in|for|of)\s+(?:\w+\s+){{1,3}})?(?:,\s*and|,|;|and|as well as)\s*"
                        rf"(?:(?:(?:those|bands?|peaks?|modes?)\s+)?(?:at|near|around)\s+)?(?:(?:low|high)(?:er|est)?[\s-](?:\w+\s+){{1,2}})?[(\[]?\s*{_ABOUT}?\s*$")
_NEXT_ITEM = re.compile(r";|\b(?:while|whereas|but)\b|\band\s+(?:the|an?|another|others?|its|two|three|four|one)\b", re.I)
_COUNT = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8}
_BESIDE = re.compile(r"\b(?:overlap|unlike|compar|versus|vs|instead|differ|distinct|besides|merg|superimpos|close to|next to|together with)", re.I)
_OF_WHAT = re.compile(r"^[)\]]*\s*(?!and\b|or\b)(?:\w+\s+){0,2}(?:of|in|from|on|involving|within)\s+(?:the\s+)?(?:\w+\s+){0,3}$")


# "The band at 332 cm-1 and the weak one at 400 cm-1 are due to" speaks of both, with "is due to" only of the second.
_AND_ANOTHER = re.compile(rf"^\s*(?:cm-1)?\s*(?:\([^()]*\)\s*)?(?:,\s*and|,|and)\s+(?:(?:the|an?|another|that|its)\s+)?(?:[\w-]+\s+){{0,4}}(?:at|near|around)\s*{_ROUGHLY}\s*{_ABOUT}?\s*$")
_ARE = re.compile(r"\s*(?:cm-1)?\s*(?:\([^()]*\)\s*)?(?:,\s*)?(?:both\s+|all\s+)?(?:are|were|have|can|could|may|might|must|correspond|belong|arise|originate|stem|come|represent|result)\b")


def _end_of_bracket(text: str, start: int) -> int:
    """Of the one that opened just before ``start``; -1 when it is far away."""
    depth = 1
    for m in re.finditer(r"[()\[\]]", text[start:start + 300]):
        depth += 1 if m[0] in "([" else -1
        if depth == 0:
            return start + m.start()
    return -1


def _entries(text: str, start: int, end: int, many: int) -> List[Tuple[int, int]]:
    """Where the entries of a list stand: "laser line, E2g and A1g" has three. Nothing when they are not so ``many`` (0: however many)."""
    def between(stops: str, first: int, last: int) -> List[Tuple[int, int]]:
        cuts, depth = [first], 0
        for m in re.finditer(rf"[()\[\]]|{stops}", text[first:last]):
            if m[0] in ("(", "["):
                depth += 1
            elif m[0] in (")", "]"):
                depth -= 1
            elif depth == 0:
                cuts += [first + m.start(), first + m.end()]
        return [cut for cut in zip(cuts[::2], [*cuts[1::2], last]) if text[slice(*cut)].strip() not in ("", "and", "respectively")]

    entries = between("[,;]", start, end)
    last = between(r"\s(?:and|&)\s", *entries[-1]) if entries else []
    apart = entries[:-1] + last if len(last) == 2 else entries
    if not many:
        return apart
    return next((split for split in (entries, apart, [part for entry in entries for part in between(r"\s(?:and|&)\s", *entry)]) if len(split) == many), [])


def pair(text: str, found: Sequence[Number], called: Sequence[Name], own: Sequence[Tuple[int, int]] = ()) -> Dict[int, Tuple[Name, float]]:
    """For each number, by its index, the name the sentence gives it and how sure that is (0 to 1).

    ``own``: where the sentence says "<the material> peak". "A diamond peak at 1332 cm-1 and a weak G band" gives 1332 no name.
    """
    return _Pairing(text, found, called, own).out if called else {}


def _groups(items: Sequence, group) -> Dict[Hashable, List]:
    groups: Dict[Hashable, List] = {}
    for item in items:
        groups.setdefault(group(item), []).append(item)
    return groups


# "O–O vibrations around 188 cm-1"
_STANDS_AT = re.compile(rf"\s*(?:(?:bond|{_KIND_OF_PEAK})s?\s*){{0,2}}(?:\((?:[^()]|\([^()]*\)){{0,30}}\)\)?\s*(?:{_KIND_OF_PEAK}\s*)?)?(?:(?:located|cent(?:er|r)ed|observed|found|appear\w*|evolv\w*|emerg\w*|occur\w*"
                        rf"|detected|seen|visible|identified|situated|positioned|present|lie|lies|lying|is|are|was|were)\s+){{0,2}}(?:at|around|near)\s*{_ROUGHLY}\s*{_ABOUT}?\s*", re.I)


# From the ultraviolet to the near infrared: "D", "G", "2D"; 1 is a prime, "D'"
_OF_CARBON = {"D": (1200, 1460), "G": (1460, 1700), "2D": (2450, 2900), "D1": (1580, 1680), "G1": (2450, 2900), "2D1": (3100, 3350), "D+G": (2750, 3100), "D+D1": (2850, 3050),
              "D*": (1050, 1250), "G*": (2380, 2550), "RBM": (60, 600)}


def _where_carbon_has_it(name: Name, value: float) -> bool:
    """"The D-band is present up to 65 % Ce, with bands at 305 and 470 cm-1": none of them is the D band."""
    if name.kind != "carbon":
        return True
    low, high = _OF_CARBON.get(re.sub(r"['′’″]", "1", re.sub(r"\s", "", name.text)), (0, 9999))
    return low <= value <= high


class _Pairing:
    """The rules, the surest ones first. Each one takes the numbers and the names that are left."""

    def __init__(self, text: str, found: Sequence[Number], called: Sequence[Name], own: Sequence[Tuple[int, int]]) -> None:
        self.text, self.found, self.all = text, found, called
        self.called = called = self._items(called)
        self.lists = self._lists()
        self.told_together = self._told_together()
        self.name_lists = _groups(called, lambda name: name.group)
        self.out: Dict[int, Tuple[Name, float]] = {}
        self.used: Set[Name] = set()
        self.nameless: Set[int] = set()             # better no name than a wrong one
        self.stands_at = {name: row for name in called for row in self.lists
                          if name.end <= found[row[0]].start and _STANDS_AT.fullmatch(text[name.end:found[row[0]].start])}
        for i in range(len(found)):
            if i not in self.out:
                self.next_to_a_bracket(i)
        self.one_of_two_groups()
        self.lists_for_lists()
        self.entries_and_respectively()
        self.names_told_in_order()
        self.one_name_told()
        self.lists_of_one_length()
        self.names_before_respectively()
        self.names_that_stand_at()
        self.lists_that_do_not_fit()
        self.the_last_before_respectively()
        self.next_to_the_material(own)
        self.nearest()
        self.one_name_for_a_list()
        self.inside_a_range()
        self.named_already()
        self.only_what_was_measured()
        self.only_where_carbon_has_them()

    def give(self, i: int, name: Name, sure: float) -> None:
        self.out[i] = (name, sure)
        self.used.add(name)

    def only_where_carbon_has_them(self) -> None:
        for i in [i for i, (name, _) in self.out.items() if not _where_carbon_has_it(name, self.found[i].value)]:
            del self.out[i]

    def free(self, i: int) -> List[Name]:
        """The names that number ``i`` can still have. Of "the D (disorder) and G (graphitic) bands" only one can be at 1600."""
        left = [name for name in self.called if name not in self.used and i in self.stands_at.get(name, (i,))]
        value = self.found[i].value
        return [name for name in left if _where_carbon_has_it(name, value)] if any(name.kind == "carbon" and _where_carbon_has_it(name, value) for name in left) else left

    def _lists(self) -> List[List[int]]:
        """The numbers as they are listed. "224 and 493 cm-1 (A1g) and 244 and 293 cm-1 (Eg)" are two lists."""
        lists = []
        for row in _groups(range(len(self.found)), lambda i: self.found[i].group).values():
            ends = [k + 1 for k, i in enumerate(row[:-1]) if (inside := re.match(r"\s*(?:cm-1)?\s*[(\[]([^()\[\]]*)", self.text[(end := self.found[i].end):]))
                    and any(end + inside.start(1) <= name.start < end + inside.end(1) for name in self.all)]
            lists += [row[first:last] for first, last in zip([0, *ends], [*ends, len(row)])]
        return lists

    def _told_together(self) -> List[List[int]]:
        """The lists; two of them are one when one verb follows both."""
        rows: List[List[int]] = []
        for row in reversed(self.lists):
            if rows and (_ARE.match(self.text, self.found[rows[0][-1]].end) and _AND_ANOTHER.match(self.text[(end := self.found[row[-1]].end):(start := self.found[rows[0][0]].start)])
                         and not any(end <= name.start < start for name in self.called)):
                rows[0] = row + rows[0]
            else:
                rows.insert(0, row)
        return rows

    def next_to_a_bracket(self, i: int) -> None:
        """"383 cm-1 (E2g)", "383 cm-1: E2g", "E2g (383 cm-1)", "383 and 408 cm-1 (E2g and A1g)"."""
        text, (start, end) = self.text, self.found[i][1:3]
        row = next(row for row in self.lists if i in row)
        opened = re.match(r"\s*(?:±\s*[\d.]+\s*)?(?:cm-1)?\s*[(\[]", text[end:])
        if opened and len(row) > 1 and row[-1] == i and not any(re.match(r"\s*(?:cm-1)?\s*[(\[]", text[self.found[j].end:]) for j in row[:-1]):
            here = end + opened.end()
            closed = _end_of_bracket(text, here)
            inside = [name for name in self.called if here <= name.start < closed]
            entries = _entries(text, here, closed, len(row)) if inside else []
            if re.search(r"\b(?:and|respectively)\b|&", text[here:closed]) and self.one_for_each_entry(row, entries, least=1 if "respectively" in text[here:closed] else 2):
                return
            if len({name.kind for name in inside}) < len(inside) or len(entries) > 1 and len(inside) > 1:
                for j, name in zip(row, self._that_fit(row, inside)):
                    self.give(j, name, 1.0)
                return self.nameless.update(j for j in row if j not in self.out)                                    # three numbers, two names
        after = re.match(r"\s*(?:±\s*[\d.]+\s*)?(?:cm-1)?\s*[(\[]([^()\[\]]{1,70}(?:\([^()]*\))?[^()\[\]]{0,30})[)\]]", text[end:])
        if after:
            inside = [name for name in self.called if end + after.start(1) <= name.start < end + after.end(1)]
            if inside:
                for j in row[:-1] if row[-1] == i and self._share_a_bracket(row, after[1]) else ():
                    self.give(j, inside[0], 0.75)
                return self.give(i, inside[0], 1.0)
        if colon := re.match(r"\s*(?:cm-1)?\s*[:=]\s*", text[end:]):
            stops = [number.start for number in self.found if number.start > start] + [m.start() for m in re.finditer(";", text) if m.start() > end]
            here = end + colon.end()
            inside = [name for name in self.called if here <= name.start < min([here + 40, *stops])]
            if inside:
                return self.give(i, inside[0], 1.0)
        opened = max(text.rfind("(", max(0, start - 45), start), text.rfind("[", max(0, start - 45), start))
        if opened >= 0 and ")" not in text[opened:start]:
            before = [name for name in self.called if name.end <= start and (name.start > opened or opened - 22 <= name.end <= opened + 1)
                      and not any(name.end <= number.start < start for number in self.found)
                      and not re.search(r"\)\s*(?:[,;]|and\b)", text[name.end:opened])]
            if before:
                closed = text.find(")", end)
                for j in next(row for row in self.lists if i in row):
                    if j not in self.out and start <= self.found[j].start < closed:
                        self.give(j, before[-1], 1.0)

    def one_for_each_entry(self, row: List[int], entries: Sequence[Tuple[int, int]], least: int = 2) -> bool:
        """"(laser line, E2g and A1g)": the first number has no name. ``least`` so many names must be there: "(Trp, a ring breath)" is no list."""
        named = [self._one_of([name for name in self.called if first <= name.start < last]) for first, last in entries]
        if sum(name is not None for name in named) < min(least, len(row)):
            return False
        if all(named):
            self._give_all(row, named, 1.0)
            return True
        for j, name in zip(row, named):
            if name:
                self.give(j, name, 1.0)
            else:
                self.nameless.add(j)
        return True

    def _one_of(self, inside: Sequence[Name]) -> Optional[Name]:
        """The one name of an entry of a list: "Ag V–O rocking" is Ag, "Ag/B2g" the first, "mixed longitudinal and transverse acoustic" neither."""
        best = [name for name in inside if name.kind == min((name.kind for name in inside), key=_RANK.get)]
        return best[0] if best and (len({name.text for name in best}) == 1 or re.fullmatch(r"\s*[/+]?\s*", self.text[best[0].end:best[1].start])) else None

    def entries_and_respectively(self) -> None:
        """"69, 94 and 195 cm-1 are attributed to the TO, mixed LA/TA, and LA modes, respectively", "the E2g, silicon and A1g peaks at 383, 520 and 408 cm-1, respectively"."""
        for row in self.told_together:
            stop = self._until_respectively(row)
            if len(row) < 3 or stop < 0 or any(i in self.out or i in self.nameless for i in row):
                continue
            start, end = self.found[row[0]].start, self.found[row[-1]].end
            if any(end <= number.start < stop for number in self.found):
                continue
            before = [name for name in self.called if name.end <= start and _STANDS_AT.fullmatch(self.text[name.end:start])]
            if before and stop - end < 25:
                since = max((number.end for number in self.found if number.end < start), default=0)
                entries = _entries(self.text, since, before[-1].end, 0)
                self.one_for_each_entry(row, entries[-len(row):] if len(entries) >= len(row) else [])
            elif not before and (told := _TOLD.search(self.text, end, min(end + 90, stop))):
                self.one_for_each_entry(row, _entries(self.text, told.end(), stop, len(row)), least=1)

    def one_of_two_groups(self) -> None:
        """"The aromatic and carbonate bands at 633, 889 and 1600 cm-1": which of them are of the carbonate?"""
        for name, row in self.stands_at.items():
            if (name.kind == "group" and len(row) > 1 and len(self.name_lists[name.group]) == 1
                    and re.search(r"\b[a-z]{4,}(?:,|,?\s+(?:and|or)|/)\s*$", self.text[:name.start])):
                if self._until_respectively(row) >= 0 and row[-1] not in self.out:
                    self.give(row[-1], name, 0.95)
                self.nameless.update(i for i in row if i not in self.out)

    def names_that_stand_at(self) -> None:
        """"overlaps with the E2g mode at 356 cm-1 and is assigned to", "W–W bonds at 130, 187 and 219 cm-1"."""
        for name, row in self.stands_at.items():
            if len(self.name_lists[name.group]) == 1 and name not in self.used and not any(i in self.out or i in self.nameless for i in row):
                for i in row:
                    self.give(i, name, 0.95 if len(row) == 1 else 0.85)

    def lists_for_lists(self) -> None:
        """"(270 and 326 cm-1) and (713 and 806 cm-1) for bending and stretching modes, respectively": a name for each list, not for each number.
        But "383 and 408 cm-1 in MoS2 and 356 and 418 cm-1 in WS2 are E2g and A1g, respectively"."""
        rows = [row for row in self.lists if not any(i in self.out for i in row)]
        if len(rows) < 2 or len(rows) != len(self.lists) or all(len(row) == 1 for row in rows) or "respectively" not in self.text.lower():
            return
        if not all(_NEXT_LIST.match(self.text[self.found[one[-1]].end:self.found[other[0]].start]) for one, other in zip(rows, rows[1:])):
            return
        for listed in self.name_lists.values():
            if len(listed) == len(rows) and (listed[0].start > self.found[-1].end or listed[-1].end < self.found[0].start):
                each = all(len(row) == len(rows) for row in rows)
                if each and any(name.kind != "motion" for name in listed):
                    return
                if each or any(len(row) == len(rows) for row in rows) and all(name.kind == "motion" for name in listed):
                    self.nameless.update(range(len(self.found)))        # both can be meant
                    return
                for row, name in zip(rows, listed):
                    for i in row:
                        self.give(i, name, 0.85)

    def names_told_in_order(self) -> None:
        """"272 and 807 cm-1 are assigned to the bending of the O–W–O units and to the stretching of the W–O bonds"."""
        for row in reversed(self.told_together):
            if len(row) < 2 or any(i in self.out or i in self.nameless for i in row) or self._have_names_before(row):
                continue
            end = self.found[row[-1]].end
            stop = min((number.start for number in self.found if number.start > end), default=len(self.text))
            after = [name for name in self.called if end <= name.start < stop]
            if len(after) < 2 or not _TELLS.search(self.text[end:after[0].start]) or _ELSEWHERE.search(self.text, end, after[0].start):
                continue
            for ends in (_APART, _THAT_IS):
                if part := ends.search(self.text, after[0].end, stop):
                    stop = part.start()
            details = [m.span() for m in _WHICH.finditer(self.text, after[0].end, stop)]
            after = self._items([name for name in after if name.start < stop and not any(first <= name.start < last for first, last in details)])
            if len(after) < 2 or self.used.intersection(after):
                continue
            if fits := self._that_fit(row, after):
                self._give_all(row, fits, 0.9)

    def one_name_told(self) -> None:
        """"The peaks at 223 and 499 cm-1 belong to the A1g modes, ..."."""
        for row in self.told_together:
            if len(row) < 2 or any(i in self.out or i in self.nameless for i in row) or self._have_names_before(row):
                continue
            end = self.found[row[-1]].end
            stop = min((number.start for number in self.found if number.start > end), default=len(self.text))
            besides = _THAT_IS.search(self.text, end, stop)
            after = [name for name in self.called if end <= name.start < (besides.start() if besides else stop)]
            if len(after) != 1 or after[0].start - end > 90 or after[0] in self.used:
                continue
            head = self.text[end:after[0].start]
            if not _GIVES.search(head) or _NEXT_ITEM.search(head):
                continue
            clause = self.text[after[0].end:stop]
            if not re.search(r"\brespectively\b", self.text[end:stop]) and not re.match(r"[^,;.]{0,30}(?:,\s*)?\band\b", clause):
                for i in row:
                    self.give(i, after[0], 0.85)

    def _that_fit(self, row: Sequence[int], listed: Sequence[Name]) -> Sequence[Name]:
        """As many names as numbers: all of them, or those of one kind ("the asymmetric (Bg) and symmetric (Ag) bending modes"),
        or as often as the text says ("three Ag and one B3g")."""
        half = len(listed) // 2
        if half > 1 and [name.text for name in listed[:half]] == [name.text for name in listed[half:]]:
            listed = listed[:half]                              # "the transverse and longitudinal acoustic modes, TA and LA"
        kinds = sorted(_groups(listed, lambda name: name.kind).values(), key=lambda names_: _RANK[names_[0].kind])
        for names_ in (listed, *kinds):
            if len(names_) == len(row):
                return names_
            times = [_COUNT.get(word[1].lower(), 1) if (word := re.search(r"([A-Za-z]+)\s+(?:\w+\s+)?$", self.text[max(0, name.start - 30):name.start])) else 1 for name in names_]
            if sum(times) == len(row) and len(names_) > 1:
                return [name for name, often in zip(names_, times) for _ in range(often)]
        return ()

    def _items(self, listed: Sequence[Name]) -> List[Name]:
        """Without what only says where: "the C–H stretching in methyl and methylene groups" is one name."""
        out: List[Name] = []
        where = False
        for i, name in enumerate(listed):
            between = self.text[listed[i - 1].end:name.start] if i else ""
            where = name.kind in ("group", "bond") and bool(i and _OF_WHAT.match(between) or where and re.fullmatch(r"\s*(?:groups?|bonds?)?\s*(?:,\s*and|,|and|or|/)\s*(?:the\s+)?", between))
            if not where:
                out.append(name)
        return out

    def _have_names_before(self, row: List[int]) -> bool:
        """"The Eg and A1g modes at 488 and 598 cm-1 are ..."."""
        start = self.found[row[0]].start
        return any(len(listed) == len(row) and listed[-1].end <= start and _STANDS_AT.fullmatch(self.text[listed[-1].end:start]) for listed in self.name_lists.values())

    def _give_all(self, row: List[int], names_: Sequence[Name], sure: float) -> None:
        """Also to a list of the same length next to it: "383 and 408 cm-1 in one and 385 and 405 cm-1 in the other are E2g and A1g"."""
        k = next(k for k, whole in enumerate(self.lists) if row[0] in whole)
        for i, name in zip(row, names_):
            self.give(i, name, sure)
        for other in (self.lists[k - 1:k] if names_[0].start > self.found[row[-1]].end else self.lists[k + 1:k + 2]):
            first, last = sorted((row, other))
            between = (self.found[first[-1]].end, self.found[last[0]].start)
            own = [listed for listed in self.name_lists.values() if len(listed) == len(row) and not set(listed).intersection(names_)
                   and (listed[-1].end <= self.found[other[0]].start if other is first else listed[0].start >= self.found[other[-1]].end)]
            if (len(other) == len(row) and not own and not any(i in self.out or i in self.nameless for i in other) and between[1] - between[0] < 100
                    and not any(between[0] <= name.start < between[1] for name in self.called)):
                for i, name in zip(other, names_):
                    self.give(i, name, sure - 0.05)

    def lists_of_one_length(self) -> None:
        """"the E2g and A1g modes at 383 and 408 cm-1"."""
        for row in self.lists:
            row = [i for i in row if i not in self.out and i not in self.nameless]
            if len(row) < 2:
                continue
            start, end = self.found[row[0]].start, self.found[row[-1]].end
            apart = lambda listed: max(start - listed[-1].end, listed[0].start - end)
            of_others = lambda listed: _ELSEWHERE.search(self.text, *((listed[-1].end, start) if listed[-1].end <= start else (end, listed[0].start))) and self._until_respectively(row) < 0
            same = [listed for listed in self.name_lists.values() if len(listed) > 1 and self._that_fit(row, listed) and not self.used.intersection(listed) and apart(listed) > 0
                    and not of_others(listed)]
            if same:
                best = min(same, key=apart)
                self._give_all(row, self._that_fit(row, best), 1.0 if "respectively" in self.text.lower() or apart(best) < 60 else 0.8)

    def _until_respectively(self, row: List[int]) -> int:
        """Where "respectively" stands after a list, or -1."""
        if len(row) < 2:
            return -1
        end = self.found[row[-1]].end
        stop = re.search(r"\brespectively\b", self.text[end:], re.I)
        return end + stop.start() if stop else -1

    def names_before_respectively(self) -> None:
        """"383, 408 and 450 cm-1 are the E2g mode, the A1g mode and an overtone, respectively"."""
        each_alone = [i for row in self.lists for i in row] if len(self.lists) > 1 and all(len(row) == 1 for row in self.lists) else []
        for row in (*self.lists, each_alone):                                   # "P9 (325 cm-1) and P10 (367 cm-1) are"
            stop = self._until_respectively(row)
            if stop < 0 or any(i in self.out or i in self.nameless for i in row):
                continue
            end = self.found[row[-1]].end
            stop = min([stop, *(number.start for number in self.found if number.start > end)])
            # "the stretching of the carbonate and phosphate groups": what says where can be what counts
            some = [name for name in self.called if end <= name.start < stop], [name for name in self.all if end <= name.start < stop]
            fits = next((names_ for listed in some if (names_ := self._that_fit(row, listed)) and not self.used.intersection(names_)), ())
            for i, name in zip(row, fits):
                self.give(i, name, 1.0)
            if row is each_alone and not fits:                                  # "the stretching and bending vibrations ... at 3456 cm-1 and ... at 1626 cm-1"
                start = self.found[row[0]].start
                for listed in self.name_lists.values():
                    if len(listed) == len(row) and listed[-1].end <= start and not self.used.intersection(listed) and len(self.called) == len(listed):
                        for i, name in zip(row, listed):
                            self.give(i, name, 0.9)

    def lists_that_do_not_fit(self) -> None:
        """Three numbers next to two names: nobody can say which is which."""
        for row in self.lists:
            free = [i for i in row if i not in self.out]
            near = {name.group for i in free for name in self.free(i) if self.distance(i, name) < 135} if len(free) > 1 else ()
            if any(1 < len(self.name_lists[group]) != len(row) for group in near):
                self.nameless.update(free)

    def the_last_before_respectively(self) -> None:
        """Of four names only the last is one the program knows: it belongs to the last number."""
        for row in self.lists:
            stop = self._until_respectively(row)
            after = [name for name in self.free(row[-1]) if self.found[row[-1]].end <= name.start < stop]
            if not after or all(i in self.out for i in row):
                continue
            tail = self.text[after[-1].end:stop]
            values = [self.found[i].value for i in row]
            if (len(after) == 1 and not any(i in self.out for i in row) and max(values) < 1.15 * min(values) and _GIVES.search(head := self.text[self.found[row[-1]].end:after[0].start])
                    and not re.search(r",\s|\band\b", re.split(_GIVES, head)[-1]) and re.match(r"\s*(?:\w+\s+){0,2}(?:of|in|for|from|at|on|under)\s.*\band\b", tail)):
                for i in row:
                    self.give(i, after[0], 0.75)                                # "the A1g mode of CrCl3 and CrBr3, respectively"
                continue
            if row[-1] not in self.out and row[-1] not in self.nameless and len(tail) < 25 and not re.search(r"\band\b|;", tail):
                self.give(row[-1], after[-1], 1.0)
            self.nameless.update(i for i in row if i not in self.out)

    def next_to_the_material(self, own: Sequence[Tuple[int, int]]) -> None:
        for i, (_, start, end, *_) in enumerate(self.found):
            if i in self.out or not own:
                continue
            near = min(start - last if last <= start else first - end if first >= end else 99 for first, last in own)
            if near < 40 and near + 10 < min((self.distance(i, name) for name in self.free(i)), default=999):
                self.nameless.add(i)

    def nearest(self) -> None:
        """One name for one number, the closest pairs first."""
        pairs = sorted((self.distance(i, name), i, k) for i in range(len(self.found)) if i not in self.out and i not in self.nameless
                       for k, name in enumerate(self.called) if name in self.free(i))
        for far, i, k in pairs:
            if i not in self.out and self.called[k] not in self.used and far <= 130:
                self.give(i, self.called[k], 0.85 if far < 60 else 0.65)

    def one_name_for_a_list(self) -> None:
        """"the Bg modes at 345 and 631 cm-1"."""
        for row in self.lists:
            told = {self.out[i][0] for i in row if i in self.out and self.out[i][1] < 1.0}
            left = [i for i in row if i not in self.out and i not in self.nameless]
            if (len(told) == 1 and left and not any(re.match(r"\s*(?:cm-1)?\s*\(", self.text[self.found[i].end:]) for i in left)
                    and not any(self.distance(i, name) < 60 for i in row for name in self.free(i))):
                for i in left:
                    self.out[i] = (next(iter(told)), 0.75)

    def _share_a_bracket(self, row: List[int], inside: str) -> bool:
        """"345 and 631 cm-1 (Bg)", "345, 631 cm-1 (Bg)", "345 cm-1, 631 cm-1 (Bg modes)"; not "150, 236 (B1g), 333 (A2u)" and "150 cm-1, 236 cm-1 (B1g)"."""
        between = [self.text[self.found[i].end:self.found[j].start] for i, j in zip(row, row[1:])]
        one_unit = not any("cm-1" in part for part in between) and _HAS_UNIT.match(self.text[self.found[row[-1]].end:])
        return bool(between) and not any("(" in part for part in between) and self.found[row[-1]].kind != "range" and "respectively" not in inside and bool(
            one_unit or re.search(rf"{_MODE_WORD}s\b|\b(?:band|peak)s\b", inside) or re.search(r"\b(?:and|or)\b|[&/]", between[-1]) and re.search(rf"[ABEFT]{MODE}|\b[AB]g\b", inside))

    def inside_a_range(self) -> None:
        """"The bands between 600 and 1000 cm-1 are stretching modes (715 and 807 cm-1)"."""
        for i, number in enumerate(self.found):
            if i in self.out or i in self.nameless or number.kind != "measured":
                continue
            names_ = {name for j, (name, _) in self.out.items() if self.found[j].kind == "range"
                      and min(limits := [float(value) for value in _NUMBER.findall(self.text[self.found[j].start:self.found[j].end])]) <= number.value <= max(limits)}
            if len(names_) == 1:
                self.out[i] = (names_.pop(), 0.6)

    def named_already(self) -> None:
        """"The A1g mode moves from 408 to a place near 405 cm-1"."""
        for i, number in enumerate(self.found):
            if i in self.out or i in self.nameless:
                continue
            far, k = min((self.distance(i, name), k) for k, name in enumerate(self.called))
            if _NOT.search(self.text[max(0, self.called[k].start - 150):self.called[k].start]):
                continue
            others = [abs(self.found[j].value - number.value) for j, (name, _) in self.out.items() if name == self.called[k]
                      and not _BESIDE.search(self.text, *sorted((self.found[j].start, number.start)))]
            if far < 80 and min(others, default=0) <= 15:
                self.out[i] = (self.called[k], 0.45)
            elif i - 1 in self.out and (last := self.found[i - 1]) and abs(last.value - number.value) < 0.1 * number.value \
                    and re.search(r"\bto\b[^,;.]*$", between := self.text[last.end:number.start]) \
                    and (_MOVES_FROM.search(self.text[max(0, last.start - 80):last.start]) or re.search(_MOVE, between, re.I)):
                self.out[i] = (self.out[i - 1][0], 0.45)            # "shifts from 950 cm-1 (amorphous) to 960 cm-1"

    def only_what_was_measured(self) -> None:
        """"Calculated at 352 cm-1 and measured at 335 cm-1": the name is for the second."""
        for i in [i for i in self.out if self.found[i].kind == "calculated"]:
            name, sure = self.out.pop(i)
            near = [j for j, number in enumerate(self.found) if number.kind == "measured" and abs(number.value - self.found[i].value) < 0.08 * number.value
                    and self.out.get(j, (name, 0.0))[0] == name]
            if len(near) == 1:
                self.out[near[0]] = (name, max(sure, self.out.get(near[0], (name, 0.0))[1]))

    def distance(self, i: int, name: Name) -> int:
        """In characters, and more for all that separates a number from a name."""
        text, (start, end, group) = self.text, self.found[i][1:4]
        before, behind = name.end <= start, end <= name.start
        first, last = (name.end, start) if before else (end, name.start)
        if last - first > 250:
            return last - first                                     # too far, whatever is between them
        between = text[first:last]
        crossed = [number.start for j, number in enumerate(self.found) if j != i]
        listed = len(self.name_lists[name.group])
        far = len(between) + 45 * sum(first <= place < last for place in crossed)
        far += 90 * len(re.findall(_END, between)) + 40 * len(re.findall(r"\bbut\b", between))
        if re.fullmatch(r"\s*(?:cm-1)?\s*(?:,|;|and|&|,\s*and|,?\s*as well as)?\s*(?:the|another|a)?\s*", between) and re.search(r",|;|and|&|as", between):
            far += 30                                               # "E2g, 408 cm-1"
        if listed > 1 and listed != sum(number.group == group for number in self.found):
            far += 45                                               # one number, a list of names
        if before and re.match(r"\s*\)\s*(?:,|;|and\b)", between):
            far += 60                                               # "MoTe2 (E2g), and tellurium (120 cm-1)"
        if behind and re.match(r"[^()]{0,20}\)\s*(?:[,;]|and\b)", between) and not re.search(rf"{_TELLS.pattern}|characteristic", between, re.I):
            far += 60                                               # "(120 cm-1), and E2g"
        if before and re.search(r"\band\s+(?:the|a|an|another)\b[^,;]{0,40}(?:peak|band|mode|signal|feature|region|range|shoulder|line)", between):
            far += 40
        if behind and re.match(r"\s*(?:cm-1)?\s*(?:,\s*(?:and\s)?|;|and|&)\s*(?:the|an?|another|one|with|its|their)\s", between) \
                and re.match(r"[^;.]{0,45}?(?<![\d.])\d{2,4}(?:\.\d+)?\s*(?:cm-1|,|and)", text[name.end:]):
            far += 30                                               # "and a weak overtone near 958"
        if behind and _GIVES.search(between):
            far -= 45                                               # "408 cm-1 is assigned to the"
        if before and _TWO_PHONONS.match(name.text) and _OF_THE.match(between):
            far += 200                                              # "the overtone of the 660 cm-1 mode"
        if behind and self.found[i].kind == "range" and re.match(r"\s*cm-1\s*\)", between):
            far += 200                                              # "in the middle range (300–600 cm-1) are due to"
        return far
