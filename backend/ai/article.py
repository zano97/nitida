"""
An open-access article as plain sentences, from the XML of PubMed Central.

Superscripts and subscripts carry the meaning here: E<sup>1</sup><sub>2g</sub> is the mode E2g¹,
cm<sup>-1</sup> is the unit. They are marked while the text is taken out of the XML; then the many
ways to write the same thing become one.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, List, NamedTuple, Sequence, Tuple
from xml.etree import ElementTree

from ai.references import Reference

SUB, END_SUB, SUP, END_SUP = "\ue000", "\ue001", "\ue002", "\ue003"
MODE = "\u2060"                                 # invisible, inside a symmetry: this "Ag" is not silver
# In characters. The longest paragraph of 1274 articles has 16,000; what is longer is no paragraph.
LONGEST, LONGEST_FORMULA, LONGEST_CAPTION = 20_000, 5_000, 600
LONGEST_SENTENCE = 3_000                    # with a peak in it, the longest of 1274 articles has 1202


class Passage(NamedTuple):
    """A sentence, or a number of a table with the rest of its row."""
    kind: str                                   # "abstract" | "text" | "caption" | "row"
    text: str
    around: str                                 # its paragraph, or the caption
    column: str = ""                            # row: the header above the number
    number: Tuple[int, int] = (0, 0)            # row: where the number is in the text
    cells: Tuple[Tuple[int, int], ...] = ()     # row: where the other cells are, without their headers
    heading: str = ""                           # text: of its section


class Article(NamedTuple):
    reference: Reference
    abstract: str
    passages: List[Passage]
    full: bool = True                           # False: only its abstract


# ---------------------------------------------------------------------------
# XML -> text
# ---------------------------------------------------------------------------

_LEFT_OUT = {"ref-list", "table-wrap", "table-wrap-group", "fig", "fig-group", "boxed-text", "supplementary-material", "media",
             "object-id", "label", "graphic", "tex-math", "annotation", "annotation-xml"}
_SPACED = {"p", "title", "caption", "sec", "list-item", "disp-formula", "break", "td", "th", "tr", "def", "disp-quote"}


def _tag(element) -> str:
    return element.tag.rsplit("}", 1)[-1] if isinstance(element.tag, str) else ""           # "" for a comment


def _inside(element) -> str:
    return (element.text or "") + "".join(_text(child) + (child.tail or "") for child in element)


def _text(element) -> str:
    tag = _tag(element)
    if tag == "inline-graphic":
        return " [formula] "                    # some journals draw "E2g" as a picture
    if tag == "private-char":
        drawn = f"{element.get('name', '')} {element.get('description', '')}".lower()
        return "=" if "double bond" in drawn else "≡" if "triple bond" in drawn else ""
    if not tag or tag in _LEFT_OUT or tag == "xref" and element.get("ref-type") == "bibr":
        return ""
    if tag == "alternatives":
        return _one_of(element)
    if tag == "math":
        return f" {_mathml(element)} "
    inner = _inside(element)
    if tag in ("sub", "sup"):
        start, end = (SUB, END_SUB) if tag == "sub" else (SUP, END_SUP)
        return start + inner.strip() + end if inner.strip() else ""
    return f" {inner} " if tag in _SPACED else inner


def _one_of(alternatives) -> str:
    """The same formula as MathML, as TeX and as a picture."""
    first = {_tag(child): child for child in reversed(alternatives)}
    for tag in ("math", "textual-form"):
        if tag in first:
            return _text(first[tag])
    if "tex-math" in first:
        return _tex(first["tex-math"].text or "")
    return " [formula] " if "inline-graphic" in first else ""


def _mathml(element) -> str:
    tag = _tag(element)
    if tag in ("mi", "mn", "mo", "mtext"):
        return (element.text or "").strip()
    if tag == "mspace":
        return " "
    parts = [_mathml(child) for child in element if _tag(child) not in ("annotation", "annotation-xml")]
    if tag == "msub" and len(parts) == 2:
        return f"{parts[0]}{SUB}{parts[1]}{END_SUB}"
    if tag == "msup" and len(parts) == 2:
        return f"{parts[0]}{SUP}{parts[1]}{END_SUP}"
    if tag == "msubsup" and len(parts) == 3:
        if re.fullmatch(r"\d+(?:\.\d+)?", parts[0]):                          # 807 with +12 above and -1 below
            return parts[0]
        return f"{parts[0]}{SUB}{parts[1]}{END_SUB}{SUP}{parts[2]}{END_SUP}"
    if tag == "mfrac" and len(parts) == 2:
        return f"{parts[0]}/{parts[1]}"
    if tag in ("mover", "munder", "munderover") and parts:
        return parts[0]
    return "".join(parts)


def _tex(text: str) -> str:
    before, begun, inside = text.partition(r"\begin{document}")
    text = (inside if begun else before).partition(r"\end{document}")[0][:LONGEST_FORMULA].replace("$", "")
    text = re.sub(r"\\(?:rm|mathrm|mathit|mathbf|text|textrm|it|bf|hbox|mathop|left|right|,|;|!| )", "", text)
    for _ in range(4):
        text = re.sub(r"\{\s*\{([^{}]*)\}\s*\}", r"{\1}", text)
    for content in (r"\{([^{}]*)\}", r"(\w)"):
        text = re.sub(rf"_\s*{content}", rf"{SUB}\1{END_SUB}", text)
        text = re.sub(rf"\^\s*{content}", rf"{SUP}\1{END_SUP}", text)
    return " " + re.sub(r"[{}\\~]", "", text) + " "


# ---------------------------------------------------------------------------
# One way to write a mode, the unit, a number
# ---------------------------------------------------------------------------

# The bonds of two publishers' own fonts: "C=O" must not become "CO".
_BONDS = {0xE5F8: "–", 0xE5FB: "=", 0xE5FC: "≡", 0x2500: "–", 0x2550: "="}
_RAISED = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
_MINUS = "[-\u2010-\u2015\u2212\u207b\ufe63\uff0d]"
_MARK = f"[{SUB}{END_SUB}{SUP}{END_SUP}]"
_UP = rf"{SUP}\s*\(?(\d{{1,2}})\)?\s*{END_SUP}"                     # the 1 of E2g¹
_DOWN = rf"{SUB}\s*([1-3]?\s?[gu])\s*{END_SUB}"                     # its 2g


def _mode(letter: str, kind: str, order: str = "") -> str:
    return letter + MODE + kind.replace(" ", "") + order.translate(_RAISED)


def _primed(match) -> str:
    """A<sub>1</sub>′, E″: the symmetries of a single layer."""
    inner = re.sub(rf"{_MARK}|\s", "", match[2]).replace("’", "'").replace("′", "'")
    return match[1] + MODE + inner if "'" in inner or "″" in inner else match[0]


def _spread(match) -> str:
    """"E1 2 g" is E2g¹, "A1 1 g" is A1g¹."""
    letter, first, second, end = match.groups()
    kind = "2" if letter == "E" and "2" in first + second else "1"
    return _mode(letter, kind + end, "1" if letter == "E" or first == second else "2")


# "MoS 2", "Bi 2 Te 3", "Ti0.05O 3", "H 2 O": not "SiO 2 nm" or "In 2 samples".
_ELEMENT = (r"(?:A[glsu]|B[aei]?|C[adeorsu]?|D[y]|E[ru]|F[e]?|G[ade]|H[f]?|I[nr]?|K|L[aiu]|M[gno]|N[abdi]?|O|P[bdt]?|R[ehu]|S[bcein]?"
            r"|T[aeil]|V|W|Y[b]?|Z[nr])")
FORMULA_APART = (rf"\b(?:{_ELEMENT} \d (?:S|Se|Te|O) \d|(?:{_ELEMENT}(?:\d?\.\d+|\d?))+(?:S|Se|Te|O|I) [2-5]"
                 r"|H 2 (?:O 2|O|S)|H 3 O|(?:H|N|O|NO|CO|SO|Cl) 2|NH [34]|CH 4|C [67]0|(?:C|S|P)O [34])\b"
                 r"(?!\.\d| ?(?:(?:nm|wt|eV|K|M|h)\b|at\.? ?%|%))")

_RULES = [(re.compile(pattern), write) for pattern, write in (
    ("[\ue004-\uf8ff\u00ad\u200b\ufeff]", ""),
    (r"\s{2,}", " "),
    (r"\b([ABEFT])([¹²³]?)([₁₂₃])([gu])", lambda m: _mode(m[1], unicodedata.normalize("NFKC", m[3]) + m[4]) + m[2] + " "),
    (rf"{END_SUB}\s*{SUB}", ""),
    (rf"\b([ABEFT])\s*{_UP}\s*{_DOWN}", lambda m: _mode(m[1], m[3], m[2])),
    (rf"\b([ABEFT])\s*{_DOWN}\s*{_UP}", lambda m: _mode(m[1], m[2], m[3])),
    (rf"\b([ABEFT])\s*{SUB}\s*([1-3]?\s?[gu])\s*[,\s]?\s*([1-4])\s*{END_SUB}", lambda m: _mode(m[1], m[2], m[3])),
    (rf"\b([ABEFT])\s*{_DOWN}", lambda m: _mode(m[1], m[2])),
    (rf"\b([ABEFT])([1-3]){SUB}([gu]){END_SUB}", lambda m: _mode(m[1], m[2] + m[3])),
    (rf"\b([ABE]){SUB}([12]){END_SUB}\s*{_UP}", lambda m: m[1] + m[2] + m[3].translate(_RAISED)),
    (rf"\b([ABE]){_UP}\s*{SUB}([12]){END_SUB}", lambda m: m[1] + m[3] + m[2].translate(_RAISED)),
    (rf"\b([ABE])((?:{_MARK}|[\s'′’″12])+)(?=\W|$)", _primed),
    (rf"(?<=\d)\s*{SUP}\s*\+\s*[\d.]+\s*{END_SUP}\s*{SUB}\s*{_MINUS}\s*[\d.]+\s*{END_SUB}", ""),                # 408, +0.3 above and -0.2 below
    (rf"(?<=\d)\s*{SUB}\s*{_MINUS}\s*[\d.]+\s*{END_SUB}\s*{SUP}\s*\+\s*[\d.]+\s*{END_SUP}", ""),
    (rf"(\d){SUP}(\d+){END_SUP}", r"\1^\2"),                                                        # 10^5
    (rf"{SUP}\s*(\d?)\s*(\+|{_MINUS})\s*{END_SUP}", lambda m: m[1].translate(_RAISED) + ("⁺" if m[2] == "+" else "⁻")),       # VO4³⁻
    (_MARK, ""),
    (r"([νυ])\s?([₁-₄])", lambda m: m[1] + unicodedata.normalize("NFKC", m[2])),
    (rf"\s*(?<![A-Za-z])cm\s*\^?\s*(?:[({{\[]+\s*{_MINUS}\s*[1¹l]\s*[)}}\]]+|{_MINUS}\s*[1¹l](?!\d|\.\d))", " cm-1 "),
    (r"\b([ABEFT])([1-3])([1-3][gu])\b", lambda m: _mode(m[1], m[3], m[2])),                        # E12g
    (r"\b([ABEFT])\s?([12])\s([12])\s?([gu])\b", _spread),
    (r"\b([ABEFT])([12])\s([gu])\b", lambda m: _mode(m[1], m[2] + m[3])),                           # A1 g
    (r"\b([ABEFT])\s([1-3])\s?([gu])\b(?:\s([1-3])\b(?!\s*cm-1|\.\d))?", lambda m: _mode(m[1], m[2] + m[3], m[4] or "")),
    (r"\b([ABEFT])([1-3]) ?([gu])(?![a-z])", rf"\1{MODE}\2\3"),
    (r"\bA[lI]g\b(?=\s+(?:mode|phonon|peak|band|vibration|symmetr))", f"A{MODE}1g"),                # typed with the wrong key
    (r"(?<![\d.,])([1-4]),(\d{3})(?!\d|,\d{3})", r"\1\2"),                                          # 1,350
    (r"(?<![\d.,])([1-4]\d?)[\u2009\u202f\u00a0](\d{3})(?=[\s\u2009\u00a0]*cm-1)", r"\1\2"),
    (r"(\b(?:at|around|near|about|to|and|of) [1-4]\d?) (\d{3})(?=\s*cm-1)", r"\1\2"),              # 15 700 is the place of no peak
    (r"(?<![,–-])[,–-]+(?=\.(?:\s|$))", ""),                                                        # a citation taken away
    (r"(?<=[a-z\d)\]])\.(?=(?:[A-Z][a-z]+|[AI])\s)", ". "),
    (r"\s+", " "),
    (FORMULA_APART, lambda m: m[0].replace(" ", "")),
    (r"\[[\s,;–-]*\]|\(\s*[,;–-]*\s*\)", ""),
    (r"([(\[])\s+", r"\1"),
    (r"\s+([,.;:)\]])", r"\1"),
)]


def tidy(text: str) -> str:
    """"E<sup>1</sup><sub>2g</sub>" -> "E2g¹", "cm<sup>−</sup><sup>1</sup>" -> "cm-1", "1,350" -> "1350"."""
    text = text[:LONGEST].translate(_BONDS)
    for pattern, write in _RULES:
        text = pattern.sub(write, text)
    return text.strip()


def show(text: str) -> str:
    return text.replace(MODE, "")


_STOP = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[“\"α-ωΑ-Ω\d])")
_NO_STOP = re.compile(r"(?:\bal|e\.g|i\.e|[Ff]igs?|FIG|[Rr]efs?|\bca|\bvs|\bcf|\bEq|approx|\bNo|\bS|\bresp|Tab)\.$")


def sentences(text: str) -> List[str]:
    found, start = [], 0
    for stop in _STOP.finditer(text):
        if not _NO_STOP.search(text[max(0, stop.start() - 8):stop.start()]):
            found.append(text[start:stop.start()])
            start = stop.end()
    return [sentence[:LONGEST_SENTENCE] for sentence in (*found, text[start:]) if sentence.strip()]


def from_abstract(reference: Reference, abstract: Sequence[str]) -> Article:
    """What a catalogue has of a paper. PubMed writes scripts in brackets: "C(60)", "A(g)", "nu(1)"."""
    text = [re.sub(r"\bnu\(?([1-4])\)?", r"ν\1", tidy(sentence)) for sentence in abstract]
    text = [re.sub(r"(?<=[A-Za-z\d)ν])\((\d{1,2}|[1-3]?[gu]|['′])\)", r"\1", sentence) for sentence in text]
    whole = " ".join(text)
    return Article(reference, show(whole), [Passage("abstract", one, whole) for part in text for one in sentences(part)], full=False)


# ---------------------------------------------------------------------------
# The article
# ---------------------------------------------------------------------------

_ASIDE = ("front", "abstract", "fig", "table-wrap", "boxed-text", "ref-list", "ack", "fn-group")


def read(xml: bytes, pmcid: str) -> Article:
    """Raises ``ElementTree.ParseError`` when it is no article."""
    if b"<!ENTITY" in xml.replace(b"\0", b""):              # a short name for a long text, a thousand times: gigabytes. No journal does it
        raise ElementTree.ParseError("it defines entities")
    root = ElementTree.fromstring(xml)
    if _tag(root) != "article":
        root = next((element for element in root.iter() if _tag(element) == "article"), root)
    meta = root.find(".//article-meta")
    if meta is None:
        raise ElementTree.ParseError("no article")

    abstract = [tidy(_text(part)) for part in meta.findall("abstract")
                if part.get("abstract-type") not in ("graphical", "toc", "teaser", "key-points")]
    passages = [Passage("abstract", sentence, part) for part in abstract for sentence in sentences(part)]
    aside = {id(paragraph) for element in root.iter() if _tag(element) in _ASIDE for paragraph in element.iter("p")}
    # A section comes before the ones inside it: the closest heading stays.
    headings = {id(paragraph): heading for section in root.iter("sec") if (heading := tidy(_text(title)) if (title := section.find("title")) is not None else "")
                for paragraph in section.iter("p")}
    for element in root.iter():
        tag = _tag(element)
        if tag == "p" and id(element) not in aside:
            text = tidy(_text(element))
            passages += [Passage("text", sentence, text, heading=headings.get(id(element), "")) for sentence in sentences(text)]
        elif tag in ("fig", "table-wrap"):
            caption = next((tidy(_text(child)) for child in element if _tag(child) == "caption"), "")
            if tag == "fig":
                passages += [Passage("caption", sentence, caption) for sentence in sentences(caption)]
            for table in element.iter("table") if tag == "table-wrap" else ():
                passages += _rows(table, caption)
    once: Dict[tuple, Passage] = {}
    for passage in passages:
        once.setdefault((passage.text, passage.column, passage.number), passage)
    return Article(_reference(meta, root, pmcid), show(" ".join(abstract)), list(once.values()))


def _reference(meta, root, pmcid: str) -> Reference:
    said = lambda path: (meta.findtext(path) or "").strip()
    written = lambda element: re.sub(r"\s*[†‡§¶*]+$", "", show(tidy(_text(element)))) if element is not None else ""     # a footnote
    people = [", ".join(" ".join(part.split()) for part in (name.findtext("surname"), name.findtext("given-names")) if part)
              for name in meta.findall("contrib-group/contrib[@contrib-type='author']/name")]
    # The year of the issue, as papers are cited; else the first day it could be read.
    dates = {date.get("pub-type") or date.get("date-type"): date.findtext("year") for date in meta.findall("pub-date")}
    year = dates.get("collection") or dates.get("ppub") or min(filter(None, dates.values()), default="")
    return Reference(
        "; ".join(people), written(meta.find("title-group/article-title")), written(root.find(".//journal-title")),
        int(year) if year.isdigit() else None, said("volume"), said("issue"),
        "-".join(dict.fromkeys(filter(None, (said("fpage"), said("lpage"))))) or said("elocation-id"),
        said("article-id[@pub-id-type='doi']"), f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/")


# ---------------------------------------------------------------------------
# Tables: every number that may be a peak, with its header and its row
# ---------------------------------------------------------------------------

_WAVENUMBER = re.compile(r"cm-1|wave ?number|raman shift|raman (?:peak|band|mode|frequenc)|peak position|band position", re.I)
_OTHER_UNIT = re.compile(r"\bnm\b|\beV\b|°|\bK\b|Å|GPa|\bmV\b|\bmA|\bmin\b|\bµm\b|\bμm\b|\bmW|FWHM|width|intensit|\bref|\byear|2θ|theta|area"
                         r"|ratio|d-spacing|\bat\.? ?%|\bwt", re.I)
_NO_PLACE = re.compile(r"FWHM|width|intensit|\bshift by|Δ|differen|splitting|separation|spacing|\bI\s?[DG2]|ratio|\bref\b|\brefs?\.?$|\byear"
                       rf"|[ABEFT]{MODE}?\d?[gu]\S{{0,3}}\s*[-\u2010-\u2015\u2212]\s*[ABEFT]{MODE}?\d?[gu]", re.I)
_CALCULATED = re.compile(r"\b(?:calc|comput|theor|predict|simul|DFT|DFPT|GGA|LDA|PBE)", re.I)
_MEASURED = re.compile(r"\b(?:exp|meas|observ)", re.I)
_TELLS_WHAT = re.compile(r"assign|attribut|mode|vibration|symmetr|band|species|description|origin|interpret|phonon", re.I)
_LONGEST_ROW = 210
_MOST_COLUMNS, _MOST_PLACES = 40, 2000


def _span(cell, which: str, most: int) -> int:
    value = cell.get(which) or ""
    return min(most, int(value)) if value.isdigit() and int(value) > 0 else 1


def _grid(table) -> List[Tuple[bool, List[str]]]:
    """(a row of headers?, its cells): a cell over several rows or columns is in each of them."""
    in_head = {id(row) for part in table.iter() if _tag(part) == "thead" for row in part.iter()}
    rows = list(table.iter("tr"))
    grid: List[Tuple[bool, List[str]]] = []
    hanging: Dict[int, Tuple[int, str]] = {}                # column: (rows it still fills, text)
    for tr in rows:
        cells = [cell for cell in tr if _tag(cell) in ("td", "th")]
        row: Dict[int, str] = {}

        def from_above(column: int) -> bool:
            left, text = hanging.get(column, (0, ""))
            if left:
                row[column], hanging[column] = text, (left - 1, text)
            return bool(left)

        column = 0
        for cell in cells:
            while from_above(column):
                column += 1
            text, down = tidy(_inside(cell)), _span(cell, "rowspan", len(rows))
            for column in range(column, column + _span(cell, "colspan", _MOST_COLUMNS)):
                row[column] = text
                if down > 1:
                    hanging[column] = (down - 1, text)
            column += 1
        for column in [other for other in hanging if other >= column]:
            from_above(column)
        if row:
            grid.append((id(tr) in in_head or all(_tag(cell) == "th" for cell in cells), [row.get(k, "") for k in range(max(row) + 1)]))
    return grid


def _rows(table, caption: str) -> List[Passage]:
    grid = _grid(table)
    if grid and not any(is_head for is_head, _ in grid):
        grid[0] = (True, grid[0][1])
    width = max((len(row) for _, row in grid), default=0)
    if width > _MOST_COLUMNS:
        return []
    caption = caption[:LONGEST_CAPTION]
    heads: List[List[str]] = [[] for _ in range(width)]
    passages, group, body = [], "", False
    for is_head, row in grid:
        row = row + [""] * (width - len(row))
        if is_head and not body:
            for head, cell in zip(heads, row):
                if cell and cell not in head:
                    head.append(cell)
            continue
        body = True
        filled = {cell for cell in row if cell}
        if len(filled) == 1 and width > 1:
            group = filled.pop()                            # a title across the table
            continue
        titles = [" ".join(head) for head in heads]
        passages += [_row(row, column, titles, group, caption) for column, cell in enumerate(row)
                     if not _CALCULATED.match(row[0]) and _is_a_place(cell, titles[column], f"{row[0]} {caption} {group}")]
        if len(passages) > _MOST_PLACES:
            break
    return passages


def _is_a_place(cell: str, title: str, around: str) -> bool:
    if not re.search(r"\d{2}", cell) or re.search(r"et al|\((?:19|20)\d\d\)", cell) or _NO_PLACE.search(title):
        return False
    if _OTHER_UNIT.search(title) and "cm-1" not in title or _CALCULATED.search(title) and not _MEASURED.search(title):
        return False
    return any(_WAVENUMBER.search(text) for text in (title, cell, around))


def _row(row: List[str], number: int, titles: List[str], group: str, caption: str) -> Passage:
    """The number, what says what it is, the first cell, and as much of the rest as there is room for."""
    filled = [k for k in range(len(row)) if row[k]]
    wanted = [number, *(k for k in filled if _TELLS_WHAT.search(titles[k])), *([0] if number else []), *filled]
    kept, size, seen = [], 0, set()
    for k in dict.fromkeys(wanted):
        piece = f"{titles[k]}: {row[k]}" if titles[k] else row[k]
        if piece not in seen and (k == number or size + len(piece) <= _LONGEST_ROW):
            kept.append(k)
            seen.add(piece)
            size += len(piece) + 2
    text, cells, place = f"{group} – " if group else "", [(0, len(group))] if group else [], (0, 0)
    for n, k in enumerate(sorted(kept)):
        text += ("; " if n else "") + (f"{titles[k]}: " if titles[k] else "")
        here = (len(text), len(text) + len(row[k]))
        if k == number:
            place = here
        else:
            cells.append(here)
        text += row[k]
    return Passage("row", text, caption, titles[number], place, tuple(cells))
