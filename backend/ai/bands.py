"""
Where the Raman peaks of common materials are, what papers read from them, and what moves them.

Every number and every statement here was read in the papers next to it, in the abstract or in the text.
``near`` is how far from there a real sample can be: strain, doping, temperature, the laser, the calibration.
"""

from __future__ import annotations

import math
import re
import unicodedata
from typing import Collection, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from ai.references import (
    AHMED, AKINTOLA, AZUHATA, BABU, BALKANSKI, CALIZO, CANCADO, CASIRAGHI, CHAKRABORTY, CHUNG,
    CONLEY, DE_WOLF, FERRARI, FROST, GANESH, GARTIA, GRZESZCZYK, GUPTA, HO, JORIO, KIM, KONTOYANNIS, LEE, LI,
    LI_WSE2, LIVNEH, MANDAL, MIGNUZZI, MOHIUDDIN, NAKASHIMA, NASDALA, NASSAR, OHSAKA, PAWBAKE, PIETAK,
    PLACIDI, Reference, SAHOO, SAHOO_MOS2, SANTIAGO, SCHMIDT, SHANMUGAM, SMITHE, SUGAI, TAKAHASHI, THAPA,
    VIDANO, WANG, WEATHERUP, WEN, WILTON, WU, ZHANG,
)


class Band(NamedTuple):
    name: str
    low: float                    # the values in the papers, cm-1
    high: float
    what: str
    sources: Tuple[Reference, ...]
    near: float = 5.0
    always: bool = True           # False: weak, or there only in some samples

    @property
    def place(self) -> str:
        return f"{self.low:g}" if self.low == self.high else f"{self.low:g}–{self.high:g}"


class Level(NamedTuple):
    upto: float
    like: str                     # "a single layer"
    says: str


class Reading(NamedTuple):
    """What the distance or the height ratio of two bands says."""
    kind: str                                   # "distance" | "ratio"
    first: str
    second: str
    levels: Tuple["Level", ...]                 # by growing value, the last one up to infinity
    sources: Tuple[Reference, ...]

    @property
    def what(self) -> str:
        return (f"Distance between {self.first} and {self.second}" if self.kind == "distance"
                else f"Height ratio {self.first} / {self.second}")

    def says(self, value: float) -> str:
        for below, above in zip(self.levels, self.levels[1:]):
            if abs(value - below.upto) <= (0.5 if self.kind == "distance" else 0.1 * below.upto):
                return (f"at the border between {below.like} and {above.like} ({below.upto:g}{' cm⁻¹' if self.kind == 'distance' else ''}): "
                        f"this number alone does not tell which")
        return next(level.says for level in self.levels if value <= level.upto)


class Effect(NamedTuple):
    """Something in the sample that changes its bands."""
    cause: str
    does: str
    sources: Tuple[Reference, ...]


class Material(NamedTuple):
    name: str
    written: str                  # a pattern: how people write it
    bands: Tuple[Band, ...]
    readings: Tuple[Reading, ...] = ()
    effects: Tuple[Effect, ...] = ()
    family: str = ""              # a pattern for "TiO2", which can be anatase as well as rutile


_IN_PLANE, _OUT_OF_PLANE = "vibration in the plane of the layers", "vibration out of the plane of the layers"
_TWO, _RED = "band of two phonons, stronger when the laser is in resonance", "seen with a red laser (633 nm)"
_TITANIA = r"(?i:TiO2|titania|titanium dioxide|biossido di titanio)"

MATERIALS: Tuple[Material, ...] = (
    Material("MoS2", r"(?i:MoS2|molybdenum di\s?sul(?:f|ph)ide|molybdenite|disolfuro di molibdeno)", (
        Band("E2g", 384, 386, _IN_PLANE, (WEN, LEE)),
        Band("A1g", 405, 409, _OUT_OF_PLANE, (WEN, LEE)),
        Band("2LA", 454, 460, _TWO, (LI, LIVNEH), 9, False),
        Band("LA(M)", 227, 227, "it needs defects", (MIGNUZZI,), 5, False),
        Band("A1g(M) − LA(M)", 178, 178, f"difference of two phonons, {_RED}", (ZHANG, PLACIDI), 4, False),
        Band("B2g + E1u", 420, 422, f"band of two phonons, {_RED}; a single layer does not have it", (ZHANG, PLACIDI), 1.5, False),
        Band("A2u", 465, 465, f"next to 2LA, {_RED}; papers do not agree on what it is", (ZHANG, LIVNEH), 4, False),
        Band("2E1g", 569, 572, f"band of two phonons, {_RED}", (PLACIDI, ZHANG), 4, False),
        Band("E2g(M) + LA(M)", 600, 600, f"band of two phonons, {_RED}", (ZHANG, PLACIDI), 4, False),
        Band("A1g(M) + LA(M)", 642, 643, f"band of two phonons, {_RED}", (PLACIDI, ZHANG), 4, False),
    ), (
        # 20 in one layer (Ho, Wen), 25 in bulk (Wen), growing in between (Lee).
        Reading("distance", "E2g", "A1g", (
            Level(21.2, "a single layer", "as in a single layer, where it is about 20 cm⁻¹"),
            Level(23.8, "a few layers", "a few layers: it is about 20 cm⁻¹ in a single one and about 25 cm⁻¹ in bulk"),
            Level(math.inf, "bulk", "as in thick, bulk material, where it is about 25 cm⁻¹")), (LEE, HO, WEN)),
    ), (
        Effect("more layers", "lower E2g and raise A1g", (LEE,)),
        Effect("tension", "lowers E2g and splits it in two", (CONLEY,)),
        Effect("doping with electrons", "lowers and broadens A1g; E2g stays almost where it is", (CHAKRABORTY,)),
        Effect("heat", "lowers both, by about 0.013 (E2g) and 0.012 (A1g) cm⁻¹ per degree", (SAHOO_MOS2,)),
        Effect("defects", "make the band LA(M) appear near 227 cm⁻¹: it grows with their number", (MIGNUZZI,)),
    )),
    Material("WS2", r"(?i:WS2|tungsten di\s?sul(?:f|ph)ide|disolfuro di tungsteno)", (
        Band("E2g", 351, 356, _IN_PLANE, (SHANMUGAM, PAWBAKE)),
        Band("A1g", 417, 420, _OUT_OF_PLANE, (SHANMUGAM, PAWBAKE)),
        Band("2LA", 353, 353, _TWO, (ZHANG,), 3, False),
        Band("A1g(M) + LA(M)", 583, 583, _TWO, (ZHANG,), 4, False),
        Band("4LA", 702, 702, "band of four phonons", (ZHANG,), 4, False),
    )),
    Material("MoSe2", r"(?i:MoSe2|molybdenum di\s?selenide|diseleniuro di molibdeno)", (
        Band("A1g", 240, 242, _OUT_OF_PLANE, (SMITHE, SANTIAGO)),
        Band("E2g", 280, 287, _IN_PLANE, (SMITHE, SANTIAGO), always=False),
    )),
    Material("WSe2", r"(?i:WSe2|tungsten di\s?selenide|diseleniuro di tungsteno)", (
        Band("E2g + A1g", 250, 250, "two vibrations at almost the same place", (KIM,), 4.5),
        Band("2LA", 259, 261, "band of two phonons", (AKINTOLA, ZHANG), 4, False),
        Band("B2g", 308, 309, "it is there from two layers on: a single layer does not have it", (LI_WSE2,), 4, False),
        Band("E2g(M) + LA(M)", 374, 374, _TWO, (ZHANG,), 4, False),
        Band("A1g(M) + LA(M)", 398, 398, _TWO, (ZHANG,), 4, False),
    )),
    Material("MoTe2", r"(?i:MoTe2|molybdenum di\s?telluride)", (
        Band("A1g", 172, 174, _OUT_OF_PLANE, (GARTIA,), always=False),
        Band("E2g", 234, 235, _IN_PLANE, (GARTIA,)),
        Band("B2g", 289, 291, "it is there only in thin samples, not in bulk", (GRZESZCZYK, GARTIA), always=False),
    )),
    Material("graphene", r"(?i:graphene|graphite|grafene|grafite|graphen|graphit|graph[èe]ne|grafeno|grafito|HOPG)", (
        Band("D", 1350, 1360, "it needs defects or edges", (GUPTA, VIDANO), 18, False),
        Band("G", 1580, 1587, "vibration of the carbon atoms in the plane", (VIDANO, GUPTA), 14),
        Band("D'", 1620, 1620, "it needs defects", (VIDANO,), 9, False),
        Band("2D", 2700, 2700, "band of two phonons; its place depends on the laser", (GUPTA, VIDANO), 55),
    ), (
        Reading("ratio", "D", "G", (
            Level(0.1, "graphene with few defects", "few defects: 0.08 or less is measured in high-quality graphene"),
            Level(math.inf, "graphene with defects or edges", "defects or edges: the ratio measures the disorder. It also "
                            "depends on the laser, and with very many defects it falls again")), (WEATHERUP, JORIO, CANCADO)),
        Reading("ratio", "2D", "G", (
            Level(3.0, "graphene with more layers or doping", "lower than in a good single layer, where it is more than 3: "
                       "more layers or doping can be the reason"),
            Level(math.inf, "a good single layer", "as in a good single layer, where it is more than 3")),
                (WEATHERUP, FERRARI, CASIRAGHI)),
    ), (
        Effect("more layers", "change the shape, the width and the position of 2D, and lower G slightly", (FERRARI,)),
        Effect("tension", "lowers G and 2D, and splits G in two", (MOHIUDDIN,)),
        Effect("doping", "moves G and changes its width, and changes the position and the height of 2D", (CASIRAGHI,)),
        Effect("heat", "lowers G by about 0.016 cm⁻¹ per degree", (CALIZO,)),
    )),
    Material("hBN", r"(?i:h-?bn|(?:hexagonal )?boron nitride|nitruro di boro(?: esagonale)?|bornitrid|nitrure de bore|nitruro de boro)", (
        Band("E2g", 1366, 1370, _IN_PLANE, (MANDAL, AHMED)),
    )),
    Material("black phosphorus", r"(?i:black phosphorus|phosphorene|fosforo nero|fosforene|schwarzer phosphor)", (
        Band("A1g", 362, 362, _OUT_OF_PLANE, (SUGAI,)),
        Band("B2g", 439, 439, _IN_PLANE, (SUGAI,)),
        Band("A2g", 467, 467, _IN_PLANE, (SUGAI,)),
    )),
    Material("silicon", r"(?i:(?<!carburo d[ie] )(?<!carbure de )(?<!nitruro d[ie] )(?<!nitrure de )(?<!ossido di )(?<![oó]xido de )(?<!oxyde de )"
                        r"(?:silicon|silicio|silizium|silicium)(?!\s*(?:carbide|nitride|di?oxide|oxide)))", (
        Band("Si", 520, 521, "optical phonon of crystalline silicon", (TAKAHASHI, WILTON)),
        Band("Si, second order", 980, 980, "broad band of two phonons", (WILTON,), 45, False),
    ), effects=(
        Effect("mechanical stress", "moves the band", (DE_WOLF,)),
        Effect("heat", "moves and broadens the band", (BALKANSKI,)),
    )),
    Material("anatase", r"(?i:anatase|anatasio|anatas)", family=_TITANIA, bands=(
        Band("Eg", 144, 144, "the strongest band of anatase", (SAHOO, NASSAR), 6),
        Band("Eg (2)", 197, 197, "weak band", (NASSAR,), always=False),
        Band("B1g", 397, 399, "band of anatase", (SAHOO,), 6),
        Band("A1g + B1g", 513, 519, "two bands at almost the same place", (OHSAKA,), 5),
        Band("Eg (3)", 639, 639, "band of anatase", (SAHOO,), 6),
    )),
    Material("rutile", r"(?i:rutile|rutilo|rutil)", family=_TITANIA, bands=(
        Band("Eg", 446, 447, "band of rutile", (BABU, WU), 7),
        Band("A1g", 609, 613, "band of rutile", (BABU, WU), 6),
        Band("second order", 235, 235, "broad band of rutile", (WU,), 10, False),
    )),
    Material("diamond", r"(?i:diamond|diamante|diamant)", (
        Band("diamond", 1332, 1332, "optical phonon of diamond", (NASDALA,)),
    )),
    Material("GaN", r"(?i:gan|gallium nitride|nitruro di gallio|galliumnitrid|nitrure de gallium|nitruro de galio)", (
        Band("A1(TO)", 533, 533, "optical phonon", (AZUHATA,), 4, False),
        Band("E1(TO)", 561, 561, "optical phonon", (AZUHATA,), 3, False),
        Band("E2(high)", 569, 569, "optical phonon, it moves with strain", (AZUHATA,), 4),
        Band("A1(LO)", 735, 735, "optical phonon, it moves with doping", (AZUHATA,), 4),
        Band("E1(LO)", 743, 743, "optical phonon", (AZUHATA,), 3, False),
    )),
    Material("ZnO", r"(?i:zno|zinc oxide|ossido di zinco|zinkoxid|oxyde de zinc|oxido de (?:zinc|cinc))", (
        Band("E2(low)", 99, 99, "vibration of wurtzite ZnO", (GANESH,)),
        Band("E2(high)", 438, 438, "vibration of wurtzite ZnO", (GANESH,)),
    )),
    Material("SiC", r"(?i:(?:[346]h-|3c-)?sic|silicon carbide|carburo di silicio|sili[cz]ium[ck]arbid|carbure de silicium|carburo de silicio)", (
        Band("TO (3C)", 796, 796, "optical phonon of cubic 3C-SiC", (NAKASHIMA, CHUNG)),
        Band("LO", 964, 974, "optical phonon", (PIETAK, CHUNG), always=False),
    )),
    Material("sapphire", r"(?i:sapphire|zaffiro|saphir|zafiro|Al2O3|corundum)", (
        Band("Eg", 379, 379, "band of sapphire", (THAPA,), 4, False),
        Band("A1g", 418, 418, "the strongest band of sapphire", (THAPA,), 4),
        Band("Eg (2)", 578, 578, "band of sapphire", (THAPA,), 4, False),
        Band("A1g (2)", 645, 645, "band of sapphire", (THAPA,), 4, False),
        Band("Eg (3)", 750, 750, "band of sapphire", (THAPA,), 4, False),
    )),
    Material("calcite", r"(?i:calcite|calcit|calcita|CaCO3)", (
        Band("CO3 stretching", 1086, 1086, "symmetric stretching of the carbonate", (FROST,)),
        Band("CO3 bending", 711, 712, "bending of the carbonate", (KONTOYANNIS,)),
        Band("lattice", 282, 282, "vibration of the lattice", (WANG,)),
    )),
    Material("quartz", r"(?i:quartz|quarzo|quarz|cuarzo)", (
        Band("A1", 464, 464, "the strongest band of quartz", (SCHMIDT,)),
        Band("A1 (2)", 206, 206, "band of quartz", (SCHMIDT,), always=False),
    )),
)

SUBSTRATES = SILICON, SAPPHIRE = tuple(next(m for m in MATERIALS if m.name == name) for name in ("silicon", "sapphire"))

# The bare symbol is also a word: "Si può migliorare?", "Si el pico...". It never starts a sentence as silicon.
_SILICON_IN_A_SENTENCE = re.compile(r"(?:(?<=[\w,;:]\s)|(?<=[/(-]))Si(?![\w'’])")
_SILICON = re.compile(r"(?<!\w)Si(?!\w)")


def _word(pattern: str) -> str:
    """A name, and not a part of another one. German makes one word of two, "Siliziumpeak" and "Graphenflocke"; "Siliziumoxid" is
    another material."""
    return rf"(?<!\w)(?:{pattern})(?:(?!\w)|(?=(?i:peak|linie|bande|signal|mode|substrat|wafer|spektr|flocke|schicht|lage|mono|probe|kristall)))"


def named_in(text: str, sentence: bool = False) -> List[Material]:
    """The materials a text names, in its order: "MoS₂ on SiO2/Si" -> MoS2, silicon."""
    return [material for _, material in where_named(text, sentence)]


def where_named(text: str, sentence: bool = False) -> List[Tuple[Tuple[int, int], Material]]:
    """With the place of each name: from where to where."""
    text = unicodedata.normalize("NFKC", text)

    def place(pattern: str) -> Optional[Tuple[int, int]]:
        found = re.search(_word(pattern), text) if pattern else None
        return found.span() if found else None

    found = {i: at for i, material in enumerate(MATERIALS) if (at := place(material.written)) is not None}
    if symbol := (_SILICON_IN_A_SENTENCE if sentence else _SILICON).search(text):
        found.setdefault(MATERIALS.index(SILICON), symbol.span())
    decided = {MATERIALS[i].family for i in found}
    found |= {i: at for i, material in enumerate(MATERIALS)
              if material.family not in decided and (at := place(material.family)) is not None}
    return [(at, MATERIALS[i]) for i, at in sorted(found.items(), key=lambda item: (item[1], item[0]))]


def asked_for(material: Material, text: str) -> str:
    """The name of one that ``named_in`` found: "TiO2" for a text that does not say whether it is anatase or rutile."""
    return material.name if not material.family or re.search(_word(material.written), text) else "TiO2"


class Match(NamedTuple):
    material: Material
    band: Band
    peak: int


def away(band: Band, position: float) -> float:
    """How far a peak is from the values in the papers: below them negative, among them 0."""
    return min(position - band.low, 0.0) or max(position - band.high, 0.0)


def match(materials: Sequence[Material], positions: Sequence[float], weak: Collection[int] = ()) -> List[Match]:
    """Which fitted peak is which band, each of them once: as many as there can be, and of these the closest.
    A shoulder below E2g of WS2 is its 2LA, the same peak alone is E2g. ``weak``: these peaks only get
    a band that no other one takes."""
    known = [(material, band) for material in materials for band in material.bands]
    found: Dict[int, int] = {}                                      # the band: the peak
    for some in ([peak for peak in range(len(positions)) if peak not in weak], sorted(weak)):
        free = [i for i in range(len(known)) if i not in found]
        apart = np.array([[unlike(known[i][1], positions[peak]) for peak in some] for i in free]).reshape(len(free), len(some))
        found |= {free[i]: some[j] for i, j in zip(*linear_sum_assignment(apart)) if apart[i, j] < _ELSEWHERE}
    return [Match(*known[i], found[i]) for i in sorted(found)]


_ELSEWHERE = 1e4


def unlike(band: Band, position: float) -> float:
    """0 at the place in the papers. Of two bands at the same place the one that is always there is more likely."""
    apart = abs(away(band, position))
    if not apart <= band.near:                                      # also when there is no position
        return _ELSEWHERE
    return apart / band.near + (0.0 if band.always else 0.1) + 1e-3 * abs(position - (band.low + band.high) / 2)


def present(materials: Sequence[Material], positions: Sequence[float]) -> List[Material]:
    """"TiO2" names anatase and rutile: of such a family, those that have a band among the peaks."""
    seen = {m.material for m in match(materials, positions) if m.band.always}
    families = {material.family for material in seen if material.family}
    return [material for material in materials if material in seen or material.family not in families]


def candidates(positions: Sequence[float], low: float, high: float) -> List[Material]:
    """The materials whose peaks these can be: every band that the material always has between
    ``low`` and ``high`` is there. The one that explains most peaks is first."""
    found = []
    for i, material in enumerate(MATERIALS):
        there = match([material], positions)
        needed = [band for band in material.bands if band.always and low <= (band.low + band.high) / 2 <= high]
        if needed and all(any(m.band is band for m in there) for band in needed):
            apart = sum(abs(away(m.band, positions[m.peak])) / m.band.near for m in there) / len(there)
            found.append((-len(there), apart, i))
    return [MATERIALS[i] for _, _, i in sorted(found)]


def reading(matches: Sequence[Match], material: Material, wanted: Reading) -> Optional[Tuple[int, int]]:
    """The two peaks a reading is about, if both were fitted."""
    peak = {m.band.name: m.peak for m in matches if m.material is material}
    return (peak[wanted.first], peak[wanted.second]) if wanted.first in peak and wanted.second in peak else None
