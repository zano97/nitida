"""
Which material was asked for, and which materials a sentence of a paper names.

A peak of another material is what goes wrong most easily when papers are read by a program: the
1003 cm-1 of a protein in a paper about hydroxyapatite. So the others have to be recognised.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, FrozenSet, Iterable, List, NamedTuple, Pattern, Sequence, Set, Tuple

from ai import bands, chemistry
from ai.article import Passage, show
from ai.chemistry import ELEMENTS, IN_WORDS, is_compound, is_formula, is_mineral


def plain(text: str) -> str:
    """MoS₂ -> MoS2."""
    return unicodedata.normalize("NFKC", show(text))


# ---------------------------------------------------------------------------
# Names of materials
# ---------------------------------------------------------------------------

_KNOWN = frozenset("""
    silicon silica sapphire alumina corundum quartz mica titania zirconia zircon ceria vanadia hafnia yttria magnesia chromia gadolinia scandia
    ytterbia thoria niobia rutile brookite anatase graphite graphene diamond nanotube nanotubes fullerene fullerenes soot phosphorene
    gypsum celestine baryte barytes cinnabar litharge minium orpiment realgar ultramarine turquoise beryl diopside epidote pyrope almandine olivine
    topaz tourmaline garnet pyroxene feldspar talc opal brucite portlandite cuprite apatite apatites
    polystyrene polyethylene polypropylene polylactide polycaprolactone polycarbonate polyamide polyimide polyurethane polyester polyaniline polypyrrole polythiophene
    nylon cellulose lignin starch chitin chitosan collagen elastin keratin gelatin albumin protein proteins lipid lipids phospholipid
    phospholipids dna rna cholesterol carotenoid carotenoids carotinoid carotinoids carotene lycopene lutein astaxanthin zeaxanthin hemoglobin haemoglobin glucose
    phenylalanine tryptophan tyrosine wax epoxy melamine thiram caffeine paracetamol acetaminophen ibuprofen aspirin urea
    phthalocyanine phthalocyanines porphyrin porphyrins rhodamine pentacene rubrene tellurium selenium bismuth antimony germanium
""".split())
_TWO_WORDS = re.compile(
    r"(?i:(?<![A-Za-z])(?:graph(?:ene|ite) oxide|amorphous carbon|carbon black|boron nitride|(?:black|red|white|violet) phosphorus|crystal violet"
    r"|methylene blue|malachite green|prussian blue|nile (?:blue|red)|rhodamine 6g|rhodamine b|lead white)(?![A-Za-z]))")
_SHORT = re.compile(r"(?<![A-Za-z0-9-])(?:PS|PP|PE|PET|PMMA|PVC|PTFE|PVA|PVP|PEG|PLA|PCL|PDMS|PVDF|PEDOT|PANI|P3HT|DMSO|h-?BN|BP|GO|rGO|[SDM]?WCNTs?|CNTs?|HOPG|HAp?|TCP"
                    r"|R6G|Si|Ge|Te|Se|Bi|Sb|Au|Ag|Cu)(?![A-Za-z0-9])")
_ONE_NAME = {
    "si": "silicon", "h-bn": "hBN", "hbn": "hBN", "boron nitride": "hBN", "haematite": "hematite", "baryte": "barite", "barytes": "barite", "celestine": "celestite",
    "sio2": "silica", "silicon dioxide": "silica", "silicon oxide": "silica", "ps": "polystyrene", "pe": "polyethylene", "pp": "polypropylene",
    "lipids": "lipid", "phospholipid": "lipid", "phospholipids": "lipid", "proteins": "protein", "carotenoids": "carotenoid", "carotinoid": "carotenoid", "carotinoids": "carotenoid", "apatites": "apatite",
    "phthalocyanines": "phthalocyanine", "porphyrins": "porphyrin", "te": "tellurium", "r6g": "rhodamine 6G", "acetaminophen": "paracetamol",
}
# Two names of one material, both searched for.
_SAME = [set(line.split(", ")) for line in """
paracetamol, acetaminophen
aspirin, acetylsalicylic acid
ascorbic acid, vitamin C
hematite, haematite
barite, baryte, barytes
celestine, celestite
hydroxyapatite, hydroxylapatite, HAp
polystyrene, PS
polyethylene, PE
polypropylene, PP
polycarbonate, PC
PET, polyethylene terephthalate, poly(ethylene terephthalate)
PMMA, polymethyl methacrylate, poly(methyl methacrylate), polymethylmethacrylate
PVC, polyvinyl chloride, poly(vinyl chloride)
PTFE, polytetrafluoroethylene, Teflon
PDMS, polydimethylsiloxane
PVDF, polyvinylidene fluoride, poly(vinylidene fluoride)
PVA, polyvinyl alcohol, poly(vinyl alcohol)
PVP, polyvinylpyrrolidone
PEG, polyethylene glycol, poly(ethylene glycol)
PLA, polylactic acid, poly(lactic acid), polylactide, PLLA, poly(L-lactic acid)
PCL, polycaprolactone
DMSO, dimethyl sulfoxide
PANI, polyaniline
rhodamine 6G, R6G
crystal violet, CV
graphene oxide, GO
reduced graphene oxide, rGO
carbon nanotubes, carbon nanotube, CNT, SWCNT, MWCNT
black phosphorus, BP
hemoglobin, haemoglobin
ultramarine, ultramarine blue, lazurite
tellurene, 2D tellurium
""".strip().split("\n")]
# A class, and what belongs to it: a peak of proteins in a paper about collagen is a peak of collagen.
_FAMILIES = tuple((frozenset(one.split(", ")), frozenset(all_.split(", "))) for one, all_ in (
    ("protein, proteins", "collagen, gelatin, elastin, keratin, hemoglobin, haemoglobin, albumin, silk, fibroin, lysozyme, insulin"),
    ("carotenoid, carotenoids", "beta-carotene, β-carotene, carotene, lycopene, lutein, astaxanthin, zeaxanthin"),
    ("apatite, apatites", "hydroxyapatite, hydroxylapatite, fluorapatite, chlorapatite, bioapatite, ha, hap"),
    ("lipid, lipids", "cholesterol, phospholipid, phospholipids"),
    ("titania, tio2, titanium dioxide", "anatase, rutile, brookite"), ("silica, sio2, silicon dioxide", "quartz, cristobalite, tridymite, coesite, opal"),
    ("alumina, al2o3, aluminium oxide", "corundum, sapphire, ruby"), ("zirconia, zro2, zirconium dioxide", "baddeleyite"),
    ("caco3, calcium carbonate", "calcite, aragonite, vaterite"), ("fe2o3, iron oxide", "hematite, haematite, maghemite"),
    ("feooh, iron oxide", "goethite, lepidocrocite, akaganeite"), ("iron oxide", "magnetite, fe3o4"), ("sic, silicon carbide", "moissanite"),
    ("black phosphorus, bp", "phosphorene"), ("polyamide", "nylon"), ("tellurium, te", "tellurene"), ("antimony, sb", "antimonene"),
    ("bismuth, bi", "bismuthene"), ("arsenic", "arsenene"), ("silicon, si", "silicene"), ("germanium, ge", "germanene"), ("ultramarine", "sodalite"),
))
# With the letter the mineral is a certain one.
_PHASES = {("Fe2O3", "α"): "hematite, haematite", ("Fe2O3", "γ"): "maghemite", ("Al2O3", "α"): "corundum, sapphire, ruby",
           ("FeOOH", "α"): "goethite", ("FeOOH", "β"): "akaganeite", ("FeOOH", "γ"): "lepidocrocite"}
_AMINO_ACIDS = frozenset("phenylalanine tyrosine tryptophan proline hydroxyproline glycine alanine".split())
# What polymers and molecules without a formula in their name are made of: "O–Si–O" is no vibration of methylene blue, "amide II" none of cholesterol.
_MADE_OF = {word: frozenset(atoms.split()) for atoms, words in (
    ("C", "diamond, graphite, graphene"), ("Si", "silicon"), ("B N", "hBN"),
    ("C H", "polystyrene, polyethylene, polypropylene, pentacene, rubrene, benzene, toluene, naphthalene, anthracene"),
    ("C H O", "PET, PMMA, polycarbonate, PVA, PEG, PLA, polylactic acid, poly(lactic acid), polylactide, PCL, polycaprolactone, cellulose, starch, lignin, "
              "glucose, sucrose, cholesterol, ibuprofen, aspirin, ethanol, methanol, acetone, carotenoid, carotenoids, carotene"),
    ("C H N", "polyaniline, polypyrrole, melamine, acetonitrile, pyridine"),
    ("C H N O", "PVP, polyamide, nylon, polyimide, polyurethane, chitin, chitosan, caffeine, paracetamol, urea, phenylalanine, tryptophan, tyrosine, glycine, nile red"),
    ("C H N O P", "DNA, RNA, lipid, lipids, phospholipid, phospholipids"), ("C H N O S", "protein, proteins"), ("C H O Si", "PDMS"),
    ("C H S", "polythiophene, P3HT"), ("C H O S", "PEDOT, DMSO, dimethyl sulfoxide"), ("C H N S", "thiram"),
    ("C H F", "PVDF"), ("C F", "PTFE"), ("C H Cl", "PVC"),
    ("C H N Cl", "crystal violet, malachite green"), ("C H N O Cl", "rhodamine 6G, rhodamine B, nile blue"), ("C H N S Cl", "methylene blue"),
) for word in words.lower().split(", ")}


def _shown(word: str) -> str:
    """"Gypsum" at the start of a sentence is gypsum, "tungsten trioxide" is WO3."""
    low = " ".join(word.lower().split())
    return _ONE_NAME.get(low) or chemistry.formula_of_words(low) or (low if low in _KNOWN or is_mineral(low) or IN_WORDS.fullmatch(low) or _TWO_WORDS.fullmatch(low) else word)


def _kin(ways: Sequence[str], kinds: Sequence[str]) -> FrozenSet[str]:
    """The words that name no other material: the class it belongs to, or what belongs to the class, and what it is made of."""
    if letters := set(kinds) & set(_GREEK.values()):
        return frozenset(word for way in ways for letter in letters for word in _PHASES.get((way, letter), "").split(", ") if word)
    mine = {way.lower() for way in ways}
    words = mine | {word for way in mine for word in way.split()}                                # "silk fibroin", "bovine serum albumin"
    kin: Set[str] = set()
    for one, all_ in _FAMILIES:
        if words & all_:
            kin |= one
        elif mine & one:
            kin |= all_
    kin |= {chemistry.made_of(way) for way in ways if is_formula(way)}
    return frozenset(kin | (_AMINO_ACIDS if "protein" in kin | mine or "proteins" in mine else set()))


def _made_of(ways: Iterable[str], kin: FrozenSet[str]) -> FrozenSet[str]:
    ways = list(ways)
    if known := next(filter(None, (_MADE_OF.get(way.lower()) for way in ways)), None):
        return known
    atoms = {atom for way in ways for atom in (chemistry.elements(way) if is_compound(way) else chemistry.atoms_of_words(way))}
    return frozenset(atoms or {atom for way in kin for atom in chemistry.atoms_of_words(way)}                      # "calcite" is calcium carbonate
                     or next((_MADE_OF[word] for word in ("protein", "carotenoid", "carotene") if word in kin), ()))


# ---------------------------------------------------------------------------
# What was typed
# ---------------------------------------------------------------------------

class Asked(NamedTuple):
    """The material to look for."""
    names: Tuple[Tuple[str, ...], ...]          # each one with the other ways to write it
    kinds: Tuple[str, ...]                      # words of a search: "monolayer", "cubic", "(α OR alpha)"
    layers: Tuple[Tuple[str, ...], ...]         # "WS2" of "MoS2/WS2", but not what lies below
    pattern: Pattern[str]                       # where a text names it
    below: FrozenSet[str]                       # what else was typed: the substrate, the other layer
    is_carbon: bool
    kin: FrozenSet[str]                         # "protein" for collagen: no other material
    atoms: FrozenSet[str]                       # what it is made of, when that is known


_ON = re.compile(r"\s*(?:[/@;,]|\+(?=\s|[A-Z(])|(?<!\S)(?:(?:grown|deposited|transferred|exfoliated|supported|coated)\s+)?"
                 r"(?:on|onto|over|and|with|su|con|e|auf|und|mit|sur|et|avec|sobre|y)(?!\S))\s*")
_BELOW = re.compile(r"\b(?:on|onto|over|su|auf|sur|sobre)\b")
_SUBSTRATE = {"SiO2", "Si", "silicon", "sapphire", "glass", "quartz", "mica", "Al2O3"}
# Words about the sample. The first ones matter in a search: a cubic crystal has other peaks than a hexagonal one.
_KIND = set("monoclinic cubic tetragonal hexagonal orthorhombic trigonal rhombohedral triclinic amorphous crystalline polycrystalline "
            "monolayer bilayer trilayer multilayer few-layer bulk single-walled double-walled multi-walled".split())
_SAMPLE = set("thin thick film films flake flakes layer layers powder powders pure synthetic natural wafer wafers substrate substrates sample samples specimen "
              "exfoliated grown cvd pvd mbe ald pristine nanoparticle nanoparticles nps nanowire nanowires nanosheet nanosheets nanorod nanorods nanocrystal "
              "nanocrystals nanostructure nanostructures nanoflake nanoflakes quantum dot dots particle particles pellet pellets coating coatings membrane membranes "
              "plate plates device devices reference standard commercial strained doped undoped defective oxidized oxidised reduced new old my our the a an "
              "nanopowder micropowder ceramic ceramics glass".split())
# What follows them is about the sample too: "WO3 annealed at 500 °C", "WO3 from Anna".
_ABOUT_IT = set("from by at after before in of for under during annealed treated heated calcined sintered prepared synthesized synthesised made measured "
                "di del della da dopo prima".split())
_ALONE = {"crystal", "crystals", "single"}                  # "MoO3 crystal", but "crystal violet"
_SYSTEM = {"a": "amorphous", "c": "cubic", "h": "hexagonal", "m": "monoclinic", "t": "tetragonal", "o": "orthorhombic", "r": "rhombohedral"}
_GREEK = dict(alpha="α", beta="β", gamma="γ", delta="δ", epsilon="ε", theta="θ", kappa="κ", eta="η")
SPELT = {"aluminium": "aluminum", "sulfur": "sulphur", "sulfide": "sulphide", "caesium": "cesium"}
_POLYTYPE = r"(?:\d{1,2}[HTRC]['′]{0,2}|Td)"
_PREFIX = re.compile(rf"([αβγδεθκη]|[a-z]|{_POLYTYPE})[-\u2010-\u2015](?=[A-Z(])")
_AMOUNT = re.compile(r"(?<![\w.])\d+(?:\.\d+)?\s*(?:°\s*[CF]?|nm|[µμu]m|mm|min|h|hours?|wt|at|mol|mW|V|GPa|%)(?![A-Za-z0-9])|(?<![\w.])\d{2,}\s*[CK](?![A-Za-z0-9])")
_LOCANTS = re.compile(r"(?<![A-Za-z0-9])(?:(?:\d{1,2}[a-z]?['′]*|[NOS]['′]*),)+(?:\d{1,2}[a-z]?['′]*|[NOS]['′]*)-|\([^()\s]*,[^()\s]*\)")
_CODE = re.compile(r"[A-Za-z]?\d+[A-Za-z]{0,2}|[A-Za-z]")
_LOOK_LIKE_LATIN = str.maketrans("АВЕКМНОРСТХаеорсух", "ABEKMHOPCTXaeopcyx")          # Cyrillic
_COMMA = "\ue000"
_CARBON = re.compile(r"graph(?!oid)|(?<!hydro)carbon(?!at|yl)|nanotube|fuller|\bC60\b|\bC70\b|soot|(?:\b|bio)char(?:s|coal|red)?\b|CNTs?\b|\br?GO\b|HOPG|\bDLC\b", re.I)  # no polycarbonate


def asked(typed: str) -> Asked:
    """"monolayer MoS2 on SiO2/Si" is MoS2; silica and silicon lie below. "crystal violet" is one name, "hematite Fe2O3" are two."""
    text = _LOCANTS.sub(lambda m: m[0].replace(",", _COMMA), _cleaned(typed))
    ends = [(m.start(), m.end(), bool(_BELOW.search(m[0]))) for m in _ON.finditer(text)]
    starts = [(0, False)] + [(end, any(below for _, _, below in ends[:i + 1])) for i, (_, end, _) in enumerate(ends)]
    parts = [(*_names_in(text[start:stop]), below) for (start, below), stop in zip(starts, [end[0] for end in ends] + [len(text)])]
    first = next((i for i, (names, _, _) in enumerate(parts) if names), None)
    names, kinds, _ = parts[first] if first is not None else ((), (), False)
    ways = [way for name in names for way in name]
    others_ = {way for i, (more, _, _) in enumerate(parts) if i != first for name in more for way in name}
    layers = [name for i, (more, _, below) in enumerate(parts) if i != first and not below for name in more if not _SUBSTRATE & set(name)]
    return Asked(names, tuple(dict.fromkeys(_wanted(kind) for kind in kinds if kind not in ("2H", "crystalline"))), tuple(layers[:2]), _pattern(ways, kinds),
                 frozenset(shown for way in others_ for shown in (way, _shown(way))),
                 bool(_CARBON.search(" ".join(ways))), kin := _kin(ways, kinds), _made_of(ways, kin))


def _cleaned(typed: str) -> str:
    text = re.sub(r"[\u200b-\u200f\u202a-\u202e\ufeff$\\{}]", "", plain(typed[:300]))
    text = re.sub(r"(?<![A-Za-z])[A-Z][a-z]?:(?=[A-Z(])(?![A-Z][a-z]?(?![A-Za-z0-9(]))|(?<=[A-Za-z0-9)]):(?:H|[A-Z][a-z]?)(?![A-Za-z])|(?<=[a-z])\s?\([IVX]+\)", "", text)             # "a-Si:H", "Al:ZnO", "iron(III) oxide"
    text = re.sub(rf"(?<![A-Za-z])({'|'.join(_GREEK)})[\s-]+(?=(\()?[A-Z])", lambda m: _GREEK[m[1]] + "-", text)          # "beta-Ga2O3"
    text = re.sub(rf"(?<![A-Za-z])({'|'.join(_GREEK)})\s+(?=[a-z]{{4}})", r"\1-", text)                               # "beta carotene"
    text = re.sub(r"[^\w\s()\[\]/@;,.+·•∙'’′°%\u2010-\u2015-]", " ", re.sub("_", " ", text))
    text = " ".join(word.translate(_LOOK_LIKE_LATIN) if re.search("[A-Za-z0-9]", word) else word for word in text.split())
    words: List[str] = []
    for word in _AMOUNT.sub(" ", text).split():
        last = words[-1] if words else ""
        if is_compound(last + word) and (re.fullmatch(r"\d", word) and not last[-1].isdigit() or last == "C" and word == "60"
                                         or re.fullmatch(r"[A-Z][a-z]?\d*", last) and re.fullmatch(r"(?:O|S|Se|Te|N|C|P|Cl|Br|I|F)\d?", word)):
            words[-1] += word                                                                                    # "MoS_2", "Mo S2"
        else:
            words.append(word)
    return " ".join(words)


def _names_in(text: str) -> Tuple[Tuple[Tuple[str, ...], ...], Tuple[str, ...]]:
    """The names of a part, and the words that say of which kind it is."""
    sure: List[Tuple[str, ...]] = []
    unsure: List[Tuple[str, ...]] = []
    kinds: List[str] = []
    run: List[str] = []

    def end_of_name() -> None:
        name, is_sure = _name_of(run)
        if name:
            (sure if is_sure else unsure).append(name)
        run.clear()

    if len(known := bands.named_in(text)) == 1 and " " in text and re.fullmatch(rf"\s*(?:{known[0].written})\s*", text):             # "disolfuro di molibdeno"
        return (_ways_to_write(known[0].name),), ()
    for word in re.split(r"[\s,]+", text):
        word = word.replace(_COMMA, ",")
        word = word.strip(".,·•'’+-–[]") if not is_compound(word) else word
        bare = word if is_compound(word) else word.strip("()") if word[:1] == "(" or word.count("(") != word.count(")") else word
        prefix = _PREFIX.match(bare)
        formula = chemistry.written_right(bare[prefix.end():] if prefix else bare)
        if formula and bare not in ("h-BN", "hBN"):
            end_of_name()
            sure.append(_ways_to_write(chemistry.without_water(formula)))
            kinds += [prefix[1]] if prefix and (prefix[1] in _SYSTEM or not "a" <= prefix[1] <= "z") else []
        elif prefix and bare[prefix.end():] in ELEMENTS:                                                         # "a-Si"
            end_of_name()
            kinds.append(prefix[1])
            sure.append(_ways_to_write(bare[prefix.end():]))
        elif re.fullmatch(_POLYTYPE, bare):
            kinds.append(bare)
        elif not re.search(r"[^\W_]", bare) or bare.lower() in ("and", "or", "not") or re.search(r"\w-(?:doped|rich|poor|free|based|coated|decorated|modified|capped|treated)$", bare):
            continue
        elif bare in ELEMENTS and bare == text.strip():                                                          # "In"
            run.append(bare)
        elif bare.lower() in _KIND:
            end_of_name()
            kinds.append(bare.lower())
        elif bare.lower() in _SAMPLE or bare.lower() in _ABOUT_IT:
            end_of_name()
        else:
            run.append(bare)
    end_of_name()
    names = tuple(dict.fromkeys(sure or unsure[:1]))[:3]
    return names, tuple(kinds) if names else ()


def _name_of(run: Sequence[str]) -> Tuple[Tuple[str, ...], bool]:
    """The name that some words in a row are, and whether it is surely one of a material. "strained graphene from Anna": graphene."""
    if len(run) == 1 and run[0] in ELEMENTS:
        return _ways_to_write(run[0]), len(run[0]) > 1
    name = " ".join(run)
    name += ")" * (name.count("(") - name.count(")"))                                                            # "poly(lactic", "acid"
    known = [_is_known(word) for word in run]
    if any(known) or _TWO_WORDS.search(name) or IN_WORDS.search(name):
        words = [word for word, is_known in zip(run, known) if is_known or chemistry.names_a_substance(word) or _TWO_WORDS.search(name)]
        return _ways_to_write(" ".join(words)), True
    if not any(len(re.sub(r"[^\w]|\d", "", word)) > 1 and (word in ("R6G",) or not _CODE.fullmatch(word)) for word in run) or set(map(str.lower, run)) <= _ALONE:
        return (), False
    return _ways_to_write(name), False


def _is_known(word: str) -> bool:
    low = re.sub(r"^(?:[DL]{1,2}|[αβγ]|alpha|beta|gamma)-", "", word.lower())
    return low in _KNOWN or is_mineral(low) or low in _ONE_NAME or bool(_SHORT.fullmatch(word) or not is_formula(word) and bands.named_in(word))


def _ways_to_write(name: str) -> Tuple[str, ...]:
    """"PS" is polystyrene too, "grafene" is graphene, "β-carotene" is beta-carotene, "titanium dioxide" is TiO2, "Te" is tellurium."""
    if name in ELEMENTS:
        words = (ELEMENTS[name], SPELT.get(ELEMENTS[name], ELEMENTS[name]))
        return tuple(dict.fromkeys(words if len(name) == 1 or name in ("In", "As", "Be", "He", "No") else (name, *words)))
    if is_compound(name):
        whole = re.sub(rf"(?:{_HYPHEN}|\+|±)[xyzδ]$", "", name)                                                 # "WO3-x" is WO3 too
        return tuple(dict.fromkeys((name, whole if is_compound(whole) else name, "hBN" if name == "BN" else name, *chemistry.salt_in_words(name))))
    known = bands.named_in(name) if re.fullmatch(r"[^\W\d_]+", name) and name.lower() not in _KNOWN else []            # not "graphene oxide", "diamond-like carbon"
    said = next((f"{letter}{name[len(word):]}" for word, letter in _GREEK.items() if name.lower().startswith(word + "-")),
                next((f"{word}{name[1:]}" for word, letter in _GREEK.items() if name.startswith(letter + "-")), name))
    # "PS" is polystyrene, but not every PS of a paper: a short name counts when it was typed, or when an article explains it.
    also = next((sorted((way for way in names if len(way) > 2), key=lambda way: (-len(way), way)) for names in _SAME if name.lower() in map(str.lower, names)), [])
    british = re.sub("aluminium|sulfur|sulfide|caesium", lambda m: SPELT[m[0]], name)
    ways = (name, _shown(name), said, re.sub(r"^[DL]{1,2}-", "", name), chemistry.formula_of_words(name), british,
            *(material.name for material in known if len(known) == 1), *also)
    return tuple(way for i, way in enumerate(ways) if way and way.lower() not in map(str.lower, ways[:i]))


def _wanted(kind: str) -> str:
    """In a search."""
    if letter := next((word for word, letter in _GREEK.items() if letter == kind), ""):
        return f"({kind} OR {letter})"
    return _SYSTEM.get(kind, kind.strip("'′")) if len(kind) == 1 else kind.strip("'′")


_HYPHEN = r"[-\u2010-\u2015\u2212]"


# "silicon carbide" is no silicon, "polyethylene glycol" no polyethylene, "lithium cobalt oxide" no cobalt oxide.
_LONGER = (r"(?![\s-]+(?:(?:mon|di|tri|tetr|pent|sesqui|per|hydr)?o?(?:oxide|sul(?:f|ph)ide|selenide|telluride|nitride|carbide|phosphide|arsenide|chloride|bromide|iodide|fluoride)"
           r"|terephthalate|glycol|naphthalate|sul(?:f|ph)onate|imine|nanotubes?|black|quantum dots?)(?![a-z]))")


def _pattern(names: Iterable[str], kinds: Sequence[str] = ()) -> Pattern[str]:
    ways: List[str] = []
    # Asked for γ-Fe2O3, "α-Fe2O3" is another material.
    other_kinds = "".join(rf"(?<!{letter}[-\u2010-\u2015])" for letter in _GREEK.values() if letter not in kinds) if set(kinds) & set(_GREEK.values()) else ""
    if types := [kind for kind in kinds if re.fullmatch(_POLYTYPE, kind)]:
        other_kinds += "".join(rf"(?<!{kind}[-\u2010-\u2015])" for kind in ("1T", "1T'", "1T′", "2H", "3R", "Td", "3C", "4H", "6H") if kind.replace("′", "'") not in types)
    for name in names:
        if name in ELEMENTS:
            ways.append(rf"(?<![A-Za-z0-9\u2010-\u2015=≡-]){name}(?![A-Za-z0-9\u2010-\u2015=≡+-])")
        elif is_formula(name):
            ways.append(rf"(?<![A-Za-z0-9]){other_kinds}{_HYPHEN.join(map(re.escape, re.split(_HYPHEN, name)))}(?![A-Za-z0-9])")
            ways += [words] if (words := chemistry.words_of_formula(name)) else []
        else:
            ways.append(r"(?i:(?<![A-Za-z])" + r"[\s()\u2010-\u2015\u2212-]+".join(re.escape(word) for word in re.split(r"[\s\u2010-\u2015\u2212-]+", name)) + r"(?:e?s)?(?![A-Za-z]))" + _LONGER)
            ways += [formula] if (formula := chemistry.pattern_of_words(name)) else []
    return re.compile("|".join(dict.fromkeys(ways)) or r"(?!)")


# ---------------------------------------------------------------------------
# What a text names
# ---------------------------------------------------------------------------

_ORGANIC = set("C H N O F S P Cl".split())
_CHEMICALS = set("H2O N2 O2 H2 CO2 NH3 HCl NaOH KOH HNO3 H2SO4 H2O2 HF D2O CO NO NO2 H2S SO2 CH4".split())
# "VO43" is what is left of VO4³⁻.
_ION = re.compile(r"(?:C|N|P|S|B|Si|As|Cl)O[2-4]|[A-Z][a-z]?O[4-8]|[A-Z][a-z]?O(?:3[12]|4[1-4]|6[1-8])|[A-Z][a-z]?2O7[1-6]?"
                  r"|NH4|CH[2-4]|C[HNOS]|[NOSP]H|M[A-Z]?X\d?")
_FORMULA = re.compile(r"(?<![A-Za-z0-9])((?:[A-Z][a-z]?(?:\d{0,2}\.\d{1,2}(?!H2O)|\d{0,2})){2,6})(?![A-Za-z0-9])")


_SYMBOL = "|".join(symbol for symbol in ELEMENTS if len(symbol) == 2 or symbol in "CNOPSKVWYBF")


class Named(NamedTuple):
    start: int
    end: int
    word: str


def _is_a_thing(m, text: str) -> bool:
    """Of the short names: "Ag" can be a symmetry and the "Si" of "Si–O–Si" is an end of a bond."""
    before, after = text[max(0, m.start() - 40):m.start()], text[m.end():]
    if m[0] in ELEMENTS and (re.search(rf"\b(?:{_SYMBOL}),\s(?:and\s)?$|\b(?:{_SYMBOL})\sand\s$", before) or re.match(rf",?\s(?:and\s)?(?:{_SYMBOL})\b(?![-\u2010-\u2015])", after)):
        return False                                                                                 # "The elements found are Ca, Si and Cu"
    if m[0] in ("Ag", "Au", "Cu", "Te", "Ge", "Se", "Bi", "Sb", "BP", "GO") and not (
            re.match(r"\s*(?:NPs?|nano|substrate|film|electrode|foil|particles?|crystal|sheet|flake)" + ("" if m[0] in ("Ag", "Au") else r"|\s*(?:peak|/)"), after)
            or re.search(r"(?:modes?|peaks?|bands?|phonons?|vibrations?|signals?)\s+(?:of|from|due to|related to)\s+(?:the\s+)?(?:\w+\s+)?$"
                         r"|\b(?:bulk|elemental|metallic|trigonal|crystalline|amorphous)\s+$", before)):
        return False
    return len(m[0]) > 2 or not (re.match(r"[-\u2010-\u2015\u2212=≡+]\s?[A-Z]", after)
                                 or re.search(r"[A-Za-z\d][-\u2010-\u2015\u2212=≡]\s?$", before[-3:]))


def formulas(text: str) -> List[Named]:
    """Not ions, gases and what one washes with; nor "CVD"."""
    return [Named(m.start(), m.end(), m[1]) for m in _FORMULA.finditer(text)
            if _atoms(m[1]) <= set(ELEMENTS) and re.search(r"\d|[a-z]", m[1]) and m[1] not in _CHEMICALS
            and not re.search(r"[A-Za-z]0(?![.\d])", m[1]) and not chemistry.is_an_alloy(m[1])               # "BW0" is a sample
            and (m[1] == "SiO2" or not _ION.fullmatch(m[1]))]


def _atoms(formula: str) -> Set[str]:
    return set(re.findall(r"[A-Z][a-z]?", formula))


def materials(text: str, short: Dict[str, str] = {}) -> List[Named]:
    """Every material of a text: formulas, minerals, substrates, polymers, molecules. ``short``: the abbreviations of the article."""
    found = [Named(m.start(), m.end(), m[0]) for m in _TWO_WORDS.finditer(text)]
    found += [Named(m.start(), m.end(), m[0]) for m in IN_WORDS.finditer(text) if not re.match("(?:hydrogen|carbon|nitrogen|sul(?:f|ph)ur)", m[0], re.I)]
    taken = [(name.start, name.end) for name in found]
    found += [Named(m.start(), m.end(), m[0]) for m in re.finditer("[A-Za-z]{3,}", text)
              if (m[0].lower() in _KNOWN or is_mineral(m[0])) and not any(start <= m.start() < end for start, end in taken)]
    found += [Named(m.start(), m.end(), m[0]) for m in _SHORT.finditer(text) if m[0] not in short and _is_a_thing(m, text)]
    if short:
        found += [Named(m.start(), m.end(), short[m[0]]) for m in re.finditer(rf"(?<![A-Za-z0-9])(?:{'|'.join(map(re.escape, short))})(?![A-Za-z0-9])", text)]
    return found + [formula for formula in formulas(text) if not _atoms(formula.word) <= _ORGANIC and formula.word not in short]


_LIES_ON = re.compile(r"\b(?:on|onto)\s+(?:an?\s+|the\s+|top of\s+)?(?:[\w./-]+\s+){0,3}(?:[\w.-]+\s?/\s?){0,2}$")


class Other(NamedTuple):
    """Another material of a text."""
    at: int                                     # its middle
    written: str
    shown: str


def others(text: str, mine: Pattern[str], kin: FrozenSet[str] = frozenset(), short: Dict[str, str] = {}) -> List[Other]:
    """The other materials of a plain text. In "MoS2 on SiO2/Si" there is none: that is where the sample lies."""
    own = [m.span() for m in mine.finditer(text)]
    written = {chemistry.made_of(text[start:end]) for start, end in own if is_formula(text[start:end])} | kin
    return [Other((name.start + name.end) // 2, name.word.lower(), _shown(name.word)) for name in materials(text, short)
            if name.word.lower() not in kin and _shown(name.word).lower() not in kin and not (is_formula(name.word) and chemistry.made_of(name.word) in written)
            and not any(start < name.end and name.start < end for start, end in own)
            and not _LIES_ON.search(text[max(0, name.start - 45):name.start])]


def beside(text: str, mine: Pattern[str]) -> FrozenSet[str]:
    """What a plain text writes right next to the name of the material: "calcite (CaCO3)", "anatase TiO2". Never two formulas."""
    own = list(mine.finditer(text))
    gap = re.compile(r"\s*[(\[]?\s*(?:[αβγδεθ]-?|phase\s|polymorph\s)?\s*")
    return frozenset(
        name.word.lower() for name in (materials(text) if own else ()) for m in own
        if (name.end <= m.start() or m.end() <= name.start) and is_formula(name.word) != is_formula(m[0])
        and gap.fullmatch(text[name.end:m.start()] if name.end <= m.start() else text[m.end():name.start]))


def also_called(passages: Sequence[Passage], mine: Pattern[str]) -> Pattern[str]:
    """With the short names that an article gives: "methylene blue (MB)", "zinc oxide (ZnO)". But "MoSe2 (MoS2)" are two materials."""
    short = set()
    for passage in passages:
        if passage.kind == "row" or "(" not in passage.text:
            continue
        text = plain(passage.text)
        for m in re.finditer(rf"({mine.pattern})\s*\(\s*([A-Za-zα-ω][A-Za-z0-9α-ω-]{{1,9}})\s*(?:[.·•∙⋅*]\s?[\d.]*H2O\s*)?[),;]", text):
            name = re.sub(r"^[a-zα-ω]-", "", m[2])
            is_real = bool(_FORMULA.fullmatch(name) and _atoms(name) <= set(ELEMENTS) and re.search(r"\d|[a-z]", name))
            before = re.search(r"(?:[a-z]+[\s-]){0,3}$", text[:m.start()])[0]                                    # "laser-induced graphene (LIG)"
            if not is_formula(m[1]) if is_real else _stands_for(name, m[1]) or any(
                    _stands_for(name, before[at.start():] + m[1]) and before[at.start()].lower() == name[0].lower() for at in re.finditer(r"\b[a-z]", before)):
                short.add(name)
    return re.compile("|".join([mine.pattern, *(rf"(?<![A-Za-z0-9]){re.escape(name)}(?![A-Za-z0-9])" for name in sorted(short))])) if short else mine


def _stands_for(short: str, name: str) -> bool:
    letters = iter(name.lower())
    return (all(letter in letters for letter in re.sub(r"[^a-z]", "", short.lower()))
            and (sum(letter.isupper() or letter.isdigit() for letter in short) >= 2 or short in ELEMENTS))


_IN_BRACKETS = re.compile(r"((?:[\w'’,-]+[\s-]+){0,4}[\w'’-]{3,})\s*\(\s*([A-Z][A-Za-z0-9-]{1,7})\s*[),;]")
_A_COMPOUND = re.compile(rf"{IN_WORDS.pattern}|\b(?:\w+ate|\w+ide|poly\w+|\w+cyanine|\w*porphyrin|\w+thiol|\w+phenol|\w+ acid|blue|violet|green|rhodamine \w+|\w+oxide)$", re.I)


def short_names(passages: Sequence[Passage], mine: Pattern[str]) -> Dict[str, str]:
    """The abbreviations an article gives to other materials: {"LCO": "lithium cobalt oxide", "CV": "crystal violet"}; not "Raman spectroscopy (RS)"."""
    found: Dict[str, str] = {}
    for passage in passages:
        if passage.kind == "row" or "(" not in passage.text:
            continue
        for m in _IN_BRACKETS.finditer(plain(passage.text)):
            words = m[1].split()
            for count in range(1, len(words) + 1):                              # the fewest words that the letters stand for
                name = " ".join(words[-count:])
                if name[0].lower() == m[2][0].lower() and _stands_for(m[2], name):
                    if (_A_COMPOUND.search(name) or materials(name)) and not mine.search(name) and not is_compound(m[2]):
                        found[m[2]] = name
                    break
    return found
