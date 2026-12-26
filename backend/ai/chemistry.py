"""
Formulas, elements and names of compounds, as papers and people write them.
"""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

_WORDS = """
    H hydrogen He helium Li lithium Be beryllium B boron C carbon N nitrogen O oxygen F fluorine Ne neon Na sodium Mg magnesium Al aluminium
    Si silicon P phosphorus S sulfur Cl chlorine Ar argon K potassium Ca calcium Sc scandium Ti titanium V vanadium Cr chromium Mn manganese
    Fe iron Co cobalt Ni nickel Cu copper Zn zinc Ga gallium Ge germanium As arsenic Se selenium Br bromine Kr krypton Rb rubidium
    Sr strontium Y yttrium Zr zirconium Nb niobium Mo molybdenum Tc technetium Ru ruthenium Rh rhodium Pd palladium Ag silver Cd cadmium
    In indium Sn tin Sb antimony Te tellurium I iodine Xe xenon Cs caesium Ba barium La lanthanum Ce cerium Pr praseodymium Nd neodymium
    Sm samarium Eu europium Gd gadolinium Tb terbium Dy dysprosium Ho holmium Er erbium Tm thulium Yb ytterbium Lu lutetium Hf hafnium
    Ta tantalum W tungsten Re rhenium Os osmium Ir iridium Pt platinum Au gold Hg mercury Tl thallium Pb lead Bi bismuth Th thorium U uranium
""".split()
ELEMENTS: Dict[str, str] = dict(zip(_WORDS[::2], _WORDS[1::2]))
_SYMBOLS = {name: symbol for symbol, name in ELEMENTS.items()} | {
    "aluminum": "Al", "sulphur": "S", "cesium": "Cs", "ferric": "Fe", "ferrous": "Fe", "cuprous": "Cu", "cupric": "Cu", "stannic": "Sn"}
_ANIONS = {"oxide": "O", "sulfide": "S", "sulphide": "S", "selenide": "Se", "telluride": "Te", "nitride": "N", "carbide": "C", "phosphide": "P",
           "arsenide": "As", "chloride": "Cl", "bromide": "Br", "iodide": "I", "fluoride": "F"}
_HOW_MANY = {"mon": 1, "mono": 1, "di": 2, "tri": 3, "tetra": 4, "penta": 5}
_ANION_OF = {symbol: name for name, symbol in _ANIONS.items() if name != "sulphide"}


# ---------------------------------------------------------------------------
# Formulas
# ---------------------------------------------------------------------------

_MANY = r"(?:\d*\.?\d+)?(?:[-+\u2010-\u2015\u2212]?[xyzδ](?![a-z]))?"
_ATOM = rf"(?:(?:{'|'.join(sorted(ELEMENTS, key=lambda symbol: -len(symbol)))}|Tx(?![a-z])){_MANY})"
_GROUP = rf"\((?:{_ATOM}|[,/])+\){_MANY}"
_WHOLE = re.compile(rf"(?:{_ATOM}|{_GROUP}|\[(?:{_ATOM}|{_GROUP})+\]{_MANY})+")
_WATER = re.compile(r"\s?[·.•∙⋅]\s?\d*(?:\.\d+)?H2O$")
# Two capitals are seldom a compound: "PS", "GO", "CV".
_ONLY_CAPITALS = {"BN", "KI", "VN", "VO", "UO", "WC", "WB", "KCN", "KOH", "KF", "BAS"}


def is_formula(word: str) -> bool:
    """Whether a word looks like a formula, also "CVD": a rough test."""
    return bool(re.search(r"[A-Za-z]\d|[a-z][A-Z]|[A-Z][a-z]?[A-Z]", word))


def elements(formula: str) -> List[str]:
    return list(dict.fromkeys(atom for atom in re.findall(r"[A-Z][a-z]?", formula) if atom in ELEMENTS))


def is_compound(word: str) -> bool:
    """"MoS2", "Ca10(PO4)6(OH)2", "Pb(Zr,Ti)O3", "La1-xSrxMnO3", "C60"; not "A2", "PVC", "S1"."""
    bare = _WATER.sub("", word)
    if not _WHOLE.fullmatch(bare):
        return False
    if len(elements(bare)) < 2:
        return bool(re.fullmatch(r"C(?:60|70|76|78|84)|S8|P4", bare))
    return bool(re.search(r"[a-z\d]", bare)) or bare in _ONLY_CAPITALS


def made_of(formula: str) -> str:
    """What a formula is made of, in one order: "BiClO" and "BiOCl" are the same."""
    return "".join(sorted(re.findall(r"[A-Z][a-z]?[\d.]*", formula)))


_METALS = set("Li Na Mg Al K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Cs Ba La Ce Pr Nd Sm Eu Gd Tb Dy Ho Er Tm Yb Lu "
              "Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Th U".split())


def is_an_alloy(formula: str) -> bool:
    """"ZnBi", "NiFe": metals alone, which have no peaks to speak of."""
    return set(elements(formula)) <= _METALS


def without_water(formula: str) -> str:
    return _WATER.sub("", formula)


# What is not taken for a formula when it is typed in small letters without a digit: "tin", "gap", "coo".
_SMALL_LETTERS = {name.lower(): name for name in
                  "ZnO GaN SiC NaCl KCl KBr CuO NiO FeO MgO CaO CdS CdSe CdTe ZnS ZnSe ZnTe PbS PbSe PbTe AlN InP InAs GaAs InSe GaSe GaS SnO SnS SnSe".split()}


def written_right(word: str) -> str:
    """"wo3" -> "WO3", "MOS2" -> "MoS2"; "" for what is no formula."""
    if is_compound(word):
        return word
    if word.lower() in _SMALL_LETTERS and (word.islower() or word.isupper()):
        return _SMALL_LETTERS[word.lower()]
    if not re.fullmatch(r"(?:[a-z]+|[A-Z]+)\d[A-Za-z\d]*|[A-Za-z\d]*\d", word) or not (word.islower() or word.upper() == word) or not re.search("[A-Za-z]", word):
        return ""
    small, ways = word.lower(), [(0, "")]
    done: List[str] = []
    while ways:
        at, written = ways.pop()
        if at == len(small):
            done.append(written)
            continue
        for length in (2, 1):
            symbol = small[at:at + length].capitalize()
            if len(symbol) == length and symbol in ELEMENTS:
                count = re.match(r"\d*", small[at + length:])[0]
                ways.append((at + length + len(count), written + symbol + count))
    light = "O S Se Te N C P F Cl Br I H".split()
    done = [way for way in done if is_compound(way) and (atoms := re.findall("[A-Z][a-z]?", way))[-1] in light and len(atoms) == len(set(atoms))]
    return min(done, key=lambda way: (len(elements(way)), -len(elements(way)[0]), way), default="")


# ---------------------------------------------------------------------------
# Compounds in words
# ---------------------------------------------------------------------------

_ELEMENT = "|".join(sorted(_SYMBOLS, key=lambda name: -len(name)))
_ANION = "|".join(_ANIONS)
# "zinc oxide", "tungsten(VI) oxide", "molybdenum disulfide", "lithium cobalt oxide"
IN_WORDS = re.compile(rf"(?<![\w-])(?P<metals>(?:(?:{_ELEMENT})(?:\s?\([IVX]+\))?[\s-]){{1,4}})(?P<many>(?:mono?|di|tri|tetra|penta|sesqui|hepta|hexa)?)(?P<anion>{_ANION})(?![a-z])", re.I)


def pattern_of_words(name: str) -> str:
    """How a compound that was asked for in words is written as a formula: "zinc oxide" -> Zn, some, O, some."""
    if m := _A_SALT.fullmatch(name):
        return rf"(?<![A-Za-z0-9]){_SYMBOLS[m[1].lower()]}\d?\(?{_SALTS[m[2].lower()]}(?:\)\d)?(?![A-Za-z0-9])"
    if not (m := IN_WORDS.fullmatch(name)) or len(metals := re.findall(_ELEMENT, m["metals"].lower())) != 1:
        return ""
    many = _HOW_MANY.get(m["many"].lower(), "")
    return rf"(?<![A-Za-z0-9]){_SYMBOLS[metals[0]]}{'' if many else '[0-9.]*'}{_ANIONS[m['anion'].lower()]}{many if many != 1 else ''}{'' if many else '[0-9.]*'}(?![A-Za-z0-9])"


def formula_of_words(name: str) -> str:
    """"titanium dioxide" -> "TiO2"; "" for "zinc oxide", which does not say how many."""
    m = IN_WORDS.fullmatch(name)
    if not m or not (many := _HOW_MANY.get(m["many"].lower())) or len(metals := re.findall(_ELEMENT, m["metals"].lower())) != 1:
        return ""
    return f"{_SYMBOLS[metals[0]]}{_ANIONS[m['anion'].lower()]}{many if many > 1 else ''}"


# Of these there is no second compound, so papers leave out how many: "zinc oxide", but "copper oxide" can be CuO and Cu2O.
_ONLY_ONE = set("ZnO CdO NiO MgO TiO2 ZrO2 HfO2 CeO2 WO3 Al2O3 Ga2O3 In2O3 GaN AlN InN BN Si3N4 TiN SiC TiC B4C ZnS CdS PbS ZnSe CdSe PbSe ZnTe CdTe PbTe "
                "Bi2Te3 Bi2Se3 Sb2Te3 NaCl KCl".split())


_SALTS = {"titanate": "TiO3", "zirconate": "ZrO3", "niobate": "NbO3", "tantalate": "TaO3", "carbonate": "CO3", "sulfate": "SO4", "sulphate": "SO4",
          "phosphate": "PO4", "tungstate": "WO4", "molybdate": "MoO4", "vanadate": "VO4", "chromate": "CrO4", "nitrate": "NO3"}
_A_SALT = re.compile(rf"({_ELEMENT})[\s-]({'|'.join(_SALTS)})", re.I)


def atoms_of_words(name: str) -> List[str]:
    """"zinc oxide" -> ["Zn", "O"], "sodium nitrate" -> ["Na", "N", "O"]."""
    if m := _A_SALT.fullmatch(name):
        return [_SYMBOLS[m[1].lower()], *elements(_SALTS[m[2].lower()])]
    if m := IN_WORDS.fullmatch(name):
        return [*(_SYMBOLS[metal] for metal in re.findall(_ELEMENT, m["metals"].lower())), _ANIONS[m["anion"].lower()]]
    return []


def salt_in_words(formula: str) -> Tuple[str, ...]:
    """"NaNO3" -> ("sodium nitrate",): of a salt many papers write the name only."""
    m = re.fullmatch(rf"([A-Z][a-z]?)\d?({'|'.join(_SALTS.values())})", formula)
    return tuple(f"{ELEMENTS[m[1]]} {salt}" for salt, acid in _SALTS.items() if acid == m[2]) if m and m[1] in ELEMENTS else ()


def words_of_formula(formula: str) -> str:
    """The other way round, as a pattern: "WO3" is "tungsten oxide" and "tungsten trioxide", but no "tungsten dioxide"."""
    for salt, acid in _SALTS.items():
        if m := re.fullmatch(rf"([A-Z][a-z]?)\d?(?:{acid}|\({acid}\)\d)", formula):
            return rf"(?i:(?<![\w-])(?:{'|'.join(name for name, symbol in _SYMBOLS.items() if symbol == m[1])})[\s-]{salt.replace('sulf', 'sul(?:f|ph)')}(?![a-z]))"
    if not (m := re.fullmatch(r"([A-Z][a-z]?)(\d*)([A-Z][a-z]?)(\d*)", formula)) or m[1] not in ELEMENTS or m[3] not in _ANION_OF:
        return ""
    metal = "|".join(name for name, symbol in _SYMBOLS.items() if symbol == m[1])
    anion = "sul(?:f|ph)ide" if m[3] == "S" else _ANION_OF[m[3]]
    many = "|".join(word for word, count in _HOW_MANY.items() if count == int(m[4] or 1)) if not m[2] else "sesqui" if (m[2], m[4]) == ("2", "3") else ""
    before = "".join(rf"(?<!{name} )" for name in ("lithium", "sodium", "potassium", "barium", "strontium", "calcium", "zinc", "copper", "nickel", "cobalt",
                                                    "manganese", "iron", "bismuth", "lead", "indium", "gallium", "aluminium", "magnesium") if m[1] != _SYMBOLS[name])
    return rf"(?i:(?<![\w-])(?={metal})(?:{before})(?:{metal})(?:\s?\([ivx]+\))?[\s-](?:{many or '(?!)'}){'?' if formula in _ONLY_ONE else ''}{anion}(?![a-z]))"


# ---------------------------------------------------------------------------
# Minerals
# ---------------------------------------------------------------------------

# Words on "-ite" that are no minerals: ordinary words, rocks, meteorites, trade names, steels, ions that one washes with.
_NO_MINERAL = re.compile(
    r"(?:(?:in)?definite|(?:in|semi|non-?)?finite|opposite|apposite|\w*composite|despite|inspite|exquisite|\w*requisite|(?:on|off|anti|multi|inter|micro|nano|web|work|sub|single|dual|co)-?site|excite|ignite|expedite|favou?rite"
    r"|appetite|petite|(?:re)?write|\w*white|unite|invite|cite|quite|elite|polite|suite|\w*satellite|\w*crystallite"
    r"|\w*partite|metabolite|\w*parasite|trilobite|corallite|\w*neurite|\w*dendrite|leukocite|\w*nitrite|\w*sul(?:f|ph)ite|\w*phosphite|hypochlorite|dithionite"
    r"|\w*arsenite|\w*tellurite|\w*selenite|wurtzite|perovskite|spherulite|martensite|austenite|ferrite|pearlite|bainite|cementite|bakelite|loctite|fastlite|carbolite"
    r"|surelite|araldite|kovalite|fluorolite|cellulite|rachite|stalactite|stalagmite|granite|\w*andesite|dacite|dolerite|eclogite|kimberlite|serpentinite|anorthosite"
    r"|evaporite|ophiolite|quartzite|bauxite|bentonite|lignite|anthracite|peridotite|pegmatite|diorite|rhyolite|dunite|harzburgite|lherzolite|pyroxenite|amphibolite|granulite"
    r"|tonalite|syenite|trachyte|basanite|phonolite|\w*meteorite|\w*chondrite|aubrite|shergottite|nakhlite|howardite|eucrite|diogenite|ureilite|mesosiderite|pallasite"
    r"|stromatolite|microbialite|laterite|saprolite|dolomitite|zeolite|clathrate|termite|mite|kite|bite|rite|site|lite|spite|trite|smite)", re.I)


def is_mineral(word: str) -> bool:
    """"calcite", "Molybdenite", "birnessite"; not "composite", "granite" and "opposite"."""
    word = word.lower().removesuffix("s")
    return word.endswith("ite") and len(word) > 5 and not _NO_MINERAL.fullmatch(word)


def names_a_substance(word: str) -> bool:
    """Whether a word, typed next to the name of a material, belongs to the name: "carbide", "glycol", "phosphorus"."""
    low = word.lower()
    return low in _SYMBOLS or bool(re.search(r"(?:ide|ate|ite|ol|ine|ene|ane|one|yl|ose|ium|acid|-like|tubes?)$", low)
                                   or low in ("red", "black", "white", "violet", "blue", "green", "orange", "yellow"))
