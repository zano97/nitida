"""Peaks looked up in papers: what an article is taken to say, when papers agree, and when they are read."""
import asyncio
import re
import threading
import time

import httpx
import pytest

from ai import article, assistant, literature, peak_lookup, peak_names, peak_papers, reports
from ai.literature import LiteratureUnavailable
from ai.materials import asked, others, plain
from ai.references import Reference
from services.session import get_session_manager
from tests.conftest import SessionClient
from tests.test_assistant_reports import fit, session, spectrum


def xml(*body, title="A paper", more="", author=""):
    """An article as PubMed Central keeps it. Each title has its own author."""
    return f"""<article xmlns:mml="http://www.w3.org/1998/Math/MathML"><front>
      <journal-meta><journal-title-group><journal-title>Journal of Tests</journal-title></journal-title-group></journal-meta>
      <article-meta><article-id pub-id-type="doi">10.1/{re.sub(r"[^a-z0-9]", "", title.lower())}</article-id>
        <title-group><article-title>{title}</article-title></title-group>
        <contrib-group><contrib contrib-type="author"><name><surname>{author or title}</surname><given-names>Ann</given-names></name></contrib></contrib-group>
        <pub-date pub-type="epub"><year>2023</year></pub-date><pub-date pub-type="collection"><year>2024</year></pub-date>
        <volume>7</volume><fpage>11</fpage><lpage>19</lpage></article-meta></front>
      <body><sec>{"".join(f"<p>{text}</p>" for text in body)}{more}</sec></body></article>""".encode()


def reading(*body, material="MoS2", **more):
    return peak_papers.read(article.read(xml(*body, **more), "PMC1"), asked(material))


def names(text, material="MoS2", more=""):
    return {claim.place: claim.name for claim in reading(text, material=material, more=more).claims}


# ---------------------------------------------------------------------------
# What a sentence says
# ---------------------------------------------------------------------------

CM = "cm<sup>−1</sup>"


@pytest.mark.parametrize("text, found", [
    (f"The E<sub>2g</sub> and A<sub>1g</sub> modes are at 383 and 408 {CM}, respectively.", {383: "E2g", 408: "A1g"}),
    (f"Peaks at 383.5 {CM} (E<sup>1</sup><sub>2g</sub>) and 408 {CM} (A<sub>1g</sub>) are seen.", {383.5: "E2g¹", 408: "A1g"}),
    (f"The A<sub>1</sub>′ mode is at 404 {CM}.", {404: "A1'"}),
    (f"The band at 961 {CM} is assigned to the symmetric stretching of phosphate.", {961: "symmetric stretching"}),
    (f"The band at 1,350 {CM} is the D band.", {1350: "D"}),
    (f"The Si–O–Si bending gives a band at 464 {CM}.", {464: "Si–O–Si bending"}),
    ("The mode is at <inline-formula><mml:math><mml:mn>408</mml:mn><mml:mspace/><mml:msup><mml:mi>cm</mml:mi><mml:mrow>"
     "<mml:mo>−</mml:mo><mml:mn>1</mml:mn></mml:mrow></mml:msup></mml:math></inline-formula> (A<sub>1g</sub>).", {408: "A1g"}),
    # What moves and how it moves are one name.
    (f"The bands at 714 and 808 {CM} are the stretching vibrations of bridging O–W–O and terminal W–O bonds, respectively.",
     {714: "O–W–O stretching", 808: "W–O stretching"}),
    (f"The W–O–W and terminal W–O stretching bands at 714 and 808 {CM} are weaker.", {714: "W–O–W stretching", 808: "W–O stretching"}),
    (f"The peaks at 270 and 326 {CM} are the bending vibration of the W–O–W bond, and those at 712 and 808 {CM} the stretching vibration of the W–O–W bond.",
     {270: "W–O–W bending", 326: "W–O–W bending", 712: "W–O–W stretching", 808: "W–O–W stretching"}),
    (f"Bands at 1740 {CM} (ν(C=O)) and 1450 {CM} (δ(CH<sub>2</sub>)); the one at 940 {CM} is due to ν<sub>as</sub>(Si–O–Si).",
     {1740: "ν(C=O)", 1450: "δ(CH2)", 940: "νas(Si–O–Si)"}),
    (f"The ν(O–W–O) stretching mode (at 807 {CM} and 717 {CM}) is strong.", {807: "O–W–O stretching", 717: "O–W–O stretching"}),
    (f"Modes of the W–W bonds at 130, 187 and 219 {CM}, as well as O–O vibrations around 188 {CM}.", {130: "W–W", 187: "W–W", 219: "W–W", 188: "O–O"}),
    (f"The peaks at higher Raman shift values of 717 and 807 {CM} are stretching vibrations.", {717: "stretching", 807: "stretching"}),
    (f"Extra peaks due to O–W<sup>5+</sup>–O and W<sup>5+</sup>=O bonds appear at 330 and 450 {CM}, respectively.", {330: "O–W⁵⁺–O", 450: "W⁵⁺=O"}),
    (f"The bands at 324 and 367 {CM} are the asymmetric and symmetric bending of VO<sub>4</sub><sup>3−</sup>, respectively.",
     {324: "asymmetric bending", 367: "symmetric bending"}),
    (f"Peaks P9 (325 {CM}) and P10 (367 {CM}) are bending modes of VO<sub>4</sub> (B<sub>g</sub> symmetry) and (A<sub>g</sub> symmetry), respectively.",
     {325: "Bg", 367: "Ag"}),
    (f"The peak at 367 {CM} is δ<sub>as</sub>(VO<sub>4</sub><sup>3−</sup>), the one at 211 {CM} the external mode.", {367: "δas(VO4³⁻)", 211: "external mode"}),
    (f"The band at 710 {CM} is the V–O tensile vibration.", {710: "V–O tensile"}),
    (f"The peak at 210 {CM} is probably due to deformation of the lattice.", {210: ""}),
    # A name for each list of numbers, when it cannot be one for each number.
    (f"There are peaks at low (270, 326 and 376 {CM}) and at high wavenumbers (713 and 806 {CM}) for bending modes and stretching modes, respectively.",
     {270: "", 326: "", 376: "", 713: "", 806: ""}),
    (f"The peaks at low (270, 326 and 376 {CM}) and high wavenumbers (639, 713 and 806 {CM}) are bending and stretching modes, respectively.",
     {270: "bending", 326: "bending", 376: "bending", 639: "stretching", 713: "stretching", 806: "stretching"}),
    # Three numbers next to two names: nobody can say which is which.
    (f"The peaks at 200, 383 and 408 {CM} are the E<sub>2g</sub> and A<sub>1g</sub> modes.", {200: "", 383: "", 408: ""}),
    # "n and m are the A of this and the B of that": each number has its name.
    (f"The bands at 1090 {CM} and 1490 {CM} are due to the 2LO phonon and to two-magnon scattering.", {1090: "2LO", 1490: "two-magnon"}),
    (f"The peaks at 272 and 807 {CM} are assigned to the bending of the O–W–O units and to the stretching of the W–O bonds.",
     {272: "O–W–O bending", 807: "W–O stretching"}),
    (f"The two strongest peaks, 272 and 807 {CM}, belong to a bending vibration of the bridging oxygen and a stretching vibration of the W–O bonds.",
     {272: "bending", 807: "W–O stretching"}),
    (f"The peaks at 383 and 408 {CM} correspond to the E<sub>2g</sub> mode, in which the atoms move in the plane, and to the A<sub>1g</sub> mode.",
     {383: "E2g", 408: "A1g"}),
    (f"The peaks at 144 and 994 {CM} are attributed to the lattice vibration of the layers and to the V=O stretching of the vanadyl.",
     {144: "lattice vibration", 994: "V=O stretching"}),
    (f"Two bands at 285 and 994 {CM} are attributed to the bending of V=O and to the stretching of the same bond.", {285: "V=O bending", 994: "stretching"}),
    (f"The peak at 408/384 {CM} is A<sub>1g</sub>/E<sub>2g</sub>.", {408: "A1g", 384: "E2g"}),
    (f"The mode of A<sub>1g</sub> symmetry at 408 {CM} is polarised, while E<sub>2g</sub> at 383 {CM} is not.", {408: "A1g", 383: "E2g"}),
    (f"The 408 {CM} mode, which corresponds to A<sub>1g</sub>, is weaker than that at 383 {CM}.", {408: "A1g", 383: ""}),
    (f"The A<sub>1</sub>(TO) and E(LO) modes are at 377 and 591 {CM}, respectively.", {377: "A1(TO)", 591: "E(LO)"}),
    (f"The band at 640 {CM} is the combination mode E<sub>2g</sub> + A<sub>1g</sub>.", {640: "E2g + A1g"}),
    (f"The band at 1580 {CM} is the G band and the one at 2700 {CM} the 2D band.", {1580: "G", 2700: "2D"}),
    (f"The peaks at 621 {CM} (C–C twisting of phenylalanine) and 853 {CM} (tyrosine) are weak.", {621: "C–C twisting", 853: "tyrosine"}),
    # A peak that moves was at both places.
    (f"The V=O stretching shifted from 1014 to 977 {CM}.", {1014: "V=O stretching", 977: "V=O stretching"}),
    (f"The A<sub>1g</sub> mode moves from 408 to 385 {CM} with the pressure.", {408: "A1g", 385: "A1g"}),
    # One name for two bands of the sentence.
    (f"The band at 332 {CM} and the weak band at 400 {CM} are the result of the ν<sub>2</sub> vibrations.", {332: "ν2", 400: "ν2"}),
    (f"The peak at 797 {CM} and another one at 838 {CM} can be assigned to antisymmetric stretching.", {797: "antisymmetric stretching", 838: "antisymmetric stretching"}),
    (f"The band at 332 {CM} and the A<sub>1g</sub> band at 400 {CM} are strong.", {332: "", 400: "A1g"}),
    (f"The band at 332 {CM} and the band at 400 {CM} are due to the E<sub>2g</sub> and to the A<sub>1g</sub> modes.", {332: "E2g", 400: "A1g"}),
    (f"The band at 332 {CM} is strong, and the band at 400 {CM} is due to the ν<sub>2</sub> vibration.", {332: "", 400: "ν2"}),
    # As many entries as numbers, also when the program does not know the name of each one.
    (f"Peaks near 223, 358, 434, 1007, and 1102 {CM} [O–B(1), OH–B(3), ν2(SO4), ν1(SO4), and ν3(SO4), respectively] are seen.",
     {223: "O–B", 358: "", 434: "ν2(SO4)", 1007: "ν1(SO4)", 1102: "ν3(SO4)"}),
    (f"The peaks at 150, 383 and 408 {CM} (laser line, E<sub>2g</sub> and A<sub>1g</sub>) are sharp.", {150: "", 383: "E2g", 408: "A1g"}),
    (f"The peaks at 150, 383 and 408 {CM} (E<sub>2g</sub> and A<sub>1g</sub>) are sharp.", {150: "", 383: "", 408: ""}),
    (f"The MoS<sub>2</sub> crystals are uniform, with four modes of E<sub>1g</sub>, E<sub>2g</sub>, A<sub>1g</sub> and A<sub>2u</sub> at 286, 383, 408 and 470 {CM}, respectively.",
     {286: "E1g", 383: "E2g", 408: "A1g", 470: "A2u"}),
    (f"There are peaks at 1130 and 1063 {CM} (C–C, symmetric and asymmetric stretching).", {1130: "symmetric stretching", 1063: "asymmetric stretching"}),
    (f"Peaks at 69, 94, and 195 {CM} are attributed to the PbS transverse optic (TO), mixed longitudinal and transverse acoustic (LA/TA), and longitudinal acoustic (LA) modes, respectively.",
     {69: "TO", 94: "", 195: "LA"}),
    (f"The modes are centred at 224 {CM} and 493 {CM} (A<sub>1g</sub>) and 244 {CM}, 293 {CM} and 411 {CM} (E<sub>g</sub>).",
     {224: "A1g", 493: "A1g", 244: "Eg", 293: "Eg", 411: "Eg"}),
    (f"There are peaks at 383 {CM} (E<sub>2g</sub>), 408 {CM} (A<sub>1g</sub>) and 450 {CM}.", {383: "E2g", 408: "A1g", 450: ""}),
    (f"The A'(MoSe<sub>2</sub>), E'(MoSe<sub>2</sub>), A(WSe<sub>2</sub>), and 2LA(WSe<sub>2</sub>) modes are at 240 {CM}, 285 {CM}, 250 {CM}, and 265 {CM} respectively.",
     {240: "A'", 285: "E'", 250: "", 265: "2LA"}),
    (f"There are peaks at 150, 236 (B<sub>1g</sub>), 333 (A<sub>2u</sub>) and 440 {CM}.", {150: "", 236: "B1g", 333: "A2u", 440: ""}),
    (f"The lattice (A<sub>g</sub>) and the peaks at 380 and 410 {CM} (the A<sub>g</sub> of a film", {380: "Ag", 410: "Ag"}),             # a bracket that never closes
    (f"The modes at 345 {CM}, 631 {CM} (B<sub>g</sub> modes) and 440 {CM} (A<sub>g</sub> mode) are seen.", {345: "Bg", 631: "Bg", 440: "Ag"}),
    (f"There are peaks at 1418 {CM} (CH<sub>2</sub>, wagging); 1305 and 1298 {CM} (CH<sub>2</sub>, twisting); 1506 and 1562 {CM} (C–N amide stretching).",
     {1418: "wagging", 1305: "twisting", 1298: "twisting", 1506: "C–N stretching", 1562: "C–N stretching"}),
    (f"The peaks at 74, 168, 686, 1146, and 1458 {CM} are attributed to Zn–N stretching, deformation of the ring, C–N stretching, and methyl bending, respectively.",
     {74: "", 168: "", 686: "", 1146: "", 1458: ""}),                                    # five numbers, four names
    (f"The peaks at 1350 {CM}, 1580 {CM}, and 1500 {CM} correspond to the D and G bands of graphite, and to amorphous carbon, respectively.", {1350: "D", 1580: "G", 1500: ""}),
    (f"In one the D, G and 2D bands are at 1344, 1567 and 2708 {CM}, respectively, while the other has bands at 1354, 1578 and 2717 {CM}.",
     {1344: "D", 1567: "G", 2708: "2D", 1354: "D", 1578: "G", 2717: "2D"}),
    (f"There are peaks at 150 {CM}, 236 {CM} (B<sub>1g</sub>), 345, 631 {CM} (B<sub>g</sub>) and 440 {CM} (A<sub>g</sub>).",
     {150: "", 236: "B1g", 345: "Bg", 631: "Bg", 440: "Ag"}),
    (f"The peaks at 72, 94, 109, 165 {CM} are assigned to the four allowed LO and TO modes E<sub>2</sub><sup>1</sup>(TO), A<sub>1</sub><sup>1</sup>(TO), A<sub>1</sub><sup>2</sup>(LO) and E<sub>2</sub><sup>2</sup>(TO), respectively.",
     {72: "E2¹(TO)", 94: "A1¹(TO)", 109: "A1²(LO)", 165: "E2²(TO)"}),
    # Longitudinal optical is LO.
    (f"The peak at 570 {CM} is due to longitudinal optical scattering of the Ni–O vibration.", {570: "LO"}),
    (f"The transverse optical and the longitudinal optical (LO) phonons are at 797 and 972 {CM}.", {797: "TO", 972: "LO"}),
    (f"The 250 and 600 {CM} peaks belong to the transversal and longitudinal acoustic modes, TA and LA, respectively.", {250: "TA", 600: "LA"}),
    (f"The peaks at 331, 384, and 584 {CM} correspond to the second-order (2E<sub>2</sub>(M)) mode, A<sub>1</sub> transverse optical (A<sub>1</sub>(TO)) mode, and E<sub>1</sub> longitudinal optical (E<sub>1</sub>(LO)) mode, respectively.",
     {331: "second-order", 384: "A1(TO)", 584: "E1(LO)"}),
    (f"Besides the bands at 1350 and 1580 {CM}, the folded transverse optic (FTO(1/2)) mode at 777 {CM} is mapped.", {1350: "", 1580: "", 777: "FTO"}),
    (f"The band at 150 {CM} is the E<sub>g</sub>(TO) mode, the other one the B<sub>2</sub> transverse optical (TO) one.", {150: "Eg(TO)"}),
    (f"The A<sub>1</sub> TO and E TO modes are found at 797 and 789 {CM}.", {797: "A1(TO)", 789: "E(TO)"}),
    (f"NiO shows 1P (570 {CM}), 2P (730 {CM}), 2LO (1090 {CM}) and 2M (1490 {CM}) bands.", {570: "1P", 730: "2P", 1090: "2LO", 1490: "2M"}),
    (f"We see a slight shift (ca. 20 {CM}) of the 2M mode.", {}),
    (f"There are peaks at 1300 and 1600 {CM} (D‐ and G‐band, respectively).", {1300: "D", 1600: "G"}),
    (f"The D‐ and G‐band peaks are at 1330 and 1590 {CM}, respectively.", {1330: "D", 1590: "G"}),
    (f"The D- and G-band peaks are at 1330 and 1590 {CM}, respectively.", {1330: "D", 1590: "G"}),
    (f"The G-band at 1590 {CM} and the 2D-band at 2700 {CM} are sharp.", {1590: "G", 2700: "2D"}),
    (f"It has a G-band and a 2D-band at 1585 and 2690 {CM}, respectively.", {1585: "G", 2690: "2D"}),
    (f"The two bands at 1300 and 1600 {CM} are known as the D (disorder) and G (graphitic) bands.", {1300: "D", 1600: "G"}),
    (f"The D′ band ({1620} {CM}), the G′ band ({2700} {CM}) and the 2D′ band ({3240} {CM}) are weak.", {1620: "D′", 2700: "G′", 3240: "2D′"}),
    (f"Besides the D-band of CeO<sub>2</sub> there are bands at 305 and 470 {CM}.", {305: "", 470: ""}),
    (f"The softening of the F<sub>2g</sub> mode comes with a broad feature around 600 {CM}, which belongs to the defect-induced mode (D).", {600: ""}),
    (f"The spectrum (Figure E) shows 2D peaks ∼ 2700 {CM}, G ∼ 1600 {CM}, and a negligible D peak.", {2700: "2D", 1600: "G"}),
    (f"There are bands at 644, 830, 1003 and 1033, 1127, 1200–1300 {CM} (Amide III) and 1660 {CM} (Amide I).", {644: "", 830: "", 1003: "", 1033: "", 1127: "", 1660: "Amide I"}),
    (f"The bands at 2945 and 2845 {CM} (CH<sub>2</sub> and C–H stretching, respectively) are weak.", {2945: "", 2845: "C–H stretching"}),
    (f"The full width at half-maximum values of the 2D and G bands were 37.8 ± 5.6 {CM} and 20.5 ± 6.9 {CM}, and the FWHM of the D peak is in the range 61–66 {CM}.", {}),
    (f"The width of the 2D peak (72.6 {CM}) suggests many layers.", {}),
    (f"The difference between the E<sub>2g</sub> (~383 {CM}) and A<sub>1g</sub> (~408 {CM}) modes grows, and so does the FWHM of the ν<sub>1</sub> band (~960 {CM}).", {383: "E2g", 408: "A1g", 960: "ν1"}),
    (f"The stretching vibration peak of the P–O bond is at 957 {CM}.", {957: "P–O stretching"}),
    (f"The 2M peak at 1490 {CM} is weak, and in 2M NaOH the one at 730 {CM} is lost.", {1490: "2M", 730: ""}),
    (f"The asymmetric stretching (v3(SO<sub>4</sub><sup>2−</sup>)) mode of the sulfate ion corresponds to the band at 1107 {CM}.", {1107: "v3(SO4²⁻)"}),
    # Δν is the shift itself, and what lies on the shoulder of a band is another one.
    (f"There are peaks at 344 {CM} (Δυ1), 379 {CM} (Δυ1) and 430 {CM} (Δν<sub>1</sub>).", {344: "", 379: "", 430: ""}),
    (f"The A<sub>1g</sub> shoulder peak at 581 {CM} is weaker than A<sub>1g</sub> at 625 {CM}.", {581: "", 625: "A1g"}),
    # A bond with a group, and a bond with its motion: one name each.
    (f"The bands at 852 {CM} (C–COO stretching), 1040 {CM} (C–CH<sub>3</sub> stretching) and 3620 {CM} (Si–OH stretching) are weak.",
     {852: "C–COO stretching", 1040: "C–CH3 stretching", 3620: "Si–OH stretching"}),
    (f"The O–C(O)–O stretching is at 880 {CM} and the Co–OH bending at 1150 {CM}.", {880: "O–C(O)–O stretching", 1150: "Co–OH bending"}),
    (f"The Si–O–Si symmetric stretching and the O–Si–O bending are at 800 and 460 {CM}, respectively.", {800: "Si–O–Si symmetric stretching", 460: "O–Si–O bending"}),
    (f"The C–H stretching in O–CH<sub>3</sub> is at 2840 {CM}, the C = O stretching at 1730 {CM}.", {2840: "C–H stretching", 1730: "C=O stretching"}),
    (f"The ν(Fe–CO) stretching is at 495 {CM}, the C–C skeletal stretching of the chain at 1130 {CM}.", {495: "Fe–CO stretching", 1130: "C–C skeletal stretching"}),
    (f"The band at 1030 {CM} is the P–O asymmetric stretching vibration (ν<sub>3</sub>).", {1030: "ν3"}),
    # A ring that breathes.
    (f"The peak at 1605 {CM} is the phenyl ring skeletal (C=C) stretching.", {1605: "phenyl ring skeletal (C=C) stretching"}),
    (f"The band at 1002 {CM} is the benzene ring breathing, and the one at 620 {CM} the deformation of the aromatic ring.",
     {1002: "benzene ring breathing", 620: "deformation of the ring"}),
    (f"The phenylalanine ring breathing is at 1003 {CM}.", {1003: "phenylalanine ring breathing"}),
    # Two names for many numbers, and words that only explain the names before them.
    (f"The bone shows its organic and phosphate bands at 430, 590, 850, 960 and 1070 {CM}.", {430: "", 590: "", 850: "", 960: "", 1070: ""}),
    (f"The peaks at 320, 460 and 700 {CM} are assigned to the bending and the stretching of the bond, indicating a deformation of the lattice.",
     {320: "", 460: "", 700: ""}),
    (f"The peaks at 320 and 460 {CM} are due to the bending and the stretching of the chain, representing the skeletal modes of the polymer.",
     {320: "bending", 460: "stretching"}),
    # What is said in another sentence or clause; "ca." and "et al." end none.
    (f"The stretching mode is strong. New peaks appear at 310 and 420 {CM}.", {310: "", 420: ""}),
    (f"The A<sub>1g</sub> mode is weak, while new peaks appear at 310 and 420 {CM}.", {310: "", 420: ""}),
    (f"The ν<sub>1</sub> band is clear in one sample, whereas the other one has strong features near 1040, 720 and 1380 {CM}.", {1040: "", 720: "", 1380: ""}),
    (f"The stretching mode lies at ca. 807 {CM}, as Lee et al. (2015) have found.", {807: "stretching"}),
    (f"The bending modes were found by Lee et al. at 270 and 326 {CM}.", {270: "bending", 326: "bending"}),
    # Letters with a dash that are no bond.
    (f"The I–V curve is flat, and there is a peak at 300 {CM}.", {300: ""}), (f"The band of C–S–H is at 668 {CM}.", {668: ""}),
    (f"With a C–S catalyst the peak at 700 {CM} is lost.", {700: ""}),
    (f"The C–S stretching is at 700 {CM}, and the N–N bond gives 1010 {CM}.", {700: "C–S stretching", 1010: "N–N"}),
    # Errors of a number.
    (f"The A<sub>1g</sub> mode is at 408<sup>+0.3</sup><sub>−0.2</sub> {CM}.", {408: "A1g"}),
    (f"The A<sub>1g</sub> mode is at 408.2(3) {CM}, and the E<sub>2g</sub> mode at 383 ± 1 {CM}.", {408.2: "A1g", 383: "E2g"}),
    # What was only calculated does not count.
    (f"The A<sub>1g</sub> mode is calculated at 412 {CM} and measured at 408 {CM}.", {408: "A1g"}),
    (f"The peak at 408 {CM} (calculated: 412 {CM}) is the A<sub>1g</sub> mode.", {408: "A1g"}),
    (f"Our DFT calculations give the A<sub>1g</sub> mode at 412 {CM}.", {}),
    # Not the place of a peak.
    (f"The spectra were taken from 100 to 900 {CM} with a resolution of 0.8 {CM}, at 300 K, with 532 nm.", {}),
    (f"The FWHM of the A<sub>1g</sub> mode is 12 {CM}, and it shifts by 25 {CM}.", {}),
    (f"The distance of the E<sub>2g</sub> and A<sub>1g</sub> modes is 25 {CM}, and it grows by 20 {CM} per GPa.", {}),
    (f"Fig. 2 shows a Raman shift from 290 to 320 {CM}, where the A<sub>1g</sub> mode lies.", {}),
    (f"The bands between 600 and 1000 {CM} are stretching modes.", {}),
])
def test_what_a_sentence_calls_a_peak(text, found):
    assert names(text) == found


@pytest.mark.parametrize("unit", ["phenylalanine 1003 cm-1, tyrosine 830 cm-1, ", "Raman peak of WO3 at 807 cm-1 is stretching; ", "WO3 ", "the Eg and the A1g and ",
                                  "144 cm-1 (Eg), ", "144 (", "from 144 to 197 ", "Si–O–Si, ", "ν1, ν2 and ", "word word word (WWW) "])
def test_a_text_without_an_end_is_read_in_a_moment(unit):
    """No article has such a sentence. If one had it, nobody should wait for it."""
    whole = article.from_abstract(Reference("A, B", "WO3", "", 2020), ["In WO3 the peak at 807 cm-1 is " + unit * (30_000 // len(unit))])
    began = time.process_time()
    peak_papers.read(whole, asked("WO3"))
    assert time.process_time() - began < 15                 # 0.6 s on a fast computer


def test_what_a_table_calls_a_peak():
    table = f"""<table-wrap><caption><p>Raman bands of WO<sub>3</sub></p></caption><table>
      <thead><tr><th>Position ({CM})</th><th>Assignment</th><th>FWHM ({CM})</th></tr></thead>
      <tbody><tr><td>271</td><td rowspan="2">O–W–O bending</td><td>12</td></tr><tr><td>327</td><td>14</td></tr>
        <tr><td>807</td><td>W–O stretching</td><td>20</td></tr></tbody></table></table-wrap>"""
    found = reading("Nothing here.", material="WO3", more=table)
    assert {claim.place: claim.name for claim in found.claims} == {
        271: "O–W–O bending", 327: "O–W–O bending", 807: "W–O stretching"}
    assert found.claims[0].text == "Table: Raman bands of WO3 | Position (cm-1): 271; Assignment: O–W–O bending; FWHM (cm-1): 12"


def test_a_table_with_the_bond_and_its_motion_in_two_columns():
    table = f"""<table-wrap><caption><p>Bands of the oil</p></caption><table><thead><tr><th>Raman ({CM})</th><th>Bond</th><th>Mode</th></tr></thead>
      <tbody><tr><td>490</td><td>Si–O</td><td>Symmetric stretching</td></tr><tr><td>2230</td><td>C≡N</td><td>ν<sub>2</sub></td></tr></tbody></table></table-wrap>"""
    assert names("Nothing here.", material="PDMS", more=table) == {490: "Si–O symmetric stretching", 2230: "C≡N"}


def test_who_wrote_the_article():
    paper = article.read(xml("x", title="Phonons of MoS<sub>2</sub><xref ref-type='fn'>†</xref>", author="Lee\n "), "PMC12").reference
    assert (paper.authors, paper.title, paper.journal, paper.year, paper.volume, paper.pages) == (
        "Lee, Ann", "Phonons of MoS2", "Journal of Tests", 2024, "7", "11-19")
    assert paper.link.startswith("https://doi.org/10.1/phononsofmos")


@pytest.mark.parametrize("raw, clean", [
    ("MoS 2 and Bi 2 Te 3", "MoS2 and Bi2Te3"), ("Ti0.05O 3 in H 2 O for NH 3 sensing", "Ti0.05O3 in H2O for NH3 sensing"), ("SnZrSe\u2009\u20093 films", "SnZrSe3 films"), ("SiO 2 nm thick", "SiO 2 nm thick"),
    ("In 2 samples", "In 2 samples"), ("WO 3 at% and WSe 2 at 250 K", "WO 3 at% and WSe2 at 250 K"), ("light of 15 700 cm-1", "light of 15700 cm-1")])
def test_a_formula_that_was_taken_apart(raw, clean):
    assert article.tidy(raw) == clean


@pytest.mark.parametrize("typed, ways, kinds, below", [
    ("monolayer MoS2 on SiO2/Si", (("MoS2",),), ("monolayer",), {"silica", "silicon"}),
    ("hematite Fe2O3", (("hematite", "haematite"), ("Fe2O3",)), (), set()),
    ("crystal violet", (("crystal violet",),), (), set()),
    ("MoO₃ thin film", (("MoO3",),), (), set()),
    ("grafene", (("grafene", "graphene"),), (), set()), ("strained graphene from Anna", (("graphene",),), (), set()),
    ("thin film", (), (), set()), ("", (), (), set()), ("AND (OR", (), (), set()), ("sample 3", (), (), set()), ("500 nm", (), (), set()),
    ("1,4-dioxane", (("1,4-dioxane",),), (), set()), ("poly(3,4-ethylenedioxythiophene)", (("poly(3,4-ethylenedioxythiophene)",),), (), set()),
    ("Ca10(PO4)6(OH)2", (("Ca10(PO4)6(OH)2",),), (), set()), ("Pb(Zr,Ti)O3", (("Pb(Zr,Ti)O3",),), (), set()), ("CuSO4·5H2O", (("CuSO4", "copper sulfate", "copper sulphate"),), (), set()),
    ("α-Fe2O3", (("Fe2O3",),), ("(α OR alpha)",), set()), ("g-C3N4", (("C3N4",),), (), set()), ("2H-MoS2", (("MoS2",),), (), set()),
    ("a-Si:H", (("Si", "silicon"),), ("amorphous",), set()), ("Al:ZnO", (("ZnO",),), (), set()), ("MoS2:Nb", (("MoS2",),), (), set()),
    ("wo3", (("WO3",),), (), set()), ("MOS2", (("MoS2",),), (), set()), ("MoS_2", (("MoS2",),), (), set()), ("МоS2", (("MoS2",),), (), set()),      # М and о of the Cyrillic alphabet
    ("WO3-x", (("WO3-x", "WO3"),), (), set()), ("WO3 annealed at 500 °C", (("WO3",),), (), set()), ("tungsten(VI) oxide", (("tungsten oxide",),), (), set()),
    ("titanium dioxide", (("titanium dioxide", "TiO2"),), (), set()), ("disolfuro di molibdeno", (("MoS2",),), (), set()), ("In", (("indium",),), (), set()),
    ("PS", (("PS", "polystyrene"),), (), set()), ("beta carotene", (("beta-carotene", "β-carotene"),), (), set()),
    ("diamond-like carbon", (("diamond-like carbon",),), (), set()), ("graphene oxide", (("graphene oxide",),), (), set()),
    # Papers about a salt often give its name only.
    ("NaNO3", (("NaNO3", "sodium nitrate"),), (), set()), ("BiVO4 film", (("BiVO4", "bismuth vanadate"),), (), set()), ("LiFePO4", (("LiFePO4",),), (), set()),
    ("PLA", (("PLA", "poly(L-lactic acid)", "poly(lactic acid)", "polylactic acid", "polylactide", "PLLA"),), (), set()),
    ("poly(ethylene glycol)", (("poly(ethylene glycol)", "polyethylene glycol", "PEG"),), (), set()),
])
def test_the_material_that_was_typed(typed, ways, kinds, below):
    material = asked(typed)
    assert (material.names, material.kinds) == (ways, kinds) and below <= material.below


@pytest.mark.parametrize("typed, atoms", [
    ("MoS2", "Mo S"), ("zinc oxide", "Zn O"), ("sodium nitrate", "Na N O"), ("calcite", "Ca C O"), ("anatase", "Ti O"), ("PS", "C H"), ("PDMS", "C H O Si"),
    ("methylene blue", "C H N S Cl"), ("cholesterol", "C H O"), ("silk fibroin", "C H N O S"), ("bovine serum albumin", "C H N O S"), ("lycopene", "C H O"),
    ("silicon", "Si"), ("gypsum", ""), ("unobtainium", "")])
def test_what_a_material_is_made_of(typed, atoms):
    assert asked(typed).atoms == set(atoms.split())


def test_what_is_a_form_of_carbon():
    assert all(asked(typed).is_carbon for typed in ("graphene oxide", "carbon nanotubes", "amorphous carbon", "HOPG", "biochar", "charcoal"))
    assert not any(asked(typed).is_carbon for typed in ("polycarbonate", "calcium carbonate", "charoite", "MoS2", "polyethylene"))


def test_a_layer_is_no_substrate():
    assert asked("MoS2/WS2 on sapphire").layers == (("WS2",),) and asked("MoS2 on SiO2/Si").layers == ()


@pytest.mark.parametrize("typed, text, is_there, other", [
    ("WO3", "WO3 on SiO2/Si", True, []), ("WO3", "WO3 and MoS2 films", True, ["MoS2"]), ("WO3", "tungsten trioxide", True, []),
    ("WO3", "tungsten dioxide", False, ["WO2"]), ("collagen", "the proteins of collagen, phenylalanine", True, []),
    ("MoS2", "the Ag mode of MoS2 grown on Ag foil", True, []), ("MoS2", "Ag nanoparticles on MoS2", True, ["Ag"]), ("ZnO", "zinc oxide and Zn0.9Mg0.1O", True, ["Zn0.9Mg0.1O"]),
    ("α-Fe2O3", "γ-Fe2O3", False, ["Fe2O3"]), ("anatase", "TiO2 with rutile", False, ["rutile"]), ("BiOCl", "BiClO", False, []),
    ("silicon", "silicon carbide", False, ["silicon carbide"]), ("silicon carbide", "silicon and silicon carbide", True, ["silicon"]),
    ("NaNO3", "sodium nitrate and CaCO3", True, ["CaCO3"]), ("PLA", "poly (l-lactic acid) or PLLA", True, []), ("lycopene", "a carotinoid", False, []),
    ("WO3", "The elements found are Ca, Si and Cu", False, []), ("calcite", "calcite and dolomite, on opposite sites of a composite", True, ["dolomite"]),
])
def test_what_else_a_text_speaks_of(typed, text, is_there, other):
    material = asked(typed)
    assert (bool(material.pattern.search(plain(text))), [one.shown for one in others(plain(text), material.pattern, material.kin)]) == (is_there, other)


# ---------------------------------------------------------------------------
# When papers agree
# ---------------------------------------------------------------------------

def judge(position, *papers, material="MoS2"):
    """A paper is a text or several texts."""
    read = [reading(*([text] if isinstance(text, str) else text), title=f"Paper {i}", material=material) for i, text in enumerate(papers)]
    return peak_papers.judge(read, asked(material), position)


def test_two_papers_make_a_name():
    one, two = f"The A<sub>1g</sub> mode of MoS2 is at 408 {CM}.", f"In MoS2 flakes we see A<sub>1g</sub> at 404.5 {CM}."
    told = judge(407, one, two)
    assert (told.standing, told.names) == ("agreed", {"symmetry": "A1g"})
    assert [quote.text for quote in told.quotes] == ["The A1g mode of MoS2 is at 408 cm-1.", "In MoS2 flakes we see A1g at 404.5 cm-1."]
    assert judge(407, one).standing == "one paper"
    assert judge(407, one, one).standing == "one paper"         # the same sentence, in an abstract and in its article
    assert judge(407, one, one.replace("408", "406")).standing == "agreed"
    assert judge(407, (one, two)).standing == "one paper"       # two sentences of one paper
    assert judge(407, "MoS2 is black.", f"MoS2 has a peak at 407 {CM}.").standing == "mentioned"
    assert judge(500, one, two).standing == "nothing"


def test_two_ways_to_write_one_symmetry():
    told = judge(290, f"The T<sub>2g</sub> mode of CeO2 is at 291 {CM}.", f"We see F<sub>2g</sub> of CeO2 at 289 {CM}.", material="CeO2")
    assert (told.standing, told.names) == ("agreed", {"symmetry": "F2g"})


def test_papers_that_do_not_agree():
    of = lambda what, place: f"The {what} vibration of melamine gives {place} {CM}."
    told = judge(984, of("breathing", 984), of("ring breathing", 985), of("bending", 983), of("N–H bending", 986), material="melamine")
    assert told.standing == "disagree" and told.votes["motion"] == {"breathing": 2, "bending": 2}


def test_the_bond_that_moves():
    of = lambda bond, place: f"The band of thiram at {place} {CM} is the {bond} stretching."
    assert judge(1380, of("C–N", 1380), of("C–N", 1382), material="thiram").names == {"motion": "stretching", "bond": "C-N"}
    assert judge(1380, of("C–N", 1380), of("C–H", 1382), material="thiram").standing == "one paper"      # two vibrations
    assert judge(1380, of("C–N", 1380), of("C=N", 1382), material="thiram").names == {"motion": "stretching"}
    # W–O–W, O–W–O and O–W speak of the same atoms.
    told = judge(714, f"The W–O–W stretching of WO3 gives 714 {CM}.", f"In WO3 the O–W–O bond vibrates at 716 {CM}.", material="WO3")
    assert (told.standing, told.names, told.votes["bond"]) == ("agreed", {"bond": "O-W"}, {"O-W": 2})
    # As many papers write C–C as C=C.
    tied = [of(bond, place) for bond, place in (("C–C", 1379), ("C–C", 1380), ("C=C", 1381), ("C=C", 1382))]
    assert judge(1380, *tied, material="thiram").names == {"motion": "stretching"}
    assert judge(1380, *tied, of("C=C", 1383), material="thiram").names == {"motion": "stretching", "bond": "C=C"}


def test_many_ways_to_write_one_bond():
    of = lambda what, material: f"The {what} of {material} is at # {CM}."
    at = lambda place, material, *said: judge(place, *(of(what, material).replace("#", str(place - 1 + i)) for i, what in enumerate(said)), material=material)
    told = at(2250, "acetonitrile", "CN stretch", "C≡N stretching", "nitrile stretching")
    assert (told.names, told.votes["bond"]) == ({"motion": "stretching", "bond": "C≡N"}, {"C≡N": 3})
    assert at(870, "PLA", "C–COO stretching", "C–C stretching").names == {"motion": "stretching", "bond": "C-C"}
    assert at(1450, "PLA", "CH<sub>2</sub> bending", "CH<sub>3</sub> deformation").names == {"motion": "bending", "bond": "C-H"}
    # A "skeletal mode" can be any of them.
    told = at(840, "PVDF", "CH<sub>2</sub> rocking", "CH<sub>2</sub> rocking", "skeletal mode")
    assert (told.standing, told.names) == ("agreed", {"motion": "rocking", "bond": "C-H"})


def test_what_breathes_is_said_when_most_papers_say_it():
    at = lambda *said: judge(1001, *(f"The {what} of polystyrene is at {1000 + i} {CM}." for i, what in enumerate(said)), material="polystyrene").names
    assert at("ring breathing", "breathing of the aromatic ring", "breathing") == {"motion": "ring breathing"}
    assert at("breathing", "breathing", "ring breathing") == {"motion": "breathing"}


def test_two_papers_of_one_group_are_one_source():
    texts = f"The stretching of WO3 is at 807 {CM}.", f"In our WO3 films the stretching mode gives 805 {CM}."
    judged = lambda *authors: peak_papers.judge(
        [reading(text, title=f"Paper {i}", material="WO3", author=author) for i, (text, author) in enumerate(zip(texts, authors))], asked("WO3"), 806)
    assert judged("Howard", "Howard").standing == "one paper"
    assert judged("Howard", "Lee").standing == "agreed"
    # Half of the authors, as families and first letters; without authors nobody can say it.
    of = lambda authors: Reference(authors, "", "", 2020, "", "", "", "", "")
    same = lambda one, other: peak_papers._one_group(of(one), of(other))
    assert same("Garcia, Rosa; Lee, Ann", "Garcia, R.") and same("A, B; C, D; E, F; G, H", "C, D; X, Y; A, B; Z, Z")
    assert not same("Wang, Li; Zhao, Yu; Sun, Bo", "Wang, L.; Chen, Xi; Hu, Na") and not same("", "") and not same("Lee, Ann", "")


def test_a_thesis_that_is_in_the_catalogue_twice():
    of = lambda ion: (f"In the {ion} doped thin films, our Raman data reveal a phase transformation from a monoclinic WO3 structure to another one, "
                      f"based on peak shifts of WO3 W-O-W stretching modes from 806 and 711 {CM}, to 793 and 690 {CM}, respectively.")
    assert judge(714, of("Ti4+"), of("Ti 4 +"), material="WO3").standing == "one paper"


def test_a_peak_of_something_else():
    """A sentence about two materials has no vote; it shows the other one."""
    told = judge(446, f"Besides anatase, rutile gives 446 {CM} (E<sub>g</sub>).", f"In anatase with rutile the mode at 447 {CM} is E<sub>g</sub>.",
                 material="anatase")
    assert (told.standing, told.other, told.others, told.names) == ("other material", "rutile", 2, {})
    # Where the sample lies is no other material.
    assert judge(408, f"The A<sub>1g</sub> mode of MoS2 on SiO2/Si is at 408 {CM}.", f"MoS2 grown on sapphire has A<sub>1g</sub> at 407 {CM}.").standing == "agreed"
    # A formula with decimals is another material, a hydrate is not.
    alloy = [f"Unlike WO3, W0.95Ti0.05O3 has the stretching at {place} {CM}." for place in (806, 808)]
    assert judge(807, *alloy, material="WO3").other == "W0.95Ti0.05O3" and judge(807, "WO2.9 differs from WO3.", *alloy, material="WO3").others == 2
    assert judge(1008, f"Gypsum (CaSO4.2H2O) has ν<sub>1</sub> at 1008 {CM}.", f"The ν1 mode of gypsum (CaSO4·2H2O) is at 1007 {CM}.",
                 material="gypsum").names == {"number": "ν1"}
    # A sentence about both can be read, but it does not say whose the name is.
    both = judge(807, *(f"In W0.95Ti0.05O3 and WO3 the stretching gives {place} {CM}." for place in (806, 808)), material="WO3")
    assert (both.standing, both.names, [quote.name for quote in both.quotes]) == ("mentioned", {}, ["", ""])
    # "Gypsum" at the start of a sentence is gypsum.
    assert judge(1008, f"Gypsum gives 1008 {CM}, unlike anhydrite.", f"In anhydrite with gypsum there is a peak at 1007 {CM}.", material="anhydrite").others == 2
    # Two symmetries that differ in a number are two.
    told = judge(300, *(f"The {name} mode of MoTe2 is at {place} {CM}." for name, place in
                        (("A<sub>1g</sub>", 299), ("A<sub>1g</sub>", 300), ("A<sub>2g</sub>", 301), ("A<sub>2g</sub>", 302))), material="MoTe2")
    assert told.standing == "disagree"
    # Carbon is in many samples, and a "calcite (CaCO3)" is one thing.
    assert judge(1350, f"ZnO shows the D band at 1350 {CM}.", f"The D band of our ZnO is at 1352 {CM}.", material="ZnO").other == "graphitic carbon"
    assert judge(1086, f"Calcite (CaCO3) has ν<sub>1</sub> at 1086 {CM}.", f"The ν1 mode of calcite (CaCO3) is at 1085 {CM}.",
                 material="calcite").names == {"number": "ν1"}


def twice(sentence, one, other):
    """Two papers write it, with two values."""
    return sentence.replace("#", f"{one} {CM}"), sentence.replace("#", f"{other} {CM}")


def test_what_is_said_of_one_is_not_said_of_the_other():
    papers = [f"Calcite has ν<sub>1</sub> at {one} {CM}, whereas dolomite shows ν<sub>1</sub> at {other} {CM}." for one, other in ((1086, 1098), (1085, 1097))]
    assert judge(1086, *papers, material="calcite").names == judge(1098, *papers, material="dolomite").names == {"number": "ν1"}
    told = judge(1098, *papers, material="calcite")
    assert (told.standing, told.other, told.others) == ("other material", "dolomite", 2)


@pytest.mark.parametrize("material, sentence, position, standing, other", [
    # What the name itself says about where it comes from.
    ("hydroxyapatite", "Our hydroxyapatite shows a phenylalanine band at #.", 1003, "other material", "phenylalanine"),
    ("collagen", "The phenylalanine band of the protein in collagen is at #.", 1003, "agreed", ""),
    ("Cr2O3", "In Cr2O3 the Ni–O stretching is at #.", 551, "other material", "Ni-O"),
    ("MoS2", "The Mo–O stretching of oxidised MoS2 is at #.", 820, "agreed", ""),
    ("methylene blue", "In methylene blue on silica the O–Si–O bending is at #.", 450, "other material", "O-Si-O"),
    ("cholesterol", "In cholesterol the amide I band is at #.", 1655, "other material", "protein"),
    ("silk fibroin", "The amide I band of silk fibroin is at #.", 1665, "agreed", ""),
    ("polystyrene", "The C=O stretching of aged polystyrene is at #.", 1720, "agreed", ""),
    # Metals alone have no peaks to speak of.
    ("WO3", "On ZnBi the stretching of WO3 is at #.", 807, "agreed", ""),
    # An infrared spectrum is another one.
    ("WO3", "The infrared spectrum of WO3 has its stretching at #.", 820, "nothing", ""),
    ("WO3", f"The infrared band of WO3 is at 760 {CM} and the Raman band of the stretching at #.", 807, "agreed", ""),
    ("NiO", "The FTIR spectra are in Fig. 5. In NiO a new band appears at #, attributed to Ni–O vibrations.", 570, "nothing", ""),
    # The G band of carbon has a symmetry too.
    ("LiMn2O4", "LiMn2O4 on carbon has a peak at #, the E<sub>2g</sub> mode of the graphitic (G) band.", 1592, "other material", "graphitic carbon"),
    ("hBN", "The E<sub>2g</sub> mode of hBN is at #.", 1366, "agreed", ""),
    ("MoS2", "The peak of MoS2 at # is not the A<sub>1g</sub> mode.", 408, "mentioned", ""),
    # Nobody says of what.
    ("WO3", "The stretching is at #.", 807, "nothing", ""),
])
def test_whose_peak_it_is(material, sentence, position, standing, other):
    told = judge(position, *twice(sentence, position - 1, position + 1), material=material)
    assert (told.standing, told.other) == (standing, other)


def test_the_heading_says_that_it_was_infrared():
    section = lambda title: f"<sec><title>{title}</title><p>The stretching of WO3 is at 820 {CM}.</p></sec>"
    about = lambda title: [claim.about for claim in reading("Nothing here.", material="WO3", more=section(title)).claims]
    assert about("FTIR analysis") == [0.1] and about("Raman and FTIR") == about("Results") == [1.0]


def test_the_short_name_that_an_article_gives():
    papers = (f"Methylene blue (MB) is a dye. The C–C stretching of MB is at 1618 {CM}.", f"The dye methylene blue (MB) is common. For MB the C–C stretching gives 1620 {CM}.")
    assert judge(1619, *papers, material="methylene blue").names == {"motion": "stretching", "bond": "C-C"}
    # And the one of another material.
    papers = [(f"We make Co3O4 and lithium cobalt oxide (LCO). In Co3O4 films with LCO, the A<sub>1g</sub> mode of LCO is at {place} {CM}.") for place in (595, 596)]
    told = judge(595, *papers, material="Co3O4")
    assert told.names == {} and told.other == "lithium cobalt oxide"


def test_two_names_of_one_peak_are_no_quarrel():
    both, one, other = (f"The A<sub>1</sub>(TO) and E(TO) modes of BaTiO3 at # {CM} are broad.", f"In BaTiO3 the A<sub>1</sub>(TO) mode is at # {CM}.",
                        f"The E(TO) mode of BaTiO3 is at # {CM}.")
    at = lambda *papers: judge(516, *(text.replace("#", str(514 + i)) for i, text in enumerate(papers)), material="BaTiO3")
    told = at(both, both, other, one, one)
    assert (told.standing, told.names, told.votes) == ("agreed", {"symmetry": "E(TO)"}, {"symmetry": {"E(TO)": 3, "A1(TO)": 2}})
    assert at(one, one, other, other).standing == "disagree"


def test_a_name_that_says_less_speaks_for_the_one_that_says_more():
    of = lambda name, place: f"The {name} mode of anatase is at {place} {CM}."
    assert judge(399, of("B<sub>1g</sub>", 399), of("B<sub>g</sub>", 398), of("B<sub>1g</sub>", 397), material="anatase").votes == {"symmetry": {"B1g": 3}}


def test_an_ion_is_a_part_of_the_material():
    """Also when the paper, or its file, has lost the sign: VO4 with a small 3 is no other material."""
    of = lambda ion, place: f"In BiVO4 the band at {place} {CM} is the bending of the {ion} tetrahedron."
    told = judge(367, of("VO<sub>4</sub><sup>3−</sup>", 367), of("VO<sub>43</sub>", 366), of("VO43−", 368), material="BiVO4")
    assert (told.standing, told.names, told.votes["motion"]) == ("agreed", {"motion": "bending"}, {"bending": 3})


def test_most_papers_choose_the_word():
    of = lambda word, place: f"The {word} mode of BiVO4 is at {place} {CM}."
    assert judge(325, of("bending", 324), of("deformation", 325), of("deformation", 326), material="BiVO4").names == {"motion": "deformation"}
    assert judge(325, of("bending", 324), of("deformation", 325), of("bending", 326), material="BiVO4").names == {"motion": "bending"}


def test_a_film_that_is_stretched_does_not_vibrate():
    of = lambda place: f"After stretching, the PVDF film has a peak at {place} {CM}."
    assert judge(839, of(839), of(840), material="PVDF").standing == "mentioned"


@pytest.mark.parametrize("name, kind", [
    ("E2g¹", ("symmetry", "E2g")), ("T2g", ("symmetry", "F2g")), ("A1′", ("symmetry", "A1'")), ("ν1", ("number", "ν1")), ("v3", ("number", "ν3")),
    ("Symmetric C–H stretching", ("motion", "stretching")), ("elongation", ("motion", "stretching")), ("2LA(M)", ("band", "2LA(M)")),
    ("Si–O‒Si", ("bond", "Si-O-Si")), ("Phosphate", ("group", "phosphate")), ("aromatic ring", ("group", "aromatic ring")),
    ("Amide III", ("group", "amide III")), ("νas(Si–O–Si)", ("motion", "stretching")), ("δ(CH2)", ("motion", "bending")), ("ν1(SO4)", ("number", "ν1")), ("two-magnon", ("motion", "two magnons")), ("2M", ("motion", "two magnons")), ("1P", ("motion", "first-order phonon")), ("2P", ("order", "second order")), ("out-of-plane", ("direction", "out-of-plane"))])
def test_one_word_for_one_vibration(name, kind):
    assert peak_names.meaning(name) == kind


# ---------------------------------------------------------------------------
# When papers are read
# ---------------------------------------------------------------------------

def abstracts(*texts):
    """OpenAlex finds these papers."""
    index = lambda text: {word: [i for i, other in enumerate(text.split()) if other == word] for word in text.split()}
    return {"results": [{"id": f"https://openalex.org/W{i}", "display_name": f"Preprint {i}", "abstract_inverted_index": index(text)}
                        for i, text in enumerate(texts)]}


def found(*numbers):
    """Europe PMC finds these articles."""
    return {"resultList": {"result": [{"pmcid": number, "citedByCount": 9} for number in numbers]}}


def library(**articles):
    """PubMed Central keeps them: {number: what they say}."""
    def reply(request):
        text = articles.get(re.search(r"PMC\d+", str(request.url))[0])
        return xml(text, title=str(request.url.path)) if isinstance(text, str) else 404 if text is None else text
    return reply


BENDING, STRETCHING = f"The bending of WO3 is at 272 {CM}.", f"The stretching of WO3 is at 807 {CM}."


def test_what_is_known_is_not_searched_again(web):
    web.replies = {"openalex": abstracts("The bending of WO3 is at 272 cm-1.", "WO3 has its bending mode at 270 cm-1.")}
    look_up = peak_lookup.of("WO3")

    async def ask():
        for places in ([272, 807], [272.4, 806.9], [271, 330]):
            await look_up.in_abstracts(places)
    asyncio.run(ask())
    queries = [request.url.params["search.title_and_abstract"] for request in web.asked]
    assert queries == ['(WO3 OR "WO 3") AND Raman AND (272 OR 271 OR 273 OR 270 OR 807 OR 806 OR 808 OR 805 OR 810)',
                       '(WO3 OR "WO 3") AND Raman AND (330 OR 329 OR 331)']
    assert look_up.told(272).standing == "agreed" and look_up.unread([272, 807, 330]) == [807, 330]
    assert peak_lookup.of(" WO₃ ") is look_up and peak_lookup.of("WS2") is not look_up


@pytest.mark.parametrize("material, abstracts_, articles", [
    ("GaS", "(GaS AND gallium) AND Raman", "(GaS AND gallium) AND Raman"), ("PbS", "(PbS AND lead) AND Raman", "(PbS AND lead) AND Raman"),
    ("CuO", "CuO AND Raman", "(CuO AND copper) AND Raman"), ("AlN", "AlN AND Raman", "(AlN AND (aluminium OR aluminum)) AND Raman"),
    ("NaNO3", '((NaNO3 OR "NaNO 3") OR "sodium nitrate") AND Raman', '(NaNO3 OR "sodium nitrate") AND Raman'),
    ("MoS2", '(MoS2 OR "MoS 2") AND Raman', "MoS2 AND Raman"), ("silicon", "silicon AND Raman", "silicon AND Raman"),
])
def test_a_formula_that_is_also_a_word(material, abstracts_, articles):
    """A catalogue does not tell GaS from gas, CaO is an author, and "NaNO₃" would find "nano"."""
    assert peak_lookup.abstracts_query(asked(material), [300]).startswith(abstracts_ + " AND (300")
    assert peak_lookup.articles_query(asked(material), [300]).startswith(articles + ' AND ("298 cm"')


def test_many_peaks_are_searched_ten_at_a_time(web):
    web.replies = {"openalex": abstracts(), "europepmc": found()}
    look_up, places = peak_lookup.of("WO3"), range(100, 1300, 100)

    async def ask():
        await look_up.in_abstracts(places)
        assert look_up.unread(places) == list(places)
        await look_up.in_articles(places)
    asyncio.run(ask())
    for service in ("openalex", "europepmc"):
        first, second = [str(request.url.params) for request in web.asked_for(service)]
        assert "1000" in first and "1100" not in first and "1000" not in second and "1200" in second
    assert look_up.unread(places) == []


def test_the_second_catalogue_is_not_the_last_word(web):
    """It knows fewer papers. When the first one answers again, it is asked again."""
    web.replies = {"openalex": 429, "europepmc": {"resultList": {"result": []}}}
    look_up = peak_lookup.of("WO3")

    def ask():
        asyncio.run(look_up.in_abstracts([272]))
        return len(web.asked_for("openalex")), len(web.asked_for("europepmc")), look_up.told(272).standing
    assert ask() == ask() == (1, 1, "nothing") and look_up.knows(272)
    web.replies["openalex"] = abstracts("The bending of WO3 is at 272 cm-1.")
    literature._free_at.clear()                             # some time later
    assert ask() == ask() == (2, 1, "one paper") and look_up.catalogues == ["Europe PMC", "OpenAlex"]


def test_articles_are_read_for_the_peaks_that_are_still_open(web):
    web.replies = {"openalex": abstracts("The bending of WO3 is at 272 cm-1.", "WO3 has its bending mode at 270 cm-1."),
                   "europepmc": found("PMC1", "PMC2", "PMC3"),
                   "amazonaws": library(PMC1=STRETCHING, PMC2=f"In WO3 the stretching gives 805 {CM}.")}      # the third one is not there
    look_up, seen = peak_lookup.of("WO3"), []

    async def told(done, of):
        seen.append((done, of))

    async def ask():
        await look_up.in_abstracts([272, 807])
        await look_up.in_articles([272, 807], told)
        await look_up.in_articles([272, 807])
    asyncio.run(ask())
    query, = [request.url.params["query"] for request in web.asked_for("europepmc")]
    assert query.startswith('WO3 AND Raman AND ("805 cm" OR "806 cm" OR "807 cm" OR "808 cm" OR "809 cm" OR "810 cm") AND')
    assert seen == [(0, 3), (1, 3), (2, 3), (3, 3)] and len(web.asked_for("amazonaws")) == 2 + 3      # three versions of the third
    assert look_up.told(807).names == {"motion": "stretching"} and look_up.unread([272, 807]) == []
    assert {reading.full for reading in look_up.readings} == {False, True}


def test_articles_about_the_material_are_read_first(web):
    """The words are found anywhere in a text, also in a list of chemicals."""
    titles = {"PMC1": "Gas sensors", "PMC2": "Films of WO&lt;sub&gt;3&lt;/sub&gt;", "PMC3": "Raman spectra of paint", "PMC4": "Phonons of WO<sub>3</sub>"}
    web.replies = {"europepmc": {"resultList": {"result": [{"pmcid": number, "title": title} for number, title in titles.items()]}}, "amazonaws": 404}
    asyncio.run(peak_lookup.of("WO3").in_articles([807]))
    read = [re.search(r"PMC\d", str(request.url))[0] for request in web.asked_for("amazonaws")]
    assert list(dict.fromkeys(read)) == ["PMC4", "PMC2", "PMC3", "PMC1"]


def test_a_second_round_only_for_what_the_first_left_open(web):
    numbers = [f"PMC{n}" for n in range(1, 31)]
    web.replies = {"europepmc": found(*numbers), "amazonaws": library(**dict.fromkeys(numbers, "WO3 is yellow."))}
    asyncio.run(peak_lookup.of("WO3").in_articles([807]))
    assert len(web.asked_for("europepmc")) == 1 and len(web.asked_for("amazonaws")) == 2 * peak_lookup.MOST_ARTICLES
    assert peak_lookup.of("WO3").told(807).standing == "nothing" and peak_lookup.of("WO3").unread([807]) == []


@pytest.mark.parametrize("no_article", [503, b"<html><body>Your access is blocked.</body></html>", b"", b"<article><front>", b"\xff\xfe\x00"],
                         ids=["503", "the page of a proxy", "empty", "cut", "no text"])
def test_an_article_that_did_not_come_is_asked_for_the_next_time(web, no_article):
    web.replies = {"europepmc": found("PMC1", "PMC2"), "amazonaws": lambda request: library(PMC1=no_article, PMC2=STRETCHING)(request)}
    look_up = peak_lookup.of("WO3")
    with pytest.raises(LiteratureUnavailable, match="PubMed Central, which keeps the open articles, did not send 1 of 2"):
        asyncio.run(look_up.in_articles([807]))
    assert look_up.told(807).standing == "one paper" and look_up.unread([807]) == [807]
    assert len(web.asked_for("PMC1.")) == 2                 # once more in the second round
    web.replies["amazonaws"] = library(PMC1=f"In WO3 the stretching gives 805 {CM}.")
    asyncio.run(look_up.in_articles([807]))
    assert look_up.told(807).standing == "agreed" and look_up.unread([807]) == [] and len(web.asked_for("PMC2.")) == 1


def test_when_no_article_comes_the_rest_is_not_asked_for(web):
    numbers = [f"PMC{n}" for n in range(1, 31)]
    web.replies = {"europepmc": found(*numbers), "amazonaws": httpx.ConnectError("blocked")}
    with pytest.raises(LiteratureUnavailable, match="did not send 8 of 8"):
        asyncio.run(peak_lookup.of("WO3").in_articles([807]))
    assert len(web.asked_for("amazonaws")) == peak_lookup.MOST_ARTICLES


def test_two_answers_about_the_same_peaks_read_the_same(web):
    """The older one still offers to read: it is written again with what is known."""
    numbers = [f"PMC{n}" for n in range(1, 31)]
    web.replies = {"europepmc": found(*numbers), "amazonaws": library(**dict.fromkeys(numbers, "WO3 is yellow."))}
    for _ in range(2):
        asyncio.run(peak_lookup.of("WO3").in_articles([807]))
        assert len(web.asked) == 1 + 2 * peak_lookup.MOST_ARTICLES


def test_stopping_stops_the_requests_and_keeps_what_was_read(web):
    numbers = [f"PMC{n}" for n in range(1, 9)]

    async def reply(request):
        if "PMC1." not in str(request.url):
            await asyncio.sleep(60)
        return httpx.Response(200, content=xml(STRETCHING))
    web.replies = {"europepmc": found(*numbers), "amazonaws": reply}
    look_up = peak_lookup.of("WO3")

    async def stop():
        read = asyncio.Event()

        async def told(done, of):
            if done:
                read.set()
        task = asyncio.create_task(look_up.in_articles([807], told))
        await asyncio.wait_for(read.wait(), 10)
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return len(web.asked)
    asked_until_then = asyncio.run(stop())
    assert asked_until_then == len(web.asked) == 1 + 1 + peak_lookup.AT_ONCE      # the search, the one that came, those on their way
    assert look_up.told(807).standing == "one paper" and look_up.unread([807]) == [807]


def test_an_article_that_was_being_read_is_not_lost(web, monkeypatch):
    """Stopped after it came and before it was understood."""
    web.replies = {"europepmc": found("PMC1"), "amazonaws": library(PMC1=STRETCHING)}
    look_up, began, read = peak_lookup.of("WO3"), threading.Event(), peak_lookup._read_article

    def slow(*what):
        began.set()
        time.sleep(0.05)
        return read(*what)
    monkeypatch.setattr(peak_lookup, "_read_article", slow)

    async def stop():
        task = asyncio.create_task(look_up.in_articles([807]))
        await asyncio.to_thread(began.wait, 10)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    asyncio.run(stop())
    asyncio.run(look_up.in_articles([807]))
    assert look_up.told(807).standing == "one paper"


def test_the_others_are_asked_for_once_more(web):
    """One of three came at once, whatever the order."""
    async def reply(request):
        came = "PMC1." in str(request.url) or len(web.asked_for("amazonaws")) > 3
        await asyncio.sleep(0 if came else 0.01)
        return httpx.Response(200, content=xml(STRETCHING, title=str(request.url.path))) if came else httpx.Response(503)
    web.replies = {"europepmc": found("PMC1", "PMC2", "PMC3"), "amazonaws": reply}
    look_up = peak_lookup.of("WO3")
    asyncio.run(look_up.in_articles([807]))
    assert len(look_up.readings) == 3 and len(web.asked_for("amazonaws")) == 5


@pytest.mark.parametrize("volume, cited", [("80", "https://openalex.org/W0"), (None, "https://pmc.ncbi.nlm.nih.gov/articles/PMC1/")])
def test_a_preprint_and_its_paper_are_one(web, volume, cited):
    """Cited as the catalogue knows it; a preprint, which has no volume, as the article says."""
    catalogue = abstracts("The stretching of WO3 is at 807 cm-1.")
    catalogue["results"][0]["biblio"] = {"volume": volume}
    web.replies = {"openalex": catalogue, "europepmc": found("PMC1"), "amazonaws": lambda _: xml(STRETCHING, title="Preprint 0")}
    look_up = peak_lookup.of("WO3")

    async def ask():
        await look_up.in_abstracts([807])
        await look_up.in_articles([807])
    asyncio.run(ask())
    only, = look_up.readings
    assert only.full and only.reference.url == cited and look_up.told(807).standing == "one paper"


# ---------------------------------------------------------------------------
# On the page: the answer at once, whole articles after a click
# ---------------------------------------------------------------------------

READ = "/api/assistant/messages/{}/reading"
SCREEN = {"material": "WO3", "fit_names": [], "map_names": [], "papers": True}


@pytest.fixture()
def wo3(running, web):
    """Two peaks of a material that is not in the table of the program. The abstracts name one of them."""
    spectrum(running, "wo3.txt", 200, 900, [(700, 272, 12), (900, 807, 20)], [(272, 12), (807, 20)])
    web.replies = {"openalex": abstracts("The bending of WO3 is at 272 cm-1.", "WO3 has its bending mode at 270 cm-1."),
                   "europepmc": found("PMC1", "PMC2"),
                   "amazonaws": library(PMC1=STRETCHING, PMC2=f"In WO3 the stretching gives 805 {CM}.")}
    return running


def ask(client, function="identify_peaks", **screen):
    answer = client.post("/api/assistant/run", json={"function": function, "screen": {**SCREEN, **screen}})
    assert answer.status_code == 200
    return answer.json()


def cards(client):
    return client.get("/api/assistant").json()["messages"]


def when_read(client, message):
    """The card when nothing is being read for it any more."""
    for _ in range(500):
        card = next(card for card in cards(client) if card["id"] == message)
        if card["reading"] is None:
            return card
        time.sleep(0.01)
    raise AssertionError("still reading")


def row(card, peak):
    return next(line for line in card["text"].splitlines() if line.startswith(f"| {peak} |"))


def test_the_abstracts_answer_at_once_and_the_articles_after_a_click(wo3, web):
    first, other = ask(wo3), ask(wo3, "describe_data")
    assert "**bending** (2 papers)" in row(first, "Peak 1") and "not in the abstracts" in row(first, "Peak 2")
    assert first["unread"] == [{"material": "WO3", "positions": [pytest.approx(807, abs=0.5)],
                                "searched": [pytest.approx(272, abs=0.5), pytest.approx(807, abs=0.5)]}] and first["reading"] is None
    assert "Read about WO₃ until now: 2 abstracts (OpenAlex)." in first["text"] and not web.asked_for("europepmc")

    # The page may show another material by then.
    assert wo3.post(READ.format(first["id"]), json={**SCREEN, "material": "WS2"}).status_code == 200
    then = when_read(wo3, first["id"])
    assert "**stretching** (2 papers)" in row(then, "Peak 2") and row(then, "Peak 1") == row(first, "Peak 1")
    assert (then["unread"], then["problem"], then["at"], then["question"]) == ([], "", first["at"], "") and then["current"]
    assert [source["title"] for source in then["sources"]] == ["Preprint 0", "Preprint 1", "/PMC1.1/PMC1.1.xml", "/PMC2.1/PMC2.1.xml"]
    assert "2 abstracts (OpenAlex) and 2 open articles (PubMed Central)" in then["text"]
    assert [card["id"] for card in cards(wo3)] == [first["id"], other["id"]]        # in its place
    assert wo3.post(READ.format(first["id"]), json=SCREEN).status_code == 404       # nothing left to read
    # The same question again: everything is known.
    asked_before = len(web.asked)
    assert ask(wo3)["text"] == then["text"] and len(web.asked) == asked_before


def test_a_bond_and_its_motion_are_one_name():
    said = lambda place, *papers, material: reports._what_papers_say(judge(place, *papers, material=material), False, ())
    of = lambda what, place, material: f"The {what} of {material} is at {place} {CM}."
    rings = [of(what, 1600 + i, "polystyrene") for i, what in enumerate(("C=C stretching", "C=C stretching", "stretching"))]
    assert said(1601, *rings, material="polystyrene") == "**C=C stretching** (2 papers)"
    # Most papers say how it moves and only few of what: two names. A mode of the lattice is no motion of one bond.
    assert said(1601, *rings, *(of("stretching", place, "polystyrene") for place in (1598, 1599, 1603)), material="polystyrene") == "**stretching** (6 papers), **C=C** (2)"
    lattice = [of(what, 130 + i, "WO3") for i, what in enumerate(("lattice mode", "lattice mode", "W–O vibration", "W–O vibration"))]
    assert said(131, *lattice, material="WO3") == "**lattice mode** (2 papers), **W–O** (2)"


def test_what_burns_leaves_carbon():
    """Papers on plastics that do not burn show the G band of the char: that is no band of the plastic, and does not outvote its own."""
    char = [f"In the {what} of polystyrene the G band is at {1598 + i} {CM}." for i, what in enumerate(("char", "ash", "residue"))]
    ring = [f"The C=C stretching of polystyrene is {where} {CM}." for where in ("at 1602", "near 1603")]
    said = lambda *papers, material="polystyrene": reports._what_papers_say(judge(1601, *papers, material=material), False, ())
    assert said(*char, *ring) == "**C=C stretching** (2 papers)"
    assert said(*char, ring[0]) == "C=C stretching (one paper)"
    assert said(*char) == "perhaps **graphitic carbon**: 3 papers name it in the sentence about this place"
    # One paper is enough for this hint: it is a sign of carbon everywhere.
    assert said(char[0]) == "perhaps **graphitic carbon**: one paper names it in the sentence about this place"
    assert said(f"The G band of ZnO on paper is at 1600 {CM}.", material="ZnO").startswith("perhaps **graphitic carbon**: one paper names")


def test_two_papers_on_one_bond_against_more_on_others():
    """Two say that the C–H bends, four that something else stretches: it is not called a peak of the C–H."""
    of = lambda *said: [f"The {what} of polystyrene is at {1285 + i} {CM}." for i, what in enumerate(said)]
    others = ("C–C stretching", "C–O stretching", "ring stretching", "stretching")
    told = judge(1288, *of("CH2 bending", "C–H bending", *others), material="polystyrene")
    assert (told.standing, told.names) == ("disagree", {"motion": "stretching"})
    assert reports._what_papers_say(told, False, ()) == "not agreed: stretching (4 papers), bending (2)"
    assert {quote.name for quote in told.quotes} <= set(others)
    # As many as the others, and nobody who names another bond: the C–H keeps its name.
    assert judge(1288, *of("CH2 bending", "C–H bending", *others[:2]), material="polystyrene").names["bond"] == "C-H"
    assert judge(1288, *of("CH2 bending", "C–H bending", *others[2:], "stretching"), material="polystyrene").names["bond"] == "C-H"


def test_the_reading_can_be_watched_and_stopped(wo3, web):
    async def slow(request):
        await asyncio.sleep(0 if "PMC1." in str(request.url) else 60)
        return httpx.Response(200, content=xml(STRETCHING))
    web.replies["amazonaws"] = slow
    first = ask(wo3)
    for _ in range(2):                                      # a double click starts it once
        assert wo3.post(READ.format(first["id"]), json=SCREEN).status_code == 200
    while (card := cards(wo3)[0])["reading"] != {"read": 1, "of": 2}:
        time.sleep(0.01)
    assert card["text"] == first["text"] and len(web.asked_for("europepmc")) == 1
    assert ask(wo3, "check_fit")["text"]                    # other questions do not wait for it
    assert wo3.delete(READ.format(first["id"])).status_code == 200
    card = cards(wo3)[0]                                    # with what was read until then, and more to read
    assert card["reading"] is None and "stretching (one paper)" in row(card, "Peak 2") and card["unread"] == first["unread"]
    assert "1 open article (PubMed Central)" in card["text"] and card["problem"] == ""
    web.replies["amazonaws"] = library(PMC2=f"In WO3 the stretching gives 805 {CM}.")
    assert wo3.post(READ.format(first["id"]), json=SCREEN).status_code == 200
    assert "**stretching** (2 papers)" in when_read(wo3, first["id"])["text"]       # the first one was not lost
    assert len(web.asked_for("PMC1.")) == 1


@pytest.mark.parametrize("part, reply, why", [("europepmc", 503, "Europe PMC"), ("amazonaws", 503, "PubMed Central")])
def test_what_could_not_be_read_is_not_called_nothing(wo3, web, part, reply, why):
    web.replies[part], replies = reply, web.replies[part]
    first = ask(wo3)
    wo3.post(READ.format(first["id"]), json=SCREEN)
    card = when_read(wo3, first["id"])
    assert why in card["problem"] and card["unread"] and "nothing found" not in card["text"]
    web.replies[part] = replies
    wo3.post(READ.format(first["id"]), json=SCREEN)
    card = when_read(wo3, first["id"])
    assert card["problem"] == "" and "**stretching** (2 papers)" in card["text"]


def test_an_answer_never_says_less_than_before(wo3, web):
    """What was read stays with the analysis when the program is closed."""
    first, replies = ask(wo3), web.replies
    for broken in ({}, {**replies, "openalex": 429, "europepmc": 403}):
        peak_lookup._look_ups.clear()
        web.replies = broken
        wo3.post(READ.format(first["id"]), json=SCREEN)
        card = when_read(wo3, first["id"])
        assert "did not answer" in card["problem"] and {**card, "problem": ""} == first
    web.replies = replies
    literature._free_at.clear()
    wo3.post(READ.format(first["id"]), json=SCREEN)
    card = when_read(wo3, first["id"])
    assert row(card, "Peak 1") == row(first, "Peak 1") and "**stretching** (2 papers)" in row(card, "Peak 2") and card["problem"] == ""


@pytest.mark.parametrize("broken", [ImportError("Using SOCKS proxy, but the 'socksio' package is not installed."),
                                    FileNotFoundError("the file with the certificates")])
def test_a_connection_that_cannot_be_used(wo3, monkeypatch, broken):
    def client(**_):
        raise broken
    monkeypatch.setattr(httpx, "AsyncClient", client)
    assert "**Papers were not searched.** The catalogues of papers cannot be reached." in ask(wo3)["text"]


def test_an_error_of_the_program_is_said(wo3, monkeypatch):
    first = ask(wo3)

    async def broken(*_):
        raise RuntimeError("a mistake")
    monkeypatch.setattr(peak_lookup.LookUp, "in_articles", broken)
    wo3.post(READ.format(first["id"]), json=SCREEN)
    card = when_read(wo3, first["id"])
    assert "error in the program" in card["problem"] and card["text"] == first["text"]


def test_an_answer_that_is_gone_or_old_is_not_written_again(wo3, web):
    release = {}

    async def slow(request):
        while not release:
            await asyncio.sleep(0.01)
        return httpx.Response(200, content=xml(STRETCHING))
    web.replies["amazonaws"] = slow
    first, second = ask(wo3), ask(wo3)
    assert wo3.post(READ.format(first["id"]), json=SCREEN).status_code == 200
    assert wo3.delete(f"/api/assistant/messages/{first['id']}").status_code == 200
    assert wo3.post(READ.format(second["id"]), json=SCREEN).status_code == 200
    fit(wo3, [(270, 10), (806, 22), (500, 10)])
    release["now"] = True
    old = when_read(wo3, second["id"])
    assert [card["id"] for card in cards(wo3)] == [second["id"]] and not old["current"] and old["text"] == second["text"]
    assert len(web.asked_for("openalex")) == 1                  # nobody has asked about the peak at 500


@pytest.mark.parametrize("change", ["another fit", "another file", "deleted"])
def test_a_reading_ends_when_nobody_waits_for_it(wo3, web, change, monkeypatch):
    numbers = [f"PMC{n}" for n in range(1, 9)]
    release = {}

    async def slow(request):
        while not release:
            await asyncio.sleep(0.01)
        return httpx.Response(200, content=xml(STRETCHING))
    web.replies.update({"europepmc": found(*numbers), "amazonaws": slow})
    first = ask(wo3)
    wo3.post(READ.format(first["id"]), json=SCREEN)
    while len(web.asked_for("amazonaws")) < peak_lookup.AT_ONCE:
        time.sleep(0.01)
    if change == "another fit":
        fit(wo3, [(272, 12)])
    elif change == "another file":
        spectrum(wo3, "other.txt", 200, 900, [(700, 300, 12)], [(300, 12)])
    else:
        get_session_manager().delete_session(wo3.session_id)
    release["now"] = True
    while assistant._readings:
        time.sleep(0.01)
    assert len(web.asked_for("amazonaws")) == peak_lookup.AT_ONCE and len(web.asked_for("openalex")) == 1


def test_a_copy_of_an_analysis_has_its_own_answers(wo3, web):
    """The answers of a copy have the same names."""
    release = {}

    async def slow(request):
        while not release:
            await asyncio.sleep(0.01)
        return httpx.Response(200, content=library(PMC1=STRETCHING, PMC2=f"In WO3 the stretching gives 805 {CM}.")(request))
    web.replies["amazonaws"] = slow
    first, manager = ask(wo3), get_session_manager()
    copy = SessionClient(wo3.inner)
    ask(copy, "describe_data")
    manager.in_memory(copy.session_id).chat_history = list(manager.in_memory(wo3.session_id).chat_history)
    wo3.post(READ.format(first["id"]), json=SCREEN)
    assert cards(wo3)[0]["reading"] is not None and cards(copy)[0]["reading"] is None
    copy.delete(READ.format(first["id"]))
    copy.delete(f"/api/assistant/messages/{first['id']}")
    release["now"] = True
    assert "**stretching** (2 papers)" in when_read(wo3, first["id"])["text"] and cards(copy) == []


def test_what_is_known_is_shown_without_a_connection(wo3, web):
    spectrum(wo3, "wo3.txt", 200, 900, [(700, 272, 12), (900, 807, 20), (500, 500, 10)], [(272, 12), (807, 20)])
    ask(wo3)
    fit(wo3, [(272, 12), (807, 20), (500, 10)])
    web.replies = {}
    card = ask(wo3)
    assert "**bending** (2 papers)" in row(card, "Peak 1") and re.fullmatch(r"\| Peak 3 \| 500\.\d \| not searched \| – \|", row(card, "Peak 3"))
    assert "**Not every peak was searched.** The catalogues of papers cannot be reached." in card["text"]
    assert card["unread"][0]["searched"] == [pytest.approx(272, abs=1), pytest.approx(807, abs=1)]


def test_other_requests_do_not_wait_for_the_lock_of_an_analysis(wo3):
    session = get_session_manager().in_memory(wo3.session_id)
    asked, answers = threading.Event(), []
    with session.lock:
        thread = threading.Thread(target=lambda: (asked.set(), answers.append(ask(wo3))))
        thread.start()
        asked.wait()
        time.sleep(0.05)
        began = time.monotonic()
        assert wo3.get("/api/health").status_code == 200 and time.monotonic() - began < 1
        assert not answers
    thread.join(10)
    assert "**bending**" in answers[0]["text"]


def test_a_sentence_with_a_name_is_shown_before_better_ones_without():
    tests = [f"{word} the WO3 film gives a peak at 807 {CM}." for word in ("After stretching,", "Under bending,", "During stretching,", "Upon bending,")]
    told = judge(807, *tests, f"The stretching of WO3 is near 803 {CM}.", material="WO3")
    assert told.standing == "one paper" and told.quotes[0].name == "stretching"


def test_a_material_like_one_of_the_table(running, web):
    """Its bands are shown, and the papers are searched for the rest."""
    spectrum(running, "alloy.txt", 340, 700, [(700, 384.6, 3.2), (820, 406, 5.6), (400, 620, 9)], [(384, 4), (406, 5), (620, 9)])
    text = ask(running, material="Mo0.9W0.1S2")["text"]
    assert text.count("The program has no reference values for Mo₀.₉W₀.₁S₂") == 1 and "Peak 3 at 620" in text


def test_without_a_peak_to_explain_there_is_nothing_to_read(wo3):
    answer = ask(wo3, "check_fit")
    assert answer["unread"] == [] and wo3.post(READ.format(answer["id"]), json=SCREEN).status_code == 404
    assert wo3.post(READ.format("unknown"), json=SCREEN).status_code == 404
    assert wo3.delete(READ.format("unknown")).status_code == 200


@pytest.mark.parametrize("function", ["identify_peaks", "compare_material", "find_papers"])
def test_nothing_is_searched_until_the_user_says_so(wo3, web, function):
    """A button does it. Without a word about it from the page, nothing is searched either."""
    for screen in ({"papers": False}, {"papers": None}):
        body = {**SCREEN, **screen}
        answer = wo3.post("/api/assistant/run", json={"function": function, "screen": {k: v for k, v in body.items() if v is not None}}).json()
        assert "**Papers were not searched.**" in answer["text"] and answer["unread"] == [] and web.asked == []
        assert {"do": "search_papers", "label": "Search papers on the internet"} in answer["actions"]
    assert not [action for action in ask(wo3, function)["actions"] if action["do"] == "search_papers"] and web.asked


def test_nothing_is_read_after_it_was_switched_off(wo3, web):
    first, asked = ask(wo3), len(web.asked)
    assert wo3.post(READ.format(first["id"]), json={**SCREEN, "papers": False}).status_code == 404 and len(web.asked) == asked


def test_the_reading_ends_when_the_search_is_switched_off(wo3, web):
    """Also that of an analysis that is not on the screen; what was read until then stays."""
    sent = threading.Event()

    async def slow(request):
        while "PMC1." not in str(request.url) and not sent.is_set():
            await asyncio.sleep(0.01)
        return httpx.Response(200, content=xml(STRETCHING))
    web.replies["europepmc"] = found(*(f"PMC{n}" for n in range(1, 9)))
    web.replies["amazonaws"] = slow
    first = ask(wo3)
    assert wo3.post(READ.format(first["id"]), json=SCREEN).status_code == 200
    while (cards(wo3)[0]["reading"] or {}).get("read") != 1:
        time.sleep(0.01)
    asked = len(web.asked_for("amazonaws"))
    assert wo3.delete("/api/assistant/searches").status_code == 200
    sent.set()
    card = when_read(wo3, first["id"])
    assert "The search for papers on the internet was switched off." in card["problem"] and len(web.asked_for("amazonaws")) == asked
    assert "stretching" in row(card, "Peak 2") and card["unread"] == first["unread"]
    assert wo3.post(READ.format(first["id"]), json=SCREEN).status_code == 200                   # switched on again
    assert when_read(wo3, first["id"])["problem"] == ""


def test_a_known_material_with_one_peak_more(running, web):
    """Only the peak that the table does not explain is looked up."""
    spectrum(running, "flake.txt", 340, 480, [(700, 384.6, 3.2), (820, 403.2, 5.6), (400, 430, 6)], [(384, 4), (403, 5), (430, 6)])
    web.replies = {"openalex": abstracts("The LA mode of MoS2 is at 431 cm-1.")}
    answer = ask(running, material="MoS2")
    assert "**E2g** of MoS₂" in row(answer, "E2g") and answer["unread"][0]["positions"] == [pytest.approx(430, abs=0.5)]
    assert re.search(r"Peak 3 at 430(\.\d)? cm⁻¹ is not in the table of the program, so papers about MoS₂ were searched:", answer["text"])
    assert answer["text"].count("| Peak 3 |") == 1 and "LA band (one paper)" in row(answer, "Peak 3")


def test_the_link_for_papers_that_are_not_open(wo3, web):
    web.replies = {"openalex": abstracts(), "europepmc": found()}
    first = ask(wo3)
    assert "scholar.google.com" not in first["text"]
    wo3.post(READ.format(first["id"]), json=SCREEN)
    text = when_read(wo3, first["id"])["text"]
    assert text.count("nothing found; the peak can be right all the same") == 2
    assert "[Search Google Scholar](https://scholar.google.com/scholar?q=WO3+Raman+%22272+cm-1%22)" in text
