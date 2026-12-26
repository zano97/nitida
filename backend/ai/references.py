"""
The papers the assistant quotes: the ones the reference values were read in, and the ones to cite
for the methods of the program. The bibliographic data are the ones of Crossref and OpenAlex.
"""

from __future__ import annotations

import functools
import re
from typing import Any, Dict, NamedTuple, Optional


class Reference(NamedTuple):
    authors: str                        # "Lee, Changgu; Yan, Hugen": family name first
    title: str
    journal: str = ""
    year: Optional[int] = None
    volume: str = ""
    issue: str = ""
    pages: str = ""
    doi: str = ""
    url: str = ""                       # for a paper without a DOI

    @property
    def link(self) -> str:
        return f"https://doi.org/{self.doi}" if self.doi else self.url

    @property
    def short(self) -> str:
        """"Lee et al. 2010"."""
        families = [person.split(",")[0].strip() for person in self.authors.split(";") if person.strip()]
        names = f"{families[0]} et al." if len(families) > 2 else " and ".join(families)
        return " ".join(str(part) for part in (names, self.year) if part)

    def is_work_of(self, other: Reference) -> bool:
        """The same one, or a preprint and its paper."""
        if self.doi and self.doi.lower() == other.doi.lower():
            return True
        first, second = (reference.authors.partition(",")[0].strip().lower() for reference in (self, other))
        return bool(_letters(self.title)) and _letters(self.title) == _letters(other.title) and (
            first == second or not (first and second) or self.year is not None and self.year == other.year)

    def or_paper(self, other: Reference) -> Reference:
        """Of a preprint and its paper the one with a volume."""
        return other if other.volume and not self.volume else self

    def to_json(self) -> Dict[str, Any]:
        return {**self._asdict(), "url": self.link}


@functools.lru_cache(maxsize=4096)
def _letters(title: str) -> str:
    return re.sub(r"\W", "", title.lower())


LEE = Reference(
    "Lee, Changgu; Yan, Hugen; Brus, Louis E.; Heinz, Tony F.; Hone, James; Ryu, Sunmin",
    "Anomalous Lattice Vibrations of Single- and Few-Layer MoS2",
    "ACS Nano", 2010, "4", "5", "2695-2700", "10.1021/nn1003937")
LI = Reference(
    "Li, Hong; Zhang, Qing; Yap, Chin Chong Ray; Tay, Beng Kang; Edwin, Teo Hang Tong; Olivier, Aurelien; Baillargeat, Dominique",
    "From Bulk to Monolayer MoS2: Evolution of Raman Scattering",
    "Advanced Functional Materials", 2012, "22", "7", "1385-1390", "10.1002/adfm.201102111")
HO = Reference(
    "Ho, Yen-Teng; Ma, Chun-Hao; Luong, Tien-Tung; Wei, Lin-Lung; Yen, Tzu-Chun; Hsu, Wei-Ting; Chang, Wen-Hao; Chu, Yung-Ching; Tu, Yung-Yi; Pande, Krishna Prasad; Chang, Edward Yi",
    "Layered MoS2 grown on c-sapphire by pulsed laser deposition",
    "physica status solidi (RRL) – Rapid Research Letters", 2015, "9", "3", "187-191", "10.1002/pssr.201409561")
WEN = Reference(
    "Wen, Y.Y.; Zeng, X.B.; Chen, X.X.; Wang, W.Z.; Ding, J.; Xu, S.E.",
    "Synthesis of Monolayer MoS2 by CVD Approach",
    "Proceedings of the 2nd International Conference on Advanced Material Engineering", 2016, "", "", "1034-1039", "10.2991/ame-16.2016.167")
LIVNEH = Reference(
    "Livneh, Tsachi; Spanier, Jonathan E.",
    "A comprehensive multiphonon spectral analysis in MoS2",
    "2D Materials", 2015, "2", "3", "035003", "10.1088/2053-1583/2/3/035003")
PLACIDI = Reference(
    "Placidi, Marcel; Dimitrievska, Mirjana; Izquierdo-Roca, Victor; Fontané, Xavier; Castellanos-Gomez, Andres; Pérez-Tomás, Amador; Mestres, Narcis; Espindola-Rodriguez, Moises; López-Marino, Simon; Neuschitzer, Markus; Bermudez, Veronica; Yaremko, Anatoliy; Pérez-Rodríguez, Alejandro",
    "Multiwavelength excitation Raman scattering analysis of bulk and two-dimensional MoS2: vibrational properties of atomically thin MoS2 layers",
    "2D Materials", 2015, "2", "3", "035006", "10.1088/2053-1583/2/3/035006")
ZHANG = Reference(
    "Zhang, Xin; Qiao, Xiao-Fen; Shi, Wei; Wu, Jiang-Bin; Jiang, De-Sheng; Tan, Ping-Heng",
    "Phonon and Raman scattering of two-dimensional transition metal dichalcogenides from monolayer, multilayer to bulk material",
    "Chemical Society Reviews", 2015, "44", "9", "2757-2785", "10.1039/C4CS00282B")
CHAKRABORTY = Reference(
    "Chakraborty, Biswanath; Bera, Achintya; Muthu, D. V. S.; Bhowmick, Somnath; Waghmare, U. V.; Sood, A. K.",
    "Symmetry-dependent phonon renormalization in monolayer MoS2 transistor",
    "Physical Review B.", 2012, "85", "16", "161403", "10.1103/PhysRevB.85.161403")
CONLEY = Reference(
    "Conley, Hiram J.; Wang, Bin; Ziegler, Jed I.; Haglund, Richard F.; Pantelides, Sokrates T.; Bolotin, Kirill I.",
    "Bandgap Engineering of Strained Monolayer and Bilayer MoS2",
    "Nano Letters", 2013, "13", "8", "3626-3630", "10.1021/nl4014748")
MIGNUZZI = Reference(
    "Mignuzzi, Sandro; Pollard, Andrew J.; Bonini, Nicola; Brennan, Barry; Gilmore, Ian S.; Pimenta, Marcos A.; Richards, David; Roy, Debdulal",
    "Effect of disorder on Raman scattering of single-layer MoS2",
    "Physical Review B.", 2015, "91", "19", "195411", "10.1103/PhysRevB.91.195411")
SAHOO_MOS2 = Reference(
    "Sahoo, Satyaprakash; Gaur, Anand P. S.; Ahmadi, Majid; Guinel, Maxime J.-F.; Katiyar, Ram S.",
    "Temperature-Dependent Raman Studies and Thermal Conductivity of Few-Layer MoS2",
    "The Journal of Physical Chemistry C.", 2013, "117", "17", "9042-9047", "10.1021/jp402509w")
PAWBAKE = Reference(
    "Pawbake, Amit S.; Waykar, Ravindra G.; Late, Dattatray J.; Jadkar, Sandesh R.",
    "Highly Transparent Wafer-Scale Synthesis of Crystalline WS2 Nanoparticle Thin Film for Photodetector and Humidity-Sensing Applications",
    "ACS Applied Materials & Interfaces", 2016, "8", "5", "3359-3365", "10.1021/acsami.5b11325")
SHANMUGAM = Reference(
    "Shanmugam, Mariyappan; Bansal, Tanesh; Durcan, Chris A.; Yu, Bin",
    "Schottky-barrier solar cell based on layered semiconductor tungsten disulfide nanofilm",
    "Applied Physics Letters", 2012, "101", "26", "263902", "10.1063/1.4773525")
SMITHE = Reference(
    "Smithe, Kirby K. H.; Krayev, Andrey V.; Bailey, Connor S.; Lee, Hye Ryoung; Yalon, Eilam; Aslan, Burak; Muñoz Rojo, Miguel; Krylyuk, Sergiy; Taheri, Payam; Davydov, Albert V.; Heinz, Tony F.; Pop, Eric",
    "Nanoscale Heterogeneities in Monolayer MoSe2 Revealed by Correlated Scanning Probe Microscopy and Tip-Enhanced Raman Spectroscopy",
    "ACS Applied Nano Materials", 2018, "1", "2", "572-579", "10.1021/acsanm.7b00083")
SANTIAGO = Reference(
    "Santiago, Peter Joseph; Ramirez, Francisco; Tavassol, Hadi",
    "In-situ Raman analysis of hydrogenation in well-defined ultrathin molybdenum diselenide deposits synthesized through vapor phase deposition",
    "Scientific Reports", 2020, "10", "1", "10190", "10.1038/s41598-020-67132-0")
KIM = Reference(
    "Kim, Sanghun; Kim, Kangwon; Lee, Jae-Ung; Cheong, Hyeonsik",
    "Excitonic resonance effects and Davydov splitting in circularly polarized Raman spectra of few-layer WSe2",
    "2D Materials", 2017, "4", "4", "045002", "10.1088/2053-1583/aa8312")
AKINTOLA = Reference(
    "Akintola, K.; Andrews, G T.; Curnoe, S H.; Koehler, M R.; Keppens, V.",
    "Raman and Brillouin scattering studies of bulk 2H-WSe2",
    "Journal of Physics: Condensed Matter", 2015, "27", "39", "395401", "10.1088/0953-8984/27/39/395401")
LI_WSE2 = Reference(
    "Li, Hai; Wu, Jumiati; Yin, Zongyou; Zhang, Hua",
    "Preparation and Applications of Mechanically Exfoliated Single-Layer and Multilayer MoS2 and WSe2 Nanosheets",
    "Accounts of Chemical Research", 2014, "47", "4", "1067-1075", "10.1021/ar4002312")
GARTIA = Reference(
    "Gartia, Anurag; Pradhan, Diana; Sahoo, Kiran K.; Biswal, Sameer R.; Sabat, Somesh; Kar, Jyoti P.",
    "Role of growth temperature on microstructural and electronic properties of rapid thermally grown MoTe2 thin film for infrared detection",
    "Nanotechnology", 2024, "35", "50", "505704", "10.1088/1361-6528/ad785f")
GRZESZCZYK = Reference(
    "Grzeszczyk, M.; Gołasa, K.; Molas, M. R.; Nogajewski, K.; Zinkiewicz, M.; Potemski, M.; Wysmołek, A.; Babiński, A.",
    "Raman scattering from the bulk inactive out-of-plane B2g mode in few-layer MoTe2",
    "Scientific Reports", 2018, "8", "1", "17745", "10.1038/s41598-018-35510-4")
VIDANO = Reference(
    "Vidano, R.; Fischbach, D. B.",
    "New Lines in the Raman Spectra of Carbons and Graphite",
    "Journal of the American Ceramic Society", 1978, "61", "1-2", "13-17", "10.1111/j.1151-2916.1978.tb09219.x")
GUPTA = Reference(
    "Gupta, A.; Chen, G.; Joshi, P.; Tadigadapa, S.; Eklund, P. C.",
    "Raman Scattering from High-Frequency Phonons in Supported n-Graphene Layer Films",
    "Nano Letters", 2006, "6", "12", "2667-2673", "10.1021/nl061420a")
FERRARI = Reference(
    "Ferrari, A. C.; Meyer, J. C.; Scardaci, V.; Casiraghi, C.; Lazzeri, M.; Mauri, F.; Piscanec, S.; Jiang, D.; Novoselov, K. S.; Roth, S.; Geim, A. K.",
    "Raman Spectrum of Graphene and Graphene Layers",
    "Physical Review Letters", 2006, "97", "18", "187401", "10.1103/PhysRevLett.97.187401")
CASIRAGHI = Reference(
    "Casiraghi, C.; Pisana, S.; Novoselov, K. S.; Geim, A. K.; Ferrari, A. C.",
    "Raman fingerprint of charged impurities in graphene",
    "Applied Physics Letters", 2007, "91", "23", "233108", "10.1063/1.2818692")
CALIZO = Reference(
    "Calizo, I.; Balandin, A. A.; Bao, W.; Miao, F.; Lau, C. N.",
    "Temperature Dependence of the Raman Spectra of Graphene and Graphene Multilayers",
    "Nano Letters", 2007, "7", "9", "2645-2649", "10.1021/nl071033g")
MOHIUDDIN = Reference(
    "Mohiuddin, T. M. G.; Lombardo, A.; Nair, R. R.; Bonetti, A.; Savini, G.; Jalil, R.; Bonini, N.; Basko, D. M.; Galiotis, C.; Marzari, N.; Novoselov, K. S.; Geim, A. K.; Ferrari, A. C.",
    "Uniaxial strain in graphene by Raman spectroscopy: G peak splitting, Grüneisen parameters, and sample orientation",
    "Physical Review B.", 2009, "79", "20", "205433", "10.1103/PhysRevB.79.205433")
JORIO = Reference(
    "Jorio, Ado; Ferreira, Erlon H. Martins; Moutinho, Marcus V. O.; Stavale, Fernando; Achete, Carlos A.; Capaz, Rodrigo B.",
    "Measuring disorder in graphene with the G and D bands",
    "physica status solidi (b)", 2010, "247", "11-12", "2980-2982", "10.1002/pssb.201000247")
CANCADO = Reference(
    "Cançado, L. G.; Jorio, A.; Ferreira, E. H. Martins; Stavale, F.; Achete, C. A.; Capaz, R. B.; Moutinho, M. V. O.; Lombardo, A.; Kulmala, T. S.; Ferrari, A. C.",
    "Quantifying Defects in Graphene via Raman Spectroscopy at Different Excitation Energies",
    "Nano Letters", 2011, "11", "8", "3190-3196", "10.1021/nl201432g")
WEATHERUP = Reference(
    "Weatherup, Robert S.; Dlubak, Bruno; Hofmann, Stephan",
    "Kinetic Control of Catalytic CVD for High-Quality Graphene at Low Temperatures",
    "ACS Nano", 2012, "6", "11", "9996-10003", "10.1021/nn303674g")
AHMED = Reference(
    "Ahmed, K.; Dahal, R.; Weltz, A.; Lu, J.-Q.; Danon, Y.; Bhat, I. B.",
    "Growth of hexagonal boron nitride on (111) Si for deep UV photonics and thermal neutron detection",
    "Applied Physics Letters", 2016, "109", "11", "113501", "10.1063/1.4962831")
MANDAL = Reference(
    "Mandal, Rajesh; Pramanik, Subhamay; Nath, Rajib",
    "Study of dielectric parameters of hexagonal boron nitride thin film fabricated by RF magnetron sputtering method",
    "Journal of Scientific Enquiry", 2023, "3", "1", "", "10.54280/jse.233105")
SUGAI = Reference(
    "Sugai, Shunji; Ueda, Toru; Murase, Kazuo",
    "Pressure Dependence of the Lattice Vibration in the Orthorhombic and Rhombohedral Structures of Black Phosphorus",
    "Journal of the Physical Society of Japan", 1981, "50", "10", "3356-3361", "10.1143/jpsj.50.3356")
TAKAHASHI = Reference(
    "Takahashi, Jun-ichi; Makino, Takahiro",
    "Raman scattering measurement of silicon-on-insulator substrates formed by high-dose oxygen-ion implantation",
    "Journal of Applied Physics", 1988, "63", "1", "87-91", "10.1063/1.340467")
WILTON = Reference(
    "de Wilton, A. C.; Simard-Normandin, M.; Wong, P. T. T.",
    "A Raman Study Of The Dopant Distribution In Submicron Pn Junctions In B+ Or BF2+ Ion Implanted Silicon",
    "Proceedings of SPIE", 1986, "623", "", "26-35", "10.1117/12.961190")
BALKANSKI = Reference(
    "Balkanski, M.; Wallis, R. F.; Haro, E.",
    "Anharmonic effects in light scattering due to optical phonons in silicon",
    "Physical Review B.", 1983, "28", "4", "1928-1934", "10.1103/PhysRevB.28.1928")
DE_WOLF = Reference(
    "De Wolf, Ingrid",
    "Micro-Raman spectroscopy to study local mechanical stress in silicon integrated circuits",
    "Semiconductor Science and Technology", 1996, "11", "2", "139-154", "10.1088/0268-1242/11/2/001")
OHSAKA = Reference(
    "Ohsaka, Toshiaki; Izumi, Fujio; Fujiki, Yoshinori",
    "Raman spectrum of anatase, TiO2",
    "Journal of Raman Spectroscopy", 1978, "7", "6", "321-324", "10.1002/jrs.1250070606")
SAHOO = Reference(
    "Sahoo, Satyaprakash; Arora, A. K.; Sridharan, V.",
    "Raman Line Shapes of Optical Phonons of Different Symmetries in Anatase TiO2 Nanocrystals",
    "The Journal of Physical Chemistry C.", 2009, "113", "39", "16927-16933", "10.1021/jp9046193")
NASSAR = Reference(
    "Nassar, Zaher Mahmoud; Yükselici, Mehmet Hikmet",
    "The Effect of Strain and Grain Size on Phonon and Electron Confinements in TiO2 Thin Films",
    "physica status solidi (b)", 2018, "255", "6", "1700636", "10.1002/pssb.201700636")
BABU = Reference(
    "Venkatesha Babu, K. R.; Renuka, C. G.",
    "Mixed fuel approach for the fabrication of TiO2:Dy3+(1-11 mol%) nanophosphors: Applications towards wLED and latent finger print detection",
    "AIP Conference Proceedings", 2019, "2115", "", "030139", "10.1063/1.5112978")
WU = Reference(
    "Wu, Shenghua; Mao, Jingwen; Yu, Hong; Tan, Daorong; Geng, Xinxia",
    "Upper temperature limits of orogenic gold deposit formation: Constraints from TiO2 polymorphs in the Dongyuan Au deposit, Jiangnan Orogen, China",
    "American Mineralogist", 2021, "106", "11", "1809-1817", "10.2138/am-2021-7754")
NASDALA = Reference(
    "Nasdala, Lutz; Hofmeister, Wolfgang; Harris, Jeffrey W.; Glinnemann, Jürgen",
    "Growth zoning and strain patterns inside diamond crystals as revealed by Raman maps",
    "American Mineralogist", 2005, "90", "4", "745-748", "10.2138/am.2005.1690")
AZUHATA = Reference(
    "Azuhata, T.; Sota, T.; Suzuki, K.; Nakamura, S.",
    "Polarized Raman spectra in GaN",
    "Journal of Physics: Condensed Matter", 1995, "7", "10", "L129-L133", "10.1088/0953-8984/7/10/002")
GANESH = Reference(
    "Dev G, Sarang; Sharma, Vikas; Singh, Ashish; Baghel, Vidushi Singh; Yanagida, Masatoshi; Nagataki, Atsuko; Tripathi, Neeti",
    "Raman spectroscopic study of ZnO/NiO nanocomposites based on spatial correlation model",
    "RSC Advances", 2019, "9", "46", "26956-26960", "10.1039/c9ra04555d")
NAKASHIMA = Reference(
    "Nakashima, S.; Nakatake, Y.; Harima, H.; Katsuno, M.; Ohtani, N.",
    "Detection of stacking faults in 6H-SiC by Raman scattering",
    "Applied Physics Letters", 2000, "77", "22", "3612-3614", "10.1063/1.1329629")
PIETAK = Reference(
    "Piętak, Karolina; Jagiełło, Jakub; Dobrowolski, Artur; Budzich, Rafał; Wysmołek, Andrzej; Ciuk, Tymoteusz",
    "Enhancement of graphene-related and substrate-related Raman modes through dielectric layer deposition",
    "Applied Physics Letters", 2022, "120", "6", "063105", "10.1063/5.0082694")
CHUNG = Reference(
    "Chung, Gwiy Sang; Chung, Yun Sik; Nishino, Shigehiro",
    "Physical Characteristics of 3C-SiC Thin-films Grown on Si(100) Water",
    "Journal of Korean Institute of Electrical and Electronic Materials Engineers", 2002, "15", "11", "953-957", "10.4313/jkem.2002.15.11.953")
THAPA = Reference(
    "Thapa, Juddha; Liu, Bo; Woodruff, Steven D.; Chorpening, Benjamin T.; Buric, Michael P.",
    "Raman scattering in single-crystal sapphire at elevated temperatures",
    "Applied Optics", 2017, "56", "31", "8598-8606", "10.1364/ao.56.008598")
KONTOYANNIS = Reference(
    "Kontoyannis, Christos G.; Vagenas, Nikos V.",
    "Calcium carbonate phase analysis using XRD and FT-Raman spectroscopy",
    "The Analyst", 2000, "125", "2", "251-255", "10.1039/a908609i")
FROST = Reference(
    "Frost, Ray L.; Palmer, Sara J.; Theiss, Frederick",
    "Synthesis and Raman spectroscopic characterisation of hydrotalcites based on the formula Ca6Al2(CO3)(OH)16·4H2O",
    "Journal of Raman Spectroscopy", 2011, "42", "5", "1163-1167", "10.1002/jrs.2827")
WANG = Reference(
    "Wang, Liang; Liu, Weimin; Fang, Chong",
    "Elucidating low-frequency vibrational dynamics in calcite and water with time-resolved third-harmonic generation spectroscopy",
    "Physical Chemistry Chemical Physics", 2015, "17", "26", "17034-17040", "10.1039/c5cp01813g")
SCHMIDT = Reference(
    "Schmidt, Christian; Ziemann, Martin A.",
    "In-situ Raman spectroscopy of quartz: A pressure sensor for hydrothermal diamond-anvil cell experiments at elevated temperatures",
    "American Mineralogist", 2000, "85", "11-12", "1725-1734", "10.2138/am-2000-11-1216")
RYAN = Reference(
    "Ryan, C. G.; Clayton, E.; Griffin, W. L.; Sie, S. H.; Cousens, D. R.",
    "SNIP, a statistics-sensitive background treatment for the quantitative analysis of PIXE spectra in geoscience applications",
    "Nuclear Instruments and Methods in Physics Research Section B: Beam Interactions with Materials and Atoms", 1988, "34", "3", "396-402", "10.1016/0168-583X(88)90063-8")
BAEK = Reference(
    "Baek, Sung-June; Park, Aaron; Ahn, Young-Jin; Choo, Jaebum",
    "Baseline correction using asymmetrically reweighted penalized least squares smoothing",
    "The Analyst", 2015, "140", "1", "250-257", "10.1039/C4AN01061B")
KNEEN = Reference(
    "Kneen, M. A.; Annegarn, H. J.",
    "Algorithm for fitting XRF, SEM and PIXE X-ray spectra backgrounds",
    "Nuclear Instruments and Methods in Physics Research Section B: Beam Interactions with Materials and Atoms", 1996, "109-110", "", "209-213", "10.1016/0168-583X(95)00908-6")
MARQUARDT = Reference(
    "Marquardt, Donald W.",
    "An Algorithm for Least-Squares Estimation of Nonlinear Parameters",
    "Journal of the Society for Industrial and Applied Mathematics", 1963, "11", "2", "431-441", "10.1137/0111030")
WERTHEIM = Reference(
    "Wertheim, G. K.; Butler, M. A.; West, K. W.; Buchanan, D. N. E.",
    "Determination of the Gaussian and Lorentzian content of experimental line shapes",
    "Review of Scientific Instruments", 1974, "45", "11", "1369-1371", "10.1063/1.1686503")
JOLLIFFE = Reference(
    "Jolliffe, Ian T.; Cadima, Jorge",
    "Principal component analysis: a review and recent developments",
    "Philosophical Transactions of the Royal Society A: Mathematical, Physical and Engineering Sciences", 2016, "374", "2065", "20150202", "10.1098/rsta.2015.0202")
LEE_NMF = Reference(
    "Lee, Daniel D.; Seung, H. Sebastian",
    "Learning the parts of objects by non-negative matrix factorization",
    "Nature", 1999, "401", "6755", "788-791", "10.1038/44565")
DE_JUAN = Reference(
    "de Juan, Anna; Tauler, Romà",
    "Multivariate Curve Resolution (MCR) from 2000: Progress in Concepts and Applications",
    "Critical Reviews in Analytical Chemistry", 2006, "36", "3-4", "163-176", "10.1080/10408340600970005")
LLOYD = Reference(
    "Lloyd, S.",
    "Least squares quantization in PCM",
    "IEEE Transactions on Information Theory", 1982, "28", "2", "129-137", "10.1109/TIT.1982.1056489")
ROUSSEEUW = Reference(
    "Rousseeuw, Peter J.",
    "Silhouettes: A graphical aid to the interpretation and validation of cluster analysis",
    "Journal of Computational and Applied Mathematics", 1987, "20", "", "53-65", "10.1016/0377-0427(87)90125-7")
MCINNES = Reference(
    "McInnes, Leland; Healy, John; Saul, Nathaniel; Großberger, Lukas",
    "UMAP: Uniform Manifold Approximation and Projection",
    "Journal of Open Source Software", 2018, "3", "29", "861", "10.21105/joss.00861")
MCINNES_HDBSCAN = Reference(
    "McInnes, Leland; Healy, John; Astels, Steve",
    "hdbscan: Hierarchical density based clustering",
    "The Journal of Open Source Software", 2017, "2", "11", "205", "10.21105/joss.00205")
MORAN = Reference(
    "Moran, P. A. P.",
    "Notes on Continuous Stochastic Phenomena",
    "Biometrika", 1950, "37", "1-2", "17-23", "10.1093/biomet/37.1-2.17")
NASCIMENTO = Reference(
    "Nascimento, J. M. P.; Dias, J. M. B.",
    "Vertex component analysis: a fast algorithm to unmix hyperspectral data",
    "IEEE Transactions on Geoscience and Remote Sensing", 2005, "43", "4", "898-910", "10.1109/TGRS.2005.844293")
DEMPSTER = Reference(
    "Dempster, A. P.; Laird, N. M.; Rubin, D. B.",
    "Maximum Likelihood from Incomplete Data Via the EM Algorithm",
    "Journal of the Royal Statistical Society: Series B (Methodological)", 1977, "39", "1", "1-22", "10.1111/j.2517-6161.1977.tb01600.x")
WARD = Reference(
    "Ward, Joe H.",
    "Hierarchical Grouping to Optimize an Objective Function",
    "Journal of the American Statistical Association", 1963, "58", "301", "236-244", "10.1080/01621459.1963.10500845")
VON_LUXBURG = Reference(
    "von Luxburg, Ulrike",
    "A tutorial on spectral clustering",
    "Statistics and Computing", 2007, "17", "4", "395-416", "10.1007/s11222-007-9033-z")
BARKER = Reference(
    "Barker, Matthew; Rayens, William",
    "Partial least squares for discrimination",
    "Journal of Chemometrics", 2003, "17", "3", "166-173", "10.1002/cem.785")
CORTES = Reference(
    "Cortes, Corinna; Vapnik, Vladimir",
    "Support-vector networks",
    "Machine Learning", 1995, "20", "3", "273-297", "10.1007/BF00994018")
BREIMAN = Reference(
    "Breiman, Leo",
    "Random Forests",
    "Machine Learning", 2001, "45", "1", "5-32", "10.1023/A:1010933404324")
COX = Reference(
    "Cox, D. R.",
    "The Regression Analysis of Binary Sequences",
    "Journal of the Royal Statistical Society: Series B (Methodological)", 1958, "20", "2", "215-232", "10.1111/j.2517-6161.1958.tb00292.x")
COVER = Reference(
    "Cover, T.; Hart, P.",
    "Nearest neighbor pattern classification",
    "IEEE Transactions on Information Theory", 1967, "13", "1", "21-27", "10.1109/TIT.1967.1053964")
FRIEDMAN = Reference(
    "Friedman, Jerome H.",
    "Greedy function approximation: A gradient boosting machine",
    "The Annals of Statistics", 2001, "29", "5", "1189-1232", "10.1214/aos/1013203451")
BENJAMINI = Reference(
    "Benjamini, Yoav; Hochberg, Yosef",
    "Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing",
    "Journal of the Royal Statistical Society: Series B (Methodological)", 1995, "57", "1", "289-300", "10.1111/j.2517-6161.1995.tb02031.x")
VAN_DER_MAATEN = Reference(
    "van der Maaten, Laurens; Hinton, Geoffrey",
    "Visualizing Data using t-SNE",
    "Journal of Machine Learning Research", 2008, "9", "86", "2579-2605",
    url="https://www.jmlr.org/papers/v9/vandermaaten08a.html")
