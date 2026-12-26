"""
What the words of the program and of its field mean, as they are used here, with the paper to
cite for each method. ``written`` is how people ask for them, in five languages.
"""

from __future__ import annotations

import re
from typing import NamedTuple, Optional, Tuple

from ai.question import plain
from ai.references import (
    BAEK, BARKER, BENJAMINI, BREIMAN, CORTES, COVER, COX, DE_JUAN, DEMPSTER, FERRARI, FRIEDMAN, GUPTA, JOLLIFFE,
    KNEEN, LEE_NMF, LI, LLOYD, MARQUARDT, MCINNES, MCINNES_HDBSCAN, MORAN, NASCIMENTO, Reference, ROUSSEEUW, RYAN,
    VAN_DER_MAATEN, VON_LUXBURG, WARD, WERTHEIM,
)


class Term(NamedTuple):
    name: str
    written: str
    means: str
    sources: Tuple[Reference, ...] = ()


TERMS: Tuple[Term, ...] = (
    # --- Raman
    Term("Raman scattering", r"raman|raman (?:scattering|effect|spectroscopy)|(?:effetto|diffusione|spettroscopia|effet|efecto|dispersi[oó]n|espectroscopia) raman|raman-?(?:streuung|effekt|spektroskopie)",
         "Most of the light comes back from a sample with the colour it had. A tiny part comes back with a little less "
         "energy: it left it in a vibration of the atoms. A Raman spectrum counts this light for every loss of energy, "
         "so each peak is a vibration."),
    Term("Raman shift", r"raman[ -]?shift|(?:spostamento|d[eé]calage|desplazamiento) raman|raman-?verschiebung|wavenumbers?|numero d'onda|wellenzahl|nombre d'onde|n[uú]mero de onda|cm-?1|cm⁻¹",
         "The energy the light lost, in wavenumbers (cm⁻¹). It belongs to the material and not to the laser, so spectra "
         "taken with different lasers can be compared. A few bands are an exception: D and 2D of graphene move with the laser."),
    Term("Phonon", r"(?:ph|f)on[oóe]n[esi]*|phononen?|vibration(?:s|al mode)?|vibrazion[ei]|schwingung(?:en)?|vibraci[oó]n(?:es)?|mod[oi] vibrazional[ei]",
         "A vibration in which the atoms of a crystal move in step. A Raman peak is the energy of one phonon, or of two "
         "of them together."),
    Term("E2g, A1g", r"e ?2 ?g|a ?1 ?g|e ?1 ?g|b ?[12] ?g|a ?2 ?u|irreducible representation|simmetria|symmetr\w+|simetr[ií]a",
         "These names say which symmetry a vibration has. In layered crystals such as MoS₂, E2g is a vibration in the "
         "plane of the layers and A1g one out of the plane."),
    Term("D, G and 2D", r"(?:banda?|bande|peak|picco|pic|pico) (?:d|g|2d)|(?:d|g|2d)[ -](?:band[ae]?|peak)|2d (?:del|dei|di|of|in|von|du|de) (?:the |il |la |le |el )?gra\w+|(?:il|the|la|le|el|der|die) 2d",
         "The bands of graphene and graphite. G is the vibration of neighbouring carbon atoms in the plane. D needs "
         "defects or edges. 2D is a band of two phonons, there also without defects; its shape changes with the number "
         "of layers.", (GUPTA, FERRARI)),
    Term("Second-order bands", r"2 ?la|overtones?|second[- ]order|secondo ordine|zweiter ordnung|(?:second|deuxi[eè]me) ordre|segundo orden|armonic[ai] superior[ei]|combination band",
         "Bands in which the light sets off two vibrations at once. They are wider than the others, and strong when the "
         "laser is in resonance with the material. The 2LA band of MoS₂ is one of them.", (LI,)),
    Term("Resonance", r"resonan(?:ce|z|t)|risonan(?:za|te)|r[eé]sonan(?:ce|t)|resonan(?:cia|te)",
         "When the energy of the laser is close to one that the electrons of the material can take up, some bands become "
         "many times stronger. Height ratios measured with different lasers cannot be compared."),
    Term("Fluorescence", r"fluores[a-zà-ü]*|photoluminescence|fotoluminescenza",
         "Light that the sample or an impurity gives off after absorbing the laser. It is broad and can be much stronger "
         "than the Raman signal: most of the background is fluorescence."),
    Term("Strain", r"strain|stress|tension|deformazion[ei]|sforzo|tensione|verspannung|dehnung|contrainte|d[eé]formation|tensi[oó]n|deformaci[oó]n",
         "The atoms are pulled apart or pressed together, for example by the substrate. Bonds that are pulled vibrate "
         "more slowly, so tension moves peaks to lower wavenumbers and compression to higher ones."),
    Term("Doping", r"dop(?:ing|ed|age|ado|aggio)|drogaggio|drogat[oa]|dotierung|dopaje",
         "Extra electrons or holes in a material, from impurities, from the substrate or from a voltage. They change the "
         "position and the width of the vibrations that the electrons feel."),
    Term("Defects and disorder", r"defects?|disorder|difett[oi]|disordine|defekte?|unordnung|d[eé]fauts?|d[eé]sordre|defectos?|desorden",
         "Missing or foreign atoms, edges and grain boundaries. They broaden the peaks, and allow bands that a perfect "
         "crystal does not show, such as D in graphene."),

    # --- The peaks
    Term("FWHM", r"fwhm|full width(?: at half maximum)?|(?:peak |line)?widths?|larghezz[ae](?: a met[aà] altezza)?|(?:halbwerts)?breiten?|largeurs?(?: [aà] mi-hauteur)?|anchuras?(?: a media altura)?|ancho",
         "Full width at half maximum: how wide a peak is at half of its height, in cm⁻¹. Every width in this program is "
         "an FWHM, whatever the shape of the peak. Good crystals have narrow peaks; disorder, uneven strain and the "
         "spectrometer broaden them."),
    Term("Lorentzian", r"lorentz(?:ian[oae]?|kurve)?|lorentzienn?e?",
         "The shape of a vibration that dies out with time: a sharp top and wide wings. It is the usual choice for crystals."),
    Term("Gaussian", r"gauss(?:ian[oae]?|kurve)?|gaussienn?e?",
         "The bell curve: a round top and almost no wings. It fits when many slightly different vibrations add up, as in "
         "disordered materials, or when the spectrometer decides the width."),
    Term("Pseudo-Voigt", r"(?:pseudo-?)?voigt|η|\beta\b|lorentzian share",
         "The sum of a Lorentzian and a Gaussian with the same position and FWHM. The share η of the Lorentzian is fitted "
         "for every peak: 1 is a pure Lorentzian, 0 a pure Gaussian.", (WERTHEIM,)),
    Term("Height", r"heights?|amplitudes?|altezz[ae]|ampiezz[ae]|h[oö]hen?|hauteurs?|alturas?|intensit(?:y|ies|[aà]|[aä]t(?:en)?|[eé]s?)|intensidad(?:es)?",
         "How far the top of a fitted peak is above the baseline, in the units of the file. It depends on the laser and on "
         "the focus: compare ratios of heights rather than heights."),
    Term("Area", r"areas?|aree|fl[aä]chen?|aires?|[aá]reas?|integrated intensity|integrale",
         "The whole surface under a fitted peak. Unlike the height it does not get smaller when the same signal is spread "
         "over a wider peak."),
    Term("Height ratio", r"(?:(?:height|intensity|peak|area) )?ratios?|rapport[oi]?|verh[aä]ltniss?e?|cocientes?|proporci[oó]n|i\(?d\)?/i\(?g\)?",
         "The height of a peak divided by the height of another one of the same spectrum. The laser power and the focus "
         "cancel out, so it can be compared between spots and samples."),

    # --- The fit
    Term("Fit", r"fit(?:ting)?|curve fitting|anpassung|ajustement|ajuste|interpolazione",
         "The sum of the peaks and of a constant baseline is moved as close as possible to the measured spectrum. The "
         "result is the position, the height and the FWHM of every peak."),
    Term("Enhanced and Standard", r"enhanced|standard|lmfit|curve_?fit|(?:fitting )?(?:engine|motore)|levenberg(?:-| )?marquardt|least squares|minimi quadrati|kleinste quadrate|moindres carr[eé]s|m[ií]nimos cuadrados",
         "The two ways to look for the best fit, both with least squares. Standard starts once, from the peak table. "
         "Enhanced starts from many places and keeps the best result, so it depends less on where the peaks were put.",
         (MARQUARDT,)),
    Term("R²", r"r ?(?:2|²|\^2|squared|quadro|quadrato|quadrat|carr[eé]|cuadrado)",
         "How much of the ups and downs of the spectrum the fit describes: 1 is everything. The tall peaks decide it, so a "
         "small peak can be missing even with 0.99. Look at the residuals too."),
    Term("Reduced χ²", r"(?:reduced )?(?:chi|χ)[ -]?(?:2|²|\^2|squared?|quadro|quadrat|carr[eé]|cuadrado)?(?: ridotto)?|redchi",
         "The sum of the squared residuals, divided by the number of points minus the number of fitted values. It is not "
         "divided by the noise, so its size depends on the counts: compare it only between fits of the same spectrum."),
    Term("Residuals", r"residual[si]?|residui?|residuen|r[eé]sidus?|residuos?|residu(?:um|en|als?|os?|i)?",
         "What is left when the fit is taken away from the spectrum. It should be only noise. A bump is a peak that is "
         "missing; a wave under a peak says that its shape or its width is wrong."),
    Term("Baseline", r"baselines?|linea (?:di )?base|basislinie|grundlinie|ligne de base|l[ií]nea (?:de )?base",
         "A constant level that is fitted together with the peaks. It takes up what the background subtraction left."),
    Term("± (uncertainty)", r"±|uncertaint(?:y|ies)|(?:standard )?errors?|incertezz[ae]|errore|unsicherheit(?:en)?|fehler|incertitudes?|erreurs?|incertidumbres?",
         "How precisely the spectrum fixes the value, given its noise. The calibration of the spectrometer is not part of "
         "it: two spectra of the same day can be compared better than their absolute positions."),
    Term("Noise", r"noise|rumore|rauschen|bruit|ruido",
         "The random part of the signal. The program measures it from the differences between neighbouring points, so that "
         "peaks and background do not count. A peak that is not taller than it may not be real."),
    Term("Rigid limits", r"rigid(?:i|e)?(?: \w+)?|limits?|limit[ei]|constraints?|vincol[oi]|grenzen?|contraintes? rigides?|l[ií]mites?",
         "A minimum and a maximum for the position, the FWHM and the height of each peak. No fit, on any pixel of a map, "
         "goes outside them. A value that stops exactly at a limit is not a measured value."),
    Term("Position limit", r"(?:max(?:imum)? )?shift limit|position limit|max(?:imum)? shift|spostamento massimo",
         "How far every peak may move from where it was put in the table, on both sides. It keeps peaks that are close "
         "together from swapping places over a map."),
    Term("Auto-detect", r"auto-?detect(?:ion)?|find peaks|rilevamento(?: automatico)?|trova(?:re)? i? ?picchi",
         "Finds the peaks of the spectrum by itself: the band that explains most is added, everything found so far is "
         "fitted again, and the search goes on in what is left. So it sees shoulders as well."),
    Term("Smallest peak", r"smallest peak|prominence|prominenza|picco pi[uù] piccolo",
         "How tall a peak has to be for auto-detect to keep it, compared with the tallest one."),

    # --- Preparation
    Term("Background", r"baseline (?:correction|subtraction)|correzione della linea (?:di )?base|basislinienkorrektur|correction de (?:la )?ligne de base|backgrounds?|(?:s)?fondo|untergrund|hintergrund|fond|background subtraction|sottrazione del fondo",
         "The slowly changing signal under the peaks, mostly fluorescence. It is subtracted before the fit, with the "
         "method chosen on the Background page."),
    Term("SNIP", r"snip",
         "Every point is compared with the mean of the two points at the same distance on its left and on its right, and "
         "lowered to it if it is higher. The distance grows by one point per iteration, so whatever is narrower than the "
         "number of iterations disappears from the background.", (RYAN,)),
    Term("arPLS", r"ar-?pls|asymmetrically reweighted[\w ]*",
         "A smooth curve is drawn through the spectrum again and again. Points that lie above it count less each time, "
         "until it runs under the peaks. Lambda says how stiff the curve is: the larger, the straighter.", (BAEK,)),
    Term("Lambda", r"lambda|λ|smoothness",
         "The stiffness of the background curve of arPLS. A small value lets it climb into broad peaks, a large one keeps "
         "it almost straight.", (BAEK,)),
    Term("Rolling ball", r"rolling[ -]?ball|palla rotolante",
         "The background at each point is the lowest value in a window around it, repeated a few times. The window has to "
         "be wider than the widest peak. It is a simple form of the method in the paper.", (KNEEN,)),
    Term("Rubberband", r"rubber[ -]?band|elastico|gummiband|[eé]lastique",
         "The curve of a rubber band stretched under the spectrum: it touches the lowest points and is straight between them."),
    Term("Polynomial background", r"polynom(?:ial)?e?s?|polinom(?:io|iale)|polynomial background",
         "One smooth curve fitted through all the points that are not in an excluded region. It passes through the peaks "
         "as well, so exclude them."),
    Term("Excluded regions", r"excluded regions?|region[ei] esclus[ae]|zon[ae] esclus[ae]",
         "Ranges that the background must not follow, for example those with the peaks. The curve crosses them without "
         "looking at the values inside."),
    Term("Cosmic rays", r"cosmic(?:[ -]rays?)?|ragg[io]+ cosmic[io]|kosmische\w*(?: strahl\w*)?|rayons? cosmiques?|rayos? c[oó]smicos?|spikes?|despik\w+",
         "Particles from space that hit the detector and leave a spike one or a few points wide, in a single spectrum. "
         "The program removes the spikes that are narrower than any real peak the spectrometer can record."),
    Term("Crop", r"crop(?:ping)?|ritagli[oa]|taglio|zuschneiden|recadrage|rogner|recort(?:e|ar)",
         "The range of Raman shift that is analysed. What lies outside stays in the file but is not fitted."),

    # --- Maps
    Term("Map", r"(?:raman )?maps?|mapp[ae]|karten?|cartes?|cartographie|mapas?|heatmaps?",
         "The same peaks are fitted on every spectrum of the file, and each fitted value is drawn at the place where its "
         "spectrum was taken."),
    Term("Pattern on a map", r"patterns?|moran(?:'s i)?|andament[oi]|spatial(?: order)?",
         "Whether neighbouring pixels have similar values more often than chance allows, measured with Moran's I. Without "
         "a pattern the differences between pixels are mostly noise.", (MORAN,)),
    Term("Rank correlation", r"(?:rank )?correlat(?:ion|ed)|correlazion[ei]|korrelation(?:en)?|corr[eé]lation|correlaci[oó]n|spearman|pearson|kendall",
         "Whether two quantities rise and fall together from pixel to pixel: +1 always together, −1 always opposite, 0 no "
         "relation. Spearman compares the ranks and so also sees curved relations; Pearson looks for a straight line."),
    Term("Custom parameter", r"custom parameters?|parametr[oi] personalizzat[oi]|formula",
         "A map that is calculated from the others with a formula, for example the distance peak2_pos - peak1_pos or a "
         "ratio of heights."),

    # --- Multivariate
    Term("PCA", r"pca|principal components?(?: analysis)?|component[ei] principal[ei]|hauptkomponenten\w*|composantes? principales?|componentes? principales?",
         "Finds the few directions along which the spectra differ most. The scores say where each spectrum lies along "
         "them, the loadings which wavenumbers they are made of. A component can be negative: it is not the spectrum of a "
         "substance.", (JOLLIFFE,)),
    Term("Scores and loadings", r"scores?|loadings?|punteggi|pesi",
         "The two halves of a component. The loadings are its shape along the Raman shift; the score of a spectrum says "
         "how much of that shape it contains.", (JOLLIFFE,)),
    Term("Explained variance", r"(?:explained )?variance|varianza(?: spiegata)?|varianz|variance expliqu[eé]e|varianza explicada|broken stick",
         "The part of all the differences between the spectra that a component holds. Components that hold less than a "
         "random split would give are mostly noise.", (JOLLIFFE,)),
    Term("NMF", r"nmf|non-?negative matrix factori[sz]ation|fattorizzazione \w+",
         "Writes every spectrum as a sum of a few spectra that are never negative. These often look like the pure "
         "substances.", (LEE_NMF,)),
    Term("VCA", r"vca|vertex component(?: analysis)?",
         "Looks for the purest spectra among the measured ones, and writes the others as mixtures of them.", (NASCIMENTO,)),
    Term("MCR-ALS", r"mcr(?:[ -]als)?|multivariate curve resolution",
         "Finds the spectra of the pure components and how much of each is in every pixel, improving the two in turn "
         "until they describe the data.", (DE_JUAN,)),
    Term("k-means", r"k-?means|k medie",
         "Divides the spectra into a given number of groups, so that each one is as close as possible to the mean of its "
         "group.", (LLOYD,)),
    Term("Gaussian mixture", r"(?:gaussian )?mixtures?|gmm|mistura(?: gaussiana)?",
         "Describes the spectra as a few overlapping clouds, each with its own size and direction, and gives every "
         "spectrum to the most likely one.", (DEMPSTER,)),
    Term("Hierarchical clustering", r"hierarchical(?: clustering)?|agglomerative|ward|dendrogram\w*|gerarchic[oa]",
         "Starts with every spectrum on its own and joins the two closest groups again and again until the wanted number "
         "is left.", (WARD,)),
    Term("HDBSCAN", r"hdbscan|dbscan",
         "Finds groups as places where spectra are dense. It decides how many there are, and leaves the spectra that "
         "belong nowhere without a group.", (MCINNES_HDBSCAN,)),
    Term("Spectral clustering", r"spectral clustering",
         "Groups spectra that are connected through chains of similar neighbours, also when the groups are not round.",
         (VON_LUXBURG,)),
    Term("Clusters", r"cluster(?:s|ing)?|grupp[oi]|raggruppament[oi]|groupes?|grupos?|gruppen?",
         "Groups of spectra that are more like each other than like the rest. On a map they show the regions of the sample."),
    Term("Silhouette", r"silhouettes?",
         "How much closer each spectrum is to its own group than to the next one: near 1 the groups are well apart, near 0 "
         "they touch. It helps to choose the number of groups.", (ROUSSEEUW,)),
    Term("UMAP", r"umap",
         "Draws the spectra as points in a plane so that similar ones are neighbours. Distances between far groups, and "
         "the sizes of the groups, mean little.", (MCINNES,)),
    Term("t-SNE", r"t-?sne|perplexity",
         "Draws the spectra as points in a plane so that similar ones are neighbours. Distances between groups and their "
         "sizes mean little; the perplexity says how many neighbours count.", (VAN_DER_MAATEN,)),
    Term("PLS-DA", r"pls-?da|partial least squares[\w ]*",
         "Learns from spectra with a known class the few directions that tell the classes apart best.", (BARKER,)),
    Term("SVM", r"svm|support[- ]vector[\w ]*",
         "Learns the border between classes that leaves the widest gap on both sides.", (CORTES,)),
    Term("Random forest", r"random forests?|foresta casuale",
         "Many decision trees, each learned from a random part of the data, vote on the class of a spectrum.", (BREIMAN,)),
    Term("Logistic regression", r"logistic regression|regressione logistica",
         "Learns a weight for every feature; their sum gives the probability of each class.", (COX,)),
    Term("k-NN", r"k-?nn|nearest neighbou?rs?",
         "A spectrum gets the class that most of its closest neighbours have.", (COVER,)),
    Term("Gradient boosting", r"gradient boosting|boosting",
         "Small decision trees are added one after the other, each correcting the errors of those before.", (FRIEDMAN,)),
    Term("Cross-validation", r"cross-?validat(?:ion|ed)|validazione incrociata|kreuzvalidierung|validation crois[eé]e|validaci[oó]n cruzada|folds?",
         "The classes are learned from a part of the labelled spectra and tested on the rest, in turns. So the accuracy is "
         "measured on spectra that the method has not seen."),
    Term("Autoscale and Pareto", r"autoscal\w+|pareto|scaling|scalatura",
         "Autoscale divides every feature by its standard deviation, so that weak and strong ones count the same; Pareto "
         "divides by the square root of it, half way in between."),
    Term("Normalisation", r"normali[sz](?:ation|ed|zazione|ierung)|normalisation|normalizaci[oó]n|vector norm|total area",
         "Every spectrum is divided by its own size, so that brighter and darker spots can be compared by shape."),
    Term("False discovery rate", r"false discovery(?: rate)?|fdr|benjamini\w*|q[- ]values?|p[- ]values?",
         "With many correlations some look real by chance. The correction keeps the expected share of such false finds "
         "among the ones that are reported below the chosen value.", (BENJAMINI,)),
)

_PATTERNS = [re.compile(rf"(?<![\w²])(?:{term.written})(?![\w²])", re.I) for term in TERMS]


# Words that go with others: "the arPLS baseline", "k-means clustering", "the ratio of the heights".
_GENERAL = {"Raman scattering", "Height", "Fit", "Baseline", "Background", "Map", "Clusters"}


def find(question: str) -> Optional[Term]:
    """The word a question is about: the longest one it contains, a particular one before a general one."""
    text = plain(question)
    found = [(TERMS[i].name not in _GENERAL, match.end() - match.start(), -i)
             for i, pattern in enumerate(_PATTERNS) for match in pattern.finditer(text)]
    return TERMS[-max(found)[2]] if found else None
