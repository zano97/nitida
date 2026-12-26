"""What the program reads in a question by itself: peaks, quantities, materials, subjects, words of the glossary."""
import pytest

from ai import bands, glossary, question
from ai.references import Reference

MOS2 = (["E2g", "A1g", "Peak 3", "2LA"], [383.6, 408.2, 420.5, 453.1])
GRAPHENE = (["D", "G", "2D"], [1351.0, 1583.0, 2698.0])
NO_FIT = ((), ())


@pytest.mark.parametrize("fit, asked, expected", [
    (MOS2, "What is the FWHM of A1g?", dict(peaks=(1,), quantity="fwhm")),
    (MOS2, "quanto è larga l'E2g", dict(peaks=(0,), quantity="fwhm")),
    (MOS2, "Wie breit ist der E2g Peak?", dict(peaks=(0,), quantity="fwhm")),
    (MOS2, "largeur à mi-hauteur de A₁g", dict(peaks=(1,), quantity="fwhm")),
    (MOS2, "larghezza a metà altezza del picco 2", dict(peaks=(1,), quantity="fwhm")),
    (MOS2, "¿Dónde es más ancho el segundo pico?", dict(peaks=(1,), quantity="fwhm")),
    (MOS2, "Zeig die Höhe des dritten Peaks", dict(peaks=(2,), quantity="amp")),
    (MOS2, "l'ultimo picco quanto è largo", dict(peaks=(3,), quantity="fwhm")),
    (MOS2, "and the third one?", dict(peaks=(2,))),
    (MOS2, "how high is the second peak above the first peak", dict(peaks=(1, 0), quantity="amp")),
    (MOS2, "What is the peak at 420?", dict(peaks=(2,), place=None)),
    (MOS2, "is there something at 640 cm-1", dict(peaks=(), place=640.0)),
    (MOS2, "are there spots where the E2g drops below 382", dict(peaks=(0,), quantity="pos")),
    (MOS2, "I used a 532 nm laser", dict(peaks=(), place=None)),
    (MOS2, "Which peak is the tallest?", dict(peaks=(), quantity="amp")),
    (MOS2, "posizone del picco 1", dict(peaks=(0,), quantity="pos")),              # typed in a hurry
    (GRAPHENE, "position of the g peak", dict(peaks=(1,), quantity="pos")),
    (GRAPHENE, "show the 2D map", dict(peaks=())),                                 # not the band
    (GRAPHENE, "map of the 2D width", dict(peaks=(2,), quantity="fwhm")),
    (GRAPHENE, "quanto è larga la banda 2D?", dict(peaks=(2,), quantity="fwhm")),  # not peak 2
    (GRAPHENE, "Breite der Bande 2D", dict(peaks=(2,), quantity="fwhm")),
    (MOS2, "la banda 2LA", dict(peaks=(3,))),
    (MOS2, "what is the 420 line?", dict(peaks=(2,), place=None)),
    (MOS2, "the 640 band", dict(peaks=(), place=640.0)),
    (MOS2, "the 532 line of the laser", dict(peaks=(), place=None)),
    (MOS2, "where are more than 5000 counts", dict(place=None)),
])
def test_the_peak_and_the_quantity(fit, asked, expected):
    about = question.read(asked, *fit)
    assert {key: getattr(about, key) for key in expected} == expected


@pytest.mark.parametrize("fit, asked, peaks, quantity", [
    (MOS2, "quanto distano E2g e A1g", (0, 1), "distance"),
    (MOS2, "mappa della differenza tra le posizioni di E2g e A1g", (0, 1), "distance"),
    (MOS2, "Abstand zwischen E2g und A1g", (0, 1), "distance"),
    (MOS2, "how many cm-1 between E2g and A1g", (0, 1), "distance"),
    (MOS2, "rapporto tra A1g ed E2g", (1, 0), "ratio"),
    (MOS2, "ratio of peaks 1 and 2", (0, 1), "ratio"),
    (GRAPHENE, "I(D)/I(G)", (0, 1), "ratio"),
    (GRAPHENE, "I2D/IG", (2, 1), "ratio"),
    (GRAPHENE, "D over G", (0, 1), "ratio"),
])
def test_two_peaks_together(fit, asked, peaks, quantity):
    about = question.read(asked, *fit)
    assert (about.peaks, about.quantity) == (peaks, quantity)


ON_SILICON = (["E2g", "A1g", "Si"], [383.6, 403.2, 520.5])
SIC = (["TO (3C)", "LO"], [796.0, 970.0])
WITH_LA = (["LA", "E2g", "A1g"], [227.0, 383.6, 403.2])


@pytest.mark.parametrize("fit, asked, peaks", [
    # Silicon, or the Italian and Spanish "si".
    *((ON_SILICON, asked, peaks) for asked, peaks in [
        ("Quanto si distanziano E2g e A1g?", (0, 1)), ("Che rapporto si ha tra E2g e A1g?", (0, 1)), ("Si può dire quanto è largo A1g?", (1,)),
        ("Sì, mostra la mappa di A1g", (1,)), ("Dove si vede di più l'E2g?", (0,)), ("DOVE SI TROVA L'A1G?", (1,)), ("omogeneo sì o no", ()),
        ("me sorprende si el A1g es ancho", (1,)), ("on verra si le pic A1g est large", (1,)), ("draft text for the SI", ()),
        ("larghezza del Si", (2,)), ("larghezza del si", (2,)), ("si peak width", (2,)), ("hauteur du si", (2,)), ("Wie breit ist Si?", (2,)),
        ("E2g/Si ratio", (0, 2)), ("e2g/si", (0, 2)), ("I(Si)/I(E2g)", (2, 0)), ("the Si's width", (2,)), ("Si and E2g", (2, 0)),
        ("how wide is the silicon line", (2,)), ("distance between A1g and the silicon line", (1, 2)), ("from silicon to A1g", (2, 1)),
        ("Wie breit ist der Siliziumpeak?", (2,)), ("Karte der Siliziumlinie", (2,)), ("Abstand zwischen A1g und der Siliziumbande", (1, 2)),
    ]),
    # What the sample lies on is no peak.
    *((ON_SILICON, asked, peaks) for asked, peaks in [
        ("how many layers of MoS2 on Si?", ()), ("MoS2 on SiO2/Si: how strained is it?", ()), ("MoS2/Si", ()), ("map of the flakes on silicon", ()),
        ("la larghezza di A1g nel MoS2 su silicio", (1,)), ("rapporto E2g su Si", (0, 2)), ("papers on silicon", (2,)),
        ("MoS2-Flocken auf Siliziumsubstrat", ()),
    ]),
    # The bands of SiC, or "lo spettro", "to", "la".
    *((SIC, asked, peaks) for asked, peaks in [
        ("lo spettro è pulito?", ()), ("how close to peak 2 is it?", (1,)), ("larghezza di TO", (0,)), ("the lo peak", (1,)), ("TO/LO ratio", (0, 1)),
        ("lo-to splitting", (1, 0)), ("LO-TO splitting", (1, 0)), ("quanto è largo lo spettro del LO?", (1,)),
    ]),
    *((WITH_LA, asked, peaks) for asked, peaks in [
        ("quanto è larga la banda E2g?", (1,)), ("quelle est la position de A1g ?", (2,)), ("width of LA", (0,)), ("LA/E2g", (0, 1)), ("la FWHM di LA", (0,)),
    ]),
    # Other ways to write a name.
    (MOS2, "What is E2g's width?", (0,)), (GRAPHENE, "G's width", (1,)), (GRAPHENE, "WHERE IS THE G BAND?", (1,)),
    ((["E2(high)", "A1(LO)"], [569.0, 735.0]), "E2 high width", (0,)), ((["E2(high)", "A1(LO)"], [569.0, 735.0]), "e2(high) and A1 LO", (0, 1)),
])
def test_a_name_that_can_be_a_word_too(fit, asked, peaks):
    assert question.read(asked, *fit).peaks == peaks


@pytest.mark.parametrize("asked, place", [
    ("where is the silicon peak?", 520.5), ("Wo ist die Siliziumlinie?", 520.5), ("dov'è la riga del silicio?", 520.5), ("map of the Si peak", 520.5),
    ("où est le pic du silicium ?", 520.5), ("¿dónde está el pico del silicio?", 520.5), ("the silicon Raman line", 520.5),
    ("how wide is the diamond line", 1332.0), ("Wie breit ist die Diamantlinie?", 1332.0),
    # The material, and not its line.
    ("is there silicon?", None), ("papers on silicon", None), ("strain of my flakes on silicon", None), ("calibrated on silicon, how wide are the peaks?", None),
    # It has more than one band.
    ("where is the MoS2 peak?", None), ("the calcite line", None),
])
def test_the_line_of_a_material_that_no_peak_is_at(asked, place):
    """Not another peak, without a word."""
    about = question.read(asked, ["E2g", "A1g"], [383.6, 403.2])
    assert (about.peaks, about.place) == ((), place)


D_AND_G = (["D", "G"], [1350.0, 1585.0])
NUMBERS = (["Peak 1", "Peak 2"], [1350.0, 1585.0])


@pytest.mark.parametrize("fit, material, asked, peaks, place, quantity", [
    # Not the only two peaks there are.
    (D_AND_G, "graphene", "What is the 2D/G ratio?", (), 2700, "ratio"), (D_AND_G, "graphene", "mappa 2D/G", (), 2700, "ratio"),
    (D_AND_G, "", "2D/G ratio of the graphene", (), 2700, "ratio"), (D_AND_G, "graphene", "how wide is the 2D band?", (), 2700, "fwhm"),
    (D_AND_G, "graphene", "D/G ratio", (0, 1), None, "ratio"), (D_AND_G, "graphene", "2D/D/G", (), 2700, ""),
    # A peak that has another name, or none.
    (NUMBERS, "graphene", "D/G ratio", (0, 1), None, "ratio"), (NUMBERS, "graphene", "how wide is G?", (1,), None, "fwhm"),
    ((["left", "right"], [383.6, 403.2]), "MoS2", "distance between E2g and A1g", (0, 1), None, "distance"),
    # A map has two dimensions.
    (D_AND_G, "graphene", "mappa 2D dell'intensità di G", (1,), None, "amp"), (D_AND_G, "graphene", "2D map of G", (1,), None, ""),
    (GRAPHENE, "graphene", "mappa 2D della larghezza di D", (0,), None, "fwhm"), (GRAPHENE, "graphene", "map of G in 2D", (1,), None, ""),
    (GRAPHENE, "graphene", "mappa 2D/G", (2, 1), None, "ratio"), (GRAPHENE, "graphene", "mappa del 2D", (2,), None, ""),
    # D, G and 2D are bands of carbon, whatever the page says the sample is; "2D" alone is a flat material.
    (NUMBERS, "", "D/G ratio", (0, 1), None, "ratio"), (NUMBERS, "carbon fibre", "I(D)/I(G)", (0, 1), None, "ratio"),
    (NUMBERS, "", "how wide is the G band?", (1,), None, "fwhm"), (MOS2, "MoS2", "mappa della banda G", (), 1583.5, ""),
    (MOS2, "MoS2", "heatmap I2D/IG", (), 2700, "ratio"), (MOS2, "MoS2", "Hotspots der 2D-Bande", (), 2700, ""),
    (MOS2, "MoS2", "are 2D semiconductors thin?", (), None, ""), (MOS2, "MoS2", "mappa 2D del picco d'intensità", (), None, "amp"),
    # "Is it diamond?" asks for no band called diamond.
    (D_AND_G, "", "is it diamond?", (), None, ""),
])
def test_a_band_of_the_material(fit, material, asked, peaks, place, quantity):
    about = question.read(asked, *fit, material=material)
    assert (about.peaks, about.place, about.quantity) == (peaks, place, quantity)


@pytest.mark.parametrize("asked, quantity", [
    ("Di quanto si è spostato l'A1g?", "pos"), ("wohin verschiebt sich A1g?", "pos"), ("le décalage de A1g", "pos"), ("el desplazamiento de A1g", "pos"),
    ("frequency of A1g", "pos"), ("em que posição está o A1g", "pos"), ("dove si allarga l'A1g", "fwhm"), ("où A1g s'élargit", "fwhm"),
    ("dónde se ensancha A1g", "fwhm"), ("where is A1g sharpest?", "fwhm"),
    ("which of E2g and A1g is higher?", "amp"), ("qual è il più alto tra E2g e A1g?", "amp"), ("E2g entre A1g", "ratio"), ("from E2g to A1g", "distance"),
    # Words that only contain one of a quantity.
    ("is the composition the same at A1g?", ""), ("deposizione regolare o no?", ""), ("why is A1g different here?", ""), ("in which areas is there no A1g?", ""),
    ("the centre of the map", ""), ("the signal-to-noise ratio of A1g", ""), ("E2g par rapport à A1g", ""), ("die Oberfläche der Probe", ""),
    ("can this instance be right?", ""), ("die Karte von E2g und A1g", ""),
])
def test_what_is_asked_about_a_peak(asked, quantity):
    assert question.read(asked, *ON_SILICON).quantity == quantity
    assert question.read("where is E2(high)?", ["E2(high)"], [569.0]).quantity == ""


@pytest.mark.parametrize("asked, peaks, place", [
    ("papers of 2015 about MoS2", (), None), ("artículos de 2015 a 2020 sobre MoS2", (), None), ("articoli da 2015 a 2020", (), None),
    ("articles de 2015 à 2020", (), None), ("papers from around 2020", (), None), ("after annealing at 500 °C", (), None), ("annealed at 300 C", (), None), ("bei 500 Grad getempert", (), None),
    ("with a 100x objective at 633", (), None), ("the 1800 l/mm grating", (), None), ("la mappa di 60 x 60", (), None), ("dopo 90 min", (), None),
    ("rotate it by 90 degrees", (), None), ("a peak at 2015", (), 2015), ("the 1950 band", (), 1950), ("what is at 640?", (), 640),
    ("un pico en 640", (), 640), ("la riga a 383", (0,), None), ("E2g sits at 383.6, is that right?", (0,), None),
])
def test_a_number_is_not_always_a_place(asked, peaks, place):
    about = question.read(asked, *ON_SILICON)
    assert (about.peaks, about.place) == (peaks, place)


@pytest.mark.parametrize("asked, quantity", [
    ("how high is the peak at 383?", "amp"), ("how strong is the band at 383", "amp"), ("where is the peak at 383?", ""),
    ("how high is E2g at 383?", "amp"), ("Quanto è alto il picco E2g a 383 cm-1?", "amp"), ("E2g sits at 383.6, is that right?", "pos"),
    ("where is E2g below 382?", "pos"), ("zonas bajo 383 cm-1", "pos"), ("where is the 383 band below 382?", "pos"), ("dove l'E2g sta sotto 383", "pos"),
    ("dove l'E2g è più alto di 383?", "pos"), ("où E2g est supérieur à 383 ?", "pos"), ("wo ist E2g höher als 383?", "pos"),
    ("dónde E2g es menor que 383", "pos"), ("E2g > 383", "pos"), ("where does the height of E2g fall below 382?", "amp"),
    ("how wide is E2g below 383?", "fwhm"), ("wo liegt die Peakhöhe von E2g unter 383?", "amp"), ("E2g sits at 383, how much strain is that?", "pos"),
])
def test_a_number_can_be_a_limit_or_the_name_of_a_peak(asked, quantity):
    about = question.read(asked, *ON_SILICON)
    assert (about.peaks, about.quantity) == ((0,), quantity)


@pytest.mark.parametrize("asked, peaks, quantity", [
    ("distance between A1g and the peak at 520", (1, 2), "distance"), ("distance between the peak at 520 and A1g", (2, 1), "distance"),
    ("how far apart are A1g and the peak at 520?", (1, 2), "distance"), ("how far is the 520 peak from A1g?", (2, 1), "distance"),
    ("distance between 408 and 520", (1, 2), "distance"), ("distance between Si and the peak at 384", (2, 0), "distance"),
    ("ratio of A1g to the peak at 520", (1, 2), "ratio"), ("ratio of the peak at 520 to A1g", (2, 1), "ratio"),
    ("distance between A1g and the silicon line", (1, 2), "distance"), ("distanza tra A1g e il picco del silicio", (1, 2), "distance"),
    ("Abstand zwischen A1g und dem Silizium-Peak", (1, 2), "distance"), ("distance entre A1g et le pic du silicium", (1, 2), "distance"),
    ("height of A1g relative to the silicon line", (1, 2), "ratio"), ("A1g height divided by the silicon peak", (1, 2), "ratio"),
    ("die Differenz zwischen der 383er und der 408er", (0, 1), "distance"),
])
def test_two_peaks_that_are_said_in_different_ways(asked, peaks, quantity):
    """"E2g and A1g are 23.7 cm-1 apart" was the answer to the first one."""
    about = question.read(asked, *ON_SILICON)
    assert (about.peaks, about.quantity, about.place) == (peaks, quantity, None)


@pytest.mark.parametrize("asked, place", [
    ("distance between A1g and the peak at 520", 520), ("ratio of the peak at 520 to A1g", 520), ("distance between A1g and the silicon peak", 520.5),
    ("A1g height divided by the silicon peak", 520.5), ("distance between A1g and the peak at 450", 450),
])
def test_one_of_the_two_was_not_fitted(asked, place):
    """It says so: the distance to another peak would be no answer."""
    about = question.read(asked, ["E2g", "A1g"], [383.6, 403.2])
    assert (about.peaks, about.place) == ((), place)


@pytest.mark.parametrize("asked", [
    "which peak is widest on the silicon wafer?", "how wide are the peaks on silicon?", "which peak is the highest on the silicon substrate?",
    "quale picco è più largo sul wafer di silicio?", "quanto sono larghi i picchi sul silicio?", "Wie breit sind die Peaks auf dem Siliziumsubstrat?",
    "Welcher Peak ist auf dem Silizium-Wafer am breitesten?", "quelle est la largeur des pics sur le silicium ?",
    "¿qué anchura tienen los picos sobre el silicio?", "where is the strain on silicon largest?",
])
def test_what_a_sample_lies_on_is_not_what_is_asked_about(asked):
    assert question.read(asked, *ON_SILICON).peaks == ()
    assert question.read(asked, ["E2g", "A1g"], [383.6, 403.2])[:2] == ((), None)


def test_the_line_of_the_substrate_is():
    for asked in ("silicon substrate peak", "how wide is the silicon substrate peak?", "map of the silicon substrate line"):
        assert question.read(asked, *ON_SILICON).peaks == (2,), asked
        assert question.read(asked, ["E2g", "A1g"], [383.6, 403.2]).place == 520.5, asked
    assert question.read("Artikel über MoS2 auf Siliziumsubstrat").words == question.read("papers on MoS2 on a silicon substrate").words == "substrate"


@pytest.mark.parametrize("asked, peaks, place", [
    ("Manca qualche componente tra 400 e 450 cm-1", (), None), ("between 380 and 420 cm-1", (), None), ("crop to 200-1800", (), None),
    ("von 1200 bis 1700 cm-1", (), None), ("les raies entre 100 et 300", (), None), ("cuántos picos por encima de 1000", (), None),
    ("the lines below 300 cm-1", (), None), ("which modes are seen at 384 and 408", (0, 1), None), ("the peaks at 384, 408 and 520", (0, 1, 2), None),
    ("two bands, at 438 and at 580", (), 438), ("one at 408 and one at 580", (1,), 580),
])
def test_a_range_is_no_place_and_a_list_has_several(asked, peaks, place):
    about = question.read(asked, *ON_SILICON)
    assert (about.peaks, about.place, about.quantity) == (peaks, place, "")


def test_a_compound_of_silicon_is_not_silicon():
    for asked in ("silicon carbide", "carburo di silicio", "carbure de silicium", "carburo de silicio", "Siliziumcarbid"):
        assert question.read(f"strain in {asked}").materials == ("SiC",), asked
    for asked in ("silicon nitride", "nitruro di silicio", "ossido di silicio", "dióxido de silicio", "oxyde de silicium", "Siliziumoxid"):
        assert "silicon" not in question.read(f"papers on {asked}").materials, asked


def test_the_limit_of_a_peak_that_is_named_by_its_material():
    for asked in ("where is the silicon line below 519?", "In quali zone la riga del silicio scende sotto 519?", "where is the 520 line below 519?"):
        about = question.read(asked, *ON_SILICON)
        assert (about.peaks, about.quantity, about.place) == ((2,), "pos", None), asked


def test_a_question_that_goes_on_is_about_the_same_peak():
    before = question.About((1,), None, "pos")
    assert question.read("E la sua larghezza?", *GRAPHENE, previous=before)[:3] == ((1,), None, "fwhm")
    assert question.read("What about peak 3?", *GRAPHENE, previous=before).peaks == (2,)
    for asked in ("son intensité", "su anchura", "sa largeur", "seine Breite", "and how high?"):
        assert question.read(asked, *GRAPHENE, previous=before).peaks == (1,), asked


@pytest.mark.parametrize("asked", [
    "quali picchi sono presenti su tutta la mappa?", "qué picos son estos", "e tutti i picchi?", "and all the peaks?",
    "mi sa che il campione è vecchio", "il rapporto di D su G", "les pics sont-ils larges", "articoli su grafene",
])
def test_a_question_that_only_looks_as_if_it_went_on(asked):
    before = question.About((2,), None, "pos")
    assert question.read(asked, *GRAPHENE, previous=before).peaks != (2,)


def test_a_peak_named_by_its_material():
    assert question.read("how wide is the silicon line", ["Peak 1", "Peak 2"], [383.0, 520.4]).peaks == (1,)


@pytest.mark.parametrize("asked, materials", [
    ("Is this WS2?", ("WS2",)), ("Could it be ReS2?", ("ReS2",)), ("anatasio o rutilo?", ("anatase", "rutile")),
    ("è hbn?", ("hBN",)), ("ist das hBN oder GaN", ("hBN", "GaN")), ("might it be a perovskite?", ("perovskite",)),
    ("how does SNIP work", ()), ("il file CSV", ()), ("Si può migliorare il fit?", ()), ("the PCA scores", ()),
    ("where does E2g go under strain?", ()), ("let's go on", ()), ("is my GO reduced?", ("graphene oxide",)), ("rGO", ("graphene oxide",)),
    ("questi picchi non sono mica di MoS2?", ("MoS2",)), ("è mica grafene?", ("graphene",)), ("non è mica un picco del substrato?", ()),
    ("è mica?", ("mica",)), ("picchi della mica", ("mica",)), ("non è mica, è quarzo", ("mica", "quartz")),
    # In the order of the question, and TiO2 where nobody says which one.
    ("has someone put ReSe2 between diamond anvils?", ("ReSe2", "diamond")), ("graphene or carbon nanotubes?", ("graphene", "carbon nanotubes")),
    ("carbon nanotubes or graphene?", ("carbon nanotubes", "graphene")), ("papers about TiO2 on graphene", ("TiO2", "graphene")),
    ("il biossido di titanio", ("TiO2",)), ("is the TiO2 rutile?", ("rutile",)),
    # German makes one word of two.
    ("Siliziumpeak", ("silicon",)), ("Diamantschicht", ("diamond",)), ("Graphenflocken", ("graphene",)), ("Siliziumcarbidprobe", ("SiC",)),
    ("Siliziumoxidschicht", ()), ("Quarzglas", ()), ("siliconised", ()),
    # A sample on silicon is not silicon.
    ("strain of my flakes on silicon", ()), ("MoS2 on SiO2/Si", ("MoS2", "SiO2", "silicon")), ("papers on silicon", ("silicon",)),
])
def test_the_materials_of_a_question(asked, materials):
    assert question.read(asked, *MOS2).materials == materials


@pytest.mark.parametrize("asked, words", [
    ("find papers about strain in MoS2", "strain"),
    ("cerca articoli su grafene drogato", "doping"),
    ("papers on grain boundaries in WSe2 monolayers", "monolayer grain boundaries"),
    ("articoli sui bordi di grano del MoS2", "grain boundaries"), ("Korngröße von MoS2", "grain size"),
    ("find papers on twisted bilayer graphene", "bilayer twisted"),
    ("Welche Artikel gibt es dazu?", ""),
    ("¿Hay literatura sobre esto?", ""),
    ("trova bibliografia", ""),
    ("heatmap of the G band", ""),
    ("papers about heating MoS2", "temperature"),
    ("why does the 2D split in bilayer graphene", "2D bilayer"), ("papers about strain in Si", "strain"),
])
def test_the_subject_of_a_search(asked, words):
    assert question.read(asked, *NO_FIT).words == words


def test_what_a_button_carries_comes_back_from_json():
    about = question.About((0, 1), None, "distance", "", ("WS2",), "strain")
    assert question.About.from_json(about.to_json()) == about
    assert question.About.from_json({}) == question.About()


@pytest.mark.parametrize("asked, term", [
    ("What does FWHM mean?", "FWHM"), ("was bedeutet Halbwertsbreite", "FWHM"), ("qu'est-ce que la largeur à mi-hauteur", "FWHM"),
    ("how does SNIP work", "SNIP"), ("cos'è R²?", "R²"), ("cos'è il chi quadro ridotto", "Reduced χ²"),
    ("che significa vincoli rigidi", "Rigid limits"), ("cosa sono i componenti principali", "PCA"), ("raggi cosmici?", "Cosmic rays"),
    ("was versteht man unter Residuum", "Residuals"), ("che vuol dire E2g", "E2g, A1g"),
    ("perche il 2D del grafene si chiama cosi", "D, G and 2D"), ("ciao", None),
    ("what is the arPLS baseline?", "arPLS"), ("k-means clustering", "k-means"), ("what is the ratio of the heights", "Height ratio"),
    ("height ratio", "Height ratio"), ("baseline correction", "Background"), ("what is a baseline", "Baseline"),
])
def test_the_glossary(asked, term):
    found = glossary.find(asked)
    assert (found.name if found else None) == term


# ---------------------------------------------------------------------------
# The reference table
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("material", bands.MATERIALS, ids=lambda material: material.name)
def test_every_reference_value_has_its_papers(material):
    assert any(band.always for band in material.bands)
    for band in material.bands:
        assert 50 < band.low <= band.high < 4200
        assert band.sources and all(isinstance(source, Reference) and source.link for source in band.sources)
    for told in (*material.readings, *material.effects):
        assert told.sources and all(source.link for source in told.sources)
    for reading in material.readings:
        limits = [level.upto for level in reading.levels]
        assert limits == sorted(limits) and limits[-1] == float("inf")
        assert {reading.first, reading.second} <= {band.name for band in material.bands}
    assert bands.named_in(material.name) == [material] or material.family


@pytest.mark.parametrize("term", glossary.TERMS, ids=lambda term: term.name)
def test_every_word_of_the_glossary_finds_itself(term):
    assert term.means.endswith(".") and all(source.link for source in term.sources)


def test_a_family_is_the_one_whose_bands_are_there():
    anatase, rutile = [144.0, 197.0, 397.0, 516.0, 639.0], [235.0, 447.0, 612.0]
    both = bands.named_in("TiO2")
    assert {material.name for material in both} >= {"anatase", "rutile"}
    assert [m.name for m in bands.present(both, anatase)] == ["anatase"]
    assert [m.name for m in bands.present(both, rutile)] == ["rutile"]


def test_a_peak_belongs_to_one_band_only():
    matches = bands.match(bands.named_in("MoS2"), [383.2, 384.9, 408.0])
    assert len({m.peak for m in matches}) == len(matches) == len({m.band.name for m in matches})
    assert {m.band.name for m in matches} >= {"E2g", "A1g"}


@pytest.mark.parametrize("material, there", [
    ("MoS2", {385.5: "E2g", 409.3: "A1g", 422.2: "B2g + E1u", 455.6: "2LA", 466.4: "A2u", 642.8: "A1g(M) + LA(M)"}),
    ("MoS2", {385.5: "E2g", 409.3: "A1g", 462.0: "2LA"}),
    ("MoS2", {385.5: "E2g", 409.3: "A1g", 418.0: None}),
    ("WS2", {350.6: "2LA", 356.4: "E2g", 418.7: "A1g"}),
    ("WS2", {353.0: "E2g", 418.7: "A1g"}),
    ("graphene", {1348.0: "D", 1583.0: "G", 1621.0: "D'", 2660.0: None, 2690.0: "2D"}),
])
def test_neighbours_get_a_band_each_and_a_peak_alone_the_one_that_is_always_there(material, there):
    places = list(there)
    found = {places[m.peak]: m.band.name for m in bands.match(bands.named_in(material), places)}
    assert found == {place: name for place, name in there.items() if name}


def test_a_peak_that_is_only_noise_takes_a_band_from_no_other():
    named = lambda weak: {m.peak: m.band.name for m in bands.match(bands.named_in("MoS2"), [452.0, 457.0], weak)}
    assert named(()) == {1: "2LA"} and named((1,)) == {0: "2LA"} and named((0, 1)) == {1: "2LA"}


@pytest.mark.parametrize("asked, peaks", [
    ("how wide is A1g?", (1,)), ("quanto è largo A1g(M)+LA(M)?", (5,)), ("ratio 2LA / A1g", (3, 1)), ("where is B2g + E1u?", (2,)), ("E2g?", (0,)),
])
def test_a_long_name_does_not_hide_a_short_one(asked, peaks):
    names = ["E2g", "A1g", "B2g + E1u", "2LA", "A2u", "A1g(M) + LA(M)"]
    assert question.read(asked, names, [385.5, 409.3, 422.2, 455.6, 466.4, 642.8]).peaks == peaks
