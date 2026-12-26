"""The results the assistant shows, on samples whose answer is known."""
import asyncio
import json
import re
import time
import urllib.parse
from types import SimpleNamespace

import numpy as np
import pytest

from ai import assistant, chooser, facts, groups as group_reports, literature, reports
from ai.facts import Screen
from ai.question import About
from ai.writing import escape
from core.fitting import peak_area
from core.multivariate import clustering
from services import map_service
from services.session import get_session_manager


def lorentzian(x, height, position, fwhm):
    return height / (1 + ((x - position) / (fwhm / 2)) ** 2)


def load(client, name, text):
    assert client.post("/api/data/upload", files={"file": (name, text.encode(), "text/plain")}, data={"data_format": "Auto"}).status_code == 200


def fit(client, seeds, labels=(), run_map=False, **more):
    peaks = [{"position": p, "width": w, **({"assignment": label} if label else {})}
             for (p, w), label in zip(seeds, [*labels, *[None] * len(seeds)])]
    body = {"num_peaks": len(seeds), "method": "lmfit", "peaks": peaks, **more}
    assert client.post("/api/fitting/fit", json=body).status_code == 200
    if run_map:
        fit_map(client, body)


def fit_map(client, body):
    assert client.post("/api/map/analyze", json=body).status_code == 200
    while (status := client.get("/api/map/status").json()["status"]) == "running":
        time.sleep(0.02)
    assert status == "completed"


def spectrum(client, name, low, high, peaks, seeds, **more):
    x = np.arange(low, high, 0.5)
    y = 120 + sum(lorentzian(x, *peak) for peak in peaks) + np.random.default_rng(0).normal(0, 6, len(x))
    load(client, name, "\n".join(f"{a:.2f}\t{b:.3f}" for a, b in zip(x, y)))
    if seeds:
        fit(client, seeds, **more)
    return client


@pytest.fixture()
def mos2(client):
    """A single layer: the two bands are 18.6 cm-1 apart."""
    return spectrum(client, "flake_532nm.txt", 340, 480, [(700, 384.6, 3.2), (820, 403.2, 5.6)], [(384, 4), (403, 5)])


@pytest.fixture()
def strained(client):
    """E2g goes down along x, A1g grows along y."""
    x, noise, rows = np.arange(350, 450, 1.0), np.random.default_rng(1), []
    for j in range(8):
        for i in range(10):
            y = (120 + lorentzian(x, 700, 385 - 0.15 * i, 4) + lorentzian(x, 900 + 40 * j, 405, 5.5) + noise.normal(0, 4, len(x)))
            rows += [f"{i},{j},{a:.2f},{b:.2f}" for a, b in zip(x, y)]
    load(client, "strain.csv", "x,y,Raman_shift,Intensity\n" + "\n".join(rows))
    fit(client, [(385, 4), (405, 5.5)], ("E2g", "A1g"), run_map=True)
    return client


def a_map(client, columns, lines, peaks, low=340, high=470, hump=0):
    """``peaks(i, j)``: the (height, position, FWHM) of the peaks of a pixel. ``hump``: the height of one as wide as the spectrum."""
    x, noise, rows = np.arange(low, high, 1.0), np.random.default_rng(2), []
    under = 120 + hump * np.cos(np.linspace(-np.pi / 2, np.pi / 2, len(x)))
    for j in range(lines):
        for i in range(columns):
            y = under + sum((lorentzian(x, *peak) for peak in peaks(i, j)), noise.normal(0, 5, len(x)))
            rows += [f"{i},{j},{a:.2f},{b:.2f}" for a, b in zip(x, y)]
    load(client, "map.csv", "x,y,Raman_shift,Intensity\n" + "\n".join(rows))


def series(client, spectra, peaks, low=340, high=470):
    """Spectra without positions, one after the other."""
    x, noise, rows = np.arange(low, high, 1.0), np.random.default_rng(3), []
    for i in range(spectra):
        y = 120 + sum((lorentzian(x, *peak) for peak in peaks(i)), noise.normal(0, 5, len(x)))
        rows += [f"Frame {i + 1}", *(f"{a:.2f} {b:.2f}" for a, b in zip(x, y)), ""]
    load(client, "series.txt", "\n".join(rows))


def groups(client, two_halves=True):
    """A map with three kinds of places: the left half, the right half, and a corner of it with one more line.
    Without ``two_halves`` every pixel is the same but for the noise."""
    x, noise, rows = np.arange(350, 450, 1.0), np.random.default_rng(1), []
    for j in range(12):
        for i in range(14):
            left, corner = i < 7 or not two_halves, two_halves and i > 10 and j < 4
            y = (120 + lorentzian(x, 700, 385 if left else 383, 4) + lorentzian(x, 900 if left else 1500, 405, 5.5)
                 + 600 * corner * lorentzian(x, 1, 432, 5) + noise.normal(0, 6, len(x)))
            rows += [f"{i},{j},{a:.2f},{b:.2f}" for a, b in zip(x, y)]
    load(client, "groups.csv", "x,y,Raman_shift,Intensity\n" + "\n".join(rows))
    fit(client, [(385, 4), (405, 5.5)], ("E2g", "A1g"), run_map=True)
    return client


def calculate(client, path, compared={"mode": "full_spectra"}, **body):
    """Run a method of the Multivariate page."""
    features = client.post("/api/mva/feature-matrix/build", json=compared).json()["feature_matrix_id"]
    started = client.post(f"/api/mva/{path}/run", json={
        "feature_matrix_id": features, "preprocessing": {"row_norm": "none", "scaling": "none"}, **body})
    assert started.status_code == 200, started.text
    while (job := client.get(f"/api/mva/status/{started.json()['job_id']}").json())["status"] == "running":
        time.sleep(0.02)
    assert job["status"] == "completed", job


def session(client):
    return get_session_manager().get_session(client.session_id)


def run(client, function, material="", question="", about=None, **names):
    message = asyncio.run(assistant.run(session(client), function, Screen(material, **names), question, about))
    assert json.loads(json.dumps(message)) == message           # it is kept and sent as JSON
    text = message["text"]
    cited = {int(n) for n in re.findall(r"\[\[(\d+)\]\]\(#ref-\1(?:-\d+)?\)", text)}
    assert cited == set(range(1, len(message["sources"]) + 1))   # every number has its paper, every paper a number
    assert not re.search(r"\bnan\b|\bNone\b(?! of)|\binf\b", text)
    return message


# ---------------------------------------------------------------------------
# What the results say
# ---------------------------------------------------------------------------

def test_the_values_of_a_peak(mos2):
    answer = run(mos2, "list_values", "MoS2", "quanto è largo l'A1g?")
    assert re.search(r"The FWHM of \*\*A1g\*\* is \*\*5\.[56]", answer["text"])
    apart = run(mos2, "list_values", "MoS2", "distance between E2g and A1g")
    assert "**18.6 cm⁻¹** apart" in apart["text"]
    ratio = run(mos2, "list_values", "MoS2", "ratio E2g / A1g")
    assert float(re.search(r"/ \*\*A1g\*\* is \*\*([\d.]+)\*\*", ratio["text"]).group(1)) == pytest.approx(700 / 820, abs=0.02)


def test_the_names_are_those_of_the_page_else_those_of_the_material(mos2):
    assert "| Peak 1 |" in run(mos2, "list_values")["text"]
    assert "| E2g |" in run(mos2, "list_values", "MoS2")["text"]
    assert "| left |" in run(mos2, "list_values", "MoS2", fit_names=("left", "Peak 2"))["text"]
    # What the user writes is text: it cannot make a link or an image.
    text = run(mos2, "list_values", fit_names=("![x](http://x.org/a.png)", "b|c www.x.org"))["text"]
    assert "](http" not in text and "http://" not in text and "www." not in text


def test_what_the_peaks_are(mos2):
    answer = run(mos2, "identify_peaks", "MoS2")
    assert "**E2g** of MoS₂" in answer["text"] and "**A1g** of MoS₂" in answer["text"]
    assert all(source["url"].startswith("https://doi.org/") and source["notes"] for source in answer["sources"])


def test_the_weak_bands_of_a_film_under_a_red_laser(client):
    peaks = [(700, 385.5, 4), (1500, 409.3, 5), (300, 422.2, 9), (420, 455.6, 18), (330, 466.4, 9)]
    spectrum(client, "film.txt", 340, 500, peaks, [(p, w) for _, p, w in peaks])
    answer = run(client, "identify_peaks", "MoS2")
    assert re.findall(r"\*\*([^*]+)\*\* of MoS₂", answer["text"]) == ["E2g", "A1g", r"B2g \+ E1u", "2LA", "A2u"]
    assert "papers do not agree on what it is" in answer["text"] and "searched" not in answer["text"]
    assert any(source["journal"] == "Chemical Society Reviews" for source in answer["sources"])


@pytest.mark.parametrize("place, name", [(417.6, "| perhaps **A1g** of sapphire"), (418.7, "; or **A1g** of sapphire")])
def test_sapphire_under_the_sample(client, place, name):
    """Its strongest band is where MoS2 can have a weak one."""
    peaks = [(700, 384, 5), (900, 404, 6), (600, place, 4)]
    spectrum(client, "on sapphire.txt", 340, 500, peaks, [(p, w) for _, p, w in peaks[:2]])
    assert "Sapphire has a band there (418 cm⁻¹)" in run(client, "check_fit", "MoS2")["text"] or place > 418
    fit(client, [(p, w) for _, p, w in peaks])
    text = run(client, "identify_peaks", "MoS2")["text"]
    assert name in text and "Papers were not searched" not in text
    assert re.search(r"A1g\*\* of sapphire: the substrate, or another part of the sample \|[^|]*418 \[", text), text


def test_silicon_is_named_and_carbon_is_not_guessed(client):
    """The sample is not in the table: its peaks are looked up, also the one that a substrate can have."""
    peaks = [(700, 520.6, 4), (900, 1001.5, 4), (600, 1583, 6), (500, 1602, 5)]
    spectrum(client, "polystyrene on silicon.txt", 450, 1700, peaks, [(p, w) for _, p, w in peaks])
    text = run(client, "identify_peaks", "polystyrene")["text"]
    assert text.count("is where silicon has a band") == 1 and "Peak 1 at 520.6 cm⁻¹ is where" in text and "graphene" not in text
    assert "The program has no reference values for polystyrene. **Papers were not searched.**" in text
    peaks = [(900, 949, 6), (500, 1350, 90), (600, 1590, 60)]
    spectrum(client, "coated with carbon.txt", 900, 1700, peaks, [(p, w) for _, p, w in peaks])
    text = run(client, "identify_peaks", "LiFePO4")["text"]
    assert re.search(r"Peak 2 at 13\S+ cm⁻¹ and Peak 3 at 1590 cm⁻¹ are where graphene has bands \(1350–1360, 1580–1587 cm⁻¹\)", text)


def test_a_peak_that_is_only_noise_takes_no_name(client):
    """The band of two phonons is at 452; the peak at 461 is closer to the papers, but nothing is there."""
    spectrum(client, "flake.txt", 340, 500, [(700, 384.6, 3.2), (820, 403.2, 5.6), (260, 452, 16)],
             [(384, 4), (403, 5), (425, 3), (452, 15), (463, 4)], use_rigid_constraints=True,
             rigid_constraints={"2": {"position": [423, 427], "width": [2, 5]}, "4": {"position": [461, 465], "width": [2, 5]}})
    assert [peak["above_noise"] for peak in client.get("/api/fitting/results").json()["peaks"]] == [True, True, False, True, False]
    text = run(client, "identify_peaks", "MoS2")["text"]
    assert re.search(r"\| 2LA \| 45[12]\.\d \| \*\*2LA\*\* of MoS₂", text)
    assert re.search(r"Peak 3 at 42\d[\d.]* cm⁻¹ and Peak 5 at 46\d[\d.]* cm⁻¹ are not taller than the noise\.", text)
    assert "not in the table" not in text and "searched" not in text
    assert "is not taller than the noise. It may" in run(client, "identify_peaks", "MoS2", "what is peak 5?")["text"]
    assert not re.search("Peak [35]", run(client, "compare_material", "MoS2")["text"].split("Difference")[1])
    assert "2LA of MoS₂" in run(client, "write_summary", "MoS2")["text"]


def test_a_fit_of_nothing_but_noise(client):
    spectrum(client, "empty.txt", 340, 500, [], [(384, 4), (403, 5)])
    for material in ("MoS2", "WO3", ""):
        text = run(client, "identify_peaks", material)["text"]
        assert "are not taller than the noise" in text and "**E2g**" not in text, text
    assert "None of the fitted peaks is taller than the noise." in run(client, "compare_material", "WO3")["text"]
    assert "**MoS₂: no.**" in run(client, "compare_material", "MoS2")["text"]


def test_without_a_material_the_program_proposes_those_that_fit(mos2):
    answer = run(mos2, "describe_sample")
    assert "Which material is it?" in answer["text"]
    assert {"do": "set_material", "label": "MoS₂", "material": "MoS2"} in answer["actions"]


@pytest.mark.parametrize("apart, like", [(18.6, "single layer"), (22.5, "– a few layers"), (23.6, "border between a few layers and bulk"),
                                         (25.6, "thick, bulk")])
def test_the_number_of_layers(client, apart, like):
    spectrum(client, "flake.txt", 340, 480, [(700, 383.0, 3.2), (900, 383.0 + apart, 5)], [(383, 4), (383 + apart, 5)])
    first = run(client, "describe_sample", "MoS2")["text"].splitlines()[0]
    assert f"{apart} cm⁻¹" in first and like in first


def test_the_disorder_of_graphene(client):
    peaks = [(90, 1349, 25), (900, 1586, 14), (2300, 2684, 27)]
    spectrum(client, "graphene.txt", 1200, 2900, peaks, [(1350, 25), (1586, 14), (2684, 27)])
    text = run(client, "describe_sample", "graphene")["text"]
    ratio, reading = re.search(r"Height ratio D / G: ([\d.]+)\*\* – ([^\n]*)", text).groups()
    assert float(ratio) == pytest.approx(0.1, abs=0.01) and "few defects" in reading


def test_another_material(mos2):
    answer = run(mos2, "compare_material", "MoS2", "is it WS2?")["text"]
    assert "**WS₂: no.**" in answer and "**MoS₂: the peaks fit.**" in answer
    # One band out of four is no proof.
    assert "**Anatase: the peaks fit" not in run(mos2, "compare_material", "", "is it anatase?")["text"]


def test_a_good_fit_is_trusted_and_a_missing_peak_is_found(mos2, client):
    assert run(mos2, "check_fit", "MoS2")["text"].startswith("**Yes")
    spectrum(client, "three.txt", 340, 500, [(700, 383, 5), (900, 408, 6), (420, 454, 18)], [(383, 5), (408, 6)])
    answer = run(client, "check_fit", "MoS2")
    assert answer["text"].startswith("**Not yet") and "2LA of MoS₂ belongs there" in answer["text"]
    add = next(action for action in answer["actions"] if action["do"] == "add_peak")
    assert add["position"] == pytest.approx(454, abs=2)
    # The automatic limits of the new peak go from half to twice this width.
    assert add["width"] / 1.7 < 18 < add["width"] * 1.7
    asked = run(client, "list_values", "MoS2", "the peak at 470", About(place=470.0))
    assert next(action for action in asked["actions"] if action["do"] == "add_peak")["width"] is None


@pytest.mark.parametrize("fwhm", [2.2, 3.5, 8, 30])
def test_the_width_of_a_signal_that_no_peak_describes(client, fwhm):
    spectrum(client, "more.txt", 340, 640, [(900, 383, 5), (700, 520, fwhm)], [(383, 5)])
    left = facts.left_over(session(client))
    assert left.at == pytest.approx(520, abs=2) and left.share > 0.5 and left.width / 1.7 < fwhm < left.width * 1.7
    assert left.background < 0.03           # it was not taken for background


_BACKGROUNDS = {
    "flat": lambda x: 0 * x, "slight slope": lambda x: 0.05 * x, "slope": lambda x: 0.4 * (1000 - x),
    "luminescence": lambda x: 1500 * np.exp(-(x - 100) / 250), "wide band": lambda x: 600 * np.exp(-((x - 600) / 250) ** 2),
}


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("name", _BACKGROUNDS)
def test_a_background_that_is_not_flat_is_no_missing_peak(client, name, missing):
    """Taken as constant it makes the peaks too wide: their tips, and the ends of the spectrum, are left over."""
    x = np.arange(100, 1000, 0.8)
    bands_ = [(900, 152, 7), (700, 237, 9), (420, 274, 13), (260, 432, 12), (520, 580, 17), (480, 631, 24), (300, 873, 20)]
    y = 260 + _BACKGROUNDS[name](x) + sum(lorentzian(x, *band) for band in bands_)
    y += np.random.default_rng(2).normal(0, 0.45 * np.sqrt(y))
    load(client, "crystal.txt", "\n".join(f"{a:.2f}\t{b:.3f}" for a, b in zip(x, y)))
    seeds = [(place, fwhm) for _, place, fwhm in bands_ if not (missing and place == 432)]

    def check():
        fit(client, seeds)
        answer = run(client, "check_fit")
        adds = [action["position"] for action in answer["actions"] if action["do"] == "add_peak"]
        assert all(place == pytest.approx(432, abs=1.5) for place in adds)
        return answer["text"], len(adds), "/background" in [action.get("page") for action in answer["actions"]]

    text, adds, background = check()
    assert background == ("The background is not flat" in text) == (name not in ("flat", "slight slope"))
    assert adds == (missing and name in ("flat", "slight slope", "slope"))      # the others hide it until they are subtracted
    if not missing and not background:
        assert text.startswith("**Yes")

    def subtract(**params):
        body = {"params": params, "excluded_regions": [], "cosmic_ray_removal": True}
        assert client.post("/api/background/apply", json=body).status_code == 200

    subtract(method="SNIP")
    text, adds, background = check()
    assert "is not flat" not in text and adds == missing
    if name == "wide band":
        subtract(method="SNIP", iterations=100)
        assert "The background that is left is not flat" in check()[0]


def test_a_band_that_the_end_of_the_range_cuts_in_two(client):
    """The crop of a tester ended on the side of the silicon band."""
    spectrum(client, "on silicon.txt", 340, 560, [(200, 384, 5), (250, 404, 6), (6000, 521, 5)], [])
    assert client.post("/api/fitting/crop?min_shift=340&max_shift=512").status_code == 200
    fit(client, [(384, 5), (404, 6)])
    answer = run(client, "check_fit", "MoS2")
    assert re.search(r"The spectrum rises at 51[12](\.\d)? cm⁻¹, where it ends", answer["text"])
    assert "/crop" in [action.get("page") for action in answer["actions"]]
    assert "add_peak" not in [action["do"] for action in answer["actions"]]


def test_silicon_under_the_sample(client):
    spectrum(client, "on silicon.txt", 340, 560, [(700, 384, 5), (900, 404, 6), (2000, 521, 5)], [(384, 5), (404, 6)])
    for function in ("check_fit", "identify_peaks"):
        answer = run(client, function, "MoS2")
        assert re.search(r"that no peak describes.* Silicon has a band there \(520–521 cm⁻¹\).*: it can be the substrate\.", answer["text"])
        assert any("silicon" in source["title"].lower() or "Si" in source["title"] for source in answer["sources"])
    assert "Si of silicon belongs there" in run(client, "check_fit", "MoS2 on Si")["text"]


def test_a_value_at_its_limit_is_not_a_measured_one(client):
    spectrum(client, "wide.txt", 340, 480, [(700, 383, 9), (900, 408, 6)], [(383, 5), (408, 6)],
             use_rigid_constraints=True, rigid_constraints={"0": {"width": [2, 6]}})
    answer = run(client, "check_fit")["text"]
    assert answer.startswith("**Partly") and "FWHM of Peak 1 stopped at its limit" in answer
    assert "6 \\*" in run(client, "list_values")["text"]


def test_the_values_of_a_peak_that_is_only_noise(client, mos2):
    """The number of layers is read from this distance."""
    asked = ("distance between E2g and A1g", "how high is the E2g?", "what are the values?")
    for question in asked:
        assert "noise" not in run(client, "list_values", "MoS2", question)["text"], question
    spectrum(client, "one.txt", 340, 480, [(820, 403.2, 5.6)], [(384, 5), (403, 6)], max_shift=3)
    for question in asked:
        answer, *_ = run(client, "list_values", "MoS2", question)["text"].split("| Peak")       # beside the number, not below the table
        assert re.search(r"E2g at 38\d[\d.]* cm⁻¹ is not taller than the noise\.", answer), question


def test_a_line_that_is_a_lorentzian_is_no_reason_for_distrust(client):
    """The mixture of the two shapes stops at its end then: only the files tell it."""
    spectrum(client, "line.txt", 1000, 1600, [(500, 1300, 28)], [(1295, 23)], peak_shape="voigt")
    only, = session(client).fit_info["peaks"]
    assert only["eta"] == 1.0 and only["at_limit"] == ["eta"]
    answer = run(client, "check_fit")
    assert answer["text"].startswith("**Yes") and "No position, FWHM or height stopped at a limit." in points(answer)
    for function in ("list_values", "write_summary", "describe_sample", "identify_peaks", "compare_material"):
        text = run(client, function)["text"]
        assert "stopped at" not in text and "\\*" not in text.replace("\\*\\*", ""), function


READINGS = ("identify_peaks", "compare_material", "describe_sample")        # what stands on where the peaks are


def uncertain(name, quantity="position"):
    return f"The {quantity} of {name} stopped at its limit: it is not measured, and what is said here about this peak is uncertain."


@pytest.mark.parametrize("material, name", [("MoS2", "A1g"), ("", "Peak 2")], ids=["a material", "none yet"])
def test_a_position_at_its_limit_names_nothing_for_sure(client, material, name):
    peaks = [(700, 384.6, 3.2), (820, 403.2, 5.6)]
    spectrum(client, "flake.txt", 340, 480, peaks, [(384, 4), (402, 5)],
             use_rigid_constraints=True, rigid_constraints={"1": {"position": [398, 402.5]}})
    for function in READINGS:
        assert run(client, function, material)["text"].count(uncertain(name)) == 1, function
    assert "stopped at" not in run(client, "identify_peaks", material, about=About((0,)))["text"]      # only the other one was asked for
    fit(client, [(384, 4), (403, 5)])
    for function in READINGS:
        assert "stopped at" not in run(client, function, material)["text"], function


@pytest.mark.parametrize("material, low, high, peaks, limits, name", [
    # The band of the defects need not be there, but the number of the disorder is made of it.
    ("graphene", 1200, 2900, [(300, 1349, 25), (900, 1586, 14), (2300, 2684, 27)], [1330, 1342], "D"),
    # No band is where it stopped: the limit can be the reason.
    ("silicon", 440, 600, [(2000, 520.7, 4)], [505, 514], "Peak 1"),
    ("", 640, 800, [(900, 712, 6)], [690, 705], "Peak 1"),
], ids=["a band that is not always there", "a peak that is no band of the material", "a peak that is no band at all"])
def test_a_peak_that_stopped_at_its_limit_is_told_whatever_it_is(client, material, low, high, peaks, limits, name):
    seeds = [(sum(limits) / 2, peaks[0][2]), *((p, w) for _, p, w in peaks[1:])]
    spectrum(client, "limited.txt", low, high, peaks, seeds, use_rigid_constraints=True, rigid_constraints={"0": {"position": limits}})
    for function in READINGS:
        assert run(client, function, material)["text"].count(uncertain(name)) == 1, function
    fit(client, [(p, w) for _, p, w in peaks])
    for function in READINGS:
        assert "stopped at" not in run(client, function, material)["text"], function


def test_a_peak_that_was_two_when_it_was_asked_about_is_told_once(client):
    spectrum(client, "line.txt", 440, 600, [(2000, 580.0, 4)], [(570, 4)], use_rigid_constraints=True,
             rigid_constraints={"0": {"position": [560, 578]}})
    text = run(client, "identify_peaks", "", about=About(peaks=(0, 0)))["text"]
    assert text.count("The position of Peak 1 stopped at its limit: it is not measured") == 1 and "Peak 1 and Peak 1" not in text


def test_a_ratio_of_heights_that_stopped_at_their_limits(client):
    peaks = [(300, 1349, 25), (900, 1586, 14), (2300, 2684, 27)]
    seeds = [(p, w) for _, p, w in peaks]
    limited = lambda **heights: dict(use_rigid_constraints=True, rigid_constraints={i[1:]: {"amplitude": h} for i, h in heights.items()})
    spectrum(client, "graphene.txt", 1200, 2900, peaks, seeds, **limited(_1=[0, 500]))
    text = run(client, "describe_sample", "graphene")["text"]
    assert text.count(uncertain("G", "height")) == 1        # G is in two ratios
    fit(client, seeds, **limited(_0=[0, 80], _1=[0, 500]))
    assert ("The height of D and G stopped at their limits: they are not measured, and what is said here about these peaks is uncertain."
            in run(client, "describe_sample", "graphene")["text"])
    assert "stopped at" not in run(client, "identify_peaks", "graphene")["text"]        # their places are right
    # Without a D band the fit of the noise can run into any limit: a ratio of almost 0 is a result.
    spectrum(client, "clean.txt", 1200, 2900, peaks[1:], seeds)
    assert "stopped at" not in run(client, "describe_sample", "graphene")["text"]


def test_a_fit_no_better_than_a_flat_line_has_no_minus_zero(strained):
    session(strained).fit_info["r_squared"] = session(strained).map_info["r_squared_median"] = -0.00001
    for function in reports.FUNCTIONS:
        assert "-0.0" not in run(strained, function, "MoS2")["text"], function


def points(answer):
    return [line[2:] for line in answer["text"].splitlines() if line.startswith("- ")]


def test_what_is_true_of_several_peaks_is_said_once(client):
    peaks = [(700, 383, 9), (900, 408, 12), (800, 450, 8)]
    widths = {str(i): {"width": [2, 6]} for i in range(3)}
    spectrum(client, "wide.txt", 340, 500, peaks, [(383, 5), (408, 5), (450, 5)], use_rigid_constraints=True, rigid_constraints=widths)
    assert ("The FWHM of Peak 1, Peak 2 and Peak 3 stopped at their limits, so they are not measured values. Widen the limits of these "
            "peaks or remove them, and fit again.") in points(run(client, "check_fit"))

    # Where nothing is, the fit runs into limits that mean nothing.
    spectrum(client, "two.txt", 340, 500, peaks[:1], [(383, 9), (430, 5), (470, 5)], use_rigid_constraints=True,
             rigid_constraints={"1": {"position": [428, 432], "width": [2, 6]}, "2": {"position": [468, 472], "width": [2, 6]}})
    faint = [point for point in points(run(client, "check_fit")) if "Peak 2" in point]
    assert faint == ["Peak 2 and Peak 3 are not taller than the noise. They may not be real: leave them out and compare."]

    # A height that its own limit keeps down is another matter.
    spectrum(client, "low.txt", 340, 500, peaks[:1], [(383, 9)], use_rigid_constraints=True, rigid_constraints={"0": {"amplitude": [0, 10]}})
    assert any(point.startswith("The height of Peak 1 stopped at its limit") for point in points(run(client, "check_fit")))


def test_the_values_of_a_map_that_stopped_at_a_limit(client):
    a_map(client, 6, 5, lambda i, j: [(700, 385, 9), (900, 405, 12)])
    fit(client, [(385, 5), (405, 5)], ("E2g", "A1g"), run_map=True, use_rigid_constraints=True,
        rigid_constraints={"0": {"width": [2, 6]}, "1": {"width": [2, 6]}})
    assert ("Pixels where a value stopped at a limit, so it is not a measured one: FWHM of E2g in 30, FWHM of A1g in 30."
            in run(client, "describe_maps", "MoS2")["text"])


def test_a_peak_that_is_nowhere_on_the_map_has_not_stopped_at_a_limit(client):
    """Its height is 0 everywhere. As on the Map page, that is no limit to widen: there is no such peak."""
    a_map(client, 6, 5, lambda i, j: [(700, 385, 4), (900, 405, 5.5), (-150, 450, 20)])
    fit(client, [(385, 4), (405, 5.5), (450, 10)], ("E2g", "A1g", ""), run_map=True, use_rigid_constraints=True,
        rigid_constraints={"2": {"position": [446, 454]}})
    assert session(client).map_info["limits"][2]["amplitude"]["pixels_at_zero"] == 30
    for function in ("describe_maps", "write_summary"):
        text = run(client, function, "MoS2")["text"]
        assert "Pixels where a peak is not taller than the noise: 2LA in 30." in text and "height of" not in text, text


def test_the_numbers_of_a_map_tell_where_their_peaks_stopped_at_a_limit(client):
    """A single layer, and beside it a thick part where the limits keep A1g from its place: that is no "few layers"."""
    thin, thick = [(700, 384.6, 3.2), (820, 403.2, 5.6)], [(700, 383.0, 3.2), (820, 408.4, 5.6)]
    a_map(client, 10, 6, lambda i, j: thin if i < 6 else thick)
    assert client.post("/api/data/set-sample", json={"x": 5, "y": 3}).status_code == 200
    seeds, names = [(384, 4), (403, 5)], ("E2g", "A1g")
    fit(client, seeds, names, run_map=True, use_rigid_constraints=True, rigid_constraints={"1": {"position": [400, 405]}})
    for name, expression in (("apart", "peak2_pos - peak1_pos"), ("moved", "(apart - 18.6) / 2")):
        assert client.post("/api/map/custom-parameter", json={"name": name, "expression": expression}).status_code == 200
    told = "In 24 of 60 pixels the position of A1g stopped at its limit: it is not measured there."
    asked = [("describe_sample", "", None), ("list_values", "position of A1g", None), ("show_map", "map of the position of A1g", None),
             ("show_map", "", About(parameter="apart")), ("show_map", "", About(parameter="moved"))]
    for function, question, about in asked:
        text = run(client, function, "MoS2", question, about)["text"]
        assert text.count(told) == text.count("stopped at") == 1, (function, question, about)
    assert "stopped at" not in run(client, "show_map", "MoS2", "map of the position of E2g")["text"]
    summary = run(client, "write_summary", "MoS2")["text"]
    assert "position of A1g in 24." in summary and summary.count("stopped at") == 1         # with the rest about the map

    # A position that is given, and not looked for, has not stopped anywhere.
    fit(client, seeds, names, run_map=True, use_rigid_constraints=True, rigid_constraints={"1": {"position": [403.2, 403.2]}})
    for function, question, _ in asked[:3]:
        assert "stopped at" not in run(client, function, "MoS2", question)["text"], function


@pytest.mark.parametrize("thick, told", [(5, False), (6, True)], ids=["fewer than a tenth of the pixels", "a tenth"])
def test_a_limit_that_only_a_few_pixels_reached_is_not_told(client, thick, told):
    a_map(client, 10, 6, lambda i, j: [(700, 384.0, 3.2), (820, 408.4 if i == 9 and j < thick else 403.2, 5.6)])
    fit(client, [(384, 4), (403, 5)], ("E2g", "A1g"), run_map=True, use_rigid_constraints=True,
        rigid_constraints={"1": {"position": [400, 405]}})
    for function, question in (("describe_sample", ""), ("show_map", "map of the position of A1g")):
        text = run(client, function, "MoS2", question)["text"]
        assert ("In 6 of 60 pixels the position of A1g stopped at its limit: it is not measured there." in text) is told, function
        assert ("stopped at" in text) is told, function


def test_the_summary_tells_a_limit_that_is_too_rare_for_the_notes_of_the_map(client):
    """Only 40 of 100 pixels have an E2g. In 6 of them the limit keeps A1g from its place: many of 40, few of 100."""
    a_map(client, 10, 10, lambda i, j: [(700 * (j < 4), 384.6, 3.2), (820, 408.4 if i > 7 and j < 3 else 403.2, 5.6)])
    assert client.post("/api/data/set-sample", json={"x": 2, "y": 1}).status_code == 200
    fit(client, [(384, 4), (403, 5)], ("E2g", "A1g"), run_map=True, use_rigid_constraints=True,
        rigid_constraints={"1": {"position": [400, 405]}})
    assert "position of A1g in" not in run(client, "describe_maps", "MoS2")["text"]
    for function in ("describe_sample", "write_summary"):
        text = run(client, function, "MoS2")["text"]
        assert text.count("In 6 of 40 pixels the position of A1g stopped at its limit: it is not measured there.") == 1, function


def test_the_widths_and_the_heights_of_a_map_at_their_limits(client):
    """D only in the right half: a height of 0 is no limit, it says that there is no such band."""
    a_map(client, 10, 6, lambda i, j: [(300, 1350, 25), (900, 1583, 14)][i < 5:], 1250, 1700)
    assert client.post("/api/data/set-sample", json={"x": 7, "y": 3}).status_code == 200
    seeds, names = [(1350, 25), (1583, 14)], ("D", "G")
    fit(client, seeds, names, run_map=True, use_rigid_constraints=True,
        rigid_constraints={"0": {"amplitude": [0, 200], "width": [5, 15]}, "1": {"amplitude": [0, 500], "width": [5, 10]}})
    both = "In 60 of 60 pixels the height of G stopped at its limit, in 30 the height of D: they are not measured there."
    for function, question in (("describe_sample", ""), ("show_map", "map of D/G")):
        assert both in run(client, function, "graphene", question)["text"], function
    assert ("In 30 of 60 pixels the height of D stopped at its limit: it is not measured there."
            in run(client, "show_map", "graphene", "map of the height of D")["text"])
    # Where there is no D its width is not shown, and so it is not counted either.
    assert ("In 30 of 30 pixels the FWHM of D stopped at its limit: it is not measured there."
            in run(client, "show_map", "graphene", "map of the width of D")["text"])
    fit(client, seeds, names, run_map=True)
    for function, question in (("describe_sample", ""), ("show_map", "map of D/G"), ("show_map", "map of the height of D")):
        assert "stopped at" not in run(client, function, "graphene", question)["text"], (function, question)


def test_a_baseline_that_fell_to_its_limit(client):
    """A peak as wide as the spectrum and the baseline can take each other's place."""
    peaks, seeds = [(700, 385, 5), (900, 405, 6)], [(385, 5), (405, 6), (420, 100)]
    a_map(client, 6, 5, lambda i, j: peaks, hump=2400)
    fit(client, seeds, ("E2g", "A1g"), run_map=True)
    assert any(point.startswith("The baseline went down to its limit") for point in points(run(client, "check_fit")))
    assert "In 30 pixels the baseline went down to its limit" in run(client, "describe_maps", "MoS2")["text"]
    asked = [("list_values", "how high is the A1g?"), ("show_map", "map of the height of A1g"), ("show_map", "map of the width of A1g"),
             ("show_map", "map of the ratio of E2g and A1g")]
    for function, question in asked:
        assert "the height and the FWHM of wide peaks are not measured" in run(client, function, "MoS2", question)["text"], question
    assert "baseline" not in run(client, "show_map", "MoS2", "map of the position of A1g")["text"]
    for function, question, times in (("describe_maps", "", 1), ("write_summary", "", 2),       # once for the fit and once for the map
                                      ("list_values", "how high are the E2g and the A1g?", 2), ("list_values", "how wide are E2g and A1g?", 2)):
        assert run(client, function, "MoS2", question)["text"].count("baseline went down") == times, (function, question)

    a_map(client, 6, 5, lambda i, j: peaks)
    fit(client, seeds[:2], ("E2g", "A1g"), run_map=True)
    for function, question in (("check_fit", ""), ("describe_maps", ""), *asked):
        assert "baseline went down" not in run(client, function, "MoS2", question)["text"], (function, question)


@pytest.mark.parametrize("bands, end", [([(300, 1350, 25), (900, 1583, 14)], 1700), ([(300, 1350, 25), (900, 1583, 14), (700, 2690, 30)], 2800)],
                         ids=["one ratio", "two ratios"])
def test_the_ratios_over_a_baseline_that_fell_to_its_limit(client, bands, end):
    a_map(client, 6, 5, lambda i, j: bands, 1250, end, hump=2400)
    fit(client, [*((at, wide) for _, at, wide in bands), ((1250 + end) / 2, 0.67 * (end - 1250))], ("D", "G", "2D")[:len(bands)], run_map=True)
    for function in ("describe_sample", "write_summary"):              # of the fit and of the map
        text = run(client, function, "graphene")["text"]
        assert "Height ratio D / G" in text and ("Height ratio 2D / G" in text) == (len(bands) > 2), text
        assert text.count("the height and the FWHM of wide peaks are not measured") == 2, function


def test_the_clusters_over_a_baseline_that_fell_to_its_limit(client):
    for hump, times in ((2400, 1), (0, 0)):
        a_map(client, 10, 6, lambda i, j: [(700, 385, 5), (900 if i < 5 else 1500, 405, 6)], hump=hump)
        fit(client, [(385, 5), (405, 6), (420, 100)][:2 + bool(hump)], ("E2g", "A1g"), run_map=True)
        calculate(client, "clustering", algorithm="kmeans", k=2)
        text = run(client, "describe_groups", "MoS2")["text"]
        assert "A1g · height" in text and text.count("the height and the FWHM of wide peaks are not measured") == times, text


@pytest.mark.parametrize("features, times", [
    ({"parameters": ["peak1_pos", "peak2_amp"]}, 1),
    ({"parameters": ["peak2_fwhm"], "labels": {"peak2_fwhm": "A1g · FWHM"}}, 1),
    ({"derived": [{"name": "ratio", "expression": "peak1_amp / peak2_amp"}]}, 1),
    ({"parameters": ["peak1_pos", "peak2_pos"]}, 0),
    ({"derived": [{"name": "A1g − E2g", "expression": "peak2_pos - peak1_pos"}]}, 0),
    ({"derived": [{"name": "half", "expression": "abs(distance) / 2e0"}]}, 0),
    ({"derived": [{"name": "above", "expression": "wide_ones - mean(wide_ones)"}]}, 1),
])
def test_the_clusters_made_of_what_the_map_fitted_over_such_a_baseline(client, features, times):
    a_map(client, 10, 6, lambda i, j: [(700, 385 + 0.1 * i, 5), (900 if i < 5 else 1500, 405, 6)], hump=2400)
    fit(client, [(385, 5), (405, 6), (420, 100)], ("E2g", "A1g"), run_map=True)
    for name, expression in (("distance", "peak2_pos - peak1_pos"), ("ratio", "peak1_amp / peak2_amp"), ("wide ones", "2 * ratio")):
        assert client.post("/api/map/custom-parameter", json={"name": name, "expression": expression}).status_code == 200
    calculate(client, "clustering", {"mode": "peak_params", "peak_params": features}, algorithm="kmeans", k=2)
    text = run(client, "describe_groups", "MoS2")["text"]
    assert " instead of " in text and text.count("the height and the FWHM of wide peaks are not measured") == times, text


def test_a_steep_background_comes_before_everything_else(client):
    x = np.arange(100, 1000, 0.8)
    y = 300 + 1.6 * (x - 100) + sum(lorentzian(x, *band) for band in ((420, 271, 22), (260, 327, 20), (700, 715, 34), (1000, 807, 28)))
    load(client, "slope.txt", "\n".join(f"{a:.2f}\t{b:.3f}" for a, b in zip(x, y + np.random.default_rng(5).normal(0, 9, len(x)))))
    fit(client, [(271, 22), (327, 21), (715, 34), (807, 28)], use_rigid_constraints=True,
        rigid_constraints={str(i): {"position": [place - 10, place + 10]} for i, place in enumerate((271, 327, 715, 807))})
    answer = run(client, "check_fit")
    only, = points(answer)
    assert only.startswith("The background is not flat") and [action.get("page") for action in answer["actions"]] == ["/background"]


def test_what_changes_over_the_map(strained):
    answer = run(strained, "describe_maps", "MoS2")
    rows = {row.split(" | ")[0].strip("| "): row for row in answer["text"].splitlines() if row.startswith("| E2g") or row.startswith("| A1g")}
    assert "clear: higher on the left (small x)" in rows["E2g · position"]
    assert "clear: higher at the top (large y)" in rows["A1g · height"]
    assert "none" in rows["A1g · position"]


def test_a_map_to_look_at(strained):
    answer = run(strained, "show_map", "MoS2", "where is the E2g lowest?")
    assert answer["figure"]["parameter"].startswith("peak1_")
    position = run(strained, "show_map", "MoS2", "mappa della posizione dell'E2g")
    assert position["figure"] == {"kind": "map", "parameter": "peak1_pos", "label": "E2g · position (cm⁻¹)", "hide_noise": False}
    assert "at x\u00a00," in position["text"] and "at x\u00a09," in position["text"]


def test_a_map_that_is_not_there_yet_can_be_made(strained):
    answer = run(strained, "show_map", "MoS2", "map of the distance between E2g and A1g")
    made = next(action for action in answer["actions"] if action["do"] == "add_map")
    assert made["expression"] == "peak2_pos - peak1_pos"
    assert strained.post("/api/map/custom-parameter", json={"name": made["name"], "expression": made["expression"]}).status_code == 200
    again = run(strained, "show_map", "MoS2", "map of the distance between E2g and A1g")
    assert again["figure"]["parameter"] == made["name"] and not [a for a in again["actions"] if a["do"] == "add_map"]


def test_a_peak_is_found_on_the_map_by_its_place(strained):
    """The fit after the map has its peaks in another order, and one more."""
    fit(strained, [(405, 5.5), (385, 4), (430, 5)], ("A1g", "E2g", "weak"))
    names = dict(fit_names=("A1g", "E2g", "weak"), map_names=("E2g", "A1g"))
    button = lambda answer: next((choice for choice in answer["choices"] if choice["function"] == "show_map"), None)
    for name, place, parameter in (("A1g", "405", "peak2_pos"), ("E2g", "384", "peak1_pos")):
        answer = run(strained, "list_values", "MoS2", f"position of {name}", **names)
        assert re.search(rf"On the map its median is {place}(\.\d+)? cm", answer["text"])
        assert button(answer)["label"] == f"Show {name} · position on the map"
        opened = run(strained, "show_map", "MoS2", about=About.from_json(button(answer)["about"]), **names)
        assert opened["figure"]["parameter"] == parameter
    answer = run(strained, "list_values", "MoS2", "position of weak", **names)
    assert "On the map" not in answer["text"] and button(answer) is None


def test_the_same_peak_of_the_fit_and_of_the_map(strained):
    """Not the closest one at any price, and never one peak for two."""
    fit(strained, [(405, 5.5), (430, 5)])
    assert [facts.on_the_map(session(strained), peak) for peak in (0, 1)] == [1, None]
    fit(strained, [(385, 4), (401, 3), (405.3, 5.5)], use_rigid_constraints=True,
        rigid_constraints={"1": {"position": [400, 402], "width": [2, 4]}})
    assert [facts.on_the_map(session(strained), peak) for peak in (0, 1, 2)] == [0, None, 1]


def half_bare(client, columns=16):
    """A single layer on the left half of the map; on the right there is nothing."""
    a_map(client, columns, 12, lambda i, j: [(700, 384.6, 3.5), (820, 403.2, 5.6)] if i < columns / 2 else [])
    assert client.post("/api/data/set-sample", json={"x": 2, "y": 5}).status_code == 200
    fit(client, [(384, 4), (403, 5)], ("E2g", "A1g"), run_map=True)


def test_nothing_is_read_where_there_is_no_peak(client):
    half_bare(client)
    text = run(client, "describe_sample", "MoS2")["text"]
    assert "Pixels: 100% like a single layer" in text and "stopped at" not in text      # what it did beside the flake is not in the numbers
    assert int(re.search(r"(\d+) pixels are left out: E2g or A1g is not taller than the noise there", text).group(1)) >= 90
    text = run(client, "describe_maps", "MoS2")["text"]
    rows = {row.split(" | ")[0].strip("| "): row for row in text.splitlines() if " · " in row}
    assert "| clear: higher on the left" in rows["E2g · height"] and "| none" in rows["E2g · position"] and "| none" in rows["A1g · FWHM"]
    assert re.search(r"Pixels where a peak is not taller than the noise: E2g in 9\d, A1g in 9\d\.", text)
    assert "Pixels where a peak" in run(client, "write_summary", "MoS2")["text"]


def test_graphene_without_a_d_band_has_no_defects(client):
    """Bare substrate, graphene without a D band, graphene with one: only the first says nothing about the disorder."""
    a_map(client, 18, 8, lambda i, j: [] if i < 6 else [(900, 1583, 14)] if i < 12 else [(360, 1350, 25), (900, 1583, 14)], 1250, 1700)
    assert client.post("/api/data/set-sample", json={"x": 15, "y": 5}).status_code == 200
    fit(client, [(1350, 25), (1583, 14)], ("D", "G"), run_map=True)
    text = run(client, "describe_sample", "graphene")["text"]
    assert "Pixels: 50% like graphene with few defects, 50% like graphene with defects or edges" in text
    assert re.search(r"4[78] pixels are left out: G is not taller than the noise there", text)
    ratio = run(client, "show_map", "graphene", "map of D/G")
    assert "**D / G · height ratio**: median 0." in ratio["text"] and "higher on the right" in ratio["text"]
    assert "stopped at" not in text + ratio["text"]
    assert re.search(r"4[78] pixels are left out: G is not", ratio["text"]) and ratio["figure"]["hide_noise"]
    shown = client.post("/api/viz/heatmap-plot", json={"parameter": "ratio_p1_p2", "hide_noise": True})
    assert shown.status_code == 200 and np.isfinite(map_service.above_noise(session(client), "ratio_p1_p2")).to_numpy().sum() in (96, 97)
    position = map_service.above_noise(session(client), "peak1_pos").to_numpy()
    assert np.isfinite(position).sum() in (48, 49)                              # but no position of a band that is not there


def test_the_picture_leaves_out_what_the_text_leaves_out(client):
    half_bare(client)
    position = run(client, "show_map", "MoS2", "map of the position of E2g")
    assert re.search(r"9\d pixels are left out: the peak is not taller than the noise there\.", position["text"])
    opens = next(action for action in position["actions"] if action["do"] == "show_on_map")
    assert position["figure"]["hide_noise"] and opens["hide_noise"]
    assert re.search(r"The highest value, 38[45]", position["text"]) and re.search(r"the lowest, 38[45]", position["text"])
    height = run(client, "show_map", "MoS2", "map of the height of E2g")        # how little of it there is, is told
    assert not height["figure"]["hide_noise"] and "left out" not in height["text"]
    ratio = run(client, "show_map", "MoS2", "map of the ratio E2g / A1g")
    assert "left out: A1g is not taller than the noise there." in ratio["text"]
    a_map(client, 5, 4, lambda i, j: [])                                        # nowhere
    fit(client, [(384, 4)], ("E2g",), run_map=True, use_rigid_constraints=True, rigid_constraints={"0": {"width": [3, 6]}})
    if facts.pattern(session(client), "peak1_pos", ["E2g"]) is None:
        answer = run(client, "show_map", "MoS2", "position of E2g")
        assert "E2g · position has no values on the map" in answer["text"] and answer["figure"] is None


def test_groups_without_the_peak_have_no_width_of_it(client):
    kinds = ([(700, 385, 4), (820, 405, 5.6)], [(700, 382, 4), (820, 405, 5.6)], [])
    a_map(client, 15, 10, lambda i, j: kinds[i // 5])
    assert client.post("/api/data/set-sample", json={"x": 2, "y": 5}).status_code == 200
    fit(client, [(384, 4), (405, 5)], ("E2g", "A1g"), run_map=True)
    calculate(client, "clustering", algorithm="kmeans", k=3)
    text = run(client, "describe_groups")["text"]
    values = [cell.strip() for cell in re.search(r"\| E2g · position \(cm⁻¹\) \|([^\n]*)", text).group(1).strip(" |").split("|")]
    assert sorted(value[:3] for value in values) == ["382", "385", "–"], text
    assert "–: in most of these spectra the peak is not taller than the noise." in text


@pytest.mark.parametrize("spectra, seen", [(1, "few"), (2, "few"), (5, "few"), (8, "few"), (10, "clear"), (12, "clear"), (40, "clear")])
def test_a_steady_change_along_a_line(spectra, seen):
    """Eight shuffled spectra look as ordered as that once in 300 times."""
    ranks = (np.arange(spectra) + 0.5)[None] / spectra
    assert facts.spatial_order(ranks)[1] == facts.spatial_order(ranks.T[::-1])[1] == seen


@pytest.mark.parametrize("shape", [(1, 10), (1, 25), (3, 3), (3, 4), (5, 5), (10, 14), (15, 15), (20, 20)])
def test_shuffled_maps_have_no_pattern(shape):
    random, count = np.random.default_rng(5), shape[0] * shape[1]
    kinds = [facts.spatial_order((random.permutation(count) + 0.5).reshape(shape) / count)[1] for _ in range(1000)]
    assert sum(kind != "none" for kind in kinds) <= 6 and "few" not in kinds        # 1.35 of them are expected


def test_a_few_spectra_are_not_called_uniform(client):
    a_map(client, 5, 1, lambda i, j: [(700, 385 - i, 4), (900, 405, 5.5)])
    fit(client, [(385, 6), (405, 5.5)], ("E2g", "A1g"), run_map=True)
    text = run(client, "describe_maps", "MoS2")["text"]
    assert text.startswith("**There are too few spectra to see a pattern**") and "| E2g · position |" in text and "uniform" not in text
    assert "The map has too few spectra to see a pattern." in run(client, "write_summary", "MoS2")["text"]
    a_map(client, 11, 1, lambda i, j: [(700, 385 - i, 4), (900, 405, 5.5)])
    fit(client, [(380, 9), (405, 5.5)], ("E2g", "A1g"), run_map=True)
    assert "clear: higher on the left" in run(client, "describe_maps", "MoS2")["text"]


def test_spectra_without_positions(client):
    series(client, 12, lambda i: [(700, 385 - 0.2 * i, 4), (900, 405, 5.5)])
    assert client.get("/api/data/info").json()["data_mode"] == "collection"
    assert client.post("/api/data/set-sample", json={"x": 7, "y": 0}).status_code == 200
    fit(client, [(385, 4), (405, 5.5)], ("E2g", "A1g"))
    for function in ("describe_maps", "show_map"):
        answer = run(client, function, "MoS2")
        assert answer["text"] == "**There is no map**: the spectra of this file have no positions." and not answer["actions"]
    assert "Fit of the spectrum #7." in run(client, "list_values", "MoS2")["text"]
    assert "spectrum #7" in run(client, "write_summary", "MoS2")["text"]
    text = run(client, "describe_data", "MoS2")["text"]
    assert "µm" not in text and "Map of the fit" not in text


def test_an_answer_about_the_fit_is_old_with_the_map_it_quotes(strained):
    run(strained, "describe_sample", "MoS2")
    run(strained, "list_values", "MoS2", "how wide is E2g?")
    run(strained, "check_fit", "MoS2")
    current = lambda: {message["function"]: message["current"] for message in assistant.history(session(strained))}
    assert all(current().values())
    assert strained.post("/api/map/custom-parameter", json={"name": "twice", "expression": "2 * peak1_pos"}).status_code == 200
    assert current() == {"describe_sample": False, "list_values": False, "check_fit": True}
    # The map is older than the background, the fit is not.
    assert strained.post("/api/background/apply", json={"params": {"method": "polynomial", "degree": 1}}).status_code == 200
    fit(strained, [(385, 4), (405, 5.5)], ("E2g", "A1g"))
    for function, question in (("describe_sample", ""), ("list_values", "how wide is E2g?")):
        text = run(strained, function, "MoS2", question)["text"]
        assert "changed after this map: run it again" in text and "fit again" not in text
    assert "run it again" not in run(strained, "check_fit", "MoS2")["text"]


@pytest.mark.parametrize("question, parameter", [
    ("show me the map of R2", "r_squared"), ("mappa di R²", "r_squared"), ("map of R squared", "r_squared"), ("Karte des R²", "r_squared"),
    ("map of the reduced chi squared", "fit_redchi"), ("mappa del χ² ridotto", "fit_redchi"),
    ("where is the noise highest?", "noise"), ("mappa del rumore", "noise"), ("where is the height above the noise?", "peak2_amp"),
    ("show the map of the strain", "strain"), ("mappa dello strain", "strain"), ("map of layers left", "layers left"),
    ("map of the A1g area", "A1g area"), ("map of k", "k"), ("k-means", None),
])
def test_every_map_can_be_asked_for_by_its_name(strained, question, parameter):
    for name, expression in (("strain", "(peak1_pos - 385) / -5.2"), ("layers left", "peak2_pos - peak1_pos - 18"),
                             ("A1g area", "2 * peak2_amp * peak2_fwhm"), ("k", "peak1_amp / 2")):
        assert strained.post("/api/map/custom-parameter", json={"name": name, "expression": expression}).status_code == 200
    answer = run(strained, "show_map", "MoS2", question, map_names=("E2g", "A1g"))
    if parameter:
        assert answer["figure"]["parameter"] == parameter and "There is no map" not in answer["text"]
    else:
        assert answer["figure"]["parameter"] != "k"


@pytest.mark.parametrize("shape", ["lorentzian", "gaussian", "voigt"])
def test_the_map_of_an_area_can_be_made(client, shape):
    a_map(client, 6, 5, lambda i, j: [(400 + 60 * i, 385, 6), (900, 405, 5.5)])
    fit(client, [(385, 6), (405, 5.5)], ("E2g", "A1g"), run_map=True, peak_shape=shape)
    answer = run(client, "show_map", "MoS2", "map of the area of E2g")
    assert "There is no map of this area yet" in answer["text"] and answer["figure"]["parameter"] == "peak1_amp"
    make = next(action for action in answer["actions"] if action["do"] == "add_map")
    assert make["name"] == "E2g area" and make["label"] == "Make the map of E2g area"
    assert client.post("/api/map/custom-parameter", json={"name": make["name"], "expression": make["expression"]}).status_code == 200
    again = run(client, "show_map", "MoS2", "map of the area of E2g")
    assert again["figure"]["parameter"] == "E2g area" and "yet" not in again["text"]
    s = session(client)
    for x, y in ((0, 0), (5, 4)):                           # the same number as in the table of a fit
        height, width = (float(s.map_results[f"peak1_{q}"].loc[y, x]) for q in ("amp", "fwhm"))
        area = peak_area(shape, height, width, float(s.map_results["peak1_eta"].loc[y, x]) if shape == "voigt" else float(shape == "lorentzian"))
        assert float(s.map_results["E2g area"].loc[y, x]) == pytest.approx(area, rel=1e-6)


def test_another_map_than_the_one_asked_for_is_said(strained):
    answer = run(strained, "show_map", "MoS2", "map of the peak at 440 cm-1")
    assert "**No peak of the map is at 440 cm⁻¹.** The closest one is A1g, at 40" in answer["text"] and answer["figure"]["parameter"] == "peak2_amp"
    answer = run(strained, "show_map", "MoS2", "map of the peak at 455 cm-1")
    assert "**No peak of the map is at 455 cm⁻¹.** 2LA of MoS₂ belongs there (" in answer["text"] and "The closest one is A1g, at 40" in answer["text"]
    answer = run(strained, "show_map", "MoS2", "where is the silicon peak?")
    assert "**No peak of the map is at 520.5 cm⁻¹.** Si of silicon belongs there (" in answer["text"] and "The closest one is A1g, at 40" in answer["text"]
    for question, topic in (("mappa dello strain", "strain"), ("Karte der Lagenanzahl", "layers"), ("map of the grain boundaries", "grain boundaries")):
        answer = run(strained, "show_map", "MoS2", question)
        assert f"**No map shows the {topic} directly.**" in answer["text"] and answer["figure"], question
    assert "No map shows" not in run(strained, "show_map", "MoS2", "heat map")["text"]


THREE = [(385, 4), (405, 5.5), (455, 15)]


@pytest.fixture()
def three(client):
    a_map(client, 7, 6, lambda i, j: [(700, 385 - 0.2 * i, 4), (900 + 60 * j, 405, 5.5), (300, 455, 15)], 340, 500)
    fit(client, THREE, run_map=True)
    return client


def test_a_ratio_of_nobody_says_which_two_peaks(three):
    names = dict(fit_names=("one", "two", "three"), map_names=("one", "two", "three"))
    for question, quantity, buttons in [
        ("mappa del rapporto", "ratio", {"one / two": "ratio_p1_p2", "one / three": "ratio_p1_p3", "two / three": "ratio_p2_p3"}),
        ("map of the distance between the peaks", "distance", {"two − one": "peak2_pos", "three − one": "peak3_pos", "three − two": "peak3_pos"}),
    ]:
        answer = run(three, "show_map", "", question, **names)
        assert answer["text"].startswith(f"**The {quantity} of which two peaks?** Choose them here, or ask for example for the {quantity} of one and two.")
        assert answer["figure"] is None and [choice["label"] for choice in answer["choices"]] == list(buttons)
        for choice in answer["choices"]:
            opened = run(three, "show_map", "", about=About.from_json(choice["about"]), **names)
            if quantity == "ratio":
                assert opened["figure"]["parameter"] == buttons[choice["label"]]
            else:
                make = next(action for action in opened["actions"] if action["do"] == "add_map")
                assert make["name"] == choice["label"] and make["expression"].startswith(buttons[choice["label"]] + " - peak")
    # One of the two is known.
    answer = run(three, "show_map", "", "ratio of two to another peak", **names)
    assert [choice["label"] for choice in answer["choices"]] == ["one / two", "two / three"] and "the ratio of one and two" in answer["text"]
    # What the distance of two peaks says about the material is known.
    make = lambda answer: next(action for action in answer["actions"] if action["do"] == "add_map")["name"]
    assert make(run(three, "show_map", "MoS2", "map of the distance between the peaks")) == "A1g − E2g"
    assert make(run(three, "show_map", "", "mappa della distanza tra i picchi nel MoS2", **names)) == "two − one"
    assert "**The ratio of which two peaks?**" in run(three, "show_map", "MoS2", "map of the ratio")["text"]
    apart = run(three, "list_values", "MoS2", "how far apart are the peaks?")["text"]
    assert re.search(r"\*\*E2g\*\* and \*\*A1g\*\* are \*\*(19\.9|20|20\.[0-9])\d* cm⁻¹\*\* apart", apart), apart


def test_the_ratio_that_says_something_about_graphene(client):
    a_map(client, 6, 5, lambda i, j: [(300 + 20 * i, 1350, 25), (900, 1583, 14), (1500, 2690, 30)], 1250, 2850)
    fit(client, [(1350, 25), (1583, 14), (2690, 30)], run_map=True)
    shown = lambda question: run(client, "show_map", "graphene", question)["figure"]["parameter"]
    assert shown("mappa del rapporto") == "ratio_p1_p2" and shown("mappa 2D del rapporto D/G") == "ratio_p1_p2" and shown("G/2D") == "ratio_p2_p3"
    # Every map has the ratio of G to 2D; the other way round it can be made.
    for question in ("2D/G", "the ratio map of the 2D"):
        answer = run(client, "show_map", "graphene", question)
        assert "There is no map of this ratio yet" in answer["text"] and answer["figure"]["parameter"] == "ratio_p2_p3"
        make = next(action for action in answer["actions"] if action["do"] == "add_map")
        assert (make["name"], make["expression"]) == ("2D / G", "peak3_amp / peak2_amp")
    assert client.post("/api/map/custom-parameter", json={"name": make["name"], "expression": make["expression"]}).status_code == 200
    assert shown("2D/G") == "2D / G"
    assert "**D** / **G** is" in run(client, "list_values", "graphene", "what is the ratio?")["text"].replace("The height ratio ", "")


def test_a_band_that_was_not_fitted_is_named(client):
    """Not the ratio of the only two peaks there are."""
    a_map(client, 6, 5, lambda i, j: [(300, 1350, 25), (900 + 50 * i, 1583, 14)], 1250, 1700)
    fit(client, [(1350, 25), (1583, 14)], run_map=True)
    for function, question, said in [
        ("list_values", "What is the 2D/G ratio?", "**No peak was fitted at 2700 cm⁻¹.** The closest one is **G** at 158"),
        ("list_values", "how wide is the 2D band?", "**No peak was fitted at 2700 cm⁻¹.** The closest one is **G** at 158"),
        ("show_map", "map of 2D/G", "**No peak of the map is at 2700 cm⁻¹.**"),
        ("show_map", "mappa della larghezza della banda 2D", "**No peak of the map is at 2700 cm⁻¹.**"),
    ]:
        answer = run(client, function, "graphene", question)
        assert said.split(" The closest")[0] in answer["text"] and "2D of graphene belongs there (" in answer["text"], answer["text"]
        assert "The closest one is" in answer["text"] and "G" in answer["text"].split("The closest one is")[1][:8]
    assert answer["figure"]["parameter"] == "peak2_fwhm"
    assert "**D** / **G**" in run(client, "list_values", "soot", "D/G ratio", fit_names=("D", "G"))["text"]
    assert "**No peak of the map is at 2700 cm⁻¹.**" in run(client, "show_map", "MoS2", "mappa della banda 2D")["text"]
    # The material can be in the question only.
    assert "2D of graphene belongs there (" in run(client, "list_values", "", "how wide is the 2D band of the graphene?")["text"]
    assert "**D** / **G**" in run(client, "list_values", "graphene", "D/G ratio")["text"]


def test_the_bands_of_the_material_go_by_their_own_names_too(mos2):
    names = dict(fit_names=("left", "right"))
    assert re.search(r"The FWHM of \*\*left\*\* is \*\*3\.[12]", run(mos2, "list_values", "MoS2", "how wide is E2g?", **names)["text"])
    assert "**18.6 cm⁻¹** apart" in run(mos2, "list_values", "MoS2", "distance between E2g and A1g", **names)["text"]


def test_a_map_with_one_peak(client):
    a_map(client, 5, 4, lambda i, j: [(700 + 30 * i, 385 - 0.2 * j, 4)])
    fit(client, [(385, 4)], ("E2g",), run_map=True)
    for question, what, parameter in (("map of the ratio", "ratio needs two. This is its height:", "peak1_amp"),
                                      ("map of the distance", "distance needs two. This is its position:", "peak1_pos")):
        answer = run(client, "show_map", "MoS2", question)
        assert "**The map has one peak only**" in answer["text"] and what in answer["text"] and answer["figure"]["parameter"] == parameter


@pytest.mark.parametrize("name", ["ratio_p1_p2_p3", "ratio_p1", "ratio_pa_pb"])
def test_an_own_parameter_that_is_called_like_a_ratio(strained, name):
    """The automatic ratios have such names, and users choose the names of theirs."""
    assert strained.post("/api/map/custom-parameter", json={"name": name, "expression": "peak1_pos + peak2_fwhm"}).status_code == 200
    for function in ("describe_maps", "show_map"):
        answer = run(strained, function, "MoS2", map_names=("E2g", "A1g"))
        assert name in [choice["about"].get("parameter") for choice in answer["choices"]] or escape(name) in answer["text"]
    shown = run(strained, "show_map", "MoS2", about=About(parameter=name))
    assert shown["figure"]["parameter"] == shown["figure"]["label"] == name and "median 390" in shown["text"]


def test_the_own_parameters_are_told_among_many_peaks(client):
    """The ratios of all the pairs are not: with four peaks there are six of them."""
    bands_ = [(700, 385, 4), (900, 405, 5.5), (300, 455, 15), (260, 470, 5)]
    a_map(client, 9, 6, lambda i, j: [(bands_[0][0], 385 - 0.3 * i, 4), *bands_[1:]], 340, 500)
    fit(client, [(p, w) for _, p, w in bands_], run_map=True)
    assert client.post("/api/map/custom-parameter", json={"name": "apart", "expression": "peak2_pos - peak1_pos"}).status_code == 200
    text = run(client, "describe_maps", "MoS2")["text"]
    assert "| apart |" in text and "height ratio" not in text


def test_the_buttons_of_an_earlier_map(strained):
    """They ask for a peak, and its number is another one by then."""
    names = dict(fit_names=("E2g", "A1g"), map_names=("E2g", "A1g"))
    there = [choice for choice in run(strained, "describe_maps", "MoS2", **names)["choices"] if choice["function"] == "show_map"]
    there += run(strained, "show_map", "MoS2", "map of the position of E2g", **names)["choices"]
    assert {"Show E2g · position", "E2g · FWHM"} <= {choice["label"] for choice in there}
    places = {}
    for choice in there:
        shown = run(strained, "show_map", "MoS2", about=About.from_json(choice["about"]), **names)
        assert choice["label"].endswith(re.sub(r" \(cm⁻¹\)$", "", shown["figure"]["label"]))
        places[choice["label"]] = shown
    again = {label: (shown["function"], About.from_json(shown["about"]), shown["id"]) for label, shown in places.items()}
    fit(strained, [(405, 5.5), (385, 4)], ("A1g", "E2g"), run_map=True)
    names = dict(fit_names=("A1g", "E2g"), map_names=("A1g", "E2g"))
    for label, (function, about, message) in again.items():
        shown = asyncio.run(assistant.run(session(strained), function, Screen("MoS2", **names), "", about, instead_of=message))
        told = re.sub(r" \(cm⁻¹\)$", "", shown["figure"]["label"])
        if "/" in label:                                    # every map has the ratio of its first peak to its second one
            assert label.endswith("E2g / A1g · height ratio") and told == "A1g / E2g · height ratio"
            assert "There is no map of this ratio yet" in shown["text"] and "Make the map of E2g / A1g" in [a["label"] for a in shown["actions"]]
        else:
            assert label.endswith(told), label


def test_the_same_question_about_a_peak_that_is_gone(three):
    names = dict(fit_names=("E2g", "A1g", "new"), map_names=("E2g", "A1g", "new"))
    old = [run(three, "show_map", "MoS2", about=about, **names) for about in (About((2,), quantity="amp"), About((2, 0), quantity="ratio"))]
    old += [run(three, "list_values", "MoS2", about=About((2,), quantity="fwhm"), **names)]
    fit(three, THREE[:2], run_map=True)
    names = dict(fit_names=("E2g", "A1g"), map_names=("E2g", "A1g"))
    for message, said in zip(old, ("**No peak of the map is at 455", "**No peak of the map is at 455", "**No peak was fitted at 455")):
        again = asyncio.run(assistant.run(session(three), message["function"], Screen("MoS2", **names), "", About.from_json(message["about"]),
                                          instead_of=message["id"]))
        assert again["text"].startswith(said) and "2LA of MoS₂ belongs there" in again["text"], again["text"]


def test_the_noise_of_a_map_is_measured_once(client, monkeypatch):
    """With many peaks it takes a while, and a question can be about any of its hundreds of maps."""
    a_map(client, 5, 4, lambda i, j: [(700, 385 - 0.2 * i, 4), (900, 405, 5.5), (300, 455, 15)], 340, 500)
    fit(client, THREE, run_map=True)
    calls, measure = [], map_service.tables_above_noise
    for module in (facts, reports):
        monkeypatch.setattr(module, "tables_above_noise", lambda session: calls.append(1) or measure(session))
    for function, question in (("show_map", "where is the sample different?"), ("show_map", "width of A1g"), ("show_map", "E2g/A1g"), ("describe_maps", "")):
        calls.clear()
        assert run(client, function, "MoS2", question)["text"] and len(calls) == 1, (function, question)


def test_the_material_of_the_question_comes_first(mos2):
    text = run(mos2, "describe_sample", "MoS2", "how many layers of WS2 are there?")["text"]
    assert "WS₂" in text and "MoS₂" not in text and "single layer" not in text
    assert "single layer" in run(mos2, "describe_sample", "WS2", "how many layers of MoS2 are there?")["text"]
    # What lies under the sample is not the sample.
    assert "single layer" in run(mos2, "describe_sample", "MoS2", "how many layers are on the sapphire?")["text"]
    assert "single layer" in run(mos2, "describe_sample", "", "how many layers of MoS2 on silicon?")["text"]


def test_what_sets_groups_apart(client):
    calculate(groups(client), "clustering", algorithm="kmeans", k=3)
    answer = run(client, "describe_groups", question="which pixels belong together?")
    rows = [line.strip("| ").split(" | ") for line in answer["text"].splitlines() if line.startswith("| Cluster ")]
    assert [row[1] for row in rows] == ["84 (50%)", "72 (43%)", "12 (7%)"]
    assert "stronger at 385 cm⁻¹" in rows[0][2] and "weaker at 385 cm⁻¹" in rows[1][2] and "432" in rows[2][2]
    assert "| E2g · position (cm⁻¹) | 385" in answer["text"] and "connected areas" in answer["text"]
    assert answer["figure"]["kind"] == "groups" and answer["figure"]["view"] == "spatial_map"
    assert client.get(f"/api/mva/figure/{answer['figure']['model']}", params={"view": answer["figure"]["view"]}).status_code == 200
    assert "3 clusters in 168 spectra" in run(client, "write_summary")["text"]


def test_numbers_that_are_compared_have_the_same_decimals(client):
    names = {"peak1_pos": "E2g · position", "peak2_amp": "A1g · height"}
    chosen = {"parameters": list(names), "labels": names, "derived": []}
    calculate(groups(client), "clustering", {"mode": "peak_params", "peak_params": chosen}, algorithm="kmeans", k=2)
    text = run(client, "describe_groups")["text"]
    assert text.startswith("**K-means: 2 clusters in 168 spectra.**")
    pairs = re.findall(r"position (\d+\.?\d*) instead of (\d+\.?\d*)", text)
    assert len(pairs) == 2 and all(len(own.partition(".")[2]) == len(usual.partition(".")[2]) for own, usual in pairs)
    assert facts.alike([385.554, 385.3, 384]) == ["385.55", "385.30", "384.00"] and facts.alike([384.5, 383]) == ["384.5", "383.0"]
    assert facts.alike([383.0, 3]) == ["383", "3"] and facts.alike([0.01234, 12]) == ["0.01", "12.00"]


def test_nothing_is_minus_zero():
    """The middle of an axis is -0 when the instrument counts to it."""
    assert (facts.number(-0.0), facts.size(-0.0), facts.with_error(-0.001, 0.02)) == ("0", "0", "0.00 ± 0.02")
    assert facts.place(-0.0, 1) == "x\u00a00, y\u00a01\u00a0µm" and facts.place(-2.5, 1) == "x\u00a0−2.5, y\u00a01\u00a0µm"
    assert facts.alike([-0.001, 383]) == ["0.00", "383.00"]


def test_no_answer_says_minus_zero(client, monkeypatch):
    spectrum(client, "laser.txt", -100, 600, [(900, -0.03, 5), (500, 520.7, 4)], [(0, 5), (520, 5)])
    for function in reports.FUNCTIONS:
        assert not re.search(r"(?<![\d.])-0(\.0+)?(?![\d.])", run(client, function, "WO3")["text"]), function
    monkeypatch.setattr(clustering, "silhouette", lambda *_: -0.001)
    groups(client)
    calculate(client, "clustering", algorithm="kmeans", k=3)
    assert "Silhouette 0.00 " in run(client, "describe_groups")["text"]
    (result,) = session(client).get_mva_registry().all()
    assert "'0.00 (1: clusters far apart, 0: touching each other)'" in str(result["artifact"]["facts"])


def test_groups_and_components_of_nothing_but_noise(client):
    groups(client, two_halves=False)
    calculate(client, "clustering", algorithm="kmeans", k=3)
    calculate(client, "pca", n_components=3)
    assert "scattered like noise" in run(client, "describe_groups", question="clusters")["text"]
    components = run(client, "describe_groups", question="the principal components")["text"]
    assert "None of them varies more than chance" in components and components.count("no pattern: probably noise") == 3


def in_one_piece(labels):
    labels = np.asarray(labels)
    rows, columns = labels.shape
    y, x = np.divmod(np.arange(labels.size), columns)
    sizes = np.bincount(labels.ravel())[1:].tolist()
    return group_reports._in_one_piece({"index": SimpleNamespace(xs=np.arange(columns), ys=np.arange(rows), ix=x, iy=y),
                                        "pixels": np.arange(labels.size), "labels": labels.ravel(), "sizes": sizes})


def test_clusters_that_form_areas_in_part_are_not_called_noise():
    """Three clusters of a customer's map, four standard deviations from chance."""
    labels = [[int(label) for label in row] for row in (
        "113312211313111111113 111122221111113131131 322221112133113112131 112222122221112122122 211221122211212211222 "
        "133233121211321121112 222211212122211132121 122111112212221211132 212233112222222211112 233312232111221222311 "
        "213312232222222213131 211131222221123311221 132113112222221313213 231231213222121313211 222132233113121211121 "
        "112232331111132131321 131111331113111312122 131211113111231221122 312233113121121223213 331231312112122332223 "
        "131211112123123321212").split()]
    assert in_one_piece(labels) == "On the map the clusters are connected only in part."
    assert "connected areas" in in_one_piece(np.where(np.arange(441).reshape(21, 21) < 200, 1, 2))


@pytest.mark.parametrize("shares", [(0.5, 0.5), (0.9, 0.1), (0.45, 0.37, 0.18), (0.25,) * 4])
@pytest.mark.parametrize("side", [8, 21, 60])
def test_shuffled_clusters_are_called_noise(shares, side):
    random = np.random.default_rng(3)
    labels = np.repeat(np.arange(len(shares)) + 1, np.diff(np.round(np.cumsum((0,) + shares) * side ** 2).astype(int)))
    said = [in_one_piece(random.permutation(labels).reshape(side, side)) for _ in range(500)]
    assert sum("scattered like noise" not in text for text in said) <= 5


def test_a_question_chooses_among_the_results(client):
    groups(client)
    calculate(client, "pca", n_components=2)
    calculate(client, "decomposition", method="nmf", n_components=2)
    calculate(client, "embedding", method="tsne")
    halves = [[p for p in range(168) if (session(client).spectra.coords(p)[0] < 7) == left] for left in (True, False)]
    calculate(client, "plsda", method="plsda", n_components=2, permutation_test=20,
              classes=[{"name": name, "row_ids": rows} for name, rows in zip(("left", "right"), halves)])
    first = {question: run(client, "describe_groups", question=question)["text"].split(":")[0] for question in
             ("cosa dicono le componenti principali?", "die reinen Spektren", "t-SNE", "quanto sono accurate le classi?", "and now?")}
    assert list(first.values()) == ["**PCA", "**NMF", "**t-SNE", "**PLS-DA", "**PLS-DA"]
    classes = run(client, "describe_groups")
    assert "right for 100% of the spectra it had not seen" in classes["text"] and "really different" in classes["text"]
    other = next(choice for choice in classes["choices"] if choice["label"] == "PCA")
    assert run(client, "describe_groups", about=About.from_json(other["about"]))["text"].startswith("**PCA")
    assert "no such result" in run(client, "describe_groups", question="clusters")["text"]
    # NMF has components as well, and is newer; a name says more than such a word.
    first = lambda question: run(client, "describe_groups", question=question)["text"].split("**")[1].split(":")[0]
    assert [first(question) for question in ("what do the components look like?", "qual è la seconda componente?", "the loadings",
                                             "Hauptkomponenten", "the components of the NMF", "how much variance is in it?")] == [
        "NMF: 2 components in 168 spectra."[:3], "NMF", "PCA", "PCA", "NMF", "PCA"]
    other = run(client, "describe_groups", question="the MCR components")["text"]
    assert other.startswith("There is no such result") and "**NMF" in other
    different = ["quali spettri sono diversi dagli altri?", "which pixels look alike?", "Welche Spektren sind anders?"]
    assert [first(question) for question in different] == ["PCA"] * 3           # the classes of the user do not say it
    calculate(client, "clustering", algorithm="gmm", k=2)
    calculate(client, "clustering", algorithm="kmeans", k=3)
    calculate(client, "decomposition", method="nmf", n_components=2)
    assert [first(question) for question in different] == ["K-means"] * 3
    assert [first(question) for question in ("the clusters", "Gaussian mixture", "misture gaussiane", "k-means")] == [
        "K-means", "Gaussian mixture", "Gaussian mixture", "K-means"]
    gone = run(client, "describe_groups", about=About(parameter="a result of yesterday"))["text"]
    assert gone.startswith("**That result is not there any more.** This is another one:") and "no such result" not in gone


def test_groups_are_old_when_the_data_change(client):
    calculate(groups(client), "pca", n_components=2)
    run(client, "describe_groups")
    assert assistant.history(session(client))[-1]["current"]
    assert client.post("/api/fitting/crop", params={"min_shift": 360, "max_shift": 440}).status_code == 200
    assert not assistant.history(session(client))[-1]["current"]
    assert "Nothing has been calculated" in run(client, "describe_groups")["text"]
    # A correlation has neither groups nor components.
    calculate(client, "correlation", compared={"mode": "bands", "bands": {"uniform_size": 20}})
    assert assistant.history(session(client))[-1]["current"]
    assert "Nothing has been calculated" in run(client, "describe_groups")["text"]
    assert "Multivariate analysis" not in run(client, "write_summary")["text"]


def test_a_band_that_was_fitted_is_not_missing(client):
    """Its peak is lost in the noise: that is said, and not that nobody fitted it."""
    spectrum(client, "flake.txt", 340, 480, [(820, 403.2, 5.6)], [(384, 4), (403, 5)], use_rigid_constraints=True,
             rigid_constraints={"0": {"position": [382, 386], "width": [3, 5]}})
    assert [peak["above_noise"] for peak in client.get("/api/fitting/results").json()["peaks"]] == [False, True]
    text = run(client, "identify_peaks", "MoS2")["text"]
    assert "is not taller than the noise" in text and "Expected in this range and not fitted" not in text
    fit(client, [(403, 5)])
    assert re.search(r"Expected in this range and not fitted: E2g of MoS₂", run(client, "identify_peaks", "MoS2")["text"])


def test_the_range_of_the_summary_is_that_of_the_data(mos2):
    assert mos2.post("/api/fitting/crop", params={"min_shift": 100, "max_shift": 450}).status_code == 200
    fit(mos2, [(384, 4), (403, 5)])
    text = run(mos2, "write_summary", "MoS2")["text"]
    assert "340.0–450.0" in text or "340–450" in text, text


def test_the_summary_says_how_the_data_were_prepared(mos2):
    assert mos2.post("/api/background/apply", json={"params": {"method": "SNIP", "iterations": 30, "smoothing": True, "window_size": 7}}).status_code == 200
    fit(mos2, [(384, 4), (403, 5)])
    answer = run(mos2, "write_summary", "MoS2")
    assert "SNIP" in answer["text"] and "30 iterations" in answer["text"] and "**Assignment.**" in answer["text"]
    assert any("SNIP" in source["title"] or "background" in source["title"].lower() for source in answer["sources"])


def test_papers(mos2, monkeypatch):
    asked = []

    async def search(query):
        asked.append(query)
        return literature.Found([literature._paper("Strain in *MoS2*", "We bend it. Strain moves the E2g mode by 2 cm-1.", ["Lee, Ann"],
                                                   "J", 2010, "", "", "", "10.1/x", "", 9)], "OpenAlex")
    monkeypatch.setattr(literature, "search", search)
    answer = run(mos2, "find_papers", "MoS2", "papers about strain", papers=True)
    assert "strain" in asked[0] and "MoS2" in asked[0]
    assert "“Strain moves the E2g mode by 2 cm-1.”" in answer["text"] and "Strain in \\*MoS2\\*" in answer["text"]
    assert answer["sources"][0]["url"] == "https://doi.org/10.1/x"


def test_the_heading_says_what_was_searched(mos2, web):
    """The names, the substrate, the layers; and when only a wider search found something."""
    work = {"id": "https://openalex.org/W1", "display_name": "Growth", "publication_year": 2010, "doi": "https://doi.org/10.1/x",
            "abstract_inverted_index": {"Growth": [0], "of": [1], "films.": [2]}}
    web.replies = {"openalex": {"results": [work]}}
    heading = lambda material, question="", **about: run(mos2, "find_papers", material, question, About(**about) if about else None, papers=True)["text"].splitlines()[0]
    assert heading("MoS2/WS2", words="strain") == "Papers found for **MoS₂ or WS₂, strain**:"
    assert heading("MoS2 monolayer", words="strain") == "Papers found for **MoS₂, monolayer, strain**:"
    calls = iter([{"results": []}, {"results": [work]}])
    web.replies = {"openalex": lambda url: next(calls)}
    assert heading("MoS2 monolayer", words="strain bananas") == (
        "Nothing was found for MoS₂, monolayer, strain bananas. Papers found for **MoS₂, strain**:")
    web.replies = {"openalex": {"results": []}}
    assert "**No papers were found for MoS₂, monolayer, strain bananas**, nor for MoS₂, strain." in heading("MoS2 monolayer", words="strain bananas")


def test_papers_about_two_materials(mos2, web):
    """"graphene hBN" is the name of nothing. Where nobody writes of both, the first one is what the question is about."""
    web.replies = {"openalex": {"results": []}, "europepmc": {"resultList": {"result": []}}}

    def searches(question, material="MoS2"):
        web.asked.clear()
        text = run(mos2, "find_papers", material, question, papers=True)["text"].splitlines()[0]
        return [request.url.params["search.title_and_abstract"] for request in web.asked_for("openalex")], text

    asked, text = searches("papers about graphene and hBN")
    assert asked == ["(graphene AND hBN) AND Raman", "graphene AND Raman"]
    assert text.startswith("**No papers were found for graphene and hBN**, nor for graphene. Try words instead")
    asked, text = searches("papers about strain and doping in graphene on hBN")
    assert asked == ["(graphene AND hBN) AND strain AND doping AND Raman", "graphene AND strain AND doping AND Raman", "graphene AND strain AND Raman"]
    assert "**No papers were found for graphene and hBN, strain doping**, nor for graphene, strain doping, nor for graphene, strain. Try fewer" in text
    # What is found last is what the heading says.
    work = {"id": "https://openalex.org/W1", "display_name": "Growth", "publication_year": 2010, "doi": "https://doi.org/10.1/x",
            "abstract_inverted_index": {"Growth": [0], "of": [1], "films.": [2]}}
    calls = iter([{"results": []}, {"results": [work]}])
    web.replies = {"openalex": lambda url: next(calls)}
    asked, text = searches("papers about graphene and hBN")
    assert len(asked) == 2 and text == "Nothing was found for graphene and hBN. Papers found for **graphene**:"
    # A sample on silicon is not silicon, and the material of the page is there for a question without one.
    web.replies = {"openalex": {"results": []}, "europepmc": {"resultList": {"result": []}}}
    assert searches("papers about the strain of my sample on silicon")[0][0] == '(MoS2 OR "MoS 2") AND strain AND Raman'


def test_the_peaks_of_the_sample_belong_to_its_material(mos2, web):
    """They come first in a search for papers about it, and into no search for papers about another one."""
    web.replies = {"openalex": {"results": []}, "europepmc": {"resultList": {"result": []}}}

    def searches(question, material):
        web.asked.clear()
        text = run(mos2, "find_papers", material, question, papers=True)["text"].splitlines()[0]
        return ["(385 OR 384 OR " in request.url.params["search.title_and_abstract"] for request in web.asked_for("openalex")], text

    assert searches("papers about graphene", "MoS2")[0] == [False]
    for question, material in (("papers about MoS2", "MoS2"), ("papers", "MoS2"), ("papers about MoS2", ""), ("papers about WS2", "MoS2/WS2"),
                               ("papers about MoS2", "my sample 3")):
        with_peaks, text = searches(question, material)
        assert with_peaks == [True, False], (question, material)
        assert re.match(r"\*\*No papers were found for (\w+)\*\* with peaks near 385 and 403 cm⁻¹, nor for \1\. ", text), text
    assert searches("papers about graphene and hBN", "graphene")[0] == [True, True, False]
    assert searches("papers about the A1g of MoS2", "MoS2")[0] == [False]          # its name is searched
    calls = iter([{"results": []}, {"results": [{"id": "https://openalex.org/W1", "display_name": "Growth", "publication_year": 2010,
                                                 "abstract_inverted_index": {"Growth.": [0]}}]}])
    web.replies = {"openalex": lambda url: next(calls)}
    assert searches("papers", "MoS2")[1] == "Nothing was found for MoS₂ with peaks near 385 and 403 cm⁻¹. Papers found for **MoS₂**:"


def test_papers_about_a_place_without_a_peak(mos2, web):
    web.replies = {"openalex": {"results": []}, "europepmc": {"resultList": {"result": []}}}
    text = run(mos2, "find_papers", "MoS2", "papers about the peak at 450 cm-1", papers=True)["text"]
    asked = urllib.parse.unquote_plus(str(web.asked[0]))
    assert "450 OR 449 OR 451" in asked and "383" not in asked and len(web.asked_for("openalex")) == 1
    assert "**No papers were found for MoS₂** with peaks near 450 cm⁻¹. Try words instead" in text


def test_a_search_is_not_made_twice(mos2, web):
    """The second one asks for less: with one word there is nothing to leave out."""
    web.replies = {"openalex": {"results": []}}
    for words, searches in (("strain", 1), ("strain bananas", 2)):
        web.asked.clear()
        run(mos2, "find_papers", "MoS2", about=About(words=words), papers=True)
        assert len(web.asked_for("openalex")) == searches


def test_a_word(mos2):
    assert "half of its height" in run(mos2, "explain_word", question="what is FWHM?")["text"]
    assert "not in the glossary" in run(mos2, "explain_word", question="what is a banana?")["text"]


# ---------------------------------------------------------------------------
# Whatever is missing
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("function", reports.FUNCTIONS)
@pytest.mark.parametrize("material", ["", "MoS2", "ReS2", "mio campione 3"])
def test_every_function_answers_in_every_state(client, function, material):
    client.get("/api/data/info")
    needs = reports.FUNCTIONS[function].needs
    empty = run(client, function, material, "what is FWHM")
    assert ("No file is loaded" in empty["text"]) == bool(needs)

    spectrum(client, "one.txt", 340, 480, [(700, 384.6, 3.2), (820, 403.2, 5.6)], [])
    unfitted = run(client, function, material, "what is FWHM")
    assert ("No peaks have been fitted yet" in unfitted["text"]) == (needs == "fit" or function in ("show_spectrum", "write_summary"))
    assert ("There is no map" in unfitted["text"]) == (needs == "map")
    assert ("There is one spectrum only" in unfitted["text"]) == (needs == "groups")

    fit(client, [(384, 4), (403, 5)])
    assert run(client, function, material, "what is FWHM")["text"]
    assert run(client, function, material, "what about peak 9 at 640 cm-1, and WS2?")["text"]


def test_a_map_alone_is_enough_to_ask_about_the_peaks(client):
    """It began with the fit of one spectrum."""
    a_map(client, 5, 4, lambda i, j: [(700, 385 - 0.2 * i, 4), (900 + 60 * j, 405, 5.5)])
    fit_map(client, {"num_peaks": 2, "peaks": [{"position": 384, "width": 4}, {"position": 404, "width": 5}]})
    for function in reports.FUNCTIONS:
        assert "No peaks have been fitted" not in run(client, function, "MoS2", "what is FWHM")["text"], function
    text = run(client, "identify_peaks", "MoS2")["text"]
    assert "| E2g | 384.6 |" in text and "| A1g | 405." in text and "Fit of the spectrum at x\xa02, y\xa02\xa0µm." in text


@pytest.mark.parametrize("function", reports.FUNCTIONS)
def test_every_function_answers_on_a_map(strained, function):
    fitted = run(strained, function, "MoS2", "what is FWHM")
    assert fitted["current"]
    assert strained.post("/api/background/apply", json={"params": {"method": "polynomial", "degree": 1}}).status_code == 200
    stale = run(strained, function, "MoS2", "what is FWHM")
    if reports.FUNCTIONS[function].needs in ("fit", "map") and function != "compare_material":
        assert re.search(r"changed after this (fit|map)", stale["text"])


# ---------------------------------------------------------------------------
# The requests of the page
# ---------------------------------------------------------------------------

def understands(monkeypatch, *likely):
    monkeypatch.setattr(chooser, "choose", lambda question: list(likely))


def test_a_question_becomes_a_result(mos2, monkeypatch):
    understands(monkeypatch, ("list_values", 0.9), ("identify_peaks", 0.06), ("none", 0.04))
    answer = mos2.post("/api/assistant/ask", json={"question": "how wide is A1g?", "screen": {"material": "MoS2"}}).json()
    assert answer["guesses"] == [] and answer["message"]["question"] == "how wide is A1g?"
    assert "The FWHM of **A1g**" in answer["message"]["text"] and answer["message"]["others"] == ["identify_peaks"]
    page = mos2.get("/api/assistant").json()
    assert page["messages"] == [answer["message"]]
    assert set(page["cards"]) <= set(page["labels"]) == set(reports.FUNCTIONS) and "MoS2" in page["materials"]


def test_how_something_is_done_is_answered_with_the_page(mos2, client, monkeypatch):
    def ask(question):
        answer = client.post("/api/assistant/ask", json={"question": question}).json()["message"]
        assert answer["function"] == "none" and not answer["choices"] and answer["others"] == ["check_fit"]      # if it was not meant
        return answer["text"], [(action["do"], action.get("page", action.get("position"))) for action in answer["actions"]]

    understands(monkeypatch, ("check_fit", 0.9), ("none", 0.1))     # "Yes, this fit can be trusted" is no answer to it
    text, actions = ask("how do I add a peak to the fit?")
    assert text.startswith("**Peaks are added on the Fit page**") and actions == [("open", "/fit")]
    understands(monkeypatch, ("none", 0.9), ("check_fit", 0.1))
    assert ask("add a peak at 450") == (text, [("add_peak", 450.0), ("open", "/fit")])
    assert ask("add a peak at 408") == (text, [("open", "/fit")])                       # there is one
    text, actions = ask("subtract a linear background and crop at 300")
    assert "Background page" in text and "Crop page" in text and actions == [("open", "/background"), ("open", "/crop")]
    assert ask("load the other file")[1] == [("open", "/")]
    assert ask("where are the analyses I saved?")[1] == [("workspaces", None)]


def test_what_the_program_does_not_offer(mos2, client):
    answer = client.post("/api/assistant/ask", json={"question": "can you smooth the map?"}).json()["message"]
    assert "the program has nothing for this" in answer["text"] and not answer["actions"]


def test_an_order_before_a_file_is_loaded(client, monkeypatch):
    understands(monkeypatch, ("none", 0.9))
    answer = client.post("/api/assistant/ask", json={"question": "add a peak at 450"}).json()["message"]
    assert [action["do"] for action in answer["actions"]] == ["open"]                   # no spectrum could take the peak


def test_only_questions_that_the_data_can_answer_are_offered(client, request, monkeypatch):
    offered = lambda: client.get("/api/assistant").json()["cards"]
    explained = lambda: [choice["function"] for choice in client.post("/api/assistant/run", json={"function": "none"}).json()["choices"]]
    every = offered()
    assert every == explained() == list(reports.CARDS)              # before a file is loaded, and for a map
    request.getfixturevalue("strained")
    assert offered() == every
    request.getfixturevalue("mos2")                                 # one spectrum
    assert set(every) - set(offered()) == {"describe_maps", "show_map", "describe_groups"} and explained() == offered()
    x = np.arange(340, 480, 1.0)
    load(client, "two.txt", "\n".join(f"{a}\t{lorentzian(a, 700, 384, 4):.2f}\t{lorentzian(a, 700, 383, 4):.2f}" for a in x))
    assert client.get("/api/data/info").json()["data_mode"] == "collection"
    assert set(every) - set(offered()) == {"describe_maps", "show_map"} and explained() == offered()
    # The same for what a typed question may mean; one that is about a map for sure is told that there is none.
    meant = lambda *likely: understands(monkeypatch, *likely) or client.post("/api/assistant/ask", json={"question": "where?"}).json()
    assert meant(("show_map", 0.4), ("list_values", 0.3), ("find_papers", 0.2))["guesses"] == ["list_values", "find_papers"]
    assert meant(("describe_data", 0.8), ("show_map", 0.1), ("find_papers", 0.1))["message"]["others"] == ["find_papers"]
    assert "the spectra of this file have no positions" in meant(("show_map", 0.9), ("list_values", 0.1))["message"]["text"]
    # Which spectra differ, and not where on a map: the results of the Multivariate page tell.
    answer = meant(("describe_maps", 0.8), ("describe_groups", 0.1), ("find_papers", 0.1))["message"]
    assert answer["function"] == "describe_groups" and answer["others"] == ["find_papers"]
    assert "Run a method there" in answer["text"] and answer["actions"][0]["page"] == "/multivariate"
    assert meant(("show_spectrum", 0.4), ("describe_maps", 0.3), ("describe_groups", 0.2))["guesses"] == ["show_spectrum", "describe_groups"]


@pytest.mark.parametrize("likely, guesses", [
    ((("check_fit", 0.4), ("none", 0.3), ("list_values", 0.2)), ["check_fit", "list_values"]), ((), [])])
def test_an_unclear_question_is_given_back(mos2, monkeypatch, likely, guesses):
    understands(monkeypatch, *likely)
    assert mos2.post("/api/assistant/ask", json={"question": "hm"}).json() == {"message": None, "guesses": guesses}
    assert mos2.get("/api/assistant").json()["messages"] == []


def test_another_meaning_takes_the_place_of_the_wrong_one(mos2):
    first = mos2.post("/api/assistant/run", json={"function": "check_fit"}).json()
    wrong = mos2.post("/api/assistant/run", json={"function": "list_values", "question": "is E2g ok?", "others": ["check_fit"]}).json()
    right = mos2.post("/api/assistant/run", json={
        "function": "check_fit", "question": "is E2g ok?", "others": ["list_values"], "instead_of": wrong["id"]}).json()
    kept = mos2.get("/api/assistant").json()["messages"]
    assert [message["id"] for message in kept] == [first["id"], right["id"]]
    assert mos2.delete(f"/api/assistant/messages/{first['id']}").status_code == 200
    assert [message["id"] for message in mos2.get("/api/assistant").json()["messages"]] == [right["id"]]
    assert mos2.delete("/api/assistant/messages").status_code == 200
    assert mos2.get("/api/assistant").json()["messages"] == []


def test_a_removed_answer_comes_back(mos2, monkeypatch):
    clock = iter(range(10, 100))
    monkeypatch.setattr("ai.assistant.now_utc", lambda: f"2026-01-01T00:00:{next(clock)}+00:00")

    def ask():
        return mos2.post("/api/assistant/run", json={"function": "check_fit"}).json()["id"]

    def restore():
        status = mos2.post("/api/assistant/messages/restore").status_code
        return status, [message["id"] for message in mos2.get("/api/assistant").json()["messages"]]

    first, second, third = ask(), ask(), ask()
    mos2.delete(f"/api/assistant/messages/{second}")
    assert restore() == (200, [first, second, third])
    assert restore() == (404, [first, second, third])
    mos2.delete("/api/assistant/messages")
    fourth = ask()
    assert restore() == (200, [first, second, third, fourth])


@pytest.mark.parametrize("body, status", [
    ({"function": "delete_everything"}, 404), ({"function": "check_fit", "others": ["x"]}, 404),
    ({"function": "check_fit", "about": {"peaks": [-1]}}, 422), ({"function": "check_fit", "about": {"quantity": "colour"}}, 422)])
def test_only_what_the_buttons_can_ask(mos2, body, status):
    assert mos2.post("/api/assistant/run", json=body).status_code == status


def test_a_button_of_an_older_fit(mos2):
    """Its peak may not exist any more."""
    for about in ({"peaks": [7], "quantity": "fwhm"}, {"peaks": [7, 8], "quantity": "ratio"}, {"parameter": "peak8_pos"}):
        for function in reports.FUNCTIONS:
            assert mos2.post("/api/assistant/run", json={"function": function, "about": about}).status_code == 200


# ---------------------------------------------------------------------------
# What is kept
# ---------------------------------------------------------------------------

def test_a_result_is_kept_and_knows_when_it_is_old(strained):
    for function in ("list_values", "show_map", "explain_word", "describe_data"):
        run(strained, function, "MoS2", "what is the FWHM of E2g")
    current = lambda: {message["function"]: message["current"] for message in assistant.history(session(strained))}
    assert current() == {"list_values": True, "show_map": True, "explain_word": True, "describe_data": True}
    fit(strained, [(385, 5), (405, 6)], peak_shape="gaussian")
    assert current() == {"list_values": False, "show_map": True, "explain_word": True, "describe_data": False}      # it says how it was fitted
    assert strained.post("/api/map/custom-parameter", json={"name": "twice", "expression": "2 * peak1_pos"}).status_code == 200
    assert current()["show_map"] is False


@pytest.mark.parametrize("change", ["background", "crop", "cosmic rays", "spectrum"])
def test_a_result_is_old_when_the_spectrum_was_prepared_in_another_way(strained, change):
    """An answer about the fit says so too: it was made before."""
    for function in ("list_values", "describe_data", "explain_word"):
        run(strained, function, "MoS2", "what is the FWHM of E2g")
    background = {"params": {"method": "None" if change == "cosmic rays" else "SNIP"}, "excluded_regions": [], "cosmic_ray_removal": change != "cosmic rays"}
    if change == "crop":
        done = strained.post("/api/fitting/crop?min_shift=360&max_shift=430")
    elif change == "spectrum":
        done = strained.post("/api/data/set-sample", json={"x": 3, "y": 2})
    else:
        done = strained.post("/api/background/apply", json=background)
    assert done.status_code == 200, done.text
    current = {message["function"]: message["current"] for message in assistant.history(session(strained))}
    assert current == {"list_values": False, "describe_data": False, "explain_word": True}


def test_a_page_that_is_opened_again_knows_what_is_being_answered(mos2, web):
    async def look():
        web.replies = {"openalex": {"results": []}, "europepmc": {"resultList": {"result": []}}}
        waiting = asyncio.Event()
        seen, search = [], literature.search

        async def slow(*query):
            if not waiting.is_set():
                seen.append(assistant.answering(session(mos2)))
            await waiting.wait()
            return await search(*query)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(literature, "search", slow)
            first = asyncio.create_task(assistant.run(session(mos2), "find_papers", Screen("MoS2", papers=True), "papers on doping"))
            while not seen:
                await asyncio.sleep(0.01)
            await assistant.run(session(mos2), "check_fit", Screen("MoS2"))         # another one meanwhile
            seen.append(assistant.answering(session(mos2)))
            waiting.set()
            await first
        return seen

    assert asyncio.run(look()) == ["papers on doping", "papers on doping"]
    assert mos2.get("/api/assistant").json()["answering"] is None


def test_a_result_can_be_removed_and_brought_back(mos2):
    first, second, third = (run(mos2, name)["id"] for name in ("list_values", "check_fit", "describe_data"))
    shown = lambda: [message["id"] for message in mos2.get("/api/assistant").json()["messages"]]
    back = lambda: mos2.post("/api/assistant/messages/restore").status_code
    assert back() == 404
    mos2.delete(f"/api/assistant/messages/{first}")
    assert shown() == [second, third] and back() == 200 and shown() == [first, second, third]       # in its place
    assert back() == 404
    mos2.delete(f"/api/assistant/messages/{first}")
    mos2.delete("/api/assistant/messages")
    assert shown() == [] and back() == 200 and shown() == [second, third]                           # what was removed last
    mos2.delete("/api/assistant/messages")
    load(mos2, "other.txt", "\n".join(f"{x}\t{100 + x % 7}" for x in range(200, 400)))
    assert back() == 404                                    # the answers of another file


def test_the_same_question_after_another_fit(mos2):
    """The numbers of the peaks may be other ones by then: a question is about a peak, not about a number."""
    first = run(mos2, "list_values", "MoS2", "what is the FWHM of A1g?")
    assert "**A1g** is **5." in first["text"]
    again = lambda message: asyncio.run(assistant.run(session(mos2), message["function"], Screen("MoS2"), message["question"],
                                                      None if message["question"] else About.from_json(message["about"]), instead_of=message["id"]))
    fit(mos2, [(403, 5), (384, 4)])                         # in the other order
    second = again(first)
    assert "**A1g** is **5." in second["text"] and [message["id"] for message in session(mos2).chat_history] == [second["id"]]
    # Also from a button, and for a question that goes on from another one.
    button = run(mos2, "list_values", "MoS2", about=About((0,), quantity="fwhm"))
    then = run(mos2, "list_values", "MoS2", "and its position?")
    assert "**A1g** is **5." in button["text"] and "**A1g** is **403." in then["text"]
    fit(mos2, [(384, 4), (403, 5)])
    assert "**A1g** is **5." in again(button)["text"] and "**A1g** is **403." in again(then)["text"]
    # Two peaks of the first fit are one in the next.
    fit(mos2, [(384, 4), (401, 4), (406, 4)], use_rigid_constraints=True,
        rigid_constraints={"1": {"position": [399, 402]}, "2": {"position": [404, 407]}})
    both = run(mos2, "identify_peaks", "MoS2", about=About((1, 2)))
    fit(mos2, [(384, 4), (403, 5)])
    assert About.from_json(again(both)["about"]).peaks == (1,)


def test_a_good_answer_is_not_lost(mos2, web):
    """"Answer again" and "Change the search" put a new answer in the place of the old one, unless there is none."""
    web.replies = {"openalex": {"results": [{"id": "https://openalex.org/W1", "display_name": "Strain in MoS2", "publication_year": 2010,
                                             "abstract_inverted_index": {"Strain": [0], "moves": [1], "E2g": [2], "of": [3], "MoS2.": [4]}}]}}
    screen = {"material": "MoS2", "papers": True}
    ask = lambda **more: mos2.post("/api/assistant/run", json={"function": "find_papers", "screen": screen, **more})
    shown = lambda: [message["id"] for message in mos2.get("/api/assistant").json()["messages"]]
    first = ask(about={"words": "strain"}).json()
    assert "Strain in MoS2" in first["text"]
    web.replies = {"openalex": {"results": []}}
    nothing = ask(about={"words": "bananas"}, instead_of=first["id"])
    assert nothing.status_code == 503 and "bananas" in nothing.json()["detail"]
    web.replies = {}
    offline = ask(about={"words": "doping"}, instead_of=first["id"])
    assert offline.status_code == 503 and "Check the internet connection" in offline.json()["detail"] and shown() == [first["id"]]
    off = mos2.post("/api/assistant/run", json={"function": "find_papers", "screen": {"material": "MoS2"}, "instead_of": first["id"]})
    assert off.status_code == 503 and "switched off" in off.json()["detail"] and shown() == [first["id"]]
    # Without an answer to keep, the reason is the answer.
    assert ask(about={"words": "doping"}).status_code == 200 and len(shown()) == 2


def test_a_note_leads_to_its_own_sentence(mos2):
    """A paper can be cited for several things: the number in the text shows the one that it stands for."""
    answer = run(mos2, "describe_sample", "MoS2")
    links = re.findall(r"\[\[(\d+)\]\]\(#ref-(\d+)(?:-(\d+))?\)", answer["text"])
    assert links and any(note for _, _, note in links)
    for shown, source, note in links:
        assert shown == source and (not note or 1 <= int(note) <= len(answer["sources"][int(source) - 1]["notes"]))


def test_a_map_that_is_gone_is_said(strained):
    """The map of a formula goes away with the map it was calculated from."""
    assert strained.post("/api/map/custom-parameter", json={"name": "A1g - E2g", "expression": "peak2_pos - peak1_pos"}).status_code == 200
    answer = run(strained, "show_map", "MoS2", about=About(parameter="A1g - E2g"))
    assert "cm⁻¹" in answer["text"] and answer["figure"]["parameter"] == "A1g - E2g" and "not there any more" not in answer["text"]
    fit(strained, [(405, 5.5)], ("A1g",), run_map=True)
    answer = run(strained, "show_map", "MoS2", about=About(parameter="A1g - E2g"))
    assert "**The map “A1g - E2g” is not there any more**" in answer["text"] and answer["figure"]["parameter"].startswith("peak1_")


def test_the_map_of_a_distance_has_a_name_to_read(strained):
    ask = lambda question: run(strained, "show_map", "MoS2", question)
    make = lambda answer: next(action for action in answer["actions"] if action["do"] == "add_map")
    add = lambda name, expression: strained.post("/api/map/custom-parameter", json={"name": name, "expression": expression}).status_code
    distance = make(ask("map of the distance between E2g and A1g"))
    assert (distance["name"], distance["expression"], distance["label"]) == ("A1g − E2g", "peak2_pos - peak1_pos", "Make the map of A1g − E2g")
    assert add("A1g − E2g", "peak1_fwhm") == 200                            # the name is taken
    distance = make(ask("map of the distance between E2g and A1g"))
    assert distance["name"] == "A1g − E2g (2)" and add(distance["name"], distance["expression"]) == 200
    answer = ask("map of the distance between E2g and A1g")
    assert answer["figure"]["parameter"] == "A1g − E2g (2)" and "median 20." in answer["text"] and "cm⁻¹" in answer["text"]
    assert not [action for action in answer["actions"] if action["do"] == "add_map"]


def test_half_a_character_in_the_name_of_a_peak(mos2):
    """The page can send one: an emoji that was cut. The answers must stay readable."""
    body = json.dumps({"function": "list_values", "screen": {"material": "MoS2", "fit_names": ["\\ud83d top", "A1g"]}}).replace("\\\\u", "\\u")
    assert mos2.post("/api/assistant/run", content=body, headers={"Content-Type": "application/json"}).status_code == 200
    assert len(mos2.get("/api/assistant").json()["messages"]) == 1


def test_a_button_carries_what_it_is_about(mos2):
    answer = run(mos2, "list_values", "MoS2", "quanto è largo l'A1g?")
    assert answer["about"] == {"peaks": [1], "quantity": "fwhm", "words": "A1g"}
    assert "The FWHM of **E2g**" in run(mos2, "list_values", "MoS2", about=About((0,), quantity="fwhm"))["text"]
