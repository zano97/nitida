"""
Settings files ("presets") through the API: what is saved today must give the same
analysis tomorrow, and a damaged file must change nothing.
"""
import copy
import json

import numpy as np
import pytest

SHIFT = np.arange(200.0, 1700.0, 2.0)


# ---------------------------------------------------------------------------
# A spectrum with twelve bands, and the analysis a user has set up for it
# ---------------------------------------------------------------------------

BANDS = [(300.0 + 110.0 * i, 24.0 + 2.0 * i, 300.0 + 40.0 * i) for i in range(12)]   # centre, FWHM, height


def spectrum_file():
    """Bands on a slope, with one cosmic ray on the side of a band."""
    y = 200.0 + 0.2 * SHIFT + np.random.default_rng(3).normal(0.0, 3.0, len(SHIFT))
    for centre, fwhm, height in BANDS:
        y += height * np.exp(-4.0 * np.log(2.0) * ((SHIFT - centre) / fwhm) ** 2)
    y[np.searchsorted(SHIFT, 416.0)] += 5000.0
    return "\r\n".join(["Frame 1 (Position: 0;0;0)"]
                       + [f"{a};{b:.3f}" for a, b in zip(SHIFT, y)]).encode()


def row(i, limits=None, label=None, enabled=True):
    centre, fwhm, _height = BANDS[i]
    return {"position": centre + 1.25, "width": fwhm + 0.5, "amplitude": None,
            "enabled": enabled, "label": label, "limits": limits}


# The fit settings as the interface sends them. The limits after the row that is
# switched off are the ones that would move to a neighbour if rows were miscounted.
FIT = {
    "method": "curve_fit", "peak_shape": "gaussian", "max_shift": 7.5, "use_rigid_constraints": True,
    "detection": {"prominence": 0.12, "width": 4.5},
    "peaks": [
        row(0, {"position": [None, 299.0]}),
        row(1, {"width": [27.0, None]}, "D′"),
        row(2),
        row(3, {"amplitude": [100.0, 5000.0], "position": [620.0, 640.0], "width": [None, 29.0]}, "E¹₂g"),
        row(4),
        row(5, {"position": [840.0, None]}, "not used", enabled=False),
        row(6, label="A₁g"),
        row(7, {"width": [None, 36.5]}, "after the gap"),
        row(8),
        row(9, {"amplitude": [None, 600.0]}),
        row(10, label="G"),
        row(11, {"position": [1512.0, None]}),
    ],
}


def load(client):
    reply = client.post("/api/data/upload", files={"file": ("spectrum.csv", spectrum_file())},
                        data={"data_format": "Auto"})
    assert reply.status_code == 200, reply.text
    return reply.json()


def prepare(client):
    """The processing of the user. Nothing of it is a default."""
    assert client.post("/api/background/apply", json={
        "params": {"method": "SNIP", "iterations": 40, "window_size": 7, "smoothing": False},
        "excluded_regions": [[460.0, 470.0]], "cosmic_ray_removal": False}).status_code == 200
    assert client.post("/api/fitting/crop?min_shift=230.5&max_shift=1650.25").status_code == 200


def restart(client):
    """The program is started again: a new session."""
    client.session_id = None


def current(client, **body):
    """The settings of the session. The date is dropped, to compare two of them."""
    settings = client.post("/api/settings/current", json=body).json()["settings"]
    del settings["metadata"]["export_date"]
    return settings


def through_a_file(settings):
    return json.loads(json.dumps(settings, ensure_ascii=False).encode("utf-8"))


def apply(client, settings):
    return client.post("/api/settings/apply", json={"settings": settings})


def applied(client, settings):
    reply = apply(client, settings)
    assert reply.status_code == 200 and reply.json()["success"], reply.text
    return reply.json()


def fitted(client, fit):
    """The popt of the fit the interface starts for this table: the enabled rows only."""
    rows = [r for r in fit["peaks"] if r["enabled"]]
    reply = client.post("/api/fitting/fit", json={
        "num_peaks": len(rows),
        "peaks": [{"position": r["position"], "width": r["width"], "assignment": r["label"]} for r in rows],
        "rigid_constraints": {str(i): r["limits"] for i, r in enumerate(rows) if r["limits"]},
        **{name: fit[name] for name in ("method", "peak_shape", "max_shift", "use_rigid_constraints")}})
    assert reply.status_code == 200, reply.text
    return reply.json()["popt"]


@pytest.fixture()
def saved(client):
    """The settings the user saved, after which the program was started again."""
    load(client)
    prepare(client)
    settings = through_a_file(current(client, fit=FIT, name="my analysis"))
    restart(client)
    return settings


# ---------------------------------------------------------------------------
# Save and load
# ---------------------------------------------------------------------------

def test_the_peak_table_comes_back_exactly(client, saved):
    load(client)
    assert applied(client, saved)["fit"]["peaks"] == FIT["peaks"]


def test_the_fit_options_come_back_exactly(client, saved):
    load(client)
    fit = applied(client, saved)["fit"]
    for option in ("method", "peak_shape", "max_shift", "use_rigid_constraints", "detection"):
        assert fit[option] == FIT[option], option


def test_the_number_of_peaks_to_look_for_comes_back(client):
    load(client)
    settings = through_a_file(current(client, fit={**FIT, "num_peaks": 4}))
    assert applied(client, settings)["fit"]["num_peaks"] == 4


def test_the_processing_comes_back(client, saved):
    load(client)
    fit = applied(client, saved)["fit"]
    again = current(client, fit=fit, name="my analysis")
    assert again == saved
    assert again["cosmic_ray_removal"] is False
    assert again["background_subtraction"]["excluded_regions"] == [[460.0, 470.0]]
    assert again["spectrum_cropping"] == {"enabled": True, "params": [230.5, 1650.25]}


def test_the_same_file_gives_the_same_fit(client):
    load(client)
    prepare(client)
    first = fitted(client, FIT)
    settings = through_a_file(current(client, fit=FIT))
    restart(client)
    load(client)
    fit = applied(client, settings)["fit"]
    assert fitted(client, fit) == first


def test_saving_without_a_table_stores_the_last_fit(client):
    load(client)
    prepare(client)
    first = fitted(client, FIT)
    settings = through_a_file(current(client))
    restart(client)
    load(client)
    fit = applied(client, settings)["fit"]
    assert [r["label"] for r in fit["peaks"]] == [r["label"] for r in FIT["peaks"] if r["enabled"]]
    assert fitted(client, fit) == first


# ---------------------------------------------------------------------------
# Chosen before a file is loaded
# ---------------------------------------------------------------------------

def test_settings_applied_first_are_used_for_the_next_file(client):
    load(client)
    prepare(client)
    first = fitted(client, FIT)
    settings = through_a_file(current(client, fit=FIT))
    restart(client)

    fit = applied(client, settings)["fit"]
    assert load(client)["applied_settings"] == settings
    info = client.get("/api/data/info").json()
    assert (info["background_subtracted"], info["has_crop"]) == (True, True)
    assert fitted(client, fit) == first


def test_settings_applied_first_are_used_only_once(client, saved):
    applied(client, saved)
    load(client)
    assert load(client)["applied_settings"] is None
    assert client.get("/api/data/info").json()["has_crop"] is False


def test_settings_opened_without_a_file_can_be_saved_as_they_are(client, saved):
    applied(client, {**saved, "spectrum_cropping": {"enabled": True, "params": {"min": 230.5, "max": 1650.25}}})     # as older versions wrote it
    assert current(client, fit=FIT, name="my analysis") == saved
    assert [row["position"] for row in current(client)["manual_peaks"]["peak_data"]] == [row["position"] for row in FIT["peaks"]]
    load(client)
    assert current(client, fit=FIT, name="my analysis") == saved


def test_peaks_chosen_after_other_settings_leave_their_processing_for_the_next_file(client, saved):
    preset = client.get("/api/settings/presets").json()["presets"]["MoS₂ (E¹₂g + A₁g)"]
    applied(client, saved)
    assert len(applied(client, preset)["fit"]["peaks"]) == 2
    waited = load(client)["applied_settings"]
    now = current(client)
    for part in ("cosmic_ray_removal", "background_subtraction", "spectrum_cropping"):
        assert now[part] == waited[part] == saved[part], part


def test_multivariate_results_stay_when_the_spectra_are_prepared_the_same_way(client, saved):
    version = lambda: client.get("/api/data/info").json()["mva_version"]
    load(client)
    applied(client, saved)
    before = version()
    applied(client, saved)
    applied(client, client.get("/api/settings/presets").json()["presets"]["Diamond (1332 cm⁻¹)"])
    prepare(client)
    assert version() == before
    client.post("/api/fitting/crop?min_shift=240&max_shift=1650.25")
    assert version() == before + 1
    client.delete("/api/fitting/crop")
    client.delete("/api/fitting/crop")
    assert version() == before + 2
    applied(client, saved)
    assert version() == before + 3


# ---------------------------------------------------------------------------
# Files of version 1.1, and files with missing parts
# ---------------------------------------------------------------------------

OLD_FILE = {
    "metadata": {"export_date": "2026-01-15 10:00:00", "version": "1.1", "app_name": "Raman Spectra Analysis"},
    "background_subtraction": {
        "enabled": True,
        "params": {"method": "arPLS", "degree": 3, "lambda_val": 20000.0, "ratio": 0.001, "iterations": 10,
                   "window_size": 50, "num_points": 100, "smoothing": True, "non_negative": False},
        "excluded_regions": [[700.0, 720.0]]},
    "spectrum_cropping": {"enabled": True, "params": [250, 1600]},
    "fitting": {"method": "curve_fit", "num_peaks": 5},
    "peaks": {"literature_peaks": [], "filtered_peaks": [], "peak_source": "automatic"},
    "manual_peaks": {"enabled": False, "peak_data": [], "use_rigid_constraints": False, "constraints": {}},
}


def test_old_file_is_applied_with_a_note_and_without_peaks(client):
    load(client)
    reply = applied(client, OLD_FILE)
    # So the table, the shape, the rigid limits and the largest shift of the user stay: this version wrote
    # "no rigid limits" after every fit, also after one with them.
    assert reply["fit"] == {"method": "curve_fit", "num_peaks": 5, "peaks": []}
    assert len(reply["notes"]) == 1
    assert "older version" in reply["notes"][0] and "5" in reply["notes"][0]
    now = current(client)
    assert now["background_subtraction"] == OLD_FILE["background_subtraction"]
    assert now["spectrum_cropping"] == OLD_FILE["spectrum_cropping"]


def test_the_last_fit_keeps_its_shape_when_an_old_file_is_opened(client):
    load(client)
    prepare(client)
    fitted(client, FIT)
    applied(client, OLD_FILE)
    assert current(client)["fitting"]["peak_shape"] == "gaussian"
    restart(client)
    applied(client, OLD_FILE)                      # with no file loaded, where nothing is known about a shape
    assert current(client)["fitting"]["method"] == "curve_fit"


def test_new_file_needs_no_note(client, saved):
    load(client)
    assert applied(client, saved)["notes"] == []


@pytest.mark.parametrize("missing", ["cosmic_ray_removal", "background_subtraction", "spectrum_cropping"])
def test_missing_section_leaves_that_part_alone(client, missing):
    """The session has the processing of the user, the file another one minus a section."""
    load(client)
    other = current(client, fit=FIT)
    prepare(client)
    before = current(client)
    applied(client, {name: section for name, section in other.items() if name != missing})
    after = current(client)
    for name in ("cosmic_ray_removal", "background_subtraction", "spectrum_cropping"):
        assert after[name] == (before if name == missing else other)[name], name


# Values left out, numbers as text, a region from right to left, the crop of older files.
WRITTEN_BY_HAND = {
    "metadata": {}, "fitting": {"method": "lmfit"},
    "background_subtraction": {"enabled": True, "params": {"method": "polynomial", "degree": "4"},
                               "excluded_regions": [["560", 480]]},
    "spectrum_cropping": {"enabled": True, "params": {"min": 300, "max": "1500"}},
}


@pytest.mark.parametrize("before_the_file", [False, True])
def test_the_pages_are_told_what_is_used(client, before_the_file):
    """The interface shows the answer and calls it "Applied"."""
    if before_the_file:
        applied(client, WRITTEN_BY_HAND)
        told = load(client)["applied_settings"]
    else:
        load(client)
        prepare(client)          # cosmic rays stay in, which the file does not mention
        told = applied(client, WRITTEN_BY_HAND)["settings"]
    used = current(client)
    assert used["background_subtraction"]["excluded_regions"] == [[480.0, 560.0]]
    for name in ("cosmic_ray_removal", "background_subtraction", "spectrum_cropping"):
        assert told[name] == used[name], name


def test_no_background_is_never_called_subtracted(client, saved):
    """"Reset", and files saved after it: "enabled" with the method "None"."""
    def subtracted():
        return client.get("/api/data/info").json()["background_subtracted"]

    load(client)
    prepare(client)
    assert subtracted()
    assert client.post("/api/background/apply", json={"params": {"method": "None"}}).status_code == 200
    assert not subtracted()
    prepare(client)
    put("None", *BACKGROUND, "method")(saved)
    assert saved["background_subtraction"]["enabled"]
    assert applied(client, saved)["settings"]["background_subtraction"]["enabled"] is False
    assert not subtracted()


def test_a_region_from_right_to_left_is_put_in_order(client):
    load(client)
    curves = []
    for region in ([480.0, 560.0], [560.0, 480.0]):
        body = {"params": {"method": "arPLS"}, "excluded_regions": [region]}
        curves.append(client.post("/api/background/preview", json=body).json()["background"])
        assert client.post("/api/background/apply", json=body).status_code == 200
        assert current(client)["background_subtraction"]["excluded_regions"] == [[480.0, 560.0]]
    assert curves[0] == curves[1]


def test_a_new_file_starts_without_cosmic_rays_again(client):
    """Like the background and the crop. The interface shows it switched on as well."""
    load(client)
    prepare(client)
    load(client)
    assert current(client)["cosmic_ray_removal"] is True


def test_file_without_peaks_says_nothing_about_the_table(client, saved):
    load(client)
    del saved["manual_peaks"]
    assert applied(client, saved)["fit"]["peaks"] == []


# ---------------------------------------------------------------------------
# Damaged files
# ---------------------------------------------------------------------------

def without(section):
    return lambda settings: settings.pop(section)


def put(value, *path):
    """Replace one entry of the file."""
    def change(settings):
        for key in path[:-1]:
            settings = settings[key]
        settings[path[-1]] = value
    return change


BACKGROUND, CROP, ROWS = ("background_subtraction", "params"), ("spectrum_cropping", "params"), ("manual_peaks", "peak_data")

# What happens to the file, and a word of the reason that tells the user where to look.
NOTICED = [
    pytest.param(without("metadata"), "settings file", id="no metadata"),
    pytest.param(without("fitting"), "fitting", id="no fit section"),
    pytest.param(put("x", "fitting"), "fitting", id="fit section is text"),
    pytest.param(put([1], "background_subtraction"), "background", id="background section is a list"),
    pytest.param(put("magic", "fitting", "method"), "method", id="unknown fit method"),
    pytest.param(put("magic", *BACKGROUND, "method"), "background", id="unknown background method"),
    pytest.param(put("three", *BACKGROUND, "degree"), "background", id="degree is text"),
    pytest.param(put([[1.0]], "background_subtraction", "excluded_regions"), "excluded regions", id="region with one end"),
    pytest.param(put(["a", "b"], *CROP), "crop", id="crop is text"),
    pytest.param(put({}, *CROP), "crop", id="crop without numbers"),
    pytest.param(put(-5.0, *ROWS, 0, "width"), "peak", id="negative FWHM"),
    pytest.param(put(None, *ROWS, 0, "position"), "position", id="peak without a position"),
    pytest.param(put({"0": {"position": [1.0]}}, "manual_peaks", "constraints"), "limit", id="limit with one end"),
    pytest.param(put([1, 2], *BACKGROUND), "background", id="background parameters are a list"),
    pytest.param(put([900.0], *CROP), "crop", id="crop with one number"),
    pytest.param(put("abc", *ROWS), "peak", id="table is text"),
    pytest.param(put([1, 2], *ROWS), "peak", id="table of numbers"),
    pytest.param(put([1, 2], "manual_peaks", "constraints"), "limit", id="limits are a list"),
    pytest.param(put({"0": "abc"}, "manual_peaks", "constraints"), "limit", id="limits of a row are text"),
    pytest.param(put([900.0, 300.0], *CROP), "crop", id="crop upside down"),
    pytest.param(put(-1, *BACKGROUND, "degree"), "polynomial degree must be at least 0", id="degree below zero"),
    pytest.param(put(60, *BACKGROUND, "degree"), "polynomial degree must be at most 15", id="degree of 60"),
    pytest.param(put(0, *BACKGROUND, "lambda_val"), "λ must be at least 1", id="no smoothness"),
    pytest.param(put(0, *BACKGROUND, "ratio"), "convergence ratio must be more than 0", id="ratio of zero"),
    pytest.param(put(0, *BACKGROUND, "window_size"), "window size must be at least 1", id="window of zero"),
    pytest.param(put(10 ** 9, *BACKGROUND, "iterations"), "iterations must be at most 2000", id="endless iterations"),
    pytest.param(put(["SNIP"], *BACKGROUND, "method"), "method cannot be used", id="background method is a list"),
]


def damaged(settings, change):
    settings = copy.deepcopy(settings)
    change(settings)
    return settings


def refusal(reply):
    """Why the file was refused, in small letters."""
    assert reply.status_code == 400, reply.text
    return reply.json()["detail"].lower()


@pytest.mark.parametrize("change, word", NOTICED)
def test_damaged_file_is_refused_and_changes_nothing(client, saved, change, word):
    load(client)
    before = current(client)
    assert word in refusal(client.post("/api/settings/apply", json={"settings": damaged(saved, change)}))
    assert current(client) == before


@pytest.mark.parametrize("change", [
    pytest.param(put([[1.0]], "background_subtraction", "excluded_regions"), id="region with one end"),
    pytest.param(put(7, "background_subtraction", "excluded_regions"), id="regions are a number"),
    pytest.param(put({}, *CROP), id="crop without numbers"),
    pytest.param(put("three", *BACKGROUND, "degree"), id="degree is text"),
    pytest.param(put(-5.0, *ROWS, 0, "width"), id="negative FWHM"),
    pytest.param(put({"0": {"position": [1.0]}}, "manual_peaks", "constraints"), id="limit with one end"),
])
def test_reason_is_in_plain_words(client, saved, change):
    load(client)
    reason = refusal(apply(client, damaged(saved, change)))
    assert reason
    for jargon in ("unpack", "object", "nonetype", "float()", "input should", "field required", "peaks.0", "width"):
        assert jargon not in reason


def test_json_file_that_is_not_a_settings_file_is_refused(client):
    assert "settings file" in refusal(apply(client, [1, 2, 3]))


def test_damaged_file_does_not_wait_for_the_next_file(client, saved):
    apply(client, damaged(saved, without("fitting")))
    assert load(client)["applied_settings"] is None


# ---------------------------------------------------------------------------
# Built-in presets
# ---------------------------------------------------------------------------

def test_presets_contain_only_peaks(client):
    presets = client.get("/api/settings/presets").json()["presets"]
    assert presets
    for name, preset in presets.items():
        assert set(preset) == {"metadata", "fitting", "peaks"}, name
        assert preset["fitting"]["num_peaks"] == len(preset["peaks"]["filtered_peaks"]) > 0, name


def test_presets_fill_the_table_and_leave_the_processing_alone(client):
    load(client)
    prepare(client)
    before = current(client)
    for name, preset in client.get("/api/settings/presets").json()["presets"].items():
        reply = applied(client, preset)
        assert reply["success"] and reply["notes"] == [], name
        assert set(reply["fit"]) == {"method", "peaks"}, name
        assert [(r["position"], r["width"], r["label"], r["enabled"]) for r in reply["fit"]["peaks"]] \
            == [(p["position"], p["width"], p["assignment"], True) for p in preset["peaks"]["filtered_peaks"]]
        after = current(client)
        for part in ("cosmic_ray_removal", "background_subtraction", "spectrum_cropping"):
            assert after[part] == before[part], name
