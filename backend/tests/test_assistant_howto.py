"""Questions about the program: "how do I add a peak?" gets the page where this is done."""

import json
import re
from pathlib import Path

import pytest

from ai import howto

ROOT = Path(__file__).parents[2]


@pytest.mark.parametrize("question, tasks", [
    ("how do I add a peak to the fit?", "add_peak"), ("delete the third peak", "remove_peak"),
    ("how do I set limits for all peaks?", "limits"), ("dove metto i limiti?", "limits"),
    ("how do I run the fit?", "fit_spectrum"), ("fitte die ganze Karte", "fit_map"),
    ("how do I remove the background?", "background"), ("come tolgo i raggi cosmici?", "cosmic_rays"),
    ("crop to 200-1800", "crop"), ("wie schneide ich das Spektrum zu?", "crop"),
    ("comment ouvrir un autre fichier ?", "load_file"), ("how do I export the values to Excel?", "save_values"),
    ("how can I save the figure as svg?", "save_figure"), ("¿dónde cambio los colores del mapa?", "map_look"),
    ("how do I use the same limits for another map?", "presets"), ("how do I run PCA?", "multivariate"),
    ("where are my saved analyses?", "workspaces"), ("how do I switch to dark mode?", "theme"),
    ("undo", "undo"), ("ho sbagliato, come torno indietro?", "undo"), ("undo the crop", "crop"),
    ("how do I calibrate with the silicon peak?", "calibrate"), ("can I baseline and then crop?", "background crop"),
])
def test_where_something_is_done(question, tasks):
    assert howto.asked(question) == tasks.split()


@pytest.mark.parametrize("question", [
    "how do I know if the fit is good?", "should I add another peak?", "how can I improve the fit?", "how is the background removed?",
    "how does the position change over the map?", "how many peaks were fitted?", "how should I read the loadings?", "which peak is the highest?",
    # The assistant answers these with the map, and makes it.
    "how do I make a map of the ratio?", "come faccio la mappa del rapporto tra i picchi?", "wie mache ich eine Karte des Abstands?",
    "come cambia la larghezza sulla mappa?", "come è stato tolto lo sfondo?", "come si chiama il picco a 408?", "come si legge la PCA?",
    "wie wurde der Untergrund entfernt?", "comment change la position du pic sur la carte ?", "¿cómo se llama el pico a 408?",
])
def test_a_question_about_the_data_is_not_about_the_program(question):
    assert howto.asked(question) == []


def test_questions_it_has_not_seen():
    """The questions are never trained on: see training/chooser."""
    cases = json.loads((ROOT / "training/chooser/tasks_a.json").read_text("utf-8"))
    about, others = ([case for case in cases if (case["ok"] != ["other"]) == wanted] for wanted in (True, False))
    assert len(about) == len(others) == 75
    assert sum(bool({*howto.asked(case["q"])} & {*case["ok"]}) for case in about) >= 72
    assert sum(bool(howto.asked(case["q"])) for case in others) <= 2


def test_each_part_of_an_order_is_read_by_itself():
    guesses = {
        "remove the background, then crop": {"background": 0.9, "crop": 0.05, "other": 0.05},
        "remove the background": {"background": 0.9, "other": 0.1}, "crop": {"crop": 0.6, "other": 0.4},
        # One task, said with an "and" in it. What a part of it would mean alone does not count.
        "set the minimum and the maximum": {"limits": 0.95, "other": 0.05},
        "set the minimum": {"limits": 0.7, "other": 0.3}, "the maximum": {"other": 0.8, "limits": 0.2},
        "save it and the fit": {"save_figure": 0.45, "save_values": 0.4, "fit_spectrum": 0.001, "workspaces": 0.001, "other": 0.148},
        "save it": {"workspaces": 0.7, "other": 0.3}, "the fit": {"fit_spectrum": 0.9, "other": 0.1},
        "crop, then smooth it": {"crop": 0.6, "not_offered": 0.3, "other": 0.1}, "smooth it": {"not_offered": 0.8, "other": 0.2},
        "trim it": {"not_offered": 0.4, "crop": 0.3, "other": 0.3},
        "is the fit good and is the map uniform?": {"other": 0.6, "fit_spectrum": 0.2, "fit_map": 0.2},
    }
    asked = lambda question: howto.asked(question, lambda text: sorted(guesses[text].items(), key=lambda guess: -guess[1]))
    assert asked("remove the background, then crop") == ["background", "crop"]
    assert asked("set the minimum and the maximum") == ["limits"]
    assert asked("save it and the fit") == ["save_figure", "save_values"]
    assert asked("crop, then smooth it") == ["crop", "not_offered"]
    assert asked("trim it") == ["crop"]                      # a page that may do it, not that there is none
    assert asked("is the fit good and is the map uniform?") == []


def test_the_words_on_the_pages_are_those_of_the_answers():
    code = "\n".join(file.read_text("utf-8") for file in (ROOT / "frontend/src").rglob("[!.]*.ts*") if ".test." not in file.name)
    named = {word for task in howto.TASKS.values() for word in re.findall("“([^”×]+)”", task.how)}
    assert len(named) > 30
    assert [word for word in named if not re.search(rf"\b{re.escape(word)}\b", code)] == []
    pages = {page for task in howto.TASKS.values() for page in task.pages} - {"/", howto.WORKSPACES}
    assert [page for page in pages if f'<Route path="{page[1:]}"' not in code] == []
