"""The network that chooses the function a question asks for, or what somebody wants to do in the program."""
import json
from pathlib import Path

import pytest

from ai import chooser, howto, reports


@pytest.fixture
def forgotten():
    """Whatever was loaded before is read again."""
    forget = lambda: (chooser._load.cache_clear(), chooser._read.cache_clear())
    forget()
    yield
    forget()


@pytest.mark.parametrize("content", [None, b"half a file"])
def test_without_its_file_the_buttons_remain(forgotten, monkeypatch, tmp_path, caplog, content):
    file = tmp_path / "chooser.npz"
    if content:
        file.write_bytes(content)
    monkeypatch.setattr(chooser, "FILE", file)
    assert chooser.choose("how wide is the A1g peak?") == howto.asked("how do I add a peak?") == []
    assert "network that reads the questions cannot be loaded" in caplog.text


def test_the_file_of_the_program_understands_questions_it_has_not_seen():
    """132 of 140 when it was made. The questions are never trained on: see training/chooser."""
    cases = json.loads((Path(__file__).parents[2] / "training/chooser/questions_a.json").read_text("utf-8"))
    likely = [[name for name, _ in chooser.choose(case["q"])] for case in cases]
    assert all(sorted(names) == sorted(reports.FUNCTIONS) for names in likely)
    assert sum(names[0] in case["ok"] for names, case in zip(likely, cases)) >= 130
    assert sum(bool({*names[:3]} & {*case["ok"]}) for names, case in zip(likely, cases)) >= 138


@pytest.mark.parametrize("question", ["", "  \n", "?!", "这个峰是什么？", "что это за пик?"])
def test_what_it_cannot_read_gets_no_guess(question):
    assert chooser.read(question) == ([], [])


@pytest.mark.parametrize("question", ["E" * 5000, "😀 fwhm of E₂g?", "\x00\ud800 peaks", "383.2; 1204\n383.4; 1210", "<bos> {x}[y]\\"])
def test_nothing_that_can_be_typed_stops_it(question):
    functions, tasks = chooser.read(question)
    assert len(functions) == len(reports.FUNCTIONS) and {name for name, _ in tasks} > {*howto.TASKS}
    assert all(abs(sum(p for _, p in likely) - 1) < 1e-5 for likely in (functions, tasks))
