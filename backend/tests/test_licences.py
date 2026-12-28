"""The licences in the program (scripts/licences.py writes them): its own, and what it is made of."""

import json
import re
from pathlib import Path

from packaging.requirements import Requirement

ROOT = Path(__file__).parents[2]


def test_the_program_shows_its_own_licence():
    shown = (ROOT / "frontend/public/licences.txt").read_text("utf-8")
    licence = (ROOT / "LICENSE").read_text("utf-8")
    assert licence.split()[:7] == "GNU AFFERO GENERAL PUBLIC LICENSE Version 3,".split()
    assert shown.startswith("Nitida\nCopyright (C) 2026 Michele Zanotti\n") and licence in shown


def test_every_component_is_named():
    lines = (ROOT / "backend/requirements.txt").read_text("utf-8").split("# --- Testing")[0].splitlines()
    python = [Requirement(line.split("#")[0]).name for line in lines if line.split("#")[0].strip()]
    npm = list(json.loads((ROOT / "frontend/package.json").read_text("utf-8"))["dependencies"])
    named = {re.sub(r"[-_.]+", "-", name).lower() for name in re.findall(
        r"^(\S+) \d.*   \S", (ROOT / "frontend/public/licences.txt").read_text("utf-8"), re.M)}
    missing = [name for name in python + npm if re.sub(r"[-_.]+", "-", name).lower() not in named]
    assert len(python) > 15 and len(npm) > 25 and missing == []
