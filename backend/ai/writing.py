"""A result of the assistant while it is being written: Markdown, papers, a figure and buttons."""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Sequence

from ai.question import About
from ai.references import Reference


def escape(text: str) -> str:
    """Names and sentences that are not ours, as plain text inside Markdown; an address in them makes no link."""
    return re.sub(r"([\\`*_{}\[\]()#+!|<>~$]|:(?=//)|(?<=\bwww)\.)", r"\\\1", re.sub(r"\s+", " ", str(text)))


class Report:
    """A result while it is being written."""

    def __init__(self) -> None:
        self.parts: List[str] = []
        self.sources: List[Dict[str, Any]] = []
        self.figure: Optional[Dict[str, str]] = None
        self.actions: List[Dict[str, Any]] = []         # what a click does to the analysis
        self.choices: List[Dict[str, Any]] = []         # another function to run
        # Peaks that whole articles may explain: {material, positions, searched: all the places looked up in abstracts}.
        self.unread: List[Dict[str, Any]] = []
        self.looked_up: List[str] = []                  # the materials that papers were read about
        self.failed = ""                                # why papers could not be searched, or that none were found
        self.quotes_map = False                         # a result about the fit that also says something of the map

    def say(self, *sentences: str) -> None:
        if text := " ".join(sentence for sentence in sentences if sentence):
            self.parts.append(text)

    def once(self, notice: str) -> str:
        """The notice for ``say``, or nothing if this answer has it already."""
        return "" if any(notice in part for part in self.parts) else notice

    def bullets(self, lines: Iterable[str]) -> None:
        self.parts.append("\n".join(f"- {line}" for line in lines))

    def table(self, head: Sequence[str], rows: Iterable[Sequence[str]]) -> None:
        self.parts.append("\n".join(["| " + " | ".join(row) + " |" for row in (head, ["---"] * len(head), *rows)]))

    def cite(self, *papers: Reference, note: str = "") -> str:
        """" [1] [2]": each number leads to its entry in the list of sources, and to its ``note`` there."""
        places = set()
        for paper in papers:
            entry = paper.to_json()
            known = next((i for i, other in enumerate(self.sources) if other["url"].lower() == entry["url"].lower()), None)
            if known is None:
                known = len(self.sources)
                self.sources.append({**entry, "notes": []})
            notes = self.sources[known]["notes"]
            if note and note not in notes:
                notes.append(note)
            places.add((known + 1, notes.index(note) + 1 if note else 0))
        return "".join(f" [[{n}]](#ref-{n}{f'-{of_note}' if of_note else ''})" for n, of_note in sorted(places))

    def act(self, do: str, label: str, **what: Any) -> None:
        """A button. Its label is plain text, not Markdown."""
        action = {"do": do, "label": label, **what}
        if action not in self.actions:
            self.actions.append(action)

    def offer(self, function: str, label: str, about: About = About()) -> None:
        self.choices.append({"function": function, "label": label, "about": about.to_json()})

    def to_json(self) -> Dict[str, Any]:
        return {"text": "\n\n".join(self.parts), "sources": self.sources, "figure": self.figure,
                "actions": self.actions, "choices": self.choices, "unread": self.unread, "looked_up": self.looked_up,
                "quotes_map": self.quotes_map}


def listed(words: Sequence[str], last: str = "and") -> str:
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} {last} {words[-1]}"


def lowered(name: str) -> str:
    """MoS2 -> MoS₂, Mo0.9W0.1S2 -> Mo₀.₉W₀.₁S₂; not "2D", nor a "300" on its own."""
    return re.sub(r"(?<=[A-Za-z)])\d+(?:\.\d+)?(?![\w]*-)", lambda m: m.group().translate(str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")), name)


def formula(name: str) -> str:
    return escape(lowered(name))
