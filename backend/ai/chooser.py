"""
Which function answers a question, and what somebody wants to do in the program.

A small neural network chooses: bekko-embedding-v1-a25m by Yuichi Tateno (MIT licence), cut down to the
European languages and trained on questions written for this program. How it is made: training/chooser.
It runs here, in numpy: nothing to install or to download, no graphics card, some hundredths of a second.
"""

from __future__ import annotations

import logging
import math
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.special import erf

FILE = Path(__file__).with_name("chooser.npz")
LONGEST_QUESTION = 1000         # characters that are looked at
LONGEST = 160                   # pieces of words, as in the training
HEADS, WINDOW, THETA = 6, 64, 160000.0


class Pieces:
    """A question as the numbers of the pieces of words the network knows (byte-pair encoding)."""

    def __init__(self, tokens: Sequence[str], merges: np.ndarray) -> None:
        """``merges``: the pairs of pieces that become one, those to join first at the beginning."""
        self.number = {token: i for i, token in enumerate(tokens)}
        pairs = self._pairs(merges[:, 0], merges[:, 1])
        self.order = np.argsort(pairs)
        self.pairs = pairs[self.order]

    def _pairs(self, first: np.ndarray, second: np.ndarray) -> np.ndarray:
        return first.astype(np.int64) * len(self.number) + second

    def __call__(self, question: str) -> List[int]:
        found = [self.number[piece] for word in _plain(question).split(" ") for piece in self._word("▁" + word)]
        return [self.number["<bos>"], *found[:LONGEST - 2], self.number["<eos>"]]

    def _word(self, word: str) -> List[str]:
        # A character it does not know is spelled in bytes.
        parts = [part for c in word
                 for part in ([c] if c in self.number else [f"<0x{byte:02X}>" for byte in c.encode("utf-8", "replace")])]
        while len(parts) > 1:
            numbers = np.array([self.number[part] for part in parts])
            pairs = self._pairs(numbers[:-1], numbers[1:])
            place = np.minimum(np.searchsorted(self.pairs, pairs), len(self.pairs) - 1)
            order = np.where(self.pairs[place] == pairs, self.order[place], len(self.pairs))
            i = int(order.argmin())
            if order[i] == len(self.pairs):
                break
            parts[i:i + 2] = [parts[i] + parts[i + 1]]
        return parts

    def can_read(self, question: str) -> bool:
        """Whether there is a word or a number, and most letters belong to an alphabet the network knows."""
        text = _plain(question)
        known = [c in self.number for c in text if c.isalpha()]
        return any(c.isalnum() for c in text) and 2 * sum(known) >= len(known)


def _plain(question: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", question[:LONGEST_QUESTION])).strip().lower()


class Network:
    """ModernBERT, with one layer on top that turns the mean of the words into a choice. The last layers are there
    twice: the first line of them ends in a function, the second one in a task."""

    LINES = ("", "task.")               # before the names of their tables

    def __init__(self, weights: Dict[str, np.ndarray]) -> None:
        self.w = weights
        self.layers = 1 + max(int(name.split(".")[0]) for name in weights if name[0].isdigit())
        self.shared = min((int(name.split(".")[1]) for name in weights if name.startswith("task.") and name.split(".")[1].isdigit()),
                          default=self.layers)

    def _table(self, name: str, rows=slice(None)) -> np.ndarray:
        """The tables stay in 8 bits, with one factor per row."""
        return self.w[name][rows] * self.w[f"{name}.scale"][rows, None]

    def __call__(self, pieces: Sequence[int]) -> Tuple[np.ndarray, ...]:
        """The probability of each function, and that of each task."""
        x = _norm(self._table("words", pieces), self.w["words_norm"])
        for i in range(self.shared):
            x = self._layer("", i, x)
        return tuple(self._choose(line, x) for line in self.LINES)

    def _choose(self, line: str, x: np.ndarray) -> np.ndarray:
        for i in range(self.shared, self.layers):
            x = self._layer(line, i, x)
        return _softmax(self._table(f"{line}choice") @ _norm(x, self.w[f"{line}last_norm"]).mean(axis=0) + self.w[f"{line}choice_bias"])

    def _layer(self, line: str, i: int, x: np.ndarray) -> np.ndarray:
        n, size, name = len(x), x.shape[1] // HEADS, f"{line}{i}"
        angle = np.arange(n)[:, None] / THETA ** (np.arange(0, size, 2) / size)
        cos, sin = (np.tile(f(angle), 2).astype(np.float32) for f in (np.cos, np.sin))
        turn = lambda v: v * cos + np.concatenate([-v[..., size // 2:], v[..., :size // 2]], axis=-1) * sin

        h = _norm(x, self.w[f"{name}.attention_norm"]) if i else x
        q, k, v = (h @ self._table(f"{name}.qkv").T).reshape(n, 3, HEADS, size).transpose(1, 2, 0, 3)
        score = turn(q) @ turn(k).swapaxes(-1, -2) / math.sqrt(size)
        if i % 3:                                           # two layers out of three look at the neighbours only
            score = np.where(np.abs(np.arange(n)[:, None] - np.arange(n)) <= WINDOW, score, -np.inf)
        x = x + (_softmax(score) @ v).transpose(1, 0, 2).reshape(n, -1) @ self._table(f"{name}.attention_out").T
        h, gate = np.split(_norm(x, self.w[f"{name}.mlp_norm"]) @ self._table(f"{name}.mlp_in").T, 2, axis=-1)
        return x + (0.5 * h * (1 + erf(h / math.sqrt(2))) * gate) @ self._table(f"{name}.mlp_out").T


def _norm(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    return (x - x.mean(axis=-1, keepdims=True)) / np.sqrt(x.var(axis=-1, keepdims=True) + 1e-5) * weight


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


Likely = List[Tuple[str, float]]


@lru_cache(maxsize=1)
def _load() -> Tuple[Pieces, Network, List[str], List[str]]:
    with np.load(FILE) as file:
        parts = {name: file[name] for name in file.files}
    tokens, functions, tasks = (parts.pop(name).tobytes().decode().split("\n") for name in ("tokens", "functions", "tasks"))
    return Pieces(tokens, parts.pop("merges")), Network(parts), functions, tasks


@lru_cache(maxsize=16)
def _read(question: str) -> Tuple[Likely, Likely]:
    pieces, network, *names = _load()
    if not pieces.can_read(question):
        return [], []
    return tuple([(names[i], float(likely[i])) for i in np.argsort(-likely)] for names, likely in zip(names, network(pieces(question))))


def read(question: str) -> Tuple[Likely, Likely]:
    """The functions that may answer the question, and what somebody may want to do in the program, the most likely
    first, with their probability. In the second list the functions and "other" stand next to the tasks of ``howto``.

    Both are empty for a question without words or in an alphabet it cannot read, and without the file of the network:
    the buttons of the page need none."""
    try:
        return _read(question)
    except Exception:
        logging.getLogger(__name__).exception("The network that reads the questions cannot be loaded")
        return [], []


def choose(question: str) -> Likely:
    """The functions that may answer the question."""
    return read(question)[0]


def tasks(question: str) -> Likely:
    """The tasks of ``howto`` that the question may be about, among the functions."""
    return read(question)[1]
