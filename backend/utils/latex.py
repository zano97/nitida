"""
LaTeX-to-HTML formatting for Plotly labels.

Ported verbatim from app.py:277-323. Uses HTML tags for subscripts/superscripts
and Unicode for Greek letters, which work more reliably in Plotly than LaTeX
math mode (which would require MathJax).
"""

import re
from typing import Any


_GREEK_LETTERS = {
    r"\alpha": "α", r"\beta": "β", r"\gamma": "γ", r"\delta": "δ",
    r"\epsilon": "ε", r"\zeta": "ζ", r"\eta": "η", r"\theta": "θ",
    r"\lambda": "λ", r"\mu": "μ", r"\nu": "ν", r"\pi": "π",
    r"\rho": "ρ", r"\sigma": "σ", r"\tau": "τ", r"\phi": "φ",
    r"\chi": "χ", r"\psi": "ψ", r"\omega": "ω",
    r"\Gamma": "Γ", r"\Delta": "Δ", r"\Theta": "Θ", r"\Lambda": "Λ",
    r"\Xi": "Ξ", r"\Pi": "Π", r"\Sigma": "Σ", r"\Phi": "Φ",
    r"\Psi": "Ψ", r"\Omega": "Ω",
}


# "MoS2_film", "D_band", "scan_10", "map2_5": a name with underscores, not a formula.
_FILE_NAME = re.compile(r"[^\W_]{2,}_[^\W\d_]|_[^\W\d_]{2,}|_\d\d|\d_\d")


def _subscripts(word: re.Match) -> str:
    text = word.group()
    return text if _FILE_NAME.search(text) else re.sub(r"_([^\W_])", r"<sub>\1</sub>", text)


def format_latex_for_plotly(text: Any) -> Any:
    """Convert LaTeX / LaTeX-like input to a Plotly-friendly HTML string.

    Rules:
      - ``_{abc}`` → ``<sub>abc</sub>``
      - ``_x`` (single char) → ``<sub>x</sub>``, but not in a file name (``MoS2_film``)
      - ``^{abc}`` → ``<sup>abc</sup>``
      - ``^x`` (single char) or a whole number (``cm^-1``) → ``<sup>x</sup>``
      - ``\\alpha``, ``\\Omega`` etc. → Unicode
      - Strings wrapped in ``$...$`` have the delimiters stripped first.

    Non-string input is returned unchanged.
    """
    if not text or not isinstance(text, str):
        return text

    # If already wrapped in $...$, extract content
    stripped = text.strip()
    if stripped.startswith("$") and stripped.endswith("$") and len(stripped) > 1:
        text = stripped[1:-1]

    # Superscripts first: a subscript may follow one (E^1_2g)
    text = re.sub(r"\^\{([^}]+)\}", r"<sup>\1</sup>", text)
    text = re.sub(r"\^([-+−]?\d+|[A-Za-z+−-])", r"<sup>\1</sup>", text)

    # Subscripts
    text = re.sub(r"_\{([^}]+)\}", r"<sub>\1</sub>", text)
    text = re.sub(r"\w+", _subscripts, text)

    # Greek letters
    for latex, unicode_char in _GREEK_LETTERS.items():
        text = text.replace(latex, unicode_char)

    return text
