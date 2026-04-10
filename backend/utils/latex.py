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


def format_latex_for_plotly(text: Any) -> Any:
    """Convert LaTeX / LaTeX-like input to a Plotly-friendly HTML string.

    Rules:
      - ``_{abc}`` → ``<sub>abc</sub>``
      - ``_x`` (single char) → ``<sub>x</sub>``
      - ``^{abc}`` → ``<sup>abc</sup>``
      - ``^x`` (single char) → ``<sup>x</sup>``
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

    # Subscripts
    text = re.sub(r"_\{([^}]+)\}", r"<sub>\1</sub>", text)
    text = re.sub(r"_([A-Za-z0-9])", r"<sub>\1</sub>", text)

    # Superscripts
    text = re.sub(r"\^\{([^}]+)\}", r"<sup>\1</sup>", text)
    text = re.sub(r"\^([A-Za-z0-9\-+])", r"<sup>\1</sup>", text)

    # Greek letters
    for latex, unicode_char in _GREEK_LETTERS.items():
        text = text.replace(latex, unicode_char)

    return text
