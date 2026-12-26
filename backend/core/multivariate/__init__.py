"""
The methods of the Multivariate page: tables of numbers in, results out.

Nothing in here knows a session. A row is a spectrum and a column a feature; which pixel
a row belongs to is kept in ``feature_builder.FeatureMatrix``.
"""

import threading

# Held while a library is imported in a function: two threads that load parts of scikit-learn for the first time at
# the same moment can both fail with an ImportError.
LIBRARIES = threading.RLock()


class MvaError(ValueError):
    """Something the user can change. The message is a sentence for the screen."""


def percent(share: float, digits: int = 3) -> str:
    """"100 %" is only said when it is all of it."""
    text = f"{100 * share:z.{digits}g}"
    return f"{100 - 10 ** (2 - digits) if text == '100' and share < 1 - 1e-9 else text} %"


def check_range(value: float, low: float, high: float, what: str) -> None:
    """Before a library fails on the number with words of its own, or never ends."""
    if not low <= value <= high:
        allowed = f"can be from {low:.6g} to {high:.6g}" if high > low else f"has to be {low:.6g}"
        raise MvaError(f"{what} {allowed}.")
