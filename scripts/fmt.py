"""Number formatting for reported figures: round half up to the digits shown.

Rounding works on the value's shortest decimal form (what results/*.json stores), not on its binary
float, so 65.785 shows as 65.79 and 453,403.5 as 453,404. Half up applies alike to favourable and
unfavourable figures (errors, accuracy drops), so it is not optimistic (owner decision, DECISIONS.md).
"""
from decimal import Decimal, ROUND_HALF_UP


def _dec(x):
    # repr() gives the shortest decimal string that round-trips the float (the JSON value)
    return Decimal(x) if isinstance(x, int) else Decimal(repr(float(x)))


def rnd(x, d=1, scale=1):
    """x * scale, rounded half up to d decimals."""
    return f"{(_dec(x) * scale).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP):f}"


def pct(x, d=1):
    """A fraction shown as a percentage, rounded half up to d decimals."""
    return rnd(x, d, 100) + "%"


def num(x):
    """Rounded half up to an integer, with thousands separators."""
    return f"{int(_dec(x).quantize(Decimal(1), rounding=ROUND_HALF_UP)):,}"
