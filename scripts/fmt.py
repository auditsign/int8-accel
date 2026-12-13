"""Number formatting for reported figures: always floor, never round up (CLAUDE.md)."""
import math


def fl(x, d=1):
    """Floor to d decimals (never rounds up)."""
    q = 10 ** d
    return f"{math.floor(x * q + 1e-9) / q:.{d}f}"
