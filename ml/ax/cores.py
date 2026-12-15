"""Approximate signed 8 x 8 multipliers (APPROX_PLAN.md section 2.2): Python models and tables.

Written from docs/ax/cores.md (the fixed-point specification shared with the RTL), not from the
RTL. Every function is vectorised NumPy int64 over arrays of unsigned operands 0..255.

Public API:
    NAMES                      the AXM values, in code order (EXACT = 0 ... DRUM_RC = 8)
    AXM_CODE[name]             the integer AXM parameter of the RTL
    FIXED                      the 8 fixed multipliers (every name except DRUM_RC)
    CONTROLS                   EXACT_SM, TRUNC0: exact area controls through the wrapper (AXM 9, 10)
    AXK_K, K_AXK               MODE[7:6] code -> k and back (00 -> 8, 01 -> 5, 10 -> 4, 11 -> 3)
    RC_KS                      DRUM_RC's k settings (8, 5, 4, 3)
    trunc_comp(t)              TRUNCt's compensation constant C_t
    core(name, x, y, k=None)   unsigned core magnitude (DRUM_RC needs k); the core alone
    table(name, k=None)        256 x 256 signed product table, T[a + 128, b + 128] = p(a, b): the
                               sign-magnitude wrapper around the core, with the zero rule (an
                               operand 0 gives 0; docs/ax/cores.md section 1)
    rc_name(k)                 the fixed multiplier DRUM_RC equals at setting k (EXACT for k = 8)
    table_for(name, axk=0)     table of a multiplier at an AXK code (AXK only matters for DRUM_RC)
    to_hex_lines(T)            RTL export: one 16-bit hex word per pair, index (a & 255) * 256 + (b & 255)
"""
from fractions import Fraction
from functools import lru_cache

import numpy as np

I64 = np.int64
NAMES = ("EXACT", "TRUNC4", "TRUNC6", "TRUNC8", "MITCHELL", "DRUM3", "DRUM4", "DRUM5", "DRUM_RC")
AXM_CODE = {n: i for i, n in enumerate(NAMES)}
FIXED = NAMES[:-1]
# Exact area controls (PE synthesis only; accel_top accepts 0..8): the sign-magnitude wrapper around
# an exact unsigned multiply, and TRUNC's partial-product array with t = 0 and no compensation.
CONTROLS = ("EXACT_SM", "TRUNC0")
AXM_CODE.update({"EXACT_SM": 9, "TRUNC0": 10})
AXK_K = {0: 8, 1: 5, 2: 4, 3: 3}
K_AXK = {k: c for c, k in AXK_K.items()}
RC_KS = (8, 5, 4, 3)
SIGNED = np.arange(-128, 128, dtype=I64)


def trunc_comp(t):
    """C_t = round(E_t), E_t = expected value of the partial-product bits in columns 0..t-1 for x, y
    uniform and independent over 0..255 (each partial-product bit is 1 with probability 1/4)."""
    e = sum(Fraction(1 << (i + j), 4) for i in range(8) for j in range(8) if i + j < t)
    return int(e + Fraction(1, 2)) if e.denominator != 2 else None   # no ties occur (asserted below)


assert all(trunc_comp(t) is not None for t in (4, 6, 8))


def bit_length(x):
    """Position of the leading one + 1 (0 for 0), elementwise for x in 0..255."""
    x = np.asarray(x, dtype=I64)
    w = np.zeros_like(x)
    for b in range(8):
        w = np.where((x >> b) & 1 == 1, b + 1, w)
    return w


def u_trunc(x, y, t):
    """TRUNCt: partial products in columns >= t, plus C_t."""
    x, y = np.asarray(x, dtype=I64), np.asarray(y, dtype=I64)
    p = np.zeros(np.broadcast(x, y).shape, dtype=I64)
    for i in range(8):
        for j in range(8):
            if i + j >= t:
                p += ((x >> i) & 1) * ((y >> j) & 1) << (i + j)
    return p + trunc_comp(t)


def u_mitchell(x, y):
    """MITCHELL with 7-bit mantissa fractions (docs/ax/cores.md section 2)."""
    x, y = np.broadcast_arrays(np.asarray(x, dtype=I64), np.asarray(y, dtype=I64))
    k1, k2 = bit_length(x) - 1, bit_length(y) - 1
    zero = (x == 0) | (y == 0)
    k1c, k2c = np.maximum(k1, 0), np.maximum(k2, 0)
    f1 = (x - (I64(1) << k1c)) << (7 - k1c)
    f2 = (y - (I64(1) << k2c)) << (7 - k2c)
    s = f1 + f2
    mant = 128 + (s & 127)
    e = k1c + k2c + (s >> 7)
    p = (mant << e) >> 7
    return np.where(zero, 0, p)


def drum_operand(x, k):
    """DRUMk's conditioned operand x' = ((x >> t) | 1) << t with t = max(w - k, 0); x' = x if w <= k."""
    x = np.asarray(x, dtype=I64)
    w = bit_length(x)
    t = np.maximum(w - k, 0)
    return np.where(w > k, ((x >> t) | 1) << t, x)


def u_drum(x, y, k):
    return drum_operand(x, k) * drum_operand(y, k)


def core(name, x, y, k=None):
    """Unsigned core magnitude for operands 0..255."""
    if name in ("EXACT", "EXACT_SM"):
        return np.asarray(x, dtype=I64) * np.asarray(y, dtype=I64)
    if name.startswith("TRUNC"):
        return u_trunc(x, y, int(name[5:]))
    if name == "MITCHELL":
        return u_mitchell(x, y)
    if name == "DRUM_RC":
        assert k in RC_KS, "DRUM_RC needs k in (8, 5, 4, 3)"
        return u_drum(x, y, k)            # k = 8: every operand has w <= 8, so x' = x (exact)
    if name.startswith("DRUM"):
        return u_drum(x, y, int(name[4:]))
    raise ValueError(f"unknown multiplier {name}")


def rc_name(k):
    return "EXACT" if k == 8 else f"DRUM{k}"


@lru_cache(maxsize=None)
def _table(name, k):
    a = SIGNED[:, None]
    b = SIGNED[None, :]
    if name == "EXACT":
        return a * b
    mag = np.where((a == 0) | (b == 0), 0, core(name, np.abs(a), np.abs(b), k))   # zero rule
    assert mag.max() < (1 << 15), f"{name}: magnitude exceeds 15 bits"
    s = (a < 0) ^ (b < 0)
    return np.where(s, -mag, mag)


def table(name, k=None):
    """256 x 256 signed product table T[a + 128, b + 128] (int64). Read-only (cached)."""
    t = _table(name, k)
    t.flags.writeable = False
    return t


def table_for(name, axk=0):
    """Table of multiplier `name` with MODE[7:6] = axk (ignored unless name is DRUM_RC)."""
    return table(name, AXK_K[axk]) if name == "DRUM_RC" else table(name)


def to_hex_lines(T):
    """RTL export of a signed table: 65,536 lines of 4 hex digits (16-bit two's complement), line
    (a & 255) * 256 + (b & 255) holds p(a, b) - the order in which a testbench enumerates the raw
    operand bytes 0..255."""
    idx = (np.arange(256) ^ 128)          # raw byte value u -> row of the signed table (u as int8 + 128)
    U = np.asarray(T)[idx][:, idx]        # U[ua, ub] = p(int8(ua), int8(ub))
    return [f"{int(v) & 0xFFFF:04x}" for v in U.reshape(-1)]
