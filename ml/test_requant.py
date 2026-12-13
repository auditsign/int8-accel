"""Self-test of int_ref.requant against an independent Python-integer formulation.

The independent form computes y = floor((acc + b_q) * m / 2^sh + 1/2) with exact Fractions
(no shifts, no int64), then clamps. 100,000 random vectors plus directed extremes: acc near
+-2^31, sh = 0 and sh = 47, the full 16-bit m range, and exact negative and positive ties.

gen_vectors() is also used by the Phase 3 PPU unit test (scripts/gen_unit_vectors.py).
"""
import math
import sys
from fractions import Fraction

import numpy as np

from ml import int_ref

N_RANDOM = 100_000


def requant_independent(acc, b_q, m, sh, lo, hi):
    v = (int(acc) + int(b_q)) * int(m)
    y = v if sh == 0 else math.floor(Fraction(v, 1 << int(sh)) + Fraction(1, 2))
    return min(max(y, lo), hi)


def gen_vectors(n=N_RANDOM, seed=12345):
    """Requantisation test vectors: dict of int64 arrays acc, b_q, m, sh, relu (0/1)."""
    rng = np.random.default_rng(seed)
    I32 = 1 << 31
    k = n // 4
    acc = np.concatenate([
        rng.integers(-I32, I32, k),                         # full INT32 range
        rng.integers(-(1 << 20), 1 << 20, k),               # realistic accumulators
        rng.integers(-I32, -I32 + 4096, k // 2),            # near -2^31
        rng.integers(I32 - 4096, I32, k // 2),              # near +2^31 - 1
        rng.integers(-300, 300, n - 3 * k),                 # tiny values (rounding region)
    ])
    b_q = np.where(rng.random(n) < 0.5, rng.integers(-I32, I32, n), rng.integers(-5000, 5000, n))
    m = np.where(rng.random(n) < 0.7, rng.integers(1 << 14, 1 << 15, n), rng.integers(0, 1 << 16, n))
    sh = rng.integers(0, 48, n)
    sh[rng.random(n) < 0.05] = 0
    sh[rng.random(n) < 0.05] = 47
    relu = rng.integers(0, 2, n)

    # Directed: exact ties. With m = 2^14 and s = acc + b_q = odd * 2^(sh-15), s*m = odd * 2^(sh-1).
    # acc and b_q are each INT32, so s is split between them and kept below 2^32 in magnitude.
    d = []
    for s_sh in range(15, 45):
        for odd in (-7, -5, -3, -1, 1, 3, 5, 7):
            s = odd * (1 << (s_sh - 15))
            for r in (0, 1):
                d.append((s // 2, s - s // 2, 1 << 14, s_sh, r))
    # Ties at the largest shift: m = 2^15 (still a legal 16-bit field) and s = +-2^31.
    for s, (a, b) in ((1 << 31, (1 << 30, 1 << 30)), (-(1 << 31), (-(1 << 31), 0))):
        for r in (0, 1):
            d.append((a, b, 1 << 15, 47, r))   # s*m = +-2^46 = 2^(sh-1): exact tie at sh = 47
    # Directed: extremes of every field.
    for a in (-I32, -I32 + 1, -1, 0, 1, I32 - 2, I32 - 1):
        for b in (-I32, -1, 0, 1, I32 - 1):
            for mm in (0, 1, (1 << 14), (1 << 15) - 1, (1 << 16) - 1):
                for s in (0, 1, 14, 31, 46, 47):
                    for r in (0, 1):
                        d.append((a, b, mm, s, r))
    d = np.array(d, dtype=np.int64)
    out = dict(acc=np.concatenate([acc, d[:, 0]]), b_q=np.concatenate([b_q, d[:, 1]]),
               m=np.concatenate([m, d[:, 2]]), sh=np.concatenate([sh, d[:, 3]]),
               relu=np.concatenate([relu, d[:, 4]]))
    return {k: v.astype(np.int64) for k, v in out.items()}


def main():
    v = gen_vectors()
    n = len(v["acc"])
    lo = np.where(v["relu"] == 1, 0, -128)
    got = int_ref.requant(v["acc"], v["b_q"], v["m"], v["sh"], lo, 127)
    bad = 0
    for i in range(n):
        exp = requant_independent(v["acc"][i], v["b_q"][i], v["m"][i], v["sh"][i], int(lo[i]), 127)
        if exp != got[i]:
            bad += 1
            if bad <= 5:
                print(f"  mismatch {i}: acc={v['acc'][i]} b={v['b_q'][i]} m={v['m'][i]} sh={v['sh'][i]} "
                      f"lo={lo[i]}: int_ref {got[i]} vs {exp}")
    # Unclamped check too, so the rounding itself is exercised for every vector.
    big = 1 << 62
    got_u = int_ref.requant(v["acc"], v["b_q"], v["m"], v["sh"], -big, big)
    for i in range(n):
        exp = requant_independent(v["acc"][i], v["b_q"][i], v["m"][i], v["sh"][i], -big, big)
        if exp != got_u[i]:
            bad += 1
            if bad <= 10:
                print(f"  unclamped mismatch {i}: {got_u[i]} vs {exp}")
    print(f"requant self-test: {n} vectors (clamped and unclamped), {bad} mismatches -> "
          f"{'PASS' if bad == 0 else 'FAIL'}")
    sys.exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
