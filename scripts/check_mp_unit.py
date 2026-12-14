"""MP2 acceptance check: the exhaustive lane-multiplier dumps of tb/unit/tb_pe_mul_mp.sv against
ml/mp/int_mp lane semantics (MIXPREC_PLAN.md section 2.1).

For each variant (MUX, BRICK) and each prec: all 65,536 byte pairs (a, b); expected product is
int_mp.lane_dot of the one-byte vectors (P8 signed x signed; P4 two u4 x s4 lanes; P2 four
u2 x s2 lanes), and 0 for the reserved prec 11. Writes results/mp_unit.json.
"""
import json
import sys

import numpy as np

from ml.mp import int_mp

U = "build/unit"
VARIANTS = {"MUX": "pe_mul_mp_mux.out", "BRICK": "pe_mul_mp_brick.out"}


def expected():
    a = np.repeat(np.arange(256, dtype=np.int64), 256)[:, None]
    b = np.tile(np.arange(256, dtype=np.int64), 256)[:, None]
    exp = {pr: int_mp.lane_dot(a, b, bits) for bits, pr in int_mp.PREC.items()}
    exp[3] = np.zeros(65536, dtype=np.int64)
    return exp


def main():
    exp = expected()
    res, ok = {}, True
    for name, fn in VARIANTS.items():
        with open(f"{U}/{fn}") as f:
            v = np.array([int(x, 16) for x in f.read().split()], dtype=np.int64)
        v = np.where(v >= 1 << 15, v - (1 << 16), v)             # 16-bit two's complement
        r = {"pairs_per_mode": 65536}
        if len(v) != 4 * 65536:
            r["error"] = f"{len(v)} products dumped, expected {4 * 65536}"
            ok = False
        else:
            for bits, pr in list(int_mp.PREC.items()) + [(None, 3)]:
                bad = int((v[pr * 65536:(pr + 1) * 65536] != exp[pr]).sum())
                r[f"P{bits}" if bits else "reserved_11"] = {"mismatches": bad}
                ok &= bad == 0
        res[name] = r
    out = {"variants": res, "pass": bool(ok)}
    with open("results/mp_unit.json", "w") as f:
        json.dump(out, f, indent=1)
    print("mp-unit: " + "; ".join(
        f"{n} " + ", ".join(f"{k} {v['mismatches']}" for k, v in r.items() if isinstance(v, dict))
        for n, r in res.items()) + f" mismatches of 65,536 each -> {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
