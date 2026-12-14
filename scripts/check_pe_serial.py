"""Check the bit-serial PE dump (tb/unit/tb_pe_serial.sv, stretch goal S2).

Every single product (all a x all b-bit weights per mode) and every random dot product must equal
sum(a_k * w_k) with a signed INT8 in P8 / unsigned b-bit in P4, P2 and w signed b-bit (the lane
semantics of ml/mp/int_mp: a_range, w_range), with the PE's drain inputs idle. The drain checks
(a column of R chained PEs, one dot product per row) must deliver the rows in order at the top of
the column, then zeros: through shift (EN_DBUF = 0, 'A' lines) and through the drain shadow while
the next tile computes (EN_DBUF = 1, 'B' lines). Every count is fixed, so a missing or short dump
fails. Writes results/mp_pe_serial.json.
"""
import json

from ml.mp import int_mp

DUMP = "build/unit/pe_serial.out"
OUT = "results/mp_pe_serial.json"
R = 4                 # column height (tb localparam R)
CD = 500              # drain tiles per mode and drain kind (tb localparam CD)
DOTS = 3000


def sint(v, bits):
    return v - (1 << bits) if v >= 1 << (bits - 1) else v


def sval(tok, bits):
    """A dumped result token as a signed value; x / z (not digits) gives None: a mismatch, not a crash."""
    return sint(int(tok), bits) if tok.isdigit() else None


def dot(b, pairs):
    exp = 0
    lo, hi = int_mp.a_range(b)
    wlo, whi = int_mp.w_range(b)
    for a, w in pairs:
        av = sint(a, 8) if b == 8 else a
        wv = sint(w, b)
        assert lo <= av <= hi and wlo <= wv <= whi
        exp += av * wv
    return exp


def main():
    res = {b: {"products": 0, "product_mismatches": 0, "dots": 0, "dot_mismatches": 0,
               "drain_shift_tiles": 0, "drain_shift_mismatches": 0,
               "drain_shadow_tiles": 0, "drain_shadow_mismatches": 0} for b in int_mp.BITS}
    with open(DUMP) as f:
        for ln in f:
            t = ln.split()
            kind, b = t[0], int(t[1])
            r = res[b]
            if kind == "P":
                exp = dot(b, [(int(t[2]), int(t[3]))])
                r["products"] += 1
                r["product_mismatches"] += sval(t[4], 32) != exp
            elif kind == "D":
                n = int(t[2])
                exp = dot(b, [(int(t[3 + 2 * i]), int(t[4 + 2 * i])) for i in range(n)])
                r["dots"] += 1
                r["dot_mismatches"] += sval(t[3 + 2 * n], 32) != exp
            elif kind in ("A", "B"):
                n = int(t[2])
                v = t[3:]
                exp = [dot(b, [(int(v[2 * (row * n + i)]), int(v[2 * (row * n + i) + 1])) for i in range(n)])
                       for row in range(R)]
                out = [sval(x, 32) for x in v[2 * R * n:]]
                want = exp + [0] * R if kind == "A" else exp + [0]
                key = "drain_shift" if kind == "A" else "drain_shadow"
                r[key + "_tiles"] += 1
                r[key + "_mismatches"] += (out != want)
            else:
                raise SystemExit(f"pe-serial: unknown dump line {ln.strip()[:40]!r}")
    ok = all(r["products"] == (256 if b == 8 else 1 << b) * (1 << b) and r["dots"] == DOTS
             and r["drain_shift_tiles"] == CD and r["drain_shadow_tiles"] == CD
             and r["product_mismatches"] == 0 and r["dot_mismatches"] == 0
             and r["drain_shift_mismatches"] == 0 and r["drain_shadow_mismatches"] == 0
             for b, r in res.items())
    out = {"pass": ok, "drain_column_rows": R,
           "modes": {f"P{b}": r for b, r in res.items()}}
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print("pe-serial: " + ", ".join(
        f"P{b} {r['products']} products / {r['dots']} dots / {r['drain_shift_tiles']} + "
        f"{r['drain_shadow_tiles']} drain tiles, "
        f"{sum(v for k, v in r.items() if k.endswith('mismatches'))} mismatches"
        for b, r in res.items()) + f" -> {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
