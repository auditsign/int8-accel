"""Check the bit-serial PE dump (tb/unit/tb_pe_serial.sv, stretch goal S2).

Every single product (all a x all b-bit weights per mode) and every random dot product must equal
sum(a_k * w_k) with a signed INT8 in P8 / unsigned b-bit in P4, P2 and w signed b-bit (the lane
semantics of ml/mp/int_mp: a_range, w_range). Writes results/mp_pe_serial.json.
"""
import json

from ml.mp import int_mp

DUMP = "build/unit/pe_serial.out"
OUT = "results/mp_pe_serial.json"


def sval(v, bits):
    return v - (1 << bits) if v >= 1 << (bits - 1) else v


def main():
    res = {b: {"products": 0, "product_mismatches": 0, "dots": 0, "dot_mismatches": 0} for b in int_mp.BITS}
    with open(DUMP) as f:
        for ln in f:
            t = ln.split()
            b = int(t[1])
            if t[0] == "P":
                pairs, acc, key = [(int(t[2]), int(t[3]))], int(t[4]), "product"
            else:
                n = int(t[2])
                pairs = [(int(t[3 + 2 * i]), int(t[4 + 2 * i])) for i in range(n)]
                acc, key = int(t[3 + 2 * n]), "dot"
            exp = 0
            for a, w in pairs:
                av = sval(a, 8) if b == 8 else a
                wv = sval(w, b)
                lo, hi = int_mp.a_range(b)
                wlo, whi = int_mp.w_range(b)
                assert lo <= av <= hi and wlo <= wv <= whi
                exp += av * wv
            res[b][key + "s"] += 1
            res[b][key + "_mismatches"] += sval(acc, 32) != exp
    ok = all(r["products"] == (256 if b == 8 else 1 << b) * (1 << b) and r["dots"] == 3000
             and r["product_mismatches"] == 0 and r["dot_mismatches"] == 0 for b, r in res.items())
    out = {"pass": ok, "modes": {f"P{b}": r for b, r in res.items()}}
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print("pe-serial: " + ", ".join(f"P{b} {r['products']} products / {r['dots']} dot products, "
                                     f"{r['product_mismatches'] + r['dot_mismatches']} mismatches"
                                     for b, r in res.items()) + f" -> {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
