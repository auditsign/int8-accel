"""Self-test of ml/ax/cores.py (APPROX_PLAN.md AX1 step 2).

1. Every product table is compared, on all 65,536 signed pairs, with a second implementation
   written here per pair in plain Python integers and in a different form from cores.py:
     TRUNCt   - the dropped partial-product bits are summed and subtracted from x * y; C_t from the
                closed form (1/4) sum_{c<t} (c + 1) 2^c
     MITCHELL - the plan's formula with exact fractions: floor(2^(k1+k2) (1 + x1 + x2)) or
                floor(2^(k1+k2+1) (x1 + x2))
     DRUMk    - on the binary string of the operand: keep the first k digits, set the last kept
                digit to 1, refill with zeros
     DRUM_RC  - the masking form (x AND NOT (2^t - 1)) OR 2^t of docs/ax/cores.md
2. The hand-worked examples table of docs/ax/cores.md is parsed and every row checked against both.
3. Properties: every table's zero row and column are 0 (the array relies on it); magnitudes < 2^15; DRUM_RC at k = 5, 4, 3 equals DRUM5, DRUM4, DRUM3 and at k = 8
   equals EXACT; MITCHELL never overestimates (all 8-bit unsigned pairs) and is exact when both
   operands are powers of two; DRUMk is exact when both operands have at most k bits; C_t = 12, 80,
   448; the RTL hex export round-trips.
Writes build/ax/test_cores.json (read by ml/ax/errors.py into results/ax_errors.json); exit 1 on
any failure.
"""
import json
import math
import os
import re
import sys
from fractions import Fraction

import numpy as np

from ml.ax import cores

DOC = "docs/ax/cores.md"
OUT = "build/ax/test_cores.json"


# ---------------------------------------------------------------- independent per-pair models
def ref_comp(t):
    return round(Fraction(sum((c + 1) * 2 ** c for c in range(t)), 4))


def ref_trunc(x, y, t):
    dropped = 0
    for i in range(8):
        for j in range(8):
            if i + j < t and (x >> i) & 1 and (y >> j) & 1:
                dropped += 2 ** (i + j)
    return x * y - dropped + ref_comp(t)


def ref_mitchell(x, y):
    if x == 0 or y == 0:
        return 0
    k1, k2 = x.bit_length() - 1, y.bit_length() - 1
    x1, x2 = Fraction(x - 2 ** k1, 2 ** k1), Fraction(y - 2 ** k2, 2 ** k2)
    if x1 + x2 < 1:
        return math.floor(2 ** (k1 + k2) * (1 + x1 + x2))
    return math.floor(2 ** (k1 + k2 + 1) * (x1 + x2))


def ref_drum_operand(x, k):
    s = bin(x)[2:] if x else ""
    if len(s) <= k:
        return x
    kept = s[:k - 1] + "1"
    return int(kept + "0" * (len(s) - k), 2)


def ref_drum(x, y, k):
    return ref_drum_operand(x, k) * ref_drum_operand(y, k)


def ref_rc_operand(x, k):
    w = x.bit_length()
    if w <= k:
        return x
    t = w - k
    return (x & ~((1 << t) - 1)) | (1 << t)


def ref_core(name, x, y, k=None):
    if name == "EXACT":
        return x * y
    if name.startswith("TRUNC"):
        return ref_trunc(x, y, int(name[5:]))
    if name == "MITCHELL":
        return ref_mitchell(x, y)
    if name == "DRUM_RC":
        return ref_rc_operand(x, k) * ref_rc_operand(y, k)
    return ref_drum(x, y, int(name[4:]))


def ref_signed(name, a, b, k=None):
    if name == "EXACT" or a == 0 or b == 0:       # zero rule: an operand 0 gives 0
        return a * b
    mag = ref_core(name, abs(a), abs(b), k)
    neg = (a < 0) != (b < 0)
    return -mag if neg and mag else mag


# ---------------------------------------------------------------- checks
def variants():
    for n in cores.FIXED:
        yield n, None
    for k in cores.RC_KS:
        yield "DRUM_RC", k


def check_tables():
    out = {}
    for name, k in variants():
        T = cores.table(name, k)
        bad = 0
        for a in range(-128, 128):
            for b in range(-128, 128):
                if int(T[a + 128, b + 128]) != ref_signed(name, a, b, k):
                    bad += 1
        label = name if k is None else f"DRUM_RC_k{k}"
        out[label] = {"pairs": 65536, "mismatches": bad, "max_abs": int(np.abs(T).max())}
    return out


def doc_examples():
    txt = open(DOC).read()
    body = txt[txt.index("<!-- BEGIN:examples -->"):txt.index("<!-- END:examples -->")]
    rows = []
    for ln in body.splitlines():
        m = re.match(r"^\|\s*(\w+)(?:\s+k=(\d))?\s*\|\s*(-?\d+)\s*\|\s*(-?\d+)\s*\|\s*(-?\d+)\s*\|", ln)
        if m:
            rows.append((m.group(1), int(m.group(2)) if m.group(2) else None,
                         int(m.group(3)), int(m.group(4)), int(m.group(5))))
    return rows


def check_examples():
    res = []
    for name, k, a, b, p in doc_examples():
        model = int(cores.table(name, k)[a + 128, b + 128])
        ref = ref_signed(name, a, b, k)
        res.append({"core": name if k is None else f"{name} k={k}", "a": a, "b": b, "doc": p,
                    "model": model, "independent": ref, "pass": model == p == ref})
    return res


def check_properties():
    p = {}
    x = np.arange(256)[:, None]
    y = np.arange(256)[None, :]
    p["c_t"] = {t: cores.trunc_comp(t) for t in (4, 6, 8)}
    p["c_t_ok"] = p["c_t"] == {4: 12, 6: 80, 8: 448} and all(cores.trunc_comp(t) == ref_comp(t) for t in (4, 6, 8))
    p["zero_row_and_column"] = all(not cores.table(n, k)[128, :].any() and not cores.table(n, k)[:, 128].any()
                                   for n, k in variants())
    p["magnitude_below_2^15"] = all(int(np.abs(cores.table(n, k)).max()) < (1 << 15)
                                    for n, k in variants() if n != "EXACT")
    p["rc_equals_fixed"] = all(np.array_equal(cores.table("DRUM_RC", k), cores.table(cores.rc_name(k)))
                               for k in cores.RC_KS)
    mit = cores.core("MITCHELL", x, y)
    p["mitchell_never_over_u8"] = bool((mit <= x * y).all())
    pw = np.array([0] + [1 << i for i in range(8)])
    p["mitchell_exact_powers_of_2"] = bool((cores.core("MITCHELL", pw[:, None], pw[None, :]) ==
                                            pw[:, None] * pw[None, :]).all())
    p["mitchell_u8_fits_16_bits"] = int(mit.max()) < (1 << 16)
    p["drum_exact_below_k_bits"] = all(
        bool((cores.core(f"DRUM{k}", x[: 1 << k], y[:, : 1 << k]) == x[: 1 << k] * y[:, : 1 << k]).all())
        for k in (3, 4, 5))
    ok_hex = True
    for name, k in variants():
        lines = cores.to_hex_lines(cores.table(name, k))
        for ua in (0, 1, 127, 128, 200, 255):
            for ub in (0, 3, 128, 255):
                v = int(lines[ua * 256 + ub], 16)
                v = v - 65536 if v >= 32768 else v
                ok_hex &= v == ref_signed(name, ua - 256 if ua > 127 else ua, ub - 256 if ub > 127 else ub, k)
    p["hex_export_roundtrip"] = bool(ok_hex)
    p["pass"] = all(v for kk, v in p.items() if kk not in ("c_t",))
    return p


def main():
    tables = check_tables()
    ex = check_examples()
    props = check_properties()
    ok = all(t["mismatches"] == 0 for t in tables.values()) and len(ex) >= 10 and \
        all(e["pass"] for e in ex) and props["pass"]
    res = {"tables": tables, "doc_examples": ex, "properties": props, "pass": bool(ok)}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    print(f"ax test_cores: {sum(t['mismatches'] == 0 for t in tables.values())}/{len(tables)} tables match the "
          f"independent per-pair model on 65,536 pairs; {sum(e['pass'] for e in ex)}/{len(ex)} hand-worked examples; "
          f"properties {'ok' if props['pass'] else 'FAILED ' + str(props)} -> {'PASS' if ok else 'FAIL'}")
    if not ok:
        bad = [e for e in ex if not e["pass"]]
        print("  failing examples:", bad[:5], " table mismatches:",
              {k: v["mismatches"] for k, v in tables.items() if v["mismatches"]})
        sys.exit(1)


if __name__ == "__main__":
    main()
