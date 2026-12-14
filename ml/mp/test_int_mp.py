"""MP1 checks of the mixed-precision golden model (MIXPREC_PLAN.md MP1 items 2 and 4).

1. Cross-check: int_mp with cfg (8, 8, 8) on Project B's export gives logits identical to
   int_ref.run_network on all 10,000 test images. Also: quant_mp.build with cfg (8, 8, 8) on the
   FP32 network reproduces Project B's quantize.build arrays exactly (same scheme at 8 bits).
2. Self-test: per mode, 100,000 random packed lane vectors (random length 1..32 bytes, random
   logical K, padding lanes 0). int_mp.pack/unpack/lane_dot are checked against an independent
   formulation in plain Python integers: each lane is cut out of its byte with shifts and masks
   and sign-extended arithmetically, then multiplied and summed. Also checks pack(unpack(x)) == x.
Writes results/mp_golden.json.
"""
import json
import random

import numpy as np

from ml import int_ref, quantize
from ml.data import mnist
from ml.model import load_fp32
from ml.mp import int_mp, quant_mp

NPZ_B = "build/export/mnist_int8.npz"
VECTORS = 100_000


def py_lane(byte, j, b, signed):
    """Lane j of one byte, in plain Python integers (independent of int_mp)."""
    if b == 8:
        v = byte & 0xFF
        return v - 256 if (signed and v > 127) else v
    v = (byte >> (j * b)) & ((1 << b) - 1)
    return v - (1 << b) if (signed and v >= (1 << (b - 1))) else v


def py_dot(a_bytes, w_bytes, b):
    p = int_mp.PAIRS[b]
    return sum(py_lane(x, j, b, b == 8) * py_lane(y, j, b, True)
               for x, y in zip(a_bytes, w_bytes) for j in range(p))


def self_test(b, rng):
    p = int_mp.PAIRS[b]
    alo, ahi = int_mp.a_range(b)
    wlo, whi = int_mp.w_range(b)
    bad = 0
    lengths = [rng.randint(1, 32) for _ in range(VECTORS)]
    for L in sorted(set(lengths)):
        n = lengths.count(L)
        K = np.array([rng.randint((L - 1) * p + 1, L * p) for _ in range(n)])
        A = np.zeros((n, L * p), np.int64)
        W = np.zeros((n, L * p), np.int64)
        for i in range(n):          # logical values; lanes past K stay 0 (padding)
            A[i, :K[i]] = [rng.randint(alo, ahi) for _ in range(K[i])]
            W[i, :K[i]] = [rng.randint(wlo, whi) for _ in range(K[i])]
        Ap, Wp = int_mp.pack(A, b, -1), int_mp.pack(W, b, -1)
        got = int_mp.lane_dot(Ap, Wp, b)
        assert np.array_equal(int_mp.unpack(Ap, b, L * p, -1, signed=(b == 8)), A)
        assert np.array_equal(int_mp.unpack(Wp, b, L * p, -1, signed=True), W)
        assert np.array_equal(int_mp.pack(int_mp.unpack(Wp, b, L * p, -1, True), b, -1), Wp)
        for i in range(n):
            ref = py_dot([int(v) for v in Ap[i]], [int(v) for v in Wp[i]], b)
            if ref != int(got[i]) or ref != int((A[i] * W[i]).sum()):
                bad += 1
    return {"vectors": VECTORS, "mismatches": bad}


def main():
    te = mnist(False)
    x = te.data.numpy()
    ref = int_ref.run_network(NPZ_B, x)
    got = int_mp.run_network(NPZ_B, x, cfg=(8, 8, 8))
    cross = {"images": len(x), "identical": bool(np.array_equal(ref, got))}

    fp32 = load_fp32()
    a_b, _ = quantize.build(fp32, quantize.calibrate(fp32))
    a_m, _ = quant_mp.build(fp32, (8, 8, 8), quant_mp.calib_raw(fp32))
    same = all(np.array_equal(a_b[k], a_m[k]) for k in a_b if not k.endswith((".s_in", ".s_out", ".s_w")))
    scales = all(np.allclose(a_b[k], a_m[k], rtol=1e-12, equal_nan=True)
                 for k in a_b if k.endswith((".s_in", ".s_out", ".s_w")))
    cross["build_888_equals_project_b"] = bool(same and scales)

    rng = random.Random(2026)
    st = {f"P{b}": self_test(b, rng) for b in int_mp.BITS}
    ok = cross["identical"] and cross["build_888_equals_project_b"] and all(v["mismatches"] == 0 for v in st.values())
    res = {"cross_check": cross, "self_test": st, "pass": bool(ok)}
    with open("results/mp_golden.json", "w") as f:
        json.dump(res, f, indent=1)
    print(f"mp golden: cfg 8,8,8 == int_ref on {len(x)} images: {cross['identical']}; build(8,8,8) == "
          f"Project B: {cross['build_888_equals_project_b']}; self-test "
          + ", ".join(f"{k} {v['mismatches']} mismatches / {v['vectors']}" for k, v in st.items())
          + f" -> {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
