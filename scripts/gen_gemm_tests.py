"""Random GEMM tests for one array size (PROJECT_B_PLAN.md Phase 4).

Each of M, N, K is drawn from {1, 2, 3, N_ARR-1, N_ARR, N_ARR+1, 2*N_ARR+3, random}, where
"random" is log-uniform up to the buffer limits (the whole GEMM must fit A, B, C and P). Data is
random INT8 over the full range. Per-channel parameters come from realistic ranges: b_q around
the accumulator's spread, m in [2^14, 2^15), and sh chosen from K so that most INT8 outputs are
not clamped (the clamped fraction is printed). Output mode (INT8 or RAW_INT32) and ReLU are
random, and so are the four buffer base addresses (they exercise the bank rotation).

Writes build/gemm_N<n>/tests.npz.
"""
import argparse
import math
import os

import numpy as np

from host.driver import MODE_RAW, MODE_RELU, WORDS, GemmSpec, c_stride, check_fit, words_per_row
from ml import int_ref


def draw_dim(rng, n_arr):
    opts = [1, 2, 3, n_arr - 1, n_arr, n_arr + 1, 2 * n_arr + 3, None]
    v = opts[rng.integers(0, len(opts))]
    if v is None:
        v = int(round(math.exp(rng.uniform(0, math.log(4096)))))
    return max(1, v)


def make_test(rng, n_arr, i):
    while True:
        M, N, K = draw_dim(rng, n_arr), draw_dim(rng, n_arr), draw_dim(rng, n_arr)
        mode = (MODE_RELU if rng.random() < 0.5 else 0) | (MODE_RAW if rng.random() < 0.25 else 0)
        probe = GemmSpec(A=np.zeros((M, K), np.int64), B=np.zeros((K, N), np.int64),
                         b_q=np.zeros(N), m=np.zeros(N), sh=np.zeros(N), mode=mode)
        try:
            check_fit(probe)
            break
        except ValueError:
            continue
    A = rng.integers(-128, 128, (M, K))
    B = rng.integers(-128, 128, (K, N))
    acc_std = 74.0 * 74.0 * math.sqrt(K)
    b_q = np.clip(np.rint(rng.normal(0, acc_std, N)), -(1 << 31), (1 << 31) - 1).astype(np.int64)
    m = rng.integers(1 << 14, 1 << 15, N)
    sh0 = int(round(math.log2(acc_std * 2 ** 14.5 / 40.0)))
    sh = np.clip(sh0 + rng.integers(-1, 2, N), 0, 47)
    bases = dict(
        a_base=int(rng.integers(0, WORDS["A"] - M * words_per_row(K) + 1)),
        b_base=int(rng.integers(0, WORDS["B"] - K * words_per_row(N) + 1)),
        c_base=int(rng.integers(0, WORDS["C"] - M * c_stride(N, mode) + 1)),
        p_base=int(rng.integers(0, WORDS["P"] - 2 * N + 1)),
    )
    return GemmSpec(A=A, B=B, b_q=b_q, m=m, sh=sh, mode=mode, tag=f"t{i}", **bases)


def expected(spec):
    acc = int_ref.gemm(spec.A, spec.B)
    if spec.mode & MODE_RAW:
        return int_ref.raw_out(acc, spec.b_q)
    lo = 0 if spec.mode & MODE_RELU else -128
    return int_ref.requant(acc, spec.b_q, spec.m, spec.sh, lo, 127)


def save_tests(path, specs):
    d = {"count": np.int64(len(specs))}
    for i, s in enumerate(specs):
        for k in ("A", "B", "b_q", "m", "sh"):
            d[f"t{i}_{k}"] = np.asarray(getattr(s, k), np.int64)
        d[f"t{i}_cfg"] = np.array([s.mode, s.a_base, s.b_base, s.c_base, s.p_base], np.int64)
    np.savez_compressed(path, **d)


def load_tests(path):
    z = np.load(path)
    specs = []
    for i in range(int(z["count"])):
        mode, ab, bb, cb, pb = (int(x) for x in z[f"t{i}_cfg"])
        specs.append(GemmSpec(A=z[f"t{i}_A"], B=z[f"t{i}_B"], b_q=z[f"t{i}_b_q"], m=z[f"t{i}_m"],
                              sh=z[f"t{i}_sh"], mode=mode, a_base=ab, b_base=bb, c_base=cb,
                              p_base=pb, tag=f"t{i}"))
    return specs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-arr", type=int, required=True)
    ap.add_argument("--count", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    rng = np.random.default_rng([args.seed, args.n_arr])
    specs = [make_test(rng, args.n_arr, i) for i in range(args.count)]
    out = f"build/gemm_N{args.n_arr}"
    os.makedirs(out, exist_ok=True)
    save_tests(f"{out}/tests.npz", specs)
    n8 = [s for s in specs if not s.mode & MODE_RAW]
    sat = zeros = total = 0
    for s in n8:
        e = expected(s)
        relu = bool(s.mode & MODE_RELU)
        sat += int((e == 127).sum()) + (0 if relu else int((e == -128).sum()))
        zeros += int((e == 0).sum()) if relu else 0
        total += e.size
    macs = sum(s.dims[0] * s.dims[1] * s.dims[2] for s in specs)
    print(f"gen_gemm_tests: {len(specs)} GEMMs for N_ARR={args.n_arr} ({len(n8)} INT8, "
          f"{len(specs) - len(n8)} RAW), {macs} MACs; INT8 outputs saturated "
          f"{100.0 * sat / max(total, 1):.1f}%, ReLU zeros {100.0 * zeros / max(total, 1):.1f}%")


if __name__ == "__main__":
    main()
