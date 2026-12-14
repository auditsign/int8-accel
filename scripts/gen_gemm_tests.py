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


def make_test_mp(rng, n_arr, i, bits):
    """Project 1 random GEMM (MIXPREC_PLAN.md MP3) at lane width bits (8, 4, 2).

    Dimensions as make_test (so K is often not a multiple of the packing factor; K = 1 packs into
    a single byte with padding lanes). A and B are uniform over the lane ranges (A unsigned in P4/P2,
    B signed b-bit; P8 = INT8); in 30% of the tests a random 10% of A entries are set to A's maximum
    and 10% of B entries to B's minimum (-128 / -8 / -2). ReLU, RAW and OUT_PREC (0..3, including
    the reserved 11) are random and independent, so OUT_PREC != 0 also occurs without ReLU (range
    stays [-128, 127]) and in RAW mode (no clamp).

    The per-channel parameters come from this test's own accumulators: low-bit GEMMs have far
    smaller accumulators than INT8 ones and ceilings of 15 or 3, so Project B's fixed distribution
    would make almost every output 0 or saturated. Per channel n, b_q centres acc[:, n] (with ReLU
    about 30% of the sums end up negative), m is random in [2^14, 2^15) and sh makes one standard
    deviation of acc[:, n] map to about half the output range; sh is jittered by +-1.
    """
    from ml.mp import int_mp
    prec = int_mp.PREC[bits]
    while True:
        M, N, K = draw_dim(rng, n_arr), draw_dim(rng, n_arr), draw_dim(rng, n_arr)
        mode = (MODE_RELU if rng.random() < 0.5 else 0) | (MODE_RAW if rng.random() < 0.25 else 0)
        out_prec = int(rng.integers(0, 4))
        probe = GemmSpec(A=np.zeros((M, K), np.int64), B=np.zeros((K, N), np.int64),
                         b_q=np.zeros(N), m=np.zeros(N), sh=np.zeros(N), mode=mode, prec=prec)
        try:
            check_fit(probe)
            break
        except ValueError:
            continue
    alo, ahi = int_mp.a_range(bits)
    wlo, whi = int_mp.w_range(bits)
    A = rng.integers(alo, ahi + 1, (M, K))
    B = rng.integers(wlo, whi + 1, (K, N))
    if rng.random() < 0.3:
        A[rng.random((M, K)) < 0.1] = ahi
        B[rng.random((K, N)) < 0.1] = wlo
    acc = int_ref.gemm(A, B)
    relu = bool(mode & MODE_RELU)
    if mode & MODE_RAW:
        b_q = rng.integers(-(1 << 20), 1 << 20, N)
        m = np.zeros(N, np.int64)
        sh = np.zeros(N, np.int64)
    else:
        hi = int_mp.clamp_hi(out_prec) if relu else 127
        target = hi / 2.0 if relu else 48.0
        sd = acc.std(axis=0) + 1.0
        centre = np.median(acc, axis=0) - (0.5 * sd if relu else 0.0)
        b_q = np.rint(-centre + rng.normal(0, 0.25, N) * sd).astype(np.int64)
        m = rng.integers(1 << 14, 1 << 15, N)
        sh = np.rint(np.log2(sd * m / target)).astype(np.int64) + rng.integers(-1, 2, N)
        sh = np.clip(sh, 0, 47)
    ks = int_mp.k_steps(K, bits)
    bases = dict(
        a_base=int(rng.integers(0, WORDS["A"] - M * words_per_row(ks) + 1)),
        b_base=int(rng.integers(0, WORDS["B"] - ks * words_per_row(N) + 1)),
        c_base=int(rng.integers(0, WORDS["C"] - M * c_stride(N, mode) + 1)),
        p_base=int(rng.integers(0, WORDS["P"] - 2 * N + 1)),
    )
    return GemmSpec(A=A, B=B, b_q=b_q, m=m, sh=sh, mode=mode, tag=f"t{i}", prec=prec,
                    out_prec=out_prec, **bases)


def expected_mp(spec):
    from ml.mp import int_mp
    return int_mp.gemm_result(spec.A, spec.B, spec.b_q, spec.m, spec.sh, bool(spec.mode & MODE_RELU),
                              bool(spec.mode & MODE_RAW), spec.prec, spec.out_prec)


def make_test_ax(rng, n_arr, i, axm):
    """Project 3 random GEMM (APPROX_PLAN.md AX4) for multiplier axm: Project B's make_test (same
    dimensions, parameter ranges, modes and base addresses), then in 30% of the tests a random 30% of
    A set to 0 (ReLU-like zeros, the zero rule) and 5% of A and B set to -128 (|-128| = 128, the
    largest magnitude). DRUM_RC tests cycle through the 4 AXK settings (i mod 4)."""
    s = make_test(rng, n_arr, i)
    if rng.random() < 0.3:
        s.A[rng.random(s.A.shape) < 0.3] = 0
        s.A[rng.random(s.A.shape) < 0.05] = -128
        s.B[rng.random(s.B.shape) < 0.05] = -128
    if axm == "DRUM_RC":
        s.axk = i % 4
    return s


def expected_ax(spec, axm):
    """Golden C of a Project 3 GEMM: ml/ax/int_ax with the product table of axm at the spec's AXK."""
    from ml.ax import cores, int_ax
    return int_ax.gemm_result(spec.A, spec.B, spec.b_q, spec.m, spec.sh, bool(spec.mode & MODE_RELU),
                              bool(spec.mode & MODE_RAW), cores.table_for(axm, spec.axk))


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
        cfg = [s.mode, s.a_base, s.b_base, s.c_base, s.p_base]
        if s.prec or s.out_prec:                    # Project 1 tests carry PREC and OUT_PREC
            cfg += [s.prec, s.out_prec]
        d[f"t{i}_cfg"] = np.array(cfg, np.int64)
    np.savez_compressed(path, **d)


def load_tests(path):
    z = np.load(path)
    specs = []
    for i in range(int(z["count"])):
        cfg = [int(x) for x in z[f"t{i}_cfg"]]
        mode, ab, bb, cb, pb = cfg[:5]
        prec, oprec = cfg[5:7] if len(cfg) == 7 else (0, 0)
        specs.append(GemmSpec(A=z[f"t{i}_A"], B=z[f"t{i}_B"], b_q=z[f"t{i}_b_q"], m=z[f"t{i}_m"],
                              sh=z[f"t{i}_sh"], mode=mode, a_base=ab, b_base=bb, c_base=cb,
                              p_base=pb, tag=f"t{i}", prec=prec, out_prec=oprec))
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
