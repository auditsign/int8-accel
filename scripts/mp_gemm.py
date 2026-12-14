"""Project 1 GEMM verification on the RTL (MIXPREC_PLAN.md MP3): one MP_IMPL variant at one N_ARR.

1. Random GEMMs: COUNT per lane mode (P8, P4, P2) from scripts/gen_gemm_tests.make_test_mp (the
   same tests for MUX and BRICK: the seed depends on N_ARR and the mode only). C must equal
   ml/mp/int_mp.gemm_result bit for bit; PERF_CYCLES / PERF_MAC_ACTIVE / PERF_STALLS and the byte
   counts are compared with model/cycle_model.mp_perf (MP5 reports the model error).
2. Directed test (command script with R checks):
   - MODE: bits 5..0 read back, bits 7..6 (Project 3) read 0; STATUS.ERR (bit 2) starts 0
   - PREC = 11 in INT8 (ReLU) and in RAW mode, with C pre-filled with 0xA5A5A5A5 and non-zero
     biases: the GEMM completes, STATUS = DONE | ERR, and every C word of the GEMM reads 0
   - writing 1 to STATUS bit 2 clears ERR (DONE stays); after ERR is set again (a 1x1x1 PREC 11
     GEMM), a legal P4 GEMM starts with ERR = 1 (read just before START), clears it at START and is
     bit-exact; SOFT_RESET clears ERR
3. --xcheck k: the first k tests of the mixed list (P8, P4, P2 interleaved) on Icarus; C and every
   PERF counter must equal Verilator's.
Results go into results/mp_gemm.json under "<IMPL>_N<n>" (other keys are kept); the per-test
table (TEST_FIELDS, one row per GEMM) goes into results/mp_gemm_tests.json under the same key, for
the cycle-model check (scripts/mp_model_check.py).
"""
import argparse
import json
import os

import numpy as np

from host.driver import ADDR, REGS, GemmSpec, c_stride, decode_c, gemm_fragment, read_words, run_gemms, \
    run_script, sim_binary, MODE_RAW, MODE_RELU
from ml.mp import int_mp
from model.cycle_model import mp_perf
from scripts.gen_gemm_tests import expected_mp, make_test_mp

IMPL = {"NONE": 0, "MUX": 1, "BRICK": 2}
OUT = "results/mp_gemm.json"
TESTS = "results/mp_gemm_tests.json"
TEST_FIELDS = ["M", "N", "K", "prec", "out_prec", "mode", "cycles", "mac_active", "stalls", "model_cycles",
               "bitexact"]


def write_tables(path, tables):
    """One line per set, so the file stays small and diffable."""
    body = ",\n".join(f"{json.dumps(k)}: {json.dumps(v, separators=(',', ':'))}" for k, v in sorted(tables.items()))
    with open(path, "w") as f:
        f.write("{\n" + body + "\n}\n")


def gen(n_arr, bits, count, seed):
    rng = np.random.default_rng([seed, n_arr, bits])
    return [make_test_mp(rng, n_arr, i, bits) for i in range(count)]


def check(specs, res, n_arr):
    """Per-test bit-exactness and model agreement, plus output statistics."""
    rows, sat = [], []
    for s, r in zip(specs, res):
        M, N, K = s.dims
        exp = expected_mp(s)
        ok = r["ok"] and r["C"] is not None and np.array_equal(r["C"], exp)
        p = mp_perf(M, N, K, n_arr, bits=s.bits, raw=bool(s.mode & MODE_RAW))
        keys = ("cycles", "mac_active", "stalls", "bytes_a", "bytes_b", "bytes_p", "bytes_c", "bus_words")
        rtl = {k: r["perf"].get(k) for k in keys}
        model_ok = all(rtl[k] == p[k] for k in keys)
        if not (s.mode & MODE_RAW) and s.prec != 3:
            hi = int_mp.clamp_hi(s.out_prec) if s.mode & MODE_RELU else 127
            lo = 0 if s.mode & MODE_RELU else -128
            sat.append(((exp == hi) | (exp == lo)).mean())
        rows.append({"tag": s.tag, "M": M, "N": N, "K": K, "prec": s.prec, "out_prec": s.out_prec,
                     "mode": s.mode, "bitexact": bool(ok), "model_exact": bool(model_ok), "rtl": rtl,
                     "model_cycles": p["cycles"], "k_not_multiple": K % int_mp.PAIRS[s.bits] != 0,
                     "result": r["result"]})
    return rows, sat


def directed(n_arr, impl, work):
    """Register and PREC = 11 directed test; returns a result dict."""
    os.makedirs(work, exist_ok=True)
    rng = np.random.default_rng([7, n_arr])
    r = lambda name, exp: f"R {REGS[name]:05x} {exp:08x}"
    w = lambda name, val: f"W {REGS[name]:05x} {val:08x}"
    lines = [r("STATUS", 0), w("MODE", 0xFF), r("MODE", 0x3F), w("MODE", 0), r("MODE", 0)]
    M, N, K = n_arr + 3, n_arr + 1, 11
    A = rng.integers(-128, 128, (M, K))
    B = rng.integers(-128, 128, (K, N))
    dumps = []
    for idx, mode in enumerate((MODE_RELU, MODE_RAW)):
        spec = GemmSpec(A=A, B=B, b_q=rng.integers(1000, 5000, N), m=np.full(N, 1 << 14),
                        sh=np.full(N, 20), mode=mode, prec=3, c_base=40 * idx, tag=f"err{idx}")
        cw = M * c_stride(N, mode)
        lines += [f"W {ADDR['C'] + 4 * (spec.c_base + i):05x} a5a5a5a5" for i in range(cw)]
        frag, _ = gemm_fragment(spec, n_arr, f"{work}/err{idx}_C.hex", f"{work}/err{idx}_perf.json")
        at = next(i for i, ln in enumerate(frag) if ln.startswith("WAIT_DONE"))
        lines += frag[:at + 1] + [r("STATUS", 0x6)] + frag[at + 1:]
        dumps.append((f"{work}/err{idx}_C.hex", cw))
    # ERR is write-1-to-clear: clearing it leaves DONE set
    lines += [w("STATUS", 0x4), r("STATUS", 0x2)]
    # set ERR again (a 1x1x1 PREC 11 GEMM), so that the legal GEMM below starts with ERR = 1
    lines += [w("MODE", 3 << 2), w("DIM_M", 1), w("DIM_N", 1), w("DIM_K", 1), w("CTRL", 1),
              "WAIT_DONE 10000", r("STATUS", 0x6)]
    # a legal P4 GEMM after the error: its START clears ERR, result bit-exact. The fragment clears
    # DONE (W1C bit 1) before START, so STATUS reads 0x4 (ERR only) just before START and 0x2 after
    A4 = rng.integers(0, 16, (M, K))
    B4 = rng.integers(-8, 8, (K, N))
    ok_spec = GemmSpec(A=A4, B=B4, b_q=rng.integers(-200, 200, N), m=np.full(N, 20000), sh=np.full(N, 12),
                       mode=MODE_RELU, prec=1, out_prec=1, c_base=100, tag="legal")
    frag, _ = gemm_fragment(ok_spec, n_arr, f"{work}/legal_C.hex", f"{work}/legal_perf.json")
    st = frag.index(w("CTRL", 1))
    at = next(i for i, ln in enumerate(frag) if ln.startswith("WAIT_DONE"))
    assert st < at
    lines += frag[:st] + [r("STATUS", 0x4)] + frag[st:at + 1] + [r("STATUS", 0x2)] + frag[at + 1:]
    # PREC 11 again, then SOFT_RESET clears ERR (and DONE)
    lines += [w("MODE", 3 << 2), w("DIM_M", 1), w("DIM_N", 1), w("DIM_K", 1), w("CTRL", 1),
              "WAIT_DONE 10000", r("STATUS", 0x6), w("CTRL", 2), r("STATUS", 0), "END"]
    script = f"{work}/directed.cmd"
    with open(script, "w") as f:
        f.write("\n".join(lines) + "\n")
    binary = sim_binary(n_arr, "verilator", {"MP_IMPL": IMPL[impl]})
    result, _ = run_script(script, binary, "verilator", max_cycles=2_000_000)
    zero = all(np.all(np.asarray(read_words(p), dtype=np.uint64) == 0) and len(read_words(p)) == cw
               for p, cw in dumps)
    legal = np.array_equal(decode_c(read_words(f"{work}/legal_C.hex"), M, N, MODE_RELU), expected_mp(ok_spec))
    ok = result.strip() == "RESULT PASS" and zero and legal
    return {"register_and_err_checks": result.strip(), "prec11_int8_and_raw_C_all_zero": bool(zero),
            "legal_gemm_after_err_bitexact": bool(legal), "pass": bool(ok)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", required=True, choices=["MUX", "BRICK"])
    ap.add_argument("--n-arr", type=int, required=True)
    ap.add_argument("--count", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--xcheck", type=int, default=0)
    args = ap.parse_args()
    n, impl = args.n_arr, args.impl
    work = f"build/mp/gemm_{impl}_N{n}"
    params = {"MP_IMPL": IMPL[impl]}
    entry = {"impl": impl, "n_arr": n, "count_per_mode": args.count, "modes": {}}
    ok = True
    all_specs, tables = {}, {"fields": TEST_FIELDS}
    for bits in int_mp.BITS:
        specs = gen(n, bits, args.count, args.seed)
        all_specs[bits] = specs
        res = run_gemms(specs, n, sim="verilator", name=f"mp_{impl}_N{n}_P{bits}", params=params)
        rows, sat = check(specs, res, n)
        be = sum(r["bitexact"] for r in rows)
        me = sum(r["model_exact"] for r in rows)
        entry["modes"][f"P{bits}"] = {
            "count": len(rows), "bitexact": be, "model_exact": me,
            "k_not_multiple_of_pairs": sum(r["k_not_multiple"] for r in rows),
            "raw": sum(bool(r["mode"] & MODE_RAW) for r in rows),
            "out_prec_counts": [sum(r["out_prec"] == q for r in rows) for q in range(4)],
            "int8_saturated_fraction_mean": float(np.mean(sat)) if sat else None,
            "max_cycle_error_pct": max(100 * abs(r["rtl"]["cycles"] - r["model_cycles"]) / r["model_cycles"]
                                       if r["rtl"]["cycles"] is not None else float("inf") for r in rows),
            "failures": [r for r in rows if not (r["bitexact"] and r["model_exact"])][:5]}
        tables[f"P{bits}"] = [[r["M"], r["N"], r["K"], r["prec"], r["out_prec"], r["mode"], r["rtl"]["cycles"],
                               r["rtl"]["mac_active"], r["rtl"]["stalls"], r["model_cycles"], int(r["bitexact"])]
                              for r in rows]
        ok &= be == len(rows) and me == len(rows)
        print(f"  mp-gemm {impl} N_ARR={n} P{bits}: {be}/{len(rows)} bit-exact, {me}/{len(rows)} cycle model exact "
              f"(K not a multiple of the packing factor in {entry['modes'][f'P{bits}']['k_not_multiple_of_pairs']}; "
              f"mean saturated INT8 fraction {np.mean(sat):.2f})", flush=True)
    entry["directed"] = directed(n, impl, work)
    ok &= entry["directed"]["pass"]
    print(f"  mp-gemm {impl} N_ARR={n} directed (MODE bits, PREC 11 INT8/RAW all-zero C, ERR set/W1C/START/"
          f"SOFT_RESET, legal GEMM after): {'PASS' if entry['directed']['pass'] else 'FAIL ' + str(entry['directed'])}")
    if args.xcheck:
        mixed = [s for trio in zip(*all_specs.values()) for s in trio][:args.xcheck]
        rv = run_gemms(mixed, n, sim="verilator", name=f"mp_{impl}_N{n}_xv", params=params)
        ri = run_gemms(mixed, n, sim="icarus", name=f"mp_{impl}_N{n}_xi", params=params)
        same = sum(a["ok"] and b["ok"] and np.array_equal(a["C"], b["C"]) and
                   all(a["perf"].get(k) == b["perf"].get(k) for k in ("cycles", "mac_active", "stalls"))
                   for a, b in zip(rv, ri))
        entry["xcheck"] = {"cases": len(mixed), "identical": same}
        ok &= same == len(mixed)
        print(f"  mp-gemm {impl} N_ARR={n} xcheck: Icarus == Verilator (C and PERF) on {same}/{len(mixed)} cases")
    entry["pass"] = bool(ok)
    d = json.load(open(OUT)) if os.path.exists(OUT) else {}
    d[f"{impl}_N{n}"] = entry
    with open(OUT, "w") as f:
        json.dump(d, f, indent=1)
    t = json.load(open(TESTS)) if os.path.exists(TESTS) else {}
    t[f"{impl}_N{n}"] = tables
    write_tables(TESTS, t)
    print(f"mp-gemm {impl} N_ARR={n}: {'PASS' if ok else 'FAIL'} -> {OUT}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
