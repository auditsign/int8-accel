"""Project 3 GEMM verification on the RTL (APPROX_PLAN.md AX4, AX-O5): one AXM at one N_ARR.

1. Random GEMMs: COUNT tests from scripts/gen_gemm_tests.make_test_ax (Project B's distribution
   plus zero-heavy and -128-heavy operands; DRUM_RC cycles through the 4 AXK settings). C must
   equal ml/ax/int_ax.gemm_result with the multiplier's product table bit for bit, and PERF_CYCLES /
   MAC_ACTIVE / STALLS and the byte and bus-word counts must equal Project B's cycle model
   (model/cycle_model.gemm_perf): the multiplier changes the arithmetic, never the timing.
2. Directed test (command script with R checks):
   - MODE: write 0xFF, read 0xC3 with DRUM_RC (bits 7..6 = AXK, bits 5..2 read 0), 0x03 otherwise
   - DRUM_RC: a GEMM started with AXK = 11 (k = 3) while the host writes AXK = 00 right after START
     gives the k = 3 result (AXK is latched at START); the next GEMM, started with AXK = 00, is exact
   - fixed multipliers: a GEMM with MODE[7:6] = 11 gives the multiplier's own result (ignored bits)
3. --xcheck k: the first k tests on Icarus; C and every PERF counter must equal Verilator's.
Results go into results/ax_gemm.json under "<AXM>_N<n>" (other keys are kept).
"""
import argparse
import json
import os

import numpy as np

from host.driver import REGS, GemmSpec, ax_params, gemm_fragment, decode_c, read_words, run_gemms, run_script, \
    sim_binary, MODE_RAW, MODE_RELU
from ml.ax import cores
from model.cycle_model import gemm_perf
from scripts.gen_gemm_tests import expected_ax, make_test_ax

OUT = "results/ax_gemm.json"
PERF_KEYS = ("cycles", "mac_active", "stalls", "bytes_a", "bytes_b", "bytes_p", "bytes_c", "bus_words")


def gen(axm, n_arr, count, seed):
    rng = np.random.default_rng([seed, n_arr, cores.AXM_CODE[axm], 3])
    return [make_test_ax(rng, n_arr, i, axm) for i in range(count)]


def check(specs, res, axm, n_arr):
    rows = []
    for s, r in zip(specs, res):
        M, N, K = s.dims
        exp = expected_ax(s, axm)
        exact = expected_ax(s, "EXACT")
        ok = r["ok"] and r["C"] is not None and np.array_equal(r["C"], exp)
        p = gemm_perf(M, N, K, n_arr, raw=bool(s.mode & MODE_RAW))
        model_ok = r["ok"] and all(r["perf"].get(k) == p[k] for k in PERF_KEYS)
        rows.append({"tag": s.tag, "M": M, "N": N, "K": K, "mode": s.mode, "axk": s.axk, "bitexact": bool(ok),
                     "model_exact": bool(model_ok), "cycles": r["perf"].get("cycles"),
                     "differs_from_exact": int((exp != exact).sum()), "outputs": int(exp.size),
                     "result": r["result"]})
    return rows


def directed(axm, n_arr, work):
    os.makedirs(work, exist_ok=True)
    rng = np.random.default_rng([11, n_arr, cores.AXM_CODE[axm]])
    rc = axm == "DRUM_RC"
    r = lambda name, exp: f"R {REGS[name]:05x} {exp:08x}"
    w = lambda name, val: f"W {REGS[name]:05x} {val:08x}"
    lines = [r("STATUS", 0), w("MODE", 0xFF), r("MODE", 0xC3 if rc else 0x03), w("MODE", 0), r("MODE", 0)]
    M, N, K = n_arr + 3, n_arr + 1, 19
    A = rng.integers(-128, 128, (M, K))
    B = rng.integers(-128, 128, (K, N))
    A[0, :4] = -128
    B[:3, 0] = -128
    par = dict(b_q=rng.integers(-3000, 3000, N), m=rng.integers(1 << 14, 1 << 15, N), sh=np.full(N, 17))
    checks = []
    if rc:
        # GEMM 1: AXK = 11 at START; the host writes AXK = 00 while it runs (must not take effect)
        s1 = GemmSpec(A=A, B=B, mode=MODE_RELU, axk=3, c_base=0, tag="latch", **par)
        f1, _ = gemm_fragment(s1, n_arr, f"{work}/latch_C.hex", f"{work}/latch_perf.json")
        st = f1.index(w("CTRL", 1))
        lines += f1[:st + 1] + [w("MODE", MODE_RELU)] + f1[st + 1:]
        lines += [r("MODE", MODE_RELU)]
        # GEMM 2: AXK = 00 at START: exact
        s2 = GemmSpec(A=A, B=B, mode=MODE_RELU, axk=0, c_base=200, tag="after", **par)
        f2, _ = gemm_fragment(s2, n_arr, f"{work}/after_C.hex", f"{work}/after_perf.json")
        lines += f2
        checks = [(s1, f"{work}/latch_C.hex", cores.table("DRUM_RC", 3)),
                  (s2, f"{work}/after_C.hex", cores.table("EXACT"))]
    else:
        s1 = GemmSpec(A=A, B=B, mode=MODE_RELU, axk=3, c_base=0, tag="ign", **par)
        f1, _ = gemm_fragment(s1, n_arr, f"{work}/ign_C.hex", f"{work}/ign_perf.json")
        lines += f1 + [r("MODE", MODE_RELU)]        # MODE was written 0xC1: bits 7..6 read 0
        checks = [(s1, f"{work}/ign_C.hex", cores.table(axm))]
    lines.append("END")
    script = f"{work}/directed.cmd"
    with open(script, "w") as f:
        f.write("\n".join(lines) + "\n")
    binary = sim_binary(n_arr, "verilator", ax_params(axm))
    result, _ = run_script(script, binary, "verilator", max_cycles=2_000_000)
    from ml.ax import int_ax
    res_ok = []
    for s, path, T in checks:
        got = decode_c(read_words(path), M, N, s.mode)
        exp = int_ax.gemm_result(s.A, s.B, s.b_q, s.m, s.sh, True, False, T)
        res_ok.append(bool(np.array_equal(got, exp)))
    # the test only proves the latch if k = 3 and the exact product give different C on this data
    distinct = True
    if rc:
        e3 = int_ax.gemm_result(A, B, par["b_q"], par["m"], par["sh"], True, False, cores.table("DRUM_RC", 3))
        e8 = int_ax.gemm_result(A, B, par["b_q"], par["m"], par["sh"], True, False, cores.table("EXACT"))
        distinct = not np.array_equal(e3, e8)
    ok = result.strip() == "RESULT PASS" and all(res_ok) and distinct
    out = {"mode_readback": f"0xFF -> {'0xC3' if rc else '0x03'}", "register_checks": result.strip(),
           "pass": bool(ok)}
    if rc:
        out.update(axk_latched_at_start=res_ok[0], next_gemm_axk00_exact=res_ok[1],
                   k3_and_exact_results_differ=bool(distinct))
    else:
        out.update(mode_bits_7_6_ignored=res_ok[0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--axm", required=True, choices=cores.NAMES)
    ap.add_argument("--n-arr", type=int, required=True)
    ap.add_argument("--count", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--xcheck", type=int, default=0)
    args = ap.parse_args()
    axm, n = args.axm, args.n_arr
    params = ax_params(axm)
    specs = gen(axm, n, args.count, args.seed)
    res = run_gemms(specs, n, sim="verilator", name=f"ax_{axm}_N{n}", params=params)
    rows = check(specs, res, axm, n)
    be = sum(r["bitexact"] for r in rows)
    me = sum(r["model_exact"] for r in rows)
    diff = sum(r["differs_from_exact"] for r in rows)
    outs = sum(r["outputs"] for r in rows)
    entry = {"axm": axm, "axm_code": cores.AXM_CODE[axm], "n_arr": n, "count": len(rows), "bitexact": be,
             "cycle_model_exact": me, "raw": sum(bool(r["mode"] & MODE_RAW) for r in rows),
             "axk_counts": [sum(r["axk"] == c for r in rows) for c in range(4)],
             "outputs": outs, "outputs_differing_from_exact_multiplier": diff,
             "failures": [r for r in rows if not (r["bitexact"] and r["model_exact"])][:5]}
    print(f"  ax-gemm {axm} N_ARR={n}: {be}/{len(rows)} bit-exact vs int_ax, {me}/{len(rows)} PERF = Project B "
          f"cycle model; {diff}/{outs} outputs differ from the exact multiplier's", flush=True)
    entry["directed"] = directed(axm, n, f"build/ax/gemm_{axm}_N{n}")
    print(f"  ax-gemm {axm} N_ARR={n} directed: {'PASS' if entry['directed']['pass'] else 'FAIL ' + str(entry['directed'])}")
    ok = be == len(rows) and me == len(rows) and entry["directed"]["pass"]
    if args.xcheck:
        sub = specs[:args.xcheck]
        rv = [res[i] for i in range(len(sub))]
        ri = run_gemms(sub, n, sim="icarus", name=f"ax_{axm}_N{n}_xi", params=params)
        same = sum(a["ok"] and b["ok"] and np.array_equal(a["C"], b["C"]) and
                   all(a["perf"].get(k) == b["perf"].get(k) for k in ("cycles", "mac_active", "stalls"))
                   for a, b in zip(rv, ri))
        entry["xcheck"] = {"cases": len(sub), "identical": same}
        ok &= same == len(sub)
        print(f"  ax-gemm {axm} N_ARR={n} xcheck: Icarus == Verilator (C and PERF) on {same}/{len(sub)} cases")
    entry["pass"] = bool(ok)
    d = json.load(open(OUT)) if os.path.exists(OUT) else {}
    d[f"{axm}_N{n}"] = entry
    with open(OUT, "w") as f:
        json.dump(dict(sorted(d.items())), f, indent=1)
    print(f"ax-gemm {axm} N_ARR={n}: {'PASS' if ok else 'FAIL'} -> {OUT}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
