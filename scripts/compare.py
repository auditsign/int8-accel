"""Bit-exact comparisons of simulator output with the integer reference (and between simulators).

  compare.py gemm   --n-arr N   RTL C of every GEMM test vs int_ref (requant / raw_out of
                                int_ref.gemm). With --publish (the full 300-test run) writes
                                results/gemm_N<N>.json (also used by the Phase 6 model check).
                                Otherwise (regression) writes build/gemm_N<N>/regress.json and
                                also requires every PERF counter to equal the committed
                                results/gemm_N<N>.json entry of the same test (same seed, so the
                                first k tests are the same GEMMs).
  compare.py xcheck --n-arr N   Icarus vs Verilator on the cross-check subset: C and every PERF
                                counter must be identical; writes results/xcheck_N<N>.json.
No tolerances anywhere: a single differing bit is a failure.
"""
import argparse
import json
import sys

import numpy as np

from scripts.gen_gemm_tests import expected, load_tests


def exact_mismatches(got, exp):
    """Number of differing elements (shape mismatch counts as all)."""
    if got is None or got.shape != exp.shape:
        return int(exp.size)
    return int((np.asarray(got, np.int64) != np.asarray(exp, np.int64)).sum())


def load_results(path):
    z = np.load(path)
    out = []
    for i in range(int(z["count"])):
        info = json.loads(str(z[f"t{i}_info"]))
        info["C"] = z[f"t{i}_C"] if f"t{i}_C" in z else None
        out.append(info)
    return out


def cmd_gemm(n_arr, publish=False):
    d = f"build/gemm_N{n_arr}"
    specs = load_tests(f"{d}/tests.npz")
    res = load_results(f"{d}/results_verilator.npz")
    recs, fails = [], []
    for s, r in zip(specs, res):
        M, N, K = s.dims
        bad = exact_mismatches(r["C"], expected(s)) if r["result"] == "RESULT PASS" else M * N
        rec = {"tag": s.tag, "M": M, "N": N, "K": K, "mode": s.mode, "result": r["result"],
               "mismatches": bad, "pass": bad == 0 and r["result"] == "RESULT PASS"}
        rec.update({k: r["perf"].get(k) for k in ("cycles", "mac_active", "stalls", "bytes_a",
                                                   "bytes_b", "bytes_p", "bytes_c", "bus_words")})
        rec["mac_ok"] = rec["mac_active"] == M * N * K
        rec["pass"] = rec["pass"] and rec["mac_ok"]
        recs.append(rec)
        if not rec["pass"]:
            fails.append(rec)
    perf_diff = 0
    if not publish:
        with open(f"results/gemm_N{n_arr}.json") as f:
            ref = {t["tag"]: t for t in json.load(f)["tests"]}
        for rec in recs:
            r0 = ref.get(rec["tag"])
            same = r0 is not None and all(r0[k] == rec[k] for k in ("M", "N", "K", "mode", "cycles",
                                                                   "mac_active", "stalls"))
            rec["same_as_committed"] = same
            if not same:
                perf_diff += 1
                rec["pass"] = False
                fails.append(rec)
    summary = {"n_arr": n_arr, "count": len(recs), "passed": len(recs) - len(fails),
               "pass": not fails and len(recs) > 0, "tests": recs}
    out = f"results/gemm_N{n_arr}.json" if publish else f"{d}/regress.json"
    with open(out, "w") as f:
        json.dump(summary, f, indent=1)
    if not publish:
        print(f"  regression: {len(recs) - perf_diff}/{len(recs)} tests with cycles, MACs and stalls "
              f"identical to the committed results/gemm_N{n_arr}.json")
    for r in fails[:5]:
        print(f"  FAIL {r['tag']} M={r['M']} N={r['N']} K={r['K']} mode={r['mode']}: "
              f"{r['mismatches']} mismatches, {r['result']}, mac_ok={r['mac_ok']}")
    print(f"gemm N_ARR={n_arr}: {summary['passed']}/{summary['count']} bit-exact "
          f"-> {'PASS' if summary['pass'] else 'FAIL'}")
    return summary["pass"]


def cmd_xcheck(n_arr):
    d = f"build/gemm_N{n_arr}"
    ic = load_results(f"{d}/results_icarus.npz")
    vl = load_results(f"{d}/results_verilator.npz")[:len(ic)]
    recs = []
    for i, (a, b) in enumerate(zip(ic, vl)):
        same_c = a["C"] is not None and b["C"] is not None and np.array_equal(a["C"], b["C"])
        same_p = all(a["perf"].get(k) == b["perf"].get(k) for k in ("cycles", "mac_active", "stalls"))
        recs.append({"tag": f"t{i}", "same_C": bool(same_c), "same_perf": bool(same_p),
                     "icarus": a["result"], "verilator": b["result"]})
    ok = len(recs) > 0 and all(r["same_C"] and r["same_perf"] and r["icarus"] == "RESULT PASS"
                               for r in recs)
    with open(f"results/xcheck_N{n_arr}.json", "w") as f:
        json.dump({"n_arr": n_arr, "count": len(recs), "pass": ok, "cases": recs}, f, indent=1)
    agree = sum(r["same_C"] and r["same_perf"] for r in recs)
    print(f"xcheck N_ARR={n_arr}: Icarus == Verilator (C and PERF) on {agree}/{len(recs)} cases "
          f"-> {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["gemm", "xcheck"])
    ap.add_argument("--n-arr", type=int, required=True)
    ap.add_argument("--publish", action="store_true")
    args = ap.parse_args()
    ok = cmd_gemm(args.n_arr, args.publish) if args.what == "gemm" else cmd_xcheck(args.n_arr)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
