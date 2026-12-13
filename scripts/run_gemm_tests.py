"""Run the GEMM tests of build/gemm_N<n>/tests.npz on a simulator (Verilator by default).

Writes build/gemm_N<n>/results_<sim>.npz: per test the C matrix, PERF counters, byte counts
and the RESULT line. With --subset k only the first k tests run (used for the Icarus
cross-check against Verilator).
"""
import argparse
import json

import numpy as np

from host.driver import run_gemms
from scripts.gen_gemm_tests import load_tests


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-arr", type=int, required=True)
    ap.add_argument("--sim", default="verilator", choices=["verilator", "icarus"])
    ap.add_argument("--subset", type=int, default=0)
    args = ap.parse_args()
    d = f"build/gemm_N{args.n_arr}"
    specs = load_tests(f"{d}/tests.npz")
    if args.subset:
        specs = specs[:args.subset]
    res = run_gemms(specs, args.n_arr, sim=args.sim, name=f"gemm_N{args.n_arr}_{args.sim}")
    out = {"count": np.int64(len(specs))}
    for i, r in enumerate(res):
        if r["C"] is not None:
            out[f"t{i}_C"] = r["C"]
        out[f"t{i}_info"] = np.array(json.dumps({"result": r["result"], "perf": r["perf"]}))
    np.savez_compressed(f"{d}/results_{args.sim}.npz", **out)
    ok = sum(r["ok"] for r in res)
    print(f"run_gemm_tests: {ok}/{len(res)} simulations completed ({args.sim}, N_ARR={args.n_arr})")


if __name__ == "__main__":
    main()
