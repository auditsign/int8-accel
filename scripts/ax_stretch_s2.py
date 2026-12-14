"""Project 3 stretch goal S2: approximate accumulation with a lower-part-OR adder (APPROX_PLAN.md AX8).

The PE accumulator's low AX_LOA bits are ORed instead of added (ml/ax/loa.py has the definition and
the golden model; rtl/pe.v parameter AX_LOA, default 0 = Project B's exact adder).
1. Golden accuracy on the 10,000 MNIST test images for AX_LOA = 0, 2, 4, ..., 12 with the EXACT
   multiplier (EXACT's fine-tuned parameters, build/ax/export/EXACT.npz) and with DRUM4 (its
   fine-tuned parameters); no fine-tuning for the adder.
2. L_RTL = the largest AX_LOA whose EXACT accuracy is within 0.5 points of AX_LOA = 0. On the RTL at
   N_ARR = 8 with AX_LOA = L_RTL: 50 random GEMMs each for EXACT and DRUM4 (C vs
   loa.gemm_result, PERF counters vs Project B's cycle model) and the first 20 test images per
   multiplier through the network, layer by layer against the LOA golden model.
3. PE alone (syn/ax_pe.ys, -nodsp, seeds 1-5) for EXACT and DRUM4 at AX_LOA = 0 and L_RTL, all
   four from the working tree (a like-for-like pair per multiplier).
Writes results/ax_stretch_s2.json.
"""
import json
import os

import numpy as np

from host import run_network
from host.driver import ax_params, run_gemms, MODE_RAW, MODE_RELU
from ml import int_ref
from ml.ax import cores, loa
from ml.data import mnist
from model.cycle_model import gemm_perf
import re

from scripts import ax_synth, ax_unit, run_synth as rs
from scripts.ax_gemm import PERF_KEYS
from scripts.gen_gemm_tests import make_test_ax

OUT = "results/ax_stretch_s2.json"
SWEEP = (0, 2, 4, 6, 8, 10, 12)
NEAR = 0.5
MULTS = ("EXACT", "DRUM4")
N_GEMM, N_IMAGES = 50, 20


def params_for(axm, L):
    p = ax_params(axm) or {}
    if L:
        p["AX_LOA"] = L
    return p or None


def gemms(axm, L):
    rng = np.random.default_rng([7, L, cores.AXM_CODE[axm]])
    specs = [make_test_ax(rng, 8, i, axm) for i in range(N_GEMM)]
    res = run_gemms(specs, 8, sim="verilator", name=f"ax_s2_{axm}_L{L}", params=params_for(axm, L))
    T = cores.table(axm)
    be = me = diff = 0
    for s, r in zip(specs, res):
        M, N, K = s.dims
        relu, raw = bool(s.mode & MODE_RELU), bool(s.mode & MODE_RAW)
        exp = loa.gemm_result(s.A, s.B, s.b_q, s.m, s.sh, relu, raw, T, L)
        be += bool(r["ok"] and r["C"] is not None and np.array_equal(r["C"], exp))
        p = gemm_perf(M, N, K, 8, raw=raw)
        me += bool(r["ok"] and all(r["perf"].get(k) == p[k] for k in PERF_KEYS))
        diff += int((exp != loa.gemm_result(s.A, s.B, s.b_q, s.m, s.sh, relu, raw, T, 0)).sum())
    return {"count": N_GEMM, "bitexact": be, "cycle_model_exact": me, "outputs_differing_from_exact_adder": diff}


def lints(L):
    """Verilator -Wall lint of the AX_LOA configurations and the two new elaboration guards."""
    os.makedirs(ax_unit.LINT, exist_ok=True)
    top = ["-Irtl", *ax_unit.RTL, "--top-module", "accel_top"]
    runs = {f"accel_top_N{n}_AXM{a}_LOA{l}": top + [f"-GN_ARR={n}", f"-GAXM={a}", f"-GAX_LOA={l}"]
            for n in (4, 8, 16) for a in (0, cores.AXM_CODE["DRUM4"]) for l in (1, L, 16)}
    runs[f"pe_wrap_LOA{L}"] = ["-Irtl", *ax_unit.RTL, "syn/pe_wrap.v", "--top-module", "pe_wrap", f"-GAX_LOA={L}"]
    runs[f"accel_wrap_LOA{L}"] = ["-Irtl", *ax_unit.RTL, "syn/accel_wrap.v", "--top-module", "accel_wrap",
                                  f"-GAX_LOA={L}"]
    pos = {}
    for name, args in runs.items():
        log = f"{ax_unit.LINT}/s2_{name}.log"
        code = ax_unit.run(["verilator", "--lint-only", "-Wall", *args], log)
        pos[name] = code == 0 and not re.search(r"%(Warning|Error)", open(log).read())
    neg_cases = {"LOA17": (["-GAX_LOA=17"], "unsupported_AX_LOA_must_be_0_to_16"),
                 "LOA4_MP_IMPL1": (["-GAX_LOA=4", "-GMP_IMPL=1"], "approximate_accumulation_needs_MP_IMPL_0_and_DATAFLOW_0"),
                 "LOA4_DATAFLOW1": (["-GAX_LOA=4", "-GDATAFLOW=1"], "approximate_accumulation_needs_MP_IMPL_0_and_DATAFLOW_0")}
    neg = {}
    for name, (params, guard) in neg_cases.items():
        log = f"{ax_unit.LINT}/s2_neg_{name}.log"
        code = ax_unit.run(["verilator", "--lint-only", "-Wall", *top, "-GN_ARR=8", *params], log)
        neg[name] = code != 0 and guard in open(log).read()
    return {"clean": sum(pos.values()), "runs": len(pos), "guards_stop": sum(neg.values()), "guards": len(neg),
            "failed": [k for k, v in {**pos, **neg}.items() if not v]}


def main():
    te = mnist(False)
    x, y = te.data.numpy(), te.targets.numpy().astype(np.int64)
    sweep = {}
    for axm in MULTS:
        params = int_ref.layer_params(f"build/ax/export/{axm}.npz")
        T = cores.table(axm)
        sweep[axm] = {}
        for L in SWEEP:
            sweep[axm][str(L)] = loa.accuracy(params, x, y, T, L)
            print(f"  s2 {axm} AX_LOA={L}: {sweep[axm][str(L)]:.2f}%", flush=True)
    base = sweep["EXACT"]["0"]
    L_rtl = max(L for L in SWEEP if sweep["EXACT"][str(L)] >= base - NEAR)
    lint = lints(L_rtl)
    print(f"  s2 lint: {lint['clean']}/{lint['runs']} clean, {lint['guards_stop']}/{lint['guards']} guards stop", flush=True)
    rtl = {}
    ok = L_rtl > 0 and not lint["failed"]
    for axm in MULTS:
        g = gemms(axm, L_rtl)
        npz = f"build/ax/export/{axm}.npz"
        s = run_network.run(8, N_IMAGES, npz=npz, axm=axm, axks=[0, 0, 0], loa=L_rtl,
                            rtl_params={"AX_LOA": L_rtl}, name=f"ax_s2_net_{axm}_L{L_rtl}")
        n_ok = sum(1 for im in s["per_image"] if im["logits_match"] and all(l["bitexact"] for l in im["layers"]))
        rtl[axm] = {"gemm": g, "net_images": N_IMAGES, "net_inferences_bitexact": n_ok, "net_pass": bool(s["pass"]),
                    "cycles_per_inference": s["per_inference"]["cycles"]}
        ok &= g["bitexact"] == N_GEMM and g["cycle_model_exact"] == N_GEMM and n_ok == N_IMAGES
        print(f"  s2 RTL {axm} AX_LOA={L_rtl}: GEMMs {g['bitexact']}/{N_GEMM} bit-exact, {g['cycle_model_exact']}/{N_GEMM} "
              f"cycle-exact; network {n_ok}/{N_IMAGES} bit-exact", flush=True)
    builds = []
    for axm in MULTS:
        for L in (0, L_rtl):
            out = os.path.join(rs.BUILD, f"ax_s2_pe_{axm}_L{L}")
            ch = f"-set AXM {cores.AXM_CODE[axm]}" + (f" -set AX_LOA {L}" if L else "")
            builds.append((("pe", axm, L), out, rs.yosys("ax_pe.ys", 0, out, "-nodsp", ch)))
    syn = {f"{k[1]}_L{k[2]}": v for k, v in ax_synth.run_builds(builds).items()}
    for axm in MULTS:
        a, b = syn[f"{axm}_L0"], syn[f"{axm}_L{L_rtl}"]
        if a.get("placed") and b.get("placed"):
            b["lut4_vs_L0"] = b["lut4"] / a["lut4"]
    out = {"lint": lint, "sweep_test_acc": sweep, "sweep": list(SWEEP), "params": "AX3 fine-tuned exports (EXACT, DRUM4)",
           "test_images": int(len(y)), "near_points": NEAR, "L_rtl": L_rtl, "rtl": rtl,
           "pe_synth_nodsp": {k: {f: v.get(f) for f in ("lut4", "flip_flops", "fmax_mhz_median", "seeds_placed",
                                                       "lut4_vs_L0", "placed")} for k, v in syn.items()},
           "pe_synth_source": "working tree (AX_LOA = 0 and L_RTL built alike)",
           "status": "done" if ok else "failed", "pass": bool(ok)}
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(f"ax-stretch-s2: L_RTL = {L_rtl}; {'PASS' if ok else 'FAIL'} -> {OUT}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
