"""Stretch goal S4: weight-stationary variant (DATAFLOW = 1), compared with output-stationary.

Same registers, buffers, host flow, PPU and C writer; rtl/ws_controller.v, ws_array.v, ws_acc.v
replace the controller, A feeder and array. This script checks, with DATAFLOW = 1:
  - random GEMMs (the Phase 4 generator) plus three GEMMs with M > ACC_ROWS (several accumulator
    chunks) at N_ARR = 4, 8, 16: C bit-exact against int_ref, PERF_CYCLES / MAC_ACTIVE / STALLS
    equal to model/cycle_model.gemm_perf_ws
  - MNIST inference at N_ARR = 8 (20 images): bit-exact, per-layer cycles equal to the model,
    cycles and utilisation against the committed output-stationary run (results/net_N8.json)
  - ECP5 implementation at N_ARR = 8 with the Phase 8 flow (Yosys synth_ecp5, nextpnr seeds 1-5),
    against the output-stationary N_ARR = 8 entry of results/synth.json
Writes results/stretch_s4.json; logs in results/synth_logs/ecp5_N8_ws_*.
"""
import gzip
import json
import os
import shutil
import statistics
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from host.driver import MODE_RAW, MODE_RELU, GemmSpec, run_gemms
from host.run_network import run
from host.tiling import sub_gemms
from model.cycle_model import gemm_perf_ws
from scripts import run_synth
from scripts.gen_gemm_tests import expected, make_test
from scripts.fmt import fl

PARAMS = {"DATAFLOW": 1}
GEMMS = {4: 60, 8: 100, 16: 60}
BIG = [(2000, 8, 4, MODE_RELU), (1100, 3, 7, MODE_RAW), (3000, 3, 4, 0)]   # M > ACC_ROWS = 1024
PERF = ("cycles", "mac_active", "stalls")


def gemm_check(n):
    rng = np.random.default_rng(4000 + n)
    specs = [make_test(rng, n, i) for i in range(GEMMS[n])]
    for i, (M, N, K, mode) in enumerate(BIG):
        specs.append(GemmSpec(A=rng.integers(-128, 128, (M, K)), B=rng.integers(-128, 128, (K, N)),
                              b_q=rng.integers(-1000, 1000, N), m=rng.integers(1 << 14, 1 << 15, N),
                              sh=np.full(N, 20), mode=mode, tag=f"big{i}"))
    res = run_gemms(specs, n, name=f"s4_gemm_N{n}", params=PARAMS)
    exact = model_ok = 0
    for s, r in zip(specs, res):
        M, N, K = s.dims
        exact += bool(r["ok"] and np.array_equal(r["C"], expected(s)))
        p = gemm_perf_ws(M, N, K, n, raw=bool(s.mode & MODE_RAW))
        model_ok += r["ok"] and all(r["perf"][k] == p[k] for k in PERF)
    print(f"  N_ARR={n}: {exact}/{len(specs)} GEMMs bit-exact ({len(BIG)} with M > 1024), "
          f"{model_ok} cycle-model exact")
    return {"count": len(specs), "bitexact": int(exact), "model_exact": int(model_ok),
            "chunked_cases": [list(b[:3]) for b in BIG]}


def layer_ws(lay, n):
    raw = bool(lay["mode"] & MODE_RAW)
    tot = dict.fromkeys(PERF, 0)
    for (r0, r1, c0, c1) in sub_gemms(lay["M"], lay["N"], lay["K"], lay["mode"], None, n):
        p = gemm_perf_ws(r1 - r0, c1 - c0, lay["K"], n, raw=raw)
        for k in PERF:
            tot[k] += p[k]
    return tot


def net_check(n=8, images=20):
    s = run(n, images, name=f"s4_net_N{n}", rtl_params=PARAMS)
    with open(f"results/net_N{n}.json") as f:
        base = json.load(f)
    layers, model_ok = [], True
    for lay, b in zip(s["layers"], base["layers"]):
        ex = all(layer_ws(lay, n)[k] == lay[k] for k in PERF)
        model_ok &= ex
        layers.append({"name": lay["name"], "M": lay["M"], "N": lay["N"], "K": lay["K"],
                       "cycles_os": b["cycles"], "cycles_ws": lay["cycles"],
                       "utilisation_os": b["utilisation"], "utilisation_ws": lay["utilisation"],
                       "model_exact": ex})
    pb, pw = base["per_inference"], s["per_inference"]
    out = {"images": images, "bitexact": bool(s["pass"]), "logits_match": s["logits_match"],
           "model_exact": bool(model_ok), "layers": layers,
           "cycles_os": pb["cycles"], "cycles_ws": pw["cycles"],
           "utilisation_os": pb["utilisation"], "utilisation_ws": pw["utilisation"]}
    print(f"  N_ARR={n} MNIST: {s['logits_match']}/{images} bit-exact, model "
          f"{'exact' if model_ok else 'NOT exact'}; cycles/inference OS {pb['cycles']} vs WS {pw['cycles']} "
          f"(" + ", ".join(f"{l['name']} {l['cycles_os']}/{l['cycles_ws']}" for l in layers) + ")")
    return out


def synth(n=8):
    out = os.path.join(run_synth.BUILD, f"ecp5_N{n}_ws")
    os.makedirs(run_synth.BUILD, exist_ok=True)
    cells = run_synth.yosys("ecp5_ws.ys", n, out)
    with ThreadPoolExecutor(len(run_synth.SEEDS)) as ex:
        runs = list(ex.map(lambda s: run_synth.pnr(n, out, s), run_synth.SEEDS))
    logs = run_synth.LOGS
    with open(out + "_yosys.log", "rb") as f, gzip.open(os.path.join(logs, f"ecp5_N{n}_ws_yosys.log.gz"), "wb") as g:
        shutil.copyfileobj(f, g)
    shutil.copy(out + "_stat.txt", os.path.join(logs, f"ecp5_N{n}_ws_yosys_stat.txt"))
    for s in run_synth.SEEDS:
        shutil.copy(f"{out}_seed{s}_pnr.log", os.path.join(logs, f"ecp5_N{n}_ws_seed{s}_nextpnr.log"))
    ok = [r for r in runs if r[2] is not None]
    if not ok:
        return {"fits": False, "reason": runs[0][4].get("error", "nextpnr failed"), "yosys_cells": cells}
    util = ok[0][3]
    fm = [r[2] for r in ok]
    return {"fits": True, "seeds_placed": len(ok), "lut4": util.get("TRELLIS_COMB", 0),
            "flip_flops": util.get("TRELLIS_FF", 0), "mult18x18d": util.get("MULT18X18D", 0),
            "ebr": util.get("DP16KD", 0), "fmax_mhz_per_seed": {str(r[1]): r[2] for r in ok},
            "fmax_mhz_median": statistics.median(fm), "critical_path_seed1": ok[0][4], "yosys_cells": cells}


def main():
    gem = {str(n): gemm_check(n) for n in (4, 8, 16)}
    net = net_check()
    ws = synth()
    with open("results/synth.json") as f:
        os8 = json.load(f)["sizes"]["8"]["ecp5"]
    cmp = {"ws": {k: ws.get(k) for k in ("lut4", "flip_flops", "mult18x18d", "ebr", "fmax_mhz_median")},
           "os": {k: os8.get(k) for k in ("lut4", "flip_flops", "mult18x18d", "ebr", "fmax_mhz_median")}}
    if ws.get("fits"):
        for d, cyc in (("os", net["cycles_os"]), ("ws", net["cycles_ws"])):
            cmp[d]["inferences_per_s"] = cmp[d]["fmax_mhz_median"] * 1e6 / cyc
    ok = (all(g["bitexact"] == g["count"] == g["model_exact"] for g in gem.values())
          and net["bitexact"] and net["model_exact"] and bool(ws.get("fits")))
    res = {
        "id": "S4", "name": "Weight-stationary variant", "status": "done" if ok else "failed", "pass": bool(ok),
        "params": PARAMS, "acc_rows": 1024, "gemm": gem, "mnist_n8": net, "synth_n8": ws, "compare_n8": cmp,
        "fmax_label": "nextpnr post-route estimate (LFE5U-85F, speed 6), median of 5 seeds",
        "latency_note": "accelerator cycles only; host im2col/pooling and bus transfers not included",
        "summary": (f"N_ARR=8 MNIST: OS {net['cycles_os']} vs WS {net['cycles_ws']} cycles/inference "
                    f"(utilisation {fl(100 * net['utilisation_os'], 1)}% vs {fl(100 * net['utilisation_ws'], 1)}%); "
                    + (f"ECP5 LUT4 {cmp['os']['lut4']} vs {cmp['ws']['lut4']}, FF {cmp['os']['flip_flops']} vs "
                       f"{cmp['ws']['flip_flops']}, EBR {cmp['os']['ebr']} vs {cmp['ws']['ebr']}, Fmax "
                       f"{fl(cmp['os']['fmax_mhz_median'], 2)} vs {fl(cmp['ws']['fmax_mhz_median'], 2)} MHz"
                       if ws.get("fits") else "WS did not place")),
    }
    with open("results/stretch_s4.json", "w") as f:
        json.dump(res, f, indent=1)
    print(f"stretch S4: {'PASS' if ok else 'FAIL'}: {res['summary']} -> results/stretch_s4.json")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
