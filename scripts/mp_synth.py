"""Project 1 synthesis (MIXPREC_PLAN.md MP6), Lattice ECP5 LFE5U-85F with the Project B flow.

1. One PE in syn/pe_wrap.v (registered inputs) for MP_IMPL = NONE, MUX, BRICK, each with DSPs
   allowed (synth_ecp5), with synth_ecp5 -nodsp, and with the accelerator's hybrid flow
   (syn/mp_pe_hybrid.ys: soft multipliers with the Yosys Booth pass, as inside the N_ARR = 8
   accelerator builds, so its LUT ratio is the like-for-like per-PE figure); nextpnr seeds 1-5
   (same options as Project B).
2. The full accelerator (syn/accel_wrap.v) at N_ARR = 8 for NONE and BRICK with DSPs allowed:
   Project B Phase 8's flow, including its rule that a design needing more MULT18X18D than the
   device has is re-synthesised with syn/ecp5_hybrid.ys (PPU multipliers on DSPs, PE multipliers
   in LUTs). BRICK takes that fallback, so NONE is also built through ecp5_hybrid.ys
   ("NONE_hybrid"): the like-for-like pair for the accelerator logic comparison. All of these use
   Project 1's RTL as of commit run_synth.P1_SRC (the last commit before Project 3, DECISIONS.md AX2);
   Project B's own published numbers come from the project-b-final sources (DECISIONS.md, MP2), so
   the NONE build here is reported separately.
3. Peak GOPS per mode = 2 * N^2 * pairs * Fmax (median of the seeds; one MAC = 2 operations),
   and inferences per second for the N_ARR = 8 Pareto configurations = Fmax / model cycles per
   inference (accelerator cycles only; host work and bus transfers not included).
Writes results/mp_synth.json and copies the logs to results/synth_logs/mp/.
"""
import os
import shutil
import statistics
from concurrent.futures import ThreadPoolExecutor
import json

from scripts import run_synth as rs

OUT = "results/mp_synth.json"
LOGS = os.path.join(rs.ROOT, "results", "synth_logs", "mp")
IMPLS = {"NONE": 0, "MUX": 1, "BRICK": 2}
# flow -> (template, @OPTS@). "hybrid" = the accelerator's hybrid flow (rs.SOFT_MUL_PASS = booth)
PE_FLOWS = {"dsp": ("mp_pe.ys", ""), "nodsp": ("mp_pe.ys", "-nodsp"),
            "hybrid": ("mp_pe_hybrid.ys", rs.SOFT_MUL_PASS)}
ACC_IMPLS = ("NONE", "BRICK")
N_ACC = 8
PAIRS = {"P8": 1, "P4": 2, "P2": 4}


def pe_synth(impl, flow):
    out = os.path.join(rs.BUILD, f"mp_pe_{impl}_{flow}")
    template, opts = PE_FLOWS[flow]
    cells = rs.yosys(template, 0, out, opts, f"-set MP_IMPL {IMPLS[impl]}")
    return ("pe", impl, flow), out, cells, None


def acc_synth(impl, n=N_ACC, hybrid=False):
    """Project B's synth_ecp5(n) rule with MP_IMPL set; hybrid=True forces the hybrid flow."""
    ch = f"-set MP_IMPL {IMPLS[impl]}"
    if hybrid:
        out = os.path.join(rs.BUILD, f"mp_acc_N{n}_{impl}_hybrid")
        cells = rs.yosys("ecp5_hybrid.ys", n, out, rs.SOFT_MUL_PASS, ch)
        return ("acc", f"{impl}_hybrid", f"N{n}"), out, cells, (
            "hybrid flow forced (syn/ecp5_hybrid.ys: PPU multipliers on DSPs, PE multipliers in LUTs) for a "
            "like-for-like comparison with BRICK")
    out = os.path.join(rs.BUILD, f"mp_acc_N{n}_{impl}")
    cells = rs.yosys("ecp5.ys", n, out, "", ch)
    note = None
    if cells.get("MULT18X18D", 0) > rs.ECP5_DSP:
        note = (f"default mapping needs {cells['MULT18X18D']} MULT18X18D, more than the {rs.ECP5_DSP} of the "
                f"LFE5U-85F: resynthesised with syn/ecp5_hybrid.ys (PPU multipliers on DSPs, the PE "
                f"multipliers in LUTs, Yosys '{rs.SOFT_MUL_PASS}' pass)")
        out = os.path.join(rs.BUILD, f"mp_acc_N{n}_{impl}_hybrid")
        cells = rs.yosys("ecp5_hybrid.ys", n, out, rs.SOFT_MUL_PASS, ch)
    return ("acc", impl, f"N{n}"), out, cells, note


def summarise(key, out, cells, note, runs):
    ok = [r for r in runs if r[2] is not None]
    for r in runs:
        log = f"{out}_seed{r[1]}_pnr.log"
        if os.path.exists(log):
            shutil.copy(log, os.path.join(LOGS, f"{os.path.basename(out)}_seed{r[1]}_nextpnr.log"))
    shutil.copy(out + "_stat.txt", os.path.join(LOGS, f"{os.path.basename(out)}_yosys_stat.txt"))
    if not ok:
        return {"placed": False, "reason": runs[0][4].get("error") if runs else "no run", "yosys_cells": cells}
    util = ok[0][3]
    fm = [r[2] for r in ok]
    return {"placed": True, "seeds_placed": len(ok), "lut4": util.get("TRELLIS_COMB", 0),
            "flip_flops": util.get("TRELLIS_FF", 0), "mult18x18d": util.get("MULT18X18D", 0),
            "ebr": util.get("DP16KD", 0), "utilisation_same_all_seeds": all(r[3] == util for r in ok),
            "fmax_mhz_per_seed": {str(r[1]): r[2] for r in ok}, "fmax_mhz_median": statistics.median(fm),
            "fmax_mhz_best": max(fm), "fmax_mhz_worst": min(fm), "critical_path_seed1": ok[0][4],
            "yosys_cells": cells, "dsp_fallback": note,
            "seed_errors": {str(r[1]): r[4]["error"] for r in runs if r[2] is None}}


def main():
    # Project 1's numbers come from its own sources (run_synth.P1_SRC, extracted to build/p1_src), so
    # later projects' RTL edits cannot move them (Yosys/ABC mapping follows incidental naming).
    rs.use_tag(rs.P1_SRC, "p1_src")
    os.makedirs(rs.BUILD, exist_ok=True)
    os.makedirs(LOGS, exist_ok=True)
    with ThreadPoolExecutor(8) as ex:
        builds = list(ex.map(lambda a: pe_synth(*a), [(i, f) for i in IMPLS for f in PE_FLOWS]))
        builds += list(ex.map(acc_synth, ACC_IMPLS))
        builds.append(acc_synth("NONE", hybrid=True))
    print("mp-synth: Yosys done: " + ", ".join(
        f"{'/'.join(k[1:]) if k[0] == 'pe' else 'acc ' + '/'.join(k[1:])} {c.get('LUT4', 0)} LUT4 "
        f"{c.get('MULT18X18D', 0)} DSP" + (" (hybrid)" if note else "") for k, _, c, note in builds), flush=True)
    jobs = [(i, s) for i in range(len(builds)) for s in rs.SEEDS]
    workers = min(len(jobs), max(1, (os.cpu_count() or 4) - 2))
    pnr = list(ThreadPoolExecutor(workers).map(lambda j: rs.pnr(0, builds[j[0]][1], j[1]), jobs))
    res = {"device": "Lattice LFE5U-85F, CABGA381, speed grade 6",
           "fmax_label": "nextpnr post-route estimate (Lattice ECP5-85F, speed grade 6), median of "
                         f"{len(rs.SEEDS)} seeds, --freq 100 target",
           "lut4_definition": "nextpnr TRELLIS_COMB used (LUT4s, including those in CCU2C carry cells)",
           "source": "working-tree RTL (Project 1); Project B's published synthesis numbers come from the "
                     "project-b-final sources (results/synth.json)",
           "pe": {}, "accelerator": {}}
    for i, (key, out, cells, note) in enumerate(builds):
        runs = sorted((r for (j, _), r in zip(jobs, pnr) if j == i), key=lambda r: r[1])
        entry = summarise(key, out, cells, note, runs)
        if key[0] == "pe":
            res["pe"].setdefault(key[1], {})[key[2]] = entry
        else:
            res["accelerator"][key[1]] = {"n_arr": N_ACC, **entry}
    for flow in PE_FLOWS:
        base = res["pe"]["NONE"][flow]
        for impl in IMPLS:
            e = res["pe"][impl][flow]
            if e.get("placed") and base.get("placed"):
                e["lut4_vs_none"] = e["lut4"] / base["lut4"]
                e["fmax_vs_none"] = e["fmax_mhz_median"] / base["fmax_mhz_median"]
    acc = res["accelerator"]
    # LUT ratio only against the like-for-like NONE build (both with PE multipliers in LUTs)
    if acc["NONE_hybrid"].get("placed") and acc["BRICK"].get("placed"):
        acc["BRICK"]["lut4_vs_none_hybrid"] = acc["BRICK"]["lut4"] / acc["NONE_hybrid"]["lut4"]
        acc["BRICK"]["fmax_vs_none_hybrid"] = acc["BRICK"]["fmax_mhz_median"] / acc["NONE_hybrid"]["fmax_mhz_median"]
    if acc["NONE"].get("placed") and acc["BRICK"].get("placed"):
        acc["BRICK"]["fmax_vs_none"] = acc["BRICK"]["fmax_mhz_median"] / acc["NONE"]["fmax_mhz_median"]
    # peak throughput per mode and inferences/s for the Pareto configurations (N_ARR = 8)
    with open("results/mp_pareto.json") as f:
        par = json.load(f)
    derived = {"label": "at the median Fmax of the N_ARR = 8 accelerator build; one MAC = 2 operations; "
                        "accelerator compute only (host im2col, pooling, repacking and bus transfers not included)"}
    for impl in ACC_IMPLS:
        e = acc[impl]
        if not e.get("placed"):
            continue
        f = e["fmax_mhz_median"] * 1e6
        modes = PAIRS if impl != "NONE" else {"P8": 1}
        derived[impl] = {
            "fmax_mhz_median": e["fmax_mhz_median"],
            "peak_gops": {m: 2 * N_ACC * N_ACC * p * f / 1e9 for m, p in modes.items()},
            "inferences_per_s": {k: f / par["configs"][k]["cycles"]["8"]
                                 for k in (par["front_N8"] if impl != "NONE" else ["888"])}}
    res["derived"] = derived
    with open(OUT, "w") as fo:
        json.dump(res, fo, indent=1)
    pe = res["pe"]
    print("mp-synth: PE LUT4 (DSPs allowed / -nodsp / hybrid flow): " + "; ".join(
        f"{i} {pe[i]['dsp'].get('lut4')} / {pe[i]['nodsp'].get('lut4')} / {pe[i]['hybrid'].get('lut4')}"
        for i in IMPLS)
        + "; accelerator N8: " + "; ".join(
        f"{i} {acc[i].get('lut4')} LUT4 {acc[i].get('fmax_mhz_median', 0):.2f} MHz" for i in acc)
        + f" -> {OUT}")


if __name__ == "__main__":
    main()
