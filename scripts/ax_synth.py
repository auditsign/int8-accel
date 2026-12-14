"""Project 3 synthesis (APPROX_PLAN.md AX6, AX-O7), Lattice ECP5 LFE5U-85F with the Project B flow.

1. PE alone (syn/pe_wrap.v, every input registered) for each of the 9 multipliers (AXM 0..8; DRUM_RC
   with its AXK register), two flows, nextpnr seeds 1-5 each:
     nodsp  synth_ecp5 -nodsp (syn/ax_pe.ys): every multiplier in LUTs. The plan's flow and the
            headline: DSPs would hide the multiplier savings.
     booth  Project B's soft-multiplier flow (syn/ax_pe_booth.ys, the N_ARR = 16 build's steps): the
            Yosys Booth pass on every soft multiplier. A reference: plain -nodsp runs no Booth pass,
            so its EXACT PE is not the smallest exact soft multiplier Yosys builds.
   plus EXACT with DSPs allowed (synth_ecp5, the multiplier in one MULT18X18D).
2. Full accelerator (syn/accel_wrap.v) at N_ARR = 8 for EXACT, DRUM4 and DRUM_RC with -nodsp
   (syn/ecp5.ys, @OPTS@ = -nodsp: the PE multipliers and the PPU's multipliers in LUTs), and EXACT
   with DSPs allowed (the flow Project B reports; built here from the working-tree RTL, so it is
   not Project B's published figure, which comes from project-b-final).
LUT4 = nextpnr TRELLIS_COMB used (including the LUTs of CCU2C carry cells), Fmax = nextpnr
post-route estimate, median of the seeds. No power figures.
--part pe | acc | all (default all). AX5's cost proxy reads the PE part. Writes results/ax_synth.json
(the parts not run are kept) and copies the logs to results/synth_logs/ax/. Sources: the AX6 commit
(run_synth.AX_SRC, extracted to build/ax_src), not the working tree.
"""
import argparse
import json
import os
import shutil
import statistics
from concurrent.futures import ThreadPoolExecutor

from ml.ax import cores
from scripts import run_synth as rs

OUT = "results/ax_synth.json"
LOGS = os.path.join(rs.ROOT, "results", "synth_logs", "ax")
N_ACC = 8
PE_FLOWS = {"nodsp": ("ax_pe.ys", "-nodsp"), "booth": ("ax_pe_booth.ys", rs.SOFT_MUL_PASS), "dsp": ("ax_pe.ys", "")}
ACC_BUILDS = (("EXACT", "nodsp"), ("DRUM4", "nodsp"), ("DRUM_RC", "nodsp"), ("EXACT", "dsp"))


def pe_builds():
    out = [(name, flow) for name in cores.NAMES for flow in ("nodsp", "booth")]
    return out + [("EXACT", "dsp")]


def pe_synth(name, flow):
    out = os.path.join(rs.BUILD, f"ax_pe_{name}_{flow}")
    template, opts = PE_FLOWS[flow]
    cells = rs.yosys(template, 0, out, opts, f"-set AXM {cores.AXM_CODE[name]}")
    return ("pe", name, flow), out, cells


def acc_synth(name, flow):
    out = os.path.join(rs.BUILD, f"ax_acc_N{N_ACC}_{name}_{flow}")
    cells = rs.yosys("ecp5.ys", N_ACC, out, "-nodsp" if flow == "nodsp" else "", f"-set AXM {cores.AXM_CODE[name]}")
    return ("acc", name, flow), out, cells


def summarise(out, cells, runs):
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
            "yosys_cells": cells, "seed_errors": {str(r[1]): r[4]["error"] for r in runs if r[2] is None}}


def run_builds(builds):
    jobs = [(i, s) for i in range(len(builds)) for s in rs.SEEDS]
    workers = min(len(jobs), max(1, (os.cpu_count() or 4) - 2))
    pnr = list(ThreadPoolExecutor(workers).map(lambda j: rs.pnr(0, builds[j[0]][1], j[1]), jobs))
    out = {}
    for i, (key, path, cells) in enumerate(builds):
        runs = sorted((r for (j, _), r in zip(jobs, pnr) if j == i), key=lambda r: r[1])
        out[key] = summarise(path, cells, runs)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=["pe", "acc", "all"])
    args = ap.parse_args()
    # Project 3's numbers come from its own sources (run_synth.AX_SRC, the AX6 commit, extracted to
    # build/ax_src), as Project B's and Project 1's do, so later RTL edits cannot move them.
    rs.use_tag(rs.AX_SRC, "ax_src")
    os.makedirs(rs.BUILD, exist_ok=True)
    os.makedirs(LOGS, exist_ok=True)
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    res.update({"device": "Lattice LFE5U-85F, CABGA381, speed grade 6",
                "fmax_label": "nextpnr post-route estimate (Lattice ECP5-85F, speed grade 6), median of "
                              f"{len(rs.SEEDS)} seeds, --freq 100 target",
                "lut4_definition": "nextpnr TRELLIS_COMB used (LUT4s, including those in CCU2C carry cells)",
                "flows": {"nodsp": "synth_ecp5 -nodsp: every multiplier in LUTs (the plan's flow; headline)",
                          "booth": "Project B's soft-multiplier flow (syn/ecp5_hybrid.ys steps): Yosys Booth pass "
                                   "on every soft multiplier; reference",
                          "dsp": "synth_ecp5 with DSPs allowed; reference (DSPs hide multiplier savings)"},
                "source": "Project 3's sources at the AX6 commit (run_synth.AX_SRC) with AXM set; Project B's "
                          "published synthesis numbers come from the project-b-final sources (results/synth.json)"})
    if args.part in ("pe", "all"):
        with ThreadPoolExecutor(8) as ex:
            builds = list(ex.map(lambda a: pe_synth(*a), pe_builds()))
        done = run_builds(builds)
        pe = {}
        for (_, name, flow), e in done.items():
            pe.setdefault(name, {})[flow] = e
        for flow in ("nodsp", "booth"):
            base = pe["EXACT"][flow]
            for name in cores.NAMES:
                e = pe[name][flow]
                if e.get("placed") and base.get("placed"):
                    e["lut4_vs_exact"] = e["lut4"] / base["lut4"]
                    e["lut4_saving_vs_exact"] = 1 - e["lut4"] / base["lut4"]
                    e["fmax_vs_exact"] = e["fmax_mhz_median"] / base["fmax_mhz_median"]
        res["pe"] = {n: pe[n] for n in cores.NAMES}
        print("ax-synth PE LUT4 (-nodsp / booth flow), median Fmax -nodsp: " + "; ".join(
            f"{n} {pe[n]['nodsp'].get('lut4')} / {pe[n]['booth'].get('lut4')}, "
            f"{pe[n]['nodsp'].get('fmax_mhz_median', 0):.1f} MHz" for n in cores.NAMES), flush=True)
    if args.part in ("acc", "all"):
        with ThreadPoolExecutor(4) as ex:
            builds = list(ex.map(lambda a: acc_synth(*a), ACC_BUILDS))
        done = run_builds(builds)
        acc = {f"{name}_{flow}": {"axm": name, "flow": flow, "n_arr": N_ACC, **e}
               for (_, name, flow), e in done.items()}
        base = acc["EXACT_nodsp"]
        for k in ("DRUM4_nodsp", "DRUM_RC_nodsp"):
            if acc[k].get("placed") and base.get("placed"):
                acc[k]["lut4_vs_exact_nodsp"] = acc[k]["lut4"] / base["lut4"]
                acc[k]["fmax_vs_exact_nodsp"] = acc[k]["fmax_mhz_median"] / base["fmax_mhz_median"]
        res["accelerator"] = acc
        print("ax-synth accelerator N8: " + "; ".join(
            f"{k} {v.get('lut4')} LUT4 {v.get('mult18x18d')} DSP {v.get('fmax_mhz_median', 0):.2f} MHz"
            if v.get("placed") else f"{k} not placed ({v.get('reason')})" for k, v in acc.items()), flush=True)
    res["pass"] = bool("pe" in res and all(res["pe"][n]["nodsp"].get("placed") for n in cores.NAMES)
                       and ("accelerator" not in res or all("placed" in v for v in res["accelerator"].values())))
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    print(f"ax-synth ({args.part}) -> {OUT}")


if __name__ == "__main__":
    main()
