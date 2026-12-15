"""Phase 8: ECP5 (Yosys + nextpnr) and xc7 (Yosys estimate) implementation of accel_wrap for
N_ARR = 4, 8, 16, plus derived throughput figures.

ECP5: synth_ecp5 (syn/ecp5.ys), then nextpnr-ecp5 --85k --package CABGA381 --speed 6 --freq 100
--timing-allow-fail with seeds 1-5. If Yosys maps more MULT18X18D than the LFE5U-85F has (156),
the size is resynthesised with syn/ecp5_hybrid.ys: only multipliers with both operands >= 10 bits
(the PPU's) go to DSPs, the PE's 8-bit x 8-bit multipliers become soft logic (SOFT_MUL_PASS). If
no seed places, the size is recorded as not fitting, with nextpnr's error and the Yosys cell counts.
A nextpnr report newer than its netlist is reused (make clean removes them).
xc7: synth_xilinx -family xc7 (syn/xc7.ys), labelled "Yosys synthesis estimate, no place and route".

Derived, per size, at the median post-route Fmax (nextpnr estimate):
  peak GOPS      = 2 N^2 Fmax / 1e9
  achieved GOPS  = 2 MACs / (cycles / Fmax) on MNIST (results/net_N<n>.json, one inference)
  inferences/s   = Fmax / cycles                       (accelerator compute only)
                 = Fmax / (cycles + bus words)          (with bus transfers: every A/B/P/register
                   write and C read of the command scripts at one 32-bit word per cycle)
  GOPS per 1,000 LUTs = GOPS / (LUT4 / 1000), LUT4 = nextpnr TRELLIS_COMB used (includes the LUTs
                   of CCU2C carry cells)
Host im2col and pooling are not included in any figure.

Writes results/synth.json; logs in results/synth_logs/ (Yosys logs gzipped, nextpnr logs plain).
"""
import gzip
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from glob import glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "tools", "oss-cad-suite", "bin")
BUILD = os.path.join(ROOT, "build", "synth")
LOGS = os.path.join(ROOT, "results", "synth_logs")
# Source tree read by Yosys and the working directory of every tool run. Project B's synthesis
# (this script's main and stretch S4) uses the tagged tree, see use_tag(); Project 1 (MP6) uses P1_SRC;
# Project 3 (AX6, scripts/ax_synth.py) uses AX_SRC; stretch goals that compare variants build both
# sides from the working tree.
SRC = ROOT
PB_TAG = "project-b-final"
# Project 1's synthesis sources: the last commit before Project 3 (its rtl/ and syn/ differ from
# 598e5b7, which produced results/mp_synth.json and mp_stretch_s2.json, only in comments).
P1_SRC = "4670de7"
# Project 3's synthesis sources (scripts/ax_synth.py), so later RTL edits cannot move results/ax_synth.json,
# which AX5's cost proxy also reads. First the AX6 commit (a684b4f); since review item 2 the commit that
# added the exact area controls EXACT_SM and TRUNC0 (321eb5a), which reproduces every AX6 PE number.
AX_SRC = "321eb5a"
SIZES = (4, 8, 16)
SEEDS = (1, 2, 3, 4, 5)
ECP5_DSP = 156          # MULT18X18D on the LFE5U-85F
SOFT_MUL_PASS = "booth"     # Yosys Booth pass for the soft PE multipliers in the hybrid flow
NEXTPNR = ["--85k", "--package", "CABGA381", "--speed", "6", "--freq", "100", "--timing-allow-fail"]
ENV = dict(os.environ, PATH=BIN + os.pathsep + os.environ.get("PATH", ""))


PNR_TIMEOUT_S = 3 * 3600   # one nextpnr seed; a router that never converges becomes a seed error


def use_tag(tag=PB_TAG, name="pb_tag"):
    """Synthesise the rtl/ and syn/ of a git tag (or commit) instead of the working tree.

    Yosys/ABC technology mapping depends on incidental naming in the sources, so any later edit
    to the RTL (even one that leaves the default-parameter logic unchanged, as Project 1's MP_IMPL
    does) can move LUT counts and Fmax. Project B's published synthesis numbers therefore come from
    the tagged sources, extracted into build/pb_tag and read there as rtl/*.v exactly as in Phase 8
    (verified to reproduce the committed N8 Yosys stat and seed-1 Fmax exactly). DECISIONS.md, MP2.
    Project 1's synthesis (scripts/mp_synth.py) reads P1_SRC the same way, into build/p1_src
    (DECISIONS.md, AX2), so Project 3's RTL edits cannot move Project 1's numbers either.
    """
    global SRC
    dst = os.path.join(ROOT, "build", name)
    rev = subprocess.run(["git", "rev-parse", f"{tag}^{{commit}}"], cwd=ROOT, capture_output=True,
                         text=True, check=True).stdout.strip()
    marker = os.path.join(dst, ".tag_commit")
    if not (os.path.exists(marker) and open(marker).read().strip() == rev):
        os.makedirs(dst, exist_ok=True)
        arc = subprocess.run(["git", "archive", tag, "rtl", "syn"], cwd=ROOT, capture_output=True, check=True)
        subprocess.run(["tar", "-x", "-C", dst], input=arc.stdout, check=True)
        with open(marker, "w") as f:
            f.write(rev + "\n")
    SRC = dst
    return dst


def sh(cmd, log=None, timeout=None):
    try:
        r = subprocess.run(cmd, cwd=SRC, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                           timeout=timeout)
    except subprocess.TimeoutExpired:
        if log:
            with open(log, "a") as f:
                f.write(f"\nERROR: run_synth.py stopped this run after {timeout} s\n")
        raise RuntimeError(f"{' '.join(cmd[:2])} timed out after {timeout} s ({log or ''})")
    if r.returncode != 0:
        tail = "\n".join(r.stdout.splitlines()[-15:])
        raise RuntimeError(f"{' '.join(cmd[:2])} failed ({log or ''}):\n{tail}")
    return r.stdout


def yosys(template, n, out, opts="", chparam=""):
    """Run a Yosys template unless its outputs are newer than the script and every source.
    chparam: extra "-set NAME value" pairs for the top's chparam (Project 1); templates without
    @CHPARAM@ (the tagged Project B ones) ignore it."""
    srcs = sorted(glob(os.path.join(SRC, "rtl", "*.v")) + glob(os.path.join(SRC, "rtl", "*.vh"))
                  + glob(os.path.join(SRC, "rtl", "mp", "*.v")) + glob(os.path.join(SRC, "rtl", "ax", "*.v")))
    rtl = " ".join(os.path.relpath(p, SRC) for p in srcs if p.endswith(".v"))
    with open(os.path.join(SRC, "syn", template)) as f:
        script = f.read()
    script = (script.replace("@RTL@", rtl).replace("@N_ARR@", str(n)).replace("@OPTS@", opts)
              .replace("@CHPARAM@", chparam)
              .replace("@OUT@", os.path.relpath(out, SRC)))
    ys = out + ".ys"
    old = open(ys).read() if os.path.exists(ys) else None
    if old != script:
        with open(ys, "w") as f:
            f.write(script)
    outs = [out + "_stat.txt", out + "_yosys.log"] + ([out + ".json"] if "-json" in script else [])
    # the wrapper / stand-alone sources the template reads, besides rtl/ (e.g. syn/accel_wrap.v)
    reads = sorted(set(re.findall(r"\b((?:syn|rtl/stretch)/\w+\.v)\b", script)))
    ins = srcs + [ys] + [os.path.join(SRC, r) for r in reads]
    if not (all(os.path.exists(o) for o in outs)
            and min(os.path.getmtime(o) for o in outs) > max(os.path.getmtime(i) for i in ins)):
        sh(["yosys", "-q", "-l", out + "_yosys.log", "-s", ys], log=ys)
    return parse_stat(out + "_stat.txt")


def parse_stat(path):
    cells = {}
    with open(path) as f:
        for ln in f:
            m = re.match(r"^\s+(\d+)\s+([A-Za-z0-9_$]+)\s*$", ln)
            if m and m.group(2) not in ("wires", "cells", "ports"):
                cells[m.group(2)] = int(m.group(1))
    return cells


def synth_ecp5(n):
    out = os.path.join(BUILD, f"ecp5_N{n}")
    cells = yosys("ecp5.ys", n, out)
    note = None
    if cells.get("MULT18X18D", 0) > ECP5_DSP:
        note = (f"default mapping needs {cells['MULT18X18D']} MULT18X18D, more than the {ECP5_DSP} of the "
                f"LFE5U-85F: resynthesised with syn/ecp5_hybrid.ys (PPU multipliers on DSPs, the PE's 8-bit "
                f"x 8-bit multipliers in LUTs" + (f", Yosys '{SOFT_MUL_PASS}' pass" if SOFT_MUL_PASS else "") + ")")
        out = os.path.join(BUILD, f"ecp5_N{n}_hybrid")
        cells = yosys("ecp5_hybrid.ys", n, out, SOFT_MUL_PASS)
    return n, out, cells, note


def pnr(n, out, seed):
    rep = f"{out}_seed{seed}_report.json"
    log = f"{out}_seed{seed}_pnr.log"
    fresh = os.path.exists(rep) and os.path.getmtime(rep) > os.path.getmtime(out + ".json")
    if not fresh:
        try:
            sh(["nextpnr-ecp5", "-q", *NEXTPNR, "--seed", str(seed), "--json", out + ".json", "--report",
                rep, "-l", log], log=log, timeout=PNR_TIMEOUT_S)
        except RuntimeError:
            err = [ln.strip() for ln in open(log) if ln.startswith("ERROR")]
            return n, seed, None, {}, {"error": err[-1] if err else "nextpnr failed"}
    with open(rep) as f:
        r = json.load(f)
    fmax = min(v["achieved"] for v in r["fmax"].values())
    util = {k: v["used"] for k, v in r["utilization"].items() if v["used"]}
    cp = r["critical_paths"][0]["path"] if r.get("critical_paths") else []
    crit = {"from": cp[0]["from"]["cell"], "to": cp[-1]["to"]["cell"],
            "delay_ns": sum(p["delay"] for p in cp)} if cp else None
    return n, seed, fmax, util, crit


def xc7(n):
    out = os.path.join(BUILD, f"xc7_N{n}")
    return n, out, yosys("xc7.ys", n, out)


def gz(src, dst):
    with open(src, "rb") as fi, gzip.open(dst, "wb", compresslevel=9) as fo:
        shutil.copyfileobj(fi, fo)


def main():
    use_tag()           # Project B's numbers come from the tagged sources (see use_tag)
    os.makedirs(BUILD, exist_ok=True)
    os.makedirs(LOGS, exist_ok=True)
    with ThreadPoolExecutor(6) as ex:
        ecp = list(ex.map(synth_ecp5, SIZES))
        xcf = [ex.submit(xc7, n) for n in SIZES]
        print("synth: Yosys ECP5 done: " + ", ".join(
            f"N{n} {c.get('LUT4', 0)} LUT4 / {c.get('MULT18X18D', 0)} DSP / {c.get('DP16KD', 0)} EBR"
            + (" (hybrid DSP mapping)" if note else "") for n, _, c, note in ecp))
        jobs = [(n, out, s) for n, out, _, _ in ecp for s in SEEDS]
        pnr_res = list(ThreadPoolExecutor(min(len(jobs), max(1, os.cpu_count() - 2))).map(lambda j: pnr(*j), jobs))
        xcr = [f.result() for f in xcf]

    res = {"device": "Lattice LFE5U-85F, CABGA381, speed grade 6",
           "fmax_label": "nextpnr post-route estimate (Lattice ECP5-85F, speed grade 6), "
                         f"{len(SEEDS)} seeds, --freq 100 target",
           "xc7_label": "Yosys synthesis estimate, no place and route (synth_xilinx -family xc7)",
           "lut4_definition": "nextpnr TRELLIS_COMB used (LUT4s, including those in CCU2C carry cells)",
           "derived_label": "at the median Fmax; accelerator compute only unless 'with bus' (one 32-bit "
                            "bus word per cycle); host im2col/pooling not included",
           "sizes": {}}
    for n, out, cells, note in ecp:
        allruns = sorted([r for r in pnr_res if r[0] == n], key=lambda r: r[1])
        runs = [r for r in allruns if r[2] is not None]
        for s in SEEDS:
            if os.path.exists(f"{out}_seed{s}_pnr.log"):
                shutil.copy(f"{out}_seed{s}_pnr.log", os.path.join(LOGS, f"ecp5_N{n}_seed{s}_nextpnr.log"))
        gz(out + "_yosys.log", os.path.join(LOGS, f"ecp5_N{n}_yosys.log.gz"))
        shutil.copy(out + "_stat.txt", os.path.join(LOGS, f"ecp5_N{n}_yosys_stat.txt"))
        if note:      # keep the default-flow cell counts that triggered the fallback
            shutil.copy(os.path.join(BUILD, f"ecp5_N{n}_stat.txt"),
                        os.path.join(LOGS, f"ecp5_N{n}_default_flow_yosys_stat.txt"))
        xout = os.path.join(BUILD, f"xc7_N{n}")
        gz(xout + "_yosys.log", os.path.join(LOGS, f"xc7_N{n}_yosys.log.gz"))
        shutil.copy(xout + "_stat.txt", os.path.join(LOGS, f"xc7_N{n}_yosys_stat.txt"))
        xc = next(c for m, _, c in xcr if m == n)
        xentry = {
            "lut": sum(v for k, v in xc.items() if re.fullmatch(r"LUT[1-6]", k)),
            "flip_flops": sum(v for k, v in xc.items() if re.fullmatch(r"FD[A-Z]*", k)),
            "dsp48e1": xc.get("DSP48E1", 0),
            "ramb36e1": xc.get("RAMB36E1", 0), "ramb18e1": xc.get("RAMB18E1", 0),
            "carry4": xc.get("CARRY4", 0), "yosys_cells": xc,
        }
        if not runs:
            reason = allruns[0][4]["error"] if allruns else "no run"
            res["sizes"][str(n)] = {
                "ecp5": {"fits": False, "reason": f"no seed placed on the LFE5U-85F: {reason}",
                         "yosys_cells": cells, "dsp_fallback": note,
                         "seed_errors": {str(r[1]): r[4]["error"] for r in allruns}},
                "xc7": xentry}
            print(f"  N_ARR={n}: ECP5 does not fit ({reason}); xc7 {xentry['lut']} LUT")
            continue
        fm = [r[2] for r in runs]
        util = runs[0][3]
        same_util = all(r[3] == util for r in runs)
        lut4 = util.get("TRELLIS_COMB", 0)
        dsp = util.get("MULT18X18D", 0) + util.get("ALU54B", 0)
        with open(os.path.join(ROOT, "results", f"net_N{n}.json")) as f:
            pi = json.load(f)["per_inference"]
        fmed = statistics.median(fm)
        hz = fmed * 1e6
        peak = 2 * n * n * hz / 1e9
        ach = 2 * pi["macs"] * hz / pi["cycles"] / 1e9
        entry = {
            "ecp5": {
                "fits": True, "seeds_placed": len(runs),
                "seed_errors": {str(r[1]): r[4]["error"] for r in allruns if r[2] is None},
                "lut4": lut4, "flip_flops": util.get("TRELLIS_FF", 0),
                "mult18x18d": util.get("MULT18X18D", 0), "dsp_total": dsp, "ebr": util.get("DP16KD", 0),
                "io": util.get("TRELLIS_IO", 0), "nextpnr_utilisation": util,
                "utilisation_same_all_seeds": same_util,
                "yosys_cells": cells, "multipliers": "PE multipliers in LUTs (Booth), PPU multipliers "
                "on MULT18X18D (syn/ecp5_hybrid.ys)" if note else
                ("DSP (MULT18X18D)" if cells.get("MULT18X18D", 0) else "LUTs"),
                "dsp_fallback": note,
                "fmax_mhz_per_seed": {str(r[1]): r[2] for r in runs},
                "fmax_mhz_median": fmed, "fmax_mhz_best": max(fm), "fmax_mhz_worst": min(fm),
                "meets_100mhz": [r[2] >= 100 for r in runs],
                "critical_path_seed1": runs[0][4],
            },
            "xc7": xentry,
            "derived": {
                "cycles_per_inference": pi["cycles"], "macs_per_inference": pi["macs"],
                "bus_words_per_inference": pi["bus_words"],
                "peak_gops": peak, "achieved_gops_mnist": ach,
                "inferences_per_s_compute": hz / pi["cycles"],
                "inferences_per_s_with_bus": hz / (pi["cycles"] + pi["bus_words"]),
                "latency_us_compute": pi["cycles"] / fmed,
                "latency_us_with_bus": (pi["cycles"] + pi["bus_words"]) / fmed,
                "peak_gops_per_klut": peak / (lut4 / 1000.0),
                "achieved_gops_per_klut": ach / (lut4 / 1000.0),
                "mac_utilisation_mnist": pi["utilisation"],
            },
        }
        res["sizes"][str(n)] = entry
        e, d = entry["ecp5"], entry["derived"]
        print(f"  N_ARR={n}: ECP5 {e['lut4']} LUT4, {e['flip_flops']} FF, {e['dsp_total']} DSP, "
              f"{e['ebr']} EBR, Fmax median {fmed:.1f} / best {max(fm):.1f} MHz; xc7 "
              f"{entry['xc7']['lut']} LUT, {entry['xc7']['dsp48e1']} DSP48; peak {peak:.2f} GOPS, "
              f"MNIST {ach:.2f} GOPS, {d['inferences_per_s_compute']:.0f} inf/s compute, "
              f"{d['inferences_per_s_with_bus']:.0f} with bus")
    res["pass"] = all(str(n) in res["sizes"] for n in SIZES)
    with open(os.path.join(ROOT, "results", "synth.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(f"synth: {'PASS' if res['pass'] else 'FAIL'} -> results/synth.json, logs in results/synth_logs/")
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
