"""Project 1 stretch goal S2 (MIXPREC_PLAN.md MP8): bit-serial PE comparison, P8 to P2.

Area, same flow (the comparison): rtl/stretch/pe_serial.v (weight bits walked MSB plane first, with
the same accumulator handoff and drain interface as pe; unit-tested by tb/unit/tb_pe_serial.sv +
scripts/check_pe_serial.py) in syn/pe_serial_wrap.v, synthesised with the accelerator's hybrid flow
(syn/mp_pe_serial_hybrid.ys: the steps of syn/mp_pe_hybrid.ys) and nextpnr seeds 1-5, against the
NONE, MUX and BRICK "hybrid" PE rows of results/mp_synth.json (same flow, same wrapper style, all
with their drain path).
Lower bound (the earlier figures, kept unchanged): the serial PE as committed in b698a6a, which had
no drain path, rebuilt from that commit's own sources (git show into build/) with its template
(plain synth_ecp5 -nodsp), against the -nodsp NONE / MUX / BRICK rows. Rebuilding from the commit
rather than from a parameter keeps the netlist, and so nextpnr's placement, identical to that run.
Cycles per MNIST inference at N_ARR = 8 from the cycle model: a bit-serial array at the same N_ARR
streams K once per weight bit plane (gemm_perf with k_steps = b * K); MUX and BRICK use mp_perf
(k_steps = ceil(K / pairs), exact against the RTL on both); NONE has P8 only, so it runs every
configuration at 8 bits. The serial PE is not integrated into the accelerator, so its cycles are
modelled, not measured. Area x cycles uses the PE LUT4 count only (buffers, feeders and PPU are the
same in every array). Writes results/mp_stretch_s2.json.
"""
import json
import os
import shutil
import statistics
import subprocess

from model.cycle_model import gemm_perf, mp_perf
from scripts import run_synth as rs
from scripts.mp_pareto import all_cfgs, cfg_key, net_dims

OUT = "results/mp_stretch_s2.json"
N = 8
LB_COMMIT = "b698a6a"     # MP8: the serial PE without a drain path
LB_FILES = ("rtl/stretch/pe_serial.v", "syn/pe_serial_wrap.v", "syn/mp_pe_serial.ys")
LOGS = os.path.join(rs.ROOT, "results", "synth_logs", "mp")
PES = ("NONE", "MUX", "BRICK")


def write_if_changed(path, text):
    """Keep mtimes (and so the Yosys / nextpnr caches) when the content is the same."""
    if not os.path.exists(path) or open(path).read() != text:
        with open(path, "w") as f:
            f.write(text)


def place(out, keep_logs=False):
    runs = [rs.pnr(0, out, s) for s in rs.SEEDS]
    ok = [r for r in runs if r[2] is not None]
    if keep_logs:
        for r in runs:
            log = f"{out}_seed{r[1]}_pnr.log"
            if os.path.exists(log):
                shutil.copy(log, os.path.join(LOGS, f"{os.path.basename(out)}_seed{r[1]}_nextpnr.log"))
    return {"lut4": ok[0][3].get("TRELLIS_COMB", 0), "flip_flops": ok[0][3].get("TRELLIS_FF", 0),
            "fmax_mhz_per_seed": {str(r[1]): r[2] for r in ok},
            "fmax_mhz_median": statistics.median(r[2] for r in ok)}, len(ok)


def lower_bound():
    """The b698a6a serial PE (no drain path), from that commit's sources, plain -nodsp, seeds 1-5."""
    d = os.path.join(rs.BUILD, f"s2_{LB_COMMIT}")
    for f in LB_FILES:
        os.makedirs(os.path.join(d, os.path.dirname(f)), exist_ok=True)
        src = subprocess.run(["git", "show", f"{LB_COMMIT}:{f}"], cwd=rs.ROOT, check=True,
                             capture_output=True, text=True).stdout
        write_if_changed(os.path.join(d, f), src)
    tpl = open(os.path.join(d, "syn", "mp_pe_serial.ys")).read()
    write_if_changed(os.path.join(d, "run.ys"), tpl.replace("@OPTS@", "-nodsp").replace("@OUT@", "out"))
    out = os.path.join(d, "out")
    ins = [os.path.join(d, x) for x in (*LB_FILES, "run.ys")]
    outs = [out + "_stat.txt", out + ".json"]
    if not (all(os.path.exists(o) for o in outs)
            and min(os.path.getmtime(o) for o in outs) > max(os.path.getmtime(i) for i in ins)):
        # run inside the extracted tree, so every path Yosys records is the same as in b698a6a
        r = subprocess.run(["yosys", "-q", "-l", "yosys.log", "-s", "run.ys"], cwd=d, env=rs.ENV,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if r.returncode:
            raise SystemExit(f"mp-stretch-s2: lower-bound Yosys run failed, see {d}/yosys.log")
    shutil.copy(out + "_stat.txt", os.path.join(LOGS, "mp_pe_serial_nodsp_yosys_stat.txt"))
    res, n_ok = place(out)
    res["yosys_cells"] = rs.parse_stat(out + "_stat.txt")
    return res, n_ok


def same_flow():
    """The serial PE with its drain path, the accelerator's hybrid flow, seeds 1-5."""
    out = os.path.join(rs.BUILD, "mp_pe_serial_hybrid")
    cells = rs.yosys("mp_pe_serial_hybrid.ys", 0, out, rs.SOFT_MUL_PASS)
    shutil.copy(out + "_stat.txt", os.path.join(LOGS, "mp_pe_serial_hybrid_yosys_stat.txt"))
    res, n_ok = place(out, keep_logs=True)
    res["yosys_cells"] = cells
    return res, n_ok


def main():
    os.makedirs(LOGS, exist_ok=True)
    serial, lb_ok = lower_bound()
    serial_h, h_ok = same_flow()
    syn = json.load(open("results/mp_synth.json"))["pe"]
    pes = {k: {"lut4": syn[k]["nodsp"]["lut4"], "fmax_mhz_median": syn[k]["nodsp"]["fmax_mhz_median"]} for k in PES}
    pes["SERIAL"] = {"lut4": serial["lut4"], "fmax_mhz_median": serial["fmax_mhz_median"]}
    pes_h = {k: {"lut4": syn[k]["hybrid"]["lut4"], "flip_flops": syn[k]["hybrid"]["flip_flops"],
                 "fmax_mhz_median": syn[k]["hybrid"]["fmax_mhz_median"]} for k in PES}
    pes_h["SERIAL"] = {"lut4": serial_h["lut4"], "flip_flops": serial_h["flip_flops"],
                       "fmax_mhz_median": serial_h["fmax_mhz_median"]}
    dims = net_dims()
    configs = {}
    for cfg in all_cfgs():
        par = sum(mp_perf(M, Nn, K, N, bits=b, raw=raw)["cycles"] for (_, M, Nn, K, raw), b in zip(dims, cfg))
        ser = sum(gemm_perf(M, Nn, K, N, k_steps=b * K, raw=raw)["cycles"] for (_, M, Nn, K, raw), b in zip(dims, cfg))
        p8 = sum(mp_perf(M, Nn, K, N, bits=8, raw=raw)["cycles"] for (_, M, Nn, K, raw) in dims)
        cyc = {"NONE": p8, "MUX": par, "BRICK": par, "SERIAL": ser}
        sf = {k: {"cycles": c, "lut4_cycles": pes_h[k]["lut4"] * c, "time_us": c / pes_h[k]["fmax_mhz_median"]}
              for k, c in cyc.items()}
        for k in PES:
            sf[k]["lut4_cycles_over_serial"] = sf[k]["lut4_cycles"] / sf["SERIAL"]["lut4_cycles"]
        configs[cfg_key(cfg)] = {"cycles_brick": par, "cycles_serial": ser, "serial_over_brick": ser / par,
                                 "lut4_cycles_brick": pes["BRICK"]["lut4"] * par,
                                 "lut4_cycles_serial": pes["SERIAL"]["lut4"] * ser,
                                 "time_us_brick": par / pes["BRICK"]["fmax_mhz_median"],
                                 "time_us_serial": ser / pes["SERIAL"]["fmax_mhz_median"],
                                 "same_flow": sf}
    res = {"label": "PE alone, ECP5 -nodsp, nextpnr post-route estimate (median of 5 seeds); cycles per MNIST "
                    f"inference at N_ARR = {N} from the cycle model (serial: k_steps = b * K, not built into the "
                    "array); accelerator cycles only; time_us uses the PE-alone Fmax (an upper bound for an array)",
           "label_same_flow": "PE alone with its drain path, ECP5 hybrid flow as inside the accelerator (soft "
                              "multipliers, Yosys booth pass), nextpnr post-route estimate (median of 5 seeds); "
                              f"cycles per MNIST inference at N_ARR = {N} from the cycle model (NONE: P8 only, "
                              "every configuration at 8 bits; MUX = BRICK: k_steps = ceil(K / pairs); serial: "
                              "k_steps = b * K, not built into the array); accelerator cycles only; time_us uses "
                              "the PE-alone Fmax (an upper bound for an array)",
           "label_lower_bound": f"serial_pe, pe_nodsp and the configs' non-same_flow fields: -nodsp, PE alone, the "
                                f"serial PE without a drain path (rebuilt from {LB_COMMIT}'s sources), so a lower "
                                "bound for the serial PE; NONE, MUX and BRICK -nodsp have theirs",
           "serial_pe": serial, "pe_nodsp": pes,
           "serial_pe_lower_bound_source": {"commit": LB_COMMIT, "files": list(LB_FILES), "seeds_placed": lb_ok},
           "serial_pe_same_flow": {**serial_h, "seeds_placed": h_ok,
                                   "template": "syn/mp_pe_serial_hybrid.ys", "wrapper": "syn/pe_serial_wrap.v"},
           "pe_same_flow": pes_h,
           "unit_test": json.load(open("results/mp_pe_serial.json")),
           "configs": configs}
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    u = {k: configs[k]["same_flow"] for k in ("888", "444", "222")}
    print(f"mp-stretch-s2: same flow (hybrid, with drain path): serial PE {serial_h['lut4']} LUT4 / "
          f"{serial_h['fmax_mhz_median']:.1f} MHz vs BRICK {pes_h['BRICK']['lut4']}; LUT4 x cycles BRICK / serial "
          + ", ".join(f"{k} {v['BRICK']['lut4_cycles_over_serial']:.2f}" for k, v in u.items())
          + f"; lower bound ({LB_COMMIT}, -nodsp) {serial['lut4']} LUT4 / {serial['fmax_mhz_median']:.1f} MHz -> {OUT}")
    if lb_ok != len(rs.SEEDS) or h_ok != len(rs.SEEDS):
        raise SystemExit("mp-stretch-s2: a seed failed to place")


if __name__ == "__main__":
    main()
