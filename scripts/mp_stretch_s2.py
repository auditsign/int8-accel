"""Project 1 stretch goal S2 (MIXPREC_PLAN.md MP8): bit-serial PE comparison, P8 to P2.

Area: rtl/stretch/pe_serial.v (weight bits walked MSB plane first; unit-tested by
tb/unit/tb_pe_serial.sv + scripts/check_pe_serial.py) synthesised alone in syn/pe_serial_wrap.v
with the MP6 PE flow (synth_ecp5 -nodsp, nextpnr seeds 1-5), against the NONE, MUX and BRICK PEs
of results/mp_synth.json (-nodsp).
Cycles: a bit-serial array at the same N_ARR streams K once per weight bit plane, so each GEMM is
model/cycle_model.gemm_perf with k_steps = b * K (the measured design: k_steps = ceil(K / pairs)).
The serial PE is not integrated into the accelerator, so these cycles are modelled, not measured.
Area x cycles uses the PE LUT4 count only (buffers, feeders and PPU are the same in both arrays).
Writes results/mp_stretch_s2.json.
"""
import json
import os
import shutil
import statistics

from model.cycle_model import gemm_perf, mp_perf
from scripts import run_synth as rs
from scripts.mp_pareto import all_cfgs, cfg_key, net_dims

OUT = "results/mp_stretch_s2.json"
N = 8


def main():
    out = os.path.join(rs.BUILD, "mp_pe_serial_nodsp")
    cells = rs.yosys("mp_pe_serial.ys", 0, out, "-nodsp")
    runs = [rs.pnr(0, out, s) for s in rs.SEEDS]
    logs = os.path.join(rs.ROOT, "results", "synth_logs", "mp")
    os.makedirs(logs, exist_ok=True)
    shutil.copy(out + "_stat.txt", os.path.join(logs, "mp_pe_serial_nodsp_yosys_stat.txt"))
    ok = [r for r in runs if r[2] is not None]
    serial = {"lut4": ok[0][3].get("TRELLIS_COMB", 0), "flip_flops": ok[0][3].get("TRELLIS_FF", 0),
              "fmax_mhz_per_seed": {str(r[1]): r[2] for r in ok},
              "fmax_mhz_median": statistics.median(r[2] for r in ok), "yosys_cells": cells}
    syn = json.load(open("results/mp_synth.json"))["pe"]
    pes = {k: {"lut4": syn[k]["nodsp"]["lut4"], "fmax_mhz_median": syn[k]["nodsp"]["fmax_mhz_median"]}
           for k in ("NONE", "MUX", "BRICK")}
    pes["SERIAL"] = {"lut4": serial["lut4"], "fmax_mhz_median": serial["fmax_mhz_median"]}
    dims = net_dims()
    configs = {}
    for cfg in all_cfgs():
        par = sum(mp_perf(M, Nn, K, N, bits=b, raw=raw)["cycles"] for (_, M, Nn, K, raw), b in zip(dims, cfg))
        ser = sum(gemm_perf(M, Nn, K, N, k_steps=b * K, raw=raw)["cycles"] for (_, M, Nn, K, raw), b in zip(dims, cfg))
        configs[cfg_key(cfg)] = {"cycles_brick": par, "cycles_serial": ser, "serial_over_brick": ser / par,
                                 "lut4_cycles_brick": pes["BRICK"]["lut4"] * par,
                                 "lut4_cycles_serial": pes["SERIAL"]["lut4"] * ser,
                                 "time_us_brick": par / pes["BRICK"]["fmax_mhz_median"],
                                 "time_us_serial": ser / pes["SERIAL"]["fmax_mhz_median"]}
    res = {"label": "PE alone, ECP5 -nodsp, nextpnr post-route estimate (median of 5 seeds); cycles per MNIST "
                    f"inference at N_ARR = {N} from the cycle model (serial: k_steps = b * K, not built into the "
                    "array); accelerator cycles only; time_us uses the PE-alone Fmax (an upper bound for an array)",
           "serial_pe": serial, "pe_nodsp": pes, "unit_test": json.load(open("results/mp_pe_serial.json")),
           "configs": configs}
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    u = {k: configs[k] for k in ("888", "444", "222")}
    print(f"mp-stretch-s2: serial PE {serial['lut4']} LUT4 / {serial['fmax_mhz_median']:.1f} MHz vs BRICK "
          f"{pes['BRICK']['lut4']} LUT4; N8 cycles serial/BRICK " + ", ".join(
              f"{k} {v['cycles_serial']}/{v['cycles_brick']}" for k, v in u.items()) + f" -> {OUT}")


if __name__ == "__main__":
    main()
