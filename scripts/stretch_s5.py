"""Stretch goal S5: comparison with Project A (the RV32IM pipeline in ../riscv-pipeline).

Read-only: ../riscv-pipeline/results/bench.json must exist (plan precondition), and because
../riscv-pipeline/results/xqdot_mnist.json exists the CPU numbers are read from it (Project 2's
bit-exact INT8 MNIST inference of the same network, 192,064 MACs per inference); nothing in
../riscv-pipeline is built or run. CPU Fmax: Project 2's median nextpnr estimates
(xqdot_synth.json execution_time, LFE5U-25F speed 6). Accelerator: Phase 5 cycles per inference
(results/net_N*.json) at the Phase 8 median Fmax (results/synth.json, LFE5U-85F speed 6).

The CPU cycles cover the whole inference (rdcycle windows over conv, pool and fc on the core).
The accelerator cycles cover the accelerator only (START to DONE of each GEMM); host im2col and
pooling are not included. 'with bus' adds the host bus words of one inference at one 32-bit word
per accelerator cycle. Writes results/stretch_s5.json.
"""
import json
import os
from scripts.fmt import fl

PA = "../riscv-pipeline/results"


def main():
    if not os.path.exists(os.path.join(PA, "bench.json")):
        res = {"id": "S5", "name": "Comparison with Project A", "status": "skipped", "pass": False,
               "summary": "skipped: ../riscv-pipeline/results/bench.json does not exist"}
        with open("results/stretch_s5.json", "w") as f:
            json.dump(res, f, indent=1)
        print("stretch S5: skipped (no bench.json)")
        return
    with open(os.path.join(PA, "xqdot_mnist.json")) as f:
        xm = json.load(f)
    with open(os.path.join(PA, "xqdot_synth.json")) as f:
        xs = json.load(f)
    with open("results/synth.json") as f:
        sy = json.load(f)
    chosen, et = xm["table"]["w8a8"]["chosen"], xs["execution_time"]["w8a8"]
    cpu = {}
    for k, label in (("base", "RV32IM (pipe_full), plain C"), ("xq", "RV32IM + xqdot"),
                     ("xqa", "RV32IM + xqdot + accumulate")):
        c = chosen[k]
        cpu[k] = {"label": label, "config": c["cfg"], "pass": bool(c["pass"]),
                  "cycles_per_inference": c["cycles_per_inference"], "fmax_mhz_median": et[k]["fmax_mhz_median"],
                  "us_per_inference": c["cycles_per_inference"] / et[k]["fmax_mhz_median"]}
    acc = {}
    for n in ("4", "8", "16"):
        with open(f"results/net_N{n}.json") as f:
            pi = json.load(f)["per_inference"]
        e = sy["sizes"][n]["ecp5"]
        if not e.get("fits", True):
            continue
        cyc, bus, fm = pi["cycles"], pi["bus_words"], e["fmax_mhz_median"]
        acc[n] = {"cycles_per_inference": cyc, "bus_words": bus, "cycles_with_bus": cyc + bus,
                  "fmax_mhz_median": fm, "us_per_inference": cyc / fm, "us_with_bus": (cyc + bus) / fm}
        for k, c in cpu.items():
            acc[n][f"cycle_speedup_vs_{k}"] = c["cycles_per_inference"] / cyc
            acc[n][f"time_speedup_vs_{k}"] = c["us_per_inference"] / acc[n]["us_per_inference"]
            acc[n][f"time_speedup_with_bus_vs_{k}"] = c["us_per_inference"] / acc[n]["us_with_bus"]
    ok = (xm["macs_per_inference"] == 192064 and all(c["pass"] for c in cpu.values()) and "8" in acc)
    a8 = acc.get("8", {})
    res = {
        "id": "S5", "name": "Comparison with Project A", "status": "done" if ok else "failed", "pass": bool(ok),
        "source": {"cpu_cycles": f"{PA}/xqdot_mnist.json (read, not re-run)",
                   "cpu_fmax": f"{PA}/xqdot_synth.json: {xs.get('label')}",
                   "accelerator": "results/net_N*.json and results/synth.json"},
        "same_network": xm["macs_per_inference"] == 192064, "macs_per_inference": xm["macs_per_inference"],
        "cpu": cpu, "accelerator": acc,
        "notes": ["CPU cycles: the whole inference on the core (conv, pool, fc), 20-image average",
                  "accelerator cycles: accelerator only; host im2col and pooling not included",
                  "'with bus': plus the inference's host bus words at one word per accelerator cycle",
                  "Fmax: nextpnr post-route estimates, CPU on LFE5U-25F, accelerator on LFE5U-85F (both speed 6)"],
        "summary": (f"N_ARR=8 vs RV32IM: {fl(a8.get('cycle_speedup_vs_base', 0), 0)}x fewer cycles, "
                    f"{fl(a8.get('time_speedup_vs_base', 0), 0)}x faster at each core's median Fmax "
                    f"({fl(a8.get('time_speedup_with_bus_vs_base', 0), 0)}x with bus transfers); vs RV32IM+xqdot+acc: "
                    f"{fl(a8.get('time_speedup_vs_xqa', 0), 0)}x" if ok else "failed"),
    }
    with open("results/stretch_s5.json", "w") as f:
        json.dump(res, f, indent=1)
    print(f"stretch S5: {'PASS' if ok else 'FAIL'}: {res['summary']} -> results/stretch_s5.json")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
