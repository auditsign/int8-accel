"""Project 1 stretch goal S1 (MIXPREC_PLAN.md MP8): Bit Fusion-style double-width lanes, model only.

The plan's S1 PE takes wider A and B lanes so that the 16 bricks of BRICK all work in every mode:
P8 1 pair (16 bricks), P4 4 pairs of u4 x s4 (4 bricks each), P2 16 pairs of u2 x s2 (1 brick each),
i.e. pairs = (8 / b)^2, quadratic in the width reduction as in Bit Fusion. Each pair needs b bits of
A and b bits of B per cycle, so the lane width a PE edge must carry is pairs * b bits: 8, 16, 32.
16-bit lanes therefore cover P8 and P4, but P2 gets only 8 pairs (16 bits / 2); the full 16 P2 pairs
need 32-bit lanes. Three designs are modelled:

  lane8   this design (Project 1): 8-bit lanes, pairs 1 / 2 / 4
  lane16  16-bit lanes: pairs 1 / 4 / 8 (P2 bandwidth-limited)
  fusion  the plan's 16 pairs at P2: pairs 1 / 4 / 16, needing 32-bit lanes at P2

Cycles: model/cycle_model.gemm_perf with k_steps = ceil(K / pairs) (one k-step per cycle per PE, as
in the measured design; skew, drain and PPU terms unchanged). Bytes: the packed A and B data
(ceil(K * b / 8) bytes per row, padded to words as the driver does, with each k-step occupying a
whole lane), P and C as in the measured design. Buffer bandwidth: bytes per cycle the A and B
buffers must deliver while streaming, N_ARR rows + N_ARR columns of one lane each.
No RTL was built for S1 (DECISIONS.md, MP8). Writes results/mp_stretch_s1.json.
"""
import json
import math

from model.cycle_model import gemm_perf
from scripts.mp_pareto import all_cfgs, cfg_key, conf_key, net_dims

DESIGNS = {
    "lane8": {"pairs": {8: 1, 4: 2, 2: 4}, "lane_bits": 8},
    "lane16": {"pairs": {8: 1, 4: 4, 2: 8}, "lane_bits": 16},
    "fusion": {"pairs": {8: 1, 4: 4, 2: 16}, "lane_bits": None},     # lane = pairs * b (8, 16, 32)
}
SIZES = (4, 8, 16)
OUT = "results/mp_stretch_s1.json"


def layer(M, N, K, b, n_arr, design, raw):
    pairs = DESIGNS[design]["pairs"][b]
    lane_bits = pairs * b                   # bits per PE edge per cycle actually used
    ks = -(-K // pairs)
    p = gemm_perf(M, N, K, n_arr, k_steps=ks, raw=raw)
    lane_bytes = max(1, lane_bits // 8)
    row_bytes = ks * lane_bytes             # one row of A (or of B^T) as streamed
    bytes_a = 4 * M * math.ceil(row_bytes / 4)
    bytes_b = 4 * ks * math.ceil(N * lane_bytes / 4)
    return {"cycles": p["cycles"], "k_steps": ks, "pairs": pairs, "lane_bits": lane_bits,
            "bytes_a": bytes_a, "bytes_b": bytes_b, "bytes_p": p["bytes_p"], "bytes_c": p["bytes_c"],
            "stream_bw_bytes_per_cycle": 2 * n_arr * lane_bytes}


def main():
    conf = json.load(open("results/mp_configs.json"))["configs"]
    dims = net_dims()
    out = {"note": __doc__.split("\n\n")[0], "designs": {k: {"pairs": {str(b): p for b, p in v["pairs"].items()},
                                                               "lane_bits": v["lane_bits"]}
                                                           for k, v in DESIGNS.items()},
           "label": "model only (model/cycle_model.gemm_perf, exact for the measured 8-bit-lane design); "
                    "accelerator cycles, host work and bus transfers not included",
           "configs": {}}
    for cfg in all_cfgs():
        e = {"cfg": list(cfg), "test_acc": conf[conf_key(cfg)]["test_acc"]}
        for d in DESIGNS:
            for n in SIZES:
                ls = [layer(M, N, K, b, n, d, raw) for (_, M, N, K, raw), b in zip(dims, cfg)]
                e.setdefault(d, {})[str(n)] = {
                    "cycles": sum(l["cycles"] for l in ls),
                    "bytes": sum(l["bytes_a"] + l["bytes_b"] + l["bytes_p"] + l["bytes_c"] for l in ls),
                    "max_lane_bits": max(l["lane_bits"] for l in ls),
                    "peak_stream_bw_bytes_per_cycle": max(l["stream_bw_bytes_per_cycle"] for l in ls)}
        for d in ("lane16", "fusion"):
            e[f"speedup_{d}_vs_lane8"] = {n: e["lane8"][n]["cycles"] / e[d][n]["cycles"] for n in e[d]}
        out["configs"][cfg_key(cfg)] = e
    c222 = out["configs"]["222"]
    out["summary"] = {
        "222_N8_cycles": {d: c222[d]["8"]["cycles"] for d in DESIGNS},
        "444_N8_cycles": {d: out["configs"]["444"][d]["8"]["cycles"] for d in DESIGNS},
        "888_N8_cycles": {d: out["configs"]["888"][d]["8"]["cycles"] for d in DESIGNS},
        "222_N8_peak_stream_bw": {d: c222[d]["8"]["peak_stream_bw_bytes_per_cycle"] for d in DESIGNS},
        "max_speedup_fusion_vs_lane8_N8": max(e["speedup_fusion_vs_lane8"]["8"] for e in out["configs"].values())}
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    s = out["summary"]
    print(f"mp-stretch-s1: N8 cycles/inference 2/2/2 lane8 {s['222_N8_cycles']['lane8']}, lane16 "
          f"{s['222_N8_cycles']['lane16']}, fusion {s['222_N8_cycles']['fusion']} (stream bandwidth "
          f"{s['222_N8_peak_stream_bw']['lane8']} / {s['222_N8_peak_stream_bw']['lane16']} / "
          f"{s['222_N8_peak_stream_bw']['fusion']} B/cycle) -> {OUT}")


if __name__ == "__main__":
    main()
