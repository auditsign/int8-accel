"""Project 1 accuracy-versus-cycles Pareto front (MIXPREC_PLAN.md MP5; MP4 uses select_rtl_points).

For each of the 27 configurations (b1, b2, b3), cycles per inference at N_ARR = 4, 8, 16 come from
model/cycle_model.mp_perf over the network's three GEMMs (one GEMM per image and layer, as
host/run_network.py issues them; the GEMM shapes are read from the reference network, not typed
in). Bytes per inference are the driver's A + B + P writes and C reads per image; weight bytes are
the B buffer bytes (mp_configs.json). Accuracy is the integer model's on the 10,000 test images
(mp_configs.json, from MP1). The front is the non-dominated set at N_ARR = 8: no other configuration
has fewer or equal cycles and higher or equal accuracy with one of them strictly better.

Writes results/mp_pareto.json.
"""
import json
import os

import numpy as np

from host.tiling import sub_gemms
from ml.mp import int_mp
from model.cycle_model import mp_perf

CONFIGS = "results/mp_configs.json"
OUT = "results/mp_pareto.json"
SIZES = (4, 8, 16)
UNIFORM = ((8, 8, 8), (4, 4, 4), (2, 2, 2))
PERF_KEYS = ("cycles", "mac_active", "stalls", "bytes_a", "bytes_b", "bytes_p", "bytes_c", "bus_words")


def cfg_key(cfg):
    return "".join(str(b) for b in cfg)


def conf_key(cfg):
    """Key of a configuration in results/mp_configs.json ("8,4,2")."""
    return ",".join(str(b) for b in cfg)


def all_cfgs():
    return [(a, b, c) for a in int_mp.BITS for b in int_mp.BITS for c in int_mp.BITS]


def net_dims(npz="build/mp/export/cfg_888.npz"):
    """[(name, M, N, K, raw)] per layer, from one reference inference (shapes do not depend on cfg)."""
    from ml.data import mnist
    params = int_mp.layer_params(npz)
    img = mnist(False).data.numpy()[:1]
    _, ref = int_mp.run_network(params, img, return_layers=True)
    return [(p["name"], int(ref[p["name"]]["A"].shape[1]), int(p["cout"]), int(ref[p["name"]]["A"].shape[2]),
             bool(p["raw"])) for p in params]


def net_perf(dims, cfg, n_arr):
    """Model prediction per inference (summed over layers) and per layer. Every MNIST GEMM fits the
    default buffers (checked: one sub-GEMM per layer), as in run_network."""
    layers = []
    for (name, M, N, K, raw), b in zip(dims, cfg):
        assert len(sub_gemms(M, N, K, 2 if raw else 1)) == 1, f"{name} would be split"
        p = mp_perf(M, N, K, n_arr, bits=b, raw=raw)
        layers.append({"name": name, "bits": b, "M": M, "N": N, "K": K, "k_steps": p["k_steps"],
                       **{k: p[k] for k in PERF_KEYS}, "macs": p["macs"],
                       "lane_utilisation": p["lane_utilisation"]})
    tot = {k: sum(l[k] for l in layers) for k in PERF_KEYS + ("macs",)}
    # lane peak differs per layer (pairs), so the network figure is MACs over summed lane-cycles
    tot["lane_utilisation"] = tot["macs"] / sum(l["cycles"] * n_arr * n_arr * (8 // l["bits"]) for l in layers)
    return tot, layers


def front(points):
    """Indices of the non-dominated points; points: [(cycles, accuracy)]."""
    out = []
    for i, (c, a) in enumerate(points):
        dom = any((c2 <= c and a2 >= a) and (c2 < c or a2 > a) for j, (c2, a2) in enumerate(points) if j != i)
        if not dom:
            out.append(i)
    return out


def select_rtl_points(entries):
    """MP4: the 3 best Pareto points besides 8/8/8, 4/4/4 and 2/2/2. Reading of the plan's rule ("the
    highest accuracy at each of the 3 lowest cycle counts"): walk the N_ARR = 8 front from the
    fewest cycles up and take the first 3 non-uniform configurations; each is by construction the
    most accurate configuration at or below its cycle count. If the front has fewer than 3, the
    remaining picks are the most accurate non-front configurations in ascending cycle order."""
    fr = sorted((e for e in entries if e["on_front"]), key=lambda e: (e["cycles"]["8"], -e["test_acc"]))
    picks = [e["cfg"] for e in fr if tuple(e["cfg"]) not in UNIFORM][:3]
    if len(picks) < 3:
        rest = sorted((e for e in entries if tuple(e["cfg"]) not in UNIFORM and e["cfg"] not in picks),
                      key=lambda e: (-e["test_acc"], e["cycles"]["8"]))
        picks += [e["cfg"] for e in rest[:3 - len(picks)]]
    return [tuple(c) for c in picks]


def build():
    with open(CONFIGS) as f:
        conf = json.load(f)
    dims = net_dims()
    entries = []
    for cfg in all_cfgs():
        c = conf["configs"][conf_key(cfg)]          # test_acc in percent
        e = {"cfg": list(cfg), "test_acc": c["test_acc"], "weight_bytes": c["weight_bytes"],
             "collapsed": c.get("collapsed", False), "cycles": {}, "lane_utilisation": {}}
        for n in SIZES:
            tot, layers = net_perf(dims, cfg, n)
            e["cycles"][str(n)] = tot["cycles"]
            e["lane_utilisation"][str(n)] = tot["lane_utilisation"]
            if n == 8:
                e["bytes_per_inference"] = tot["bytes_a"] + tot["bytes_b"] + tot["bytes_p"] + tot["bytes_c"]
                e["bytes_N8"] = {k: tot[k] for k in ("bytes_a", "bytes_b", "bytes_p", "bytes_c")}
                e["layers_N8"] = layers
        entries.append(e)
    idx = front([(e["cycles"]["8"], e["test_acc"]) for e in entries])
    for i, e in enumerate(entries):
        e["on_front"] = i in idx
    base = next(e for e in entries if tuple(e["cfg"]) == (8, 8, 8))
    for e in entries:
        e["speedup_vs_888"] = {n: base["cycles"][n] / e["cycles"][n] for n in e["cycles"]}
    fr = sorted((e for e in entries if e["on_front"]), key=lambda e: e["cycles"]["8"])
    return {
        "note": "cycles per inference = model/cycle_model.mp_perf summed over the 3 layer GEMMs of one image "
                "(accelerator cycles only; host im2col, pooling and repacking not included); bytes per "
                "inference = A, B, P written and C read for one image; accuracy = integer model on the "
                "10,000 MNIST test images (results/mp_configs.json)",
        "layer_dims": [{"name": n, "M": M, "N": N, "K": K, "raw": r} for n, M, N, K, r in dims],
        "front_N8": [cfg_key(e["cfg"]) for e in fr],
        "rtl_points_mp4": [cfg_key(c) for c in UNIFORM] + [cfg_key(c) for c in select_rtl_points(entries)],
        "configs": {cfg_key(e["cfg"]): e for e in entries},
    }


def main():
    d = build()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(d, f, indent=1)
    fr = d["front_N8"]
    print(f"mp-pareto: {len(d['configs'])} configurations; N_ARR=8 front ({len(fr)}): "
          + ", ".join(f"{k} {d['configs'][k]['test_acc']:.2f}% {d['configs'][k]['cycles']['8']} cyc" for k in fr)
          + f" -> {OUT}")


if __name__ == "__main__":
    main()
