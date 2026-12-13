"""Phase 7 performance sweep over the array size.

N_ARR = 4, 8, 16: MNIST inference on the RTL (Verilator) for a few images; every layer must be
bit-exact with int_ref and its PERF/byte numbers must equal the committed Phase 5 results
(results/net_N<n>.json). Reported per inference and per layer: accelerator cycles, MACs,
utilisation, stalls, bytes moved (A, B, P written; C read), bus words and im2col inflation.
N_ARR = 32 comes from the analytical model only (the RTL supports 4, 8, 16; the model assumes an
A/B feeder the RTL does not implement).

Writes results/sweep.json.
"""
import json
import sys

from host.run_network import run
from model.cycle_model import layer_perf

SIM_SIZES = (4, 8, 16)
MODEL_SIZE = 32
IMAGES = 10
LKEYS = ("cycles", "mac_active", "stalls", "bytes_a", "bytes_b", "bytes_p", "bytes_c", "bus_words")


def per_inference(layers, n):
    tot = {k: sum(l[k] for l in layers) for k in LKEYS}
    tot["macs"] = sum(l["macs"] for l in layers)
    tot["utilisation"] = tot["mac_active"] / (tot["cycles"] * n * n)
    tot["bytes_total"] = tot["bytes_a"] + tot["bytes_b"] + tot["bytes_p"] + tot["bytes_c"]
    return tot


def main():
    out, ok = {"images_simulated": IMAGES, "sizes": {}}, True
    ref_layers = None
    for n in SIM_SIZES:
        s = run(n, IMAGES, name=f"sweep_N{n}")
        with open(f"results/net_N{n}.json") as f:
            committed = json.load(f)
        same = all(all(a[k] == b[k] for k in LKEYS) for a, b in zip(s["layers"], committed["layers"]))
        ok &= s["pass"] and same
        layers = []
        for l in s["layers"]:
            m = layer_perf(l["M"], l["N"], l["K"], n, raw=bool(l["mode"] & 2))
            layers.append({k: l[k] for k in ("name", "M", "N", "K", "macs", "gemms_per_image",
                                              "inflation", "utilisation") + LKEYS}
                          | {"model_cycles": m["cycles"]})
        ref_layers = layers
        out["sizes"][str(n)] = {
            "source": f"RTL simulation (Verilator), {IMAGES} images, every layer bit-exact with int_ref",
            "bitexact": s["pass"], "same_as_phase5": same,
            "per_inference": per_inference(layers, n), "layers": layers}
        pi = out["sizes"][str(n)]["per_inference"]
        print(f"  N_ARR={n}: {pi['cycles']} cycles/inference, utilisation {100 * pi['utilisation']:.1f}%, "
              f"{pi['bytes_total']} bytes moved, {pi['bus_words']} bus words "
              f"({'bit-exact' if s['pass'] else 'MISMATCH'}, {'same as Phase 5' if same else 'DIFFERS'})")
    layers = []
    for l in ref_layers:
        m = layer_perf(l["M"], l["N"], l["K"], MODEL_SIZE, raw=l["name"] == "fc")
        layers.append({"name": l["name"], "M": l["M"], "N": l["N"], "K": l["K"], "macs": l["macs"],
                       "inflation": l["inflation"], **{k: m[k] for k in LKEYS},
                       "utilisation": m["utilisation"], "gemms_per_image": m["gemms"]})
    out["sizes"][str(MODEL_SIZE)] = {
        "source": "analytical model only; assumes an A/B feeder the RTL does not implement "
                  "(the RTL supports N_ARR = 4, 8, 16)",
        "per_inference": per_inference(layers, MODEL_SIZE), "layers": layers}
    pi = out["sizes"][str(MODEL_SIZE)]["per_inference"]
    print(f"  N_ARR={MODEL_SIZE} (model only): {pi['cycles']} cycles/inference, "
          f"utilisation {100 * pi['utilisation']:.1f}%")
    out["pass"] = bool(ok)
    with open("results/sweep.json", "w") as f:
        json.dump(out, f, indent=1)
    print(f"sweep: {'PASS' if ok else 'FAIL'} -> results/sweep.json")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
