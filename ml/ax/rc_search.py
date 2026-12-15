"""DRUM_RC per-layer configuration search (APPROX_PLAN.md section 2.4 and AX5, AX-O6).

For each of the 64 configurations (k1, k2, k3), k in {8, 5, 4, 3} per layer (AXK 00, 01, 10, 11):
  1. Fine-tune once with that configuration: ml/ax/finetune's error-aware recipe with each layer's
     DRUM_RC table, 1 epoch from Project B's model (cached in ml/checkpoints/ax/rc/<key>.pt, key =
     the three k digits, e.g. "854"; --force retrains).
  2. Export (build/ax/rc/<key>.npz) and record the golden accuracy (ml/ax/int_ax with the per-layer
     tables) on training images 55,000..59,999 (held out from fine-tuning, seen in base training) and
     on the test set.
  3. Cost proxy: sum over layers of the layer's MACs per inference x the -nodsp LUT4 count of a PE
     whose multiplier is that layer's k, from AX6's PE synthesis (results/ax_synth.json): EXACT for
     k = 8, DRUM5 / DRUM4 / DRUM3 for k = 5 / 4 / 3. The DRUM_RC PE itself costs the same at every
     k (one datapath); the proxy prices each layer as if it ran on the fixed multiplier it selects:
     hypothetical, a fixed-k array per layer, not this design's cost.
The front is the non-dominated set on (cost, held-out accuracy): no other configuration has lower
or equal cost and higher or equal accuracy with one of them strictly better. The test set is only
measured, never used for a decision. RTL picks (select_rtl_points, 8/8/8 is the reference and not a
pick): the front configurations within 0.5 points of 8/8/8's held-out accuracy, lowest cost first;
if fewer than 3, the other configurations within 0.5 points, lowest cost first; if still fewer, the
most accurate remaining configurations; then the 2 most accurate front configurations not yet
picked, so that the checked points spread along the front (review item 6).
Writes results/ax_rc_search.json.
"""
import argparse
import json
import os
import time

import numpy as np

from ml import int_ref
from ml.ax import cores, int_ax
from ml.ax import finetune as ft
from ml.model import pick_device

OUT = "results/ax_rc_search.json"
SYNTH = "results/ax_synth.json"
CKDIR = os.path.join(ft.CKDIR, "rc")
EXDIR = "build/ax/rc"
EPOCHS = 1
NEAR = 0.5                    # picks: within this many points of 8/8/8's validation accuracy
K_PE = {8: "EXACT", 5: "DRUM5", 4: "DRUM4", 3: "DRUM3"}


def key(ks):
    return "".join(str(k) for k in ks)


def all_configs():
    return [(a, b, c) for a in cores.RC_KS for b in cores.RC_KS for c in cores.RC_KS]


def layer_macs(npz=ft.NPZ):
    """MACs per inference of each layer (M x N x K of its GEMM), read from the reference network."""
    params = int_ref.layer_params(npz)
    img = np.zeros((1, 28, 28), dtype=np.uint8)
    _, layers = int_ref.run_network(params, img, return_layers=True)
    out = []
    for p in params:
        _, M, K = layers[p["name"]]["A"].shape          # A [n, M, K]
        out.append(int(M * K * p["B"].shape[1]))
    return out


def pe_luts(path=SYNTH):
    with open(path) as f:
        s = json.load(f)
    return {k: s["pe"][name]["nodsp"]["lut4"] for k, name in K_PE.items()}


def front(entries, acc="val_acc"):
    """Non-dominated configurations on (cost_proxy, acc)."""
    out = []
    for e in entries:
        dominated = any(o["cost_proxy"] <= e["cost_proxy"] and o[acc] >= e[acc]
                        and (o["cost_proxy"] < e["cost_proxy"] or o[acc] > e[acc]) for o in entries)
        if not dominated:
            out.append(e["key"])
    return out


SPREAD = 2                    # extra RTL checks: the most accurate front configurations not yet picked


def select_rtl_points(entries, near=NEAR):
    """3 RTL picks (888, the reference, excluded), then SPREAD more so that the checked points spread
    along the front: (1) front configurations within `near` points of
    888's validation accuracy, lowest cost first; (2) if fewer than 3, other configurations within
    `near`, lowest cost first; (3) if still fewer, the most accurate remaining configurations."""
    ref = next(e for e in entries if e["key"] == "888")
    cand = [e for e in entries if e["key"] != "888"]
    near_ok = lambda e: e["val_acc"] >= ref["val_acc"] - near
    by_cost = lambda e: (e["cost_proxy"], -e["val_acc"], e["key"])
    picks = [e["key"] for e in sorted((e for e in cand if e["on_front"] and near_ok(e)), key=by_cost)][:3]
    picks += [e["key"] for e in sorted((e for e in cand if not e["on_front"] and near_ok(e)), key=by_cost)
              ][:3 - len(picks)]
    rest = sorted((e for e in cand if e["key"] not in picks), key=lambda e: (-e["val_acc"], e["cost_proxy"], e["key"]))
    picks += [e["key"] for e in rest][:3 - len(picks)]
    # (4) review item 6: the SPREAD most accurate front configurations not yet picked (4/3/8, 5/3/8)
    top = sorted((e for e in cand if e["on_front"] and e["key"] not in picks), key=lambda e: (-e["val_acc"], e["key"]))
    picks += [e["key"] for e in top][:SPREAD]
    return picks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", type=int, default=0)
    ap.add_argument("--train-only", action="store_true", help="fine-tune and measure only (no costs, no JSON)")
    args = ap.parse_args()
    t_start = time.time()
    device = pick_device()
    scales = ft.pb_scales()
    val, test = ft.splits()
    data = ft.train_data()
    macs = layer_macs()
    entries, n_trained = [], 0
    for ks in all_configs():
        t0 = time.time()
        k = key(ks)
        net, log, trained = ft.finetune_one("DRUM_RC", ks, scales, None, None, device, args.force,
                                            os.path.join(CKDIR, f"{k}.pt"), data, log_extra=False)
        n_trained += trained
        params, _ = ft.export(net, scales, os.path.join(EXDIR, f"{k}.npz"))
        e = {"key": k, "ks": list(ks), "axks": [cores.K_AXK[x] for x in ks],
             "val_acc": int_ax.accuracy(params, val[0], val[1], "DRUM_RC", list(ks)),
             "test_acc": int_ax.accuracy(params, test[0], test[1], "DRUM_RC", list(ks)),
             "epochs": len(log), "log": log, "export": os.path.join(EXDIR, f"{k}.npz")}
        entries.append(e)
        print(f"  rc {k}: val {e['val_acc']:.2f}%  test {e['test_acc']:.2f}%"
              f"  ({'trained' if trained else 'cached'}, {time.time() - t0:.0f} s)", flush=True)
    if args.train_only:
        print(f"ax-rc-search: 64 configurations fine-tuned ({n_trained} trained); costs need results/ax_synth.json")
        return
    luts = pe_luts()          # AX6's PE synthesis (read after training, so training can start first)
    for e in entries:
        e["cost_proxy"] = int(sum(m * luts[x] for m, x in zip(macs, e["ks"])))
    fr = front(entries)
    for e in entries:
        e["on_front"] = e["key"] in fr
    exact_cost = next(e["cost_proxy"] for e in entries if e["key"] == "888")
    for e in entries:
        e["cost_vs_exact"] = e["cost_proxy"] / exact_cost
    picks = select_rtl_points(entries)
    out = {"configs": len(entries), "trained_this_run": n_trained,
           "recipe": {"epochs": EPOCHS, "lr": ft.LR, "batch": ft.BATCH, "seed": ft.SEED, "device": str(device),
                      "start": "ml/checkpoints/mnist_fp32.pt with Project B's activation scales",
                      "tables": "DRUM_RC at each layer's k (ml/ax/cores.table('DRUM_RC', k))"},
           "layer_macs": macs, "pe_lut4_nodsp": {str(k): v for k, v in luts.items()},
           "pe_for_k": {str(k): v for k, v in K_PE.items()},
           "cost_proxy": "sum over layers of MACs x -nodsp PE LUT4 at that layer's k (results/ax_synth.json)",
           "front_on": "accuracy on training images 55,000-59,999 (held out from fine-tuning, seen in base "
                       "training); test accuracy only reported",
           "cost_proxy_meaning": "hypothetical: a fixed-k array per layer (each layer priced at the fixed multiplier "
                                 "its k selects); the run-time DRUM_RC PE pays for its 8 x 8 datapath at every k",
           "front": sorted(fr, key=lambda k: next(e["cost_proxy"] for e in entries if e["key"] == k)),
           "rtl_points": picks,
           "rtl_rule": f"front configurations within {NEAR} points of 888's validation accuracy, lowest cost first "
                       f"(888 excluded); then other configurations within {NEAR} points, lowest cost first; then the "
                       f"most accurate remaining; then the {SPREAD} most accurate front configurations not yet "
                       "picked (spread along the front)",
           "entries": {e["key"]: e for e in entries}}
    out["pass"] = len(entries) == 64 and len(picks) == 3 + SPREAD
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(f"ax-rc-search: 64 configurations ({n_trained} trained), front {len(fr)}: {', '.join(out['front'])}; "
          f"RTL picks {', '.join(picks)} -> {OUT} ({time.time() - t_start:.0f} s)")


if __name__ == "__main__":
    main()
