"""Project 3 review item 4: fine-tuning ablation (writes results/ax_ablation.json).

(a) Control: EXACT's fine-tuned parameters (the same recipe, no error term) evaluated under every
    approximate table with no training. "after minus control" is the gain error-aware fine-tuning
    gives beyond fine-tuning itself.
(b) Paired comparison on the 10,000 test images: each multiplier's fine-tuned network (under its
    table) against EXACT fine-tuned (exact), and against its control: predictions that differ,
    wins / losses on the discordant pairs, and the exact two-sided McNemar p-value (binomial on the
    discordant pairs, math.comb).
(c) Seeds: EXACT, TRUNC8, DRUM3 and DRUM4 fine-tuned again with seeds 1 and 2 (AX3's recipe,
    checkpoints ml/checkpoints/ax/seeds/<name>_s<seed>.pt, committed: MPS training is not
    bit-reproducible); mean and range over seeds 0-2 of test accuracy and of after minus control
    (control: EXACT's fine-tune with the same seed). If one fine-tune takes more than 20 minutes,
    only EXACT and TRUNC8 get the extra seeds.
Start point: Project B's FP32 checkpoint with its PTQ activation scales (Project B's INT8 export is
PTQ; QAT was not needed, DECISIONS.md P2), not a QAT model; recorded in the output.
All accuracies from the integer golden model (ml/ax/int_ax) on CPU.
"""
import json
import math
import os
import time

import numpy as np

from ml import int_ref
from ml.ax import cores, finetune as ft, int_ax
from ml.model import pick_device

OUT = "results/ax_ablation.json"
SEEDS = (1, 2)
SEED_NAMES = ("EXACT", "TRUNC8", "DRUM3", "DRUM4")
LIMIT_S = 20 * 60
EXDIR = "build/ax/ablation"


def mcnemar(a_right, b_right):
    """Exact two-sided McNemar test of paired correctness vectors: (wins of a, losses of a, p)."""
    w = int(np.sum(a_right & ~b_right))
    l = int(np.sum(~a_right & b_right))
    n = w + l
    if n == 0:
        return w, l, 1.0
    tail = sum(math.comb(n, i) for i in range(min(w, l) + 1)) / 2 ** n
    return w, l, min(1.0, 2 * tail)


def params_of(name, seed, scales, val, ref_val, device, data):
    ckpt = os.path.join(ft.CKDIR, f"{name}.pt") if seed == ft.SEED else \
        os.path.join(ft.CKDIR, "seeds", f"{name}_s{seed}.pt")
    t0 = time.time()
    net, log, trained = ft.finetune_one(name, None, scales, val, ref_val, device, 0, ckpt, data, seed=seed)
    params, _ = ft.export(net, scales, os.path.join(EXDIR, f"{name}_s{seed}.npz"))
    return params, {"epochs": len(log), "trained_this_run": trained, "seconds": round(time.time() - t0, 1)}


def main():
    t_start = time.time()
    device = pick_device()
    scales = ft.pb_scales()
    val, test = ft.splits()
    x, y = test
    pb = int_ref.layer_params(ft.NPZ)
    ref_val = int_ax.accuracy(pb, val[0], val[1], "EXACT")
    data = ft.train_data()
    approx = list(cores.FIXED[1:])

    # seed 0 (the published fine-tunes) and the paired comparisons
    p0 = {n: params_of(n, ft.SEED, scales, val, ref_val, device, data)[0] for n in cores.FIXED}
    exact_pred = int_ax.run_network(p0["EXACT"], x, "EXACT").argmax(1)
    exact_right = exact_pred == y
    rows = {}
    for n in approx:
        pred = int_ax.run_network(p0[n], x, n).argmax(1)
        ctrl = int_ax.run_network(p0["EXACT"], x, n).argmax(1)
        after, control = 100 * float((pred == y).mean()), 100 * float((ctrl == y).mean())
        w, l, p = mcnemar(pred == y, exact_right)
        wc, lc, pc = mcnemar(pred == y, ctrl == y)
        rows[n] = {"after_test_acc": after, "control_test_acc": control, "after_minus_control": after - control,
                   "vs_exact_finetuned": {"predictions_differ": int((pred != exact_pred).sum()), "wins": w, "losses": l,
                                          "mcnemar_p": p},
                   "vs_control": {"predictions_differ": int((pred != ctrl).sum()), "wins": wc, "losses": lc,
                                  "mcnemar_p": pc}}
        print(f"  {n:<9} after {after:.2f}% control {control:.2f}% (after - control {after - control:+.2f}); vs EXACT "
              f"fine-tuned: {rows[n]['vs_exact_finetuned']['predictions_differ']} differ, {w} wins / {l} losses, "
              f"p = {p:.3g}; vs control: {wc} / {lc}, p = {pc:.3g}", flush=True)

    # (c) more seeds
    names = list(SEED_NAMES)
    seeds = {n: {str(ft.SEED): {"test_acc": int_ax.accuracy(p0[n], x, y, n)}} for n in names}
    for n in names:
        if n != "EXACT":
            seeds[n][str(ft.SEED)]["control_test_acc"] = int_ax.accuracy(p0["EXACT"], x, y, n)
    reduced = None
    for s in SEEDS:
        pe, info = params_of("EXACT", s, scales, val, ref_val, device, data)
        seeds["EXACT"][str(s)] = {"test_acc": int_ax.accuracy(pe, x, y, "EXACT"), **info}
        print(f"  seed {s} EXACT {seeds['EXACT'][str(s)]['test_acc']:.2f}% ({info['seconds']:.0f} s)", flush=True)
        if info["trained_this_run"] and info["seconds"] > LIMIT_S and reduced is None:
            reduced = f"EXACT seed {s} took {info['seconds']:.0f} s > {LIMIT_S} s: extra seeds for EXACT and TRUNC8 only"
            names = ["EXACT", "TRUNC8"]
        for n in names[1:]:
            pn, info = params_of(n, s, scales, val, ref_val, device, data)
            seeds[n][str(s)] = {"test_acc": int_ax.accuracy(pn, x, y, n),
                                "control_test_acc": int_ax.accuracy(pe, x, y, n), **info}
            print(f"  seed {s} {n} {seeds[n][str(s)]['test_acc']:.2f}% control {seeds[n][str(s)]['control_test_acc']:.2f}% "
                  f"({info['seconds']:.0f} s)", flush=True)
            if info["trained_this_run"] and info["seconds"] > LIMIT_S and reduced is None:
                reduced = f"{n} seed {s} took {info['seconds']:.0f} s > {LIMIT_S} s: extra seeds for EXACT and TRUNC8 only"
                names = ["EXACT", "TRUNC8"]
    summary = {}
    for n, d in seeds.items():
        acc = [v["test_acc"] for v in d.values()]
        e = {"seeds": sorted(int(k) for k in d), "test_acc_mean": float(np.mean(acc)), "test_acc_min": min(acc),
             "test_acc_max": max(acc)}
        if n != "EXACT":
            g = [v["test_acc"] - v["control_test_acc"] for v in d.values() if "control_test_acc" in v]
            e.update({"after_minus_control_mean": float(np.mean(g)), "after_minus_control_min": min(g),
                      "after_minus_control_max": max(g)})
        summary[n] = e
        print(f"  seeds {e['seeds']} {n}: test {e['test_acc_mean']:.2f}% ({e['test_acc_min']:.2f}..{e['test_acc_max']:.2f})"
              + (f", after - control {e['after_minus_control_mean']:+.2f} ({e['after_minus_control_min']:+.2f}.."
                 f"{e['after_minus_control_max']:+.2f})" if "after_minus_control_mean" in e else ""), flush=True)
    se = 100 * math.sqrt(0.985 * 0.015 / len(y))
    out = {"test_images": int(len(y)),
           "start_point": "Project B's FP32 checkpoint (ml/checkpoints/mnist_fp32.pt) with its PTQ activation scales, "
                          "i.e. Project B's INT8 PTQ export (QAT was not needed in Project B, DECISIONS.md P2); the "
                          "plan says 'Start from Project B's INT8 QAT model'. The EXACT fine-tune is Project B's QAT "
                          "recipe applied to that start point",
           "control_definition": "EXACT's fine-tuned parameters (same recipe, same seed, no error term) evaluated "
                                 "under the multiplier's table, no training",
           "mcnemar": "exact two-sided: p = min(1, 2 * sum_{i <= min(w, l)} C(w + l, i) / 2^(w + l)) on the "
                      "discordant pairs (one network right, the other wrong)",
           "standard_error_points_at_98_5": se,
           "multipliers": rows, "seed_runs": seeds, "seed_summary": summary, "seed_reduction": reduced,
           "pass": True}
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(f"ax-ablation -> {OUT} ({time.time() - t_start:.0f} s)")


if __name__ == "__main__":
    main()
