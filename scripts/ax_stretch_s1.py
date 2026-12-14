"""Project 3 stretch goal S1: layer sensitivity map (APPROX_PLAN.md AX8).

DRUM3, the least accurate DRUM, is applied to one place at a time while every other product stays
exact: a whole layer (conv1, conv2, fc), or the first or last half of a layer's output channels
(GEMM columns 0..N/2-1 or N/2..N-1; for the accelerator this is a per-column multiplier choice,
modelled here in the golden model only, not in RTL). Integer golden model (ml/ax/int_ax.py) with
Project B's parameters (no fine-tuning, so the map shows the raw sensitivity) on the 10,000 MNIST
test images; also DRUM3 in every layer. The map is the accuracy change against EXACT, in points.
Writes results/ax_stretch_s1.json and docs/ax/sensitivity.png.
"""
import json
import os

import numpy as np

from ml import int_ref
from ml.ax import cores, int_ax
from ml.data import mnist
from scripts.fmt import rnd

NPZ = "build/export/mnist_int8.npz"
OUT = "results/ax_stretch_s1.json"
PNG = "docs/ax/sensitivity.png"
CORE = "DRUM3"
PARTS = ("whole", "first_half", "last_half")


def split_gemm(T_ax, part):
    T_ex = cores.table("EXACT")

    def fn(A, B):
        n = B.shape[1]
        h = n // 2
        if part == "whole":
            return int_ax.gemm(A, B, T_ax)
        lo, hi = (T_ax, T_ex) if part == "first_half" else (T_ex, T_ax)
        return np.concatenate([int_ax.gemm(A, B[:, :h], lo), int_ax.gemm(A, B[:, h:], hi)], axis=-1)
    return fn


def main():
    te = mnist(False)
    x, y = te.data.numpy(), te.targets.numpy().astype(np.int64)
    params = int_ref.layer_params(NPZ)
    names = [p["name"] for p in params]
    exact = int_ax.table_gemm(cores.table("EXACT"))
    T = cores.table(CORE)

    def accuracy(fns):
        return 100.0 * float((int_ax.run_gemm_fns(params, x, fns).argmax(1) == y).mean())

    base = accuracy([exact] * len(params))
    every = accuracy([int_ax.table_gemm(T)] * len(params))
    grid = {}
    for i, name in enumerate(names):
        grid[name] = {}
        for part in PARTS:
            fns = [exact] * len(params)
            fns[i] = split_gemm(T, part)
            a = accuracy(fns)
            grid[name][part] = {"test_acc": a, "change_points": a - base,
                                "channels": params[i]["B"].shape[1] if part == "whole" else params[i]["B"].shape[1] // 2}
            print(f"  s1 {CORE} in {name} {part}: {a:.2f}% ({a - base:+.2f})", flush=True)
    worst = min(((n, p) for n in names for p in PARTS), key=lambda np_: grid[np_[0]][np_[1]]["test_acc"])
    w = grid[worst[0]][worst[1]]
    sign = "+" if w["change_points"] >= 0 else "-"
    summary = (f"DRUM3 in one place, Project B parameters, no fine-tuning: EXACT {rnd(base, 2)}%, every layer "
               f"{rnd(every, 2)}%; most sensitive: {worst[0]} {worst[1].replace('_', ' ')} {rnd(w['test_acc'], 2)}% "
               f"({sign}{rnd(abs(w['change_points']), 2)} points); map: docs/ax/sensitivity.png")
    out = {"core": CORE, "params": NPZ + " (Project B, no fine-tuning)", "test_images": int(len(y)),
           "exact_test_acc": base, "all_layers_test_acc": every, "grid": grid, "parts": list(PARTS),
           "status": "done", "summary": summary}
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(os.path.dirname(PNG), exist_ok=True)
    M = np.array([[grid[n][p]["change_points"] for p in PARTS] for n in names])
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=110)
    lim = max(abs(M).max(), 0.05)
    im = ax.imshow(M, cmap="RdBu", vmin=-lim, vmax=lim)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(j, i, ("+" if v >= 0 else "-") + rnd(abs(v), 2), ha="center", va="center", fontsize=9,
                    color="white" if abs(v) > 0.6 * lim else "black")
    ax.set_xticks(range(len(PARTS)))
    ax.set_xticklabels(["whole layer", "first half of\nout channels", "last half of\nout channels"], fontsize=8)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_title(f"{CORE} in one place: test accuracy change vs EXACT ({rnd(base, 2)}%), points", fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(PNG)
    plt.close(fig)
    print(f"ax-stretch-s1: {summary} -> {OUT}")


if __name__ == "__main__":
    main()
