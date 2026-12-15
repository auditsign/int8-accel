"""Error-aware fine-tuning and accuracy per multiplier (APPROX_PLAN.md section 2.4, AX3).

Per multiplier (EXACT and the seven fixed approximate multipliers; DRUM_RC with one k for every
layer is the same table as EXACT, DRUM5, DRUM4 or DRUM3, and its per-layer search is AX5):
  1. Before: golden accuracy (ml/ax/int_ax.py) on the 10,000 test images with Project B's integer
     parameters (build/export/mnist_int8.npz), no fine-tuning.
  2. Fine-tune from Project B's INT8 model: ml/checkpoints/mnist_fp32.pt with Project B's
     activation scales (the s_out values stored in mnist_int8.npz). Project B's INT8 export is the
     PTQ of this checkpoint (QAT was not needed, DECISIONS.md P2), so this is Project B's QAT recipe
     (ml/qat.py: fixed activation scales, per-channel weights, straight-through rounding) with the
     multiplier's error added:
       forward  every conv / fc computes the exact integer product sum conv(q, w_q) plus
                sum_k e(a_k, w_k), e = T - a * w, gathered through im2col (built from strided
                slices, identical to F.unfold, which has no MPS kernel in torch 2.2) and the error
                table on integer tensors (int64 indices, int32 sums) cast to float32 only for the
                graph; the result is scaled by s_in * s_w and the float bias is added (as QNet)
       backward the exact-product gradient: the error term is detached (straight-through)
     Adam lr 1e-4, batch 64, seed 0, 2 epochs, training images 0..54,999 (55,000..59,999 are the
     validation split, as in Project 1). If the golden validation accuracy is still more than
     1 point below EXACT's with Project B's parameters on the same split, 2 more epochs, once.
     The test set is only measured, never used for a decision.
  3. Re-export with ml/quantize.build and the same activation scales (weights stay INT8; biases and
     per-channel weight scales, so m and sh, follow the fine-tuned weights) to
     build/ax/export/<name>.npz; golden accuracy on the test set.
EXACT is fine-tuned the same way with a zero error term: the control that separates the effect of
more training from the effect of training against the multiplier's error.
Checks: int_ax with EXACT gives int_ref's logits on all 10,000 test images; quantize.build of the
unchanged FP32 network with these scales reproduces mnist_int8.npz exactly.
Checkpoints are cached in ml/checkpoints/ax/<name>.pt (committed: MPS training is not
bit-reproducible, so make all re-exports from them); --force retrains. Writes results/ax_accuracy.json.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ml import int_ref
from ml.ax import cores, int_ax
from ml.data import mnist
from ml.model import load_fp32, pick_device, seed_all
from ml.qat import _RoundSTE
from ml.quantize import build

NPZ = "build/export/mnist_int8.npz"
CKDIR = "ml/checkpoints/ax"
EXDIR = "build/ax/export"
OUT = "results/ax_accuracy.json"
N_TRAIN = 55000
EPOCHS, EXTRA, LR, SEED, BATCH, GAP = 2, 2, 1e-4, 0, 64, 1.0
LAYERS = ("conv1", "conv2", "fc")


def same(a, b):
    """Exact equality of two exported arrays (floats bit for bit, NaN = NaN; strings and integers)."""
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype.kind == "f" or b.dtype.kind == "f":
        return a.shape == b.shape and np.array_equal(a, b, equal_nan=True)
    return a.shape == b.shape and np.array_equal(a, b)


def pb_scales(npz=NPZ):
    """Project B's activation scales (the requantised conv outputs), from its export."""
    z = np.load(npz)
    return {"conv1": float(z["conv1.s_out"]), "conv2": float(z["conv2.s_out"])}


def error_table(name, k=None):
    """e = T - a * b as a flat int32 tensor indexed by (a + 128) * 256 + (b + 128); None if exact."""
    T = cores.table(name, k)
    e = np.asarray(T, dtype=np.int64) - cores.table("EXACT")
    if not e.any():
        return None
    return torch.from_numpy(e.reshape(-1).astype(np.int32))


def round_ste(x):
    return _RoundSTE.apply(x)


def err_sum(q, wq, E):
    """sum_k e(a_k, w_k) per output: q integer-valued activations [B, C, H, W] (conv) or [B, K] (fc),
    wq integer-valued weights [N, C, kh, kw] or [N, K]. Integer gather and sum, float32 result
    shaped like the layer output."""
    conv = wq.dim() == 4
    if conv:
        kh, kw = wq.shape[2], wq.shape[3]
        oh, ow = q.shape[2] - kh + 1, q.shape[3] - kw + 1
        # im2col from slices (F.unfold has no MPS kernel in torch 2.2): [B, K, L], K in (c, i, j)
        # order like weight.reshape(N, -1) and int_ref.im2col, L = oh * ow
        cols = torch.stack([q[:, :, i:i + oh, j:j + ow] for i in range(kh) for j in range(kw)], dim=2)
        cols = cols.reshape(q.shape[0], -1, oh * ow)
    else:
        cols = q.unsqueeze(-1)                                 # [B, K, 1]
    a = torch.round(cols).long() + 128
    w = torch.round(wq.reshape(wq.shape[0], -1)).long() + 128  # [N, K]
    idx = a.transpose(1, 2).unsqueeze(-1) * 256 + w.t().unsqueeze(0).unsqueeze(0)   # [B, L, K, N]
    e = E[idx].sum(dim=2, dtype=torch.int32)                   # [B, L, N]
    e = e.transpose(1, 2).float()                              # [B, N, L]
    return e.reshape(e.shape[0], e.shape[1], oh, ow) if conv else e.squeeze(-1)


class AxQNet(nn.Module):
    """Fake-quant mirror of the integer network with the multiplier's error in every layer.
    tables: per-layer error tables (error_table; None = exact)."""

    def __init__(self, net, scales, tables):
        super().__init__()
        self.net = net
        self.s = {"conv1": 1.0 / 127.0, "conv2": float(scales["conv1"]), "fc": float(scales["conv2"])}
        self.s_out = {"conv1": float(scales["conv1"]), "conv2": float(scales["conv2"])}
        self.tables = list(tables)

    def to(self, device):
        super().to(device)
        self.tables = [None if t is None else t.to(device) for t in self.tables]
        return self

    def layer(self, i, name, q):
        mod = getattr(self.net, name)
        w = mod.weight
        s_w = w.detach().abs().flatten(1).max(1).values.clamp(min=1e-12) / 127.0
        shape = (-1,) + (1,) * (w.dim() - 1)
        wq = torch.clamp(round_ste(w / s_w.reshape(shape)), -127, 127)
        acc = F.conv2d(q, wq) if w.dim() == 4 else F.linear(q, wq)
        if self.tables[i] is not None:
            acc = acc + err_sum(q.detach(), wq.detach(), self.tables[i])
        osh = (1, -1, 1, 1) if w.dim() == 4 else (1, -1)
        return acc * (self.s[name] * s_w).reshape(osh) + mod.bias.reshape(osh)

    def forward(self, x):
        q = torch.clamp(round_ste(x * 127.0), 0, 127)
        y = self.layer(0, "conv1", q)
        q = F.max_pool2d(torch.clamp(round_ste(y / self.s_out["conv1"]), 0, 127), 2)    # ReLU = clamp at 0
        y = self.layer(1, "conv2", q)
        q = F.max_pool2d(torch.clamp(round_ste(y / self.s_out["conv2"]), 0, 127), 2)
        return self.layer(2, "fc", q.flatten(1))


def train_data():
    ds = mnist(True)
    x = ds.data[:N_TRAIN].float().div(255.0)[:, None]
    y = ds.targets[:N_TRAIN].long()
    return x, y


def train(net, scales, tables, epochs, device, log, data=None, seed=SEED):
    """Error-aware fine-tuning of net (FP32 weights, in place) for `epochs` epochs."""
    seed_all(seed)
    x_all, y_all = data if data is not None else train_data()
    q = AxQNet(net, scales, tables).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    g = torch.Generator()
    g.manual_seed(seed + len(log))            # a different, seeded order for each epoch
    for _ in range(epochs):
        q.train()
        perm = torch.randperm(len(y_all), generator=g)
        tot = 0.0
        for s in range(0, len(perm), BATCH):
            idx = perm[s:s + BATCH]
            x, y = x_all[idx].to(device), y_all[idx].to(device)
            loss = F.cross_entropy(q(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        log.append({"epoch": len(log) + 1, "lr": LR, "train_loss": tot / len(perm)})
    net.cpu()
    return net


def splits():
    tr, te = mnist(True), mnist(False)
    return ((tr.data.numpy()[N_TRAIN:], tr.targets.numpy()[N_TRAIN:].astype(np.int64)),
            (te.data.numpy(), te.targets.numpy().astype(np.int64)))


def export(net, scales, path):
    arrays, notes = build(net, scales)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, **arrays)
    return int_ref.layer_params(arrays), notes


def finetune_one(name, ks, scales, val, ref_val, device, force, ckpt, data, log_extra=True, seed=SEED):
    """Fine-tune (or load) one configuration: multiplier `name` (per-layer k for DRUM_RC), training
    seed `seed` (SEED = 0 for every published configuration; scripts/ax_ablation.py adds 1 and 2).
    Returns (net, log, trained)."""
    tables = [error_table(name if name != "DRUM_RC" else "DRUM_RC", k) for k in ks] if name == "DRUM_RC" \
        else [error_table(name)] * 3
    if os.path.exists(ckpt) and not force:
        d = torch.load(ckpt, map_location="cpu")
        net = load_fp32()
        net.load_state_dict(d["state_dict"])
        return net, d["log"], False
    net, log = load_fp32(), []
    train(net, scales, tables, EPOCHS if log_extra else 1, device, log, data, seed)
    if log_extra:
        params, _ = export(net, scales, os.path.join(EXDIR, "tmp.npz"))
        v = int_ax.accuracy(params, val[0], val[1], name, list(ks) if name == "DRUM_RC" else None)
        log[-1]["val_int_acc"] = v
        if v < ref_val - GAP:
            net.to(device)
            train(net, scales, tables, EXTRA, device, log, data, seed)
    os.makedirs(os.path.dirname(ckpt), exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "log": log, "multiplier": name,
                "ks": list(ks) if ks else None, **({"seed": seed} if seed != SEED else {})}, ckpt)
    return net, log, True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", type=int, default=0)
    ap.add_argument("--only", default=None, help="comma-separated multipliers (default: all fixed)")
    args = ap.parse_args()
    t_start = time.time()
    device = pick_device()
    scales = pb_scales()
    val, test = splits()
    pb = int_ref.layer_params(NPZ)

    # checks: EXACT table GEMM == int_ref; build() of the unchanged checkpoint == Project B's export
    exact_ok = bool(np.array_equal(int_ax.run_network(pb, test[0], "EXACT"), int_ref.run_network(pb, test[0])))
    arrays, _ = build(load_fp32(), scales)
    z = np.load(NPZ)
    rebuild_ok = set(arrays) == set(z.files) and all(same(arrays[k], z[k]) for k in z.files)
    print(f"ax-train: int_ax EXACT == int_ref on {len(test[1])} test images: {exact_ok}; "
          f"quantize.build(mnist_fp32.pt) == mnist_int8.npz: {rebuild_ok}", flush=True)

    names = args.only.split(",") if args.only else list(cores.FIXED)
    ref_val = int_ax.accuracy(pb, val[0], val[1], "EXACT")
    data = train_data()
    prev = json.load(open(OUT)) if os.path.exists(OUT) and args.only else {}
    res = prev.get("multipliers", {})
    for name in names:
        t0 = time.time()
        before = int_ax.accuracy(pb, test[0], test[1], name)
        before_val = int_ax.accuracy(pb, val[0], val[1], name)
        net, log, trained = finetune_one(name, None, scales, val, ref_val, device, args.force,
                                         os.path.join(CKDIR, f"{name}.pt"), data)
        params, notes = export(net, scales, os.path.join(EXDIR, f"{name}.npz"))
        after = int_ax.accuracy(params, test[0], test[1], name)
        after_val = int_ax.accuracy(params, val[0], val[1], name)
        res[name] = {"axm": name, "before_test_acc": before, "after_test_acc": after,
                     "before_val_acc": before_val, "after_val_acc": after_val,
                     "epochs": len(log), "extra_epochs_run": len(log) > EPOCHS, "log": log,
                     "clamp_notes": notes, "export": os.path.join(EXDIR, f"{name}.npz")}
        print(f"  {name:<9} before {before:6.2f}%  after {after:6.2f}%  (val {before_val:.2f} -> {after_val:.2f}; "
              f"{len(log)} epochs{', trained' if trained else ', cached'}; {time.time() - t0:.0f} s)", flush=True)
    res["DRUM_RC"] = {"axm": "DRUM_RC", "note": "one k for every layer gives the tables of EXACT (k = 8), DRUM5, "
                      "DRUM4 and DRUM3, so those rows apply; per-layer k: results/ax_rc_search.json"}
    out = {
        "test_images": int(len(test[1])), "val_images": int(len(val[1])), "train_images": N_TRAIN,
        "exact_crosscheck": {"images": int(len(test[1])), "int_ax_equals_int_ref_logits": exact_ok},
        "rebuild_equals_project_b_export": bool(rebuild_ok),
        "project_b_exact_val_acc": ref_val,
        "recipe": {"start": "ml/checkpoints/mnist_fp32.pt with Project B's activation scales (its INT8 export)",
                   "epochs": EPOCHS, "extra_epochs": EXTRA, "extra_if_val_below_exact_by": GAP, "lr": LR,
                   "batch": BATCH, "seed": SEED, "optimizer": "Adam", "device": str(device),
                   "forward": "exact integer product sum + sum of e = T - a*w (im2col from strided slices, "
                              "equal to F.unfold, + error table)",
                   "backward": "exact-product gradient (straight-through)"},
        "act_scales": scales, "multipliers": res,
    }
    out["pass"] = bool(exact_ok and rebuild_ok and all(n in res for n in cores.NAMES))
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(f"ax-train: {len(res)} entries -> {OUT} ({time.time() - t_start:.0f} s) {'PASS' if out['pass'] else 'FAIL'}")
    if not out["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
