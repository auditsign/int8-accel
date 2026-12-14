"""Project 3 stretch goal S3: CIFAR-10 with approximate multipliers (APPROX_PLAN.md AX8).

Network: Project B's S3 CifarNet (ml/cifar.py: conv1 3->16, conv2 16->32, conv3 32->32, fc 512->10),
its FP32 checkpoint and its INT8 activation scales (build/export/cifar_int8.npz, `make stretch-s3`).
Three configurations:
  EXACT    the exact multiplier, fine-tuned with the same recipe (the control, as AX3's EXACT on MNIST)
  DRUM4    DRUM4 in every layer
  DRUM_RC  the lowest-cost RTL pick of the MNIST per-layer search (results/ax_rc_search.json), mapped
           by layer role as in Project 1's CIFAR search: conv1 = k1, conv2 = conv3 = k2, fc = k3
For each: golden accuracy (ml/ax/int_ax) with Project B's CIFAR parameters (before), error-aware
fine-tuning with ml/ax/finetune's recipe (exact integer product sum plus the detached error term,
straight-through, Adam lr 1e-4, batch 64, seed 0, 2 epochs, 2 more once if the validation accuracy
is more than 1 point below EXACT's with Project B's parameters), on training images 0..44,999 with
random horizontal flips (Project B's CIFAR augmentation; validation 45,000..49,999, as in Project 1's
CIFAR search), re-export with ml/quantize.build and the same activation scales, golden accuracy on
the 10,000 test images (after), and the first 20 test images on the RTL (N_ARR = 8, AXM set, AXK
per layer for DRUM_RC), layer by layer against int_ax; per-layer cycles must equal Project B's S3
run (results/stretch_s3.json). LUTs: the -nodsp PE LUT4 of results/ax_synth.json and the LUT cost
proxy over CIFAR's layer MACs (ml/ax/rc_search's definition).
Checkpoints: ml/checkpoints/ax/cifar_<name>.pt (committed). Writes results/ax_stretch_s3.json.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from host.run_network import run as run_rtl
from ml import int_ref
from ml.ax import cores, int_ax
from ml.ax import finetune as ft
from ml.ax import rc_search
from ml.cifar import CKPT as FP32_CKPT, CifarNet, cifar_uint8, plan as cifar_plan
from ml.model import pick_device, seed_all
from ml.quantize import build

NPZ = "build/export/cifar_int8.npz"
OUT = "results/ax_stretch_s3.json"
CKDIR = os.path.join(ft.CKDIR)
EXDIR = "build/ax/cifar"
N_TRAIN, N_VAL_END = 45000, 50000
RTL_IMAGES = 20
PB_S3 = "results/stretch_s3.json"


def load_fp32():
    net = CifarNet()
    net.load_state_dict(torch.load(FP32_CKPT, map_location="cpu")["state_dict"])
    return net.eval()


def pb_scales(npz=NPZ):
    z = np.load(npz)
    return {n: float(z[f"{n}.s_out"]) for n in ("conv1", "conv2", "conv3")}


class PlanQNet(nn.Module):
    """ml/ax/finetune.AxQNet for any quantize.build plan: per layer, fake-quant conv / fc with the
    multiplier's detached error term, scaled by s_in * s_w plus the float bias, then requantised
    (clamp at 0 with ReLU) and pooled, or returned raw."""

    def __init__(self, net, plan, tables):
        super().__init__()
        self.net, self.plan, self.tables = net, plan, list(tables)

    def to(self, device):
        super().to(device)
        self.tables = [None if t is None else t.to(device) for t in self.tables]
        return self

    def forward(self, x):
        q = torch.clamp(ft.round_ste(x * 127.0), 0, 127)            # int_ref.quantize_input
        for i, (name, kind, s_in, s_out, relu, raw, pool) in enumerate(self.plan):
            if kind == "fc":
                q = q.flatten(1)
            mod = getattr(self.net, name)
            w = mod.weight
            s_w = w.detach().abs().flatten(1).max(1).values.clamp(min=1e-12) / 127.0
            wq = torch.clamp(ft.round_ste(w / s_w.reshape((-1,) + (1,) * (w.dim() - 1))), -127, 127)
            acc = F.conv2d(q, wq) if kind == "conv" else F.linear(q, wq)
            if self.tables[i] is not None:
                acc = acc + ft.err_sum(q.detach(), wq.detach(), self.tables[i])
            osh = (1, -1, 1, 1) if kind == "conv" else (1, -1)
            y = acc * (s_in * s_w).reshape(osh) + mod.bias.reshape(osh)
            if raw:
                return y
            q = torch.clamp(ft.round_ste(y / s_out), 0 if relu else -128, 127)
            if pool:
                q = F.max_pool2d(q, 2)
        return q


def train(net, plan, tables, epochs, device, log, data, seed=ft.SEED):
    seed_all(seed)
    x_all, y_all = data
    q = PlanQNet(net, plan, tables).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=ft.LR)
    g = torch.Generator()
    g.manual_seed(seed + len(log))
    for _ in range(epochs):
        q.train()
        perm = torch.randperm(len(y_all), generator=g)
        flips = torch.rand(len(y_all), generator=g) < 0.5
        tot = 0.0
        for s in range(0, len(perm), ft.BATCH):
            idx = perm[s:s + ft.BATCH]
            x = x_all[idx].float().div(255.0)
            f = flips[s:s + ft.BATCH]
            x[f] = torch.flip(x[f], dims=[3])                 # random horizontal flips
            x, y = x.to(device), y_all[idx].to(device)
            loss = F.cross_entropy(q(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        log.append({"epoch": len(log) + 1, "lr": ft.LR, "train_loss": tot / len(perm)})
    net.cpu()
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", type=int, default=0)
    args = ap.parse_args()
    t_start = time.time()
    device = pick_device()
    scales = pb_scales()
    plan = cifar_plan(scales)
    pb = int_ref.layer_params(NPZ)
    xtr, ytr = cifar_uint8(True)
    xte, yte = cifar_uint8(False)
    val = (xtr[N_TRAIN:N_VAL_END], ytr[N_TRAIN:N_VAL_END])
    data = (torch.from_numpy(xtr[:N_TRAIN]), torch.from_numpy(ytr[:N_TRAIN]).long())
    arrays, _ = build(load_fp32(), scales, plan=plan)
    z = np.load(NPZ)
    rebuild_ok = set(arrays) == set(z.files) and all(ft.same(arrays[k], z[k]) for k in z.files)
    exact_test = int_ax.accuracy(pb, xte, yte, "EXACT")
    # how closely the training proxy (float fake-quant) tracks the integer model: EXACT predictions
    # on the first 1,000 test images, PlanQNet with no error term vs int_ref
    with torch.no_grad():
        pq = PlanQNet(load_fp32(), plan, [None] * 4).eval()(torch.from_numpy(xte[:1000]).float().div(255.0))
    proxy_agree = float((pq.argmax(1).numpy() == int_ref.run_network(pb, xte[:1000]).argmax(1)).mean())
    exact_val = int_ax.accuracy(pb, val[0], val[1], "EXACT")
    rc = json.load(open(rc_search.OUT))
    best = min(rc["rtl_points"], key=lambda k: rc["entries"][k]["cost_proxy"])
    k1, k2, k3 = rc["entries"][best]["ks"]
    rc_ks = [k1, k2, k2, k3]
    syn = json.load(open(rc_search.SYNTH))
    luts = rc_search.pe_luts()
    macs = []
    _, layers = int_ref.run_network(pb, xte[:1], return_layers=True)
    for p in pb:
        _, M, K = layers[p["name"]]["A"].shape
        macs.append(int(M * K * p["B"].shape[1]))
    pb_s3 = json.load(open(PB_S3))
    pb_cycles = [l["cycles"] for l in pb_s3["layers"]]
    print(f"ax-stretch-s3: rebuild == cifar_int8.npz: {rebuild_ok}; EXACT test {exact_test:.2f}%, val {exact_val:.2f}%; "
          f"DRUM_RC = MNIST pick {best} -> k {rc_ks}", flush=True)
    configs = {"EXACT": ("EXACT", None, [0, 0, 0, 0]), "DRUM4": ("DRUM4", None, [0, 0, 0, 0]),
               "DRUM_RC": ("DRUM_RC", rc_ks, [cores.K_AXK[k] for k in rc_ks])}
    layer_k = {"EXACT": [8] * 4, "DRUM4": [4] * 4}
    res = {}
    for name, (axm, ks, axks) in configs.items():
        t0 = time.time()
        tables = [ft.error_table("DRUM_RC", k) for k in ks] if ks else [ft.error_table(axm)] * 4
        before = int_ax.accuracy(pb, xte, yte, axm, ks)
        ckpt = os.path.join(CKDIR, f"cifar_{name}.pt")
        if os.path.exists(ckpt) and not args.force:
            d = torch.load(ckpt, map_location="cpu")
            net = load_fp32()
            net.load_state_dict(d["state_dict"])
            log, trained = d["log"], False
        else:
            net, log = load_fp32(), []
            train(net, plan, tables, ft.EPOCHS, device, log, data)
            arr, _ = build(net, scales, plan=plan)
            v = int_ax.accuracy(int_ref.layer_params(arr), val[0], val[1], axm, ks)
            log[-1]["val_int_acc"] = v
            if v < exact_val - ft.GAP:
                train(net, plan, tables, ft.EXTRA, device, log, data)
            os.makedirs(CKDIR, exist_ok=True)
            torch.save({"state_dict": net.state_dict(), "log": log, "multiplier": axm, "ks": ks}, ckpt)
            trained = True
        arr, notes = build(net, scales, plan=plan)
        os.makedirs(EXDIR, exist_ok=True)
        npz = os.path.join(EXDIR, f"{name}.npz")
        np.savez(npz, **arr)
        params = int_ref.layer_params(arr)
        after = int_ax.accuracy(params, xte, yte, axm, ks)
        s = run_rtl(8, RTL_IMAGES, npz=npz, name=f"ax_s3_{name}", images=xte, labels=yte, axm=axm, axks=axks)
        n_ok = sum(1 for im in s["per_image"] if im["logits_match"] and all(l["bitexact"] for l in im["layers"]))
        cyc = [l["cycles"] for l in s["layers"]]
        pe = "DRUM_RC" if axm == "DRUM_RC" else axm
        res[name] = {"axm": axm, "ks": ks, "axks": axks, "before_test_acc": before, "after_test_acc": after,
                     "epochs": len(log), "log": log, "trained_this_run": trained, "clamp_notes": notes,
                     "rtl_images": RTL_IMAGES, "rtl_inferences_bitexact": n_ok, "rtl_pass": bool(s["pass"]),
                     "rtl_correct_on_sample": s["rtl_correct_on_sample"], "rtl_cycles_per_layer": cyc,
                     "cycles_equal_project_b_s3": cyc == pb_cycles,
                     "pe_lut4_nodsp": syn["pe"][pe]["nodsp"]["lut4"],
                     "cost_proxy": int(sum(m * luts[k] for m, k in zip(macs, ks if ks else layer_k[axm]))),
                     "export": npz}
        print(f"  s3 {name}: test {before:.2f}% -> {after:.2f}% ({len(log)} epochs, "
              f"{'trained' if trained else 'cached'}); RTL {n_ok}/{RTL_IMAGES} bit-exact, cycles = Project B S3: "
              f"{cyc == pb_cycles} ({time.time() - t0:.0f} s)", flush=True)
    exact_cost = int(sum(m * luts[8] for m in macs))
    for e in res.values():
        e["cost_vs_exact"] = e["cost_proxy"] / exact_cost
    ok = rebuild_ok and all(e["rtl_inferences_bitexact"] == RTL_IMAGES and e["rtl_pass"] and e["cycles_equal_project_b_s3"]
                            for e in res.values())
    out = {"network": "Project B S3 CifarNet (conv1, conv2, conv3, fc)", "test_images": int(len(yte)),
           "val_images": int(len(val[1])), "train_images": N_TRAIN, "rebuild_equals_project_b_export": bool(rebuild_ok),
           "exact_test_acc": exact_test, "exact_val_acc": exact_val,
           "proxy_prediction_agreement_exact_1000": proxy_agree, "exact_pe_lut4_nodsp": luts[8],
           "exact_cost_proxy": exact_cost, "layer_macs": macs, "drum_rc_from_mnist_pick": best,
           "drum_rc_mapping": "conv1 = k1, conv2 = conv3 = k2, fc = k3", "configs": res,
           "status": "done" if ok else "failed", "pass": bool(ok)}
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(f"ax-stretch-s3: {'PASS' if ok else 'FAIL'} -> {OUT} ({time.time() - t_start:.0f} s)")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
