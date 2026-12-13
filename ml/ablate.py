"""Phase 7 ML ablations: test accuracy (full 10,000-image MNIST test set) for

  - FP32
  - INT8 PTQ                         (the Phase 2 scheme: P99.99 activation scales, per-channel weights)
  - INT8 QAT                         (always run here; 2 epochs, lr 1e-4, scales fixed from FP32 PTQ)
  - INT4-weight PTQ and QAT          (weights in [-7, 7], activations INT8, same requant scheme)
  - global magnitude pruning at 50 / 75 / 90 % sparsity of all conv/fc weights, 1-epoch masked
    fine-tune (Adam lr 5e-4), then INT8 PTQ (activation scales recalibrated on the pruned net)

Every quantised accuracy is integer-only: int_ref.run_network on the exported integer parameters
(no float arithmetic at inference). QAT rows also give the fake-quant accuracy. For pruning, the
per-layer zero fraction is that of the exported INT8 weights, and the MAC reduction is labelled
"potential; hardware does not skip zeros": per layer, every zero weight w[n, k] saves M MACs
(M = output pixels), summed over layers and divided by the total MACs per inference.

Trained models are cached in ml/checkpoints/ablate/ (pass --force to retrain), so reruns are
deterministic. Writes results/ablation.json.
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from ml import int_ref
from ml.data import loader, mnist
from ml.model import evaluate, load_fp32, pick_device, seed_all
from ml.qat import QNet, predict, train_qat
from ml.quantize import build, calib_images, calibrate

CK_DIR = "ml/checkpoints/ablate"
OUT = "results/ablation.json"
SPARSITY = (50, 75, 90)
QMAX = {"int8": 127, "int4": 7}
PRUNE_LR = 5e-4


def test_set():
    ds = mnist(False)
    return ds.data.numpy(), ds.targets.numpy().astype(np.int64)


def int_eval(net, scales, qmax_w, imgs, labels):
    """Integer-only accuracy of net quantised with these activation scales and weight range."""
    arrays, _ = build(net, scales, qmax_w=qmax_w)
    params = int_ref.layer_params(arrays)
    pred = int_ref.run_network(params, imgs).argmax(axis=1)
    return 100.0 * float((pred == labels).mean()), params


def fq_acc(net, scales, qmax_w, imgs, labels):
    pred = predict(QNet(net, scales, qmax_w), torch.from_numpy(imgs).float().div(255.0)[:, None]).numpy()
    return 100.0 * float((pred == labels).mean())


def weight_names(net):
    return [k for k, p in net.named_parameters() if k.endswith("weight")]


def global_mask(net, sparsity):
    """Global magnitude pruning: zero the `sparsity`% smallest |w| over all conv/fc weights."""
    names = weight_names(net)
    sd = dict(net.named_parameters())
    allw = torch.cat([sd[k].detach().abs().flatten() for k in names])
    n_prune = int(round(sparsity / 100.0 * allw.numel()))
    thr = torch.kthvalue(allw, n_prune).values if n_prune > 0 else torch.tensor(-1.0)
    mask = {k: (sd[k].detach().abs() > thr).float() for k in names}
    return mask


def finetune_masked(net, mask, epochs, lr, device, seed):
    seed_all(seed)
    net.to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    tl = loader(True, batch=64, shuffle=True, seed=seed)
    with torch.no_grad():
        for k, p in net.named_parameters():
            if k in mask:
                p.mul_(mask[k].to(device))
    for _ in range(epochs):
        net.train()
        for x, y in tl:
            x, y = x.to(device), y.to(device)
            loss = F.cross_entropy(net(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                for k, p in net.named_parameters():
                    if k in mask:
                        p.mul_(mask[k].to(device))
    net.cpu().eval()
    return net


def cached(path, force, make):
    """Load a cached state dict (and extras) or create it with make() -> (net, extra)."""
    if os.path.exists(path) and not force:
        ck = torch.load(path, map_location="cpu")
        net = load_fp32()
        net.load_state_dict(ck["state_dict"])
        return net, ck.get("extra", {}), True
    net, extra = make()
    os.makedirs(CK_DIR, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "extra": extra}, path)
    return net, extra, False


def sparsity_report(params, net_mask_frac, img):
    """img: one test image, used only to get each layer's M (output pixels) from its A operand."""
    _, ref = int_ref.run_network(params, img[None], return_layers=True)
    layers, macs, saved = [], 0, 0
    for p in params:
        M = int(ref[p["name"]]["A"].shape[1])
        zeros = int((p["w"] == 0).sum())
        total = int(p["w"].size)
        macs += M * total
        saved += M * zeros
        layers.append({"name": p["name"], "weights": total, "int8_zero_weights": zeros,
                       "zero_fraction": zeros / total, "mask_zero_fraction": net_mask_frac[p["name"]],
                       "macs": M * total, "potential_macs_skipped": M * zeros})
    return layers, {"macs_per_inference": macs, "potential_macs_skipped": saved,
                    "potential_mac_reduction": saved / macs,
                    "label": "potential; hardware does not skip zeros"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", type=int, default=0)
    args = ap.parse_args()
    seed_all(0)
    device = pick_device()
    imgs, labels = test_set()
    calib = calib_images()
    fp32 = load_fp32()
    fp32_acc = evaluate(fp32, loader(False, batch=1000))
    scales = calibrate(fp32, calib)
    rows = [{"name": "FP32", "weights": "fp32", "acts": "fp32", "test_acc": fp32_acc}]
    print(f"ablate: FP32 {fp32_acc:.2f}%")

    for prec in ("int8", "int4"):
        q = QMAX[prec]
        acc, _ = int_eval(fp32, scales, q, imgs, labels)
        rows.append({"name": f"{prec.upper()} PTQ", "weights": f"{prec} [-{q}, {q}]", "acts": "int8",
                     "test_acc": acc, "drop": fp32_acc - acc, "integer_only": True})
        print(f"ablate: {prec.upper()} PTQ {acc:.2f}%")

        def make_qat(q=q):
            net = load_fp32()
            log = []
            train_qat(net, scales, qmax_w=q, epochs=2, lr=1e-4, device=device, seed=0, log=log)
            return net, {"log": log}
        net, extra, reused = cached(f"{CK_DIR}/qat_{prec}.pt", args.force, make_qat)
        acc, _ = int_eval(net, scales, q, imgs, labels)
        rows.append({"name": f"{prec.upper()} QAT", "weights": f"{prec} [-{q}, {q}]", "acts": "int8",
                     "test_acc": acc, "drop": fp32_acc - acc, "integer_only": True,
                     "fakequant_test_acc": fq_acc(net, scales, q, imgs, labels),
                     "qat": "2 epochs, Adam lr 1e-4, activation scales fixed from FP32 PTQ",
                     "log": extra.get("log", []), "cached": reused})
        print(f"ablate: {prec.upper()} QAT {acc:.2f}%{' (cached)' if reused else ''}")

    prune = []
    for sp in SPARSITY:
        def make_pruned(sp=sp):
            net = load_fp32()
            mask = global_mask(net, sp)
            finetune_masked(net, mask, 1, PRUNE_LR, device, seed=sp)
            frac = {k.split(".")[0]: float(1.0 - m.mean()) for k, m in mask.items()}
            return net, {"mask_zero_fraction": frac}
        net, extra, reused = cached(f"{CK_DIR}/prune_{sp}.pt", args.force, make_pruned)
        f32 = evaluate(net, loader(False, batch=1000))
        sc = calibrate(net, calib)
        acc, params = int_eval(net, sc, 127, imgs, labels)
        names = {p["name"] for p in params}
        mfrac = {n: extra["mask_zero_fraction"].get(n) for n in names}
        layers, mac = sparsity_report(params, mfrac, imgs[0])
        nz = sum(l["int8_zero_weights"] for l in layers)
        nw = sum(l["weights"] for l in layers)
        prune.append({"sparsity_target": sp, "fp32_finetuned_acc": f32, "int8_ptq_acc": acc,
                      "drop_vs_fp32_baseline": fp32_acc - acc, "global_int8_zero_fraction": nz / nw,
                      "layers": layers, **mac, "integer_only": True, "cached": reused,
                      "method": "global magnitude, 1 masked fine-tune epoch (Adam lr 5e-4), "
                                "activation scales recalibrated, INT8 PTQ"})
        rows.append({"name": f"Pruned {sp}% + INT8 PTQ", "weights": "int8", "acts": "int8",
                     "test_acc": acc, "drop": fp32_acc - acc, "integer_only": True})
        print(f"ablate: pruned {sp}%: FP32 fine-tuned {f32:.2f}%, INT8 PTQ {acc:.2f}%, "
              f"potential MAC reduction {100 * mac['potential_mac_reduction']:.1f}% "
              f"(hardware does not skip zeros){' (cached)' if reused else ''}")

    out = {"test_images": int(len(labels)), "fp32_test_acc": fp32_acc,
           "calibration": "first 1,000 training images, P99.99 |post-ReLU conv output|",
           "rows": rows, "pruning": prune, "device_for_training": str(device),
           "complete": len(rows) == 5 + len(SPARSITY)}
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(f"ablate: {len(rows)} rows -> {OUT} ({'PASS' if out['complete'] else 'FAIL'})")
    raise SystemExit(0 if out["complete"] else 1)


if __name__ == "__main__":
    main()
