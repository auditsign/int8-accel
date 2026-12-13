"""Stretch goal S3: a small CIFAR-10 CNN, integer-only INT8, run on the accelerator.

Network (no padding, so every layer is a plain GEMM the accelerator already runs):
  conv1 3->16 3x3 -> ReLU -> maxpool   32x32 -> 30x30 -> 15x15
  conv2 16->32 3x3 -> ReLU -> maxpool  15x15 -> 13x13 -> 6x6 (floor)
  conv3 32->32 3x3 -> ReLU             6x6 -> 4x4
  fc    512 -> 10                      CHW flatten, raw INT32 logits
Inputs are pixels in [0, 1] (no normalisation), quantised exactly like MNIST: round(x * 127).
Quantisation uses the Project B scheme unchanged (ml/quantize.build with this network's plan).

Training: Adam lr 1e-3 for 15 epochs then 3e-4 for 5, batch 64, random horizontal flips, seed 0,
MPS if available. The checkpoint is kept in ml/checkpoints/cifar_fp32.pt and reused.

Usage: cifar.py [--force 1] -> build/export/cifar_int8.npz, results/cifar_model.json
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms

from ml import int_ref
from ml.model import pick_device, seed_all
from ml.quantize import build

CKPT = "ml/checkpoints/cifar_fp32.pt"
NPZ = "build/export/cifar_int8.npz"
OUT = "results/cifar_model.json"
CALIB_N = 1000
PCT = 99.99


class CifarNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3)
        self.conv2 = nn.Conv2d(16, 32, 3)
        self.conv3 = nn.Conv2d(32, 32, 3)
        self.fc = nn.Linear(512, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = F.relu(self.conv3(x))
        return self.fc(x.flatten(1))


def cifar(train, augment=False):
    t = [transforms.RandomHorizontalFlip()] if augment else []
    return datasets.CIFAR10(root="data", train=train, download=False,
                            transform=transforms.Compose(t + [transforms.ToTensor()]))


def cifar_uint8(train):
    """Whole split as uint8 [n, 3, 32, 32] (CHW) and int64 labels."""
    ds = cifar(train)
    return np.ascontiguousarray(ds.data.transpose(0, 3, 1, 2)), np.asarray(ds.targets, dtype=np.int64)


@torch.no_grad()
def evaluate(net, device=torch.device("cpu")):
    net = net.to(device).eval()
    dl = torch.utils.data.DataLoader(cifar(False), batch_size=1000, shuffle=False, num_workers=0)
    ok = n = 0
    for x, y in dl:
        ok += (net(x.to(device)).argmax(1).cpu() == y).sum().item()
        n += len(y)
    return 100.0 * ok / n


def train(net, device, log):
    seed_all(0)
    g = torch.Generator()
    g.manual_seed(0)
    dl = torch.utils.data.DataLoader(cifar(True, augment=True), batch_size=64, shuffle=True,
                                     generator=g, num_workers=0)
    net.to(device)
    for stage, (epochs, lr) in enumerate(((15, 1e-3), (5, 3e-4))):
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        for ep in range(epochs):
            net.train()
            tot = cnt = 0
            for x, y in dl:
                x, y = x.to(device), y.to(device)
                loss = F.cross_entropy(net(x), y)
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item() * len(y)
                cnt += len(y)
            acc = evaluate(net, device)
            log.append({"stage": stage, "epoch": ep + 1, "lr": lr, "train_loss": tot / cnt, "test_acc": acc})
            print(f"  cifar epoch {len(log)}: loss {tot / cnt:.4f} test {acc:.2f}%")
    return net.cpu().eval()


@torch.no_grad()
def calibrate(net, x, pct=PCT):
    a1 = F.relu(net.conv1(x))
    a2 = F.relu(net.conv2(F.max_pool2d(a1, 2)))
    a3 = F.relu(net.conv3(F.max_pool2d(a2, 2)))
    return {k: float(np.percentile(v.abs().numpy().astype(np.float64), pct)) / 127.0
            for k, v in (("conv1", a1), ("conv2", a2), ("conv3", a3))}


def plan(s):
    return [  # name, kind, s_in, s_out, relu, raw, pool
        ("conv1", "conv", int_ref.INPUT_SCALE, s["conv1"], True, False, True),
        ("conv2", "conv", s["conv1"], s["conv2"], True, False, True),
        ("conv3", "conv", s["conv2"], s["conv3"], True, False, False),
        ("fc", "fc", s["conv3"], None, False, True, False),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", type=int, default=0)
    args = ap.parse_args()
    seed_all(0)
    net, log = CifarNet(), []
    if os.path.exists(CKPT) and not args.force:
        ck = torch.load(CKPT, map_location="cpu")
        net.load_state_dict(ck["state_dict"])
        log = ck.get("log", [])
        print(f"cifar: reusing {CKPT}")
    else:
        train(net, pick_device(), log)
        os.makedirs(os.path.dirname(CKPT), exist_ok=True)
        torch.save({"state_dict": net.state_dict(), "log": log}, CKPT)
    net = net.cpu().eval()
    fp32 = evaluate(net)
    xtr, _ = cifar_uint8(True)
    calib = torch.from_numpy(xtr[:CALIB_N]).float().div(255.0)
    scales = calibrate(net, calib)
    arrays, notes = build(net, scales, plan=plan(scales))
    params = int_ref.layer_params(arrays)
    xte, yte = cifar_uint8(False)
    pred = int_ref.run_network(params, xte).argmax(axis=1)
    int8 = 100.0 * float((pred == yte).mean())
    os.makedirs(os.path.dirname(NPZ), exist_ok=True)
    np.savez(NPZ, **arrays)
    bounds = {p["name"]: int_ref.acc_bound(p) for p in params}
    info = {"fp32_test_acc": fp32, "int8_test_acc": int8, "drop_points": fp32 - int8,
            "calibration": f"first {CALIB_N} training images, P{PCT} of |post-ReLU conv output|",
            "act_scales": scales, "clamp_notes": notes, "acc_bounds": bounds,
            "acc_bounds_ok": all(b < (1 << 31) for b in bounds.values()), "train_log": log,
            "test_images": int(len(yte))}
    with open(OUT, "w") as f:
        json.dump(info, f, indent=1)
    print(f"cifar: FP32 {fp32:.2f}%, INT8 (int_ref) {int8:.2f}% -> {NPZ}, {OUT}")


if __name__ == "__main__":
    main()
