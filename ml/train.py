"""Phase 1: FP32 MNIST CNN (PROJECT_B_PLAN.md section 2.1).

Procedure:
  1. If ml/checkpoints/mnist_fp32.pt exists and FORCE is not set: skip.
  2. If Project 2's checkpoint exists in ../riscv-pipeline, copy it (shared model, section 2.1);
     otherwise train from scratch: Adam lr 1e-3, batch 64, 6 epochs, seed 0.
  3. If test accuracy < 98.5%: Phase 1 fallback, 4 more epochs at lr 5e-4.
Writes results/train_mnist.json with per-epoch test accuracy.
"""
import argparse
import json
import os
import shutil

import torch
import torch.nn.functional as F

from ml.data import loader
from ml.model import CKPT, Net, evaluate, pick_device, seed_all

SHARED = "../riscv-pipeline/model/xqdot/checkpoints/mnist_fp32.pt"
SHARED_COPY = "ml/checkpoints/mnist_fp32_shared.pt"
TARGET = 98.5
OUT = "results/train_mnist.json"


def train_epochs(net, epochs, lr, device, log, tag, test_loader):
    net.to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    tl = loader(True, batch=64, shuffle=True, seed=len(log))  # seeded shuffle, distinct per epoch block
    for ep in range(epochs):
        net.train()
        tot = n = 0
        for x, y in tl:
            x, y = x.to(device), y.to(device)
            loss = F.cross_entropy(net(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * y.numel()
            n += y.numel()
        net.cpu()
        acc = evaluate(net, test_loader)
        net.to(device)
        log.append({"stage": tag, "epoch": ep + 1, "lr": lr, "train_loss": tot / n, "test_acc": acc})
        print(f"  {tag} epoch {ep + 1}: loss {tot / n:.4f}  test {acc:.2f}%")
    net.cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", type=int, default=0)
    args = ap.parse_args()
    if os.path.exists(CKPT) and not args.force:
        print(f"train: {CKPT} exists, skipping (FORCE=1 to redo)")
        return
    seed_all(0)
    device = pick_device()
    test_loader = loader(False, batch=1000)
    log, info = [], {"device": str(device), "seed": 0}
    net = Net()
    if os.path.exists(SHARED):
        shutil.copyfile(SHARED, SHARED_COPY)
        net.load_state_dict(torch.load(SHARED, map_location="cpu"))  # strict: shapes must match
        acc = evaluate(net, test_loader)
        info["source"] = f"shared checkpoint copied from {SHARED} (Project 2), kept as {SHARED_COPY}"
        info["shared_test_acc"] = acc
        log.append({"stage": "shared", "epoch": 0, "test_acc": acc})
        print(f"train: loaded shared checkpoint, test {acc:.2f}%")
    else:
        info["source"] = "trained from scratch (Adam 1e-3, batch 64, 6 epochs, seed 0)"
        train_epochs(net, 6, 1e-3, device, log, "base", test_loader)
    acc = evaluate(net, test_loader)
    if acc < TARGET:
        print(f"train: {acc:.2f}% < {TARGET}%, fallback: 4 more epochs at lr 5e-4")
        info["fallback"] = "4 more epochs at lr 5e-4 (Phase 1 acceptance fallback)"
        train_epochs(net, 4, 5e-4, device, log, "fallback", test_loader)
        acc = evaluate(net, test_loader)
    torch.save(net.state_dict(), CKPT)
    info.update({"final_test_acc": acc, "target": TARGET, "pass": acc >= TARGET, "epochs": log})
    os.makedirs("results", exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(info, f, indent=2)
    print(f"train: final test accuracy {acc:.2f}% -> {CKPT} ({'PASS' if acc >= TARGET else 'FAIL'})")


if __name__ == "__main__":
    main()
