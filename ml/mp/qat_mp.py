"""Mixed-precision QAT for all 27 per-layer configurations (MIXPREC_PLAN.md MP1, section 2.3).

Per configuration cfg = (b_conv1, b_conv2, b_fc):
  1. start from ml/checkpoints/mnist_fp32.pt; activation scales fixed from the FP32 network's
     calibration (P99.99 over 1,000 training images, ml/mp/quant_mp.py), as in Project B's QAT
  2. fake-quant weights and activations exactly as the integer scheme (straight-through estimator),
     Adam lr 1e-4, batch 64, seed 0, 3 epochs, on training images 0..54,999
  3. if cfg has a 2-bit layer and the integer model's accuracy on the validation split (training
     images 55,000..59,999) is below 95%, 3 more epochs, once. The test set is never used for a
     decision ("never tune on the test set")
  4. export the integer network (quant_mp.build) and measure the golden model (int_mp) on all
     10,000 test images
Checkpoints are cached in ml/checkpoints/mp/cfg_<b1><b2><b3>.pt (committed: MPS training is not
bit-reproducible, so make all re-exports from them instead of retraining); --force retrains.
Writes results/mp_configs.json.
"""
import argparse
import itertools
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.data import mnist
from ml.model import load_fp32, pick_device, seed_all
from ml.qat import _RoundSTE, fq_act, fq_weight
from ml.mp import int_mp, quant_mp
from ml.mp.int_mp import act_hi

CKDIR = "ml/checkpoints/mp"
EXDIR = "build/mp/export"
N_TRAIN = 55000
EPOCHS, EXTRA, LR, SEED, VAL_MIN = 3, 3, 1e-4, 0, 95.0
CONFIGS = list(itertools.product((8, 4, 2), repeat=3))
LAYER_KN = {"conv1": (9, 8), "conv2": (72, 16), "fc": (400, 10)}    # GEMM K and N per layer


def tag(cfg):
    return "".join(str(b) for b in cfg)


def fq_ternary(w):
    """Ternary fake-quant (TWN), per output channel, straight-through gradient."""
    wd = w.detach()
    flat = wd.abs().flatten(1)
    delta = 0.7 * flat.mean(1)
    keep = flat > delta[:, None]
    s = (flat * keep).sum(1) / keep.sum(1).clamp(min=1)
    s = torch.where(keep.sum(1) > 0, s, torch.ones_like(s))
    q = torch.sign(wd) * keep.reshape(wd.shape) * s.reshape((-1,) + (1,) * (w.dim() - 1))
    return w + (q - w).detach()


def fq_w(w, b):
    return fq_ternary(w) if b == 2 else fq_weight(w, 127 if b == 8 else 7)


class MPQNet(nn.Module):
    """Fake-quant mirror of the integer network for cfg (int_mp semantics, float arithmetic)."""

    def __init__(self, net, cfg, raw):
        super().__init__()
        self.net, self.cfg = net, tuple(cfg)
        sa = quant_mp.act_scales(raw, cfg)
        self.s1, self.s2 = sa["conv1"], sa["conv2"]

    def forward(self, x):
        n, (b1, b2, b3) = self.net, self.cfg
        x = fq_act(x, 1.0 / act_hi(b1), 0, act_hi(b1))
        x = F.conv2d(x, fq_w(n.conv1.weight, b1), n.conv1.bias)
        x = F.max_pool2d(fq_act(x, self.s1, 0, act_hi(b2)), 2)        # clamp at 0 is the ReLU
        x = F.conv2d(x, fq_w(n.conv2.weight, b2), n.conv2.bias)
        x = F.max_pool2d(fq_act(x, self.s2, 0, act_hi(b3)), 2)
        return F.linear(x.flatten(1), fq_w(n.fc.weight, b3), n.fc.bias)


def train(net, cfg, raw, epochs, device, log):
    seed_all(SEED)
    q = MPQNet(net, cfg, raw).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    g = torch.Generator()
    g.manual_seed(SEED)
    ds = torch.utils.data.Subset(mnist(True), range(N_TRAIN))
    tl = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=True, generator=g, num_workers=0)
    for ep in range(epochs):
        q.train()
        tot = cnt = 0.0
        for x, y in tl:
            x, y = x.to(device), y.to(device)
            loss = F.cross_entropy(q(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
            cnt += len(y)
        log.append({"epoch": len(log) + 1, "lr": LR, "train_loss": tot / cnt})
    net.cpu()
    return net


def int_accuracy(arrays, images, labels):
    logits = int_mp.run_network(int_mp.layer_params(arrays), images)
    return 100.0 * float((logits.argmax(1) == labels).mean())


def weight_bytes(cfg):
    """Packed B bytes as stored in the B buffer: k_steps rows of ceil(N/4) 32-bit words."""
    per = {name: 4 * int_mp.k_steps(K, b) * -(-N // 4) for (name, (K, N)), b in zip(LAYER_KN.items(), cfg)}
    return sum(per.values()), per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(CKDIR, exist_ok=True)
    os.makedirs(EXDIR, exist_ok=True)
    device = pick_device()
    fp32 = load_fp32()
    raw = quant_mp.calib_raw(fp32)
    tr = mnist(True)
    val_x, val_y = tr.data.numpy()[N_TRAIN:], tr.targets.numpy()[N_TRAIN:].astype(np.int64)
    te = mnist(False)
    test_x, test_y = te.data.numpy(), te.targets.numpy().astype(np.int64)
    out = {"scheme": "MIXPREC_PLAN.md section 2.3", "train_images": N_TRAIN, "val_images": len(val_y),
           "test_images": len(test_y), "epochs": EPOCHS, "extra_epochs_if_2bit_val_below": [EXTRA, VAL_MIN],
           "lr": LR, "seed": SEED, "calib_raw_p9999": raw, "configs": {}}
    for cfg in CONFIGS:
        ck = os.path.join(CKDIR, f"cfg_{tag(cfg)}.pt")
        t0 = time.time()
        if os.path.exists(ck) and not args.force:
            d = torch.load(ck, map_location="cpu")
            net = load_fp32()
            net.load_state_dict(d["state_dict"])
            log, trained = d["log"], False
        else:
            net, log = load_fp32(), []
            train(net, cfg, raw, EPOCHS, device, log)
            if 2 in cfg:
                arrays, _ = quant_mp.build(net, cfg, raw)
                v = int_accuracy(arrays, val_x, val_y)
                log[-1]["val_int_acc"] = v
                if v < VAL_MIN:
                    net.to(device)
                    train(net, cfg, raw, EXTRA, device, log)
            torch.save({"state_dict": net.state_dict(), "log": log, "cfg": list(cfg)}, ck)
            trained = True
        arrays, info = quant_mp.build(net, cfg, raw)
        np.savez(os.path.join(EXDIR, f"cfg_{tag(cfg)}.npz"), **arrays)
        acc = int_accuracy(arrays, test_x, test_y)
        val = int_accuracy(arrays, val_x, val_y)
        wb, wbl = weight_bytes(cfg)
        out["configs"][",".join(map(str, cfg))] = {
            "cfg": list(cfg), "test_acc": acc, "val_acc": val, "epochs": len(log), "log": log,
            "weight_bytes": wb, "weight_bytes_per_layer": wbl, **info, "collapsed": acc < 50.0}
        print(f"  cfg {tag(cfg)}: test {acc:.2f}% (val {val:.2f}%), {len(log)} epochs, weight bytes {wb}"
              f"{', trained' if trained else ''} ({time.time() - t0:.0f} s)", flush=True)
    out["all_recorded"] = len(out["configs"]) == 27
    with open("results/mp_configs.json", "w") as f:
        json.dump(out, f, indent=1)
    best = max(out["configs"].values(), key=lambda c: c["test_acc"])
    print(f"mp-qat: {len(out['configs'])}/27 configurations -> results/mp_configs.json "
          f"(best {tag(best['cfg'])} {best['test_acc']:.2f}%)")


if __name__ == "__main__":
    main()
