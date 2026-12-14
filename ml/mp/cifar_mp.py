"""Project 1 stretch goal S3 (MIXPREC_PLAN.md MP8): the 27-configuration search on CIFAR-10.

Network: Project B's S3 CifarNet (ml/cifar.py): conv1 3->16, conv2 16->32, conv3 32->32, fc 512->10.
It has four GEMM layers, so the 27 configurations (b1, b2, b3) map onto them as
conv1 = b1, conv2 = conv3 = b2, fc = b3 (first conv, middle convs, classifier, mirroring MNIST's
three layers; DECISIONS.md, MP8). Everything else follows section 2.3 and ml/mp/qat_mp.py:
  - start from ml/checkpoints/cifar_fp32.pt; activation scales fixed from its calibration
    (P99.99 of |post-ReLU conv output| over the first 1,000 training images), s_a = raw / (2^b - 1)
    for the next layer's width b; input q = round(x * (2^b1 - 1))
  - weights: 8-bit max/127, 4-bit max/7, 2-bit TWN ternary, per output channel (quant_mp)
  - fake-quant QAT with the straight-through estimator, Adam lr 1e-4, batch 64, seed 0, 3 epochs, on
    training images 0..44,999 with random horizontal flips (as Project B's CIFAR training)
  - the same extra-epoch rule as MNIST, unchanged: a configuration with a 2-bit layer whose integer
    validation accuracy (training images 45,000..49,999) is below 95% gets 3 more epochs, once
  - the integer golden model (int_mp) on all 10,000 test images gives the accuracy
Checkpoints: ml/checkpoints/mp_cifar/cfg_<b1b2b3>.pt (committed); exports build/mp/cifar/cfg_<...>.npz.
"""
import itertools
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from ml.cifar import CKPT as FP32_CKPT, CifarNet, cifar, cifar_uint8
from ml.model import pick_device, seed_all
from ml.mp import int_mp, quant_mp
from ml.mp.int_mp import act_hi
from ml.mp.qat_mp import fq_w
from ml.qat import fq_act

CKDIR = "ml/checkpoints/mp_cifar"
EXDIR = "build/mp/cifar"
N_TRAIN = 45000
EPOCHS, EXTRA, LR, SEED, VAL_MIN = 3, 3, 1e-4, 0, 95.0
CALIB_N, PCT = 1000, 99.99
CONFIGS = list(itertools.product((8, 4, 2), repeat=3))
LAYERS = ("conv1", "conv2", "conv3", "fc")


def widths(cfg):
    """Per-layer GEMM widths for a 27-configuration key (b1, b2, b3)."""
    b1, b2, b3 = cfg
    return (b1, b2, b2, b3)


def load_fp32():
    net = CifarNet()
    net.load_state_dict(torch.load(FP32_CKPT, map_location="cpu")["state_dict"])
    return net.eval()


@torch.no_grad()
def calib_raw(net):
    x, _ = cifar_uint8(True)
    x = torch.from_numpy(x[:CALIB_N]).float().div(255.0)
    net = net.cpu().eval()
    a1 = F.relu(net.conv1(x))
    a2 = F.relu(net.conv2(F.max_pool2d(a1, 2)))
    a3 = F.relu(net.conv3(F.max_pool2d(a2, 2)))
    return {k: float(np.percentile(v.abs().numpy().astype(np.float64), PCT))
            for k, v in (("conv1", a1), ("conv2", a2), ("conv3", a3))}


def act_scales(raw, w):
    """conv1 feeds conv2 (width w[1]), conv2 feeds conv3 (w[2]), conv3 feeds fc (w[3])."""
    return {"conv1": raw["conv1"] / act_hi(w[1]), "conv2": raw["conv2"] / act_hi(w[2]),
            "conv3": raw["conv3"] / act_hi(w[3])}


def plan(raw, w):
    sa = act_scales(raw, w)
    return [  # name, kind, s_in, s_out (None: raw INT32), relu, raw, pool
        ("conv1", "conv", 1.0 / act_hi(w[0]), sa["conv1"], True, False, True),
        ("conv2", "conv", sa["conv1"], sa["conv2"], True, False, True),
        ("conv3", "conv", sa["conv2"], sa["conv3"], True, False, False),
        ("fc", "fc", sa["conv3"], None, False, True, False),
    ]


class MPQCifar(torch.nn.Module):
    """Fake-quant mirror of the integer CIFAR network at layer widths w."""

    def __init__(self, net, w, raw):
        super().__init__()
        self.net, self.w = net, tuple(w)
        self.sa = act_scales(raw, w)

    def forward(self, x):
        n, w, sa = self.net, self.w, self.sa
        x = fq_act(x, 1.0 / act_hi(w[0]), 0, act_hi(w[0]))
        x = F.max_pool2d(fq_act(F.conv2d(x, fq_w(n.conv1.weight, w[0]), n.conv1.bias), sa["conv1"], 0, act_hi(w[1])), 2)
        x = F.max_pool2d(fq_act(F.conv2d(x, fq_w(n.conv2.weight, w[1]), n.conv2.bias), sa["conv2"], 0, act_hi(w[2])), 2)
        x = fq_act(F.conv2d(x, fq_w(n.conv3.weight, w[2]), n.conv3.bias), sa["conv3"], 0, act_hi(w[3]))
        return F.linear(x.flatten(1), fq_w(n.fc.weight, w[3]), n.fc.bias)


def train(net, w, raw, epochs, device, log):
    seed_all(SEED)
    q = MPQCifar(net.to(device), w, raw)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    g = torch.Generator()
    g.manual_seed(SEED)
    ds = torch.utils.data.Subset(cifar(True, augment=True), range(N_TRAIN))
    tl = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=True, generator=g, num_workers=0)
    for _ in range(epochs):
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


def build(net, cfg, raw):
    w = widths(cfg)
    return quant_mp.build(net, w, raw, plan=plan(raw, w))


def int_accuracy(arrays, images, labels):
    logits = int_mp.run_network(int_mp.layer_params(arrays), images)
    return 100.0 * float((logits.argmax(1) == labels).mean())


def tag(cfg):
    return "".join(str(b) for b in cfg)


def run_all(force=False, log_fn=print):
    """QAT (or load) every configuration; returns {key: record} and writes the exports."""
    os.makedirs(CKDIR, exist_ok=True)
    os.makedirs(EXDIR, exist_ok=True)
    device = pick_device()
    raw = calib_raw(load_fp32())
    xtr, ytr = cifar_uint8(True)
    val_x, val_y = xtr[N_TRAIN:], ytr[N_TRAIN:]
    test_x, test_y = cifar_uint8(False)
    out = {}
    for cfg in CONFIGS:
        ck = os.path.join(CKDIR, f"cfg_{tag(cfg)}.pt")
        t0 = time.time()
        if os.path.exists(ck) and not force:
            d = torch.load(ck, map_location="cpu")
            net = load_fp32()
            net.load_state_dict(d["state_dict"])
            log, trained = d["log"], False
        else:
            net, log = load_fp32(), []
            w = widths(cfg)
            train(net, w, raw, EPOCHS, device, log)
            if 2 in w:
                arrays, _ = build(net, cfg, raw)
                v = int_accuracy(arrays, val_x, val_y)
                log[-1]["val_int_acc"] = v
                if v < VAL_MIN:
                    train(net, w, raw, EXTRA, device, log)
            torch.save({"state_dict": net.state_dict(), "log": log, "cfg": list(cfg)}, ck)
            trained = True
        arrays, info = build(net, cfg, raw)
        np.savez(os.path.join(EXDIR, f"cfg_{tag(cfg)}.npz"), **arrays)
        acc = int_accuracy(arrays, test_x, test_y)
        val = int_accuracy(arrays, val_x, val_y)
        out[tag(cfg)] = {"cfg": list(cfg), "layer_widths": list(widths(cfg)), "test_acc": acc, "val_acc": val,
                         "epochs": len(log), "log": log, **info, "collapsed": acc < 50.0}
        log_fn(f"  cifar cfg {tag(cfg)}: test {acc:.2f}% (val {val:.2f}%), {len(log)} epochs"
               f"{', trained' if trained else ''} ({time.time() - t0:.0f} s)")
    return out, raw
