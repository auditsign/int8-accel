"""Post-training quantisation to the integer-only scheme of PROJECT_B_PLAN.md section 2.2.

- weights: symmetric, per output channel, s_w[n] = max|w[n]| / qmax_w (qmax_w = 127 for INT8)
- activations: symmetric, per tensor, s = P99.99(|a|) / 127 over 1,000 training images, taken on
  the tensor that is quantised: the post-ReLU conv output (before pooling; pooling is exact on INT8)
- input: s_in = 1/127
- bias: b_q[n] = round(b[n] / (s_in * s_w[n])), INT32
- requant multiplier: M[n] = s_in * s_w[n] / s_out ~= m[n] / 2^sh[n], m in [2^14, 2^15), sh in [0, 47]

build() returns the arrays that ml/export.py writes to the .npz read by int_ref.layer_params().
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

from ml import int_ref

CALIB_N = 1000
PCT = 99.99
M_LO, M_HI = 1 << 14, 1 << 15
SH_MAX = 47


def calib_images(n=CALIB_N):
    """The first n MNIST training images as float tensors in [0, 1] (deterministic)."""
    from ml.data import mnist
    ds = mnist(True)
    return ds.data[:n].float().div(255.0)[:, None]


@torch.no_grad()
def activations(net, x):
    """Post-ReLU conv outputs (the tensors that get requantised), keyed by layer name."""
    a1 = F.relu(net.conv1(x))
    a2 = F.relu(net.conv2(F.max_pool2d(a1, 2)))
    return {"conv1": a1, "conv2": a2}


def calibrate(net, x=None, pct=PCT):
    """Per-tensor activation scales: P<pct>(|a|) / 127 for each requantised activation."""
    if x is None:
        x = calib_images()
    net = net.cpu().eval()
    acts = activations(net, x)
    return {k: float(np.percentile(v.abs().numpy().astype(np.float64), pct)) / 127.0
            for k, v in acts.items()}


def weight_scales(w, qmax=127):
    """Per-output-channel symmetric scales. An all-zero channel (possible after pruning) gets 1.0."""
    mx = np.abs(w.reshape(w.shape[0], -1)).max(axis=1).astype(np.float64)
    return np.where(mx > 0, mx / qmax, 1.0)


def quant_weight(w, s_w, qmax=127):
    shape = (-1,) + (1,) * (w.ndim - 1)
    return np.clip(np.rint(w / s_w.reshape(shape)), -qmax, qmax).astype(np.int64)


def derive_mult(M):
    """M ~= m / 2^sh with m in [2^14, 2^15) and sh in [0, 47].

    Returns (m, sh, note). If M is so small that sh would exceed 47, sh is clamped to 47 and
    m = round(M * 2^47) (below 2^14); the note says so (section 7 fallback).
    """
    assert M > 0 and math.isfinite(M)
    f, e = math.frexp(M)            # M = f * 2^e, f in [0.5, 1)
    sh = 15 - e                     # M * 2^sh = f * 2^15 in [2^14, 2^15)
    m = int(round(f * M_HI))
    if m == M_HI:                   # rounding reached 2^15: renormalise
        m, sh = M_LO, sh - 1
    note = None
    if sh > SH_MAX:
        m, sh = int(round(M * 2.0 ** SH_MAX)), SH_MAX
        note = f"sh clamped to {SH_MAX}, m = {m}"
    if sh < 0:
        raise ValueError(f"requant multiplier {M} too large (sh < 0)")
    return m, sh, note


def build(net, act_scales, qmax_w=127, plan=None):
    """Integer parameters for the whole network.

    plan: list of (name, kind, s_in, s_out (None: raw INT32 output), relu, raw, pool) per layer;
    None means the MNIST network of Project B. Returns (arrays, notes): arrays maps npz keys to
    NumPy arrays (see int_ref.layer_params); notes lists any clamped channels.
    """
    sd = {k: v.detach().cpu().numpy().astype(np.float64) for k, v in net.state_dict().items()}
    if plan is None:
        plan = [  # name, kind, s_in, s_out (None: raw INT32 output), relu, raw, pool
            ("conv1", "conv", int_ref.INPUT_SCALE, act_scales["conv1"], True, False, True),
            ("conv2", "conv", act_scales["conv1"], act_scales["conv2"], True, False, True),
            ("fc", "fc", act_scales["conv2"], None, False, True, False),
        ]
    arrays, notes = {"names": np.array([p[0] for p in plan])}, []
    for name, kind, s_in, s_out, relu, raw, pool in plan:
        w, b = sd[f"{name}.weight"], sd[f"{name}.bias"]
        s_w = weight_scales(w, qmax_w)
        w_q = quant_weight(w, s_w, qmax_w)
        b_q = np.rint(b / (s_in * s_w)).astype(np.int64)
        assert np.all(np.abs(b_q) < (1 << 31)), f"{name}: b_q exceeds INT32"
        n_out = w.shape[0]
        m = np.zeros(n_out, np.int64)
        sh = np.zeros(n_out, np.int64)
        if not raw:
            for n in range(n_out):
                m[n], sh[n], note = derive_mult(s_in * s_w[n] / s_out)
                if note:
                    notes.append(f"{name} channel {n}: {note}")
                else:
                    assert M_LO <= m[n] < M_HI and 0 <= sh[n] <= SH_MAX
        pre = f"{name}."
        arrays.update({
            pre + "kind": np.array(kind), pre + "w": w_q.astype(np.int8), pre + "b_q": b_q,
            pre + "m": m, pre + "sh": sh, pre + "relu": np.int64(relu), pre + "raw": np.int64(raw),
            pre + "pool": np.int64(pool), pre + "pad": np.int64(0), pre + "s_in": np.float64(s_in),
            pre + "s_out": np.float64(s_out if s_out is not None else np.nan),
            pre + "s_w": s_w,
        })
    return arrays, notes
