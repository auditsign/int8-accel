"""Mixed-precision quantisation (MIXPREC_PLAN.md section 2.3) of the MNIST CNN.

cfg = (b_conv1, b_conv2, b_fc), each in {8, 4, 2}. A GEMM's weights and its input activations
share its b. A layer's input width is that layer's b: the input image for conv1, the pooled
output of the previous layer otherwise.

  - input: s_in = 1 / act_hi(b1), q = round(x * act_hi(b1))   (act_hi(8) = 127, else 2^b - 1)
  - activations: per tensor, zero point 0, s_a = P99.99(|a|) / act_hi(b_next), calibrated on the
    post-ReLU conv output (before pooling) over 1,000 training images, as in Project B
  - weights, per output channel:
      b = 8: s_w = max|w| / 127, q = clip(round(w / s_w), -127, 127)        (Project B)
      b = 4: s_w = max|w| / 7,   q = clip(round(w / s_w), -7, 7)
      b = 2: ternary (Ternary Weight Networks): delta = 0.7 mean|w_n|, q = sign(w) if |w| > delta
             else 0, s_w = mean |w| over the surviving weights
  - bias b_q = round(b / (s_in s_w)); requant m / 2^sh ~= s_in s_w / s_out (ml.quantize.derive_mult,
    m in [2^14, 2^15), sh in [0, 47], asserted); clamp [0, act_hi(b_next)] after ReLU
build() returns npz arrays in Project B's format plus `<name>.bits`, read by int_mp.layer_params.
"""
import numpy as np
import torch

from ml import quantize
from ml.mp.int_mp import act_hi

LAYERS = ("conv1", "conv2", "fc")


@torch.no_grad()
def calib_raw(net, x=None, pct=quantize.PCT):
    """P<pct>(|a|) of each requantised activation (post-ReLU conv1 and conv2 outputs), unscaled."""
    if x is None:
        x = quantize.calib_images()
    acts = quantize.activations(net.cpu().eval(), x)
    return {k: float(np.percentile(v.abs().numpy().astype(np.float64), pct)) for k, v in acts.items()}


def act_scales(raw, cfg):
    """Activation scales for cfg: the conv1 output feeds conv2 (width b2), conv2's feeds fc (b3)."""
    return {"conv1": raw["conv1"] / act_hi(cfg[1]), "conv2": raw["conv2"] / act_hi(cfg[2])}


def quant_weight(w, b):
    """Per-output-channel weight quantisation at width b. Returns (q int64, s_w float64 [N])."""
    w = np.asarray(w, dtype=np.float64)
    flat = np.abs(w.reshape(w.shape[0], -1))
    shape = (-1,) + (1,) * (w.ndim - 1)
    if b in (8, 4):
        qmax = 127 if b == 8 else 7
        s_w = quantize.weight_scales(w, qmax)
        return quantize.quant_weight(w, s_w, qmax), s_w
    assert b == 2
    delta = 0.7 * flat.mean(axis=1)
    keep = flat > delta[:, None]
    cnt = keep.sum(axis=1)
    s_w = np.where(cnt > 0, (flat * keep).sum(axis=1) / np.maximum(cnt, 1), 1.0)
    q = (np.sign(w) * keep.reshape(w.shape)).astype(np.int64)
    return q, s_w.reshape(-1).astype(np.float64)


def build(net, cfg, raw, plan=None):
    """Integer parameters for cfg from a (QAT-trained) float net and the calibrated raw activation
    ranges. Returns (arrays for the npz, info) with info = m/sh ranges and clamp notes.
    plan: per-layer (name, kind, s_in, s_out, relu, raw, pool) for another network (stretch goal
    S3, ml/mp/cifar_mp.py), with cfg giving each layer's width; None = the MNIST network."""
    cfg = tuple(int(b) for b in cfg)
    sd = {k: v.detach().cpu().numpy().astype(np.float64) for k, v in net.state_dict().items()}
    if plan is None:
        sa = act_scales(raw, cfg)
        plan = [  # name, kind, s_in, s_out (None: raw INT32), relu, raw, pool
            ("conv1", "conv", 1.0 / act_hi(cfg[0]), sa["conv1"], True, False, True),
            ("conv2", "conv", sa["conv1"], sa["conv2"], True, False, True),
            ("fc", "fc", sa["conv2"], None, False, True, False),
        ]
    assert len(plan) == len(cfg), "one width per layer"
    arrays, notes, ms, shs = {"names": np.array([p[0] for p in plan])}, [], [], []
    for (name, kind, s_in, s_out, relu, is_raw, pool), b in zip(plan, cfg):
        w, bias = sd[f"{name}.weight"], sd[f"{name}.bias"]
        w_q, s_w = quant_weight(w, b)
        b_q = np.rint(bias / (s_in * s_w)).astype(np.int64)
        assert np.all(np.abs(b_q) < (1 << 31)), f"{name}: b_q exceeds INT32"
        n_out = w.shape[0]
        m = np.zeros(n_out, np.int64)
        sh = np.zeros(n_out, np.int64)
        if not is_raw:
            for n in range(n_out):
                m[n], sh[n], note = quantize.derive_mult(s_in * s_w[n] / s_out)
                if note:
                    notes.append(f"{name} channel {n}: {note}")
                else:
                    assert quantize.M_LO <= m[n] < quantize.M_HI and 0 <= sh[n] <= quantize.SH_MAX
            ms += m.tolist()
            shs += sh.tolist()
        pre = f"{name}."
        arrays.update({
            pre + "kind": np.array(kind), pre + "w": w_q.astype(np.int8), pre + "b_q": b_q,
            pre + "m": m, pre + "sh": sh, pre + "relu": np.int64(relu), pre + "raw": np.int64(is_raw),
            pre + "pool": np.int64(pool), pre + "pad": np.int64(0), pre + "s_in": np.float64(s_in),
            pre + "s_out": np.float64(s_out if s_out is not None else np.nan), pre + "s_w": s_w,
            pre + "bits": np.int64(b),
        })
    info = {"m_min": int(min(ms)), "m_max": int(max(ms)), "sh_min": int(min(shs)), "sh_max": int(max(shs)),
            "clamp_notes": notes}
    return arrays, info
