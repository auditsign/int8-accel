"""Mixed-precision golden model (MIXPREC_PLAN.md sections 2.1 and 2.3).

Extends ml/int_ref.py through its public API only: the GEMM, requantisation, clamp, pooling and
layer flow are int_ref's (run_layer, requant, gemm, maxpool2). This module adds what Project 1
changes around them, all in NumPy int64:

  - per-layer bit widths b in {8, 4, 2}: cfg = (b_conv1, b_conv2, b_fc)
  - input quantisation for b < 8: q = round(x * (2^b - 1)), unsigned
  - the configurable ReLU clamp ceiling: a layer's output is clamped to [0, 2^b_next - 1]
    (127 when the next layer is 8-bit), i.e. int_ref's `hi` per layer
  - lane packing and unpacking (the RTL's operand format) and the lane semantics of one byte pair

Lane semantics (section 2.1). PREC P8: one signed INT8 pair per byte. P4: two pairs, A unsigned
4-bit (0..15), B signed 4-bit (-8..7). P2: four pairs, A unsigned 2-bit (0..3), B signed 2-bit
(-2..1). Inside a byte, lane j occupies bits [j*b + b - 1 : j*b]; lane 0 holds the lower K index.
A rows and B columns are packed along K the same way; K is padded with zeros to a whole byte.
Because the lanes of one byte are partial sums of the same dot product, a packed GEMM equals
int_ref.gemm on the unpacked operands; pack/unpack only change the layout.

Public API:
    BITS, PAIRS[b], PREC[b], a_range(b), w_range(b)
    k_steps(K, b)                            byte steps for logical K
    pack(mat, b, axis)                       logical operand -> packed bytes (int64, 0..255)
    unpack(packed, b, K, axis, signed)       packed bytes -> logical operand
    to_int8(bytes)                           0..255 -> -128..127 (the driver's byte format)
    lane_dot(a_bytes, b_bytes, b)            packed dot products (vectorised)
    clamp_hi(out_prec)                       ReLU clamp ceiling of an OUT_PREC code (11 -> 127)
    gemm_result(A, B, b_q, m, sh, relu, raw, prec=0, out_prec=0)   one accelerator GEMM's C
    quantize_input(images, b)                pixels -> layer-1 input at width b
    layer_params(npz, cfg=None)              int_ref.layer_params + bits, out_bits, hi per layer
    run_network(npz, images, cfg=None, return_layers=False)
"""
import numpy as np

from ml import int_ref

I64 = np.int64
BITS = (8, 4, 2)
PAIRS = {8: 1, 4: 2, 2: 4}
PREC = {8: 0, 4: 1, 2: 2}           # MODE[3:2]; 3 is reserved (STATUS.ERR)
OUT_PREC = {8: 0, 4: 1, 2: 2}       # MODE[5:4]: ReLU clamp ceiling 127 / 15 / 3


def a_range(b):
    """Legal A (activation) lane values: signed INT8 in P8, unsigned b-bit otherwise."""
    return (-128, 127) if b == 8 else (0, (1 << b) - 1)


def w_range(b):
    """Legal B (weight) lane values: signed b-bit two's complement."""
    return (-(1 << (b - 1)), (1 << (b - 1)) - 1)


def act_hi(b):
    """ReLU clamp ceiling for an activation of width b (the next layer's input)."""
    return 127 if b == 8 else (1 << b) - 1


def k_steps(K, b):
    return -(-K // PAIRS[b])


def pack(mat, b, axis):
    """Pack a logical operand along K. mat: int [.., K] (axis=-1, A rows) or [K, N] (axis=0, B).
    Returns int64 bytes 0..255 with ceil(K / pairs) entries along `axis`; padding lanes are 0."""
    x = np.moveaxis(np.asarray(mat, dtype=I64), axis, -1)
    p = PAIRS[b]
    if p == 1:
        return np.moveaxis(x & 0xFF, -1, axis)
    K = x.shape[-1]
    ks = k_steps(K, b)
    pad = np.zeros(x.shape[:-1] + (ks * p,), dtype=I64)
    pad[..., :K] = x & ((1 << b) - 1)                 # two's complement field of each lane
    lanes = pad.reshape(x.shape[:-1] + (ks, p))
    shifts = (np.arange(p, dtype=I64) * b)
    return np.moveaxis((lanes << shifts).sum(axis=-1), -1, axis)


def unpack(packed, b, K, axis, signed):
    """Inverse of pack: bytes along `axis` -> K logical values (signed or unsigned lanes)."""
    x = np.moveaxis(np.asarray(packed, dtype=I64), axis, -1)
    p = PAIRS[b]
    if p == 1:
        v = x & 0xFF
        v = np.where(v >= 128, v - 256, v) if signed else v
        return np.moveaxis(v[..., :K], -1, axis)
    shifts = np.arange(p, dtype=I64) * b
    v = (x[..., None] >> shifts) & ((1 << b) - 1)
    if signed:
        v = np.where(v >= (1 << (b - 1)), v - (1 << b), v)
    v = v.reshape(x.shape[:-1] + (x.shape[-1] * p,))[..., :K]
    return np.moveaxis(v, -1, axis)


def to_int8(bytes_):
    """Packed bytes 0..255 -> the signed byte values the host driver writes (-128..127)."""
    v = np.asarray(bytes_, dtype=I64)
    return np.where(v >= 128, v - 256, v)


def lane_dot(a_bytes, b_bytes, b):
    """Dot product of packed byte vectors (last axis): sum over bytes of sum over lanes of
    A_lane * B_lane, with A signed in P8 and unsigned otherwise, B signed."""
    n = np.asarray(a_bytes).shape[-1] * PAIRS[b]
    a = unpack(a_bytes, b, n, -1, signed=(b == 8))
    w = unpack(b_bytes, b, n, -1, signed=True)
    return (a * w).sum(axis=-1)


def clamp_hi(out_prec):
    """ReLU clamp ceiling for MODE[5:4]: 00 -> 127, 01 -> 15, 10 -> 3; 11 is reserved and
    behaves as 00 (DECISIONS.md, MP3)."""
    return {0: 127, 1: 15, 2: 3}.get(out_prec, 127)


def gemm_result(A, B, b_q, m, sh, relu, raw, prec=0, out_prec=0):
    """The C output of one accelerator GEMM on logical operands A [M x K], B [K x N]:
    int_ref.gemm, then int_ref.raw_out (RAW) or int_ref.requant with lo = 0 / -128 and
    hi = clamp_hi(out_prec) with ReLU, 127 without. PREC 11 (reserved): all zeros."""
    A, B = np.asarray(A, dtype=I64), np.asarray(B, dtype=I64)
    if prec == 3:
        return np.zeros((A.shape[0], B.shape[1]), dtype=I64)
    acc = int_ref.gemm(A, B)
    if raw:
        return int_ref.raw_out(acc, b_q)
    return int_ref.requant(acc, b_q, m, sh, 0 if relu else -128, clamp_hi(out_prec) if relu else 127)


def quantize_input(images, b):
    """Layer-1 input at width b. b = 8: int_ref.quantize_input (round(x * 127)). b < 8:
    q = round(x * (2^b - 1)) in [0, 2^b - 1]; for uint8 pixels p computed exactly as
    (2 (2^b - 1) p + 255) // 510 (no ties: 2 (2^b - 1) p is even, 255 (2k + 1) is odd)."""
    if b == 8:
        return int_ref.quantize_input(images)
    qmax = (1 << b) - 1
    a = np.asarray(images)
    if a.dtype == np.uint8:
        q = (2 * qmax * a.astype(I64) + 255) // 510
    else:
        q = np.rint(a.astype(np.float64) * qmax).astype(I64)
    q = np.clip(q, 0, qmax)
    return q[:, None, :, :] if q.ndim == 3 else q


def layer_params(npz, cfg=None):
    """int_ref.layer_params plus, per layer: bits (the GEMM's b), out_bits (the next layer's
    input width; None for the raw final layer) and hi = act_hi(out_bits) for ReLU layers.
    A Project 1 export stores `<name>.bits`; for a Project B export, cfg (default 8, 8, 8)
    supplies them."""
    z = np.load(npz) if isinstance(npz, str) else npz
    params = int_ref.layer_params(z)
    if cfg is None:
        keys = set(z.files if hasattr(z, "files") else z.keys())     # np.load result or a dict
        cfg = tuple(int(z[f"{p['name']}.bits"]) if f"{p['name']}.bits" in keys else 8 for p in params)
    assert len(cfg) == len(params) and all(b in BITS for b in cfg), f"bad cfg {cfg}"
    for i, p in enumerate(params):
        p["bits"] = cfg[i]
        p["out_bits"] = cfg[i + 1] if i + 1 < len(params) else None
        if p["relu"] and p["out_bits"] is not None:
            p["hi"] = act_hi(p["out_bits"])
        lo_w, hi_w = w_range(p["bits"])
        assert p["B"].min() >= lo_w and p["B"].max() <= hi_w, f"{p['name']}: weights exceed {p['bits']}-bit lanes"
    return params


def _check_input(p, x):
    lo, hi = a_range(p["bits"])
    assert x.min() >= lo and x.max() <= hi, f"{p['name']}: input exceeds {p['bits']}-bit lanes"


def run_network(npz, images, cfg=None, return_layers=False, chunk=500):
    """Integer-only mixed-precision inference; every layer is int_ref.run_layer with that
    layer's clamp ceiling. Returns int64 logits [n, 10] (and the per-layer dicts with
    return_layers=True, unchunked)."""
    params = npz if isinstance(npz, list) else layer_params(npz, cfg)
    x_all = quantize_input(images, params[0]["bits"])
    if return_layers:
        layers, x = {}, x_all
        for p in params:
            _check_input(p, x)
            r = int_ref.run_layer(p, x)
            layers[p["name"]] = r
            x = r["out"]
        return x, layers
    outs = []
    for s in range(0, x_all.shape[0], chunk):
        x = x_all[s:s + chunk]
        for p in params:
            _check_input(p, x)
            x = int_ref.run_layer(p, x)["out"]
        outs.append(x)
    return np.concatenate(outs, axis=0)
