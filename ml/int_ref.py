"""Integer-only reference model: the single source of truth for the integer semantics.

Everything here is NumPy int64 on the CPU. Every checker, the host driver, the cycle model and
the follow-on projects (ml/mp/int_mp.py, ml/ax/int_ax.py, ml/vit/int_vit.py) import these
functions; nothing re-implements them.

Public API (stable; documented per function):
    quantize_input(images)                       pixels -> INT8 input, q = round(x * 127)
    im2col(x, kh, kw, pad=0)                     [.., C, H, W] -> [.., OH*OW, C*kh*kw]
    gemm(A, B)                                   exact int64 A @ B
    requant(acc, b_q, m, sh, lo, hi)             per-channel requantisation (PROJECT_B_PLAN 2.2)
    raw_out(acc, b_q)                            RAW_INT32_OUT post-processing: acc + b_q
    maxpool2(x)                                  2x2 stride-2 max pool, floor
    layer_params(npz)                            exported .npz -> list of per-layer dicts
    run_layer(p, x, gemm_fn=None)                one layer, returns every intermediate tensor
                                                 (gemm_fn replaces gemm; ml/ax/int_ax.py's table GEMM)
    run_network(npz, images, return_layers=False)   whole network -> INT32 logits
    acc_bound(p, a_max=128)                      worst-case |acc + b_q| for a layer (overflow proof)

Conventions:
    - A GEMM operand A is [M x K] (rows are im2col patches), B is [K x N] (columns are output
      channels). Per-channel vectors (b_q, m, sh) index the last axis N.
    - im2col column order is (c, i, j), the order of torch's weight.reshape(N, -1), so
      B = weight.reshape(N, -1).T.
    - Conv outputs leave the GEMM as [OH*OW x N] (row-major over (oh, ow)) and are reshaped to
      CHW. The FC input is the CHW flatten of the pooled feature map (PyTorch's order).
"""
import numpy as np

I64 = np.int64
INPUT_SCALE = 1.0 / 127.0
INT32_MIN, INT32_MAX = -(1 << 31), (1 << 31) - 1


def quantize_input(images):
    """Quantise input pixels to the INT8 input format: q = round(x * 127), x in [0, 1].

    images: uint8 MNIST pixels p ([n, H, W] or [n, C, H, W]) -> round(p / 255 * 127), computed
            exactly in integers as (254 p + 255) // 510 (no ties exist for p in 0..255);
            or floats x in [0, 1] -> rint(x * 127).
    Returns int64 [n, C, H, W] in [0, 127].
    """
    a = np.asarray(images)
    if a.dtype == np.uint8:
        q = (254 * a.astype(I64) + 255) // 510
    else:
        q = np.rint(a.astype(np.float64) * 127.0).astype(I64)
    q = np.clip(q, 0, 127)
    if q.ndim == 3:
        q = q[:, None, :, :]
    return q


def im2col(x, kh, kw, pad=0):
    """Stride-1 im2col. x: int [..., C, H, W] -> int64 [..., OH*OW, C*kh*kw].

    Row r = oh * OW + ow; column k = (c * kh + i) * kw + j, matching weight.reshape(N, -1).
    pad zero-pads H and W on both sides.
    """
    x = np.asarray(x, dtype=I64)
    if pad:
        widths = [(0, 0)] * (x.ndim - 2) + [(pad, pad), (pad, pad)]
        x = np.pad(x, widths)
    C, H, W = x.shape[-3:]
    OH, OW = H - kh + 1, W - kw + 1
    cols = np.empty(x.shape[:-3] + (C, kh, kw, OH, OW), dtype=I64)
    for i in range(kh):
        for j in range(kw):
            cols[..., :, i, j, :, :] = x[..., :, i:i + OH, j:j + OW]
    cols = cols.reshape(x.shape[:-3] + (C * kh * kw, OH * OW))
    return np.ascontiguousarray(np.swapaxes(cols, -1, -2))


def gemm(A, B):
    """Exact integer GEMM: int64 A [.., M, K] @ B [K, N] -> int64 [.., M, N] (no wrap)."""
    A = np.asarray(A)
    B = np.asarray(B)
    assert np.issubdtype(A.dtype, np.integer) and np.issubdtype(B.dtype, np.integer)
    return np.matmul(A.astype(I64), B.astype(I64))


def requant(acc, b_q, m, sh, lo, hi):
    """Per-output-channel requantisation (PROJECT_B_PLAN.md section 2.2):

        y = clamp( ((acc + b_q) * m + 2^(sh - 1)) >> sh, lo, hi )     (no rounding term if sh = 0)

    acc: int [.., N] accumulators; b_q, m, sh: per-channel int vectors [N] (or scalars);
    lo, hi: clamp bounds ([0, 127] with ReLU, [-128, 127] without).
    int64 intermediates; >> is an arithmetic shift (floor), so ties round towards +inf.
    """
    acc = np.asarray(acc, dtype=I64)
    b_q = np.asarray(b_q, dtype=I64)
    m = np.asarray(m, dtype=I64)
    sh = np.asarray(sh, dtype=I64)
    s = acc + b_q
    # |s| < 2^33 and m < 2^16 keep every intermediate far below 2^63.
    assert np.all(np.abs(s) < (1 << 33)), "requant: acc + b_q out of range"
    assert np.all((m >= 0) & (m < (1 << 16))) and np.all((sh >= 0) & (sh <= 47))
    v = s * m
    rnd = np.where(sh > 0, np.left_shift(I64(1), np.maximum(sh - 1, 0)), I64(0))
    v = np.right_shift(v + rnd, sh)
    return np.clip(v, lo, hi)


def raw_out(acc, b_q):
    """RAW_INT32_OUT post-processing: acc + b_q, which must fit in INT32 (the hardware's width)."""
    v = np.asarray(acc, dtype=I64) + np.asarray(b_q, dtype=I64)
    assert np.all((v >= INT32_MIN) & (v <= INT32_MAX)), "raw_out: result exceeds INT32"
    return v


def maxpool2(x):
    """2x2, stride-2 max pool over the last two axes, floor mode: [.., C, H, W] -> [.., C, H//2, W//2]."""
    x = np.asarray(x, dtype=I64)
    H2, W2 = x.shape[-2] // 2, x.shape[-1] // 2
    x = x[..., :2 * H2, :2 * W2]
    x = x.reshape(x.shape[:-2] + (H2, 2, W2, 2))
    return x.max(axis=(-3, -1))


def layer_params(npz):
    """Read the exported integer network (build/export/mnist_int8.npz or an np.load result).

    Returns a list of dicts, one per layer in execution order, with keys:
      name, kind ('conv'|'fc'), w (int64, torch layout), B (int64 [K x N]), b_q, m, sh (int64 [N]),
      relu, raw, pool (bool), lo, hi (clamp bounds), kh, kw, pad, cin, cout, s_in, s_out.
    """
    z = np.load(npz) if isinstance(npz, str) else npz
    out = []
    for name in [str(n) for n in z["names"]]:
        g = lambda k: z[f"{name}.{k}"]
        w = g("w").astype(I64)
        kind = str(g("kind"))
        relu, raw, pool = bool(g("relu")), bool(g("raw")), bool(g("pool"))
        p = dict(name=name, kind=kind, w=w, B=np.ascontiguousarray(w.reshape(w.shape[0], -1).T),
                 b_q=g("b_q").astype(I64), m=g("m").astype(I64), sh=g("sh").astype(I64),
                 relu=relu, raw=raw, pool=pool, lo=0 if relu else -128, hi=127,
                 cout=w.shape[0], s_in=float(g("s_in")), s_out=float(g("s_out")))
        if kind == "conv":
            p.update(cin=w.shape[1], kh=w.shape[2], kw=w.shape[3], pad=int(g("pad")))
        else:
            p.update(cin=w.shape[1], kh=1, kw=1, pad=0)
        out.append(p)
    return out


def gemm_operand(p, x):
    """Build the GEMM A operand for layer p from its input x [n, C, H, W] (or [n, K] for fc).
    Returns (A [n, M, K], out_hw) where out_hw = (OH, OW) for conv and None for fc."""
    if p["kind"] == "conv":
        A = im2col(x, p["kh"], p["kw"], p["pad"])
        H, W = x.shape[-2] + 2 * p["pad"], x.shape[-1] + 2 * p["pad"]
        return A, (H - p["kh"] + 1, W - p["kw"] + 1)
    n = x.shape[0]
    return np.asarray(x, dtype=I64).reshape(n, 1, -1), None


def post(p, acc):
    """GEMM post-processing for layer p: requantisation with clamp, or raw INT32."""
    if p["raw"]:
        return raw_out(acc, p["b_q"])
    return requant(acc, p["b_q"], p["m"], p["sh"], p["lo"], p["hi"])


def run_layer(p, x, gemm_fn=None):
    """Run one layer on a batch. x: int64 [n, C, H, W] (conv) or [n, ...] (fc, flattened CHW).
    gemm_fn: optional replacement for gemm(A, B) with the same signature (Project 3's approximate
    product-table GEMM, ml/ax/int_ax.py); None is the exact GEMM. Everything else is unchanged.

    Returns a dict of intermediates:
      A [n, M, K] (GEMM operand), acc [n, M, N] (exact int64), y [n, M, N] (post-processed, the
      accelerator's C output), fmap ([n, N, OH, OW] for conv, [n, N] for fc), out (after pooling).
    """
    A, hw = gemm_operand(p, x)
    acc = (gemm_fn or gemm)(A, p["B"])
    y = post(p, acc)
    n = A.shape[0]
    if hw is not None:
        fmap = y.reshape(n, hw[0], hw[1], p["cout"]).transpose(0, 3, 1, 2)
    else:
        fmap = y.reshape(n, p["cout"])
    out = maxpool2(fmap) if p["pool"] else fmap
    return dict(A=A, acc=acc, y=y, fmap=fmap, out=out)


def run_network(npz, images, return_layers=False, chunk=500):
    """Integer-only inference.

    npz: path, np.load result, or a layer_params() list. images: uint8 pixels or floats in [0, 1].
    Returns int64 logits [n, 10] (the final layer's raw INT32 accumulators acc + b_q); with
    return_layers=True returns (logits, {layer name: run_layer dict}) and does not chunk.
    """
    params = npz if isinstance(npz, list) else layer_params(npz)
    x_all = quantize_input(images)
    if return_layers:
        layers, x = {}, x_all
        for p in params:
            r = run_layer(p, x)
            layers[p["name"]] = r
            x = r["out"]
        return x, layers
    outs = []
    for s in range(0, x_all.shape[0], chunk):
        x = x_all[s:s + chunk]
        for p in params:
            x = run_layer(p, x)["out"]
        outs.append(x)
    return np.concatenate(outs, axis=0)


def acc_bound(p, a_max=128):
    """Worst-case |acc + b_q| of layer p over all INT8 inputs with |a| <= a_max.

    The PE accumulator is INT32 and wraps on overflow; a layer is legal when this bound is below
    2^31 (checked for every layer in Phase 3), so wrap-around never happens in practice.
    """
    return int((np.abs(p["B"]).sum(axis=0) * a_max + np.abs(p["b_q"])).max())
