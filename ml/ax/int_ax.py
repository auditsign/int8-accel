"""Approximate-multiplier golden model (APPROX_PLAN.md section 2.4).

Extends ml/int_ref.py through its public API only: int_ref.run_layer with its GEMM swapped for a
table GEMM over the multiplier's 256 x 256 signed product table (ml/ax/cores.py),

    acc[.., m, n] = sum_k T[A[.., m, k], B[k, n]]          (np.take on the flat table, int64 sums)

Everything else (input quantisation, im2col, bias, requantisation, clamp, raw INT32 output,
pooling, the layer flow) is int_ref's. With the EXACT table, T[a, b] = a * b, so the result equals
int_ref exactly (cross-checked on the 10,000 test images by ml/ax/finetune.py).

The accelerator computes the same thing: each PE adds T[a, b] (its pe_mul product) for every
k-step, and zero operands (idle cycles) add T[a, 0] = T[0, b] = 0 (the zero rule).

Public API:
    table_gemm(T)                         gemm_fn(A, B) for int_ref.run_layer
    gemm(A, B, T)                         int64 [.., M, N]
    gemm_result(A, B, b_q, m, sh, relu, raw, T)   one accelerator GEMM's C (INT8 values or RAW INT32)
    layer_tables(axm, ks=None, n_layers=3)        product table per layer: AXM's table for every
                                          layer; for DRUM_RC, ks = per-layer k (8, 5, 4 or 3)
    run_network(npz, images, axm="EXACT", ks=None, return_layers=False, chunk=500)
    run_gemm_fns(params, images, fns, return_layers=False, chunk=500)   one GEMM function per layer
    accuracy(npz, images, labels, axm="EXACT", ks=None)   percent correct
"""
import numpy as np

from ml import int_ref
from ml.ax import cores

I64 = np.int64


def gemm(A, B, T):
    A = np.asarray(A, dtype=I64)
    B = np.asarray(B, dtype=I64)
    assert A.min(initial=0) >= -128 and A.max(initial=0) <= 127, "A is not INT8"
    assert B.min(initial=0) >= -128 and B.max(initial=0) <= 127, "B is not INT8"
    flat = np.ascontiguousarray(T, dtype=I64).reshape(-1)
    bcol = B + 128                                       # [K, N]
    acc = np.zeros(A.shape[:-1] + (B.shape[1],), dtype=I64)
    for k in range(A.shape[-1]):
        acc += np.take(flat, (A[..., k, None] + 128) * 256 + bcol[k])
    return acc


def table_gemm(T):
    return lambda A, B: gemm(A, B, T)


def gemm_result(A, B, b_q, m, sh, relu, raw, T):
    """C of one accelerator GEMM with product table T: int_ref.raw_out or int_ref.requant of the
    table GEMM (lo = 0 with ReLU, -128 without; hi = 127)."""
    acc = gemm(A, B, T)
    if raw:
        return int_ref.raw_out(acc, b_q)
    return int_ref.requant(acc, b_q, m, sh, 0 if relu else -128, 127)


def layer_tables(axm, ks=None, n_layers=3):
    if axm == "DRUM_RC":
        assert ks is not None and len(ks) == n_layers, "DRUM_RC needs one k per layer"
        return [cores.table("DRUM_RC", k) for k in ks]
    assert ks is None, "per-layer k is only defined for DRUM_RC"
    return [cores.table(axm)] * n_layers


def run_network(npz, images, axm="EXACT", ks=None, return_layers=False, chunk=500):
    """Integer-only inference with the approximate multiplier; returns int64 logits [n, 10] (and
    the int_ref.run_layer dicts per layer with return_layers=True, unchunked)."""
    params = npz if isinstance(npz, list) else int_ref.layer_params(npz)
    fns = [table_gemm(t) for t in layer_tables(axm, ks, len(params))]
    return run_gemm_fns(params, images, fns, return_layers, chunk)


def run_gemm_fns(params, images, fns, return_layers=False, chunk=500):
    """run_network with one GEMM function per layer (same signature as int_ref.gemm), e.g. a table
    GEMM on part of a layer's output channels (stretch goal S1)."""
    x_all = int_ref.quantize_input(images)
    if return_layers:
        layers, x = {}, x_all
        for p, fn in zip(params, fns):
            r = int_ref.run_layer(p, x, gemm_fn=fn)
            layers[p["name"]] = r
            x = r["out"]
        return x, layers
    outs = []
    for s in range(0, x_all.shape[0], chunk):
        x = x_all[s:s + chunk]
        for p, fn in zip(params, fns):
            x = int_ref.run_layer(p, x, gemm_fn=fn)["out"]
        outs.append(x)
    return np.concatenate(outs, axis=0)


def accuracy(npz, images, labels, axm="EXACT", ks=None):
    pred = run_network(npz, images, axm, ks).argmax(axis=1)
    return 100.0 * float((pred == np.asarray(labels)).mean())
