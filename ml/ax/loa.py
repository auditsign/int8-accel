"""Approximate accumulation: lower-part-OR adder (LOA), Project 3 stretch goal S2 (APPROX_PLAN.md AX8).

The PE's 32-bit accumulator update acc <= acc + sext32(prod) becomes, with L = AX_LOA low bits
(L = 0 is the exact adder, Project B):

    low  = acc[L-1:0] | p[L-1:0]                       (OR instead of add: no carries)
    cin  = acc[L-1] & p[L-1]                           (the carry into the upper part, guessed
                                                        from the top lower bits only)
    high = acc[31:L] + p[31:L] + cin                   (exact, modulo 2^(32 - L))
    acc' = {high, low}

where p = sext32(prod) (two's complement). Adding 0 leaves acc unchanged (low = acc_low,
cin = 0, high = acc_high), so the array's idle cycles (zero products) stay neutral and the result
depends only on the products in k order: acc = LOA(...LOA(LOA(0, p_0), p_1)..., p_{K-1}), with
LOA(0, p) = p. The PE sees its products in ascending k (the feeders stream k = 0, 1, ...).
The bias, requantisation and everything after the accumulator stay int_ref's.

API (through int_ref.run_layer's gemm_fn hook, like ml/ax/int_ax):
    loa_add(acc_u, p_u, L)       one LOA step on unsigned 32-bit values held in int64 arrays
    gemm(A, B, T, L)             int64 [.., M, N]: LOA accumulation of the table products in k order
    gemm_fn(T, L)                gemm_fn(A, B) for int_ref.run_layer
    run_network(npz, images, T, L)          logits (every layer uses table T and L low LOA bits)
    accuracy(npz, images, labels, T, L)     percent correct
"""
import numpy as np

from ml import int_ref
from ml.ax import int_ax

I64 = np.int64
M32 = (1 << 32) - 1


def loa_add(acc_u, p_u, L):
    if L == 0:
        return (acc_u + p_u) & M32
    low = (acc_u | p_u) & ((1 << L) - 1)
    cin = ((acc_u & p_u) >> (L - 1)) & 1
    high = ((acc_u >> L) + (p_u >> L) + cin) & ((1 << (32 - L)) - 1)
    return (high << L) | low


def to_signed(u):
    return u - ((u >> 31) << 32)


def gemm(A, B, T, L):
    """sum over k of T[A[.., k], B[k, n]] with the LOA accumulator (L low bits), in k order."""
    if L == 0:
        return int_ax.gemm(A, B, T)
    A = np.asarray(A, dtype=I64)
    B = np.asarray(B, dtype=I64)
    flat = np.ascontiguousarray(T, dtype=I64).reshape(-1)
    bcol = B + 128
    acc = np.zeros(A.shape[:-1] + (B.shape[1],), dtype=I64)
    for k in range(A.shape[-1]):
        p = np.take(flat, (A[..., k, None] + 128) * 256 + bcol[k])
        acc = loa_add(acc, p & M32, L)
    return to_signed(acc)


def gemm_fn(T, L):
    return lambda A, B: gemm(A, B, T, L)


def gemm_result(A, B, b_q, m, sh, relu, raw, T, L):
    acc = gemm(A, B, T, L)
    if raw:
        return int_ref.raw_out(acc, b_q)
    return int_ref.requant(acc, b_q, m, sh, 0 if relu else -128, 127)


def run_network(npz, images, T, L, return_layers=False, chunk=500):
    params = npz if isinstance(npz, list) else int_ref.layer_params(npz)
    return int_ax.run_gemm_fns(params, images, [gemm_fn(T, L)] * len(params), return_layers, chunk)


def accuracy(npz, images, labels, T, L):
    pred = run_network(npz, images, T, L).argmax(axis=1)
    return 100.0 * float((pred == np.asarray(labels)).mean())
