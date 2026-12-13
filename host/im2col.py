"""Host-side layer operand preparation (wraps ml/int_ref.py; no integer semantics here).

im2col and max pooling are data rearrangements done by the host in Project B; their definitions
live in int_ref (im2col, maxpool2) and are only re-exported here, so the host, the reference and
every checker use one implementation.
"""
import numpy as np

from ml import int_ref

im2col = int_ref.im2col
maxpool2 = int_ref.maxpool2


def layer_operand(p, x):
    """GEMM A operand for layer p from one image's input x ([C, H, W] or flat for fc).
    Returns (A [M x K] int64, out_hw)."""
    A, hw = int_ref.gemm_operand(p, np.asarray(x, dtype=np.int64)[None])
    return A[0], hw


def to_fmap(p, y, hw):
    """GEMM output y [M x N] of layer p -> feature map ([N, OH, OW] for conv, [N] for fc)."""
    if hw is None:
        return y.reshape(-1)
    return y.reshape(hw[0], hw[1], p["cout"]).transpose(2, 0, 1)


def im2col_inflation(p, x, a_bytes):
    """A bytes loaded (including the row padding of K to a multiple of 4) / bytes of the raw
    INT8 input feature map of the layer."""
    return a_bytes / float(np.asarray(x).size)
