"""Split a GEMM that does not fit the accelerator's buffers into several GEMM commands.

The hardware requantises at the end of each GEMM, so K cannot be split; M and N can:
  - N (output channels) is split so that B (K x ceil(nc/4) words), P (2*nc words) and one C
    row fit; chunks are multiples of 4 so B rows stay word-aligned, and multiples of N_ARR when
    possible so array tiles stay full.
  - M (rows) is split so that A (mc x ceil(K/4) words) and C (mc x C-row words) fit.
Every sub-GEMM is an ordinary GEMM on the sub-matrices A[r0:r1, :], B[:, c0:c1] with the
channel parameters [c0:c1]; assemble() puts the C blocks back together.
"""
import numpy as np

from host.driver import WORDS, GemmSpec, c_stride, words_per_row


def _round_down(v, mult):
    return v if v < mult else (v // mult) * mult


def split_gemm(spec, words=None, n_arr=None):
    """Returns [(sub_spec, (r0, r1, c0, c1)), ...]; a single entry when the GEMM fits."""
    words = words or WORDS
    M, N, K = spec.dims
    kw = words_per_row(K)
    nc = min(N, 4 * (words["B"] // max(K, 1)), words["P"] // 2)
    while nc > 0 and c_stride(nc, spec.mode) > words["C"]:
        nc -= 1
    if nc < N:
        nc = _round_down(nc, n_arr if n_arr and nc >= n_arr else 4)
    if nc < 1:
        raise ValueError(f"GEMM {M}x{N}x{K}: K too large for the B buffer (K cannot be split)")
    mc = min(M, words["A"] // kw, words["C"] // c_stride(nc, spec.mode))
    if mc < M and n_arr:
        mc = _round_down(mc, n_arr)
    if mc < 1:
        raise ValueError(f"GEMM {M}x{N}x{K}: one A row does not fit the A buffer")
    out = []
    for c0 in range(0, N, nc):
        c1 = min(N, c0 + nc)
        for r0 in range(0, M, mc):
            r1 = min(M, r0 + mc)
            sub = GemmSpec(A=spec.A[r0:r1], B=spec.B[:, c0:c1], b_q=spec.b_q[c0:c1],
                           m=spec.m[c0:c1], sh=spec.sh[c0:c1], mode=spec.mode,
                           tag=f"{spec.tag}_r{r0}_c{c0}")
            out.append((sub, (r0, r1, c0, c1)))
    return out


def assemble(M, N, parts):
    """parts: [((r0, r1, c0, c1), C_block)] -> C [M x N]."""
    C = np.zeros((M, N), dtype=np.int64)
    for (r0, r1, c0, c1), blk in parts:
        C[r0:r1, c0:c1] = blk
    return C
