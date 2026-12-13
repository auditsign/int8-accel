"""Host side of stretch goal S1 (hardware im2col and max pooling, RTL parameter EN_HWIM2COL).

Layouts (all INT8, little-endian bytes in 32-bit words):
  raw feature map, "HWC": pixel (y, x) holds Cw = ceil(C/4) words, channel c in byte c mod 4 of
      word c div 4 (channels >= C are zero). Word address (bank-local, replicated in every A bank):
      base + (y * W + x) * Cw + j.  This is exactly the INT8 C layout of the previous layer
      (one row per output pixel, ceil(N/4) words per row), so a pooled C maps straight onto it.
  im2col order in hardware: k = ((ky * KW + kx) * Cw + j) * 4 + b, i.e. (ky, kx, c) with C padded
      to 4*Cw. The weights B are permuted (and zero-padded) to the same k order on the host, so
      the GEMM sums exactly the same products as int_ref's (c, ky, kx) order: bit-identical.

Address walkers in feed_a / pool_unit only add host-computed strides (no hardware multiplier):
  IM_ROWJ = (W - OW + 1) * Cw    pixel walker: step at the end of an output row (else + Cw)
  IM_KRW  = KW * Cw              words per kernel row (contiguous)
  IM_KRJ  = (W - KW) * Cw + 1    offset step after the last word of a kernel row (else + 1)
  PL_PSTEP = 2 * Cw_out          next pooled pixel (two output pixels to the right)
  PL_RSTEP = (2 * OW - 2 * (PW - 1)) * Cw_out   from the last pooled pixel of a row to the next row
  PL_DOWN = OW * Cw_out          from output row r to r + OW (the pixel below)
"""
import numpy as np


def cwords(c):
    return (c + 3) // 4


def to_hwc_words(fmap):
    """INT8 feature map [C, H, W] -> list of 32-bit words in HWC layout (channels padded to 4)."""
    C, H, W = fmap.shape
    cw = cwords(C)
    buf = np.zeros((H, W, 4 * cw), dtype=np.int64)
    buf[:, :, :C] = np.transpose(fmap, (1, 2, 0))
    b = (buf & 0xFF).reshape(H * W * cw, 4)
    return [int(b[i, 0] | (b[i, 1] << 8) | (b[i, 2] << 16) | (b[i, 3] << 24)) for i in range(len(b))]


def from_hwc_words(words, C, H, W):
    """Inverse of to_hwc_words -> INT8 [C, H, W]."""
    cw = cwords(C)
    w = np.asarray(words, dtype=np.int64).reshape(H, W, cw)
    by = np.stack([(w >> (8 * b)) & 0xFF for b in range(4)], axis=-1).reshape(H, W, 4 * cw)[:, :, :C]
    by = np.where(by >= 128, by - 256, by)
    return np.transpose(by, (2, 0, 1)).astype(np.int64)


def permute_conv_B(p):
    """Weights of a conv layer (p from int_ref.layer_params) as B [K' x N] in (ky, kx, c) order
    with C padded to a multiple of 4 (zero rows for the padded channels)."""
    w = np.asarray(p["w"], dtype=np.int64)            # [N, C, KH, KW]
    N, C, KH, KW = w.shape
    cp = 4 * cwords(C)
    wp = np.zeros((N, KH, KW, cp), dtype=np.int64)
    wp[:, :, :, :C] = np.transpose(w, (0, 2, 3, 1))
    return wp.reshape(N, -1).T


def permute_fc_B(p, C, H, W):
    """FC weights over a CHW-flattened [C, H, W] input, as B [K' x N] in HWC order (y, x, c) with
    C padded to a multiple of 4: the FC layer runs as an H x W 'convolution' over the raw map."""
    w = np.asarray(p["w"], dtype=np.int64).reshape(-1, C, H, W)   # [N, C, H, W]
    N = w.shape[0]
    cp = 4 * cwords(C)
    wp = np.zeros((N, H, W, cp), dtype=np.int64)
    wp[:, :, :, :C] = np.transpose(w, (0, 2, 3, 1))
    return wp.reshape(N, -1).T


def im2col_regs(C, W, KW, OW, abase):
    """Register values for IM2COL mode on a raw map of width W with C channels."""
    cw = cwords(C)
    return {"IM_ABASE": abase, "IM_CW": cw, "IM_OW": OW, "IM_ROWJ": (W - OW + 1) * cw,
            "IM_KRW": KW * cw, "IM_KRJ": (W - KW) * cw + 1}


def pool_regs(N, OH, OW, dst):
    """Register values for the 2x2 / stride 2 max-pool pass over a C output of OH x OW pixels
    with N channels (floor: odd last row / column dropped, as int_ref.maxpool2)."""
    cw = cwords(N)
    PH, PW = OH // 2, OW // 2
    return {"PL_DST": dst, "PL_PH": PH, "PL_PW": PW, "PL_PSTEP": 2 * cw,
            "PL_RSTEP": 2 * OW * cw - 2 * (PW - 1) * cw, "PL_DOWN": OW * cw}
