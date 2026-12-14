"""Analytical cycle, traffic and utilisation model of the accelerator (PROJECT_B_PLAN.md Phase 6).

Derived in closed form from the controller's state machine (rtl/controller.v,
docs/design_notes.md). Per GEMM, with T_M = ceil(M / n), T_N = ceil(N / n) and tile sizes
m_t, n_t:

    LOAD_PARAMS  sum over N tiles of (2 n_t + 1)          = 2N + T_N
    TILE_SETUP   1 per tile                               = T_M T_N
    STREAM       k_steps per tile                         = T_M T_N k_steps
    FLUSH        m_t + n_t + 1 per tile                   = T_N M + T_M N + T_M T_N
    DRAIN        r m_t + PPU_STAGES per tile (r = 1 INT8, 4 RAW) = r T_N M + T_M T_N PPU_STAGES
    NEXT_TILE    1 per tile                               = T_M T_N
    DONE         1

    cycles     = 1 + 2N + T_N + T_M T_N (k_steps + 3 + PPU_STAGES) + (1 + r) T_N M + T_M N
    mac_active = M N k_steps            (m_t n_t per STREAM cycle)
    stalls     = cycles - (STREAM + FLUSH cycles)

Bytes (driver accounting, A/B/P written by the host, C read back):
    A = 4 M ceil(k_steps/4), B = 4 k_steps ceil(N/4), P = 8 N, C = 4 M ceil(N/4) (INT8) or 4 M N (RAW)

Project 1 (MIXPREC_PLAN.md section 2.4): a GEMM at lane width b streams k_steps = ceil(K / pairs)
byte steps (pairs = 1, 2, 4 for b = 8, 4, 2) through the same formulas; mp_perf() wraps that.
mac_active stays M N k_steps (PERF_MAC_ACTIVE counts PE byte steps, each carrying up to `pairs`
lane MACs); utilisation is reported against the lane peak: M N K / (cycles n^2 pairs).

Stretch goal S1 (EN_HWIM2COL = 1): with im2col=True, TILE_SETUP lasts n per tile (one cycle per
array row, to capture the row's output-pixel base); with pool={ph, pw, cw}, a POOL state of
4 ph pw cw + 1 cycles follows the last tile (four C reads per pooled word, one cycle for the
last return). Both default to off, which is Project B's model.

Public API (stable; Project 1 overrides k_steps):
    gemm_cycles(M, N, K, n_arr, k_steps=None, raw=False, ppu_stages=3) -> int
    gemm_perf(M, N, K, n_arr, k_steps=None, raw=False, ppu_stages=3) -> dict
    layer_perf(M, N, K, n_arr, raw=False, words=None, ppu_stages=3) -> dict  (with host tiling)
"""
import math

PPU_STAGES = 3
MODE_RAW = 2


def _tiles(M, N, n_arr):
    return math.ceil(M / n_arr), math.ceil(N / n_arr)


def gemm_perf(M, N, K, n_arr, k_steps=None, raw=False, ppu_stages=PPU_STAGES, im2col=False, pool=None,
              dbuf=False):
    """Exact per-GEMM prediction: cycles, mac_active, stalls, per-state cycles, bytes, utilisation.
    im2col / pool: stretch goal S1 terms; dbuf: stretch goal S2 (double-buffered drain). See the
    module docstring; all off by default."""
    if min(M, N, K) < 1:
        return {"cycles": 2, "mac_active": 0, "stalls": 2}      # zero dimension: START -> DONE
    k = K if k_steps is None else k_steps
    TM, TN = _tiles(M, N, n_arr)
    r = 4 if raw else 1
    st = {
        "load_params": 2 * N + TN,
        "tile_setup": TM * TN * (n_arr if im2col else 1),
        "stream": TM * TN * k,
        "flush": TN * M + TM * N + TM * TN,
        "drain": r * TN * M + TM * TN * ppu_stages,
        "next_tile": TM * TN,
        "done": 1,
    }
    if dbuf:
        # S2: the DRAIN state becomes a 1-cycle CAPTURE that waits for the previous tile's drain
        # (same N tile) to finish; the drain itself overlaps the next tile, except after the last
        # M tile of an N tile, where NEXT_TILE waits for it (D + 1 cycles).
        setup = n_arr if im2col else 1
        drain = nxt = 0
        for j in range(TN):
            nt = min(n_arr, N - j * n_arr)
            prev = None
            for t in range(TM):
                mt = min(n_arr, M - t * n_arr)
                d = r * mt + ppu_stages
                drain += 1 + (0 if prev is None else max(0, prev - (setup + k + mt + nt + 2)))
                nxt += d + 1 if t == TM - 1 else 1
                prev = d
        st["drain"], st["next_tile"] = drain, nxt
    if pool:
        st["pool"] = 4 * pool["ph"] * pool["pw"] * pool["cw"] + 1
    cycles = sum(st.values())
    out = {
        "cycles": cycles,
        "mac_active": M * N * k,
        "stalls": cycles - st["stream"] - st["flush"],
        "states": st,
        "bytes_a": 4 * M * math.ceil(k / 4),
        "bytes_b": 4 * k * math.ceil(N / 4),           # B has k_steps rows (= K in Project B)
        "bytes_p": 8 * N,
        "bytes_c": 4 * M * (N if raw else math.ceil(N / 4)),
    }
    out["utilisation"] = out["mac_active"] / (cycles * n_arr * n_arr)
    # host bus words of one self-contained GEMM: A, B, P writes + 10 register writes + C reads
    out["bus_words"] = (out["bytes_a"] + out["bytes_b"] + out["bytes_p"]) // 4 + 10 + out["bytes_c"] // 4
    return out


def gemm_perf_ws(M, N, K, n_arr, raw=False, ppu_stages=PPU_STAGES, acc_rows=1024):
    """Stretch goal S4: exact prediction for the weight-stationary engine (DATAFLOW = 1,
    rtl/ws_controller.v). Loops: N tiles, chunks of acc_rows output rows, K tiles of n_arr rows.
    Per K tile: WSET 1 + WLOAD n_arr+2 + STREAM mc + FLUSH 2*n_arr+2; per chunk: DRAIN
    r*mc + ppu_stages + 1 and NEXT 1; per N tile LOAD_PARAMS 2*n_t + 1; DONE 1. Bus traffic is
    the same as the output-stationary engine (same host flow)."""
    if min(M, N, K) < 1:
        return {"cycles": 2, "mac_active": 0, "stalls": 2}
    r = 4 if raw else 1
    TN, TK = math.ceil(N / n_arr), math.ceil(K / n_arr)
    chunks = [min(acc_rows, M - c) for c in range(0, M, acc_rows)]
    st = {"load_params": 2 * N + TN, "wset": 0, "wload": 0, "stream": 0, "flush": 0, "drain": 0,
          "next_tile": 0, "done": 1}
    for _ in range(TN):
        for mc in chunks:
            st["wset"] += TK
            st["wload"] += TK * (n_arr + 2)
            st["stream"] += TK * mc
            st["flush"] += TK * (2 * n_arr + 2)
            st["drain"] += r * mc + ppu_stages + 1
            st["next_tile"] += 1
    out = gemm_perf(M, N, K, n_arr, raw=raw, ppu_stages=ppu_stages)
    cycles = sum(st.values())
    out.update(cycles=cycles, states=st, stalls=cycles - st["stream"] - st["flush"],
               utilisation=M * N * K / (cycles * n_arr * n_arr))
    return out


def mp_perf(M, N, K, n_arr, bits=8, raw=False, ppu_stages=PPU_STAGES, dbuf=False):
    """Project 1: one GEMM at lane width bits (8, 4, 2) = gemm_perf with k_steps = ceil(K / pairs).
    Adds pairs, k_steps, the logical MACs and the lane-peak utilisation M N K / (cycles n^2 pairs)."""
    pairs = {8: 1, 4: 2, 2: 4}[bits]
    ks = -(-K // pairs)
    out = gemm_perf(M, N, K, n_arr, k_steps=ks, raw=raw, ppu_stages=ppu_stages, dbuf=dbuf)
    out.update(pairs=pairs, k_steps=ks, macs=M * N * K,
               lane_utilisation=M * N * K / (out["cycles"] * n_arr * n_arr * pairs))
    return out


def gemm_cycles(M, N, K, n_arr, k_steps=None, raw=False, ppu_stages=PPU_STAGES):
    """Predicted PERF_CYCLES of one GEMM command."""
    return gemm_perf(M, N, K, n_arr, k_steps, raw, ppu_stages)["cycles"]


def layer_perf(M, N, K, n_arr, raw=False, words=None, ppu_stages=PPU_STAGES, dbuf=False):
    """A layer as the host issues it: split by host/tiling.py when a buffer is too small, each
    sub-GEMM self-contained. Sums cycles, MACs, stalls, bytes and bus words over sub-GEMMs."""
    from host.tiling import sub_gemms
    keys = ("cycles", "mac_active", "stalls", "bytes_a", "bytes_b", "bytes_p", "bytes_c", "bus_words")
    tot = dict.fromkeys(keys, 0)
    boxes = sub_gemms(M, N, K, MODE_RAW if raw else 0, words, n_arr)
    for (r0, r1, c0, c1) in boxes:
        p = gemm_perf(r1 - r0, c1 - c0, K, n_arr, raw=raw, ppu_stages=ppu_stages, dbuf=dbuf)
        for k in keys:
            tot[k] += p[k]
    tot["gemms"] = len(boxes)
    tot["utilisation"] = tot["mac_active"] / (tot["cycles"] * n_arr * n_arr)
    return tot


def mp_layer_perf(M, N, K, n_arr, bits=8, raw=False, words=None, ppu_stages=PPU_STAGES):
    """Project 1: a layer at lane width bits as the host issues it, split by host/tiling.py exactly as
    layer_perf (the split uses the logical K, as split_gemm does), each sub-GEMM costed by mp_perf."""
    from host.tiling import sub_gemms
    keys = ("cycles", "mac_active", "stalls", "bytes_a", "bytes_b", "bytes_p", "bytes_c", "bus_words", "macs")
    tot = dict.fromkeys(keys, 0)
    boxes = sub_gemms(M, N, K, MODE_RAW if raw else 0, words, n_arr)
    for (r0, r1, c0, c1) in boxes:
        p = mp_perf(r1 - r0, c1 - c0, K, n_arr, bits=bits, raw=raw, ppu_stages=ppu_stages)
        for k in keys:
            tot[k] += p[k]
    tot["gemms"] = len(boxes)
    tot["lane_utilisation"] = tot["macs"] / (tot["cycles"] * n_arr * n_arr * {8: 1, 4: 2, 2: 4}[bits])
    return tot
