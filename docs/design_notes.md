# Microarchitecture notes (Project B)

These notes fix the details PROJECT_B_PLAN.md section 2.3 leaves open. The cycle model
(`model/cycle_model.py`) is derived from the timing below.

## Buffer layouts (host view, all row-major, word = 4 bytes, little-endian bytes)

| Buffer | Matrix | Row stride (words) | Word holds |
| --- | --- | --- | --- |
| A | A [M x K] | `Kw = ceil(K/4)` | A[m][4q..4q+3] |
| B | B [K x N] | `Nb = ceil(N/4)` | B[k][4g..4g+3] |
| C (INT8) | C [M x N] | `ceil(N/4)` | C[m][4g..4g+3] |
| C (RAW_INT32) | C [M x N] | `N` | C[m][n] |
| P | per channel n | 2 words at P_BASE + 2n | word0 = b_q, word1 = {10'b0, sh[5:0], m[15:0]} |

Padding bytes at the end of a row are written as 0 by the driver; the hardware does not depend
on them (see masking below). `A_BASE`, `B_BASE`, `C_BASE`, `P_BASE` are word offsets.

## Banking: one k-step per cycle from 32-bit RAMs

The array consumes N_ARR A bytes and N_ARR B bytes per cycle. A, B and C are each split into
`NB = N_ARR/4` single-port 32-bit banks, word-interleaved: word w lives in bank `w mod NB` at
offset `w div NB`. NB is 1, 2, 4 for N_ARR = 4, 8, 16.

**B (feed_b).** k-step k needs the NB consecutive words starting at
`B_BASE + k*Nb + n0/4`. Consecutive words always hit distinct banks; the data is rotated by
`(start word) mod NB`. Columns >= n_t (partial tile) and every step outside 0 <= k < K are
forced to 0. The B vector is unskewed; `systolic_array` delays column j by j registers.

**A (feed_a).** Row i of the tile needs one byte per cycle, i.e. one word every 4 cycles. Row i
fetches its word q at stream cycle `tau = 4q + i` (the row skew is the fetch stagger). In any
cycle the fetching rows are `i = phi + 4t` (phi = tau mod 4, t = 0..NB-1) with word
`q = (tau >> 2) - t`, so their word addresses are `A_BASE + (m0+i)*Kw + q`, whose bank is
`const + t*(4*Kw - 1) = const - t (mod NB)` for NB in {1, 2, 4}: always distinct, for any Kw and
any base. No crossbar, only an NB:1 mux per bank (addresses) and per row (data). Each row keeps a
32-bit word register that loads every 4 cycles and shifts right by 8 otherwise; its low byte is
the row's output. Rows >= m_t never fetch and output 0.

**C (c_writer).** A drained row goes to NB consecutive words (INT8: N_ARR bytes) in one cycle,
or in RAW_INT32 mode N_ARR words in 4 beats of NB words. Byte enables mask columns >= n_t.

## Timing of one tile (stream cycle tau = 0 is the first STREAM cycle)

- A row i byte k enters PE(i,0) at tau = 2 + k + i (fetch at 4q+i, RAM read +1, word register +1).
- B column j byte k enters PE(0,j) at tau = 2 + k + j (issue at k, RAM +1, vector register +1,
  j skew registers).
- PE(i,j) sees pair k at tau = 2 + k + i + j; product register +1; accumulator +1:
  visible at tau = k + i + j + 4.
- Every product for rows >= m_t or columns >= n_t is 0, so drain may start once
  PE(m_t-1, n_t-1) is final: tau_D = K + m_t + n_t + 1.
- DRAIN: accumulators shift up one row per cycle (row 0 leaves at the top into the PPU); a
  global `clr` at TILE_SETUP zeroes all accumulators. INT8: one row per cycle; RAW: one row
  every 4 cycles (4 write beats). The last C write happens PPU_STAGES cycles after the last row
  enters the PPU.

## Controller (states from the plan)

```
IDLE --START--> LOAD_PARAMS (2*n_t + 1) -> TILE_SETUP (1) -> STREAM (K) -> FLUSH (m_t + n_t + 1)
  -> DRAIN (m_t + PPU_STAGES, or 4*m_t + PPU_STAGES in RAW) -> NEXT_TILE (1)
  -> TILE_SETUP (next M tile) | LOAD_PARAMS (next N tile) | DONE (1) -> IDLE
```
Loop order: N tiles outer (parameters loaded once per N tile), M tiles inner.
`PERF_CYCLES` counts every non-IDLE cycle. `PERF_MAC_ACTIVE` adds m_t*n_t in each STREAM cycle
(= M*N*K per GEMM). `PERF_STALLS` counts LOAD_PARAMS, TILE_SETUP, DRAIN, NEXT_TILE and DONE
cycles (everything except STREAM and FLUSH).

Closed form (exact by construction):
```
cycles = 1 + sum_ntiles (2*n_t + 1)
           + sum_tiles (1 + K + (m_t + n_t + 1) + (raw ? 4*m_t : m_t) + PPU_STAGES + 1)
```

## INT32 overflow

The A and B buffers are 16 KiB, so K <= 16384 and |acc| <= 16384 * 128 * 128 = 2^28 < 2^31:
no legal GEMM can wrap the INT32 accumulators.
