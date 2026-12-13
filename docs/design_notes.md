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

## Stretch goal S1: hardware im2col and max pooling (EN_HWIM2COL = 1)

Default off; with EN_HWIM2COL = 0 none of this logic exists and every Project B result and
cycle count is unchanged (checked by `make regress`).

- **Raw map in A, replicated per bank.** The host (or the pool unit) writes a feature map in HWC
  layout, Cw = ceil(C/4) words per pixel, through the A broadcast window (A-region byte offsets
  0x8000-0xFFFF: every bank, bank-local word address). Host reads there return bank 0.
- **im2col in the A feeder (IM_CFG bit 0).** Row i of the tile is output pixel m0 + i; its word q
  is at `IM_ABASE + rowbase(m0 + i) + off(q)` in (ky, kx, c) order. rowbase walks the output pixels
  (+Cw, or +IM_ROWJ at the end of an output row), off walks the kernel window (+1, or +IM_KRJ after
  IM_KRW words); both use host-computed strides, no multiplier. Row bases are captured during
  TILE_SETUP, which lasts N_ARR cycles in this mode; off(q) is computed for row 0 and delayed by
  i cycles for row i (which fetches word q at tau = 4q + i). Fetch slot t always reads bank t:
  every bank holds the whole map, so there are never bank conflicts. The weights are permuted to
  the same (ky, kx, c) order (zero rows for padded channels), so the integer sums are identical.
- **Pooling pass (IM_CFG bit 1, pool_unit).** After the last tile, a POOL state reads the INT8 C
  output (4 reads per pooled word, one per cycle), takes the bytewise signed max and writes the
  pooled HWC map into A (all banks) at PL_DST: the next layer's raw input. 4*PH*PW*Cw + 1 cycles.
- **Cycle model:** TILE_SETUP = N_ARR per tile with im2col; + POOL cycles above. Exact in RTL.
- MNIST flow: conv1 is an ordinary GEMM (host im2col; a 1-channel map would waste 3 of 4 bytes
  per word) with POOL; conv2 uses IM2COL + POOL; the FC layer runs as a 5x5 'convolution' over
  the pooled 5x5x16 map with IM2COL and RAW output, so the host reads back only the logits.

## Stretch goal S2: double-buffered drain (EN_DBUF = 1)

Default off; with EN_DBUF = 0 the shadow registers and the drain engine do not exist and every
Project B result and cycle count is unchanged (`make regress`).

- **Shadow accumulators.** Each PE gets a second 32-bit register. `cap` copies every finished
  accumulator into its shadow in one cycle; `dshift` moves the shadows up one row per cycle, so the
  top row of shadows feeds the PPU exactly as the accumulator chain does in Project B. The next
  tile's TILE_SETUP clears the accumulators but never the shadows.
- **Drain engine.** A second counter in the controller replays the Project B DRAIN timing
  (r*m_t + PPU_STAGES cycles, rows in cycles 0..m_t-1, or every 4th cycle for RAW) while the main
  FSM runs the next tile's SETUP, STREAM and FLUSH. The DRAIN state becomes a 1-cycle CAPTURE that
  waits only if the previous drain is still running. The C writer starts each tile at `cap`, while
  c_tptr still points at the captured tile.
- **Where the overlap stops.** NEXT_TILE waits for the drain before leaving an N tile, because
  LOAD_PARAMS rewrites the PPU's per-channel parameters (and POOL reads C, and DONE ends the
  command). So the overlap only helps layers with several M tiles per N tile. A GEMM with one M
  tile per N tile (the MNIST fc layer) gets 1 cycle slower per N tile (the CAPTURE cycle).
- **Cycle model:** CAPTURE = 1 + max(0, D_prev - (SETUP + k_steps + m_t + n_t + 2)), NEXT_TILE =
  D + 1 after the last M tile of an N tile, otherwise 1 (D = r*m_t + PPU_STAGES). Exact in RTL.

## Stretch goal S3: CIFAR-10 workload

No RTL change: the CIFAR-10 network runs on the Project B accelerator with the same host flow
(host im2col, `host/tiling.py` splits a layer when a buffer is too small, the RTL output of each
layer feeds the next). Network (`ml/cifar.py`): conv 3->16 3x3, ReLU, maxpool (32x32 -> 15x15);
conv 16->32 3x3, ReLU, maxpool (-> 6x6); conv 32->32 3x3, ReLU (-> 4x4); FC 512->10, raw INT32
logits; no padding. Quantisation is the Project B scheme unchanged: `ml/quantize.build` takes the
layer plan as an argument (default: the MNIST network). conv1 (A = 900 x 27, 7 words per row)
exceeds the 4,096-word A buffer and runs as 2 GEMMs; conv2 (C = 169 x 32) runs as 2.

## Stretch goal S4: weight-stationary variant (DATAFLOW = 1)

Default 0 (Project B's output-stationary engine). DATAFLOW = 1 swaps the controller, the A
feeder and the array for `ws_controller`, a second `feed_b` instance (A row fetcher), `ws_array`
and `ws_acc`, behind the same registers, buffers, host driver, PPU and C writer. It is defined
only with EN_HWIM2COL = 0 and EN_DBUF = 0 (elaboration guard).

- **Loops:** N tiles of N_ARR columns, then chunks of up to ACC_ROWS = 1024 output rows, then K
  tiles of N_ARR rows. Per K tile, B[k0..k0+N_ARR-1][n0..] shifts down into the PEs' weight
  registers (WLOAD), then every A row of the chunk streams through, one row per cycle.
- **Array timing:** PE row i holds B[k0+N_ARR-1-i] (the first row loaded ends at the bottom), so it
  takes A byte N_ARR-1-i, delayed by i cycles (row skew). Each PE registers its product and then
  its partial sum (two cycles), so sums meet the right products at every row; the sum for
  (m, j) leaves column j N_ARR+1+j cycles after the A row entered.
- **Accumulators:** one simple dual-port RAM per column (sram_dp, ACC_ROWS x 32 bits). The read
  for the read-modify-write is issued one cycle before the partial sum arrives; the first K tile
  writes the sum alone. After the last K tile the chunk drains row by row through the PPU (RAM
  latency 1, so DRAIN is one cycle longer than Project B's).
- **Masking:** B rows past K are not issued (feed_b gives zero weights); A bytes past k_t are
  masked by the fetcher's column mask; columns past n_t get zero weights and are not written.
- **Cycle model** (model/cycle_model.gemm_perf_ws): per K tile 1 + (N_ARR+2) + mc + (2*N_ARR+2),
  per chunk r*mc + PPU_STAGES + 2, per N tile 2*n_t + 1, plus DONE. Exact in RTL.
