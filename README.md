# int8-accel: an INT8 systolic-array CNN accelerator in Verilog

A parameterised, output-stationary INT8 systolic array (N_ARR × N_ARR PEs, N_ARR = 4, 8 or 16) with
a fused requantisation unit, verified bit for bit against an integer-only reference of a
PyTorch-trained MNIST CNN, with a validated analytical performance model and open-source synthesis
results (Yosys + nextpnr for Lattice ECP5, Yosys for Xilinx 7-series).

Everything here ran in simulation (Verilator and Icarus). Nothing has run on real hardware. Fmax is a
nextpnr post-route estimate; xc7 figures are Yosys synthesis estimates. There are no power numbers.

## Summary

<!-- BEGIN:headline -->
- **Accuracy (full MNIST test set):** FP32 98.63%; INT8 integer-only 98.45% (0.18 points below FP32), computed by the integer reference `ml/int_ref.py`, which the RTL matches bit for bit on every simulated image.
- **Bit-exact:** 200/200 full MNIST inferences at N_ARR = 8 (every layer's A, C and pooled output), 50/50 at N_ARR = 4 and 50/50 at N_ARR = 16; 300/300, 300/300, 300/300 random GEMMs at N_ARR = 4, 8, 16.
- **Performance at N_ARR = 8:** 7,451 accelerator cycles per inference, MAC utilisation 40.3%; 3.39 GOPS achieved (peak 8.42 GOPS) at the median post-route Fmax of 65.8 MHz (nextpnr estimate, ECP5-85F, 5 seeds); 8,828 inferences/s (accelerator compute only, host im2col and pooling not included).
- **Analytical cycle model:** max error 0.000% against the RTL over 300 + 300 + 300 GEMMs and every network layer at three array sizes.
<!-- END:headline -->

Detailed tables: [RESULTS.md](RESULTS.md). Design decisions: [DECISIONS.md](DECISIONS.md).
Microarchitecture notes: [docs/design_notes.md](docs/design_notes.md).

## Architecture

```mermaid
flowchart LR
    host["Host (Python driver / testbench)"]
    subgraph acc["accel_top"]
        regs["regs: CTRL, STATUS, DIM_M/N/K, *_BASE, MODE, PERF_*, ID"]
        ctrl["controller FSM"]
        subgraph bufs["buffers (synchronous-read RAM, NB = N_ARR/4 word-interleaved banks)"]
            A["A buffer: im2col rows, INT8"]
            B["B buffer: weights, INT8"]
            P["P buffer: b_q, m, sh per channel"]
            C["C buffer: INT8 or INT32 out"]
        end
        fa["feed_a: staggered word fetch, row skew"]
        fb["feed_b: k-step fetch + column skew registers"]
        arr["systolic_array: N_ARR x N_ARR PEs, output-stationary"]
        ppu["ppu: + b_q, x m, round, >> sh, ReLU / clamp (PPU_STAGES)"]
        cw["c_writer: pack lanes into words"]
    end
    host -- "32-bit bus (bus_addr, bus_wdata, bus_we, bus_re, bus_rdata, irq_done)" --> regs
    host -- "load A, B, P / read C" --> bufs
    regs --> ctrl
    ctrl --> fa & fb & ppu & cw
    A --> fa --> arr
    B --> fb --> arr
    P --> ppu
    arr -- "drain: one row per cycle" --> ppu --> cw --> C
```

Each processing element keeps its accumulator in place (output-stationary) and passes its operands
on to its right and lower neighbours:

```mermaid
flowchart LR
    ain["a_in (from left)"] --> ra["a reg"]
    bin["b_in (from above)"] --> rb["b reg"]
    ra --> mul["pe_mul: signed 8 x 8 -> 16 (extension hook)"]
    rb --> mul
    mul --> rp["product reg (16 bit)"]
    rp --> add["+ (sign-extended)"]
    add --> racc["acc reg (32 bit)"]
    racc --> add
    accin["acc_in (from PE below)"] -- "shift (drain)" --> racc
    ra --> aout["a_out (to the right)"]
    rb --> bout["b_out (downwards)"]
    racc --> accout["acc (to PE above / PPU)"]
```

The controller runs one GEMM `C = requant(A · B)` per START, tiling M and N by N_ARR
(N tiles outer, M tiles inner):

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> LOAD_PARAMS: START (non-zero dims)
    IDLE --> DONE: START with a zero dimension
    LOAD_PARAMS --> TILE_SETUP: b_q, m, sh of the N tile loaded into the PPU
    TILE_SETUP --> STREAM: clear PEs, skew and feeder registers
    STREAM --> FLUSH: K k-steps issued
    FLUSH --> DRAIN: last operand reached PE(m_t-1, n_t-1)
    DRAIN --> NEXT_TILE: all rows through the PPU and written
    NEXT_TILE --> TILE_SETUP: next M tile
    NEXT_TILE --> LOAD_PARAMS: next N tile
    NEXT_TILE --> DONE: last tile
    DONE --> IDLE: STATUS.DONE set, irq_done
```

### Dataflow and skew

A is stored row-major (im2col rows, K padded to a multiple of 4 bytes per row) and B row-major
(K × N). Every cycle of STREAM is one k-step. Row `i` of the A tile enters the array delayed by `i`
cycles and column `j` of the B tile by `j` cycles, so byte `k` of both operands meets in PE(i, j) at
stream cycle `τ = 2 + k + i + j`, and PE(i, j)'s accumulator is final at `τ = K + i + j + 4`:

- **A skew** comes from the A feeder: row `i` fetches 32-bit word `q` (bytes `4q … 4q+3`) at cycle
  `4q + i` and shifts it out a byte per cycle. With NB word-interleaved banks this fetch pattern is
  conflict-free (bank = constant − t mod NB for NB ∈ {1, 2, 4}).
- **B skew** comes from edge registers: column `j` passes through a chain of `j` registers before
  row 0 of the array.
- **Drain:** once the last product lands (FLUSH = m_t + n_t + 1 cycles after the last k-step),
  the accumulators shift up one row per cycle into the PPU, which adds the bias, multiplies by
  `m`, rounds, shifts by `sh` and clamps; the C writer packs the N_ARR lanes into words (INT8) or
  writes four INT32 beats per row (RAW mode, used for the final FC layer).
- Partial tiles are masked: feeders zero the operands of rows ≥ m_t and columns ≥ n_t, and the
  C writer zero-fills lanes beyond n_t.

The cycle count of a GEMM has a closed form (`model/cycle_model.py`), with T_M = ⌈M/N_ARR⌉,
T_N = ⌈N/N_ARR⌉ and r = 4 in RAW mode, 1 otherwise:

```
cycles = 1 + 2N + T_N + T_M·T_N·(K + 3 + PPU_STAGES) + (1 + r)·T_N·M + T_M·N
```

![Systolic wavefront, accumulation and drain of a 2x2x2 GEMM on a 4x4 array](docs/wave_systolic.png)

![Register-level control: START, BUSY, DONE](docs/wave_control.png)

## Quantisation (integer-only inference)

- **Weights:** symmetric INT8 per output channel, `s_w[n] = max|w[n]| / 127`.
- **Activations:** symmetric INT8 per tensor, scale from the 99.99th percentile of |post-ReLU
  conv output| over the first 1,000 training images.
- **Input:** `q_in = round(127 · p / 255)` for pixel `p`, so `s_in = 1/127`.
- **Bias:** `b_q[n] = round(b[n] / (s_in · s_w[n]))`, INT32.
- **Requantisation** (identical in `ml/int_ref.py` and `rtl/ppu.v`): `M[n] = s_in · s_w[n] / s_out ≈ m[n] / 2^sh[n]` with
  `m[n] ∈ [2^14, 2^15)`, `sh[n] ∈ [0, 47]`, and
  `y = clamp(((acc + b_q[n]) · m[n] + 2^(sh[n]−1)) >> sh[n], lo, hi)` (arithmetic shift; no
  rounding term when `sh = 0`; `[lo, hi] = [0, 127]` with ReLU, else `[−128, 127]`).
- **Max pooling** on INT8 values (exact, done by the host); the **final FC** layer outputs raw
  INT32 `acc + b_q`, and the prediction is the argmax.

Network: conv 1→8 (3×3) → ReLU → maxpool → conv 8→16 (3×3) → ReLU → maxpool → FC 400→10.
Every layer is one GEMM per image: `A` = im2col of the INT8 input, `B` = the reshaped weights.

## Verification ladder

The integer semantics live in one module, `ml/int_ref.py`; every checker imports it. The RTL was
written from the formulas, not from that code. Every comparison is exact.

<!-- BEGIN:verification -->
| Level | What was checked | Result |
| --- | --- | --- |
| Unit (Icarus) | pe_mul: 65536 pairs, 0 mismatches | PASS |
| Unit (Icarus) | pe: 10000 MAC sequences (237 wrap INT32), 233215 cycles; 0 sequence and 0 trace mismatches | PASS |
| Unit (Icarus) | ppu (PPU_STAGES=2): 102588 INT8 + 20000 RAW vectors, 0 mismatches | PASS |
| Unit (Icarus) | ppu (PPU_STAGES=3): 102588 INT8 + 20000 RAW vectors, 0 mismatches | PASS |
| Unit (Icarus) | sram: 20064 operations, 20000 reads checked, 0 mismatches | PASS |
| Unit (Icarus) | INT32 bound per layer (worst case |acc + b_q| < 2^31): conv1 99845, conv2 461146, fc 1308105 | PASS |
| GEMM N_ARR=4 (Verilator) | 300/300 random GEMMs bit-exact (C and MAC count) | PASS |
| GEMM N_ARR=8 (Verilator) | 300/300 random GEMMs bit-exact (C and MAC count) | PASS |
| GEMM N_ARR=16 (Verilator) | 300/300 random GEMMs bit-exact (C and MAC count) | PASS |
| Cross-simulator N_ARR=4 | Icarus == Verilator (C and PERF counters) on 20 GEMMs | PASS |
| Cross-simulator N_ARR=8 | Icarus == Verilator (C and PERF counters) on 20 GEMMs | PASS |
| Cross-simulator N_ARR=16 | Icarus == Verilator (C and PERF counters) on 20 GEMMs | PASS |
| Tiling N_ARR=4 | forced splits {'conv1': 5, 'conv2': 4, 'fc': 2} per image and a 40x60x300 GEMM in 12 parts, bit-exact | PASS |
| Tiling N_ARR=8 | forced splits {'conv1': 5, 'conv2': 4, 'fc': 2} per image and a 40x60x300 GEMM in 20 parts, bit-exact | PASS |
| Tiling N_ARR=16 | forced splits {'conv1': 5, 'conv2': 4, 'fc': 2} per image and a 40x60x300 GEMM in 16 parts, bit-exact | PASS |
| Layer N_ARR=8 | per-layer output bit-exact: conv1 200/200, conv2 200/200, fc 200/200 | PASS |
| Network N_ARR=8 | 200/200 logits and 200/200 predictions equal int_ref (first 200 test images) | PASS |
| Layer N_ARR=4 | per-layer output bit-exact: conv1 50/50, conv2 50/50, fc 50/50 | PASS |
| Network N_ARR=4 | 50/50 logits and 50/50 predictions equal int_ref (first 50 test images) | PASS |
| Layer N_ARR=16 | per-layer output bit-exact: conv1 50/50, conv2 50/50, fc 50/50 | PASS |
| Network N_ARR=16 | 50/50 logits and 50/50 predictions equal int_ref (first 50 test images) | PASS |
| PPU_STAGES=2 (N_ARR=8) | 50/50 GEMMs bit-exact | PASS |
<!-- END:verification -->

## Results

### Performance across array sizes (MNIST, one inference)

<!-- BEGIN:perf -->
| Array | Cycles / inference | MAC utilisation | Stall cycles | Bytes moved | Bus words |
| --- | --- | --- | --- | --- | --- |
| 4x4 | 21,585 | 55.6% | 4,253 | 30,904 | 7,756 |
| 8x8 | 7,451 | 40.3% | 1,597 | 30,904 | 7,756 |
| 16x16 | 3,830 | 19.6% | 1,135 | 30,904 | 7,756 |
| 32x32 (model only) | 2,971 | 6.3% | 1,010 | 30,904 | 7,756 |

Cycles are accelerator cycles (PERF_CYCLES), host im2col and pooling not included. Bytes moved = A, B and parameters written plus C read, each image loading its own weights. The 32x32 row is analytical model only; assumes an A/B feeder the RTL does not implement (the RTL supports N_ARR = 4, 8, 16).
<!-- END:perf -->

### Per layer at N_ARR = 8

<!-- BEGIN:layers_n8 -->
| Layer | M | N | K | MACs | Cycles | Utilisation | Stalls | A bytes | B + param bytes | C bytes | im2col inflation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| conv1 | 676 | 8 | 9 | 48,672 | 3,325 | 22.9% | 1,119 | 8,112 | 136 | 5,408 | 10.35x |
| conv2 | 121 | 16 | 72 | 139,392 | 3,271 | 66.6% | 437 | 8,712 | 1,280 | 1,936 | 6.44x |
| fc | 1 | 10 | 400 | 4,000 | 855 | 7.3% | 41 | 400 | 4,880 | 40 | 1.00x |

im2col inflation = A bytes loaded (including K padded to a multiple of 4) / bytes of the layer's INT8 input.
<!-- END:layers_n8 -->

### Analytical model vs RTL

<!-- BEGIN:model -->
| N_ARR | GEMMs | Mean cycle error | Max cycle error | Exact cycles | Exact stalls | Exact bus words | Network layers exact |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | 300 | 0.000% | 0.000% | 300/300 | 300/300 | 300/300 | 3/3 |
| 8 | 300 | 0.000% | 0.000% | 300/300 | 300/300 | 300/300 | 3/3 |
| 16 | 300 | 0.000% | 0.000% | 300/300 | 300/300 | 300/300 | 3/3 |
| 8 (PPU_STAGES=2) | 50 | 0.000% | 0.000% | 50/50 | 50/50 | 50/50 |  |
<!-- END:model -->

### Synthesis

<!-- BEGIN:synth -->
**ECP5**, nextpnr post-route estimate (Lattice ECP5-85F, speed grade 6), 5 seeds, --freq 100 target. LUT4 = nextpnr TRELLIS_COMB used (LUT4s, including those in CCU2C carry cells).

| Array | LUT4 | Flip-flops | DSP (MULT18X18D) | EBR | Multipliers | Fmax median (MHz) | Fmax best (MHz) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4x4 | 5,956 | 2,793 | 26 | 25 | DSP (MULT18X18D) | 73.7 | 75.0 |
| 8x8 | 13,328 | 7,104 | 85 | 25 | DSP (MULT18X18D) | 65.8 | 67.7 |
| 16x16 | 68,347 | 22,235 | 32 | 25 | PE multipliers in LUTs (Booth), PPU multipliers on MULT18X18D (syn/ecp5_hybrid.ys) | 58.8 | 60.4 |

- N_ARR = 16: default mapping needs 300 MULT18X18D, more than the 156 of the LFE5U-85F: resynthesised with syn/ecp5_hybrid.ys (PPU multipliers on DSPs, the 8x8 PE multipliers in LUTs, Yosys 'booth' pass)
- N_ARR = 4 critical path (seed 1): `u_top.u_ppu.g_lane[2].s1_TRELLIS_FF_Q_11` to `u_top.u_ppu.g_lane[2].sv_TRELLIS_FF_Q`
- N_ARR = 8 critical path (seed 1): `u_top.u_ppu.g_lane[4].v_in_TRELLIS_FF_Q_35` to `u_top.u_ppu.g_lane[4].y_TRELLIS_FF_Q_12`
- N_ARR = 16 critical path (seed 1): `u_top.g_os.u_fa.g_fetch[0].q_TRELLIS_FF_Q_2` to `u_top.u_buf.g_bank[3].u_a.mem.0.0`

**Derived throughput** (at the median Fmax; accelerator compute only unless 'with bus' (one 32-bit bus word per cycle); host im2col/pooling not included):

| Array | Peak GOPS | Achieved GOPS (MNIST) | MAC utilisation | Inferences/s (compute) | Inferences/s (with bus) | Peak GOPS / kLUT | Achieved GOPS / kLUT |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4x4 | 2.36 | 1.31 | 55.6% | 3,416 | 2,513 | 0.396 | 0.220 |
| 8x8 | 8.42 | 3.39 | 40.3% | 8,828 | 4,326 | 0.632 | 0.254 |
| 16x16 | 30.13 | 5.90 | 19.6% | 15,364 | 5,079 | 0.441 | 0.086 |

**xc7**, Yosys synthesis estimate, no place and route (synth_xilinx -family xc7):

| Array | LUT | Flip-flops | DSP48E1 | RAMB36E1 | RAMB18E1 |
| --- | --- | --- | --- | --- | --- |
| 4x4 | 3,107 | 2,125 | 26 | 12 | 1 |
| 8x8 | 6,646 | 5,304 | 85 | 12 | 1 |
| 16x16 | 17,003 | 16,634 | 300 | 12 | 1 |
<!-- END:synth -->

### Accuracy ablations

<!-- BEGIN:accuracy -->
Full 10,000-image test set; every quantised accuracy is integer-only (`int_ref.run_network`).

| Model | Weights | Activations | Test accuracy | Drop vs FP32 (points) | Fake-quant accuracy |
| --- | --- | --- | --- | --- | --- |
| FP32 | fp32 | fp32 | 98.63% |  |  |
| INT8 PTQ | int8 [-127, 127] | int8 | 98.45% | 0.18 |  |
| INT8 QAT | int8 [-127, 127] | int8 | 98.49% | 0.14 | 98.69% |
| INT4 PTQ | int4 [-7, 7] | int8 | 98.12% | 0.51 |  |
| INT4 QAT | int4 [-7, 7] | int8 | 98.21% | 0.42 | 98.37% |
| Pruned 50% + INT8 PTQ | int8 | int8 | 98.45% | 0.18 |  |
| Pruned 75% + INT8 PTQ | int8 | int8 | 97.33% | 1.30 |  |
| Pruned 90% + INT8 PTQ | int8 | int8 | 88.26% | 10.37 |  |

Global magnitude pruning, one masked fine-tune epoch, then INT8 PTQ:

| Target sparsity | FP32 after fine-tune | INT8 PTQ | Zero weights (all) | Zero weights per layer | MAC reduction (potential; hardware does not skip zeros) |
| --- | --- | --- | --- | --- | --- |
| 50% | 98.52% | 98.45% | 50.0% | conv1 12.5%, conv2 32.5%, fc 55.7% | 27.9% |
| 75% | 97.54% | 97.33% | 75.0% | conv1 18.1%, conv2 56.1%, fc 81.5% | 47.0% |
| 90% | 89.10% | 88.26% | 90.0% | conv1 30.6%, conv2 79.6%, fc 94.1% | 67.5% |
<!-- END:accuracy -->

### Stretch goals (Phase 10)

Each stretch goal sits behind its own parameter (`EN_HWIM2COL`, `EN_DBUF`, `DATAFLOW`), off by
default, so every number above is the base design. Details and tables: `RESULTS.md`.

<!-- BEGIN:stretch -->
| Goal | Name | Status | Summary (from results/stretch_*.json) |
| --- | --- | --- | --- |
| S1 | hardware im2col and max pooling (EN_HWIM2COL=1) | done | N_ARR=8, 50 images bit-exact (logits and pooled maps): bus words per inference 7756 -> 3669, accelerator cycles 7451 -> 9443, end-to-end (1 bus word/cycle) 15207 -> 13112 |
| S2 | Double buffering (drain overlaps the next tile) | done | MNIST N_ARR=8: 7451 -> 6316 cycles/inference (1.180x), utilisation 40.3% -> 47.5%; bit-exact and cycle model exact at N_ARR = 4, 8, 16 |
| S3 | CIFAR-10 workload | done | FP32 70.38% / INT8 67.72% on 10,000 test images; RTL N_ARR=8 bit-exact on 20/20 images, 32022 cycles/inference, utilisation 64.4%, cycle model exact |
| S4 | Weight-stationary variant | done | N_ARR=8 MNIST: OS 7451 vs WS 8137 cycles/inference (utilisation 40.3% vs 36.9%); ECP5 LUT4 13328 vs 12133, FF 7104 vs 7478, EBR 25 vs 41, Fmax 65.78 vs 67.96 MHz |
| S5 | Comparison with Project A | done | N_ARR=8 vs RV32IM: 270x fewer cycles, 401x faster at each core's median Fmax (197x with bus transfers); vs RV32IM+xqdot+acc: 106x; vs fastest CPU (pipe_xqa_s1): 85x (42x with bus) |
<!-- END:stretch -->

## Extension hooks

Later projects build on these without changing Project B's default behaviour:

- `rtl/pe_mul.v`: the PE multiplier in its own module (signed 8 × 8 → 16), to be swapped by a parameter.
- `MODE` bits 7..2 are reserved: they read as 0 and writes are ignored.
- `ml/int_ref.py`: `gemm`, `requant`, `layer_params`, `run_network` (documented API).
- `host/driver.py`: `run_gemm(A, B, params, mode, n_arr)` returns C and the PERF counters.
- `model/cycle_model.py`: `gemm_cycles(M, N, K, n_arr, k_steps=None)`.

## Limitations

- Simulation only; no FPGA board was used. Fmax is a nextpnr post-route estimate and xc7 numbers
  are Yosys synthesis estimates without place and route. No power or energy figures.
- In the base design (all stretch parameters at their defaults) im2col and max pooling run on the
  host; cycle counts are accelerator cycles only unless a figure says "with bus". Every inference
  reloads its weights, and loading, flush and drain are not overlapped with compute (stretch goals
  S1 and S2 address these behind parameters).
- The 16×16 ECP5 build uses a hybrid multiplier mapping (PPU multipliers on DSPs, PE multipliers in
  LUTs), because one DSP per PE does not fit the LFE5U-85F.
- K is never split (the PPU requantises at the end of each GEMM), so a layer's K must fit the B
  buffer; M and N are split by the host when a buffer is too small.
- The RTL supports N_ARR = 4, 8 and 16 (the A-feeder bank argument needs NB to divide 4); the 32×32
  figures are analytical-model extrapolations only.
- The network is a small MNIST CNN; accuracy figures come from the integer reference, which matches
  the RTL bit for bit on every simulated image.

## Reproduce on macOS

```
bash scripts/setup_macos.sh && make all
```

`make all` runs, in order: tool check, training (skipped when the checkpoint exists),
quantisation, lint, unit tests, GEMM tests and cross-simulator checks at N_ARR = 4, 8, 16,
whole-network runs, the model check, the sweep, the ablations, synthesis, waveforms and these
tables (`make results`). `make regress` is the quick regression run before every commit.
