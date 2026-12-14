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
- **Performance at N_ARR = 8:** 7,451 accelerator cycles per inference, MAC utilisation 40.3%; 3.39 GOPS achieved (peak 8.42 GOPS) at the median post-route Fmax of 65.8 MHz (nextpnr estimate, ECP5-85F, 5 seeds); 8,828 inferences/s (accelerator compute only: host im2col, pooling and bus transfers not included).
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
| Static bound (Python) | INT32 bound per layer (worst case |acc + b_q| < 2^31): conv1 99845, conv2 461146, fc 1308105 | PASS |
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

- N_ARR = 16: default mapping needs 300 MULT18X18D, more than the 156 of the LFE5U-85F: resynthesised with syn/ecp5_hybrid.ys (PPU multipliers on DSPs, the PE's 8-bit x 8-bit multipliers in LUTs, Yosys 'booth' pass)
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

## Project 1: runtime-reconfigurable mixed-precision PE

Project 1 (`MIXPREC_PLAN.md`) makes the PE's multiplier switch at run time between one signed INT8
pair (P8), two unsigned-4 x signed-4 pairs (P4) and four unsigned-2 x signed-2 pairs (P2) per cycle.
The precision is a per-GEMM register field, so every layer of a network can run at its own width. The
whole feature sits behind the `MP_IMPL` parameter (`NONE`, the default, is Project B's PE). With
the default, Project B's simulation results and cycle counts are unchanged: `make regress` checks a
sample of them before every commit (each run is logged in `results/regress_log.jsonl`), and the
full `make clean && make all` at MP9 regenerated every Project B number unchanged. Project B's
synthesis numbers are rebuilt from the `project-b-final` sources, because Yosys's mapping of the
unchanged logic depends on incidental source naming (see Limitations). Accuracy comes from the integer golden model on the full MNIST test set; RTL
bit-exactness covers the stated samples. Fmax is a nextpnr post-route estimate. There are no power
numbers, and nothing ran on hardware.

<!-- BEGIN:mp_headline -->
- **Accuracy vs cycles (27 configurations, integer model on 10,000 MNIST test images):** 8/8/8 98.49% at 7,451 cycles per inference (N_ARR = 8), 4/4/4 98.19% at 5,559, 2/2/2 96.28% at 4,613 (a 1.62x cycle speed-up over 8/8/8); 10 configurations on the Pareto front; most accurate: 8/4/8 98.51%.
- **Bit-exact:** 1,800 random GEMMs, each run on MUX and on BRICK (3,600/3,600 runs bit-exact; P8, P4, P2; N_ARR = 4, 8, 16) and 600/600 full-network inferences (6 configurations x 100 images, N_ARR = 8, BRICK), layer by layer against `ml/mp/int_mp.py`; cycle model max error 0.000%.
- **PE area (one PE, ECP5, nextpnr LUT4, multipliers in LUTs mapped as inside the accelerator: hybrid flow, Yosys Booth pass):** NONE 259, MUX 421 (1.63x), BRICK 908 (3.51x); with plain `-nodsp` (no Booth pass) 374, 526 and 799. Full accelerator N_ARR = 8 with the PE multipliers in LUTs in both (hybrid flow): NONE 21,845 LUT4 at 71.5 MHz, BRICK 66,803 LUT4 (3.06x) at 50.7 MHz; NONE with one DSP per PE: 13,249 LUT4 + 85 DSP at 68.0 MHz (nextpnr post-route estimates, median of 5 seeds).
- **Inferences per second (accelerator only, at each build's median Fmax estimate):** 2/2/2 on BRICK 10,985 at 50.7 MHz vs 8/8/8 on NONE 9,130 at 68.0 MHz: 1.20x, less than the 1.62x cycle ratio because BRICK clocks lower. Against NONE built with the hybrid flow (71.5 MHz, 9,602 inferences/s): 1.14x.
<!-- END:mp_headline -->

### Precision modes and lane packing

| `MODE[3:2]` PREC | Lanes per byte | A lane (activation) | B lane (weight) | k_steps per GEMM |
| --- | --- | --- | --- | --- |
| 00 P8 | 1 | signed INT8 | signed INT8 | K |
| 01 P4 | 2 | unsigned 0..15 | signed -8..7 (the network uses -7..7) | ceil(K / 2) |
| 10 P2 | 4 | unsigned 0..3 | signed -2..1 (the network uses ternary -1, 0, 1) | ceil(K / 4) |
| 11 | reserved: the GEMM completes with all-zero C and sets STATUS.ERR | | | K |

The host packs consecutive K values into one byte, lane j in bits [j*b + b - 1 : j*b], lane 0 holding
the lowest K; K is padded with zeros to a whole byte, and DIM_K stays the logical K. A PE byte step
therefore performs `pairs` multiply-accumulates of the same dot product, so the lanes are summed into
the existing 16-bit product register and 32-bit accumulator. `MODE[5:4]` OUT_PREC sets the ReLU
clamp ceiling (127, 15 or 3) to the next layer's activation width; the final FC layer stays raw
INT32. The A/B buses, buffers, feeders and systolic skew are Project B's, unchanged.

```mermaid
flowchart LR
  K["K = k0 k1 k2 k3 (P2, 2-bit lanes)"] --> B["byte = k3 | k2 | k1 | k0  (bits 7..6 | 5..4 | 3..2 | 1..0)"]
  B --> PE["PE: 4 lane products summed -> 16-bit product register -> INT32 accumulator"]
```

### The bit-brick PE (`MP_IMPL = BRICK`)

Each operand byte is split into four radix-4 digits, a = sum_i a_i 4^i and b = sum_j b_j 4^j. A
digit is extended to 3 bits, signed or unsigned by mode: the top A digit is signed only in P8 (A
lanes are unsigned in P4 and P2); the top B digit is signed in P8, the top digit of each B nibble in
P4, and every B digit in P2. Sixteen bricks compute brick(i, j) = a_i x b_j (3-bit signed x 3-bit
signed), and three shift-and-add trees, selected by PREC, combine them:

- P8: p = sum over all 16 (i, j) of brick(i, j) * 4^(i + j) = a * b
- P4: lane L (digits 2L, 2L + 1) = sum over i, j in {2L, 2L + 1} of brick(i, j) * 4^((i - 2L) + (j - 2L)); p = lane 0 + lane 1
- P2: lane L = brick(L, L) (the diagonal); p = the sum of the four lanes

`MP_IMPL = MUX` builds the same function from three separate multiplier groups (one 8 x 8, two
u4 x s4, four u2 x s2) and a mux. Both keep Project B's 2-stage PE pipeline.

### Relation to Bit Fusion

The closest well-known design is Bit Fusion (Sharma et al., ISCA 2018), whose fusion units also
compose 2-bit bricks. Bit Fusion widens the operand datapath so that every brick stays busy at
every width, and its throughput grows with the square of the bit-width reduction (16 two-bit
products per unit). This design keeps Project B's 8-bit A and B buses, so a PE gets 8 bits of each
operand per cycle and throughput grows linearly: 2 pairs at 4 bits and 4 at 2 bits. The buffers,
feeders and bus need no change, and the reduced work shows up as fewer K steps. Stretch goal S1
models the wider-lane alternative and the buffer bandwidth it needs (see the table below).

### Verification ladder

<!-- BEGIN:mp_verification -->
| Level | What | Result |
| --- | --- | --- |
| Golden model vs Project B | `int_mp` with 8/8/8 vs `int_ref.run_network`: logits identical on 10,000 images; `quant_mp` 8/8/8 export: integer arrays identical to Project B's, float scales equal to a relative 1e-12 | PASS |
| Lane semantics self-test | random vectors vs an independent Python-integer formulation: P8 100,000 vectors, 0 mismatches, P4 100,000 vectors, 0 mismatches, P2 100,000 vectors, 0 mismatches | PASS |
| Exhaustive multiplier, MUX | all 65,536 (a, b) pairs in each of P8, P4, P2 and the reserved 11: P8 0, P4 0, P2 0, reserved_11 0 mismatches | PASS |
| Exhaustive multiplier, BRICK | all 65,536 (a, b) pairs in each of P8, P4, P2 and the reserved 11: P8 0, P4 0, P2 0, reserved_11 0 mismatches | PASS |
| Random GEMMs | 1,800 random GEMMs, each run on MUX and on BRICK (3,600/3,600 runs bit-exact): 200 per mode x 3 modes x N_ARR = 4, 8, 16; K not a multiple of the packing factor in 921 of the 1,200 P4/P2 tests; random ReLU, RAW and OUT_PREC (incl. the reserved 11) | PASS |
| Directed PREC = 11 / STATUS.ERR | 6/6 builds: all-zero C in INT8 and RAW over pre-filled C, ERR set / W1C / cleared by START and SOFT_RESET, next legal GEMM bit-exact | PASS |
| Icarus vs Verilator | 20/20 + 20/20 mixed-mode GEMMs (MUX, BRICK at N_ARR = 8): C and PERF identical | PASS |
| Full network | 600/600 inferences bit-exact layer by layer (A, C, pooled output, logits): 6 configurations x 100 images, N_ARR = 8, BRICK | PASS |
| Cycle model | 3,600/3,600 GEMM runs (the tests above on MUX and on BRICK) and 18/18 network layers exact (cycles, MAC_ACTIVE, stalls); max error 0.000% (limit 2%) | PASS |
| Project B regression, MP_IMPL = NONE | `make regress` on commit 944919d (project-1-final), 2026-12-14; uncommitted at run time: Makefile, scripts/mp_results.py, scripts/regress_record.py; RTL parameters at their defaults (MP_IMPL = 0, EN_HWIM2COL = 0, EN_DBUF = 0, DATAFLOW = 0): unit 6/6 checks, lint 16/16 runs clean, random GEMMs 50/50 + 50/50 + 50/50 bit-exact (N_ARR = 4, 8, 16) with cycles, MAC_ACTIVE and stalls identical to Project B's committed results in 50/50 + 50/50 + 50/50; network N_ARR = 8: 20/20 images, every layer bit-exact, 7,451 cycles per inference, per-layer PERF identical and predictions identical vs the committed results | PASS |
<!-- END:mp_verification -->

### Accuracy against cycles

![Pareto front](docs/mp/pareto.png)

Every configuration b_conv1/b_conv2/b_fc, its QAT accuracy, weight bytes and cycles per inference:
[RESULTS.md](RESULTS.md#project-1-runtime-reconfigurable-mixed-precision-pe).

### Synthesis

![PE area](docs/mp/pe_area.png)

<!-- BEGIN:mp_synth -->
| PE | Flow | LUT4 | FF | MULT18X18D | Fmax MHz (median) | LUT4 vs NONE (same flow) |
| --- | --- | --- | --- | --- | --- | --- |
| NONE | DSPs allowed | 69 | 115 | 1 | 138.6 |  |
| NONE | -nodsp | 374 | 115 | 0 | 115.2 | 1.00x |
| NONE | hybrid (as in the accelerator) | 259 | 115 | 0 | 129.0 | 1.00x |
| MUX | DSPs allowed | 167 | 117 | 6 | 79.7 |  |
| MUX | -nodsp | 526 | 117 | 0 | 74.7 | 1.41x |
| MUX | hybrid (as in the accelerator) | 421 | 117 | 0 | 100.7 | 1.63x |
| BRICK | DSPs allowed | 583 | 117 | 16 | 50.2 |  |
| BRICK | -nodsp | 799 | 117 | 0 | 69.4 | 2.14x |
| BRICK | hybrid (as in the accelerator) | 908 | 117 | 0 | 66.8 | 3.51x |

| Accelerator N_ARR = 8 | LUT4 | FF | MULT18X18D | EBR | Fmax MHz (median) | Seed range | DSP mapping | LUT4 vs NONE hybrid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NONE | 13,249 | 7,104 | 85 | 25 | 68.0 | 61.4-70.2 | default (PE multipliers on DSPs) |  |
| NONE (hybrid flow forced) | 21,845 | 7,104 | 16 | 25 | 71.5 | 67.1-72.9 | hybrid: PE multipliers in LUTs | 1.00x |
| BRICK | 66,803 | 7,113 | 16 | 25 | 50.7 | 50.3-51.0 | hybrid: PE multipliers in LUTs | 3.06x |

| Accelerator | Mode | Peak GOPS (2 N^2 pairs Fmax) |
| --- | --- | --- |
| NONE | P8 | 8.71 |
| BRICK | P8 | 6.49 |
| BRICK | P4 | 12.97 |
| BRICK | P2 | 25.95 |

| Front configuration (BRICK, N_ARR = 8) | Inferences / s |
| --- | --- |
| 2/2/2 | 10,985 |
| 4/2/2 | 10,595 |
| 2/2/4 | 10,529 |
| 4/2/4 | 10,169 |
| 2/2/8 | 9,721 |
| 4/2/8 | 9,414 |
| 2/4/4 | 9,403 |
| 2/4/8 | 8,753 |
| 4/4/8 | 8,504 |
| 8/4/8 | 8,045 |

- Fmax: nextpnr post-route estimate (Lattice ECP5-85F, speed grade 6), median of 5 seeds, --freq 100 target.
- Peak GOPS and inferences/s: at the median Fmax of the N_ARR = 8 accelerator build; one MAC = 2 operations; accelerator compute only (host im2col, pooling, repacking and bus transfers not included).
- Per-PE share inside the accelerator (N_ARR = 8, 64 PEs). BRICK and NONE (hybrid flow forced) in the accelerator table both use the hybrid flow, so their PE multipliers are soft logic with the Booth pass in both: BRICK 66,803 LUT4 minus NONE (hybrid flow forced) 21,845 = 44,958 LUT4, divided by 64 PEs = 702.5 LUT4 more per PE than a NONE PE, against 908 - 259 = 649 for one PE alone (8.2% more inside the array). An absolute share needs the logic outside the PEs; assuming a NONE PE costs inside the array what it costs alone, that is 21,845 - 64 x 259 = 5,269 LUT4, and BRICK's share is (66,803 - 5,269) / 64 = 961.5 LUT4 per PE: 5.9% above the standalone 908, so the two do not agree exactly. An earlier estimate of about 906 per PE (in a review note, not in this file; its working was not recorded) matches (66,803 - (13,249 - 64 x 69)) / 64 = 905.8, which mixes flows: it takes the non-PE logic from the default NONE build (85 MULT18X18D, PE multipliers on DSPs, against 16 in the hybrid builds) and that flow's PE (69 LUT4), so it is not a like-for-like check.
- Source: working-tree RTL (Project 1); Project B's published synthesis numbers come from the project-b-final sources (results/synth.json).
<!-- END:mp_synth -->

With DSPs allowed, Yosys also maps the small lane and brick multipliers to MULT18X18D blocks (the
MULT18X18D column), which hides multiplier area. The PE area comparison therefore uses the "hybrid"
rows: one PE synthesised with exactly the flow its copies get inside the accelerator
(`syn/mp_pe_hybrid.ys`: multipliers in LUTs, Yosys's Booth pass on the soft multipliers). Plain
`-nodsp` runs no Booth pass, which inflates NONE's 8 x 8 multiplier and understates BRICK's relative
cost (its 2-bit bricks get no Booth mapping either way). The accelerator rows use Project B's Phase 8
flow: BRICK needs more DSPs than the LFE5U-85F has, so its PE multipliers go to LUTs (hybrid
mapping) while NONE keeps one DSP per PE. NONE is therefore also built with the hybrid flow forced;
that row is the like-for-like logic comparison with BRICK.

### Stretch goals (Project 1)

<!-- BEGIN:mp_stretch -->
| # | Goal | Status | Result |
| --- | --- | --- | --- |
| S1 | Bit Fusion-style wider lanes (model only) | done (model) | 2/2/2 at N_ARR = 8: 4,613 cycles with 8-bit lanes, 4,140 with 16-bit lanes (8 P2 pairs), 3,877 with 16 P2 pairs, which need 64 B/cycle of A+B stream bandwidth vs 16 |
| S2 | Bit-serial PE (weights walked bit by bit) | done (PE RTL + model) | Same flow as the other PEs (one PE with its drain path, hybrid flow as inside the accelerator): serial 125 LUT4 vs BRICK 908, NONE 259; N_ARR = 8 cycles serial / BRICK (model): 8/8/8 34,534 / 7,451, 2/2/2 11,320 / 4,613; PE LUT4 x cycles, BRICK / serial: 8/8/8 1.57x, 2/2/2 2.96x. Lower bound (-nodsp, PE alone, no drain path): 93 LUT4 |
| S3 | CIFAR-10 configuration search | done | 8/8/8 69.27% at 32,022 cycles, 4/4/4 66.10% at 21,084, 2/2/2 47.30% at 15,502 (N_ARR = 8, model); front: 2/2/2, 2/2/4, 4/2/2, 4/2/4, 4/2/8, 2/4/4, 2/4/8, 4/4/2, 4/4/4, 4/4/8, 8/8/4, 8/8/8; RTL bit-exact on 20/20 images (444), 20/20 images (222) |
<!-- END:mp_stretch -->

### Limitations (Project 1)

- The main results use one network, the small MNIST CNN; accuracy is the integer model's on the full
  test set, and RTL bit-exactness covers 100 images for each of 6 configurations. The CIFAR-10 search
  (stretch goal S3) reuses Project B's small CIFAR network, with RTL checks on 20 images for 2
  configurations; its 2-bit configurations lose much more accuracy than on MNIST.
- Fewer cycles are not proportionally more speed: BRICK's Fmax estimate is below NONE's, so the
  inferences-per-second gain is smaller than the cycle ratio (headline above).
- Stretch goal S1 is a cycle and bandwidth model only (no RTL), and S2's bit-serial PE was unit-tested
  and synthesised alone; its array cycles are modelled, not simulated.
- Cycle counts are accelerator cycles only (host im2col, pooling, repacking and bus transfers are
  not included), and every image reloads its weights.
- Lanes stay 8 bits wide per operand: lower precision shortens K but does not widen the array's
  operand bandwidth (see the Bit Fusion paragraph).
- Activations at 4 and 2 bits are unsigned with zero point 0 and use the full lane range (0..15,
  0..3); the weights do not: 4-bit weights are symmetric (-7..7) and 2-bit weights ternary (-1..1),
  against the -8..7 and -2..1 the signed lanes allow.
- Project B's published synthesis numbers are built from the `project-b-final` sources; Project 1's
  NONE rows are a separate build of the current RTL, because Yosys/ABC mapping changes with
  incidental source naming (DECISIONS.md, MP2).

## Reproduce on macOS

```
bash scripts/setup_macos.sh && make all
```

`make all` runs, in order: tool check, training (skipped when the checkpoint exists),
quantisation, lint, unit tests, GEMM tests and cross-simulator checks at N_ARR = 4, 8, 16,
whole-network runs, the model check, the sweep, the ablations, synthesis, waveforms and these
tables (`make results`). `make regress` is the quick regression run before every commit.
Project 1 adds `make mp-all` (QAT for the 27 configurations from committed checkpoints, unit tests,
random GEMMs, network runs, model check, synthesis and its tables), which `make all` runs last.
