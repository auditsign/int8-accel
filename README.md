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
| Project B regression, MP_IMPL = NONE | `make regress` on commit ac62c0e (project-1-final), 2026-12-14; uncommitted at run time: Makefile, scripts/mp_results.py, scripts/regress_record.py; RTL parameters at their defaults (MP_IMPL = 0, EN_HWIM2COL = 0, EN_DBUF = 0, DATAFLOW = 0): unit 6/6 checks, lint 16/16 runs clean, random GEMMs 50/50 + 50/50 + 50/50 bit-exact (N_ARR = 4, 8, 16) with cycles, MAC_ACTIVE and stalls identical to Project B's committed results in 50/50 + 50/50 + 50/50; network N_ARR = 8: 20/20 images, every layer bit-exact, 7,451 cycles per inference, per-layer PERF identical and predictions identical vs the committed results | PASS |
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
- There is no unseen validation set. QAT (`ml/mp/qat_mp.py`, `N_TRAIN = 55000`) trains on MNIST
  training images 0-54,999 and uses 55,000-59,999 for its extra-epoch rule. The base model is
  Project B's, which `ml/train.py` trained on all 60,000, so those images were seen in base training.
  Nothing was retrained.
- The held-out split only gates extra epochs: a configuration with a 2-bit layer that scores below 95%
  on it gets 3 more epochs, once. No configuration, front or reported accuracy is chosen on it (the
  fronts and every accuracy use the test set). S3 (CIFAR-10) does the same with training images
  45,000-49,999, held out from QAT (seen in base training: `ml/cifar.py` trains on all 50,000).

## Project 3: approximate multipliers with error-aware retraining

Project 3 (`APPROX_PLAN.md`) replaces the PE's exact INT8 multiplier with one of eight approximate
multipliers, chosen by the `AXM` parameter, and fine-tunes the network through each multiplier's error.
What the data supports, in short: on this FPGA the approximate multipliers buy little area against a
good exact soft multiplier and always cost speed, and error-aware fine-tuning adds accuracy beyond
ordinary fine-tuning only where the multiplier is poor. Against Yosys's Booth-mapped exact PE only
two of the eight are smaller, every approximate PE has a lower Fmax estimate, and in the realistic
accelerator flow (PE multipliers in LUTs, PPU multipliers on DSPs) none of the three approximate
accelerators built is smaller than exact. Most of the accuracy differences between the multipliers are within noise. The
headline below gives the numbers, and exact area controls (`EXACT_SM`, `TRUNC0`) separate the cost of
the approximation from the cost of the sign-magnitude wrapper around it.

This is consistent with the FPGA literature. Approximate multipliers designed for ASICs do not
translate proportionally into FPGA LUTs and carry chains, which is why FPGA-specific designs exist:
S. Ullah, S. S. Murthy and A. Kumar, "SMApproxLib: library of FPGA-based approximate multipliers",
DAC 2018; S. Ullah et al., "Area-optimized low-latency approximate multipliers for FPGA-based hardware
accelerators", DAC 2018. The multipliers here are the ASIC-style designs (truncation, Mitchell,
DRUM), mapped by Yosys. The FPGA-specific designs of those papers target 6-input LUTs and were not
built (ECP5 has 4-input LUTs).

`EXACT`, the default, is Project B's `p = a * b`, and with it Project B's simulation results and
cycle counts are unchanged: `make regress` checks a sample before every commit (logged in
`results/regress_log.jsonl`), and `make clean && make all` regenerates everything at the end. Only
the arithmetic is approximate. Each multiplier is defined by a 256 x 256 signed product table, and
the RTL matches the golden model built on that table bit for bit. Accuracy comes from the integer
golden model on the full MNIST test set. RTL bit-exactness covers the samples stated below. PE area
is given in two LUT flows: the plan's `synth_ecp5 -nodsp` (every multiplier in LUTs, no Booth pass)
and Project B's Booth soft-multiplier flow, which gives the smallest exact soft multiplier built
here. The accelerator is given in `-nodsp`, in the hybrid flow and, for EXACT, with DSPs. Fmax is a
nextpnr post-route estimate. There are no power numbers, and nothing ran on hardware.

<!-- BEGIN:ax_headline -->
- **PE area on ECP5 (one PE, nextpnr LUT4, the lower of the -nodsp and Booth flows):** against Yosys's Booth-mapped exact PE (259 LUT4), only TRUNC8 (212, -18.1%) and DRUM3 (248, -4.2%) are smaller; TRUNC4 (321), TRUNC6 (302), MITCHELL (335), DRUM4 (284), DRUM5 (323), DRUM_RC (481) are larger. Every approximate PE is slower: 48.9-84.3 MHz (median of 5 seeds) against EXACT's 118.1 (-nodsp) and 130.4 MHz (Booth). Against the wrapper-matched exact control EXACT_SM (348 LUT4, -nodsp) the cores save TRUNC8 39.1%, DRUM3 28.7%, DRUM4 18.4%, TRUNC6 13.2%, TRUNC4 7.8%, DRUM5 7.2%, MITCHELL 3.7%.
- **The sign-magnitude wrapper sets the speed:** the same wrapper around an exact multiply (EXACT_SM) runs at 67.5 MHz against EXACT's 118.1; its seed-1 critical path is 14.65 ns against 8.50 ns.
- **Accelerator N_ARR = 8, realistic hybrid flow (PPU multipliers on DSPs, PE multipliers in LUTs with the Booth pass):** EXACT 21,919 LUT4 at 66.8 MHz (8,959 inferences/s, accelerator cycles only). None of the 3 approximate builds is smaller: TRUNC8 1.04x LUT4 and 0.99x throughput, DRUM4 1.28x LUT4 and 0.84x throughput, DRUM_RC 2.05x LUT4 and 0.67x throughput. With every multiplier in LUTs (-nodsp), DRUM4 is 0.84x EXACT's LUT4 at 0.93x its throughput.
- **Accuracy after error-aware fine-tuning (integer model, 10,000 MNIST test images; EXACT fine-tuned the same way: 98.63%):** TRUNC4 98.69%, TRUNC6 98.64%, MITCHELL 98.65%, DRUM4 98.60%, DRUM5 98.61% are within noise of exact (paired McNemar p >= 0.11; one standard error is about 0.12 points, and differences under about 0.3 points are noise). TRUNC8 98.22% (-0.41 points, p = 9.8e-06); DRUM3 98.43% (-0.20 points, p = 0.021, not significant after a Bonferroni correction for the 7 comparisons) stay below it. EXACT itself ranges 98.50%-98.63% over seeds 0-2.
- **Error-aware fine-tuning helps only where the multiplier is poor:** against the control (EXACT's fine-tuned parameters under the same table, no training), TRUNC8 gains +0.99 points (p = 3.7e-12), +0.91 on average over seeds 0-2 (+0.86 to +0.99). TRUNC4 +0.05, TRUNC6 -0.02, MITCHELL +0.04, DRUM3 +0.05, DRUM4 -0.05, DRUM5 -0.01 (none significant; DRUM3 +0.16 on average over seeds). Their before -> after gains are fine-tuning itself: EXACT gains +0.18 points too.
- **DRUM_RC per layer (64 settings of k for conv1/conv2/fc):** test accuracy 3/3/3 98.28% (-0.31 points against 8/8/8's 98.59%), 4/3/8 98.52% (-0.07, noise). A hypothetical design with a fixed-k array per layer (the LUT cost proxy; not built) would cost 66.3% and 69.5% of all-exact. The run-time DRUM_RC PE that was built is 481 LUT4 at every k: 1.29x EXACT's -nodsp PE and 1.86x the Booth-mapped exact PE.
- **Bit-exact:** all 9 multipliers and 2 exact controls exhaustively against their product tables (65,536 pairs each, DRUM_RC at all 4 settings); 2,000/2,000 random GEMMs; 900/900 full-network inferences (100 per multiplier) and 500/500 for 5 DRUM_RC configurations with the host writing AXK before each layer, layer by layer against `ml/ax/int_ax.py`; int_ax with the EXACT table reproduces int_ref's logits on all 10,000 test images; Project B's regression at AXM = EXACT passed 23/23 runs; cycle counts equal Project B's.
<!-- END:ax_headline -->

![accuracy against PE LUTs](docs/ax/pareto.png)

### The multipliers

The full fixed-point specification, with hand-worked examples that the self-test checks, is in
`docs/ax/cores.md`. The Python model (`ml/ax/cores.py`) and the RTL (`rtl/ax/`) are both written
from it.

- **Sign-magnitude wrapper** (`rtl/ax/mul_sm.v`), shared by all eight approximate multipliers. It takes
  `|a|` and `|b|` (0..128), applies the unsigned core, and restores the sign `sign(a) XOR sign(b)`.
  A zero operand always gives 0, whatever the core. Everything outside the core is exact.
- **TRUNCt** (t = 4, 6, 8): the exact 8 x 8 partial-product array, with every bit in result columns
  below t dropped. A constant `C_t` is added back: the rounded expected value of the dropped bits
  for uniform, independent operands (12, 80 and 448).
- **MITCHELL**: logarithmic multiplication. With leading-one positions `k1`, `k2` and 7-bit mantissa
  fractions `x1`, `x2`, the product is `2^(k1+k2) (1 + x1 + x2)` if `x1 + x2 < 1` and
  `2^(k1+k2+1) (x1 + x2)` otherwise, truncated to an integer. It never overestimates.
- **DRUMk** (k = 3, 4, 5): each operand keeps the k bits from its leading one down, with the lowest
  of those bits forced to 1 (the unbiasing step). The two k-bit values are multiplied exactly, and the
  product is shifted left by the total number of dropped bits. Operands of k bits or fewer pass
  through exactly.
- **DRUM_RC**: one datapath whose k (8, 5, 4 or 3) is chosen at run time by `MODE[7:6]` (`AXK`),
  which is latched at START. Each operand is masked to DRUMk's conditioned value
  (`(x AND NOT(2^t - 1)) OR 2^t`), then one exact 8 x 8 multiplier forms the product. At k = 3, 4, 5
  it equals DRUM3, DRUM4, DRUM5, and at k = 8 it is exact. Every other `AXM` ignores these bits and
  reads them as 0.

### Approximate, yet bit-exact

Each multiplier is a pure function of its two INT8 operands, so a 256 x 256 table describes it
completely. The golden model `ml/ax/int_ax.py` replaces `int_ref`'s GEMM with a table GEMM
(`sum_k T[a_k, b_k]` in int64). Everything else (requantisation, clamping, pooling) is still
`int_ref`. With the `EXACT` table it reproduces `int_ref`'s logits on all 10,000 test images. The
accelerator computes the same sum: each PE adds its multiplier's product once per k-step. The array
has no valid signal and adds a product on every cycle of a tile, so the idle cycles (with zero operands)
must add exactly 0. This is why the wrapper's zero rule matters: without it, TRUNC's constant would add
`C_t` on every idle cycle. Cycle counts do not depend on the multiplier, and every RTL run checks
them against Project B's cycle model.

### Error-aware fine-tuning

`ml/ax/finetune.py` starts from Project B's model (its FP32 checkpoint with the activation scales of
its INT8 export) and fine-tunes with the multiplier in the loop. Project B's INT8 export is
post-training quantisation (QAT was not needed there), so fine-tuning starts from the PTQ parameters,
not from a QAT model as the plan says. EXACT's fine-tune is Project B's QAT recipe applied to them. In the forward pass, each conv and FC
computes the exact integer product sum of the fake-quantised operands plus an error term
`sum_k e(a_k, w_k)`, where `e = T - a * w`. The term is gathered through im2col and the error table on
integer tensors, then cast to float. The backward pass uses the exact product's gradient
(straight-through): the error term is detached. Each multiplier gets 2 epochs at learning rate 1e-4,
seed 0. If its held-out accuracy is still more than 1 point below EXACT's, it gets 2 more epochs,
once. EXACT is fine-tuned the same way, as the control for the extra training. The integer
parameters are then re-exported. Weights stay INT8, and biases and requantisation constants follow
the fine-tuned weights. Decisions use training images 55,000-59,999, held out from fine-tuning but
seen in base training (`ml/train.py` trains Project B's model on all 60,000). The test set is only measured.

<!-- BEGIN:ax_accuracy -->
| Multiplier | test before | test after | change (points) | control (EXACT fine-tuned, this table) | after minus control (points) | before, held out from fine-tuning (seen in base training) | after, held out from fine-tuning (seen in base training) | epochs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EXACT | 98.45% | 98.63% | +0.18 | - | - | 99.18% | 99.14% | 2 |
| TRUNC4 | 98.43% | 98.69% | +0.26 | 98.64% | +0.05 | 99.20% | 99.16% | 2 |
| TRUNC6 | 98.40% | 98.64% | +0.24 | 98.66% | -0.02 | 99.10% | 99.20% | 2 |
| TRUNC8 | 97.24% | 98.22% | +0.98 | 97.23% | +0.99 | 97.70% | 98.80% | 2 |
| MITCHELL | 98.40% | 98.65% | +0.25 | 98.61% | +0.04 | 99.14% | 99.22% | 2 |
| DRUM3 | 98.16% | 98.43% | +0.27 | 98.38% | +0.05 | 98.58% | 99.00% | 2 |
| DRUM4 | 98.43% | 98.60% | +0.17 | 98.65% | -0.05 | 99.02% | 99.24% | 2 |
| DRUM5 | 98.45% | 98.61% | +0.16 | 98.62% | -0.01 | 99.12% | 99.22% | 2 |
<!-- END:ax_accuracy -->

### Fine-tuning ablation

Fine-tuning helps every network, exact or not. The control is therefore EXACT's fine-tuned
parameters (same recipe and seed, no error term) evaluated under each multiplier's table with no
further training. "After minus control" is what the error term adds beyond fine-tuning itself. Each
multiplier's fine-tuned network is also compared image by image with EXACT fine-tuned, and with its
control, on the 10,000 test images (`scripts/ax_ablation.py`, `results/ax_ablation.json`).
EXACT, TRUNC8, DRUM3 and DRUM4 were fine-tuned again with seeds 1 and 2 (checkpoints in
`ml/checkpoints/ax/seeds/`).

<!-- BEGIN:ax_ablation -->
| Multiplier | test before (Project B params) | test after | control (EXACT fine-tuned, this table) | after minus control (points) | predictions differing from EXACT fine-tuned | wins / losses vs EXACT fine-tuned | McNemar p | wins / losses vs control | McNemar p vs control |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TRUNC4 | 98.43% | 98.69% | 98.64% | +0.05 | 11 | 8 / 2 | 0.109 | 7 / 2 | 0.180 |
| TRUNC6 | 98.40% | 98.64% | 98.66% | -0.02 | 26 | 12 / 11 | 1.000 | 10 / 12 | 0.832 |
| TRUNC8 | 97.24% | 98.22% | 97.23% | +0.99 | 98 | 22 / 63 | 9.8e-06 | 153 / 54 | 3.7e-12 |
| MITCHELL | 98.40% | 98.65% | 98.61% | +0.04 | 14 | 7 / 5 | 0.774 | 7 / 3 | 0.344 |
| DRUM3 | 98.16% | 98.43% | 98.38% | +0.05 | 74 | 24 / 44 | 0.021 | 43 / 38 | 0.657 |
| DRUM4 | 98.43% | 98.60% | 98.65% | -0.05 | 43 | 19 / 22 | 0.755 | 11 / 16 | 0.442 |
| DRUM5 | 98.45% | 98.61% | 98.62% | -0.01 | 20 | 8 / 10 | 0.815 | 5 / 6 | 1.000 |

EXACT fine-tuned: 98.63%. Wins / losses count the test images one network classifies correctly and the other does not; p is the exact two-sided McNemar test on those discordant pairs (binomial, `math.comb`). One standard error of an accuracy near 98.5% on 10,000 images is 0.12 points.

| Fine-tuned over seeds | seeds | test accuracy, mean | range | after minus control, mean (points) | range |
| --- | --- | --- | --- | --- | --- |
| EXACT | 0, 1, 2 | 98.58% | 98.50% .. 98.63% | - | - |
| TRUNC8 | 0, 1, 2 | 98.19% | 98.17% .. 98.22% | +0.91 | +0.86 .. +0.99 |
| DRUM3 | 0, 1, 2 | 98.42% | 98.40% .. 98.44% | +0.16 | +0.05 .. +0.24 |
| DRUM4 | 0, 1, 2 | 98.54% | 98.48% .. 98.60% | -0.03 | -0.09 .. +0.04 |

Start point: Project B's FP32 checkpoint (ml/checkpoints/mnist_fp32.pt) with its PTQ activation scales, i.e. Project B's INT8 PTQ export (QAT was not needed in Project B, DECISIONS.md P2); the plan says 'Start from Project B's INT8 QAT model'. The EXACT fine-tune is Project B's QAT recipe applied to that start point.
<!-- END:ax_ablation -->

Error metrics: MED is the mean absolute error, MRED the mean relative error (over pairs whose exact
product is non-zero), and NMED is MED / 128^2. The signed-product bias is the mean signed error;
over all signed pairs it is about 0 by sign symmetry, which hides each core's own bias. The
magnitude bias, mean(|T| - |ab|), and the signed MRE, mean((|T| - |ab|) / |ab|) over |ab| > 0, show
it. The first set is exhaustive over all 65,536 signed pairs. The MNIST set is weighted by the joint operand histogram of
every MAC of Project B's network on 1,000 training images (`results/ax_errors.json`).

<!-- BEGIN:ax_errors -->
| Multiplier | MED | MRED | NMED | max abs | signed-product bias (about 0 by symmetry) | magnitude bias | signed MRE | error rate | MNIST MED | MNIST MRED | MNIST signed-product bias | MNIST magnitude bias | MNIST signed MRE | MNIST error rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TRUNC4 | 7.76 | 1.22% | 0.047% | 37 | 0.00 | -0.34 | +0.46% | 89.8% | 3.95 | 3.95% | -0.06 | -0.42 | +1.63% | 46.9% |
| TRUNC6 | 41.15 | 8.90% | 0.251% | 241 | 0.00 | -0.87 | +6.92% | 97.3% | 21.05 | 32.76% | -0.81 | +2.77 | +29.88% | 51.3% |
| TRUNC8 | 191.24 | 60.22% | 1.167% | 1,089 | 0.01 | +59.76 | +57.36% | 99.2% | 119.25 | 232.45% | -7.22 | +74.83 | +230.26% | 52.1% |
| MITCHELL | 151.34 | 3.70% | 0.924% | 1,024 | 0.00 | -151.34 | -3.70% | 87.9% | 33.73 | 3.47% | -2.20 | -33.73 | -3.47% | 43.8% |
| DRUM3 | 478.68 | 12.29% | 2.922% | 9,216 | 0.14 | +76.35 | +4.43% | 97.8% | 137.44 | 12.51% | -13.41 | +4.37 | +5.73% | 49.5% |
| DRUM4 | 240.69 | 5.86% | 1.469% | 4,352 | 0.07 | +64.25 | +2.22% | 94.7% | 66.07 | 5.33% | -6.06 | +4.75 | +1.93% | 44.5% |
| DRUM5 | 120.56 | 2.67% | 0.736% | 2,112 | 0.03 | +52.17 | +1.25% | 85.7% | 30.43 | 2.12% | -1.97 | +7.57 | +0.87% | 36.0% |

Known limitation (TRUNC compensation): `C_t` is the expected value of the dropped bits for operands uniform over the unsigned core's range 0..255, but the sign-magnitude wrapper feeds magnitudes of at most 128 and applies the core only when both are non-zero. Over those operands the expected dropped value for TRUNC8 is 387.77, so the matching constant would be 388, not 448: magnitude bias +0.22 instead of +59.76, MED 179.98 instead of 191.24 (exhaustive). The other constants are close (TRUNC4 12 vs 12, TRUNC6 80 vs 81). TRUNC8 is kept as built; `results/ax_errors.json` (`trunc_compensation_signed`).
<!-- END:ax_errors -->

### Run-time configuration: DRUM_RC per layer

Each of the 64 per-layer settings (k for conv1, conv2 and fc) is fine-tuned for 1 epoch with its own
tables (cached). It gets a golden accuracy on the held-out images (seen in base training) and on the
test set. The cost proxy is the sum over layers of the layer's MACs times the `-nodsp` LUT4 count of
a PE with that layer's multiplier (EXACT for k = 8, DRUMk otherwise). It is hypothetical: it prices
each layer as a fixed-k array. The design built here, one run-time DRUM_RC PE, pays for its whole
datapath at every k, and its actual cost is given below the table. The front is computed on held-out
accuracy. Five configurations are run on the RTL, with the host writing `AXK` before each layer's
GEMMs. The first three are the lowest-cost front configurations within 0.5 points of 8/8/8's
held-out accuracy. If the front has fewer than three such points, the lowest-cost other
configurations within 0.5 points fill the remaining places. The last two are the most accurate
front configurations not yet picked, so the checked points spread along the front.

<!-- BEGIN:ax_rc -->
| k conv1/conv2/fc | accuracy held out from fine-tuning (seen in base training) | test acc | cost proxy (hypothetical: a fixed-k array per layer) | vs 8/8/8 (hypothetical) | RTL check |
| --- | --- | --- | --- | --- | --- |
| 3/3/3 | 98.84% | 98.28% | 47,631,872 | 66.3% | yes |
| 3/3/4 | 98.94% | 98.52% | 47,775,872 | 66.5% | yes |
| 3/3/5 | 99.04% | 98.54% | 47,931,872 | 66.7% | yes |
| 4/3/5 | 99.12% | 98.50% | 49,684,064 | 69.2% |  |
| 4/3/8 | 99.16% | 98.52% | 49,888,064 | 69.5% | yes |
| 5/3/8 | 99.22% | 98.52% | 51,786,272 | 72.1% | yes |

The cost proxy is hypothetical: it prices each layer as a fixed-k array. This design's actual cost: the run-time DRUM_RC PE is 481 LUT4, 1.29x EXACT's -nodsp PE (374) and 1.86x the Booth-mapped exact PE (259), at every k. Accelerator N_ARR = 8: 1.14x EXACT's LUT4 and 0.74x its throughput (-nodsp); 2.05x and 0.67x in the hybrid flow (same cycles, so throughput follows Fmax).
<!-- END:ax_rc -->

![DRUM_RC per-layer search](docs/ax/rc_search.png)

### Synthesis (Project 3)

Lattice LFE5U-85F, nextpnr post-route, median of 5 seeds. "PE" is one PE in a registered wrapper
(`syn/pe_wrap.v`). The plan's flow is `synth_ecp5 -nodsp`. Plain `-nodsp` runs no Booth pass, so
the "Booth flow" column repeats each PE with Project B's soft-multiplier flow, as a reference for the
smallest exact soft multiplier Yosys builds. These are separate builds of the current RTL; Project
B's and Project 1's published synthesis numbers come from their own tagged sources.

<!-- BEGIN:ax_synth -->
| Multiplier | PE LUT4 -nodsp | change vs EXACT | change vs EXACT_SM (wrapper-matched) | change vs TRUNC0 | FF | Fmax MHz | LUT4 Booth flow | Fmax MHz Booth flow | best flow LUT4 | best flow vs EXACT's best (259) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EXACT | 374 | - | - | - | 115 | 118.1 | 259 | 130.4 | 259 (Booth) | - |
| TRUNC4 | 321 | -14.2% | -7.8% | -3.9% | 115 | 72.2 | 321 | 73.5 | 321 (Booth) | +23.9% |
| TRUNC6 | 302 | -19.3% | -13.2% | -9.6% | 115 | 70.1 | 302 | 70.8 | 302 (Booth) | +16.6% |
| TRUNC8 | 212 | -43.3% | -39.1% | -36.5% | 115 | 84.3 | 213 | 83.9 | 212 (-nodsp) | -18.1% |
| MITCHELL | 335 | -10.4% | -3.7% | - | 115 | 62.8 | 335 | 63.7 | 335 (Booth) | +29.3% |
| DRUM3 | 248 | -33.7% | -28.7% | - | 115 | 64.1 | 258 | 60.5 | 248 (-nodsp) | -4.2% |
| DRUM4 | 284 | -24.1% | -18.4% | - | 115 | 62.6 | 332 | 54.9 | 284 (-nodsp) | +9.7% |
| DRUM5 | 323 | -13.6% | -7.2% | - | 115 | 61.3 | 332 | 56.0 | 323 (-nodsp) | +24.7% |
| DRUM_RC | 481 | +28.6% | +38.2% | - | 117 | 48.9 | 593 | 49.9 | 481 (-nodsp) | +85.7% |
| EXACT_SM | 348 | -7.0% | - | - | 115 | 67.5 | 370 | 71.4 | 348 (-nodsp) | +34.4% |
| TRUNC0 | 334 | -10.7% | -4.0% | - | 115 | 72.2 | 334 | 71.4 | 334 (Booth) | +29.0% |

EXACT_SM and TRUNC0 are exact area controls (equal to EXACT on all 65,536 pairs): the approximate cores' sign-magnitude wrapper around an exact unsigned multiply, and TRUNC's partial-product array with nothing dropped. Best flow: the lower LUT4 of the two flows for each design.

EXACT PE with DSPs allowed: 69 LUT4 + 1 MULT18X18D, 144.8 MHz.

| Seed-1 critical path, -nodsp | delay ns | logic ns | routing ns | logic cells | carry cells | Fmax MHz (median) |
| --- | --- | --- | --- | --- | --- | --- |
| EXACT | 8.50 | 2.58 | 5.93 | 7 | 7 | 118.1 |
| EXACT_SM | 14.65 | 6.16 | 8.49 | 18 | 17 | 67.5 |
| TRUNC4 | 13.84 | 5.32 | 8.52 | 17 | 12 | 72.2 |
| DRUM4 | 14.51 | 5.80 | 8.70 | 17 | 16 | 62.6 |

The sign-magnitude wrapper limits the approximate PEs' Fmax: the same wrapper around an exact multiply (EXACT_SM) already drops the PE from 118.1 to 67.5 MHz, its seed-1 critical path growing from 8.50 ns (7 carry cells) to 14.65 ns (17), within the approximate PEs' range (TRUNC8 11.47 ns to MITCHELL 16.12 ns). EXACT_SM differs from EXACT only by the wrapper, whose operand negations and product negation put carry chains in series with the multiplier.

| Accelerator N_ARR = 8 | flow | LUT4 | LUT4 vs EXACT (same flow) | FF | DSP | EBR | Fmax MHz | inferences/s at median Fmax | throughput vs EXACT (same flow) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EXACT | hybrid | 21,919 | - | 7,104 | 16 | 25 | 66.8 | 8,959 | - |
| TRUNC8 | hybrid | 22,714 | 1.04x | 7,104 | 16 | 25 | 65.9 | 8,848 | 0.99x |
| DRUM4 | hybrid | 28,037 | 1.28x | 7,104 | 16 | 25 | 56.2 | 7,548 | 0.84x |
| DRUM_RC | hybrid | 44,828 | 2.05x | 7,108 | 16 | 25 | 44.8 | 6,007 | 0.67x |
| EXACT | -nodsp | 44,707 | - | 7,104 | 0 | 25 | 60.6 | 8,136 | - |
| DRUM4 | -nodsp | 37,397 | 0.84x | 7,104 | 0 | 25 | 56.2 | 7,542 | 0.93x |
| DRUM_RC | -nodsp | 50,865 | 1.14x | 7,108 | 0 | 25 | 44.8 | 6,013 | 0.74x |
| EXACT | DSPs | 13,164 | - | 7,104 | 85 | 25 | 67.4 | 9,047 | - |

Flows: hybrid = the PPU's multipliers on DSPs and the PE multipliers in LUTs with the Yosys Booth pass (`syn/ecp5_hybrid.ys`, Project 1's realistic flow); -nodsp = every multiplier in LUTs; DSPs = `synth_ecp5` with DSPs allowed (the PE multipliers on DSPs too). Every row: commit 321eb5a (run_synth.AX_SRC). Inferences/s = median Fmax / 7,451 cycles per MNIST inference (N_ARR = 8, the same for every multiplier, `results/ax_net.json`): accelerator cycles only, host im2col, pooling, repacking and bus transfers not included.
<!-- END:ax_synth -->

### Verification ladder (Project 3)

<!-- BEGIN:ax_verification -->
| Level | What | Result |
| --- | --- | --- |
| Error model | ml/ax/cores.py tables vs an independent per-pair model, the spec's hand-worked examples | 12 tables, 0 mismatches; 16/16 examples |
| Golden model | ml/ax/int_ax.py with the EXACT table vs ml/int_ref.py, logits on the MNIST test set | identical on 10,000 images |
| Unit | pe_mul for every AXM on all 65,536 signed pairs (DRUM_RC at 4 AXK; EXACT_SM and TRUNC0 against EXACT's table), Icarus | 14/14 exhaustive runs with 0 mismatches (65,536 pairs each), 57/57 lint runs clean, 3/3 guards stop elaboration |
| Random GEMMs | C vs int_ax bit for bit, PERF counters vs Project B's cycle model | 2,000/2,000 bit-exact, 2,000/2,000 cycle-exact (N_ARR = 8: 9 multipliers x 200; DRUM4 N_ARR = 4: 50, DRUM4 N_ARR = 16: 50, DRUM_RC N_ARR = 4: 50, DRUM_RC N_ARR = 16: 50) |
| Directed | MODE read-back (AXK bits), AXK latched at START, ignored by fixed multipliers | 13/13 pass |
| Cross-simulator | Icarus vs Verilator, C and PERF | 90/90 identical |
| Network | 100 test images per multiplier, fine-tuned parameters, A / C / pooled per layer vs int_ax | 900/900 inferences bit-exact |
| DRUM_RC per layer | the 5 RTL points (3/3/3, 3/3/4, 3/3/5, 5/3/8, 4/3/8), AXK written per layer, 100 images each | 500/500 bit-exact |
| Project B regression | every `make regress` run at AXM = EXACT since Project 3 began (before its commits): unit, lint, 50 GEMMs at N_ARR = 4, 8, 16, 20 network images, against Project B's committed results (`results/regress_log.jsonl`) | 23/23 runs PASS, results and cycle counts identical |
<!-- END:ax_verification -->

### Stretch goals (Project 3)

- **S1** applies DRUM3 to one place at a time: a whole layer, or the first or last half of a
  layer's output channels. It uses Project B's parameters with no fine-tuning, in the golden model
  only. Per-column multipliers are not built in RTL.
- **S2** replaces the low `AX_LOA` bits of every PE's accumulator adder with a lower-part-OR adder
  (`rtl/pe.v`, `ml/ax/loa.py`). The low bits are ORed, the carry into the upper part is guessed from
  the top low bits, and the upper part adds exactly. Adding a zero product changes nothing, so the
  array's idle cycles stay neutral. The parameter defaults to 0, Project B's exact adder.
- **S3** runs Project B's CIFAR-10 network with DRUM4 and with the cheapest MNIST DRUM_RC pick, mapped
  by layer role (conv1 = k1, conv2 = conv3 = k2, fc = k3). It applies the same fine-tuning recipe, then
  checks 20 test images per configuration on the RTL.

<!-- BEGIN:ax_stretch -->
| Goal | Status | Result |
| --- | --- | --- |
| S1 layer sensitivity map | done | DRUM3 in one place (Project B parameters, no fine-tuning), change vs EXACT 98.45%: largest drop conv1 first half -0.17 points, largest gain conv1 last half +0.05; DRUM3 in every layer 98.16%. The largest single-place change is 17 of 10,000 test images (`docs/ax/sensitivity.png`) |
| S2 approximate accumulation (LOA) | done | Test accuracy by AX_LOA (low accumulator bits ORed), EXACT: 0 98.63%, 2 98.64%, 4 98.64%, 6 98.58%, 8 98.57%, 10 97.97%, 12 84.01%; DRUM4: 0 98.60%, 2 98.61%, 4 98.57%, 6 98.55%, 8 98.52%, 10 97.97%, 12 87.43%. RTL at AX_LOA = 8 (the largest within 0.5 points of exact for EXACT): EXACT 50/50 GEMMs and 20/20 inferences bit-exact, DRUM4 50/50 GEMMs and 20/20 inferences bit-exact. PE alone, -nodsp, AX_LOA = 0 -> 8: EXACT 374 -> 367 LUT4, 118.1 -> 119.1 MHz; DRUM4 284 -> 253 LUT4, 62.6 -> 63.7 MHz. Only EXACT's 7-LUT saving is attributed to the LOA; DRUM4's 31 LUTs, with the same accumulator, include synthesis variation |
| S3 CIFAR-10 | done | Project B's CIFAR-10 CNN, EXACT 67.72% with Project B's parameters and 69.14% after the same fine-tuning (the control; PE 374 LUT4, RTL 20/20 bit-exact); before -> after fine-tuning: DRUM4 63.35% -> 68.38%, PE 284 LUT4 -nodsp, LUT cost proxy against EXACT's -nodsp PE 75.9% (best flow against the Booth-mapped exact PE: 284 vs 259 LUT4, 1.10x), RTL 20/20 bit-exact; DRUM_RC 46.92% -> 65.00%, PE 481 LUT4 -nodsp (the run-time PE that was built), hypothetical cost proxy of a fixed-k array per layer 66.3%, RTL 20/20 bit-exact (DRUM_RC k = 3/3/3/3, the MNIST pick 3/3/3 mapped by layer role). The float training proxy agrees with the integer model on 89.3% of EXACT predictions (1,000 test images) |
<!-- END:ax_stretch -->

### Limitations (Project 3)

- LUTs are the cost proxy. There are no power or energy numbers. ASIC power would come from
  Project C, if it runs these PEs.
- Area savings are small or absent against a good exact baseline. With DSPs allowed, the exact
  multiplier fits in one MULT18X18D, and the exact PE needs fewer LUTs than any approximate PE. In
  LUTs, the savings depend on the baseline: against plain `-nodsp` EXACT, every fixed approximate
  multiplier is smaller, but that baseline is weak (the wrapper-matched control `EXACT_SM` is smaller
  than it too). Against the Booth-mapped exact PE only two are smaller, and in the hybrid accelerator
  flow none of the three approximate builds is (synthesis tables). The other approximate multipliers
  were not built as accelerators in the hybrid flow.
- The sign-magnitude wrapper (two operand negations, one result negation, the zero rule) costs area
  against the Booth exact PE and sets most of the Fmax loss: `EXACT_SM`, the wrapper around an exact
  multiply, is already much slower than EXACT, with a longer carry-chain critical path (synthesis
  table, seed-1 critical paths). Every approximate PE has a lower Fmax estimate than EXACT. No
  pipelining was added, to keep Project B's 2-stage PE timing.
- Only ASIC-style multipliers were built. FPGA-specific approximate multipliers (Ullah et al., DAC
  2018, cited above) were not tried.
- DRUM_RC is larger and slower than EXACT. Its masking logic and exact 8 x 8 multiplier come on top of
  the wrapper. The plan's risk table expected this, and the fallback is to report it.
- One small network (the MNIST CNN). Its accuracy is robust to multiplier error, so most accuracy
  differences between multipliers are within noise: differences under about 0.3 points should not be
  read as real (the ablation gives the standard error, the McNemar tests and EXACT's range over 3
  seeds). Error-aware fine-tuning beat the control clearly only for TRUNC8; for the other multipliers
  the before -> after gain is mostly what fine-tuning gives any network, EXACT included.
- Seeds 1 and 2 were run only for EXACT, TRUNC8, DRUM3 and DRUM4; the other rows are seed 0.
- RTL bit-exactness covers 100 test images per multiplier and per DRUM_RC pick, plus the random
  GEMMs. Accuracy on the full test set comes from the golden model, which the RTL matches on
  those samples.
- The DRUM_RC cost proxy is hypothetical: it prices each layer at a fixed-k array. The design that
  was built, one run-time DRUM_RC PE switched per layer by a register write, pays for its whole
  datapath at every k and is larger and slower than EXACT (its synthesis rows). The per-layer search
  therefore shows which k each layer tolerates, not a saving of this design.
- There is no unseen validation set. Fine-tuning trains on MNIST training images 0-54,999 and decides
  on 55,000-59,999, but Project B's base model was trained on all 60,000, so those 5,000 images are
  held out from fine-tuning only. Nothing was retrained to fix this. Selections made on them (the
  extra-epoch rule, the DRUM_RC front and picks) may be optimistic. Test accuracy is reported for
  every comparison.
<!-- BEGIN:ax_noise -->
- Synthesis noise: the same EXACT accelerator (N_ARR = 8, DSPs allowed) measures 13,328 / 13,249 / 13,164 LUT4 and 65.8 / 68.0 / 67.4 MHz across Projects B, 1 and 3 (each built from its own sources; spread 1.2% in LUT4 and 3.4% in Fmax), so differences of a few percent in LUTs or Fmax are within synthesis noise.
<!-- END:ax_noise -->
- Fine-tuning ran on the Apple MPS backend, which is not bit-reproducible. The fine-tuned
  checkpoints are committed in `ml/checkpoints/ax/`, and `make all` re-exports from them.

## Reproduce on macOS

```
bash scripts/setup_macos.sh && make all
```

`make all` runs, in order: tool check, training (skipped when the checkpoint exists),
quantisation, lint, unit tests, GEMM tests and cross-simulator checks at N_ARR = 4, 8, 16,
whole-network runs, the model check, the sweep, the ablations, synthesis, waveforms and these
tables (`make results`). `make regress` is the quick regression run before every commit.
Project 1 adds `make mp-all` (QAT for the 27 configurations from committed checkpoints, unit tests,
random GEMMs, network runs, model check, synthesis and its tables), which `make all` runs after
Project B's targets. Project 3 adds `make ax-all`, which `make all` runs last. It covers the cores'
self-test and error metrics, the exhaustive multiplier tests, fine-tuning (re-exported from the committed
checkpoints in `ml/checkpoints/ax/`), random GEMMs, network runs, synthesis, the DRUM_RC search
(cached checkpoints in `ml/checkpoints/ax/rc/`), the stretch goals and its tables.
