# Progress: Project B (INT8 systolic-array CNN accelerator)

Source of truth for where the work stands. Plan: `PROJECT_B_PLAN.md`. Decisions: `DECISIONS.md`.

**Current phase:** 8 (synthesis)
**Next step:** none. Project B is complete (tag project-b-final). Next session: the project named in its kickoff prompt (Project 1: MIXPREC_PLAN.md), extending through MP_IMPL with Project B defaults unchanged (make regress).
**Open issues:** none

## Environment
- Intel Mac x86_64, 16 cores; Python 3.12.16, torch 2.2.2, torchvision 0.17.2, numpy 1.26.4
- Yosys 0.71+211, nextpnr-0.11.1-146, Icarus 14.0 (devel), Verilator 5.055 devel (OSS CAD Suite linked from ../riscv-pipeline)

## Regression
`make regress` (unit + lint + gemm COUNT=50 for N=4,8,16 vs committed results) plus the previous phase's acceptance before every commit.

## Checklist

### Phase 0: Bootstrap
- [x] `bash scripts/setup_macos.sh`
- [x] `git init`
- [x] layout from section 3, Makefile with every section 5 target (stubs exit 1)
- [x] PROGRESS.md, DECISIONS.md
- [x] acceptance: `make check-tools`, torch import

### Phase 1: FP32 model
- [x] ml/model.py, ml/train.py (seeded, MPS/CPU, results/train_mnist.json)
- [x] checkpoint ml/checkpoints/mnist_fp32.pt (shared 98.29% + fallback fine-tune -> 98.63%)
- [x] acceptance: test accuracy >= 98.5% (98.63%)

### Phase 2: Quantisation and integer reference
- [x] ml/quantize.py (calibration, per-channel scales, b_q, m/sh with asserts)
- [x] ml/int_ref.py (gemm, requant, layer_params, run_network; int64)
- [x] evaluate on 10,000 images: FP32 98.63, INT8 98.45, fake-quant agreement 99.55%
- [x] QAT if drop > 0.5 points (not needed, drop 0.18; ml/qat.py written for Phase 7)
- [x] ml/export.py -> build/export/mnist_int8.npz, results/quant_mnist.json
- [x] requant self-test, 102,584 vectors + extremes (ml/test_requant.py)
- [x] acceptance: INT8 within 0.5 points of FP32; self-test passes (make quant)

### Phase 3: RTL building blocks
- [x] pe_mul.v, pe.v, ppu.v, sram_sp.v, buffers.v, accel_defines.vh
- [x] unit TBs: pe_mul exhaustive, PE 10,000 seqs + wrap (237 wrap) + overflow bound per layer, PPU 102,588 INT8 + 20,000 RAW vectors (PPU_STAGES 2 and 3), SRAM 20,064 ops
- [x] acceptance: make unit, make lint clean

### Phase 4: Systolic GEMM engine, controller, registers
- [x] systolic_array.v, controller.v, regs.v, accel_top.v (+ feed_a.v, feed_b.v, c_writer.v)
- [x] tb/verilator/sim_main.cpp, tb/tb_top.sv, host/driver.py, scripts/compare.py, scripts/test_regs.py
- [x] scripts/gen_gemm_tests.py, scripts/run_gemm_tests.py
- [x] acceptance: make gemm COUNT=300 for N=4,8,16 (300/300 each); make xcheck 20/20 each; lint clean

### Phase 5: Whole-network inference
- [x] host/im2col.py, host/tiling.py, host/run_network.py (+ scripts/test_tiling.py forced splits, all sizes)
- [x] layer-by-layer bit-exact (A, C, pooled per layer)
- [x] make net N_ARR=8 IMAGES=200 -> results/net_N8.json; N=4,16 IMAGES=50
- [x] acceptance: 200/200 N8, 50/50 N4 and N16 (cycles/inference: N4 21585, N8 7451, N16 3830)

### Phase 6: Analytical model
- [x] model/cycle_model.py (closed form, bytes, utilisation)
- [x] make model-check -> results/model_check.json
- [x] acceptance: max error 0.000% (exact) incl. PPU_STAGES=2

### Phase 7: Sweep and ablations
- [x] make sweep (N=4,8,16, N=32 model-only) -> results/sweep.json
- [x] ml/ablate.py: FP32, INT8 PTQ, INT8 QAT, INT4 PTQ/QAT, pruning 50/75/90 -> results/ablation.json

### Phase 8: Synthesis
- [x] syn/accel_wrap.v, ECP5 (5 seeds) and xc7 for N=4,8,16 (N16: syn/ecp5_hybrid.ys, PE multipliers in LUTs with booth, PPU on DSP)
- [x] derived GOPS, inf/s, GOPS per kLUT -> results/synth.json, results/synth_logs/
- [x] acceptance: all three sizes have results (median Fmax N4 72.81, N8 68.68, N16 60.47 MHz; LUT4 6,015 / 13,211 / 67,911)

### Phase 9: Waveforms, diagrams, README
- [x] scripts/vcd_to_png.py, make waves -> docs/wave_systolic.png (94 KB), docs/wave_control.png (75 KB)
- [x] README.md (3 Mermaid diagrams, dataflow, quantisation, verification ladder, limitations, reproduce), RESULTS.md, scripts/make_results.py (17 generated blocks, idempotent)

### Phase 10: Stretch goals
- [x] S1 hardware im2col + maxpool (EN_HWIM2COL; make stretch-s1: N4 10, N8 50, N16 10 images bit-exact, model exact; bus words 7756 -> 3669; N8 accel cycles 7451 -> 9443, end-to-end 15207 -> 13112)
- [x] S2 double buffering (EN_DBUF; make stretch-s2: 100 GEMMs/size + MNIST bit-exact and model exact; MNIST cycles N4 21585 -> 18858, N8 7451 -> 6316, N16 3830 -> 2951)
- [x] S3 CIFAR-10 (make stretch-s3: FP32 70.38%, INT8 67.72%; RTL N8 20/20 bit-exact, 32022 cycles/inference, utilisation 64.4%, model exact)
- [x] S4 weight-stationary variant (DATAFLOW; make stretch-s4: 63/103/63 GEMMs bit-exact and model exact incl. M > 1024; MNIST N8 20/20, OS 7451 vs WS 8137 cycles; ECP5 N8 LUT4 13211 vs 12133, EBR 25 vs 41, Fmax 68.68 vs 67.95 MHz)
- [x] S5 comparison with Project A (make stretch-s5, read-only: N8 vs RV32IM 270x fewer cycles, 419x faster at each median Fmax, 205x with bus; vs RV32IM+xqdot+acc 110x)

### Phase 11: Final report
- [x] make clean && make all from scratch: every target passes (second run; the first failed only at waves, fixed, see DECISIONS)
- [x] RESULTS.md complete (headline table per size, accuracy, per layer N8, model error, verification, stretch S1-S5, toolchain, limitations), resume bullets, push commands
- [x] tag project-b-final
- [x] Post-tag polish (docs: S5 vs fastest CPU, wording): S5 adds pipe_xqa_s1 (N8 84x faster, 41x with bus), "same architecture, separately trained weights", resume bullet 1 "cycle-exact"
- [x] Post-tag: results rounded half up instead of truncated (scripts/fmt.py, scripts/summaries.py); docs diff only last-digit changes; JSON unchanged, no simulation re-run
