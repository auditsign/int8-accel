# Progress: Project B (INT8 systolic-array CNN accelerator)

Source of truth for where the work stands. Plan: `PROJECT_B_PLAN.md`. Decisions: `DECISIONS.md`.

**Current phase:** 8 (synthesis)
**Next step:** syn/accel_wrap.v, Yosys+nextpnr ECP5 N=4,8,16 seeds 1-5, Yosys xc7; advisor before commit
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
- [ ] syn/accel_wrap.v, ECP5 (5 seeds) and xc7 for N=4,8,16
- [ ] derived GOPS, inf/s, GOPS per kLUT -> results/synth.json, results/synth_logs/

### Phase 9: Waveforms, diagrams, README
- [ ] scripts/vcd_to_png.py, make waves -> docs/wave_systolic.png, docs/wave_control.png
- [ ] README.md, scripts/make_results.py

### Phase 10: Stretch goals
- [ ] S1 hardware im2col + maxpool
- [ ] S2 double buffering
- [ ] S3 CIFAR-10
- [ ] S4 weight-stationary variant
- [ ] S5 comparison with Project A

### Phase 11: Final report
- [ ] make clean && make all
- [ ] RESULTS.md complete, resume bullets, push commands
- [ ] tag project-b-final
