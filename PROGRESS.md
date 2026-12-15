# Progress

Source of truth for where the work stands. Decisions: `DECISIONS.md`. One section per project.

**Active project:** Project 3, approximate multipliers with error-aware retraining (`APPROX_PLAN.md`)
**Current phase:** Project 3 post-tag review (9 items from the owner, new commits after project-3-final; the tag is not moved). All 9 items committed (item 7 finished after a power-loss interruption)
**Next step:** the owner pushes (git push origin main; git push origin --tags); then Project 4 (VIT_PLAN.md) in a new session. Final report given (changed numbers old -> new, McNemar, EXACT_SM / TRUNC0, hybrid accelerator, contradictions, push commands)
**Open issues:** none

## Project 3: approximate multipliers (APPROX_PLAN.md)

Regression before every commit from AX2 on: `make regress` (Project B unit, lint, gemm COUNT=50 for N = 4, 8, 16, net N_ARR=8 IMAGES=20) with AXM=EXACT (and MP_IMPL=NONE), results and cycle counts identical to Project B's committed results; plus `make mp-unit` (Project 1 is complete).

### AX0: Start
- [x] project-b-final exists (also project-1-final); AX0-AX9 checklist; stub ax-* Makefile targets (exit 1 until implemented); `make regress` refuses AXM other than EXACT
- [x] acceptance: make regress PASS (identical to committed results, results/regress_log.jsonl)

### AX1: Python models and error characterisation
- [x] ml/ax/cores.py (section 2.2), docs/ax/cores.md (fixed-point steps, hand-worked examples table, choices)
- [x] self-test (ml/ax/test_cores.py): 12 tables (8 fixed + DRUM_RC at 4 k) vs an independent per-pair implementation, 0 mismatches on 65,536 pairs each; 15/15 hand-worked examples; properties
- [x] error metrics (MED, MRED, NMED, max |error|, bias, error rate): exhaustive over 65,536 signed pairs, weighted by the MNIST operand histogram (Project B network, 1,000 training images, 192,064,000 MACs, 47.2% zero activations), per layer, plus the unsigned core alone
- [x] acceptance: make ax-errors PASS, results/ax_errors.json covers every multiplier

### AX2: RTL multipliers and exhaustive unit tests
- [x] rtl/ax/mul_trunc.v, mul_mitchell.v, mul_drum.v, mul_drum_rc.v, mul_sm.v (sign-magnitude wrapper, zero rule); AXM (integer code 0..8) in pe_mul / pe / systolic_array / controller / regs / accel_top; AXK in regs.v (MODE[7:6], DRUM_RC only), latched at START in the controller; 3 elaboration guards
- [x] tb/unit/tb_pe_mul_ax.sv: every variant vs its exported table on 65,536 pairs, DRUM_RC at 4 k settings (12/12, 0 mismatches); 53/53 lint runs clean; 3/3 negative lints (scripts/ax_unit.py, results/ax_unit.json)
- [x] acceptance: make ax-unit PASS, make regress PASS (identical), make mp-unit PASS, make waves unchanged; Project 1 synthesis now reads its frozen sources (P1_SRC 4670de7); full mp-gemm reproduces results/mp_gemm*.json exactly (mp-synth re-run: see AX3)

### AX3: Accuracy before and after fine-tuning
- [x] ml/ax/int_ax.py (table GEMM through int_ref.run_layer's new gemm_fn hook); EXACT cross-check: logits equal int_ref on all 10,000 test images
- [x] golden accuracy per multiplier with Project B's parameters; error-aware fine-tuning (ml/ax/finetune.py, 2 epochs each, MPS, no multiplier needed the extra epochs; EXACT fine-tuned as the control); checkpoints committed in ml/checkpoints/ax/; re-export to build/ax/export/<name>.npz; a cached rerun reproduces every number
- [x] acceptance: make ax-train PASS, results/ax_accuracy.json before and after for every multiplier (DRUM_RC: one k for every layer is EXACT/DRUM5/DRUM4/DRUM3; per layer in AX5); make regress PASS (identical), make mp-unit PASS
- [x] AX2 follow-up: full mp-synth from P1_SRC reproduces results/mp_synth.json exactly (Yosys stats and every nextpnr result); only timing lines of the nextpnr logs differed, logs restored

### AX4: RTL GEMMs and full network
- [x] host/driver.py axm/axk (MODE[7:6], ax_params); scripts/gen_gemm_tests.py make_test_ax / expected_ax (int_ax tables); host/run_network.py axm / per-layer axks; tb/tb_top.sv AXM parameter; host/tiling.split_gemm keeps axk
- [x] 200 random GEMMs per multiplier at N_ARR = 8 (Icarus cross-check of 10 each, directed MODE / AXK test); 50 at N = 4 and 16 for DRUM4 and DRUM_RC: 2,000/2,000 bit-exact vs int_ax and cycle-exact vs Project B's cycle model; 90/90 Icarus == Verilator; 13/13 directed (scripts/ax_gemm.py, results/ax_gemm.json)
- [x] full network, 100 images per multiplier with its fine-tuned parameters (DRUM_RC: AXK 10, DRUM4's parameters), layer by layer vs int_ax: 900/900 bit-exact, cycles = Project B's net_N8 (scripts/ax_net.py, results/ax_net.json)
- [x] acceptance: everything bit-exact; make regress PASS (identical), make mp-unit PASS; advisor consulted before commit

### AX5: Per-layer configuration with DRUM_RC
- [x] 64-configuration search (ml/ax/rc_search.py: 1 epoch each from Project B's model, MPS, checkpoints ml/checkpoints/ax/rc/; golden val and test accuracy; cost proxy from AX6's -nodsp PE LUT4, PE synthesis run first) -> results/ax_rc_search.json; front (validation accuracy): 333, 334, 335, 435, 438, 538
- [x] RTL check of the 3 picks (333, 334, 335: lowest-cost front points within 0.5 points of 888's validation accuracy), 100 images each, host writes AXK per layer: 300/300 bit-exact, cycles = Project B (results/ax_net.json rc_points)
- [x] acceptance: 64/64 recorded, 300/300 inferences bit-exact; make regress PASS (identical), make mp-unit PASS

### AX6: Synthesis
- [x] PE alone (syn/pe_wrap.v) for all 9 multipliers, synth_ecp5 -nodsp (headline) and the Booth soft-multiplier flow (reference), EXACT with DSPs; nextpnr seeds 1-5, all placed
- [x] accelerator N_ARR = 8: EXACT, DRUM4, DRUM_RC with -nodsp; EXACT with DSPs -> results/ax_synth.json, logs results/synth_logs/ax/ (all 4 placed on 5/5 seeds)
- [x] acceptance: every cell has a value (no documented gaps needed); make regress PASS (identical), make mp-unit PASS

### AX7: Plots, README and results
- [x] docs/ax/pareto.png, docs/ax/rc_search.png (scripts/ax_results.py); README Project 3 section (cores with formulas, wrapper, approximate yet bit-exact, fine-tuning, search, synthesis, verification, stretch, limitations); RESULTS.md Project 3 section with 3 resume bullets and push notes; make_results fills the ax_* blocks; make all runs ax-all last
- [x] acceptance: make ax-results / make results PASS (52 blocks; earlier projects' blocks unchanged), every number from results/ax_*.json via scripts/fmt.py; make regress PASS, make mp-unit PASS

### AX8: Stretch goals (3 h each, skip any that fails twice)
- [x] S1 layer sensitivity map (scripts/ax_stretch_s1.py, docs/ax/sensitivity.png, results/ax_stretch_s1.json): DRUM3 per layer / per half of a layer's columns, golden model, Project B parameters; largest single-place change 17 of 10,000 images
- [x] S2 approximate accumulation (LOA): AX_LOA parameter (pe, systolic_array, accel_top guards, tb_top, wrappers; default 0 = Project B), golden ml/ax/loa.py, host/run_network loa reference; sweep 0..12, RTL at AX_LOA = 8 for EXACT and DRUM4 (50/50 GEMMs, 20/20 inferences bit-exact each), 20/20 lints, 3/3 guards, PE synthesis -> results/ax_stretch_s2.json. ax_synth now builds from the AX6 commit's sources (run_synth.AX_SRC), PE part reproduced exactly
- [x] S3 CIFAR-10 (ml/ax/cifar_ax.py): EXACT control, DRUM4, DRUM_RC (MNIST pick 3/3/3 -> k 3/3/3/3) fine-tuned (ml/checkpoints/ax/cifar_*.pt), 20/20 RTL bit-exact each, cycles = Project B S3 -> results/ax_stretch_s3.json
- [x] regress PASS, mp-unit PASS, ax-unit PASS (results unchanged) with the AX_LOA RTL

### AX9: Final
- [x] make clean && make all from scratch (every project's targets, 3 h 3 min): all PASS; every results/*.json number identical. Two non-numeric fields regenerated and committed: results/synth.json's dsp_fallback wording (script text changed in 598e5b7, after the last full build) and results/ax_stretch_s3.json trained_this_run (checkpoints cached); synthesis logs differed only in run times (restored)
- [x] make regress PASS, make mp-unit PASS; commit `ax phase 9: final`; tag project-3-final

### Post-tag review (after project-3-final, owner's 9 items; commit after each)
- [x] 1 error metrics: magnitude bias, signed MRE (exhaustive values match the review exactly); TRUNC compensation limitation (388 / +0.22 / 179.98 confirmed; TRUNC6 would be 81) - b773148
- [x] 2 exact area controls EXACT_SM (AXM 9), TRUNC0 (AXM 10): RTL + exhaustive (14/14) + lint (57/57) - 321eb5a; PE synthesis, best flow, critical paths; AX_SRC -> 321eb5a (LUT4 identical, 4 Fmax medians moved by naming noise) - 7dbf41f
- [x] 3 accelerator N8 hybrid flow for EXACT, DRUM4, TRUNC8, DRUM_RC + all rows rebuilt from 321eb5a; inferences/s per row - 727e8e2
- [x] 4 fine-tuning ablation: control, McNemar, seeds 0-2 (scripts/ax_ablation.py, make ax-ablation) - 186e7c9
- [x] 5 held-out split relabelled (seen in base training), limitations in Projects 1 and 3, match claim removed - 6487b35
- [x] 6 DRUM_RC proxy labelled hypothetical, actual cost, RTL checks for 4/3/8 and 5/3/8 (500/500) - f92f33a
- [x] 7 noise notes: S2 attributes only EXACT's 374 -> 367 to the LOA; generated cross-project EXACT DSP accelerator line (13,328 / 13,249 / 13,164 LUT4, 65.8 / 68.0 / 67.4 MHz)
- [x] 8 write-up rewrite: headline, README intro (Ullah et al. DAC 2018 x2), Limitations, resume bullets, S3 proxy label, pareto plot (best flow + control), verification rows (int_ax EXACT == int_ref; Project B regression runs)
- [x] 9 housekeeping: revisions block already bounded by tags (no script change); one "Repository" note replaces the 3 push sections; make results
- [x] follow-ups: Project 1 split relabelled held out from QAT + Limitations line (64ec37b); S3 DRUM4 proxy labelled vs EXACT -nodsp + best-flow 1.10x (5372685); resume bullet 3 TRUNC8 gap to exact (this commit)

## Project 1: mixed-precision PE (MIXPREC_PLAN.md)

Regression before every commit from MP2 on: `make regress` (Project B unit, lint, gemm COUNT=50 for N = 4, 8, 16, net N_ARR=8 IMAGES=20) with MP_IMPL=NONE; results and cycle counts identical to Project B's committed results.

### MP0: Start
- [x] project-b-final exists; Project 1 checklist; stub mp-* Makefile targets (exit 1 until implemented)
- [x] acceptance: make check-tools PASS, make regress PASS

### MP1: Golden model and QAT for all 27 configurations
- [x] ml/mp/quant_mp.py, ml/mp/qat_mp.py, ml/mp/int_mp.py (section 2.3); ml/mp/test_int_mp.py
- [x] cross-check: int_mp with cfg (8, 8, 8) == int_ref.run_network on 10,000 images; quant_mp.build(8,8,8) == Project B export
- [x] QAT for 27 configurations, cached in ml/checkpoints/mp/ (committed) -> results/mp_configs.json (accuracy, epochs, weight bytes, m/sh ranges); none collapsed, no configuration needed the extra epochs; `make mp-qat` re-exports from the checkpoints with identical results
- [x] self-test: 100,000 random lane vectors per mode vs an independent Python-integer formulation (0 mismatches)
- [x] acceptance: 27/27 recorded, cross-check (identical on 10,000 images), self-test (0 mismatches) -> results/mp_golden.json

### MP2: PE variants and unit tests
- [x] MP_IMPL, rtl/mp/pe_mul_mux.v, rtl/mp/pe_mul_brick.v; PREC registered and broadcast to every PE
- [x] tb/unit/tb_pe_mul_mp.sv exhaustive (P8, P4, P2: 65,536 each) for both variants; lint both
- [x] acceptance: make mp-unit (MUX and BRICK: 0 mismatches in every mode; lint clean incl. accel_top MP_IMPL=1,2 x N=4,8,16), make regress (identical to Project B)
- [x] Project B synthesis now reads the project-b-final sources (scripts/run_synth.py use_tag; Yosys naming sensitivity, DECISIONS MP2); verified: N8 Yosys stat and nextpnr seed-1 Fmax/LUT4 identical to the committed run

### MP3: Controller, registers and random GEMMs
- [x] PREC, OUT_PREC in regs.v; k_steps in the controller; STATUS.ERR for PREC = 11; OUT_PREC clamp / PREC 11 zeroing at the C writer input (accel_top g_oclamp)
- [x] host/driver.py run_gemm(..., prec, out_prec); scripts/gen_gemm_tests.py packing, K not a multiple of the packing factor
- [x] 200 random GEMMs per mode x N = 4, 8, 16 x MUX, BRICK (18 sets) + directed PREC = 11 test (scripts/mp_gemm.py, make mp-gemm)
- [x] acceptance: 3,600/3,600 bit-exact (18 sets x 200) and cycle model exact (an earlier version of this line said 10,800 by mistake); directed test PASS in all 6 builds; Icarus == Verilator on 20/20 cases (MUX and BRICK, N8); make regress identical; waves, stretch-s1, stretch-s2, DATAFLOW=1 lint pass

### MP4: Full-network RTL inference
- [x] host/run_network.py --cfg b1,b2,b3 (packing, repacking, OUT_PREC from the next layer); smoke runs bit-exact (4/8/4 BRICK N8, 8/2/2 MUX N4)
- [x] 3 best Pareto points from mp_configs.json: model front at N8 (scripts/mp_pareto.py) -> 4/2/2, 2/2/4, 4/2/4 (DECISIONS MP4 reading of the rule)
- [x] acceptance: 6 configurations x 100 images at N_ARR = 8 with BRICK, 600/600 bit-exact layer by layer (results/mp_net.json); RTL cycles = model for every configuration; make regress identical

### MP5: Cycle model and Pareto front
- [x] make mp-model-check on every MP GEMM test and network layer: 3,600/3,600 GEMMs and 18/18 MP4 layers exact (cycles, MAC_ACTIVE, stalls), max error 0.000% -> results/mp_model_check.json
- [x] results/mp_pareto.json: 27 configurations, cycles at N = 4, 8, 16, bytes moved, weight bytes, non-dominated set at N = 8 (10 configurations; 8/8/8 is dominated by 8/4/8)

### MP6: Synthesis
- [x] syn/pe_wrap.v: NONE, MUX, BRICK, with DSPs and -nodsp, seeds 1-5 (all placed)
- [x] full accelerator N_ARR = 8: NONE and BRICK (Phase 8 flow; BRICK takes the hybrid fallback), plus NONE with the hybrid flow forced (like-for-like); BRICK Fmax above 40 MHz, no fallback
- [x] peak GOPS per mode, inferences/s for the Pareto configurations -> results/mp_synth.json; Project B's Yosys stats all reproduce through the tag path (DECISIONS MP6)

### MP7: Plots, README and results
- [x] docs/mp/pareto.png, docs/mp/pe_area.png (scripts/mp_results.py)
- [x] README section (lane packing table + Mermaid, brick formula, Bit Fusion paragraph, verification ladder, synthesis, limitations)
- [x] RESULTS.md section, 3 resume bullets; make results extended (mp_* blocks from results/mp_*.json; Project B blocks unchanged)

### MP8: Stretch goals (3 h each, skip any that fails twice)
- [x] S1 Bit Fusion-style double-width lanes: model only (lane8 / lane16 / fusion; cycles, bytes, stream bandwidth) -> results/mp_stretch_s1.json; RTL not built (DECISIONS MP8)
- [x] S2 bit-serial comparison: rtl/stretch/pe_serial.v unit-tested (0 mismatches), PE synthesised, array cycles modelled -> results/mp_stretch_s2.json
- [x] S3 CIFAR-10 27-configuration search: QAT for 27 configurations (ml/checkpoints/mp_cifar/), integer accuracy on 10,000 test images, Pareto front from the split-aware cycle model, RTL bit-exact 20/20 images for 4/4/4 and 2/2/2 with RTL cycles = model -> results/mp_stretch_s3.json

### MP9: Final
- [x] make clean && make all (Project B and Project 1 targets): all PASS; every results/*.json identical except the regenerated `summary` strings of stretch_s4/s5 (rounding, DECISIONS MP9); synthesis logs differ only in run times (restored)
- [x] PROGRESS done, Project 1 push notes in RESULTS.md; commit `mp phase 9: final`, tag project-1-final

### After the tags (owner requests; tags not moved, see the "Revisions after the project tags" list in RESULTS.md)
- [x] 1f8646a regression record (results/mp_regress.json, results/regress_log.jsonl); 2264d0a four Project B text errors; 5ae190c Project 1 write-up fixes, hybrid-flow PE area, START-clears-ERR test
- [x] Close-out (2026-12-14, commit "close-out: fair bit-serial area, per-PE share, revision log"): Project B wording (Project A / Project 2 defined, bus words, S3 PTQ, 8-bit x 8-bit); S2 bit-serial PE with drain path (shift / acc_in, EN_DBUF shadow), drain unit test, same-flow (hybrid) synthesis, LUT4 x cycles table, lower-bound rows rebuilt from 926b63d; per-PE share note (mp_synth block); revision list (scripts/revisions.py)
- [x] Checks before that commit: make regress PASS, identical to Project B (results/regress_log.jsonl line 4); mp-unit PASS; mp-gemm PASS on all 6 builds incl. the directed PREC 11 / STATUS.ERR test, results unchanged; mp-stretch-s2-unit PASS (drain tests); make results twice, second run no change. A follow-up commit only refreshes the revision list
- [x] History rewrite (2026-12-14, owner request): git-filter-repo set author and committer of all 36 commits to the GitHub noreply address and removed the Claude co-author trailers; every commit keeps its tree, the tags point at the rewritten commits; backup of the old history at ../int8-accel-backup.git; hashes in tracked files mapped through .git/filter-repo/commit-map
- Next: nothing for Projects B and 1. The owner force-pushes main and the two tags (history rewritten). Next project: Project 3 (APPROX_PLAN.md)

## Project B: INT8 systolic-array CNN accelerator (PROJECT_B_PLAN.md), complete (tag project-b-final)

### Environment
- Intel Mac x86_64, 16 cores; Python 3.12.16, torch 2.2.2, torchvision 0.17.2, numpy 1.26.4
- Yosys 0.71+211, nextpnr-0.11.1-146, Icarus 14.0 (devel), Verilator 5.055 devel (OSS CAD Suite linked from ../riscv-pipeline)

### Regression
`make regress` (unit + lint + gemm COUNT=50 for N=4,8,16 vs committed results) plus the previous phase's acceptance before every commit.

### Checklist

#### Phase 0: Bootstrap
- [x] `bash scripts/setup_macos.sh`
- [x] `git init`
- [x] layout from section 3, Makefile with every section 5 target (stubs exit 1)
- [x] PROGRESS.md, DECISIONS.md
- [x] acceptance: `make check-tools`, torch import

#### Phase 1: FP32 model
- [x] ml/model.py, ml/train.py (seeded, MPS/CPU, results/train_mnist.json)
- [x] checkpoint ml/checkpoints/mnist_fp32.pt (shared 98.29% + fallback fine-tune -> 98.63%)
- [x] acceptance: test accuracy >= 98.5% (98.63%)

#### Phase 2: Quantisation and integer reference
- [x] ml/quantize.py (calibration, per-channel scales, b_q, m/sh with asserts)
- [x] ml/int_ref.py (gemm, requant, layer_params, run_network; int64)
- [x] evaluate on 10,000 images: FP32 98.63, INT8 98.45, fake-quant agreement 99.55%
- [x] QAT if drop > 0.5 points (not needed, drop 0.18; ml/qat.py written for Phase 7)
- [x] ml/export.py -> build/export/mnist_int8.npz, results/quant_mnist.json
- [x] requant self-test, 102,584 vectors + extremes (ml/test_requant.py)
- [x] acceptance: INT8 within 0.5 points of FP32; self-test passes (make quant)

#### Phase 3: RTL building blocks
- [x] pe_mul.v, pe.v, ppu.v, sram_sp.v, buffers.v, accel_defines.vh
- [x] unit TBs: pe_mul exhaustive, PE 10,000 seqs + wrap (237 wrap) + overflow bound per layer, PPU 102,588 INT8 + 20,000 RAW vectors (PPU_STAGES 2 and 3), SRAM 20,064 ops
- [x] acceptance: make unit, make lint clean

#### Phase 4: Systolic GEMM engine, controller, registers
- [x] systolic_array.v, controller.v, regs.v, accel_top.v (+ feed_a.v, feed_b.v, c_writer.v)
- [x] tb/verilator/sim_main.cpp, tb/tb_top.sv, host/driver.py, scripts/compare.py, scripts/test_regs.py
- [x] scripts/gen_gemm_tests.py, scripts/run_gemm_tests.py
- [x] acceptance: make gemm COUNT=300 for N=4,8,16 (300/300 each); make xcheck 20/20 each; lint clean

#### Phase 5: Whole-network inference
- [x] host/im2col.py, host/tiling.py, host/run_network.py (+ scripts/test_tiling.py forced splits, all sizes)
- [x] layer-by-layer bit-exact (A, C, pooled per layer)
- [x] make net N_ARR=8 IMAGES=200 -> results/net_N8.json; N=4,16 IMAGES=50
- [x] acceptance: 200/200 N8, 50/50 N4 and N16 (cycles/inference: N4 21585, N8 7451, N16 3830)

#### Phase 6: Analytical model
- [x] model/cycle_model.py (closed form, bytes, utilisation)
- [x] make model-check -> results/model_check.json
- [x] acceptance: max error 0.000% (exact) incl. PPU_STAGES=2

#### Phase 7: Sweep and ablations
- [x] make sweep (N=4,8,16, N=32 model-only) -> results/sweep.json
- [x] ml/ablate.py: FP32, INT8 PTQ, INT8 QAT, INT4 PTQ/QAT, pruning 50/75/90 -> results/ablation.json

#### Phase 8: Synthesis
- [x] syn/accel_wrap.v, ECP5 (5 seeds) and xc7 for N=4,8,16 (N16: syn/ecp5_hybrid.ys, PE multipliers in LUTs with booth, PPU on DSP)
- [x] derived GOPS, inf/s, GOPS per kLUT -> results/synth.json, results/synth_logs/
- [x] acceptance: all three sizes have results (median Fmax N4 72.81, N8 68.68, N16 60.47 MHz; LUT4 6,015 / 13,211 / 67,911)

#### Phase 9: Waveforms, diagrams, README
- [x] scripts/vcd_to_png.py, make waves -> docs/wave_systolic.png (94 KB), docs/wave_control.png (75 KB)
- [x] README.md (3 Mermaid diagrams, dataflow, quantisation, verification ladder, limitations, reproduce), RESULTS.md, scripts/make_results.py (17 generated blocks, idempotent)

#### Phase 10: Stretch goals
- [x] S1 hardware im2col + maxpool (EN_HWIM2COL; make stretch-s1: N4 10, N8 50, N16 10 images bit-exact, model exact; bus words 7756 -> 3669; N8 accel cycles 7451 -> 9443, end-to-end 15207 -> 13112)
- [x] S2 double buffering (EN_DBUF; make stretch-s2: 100 GEMMs/size + MNIST bit-exact and model exact; MNIST cycles N4 21585 -> 18858, N8 7451 -> 6316, N16 3830 -> 2951)
- [x] S3 CIFAR-10 (make stretch-s3: FP32 70.38%, INT8 67.72%; RTL N8 20/20 bit-exact, 32022 cycles/inference, utilisation 64.4%, model exact)
- [x] S4 weight-stationary variant (DATAFLOW; make stretch-s4: 63/103/63 GEMMs bit-exact and model exact incl. M > 1024; MNIST N8 20/20, OS 7451 vs WS 8137 cycles; ECP5 N8 LUT4 13211 vs 12133, EBR 25 vs 41, Fmax 68.68 vs 67.95 MHz)
- [x] S5 comparison with Project A (make stretch-s5, read-only: N8 vs RV32IM 270x fewer cycles, 419x faster at each median Fmax, 205x with bus; vs RV32IM+xqdot+acc 110x)

#### Phase 11: Final report
- [x] make clean && make all from scratch: every target passes (second run; the first failed only at waves, fixed, see DECISIONS)
- [x] RESULTS.md complete (headline table per size, accuracy, per layer N8, model error, verification, stretch S1-S5, toolchain, limitations), resume bullets, push commands
- [x] tag project-b-final
- [x] Post-tag polish (docs: S5 vs fastest CPU, wording): S5 adds pipe_xqa_s1 (N8 84x faster, 41x with bus), "same architecture, separately trained weights", resume bullet 1 "cycle-exact"
- [x] Post-tag: results rounded half up instead of truncated (scripts/fmt.py, scripts/summaries.py); docs diff only last-digit changes; JSON unchanged, no simulation re-run
