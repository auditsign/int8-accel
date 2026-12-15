# Project B: INT8 systolic-array CNN accelerator; Project 1: mixed-precision PE (MIXPREC_PLAN.md);
# Project 3: approximate multipliers (APPROX_PLAN.md).
# Every step of the flow is a target here (see PROJECT_B_PLAN.md section 5).

export PATH := $(CURDIR)/tools/oss-cad-suite/bin:$(PATH)
PY := $(CURDIR)/.venv/bin/python
export PYTHONPATH := $(CURDIR)
export PYTHONHASHSEED := 0

N_ARR  ?= 8
COUNT  ?= 300
IMAGES ?= 200
SEED   ?= 1
FORCE  ?= 0
JOBS   := $(shell sysctl -n hw.ncpu)

BUILD := build

.PHONY: all check-tools train quant lint unit gemm xcheck regress net gemm-all xcheck-all net-all model-check sweep ablate \
        synth waves results stretch stretch-s1 stretch-s2 stretch-s3 stretch-s4 stretch-s5 clean help

help:
	@echo "targets: check-tools train quant lint unit gemm net model-check sweep ablate synth waves results all clean"
	@echo "project 1: mp-qat mp-unit mp-gemm mp-net mp-model-check mp-synth mp-results mp-all"
	@echo "project 3: ax-errors ax-unit ax-train ax-gemm ax-net ax-rc-search ax-synth ax-results ax-all"

# ------------------------------------------------------------------ tools
check-tools:
	@ok=1; \
	for t in yosys nextpnr-ecp5 iverilog verilator; do \
	  if command -v $$t >/dev/null 2>&1; then \
	    if [ $$t = iverilog ]; then f=-V; else f=--version; fi; \
	    printf '  %-14s %s\n' $$t "$$($$t $$f 2>&1 | head -n 1)"; \
	  else echo "  MISSING: $$t"; ok=0; fi; \
	done; \
	if [ -x $(PY) ]; then \
	  printf '  %-14s %s\n' python "$$($(PY) --version 2>&1)"; \
	  v=$$($(PY) -c 'import torch, torchvision, numpy; print("torch", torch.__version__, "torchvision", torchvision.__version__, "numpy", numpy.__version__)' 2>&1) \
	    && printf '  %-14s %s\n' torch "$$v" || { echo "  MISSING: torch/torchvision/numpy"; ok=0; }; \
	else echo "  MISSING: .venv python"; ok=0; fi; \
	[ $$ok = 1 ] && echo "check-tools: PASS" || { echo "check-tools: FAIL"; exit 1; }

# ------------------------------------------------------------------ ML
train:
	@$(PY) ml/train.py --force $(FORCE)
	@$(PY) -c "import json,sys; d=json.load(open('results/train_mnist.json')); print('train: test acc %.2f%%' % d['final_test_acc']); sys.exit(0 if d['pass'] else 1)"

quant: $(BUILD)/export/mnist_int8.npz
	@$(PY) ml/test_requant.py

# The export depends on the checkpoint and the quantisation code.
$(BUILD)/export/mnist_int8.npz: ml/checkpoints/mnist_fp32.pt ml/quantize.py ml/int_ref.py ml/export.py ml/qat.py
	@$(PY) ml/export.py

# Precision and pruning ablations (full MNIST test set, integer-only for every quantised row).
ablate: $(BUILD)/export/mnist_int8.npz
	@$(PY) ml/ablate.py --force $(FORCE)

# ------------------------------------------------------------------ RTL
RTL := $(sort $(wildcard rtl/*.v) $(wildcard rtl/mp/*.v) $(wildcard rtl/ax/*.v))
IVERILOG := iverilog -g2012 -Wall -Wno-timescale -Irtl
VLINT := verilator --lint-only -Wall -Irtl $(RTL)

# Lint: accel_top (once it exists) and the building blocks, for N_ARR = 4, 8, 16.
lint:
	@mkdir -p $(BUILD)/lint; fail=0; \
	$(VLINT) --top-module pe > $(BUILD)/lint/pe.log 2>&1 && echo "  clean  pe" || { echo "  WARN   pe"; fail=1; }; \
	for n in 4 8 16; do \
	  tops="buffers"; [ -f rtl/accel_top.v ] && tops="accel_top $$tops"; \
	  for t in $$tops; do \
	    $(VLINT) --top-module $$t -GN_ARR=$$n > $(BUILD)/lint/$$t.N$$n.log 2>&1 \
	      && echo "  clean  $$t N_ARR=$$n" || { echo "  WARN   $$t N_ARR=$$n (see $(BUILD)/lint/$$t.N$$n.log)"; fail=1; }; \
	  done; \
	  $(VLINT) syn/accel_wrap.v --top-module accel_wrap -GN_ARR=$$n > $(BUILD)/lint/accel_wrap.N$$n.log 2>&1 \
	    && echo "  clean  accel_wrap N_ARR=$$n" || { echo "  WARN   accel_wrap N_ARR=$$n"; fail=1; }; \
	  for st in 2 3; do \
	    $(VLINT) --top-module ppu -GN_ARR=$$n -GPPU_STAGES=$$st > $(BUILD)/lint/ppu.N$$n.S$$st.log 2>&1 \
	      && echo "  clean  ppu N_ARR=$$n PPU_STAGES=$$st" || { echo "  WARN   ppu N_ARR=$$n PPU_STAGES=$$st"; fail=1; }; \
	  done; \
	done; [ $$fail = 0 ] && echo "lint: PASS" || { echo "lint: FAIL"; exit 1; }

# Unit tests (Icarus): pe_mul exhaustive, PE sequences, PPU vectors (both PPU_STAGES), SRAM.
UB := $(BUILD)/unit
unit: $(BUILD)/export/mnist_int8.npz
	@mkdir -p $(UB)
	@$(PY) scripts/gen_unit_vectors.py
	@$(IVERILOG) -o $(UB)/tb_pe_mul.vvp tb/unit/tb_pe_mul.sv rtl/pe_mul.v > $(UB)/build.log 2>&1 && vvp -n $(UB)/tb_pe_mul.vvp > $(UB)/tb_pe_mul.log 2>&1 && tail -n 1 $(UB)/tb_pe_mul.log
	@$(IVERILOG) -o $(UB)/tb_pe.vvp tb/unit/tb_pe.sv rtl/pe.v rtl/pe_mul.v >> $(UB)/build.log 2>&1 && vvp -n $(UB)/tb_pe.vvp > $(UB)/tb_pe.log 2>&1 && tail -n 1 $(UB)/tb_pe.log
	@for st in 2 3; do \
	  $(IVERILOG) -Ptb_ppu.PPU_STAGES=$$st -Ptb_ppu.OUTFILE=\"$(UB)/ppu_s$$st.out\" -o $(UB)/tb_ppu_s$$st.vvp tb/unit/tb_ppu.sv rtl/ppu.v >> $(UB)/build.log 2>&1 \
	    && vvp -n $(UB)/tb_ppu_s$$st.vvp > $(UB)/tb_ppu_s$$st.log 2>&1 && tail -n 1 $(UB)/tb_ppu_s$$st.log || exit 1; \
	done
	@$(IVERILOG) -o $(UB)/tb_sram.vvp tb/unit/tb_sram.sv rtl/sram_sp.v >> $(UB)/build.log 2>&1 && vvp -n $(UB)/tb_sram.vvp > $(UB)/tb_sram.log 2>&1 && tail -n 1 $(UB)/tb_sram.log
	@$(PY) scripts/check_unit.py

# ------------------------------------------------------------------ simulators
# The driver calls these with SIM_TAG (build directory name) and SIM_PARAMS (extra parameters).
SIM_TAG    ?= N$(N_ARR)
SIM_PARAMS ?=
TRACE      ?= 0
VL_DIR     := $(BUILD)/verilator/$(SIM_TAG)
IV_DIR     := $(BUILD)/icarus/$(SIM_TAG)
VL_FLAGS   := --cc --exe --build -O3 --x-assign fast --x-initial fast -Irtl --top-module accel_top \
              -GN_ARR=$(N_ARR) $(SIM_PARAMS) $(if $(filter 1,$(TRACE)),--trace) \
              -CFLAGS -O2 -j $(JOBS) -Mdir $(VL_DIR) -o Vaccel_top

.PHONY: verilator-bin icarus-bin
verilator-bin: $(VL_DIR)/Vaccel_top
$(VL_DIR)/Vaccel_top: $(RTL) rtl/accel_defines.vh tb/verilator/sim_main.cpp
	@mkdir -p $(VL_DIR)
	@verilator $(VL_FLAGS) $(RTL) tb/verilator/sim_main.cpp > $(VL_DIR)/build.log 2>&1 \
	  || { echo "verilator build failed, see $(VL_DIR)/build.log"; exit 1; }

icarus-bin: $(IV_DIR)/tb_top.vvp
$(IV_DIR)/tb_top.vvp: $(RTL) rtl/accel_defines.vh tb/tb_top.sv
	@mkdir -p $(IV_DIR)
	@$(IVERILOG) -Ptb_top.N_ARR=$(N_ARR) $(SIM_PARAMS) -o $@ tb/tb_top.sv $(RTL) > $(IV_DIR)/build.log 2>&1 \
	  || { echo "icarus build failed, see $(IV_DIR)/build.log"; exit 1; }

# ------------------------------------------------------------------ GEMM tests
# COUNT=300 (GEMM_FULL) publishes results/gemm_N<n>.json; any other COUNT is a regression run
# that must reproduce the committed C and PERF counters of the same tests.
GEMM_FULL := 300
gemm: $(BUILD)/export/mnist_int8.npz
	@$(PY) scripts/test_regs.py --n-arr $(N_ARR)
	@$(PY) scripts/gen_gemm_tests.py --n-arr $(N_ARR) --count $(COUNT) --seed $(SEED)
	@$(PY) scripts/run_gemm_tests.py --n-arr $(N_ARR)
	@$(PY) scripts/compare.py gemm --n-arr $(N_ARR) $(if $(filter $(GEMM_FULL),$(COUNT)),--publish)

# Icarus vs Verilator on the first XCOUNT tests of the last `make gemm` (C and PERF identical).
XCOUNT ?= 20
xcheck:
	@$(PY) scripts/run_gemm_tests.py --n-arr $(N_ARR) --sim icarus --subset $(XCOUNT)
	@$(PY) scripts/compare.py xcheck --n-arr $(N_ARR)

# Whole-network inference vs int_ref (layer by layer) and the forced-split tiling test.
net: $(BUILD)/export/mnist_int8.npz
	@$(PY) scripts/test_tiling.py --n-arr $(N_ARR)
	@$(PY) host/run_network.py --n-arr $(N_ARR) --images $(IMAGES)

# Analytical model vs RTL: every GEMM test and network layer, N = 4, 8, 16 (+ PPU_STAGES = 2).
model-check: $(BUILD)/export/mnist_int8.npz
	@$(PY) scripts/model_check.py

# Array-size sweep: RTL for N = 4, 8, 16 (bit-exact, equal to Phase 5), model only for N = 32.
sweep: $(BUILD)/export/mnist_int8.npz
	@$(PY) scripts/run_sweep.py

# ECP5 (Yosys + nextpnr, seeds 1-5) and xc7 (Yosys estimate) for N = 4, 8, 16 -> results/synth.json
synth:
	@$(PY) scripts/run_synth.py

# Waveform PNGs of a 2x2x2 GEMM on a 4x4 array (traced Verilator build) -> docs/wave_*.png
waves:
	@$(PY) scripts/vcd_to_png.py

# Regenerate every number in README.md and RESULTS.md from results/*.json.
results:
	@$(PY) scripts/make_results.py

# ------------------------------------------------------------------ stretch goals (Phase 10)
# Each goal sits behind a parameter that defaults to Project B's behaviour; `make regress` checks
# the defaults. Each target lints its configuration, then writes results/stretch_<id>.json.
STRETCH := stretch-s1 stretch-s2 stretch-s3 stretch-s4 stretch-s5

stretch: $(STRETCH)

# S1: hardware im2col and 2x2 max pooling (EN_HWIM2COL = 1)
stretch-s1: $(BUILD)/export/mnist_int8.npz
	@mkdir -p $(BUILD)/lint; for n in 4 8 16; do \
	  $(VLINT) --top-module accel_top -GN_ARR=$$n -GEN_HWIM2COL=1 > $(BUILD)/lint/s1.N$$n.log 2>&1 \
	    || { echo "lint EN_HWIM2COL=1 N_ARR=$$n failed, see $(BUILD)/lint/s1.N$$n.log"; exit 1; }; done
	@$(PY) scripts/stretch_s1.py

# S2: double-buffered drain (EN_DBUF = 1), also linted together with S1
stretch-s2: $(BUILD)/export/mnist_int8.npz
	@mkdir -p $(BUILD)/lint; for n in 4 8 16; do for h in 0 1; do \
	  $(VLINT) --top-module accel_top -GN_ARR=$$n -GEN_DBUF=1 -GEN_HWIM2COL=$$h > $(BUILD)/lint/s2.N$$n.H$$h.log 2>&1 \
	    || { echo "lint EN_DBUF=1 EN_HWIM2COL=$$h N_ARR=$$n failed, see $(BUILD)/lint/s2.N$$n.H$$h.log"; exit 1; }; done; done
	@$(PY) scripts/stretch_s2.py

# S3: CIFAR-10 CNN (train once, checkpoint reused; FORCE=1 retrains), RTL N_ARR = 8, 20 images
stretch-s3:
	@$(PY) ml/cifar.py --force $(FORCE)
	@$(PY) scripts/stretch_s3.py

# S4: weight-stationary engine (DATAFLOW = 1): GEMMs at N = 4, 8, 16, MNIST and ECP5 at N = 8.
# Reads results/synth.json, so it runs after `synth` in `make all`.
stretch-s4: $(BUILD)/export/mnist_int8.npz
	@mkdir -p $(BUILD)/lint; for n in 4 8 16; do \
	  $(VLINT) --top-module accel_top -GN_ARR=$$n -GDATAFLOW=1 > $(BUILD)/lint/s4.N$$n.log 2>&1 \
	    || { echo "lint DATAFLOW=1 N_ARR=$$n failed, see $(BUILD)/lint/s4.N$$n.log"; exit 1; }; done
	@$(PY) scripts/stretch_s4.py

# S5: comparison with Project A. Reads ../riscv-pipeline/results (never builds or runs anything
# there) and results/synth.json, so it runs after `synth` in `make all`.
stretch-s5:
	@$(PY) scripts/stretch_s5.py

# ------------------------------------------------------------------ regression
# Run before every commit from Phase 4 on (plus the previous phase's acceptance). This is also
# the regression the follow-on projects run with their extension parameters at default.
# Every run, pass or fail, appends one line (commit, date, PASS/FAIL, counts) to
# results/regress_log.jsonl, which is committed and only ever appended to (scripts/regress_record.py).
# REGRESS_OUT=<file> also writes the full record there (Project 1: results/mp_regress.json); an
# existing file is not replaced unless FORCE=1. Steps after a failure are skipped and recorded as not run.
# The regression always runs Project B's defaults: MP_IMPL other than NONE and AXM other than EXACT
# are refused, not ignored.
# Under `make -n` GNU make still executes lines that contain $(MAKE), so the run line checks
# DRY_RUN itself; otherwise a dry run would execute steps and append a record.
REGRESS_OUT ?=
# GNU make 3.81 (macOS) puts command-line variables first in MAKEFLAGS when no flag is given, and
# long options (--no-print-directory, --jobserver-fds) with a leading "--": the first word holds the
# short flags only if it has no "=" and does not start with "--".
MF_W1   = $(word 1,$(MAKEFLAGS))
DRY_RUN = $(if $(or $(findstring =,$(MF_W1)),$(filter --%,$(MF_W1))),,$(findstring n,$(MF_W1)))
regress: $(BUILD)/export/mnist_int8.npz
	@[ "$(MP_IMPL)" = NONE ] || { echo "regress: runs Project B's defaults only (MP_IMPL=NONE, not $(MP_IMPL))"; exit 1; }
	@[ "$(AXM)" = EXACT ] || { echo "regress: runs Project B's defaults only (AXM=EXACT, not $(AXM))"; exit 1; }
	@$(if $(DRY_RUN),echo "regress: dry run: nothing is run or recorded"; exit 0;) \
	t0=$$(date +%s); st=PASS; failed=none; \
	$(MAKE) --no-print-directory unit || { st=FAIL; failed=unit; }; \
	if [ $$st = PASS ]; then $(MAKE) --no-print-directory lint || { st=FAIL; failed=lint; }; fi; \
	for n in 4 8 16; do \
	  if [ $$st = PASS ]; then $(MAKE) --no-print-directory gemm N_ARR=$$n COUNT=50 || { st=FAIL; failed=gemm_N$$n; }; fi; \
	done; \
	if [ $$st = PASS ]; then $(PY) host/run_network.py --n-arr 8 --images 20 || { st=FAIL; failed=net_N8; }; fi; \
	$(PY) scripts/regress_record.py --since $$t0 --status $$st --failed $$failed \
	  $(if $(REGRESS_OUT),--out $(REGRESS_OUT)) $(if $(filter 1,$(FORCE)),--force 1) || st=FAIL; \
	if [ $$st = PASS ]; then echo "regress: PASS"; else echo "regress: FAIL at $$failed"; exit 1; fi

# ------------------------------------------------------------------ Project 1: mixed precision
# MIXPREC_PLAN.md section 4. MP_IMPL selects the PE multiplier: NONE (Project B, default), MUX or
# BRICK. Stubs exit 1 until their phase implements them, so a stub never looks like a pass.
MP_IMPL ?= NONE
CFG     ?= 8,8,8
MP_STUB  = @echo "$@: not implemented yet (MIXPREC_PLAN.md)"; exit 1

.PHONY: mp-qat mp-unit mp-gemm mp-net mp-model-check mp-synth mp-stretch mp-stretch-s1 mp-stretch-s2 mp-stretch-s2-unit mp-stretch-s3 mp-results mp-all
# MP1: QAT for the 27 configurations (cached per configuration in ml/checkpoints/mp/, FORCE=1
# retrains), integer export to build/mp/export/, results/mp_configs.json; then the golden-model
# cross-check (int_mp 8/8/8 == int_ref) and the lane self-test -> results/mp_golden.json.
mp-qat: $(BUILD)/export/mnist_int8.npz
	@$(PY) ml/mp/qat_mp.py $(if $(filter 1,$(FORCE)),--force 1)
	@$(PY) ml/mp/test_int_mp.py
# MP2: exhaustive lane-multiplier tests (Icarus) for MUX (IMPL 1) and BRICK (IMPL 2), checked in
# Python, plus lint of both multipliers and of accel_top with each variant at N_ARR = 4, 8, 16.
MP_TB := tb/unit/tb_pe_mul_mp.sv rtl/mp/pe_mul_mux.v rtl/mp/pe_mul_brick.v
mp-unit:
	@mkdir -p $(UB) $(BUILD)/lint
	@$(IVERILOG) -Ptb_pe_mul_mp.IMPL=1 -Ptb_pe_mul_mp.OUTFILE=\"$(UB)/pe_mul_mp_mux.out\" -o $(UB)/tb_pe_mul_mp_mux.vvp $(MP_TB) > $(UB)/mp_build_mux.log 2>&1
	@vvp -n $(UB)/tb_pe_mul_mp_mux.vvp > $(UB)/tb_pe_mul_mp_mux.log 2>&1
	@$(IVERILOG) -Ptb_pe_mul_mp.IMPL=2 -Ptb_pe_mul_mp.OUTFILE=\"$(UB)/pe_mul_mp_brick.out\" -o $(UB)/tb_pe_mul_mp_brick.vvp $(MP_TB) > $(UB)/mp_build_brick.log 2>&1
	@vvp -n $(UB)/tb_pe_mul_mp_brick.vvp > $(UB)/tb_pe_mul_mp_brick.log 2>&1
	@$(PY) scripts/check_mp_unit.py
	@fail=0; \
	for t in pe_mul_mux pe_mul_brick; do \
	  verilator --lint-only -Wall -Irtl rtl/mp/$$t.v --top-module $$t > $(BUILD)/lint/$$t.log 2>&1 || { echo "  WARN   $$t"; fail=1; }; \
	done; \
	for n in 4 8 16; do for m in 1 2; do \
	  $(VLINT) --top-module accel_top -GN_ARR=$$n -GMP_IMPL=$$m > $(BUILD)/lint/mp.N$$n.M$$m.log 2>&1 \
	    || { echo "  WARN   accel_top N_ARR=$$n MP_IMPL=$$m"; fail=1; }; \
	done; done; \
	if [ $$fail = 0 ]; then echo "mp-unit lint: pe_mul_mux, pe_mul_brick, accel_top MP_IMPL=1,2 x N_ARR=4,8,16 clean -> PASS"; \
	else echo "mp-unit lint: FAIL"; exit 1; fi
# MP3: COUNT random GEMMs per lane mode (P8, P4, P2) for MUX and BRICK at N_ARR = 4, 8, 16
# (18 sets, COUNT = 200), the directed PREC = 11 / STATUS.ERR test per set, and an Icarus vs
# Verilator cross-check on 20 cases per variant at N_ARR = 8. Results: results/mp_gemm.json.
# `make mp-gemm MP_IMPL=BRICK N_ARR=8 COUNT=50` runs one set (variables given on the command line).
MPG_IMPLS := $(if $(filter NONE,$(MP_IMPL)),MUX BRICK,$(MP_IMPL))
MPG_NS    := $(if $(filter command line,$(origin N_ARR)),$(N_ARR),4 8 16)
MPG_COUNT := $(if $(filter command line,$(origin COUNT)),$(COUNT),200)
mp-gemm:
	@for impl in $(MPG_IMPLS); do for n in $(MPG_NS); do \
	  x=0; [ $$n = 8 ] && x=20; \
	  $(PY) scripts/mp_gemm.py --impl $$impl --n-arr $$n --count $(MPG_COUNT) --xcheck $$x || exit 1; \
	done; done
# MP4: 6 configurations x 100 images at N_ARR = 8 with BRICK, layer by layer against int_mp. The
# 3 Pareto points come from the model-based front (scripts/mp_pareto.py, MP5's script, run first).
# `make mp-net CFG=4,2,2 IMAGES=20` runs one configuration (MP_IMPL, default BRICK; build/mp/).
mp-net:
ifeq ($(origin CFG),command line)
	@$(PY) host/run_network.py --n-arr $(N_ARR) --images $(if $(filter command line,$(origin IMAGES)),$(IMAGES),100) \
	  --cfg $(CFG) --mp-impl $(if $(filter NONE,$(MP_IMPL)),BRICK,$(MP_IMPL))
else
	@$(PY) scripts/mp_pareto.py
	@$(PY) scripts/mp_net.py --n-arr 8 --images 100 --impl BRICK
endif
# MP5: Pareto front (27 configurations, cycles at N_ARR = 4, 8, 16) and the cycle-model check over
# every MP random GEMM and every MP4 network layer.
mp-model-check:
	@$(PY) scripts/mp_pareto.py
	@$(PY) scripts/mp_model_check.py
# MP6: PE alone (NONE, MUX, BRICK; DSPs allowed and -nodsp) and the N_ARR = 8 accelerator (NONE,
# BRICK) on ECP5, nextpnr seeds 1-5; peak GOPS per mode and inferences/s -> results/mp_synth.json.
mp-synth:
	@$(PY) scripts/mp_synth.py
# MP8 stretch goals (each standalone: no accelerator default changes).
# S1: Bit Fusion-style wider lanes, cycle and traffic model only -> results/mp_stretch_s1.json.
mp-stretch-s1:
	@$(PY) scripts/mp_stretch_s1.py
# S2: bit-serial PE (rtl/stretch/pe_serial.v): unit test (every product + 3,000 dot products per
# mode, and shift and shadow drain checks on a 4-PE column), lint (EN_DBUF = 0 and 1), PE synthesis
# with the accelerator's hybrid flow (and the 926b63d lower-bound row), cycles from the model
# -> results/mp_stretch_s2.json. mp-stretch-s2-unit runs the unit test and lint only.
mp-stretch-s2-unit:
	@mkdir -p $(UB) $(BUILD)/lint
	@$(IVERILOG) -o $(UB)/tb_pe_serial.vvp tb/unit/tb_pe_serial.sv rtl/stretch/pe_serial.v > $(UB)/pe_serial_build.log 2>&1
	@vvp -n $(UB)/tb_pe_serial.vvp > $(UB)/pe_serial_sim.log 2>&1
	@$(PY) scripts/check_pe_serial.py
	@verilator --lint-only -Wall rtl/stretch/pe_serial.v syn/pe_serial_wrap.v --top-module pe_serial_wrap \
	  > $(BUILD)/lint/pe_serial_wrap.log 2>&1 || { echo "lint pe_serial_wrap failed"; exit 1; }
	@verilator --lint-only -Wall -GEN_DBUF=1 rtl/stretch/pe_serial.v --top-module pe_serial \
	  > $(BUILD)/lint/pe_serial_dbuf.log 2>&1 || { echo "lint pe_serial EN_DBUF=1 failed"; exit 1; }
mp-stretch-s2: mp-stretch-s2-unit
	@$(PY) scripts/mp_stretch_s2.py
# S3: CIFAR-10 27-configuration search (QAT cached in ml/checkpoints/mp_cifar/, FORCE=1 retrains),
# model Pareto front, RTL check on 20 images for 2 configurations -> results/mp_stretch_s3.json.
mp-stretch-s3:
	@$(PY) scripts/mp_stretch_s3.py $(if $(filter 1,$(FORCE)),--force 1)
mp-stretch: mp-stretch-s1 mp-stretch-s2 mp-stretch-s3

# MP7: Project 1 plots (docs/mp/) and every generated block of README.md / RESULTS.md (make results).
mp-results:
	@$(PY) scripts/mp_results.py
	@$(PY) scripts/make_results.py
mp-all: mp-qat mp-unit mp-gemm mp-net mp-model-check mp-synth mp-stretch mp-results

# ------------------------------------------------------------------ Project 3: approximate multipliers
# APPROX_PLAN.md section 4. AXM selects the PE multiplier: EXACT (Project B, default), TRUNC4,
# TRUNC6, TRUNC8, MITCHELL, DRUM3, DRUM4, DRUM5 or DRUM_RC. Stubs exit 1 until their phase
# implements them, so a stub never looks like a pass.
AXM     ?= EXACT
AX_STUB  = @echo "$@: not implemented yet (APPROX_PLAN.md)"; exit 1

.PHONY: ax-errors ax-unit ax-train ax-gemm ax-net ax-rc-search ax-synth ax-results ax-all ax-ablation ax-stretch ax-stretch-s1 ax-stretch-s2 ax-stretch-s3
# AX1: cores self-test (every table vs an independent per-pair model, the hand-worked examples of
# docs/ax/cores.md), then error metrics, exhaustive and MNIST-weighted -> results/ax_errors.json.
ax-errors: $(BUILD)/export/mnist_int8.npz
	@$(PY) ml/ax/test_cores.py
	@$(PY) ml/ax/errors.py
# AX2: exhaustive pe_mul test (Icarus, 65,536 pairs) for every AXM and every DRUM_RC k setting
# against the tables of ml/ax/cores.py; lint of every variant (pe_mul, accel_top, the synthesis
# wrappers) and of the elaboration guards -> results/ax_unit.json.
ax-unit:
	@$(PY) scripts/ax_unit.py
# AX3: golden accuracy per multiplier with Project B's parameters, error-aware fine-tuning (cached in
# ml/checkpoints/ax/, FORCE=1 retrains), re-export to build/ax/export/, accuracy after, the EXACT
# cross-check (int_ax == int_ref on 10,000 images) -> results/ax_accuracy.json.
ax-train: $(BUILD)/export/mnist_int8.npz
	@$(PY) ml/ax/finetune.py $(if $(filter 1,$(FORCE)),--force 1)
# AX4: COUNT random GEMMs per multiplier at N_ARR = 8 (all 9, COUNT = 200, with an Icarus cross-check of
# the first 10 and the directed MODE / AXK test), and COUNT = 50 at N_ARR = 4 and 16 for DRUM4 and
# DRUM_RC; C vs ml/ax/int_ax, PERF vs Project B's cycle model -> results/ax_gemm.json.
# `make ax-gemm AXM=DRUM4 N_ARR=8 COUNT=50` runs one set (variables given on the command line).
AXG_AXMS  := $(if $(filter command line,$(origin AXM)),$(AXM),EXACT TRUNC4 TRUNC6 TRUNC8 MITCHELL DRUM3 DRUM4 DRUM5 DRUM_RC)
ax-gemm: $(BUILD)/export/mnist_int8.npz
ifeq ($(origin N_ARR),command line)
	@for a in $(AXG_AXMS); do $(PY) scripts/ax_gemm.py --axm $$a --n-arr $(N_ARR) \
	  --count $(if $(filter command line,$(origin COUNT)),$(COUNT),200) || exit 1; done
else
	@for a in $(AXG_AXMS); do $(PY) scripts/ax_gemm.py --axm $$a --n-arr 8 --count 200 --xcheck 10 || exit 1; done
	@for a in DRUM4 DRUM_RC; do for n in 4 16; do $(PY) scripts/ax_gemm.py --axm $$a --n-arr $$n --count 50 || exit 1; done; done
endif
# AX4: full network on IMAGES (100) test images per multiplier at N_ARR = 8 with its fine-tuned
# parameters (make ax-train first), layer by layer vs int_ax -> results/ax_net.json.
# `make ax-net AXM=DRUM4 IMAGES=20` runs one multiplier.
ax-net:
	@$(PY) scripts/ax_net.py --images $(if $(filter command line,$(origin IMAGES)),$(IMAGES),100) \
	  $(if $(filter command line,$(origin AXM)),--axm $(AXM))
# AX5: 64 per-layer DRUM_RC configurations, each fine-tuned 1 epoch (cached in ml/checkpoints/ax/rc/),
# golden accuracy and the LUT cost proxy (needs the PE synthesis of `make ax-synth`, run here with
# --part pe if results/ax_synth.json is missing) -> results/ax_rc_search.json; then the 5 picks on
# the RTL, 100 images each, AXK set per layer -> results/ax_net.json (rc_points).
ax-rc-search: $(BUILD)/export/mnist_int8.npz
	@[ -f results/ax_synth.json ] || $(PY) scripts/ax_synth.py --part pe
	@$(PY) ml/ax/rc_search.py $(if $(filter 1,$(FORCE)),--force 1)
	@$(PY) scripts/ax_net.py --rc --images $(if $(filter command line,$(origin IMAGES)),$(IMAGES),100)
# AX6: ECP5-85F synthesis: the PE alone for all 9 multipliers and the exact controls EXACT_SM, TRUNC0
# (-nodsp and the Booth soft-multiplier flow; EXACT with DSPs as a reference), the accelerator at
# N_ARR = 8 for EXACT, DRUM4, DRUM_RC (-nodsp), EXACT with DSPs, and EXACT, DRUM4, TRUNC8, DRUM_RC in
# the hybrid flow; nextpnr seeds 1-5, sources run_synth.AX_SRC -> results/ax_synth.json. PART=pe|acc|all.
ax-synth:
	@$(PY) scripts/ax_synth.py --part $(if $(PART),$(PART),all)
# AX8 stretch goals: S1 layer sensitivity map (golden model), S2 approximate accumulation (LOA),
# S3 CIFAR-10 -> results/ax_stretch_s<i>.json.
# Review item 4: fine-tuning ablation: EXACT's fine-tune under every table (the control), paired
# McNemar tests on the 10,000 test images, seeds 1 and 2 for EXACT / TRUNC8 / DRUM3 / DRUM4 (cached in
# ml/checkpoints/ax/seeds/) -> results/ax_ablation.json.
ax-ablation: $(BUILD)/export/mnist_int8.npz
	@$(PY) scripts/ax_ablation.py
# AX8 stretch goals. S1: per-layer / per-half DRUM3 sensitivity in the golden model -> results/
# ax_stretch_s1.json, docs/ax/sensitivity.png. S2: LOA accumulation (AX_LOA) sweep, lints, RTL at the
# chosen width, PE synthesis -> results/ax_stretch_s2.json (needs AX3's exports; runs ax-train if
# missing). S3: CIFAR-10 with EXACT / DRUM4 / DRUM_RC fine-tuning (cached in ml/checkpoints/ax/) and
# 20 images on the RTL each -> results/ax_stretch_s3.json (needs Project B's S3 export).
ax-stretch: ax-stretch-s1 ax-stretch-s2 ax-stretch-s3
ax-stretch-s1: $(BUILD)/export/mnist_int8.npz
	@$(PY) scripts/ax_stretch_s1.py
ax-stretch-s2: $(BUILD)/export/mnist_int8.npz
	@[ -f build/ax/export/DRUM4.npz ] && [ -f build/ax/export/EXACT.npz ] || $(MAKE) --no-print-directory ax-train
	@$(PY) scripts/ax_stretch_s2.py
ax-stretch-s3: $(BUILD)/export/mnist_int8.npz
	@[ -f build/export/cifar_int8.npz ] || $(MAKE) --no-print-directory stretch-s3
	@$(PY) ml/ax/cifar_ax.py $(if $(filter 1,$(FORCE)),--force 1)
# AX7: docs/ax/pareto.png, docs/ax/rc_search.png and the ax_* blocks of README.md and RESULTS.md.
ax-results:
	@$(PY) scripts/ax_results.py
	@$(PY) scripts/make_results.py
ax-all: ax-errors ax-unit ax-train ax-gemm ax-net ax-synth ax-rc-search ax-ablation ax-stretch ax-results

# ------------------------------------------------------------------ everything
# Full verification over the three array sizes (plan acceptance counts).
gemm-all:
	@for n in 4 8 16; do $(MAKE) --no-print-directory gemm N_ARR=$$n COUNT=300 || exit 1; done
xcheck-all:
	@for n in 4 8 16; do $(MAKE) --no-print-directory xcheck N_ARR=$$n || exit 1; done
net-all:
	@$(MAKE) --no-print-directory net N_ARR=8 IMAGES=200
	@$(MAKE) --no-print-directory net N_ARR=4 IMAGES=50
	@$(MAKE) --no-print-directory net N_ARR=16 IMAGES=50

# Project B's targets, then Project 1's (MIXPREC_PLAN.md section 4: mp-all after Project B's targets), then
# Project 3's (APPROX_PLAN.md section 4: ax-all after earlier projects' targets)
all: check-tools train quant lint unit gemm-all xcheck-all net-all model-check sweep ablate synth stretch waves results mp-all ax-all

clean:
	rm -rf build
