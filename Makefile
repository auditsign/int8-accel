# Project B: INT8 systolic-array CNN accelerator.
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

.PHONY: all check-tools train quant lint unit gemm xcheck net model-check sweep ablate \
        synth waves results clean help

help:
	@echo "targets: check-tools train quant lint unit gemm net model-check sweep ablate synth waves results all clean"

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

ablate:
	@echo "ablate: not implemented yet (phase 7)"; exit 1

# ------------------------------------------------------------------ RTL
RTL := $(sort $(wildcard rtl/*.v))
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
gemm: $(BUILD)/export/mnist_int8.npz
	@$(PY) scripts/test_regs.py --n-arr $(N_ARR)
	@$(PY) scripts/gen_gemm_tests.py --n-arr $(N_ARR) --count $(COUNT) --seed $(SEED)
	@$(PY) scripts/run_gemm_tests.py --n-arr $(N_ARR)
	@$(PY) scripts/compare.py gemm --n-arr $(N_ARR)

# Icarus vs Verilator on the first XCOUNT tests of the last `make gemm` (C and PERF identical).
XCOUNT ?= 20
xcheck:
	@$(PY) scripts/run_gemm_tests.py --n-arr $(N_ARR) --sim icarus --subset $(XCOUNT)
	@$(PY) scripts/compare.py xcheck --n-arr $(N_ARR)

net:
	@echo "net: not implemented yet (phase 5)"; exit 1

model-check:
	@echo "model-check: not implemented yet (phase 6)"; exit 1

sweep:
	@echo "sweep: not implemented yet (phase 7)"; exit 1

synth:
	@echo "synth: not implemented yet (phase 8)"; exit 1

waves:
	@echo "waves: not implemented yet (phase 9)"; exit 1

results:
	@echo "results: not implemented yet (phase 9)"; exit 1

# ------------------------------------------------------------------ everything
all: check-tools train quant lint unit gemm net model-check sweep ablate synth waves results

clean:
	rm -rf build
