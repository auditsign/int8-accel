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

.PHONY: all check-tools train quant lint unit gemm net model-check sweep ablate \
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
lint:
	@echo "lint: not implemented yet (phase 3)"; exit 1

unit:
	@echo "unit: not implemented yet (phase 3)"; exit 1

gemm:
	@echo "gemm: not implemented yet (phase 4)"; exit 1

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
