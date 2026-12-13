# Project B: INT8 systolic-array CNN accelerator

Build plan for Claude Code in VS Code on macOS. Claude Code carries out every phase on its own, with no FPGA board and no Vivado. The owner (Adit) only does the one-time setup in section 0 and the final `git push`.

**The project in one paragraph.** Train a small CNN in PyTorch. Quantise it to INT8 with integer-only arithmetic. Write a bit-exact integer reference model. Design a parameterised output-stationary systolic-array GEMM accelerator in Verilog, with on-chip buffers, a requantisation unit and a register interface. Prove it bit-exact against the reference, from single multiply-accumulate units up to whole-network inference. Measure cycles, utilisation and data movement, validate an analytical performance model, and synthesise 4×4, 8×8 and 16×16 arrays with open-source tools. The result is a measured trade-off study across array size, precision and sparsity.

It backs all three research interests on the resume: digital design and hardware acceleration, efficient deep learning, and signal processing (fixed-point arithmetic).

**Revision 2 (13 Dec 2026).** Three follow-on projects now build on this repository: Project 1 (`MIXPREC_PLAN.md`), Project 3 (`APPROX_PLAN.md`) and Project 4 (`VIT_PLAN.md`). Project C (a separate `int8-asic` repository) imports this RTL. Changes from the first version:
- the multiplier sits in its own module, `pe_mul.v` (section 2.3)
- `MODE` bits 7..2 are reserved for the follow-on projects
- `ml/int_ref.py`, `host/driver.py` and `model/cycle_model.py` expose small documented APIs that the follow-on projects import
- the FP32 checkpoint is shared with Project 2 when that project trained it first (section 2.1)
- the final commit is tagged `project-b-final`

---

## 0. Owner setup (Adit, about 10 minutes, once)

1. **Command Line Tools.** In Terminal, run `git --version`. If macOS offers to install the Command Line Tools, click **Install** and wait until it finishes.
2. **Put the kit in place, with Terminal.**
   ```
   mkdir -p ~/Projects/int8-accel && cd ~/Projects/int8-accel
   unzip -o ~/Downloads/int8-accel-kit.zip
   ls -a        # expect .claude, CLAUDE.md, PROJECT_B_PLAN.md, MIXPREC_PLAN.md, APPROX_PLAN.md, VIT_PLAN.md, KICKOFF_PROMPTS.md, scripts
   ```
   This kit replaces the earlier `int8-accel.zip`. If you already unzipped that one and haven't started Project B, run the same commands: `unzip -o` overwrites the old files. If Project A sits in `~/Projects/riscv-pipeline`, the setup script reuses its FPGA tools and saves about 1 GB of downloading.
3. **Open the folder in VS Code.** Use **File > Open Folder…** and pick `int8-accel`.
4. **Claude Code extension.** Update to the latest version and sign in.
5. **Model and advisor** (optional, recommended):
   - Click the model name at the bottom of the prompt box, pick **Opus 5.5**, and set **Effort** to **High**.
   - If Fable needs the usage-credits consent, run `/model fable` first, then switch back to Opus 5.5.
   - Type `/advisor claude-fable-5-2`.
   - Check that the model name at the bottom of the prompt box says Opus 5.5.
6. **Permission mode.** Click the mode indicator under the prompt box and pick **Auto**. If Auto isn't offered, pick **Accept edits**: the allow list in `.claude/settings.json` covers the commands this plan uses.
7. **Keep the Mac awake.** Plug it in, keep the lid open, turn on **System Settings > Battery > Options… > Prevent automatic sleeping on power adapter when the display is off**, and optionally run `caffeinate -is` in a Terminal window.
8. **Start the run.** Paste the Project B kickoff prompt from `KICKOFF_PROMPTS.md`.
9. **If the session stops** (usage limit, sleep, closed window), open a new conversation and paste the resume prompt from `KICKOFF_PROMPTS.md`.
10. **At the end**, create an empty GitHub repo named `int8-accel` and run the push commands listed in `RESULTS.md`.

Disk space needed: about 3 GB (FPGA tools, Python with PyTorch, the MNIST and CIFAR-10 datasets).

---

## 1. Objectives and definition of done

| # | Objective | Done when |
| --- | --- | --- |
| O1 | Trained FP32 model | MNIST CNN (section 2.1) reaches at least 98.5% test accuracy. |
| O2 | INT8 integer-only model | Integer reference `ml/int_ref.py` reaches FP32 accuracy minus at most 0.5 points on the full 10,000-image test set (QAT allowed to get there). |
| O3 | Accelerator RTL | Parameterised N×N output-stationary systolic GEMM engine, requantisation unit, buffers, controller and registers (section 2.3), lint-clean. |
| O4 | Bit-exactness | RTL matches the integer reference bit for bit: unit level, 300 random GEMMs per array size, every layer, and 200 full MNIST inferences (logits and predictions) on the 8×8 array, 50 each on 4×4 and 16×16. |
| O5 | Performance | Cycles, MAC utilisation and bytes moved per layer and per inference for N = 4, 8, 16, from RTL simulation. |
| O6 | Analytical model | `model/cycle_model.py` predicts the RTL cycle count of every GEMM and layer within 2% (exact is the target). |
| O7 | Implementation | Yosys + nextpnr (Lattice ECP5-85F) LUT4, flip-flop, DSP and block-RAM use and Fmax for N = 4, 8, 16; Yosys xc7 estimate. Derived GOPS, inferences per second and GOPS per 1,000 LUTs. |
| O8 | ML ablations | Accuracy for FP32, INT8 PTQ, INT8 QAT, INT4-weight PTQ and QAT, and magnitude pruning at 50/75/90% sparsity. |
| O9 | Documentation | README with architecture diagrams, dataflow explanation, waveforms, results tables and one-command reproduction. `RESULTS.md` with all numbers and resume bullets. |
| O10 | Clean history | Local git repo, one commit per phase, nothing pushed. |

Out of scope: running on a real FPGA, power numbers (no macOS power estimator; Project C's LibreLane flow provides ASIC estimates), training on GPUs, and transformer models (Project 4 adds one).

---

## 2. Fixed design decisions

These are decided. Don't revisit them during the run. If one proves impossible, apply the fallback in section 7 and log it in `DECISIONS.md`.

### 2.1 Network and training (MNIST, primary workload)

| Layer | Shape | Output |
| --- | --- | --- |
| input | 1×28×28, pixels in [0, 1] | |
| conv1 | 8 filters, 3×3, stride 1, no padding, bias, ReLU | 8×26×26 |
| maxpool | 2×2, stride 2 | 8×13×13 |
| conv2 | 16 filters, 3×3, stride 1, no padding, bias, ReLU | 16×11×11 |
| maxpool | 2×2, stride 2 (floor) | 16×5×5 |
| fc | 400 → 10, bias, no activation | 10 logits |

- No batch normalisation (it keeps the integer pipeline simple).
- Adam, learning rate 1e-3, batch 64, 6 epochs, seed 0. Use MPS on Apple Silicon if available, else CPU. Quantisation and every integer step run on CPU.
- The checkpoint is saved to `ml/checkpoints/mnist_fp32.pt` and committed (it is about 20 KB).
- **Shared model.** If `../riscv-pipeline/model/xqdot/checkpoints/mnist_fp32.pt` exists (Project 2 trained the network first because this project didn't exist yet), copy it to `ml/checkpoints/mnist_fp32.pt` instead of training. Check that it loads into `ml/model.py` with matching shapes, and log the source. Both projects then use one network, so their results compare directly.

### 2.2 Quantisation scheme (integer-only inference)

- **Weights:** symmetric INT8, **per output channel**, scale `s_w[n] = max|w[n]| / 127`, zero point 0.
- **Activations:** symmetric INT8, **per tensor**, zero point 0. The scale comes from calibration on 1,000 training images, using the 99.99th percentile of absolute values.
- **Input:** `q_in = round(x × 127)`, so `s_in = 1/127` and values lie in [0, 127].
- **Bias:** INT32, `b_q[n] = round(b[n] / (s_in × s_w[n]))`.
- **Requantisation** per output channel, the same formula in Python and RTL:
  - real multiplier `M[n] = s_in × s_w[n] / s_out ≈ m[n] / 2^sh[n]`, with `m[n]` an unsigned 16-bit integer in [2^14, 2^15) and `sh[n]` in [0, 47]
  - `y = clamp( (acc + b_q[n]) × m[n] + 2^(sh[n]−1) ) >> sh[n], lo, hi )` using 64-bit intermediates and an arithmetic right shift. When `sh[n] = 0` there is no rounding term.
  - `[lo, hi] = [0, 127]` when ReLU follows, else [−128, 127]
- **Max pooling:** on INT8 values, exact.
- **Final FC:** outputs raw INT32 accumulators (`acc + b_q`). Prediction = argmax.
- **QAT**, used only if PTQ misses O2: fake-quant with a straight-through estimator using the same scale rules, 2 epochs at learning rate 1e-4, then re-derive the integer parameters.

### 2.3 Accelerator architecture

**The operation.** One GEMM per command:

`C[M×N] = post(A[M×K] · B[K×N] + bias[N])`

where `post` is either the requantisation from 2.2 (INT8 out, optional ReLU) or a raw INT32 output. A holds INT8 activations (rows are im2col patches), B holds INT8 weights (columns are output channels).

**Division of labour.**
- **Hardware:** the whole GEMM for any M, N and K within buffer capacity, including tiling over M and N, streaming over K, bias, requantisation and ReLU.
- **Host:** im2col, max pooling, layer sequencing and buffer loading. The host is the Python driver, through the simulation harness.
- Stretch goal S1 moves im2col and pooling into hardware.

**Systolic array.**
- N_ARR × N_ARR processing elements (PEs), parameter `N_ARR` in {4, 8, 16}.
- **Output-stationary:** A values enter from the left, one array row per row of the A tile, skewed by one cycle per row. B values enter from the top, one array column per column of the B tile, skewed by one cycle per column. Each PE holds an INT32 accumulator.
- **PE pipeline:** an INT8 × INT8 multiply registered into a 16-bit product, then a 32-bit accumulate (2 stages). The PE passes A to the right and B downward, each through one register.
- After the last K step plus skew and pipeline latency, results drain out one array row per cycle into the post-processing unit (PPU).
- **The PPU** has N_ARR lanes, a 2–3 stage pipeline (bias add, multiply by 16-bit `m`, rounding shift, clamp), INT8 or INT32 output.
- **Double buffering is not required.** Load, compute and drain are sequential per tile in the base design, which keeps the cycle model exact. Overlapping drain with the next tile's compute is stretch goal S2.

**On-chip buffers.** Synchronous-read RAMs, so they map to block RAM. Sizes are parameters, with defaults:

| Buffer | Contents | Default size |
| --- | --- | --- |
| A | INT8 activations, 4 per 32-bit word | 16 KiB |
| B | INT8 weights, 4 per word | 16 KiB |
| P | per-channel parameters, 2 words per channel: word 0 = `b_q` (INT32), word 1 = `{10'b0, sh[5:0], m[15:0]}` | 256 channels |
| C | output: INT8 packed 4 per word, or INT32 | 16 KiB |

Layout is row-major. The host pads M, N and K to multiples of 4 where needed. The hardware handles M and N that are not multiples of N_ARR by masking.

**Host bus.**
- Ports: `bus_addr[17:0]` (byte address), `bus_wdata[31:0]`, `bus_we`, `bus_re`, `bus_rdata[31:0]`, `bus_rvalid` (read data one cycle later), plus an `irq_done` output.
- Every access is one 32-bit word.

**Address map.**

| Range | Region |
| --- | --- |
| `0x00000–0x000FF` | registers |
| `0x10000` | A buffer |
| `0x20000` | B buffer |
| `0x30000` | C buffer |
| `0x38000` | P buffer |

**Registers.**

| Register | Meaning |
| --- | --- |
| `CTRL` | bit 0 START (self-clearing), bit 1 SOFT_RESET |
| `STATUS` | bit 0 BUSY, bit 1 DONE (write 1 to clear) |
| `DIM_M`, `DIM_N`, `DIM_K` | GEMM dimensions |
| `A_BASE`, `B_BASE`, `C_BASE`, `P_BASE` | word offsets into each buffer |
| `MODE` | bit 0 RELU, bit 1 RAW_INT32_OUT |
| `PERF_CYCLES` | cycles from START to DONE |
| `PERF_MAC_ACTIVE` | count of PE-cycles doing a useful multiply-accumulate |
| `PERF_STALLS` | cycles spent loading or draining |
| `ID` | constant `0x1A8C_0000 | N_ARR` |

**Other conventions**
- RTL is Verilog-2005: `` `default_nettype none ``, `clk`, active-high synchronous reset `rst`, one module per file.
- `N_ARR`, the buffer sizes and `PPU_STAGES` are module parameters.

**Extension hooks** (for Projects 1, 3, 4 and C; they cost nothing here):
- The multiply sits in its own combinational module, `rtl/pe_mul.v` (signed 8 × 8 → signed 16), instantiated by `pe.v`. Projects 1 and 3 swap it through a parameter.
- `MODE` bits 7..2 are reserved: they read as 0 and writes to them are ignored.
- `ml/int_ref.py` exposes, with docstrings, `gemm(A, B)`, `requant(acc, b_q, m, sh, lo, hi)`, `layer_params(npz)` and `run_network(npz, images, return_layers=False)`. Other modules import these and never copy them.
- `host/driver.py` exposes `run_gemm(A, B, params, mode, n_arr)`. It returns C and the PERF counters, so later projects can run any GEMM on the RTL without touching the network code.
- `model/cycle_model.py` exposes `gemm_cycles(M, N, K, n_arr, k_steps=None)`, where `k_steps` lets Project 1 override the number of K steps.

### 2.4 Verification approach (no cocotb)

To avoid fragile Python–simulator coupling on macOS, every test uses **files**:

1. **Python generates** the inputs and a command script.
2. **The simulator** runs the script and dumps the results:
   - Verilator is the default (C++ harness `tb/verilator/sim_main.cpp`).
   - Icarus is the cross-check (`tb/tb_top.sv`).
3. **Python compares** the dumps with the reference, bit for bit.

The command script (`*.cmd`) has one command per line:
```
W <addr hex> <data hex>          bus write
R <addr hex> <expect hex|*>      bus read, optional check
WAIT_DONE <max_cycles dec>       poll STATUS.DONE, fail on timeout
DUMP <addr hex> <nwords dec> <file>   read a range into a hex file
PERF <file>                      write PERF_* registers as JSON
END
```

Both simulators implement the same command set. Each run ends with exactly one line: `RESULT PASS|FAIL <reason>|TIMEOUT cycles=<n>`. Every run is capped by a global cycle limit (macOS has no `timeout` command).

### 2.5 Performance accounting

- **MACs** per GEMM = M·N·K. Utilisation = `PERF_MAC_ACTIVE` ÷ (`PERF_CYCLES` × N_ARR²).
- **Bytes moved** per layer: host-to-accelerator writes (A, B and P), plus accelerator-to-host reads (C), counted by the Python driver from the command script. Report the im2col inflation of A explicitly: A bytes ÷ the bytes of the raw input feature map.
- **Throughput:** peak GOPS = 2·N_ARR²·Fmax ÷ 10^9. Achieved GOPS = 2·MACs ÷ (cycles ÷ Fmax).
- **Latency per inference** = total accelerator cycles ÷ Fmax. It is labelled "accelerator compute only, host im2col/pooling not included". A second figure includes the bus-transfer cycles from the command script at one word per cycle.

---

## 3. Repository layout

```
int8-accel/
├── CLAUDE.md  PROJECT_B_PLAN.md  MIXPREC_PLAN.md  APPROX_PLAN.md  VIT_PLAN.md  KICKOFF_PROMPTS.md
├── PROGRESS.md  DECISIONS.md  RESULTS.md  README.md
├── Makefile  .gitignore  .claude/settings.json
├── ml/
│   ├── model.py  train.py  quantize.py  int_ref.py  qat.py  ablate.py  export.py
│   └── checkpoints/              small .pt files (committed)
├── rtl/
│   ├── pe.v  pe_mul.v  systolic_array.v  ppu.v  sram_sp.v  buffers.v
│   ├── controller.v  regs.v  accel_top.v  accel_defines.vh
├── tb/
│   ├── unit/                     Icarus testbenches for pe, ppu, sram
│   ├── tb_top.sv                 Icarus command-script testbench
│   └── verilator/sim_main.cpp    Verilator command-script harness
├── host/
│   ├── driver.py                 builds command scripts: loads, registers, start, dump
│   ├── im2col.py  tiling.py  run_network.py
├── model/cycle_model.py          analytical cycle and traffic model
├── scripts/                      setup_macos.sh (provided), gen_gemm_tests.py, compare.py,
│                                 run_sweep.py, synth_report.py, vcd_to_png.py, make_results.py
├── syn/                          accel_wrap.v, ecp5.ys, xc7.ys
├── docs/  results/
├── build/  data/  tools/  .venv/  (git-ignored)
```

---

## 4. Toolchain (macOS, no sudo, no Homebrew)

`scripts/setup_macos.sh` installs everything inside the repo:

| Tool | Used for |
| --- | --- |
| OSS CAD Suite (Yosys, nextpnr-ecp5, Icarus Verilog, Verilator, GTKWave). Reused from `../riscv-pipeline/tools` if present. | simulation, lint, synthesis, place and route |
| `uv` + a private Python 3.12 in `tools/python` | Python environment without touching the system Python |
| `.venv` with PyTorch, torchvision, NumPy, matplotlib | training, quantisation, reference model, plots |
| MNIST and CIFAR-10 in `data/` (downloaded by torchvision) | datasets |
| Xcode Command Line Tools (`clang++`, `make`, `git`) | Verilator builds |

**Intel Macs:** PyTorch's last release for macOS on Intel is 2.2.2, so the script installs `torch==2.2.2`, `torchvision==0.17.2` and `numpy<2` there. Apple Silicon gets current versions. The code must work with both: avoid PyTorch APIs newer than 2.2.

The Makefile sets the environment itself:
```make
export PATH := $(CURDIR)/tools/oss-cad-suite/bin:$(PATH)
PY := $(CURDIR)/.venv/bin/python
```

---

## 5. Makefile targets

| Target | Does |
| --- | --- |
| `make check-tools` | versions of yosys, nextpnr-ecp5, iverilog, verilator, python, torch; fails if any is missing |
| `make train` | trains the FP32 model (skips if the checkpoint exists, unless `FORCE=1`) |
| `make quant` | PTQ (and QAT if needed), integer reference accuracy, export of layer parameters |
| `make lint` | `verilator --lint-only -Wall` on `accel_top` for N_ARR = 4, 8, 16 |
| `make unit` | PE, PPU and SRAM unit tests |
| `make gemm N_ARR=<n> COUNT=<c>` | random GEMM bit-exact tests |
| `make net N_ARR=<n> IMAGES=<i>` | full-network RTL inference vs the integer reference |
| `make model-check` | analytical model vs RTL cycle counts |
| `make sweep` | performance sweep over N_ARR = 4, 8, 16 |
| `make ablate` | ML ablations (precision, pruning) |
| `make synth` | ECP5 and xc7 for N_ARR = 4, 8, 16 |
| `make waves` | waveform PNGs |
| `make results` | regenerates `RESULTS.md` and the README results section |
| `make all` | everything, in order |
| `make clean` | removes `build/` only |

---

## 6. Phases

Every phase follows the same loop:
1. Do the tasks.
2. Run the acceptance command until it passes.
3. Update `PROGRESS.md`.
4. Commit with the message given.

Time boxes are guides. From Phase 4 on, every phase also reruns `make unit`, `make gemm COUNT=50` for all three array sizes, and the previous phase's acceptance before committing.

### Phase 0: Bootstrap (1 h)

1. Run `bash scripts/setup_macos.sh`. It is idempotent, so re-running it is safe.
2. `git init` (keep the provided `.gitignore`).
3. Create the layout from section 3, and a Makefile with every target from section 5 (stubs until their phase).
4. Create `PROGRESS.md` (a checklist of every phase and task in this plan) and `DECISIONS.md`.

Acceptance: `make check-tools` passes, and `.venv/bin/python -c "import torch, torchvision, numpy"` works.

Commit: `phase 0: repo skeleton, toolchain, makefile`

### Phase 1: FP32 model (1.5 h)

1. Write `ml/model.py` (the network in 2.1) and `ml/train.py` (seeded, MPS or CPU, logs per-epoch accuracy to `results/train_mnist.json`).
2. Train, save the checkpoint, and record the test accuracy.

Acceptance: test accuracy ≥ 98.5%. If it falls short, train 4 more epochs at learning rate 5e-4, and log it.

Commit: `phase 1: FP32 MNIST CNN`

### Phase 2: Quantisation and integer reference (4 h)

1. Write `ml/quantize.py`: calibration, per-channel weight scales, `b_q`, and `m`/`sh` derivation exactly as in 2.2. Assert every `m` lies in [2^14, 2^15) and every `sh` in [0, 47].
2. Write `ml/int_ref.py`: integer-only inference with NumPy `int64` arithmetic:
   - im2col → GEMM → bias → requantise → ReLU clamp → maxpool, with the final FC giving raw INT32
   - a function per layer that returns the intermediate tensors, used later to compare RTL layer by layer
   - written so the GEMM and requantisation functions are reused by `compare.py` and `model/cycle_model.py`, never re-implemented
3. Evaluate the integer reference on all 10,000 test images. Report the FP32 accuracy, the INT8 accuracy, and the prediction agreement with a PyTorch fake-quant model.
4. If the drop exceeds 0.5 points, write `ml/qat.py`, run QAT and re-export.
5. Write `ml/export.py`, which writes `build/export/mnist_int8.npz` (all integer tensors and parameters) and a JSON summary to `results/quant_mnist.json`.
6. Unit-test the requantisation function in Python: 100,000 random vectors against an independent formulation with Python integers, including the extremes: `acc` near ±2^31, `sh = 0` and `sh = 47`, negative values with rounding.

Acceptance: INT8 accuracy is within 0.5 points of FP32, and the requantisation self-test passes.

Commit: `phase 2: INT8 quantisation and integer reference`

### Phase 3: RTL building blocks (3 h)

1. Write `pe_mul.v`, `pe.v`, `ppu.v` (pipelined, `PPU_STAGES` parameter), `sram_sp.v` (synchronous read, byte enables, `$readmemh`-free), `buffers.v` and `accel_defines.vh`.
2. Write Icarus unit testbenches, driven by Python-generated vector files:
   - `pe_mul`: all 65,536 input pairs, exhaustively.
   - PE: 10,000 random multiply-accumulate sequences, plus accumulator wrap behaviour documented (INT32 wraps, but legal layer sizes never overflow; assert that in Python with a worst-case bound for each layer).
   - PPU: 100,000 vectors against the Python requantisation function, both modes, every edge from Phase 2.
   - SRAM: write and read patterns, byte enables.

Acceptance: `make unit` passes, and `make lint` is clean for these modules.

Commit: `phase 3: PE, PPU and buffers with unit tests`

### Phase 4: Systolic GEMM engine, controller, registers (8 h)

1. Write `systolic_array.v` (generate loops, skew registers at the edges), `controller.v` and `regs.v`.
   - The controller has an explicit state machine with these states: IDLE, LOAD_PARAMS, TILE_SETUP, STREAM (K steps plus skew), FLUSH, DRAIN (through the PPU into C), NEXT_TILE, DONE.
   - It handles any M, N and K that fit the buffers, with masking for partial tiles.
   - It keeps the performance counters.
2. Write `accel_top.v`, the command-script harnesses (`tb/verilator/sim_main.cpp` and `tb/tb_top.sv`), `host/driver.py` (builds command scripts) and `scripts/compare.py`.
3. Write `scripts/gen_gemm_tests.py`: random GEMMs with M, N, K drawn from {1, 2, 3, N_ARR−1, N_ARR, N_ARR+1, 2·N_ARR+3, random up to the buffer limits}, random INT8 data, random per-channel parameters from realistic ranges, both output modes, and ReLU on and off.

Acceptance:
- `make gemm N_ARR=8 COUNT=300`, `make gemm N_ARR=4 COUNT=300` and `make gemm N_ARR=16 COUNT=300` all pass bit-exact.
- Icarus agrees with Verilator on 20 of those cases.
- `make lint` is clean for all three sizes.

Commit: `phase 4: systolic GEMM engine with controller, bit-exact on random GEMMs`

### Phase 5: Whole-network inference on the accelerator (5 h)

1. Write `host/im2col.py` and `host/tiling.py`, which split any layer that exceeds buffer capacity into several GEMM commands, plus `host/run_network.py`:
   - For each layer: build A with im2col, load A, B and P, run the GEMM, dump C, max-pool on the host, and continue.
   - The final FC uses RAW_INT32_OUT.
   - It records per-layer cycles, utilisation and bytes moved.
2. **Layer-by-layer bit-exactness:** every intermediate tensor must equal `int_ref`'s.
3. `make net N_ARR=8 IMAGES=200`: compare all logits and predictions, and record the per-image and per-layer performance in `results/net_N8.json`.
4. Run `make net` for N_ARR = 4 and 16 with `IMAGES=50`.
5. **Accuracy reporting:** RTL predictions on the 200 images must match `int_ref` exactly. The headline accuracy is `int_ref`'s accuracy on all 10,000 images, labelled "bit-exact with RTL on the 200-image sample".

Acceptance: 200/200 on N8 and 50/50 on N4 and N16, with every layer bit-exact.

Commit: `phase 5: full MNIST inference on the accelerator, bit-exact`

### Phase 6: Analytical model (2 h)

1. Write `model/cycle_model.py`, which predicts cycles per GEMM from M, N, K, N_ARR and the pipeline depths, in closed form derived from the controller's state machine. It also predicts bytes moved and utilisation.
2. `make model-check` compares predictions with the `PERF_CYCLES` of every GEMM test and every network layer for all three sizes, and writes `results/model_check.json` (mean and max error).

Acceptance: max error ≤ 2%, with 0 the target. Any remaining error is explained in `DECISIONS.md`.

Commit: `phase 6: analytical cycle model validated against RTL`

### Phase 7: Performance sweep and ML ablations (3 h)

1. `make sweep`, for N_ARR = 4, 8, 16: cycles per inference, per-layer utilisation, bytes moved and im2col inflation. Also use the analytical model to extrapolate N_ARR = 32 (labelled "model only").
2. Write `ml/ablate.py`, accuracy on the full test set for:
   - FP32
   - INT8 PTQ
   - INT8 QAT (always run here, even if Phase 2 didn't need it)
   - INT4-weight PTQ and QAT (weights in [−7, 7], activations INT8)
   - global magnitude pruning at 50, 75 and 90% sparsity with a 1-epoch fine-tune, then INT8 PTQ

   For pruning, record the zero fraction per layer and the theoretical MAC reduction if zero weights were skipped (labelled "potential; hardware does not skip zeros").
3. Write everything to `results/sweep.json` and `results/ablation.json`.

Acceptance: both files are complete, and every number in them was produced by these scripts.

Commit: `phase 7: array-size sweep and precision/pruning ablations`

### Phase 8: Synthesis (3 h)

1. Write `syn/accel_wrap.v`: `accel_top` with every bus input and output registered, so timing is register to register, plus a clock and a synchronous reset.
2. ECP5: run `synth_ecp5 -top accel_wrap`, then `nextpnr-ecp5 --85k --package CABGA381 --speed 6 --freq 100 --timing-allow-fail` with seeds 1–5, for N_ARR = 4, 8 and 16. Record:
   - LUT4, flip-flops, MULT18X18D DSPs and EBR block RAMs
   - the median and best Fmax
   - whether multipliers went to DSPs or LUTs
3. xc7: run `synth_xilinx -family xc7` and record the LUT, flip-flop, DSP48 and RAMB counts, labelled "Yosys estimate, no place and route".
4. Compute peak GOPS, achieved GOPS on MNIST, inferences per second (compute only, and with bus transfers), and GOPS per 1,000 LUTs, for each size.
5. Write `results/synth.json` and keep the raw logs in `results/synth_logs/`.

Fallbacks:
- If N16 fails to place on the 85F, record it as not fitting and try `PPU_STAGES=3` or smaller buffers. Log every change.
- If timing is very low (under 40 MHz), add a pipeline register in the PE's accumulate path, revalidate Phases 4–6, and log it.

Acceptance: `results/synth.json` covers all three sizes, and each size has a result or a documented reason.

Commit: `phase 8: ECP5 and xc7 implementation results`

### Phase 9: Waveforms, diagrams and README (2.5 h)

1. Write `scripts/vcd_to_png.py`, then `make waves`. Render a small 2×2 GEMM on a 4×4 array showing the skewed A/B wavefronts, the accumulation and the drain through the PPU into `docs/wave_systolic.png`, and a register-level START → BUSY → DONE sequence into `docs/wave_control.png`.
2. Write `README.md`:
   - a summary with the headline numbers
   - Mermaid diagrams: top-level block diagram, PE structure, controller state machine
   - the dataflow explanation with the skew
   - the quantisation scheme and its formulas
   - the verification ladder (unit → GEMM → layer → network) with pass counts
   - results tables (generated)
   - limitations, and "Reproduce on macOS": `bash scripts/setup_macos.sh && make all`
3. Write `scripts/make_results.py` so every number shown comes from `results/*.json`.

Acceptance: `make waves` and `make results` run cleanly, the PNGs are each under 400 KB, and the Mermaid blocks are fenced as `mermaid`.

Commit: `phase 9: waveforms, diagrams, README`

### Phase 10: Stretch goals (in order; 3 h each; skip any that fails twice)

Each goal sits behind a parameter, default off, so the base results stay reproducible. Each passes the full regression before its commit.

| # | Goal | Measure |
| --- | --- | --- |
| S1 | **Hardware im2col and maxpool:** an address generator reads the raw feature map from the A buffer, so the host loads only the un-inflated input, plus a pooling unit on the output path | bytes moved and end-to-end cycles before and after; bit-exactness preserved |
| S2 | **Double buffering:** drain one tile while the next computes | cycles and utilisation before and after; analytical model updated |
| S3 | **CIFAR-10 workload:** a small CNN (conv 3→16, conv 16→32, conv 32→32, two maxpools, FC), FP32 and INT8 accuracy, RTL bit-exact on 20 images with N_ARR = 8 | accuracy, cycles, utilisation |
| S4 | **Weight-stationary variant:** same interface, alternative dataflow module | cycles, utilisation, LUT/FF and Fmax compared with output-stationary at N_ARR = 8 |
| S5 | **Comparison with Project A:** only if `../riscv-pipeline/results/bench.json` exists and its simulator builds. If `../riscv-pipeline/results/xqdot_mnist.json` exists, read Project 2's CPU numbers from it instead of re-running anything. Otherwise compile the same INT8 MNIST inference in C for RV32IM (`int_ref` semantics, bit-exact output), and build and run it with `../riscv-pipeline`'s own Makefile targets. They write only to its git-ignored `build/` folder. Never edit its tracked files | cycles per inference on the CPU vs the accelerator, and the speedup at each core's own median Fmax |

Each finished goal gets `results/stretch_<id>.json`, a section in `RESULTS.md`, and a commit `phase 10.<id>: <name>`.

### Phase 11: Final report (45 min)

1. Run `make clean && make all` from scratch (training is skipped when the checkpoint exists). Every target must pass.
2. Complete `RESULTS.md`:
   - headline table per array size: LUT4, flip-flops, DSPs, BRAMs, Fmax, peak and achieved GOPS, inferences per second, utilisation
   - accuracy table: FP32, INT8, INT4, pruning
   - per-layer table at N_ARR = 8
   - analytical model error
   - verification summary
   - toolchain versions and target parts
   - limitations
3. Write 3 resume bullet options in `RESULTS.md`, using measured numbers only. For example:
   > Designed a parameterised INT8 output-stationary systolic-array CNN accelerator in Verilog (4×4 to 16×16 PEs) with fused requantisation; bit-exact against an integer-only PyTorch-derived reference on 200 full MNIST inferences ([acc]% INT8 accuracy, [d] points below FP32); [x] GOPS at [f] MHz on Lattice ECP5 (nextpnr), [u]% MAC utilisation; analytical cycle model within [e]% of RTL.
4. Add the "Push to GitHub" section with the exact commands for the owner:
   ```
   git remote add origin https://github.com/<username>/int8-accel.git
   git branch -M main
   git push -u origin main
   ```
5. Mark everything done in `PROGRESS.md`.

Commit: `phase 11: final results and report`, then `git tag project-b-final`.

---

## 7. Risks and fallbacks

| Risk | Fallback |
| --- | --- |
| A tool or Python package fails to download | Rerun the setup script after 2 minutes (it resumes). If torchvision's dataset download fails, retry once, then log it. |
| PTQ accuracy drop above 0.5 points | QAT (Phase 2.4). If still short, use the 99.9th percentile for activation calibration and log it. |
| The `m` and `sh` derivation leaves a channel with tiny scales (`sh` > 47) | Clamp `sh` to 47, scale `m` accordingly, log the channel. Accuracy is still measured with the clamped value. |
| An off-by-one in skew or drain | Debug on a 4×4 array with a 2×2×2 GEMM and the waveform. Never weaken the comparison. |
| Verilator rejects a testbench construct | Move the logic into `sim_main.cpp`. |
| A layer exceeds the buffers | `host/tiling.py` splits it into several GEMM commands. |
| N16 doesn't fit or meet timing | See the Phase 8 fallbacks; report it honestly. |
| A session stops | `PROGRESS.md` and the git log let the next session resume. |
| A stretch goal breaks the base design | Keep it behind its parameter (off by default). If that isn't possible, `git revert` it and record "not completed". |

---

## 8. Honesty rules for numbers

- Every number in `README.md` and `RESULTS.md` comes from a file in `results/` that a script produced.
- Fmax is labelled "nextpnr post-route estimate, Lattice ECP5-85F, speed grade 6", with the seed count. The xc7 figures are labelled "Yosys synthesis estimate, no place and route".
- Throughput and latency say whether host work and bus transfers are included.
- There are no power or energy numbers.
- The headline accuracy says it comes from the integer reference, which is bit-exact with the RTL on the simulated sample.
- Nothing claims to have run on real hardware.
