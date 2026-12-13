# Project 3: approximate multipliers with error-aware retraining

Follow-on plan for the `int8-accel` repository. Start it after Project B (tag `project-b-final`). It does not need Project 1. Claude Code runs it on its own. The owner pastes the Project 3 kickoff prompt from `KICKOFF_PROMPTS.md` and pushes at the end.

**What gets built.**
- A library of approximate signed 8×8 multipliers for Project B's PE: truncated, Mitchell logarithmic, and DRUM.
- An exhaustive error characterisation of each one.
- Error-aware fine-tuning that recovers accuracy.
- A **runtime-configurable** DRUM PE whose accuracy level is chosen per layer through a register, with a per-layer configuration search.
- Area and Fmax on ECP5, measured without DSPs, because DSPs hide multiplier savings.

**Approximate, yet bit-exact.** The accelerator stays bit-exact. The golden model uses the same approximate product table as the RTL, so verification remains exact comparison. Only the arithmetic is approximate.

**Why.**
- It mirrors Ruhr University Bochum's approximate-computing work: its X-ReAp project on runtime-reconfigurable approximate architectures, and Salim Ullah's topics on approximate operators.
- It mirrors Fraunhofer IIS's training of networks against hardware errors.

**References for the README:**
- DRUM: Hashemi, Bahar and Reda, "DRUM: A Dynamic Range Unbiased Multiplier for Approximate Applications", ICCAD 2015.
- Mitchell's logarithmic multiplier (1962).
- One approximate-multiplier survey: arXiv 2301.12181.

---

## 0. Owner steps

1. Project B is complete (tag `project-b-final`).
2. Open `int8-accel` in VS Code with the usual model, advisor, Auto mode and `caffeinate -is`.
3. Paste the **Project 3 kickoff** prompt from `KICKOFF_PROMPTS.md`. If the session stops, use the resume prompt.
4. At the end, run `git push` and `git push --tags`.

No new tools are needed.

---

## 1. Definition of done

| # | Done when |
| --- | --- |
| AX-O1 | `AXM` parameter on `pe_mul`: `EXACT` (Project B, the default), `TRUNC4`, `TRUNC6`, `TRUNC8`, `MITCHELL`, `DRUM3`, `DRUM4`, `DRUM5`, and `DRUM_RC` (runtime-configurable). With `EXACT`, every Project B target is unchanged, cycle for cycle. |
| AX-O2 | Every fixed multiplier is verified in RTL against its Python model on all 65,536 signed input pairs. `DRUM_RC` is verified in all 4 of its settings. |
| AX-O3 | Error metrics per multiplier, from exhaustive enumeration and weighted by the real MNIST operand distribution: mean error distance (MED), mean relative error distance (MRED), normalised MED (NMED), maximum absolute error, bias and error rate. |
| AX-O4 | Accuracy for each multiplier on the full test set, before and after error-aware fine-tuning. |
| AX-O5 | RTL bit-exact: 200 random GEMMs per multiplier at N_ARR = 8, plus full-network inference on 100 images per multiplier, after fine-tuning. |
| AX-O6 | `DRUM_RC` per-layer search: all 64 configurations (4 settings per layer, 3 layers) with golden accuracy, and the best 3 checked in RTL on 100 images each. |
| AX-O7 | ECP5-85F, `-nodsp`: the PE alone for every multiplier, and the full accelerator at N_ARR = 8 for `EXACT`, `DRUM4` and `DRUM_RC`. LUT4, flip-flops and median Fmax over 5 seeds. |
| AX-O8 | Two plots, a README section, a `RESULTS.md` section and resume bullets, with every number from `results/ax_*.json`. Tagged `project-3-final`. |

---

## 2. Fixed design decisions

### 2.1 Sign handling and interface

- **Interface:** `pe_mul` keeps its interface: signed 8 × 8 in, signed 16 out. Every approximate variant uses sign-magnitude:
  - Take `|a|` and `|b|` (0..128, 8-bit unsigned).
  - Apply the unsigned approximate core.
  - Restore the sign, `s = sign(a) XOR sign(b)`.
  - A product whose approximate magnitude is 0 is 0, never −0.
  - The sign logic is exact. Only the unsigned core approximates.
- **Combination with Project 1:** `MP_IMPL ≠ NONE` together with `AXM ≠ EXACT` is unsupported. A generate-time check raises an elaboration error if both are set.

### 2.2 Unsigned cores (8 × 8 → 16 bits)

| Name | Definition |
| --- | --- |
| `TRUNCt` (t = 4, 6, 8) | The exact partial-product array, with every bit in result columns below t dropped. A constant compensation is then added: the rounded expected value of the dropped bits under uniform independent inputs. Compute this offline and store it as a localparam; the plan's Python model uses the same constant. |
| `MITCHELL` | Classic logarithmic multiplication. Leading-one positions are k₁ and k₂; the mantissas x₁ and x₂ are the bits below the leading one, as 7-bit fractions. If x₁ + x₂ < 1, the result is 2^(k₁+k₂) · (1 + x₁ + x₂); otherwise it is 2^(k₁+k₂+1) · (x₁ + x₂). Truncate to an integer. Either operand 0 gives 0. Document the exact fixed-point steps in `docs/ax/cores.md`. The RTL and the Python model must follow that document. |
| `DRUMk` (k = 3, 4, 5) | Per DRUM: from each operand, take the k bits starting at its leading one. If the operand is wider than k bits, force the lowest of those k bits to 1 (unbiasing). Multiply k × k exactly, then shift left by the total number of dropped bits. Operands of k bits or fewer pass through exactly. |
| `DRUM_RC` | One unit whose k ∈ {3, 4, 5, 8} is chosen at run time; k = 8 is exact. Write it as a single datapath with mode-dependent masking, not four multiplexed units. |

### 2.3 Runtime selection

`MODE[7:6]` = `AXK`, used only by `DRUM_RC`: `00` → k = 8 (exact), `01` → k = 5, `10` → k = 4, `11` → k = 3. With every other `AXM` value these bits are ignored and read 0, the same as Project B's reserved bits. `AXK` is registered at START and broadcast to every PE, so it can't change during a GEMM.

### 2.4 Golden model and training

- **Product tables:** `ml/ax/cores.py` builds a 256 × 256 signed product table per multiplier (indexed by the signed operands). It is generated from a Python model written from section 2.2, not from the RTL.
- **Integer reference:** `ml/ax/int_ax.py` calls `int_ref`'s API with the GEMM swapped for a table-based GEMM (`np.take`, `int64` sums). Everything else, including requantisation, comes from `int_ref`. With the `EXACT` table, its logits must equal `int_ref` on all 10,000 images.
- **Error-aware fine-tuning** (`ml/ax/finetune.py`):
  - Start from Project B's INT8 QAT model.
  - In the forward pass, each conv and FC computes the exact integer product sum plus an error term `Σ e(a, w)`, where `e = table − exact`. Gather it through `unfold` (im2col) and the error table, on integer tensors cast to float32 only for the PyTorch graph.
  - The backward pass uses the exact-product gradient (straight-through estimator).
  - Run 2 epochs at learning rate 1e-4, seed 0. If accuracy is still more than 1 point below `EXACT`, run 2 more epochs once.
  - Re-export the integer parameters per multiplier. Biases and scales may change; weights stay INT8.
- **`DRUM_RC` search:** for each of the 64 per-layer k configurations, fine-tune once with that configuration (1 epoch, cached), then record its golden accuracy. Cost proxy: the sum over layers of the MACs in that layer × the PE LUT count at that k, from AX6. Pick the 3 best points on the accuracy-against-cost front for RTL checks.

---

## 3. Phases

Every phase follows the same loop: do the tasks, run the acceptance step until it passes, update `PROGRESS.md`, and commit.

**Regression before each commit from AX2 on:** Project B's `make unit`, `make gemm COUNT=50` for N = 4, 8 and 16, and `make net N_ARR=8 IMAGES=20`, all with `AXM=EXACT`. Results and cycles must be identical. If Project 1 is complete, also run `mp-unit`.

### AX0: Start (30 min)

1. Read `PROGRESS.md`. Check for the `project-b-final` tag; if Project B is unfinished, finish it first.
2. Add the AX0–AX9 checklist and stub `ax-*` targets (section 4).

Acceptance: the Project B regression passes.

Commit: `ax phase 0: project 3 scaffolding`

### AX1: Python models and error characterisation (3 h)

1. Write `ml/ax/cores.py` (section 2.2) and `docs/ax/cores.md`, which gives the exact fixed-point steps of every core.
2. Self-test: each core's table is checked against a second, independent per-pair implementation in the test file. For DRUM and TRUNC, also check hand-worked examples written in the document.
3. Compute the error metrics:
   - exhaustively over all 65,536 signed pairs
   - weighted by the joint histogram of (activation, weight) operands collected from Project B's integer network on 1,000 training images
4. Write `results/ax_errors.json`.

Acceptance: the self-tests pass, and the JSON covers every multiplier.

Commit: `ax phase 1: approximate multiplier models and error characterisation`

### AX2: RTL multipliers and exhaustive unit tests (4 h)

1. Write `rtl/ax/mul_trunc.v`, `mul_mitchell.v`, `mul_drum.v` (parameter k) and `mul_drum_rc.v`, plus the sign-magnitude wrapper, all selected by `AXM` inside `pe_mul.v`. Add `AXK` to `regs.v`.
2. Write `tb/unit/tb_pe_mul_ax.sv`, which compares every RTL variant with its exported table on all 65,536 pairs. `DRUM_RC` is checked at all 4 k settings.
3. Run lint on every variant.

Acceptance: `make ax-unit` passes, and the Project B regression passes.

Commit: `ax phase 2: approximate multipliers in RTL, exhaustively verified`

### AX3: Accuracy before and after fine-tuning (3 h)

1. Write `ml/ax/int_ax.py`, and run the `EXACT` cross-check against `int_ref`.
2. Measure golden accuracy for every multiplier with Project B's parameters, without fine-tuning.
3. Fine-tune each multiplier per section 2.4 and re-measure.
4. Write `results/ax_accuracy.json`.

Acceptance: the cross-check passes, and accuracy is recorded before and after for every multiplier.

Commit: `ax phase 3: accuracy and error-aware fine-tuning per multiplier`

### AX4: RTL GEMMs and full network (3 h)

1. Extend `host/driver.py` with an `axm` and `axk` option and `scripts/gen_gemm_tests.py` with the matching golden tables.
2. Run 200 random GEMMs per multiplier at N_ARR = 8. Also run 50 at N = 4 and 50 at N = 16 for `DRUM4` and `DRUM_RC`.
3. Run full-network inference on 100 images per multiplier with its fine-tuned parameters, compared layer by layer against `int_ax`.

Acceptance: everything bit-exact.

Commit: `ax phase 4: approximate accelerator bit-exact on GEMMs and full network`

### AX5: Per-layer configuration with `DRUM_RC` (3 h)

1. Run the 64-configuration search per section 2.4, cached.
2. Write `results/ax_rc_search.json`.
3. RTL check of the best 3 configurations on 100 images each. The host sets `AXK` per layer.

Acceptance: 64/64 configurations recorded, and 300/300 inferences bit-exact.

Commit: `ax phase 5: runtime-configurable approximation, per-layer search`

### AX6: Synthesis (2 h)

1. PE alone (`syn/pe_wrap.v`) for all 9 multipliers with `synth_ecp5 -nodsp`, and nextpnr with seeds 1–5.
2. Full accelerator at N_ARR = 8 for `EXACT`, `DRUM4` and `DRUM_RC`, with `-nodsp`. Also run `EXACT` with DSPs as the reference point Project B reports.
3. Write `results/ax_synth.json`.

Acceptance: every cell has a value or a documented reason.

Commit: `ax phase 6: synthesis of approximate PEs and accelerator`

### AX7: Plots, README and results (2 h)

1. `docs/ax/pareto.png`: accuracy against PE LUTs, one point per multiplier, before and after fine-tuning, joined by an arrow.
2. `docs/ax/rc_search.png`: accuracy against the cost proxy for the 64 `DRUM_RC` configurations, with the front highlighted.
3. README section with:
   - each core in one paragraph with its formula
   - the sign-magnitude wrapper
   - why the design is approximate yet bit-exact
   - the fine-tuning method
   - a verification summary
   - limitations, including "LUTs are the cost proxy; ASIC power comes from Project C if it runs these PEs"
4. `RESULTS.md` section with tables and 3 resume bullets. Extend `make results`.

Acceptance: `make results` runs, and every number traces to `results/ax_*.json`.

Commit: `ax phase 7: approximate computing results, plots and README`

### AX8: Stretch goals (in order, 3 h each, skip any that fails twice)

| # | Goal | Measure |
| --- | --- | --- |
| S1 | **Layer sensitivity map:** apply DRUM3 to one layer at a time, and to each layer's first or last half of output channels | an accuracy heatmap, `docs/ax/sensitivity.png` |
| S2 | **Approximate accumulation:** a truncated lower-part-OR adder (LOA) for the accumulator's low bits, behind its own parameter, with golden support | accuracy and LUTs |
| S3 | **CIFAR-10:** only if Project B's S3 exists. Fine-tune and run RTL on 20 images for `DRUM4` and the best `DRUM_RC` configuration | accuracy against LUTs |

### AX9: Final (30 min)

Run `make clean && make all` from scratch; everything must pass. Then complete `PROGRESS.md`.

Commit: `ax phase 9: final`, then `git tag project-3-final`.

---

## 4. Makefile targets (added)

`ax-errors`, `ax-unit`, `ax-train`, `ax-gemm AXM=<v> N_ARR=<n> COUNT=<c>`, `ax-net AXM=<v> IMAGES=<i>`, `ax-rc-search`, `ax-synth`, `ax-results`, `ax-all`. `make all` runs `ax-all` after earlier projects' targets.

## 5. Risks and fallbacks

| Risk | Fallback |
| --- | --- |
| The Mitchell fixed-point details are ambiguous | The document from AX1 is the specification. RTL and Python both follow it, and the README states the choices. |
| Fine-tuning through the error table is too slow on CPU | Fine-tune conv2 and FC only, keeping conv1 exact, and log it. |
| `DRUM_RC` costs more LUTs than fixed DRUM5 plus a mux | Report it as found. That is a result too. |
| A multiplier fails exhaustive tests after 3 attempts | Drop that one, mark it "not completed", and continue. |

## 6. Honesty rules

These are the same as Project B's. In addition:
- The label "approximate" applies only to the arithmetic. Verification is exact.
- LUT counts use `-nodsp`, and the README says so.
- No power claims.
