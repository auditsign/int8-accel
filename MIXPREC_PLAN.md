# Project 1: runtime-reconfigurable mixed-precision PE (8/4/2-bit)

Follow-on plan for the `int8-accel` repository. Start it only after Project B is finished, with its final commit tagged `project-b-final`. Claude Code carries it out on its own. The owner pastes the Project 1 kickoff prompt from `KICKOFF_PROMPTS.md` and pushes at the end.

**What gets built.** Project B's processing element (PE) is extended so that one 8-bit operand lane carries one INT8 pair, two INT4 pairs or four INT2 pairs. The precision is chosen per GEMM through a register, so each layer can run at its own precision. The work also includes:
- mixed-precision quantisation-aware training (QAT), with an exhaustive search over all 27 per-layer precision configurations of the MNIST CNN
- two PE implementations (multiplexed and brick-based), compared on area and Fmax
- bit-exact RTL verification in every mode
- a validated cycle model, and an accuracy-versus-cycles Pareto front

**Why.**
- It mirrors Ruhr University Bochum's open topic on runtime-reconfigurable mixed-precision multipliers in a QNN accelerator.
- It covers TUM EDA's mixed-precision quantisation work.
- It covers Fraunhofer IIS's work on sub-4-bit weights.
- The closest well-known design is Bit Fusion (Sharma et al., ISCA 2018). The README must explain the difference. Bit Fusion widens the datapath so throughput grows with the square of the bit-width reduction. This design keeps Project B's 8-bit buses, so throughput grows linearly (2× at INT4, 4× at INT2) and no buffer or bus changes are needed. Stretch goal S1 models the Bit Fusion-style alternative.

---

## 0. Owner steps

1. Project B is complete: `git tag` lists `project-b-final`.
2. Open the `int8-accel` folder in VS Code, with the same model, advisor, Auto mode and `caffeinate -is` as for Project B.
3. Paste the **Project 1 kickoff** prompt from `KICKOFF_PROMPTS.md`. If a session stops, paste the resume prompt.
4. At the end, run `git push` and `git push --tags`.

No new tools or downloads are needed.

---

## 1. Definition of done

| # | Done when |
| --- | --- |
| MP-O1 | Three PE variants exist behind `MP_IMPL`: `NONE` (Project B, the default), `MUX` and `BRICK`. All Project B targets still pass with `MP_IMPL=NONE`, with identical results and cycle counts. |
| MP-O2 | `MUX` and `BRICK` pass exhaustive unit tests in all three modes, and 200 random GEMMs per mode at N_ARR = 4, 8 and 16. |
| MP-O3 | All 27 per-layer precision configurations have QAT accuracy on the full 10,000-image test set, from the golden integer model. |
| MP-O4 | Full-network RTL inference is bit-exact on 100 images for 6 configurations (8/8/8, 4/4/4, 2/2/2 and the 3 best Pareto points), at N_ARR = 8 with `BRICK`. |
| MP-O5 | The cycle model predicts every MP GEMM and layer within 2% (exact is the target). It reports cycles, bytes moved and weight bytes for all 27 configurations. |
| MP-O6 | ECP5-85F results for the PE alone (`NONE`, `MUX`, `BRICK`, each with DSPs allowed and with `-nodsp`) and for the full accelerator at N_ARR = 8 (`NONE` and `BRICK`): LUT4, flip-flops, DSPs and median Fmax over 5 seeds. |
| MP-O7 | README section, `RESULTS.md` section, Pareto plot and resume bullets, every number from `results/mp_*.json`. Tagged `project-1-final`. |

---

## 2. Fixed design decisions

### 2.1 Precision modes

`MODE[3:2]` = `PREC`. Bits 7..6 stay reserved for Project 3 and must keep reading 0.

| PREC | Name | Pairs per lane | A operand (activations) | B operand (weights) |
| --- | --- | --- | --- | --- |
| `00` | P8 | 1 | signed INT8, exactly as in Project B | signed INT8 |
| `01` | P4 | 2 | **unsigned** 4-bit, 0..15 | signed 4-bit, −8..7 (the network uses −7..7) |
| `10` | P2 | 4 | **unsigned** 2-bit, 0..3 | signed 2-bit, −2..1 (the network uses ternary −1, 0, 1) |
| `11` | reserved | – | the GEMM completes with all-zero output and sets `STATUS.ERR` (bit 2) | – |

A is unsigned in P4 and P2 because every GEMM input in this network is non-negative: input pixels, post-ReLU values and pooled values. With zero point 0, unsigned lanes give twice the range for free. P8 keeps Project B's semantics bit for bit.

**Packing.** Inside each byte, lane j occupies bits `[j·b + b − 1 : j·b]` (b = 4 or 2). Lane 0 holds the lower K index. A rows (im2col patches) and B columns are packed along K in exactly the same way. The host pads K to a multiple of 4 × (8 / b), so rows stay word-aligned. Padding values are 0.

**K steps.** `DIM_K` stays the logical K. The controller streams `k_steps = ceil(K / pairs_per_lane)` byte steps. Masking, tiling over M and N, skew and drain are unchanged.

**Output clamp.** `MODE[5:4]` = `OUT_PREC` sets the ReLU clamp ceiling for the next layer's activation format: `00` → [0, 127], `01` → [0, 15], `10` → [0, 3]. It only applies when ReLU is on, and without ReLU the range is [−128, 127] as in Project B. Outputs stay one value per byte in C. The host repacks them while building the next layer's im2col, as it already does for pooling. The final FC stays RAW_INT32.

### 2.2 PE implementations (`MP_IMPL` parameter on `pe`)

| Value | Structure |
| --- | --- |
| `NONE` | Project B's `pe_mul` (signed 8 × 8). `PREC` is ignored, and only P8 is legal. |
| `MUX` | Three separate multiplier groups, muxed by `PREC`: one signed 8×8; two u4×s4; four u2×s2. The group's products are summed into the existing 16-bit product register (17 bits is enough in every mode; size it from the worst case and assert it). |
| `BRICK` | A shared array of 16 two-bit "bricks". Each operand byte is split into four radix-4 digits. Each digit is sign- or zero-extended to 3 bits according to the mode: in P8 only the top digit is signed; in P4 the top digit of each B nibble is signed; in P2 every B digit is signed; A digits are unsigned in P4 and P2. Each brick multiplies one extended A digit by one extended B digit (3-bit signed × 3-bit signed). Shift-and-add trees select by mode: all 16 bricks with shifts 4^(i+j) give one INT8 product; in P4, the 4 bricks of each nibble pair form two u4×s4 products (8 bricks used); in P2, 4 diagonal bricks form four u2×s2 products. |

The 2-stage PE pipeline from Project B (product register, then 32-bit accumulate) is kept. The INT32 accumulator is shared across lanes, because the lanes are partial sums of the same dot product.

Rule for the area report: `-nodsp` runs measure logic honestly. ECP5 DSPs hide multiplier area, so the README must show both runs and say which one each conclusion uses.

### 2.3 Quantisation for P4 and P2

- **Bit widths per layer:** `cfg = (b_conv1, b_conv2, b_fc)`, each in {8, 4, 2}. Weights and activations of one GEMM share its b, because the lanes pair them. The activation width of a layer's **input** is that layer's b: the input image for conv1, and the pooled output of the previous layer otherwise.
- **Activations (b < 8):** unsigned, per tensor, zero point 0. `s_a = p99.99(|x|) / (2^b − 1)` from calibration on 1,000 training images. The input image is `q_in = round(x × (2^b − 1))`.
- **Weights:**
  - b = 8: per channel, `max|w| / 127` (Project B).
  - b = 4: per channel, `max|w| / 7`.
  - b = 2: ternary per output channel, following the Ternary Weight Networks rule. The threshold is `Δ_n = 0.7 · mean|w_n|`, and the weight is `q = sign(w)` if `|w| > Δ_n`, else 0. The scale `s_w[n]` is the mean of `|w|` over the weights that survive the threshold.
- **Requantisation:** the same `m`/`sh` formula and ranges as Project B, section 2.2. The clamp ceiling is the next layer's `2^b − 1` (section 2.1). Assert the `m` and `sh` ranges.
- **QAT:** start from `ml/checkpoints/mnist_fp32.pt`, with fake-quant on weights and activations and a straight-through estimator.
  - Run 3 epochs at learning rate 1e-4, seed 0.
  - For configurations containing a 2-bit layer, if accuracy is below 95%, run 3 more epochs once.
  - That's the whole menu. Never tune on the test set.
- **Golden model:** `ml/mp/int_mp.py` extends `ml/int_ref.py` through its API: packing, unpacking, lane semantics and the configurable clamp, all in NumPy `int64`. With cfg = (8, 8, 8), its logits must equal `int_ref.run_network` on all 10,000 images.

### 2.4 Cycle and traffic model

- Extend `model/cycle_model.py` through `gemm_cycles(..., k_steps=…)`. Never fork the formulas.
- Bytes moved: A and B shrink by a factor of 8 / b after packing. P and C are unchanged, because C stays one value per byte.
- Weight memory per configuration is the sum of the packed B bytes.
- Validate against `PERF_CYCLES` for every MP GEMM test and network layer.

---

## 3. Phases

Every phase follows the same loop: do the tasks, run the acceptance step until it passes, update `PROGRESS.md`, and commit with the message given.

**Regression before every commit from MP2 on:** Project B's `make unit`, `make gemm COUNT=50` for N = 4, 8 and 16, and `make net N_ARR=8 IMAGES=20`, all with `MP_IMPL=NONE`. Cycle counts must be identical to Project B's committed results, and results must be bit-exact.

### MP0: Start (30 min)

1. Read `PROGRESS.md` and check for the `project-b-final` tag. If Project B is unfinished, finish it first, following `PROJECT_B_PLAN.md`.
2. Add a Project 1 checklist (MP0–MP9) to `PROGRESS.md`, and add stub `mp-*` Makefile targets (section 4).

Acceptance: `make check-tools` passes, and the Project B regression passes.

Commit: `mp phase 0: project 1 scaffolding`

### MP1: Golden model and QAT for all 27 configurations (4 h)

1. Write `ml/mp/quant_mp.py`, `ml/mp/qat_mp.py` and `ml/mp/int_mp.py` per section 2.3.
2. Run the cross-check: cfg (8, 8, 8) gives logits identical to `int_ref`.
3. Run QAT for all 27 configurations, cached per configuration so a resumed session skips finished ones. Record in `results/mp_configs.json`, for each configuration:
   - accuracy on all 10,000 test images
   - epochs used
   - weight bytes
   - the `m` and `sh` ranges
4. Write a self-test: 100,000 random lane vectors per mode, checked against an independent Python-integer formulation of the packed dot product.

Acceptance: 27/27 configurations recorded, the cross-check passes, and the self-test passes.

Commit: `mp phase 1: mixed-precision golden model and QAT for 27 configurations`

### MP2: PE variants and unit tests (4 h)

1. Add `MP_IMPL`, `rtl/mp/pe_mul_mux.v` and `rtl/mp/pe_mul_brick.v` per section 2.2. Wire `PREC` from `MODE` into every PE (registered and broadcast, so it can't change mid-GEMM).
2. Write `tb/unit/tb_pe_mul_mp.sv`. It runs exhaustively for each variant:
   - P8: all 65,536 pairs
   - P4: all 65,536 combinations (2 lanes × 16 × 16 values)
   - P2: all 65,536 combinations (4 lanes × 4 × 4 values)
3. Check lint for both variants.

Acceptance: `make mp-unit` passes for `MUX` and `BRICK`, and the Project B regression passes.

Commit: `mp phase 2: MUX and BRICK mixed-precision PEs, exhaustively tested`

### MP3: Controller, registers and random GEMMs (4 h)

1. Add `PREC` and `OUT_PREC` to `regs.v`, `k_steps` to the controller, and `STATUS.ERR` for `PREC = 11`.
2. Extend `host/driver.py` (`run_gemm(..., prec=…, out_prec=…)`) and `scripts/gen_gemm_tests.py` with packing, plus K values that are not multiples of the packing factor.
3. Run 200 random GEMMs per mode, for N = 4, 8 and 16, with both `MUX` and `BRICK` (18 sets), plus a directed test for `PREC = 11`.

Acceptance: all sets are bit-exact, and Icarus agrees with Verilator on 20 cases.

Commit: `mp phase 3: precision modes in controller and registers, random GEMMs bit-exact`

### MP4: Full-network RTL inference (3 h)

1. Extend `host/run_network.py` with `--cfg b1,b2,b3`. It handles packing and repacking between layers and sets `OUT_PREC` from the next layer's width.
2. Pick the 3 best Pareto points from `mp_configs.json`: the highest accuracy at each of the 3 lowest cycle counts, using the model from MP5's draft or a K-step estimate.
3. Run 6 configurations × 100 images at N_ARR = 8 with `BRICK`. Logits and predictions must equal `int_mp`.

Acceptance: 600/600 inferences bit-exact, layer by layer.

Commit: `mp phase 4: mixed-precision full-network inference bit-exact`

### MP5: Cycle model and Pareto front (2 h)

1. Run `make mp-model-check` on every MP GEMM test and network layer. The maximum error must be within 2%.
2. Compute, for all 27 configurations: cycles per inference at N = 4, 8 and 16, bytes moved and weight bytes. Write `results/mp_pareto.json` with the non-dominated set (accuracy against cycles at N = 8).

Acceptance: the model check passes, and the JSON is complete.

Commit: `mp phase 5: cycle model for precision modes, Pareto front`

### MP6: Synthesis (2.5 h)

1. PE alone in a registered wrapper (`syn/pe_wrap.v`): `NONE`, `MUX` and `BRICK`, each with DSPs allowed and with `synth_ecp5 -nodsp`, nextpnr seeds 1–5.
2. Full accelerator at N_ARR = 8: `NONE` and `BRICK`, with DSPs allowed, the same flow as Project B Phase 8.
3. Compute peak GOPS per mode as 2 · N² · pairs · Fmax, and inferences per second for the Pareto configurations.
4. Write `results/mp_synth.json`.

Acceptance: every cell of section 1, row MP-O6, has a value or a documented reason.

Commit: `mp phase 6: synthesis of PE variants and MP accelerator`

### MP7: Plots, README and results (2 h)

1. `docs/mp/pareto.png`: accuracy against cycles per inference (N = 8), all 27 points, with the front highlighted and configurations labelled.
2. `docs/mp/pe_area.png`: LUTs for `NONE`, `MUX` and `BRICK`, with and without DSPs.
3. README section with:
   - a lane-packing diagram (Mermaid or table)
   - the brick decomposition explained with the formula
   - the Bit Fusion comparison paragraph
   - the verification ladder with counts
   - limitations
4. `RESULTS.md` section with tables and 3 resume bullets from measured numbers. Extend `make results`.

Acceptance: `make results` runs, and every number traces to `results/mp_*.json`.

Commit: `mp phase 7: mixed-precision results, plots and README`

### MP8: Stretch goals (in order, 3 h each, skip any that fails twice)

Each is behind a parameter, default off, and passes the regression before its commit.

| # | Goal | Measure |
| --- | --- | --- |
| S1 | **Bit Fusion-style double-width lanes:** 16-bit A and B lanes, so P4 gives 4 pairs and P2 gives 16 pairs per PE per cycle. Use the cycle and traffic model first, then RTL for `BRICK` if time allows. | cycles, bytes, and buffer bandwidth needed, against the 8-bit-lane design |
| S2 | **Bit-serial comparison:** a PE that walks weight bits over time (Stripes-like), at the same N | area against cycles, P8 to P2 |
| S3 | **CIFAR-10:** only if Project B's S3 exists. Run the 27-configuration search with an RTL check on 20 images for 2 configurations | Pareto front for CIFAR-10 |

### MP9: Final (30 min)

1. Run `make clean && make all`. All Project B and Project 1 targets must pass.
2. Mark everything done in `PROGRESS.md`. Add the Project 1 push notes to `RESULTS.md`.

Commit: `mp phase 9: final`, then `git tag project-1-final`.

---

## 4. Makefile targets (added)

| Target | Does |
| --- | --- |
| `mp-qat` | MP1: all 27 configurations, cached |
| `mp-unit` | MP2 exhaustive PE tests for both variants |
| `mp-gemm MP_IMPL=<v> N_ARR=<n> COUNT=<c>` | random GEMMs in every mode |
| `mp-net CFG=<b1,b2,b3> IMAGES=<i>` | full-network RTL inference |
| `mp-model-check` | MP5 model check and Pareto front |
| `mp-synth` | MP6 synthesis |
| `mp-results` | plots and document sections |
| `mp-all` | all of the above |

`make all` runs `mp-all` after Project B's targets.

---

## 5. Risks and fallbacks

| Risk | Fallback |
| --- | --- |
| `BRICK` signed-digit handling fails an exhaustive test after 3 attempts | Ship `MUX` only, mark `BRICK` "not completed", keep the failing case in a test file. |
| A 2-bit configuration collapses (below 50% accuracy) | Record it as is. The Pareto front shows it. |
| `m`/`sh` out of range for a low-bit layer | Extend the range minimally and exactly in Python and RTL, and log it. |
| Full accelerator with `BRICK` misses timing badly (below 40 MHz) | Register the brick outputs (one extra PE stage), update the cycle model, and log it. |
| QAT for 27 configurations is too slow | Run with 2 epochs everywhere and log it. Never skip configurations. |

## 6. Honesty rules

These are the same as Project B's:
- Every number comes from `results/`.
- Accuracy comes from the golden model on the full test set; RTL bit-exactness covers the stated sample.
- Fmax is a nextpnr estimate (median of 5 seeds).
- There are no power numbers.
- The README states which area numbers use DSPs.
