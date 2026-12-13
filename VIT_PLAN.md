# Project 4: a tiny vision transformer on the accelerator

Follow-on plan for the `int8-accel` repository. Start it after Project B (tag `project-b-final`). Projects 1 and 3 are not needed. Claude Code runs it on its own. The owner pastes the Project 4 kickoff prompt from `KICKOFF_PROMPTS.md` and pushes at the end.

**What gets built.**
- A small vision transformer (ViT) for MNIST, quantised to an **integer-only** pipeline. Every matrix multiply runs on Project B's systolic array, bit-exact. The non-linear operations (softmax, GELU, LayerNorm) use I-BERT's integer approximations on the host.
- Three studies on top of that:
  - **ReLU FFN with hardware zero-skipping** (for Tian-Sheuan Chang, NYCU): the second feed-forward GEMM skips K steps whose activations are all zero in the current tile. This mirrors his low-power ViT accelerator, which uses ReLU in place of GELU and dynamic FFN2 pruning.
  - **Tile-based stationary choice** (Chang's ISCAS 2025 TAS paper), as a traffic model only: input-stationary or weight-stationary per tile, chosen from M against K, compared with fixed schemes across sequence lengths.
  - **A LUT-based INT4-weight GEMV unit** (for Tsung-Tai Yeh, NYCU): T-MAC-style bit-plane table lookup for matrix-vector products, the shape of LLM decoding. It is compared with the systolic array, whose utilisation collapses at M = 1.

**References for the README:**
- I-BERT (Kim et al., ICML 2021)
- Chang's ViT accelerator paper (arXiv 2510.14393) and TAS paper (arXiv 2503.19640)
- T-MAC (Wei et al., EuroSys 2025)

---

## 0. Owner steps

1. Project B is complete (tag `project-b-final`).
2. Open `int8-accel` in VS Code with the usual model, advisor, Auto mode and `caffeinate -is`.
3. Paste the **Project 4 kickoff** prompt from `KICKOFF_PROMPTS.md`.
4. At the end, run `git push` and `git push --tags`.

No new tools are needed.

---

## 1. Definition of done

| # | Done when |
| --- | --- |
| TF-O1 | Two FP32 ViTs (GELU and ReLU FFN) reach at least 97.5% MNIST test accuracy. |
| TF-O2 | An integer-only golden model, `ml/vit/int_vit.py`, has full-test-set accuracy for both variants, within 1.0 point of FP32 (QAT allowed). |
| TF-O3 | The RTL is bit-exact against `int_vit` on 50 images per variant at N_ARR = 8, for every intermediate tensor of every block. Also 10 images at N = 4 and N = 16. |
| TF-O4 | `EN_ZSKIP` (default 0) is implemented. With it off, every Project B target is unchanged, cycle for cycle. With it on, results are bit-exact and cycles drop. Per-layer and total cycles, the fraction of K steps skipped and LUT cost are reported. |
| TF-O5 | The cycle model is extended to ZSKIP (given the zero bitmap) and validated within 2%. The TAS traffic model covers 3 sequence lengths × 4 schemes. |
| TF-O6 | The LUT-GEMV unit is bit-exact on 300 random GEMVs and on every W4A8 ViT GEMV layer for 20 images. Cycles and ECP5 LUTs and Fmax are compared with the N = 8 array in GEMV mode. W4A8 ViT accuracy is reported. |
| TF-O7 | Plots, a README section, a `RESULTS.md` section and resume bullets, every number from `results/tf_*.json`. Tagged `project-4-final`. |

---

## 2. Fixed design decisions

### 2.1 Model

| Item | Value |
| --- | --- |
| Patches | 4×4, non-overlapping: 49 patches, plus one CLS token = 50 tokens (T) |
| Patch embedding | linear 16 → 64, bias |
| Position embedding | learned, 50 × 64 |
| Encoder | 2 blocks, pre-norm: x + MHSA(LN(x)), then x + FFN(LN(x)) |
| Attention | D = 64, 2 heads (d_h = 32), QKV in one linear 64 → 192, output projection 64 → 64 |
| FFN | 64 → 128 → 64. Variant G uses GELU, variant R uses ReLU |
| Head | LN, then the CLS token, then linear 64 → 10 |
| Training | AdamW, learning rate 1e-3, weight decay 0.05, batch 128, 20 epochs with a cosine schedule, seed 0. MPS or CPU. If accuracy is below 97.5%, run 10 more epochs once |

Checkpoints go in `ml/vit/checkpoints/` and are committed, since each is under 1 MB.

### 2.2 Integer-only inference

- **Linear layers and matrix products:** INT8 per-channel weights and INT8 per-tensor activations, calibrated on 1,000 training images at the 99.99th percentile. Requantisation is Project B's `m`/`sh` formula, reused through `int_ref.requant`.
- **Attention products:** QKᵀ and PV are activation × activation GEMMs on the array.
  - For QKᵀ, Kᵀ is loaded as the B operand and the per-tensor scale goes into every channel's `m`/`sh`. `b_q` = 0.
  - The 1/√d_h factor is folded into the requantisation.
  - For PV, the softmax output P is quantised to [0, 127] with scale 1/127 and used as the A operand.
- **Residual stream:** INT32 at one fixed scale `S_res`, chosen at calibration.
  - The output projection and FFN2 run in RAW_INT32 mode.
  - The host rescales them to `S_res` with an exact integer multiply and shift (the same `m`/`sh` style), then adds the residual.
- **I-BERT integer approximations** (host, NumPy `int64`, in `ml/vit/ibert.py`, written from the definitions below):
  - **I-POLY(q, S; a, b, c):** `q_b = floor(b / S)`, `q_c = floor(c / (a·S²))`, giving `q_out = (q + q_b)² + q_c` and `S_out = a·S²`.
  - **I-EXP**, for q ≤ 0:
    1. `q_ln2 = floor(ln2 / S)`
    2. `z = floor(−q / q_ln2)`
    3. `q_p = q + z·q_ln2`
    4. `(q_L, S_L) = I-POLY(q_p, S; 0.3585, 1.353, 0.344)`
    5. `q_out = q_L >> z`, `S_out = S_L`
  - **Softmax:** subtract the row maximum, apply I-EXP, then `P_q = floor(q_exp · 127 / Σ q_exp)`.
  - **I-ERF and I-GELU:** I-ERF clips |q| at `−b / S` and applies I-POLY with `a = −0.2888`, `b = −1.769`, `c = 1`, then restores the sign. I-GELU is `q · (q_erf + floor(1 / S_erf))` with scale `S · S_erf / 2`, where I-ERF is evaluated at scale `S / √2`.
  - **I-SQRT:** integer Newton iteration. `x₀ = 2^ceil(bits(n) / 2)`, then `x_{i+1} = floor((x_i + floor(n / x_i)) / 2)` until `x_{i+1} ≥ x_i`.
  - **LayerNorm:**
    1. `μ = floor(Σx / D)`
    2. `σ = I-SQRT(floor(Σ(x − μ)² / D))`
    3. `y = floor((x − μ) · 2^k / σ)` with fixed k = 10
    4. γ and β are applied through an integer affine requantisation to INT8.

    Document every constant and bit width in `docs/vit/integer.md`.
- **Scale factors:** computed offline in floating point. **Inference uses integers only.** The module asserts no float arithmetic in its inference path, by running with NumPy integer arrays and a test that scans for float dtypes.
- **QAT:** if the PTQ drop exceeds 1.0 point, run 3 epochs at learning rate 1e-4 with fake-quant on every GEMM input and output and a straight-through estimator, then re-derive the parameters. Do this once.

### 2.3 GEMM list per block (T = 50, padded to M = 52)

| GEMM | A × B | Mode |
| --- | --- | --- |
| QKV | [52×64] × [64×192] | INT8 out, per-channel |
| Scores, per head | [52×32] × [32×52] | INT8 out, per-tensor |
| PV, per head | [52×52] × [52×32] | INT8 out |
| Output projection | [52×64] × [64×64] | RAW_INT32 |
| FFN1 | [52×64] × [64×128] | G: RAW_INT32, then host I-GELU. R: INT8 out with PPU ReLU |
| FFN2 | [52×128] × [128×64] | RAW_INT32 |

The head adds [4×64] × [64×10] (the CLS row padded to 4). Patch embedding is [52×16] × [16×64]; the CLS row is 0 and handled by the host. Every GEMM goes through `host/driver.run_gemm`.

### 2.4 Zero-skipping (`EN_ZSKIP`, for Chang)

- **Tracker:** a ZSKIP tracker watches bus writes into the A region. It interprets each byte address with the current `A_BASE` and `DIM_K`, so the host must program both before loading A. It keeps one "non-zero seen" bit per (row group of N_ARR rows, k), sized by `ZS_MAX_GROUPS = 16` × `ZS_MAX_K = 256`.
- **Clearing:** `CTRL` bit 2 (`ZCLR`, self-clearing) clears the bitmap. `MODE` bit 8 (`ZSKIP_EN`) enables skipping for the GEMM. (`MODE` grows to 9 bits; bits 7..2 stay reserved for Projects 1 and 3.)
- **Skipping:** during STREAM, any k whose bit is 0 for the current row group is skipped. The B operand for that k isn't read, and the skew pipeline advances only over issued steps. Partial sums are unchanged by construction, because skipped A values are all zero.
- **Counters:** `PERF_ZSKIPPED` counts skipped steps.
- **Use:** used on FFN2 in variant R. It may be enabled on every GEMM. Report it per layer.

### 2.5 TAS traffic model (model only, labelled so)

- **Schemes:** for each GEMM, compute external-memory bytes for fixed weight-stationary with output reuse, fixed input-stationary with output reuse, and TAS (input-stationary when M < K, else weight-stationary, applied per tile). Use a parameterised on-chip buffer size (default: Project B's A and B buffers).
- Also report Project B's actual output-stationary traffic, from the driver's byte counts, for comparison.
- **Sequence lengths:** patch sizes 7, 4 and 2, giving T = 17, 50 and 197. Only T = 50 runs on RTL. The other two are model-only.

### 2.6 LUT-based INT4-weight GEMV unit (for Yeh)

- **Operation:** y[N] = W[N×K] · x[K], with x INT8 and W INT4 in [−7, 7], two's complement. The output is INT32 and requantised on the host.
- **Tables:** for each group of g = 4 consecutive activations, the unit builds a 16-entry table `T[i] = Σ_{bit j of i set} x_{k0+j}`.
- **Lookups:** for each output n, weight bit-plane p ∈ {0, 1, 2, 3} forms a 4-bit index from bit p of the 4 weights in the group. The contribution is `T[idx] << p`, negated for p = 3 (the sign plane). The result is accumulated in INT32.
- **Parallelism:** `NL` output lanes (parameter, default 8). Each lane does 4 lookups per cycle per group. One table build per group is shared by all lanes, with build latency pipelined. Expected cycles are about (K / 4) · ceil(N / NL) plus overhead.
- **Integration:** `rtl/vit/lut_gemv.v` plus a small top with its own register block and buffers, driven by the same command-script harness format (`tb/verilator/sim_lut.cpp`). It is a separate top, not part of `accel_top`.
- **Baseline:** Project B's array at N = 8 in GEMV mode (M = 1). INT4 weights are stored sign-extended to INT8, so results are identical.
- **Model:** a W4A8 PTQ of the ViT (per-channel, `max|w| / 7`), with QAT once (2 epochs) if the drop exceeds 2 points. GEMV layers are run per token, for example the CLS-token path, plus synthetic decode-shaped GEMVs (K = 64, 128, 512; N = 64, 192, 512).

---

## 3. Phases

Every phase follows the same loop: do the tasks, run the acceptance step until it passes, update `PROGRESS.md`, and commit.

**Regression before each commit from TF3 on:** Project B's `make unit`, `make gemm COUNT=50` for N = 4, 8 and 16, and `make net N_ARR=8 IMAGES=20`, with `EN_ZSKIP=0`. Results and cycles must be identical. If Projects 1 or 3 are finished, also run their unit targets.

### TF0: Start (30 min)

Check for the `project-b-final` tag (finish Project B first if needed). Add the TF0–TF11 checklist and stub `tf-*` targets.

Acceptance: the Project B regression passes.

Commit: `tf phase 0: project 4 scaffolding`

### TF1: Train both ViTs (2 h)

Write `ml/vit/model.py` and `ml/vit/train.py`, train variants G and R, and write `results/tf_train.json`.

Acceptance: both reach at least 97.5% (after the single extension if needed). If one falls short, record it and continue.

Commit: `tf phase 1: FP32 ViTs (GELU and ReLU FFN)`

### TF2: Integer-only golden model (5 h)

1. Write `ml/vit/ibert.py` with self-tests against float references, reporting maximum error. Integer outputs are the reference by definition; the float comparison only checks the approximation quality.
2. Write `ml/vit/quant_vit.py`, `ml/vit/int_vit.py` (exposing per-GEMM intermediate tensors) and `docs/vit/integer.md`.
3. Measure accuracy on all 10,000 images for G and R, running QAT if needed, and write `results/tf_quant.json`. Run the no-float test.

Acceptance: accuracy is within 1.0 point of FP32 for both, or the shortfall is recorded after QAT. The self-tests pass.

Commit: `tf phase 2: integer-only ViT golden model (I-BERT ops)`

### TF3: ViT on the RTL (5 h)

1. Write `host/run_vit.py`. It runs every GEMM in section 2.3 through `driver.run_gemm`, with host operations from `ibert.py`, and records per-GEMM cycles, utilisation and bytes.
2. Check bit-exactness against `int_vit` per tensor: 50 images per variant at N = 8, and 10 at N = 4 and N = 16.
3. Write `results/tf_rtl.json`.

Acceptance: everything is bit-exact.

Commit: `tf phase 3: ViT inference on the systolic array, bit-exact`

### TF4: Zero-skipping hardware (5 h)

1. Write `rtl/vit/zskip_tracker.v`, and add the controller skip logic, `ZCLR`, `ZSKIP_EN` and `PERF_ZSKIPPED` per section 2.4, behind `EN_ZSKIP`.
2. Unit tests:
   - a tracker test against a Python bitmap model on random write patterns
   - random GEMMs with injected zero columns (density 0–90%) at N = 4, 8 and 16, 100 each
3. Run variant R end to end with ZSKIP on FFN2 (and, as a second run, on every GEMM): bit-exact, with cycles and the skip fraction per layer.

Acceptance: bit-exact everywhere, and the Project B regression is identical with `EN_ZSKIP=0`.

Commit: `tf phase 4: hardware zero-skipping for ReLU FFN`

### TF5: Cycle model with ZSKIP, and the TAS model (3 h)

1. Extend `model/cycle_model.py` so it takes the zero bitmap. Validate against TF3 and TF4 within 2%.
2. Write `model/tas_model.py` per section 2.5 and compute `results/tf_tas.json`.

Acceptance: the model check passes, and the TAS table is complete.

Commit: `tf phase 5: ZSKIP cycle model and TAS traffic model`

### TF6: LUT-GEMV unit (6 h)

1. Write `ml/vit/w4.py` (the W4A8 model and accuracy) and a golden GEMV in NumPy.
2. Write `rtl/vit/lut_gemv.v`, its top and harness. Run:
   - a unit test of the table build (all 16 entries, random x)
   - 300 random GEMVs (K and N random, including K not a multiple of 4, padded with zeros)
   - every W4A8 ViT GEMV for 20 images
   all bit-exact.
3. Run the same GEMVs on the N = 8 array in M = 1 mode. Write `results/tf_lutgemv.json` with cycles for both units, utilisation and MACs per cycle.

Acceptance: everything is bit-exact, and the JSON is complete.

Commit: `tf phase 6: LUT-based INT4 GEMV unit, bit-exact`

### TF7: Synthesis (2 h)

ECP5-85F, seeds 1–5:
- the accelerator at N = 8 with `EN_ZSKIP` 0 and 1 (LUT and FF cost of the tracker, and Fmax)
- the LUT-GEMV top with NL = 4, 8 and 16

Write `results/tf_synth.json`.

Commit: `tf phase 7: synthesis of ZSKIP and LUT-GEMV`

### TF8: Plots, README and results (2.5 h)

1. Plots:
   - `docs/vit/zskip.png`: cycles per FFN2 tile with and without ZSKIP, and the skip fraction
   - `docs/vit/tas.png`: external-memory bytes against sequence length for 4 schemes, labelled "model"
   - `docs/vit/gemv.png`: cycles and LUTs, LUT-GEMV against the systolic array, for the GEMV shapes
2. README section with:
   - a model diagram (Mermaid)
   - the integer pipeline table (which operations run on the array and which on the host)
   - an explanation of the I-BERT operations
   - the ZSKIP design and why it is exact
   - TAS (labelled model-only)
   - LUT-GEMV with a worked example
   - limitations: host non-linear operations are not timed; T = 17 and 197 are model-only
3. `RESULTS.md` section and 3 resume bullets. Extend `make results`.

Commit: `tf phase 8: ViT results, plots and README`

### TF9: Stretch goals (in order, 3 h each, skip any that fails twice)

| # | Goal | Measure |
| --- | --- | --- |
| S1 | **Dynamic token pruning:** drop the k least-attended tokens (by CLS attention) after block 1, with k = 10 and 20, in the golden model and RTL | accuracy and cycles |
| S2 | **Hardware softmax:** an I-EXP-based softmax unit on the PPU output path, bit-exact with `ibert.py` | host operations removed, LUTs |
| S3 | **INT4 ViT on Project 1's PE:** only if Project 1 is complete. Run W4A4 GEMMs with `PREC = P4` | accuracy and cycles |

### TF10: Final

Run `make clean && make all` from scratch; every target must pass. Then complete `PROGRESS.md`.

Commit: `tf phase 10: final`, then `git tag project-4-final`.

---

## 4. Makefile targets (added)

`tf-train`, `tf-quant`, `tf-net VARIANT=<G|R> N_ARR=<n> IMAGES=<i> ZSKIP=<0|1>`, `tf-zskip-unit`, `tf-model-check`, `tf-tas`, `tf-lutgemv`, `tf-synth`, `tf-results`, `tf-all`. `make all` runs `tf-all` after the earlier projects' targets.

## 5. Risks and fallbacks

| Risk | Fallback |
| --- | --- |
| The integer LayerNorm or softmax costs more than 1 point that QAT can't recover | Raise the LayerNorm k to 12 and the softmax output to [0, 255] with an unsigned A operand (one documented change), then rerun TF2. Log it. |
| A GEMM exceeds the buffers | `host/tiling.py` splits it, as in Project B. |
| The ZSKIP tracker's address interpretation is wrong for tiled loads | Restrict ZSKIP to GEMMs that fit in one A load, and log it. |
| LUT-GEMV timing is poor | Register the table output (one more stage), update the cycle formula, and log it. |
| ViT training is slow on CPU | Use 12 epochs and log it. Never change the architecture. |

## 6. Honesty rules

These are the same as Project B's. In addition:
- Host non-linear operations are listed as not counted in accelerator cycles.
- The TAS results are labelled "analytical model".
- Accuracy comes from `int_vit` on the full test set, with RTL bit-exactness on the stated sample.
