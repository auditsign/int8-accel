# Decisions

One line per decision: date | phase | decision | reason.

- 2026-12-14 | P0 | Host is an Intel Mac (x86_64, 16 cores): torch 2.2.2, torchvision 0.17.2, numpy 1.26.4 as installed by the setup script | setup script pins these for Intel
- 2026-12-14 | P0 | OSS CAD Suite reused from ../riscv-pipeline/tools via symlink (setup script default) | saves the download; read-only reuse allowed by CLAUDE.md
- 2026-12-14 | P0 | Makefile stub targets exit 1 until their phase implements them | a stub must never look like a passing step
- 2026-12-14 | P1 | Shared checkpoint ../riscv-pipeline/model/xqdot/checkpoints/mnist_fp32.pt copied (section 2.1); loads strictly into ml/model.py; kept unchanged as ml/checkpoints/mnist_fp32_shared.pt | plan prefers one network across projects
- 2026-12-14 | P1 | Shared checkpoint scored 98.29% (< 98.5%), so the Phase 1 fallback ran: 4 more epochs at lr 5e-4 on MPS -> 98.63%; ml/checkpoints/mnist_fp32.pt is this fine-tuned net, so it differs from Project 2's network | O1 acceptance requires >= 98.5%; plan's own fallback
- 2026-12-14 | P1 | Python files run as `python ml/x.py` with PYTHONPATH = repo root (set in Makefile); modules import fully qualified (ml.model, not model) | avoids ml/model.py shadowing the top-level model/ package
- 2026-12-14 | P2 | Activation calibration on the post-ReLU conv outputs (before pooling), first 1,000 training images, P99.99 | that is the tensor requantised; pooling is exact on INT8
- 2026-12-14 | P2 | PTQ suffices: INT8 98.45% vs FP32 98.63% (drop 0.18 points); QAT not needed in Phase 2 (still run in Phase 7) | O2 threshold 0.5 points
- 2026-12-14 | P2 | Input quantised in integers as (254p + 255) // 510 for uint8 pixels p; identical to round(x*127) on all 10,000 test images (no ties exist) | exact, no float dependence
- 2026-12-14 | P2 | m/sh from frexp: sh = 15 - e, m = round(f * 2^15), renormalised if m hits 2^15; FC (raw INT32) stores m = sh = 0 | exact range [2^14, 2^15) by construction
- 2026-12-14 | P2 | Fake-quant agreement metric uses float bias and the exact float multiplier (99.55% agreement) | it is a reference PyTorch model, not a second integer model
- 2026-12-14 | P2 | Overflow proof: with 16 KiB A/B buffers K <= 16384, so |acc| <= 16384*128*128 = 2^28 < 2^31 for every legal GEMM; MNIST layer bounds are 99,845 / 461,146 / 1,308,105 | INT32 accumulators never wrap
- 2026-12-14 | P3 | A, B, C split into NB = N_ARR/4 word-interleaved 32-bit banks (bank = w mod NB) | the array needs N_ARR bytes of A and B per cycle from 32-bit RAMs; host layouts stay row-major (docs/design_notes.md)
- 2026-12-14 | P3 | A skew comes from the staggered A word fetch (row i fetches word q at stream cycle 4q+i), not from edge registers; only B uses edge skew registers | an unskewed A vector would put the same-q fetches of NB rows in one bank (4*Kw = 0 mod NB); conflict-free for any Kw/base when NB <= 4. Note for Project 4: A delivery is tied to stream cycles, so ZSKIP needs its own A feeder
- 2026-12-14 | P3 | B stored row-major [K x N] (word = 4 output channels at one k), as section 2.3 states | literal plan; B feeder reads NB consecutive words per k-step with a rotation
- 2026-12-14 | P3 | PPU_STAGES default 3 (bias add | multiply + rounding add | shift + clamp); 2 is also supported and unit-tested | shorter critical path through the 33x17 multiply; plan allows 2-3
- 2026-12-14 | P3 | PE clr (TILE_SETUP) zeroes accumulator, pass and product registers; drain shifts accumulators up one row per cycle | tile isolation independent of feeder zero-fill (advisor); costs no cycles
- 2026-12-14 | P3 | Unit TBs dump traces, Python checks them (check_unit.py); PE trace vs a 2-stage cycle model plus sequence sums vs int_ref.gemm with INT32 wrap (237 wrapping sequences) | section 2.4 style: Python compares
- 2026-12-14 | P4 | Tile order: N tiles outer (P loaded once per N tile, 2*n_t+1 cycles), M tiles inner; drain starts at tau = k_steps + m_t + n_t + 1 (only PE(m_t-1, n_t-1) must be final; other products are 0) | fewer stall cycles on partial tiles, still closed-form
- 2026-12-14 | P4 | RAW_INT32 drain writes a row in 4 beats of NB words (one row per 4 cycles); INT8 one row per cycle | C has NB banks; RAW is used only by the FC layer
- 2026-12-14 | P4 | DIM_K = logical K; A row stride ceil(K/4) words; padding bytes written 0 by the driver but not relied upon (B is forced 0 outside 0 <= k < K) | host pads to multiples of 4 only in memory
- 2026-12-14 | P4 | Zero GEMM dimension: controller goes straight to DONE | defined behaviour for a corner case
- 2026-12-14 | P4 | DONE clears in the write cycle of a W1C/START/SOFT_RESET write (not one cycle later) | found by the register test: a STATUS read right after SOFT_RESET saw DONE
- 2026-12-14 | P4 | GEMM test params: b_q ~ N(0, 74^2 sqrt(K)), m in [2^14, 2^15), sh from K (+-1) -> 6-10% saturated INT8 outputs; random A/B/C/P bases | most outputs exercise rounding (advisor); bases exercise bank rotation
- 2026-12-14 | P4 | Icarus cross-check = the first 20 random GEMMs of each size; C and all PERF counters must be identical | acceptance "Icarus agrees with Verilator on 20 cases"
- 2026-12-14 | P4 | PERF conventions: PERF_CYCLES = non-IDLE cycles of the GEMM; PERF_MAC_ACTIVE adds m_t*n_t per STREAM cycle (= M*N*K exactly, counted per k-step issue, not when each PE fires); PERF_STALLS = LOAD_PARAMS + TILE_SETUP + DRAIN + NEXT_TILE + DONE cycles (FLUSH is not a stall) | utilisation = MAC_ACTIVE / (CYCLES * N^2) is unaffected; README must describe stalls this way
- 2026-12-14 | P5 | One GEMM per image per layer (M = that image's im2col rows); images run in parallel simulator processes, layer by layer; the RTL output (host-pooled with int_ref.maxpool2) feeds the next layer | per-inference cycles stay honest; a divergence cannot be hidden by feeding int_ref tensors forward (advisor)
- 2026-12-14 | P5 | host/im2col.py re-exports int_ref.im2col/maxpool2/gemm_operand | single source of integer and layout semantics (CLAUDE.md)
- 2026-12-14 | P5 | Bytes moved count every image loading its own A, B and P and reading its C; im2col inflation = A bytes loaded (incl. K padded to a multiple of 4) / raw INT8 input fmap bytes | conservative per-inference accounting, padding stated explicitly
- 2026-12-14 | P5 | Tiling never splits K (the hardware requantises per GEMM); M and N split, chunks rounded to N_ARR multiples; exercised by scripts/test_tiling.py with shrunken host limits (MNIST needs no split at 16 KiB) | the split path must not be dead code (advisor)
- 2026-12-14 | P5 | Network sample = first 200 (N8) / 50 (N4, N16) MNIST test images | deterministic, as in the plan
- 2026-12-14 | P5 | make regress = unit + lint + gemm COUNT=50 x3 compared with committed results (C and PERF); COUNT=300 publishes results/gemm_N*.json; make all loops N in {4,8,16} | committed results are never overwritten by a regression run (advisor)
- 2026-12-14 | P5 | Supported N_ARR = 4, 8, 16 only (the A-feeder bank argument needs NB | 4, bank indices are 2 bits); accel_top fails elaboration otherwise; Phase 7's N=32 is labelled "model only; assumes an A/B feeder the RTL does not implement" | N=32 would mis-bank silently (advisor)
- 2026-12-14 | P5 | make net publishes results/net_N<n>.json only at the acceptance counts (N8 200, N4/N16 50); other counts are regressions vs the committed file (per-layer PERF/bytes, predictions, bit-exact flags); make regress includes net N_ARR=8 IMAGES=20; cycles_same_for_all_images is part of pass | the follow-on plans' regression must never overwrite Project B results (advisor)
