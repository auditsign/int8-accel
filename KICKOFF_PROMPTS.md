# Prompts to paste into Claude Code (`int8-accel` repository)

There are four projects, run in this order: B, then any of 1, 3 and 4. Each later project needs Project B finished (tag `project-b-final`). Run one project per Claude Code conversation.

Before you paste a prompt:
- the folder `int8-accel` is open in VS Code
- the model and advisor are set
- the permission mode is **Auto** (or **Accept edits**)
- the Mac is plugged in, with `caffeinate -is` running and the lid open

Section 0 of each plan has the details.

---

## Project B: kickoff

Copy everything between the lines.

---

You are working autonomously in this repository on Project B. I will not be available to answer questions until you finish.

1. Read `CLAUDE.md` and `PROJECT_B_PLAN.md` in full. They are your rules and your specification. Then state, in one line, which model you are running on and whether an advisor is configured.
2. Execute `PROJECT_B_PLAN.md` from Phase 0 to Phase 11 in order, including the Phase 10 stretch goals within their time boxes. Start Phase 0 by running `bash scripts/setup_macos.sh`.
3. Do not ask me anything and do not wait for confirmation at any point. When a decision is needed, decide according to the plan, record it in `DECISIONS.md`, and continue.
4. For each phase: do the tasks, run the acceptance command until it passes, update `PROGRESS.md`, and commit with the message the plan gives. From Phase 4 on, rerun the regression described in the plan before each commit.
5. If something fails, debug it. After 3 failed attempts, apply the plan's fallback, log it, and move on. Phases 0–9 and 11 must pass. Only Phase 10 stretch goals may be skipped.
6. RTL must match `ml/int_ref.py` bit for bit. Never add tolerances, and never weaken a test to make it pass.
7. Build in the extension hooks from section 2.3 (`pe_mul.v`, reserved `MODE` bits, and the documented APIs), because three later projects depend on them.
8. Run everything through `make` targets. Keep long outputs in files under `build/` or `results/`, and print only summaries.
9. Never push to GitHub, never use sudo or Homebrew, and never touch files outside this folder, except the reads of `../riscv-pipeline` that `CLAUDE.md` allows.
10. Keep working until Phase 11 is complete, `make clean && make all` passes from scratch, and the tag `project-b-final` exists. Then end with a short summary: the headline numbers from `RESULTS.md`, anything skipped and why, and the exact commands I need to push the repository to GitHub.

Begin now with Phase 0.

---

## Project 1 (mixed precision): kickoff

Copy everything between the lines.

---

You are working autonomously in this repository on Project 1 (runtime-reconfigurable mixed-precision PE). I will not be available to answer questions until you finish.

1. Read `CLAUDE.md` and `MIXPREC_PLAN.md` in full. Skim `PROJECT_B_PLAN.md` sections 2–5 and the existing RTL, `ml/int_ref.py`, `host/driver.py` and `model/cycle_model.py`, because you will extend them. State which model you are running on and whether an advisor is configured.
2. Read `PROGRESS.md`, `DECISIONS.md` and `git log --oneline`. If the tag `project-b-final` doesn't exist, finish Project B first by following `PROJECT_B_PLAN.md`.
3. Execute `MIXPREC_PLAN.md` from MP0 to MP9 in order, including the MP8 stretch goals within their time boxes.
4. Do not ask me anything and do not wait for confirmation. Decide according to the plan and log decisions in `DECISIONS.md`.
5. For each phase: do the tasks, pass the acceptance step, update `PROGRESS.md`, and commit with the given message. Before every commit from MP2 on, run the Project B regression with `MP_IMPL=NONE`. Results and cycle counts must be identical to Project B's.
6. After 3 failed attempts at one problem, apply the plan's fallback, log it, and move on. Only MP8 may be skipped.
7. Comparisons are bit-exact. Never add tolerances or weaken tests.
8. Use `make` targets only, keep outputs in files, never push, no sudo or Homebrew, and stay inside this folder.
9. Finish when MP9 is done, `make clean && make all` passes, and `project-1-final` is tagged. Then summarise: the headline numbers (the Pareto front, area of `MUX` and `BRICK` against `NONE`, speed-ups), anything skipped and why, and the push commands (`git push` and `git push --tags`).

Begin now.

---

## Project 3 (approximate multipliers): kickoff

Copy everything between the lines.

---

You are working autonomously in this repository on Project 3 (approximate multipliers with error-aware retraining). I will not be available to answer questions until you finish.

1. Read `CLAUDE.md` and `APPROX_PLAN.md` in full. Skim `PROJECT_B_PLAN.md` sections 2–5 and the existing `pe_mul.v`, `ml/int_ref.py` and `host/driver.py`. State which model you are running on and whether an advisor is configured.
2. Read `PROGRESS.md`, `DECISIONS.md` and `git log --oneline`. If `project-b-final` doesn't exist, finish Project B first.
3. Execute `APPROX_PLAN.md` from AX0 to AX9 in order, including the AX8 stretch goals within their time boxes.
4. Do not ask me anything and do not wait for confirmation. Decide according to the plan and log decisions in `DECISIONS.md`.
5. For each phase: do the tasks, pass the acceptance step, update `PROGRESS.md`, and commit. Before every commit from AX2 on, run the Project B regression with `AXM=EXACT`. Results and cycle counts must be identical.
6. The approximate accelerator must match `ml/ax/int_ax.py` bit for bit. Approximation is in the arithmetic, never in the verification.
7. After 3 failed attempts at one problem, apply the plan's fallback, log it, and move on. Only AX8 may be skipped.
8. Use `make` targets only, keep outputs in files, never push, no sudo or Homebrew, and stay inside this folder.
9. Finish when AX9 is done, `make clean && make all` passes, and `project-3-final` is tagged. Then summarise: the headline numbers (accuracy before and after fine-tuning, LUT savings, the best `DRUM_RC` configuration), anything skipped and why, and the push commands.

Begin now.

---

## Project 4 (vision transformer): kickoff

Copy everything between the lines.

---

You are working autonomously in this repository on Project 4 (an integer-only ViT on the accelerator, with zero-skipping, the TAS traffic model and the LUT-GEMV unit). I will not be available to answer questions until you finish.

1. Read `CLAUDE.md` and `VIT_PLAN.md` in full. Skim `PROJECT_B_PLAN.md` sections 2–5 and the existing controller, `host/driver.py`, `ml/int_ref.py` and `model/cycle_model.py`. State which model you are running on and whether an advisor is configured.
2. Read `PROGRESS.md`, `DECISIONS.md` and `git log --oneline`. If `project-b-final` doesn't exist, finish Project B first.
3. Execute `VIT_PLAN.md` from TF0 to TF10 in order, including the TF9 stretch goals within their time boxes.
4. Do not ask me anything and do not wait for confirmation. Decide according to the plan and log decisions in `DECISIONS.md`.
5. For each phase: do the tasks, pass the acceptance step, update `PROGRESS.md`, and commit. Before every commit from TF3 on, run the Project B regression with `EN_ZSKIP=0`. Results and cycle counts must be identical.
6. Inference in `ml/vit/int_vit.py` is integer-only, and the RTL must match it bit for bit. Never add tolerances.
7. After 3 failed attempts at one problem, apply the plan's fallback, log it, and move on. Only TF9 may be skipped.
8. Use `make` targets only, keep outputs in files, never push, no sudo or Homebrew, and stay inside this folder.
9. Finish when TF10 is done, `make clean && make all` passes, and `project-4-final` is tagged. Then summarise: the headline numbers (ViT accuracy G and R, ZSKIP cycle savings, LUT-GEMV against the array), anything skipped and why, and the push commands.

Begin now.

---

## Resume prompt (any project, if a session stops)

Copy everything between the lines, and replace `<PLAN>` with the plan file of the project that was running: `PROJECT_B_PLAN.md`, `MIXPREC_PLAN.md`, `APPROX_PLAN.md` or `VIT_PLAN.md`.

---

Continue autonomously with the project specified in `<PLAN>`. First read:
- `CLAUDE.md` and `<PLAN>`
- `PROGRESS.md` and `DECISIONS.md`
- the output of `git log --oneline`

Then check the state of the working tree with `git status`, finish or redo any half-done task, and carry on from the first unfinished item in `PROGRESS.md` for this project.

Follow the same rules as before:
- no questions, and no waiting for confirmation
- decisions logged in `DECISIONS.md`
- bit-exact comparisons only
- the default-parameter regression before every commit
- one commit per phase
- everything through `make`
- no pushing

Keep going until the plan's final phase is complete, `make clean && make all` passes, and the project's tag exists. Then give me the final summary and the push commands.

---

## After each project (you, about 2 minutes)

1. Read that project's section in `RESULTS.md`, and pick one resume bullet.
2. Push.
   - After Project B, the first time: create an empty `int8-accel` repository on GitHub, then run the three commands in `RESULTS.md`.
   - Later projects: run `git push` and `git push --tags`.
