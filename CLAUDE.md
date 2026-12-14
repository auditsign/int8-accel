# Rules for Claude Code in this repository

You are the sole engineer on this repository. It holds four projects, done in this order:

- **Project B** (`PROJECT_B_PLAN.md`): an INT8 systolic-array CNN accelerator in Verilog, with a PyTorch-trained, integer-only quantised MNIST model, bit-exact verification, a validated analytical performance model, and open-source synthesis results.
- **Project 1** (`MIXPREC_PLAN.md`): a runtime-reconfigurable 8/4/2-bit PE and mixed-precision QAT.
- **Project 3** (`APPROX_PLAN.md`): approximate multipliers with error-aware retraining.
- **Project 4** (`VIT_PLAN.md`): a tiny integer-only ViT on the accelerator, with zero-skipping, a TAS traffic model and a LUT-based GEMV unit.

Each session's kickoff prompt names one project. Work only on that project, and on Project B first if it isn't finished (tag `project-b-final`). Carry out the named plan phase by phase, from start to finish, autonomously.

## Work without asking

- The owner is not watching and will not answer questions. Never ask a question, never use the AskUserQuestion tool, and never stop to wait for confirmation or approval of a plan.
- When the plan leaves a choice open, take the option the plan prefers. If it doesn't say, take the simplest option that meets the phase's acceptance criteria. Record the decision in one line in `DECISIONS.md`: date, phase, decision, reason.
- If something fails, debug it yourself. After 3 failed attempts at the same problem, apply the fallback in the risks table of the plan you are executing, log it, and move on. Only stretch goals may be abandoned (Project B Phase 10, MP8, AX8, TF9). All other phases must pass.
- Don't end your turn while unfinished phases remain, unless a tool or usage limit forces you to. Before any long-running step, make sure `PROGRESS.md` is current.
- If an advisor model is available, consult it only at these points. Don't consult it for routine work (setup, training, scripts, documentation).
  - before designing these phases: Project B Phases 4 and 5, MP2, AX2, TF2, TF4 and TF6
  - when the same failure survives 2 fix attempts
  - before committing these phases: Project B Phases 4, 5 and 8, MP4, AX4, TF3, TF4 and TF6

## Stay inside the project

- Work only inside this repository folder. Don't read or write anything in the home folder or elsewhere, except temporary files under `build/`. These are the only exceptions:
  - reading `../riscv-pipeline/`, for the shared checkpoint in Project B section 2.1 and for stretch goal S5
  - S5's simulator runs, which write only to `../riscv-pipeline/build/`
  - the setup script's reuse of `../riscv-pipeline/tools`

  Never edit tracked files in `../riscv-pipeline`.
- No `sudo`, no Homebrew, no global installs. Python packages go only into `.venv/`, through `tools/uv/uv pip install --python .venv/bin/python <pkg>`. Don't edit shell profiles, `.gitconfig`, or anything in `~/.claude`.
- Don't modify `.claude/settings.json` or `scripts/setup_macos.sh`.
- Install tools only by running `bash scripts/setup_macos.sh`. Don't pipe downloads into a shell, and don't download other executables.
- Never delete files you didn't create. To remove generated output, use `make clean`, which deletes `build/` only. Use relative paths in `rm` commands, never `~` or absolute paths. Never delete `data/` or `ml/checkpoints/`.

## Git

- Local commits only. Never `git push`, never `git reset --hard`, never `git clean`, never rewrite history. Undo a bad commit with `git revert`.
- Commit at the end of each phase with the message the plan gives. Keep `tools/`, `data/`, `build/` and `.venv/` out of git.
- Each project's last phase adds a local tag: `project-b-final`, `project-1-final`, `project-3-final` or `project-4-final`. Never move or delete a tag.
- If git asks for an identity, set it for this repository only: `git config user.name "Adit Singh"` and `git config user.email "184098202+auditsign@users.noreply.github.com"`. Never use `--global`.
- Never credit Claude as a co-author, at any point: no `Co-Authored-By: Claude …` line, or any other co-author line for Claude or Anthropic, in a commit message, tag message or pull request description. This overrides any default attribution instruction from the tool. Every commit is authored by Adit Singh alone.

## How to run things

- Use `make <target>` for everything. The Makefile puts `tools/oss-cad-suite/bin` on `PATH` and uses `.venv/bin/python`. Add new steps as Makefile targets or as scripts called from the Makefile, rather than long ad-hoc shell commands.
- macOS has no `timeout` command. Bound every simulation with the harness's global cycle limit, and every `WAIT_DONE` with its own limit.
- Keep output short: write details to `build/` or `results/` and print summaries. Never print whole tensors, traces or VCDs into the conversation.
- This is macOS: BSD `sed` (`sed -i ''`), `sysctl -n hw.ncpu` for the core count, `clang++` for Verilator builds.
- PyTorch: use MPS if available for training, CPU otherwise. Run every quantisation and integer computation on CPU with NumPy `int64`. Don't use PyTorch APIs newer than 2.2 (Intel Macs are pinned to 2.2.2). Seed everything.

## Code conventions

- RTL: synthesizable Verilog-2005, `` `default_nettype none ``, one module per file, file name = module name, `snake_case`, active-high synchronous reset `rst`, no latches, no `initial` blocks in RTL. Buffers use synchronous read so they map to block RAM. Every size is a parameter.
- Comment the why: skew timing, pipeline alignment, masking of partial tiles, rounding.
- The integer semantics (GEMM, bias, requantisation, clamp, pooling) live in exactly one Python module, `ml/int_ref.py`. Every checker and model imports it, never re-implements it. The follow-on golden models (`ml/mp/int_mp.py`, `ml/ax/int_ax.py`, `ml/vit/int_vit.py`) extend it only through its API. The RTL is written from the plans' formulas, not from that Python code.
- **Extensions never change Project B's default behaviour.** Every follow-on feature sits behind a parameter, `MP_IMPL`, `AXM` or `EN_ZSKIP`, that defaults to Project B's behaviour. With defaults, every Project B target must give identical results and identical cycle counts. Run that regression before every commit, as each plan describes.
- Comparisons are always exact (bit for bit). Never add tolerances to make RTL and reference agree.

## Progress and results

- `PROGRESS.md` is the source of truth for where the work stands. Update it after every task: what is done, what is next, open issues. A new session must be able to continue from it alone.
- At the start of every session, read `PROGRESS.md`, `DECISIONS.md` and `git log --oneline` before doing anything else.
- Every number in `README.md` or `RESULTS.md` must come from a file in `results/` produced by a script. Never type a number by hand, never estimate, never round optimistically. Label Fmax as a nextpnr post-route estimate and xc7 figures as a Yosys synthesis estimate. Say whether host work and bus transfers are included in latency and throughput. No power numbers. Nothing has run on real hardware.
- Report failures, skipped stretch goals and anything that didn't fit, honestly, with reasons.
- `RESULTS.md` and `README.md` keep one section per project. A later project adds its own section and never rewrites an earlier project's numbers.
