# Decisions

One line per decision: date | phase | decision | reason.

- 2026-12-14 | P0 | Host is an Intel Mac (x86_64, 16 cores): torch 2.2.2, torchvision 0.17.2, numpy 1.26.4 as installed by the setup script | setup script pins these for Intel
- 2026-12-14 | P0 | OSS CAD Suite reused from ../riscv-pipeline/tools via symlink (setup script default) | saves the download; read-only reuse allowed by CLAUDE.md
- 2026-12-14 | P0 | Makefile stub targets exit 1 until their phase implements them | a stub must never look like a passing step
- 2026-12-14 | P1 | Shared checkpoint ../riscv-pipeline/model/xqdot/checkpoints/mnist_fp32.pt copied (section 2.1); loads strictly into ml/model.py; kept unchanged as ml/checkpoints/mnist_fp32_shared.pt | plan prefers one network across projects
- 2026-12-14 | P1 | Shared checkpoint scored 98.29% (< 98.5%), so the Phase 1 fallback ran: 4 more epochs at lr 5e-4 on MPS -> 98.63%; ml/checkpoints/mnist_fp32.pt is this fine-tuned net, so it differs from Project 2's network | O1 acceptance requires >= 98.5%; plan's own fallback
- 2026-12-14 | P1 | Python files run as `python ml/x.py` with PYTHONPATH = repo root (set in Makefile); modules import fully qualified (ml.model, not model) | avoids ml/model.py shadowing the top-level model/ package
