# Decisions

One line per decision: date | phase | decision | reason.

- 2026-12-14 | P0 | Host is an Intel Mac (x86_64, 16 cores): torch 2.2.2, torchvision 0.17.2, numpy 1.26.4 as installed by the setup script | setup script pins these for Intel
- 2026-12-14 | P0 | OSS CAD Suite reused from ../riscv-pipeline/tools via symlink (setup script default) | saves the download; read-only reuse allowed by CLAUDE.md
- 2026-12-14 | P0 | Makefile stub targets exit 1 until their phase implements them | a stub must never look like a passing step
