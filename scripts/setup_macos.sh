#!/usr/bin/env bash
# setup_macos.sh - installs the Project B toolchain inside this repository.
#
# Installs (no sudo, no Homebrew, nothing outside the repo folder):
#   tools/oss-cad-suite/   Yosys, nextpnr-ecp5, Icarus Verilog, Verilator, GTKWave
#                          (linked from ../riscv-pipeline/tools if Project A is next door)
#   tools/uv/uv            uv, the Python package and interpreter manager
#   tools/python/          a private Python 3.12 managed by uv
#   .venv/                 virtual environment with PyTorch, torchvision, NumPy, matplotlib
#   data/                  MNIST (required) and CIFAR-10 (for stretch goal S3)
#   tools/env.sh           PATH setup for manual use (the Makefile sets PATH itself)
#
# Safe to run more than once: finished steps are skipped.
# Requires: macOS with Xcode Command Line Tools (git, make, clang, curl).

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TOOLS="$ROOT/tools"
DL="$TOOLS/downloads"
DATA="$ROOT/data"
mkdir -p "$TOOLS" "$DL" "$DATA"

log()  { printf '\n==> %s\n' "$*"; }
warn() { printf 'WARNING: %s\n' "$*" >&2; }
die()  { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------- checks
[ "$(uname -s)" = "Darwin" ] || die "This script is for macOS only."

case "$(uname -m)" in
  arm64)  ARCH="arm64";  UV_ARCH="aarch64" ;;
  x86_64) ARCH="x64";    UV_ARCH="x86_64" ;;
  *)      die "Unsupported CPU architecture: $(uname -m)" ;;
esac
log "macOS on $ARCH, repository at $ROOT"

for c in git make clang clang++ python3 curl tar; do
  command -v "$c" >/dev/null 2>&1 \
    || die "'$c' not found. Install the Xcode Command Line Tools (run: xcode-select --install), then rerun."
done
git --version >/dev/null 2>&1 || die "git is not usable. Install the Xcode Command Line Tools (xcode-select --install)."

# ---------------------------------------------------------------- helpers
# latest_asset_url <owner/repo> <regex>
# Prints the download URL of the newest release asset whose name matches <regex>.
# Tries the GitHub API first, then the public release page as a fallback.
latest_asset_url() {
  repo="$1"; pattern="$2"
  url="$(curl -fsSL -H 'Accept: application/vnd.github+json' \
           "https://api.github.com/repos/$repo/releases/latest" 2>/dev/null \
        | python3 -c '
import json, re, sys
pat = re.compile(sys.argv[1])
try:
    data = json.load(sys.stdin)
except Exception:
    sys.exit(1)
for a in data.get("assets", []):
    if pat.search(a.get("name", "")):
        print(a["browser_download_url"])
        break
' "$pattern" || true)"
  if [ -z "$url" ]; then
    # Fallback: read the tag from the /releases/latest redirect, then the asset list page.
    tag="$(curl -fsSIL -o /dev/null -w '%{url_effective}' "https://github.com/$repo/releases/latest" | sed 's#.*/tag/##')"
    [ -n "$tag" ] || return 1
    url="$(curl -fsSL "https://github.com/$repo/releases/expanded_assets/$tag" \
          | python3 -c '
import re, sys
pat = re.compile(sys.argv[1])
html = sys.stdin.read()
for href in re.findall(r"href=\"(/[^\"]+/releases/download/[^\"]+)\"", html):
    if pat.search(href.rsplit("/", 1)[-1]):
        print("https://github.com" + href)
        break
' "$pattern" || true)"
  fi
  [ -n "$url" ] || return 1
  printf '%s\n' "$url"
}

# download <url> <dest-file>
# Reuses an archive that is already complete; otherwise downloads it fresh, with retries.
download() {
  if [ -f "$2" ] && tar -tzf "$2" >/dev/null 2>&1; then
    log "Archive already downloaded: $(basename "$2")"
    return 0
  fi
  rm -f "$2"
  curl -fL --retry 3 --retry-delay 5 -o "$2.part" "$1"
  mv "$2.part" "$2"
}

# ---------------------------------------------------------------- OSS CAD Suite
SIBLING_OCS="$ROOT/../riscv-pipeline/tools/oss-cad-suite"
if [ -x "$TOOLS/oss-cad-suite/bin/yosys" ]; then
  log "OSS CAD Suite already available, skipping"
elif [ -x "$SIBLING_OCS/bin/yosys" ]; then
  log "Reusing OSS CAD Suite from ../riscv-pipeline (Project A)"
  rm -rf "$TOOLS/oss-cad-suite"
  ln -s "$(cd "$SIBLING_OCS" && pwd)" "$TOOLS/oss-cad-suite"
else
  log "Finding the latest OSS CAD Suite release for darwin-$ARCH"
  OCS_URL="$(latest_asset_url YosysHQ/oss-cad-suite-build "^oss-cad-suite-darwin-${ARCH}-[0-9]+\.tgz$")" \
    || die "Could not find an OSS CAD Suite release for darwin-$ARCH. Wait two minutes and rerun (GitHub rate limit)."
  OCS_TGZ="$DL/$(basename "$OCS_URL")"
  log "Downloading $(basename "$OCS_URL") (several hundred MB)"
  download "$OCS_URL" "$OCS_TGZ"
  log "Extracting OSS CAD Suite"
  rm -rf "$TOOLS/oss-cad-suite"
  tar -xzf "$OCS_TGZ" -C "$TOOLS"
  [ -d "$TOOLS/oss-cad-suite/bin" ] || die "Unexpected archive layout: tools/oss-cad-suite/bin is missing."
fi
# Clear the macOS quarantine flag in case the files carry it (harmless if absent).
xattr -dr com.apple.quarantine "$TOOLS/oss-cad-suite/" 2>/dev/null || true

# ---------------------------------------------------------------- uv
UV="$TOOLS/uv/uv"
if [ -x "$UV" ]; then
  log "uv already installed"
else
  log "Finding the latest uv release for $UV_ARCH-apple-darwin"
  UV_URL="$(latest_asset_url astral-sh/uv "^uv-${UV_ARCH}-apple-darwin\.tar\.gz$")" \
    || die "Could not find a uv release. Wait two minutes and rerun."
  UV_TGZ="$DL/$(basename "$UV_URL")"
  download "$UV_URL" "$UV_TGZ"
  rm -rf "$TOOLS/uv-extract" "$TOOLS/uv"
  mkdir -p "$TOOLS/uv-extract" "$TOOLS/uv"
  tar -xzf "$UV_TGZ" -C "$TOOLS/uv-extract"
  UV_BIN="$(find "$TOOLS/uv-extract" -type f -name uv | head -n 1)"
  [ -n "$UV_BIN" ] || die "Unexpected uv archive layout: no 'uv' binary found."
  cp "$UV_BIN" "$UV"
  chmod +x "$UV"
  rm -rf "$TOOLS/uv-extract"
  xattr -d com.apple.quarantine "$UV" 2>/dev/null || true
fi

# Keep uv's interpreters and cache inside the repo.
export UV_PYTHON_INSTALL_DIR="$TOOLS/python"
export UV_CACHE_DIR="$TOOLS/uv-cache"

# ---------------------------------------------------------------- Python venv
if [ -x "$ROOT/.venv/bin/python" ] && "$ROOT/.venv/bin/python" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else 1)' 2>/dev/null; then
  log "Python 3.12 venv already present"
else
  log "Creating .venv with a private Python 3.12 (managed by uv)"
  rm -rf "$ROOT/.venv"
  "$UV" venv --python 3.12 --python-preference only-managed "$ROOT/.venv"
fi
PY="$ROOT/.venv/bin/python"

if "$PY" -c 'import torch, torchvision, numpy, matplotlib' 2>/dev/null; then
  log "Python packages already installed"
else
  if [ "$ARCH" = "x64" ]; then
    # PyTorch 2.2.x is the last release with macOS Intel wheels.
    log "Installing PyTorch 2.2.2 (last release for Intel Macs) and friends"
    "$UV" pip install --python "$PY" "torch==2.2.2" "torchvision==0.17.2" "numpy<2" matplotlib
  else
    log "Installing PyTorch, torchvision, NumPy, matplotlib"
    "$UV" pip install --python "$PY" torch torchvision numpy matplotlib
  fi
fi

# ---------------------------------------------------------------- datasets
fetch_dataset() {
  name="$1"
  "$PY" - "$DATA" "$name" <<'PY'
import sys
from torchvision import datasets
root, name = sys.argv[1], sys.argv[2]
cls = {"MNIST": datasets.MNIST, "CIFAR10": datasets.CIFAR10}[name]
for train in (True, False):
    cls(root=root, train=train, download=True)
print(f"{name}: ok")
PY
}
log "Downloading MNIST into data/"
fetch_dataset MNIST || { warn "MNIST download failed, retrying in 30 s"; sleep 30; fetch_dataset MNIST; } \
  || die "MNIST download failed twice. Check the network and rerun."
log "Downloading CIFAR-10 into data/ (about 170 MB, used only by stretch goal S3)"
fetch_dataset CIFAR10 || { warn "CIFAR-10 download failed, retrying in 30 s"; sleep 30; fetch_dataset CIFAR10; } \
  || warn "CIFAR-10 download failed; stretch goal S3 will need it (rerun this script later)."

# ---------------------------------------------------------------- env.sh
cat > "$TOOLS/env.sh" <<EOF
# Source this file to use the Project B tools in a terminal:  source tools/env.sh
export PATH="$TOOLS/oss-cad-suite/bin:\$PATH"
export UV_PYTHON_INSTALL_DIR="$TOOLS/python"
export UV_CACHE_DIR="$TOOLS/uv-cache"
EOF

# ---------------------------------------------------------------- verification
export PATH="$TOOLS/oss-cad-suite/bin:$PATH"
log "Checking tools"
ok=1
# check <label> <command> [args]: the command must exist; prints the first line of its output.
check() {
  name="$1"; shift
  if command -v "$1" >/dev/null 2>&1; then
    out="$( ("$@" 2>&1 || true) | head -n 1 )" || true
    printf '  %-16s %s\n' "$name" "$out"
  else
    printf '  %-16s NOT FOUND\n' "$name"; ok=0
  fi
}
check yosys        yosys -V
check nextpnr-ecp5 nextpnr-ecp5 --version
check iverilog     iverilog -V
check verilator    verilator --version
check uv           "$UV" --version

if out="$("$PY" -c '
import platform, torch, torchvision, numpy
mps = torch.backends.mps.is_available() if hasattr(torch.backends, "mps") else False
print(f"Python {platform.python_version()}, torch {torch.__version__}, torchvision {torchvision.__version__}, numpy {numpy.__version__}, MPS {mps}")
' 2>&1)"; then
  printf '  %-16s %s\n' "python stack" "$out"
else
  printf '  %-16s FAILED: %s\n' "python stack" "$out"; ok=0
fi

du -sh "$TOOLS" "$DATA" 2>/dev/null | awk '{print "  size " $2 ": " $1}'

if [ "$ok" -eq 1 ]; then
  log "Setup complete."
else
  die "Setup finished with failures (see above)."
fi
