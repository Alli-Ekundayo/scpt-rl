#!/usr/bin/env bash
# Idempotent one-command Kaggle environment bootstrapper for SCPT-RL.
#
# Usage inside any Kaggle Notebook cell:
#   !bash scripts/kaggle_setup.sh
#
# Behavior:
#   1. Reuses prebuilt Rust wheels (pcb_parser, pcb_router) if found in
#      /kaggle/working/wheels or any attached /kaggle/input/*/wheels dataset (~3s).
#   2. Otherwise installs minimal rustup + maturin, builds release PyO3 wheels,
#      and caches them to /kaggle/working/wheels/ for reuse in later sessions (~2-3 min).
#   3. Installs scpt in editable mode without disturbing Kaggle's preinstalled PyTorch/CUDA.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WHEEL_CACHE="${SCPT_WHEEL_CACHE:-/kaggle/working/wheels}"
mkdir -p "$WHEEL_CACHE"

echo "=== [1/4] Python runtime dependencies (preserving Kaggle PyTorch) ==="
pip install -q --no-input gymnasium pyyaml scipy

echo "=== [2/4] Searching for cached pcb_parser / pcb_router wheels ==="
PY_TAG="$(python3 -c 'import sys; print(f"cp{sys.version_info.major}{sys.version_info.minor}")')"
FOUND_PARSER=""
FOUND_ROUTER=""
for search_root in "$WHEEL_CACHE" /kaggle/input; do
    if [ -d "$search_root" ]; then
        p=$(find -L "$search_root" -maxdepth 6 -name "pcb_parser-*-${PY_TAG}-*.whl" 2>/dev/null | head -n 1 || true)
        r=$(find -L "$search_root" -maxdepth 6 -name "pcb_router-*-${PY_TAG}-*.whl" 2>/dev/null | head -n 1 || true)
        [ -n "$p" ] && [ -z "$FOUND_PARSER" ] && FOUND_PARSER="$p"
        [ -n "$r" ] && [ -z "$FOUND_ROUTER" ] && FOUND_ROUTER="$r"
    fi
done

if [ -n "$FOUND_PARSER" ] && [ -n "$FOUND_ROUTER" ]; then
    echo "Found cached wheels for $PY_TAG:"
    echo "  $FOUND_PARSER"
    echo "  $FOUND_ROUTER"
    pip install -q --force-reinstall --no-deps "$FOUND_PARSER" "$FOUND_ROUTER"
    cp -n "$FOUND_PARSER" "$WHEEL_CACHE/" 2>/dev/null || true
    cp -n "$FOUND_ROUTER" "$WHEEL_CACHE/" 2>/dev/null || true
else
    echo "=== [3/4] Installing minimal Rust toolchain + maturin and building release wheels ==="
    if ! command -v cargo >/dev/null 2>&1; then
        curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable
    fi
    export PATH="$HOME/.cargo/bin:$PATH"
    # Build in /tmp so Cargo build scripts run even when /kaggle/working is mounted noexec
    # (and avoid bloating /kaggle/working with ~2 GB of target/ artifacts).
    export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/tmp/scpt_cargo_target}"
    mkdir -p "$CARGO_TARGET_DIR"
    pip install -q --no-input "maturin>=1.4,<2.0"

    (cd "$REPO_ROOT/rust/pcb_parser" && maturin build --release -o "$WHEEL_CACHE")
    (cd "$REPO_ROOT/rust/pcb_router" && maturin build --release -o "$WHEEL_CACHE")

    pip install -q --force-reinstall --no-deps "$WHEEL_CACHE"/pcb_parser-*-"${PY_TAG}"-*.whl "$WHEEL_CACHE"/pcb_router-*-"${PY_TAG}"-*.whl
fi

echo "=== [4/4] Installing scpt package (editable, --no-deps) ==="
pip install -q --no-deps -e "$REPO_ROOT"

python3 -c "
import torch, pcb_parser, pcb_router, scpt
print('READY | torch:', torch.__version__, '| cuda:', torch.cuda.is_available(), '| gpus:', torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    print(f'  cuda:{i}: {props.name} ({props.total_memory / 1e9:.1f} GB)')
"
