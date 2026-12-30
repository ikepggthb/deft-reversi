#!/usr/bin/env bash
set -euo pipefail

# 生成した .dgen（opening.dgen + selfplay_s*.dgen）から .rd データセットを構築するスクリプト。
# 使い方例:
#   tools/local-selfplay/build.sh
#   BLEND_SEARCH=0.0 OUT_DIR=local/datasets/2026-12-31_selfplay-v25-w00 tools/local-selfplay/build.sh

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

RUN_NAME="${RUN_NAME:-2026-12-31_selfplay-v25}"
IN_DIR="${IN_DIR:-$REPO_ROOT/local/games/$RUN_NAME}"
BLEND_SEARCH="${BLEND_SEARCH:-0.3}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/local/datasets/${RUN_NAME}-w03}"
THREADS="${THREADS:-8}"
BIN="${BIN:-$REPO_ROOT/target-v3/release/deft-reversi-train}"

if [[ ! -x "$BIN" ]]; then
  RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release --bin deft-reversi-train --target-dir "$REPO_ROOT/target-v3"
fi

"$BIN" build-dataset \
  --input "$IN_DIR" \
  --out-dir "$OUT_DIR" \
  --blend-search "$BLEND_SEARCH" \
  --extreme-threshold 48 \
  --extreme-keep 0.20 \
  --valid-permille 10 \
  --test-permille 10 \
  --threads "$THREADS"
