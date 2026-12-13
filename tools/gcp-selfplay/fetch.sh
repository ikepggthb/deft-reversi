#!/usr/bin/env bash
set -euo pipefail
[[ -d "$HOME/google-cloud-sdk/bin" ]] && export PATH="$HOME/google-cloud-sdk/bin:$PATH"

# GCS から全チャンクをダウンロード・展開し、local/games/<RUN_NAME>/ へ格納する。
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
CFG="${1:-$SCRIPT_DIR/config.env}"
[[ -f "$CFG" ]] || { echo "Error: $CFG が見つかりません。"; exit 1; }
# shellcheck source=/dev/null
source "$CFG"

resolve_path() {
  case "$1" in
    /*) echo "$1" ;;
    *)  echo "$REPO_ROOT/$1" ;;
  esac
}

OUT_DIR="$REPO_ROOT/local/games/${RUN_NAME}"
ARC_DIR="$OUT_DIR/_archives"
mkdir -p "$OUT_DIR" "$ARC_DIR"

echo "Downloading chunks from gs://${GCS_BUCKET}/${RUN_NAME}/chunks/ -> ${ARC_DIR} ..."
gcloud storage cp "gs://${GCS_BUCKET}/${RUN_NAME}/chunks/*.tar.*" "$ARC_DIR/"

echo "Extracting .dgen shards into ${OUT_DIR} ..."
shopt -s nullglob
for f in "$ARC_DIR"/*.tar.zst; do
  zstd -dc "$f" | tar -C "$OUT_DIR" -xf -
done
for f in "$ARC_DIR"/*.tar.gz; do
  tar -C "$OUT_DIR" -xzf "$f"
done
shopt -u nullglob

# 序盤全展開データと 8 手目シードをハードリンクして build-dataset にそのまま渡せる状態にする
OPENING="$(resolve_path "$OPENING_DGEN_PATH")"
SEEDS="$(resolve_path "$SEEDS_PATH")"
[[ -f "$OPENING" ]] && ln -f "$OPENING" "$OUT_DIR/opening.dgen"
[[ -f "$SEEDS" ]] && ln -f "$SEEDS" "$OUT_DIR/ply08_seeds.bin"

rm -rf "$ARC_DIR"

COUNT="$(find "$OUT_DIR" -maxdepth 1 -name 'selfplay_*.dgen' | wc -l)"
SIZE="$(du -sh "$OUT_DIR" | cut -f1)"
echo "Fetch complete: ${OUT_DIR} (${COUNT} selfplay shards, ${SIZE})"
echo "次ステップ例:"
echo "  target-v3/release/deft-reversi-train build-dataset \\"
echo "    --input local/games/${RUN_NAME} \\"
echo "    --out-dir local/datasets/${RUN_NAME}-w03 \\"
echo "    --blend-search 0.3 --include-perturbed-midgame true --threads 8"
