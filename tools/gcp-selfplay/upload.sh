#!/usr/bin/env bash
set -euo pipefail
[[ -d "$HOME/google-cloud-sdk/bin" ]] && export PATH="$HOME/google-cloud-sdk/bin:$PATH"

# ソースアーカイブ・モデル・シード・XOT・ワーカーを GCS バケットへアップロードする。
# VM 側で `-C target-cpu=native` ビルドするため、ローカルでのクロスビルドは不要。
# 使い方: ./upload.sh [config.env]
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
CFG="${1:-$SCRIPT_DIR/config.env}"
[[ -f "$CFG" ]] || { echo "Error: $CFG が見つかりません。config.env.example をコピーして作成してください。"; exit 1; }
# shellcheck source=/dev/null
source "$CFG"

command -v gcloud >/dev/null || { echo "Error: gcloud CLI が見つかりません。"; exit 1; }

resolve_path() {
  case "$1" in
    /*) echo "$1" ;;
    *)  echo "$REPO_ROOT/$1" ;;
  esac
}

MODEL="$(resolve_path "$MODEL_PATH")"
SEEDS="$(resolve_path "$SEEDS_PATH")"
XOT="$(resolve_path "$XOT_PATH")"

for f in "$MODEL" "$SEEDS" "$XOT"; do
  [[ -f "$f" ]] || { echo "Error: ファイルが見つかりません: $f"; exit 1; }
done

SRC_TAR="$(mktemp /tmp/deft-src-XXXXXX.tar.gz)"
MODEL_ZST="$(mktemp /tmp/deft-model-XXXXXX.dpr2.zst)"
trap 'rm -f "$SRC_TAR" "$MODEL_ZST"' EXIT

echo "Packaging workspace source -> ${SRC_TAR} ..."
tar -C "$REPO_ROOT" -czf "$SRC_TAR" \
  --exclude='./target*' \
  --exclude='./local' \
  --exclude='./.git' \
  --exclude='./deft-reversi-web' \
  --exclude='./tools/hip-trainer/target' \
  --exclude='__pycache__' \
  ./Cargo.toml \
  ./Cargo.lock \
  ./rust-toolchain.toml \
  ./deft-reversi-engine \
  ./deft-reversi-book \
  ./deft-reversi-train \
  ./deft-reversi-cli \
  ./deft-reversi-desktop
ls -lh "$SRC_TAR"

echo "Compressing model with zstd -3 -> ${MODEL_ZST} ..."
zstd -T0 -3 -q -f "$MODEL" -o "$MODEL_ZST"
ls -lh "$MODEL" "$MODEL_ZST"

DST="gs://${GCS_BUCKET}/${RUN_NAME}/assets"
echo "Uploading assets to ${DST} ..."
gcloud storage cp "$SRC_TAR"                 "${DST}/src.tar.gz"
gcloud storage cp "$MODEL_ZST"               "${DST}/model.dpr2.zst"
gcloud storage cp "$SEEDS"                   "${DST}/ply08_seeds.bin"
gcloud storage cp "$XOT"                     "${DST}/openingslarge.txt"
gcloud storage cp "$SCRIPT_DIR/worker.sh"    "${DST}/worker.sh"
gcloud storage cp "$CFG"                     "${DST}/config.env"

echo "Upload complete: ${DST}"
