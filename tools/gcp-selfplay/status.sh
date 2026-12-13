#!/usr/bin/env bash
set -euo pipefail
[[ -d "$HOME/google-cloud-sdk/bin" ]] && export PATH="$HOME/google-cloud-sdk/bin:$PATH"

# GCS 上の完了チャンク数と稼働中スポット VM の状態を表示する。
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CFG="${1:-$SCRIPT_DIR/config.env}"
[[ -f "$CFG" ]] || { echo "Error: $CFG が見つかりません。"; exit 1; }
# shellcheck source=/dev/null
source "$CFG"

TOTAL_CHUNKS=$(( (TOTAL_GAMES + GAMES_PER_CHUNK - 1) / GAMES_PER_CHUNK ))
LABEL_RUN="$(echo "$RUN_NAME" | tr '[:upper:]_' '[:lower:]-' | tr -cd 'a-z0-9-' | cut -c1-63)"

echo "=== Run: ${RUN_NAME} (target: ${TOTAL_GAMES} games / ${TOTAL_CHUNKS} chunks) ==="
DONE_CHUNKS="$(gcloud storage ls "gs://${GCS_BUCKET}/${RUN_NAME}/chunks/chunk_*.tar.*" 2>/dev/null | wc -l || true)"
PARTIAL_CHUNKS="$(gcloud storage ls "gs://${GCS_BUCKET}/${RUN_NAME}/chunks/partial_*.tar.*" 2>/dev/null | wc -l || true)"
PCT=$(( DONE_CHUNKS * 100 / TOTAL_CHUNKS ))
echo "Completed chunks: ${DONE_CHUNKS} / ${TOTAL_CHUNKS} (${PCT}%)  |  Partial (preempted): ${PARTIAL_CHUNKS}"

echo ""
echo "=== Running Spot VMs ==="
gcloud compute instances list \
  --project="$GCP_PROJECT" \
  --filter="labels.app=deft-selfplay AND labels.run=${LABEL_RUN}" \
  --format="table(name,zone,machineType.basename(),status,creationTimestamp)"
