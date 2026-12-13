#!/usr/bin/env bash
set -euo pipefail
[[ -d "$HOME/google-cloud-sdk/bin" ]] && export PATH="$HOME/google-cloud-sdk/bin:$PATH"

# このランで起動したスポット VM を全ゾーンまとめて削除する。
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CFG="${1:-$SCRIPT_DIR/config.env}"
[[ -f "$CFG" ]] || { echo "Error: $CFG が見つかりません。"; exit 1; }
# shellcheck source=/dev/null
source "$CFG"

LABEL_RUN="$(echo "$RUN_NAME" | tr '[:upper:]_' '[:lower:]-' | tr -cd 'a-z0-9-' | cut -c1-63)"
ROWS="$(gcloud compute instances list \
  --project="$GCP_PROJECT" \
  --filter="labels.app=deft-selfplay AND labels.run=${LABEL_RUN}" \
  --format="value(name,zone.basename())" 2>/dev/null || true)"

if [[ -z "$ROWS" ]]; then
  echo "稼働中の VM はありません (${RUN_NAME})。"
  exit 0
fi

echo "Deleting Spot VMs for ${RUN_NAME}:"
while read -r name zone; do
  [[ -n "$name" ]] || continue
  echo "  Deleting ${name} (${zone}) ..."
  gcloud compute instances delete "$name" --project="$GCP_PROJECT" --zone="$zone" --quiet
done <<< "$ROWS"
