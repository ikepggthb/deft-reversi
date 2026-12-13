#!/usr/bin/env bash
set -euo pipefail
[[ -d "$HOME/google-cloud-sdk/bin" ]] && export PATH="$HOME/google-cloud-sdk/bin:$PATH"

# スポット VM を VMS 台まとめて起動する（複数ゾーン分散・在庫切れ時フォールバック・冪等リトライ対応）。
# 使い方: ./launch.sh [config.env]
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CFG="${1:-$SCRIPT_DIR/config.env}"
[[ -f "$CFG" ]] || { echo "Error: $CFG が見つかりません。"; exit 1; }
# shellcheck source=/dev/null
source "$CFG"

command -v gcloud >/dev/null || { echo "Error: gcloud CLI が見つかりません。"; exit 1; }

# GCP_ZONES 配列が未指定なら単一 GCP_ZONE を使う
if [[ -z "${GCP_ZONES+x}" || ${#GCP_ZONES[@]} -eq 0 ]]; then
  GCP_ZONES=("$GCP_ZONE")
fi

# VM 名は英小文字・数字・ハイフンのみ（最大 63 文字）
PREFIX="deft-sp-$(echo "$RUN_NAME" | tr '[:upper:]_' '[:lower:]-' | tr -cd 'a-z0-9-' | cut -c1-40)"
LABEL_RUN="$(echo "$RUN_NAME" | tr '[:upper:]_' '[:lower:]-' | tr -cd 'a-z0-9-' | cut -c1-63)"
STARTUP_URL="gs://${GCS_BUCKET}/${RUN_NAME}/assets/worker.sh"

# アセットが上がっているか確認
gcloud storage ls "$STARTUP_URL" >/dev/null 2>&1 || {
  echo "Error: ${STARTUP_URL} が見つかりません。先に ./upload.sh を実行してください。"
  exit 1
}

# 既に起動中の VM 名一覧を取得（プリエンプション後の再投入時に重複起動を防ぐ）
RUNNING_NAMES="$(gcloud compute instances list \
  --project="$GCP_PROJECT" \
  --filter="labels.app=deft-selfplay AND labels.run=${LABEL_RUN}" \
  --format="value(name)" 2>/dev/null || true)"

TOTAL_CHUNKS=$(( (TOTAL_GAMES + GAMES_PER_CHUNK - 1) / GAMES_PER_CHUNK ))
DONE_LIST="$(gcloud storage ls "gs://${GCS_BUCKET}/${RUN_NAME}/chunks/chunk_*.tar.*" 2>/dev/null || true)"

vm_has_pending_chunks() {
  local vid="$1"
  for (( c = vid; c < TOTAL_CHUNKS; c += VMS )); do
    local tag
    tag="$(printf 'chunk_%04d.tar.' "$c")"
    if ! grep -q "$tag" <<< "$DONE_LIST"; then
      return 0
    fi
  done
  return 1
}

fallback_zones_for() {
  local primary="$1"
  local region="${primary%-*}"
  local candidates=("$primary")
  for suffix in a b c d f; do
    local z="${region}-${suffix}"
    [[ "$z" != "$primary" ]] && candidates+=("$z")
  done
  echo "${candidates[@]}"
}

echo "Launching up to ${VMS} Spot VM(s): type=${MACHINE_TYPE}, zones=(${GCP_ZONES[*]}), run=${RUN_NAME}"
for (( i = 0; i < VMS; i++ )); do
  NAME="${PREFIX}-$(printf '%02d' "$i")"
  if grep -qx "$NAME" <<< "$RUNNING_NAMES"; then
    echo "  Skip ${NAME} (already running)"
    continue
  fi
  if ! vm_has_pending_chunks "$i"; then
    echo "  Skip ${NAME} (all assigned chunks already complete)"
    continue
  fi

  PRIMARY_ZONE="${GCP_ZONES[$(( i % ${#GCP_ZONES[@]} ))]}"
  CREATED=0
  for z in $(fallback_zones_for "$PRIMARY_ZONE"); do
    echo "  Creating ${NAME} (vm_id=${i}/${VMS}) in ${z} ..."
    if gcloud compute instances create "$NAME" \
      --project="$GCP_PROJECT" \
      --zone="$z" \
      --machine-type="$MACHINE_TYPE" \
      --provisioning-model=SPOT \
      --instance-termination-action=DELETE \
      --boot-disk-size="${BOOT_DISK_GB}GB" \
      --boot-disk-type=pd-balanced \
      --image-family=debian-12 \
      --image-project=debian-cloud \
      --scopes=cloud-platform \
      --labels="app=deft-selfplay,run=${LABEL_RUN}" \
      --metadata="startup-script-url=${STARTUP_URL},deft-bucket=${GCS_BUCKET},deft-run=${RUN_NAME},deft-vm-id=${i},deft-vms=${VMS}" \
      --quiet; then
      CREATED=1
      break
    else
      echo "  Warning: failed in ${z}, trying next fallback zone ..."
    fi
  done
  if [[ "$CREATED" -eq 0 ]]; then
    echo "Error: could not create ${NAME} in any zone of ${PRIMARY_ZONE%-*}"
    exit 1
  fi
done

echo "Launched! 進捗確認: ./status.sh $(basename "$CFG")"
