#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# GCE スポット VM 内で自動実行される自己対局ワーカー
# - GCS からソース・モデル・シードを取得
# - その場で `-C target-cpu=native` ビルド（同じ MACHINE_TYPE のキャッシュが GCS にあれば再利用）
# - 担当チャンクを順次実行し、1 チャンクごとに zstd 圧縮 → GCS へ即アップロード
# - 既に GCS に完了済みチャンクがあれば自動スキップ（プリエンプション再投入対応）
# - SIGTERM（スポット強制終了 30 秒前通知）受信時は即 flush → 部分保存して終了
# - 全担当チャンク完了で VM 自身を削除（課金忘れ防止）
# ==============================================================================

META="http://metadata.google.internal/computeMetadata/v1"
meta() {
  curl -sf -H "Metadata-Flavor: Google" "${META}/$1"
}

GCS_BUCKET="$(meta instance/attributes/deft-bucket)"
RUN_NAME="$(meta instance/attributes/deft-run)"
VM_ID="$(meta instance/attributes/deft-vm-id)"
VMS="$(meta instance/attributes/deft-vms)"
INSTANCE_NAME="$(meta instance/name)"
ZONE_FULL="$(meta instance/zone)"
ZONE="${ZONE_FULL##*/}"
MACHINE_FULL="$(meta instance/machine-type)"
MACHINE="${MACHINE_FULL##*/}"

WORK="/tmp/deft-selfplay"
mkdir -p "$WORK"
cd "$WORK"

ASSETS="gs://${GCS_BUCKET}/${RUN_NAME}/assets"
CHUNKS_GCS="gs://${GCS_BUCKET}/${RUN_NAME}/chunks"
LOGS_GCS="gs://${GCS_BUCKET}/${RUN_NAME}/logs"
BIN_CACHE="${ASSETS}/bin-${MACHINE}-${ZONE}"

log() {
  echo "[$(date -Is)] [vm${VM_ID}/${INSTANCE_NAME}] $*" | tee -a "$WORK/worker.log"
}

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq zstd curl >/dev/null 2>&1 || true

log "Downloading model, seeds, XOT, config from ${ASSETS} ..."
gcloud storage cp \
  "${ASSETS}/model.dpr2.zst" \
  "${ASSETS}/ply08_seeds.bin" \
  "${ASSETS}/openingslarge.txt" \
  "${ASSETS}/config.env" \
  "$WORK/"
zstd -dc "$WORK/model.dpr2.zst" > "$WORK/model.dpr2"
rm -f "$WORK/model.dpr2.zst"

# shellcheck source=/dev/null
source "$WORK/config.env"

# 同一マシンタイプ向けのビルド済みバイナリが GCS にあれば即利用、無ければその場で native ビルド
if gcloud storage cp "$BIN_CACHE" "$WORK/deft-reversi-train" >/dev/null 2>&1; then
  chmod +x "$WORK/deft-reversi-train"
  log "Reused cached native binary from ${BIN_CACHE}"
else
  log "Building deft-reversi-train natively (-C target-cpu=native) on ${MACHINE} ..."
  apt-get install -y -qq build-essential pkg-config git ca-certificates >/dev/null 2>&1
  if ! command -v cargo >/dev/null 2>&1; then
    export RUSTUP_HOME="/root/.rustup"
    export CARGO_HOME="/root/.cargo"
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain none --profile minimal >/dev/null 2>&1
    export PATH="${CARGO_HOME}/bin:${PATH}"
  fi
  mkdir -p "$WORK/src"
  gcloud storage cp "${ASSETS}/src.tar.gz" "$WORK/src.tar.gz"
  tar -C "$WORK/src" -xzf "$WORK/src.tar.gz"
  (
    cd "$WORK/src"
    RUSTFLAGS="-C target-cpu=native" cargo build --release -p deft_reversi_train >> "$WORK/worker.log" 2>&1
  )
  cp "$WORK/src/target/release/deft-reversi-train" "$WORK/deft-reversi-train"
  chmod +x "$WORK/deft-reversi-train"
  rm -rf "$WORK/src" "$WORK/src.tar.gz"
  # 他の VM やプリエンプション再起動時にビルド時間を省けるよう GCS へキャッシュ保存
  gcloud storage cp "$WORK/deft-reversi-train" "$BIN_CACHE" >/dev/null 2>&1 || true
  log "Build complete and cached to ${BIN_CACHE}"
fi

THREADS="$(nproc)"
TOTAL_CHUNKS=$(( (TOTAL_GAMES + GAMES_PER_CHUNK - 1) / GAMES_PER_CHUNK ))
log "Ready: threads=${THREADS}, total_games=${TOTAL_GAMES}, chunk=${GAMES_PER_CHUNK}, total_chunks=${TOTAL_CHUNKS}, vm_id=${VM_ID}/${VMS}"

CURRENT_PID=""
CURRENT_CHUNK=""
CURRENT_DIR=""
PREEMPTED=0

compress_and_upload() {
  local src_dir="$1"
  local remote_name="$2"
  shopt -s nullglob
  local files=("$src_dir"/*.dgen)
  shopt -u nullglob
  if [[ ${#files[@]} -eq 0 ]]; then
    return 0
  fi
  if command -v zstd >/dev/null 2>&1; then
    local arc="$WORK/${remote_name}.tar.zst"
    (cd "$src_dir" && tar -cf - -- *.dgen) | zstd -T0 -3 -q -o "$arc"
    gcloud storage cp "$arc" "${CHUNKS_GCS}/${remote_name}.tar.zst"
    rm -f "$arc"
  else
    local arc="$WORK/${remote_name}.tar.gz"
    (cd "$src_dir" && tar -czf "$arc" -- *.dgen)
    gcloud storage cp "$arc" "${CHUNKS_GCS}/${remote_name}.tar.gz"
    rm -f "$arc"
  fi
}

cleanup_on_error() {
  local rc=$?
  if [[ "$rc" -ne 0 && "$PREEMPTED" -eq 0 ]]; then
    log "ERROR: worker exited unexpectedly with rc=${rc}"
    gcloud storage cp "$WORK/worker.log" "${LOGS_GCS}/${INSTANCE_NAME}.error.log" >/dev/null 2>&1 || true
    if [[ "${AUTO_DELETE_VM:-1}" -eq 1 ]]; then
      gcloud compute instances delete "$INSTANCE_NAME" --zone="$ZONE" --quiet >/dev/null 2>&1 || true
    fi
  fi
}
trap cleanup_on_error EXIT

on_term() {
  PREEMPTED=1
  log "SIGTERM received (spot preemption)! Flushing current chunk ${CURRENT_CHUNK} ..."
  if [[ -n "$CURRENT_PID" ]] && kill -0 "$CURRENT_PID" 2>/dev/null; then
    kill -TERM "$CURRENT_PID" 2>/dev/null || true
    # 最大 12 秒待って綺麗に flush 終了させる
    for _ in $(seq 1 24); do
      kill -0 "$CURRENT_PID" 2>/dev/null || break
      sleep 0.5
    done
  fi
  if [[ -n "$CURRENT_DIR" && -d "$CURRENT_DIR" ]]; then
    local tag
    tag="partial_$(printf '%04d' "$CURRENT_CHUNK")_vm${VM_ID}_$(date +%s)"
    compress_and_upload "$CURRENT_DIR" "$tag" || true
    log "Uploaded partial chunk as ${tag}"
  fi
  gcloud storage cp "$WORK/worker.log" "${LOGS_GCS}/${INSTANCE_NAME}.log" || true
  exit 0
}
trap on_term TERM INT

for (( c = VM_ID; c < TOTAL_CHUNKS; c += VMS )); do
  [[ "$PREEMPTED" -eq 0 ]] || break
  CHUNK_TAG="$(printf 'chunk_%04d' "$c")"

  # 完了済みチャンクならスキップ
  if gcloud storage ls "${CHUNKS_GCS}/${CHUNK_TAG}.tar."* >/dev/null 2>&1; then
    log "Skip ${CHUNK_TAG} (already exists in GCS)"
    continue
  fi

  REM=$(( TOTAL_GAMES - c * GAMES_PER_CHUNK ))
  GAMES=$(( REM < GAMES_PER_CHUNK ? REM : GAMES_PER_CHUNK ))
  SEED=$(( BASE_SEED + c ))
  GID_OFF=$(( BASE_GAME_ID_OFFSET + c * GAMES_PER_CHUNK ))

  CURRENT_CHUNK="$c"
  CURRENT_DIR="$WORK/${CHUNK_TAG}"
  rm -rf "$CURRENT_DIR"
  mkdir -p "$CURRENT_DIR"

  log "Start ${CHUNK_TAG}: games=${GAMES}, seed=${SEED}, gid_off=${GID_OFF}, threads=${THREADS}"
  "$WORK/deft-reversi-train" generate-selfplay \
    --model "$WORK/model.dpr2" \
    --seeds "$WORK/ply08_seeds.bin" \
    --out-dir "$CURRENT_DIR" \
    --games "$GAMES" \
    --seed "$SEED" \
    --game-id-offset "$GID_OFF" \
    --threads "$THREADS" \
    --tt-mib "$TT_MIB" \
    --exact-empties "$EXACT_EMPTIES" \
    --balanced-ratio "$BALANCED_RATIO" \
    --balanced-max-abs "$BALANCED_MAX_ABS" \
    --xot "$WORK/openingslarge.txt" \
    --delta "$DELTA" \
    --top-k "$TOP_K" \
    --temp "$TEMP" \
    --k-weights "$K_WEIGHTS" \
    --selectivity "$SELECTIVITY" \
    >> "$WORK/worker.log" 2>&1 &
  CURRENT_PID=$!
  wait "$CURRENT_PID" || true
  CURRENT_PID=""

  [[ "$PREEMPTED" -eq 0 ]] || break

  log "Uploading ${CHUNK_TAG} ..."
  compress_and_upload "$CURRENT_DIR" "$CHUNK_TAG"
  rm -rf "$CURRENT_DIR"
  CURRENT_DIR=""
  log "Done ${CHUNK_TAG}"
done

log "All assigned chunks complete!"
gcloud storage cp "$WORK/worker.log" "${LOGS_GCS}/${INSTANCE_NAME}.log" || true

if [[ "${AUTO_DELETE_VM:-1}" -eq 1 ]]; then
  log "Auto-deleting VM ${INSTANCE_NAME} in ${ZONE} ..."
  gcloud compute instances delete "$INSTANCE_NAME" --zone="$ZONE" --quiet || shutdown -h now
fi
