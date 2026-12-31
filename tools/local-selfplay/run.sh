#!/usr/bin/env bash
set -euo pipefail

# ローカル PC 向けのチャンク分割・途中再開対応 自己対局データ生成スクリプト。
# 使い方例:
#   tools/local-selfplay/run.sh                      # 既定: 20 チャンク × 25 万局 = 500 万局（約 1.9 億局面）
#   CHUNKS=40 GAMES_PER_CHUNK=250000 tools/local-selfplay/run.sh
#   MID_DEPTH=14 EXACT_EMPTIES=20 CHUNKS=10 tools/local-selfplay/run.sh

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

RUN_NAME="${RUN_NAME:-2026-12-31_selfplay-v25}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/local/games/$RUN_NAME}"
MODEL="${MODEL:-$REPO_ROOT/local/models/2026-12-29_opn4_v2_pwa_b4_e7_30_16ep/best_ord16.dpr2}"
SEEDS="${SEEDS:-$OUT_DIR/ply08_seeds.bin}"
XOT="${XOT:-$REPO_ROOT/local/openings/xot/openingslarge.txt}"

THREADS="${THREADS:-$(nproc)}"
# 20 ワーカー並走時の L3 競合を抑えるため、1 ワーカーあたりの置換表は 2 MiB を既定とする
TT_MIB="${TT_MIB:-2}"
MID_DEPTH="${MID_DEPTH:-12}"
EXACT_EMPTIES="${EXACT_EMPTIES:-20}"
SELECTIVE_EMPTIES="${SELECTIVE_EMPTIES:-22}"
SELECTIVE_ENDGAME_PCT="${SELECTIVE_ENDGAME_PCT:-85}"
SELECTIVITY="${SELECTIVITY:-83}"
BALANCED_RATIO="${BALANCED_RATIO:-0.0}"
BALANCED_MAX_ABS="${BALANCED_MAX_ABS:-4}"
K_WEIGHTS="${K_WEIGHTS:-11:1.4,16:1.0,22:0.8,30:0.6,38:0.45,46:0.25}"

GAMES_PER_CHUNK="${GAMES_PER_CHUNK:-250000}"
CHUNKS="${CHUNKS:-20}"
BASE_SEED="${BASE_SEED:-30001}"
BASE_GAME_ID_OFFSET="${BASE_GAME_ID_OFFSET:-30000000}"

BIN="${BIN:-$REPO_ROOT/target-v3/release/deft-reversi-train}"
if [[ ! -x "$BIN" ]]; then
  echo "Building deft-reversi-train (x86-64-v3)..."
  RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release --bin deft-reversi-train --target-dir "$REPO_ROOT/target-v3"
fi

if [[ ! -f "$SEEDS" ]]; then
  echo "Error: $SEEDS が見つかりません。先に generate-opening を実行してください。" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"
MARK_DIR="$OUT_DIR/.chunks"
mkdir -p "$MARK_DIR"

echo "=== local-selfplay ==="
echo "  out_dir         : $OUT_DIR"
echo "  model           : $MODEL"
echo "  seeds           : $SEEDS"
echo "  xot             : ${XOT:-<disabled (pure random 8-ply seeds)>}"
echo "  threads / tt    : $THREADS / ${TT_MIB} MiB"
echo "  depth / exact   : d=${MID_DEPTH} (${MID_DEPTH}-1/${MID_DEPTH}) @ ${SELECTIVITY}%, sel=${SELECTIVE_EMPTIES}@${SELECTIVE_ENDGAME_PCT}%, exact=${EXACT_EMPTIES}"
echo "  k_weights       : $K_WEIGHTS (pure random + skip perturbed search)"
echo "  chunks × games  : ${CHUNKS} × ${GAMES_PER_CHUNK} = $((CHUNKS * GAMES_PER_CHUNK)) games"

STOPPED=0
on_signal() {
  STOPPED=1
  echo ""
  echo "Signal received: waiting for current selfplay worker to flush safely..."
}
trap on_signal INT TERM

for ((c = 0; c < CHUNKS; c++)); do
  done_mark="$MARK_DIR/chunk_$(printf '%04d' "$c").done"
  if [[ -f "$done_mark" ]]; then
    echo "[chunk $c/$CHUNKS] already done, skipping."
    continue
  fi
  seed=$((BASE_SEED + c))
  gid_off=$((BASE_GAME_ID_OFFSET + c * GAMES_PER_CHUNK))
  echo "[chunk $((c + 1))/$CHUNKS] starting: seed=$seed game_id_offset=$gid_off games=$GAMES_PER_CHUNK"
  XOT_ARGS=()
  if [[ "$BALANCED_RATIO" != "0" && "$BALANCED_RATIO" != "0.0" && -n "$XOT" && -f "$XOT" ]]; then
    XOT_ARGS=(--xot "$XOT")
  fi
  "$BIN" generate-selfplay \
    --model "$MODEL" \
    --seeds "$SEEDS" \
    "${XOT_ARGS[@]}" \
    --out-dir "$OUT_DIR" \
    --games "$GAMES_PER_CHUNK" \
    --seed "$seed" \
    --game-id-offset "$gid_off" \
    --threads "$THREADS" \
    --tt-mib "$TT_MIB" \
    --mid-depth "$MID_DEPTH" \
    --exact-empties "$EXACT_EMPTIES" \
    --selective-empties "$SELECTIVE_EMPTIES" \
    --selective-endgame-pct "$SELECTIVE_ENDGAME_PCT" \
    --selectivity "$SELECTIVITY" \
    --balanced-ratio "$BALANCED_RATIO" \
    --balanced-max-abs "$BALANCED_MAX_ABS" \
    --k-weights "$K_WEIGHTS" \
    --pure-random-perturb \
    --skip-perturbed-search
  if (( STOPPED != 0 )); then
    # 部分生成された .dgen は正常フラッシュ済みのためそのまま活かし、
    # 次回再開時に同シード・同 game_id が重複しないようこのチャンクを完了扱いにする
    echo "partial" > "$done_mark"
    echo "[chunk $((c + 1))/$CHUNKS] stopped gracefully (partial .dgen preserved; next run will resume from next chunk)."
    exit 130
  fi
  echo "full" > "$done_mark"
  echo "[chunk $((c + 1))/$CHUNKS] completed."
done

echo "All $CHUNKS chunks complete in $OUT_DIR"
