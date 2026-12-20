#!/bin/sh
# エンジンのテストを wasm（wasm32-wasip1）の上で、Node の WASI を使って動かす。
# wasm だけで使う SIMD の実装（返る石・合法手・最終手・評価関数）は、ネイティブの cargo test では動かないので、ここで確かめる。
# SIMD 版と Relaxed SIMD 版の 2 通りをビルドして動かす。
#
# 準備: rustup target add wasm32-wasip1
set -eu
cd "$(dirname "$0")/.."
root="$(cd ../.. && pwd)"

# WASI ではスレッドを起動できず、ファイルのパスも使えないので、それを使うテストは飛ばす。
skip='--skip model::tests::version_one_and_two_round_trip_with_and_without_calibration
--skip parallel::tests --skip search::resource_tests --skip transposition::concurrent_tests'

for features in +simd128 +simd128,+relaxed-simd; do
  echo "== $features"
  wasm=$(RUSTFLAGS="-C target-feature=$features" CARGO_TARGET_DIR="$root/target/wasi-$(echo "$features" | tr -d '+' | tr ',' '-')" \
    cargo test --release -p deft_reversi_web_engine --lib --target wasm32-wasip1 --no-run --message-format=json |
    sed -n 's/.*"executable":"\([^"]*\)".*/\1/p' | tail -n 1)
  # shellcheck disable=SC2086
  node --no-warnings scripts/wasi-test.mjs "$wasm" --test-threads=1 $skip
done
