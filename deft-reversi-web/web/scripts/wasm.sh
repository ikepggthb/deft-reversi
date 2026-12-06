#!/bin/sh
# エンジンを2通りの wasm にビルドする。
#   src/wasm/     1スレッド版。stable の Rust。ページが cross-origin isolated でないときに使う
#   src/wasm-mt/  マルチスレッド版。共有メモリ（atomics）を使うので、nightly の Rust と標準ライブラリの再ビルドが要る
#
# マルチスレッド版の準備: rustup toolchain install nightly --component rust-src --target wasm32-unknown-unknown
set -eu
cd "$(dirname "$0")/.."

wasm-pack build .. --release --target web --out-dir web/src/wasm --out-name deft_engine --no-pack

# 環境変数の RUSTFLAGS は .cargo/config.toml の rustflags より優先されるので、simd128 もここで指定する。
# リンカには共有メモリを外から受け取ることと、スレッドごとの TLS を初期化する関数の書き出しを指定する
# （wasm-bindgen はこれを見てスレッド対応の JS を出す）。メモリの上限は 2 GiB（共有メモリは上限が要る）。
# 1スレッド版とフラグが違うので、ビルドの置き場所を分けて毎回の作り直しを避ける。
link='-C link-arg=--shared-memory -C link-arg=--import-memory -C link-arg=--max-memory=2147483648'
link="$link -C link-arg=--export=__wasm_init_tls -C link-arg=--export=__tls_size -C link-arg=--export=__tls_align -C link-arg=--export=__tls_base"
RUSTUP_TOOLCHAIN=nightly \
RUSTFLAGS="-C target-feature=+atomics,+bulk-memory,+mutable-globals,+simd128 $link" \
CARGO_TARGET_DIR="$(cd ../.. && pwd)/target/wasm-mt" \
  wasm-pack build .. --release --target web --out-dir web/src/wasm-mt --out-name deft_engine --no-pack \
  -- -Z build-std=panic_abort,std
