#!/bin/sh
# エンジンを4通りの wasm にビルドする。
#   src/wasm/              1スレッド版。stable の Rust。ページが cross-origin isolated でないときに使う
#   src/wasm-relaxed/      1スレッド版の Relaxed SIMD 版
#   src/wasm-mt/           マルチスレッド版。共有メモリ（atomics）を使うので、nightly の Rust と標準ライブラリの再ビルドが要る
#   src/wasm-mt-relaxed/   マルチスレッド版の Relaxed SIMD 版
# Relaxed SIMD 版は、評価関数の積和を i8 のまま 1 命令で行う。ブラウザが Relaxed SIMD に対応していれば
# こちらを読み込む（worker.ts）。
#
# マルチスレッド版の準備: rustup toolchain install nightly --component rust-src --target wasm32-unknown-unknown
set -eu
cd "$(dirname "$0")/.."
root="$(cd ../.. && pwd)"

# 環境変数の RUSTFLAGS は .cargo/config.toml の rustflags より優先されるので、simd128 もここで指定する。
# フラグが違うビルドは置き場所を分けて、毎回の作り直しを避ける。
single() {
  RUSTFLAGS="-C target-feature=$2" CARGO_TARGET_DIR="$root/target/$1" \
    wasm-pack build .. --release --target web --out-dir "web/src/$1" --out-name deft_engine --no-pack
}

# リンカには共有メモリを外から受け取ることと、スレッドごとの TLS を初期化する関数の書き出しを指定する
# （wasm-bindgen はこれを見てスレッド対応の JS を出す）。メモリの上限は 2 GiB（共有メモリは上限が要る）。
link='-C link-arg=--shared-memory -C link-arg=--import-memory -C link-arg=--max-memory=2147483648'
link="$link -C link-arg=--export=__wasm_init_tls -C link-arg=--export=__tls_size -C link-arg=--export=__tls_align -C link-arg=--export=__tls_base"
multi() {
  RUSTUP_TOOLCHAIN=nightly \
  RUSTFLAGS="-C target-feature=+atomics,+bulk-memory,+mutable-globals,$2 $link" \
  CARGO_TARGET_DIR="$root/target/$1" \
    wasm-pack build .. --release --target web --out-dir "web/src/$1" --out-name deft_engine --no-pack \
    -- -Z build-std=panic_abort,std
}

single wasm +simd128
single wasm-relaxed +simd128,+relaxed-simd
multi wasm-mt +simd128
multi wasm-mt-relaxed +simd128,+relaxed-simd
