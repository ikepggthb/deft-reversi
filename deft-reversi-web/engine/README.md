# deft_reversi_web_engine

Web版が使うエンジン。[deft-reversi-engine](../../deft-reversi-engine/) をコピーしたもので、本体のエンジンとは別に管理する。本体へのWeb向けの変更は入れない。

## コピー元

- `deft-reversi-engine` の `src/`、`build.rs`、`Cargo.toml`（コミット `0949bbe` 時点。`deft_reversi_engine` 2.0.0-beta.1）
- `tests/`、`examples/`、`docs/` はコピーしていない。

## 本体との違い

- パッケージ名を `deft_reversi_web_engine` に変えた（ソース中のクレート名も置き換えた）。
- `src/clock.rs` を追加した。探索の時刻を、`wasm32-unknown-unknown` では `web-time`（`performance.now()`）、それ以外では `std::time::Instant` から取る。`src/search.rs` はここから `Instant` を読み込む。ブラウザでは `std::time::Instant::now()` がパニックするため。
- `src/interrupt.rs` を追加した。探索の外から中断を求めるフック（`set_hook`）で、`search/session.rs` の `Control::check` が停止フラグと合わせて見る。ブラウザではWorkerがメッセージを受け取れないので、`SharedArrayBuffer` を読む関数をここに渡す。
- `src/thread.rs` を追加した。探索スレッドの起動で、`src/parallel.rs` の `Workers` は `std::thread` の代わりにこれを使う。共有メモリ（`atomics`）を有効にしたwasm32では `std::thread::spawn` が使えないので、起動するクロージャのアドレスをバインディングが登録したフック（`set_spawn_hook`）に渡し、バインディングが立ち上げたWeb Workerの中で `run` が実行する。それ以外のビルドでは `std::thread` をそのまま使う。
- `build.rs` はワークスペースの直下にあることを前提にしているので、ここではGitのリビジョンが `unknown` になる。

## wasm向けの最適化

`wasm32` で `simd128` を有効にしたとき（`../.cargo/config.toml`）だけ入る。評価と探索の結果は変えない（中盤24局面・深さ10のノード数が同じ）。

- `src/evaluation/pen.rs`：評価関数（PEN）の推論をwasm SIMDで書いた。埋め込みの和は `i16x8` で、隠れ層は `i32x4_dot_i16x8` で計算する。隠れ層の重みは `i16` に広げたものを別に持つ。
- `src/board/flip.rs`：wasmでは返す石を、方向ごとの線（`RAYS`）と加算の繰り上がり・`leading_zeros` で求める（`carry`）。テストでAVX2版・汎用版と結果が同じことを確かめている。

| ビルド（Node、中盤24局面・深さ10） | 速さ |
|---|---|
| 最適化なし | 1.08 Mn/s |
| `simd128` の自動ベクトル化のみ | 1.55 Mn/s |
| PENをwasm SIMDで実装 | 5.88 Mn/s |
| ＋返す石の計算 | 6.1 Mn/s |

本体のエンジンを更新して取り込むときは、`src/` をコピーし直してから上の変更と最適化をやり直す。
