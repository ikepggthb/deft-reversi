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
- `src/mirrored.rs` を追加した。鏡像の重複を省いたモデル形式（DPRM）で、配る評価関数を約半分にする。`compact`（`compact_mirrored` として公開）でDPR2から作り、`Model::from_reader` がDPR2の並びへ戻しながら読む。そのため `src/model.rs` の読み込みを、バイト列ではなく `Read` から読むようにした（`from_bytes` はそれを呼ぶ）。変換コマンドは `examples/compact-model.rs`。
- `build.rs` はワークスペースの直下にあることを前提にしているので、ここではGitのリビジョンが `unknown` になる。

## wasm向けの最適化

`wasm32` で `simd128` を有効にしたとき（`../.cargo/config.toml`、`../web/scripts/wasm.sh`）だけ入る。x86-64ではAVX2・BMI2を使うところを、wasmの命令で置き換えた。評価と探索の結果は変えない（FFO 40〜49と中盤48局面で、ノード数と評価値が同じ）。

- `src/evaluation/pen.rs`：評価関数（PEN）の推論をwasm SIMDで書いた。埋め込みの和は `i16x8` で計算する。
  - 隠れ層は `i32x4_dot_i16x8` で計算する。隠れ層の重みは `i16` に広げたものを別に持つ。
  - Relaxed SIMD（`relaxed-simd`）を有効にしたビルドでは、`i32x4_relaxed_dot_i8x16_i7x16_add` で `i8` の重みのまま計算する。AVX2版の `_mm256_maddubs_epi16` と同じく1命令で16個の積を足すので、命令数が半分になる。入力は0〜127なので、どの実装でも結果は同じ。
- `src/board/flip.rs`：返す石を求める。
  - 盤面と上下反転した盤面を `v128` の2つのレーンに入れ、縦・斜めの下向き3方向を加算の桁上がりで求める。上下反転したレーンでは、これが上向きの3方向に当たる。
  - 横の2方向はスカラーで求める。
- `src/board/moves.rs`：合法手を求める。Edaxの `get_moves_sse` と同じく、2つのレーンに盤面と上下反転した盤面を入れ、左シフトだけで縦・斜めの6方向を求める。
- `src/board/last.rs`：最終1マスで返る石の数を求める。BMI2の `pext` の代わりに、縦・斜めの1列を64ビットの乗算で8ビットに詰めて表を引く（Edaxの `count_last_flip_kindergarten.c` と同じ手法）。

wasmで使う実装は、ネイティブの `cargo test` では動かない。`pnpm run wasm:test`（`../web/scripts/wasm-test.sh`）で、テストを `wasm32-wasip1` にビルドしてNodeのWASIで動かし、汎用版と照らし合わせる。

| ビルド（Node、1スレッド） | 中盤24局面・深さ10 | FFO 40〜49 | 中盤48局面・深さ11 |
|---|---|---|---|
| 最適化なし | 1.08 Mn/s | | |
| `simd128` の自動ベクトル化のみ | 1.55 Mn/s | | |
| PENをwasm SIMDで実装 | 5.88 Mn/s | | |
| ＋返す石の計算（桁上がり、スカラー） | 6.1 Mn/s | 17.7秒（23.4 Mn/s） | 12.4秒（5.06 Mn/s） |
| ＋最終1マスの表引き、返す石と合法手のSIMD化 | | 14.9秒（27.7 Mn/s） | 11.6秒（5.41 Mn/s） |
| ＋Relaxed SIMD | | 14.3秒（28.9 Mn/s） | 8.25秒（7.60 Mn/s） |

「中盤24局面・深さ10」の列は、以前に測った値。「FFO 40〜49」と「中盤48局面・深さ11」の列は、Intel Core i3-14100のNode 26で、1問ごとに置換表を空にして測った（中盤48局面は `tools/bench/positions/mid150.obf` の空き32・40・48から16局面ずつ）。

本体のエンジンを更新して取り込むときは、`src/` をコピーし直してから上の変更と最適化をやり直す。
