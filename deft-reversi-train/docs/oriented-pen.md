# 方向共有評価ネットワーク（M3: `Direct128PwB6W2_16`）

現行の主力評価モデルは、14 パターン×4 方向（C4 回転対称）の埋め込みテーブルと方向共有ヘッドを共同学習する **M3（`Direct128PwB6W2_16`）** である。

## アーキテクチャ概要

- **入力特徴**: 14 パターン（`NN_PATTERN_COUNT = 14`、全 56 レーン = 14×4 方向）＋全体入力 3 個（自手数・相手手数・自石数）。
- **共有埋め込み（6 バケット）**: 60 フェーズを 6 つの進行度バケットへ分割し、各パターン状態ごとに 32 次元の `i8` 埋め込みを保持する（`OPN3` ネイティブ形式で約 174.7 MiB）。
- **線形パターン表（オプション）**: 60 フェーズ別の 14 パターン線形表・合法手数差表・バイアスを NN 残差と共同学習する。
- **第 1 層（Pairwise 積）**: 各方向ごとに 32 次元を加算＋CReLU 後、前半 16 次元×後半 16 次元の要素積をとり、16 次元 `u8` へ量子化する。
- **第 2 層・出力層（60 フェーズ別、C4 共有）**: 4 方向すべての 16 次元入力（計 64 次元）から方向別 16 ユニットを計算し、SCReLU 後にスカラー出力を合算する。x86-64-v3 ビルドでは実行時に AVX-VNNI（`vpdpbusd`）を自動検出して高速化する。

## 学習と再開

```sh
RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --locked --release -p deft_reversi_train -p deft-reversi-cli

# 棋譜（実終局石差ラベル）から RD データセットを作成
target/release/deft-reversi-train convert --transcripts TRANSCRIPTS \
  --after-random 0 --stones 12..=63 --threads THREADS --out DATA

# M3（direct128-pw-b6-w2-16）の学習・OPN3 出力
target/release/deft-reversi-train train-oriented \
  --architecture direct128-pw-b6-w2-16 --data DATA --work RUN/work --out RUN/model.dpr2 \
  --epochs 8 --stones 12..=63 --linear-lr 0.3 --embedding-lr 0.03 --dense-lr 0.0003 \
  --threads THREADS --seed 1
```

- 学習時は盤面鏡映データ拡張、Cosine LR スケジュール、フェーズ混合ブロックシャッフルを使用する。
- `--work/checkpoint.bin` へ埋め込み・全ヘッド・線形表・optimizer 状態・完了エポックを保存し、`--epochs` を増やして再実行すれば途中再開できる。

## 保存形式（DPR2 v5 / `OPN3`）

DPR2 v5 形式では、線形表（存在する場合）に続けてタグ `OPN3`、構造番号 `u8`（`Direct128PwB6W2_16`）、6 バケット分の `i8` 埋め込み表、60 フェーズ分の `i16` 量子化ヘッドを格納し、末尾に `MPC2` 較正テーブルを付与できる（旧 `OPN2` i16 埋め込みの読み込み時は起動時に `i8` へストリーミング量子化する）。

## 較正と採否の測定

```sh
T=target/release/deft-reversi-train
$T eval -m A/model.dpr2 -m B/model.dpr2 --data DATA --split test
$T mpc -m A/model.dpr2 --data DATA --out A/mpc --positions 1000 --max-depth 12 --threads THREADS

DEFT_MODEL=A/mpc/model.dpr2 OPP_MODEL=B/mpc/model.dpr2 XOT=large XOT_FIRST=3000 \
  python3 tools/bench/match.py deft time1 256 OUT-time.tsv

target/release/deft-reversi-cli evaluate \
  tools/bench/positions/mid150.obf --model A/model.dpr2 --repeat 1000
```

実験結果と考察は `local/notes/studies/` に記録する。
