# 方向を残す PEN の実験

出発点は `develop/v2` の PEN2。アプリ名は `deft-reversi-cli`、探索の呼称は eval search のままとする。既存の `train --pen` と DPR2 v1〜4 は変更しない。

## 共有する範囲

11 種類のパターンと各4方向は本家の `Features` / 差分 `EvalState` を使う。状態ごとの8値を直接学習する。埋め込みを別のネットで生成しない。

- **埋め込み表だけ**を全60フェーズで共有する。
- 線形パターン表・合法手数差の表・線形バイアスは本家どおりフェーズ別。
- 第1隠れ層以降も60フェーズ別。各フェーズ内では4方向の結合を共有する。
- 本家の全体入力3個（自分と相手の合法手数、自分の石数）を同じ尺度で入れる。

## 比較する構造

| `--architecture` | パターン入力 | 隠れ層の合計幅 | 役割 |
|---|---|---|---|
| `pooled32` | 4方向を足して clip | 32 | 本家の入力処理を保ち、埋め込みだけを共有する対照 |
| `pooled-raw32` | 4方向を足す | 32 | 方向比較のため入力 clip の条件を合わせる対照 |
| `oriented32` | 4方向を別の枠へ | 8×4 = 32 | 同じ隠れ幅で方向を残す効果を測る |
| `oriented64` | 同上 | 16×4 = 64 → 4×4 = 16 | 2層の比較基準 |
| `pairwise64` | 同上 | 64 → 32個の積 → 16 | 方向内の対応する前半8値・後半8値を掛ける |

`legacy32` は別の構造名ではない。`tools/bench/train_oriented.py` が既存の `train --pen` を呼ぶための名前で、埋め込みもフェーズ別の本家対照になる。

本家は埋め込みの**和の後**に clip を入れる。この非線形処理を、単に個々の方向の入力へ移すと別の変更が混ざる。そこで、`pooled32` と `pooled-raw32` で入力 clip の差を分け、**方向だけの比較は `pooled-raw32` 対 `oriented32`** とする。乗算だけの比較は `oriented64` 対 `pairwise64`。本家 v4 対新モデルの差全体を、方向だけの効果とは呼ばない。

## 方向間の結合

方向を r、相対方向を d とすると、第1層は次の計算になる。

```
h[r,j] = clip(b1[j] + Σ W1[d,p,k,j] E[state(p,(r+d)%4),k]
                     + Σ Wglobal[k,j] global[k], 0, 1)
```

W1 は基準方向の分だけ持つ。64ユニット版では `355×16=5680` 個で、4方向を独立させる場合の `355×64=22720` 個の1/4。355 は `11種類×4方向×8値 + 全体入力3個`。

第2層も相対方向で同じ重みを使い、各方向が第1層の全4方向を読む。乗算版では、活性化した h の各16値を `h[r,j] * h[r,j+8]` に変え、その32個を第2層へ渡す。最後は各方向の出力を足す。方向ごとの出力を1/128石へ丸めてから加算し、浮動小数の加算順に起因する回転時の丸め差を防ぐ。保証する対称性は90度回転（C4）。方向ヘッド全体の鏡映対称性は強制していない。

## 学習と再開

```sh
RUSTFLAGS="-Ctarget-cpu=native" CARGO_TARGET_DIR=target-native \
  cargo build --locked --release -p deft_reversi_train -p deft-reversi-cli

# 本家v4のv0002部分と同じ抽出：ランダム打ちの後の全局面。
# この実験のラベルは実終局差のみ。v0001の教師評価値は混ぜない。
target-native/release/deft-reversi-train convert --transcripts TRANSCRIPTS \
  --after-random 0 --stones 12..=63 --threads 2 --out DATA

taskset -c 4,6 nice -n 19 ionice -c 3 \
  target-native/release/deft-reversi-train train-oriented \
  --architecture oriented64 --data DATA --work RUN/work --out RUN/model.dpr2 \
  --epochs 4 --linear-lr 0.3 --embedding-lr 0.03 --dense-lr 0.0003

# 同じデータ・設定で全対照を学習する
python3 tools/bench/train_oriented.py --data DATA --out RUN --epochs 4 --cpus 4,6
```

**学習量と収束を揃えてから構造を判断する。** 例の4エポックは動作確認・予備実験の例であり、十分な学習量を保証しない。本家v4の主要部は全データを8エポック、序盤は別データを128エポック学習している。1%のデータを4周したチェックポイントと配布v4の差だけで構造を不採用にはしない。同じデータでvalidのエポック推移を確認し、新しい棋譜の増量も別に検証してから、モデルごとのMPC校正と対局をやり直す。

正解は同じ棋譜の実際の最終石差。`convert --transcripts` で作り、途中終局時の空きマスは本家の終局評価と同じく勝者に加算する。教師ネットの静的評価を正解には使わない。

本家v4はランダム打ち直後も含む全局面で学習する。`after-random 16` の旧例を本家比較の標準には使わない。配布v4の石数4〜13はv0001の教師評価値から作られているが、この実験は指定どおり実際の終局石差だけを使い、12〜63石を学習する。

フェーズを混ぜた順に8192局面ずつ読み、ブロック内をシャッフルする。巨大な全データをRAMへ載せない。埋め込みはサンプルごとの AdaGrad、結合はフェーズごとの256局面バッチ Adam。回転によって共有される結合の勾配、同じ埋め込みを複数回読む場合の勾配は足してから更新する。線形評価も同じ誤差から共同学習する。Huber、L2、埋め込みの範囲、隠れ層 clip と範囲外のリーク勾配、出現頻度による縮小を本家から引き継ぐ。各エポック末にフェーズごとの平均 PEN 出力を線形バイアスへ移し、線形表を中心化する。第1層の逆伝播は各バッチの重みを転置した参照を使い、入力ごとの加算順を保ったままSIMD化する。旧版との勾配・全5構成の学習後モデル・旧チェックポイントからの再開結果がバイト単位で一致することを確認している。

`--work/checkpoint.bin` に共有埋め込み、全ヘッド、線形表、全 optimizer 状態と完了エポックを保存する。現行の共同学習チェックポイントは内部版3。`--epochs` を増やして同じコマンドを再実行すれば続きから学習する。完了エポックの途中で止まった場合は、そのエポックをやり直す。設定・データ識別情報が違えば拒否する。元の `export` はフェーズ独立学習用。共同学習モデルの再出力は、同じ `train-oriented` コマンドを完了済み `--epochs` で実行する（`--shrink` は再出力時に変更できる）。未学習フェーズのヘッドと線形表は最も近い学習済みフェーズを使い、埋め込み表は常に1個。

## 保存形式と速度

研究用 DPR2 v5：通常の60フェーズ線形表に続け、`OPN1`、構造番号 u8、共有埋め込み表、60個の方向共有ヘッドを置く。浮動小数は全て little-endian f32。配列長は構造から決まり、余分なデータ・不正な構造・NaN・範囲外の値は拒否する。末尾へ通常の `MPC2` を付けられる。学習器と推論器で同じ forward を使う。既存の配布 PEN は整数量子化なので、精度・速度の比較ではこの違いも明記する。

方向共有の3版には、埋め込みから第1層までを融合する経路もある。起動時に各状態の8項の積和を計算し、方向に応じて出力ブロックをずらして加算する。推論の直接計算と融合は同じ8項の区切り・加算順を使い、全活性化・評価値が一致する。学習の forward は元の入力単位の順序を保つので、推論との差は通常の f32 の丸めだけ。スカラーと SIMD のレーンごとの加算順も変えない。融合表は保存モデルに含めず、全ヘッドで元の状態ごとの8値を直接学習する点は同じ。

全298,161状態にf32の64値を置くと約72.79 MiB/フェーズ、60フェーズで約4.27 GiBになる。そこで、同じパターン内で8値のビット列が完全に一致する状態は、融合表の同じ行を参照する。状態から行へのu32索引は全フェーズで共有し、符号付きゼロも区別する。学習する状態別の8値と保存モデルは変えない。今回の64ユニット版は116,923行にまとまり、1フェーズだけなら索引込み約29.68 MiB、追加フェーズは約28.55 MiB。サイズは埋め込みの重複数による。融合は実際の行数で計算したメモリ予算とフェーズ指定で有効にし、既定の対局経路では有効にしない。

```sh
# このOBFに現れるフェーズだけを融合。構築時間・表バイト数・RSSも別途表示
target-native/release/deft-reversi-cli evaluate positions.obf \
  --model RUN/model.dpr2 --repeat 1000 --fuse-pen --fused-mib 1024
```

校正は探索の時間を競う測定ではないので、同じ出力を保つ融合で高速化できる。`mpc --fused-phases 18,19,...,47 --fused-mib 2304 --threads 2` は30フェーズの表を全ワーカーで共有し、未融合フェーズでは直接計算する。`compare_oriented.py --calibration-fusion` がこの設定を組み立て、1モデルずつ2コアで校正する（巨大な表を2モデル同時に確保しない）。探索CLIの `--fused-phases`・`--fused-mib` でも明示的に有効にできる。時間制限付き対局の測定は、比較する両モデルの実際に採用する経路で行う。32ユニットの方向比較でも方向共有側を融合した時間対局を加え、評価計算の負担と方向の効果を分ける。乗算版対64→16版では、直接計算に加えて両者のフェーズ8〜47を融合した持ち時間対局も行う。各側約1.12 GiBの表で、全60フェーズを2モデル分持つ場合のメモリ超過を避ける。固定深さは評価値・選択手が変わらないため、同じ局数を再測定しない。

## まとめて測る

```sh
python3 tools/bench/compare_oriented.py --models RUN --data DATA --out COMPARISON \
  --cpus 4,6 --xot local/xot/openingslarge.txt --release-model local/release/model-v4/deft-eval-v4.dpr2
```

既定は校正用2物理コア（CPU 4・6、FlipSight用のCPU 0〜3とは分離）、空き12〜52で各64局面、全幅の最大深さ10、完全読み12〜22。`--max-depth`・`--exact-empties`・`--positions` で広げられる。本番採用前には実際に使う探索深さを十分に含める。6個の再学習モデルはそれぞれ valid で校正し、比較相手に配布v4を指定した場合は配布ファイル内の本家の校正を使う。MAE は test、対局は XOT の3000番以降を使う。校正済みモデルの元重みのハッシュと測定条件、対局の全先後ペアが揃うことを確認する。`--stage calibrate` と `--stage measure` で分けて実行できる。後者を始める前に学習・ビルドを終える。

## 採否の測定

```sh
T=target-native/release/deft-reversi-train
$T eval -m A/model.dpr2 -m B/model.dpr2 --data DATA --split test
# 各モデルで実測をやり直す。相手モデルの校正を流用しない
taskset -c 4,6 nice -n 19 ionice -c 3 $T mpc -m A/model.dpr2 --data DATA --out A/mpc --positions 64 --threads 2
taskset -c 4,6 nice -n 19 ionice -c 3 $T mpc -m B/model.dpr2 --data DATA --out B/mpc --positions 64 --threads 2

DEFT_MODEL=A/model.dpr2 OPP_MODEL=B/model.dpr2 MATCH_CPUS=4 XOT=large XOT_FIRST=3000 \
  python3 tools/bench/match.py deft depth5 48 OUT-depth.tsv
DEFT_MODEL=A/mpc/model.dpr2 OPP_MODEL=B/mpc/model.dpr2 MATCH_CPUS=4 XOT=large XOT_FIRST=3000 \
  python3 tools/bench/match.py deft time1 48 OUT-time.tsv

taskset -c 4 target-native/release/deft-reversi-cli evaluate \
  tools/bench/positions/mid150.obf --model A/model.dpr2 --repeat 1000
```

固定深さは全幅の eval search で終盤への自動切替なし。持ち時間対局は各側1局の持ち時間を揃え、モデルごとに MPC 校正する。両方で同じ XOT 序盤を先後入替して打ち、最終石差の平均と序盤ペア単位の95%区間を見る。MAE が小さいだけでは採用しない。計測は全て CLI 経由で、学習・ビルドと同時に速度や対局を測らない。実験結果と考察は `local/notes/studies/2026-12-02-oriented-pen/` に置く。

FlipSightと同時に動かす場合は、FlipSightをCPU 0〜3、研究側を `--cpus 4,6` に固定し、物理コアを分ける。研究側の親プロセスを `taskset -c 4,6 nice -n 19 ionice -c 3` で起動すると、子プロセスもCPU・I/Oの低優先度を引き継ぐ。速度・時間対局の結果には実際のCPU割り当てと優先度を記録する。
