# 第8章 評価関数・MPC・SM1 の標準学習パイプライン

この章では、現行 v6 世代の評価モデル（14 パターン線形＋Oriented PEN M3＋ベース MPC 較正＋局面依存 MPC `SM1`）を最初から最後まで再現するための標準パイプラインと、すべての正規コマンド（`deft-reversi-train`）の使い方をまとめます。

## 8.1 パイプライン全体像

学習から配布可能な完成 `.dpr2` ファイルの生成までは、すべて `deft-reversi-train` のサブコマンドで完結します。

```mermaid
flowchart LR
    S1["1. データ生成<br/>generate-opening<br/>generate-selfplay<br/>build-dataset (or convert)"] --> RD[".rd データセット<br/>phase_XX/{train,valid,test}.rd"]
    RD -->|"2. 評価関数本体学習<br/>train-oriented"| Raw["未較正モデル<br/>model.dpr2 (OPN3)"]
    Raw -->|"eval"| EV["テスト MAE 検証"]
    Raw -->|"3. ベース MPC 較正<br/>mpc"| Cal["positions.tsv + rules.json<br/>+ 較正済み model.dpr2"]
    RD -->|"4a. SM1 教師データ生成<br/>sm-datagen (exact / mid)"| SMD[".smd シャード群<br/>ex_e12..21 + mid_e12..52"]
    Cal -->|"4b. SM1 学習・再較正<br/>sm-train"| SM1["局面依存モデル<br/>.sm1"]
    SMD --> SM1
    Raw -->|"5. 最終統合<br/>pack --rules --sigma-mult"| Final["完成モデル (.dpr2)<br/>評価重み + MPC2 + SM1"]
    Cal --> Final
    SM1 --> Final
```

> ビルド時は AVX2/BMI2 を有効化するため `RUSTFLAGS="-Ctarget-cpu=x86-64-v3" CARGO_TARGET_DIR="target-v3" cargo build --release -p deft_reversi_train` を使用します。

---

## 8.2 Step 1: 学習用 `.rd` データセットの構築

`.rd` ファイルは `phase_<NN>/<split>.rd`（`NN = 石数 - 4`、1 レコード 18 バイト：`player: u64`, `opponent: u64`, `value: i16`）のバイナリ形式です。D4（回転・鏡像 8 通り）の正規形ハッシュで `train` / `valid` / `test` に分割するため、対称盤面のリークを防ぎます。

### 自己対局データセット生成（現行の推奨手順）
1. **序盤シード生成（`generate-opening`）**: 序盤のユニーク正規形を展開し、末端探索＋ボトムアップ伝播で 8 手目シードと序盤 `.dgen` を生成します。
2. **自己対局生成（`generate-selfplay`）**: 8 手目シードから自己対局を回し、探索値・終局石差の両方を持つ `.dgen` シャードを書き出します。
3. **データセット構築（`build-dataset`）**: `.dgen` 群を重複排除・D4 リーク防止分割・重みブレンドして `.rd` 形式へ出力します。

```bash
TRAIN=./target-v3/release/deft-reversi-train
# SEED_MODEL には MPC 較正済みの既存 .dpr2 を指定する（未較正モデルを使う場合は --selectivity 100 を付ける）
SEED_MODEL=release/deft-eval-v6-mpc3-sm1.dpr2

"$TRAIN" generate-opening  --model "$SEED_MODEL" --out-dir work/openings --threads 16
"$TRAIN" generate-selfplay --model "$SEED_MODEL" --seeds work/openings/ply08_seeds.bin --out-dir work/selfplay --games 100000 --threads 16
"$TRAIN" build-dataset     --input work/openings --input work/selfplay --out-dir datasets/selfplay-v1 --threads 8
```

既存の棋譜や外部局面テキストから変換する場合は `convert` サブコマンドを使います。

---

## 8.3 Step 2: 評価関数本体（Oriented PEN M3）の学習と評価

現行 v6（14 パターン線形＋Oriented PEN `direct128-pw-b6-w2-16`）は `train-oriented` サブコマンドで全フェーズ共同学習します。フェーズごとのブロックをランダム順に巡回しながら、6 バケット共有の埋め込み表と 60 フェーズの線形重み・方向共有ヘッドを同時更新し、最終的にネイティブ `i8` 埋め込み（`OPN3`）の `.dpr2` を書き出します。

```bash
# 共同学習（鏡像拡張・コサイン LR 減衰・チェックポイント自動保存）
"$TRAIN" train-oriented \
  --data datasets/selfplay-v1 \
  --work work/m3-run \
  --out  work/m3-run/model.dpr2 \
  --stones 12..=63 \
  --epochs 4 \
  --threads 16

# テスト分割での MAE 比較
"$TRAIN" eval \
  --data datasets/selfplay-v1 \
  --split test \
  --model work/m3-run/model.dpr2
```

主な学習上の安定化機構：
- **D4 鏡像データ拡張（`--mirror-mode`）**: 盤面反転で 4 回転共有と合わせて全 8 対称性を網羅
- **Huber 損失＋L2 正則化＋テーブル中心化**: 外れ値と過学習を抑え、線形バイアスと NN 出力の基準ズレを各エポック末に補正
- **チェックポイント再開**: エポック単位で保存され、`--schedule-epochs` を固定すれば途中再開してもコサイン LR 曲線が一致

※ 従来のフェーズ独立モデル（旧 v3/v4 互換）を学習する場合は `train` / `export` サブコマンドを使用します。

---

## 8.4 Step 3: ベース MPC（ProbCut）の自動校正

評価モデルの重みが確定したら、`mpc` サブコマンドで検証分割（`valid`）から空きマス数ごとの全幅探索スコアと終盤完全読みスコアを実測し、`rules.json` と較正済み `model.dpr2` を生成します。

```bash
"$TRAIN" mpc \
  --model work/m3-run/model.dpr2 \
  --data  datasets/selfplay-v1 \
  --split valid \
  --out   work/mpc3 \
  --positions 200 \
  --empties 12..=52 \
  --max-depth 12 \
  --exact-empties 12..=24 \
  --threads 16
```

- 出力先（`work/mpc3/`）に `positions.tsv`, `cells.tsv`, `tails.tsv`, `rules.json`, `model.dpr2` が書き出されます。
- 浅探索スケジュール（`exact_shallow` / `midgame_shallow`）やフィッティング式を変更しただけのときは、既存の `positions.tsv` を再利用して `--fit-only` で 1 秒ほどで再較正できます（`--exact-empties` は `positions.tsv` 内に実測済みの範囲を指定します）：

```bash
"$TRAIN" mpc \
  --model work/m3-run/model.dpr2 \
  --out   work/mpc3 \
  --fit-only \
  --empties 12..=52 \
  --max-depth 12 \
  --exact-empties 12..=24
```

---

## 8.5 Step 4: 局面依存 MPC（`SM1`）の教師データ生成と学習

`sm-datagen` と `sm-train` は `mpc.rs` の `exact_shallow` / `midgame_shallow` を直接共有するため、ベース MPC と浅探索スケジュールが食い違うことはありません。

### 4a. `.smd` 教師データシャードの生成（`sm-datagen`）

Step 1 で作成した `datasets/selfplay-v1`（10 万局規模の最小再現例）から、終盤完全読みシャードと中盤全幅シャードを非重複区間で生成します：

```bash
# 1) 終盤完全読みシャード e=12..20（生レコード区間 [0, 50000)）
"$TRAIN" sm-datagen \
  --mode exact \
  --model work/m3-run/model.dpr2 \
  --dataset datasets/selfplay-v1 \
  --out-dir work/smd_data \
  --min-empties 12 --max-empties 20 \
  --per-empty 50000 --threads 16 --tt-mib 64

# 2) 中盤全幅シャード e=12..52（e<=20 は [50000, 70000) で exact と非重複）
"$TRAIN" sm-datagen \
  --mode mid \
  --model work/m3-run/model.dpr2 \
  --dataset datasets/selfplay-v1 \
  --out-dir work/smd_data \
  --min-empties 12 --max-empties 52 \
  --per-empty 20000 --offset-le20 50000 --max-depth 10 \
  --threads 16 --tt-mib 64
```

#### 本番スケール（v6 実績）の前提コーパスと推奨値
リリースモデル（`deft-eval-v6-mpc3-sm1.dpr2`）では、数千万局面規模の大規模コーパスに対して以下を使用しました：

| 工程 | 前提コーパス | 推奨パラメータ |
| --- | --- | --- |
| ベース MPC 較正 (`mpc`) | 大規模自己対局 `valid.rd` | `--positions 1000 --empties 12..=52 --max-depth 12 --exact-empties 12..=24` |
| `SM1` 終盤 `e=12..20` | 100% 完全読み付き自己対局 `train.rd`（各相 450 万局以上） | `--mode exact --min-empties 12 --max-empties 20 --per-empty 4000000` |
| `SM1` 終盤 `e=21`（任意追加） | 100% 完全読み検証済みコーパス（例: Egaroucid v0002 等、`e=21` まで 100% 完全読み） | `--mode exact --min-empties 21 --max-empties 21 --per-empty 4000000` |
| `SM1` 中盤 `e=12..52` | 同上自己対局 `train.rd` | `--mode mid --min-empties 12 --max-empties 52 --per-empty 225000 --offset-le20 4000000 --max-depth 10` |

> **重要（選択読みラベルの混入防止）**: `sm-datagen` は各空きマス数のシャード全体から均等抽出した 40 局面を自エンジン（`Goal::Endgame` 100% 完全読み）と自動照合し、1 局面でも不一致があれば即座にエラー終了します。選択読み（83%〜99% MPC）で生成されたラベルを `exact` 教師データに混ぜてはいけません。全件を自エンジンで 100% 完全読み再計算したい場合は `--solve-exact` を指定します。

### 4b. `SM1` モデルの学習と検証（`sm-train`）

既定パラメータが現行ベスト構成（`Core6`・`PerDepth` 9 ヘッド・`min_count=30`・`epochs=12`・`batch=4096`・`lr=0.02`・`l2=3e-4`・`exact_weight=2.0`）になっています。

```bash
"$TRAIN" sm-train \
  --smd   work/smd_data \
  --valid work/mpc3/positions.tsv \
  --rules work/mpc3/rules.json \
  --threads 16 \
  --out   work/sm1/core6_mpc3_pd_l3e4.sm1
```

既存の `.sm1` を新しい `rules.json` / `positions.tsv` 上で比較評価したいときは `--eval-sm1` を使います：

```bash
"$TRAIN" sm-train \
  --eval-sm1 work/sm1/core6_mpc3_pd_l3e4.sm1 \
  --valid    work/mpc3/positions.tsv \
  --rules    work/mpc3/rules.json
```

---

## 8.6 Step 5: 完成 `.dpr2` モデルへの統合（`pack`）

最後に評価重み・`rules.json`・`.sm1` を 1 つの `.dpr2` ファイルへ統合し、SHA-256 を記録します。`pack` は読み込み・妥当性検証を通してから書き出します。

```bash
"$TRAIN" pack \
  --model      work/m3-run/model.dpr2 \
  --rules      work/mpc3/rules.json \
  --sigma-mult work/sm1/core6_mpc3_pd_l3e4.sm1 \
  --out        release/deft-eval-v6-mpc3-sm1.dpr2

sha256sum release/deft-eval-v6-mpc3-sm1.dpr2 > release/SHA256SUMS
```

### 出荷前の推奨検証チェックリスト
1. **精度検証**: ホールドアウト終盤局面（`e=16..22`・`e=24..28`）で `end@85%` の MAE・完全一致率が旧モデルより劣化していないこと
2. **完全読み回帰チェック**: `deft-reversi-cli solve deft-reversi-cli/problem/fforum-40-59.obf --model release/deft-eval-v6-mpc3-sm1.dpr2 --exact --threads 20 --tt-mib 1024 --clear-tt` が 0 誤答かつ基準時間内であること
3. **実戦・深部終盤チェック**: `FFO40-59 --level 24`（1T 0 誤答）および 44〜48 空き `end@85%`（4T/16T）での完走率・ノード数を確認すること

---

**関連ソース**:
- CLI エントリポイント: [deft-reversi-train/src/main.rs](../deft-reversi-train/src/main.rs)
- 自己対局データ生成・構築: [datagen.rs](../deft-reversi-train/src/datagen.rs), [rd.rs](../deft-reversi-train/src/rd.rs)
- Oriented PEN（M3）学習: [oriented.rs](../deft-reversi-train/src/oriented.rs)
- ベース MPC 校正・統合パック: [mpc.rs](../deft-reversi-train/src/mpc.rs)
- 局面依存 MPC（`SM1`）生成・学習: [sigma_mult.rs](../deft-reversi-train/src/sigma_mult.rs)
