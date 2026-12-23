# 第6章 MPC（Multi-ProbCut）・校正・局面依存倍率（SM1）

アルファベータ法や PVS は「確実に最善手を変えない範囲」でしか枝を切り捨てません。しかし実戦的な強さや深い終盤探索を実現するには、「浅く読んだ時点で大きく負けている手は、深く読んでもまず逆転できない」という統計的な性質を利用して、見込みの薄い枝を早い段階で切り落とす仕組みが有効です。これが **Multi-ProbCut（MPC）** です。

さらに本エンジンでは、評価モデルごとの統計校正（`MPC2`）に加え、Ymatioun (2025) に着想を得た **局面依存の標準偏差倍率モデル（`SM1` / `SigmaMultModel`）** を統合し、静かな局面では素早く切り、激しい局面では慎重に残す動的制御を行っています。

## 6.1 ProbCut の基本原理と一次回帰モデル

ある局面において、目標の深い探索（深さ $d$ または終盤完全読み）で得られるスコアを $v_d$、それより浅い探索（深さ $s$、ProbCut を使わない純粋な探索）で得られるスコアを $v_s$ とします。多くの局面を調べると、$v_s$ と $v_d$ の間には強い線形関係が成り立ちます。

$$v_d \approx \text{slope} \times v_s + \text{intercept}$$

この予測には一定のばらつき（標準偏差 `deviation`）が伴います。目標とする信頼度に応じた倍率 `sigma`（および `SM1` による局面倍率 `mult`）を掛け、浅い探索の結果だけで「真のスコアが探索窓の外側にある」と高い確率で言い切れる境界（`high` と `low`）を逆算します。

```text
浅い探索のスコア v_s から深い探索のスコア v_d を予測するイメージ

         |             予測分布（標準偏差 deviation × mult）
         |                 . * * .
  beta --+---------------*---------*----------------  ← ここから上ならベータカット
         |             *   ^         *
         |                 | sigma * deviation * mult の余裕を見る
         |           *     |           *
 alpha --+---------*-------+-------------*----------  ← ここから下ならアルファカット
         |
         +------------------------------------------→ v_s
                  low                   high
```

- **ベータカットの判定**: 浅い探索を狭い窓 `[bound - 1, bound]` で行い、結果が `bound = ceil((beta - intercept + sigma * deviation * mult) / slope)` 以上であれば、深く読んでも `beta` 以上になる可能性が高いため、その場で探索を打ち切ります。
- **アルファカットの判定**: 同様に `bound = floor((alpha - intercept - sigma * deviation * mult) / slope)` 以下であれば、深く読んでも `alpha` 以下に沈む可能性が高いため、その場で打ち切ります。

### 浅探索の深さスケジュール（現行 `mpc3`）

浅探索深さ $s$ は `deft-reversi-train/src/mpc.rs` の単一定義を中盤・終盤・`SM1` 学習のすべてで共有します（必ず深い探索と偶奇を一致させます）。

- **中盤（`midgame_shallow(d)`）**:
  - $d \le 3$: $0$
  - $d \ge 4$: $\lfloor d / 3 \rfloor$（偶奇一致、`((d / 3) & !1) + (d & 1)`）
- **終盤完全読み（`exact_shallow(e)`）**:
  - $e \le 15$: $1$（`e = 12` は 1-ply 評価ヒントを完全探索の順序付けにも再利用）
  - $16 \le e \le 19$: $2$（偶数空き）／ $3$（奇数空き）
  - $20 \le e \le 23$: $4$（偶数空き）／ $5$（奇数空き）
  - $e \ge 24$: Egaroucid 式 $\lfloor e / 3 \rfloor$（偶奇一致：`e=24→8, e=32→10, e=40→12, e=48→16`）

### 誤刈り防止と無駄な浅探索を抑える工夫

1. **Null-Window ノード限定**: PV ノードで誤って枝を切ると読み筋全体が崩れるため、ProbCut は `beta - alpha == 1` の Null-Window ノードだけで実行します。
2. **静的評価による事前ゲートと単独選択終盤の例外**: 中盤探索および完全読み前の準備ステージ（`exact_preparation`）では、0-ply 静的評価が `high`/`low` から一定マージン以上離れている場合に浅探索をスキップします。一方、単独の選択終盤探索（`end@85%` など）では 0-ply 事前ゲートを外し、深い終盤での枝刈り機会を最大化します。
3. **1-ply 1 パス統合と近い側優先プローブ**:
   - `shallow_depth <= 1` では、1 回の 1-ply 走査で `high` 判定と `low` 判定をまとめて行います（`high` 不成立時は全合法手評価済みの厳密値になるため 2 回目の走査が不要）。
   - `shallow_depth >= 2` では、0-ply 静的評価 `expected_shallow` が `high` と `low` のどちらに近いかを見て、**近い側から先にプローブ**することで逆側への無駄な浅探索を減らします（判定結果自体は完全に保存されます）。
4. **終盤完全読みの偶数丸め**: 終盤完全読みで ProbCut カットが起きたときは、返却する境界値を適切な偶数へ丸めて奇数窓が上位へ漏れないようにします。

## 6.2 5 段階の選択率（83%〜99%）と実測分位点

本エンジンでは、探索の正確さと速度のバランスを次の 5 段階の選択率（`Selectivity`）で制御します（これに確率的枝刈りを行わない 100% 完全探索が加わります）。

| ステージ | 選択率 | 主な用途 |
| --- | --- | --- |
| `Percent83` | 83% | 強さレベル指定時の中盤探索、完全読み前のウォームアップ |
| `Percent85` | 85% | 終盤の選択的探索の入り口（深い終盤 40〜48 空き探索など） |
| `Percent95` | 95% | 終盤の選択的探索の中間段階 |
| `Percent98` | 98% | 終盤の選択的探索の高精度段階 |
| `Percent99` | 99% | 完全読み直前の最終選択段階 |
| `Full` | 100% | ProbCut を行わない完全探索（品質タグ 0） |

### なぜ正規分布の理論値ではなく実測分位点を使うのか

実際のゲーム木探索における誤差分布は正規分布より裾が重く、正規分布の理論値（両側 95% = `1.960` 等）をそのまま使うと想定以上に誤った枝刈りが起きます。そこで本エンジンの校正ツールでは、ホールドアウト局面上の標準化残差

$$z = \frac{|v_{\text{deep}} - (\text{slope} \cdot v_{\text{shallow}} + \text{intercept})|}{\text{deviation}}$$

の実測分布から **83%〜99% の経験分位点** をそのまま `sigma` として採用します（ステージ上昇に対して単調非減少に補正）。

### 終盤準備ステージでの打ち切り設定

完全読み（100%）を目標とするときの直前準備ステージ（`exact_preparation`）では空き 13 マスで終盤 ProbCut を打ち切ります（通常の選択的終盤探索では空き 12 マスまで）。これにより空き 12 マス以下のローカル終盤キャッシュ（`DeepCache`）が枝刈りなし品質（品質タグ 0）のまま保たれ、直後の最終完全読みステージへキャッシュをそのまま持ち越せます。

## 6.3 ベース MPC の自動校正パイプライン（`train mpc`）

評価関数の重みが変わると予測の傾き・切片・ばらつきも変化するため、モデルごとに `deft-reversi-train mpc` でパラメータを算出し、`rules.json` と `model.dpr2` を生成します。

```mermaid
flowchart LR
    Data["検証データセット<br/>（空きマス数ごとに抽出）"] --> Measure["実測探索 (positions.tsv)<br/>中盤深さ 0..12 + 終盤完全読み"]
    Measure --> Mid["中盤フィッティング<br/>ln(dev) を対数線形回帰"]
    Measure --> End["終盤フィッティング<br/>浅探索の偶奇別に ExactFormula"]
    Mid --> Tail["実測残差の経験分位点から<br/>83%〜99% の sigma を算出"]
    End --> Tail
    Tail --> Out["rules.json / model.dpr2 出力"]
```

1. **実測データの収集**: 空きマス数範囲（既定 `12..=52`）ごとに局面を抽出し、ProbCut なしの全幅探索で深さ `0..=max_depth` と終盤範囲（例 `12..=28`）の完全読みスコアを計測して `positions.tsv` へ保存します（中断・再開、および `--fit-only` での再フィッティングに対応）。
2. **中盤ルールのフィッティング**: 全同偶奇ペア `(empties, depth, shallow_depth)` の `ln(deviation)` を `[1, empties, ln(depth - shallow_depth), ln(shallow_depth + 1)]` で対数線形回帰し、未計測の深さ（4〜60 手）へ滑らかに外挿します。
3. **終盤ルールのフィッティング（浅探索の偶奇別）**:
   - 傾き・切片: 空きマス数 $e$ と浅探索深さ $s$ の一次関数として重み付き最小二乗法で求めます（実測範囲で頭打ち）。
   - ばらつき（`deviation`）: 対数線形モデル $\ln(\text{deviation}) = c_0 + c_1 \ln(e - s) + c_2 \ln(s + 1)$ を当てはめます。これにより `e > 24` の深い終盤でも `e - s` の増大に対して飽和せず、`exact_shallow(e)` の任意スケジュールへ滑らかに外挿できます。

## 6.4 局面依存 MPC 倍率モデル（`SM1` / `SigmaMultModel`）

ベース MPC の `deviation` は空きマス数と深さだけで決まる平均値であり、同じ空きマス数でも「静かで読み筋が一本道の局面」と「角周辺が荒れて評価が大きく揺れる局面」を区別できません。**`SM1`** は現在の盤面特徴から局面ごとの標準偏差倍率 `mult ∈ [0.15, 5.0]` を高速推定し、有効偏差を `deviation * mult` へ動的に伸縮させます。

### ネットワーク構造と推論（AVX2 1 レジスタ）
- **入力特徴（推奨既定 `Core6`）**:
  - グローバル指標（137 行）: 空きマス数（`0..=60`）、双方の合法手数（各 `0..=21`）、静的評価 `|eval|` バケット（`0..=31`）
  - 盤面パターン（6 種類 × 4 回転、`EvalState` の既存インデックスをそのまま再利用）: 辺+2X (`p0`)、2 行目+両隅 (`p1`)、3 行目 (`p2`)、4 行目 (`p3`)、角三角 (`p8`)、4 隅 (`p11`)（計 249,455 行、鏡像展開済みの `i16` 埋め込みで約 7.6 MiB）
- **推論計算**: 該当行の 16 次元 `i16` 埋め込みを加算 → `ReLU` → 対象ヘッド重み（`PerDepth` 既定 9 ヘッド：中盤 `d=4..=10` の 7 ヘッド＋終盤偶奇 2 ヘッド）との 16 要素内積 → `clamp(1.0 + dot, 0.15, 5.0)`。AVX2 環境では 256-bit レジスタ 1 本で完結するため、探索速度へのオーバーヘッドは極小です。

### 学習目的と σ 再較正（誤刈り率の厳密維持）
- 標準化残差 $u = (v_{\text{deep}} - (\text{slope} \cdot v_{\text{shallow}} + \text{intercept})) / \text{deviation}$ に対し、正規負の対数尤度（NLL）損失
  $$\mathcal{L}(m, u) = \ln m + \frac{u^2}{2 m^2}$$
  を最小化するよう Adam で学習します。
- 学習後、ホールドアウト検証セット（`mpc` の `positions.tsv`）上で **局面倍率を適用した後の残差 $|u| / m$** の 83%〜99% 経験分位点を再計算し、`.sm1` ヘッダに `sigmas` として格納します。これにより、全体の選択率（誤刈り率）を緩めることなく、静かな局面を鋭く刈り・激しい局面を守る純粋な効率化を実現します。
- 完成した `.sm1` は `deft-reversi-train pack --sigma-mult` により `.dpr2` の `MPC2` ブロック直後へ連結でき、1 ファイルで配布・利用できます。

---

## 参考文献・出典

- Buro, M. (1995), *ProbCut: An Effective Selective Extension of the Alpha-Beta Algorithm*
- Buro, M. (1997 / 1999), *Experiments with Multi-ProbCut and a New High-Quality Evaluation Function for Othello*
- Ymatioun (2025), *Position-dependent MPC standard deviation multiplier*（`ymatioun/reversi`）
- [Egaroucid 技術解説](https://www.egaroucid.nyanyan.dev/ja/technology/explanation/)（選択率ステージと終盤 MPC スケジュール）

**関連ソース**:
- 探索中の ProbCut 判定・浅探索: [tree.rs](../deft-reversi-engine/src/search/tree.rs)
- 局面依存 MPC 推論（`SM1`）: [sigma_mult.rs](../deft-reversi-engine/src/sigma_mult.rs)
- 選択率ステージ・レベル対応: [api.rs](../deft-reversi-engine/src/search/api.rs), [level.rs](../deft-reversi-engine/src/search/level.rs)
- 終盤準備ステージの打ち切り定数: [endgame/mod.rs](../deft-reversi-engine/src/search/endgame/mod.rs)
- ベース MPC 校正・パック: [train/src/mpc.rs](../deft-reversi-train/src/mpc.rs)
- `SM1` 教師データ生成・学習: [train/src/sigma_mult.rs](../deft-reversi-train/src/sigma_mult.rs)
