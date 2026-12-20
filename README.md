<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo/svg/deft-logo-horizontal-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/logo/svg/deft-logo-horizontal-light.svg" />
    <img alt="Deft Reversi" src="assets/logo/svg/deft-logo-horizontal-light.svg" width="380" />
  </picture>

  <p><strong>Rust 製リバーシ探索エンジン ＆ デスクトップアプリ</strong></p>

  <p>
    <img alt="Rust 1.99.1" src="https://img.shields.io/badge/Rust-1.99.1-000000?style=flat-square&logo=rust" />
    <img alt="Edition 2024" src="https://img.shields.io/badge/Edition-2024-1f2937?style=flat-square" />
    <img alt="License GPL-3.0-or-later" src="https://img.shields.io/badge/License-GPL--3.0--or--later-2563eb?style=flat-square" />
  </p>

  <p>
    <a href="#構成">構成</a> ・
    <a href="#主な機能">主な機能</a> ・
    <a href="#ビルドと実行">ビルドと実行</a> ・
    <a href="#cli--学習ツール">CLI / 学習ツール</a> ・
    <a href="#ドキュメント">ドキュメント</a>
  </p>
</div>

---

Deft Reversi は、リバーシの探索エンジンと関連ツール一式を収めたリポジトリです。探索エンジン本体をはじめ、Book ライブラリ、GPUI を使ったデスクトップアプリ、CLI、評価関数の学習ツールを同じワークスペースに置いています。

## 構成

```text
deft-reversi
├── deft-reversi-engine   # 盤面処理、評価関数、並列探索
├── deft-reversi-book     # Book データの作成・拡張・対局時の参照（.dbook / .dbook-work）
├── deft-reversi-desktop  # GPUI 製のデスクトップアプリ（deft-reversi）
├── deft-reversi-cli      # 対局・解析・Book 管理・GTP / FlipSight 連携用の CLI
├── deft-reversi-web      # ブラウザ版（エンジンを WebAssembly で動かす。UI は TypeScript）
├── deft-reversi-train    # 評価関数の学習・比較・ProbCut 校正を行う学習ツール
└── tools/                # ベンチマーク（Python）と Windows 向け開発スクリプト（PowerShell）
```

<details>
<summary>クレートとパッケージ名の対応</summary>

| クレート | パッケージ名 | 役割 |
| --- | --- | --- |
| [deft-reversi-engine](deft-reversi-engine/) | `deft_reversi_engine` | ビットボード、パターン評価、YBWC 並列探索、終盤完全読み |
| [deft-reversi-book](deft-reversi-book/) | `deft_reversi_book` | Book の保存・自動生成・対局時の候補選択 |
| [deft-reversi-desktop](deft-reversi-desktop/) | `deft_reversi_desktop` | 対局・棋譜編集・解析・Book 作成を行えるデスクトップアプリ（`deft-reversi`） |
| [deft-reversi-cli](deft-reversi-cli/) | `deft-reversi-cli` | ターミナル対局、問題集の解答チェック、棋譜検討、自動対局プロトコル |
| [deft-reversi-web](deft-reversi-web/) | `deft_reversi_web` | ブラウザ版（開発中）。エンジンの wasm バインディングと TypeScript の UI |
| [deft-reversi-train](deft-reversi-train/) | `deft_reversi_train` | `.rd` データセット変換、評価モデルの学習、MPC 校正 |

</details>

## 主な機能

- **探索エンジン**: `u64` ビットボードとロックフリー置換表を使い、YBWC による並列探索や ProbCut の枝刈り、空き 1〜13 マス専用の終盤ソルバを組み合わせています。
- **評価関数**: 11 パターン×4 回転の線形評価に、小型ニューラルネットの量子化出力を足し合わせて石差を見積もります。
- **Book 管理**: 生成や編集の途中経過を `.dbook-work` に貯めながら育て、対局で使うときは読み取り専用の `.dbook` へ書き出して読み込みます。
- **デスクトップアプリ**: 対局、棋譜の編集と解析、Book の閲覧・生成を GPUI の画面上でまとめて操作できます。

## ビルドと実行

### ビルド済みの CLI

CLI は、Windows 版と Linux 版のビルド済みバイナリを [Releases](https://github.com/ikepggthb/deft-reversi/releases) の `cli-v*` で配布しています。評価モデルも同梱しているので、展開すればそのまま対局できます。使い方と動作に必要な CPU は [CLI の README](deft-reversi-cli/README.md#リリース版) にまとめています。

### 動作環境

- Rust `1.99.1`（[rust-toolchain.toml](rust-toolchain.toml) で固定。`rustfmt` と `clippy` を含む）
- Windows 向けの開発スクリプトを使う場合は PowerShell

### ビルドとテスト

```bash
cargo check --workspace --all-targets
cargo test --workspace
```

Windows で `x86-64-v3` 向けのリリースビルド（`target-v3/release/`）や起動確認をするときは、[tools/desktop/](tools/desktop/README.md) のスクリプトを使えます。

```powershell
tools/desktop/build.ps1       # デスクトップ版と CLI をビルド（-Desktop でデスクトップ版のみ）
tools/desktop/check.ps1       # clippy とテストを実行（-Workspace で全クレート）
tools/desktop/run.ps1         # ビルド後、テスト用ホーム（local/desktop-home）で起動
```

### 評価モデル（`.dpr2`）について

対局や解析で探索を実行するときは、`.dpr2` 形式の評価モデルファイルを用意してください。

| アプリ／ツール | モデルファイルの探し方 |
| --- | --- |
| `deft-reversi`（Desktop） | 環境変数 `DEFT_REVERSI_MODEL` → 実行ファイル横の `resources/deft-eval-v4.dpr2` → `data/eval/deft-eval-v4.dpr2` の順 |
| `deft-reversi-cli`（CLI） | `-m` / `--model` オプション、または環境変数 `DEFT_MODEL` で指定 |

## CLI / 学習ツール

<details open>
<summary><strong>deft-reversi-cli</strong> のサブコマンド</summary>

```bash
cargo run -p deft-reversi-cli --release -- <サブコマンド>
```

| コマンド | できること |
| --- | --- |
| `play` | ターミナル上でエンジンと対局する |
| `book` | `.dbook` / `.dbook-work` の生成、再開、書き出し、検査を行う |
| `solve` | OBF 形式の問題集を解いて結果を表示する |
| `review` | 棋譜を読み込み、実際の手と最善手を比べる |
| `self-play` | エンジン同士で自己対戦し、棋譜を書き出す |
| `perft` | 初期局面から指定手数までの合法手展開数を数える |
| `gtp` | 自動対局向けの GTP（Go Text Protocol）モードで動く |
| `flipsight` | FlipSight ボット連携用の JSON Lines モードで動く |

</details>

<details>
<summary><strong>deft-reversi-train</strong> のサブコマンド</summary>

```bash
cargo run -p deft_reversi_train --release -- <サブコマンド>
```

| コマンド | できること |
| --- | --- |
| `convert` | 棋譜から学習用データセット（`.rd`）を作る |
| `train` | 全フェーズの評価モデルを学習して書き出す |
| `export` | 学習途中のチェックポイントからモデルを書き出す |
| `eval` | 検証データを使ってモデル同士の誤差を比べる |
| `mpc` | モデルに合わせて ProbCut の係数を校正する |
| `pack` | モデルと ProbCut 校正結果を 1 ファイルにまとめる |

</details>

## ドキュメント

| 内容 | 参照先 |
| --- | --- |
| 技術解説（第1章〜第9章） | [docs/README.md](docs/README.md) |
| 探索エンジン API | [deft-reversi-engine/docs/api.md](deft-reversi-engine/docs/api.md) |
| Book の仕組みと運用 | [deft-reversi-book/docs/index.md](deft-reversi-book/docs/index.md) |
| 評価関数の学習手順 | [deft-reversi-train/docs/pattern-training.md](deft-reversi-train/docs/pattern-training.md) |
| ベンチマークの使い方 | [tools/bench/README.md](tools/bench/README.md) |
| デスクトップ開発スクリプト | [tools/desktop/README.md](tools/desktop/README.md) |

## 謝辞と出典

Deft Reversi の開発にあたり、先人の方々が公開されている優れたエンジン、学習データ、技術資料、およびテストスイートから多大な恩恵を受けています。各作者および関係者の皆さまに心より感謝申し上げます。

### 参考にしたエンジン・技術資料

探索エンジンのアルゴリズムや最適化手法の設計にあたり、以下のリバーシエンジンおよび技術資料を参考にしています。該当箇所については、各ソースファイルの先頭にも出典を記載しています。

| 出典（敬称略） | 参考にした手法・設計 | 該当ファイル（`deft-reversi-engine/src/`） |
| --- | --- | --- |
| [Edax](https://github.com/abulmo/edax-reversi)<br>Richard Delorme・奥原俊彦 | 合法手生成・着手の AVX2 向けアルゴリズム（奥原氏の手法および acepck 氏の最適化）、最終手の返り石数計算（BMI2）、辺の確定石テーブルと確定石による枝刈り、空き 1〜4 マスの終盤ソルバ、高速な終盤着手順序、ProbCut を Null-Window ノードに限定する設計 | `board/moves.rs`<br>`board/flip.rs`<br>`board/last.rs`<br>`board/edge_stability.rs`<br>`board/stability.rs`<br>`search/endgame/last_four.rs`<br>`search/endgame/ordered.rs` |
| [Egaroucid](https://github.com/Nyanyan/Egaroucid)<br>山名琢翔 | 着手順序の深さ・窓・重み付け、スレッド専有の終盤置換表、孤立した空きマスを優先する並べ替え、静的評価値が窓から大きく外れている場合に ProbCut の浅い探索を省略する設計 | `search/ordering.rs`<br>`search/endgame/local_tt.rs`<br>`search/endgame/shallow.rs` |

このほか、ビットボード演算の手法全般について、奥原俊彦氏による解説「[bitboard tricks](http://www.amy.hi-ho.ne.jp/okuhara/bitboard.htm)」を大いに参考にしています。

### 評価関数の学習データ

評価モデル（`deft-eval-v4.dpr2`）の学習には、山名琢翔氏が公開している [Egaroucid 学習データ](https://www.egaroucid.nyanyan.dev/ja/technology/train-data/) を使用しています。

- Egaroucid 7.8.0 レベル11 と Edax 4.5.5 レベル11 の対戦棋譜（v0002）
- Egaroucid 7.4.0 / 7.5.1 レベル17 によるデータ（石数 4〜13 の局面）

膨大かつ高品質な学習データを自由に利用できる形で公開してくださったおかげで、評価関数を構築することができました。深く感謝いたします。

> 山名琢翔: Egaroucid 学習データ, https://www.egaroucid.nyanyan.dev/ja/technology/train-data/

### 定石名データ

デスクトップ版の定石名リスト（[openings.txt](deft-reversi-desktop/assets/openings.txt)）は、うえのん氏がブログ「レコちゃんも頑張ってるのに」で公開されている「[オセロ定石一覧(250種以上)](https://evaccaneer.livedoor.blog/archives/11101657.html)」を利用させていただいています。

### テスト・ベンチマーク用データ

- **FFO 終盤テストスイート**（`ffo*.obf`、`fforum-*.obf`）: フランスオセロ連盟（Fédération Française d'Othello）の会誌 *FFORUM* に掲載されたプログラム評価用の終盤問題です。
- **XOT 開局リスト**: 対局ベンチマークに使用する開局集は、Matthias Berg 氏による [XOT](https://berg.earthlingz.de/xot/) から取得して利用する構成としています（リポジトリには同梱していません。詳細は [tools/bench](tools/bench/README.md) を参照してください）。
## 商標

「オセロ」「Othello」は株式会社メガハウスの登録商標です。Deft Reversi は株式会社メガハウスおよび Othello Co. とは関係ありません。

## ライセンス

[GPL-3.0-or-later](LICENSE)（全文は [COPYING](COPYING)）。依存クレートのライセンスは、リリースに同梱する `THIRD-PARTY-NOTICES.txt` にまとめています（[tools/release](tools/release/README.md)）。
