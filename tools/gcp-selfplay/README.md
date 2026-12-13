# GCP スポット VM 自己対局生成ツールキット

`deft-reversi-train generate-selfplay` を Google Cloud の Spot VM（複数台並列）で簡単に回して GCS 経由で回収するためのスクリプト一式です。

## 特徴
- **VM 上で `-C target-cpu=native` ビルド**: ローカルでのクロスビルド不要。VM の CPU（AVX-512 / AVX2）と標準 glibc に最適化されたバイナリをその場でビルドし、GCS へ自動キャッシュします（プリエンプション再起動時はキャッシュを再利用してビルドを省略）。
- **プリエンプション耐性**: 10 万局（数分）ごとに `zstd` 圧縮して即 GCS へ保存。強制終了 30 秒前の `SIGTERM` を受けると現在対局を終了→全シャード `flush`→部分ファイル退避まで自動実行します。
- **レジューム対応**: 途中で VM が落ちても `./launch.sh` を再実行するだけで、GCS に完了済みのチャンクは自動スキップされます。
- **課金忘れ防止**: 担当チャンクをすべて終えた VM は自動で自身を削除します（`AUTO_DELETE_VM=1`）。

---

## クイックスタート（3 ステップ）

### 事前準備（初回のみ）
1. GCP で GCS バケットを 1 つ作成（例：`gs://my-deft-selfplay`）。
2. 設定ファイルを作成して `GCP_PROJECT`, `GCP_ZONE`, `GCS_BUCKET`, `RUN_NAME`, `MODEL_PATH` を編集：
   ```bash
   cd tools/gcp-selfplay
   cp config.env.example config.env
   ```

### 1. ソース・モデル・シードを GCS へアップロード
```bash
./upload.sh
```

### 2. スポット VM を起動
```bash
./launch.sh
```
進捗・稼働中 VM の確認：
```bash
./status.sh
```
途中で全 VM を止めたいとき：
```bash
./stop.sh
```

### 3. 完了データをローカルへ回収
```bash
./fetch.sh
```
`local/games/<RUN_NAME>/` へ展開され、`opening.dgen` / `ply08_seeds.bin` も自動リンクされるため、そのまま `deft-reversi-train build-dataset` を実行できます。

---

## 複数イテレーションを回すときの注意点
新しいイテレーションを始めるときは、`config.env` の以下 4 行だけ更新してください：
- `RUN_NAME`（例：`2026-12-13_selfplay-v24-iter2`）
- `MODEL_PATH`（新しく学習した `.dpr2`）
- `BASE_SEED`（前回と被らない値：例 `20001` → `30001`）
- `BASE_GAME_ID_OFFSET`（前回と被らない値：例 `20000000` → `30000000`）
