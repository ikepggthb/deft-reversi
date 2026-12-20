# deft-reversi-web

ブラウザで動くDeft Reversi。デスクトップ版（`deft-reversi-desktop`）の機能をTypeScriptで移植したもので、対局・待った・検討・局面解析・評価値グラフ・全棋譜解析・局面編集・棋譜の入出力・対局一覧・AIログを備える。Bookは使わない。

エンジンはWebAssemblyにビルドしてWeb Workerの中で動かす。本体の `deft-reversi-engine` には依存せず、`engine/` に置いたコピーを使う。コピーとの違いとwasm向けの最適化は [engine/README.md](engine/README.md) に書いた。

開発中（2.0.0-alpha）。

## 構成

```text
deft-reversi-web
├── engine/             # エンジンのコピー（deft_reversi_web_engine）。本体とは別に管理する
├── src/lib.rs          # エンジンのwasmバインディング（WebEngine）
├── .cargo/config.toml  # wasm32 では simd128 を有効にする
└── web/                # フロントエンド（Vite + TypeScript）
    ├── index.html
    ├── public/         # favicon、COOP/COEP用のService Worker（coi-sw.js）。評価関数は public/models/ に置く（Git対象外）
    └── src/
        ├── engine/     # Worker（worker.ts）、探索スレッドのWorker（thread.ts）、メインスレッド側のサービス（service.ts）、メッセージの型
        ├── game/       # ルール、手順と待った、強さ、定石名、棋譜ファイル、局面編集
        ├── app/        # コマンドを受けて状態を変えるコントローラと局面解析（desktop の app/ に当たる）
        ├── bench/      # FFOベンチのページ（bench.html）
        └── ui/         # 画面。盤・グラフはcanvas、それ以外はDOM。文言（日本語／英語）、テーマ、効果音
```

- 画面の構成と操作はデスクトップ版に合わせた。コントローラ（`app/controller.ts`）はコマンドを受けて状態を変え、エンジンの開始・中止や効果音を `Effect` として返す。
- 盤面はエンジンと同じく `index = y * 8 + x`（A1 = 0、H8 = 63）。エンジンへは黒石・白石のビットボードを `bigint` で渡す。
- 棋譜ファイル（`.dreversi`）はデスクトップ版と同じ形式。読み込みと書き出しはファイルの選択とダウンロードで行う。対局中の棋譜と設定は `localStorage` に自動で保存する。
- 評価関数はv4（`deft-eval-v4.dpr2`、179 MB）を、鏡像の重複を省いたDPRM形式（約93 MB、`engine/src/mirrored.rs`）にしてgzipで圧縮して配る（約38 MB）。学習でパターンとその左右反転は重みを共有するので、表の半分は鏡像の行と同じ値で、省いても評価は変わらない。gzipの展開とDPR2の並びへの復元は、wasmの中でモデルを読みながら行う。取得したファイルはCache APIに保存し、次からは読み込まない。

### 読み込み画面

起動するとwasmの読み込み、評価関数のダウンロード（進み具合とMB）、評価関数の読み込みを順に表示する。失敗したときは理由を出し、読み直すか、AIなしで続ける（人間同士の対局と棋譜の閲覧）かを選べる。

評価関数がまだCache APIに保存されていなければ、ダウンロードする前に大きさを見せて尋ねる（大きさはHEADで調べる）。AIなしで続けることもでき、そのときはAIの欄の「ダウンロード」からあとで始められる。一度許せば、Workerを作り直しても尋ねない。FFOベンチのページは尋ねずにダウンロードする。

### 探索の中断

探索中のWorkerはメッセージを受け取れないので、中断の合図は `SharedArrayBuffer` で渡す（エンジンの `interrupt` フックが読む）。これにはページがcross-origin isolatedである必要がある。

- 開発サーバと `vite preview` はCOOP/COEPのヘッダを返す。
- ヘッダを付けられない静的ホスティング（GitHub Pagesなど）では、`coi-sw.js` がヘッダを付け直す。初回だけページを1回読み直す。
- どちらも効かないときは、中断のたびにWorkerを作り直す。評価関数を作り直すので数秒かかる。

### マルチスレッド

エンジンは2通りのwasmにビルドする。ページがcross-origin isolatedなら、共有メモリを使うマルチスレッド版（`src/wasm-mt/`）を読み込み、そうでなければ（または読み込めなければ）1スレッド版（`src/wasm/`）を使う。

- 探索はエンジンのYBWCの並列探索をそのまま使う。探索スレッドはそれぞれ別のWorker（`thread.ts`）で動き、エンジンのWorkerと同じモジュール・同じメモリを使う。
- エンジンがスレッドを起動するときは、先に初期化まで済ませておいたWorkerに起動の番号を渡す（エンジンの `thread` フック）。エンジンのWorkerが待機で止まっている間は、新しく作ったWorkerが動き出せないことがあるため。
- 中断の旗（`SharedArrayBuffer`）は、スレッドごとに登録する。
- スレッド数は設定で1から論理CPUの数まで選べる。既定はデスクトップ版と同じく、論理CPUの数 − 1（1〜8）。
- 共有メモリの上限は2 GiB。

### Relaxed SIMD

どちらの版も、Relaxed SIMDを使う版（`src/wasm-relaxed/`、`src/wasm-mt-relaxed/`）を別にビルドする。評価関数の積和を `i8` のまま1命令で行うので、中盤の探索が約1.4倍速い（[engine/README.md](engine/README.md#wasm向けの最適化)）。

- Workerは、Relaxed SIMDの命令を1つ含む小さなwasmを `WebAssembly.validate` で検証できるかで、ブラウザの対応を調べる。
- 対応していればRelaxed SIMD版を読み込み、読み込めなければ通常の版を使う。
- 探索スレッドのWorkerには、エンジンのWorkerと同じ版を読み込ませる（`src/engine/bindings.ts`）。
- 対応しているのはChrome・Edge 114以降とFirefox（[caniuse](https://caniuse.com/wf-wasm-simd-relaxed)）。Safariは通常の版になる。

### FFOベンチ

`bench.html`（`src/bench/`）は、FFO 40〜59 を完全読みで解いて、ブラウザでの速さを測るページ。開発サーバでは http://localhost:5173/bench.html、公開先ではアプリと同じ場所の `bench.html` で開く。

- スレッド数・置換表の大きさ・問題（`40-49,55` のように書く）・回数を選んで始める。
- 1問ごとに置換表を空にしてから解く。石差と手は正解と照らし合わせ、違えばそこで止まる。
- 時間はエンジンが測った探索の時間。問題ごとの秒・ノード数・Mnpsと、その合計を出す。回数が2以上なら問題ごとの中央値と、回ごとの合計を出す。
- 「TSVをコピー」で、エンジンの版・スレッド数・ブラウザを書いた行と、1回ごとの結果（`round position empties move score seconds nodes`）をコピーする。
- 画面の下に、エンジンの版、スレッド数、Relaxed SIMD版かどうか、ブラウザを出す。
- URLの引数でも指定できる（`bench.html?threads=4&tt=256&only=40-49&rounds=3&run=1`）。`run=1` なら開くとすぐ始める。終わると `document.title` が `FFO done` で始まり、`window.ffoResult` に結果が入る（ヘッドレスのブラウザから読むため）。

### 制限

- Bookは使わない。

## 開発

必要なもの：Rust（`wasm32-unknown-unknown` ターゲット）、マルチスレッド版用のnightlyのRust（`rust-src` 付き）、[wasm-pack](https://github.com/rustwasm/wasm-pack)、Node.js、pnpm。

```sh
rustup target add wasm32-unknown-unknown
rustup toolchain install nightly --profile minimal --component rust-src --target wasm32-unknown-unknown
cd deft-reversi-web/web
pnpm install
pnpm run wasm        # scripts/wasm.sh：1スレッド版を src/wasm/、マルチスレッド版を src/wasm-mt/、それぞれのRelaxed SIMD版を -relaxed に出力
pnpm run dev         # 開発サーバ（http://localhost:5173/）
```

wasmだけで使うSIMDの実装は、ネイティブの `cargo test` では動かない。`pnpm run wasm:test`（`scripts/wasm-test.sh`）は、エンジンのテストを `wasm32-wasip1` にビルドし、NodeのWASIで動かす。SIMD版とRelaxed SIMD版の2通りを動かす。WASIではスレッドとファイルのパスが使えないので、それを使うテストは飛ばす。

```sh
rustup target add wasm32-wasip1
pnpm run wasm:test
```

評価関数は `web/public/models/deft-eval-v4.dprm.gz` から読む。v4のモデルを、鏡像の重複を省いたDPRM形式にしてgzipで圧縮して置く。変換は書き出したものを読み直し、元のモデルと同じになることを確かめる。

```sh
cargo run --release -p deft_reversi_web_engine --example compact-model -- /path/to/deft-eval-v4.dpr2 /tmp/deft-eval-v4.dprm
gzip -9 -c /tmp/deft-eval-v4.dprm > public/models/deft-eval-v4.dprm.gz
```

ビルド時に環境変数 `VITE_MODEL_URL` を指定すれば、別のURLから読む（ページからの相対URLか絶対URL）。DPR2もDPRMも、gzipで圧縮していなくてもそのまま読める。モデルを差し替えるときはURLを変える。Cache APIのキャッシュはURLで引くので、同じURLのままだと古いモデルが使われる。

## 公開用のビルド

```sh
pnpm run wasm
pnpm run build       # 型チェックの後、dist/ に出力
```

`dist/` は相対パスで参照しているので、サブディレクトリにもそのまま置ける。`public/models/` に置いたモデルも `dist/models/` にコピーされる。

### サーバへの公開

`pnpm run deploy`（`scripts/deploy.sh`）は、wasmと本番ビルドを作り直し、`dist/` をSSHのrsyncでサーバへ送る。公開先はリポジトリの `local/web-deploy.env`（Git対象外）に書く。項目はスクリプトの先頭にある。

公開先は2つある。`pnpm run deploy` は開発用（`local/web-deploy.env`）、`pnpm run deploy:prod` は本番用（`local/web-deploy-prod.env`）へ送る。鍵はそれぞれの置き場所だけに絞るので、別の鍵を使う。

サーバ側では、最初に一度だけ次を用意する。

- 置き場所のディレクトリを、デプロイに使うユーザーの持ち物で作る（例：`sudo install -d -o <user> -g <user> /var/www/html/<dir>`）。
- デプロイ用の鍵は、`authorized_keys` で `rrsync` によりそのディレクトリへのrsyncだけに絞る（`command="/usr/bin/rrsync /var/www/html/<dir>",restrict ssh-ed25519 …`）。このとき `DEPLOY_DIR` は `.` にする。
- nginxで、そのパスにCOOP/COEPのヘッダを付ける。`.gz` には `Content-Encoding` を付けない（`gzip_static` を使わず、`mime.types` にも `gz` を足さない）。

```nginx
location ^~ /<dir>/ {
    add_header Cross-Origin-Opener-Policy same-origin always;
    add_header Cross-Origin-Embedder-Policy require-corp always;
    add_header Referrer-Policy no-referrer always;
    add_header X-Robots-Tag noindex always;
}
```

## ライセンス

GPL-3.0-or-later。全文は [LICENSE](LICENSE)。
