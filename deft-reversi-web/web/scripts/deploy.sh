#!/bin/sh
# wasmと本番ビルドを作り直し、dist/ をサーバへrsyncで送る。
#
# 公開先はリポジトリの local/web-deploy.env（Git対象外）に書く。引数に名前を渡すと local/web-deploy-<名前>.env を読む
# （pnpm run deploy:prod は prod）。別のファイルを使うときは DEPLOY_ENV で指定する。
#   DEPLOY_HOST  SSHの接続先
#   DEPLOY_PORT  SSHのポート（省略時は22）
#   DEPLOY_KEY   SSHの鍵（省略時はSSHの既定）
#   DEPLOY_DIR   サーバ上の置き場所。中身は dist/ と同じになる（余分なファイルは消す）。
#                鍵を rrsync で置き場所に絞ったときは、その中からの相対パス（. など）
#   DEPLOY_URL   公開URL（表示するだけ。省略可）
#
# サーバ側の準備（ディレクトリの作成とnginxのヘッダ）は README の「サーバへの公開」に書いた。
set -eu

web=$(cd "$(dirname "$0")/.." && pwd)
env_file=${DEPLOY_ENV:-$web/../../local/web-deploy${1:+-$1}.env}
if [ ! -f "$env_file" ]; then
  echo "公開先の設定がありません: $env_file" >&2
  exit 1
fi
. "$env_file"
: "${DEPLOY_HOST:?DEPLOY_HOST を設定してください}"
: "${DEPLOY_DIR:?DEPLOY_DIR を設定してください}"

if [ ! -f "$web/public/models/deft-eval-v4.dprm.gz" ]; then
  echo "評価関数がありません: public/models/deft-eval-v4.dprm.gz（README の手順で置く）" >&2
  exit 1
fi

cd "$web"
pnpm run wasm
pnpm run build

ssh_cmd="ssh -p ${DEPLOY_PORT:-22}"
if [ -n "${DEPLOY_KEY:-}" ]; then ssh_cmd="$ssh_cmd -i $DEPLOY_KEY -o IdentitiesOnly=yes"; fi
rsync -rtz --delete --chmod=D755,F644 --info=stats1 -e "$ssh_cmd" dist/ "$DEPLOY_HOST:$DEPLOY_DIR/"

echo "公開しました: ${DEPLOY_URL:-$DEPLOY_HOST:$DEPLOY_DIR}"
