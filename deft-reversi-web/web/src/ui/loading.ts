// 読み込み画面。評価関数（約 70 MB）を取得して展開し、エンジンを作るまでの進み具合を見せる。

import type { LoadPhase } from '../engine/protocol';
import { div, h, span } from './h';
import { s } from './i18n';
import type { App } from './root';
import { link, plainButton } from './widgets';

/** 段階ごとの進み具合の範囲（全体を 0..1 とする）。ダウンロードが大半を占める。 */
const SPANS: Record<LoadPhase['phase'], [number, number]> = {
  wasm: [0, 0.02],
  download: [0.02, 0.86],
  inflate: [0.86, 0.93],
  build: [0.93, 1],
};

function progress(load: LoadPhase): number {
  const [from, to] = SPANS[load.phase];
  if (load.phase === 'download' && load.total) return from + (to - from) * Math.min(1, load.loaded / load.total);
  return from;
}

export function renderLoading(app: App): HTMLElement {
  const t = s();
  const load = app.load;
  const error = app.loadError;
  const label =
    load?.phase === 'download' ? (load.cached ? t.loadCache : t.loadDownload) : load?.phase === 'inflate' ? t.loadInflate : load?.phase === 'build' ? t.loadBuild : t.loadWasm;
  const fraction = load ? progress(load) : 0;
  const indeterminate = load?.phase === 'inflate' || load?.phase === 'build' || (load?.phase === 'download' && !load.total);
  return div(
    { class: 'loading', key: 'loading', role: 'dialog', 'aria-modal': 'true', 'aria-busy': String(!error) },
    div(
      { class: 'loading-box' },
      div(
        { class: 'loading-brand' },
        h('img', { src: 'favicon.svg', alt: '', width: 40, height: 40 }),
        div({ class: 'loading-wordmark' }, h('b', null, 'Deft'), ' Reversi'),
      ),
      error
        ? div(
            { class: 'loading-error' },
            div({ class: 'strong' }, t.aiFailed),
            div({ class: 'caption loading-detail' }, error),
            div({ class: 'caption' }, t.loadFailedNote),
            div({ class: 'loading-actions' }, link(t.playWithoutAi, () => app.dismissLoading()), plainButton(t.reload, () => location.reload())),
          )
        : [
            div({ class: 'loading-label' }, span(null, label), load?.phase === 'download' ? span({ class: 'loading-bytes' }, t.megabytes(load.loaded, load.total)) : null),
            div(
              { class: ['loading-bar', indeterminate && 'indeterminate'], role: 'progressbar', 'aria-valuemin': 0, 'aria-valuemax': 100, 'aria-valuenow': Math.round(fraction * 100) },
              div({ class: 'loading-fill', style: { width: `${(fraction * 100).toFixed(1)}%` } }),
            ),
            div({ class: 'caption loading-note' }, t.loadNote),
          ],
    ),
  );
}
