// レベルごとの読み方の図（帯と表）。デスクトップ版の ui/new_game.rs（level_chart）と同じ。
// 読み方の表はエンジンから受け取る（engine/service.ts の ready）。

import type { LevelPhase, Reading } from '../engine/protocol';
import { div } from './h';
import { s } from './i18n';
import { FIXED } from './theme';

const color = (r: Reading) => (r.depth !== null ? FIXED.readingDepth : r.selectivity === 100 ? FIXED.readingExact : FIXED.readingSelective);
/** 枝刈りが強い（選択率が低い）ほど薄くする。 */
const opacity = (r: Reading) => 0.45 + (0.55 * (r.selectivity - 83)) / 17;

export function levelChart(phases: LevelPhase[] | undefined, width: number): HTMLElement | null {
  if (!phases) return null;
  const t = s();
  const strip = div(
    { class: 'level-strip', style: { width: `min(${width}px, 100%)` } },
    phases.map((p) => div({ style: { width: `${((p.from - p.to + 1) / 60) * 100}%`, background: color(p.reading), opacity: opacity(p.reading) } })),
  );
  const rows = phases.map((p) => {
    const range = p.from === p.to ? String(p.from) : `${p.from}–${p.to}`;
    const r = p.reading;
    const [what, percent] =
      r.depth !== null
        ? [t.depth(r.depth), r.selectivity === 100 ? t.noPruning : `${r.selectivity}%`]
        : r.selectivity === 100
          ? [t.exact, '']
          : [t.selectiveEndgame, `${r.selectivity}%`];
    return div(
      { class: 'level-row' },
      div({ class: 'level-range' }, range),
      div({ class: 'level-swatch', style: { background: color(r), opacity: opacity(r) } }),
      div({ class: 'level-what' }, what),
      div({ class: 'level-percent' }, percent),
    );
  });
  return div(
    { class: 'level-chart' },
    div({ class: 'level-axis', style: { width: `min(${width}px, 100%)` } }, div({ style: { flex: 1 } }, `${t.empties} 60`), '1'),
    strip,
    div({ class: 'level-rows' }, rows),
  );
}
