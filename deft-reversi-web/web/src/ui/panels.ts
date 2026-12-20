// 左の棋譜パネル、右の解析・AI の状態、盤の下のグラフ。
// デスクトップ版の ui/record.rs、ui/ai_panel.rs、ui/analysis_panel.rs に当たる。

import type { Report } from '../engine/protocol';
import { searchable } from '../game/editor';
import type { History } from '../game/history';
import { openingName } from '../game/openings';
import { BLACK, PASS, Position, WHITE, moveName, type Side } from '../game/rules';
import { nodesText, readingMark, readingText, signed, strengthLabel } from './format';
import { graphScale, paintGraph, type GraphLine } from './graph';
import { div, h, span, type Child } from './h';
import { s } from './i18n';
import type { App } from './root';
import { colors } from './theme';
import { caption, card, disc, heading, link, plainButton } from './widgets';

const GRAPH_SCALE = 40;
const GRAPH_AXIS = 14;
const GRAPH_READOUT = 16;
const GRAPH_LEGEND_WIDTH = 680;
/** グラフの枠（見出し、読み取り、軸、余白）の高さ。 */
export const GRAPH_CHROME = 85 + GRAPH_READOUT + 6;
export const GRAPH_GRIP = 12;

/** 局面の手数（石の数 − 3）。 */
export function moveNumber(position: Position): number {
  return Math.max(0, position.count(BLACK) + position.count(WHITE) - 3);
}

// ---- 棋譜 ----

/** 黒と白の石数とプレイヤー。手番の側に印を付ける。 */
export function renderPlayers(app: App): HTMLElement {
  const t = s();
  const c = app.controller;
  const position = c.history.current();
  const finished = position.isTerminal();
  const row = (side: Side) => {
    const toMove = !finished && position.side === side;
    const player = c.players[side === BLACK ? 0 : 1];
    const name = player.kind === 'ai' ? `${t.ai} · ${strengthLabel(player.strength)}` : t.human;
    return div(
      { class: ['player-row', toMove && 'to-move', c.thinking?.color === side && 'thinking'] },
      disc(18, side),
      div({ class: 'player-count' }, position.count(side)),
      div({ class: 'player-name' }, name),
    );
  };
  return div({ class: 'players' }, row(BLACK), row(WHITE));
}

/** 「n手目」、終局していれば結果。 */
export function gameStateText(app: App): string {
  const t = s();
  const position = app.controller.history.current();
  if (!position.isTerminal()) return t.moveNumber(moveNumber(position));
  const score = position.finalScore();
  return score === 0 ? t.draw : score > 0 ? t.winsBy(t.colorName(BLACK), score) : t.winsBy(t.colorName(WHITE), -score);
}

/** 検討中の表示と定石名。 */
function renderRecordNotes(app: App): Child[] {
  const t = s();
  const c = app.controller;
  const history = c.history;
  const initial = history.position(0).toString() === Position.initial().toString();
  const opening = initial ? openingName(history.actions.slice(0, history.cursor)) : null;
  return [
    c.studying ? div({ class: 'study-banner' }, div({ class: 'study-text' }, t.studying), div(null, link(t.backToMain, () => app.run({ type: 'setStudy', on: false })))) : null,
    opening ? div({ class: 'opening' }, heading(t.openingHeading), div({ class: 'opening-name' }, opening)) : null,
  ];
}

/** 棋譜の一覧。手を押すとその局面に移る。 */
export function renderRecordCard(app: App): HTMLElement {
  const t = s();
  const c = app.controller;
  const history = c.history;
  const cursor = history.cursor;
  const threshold = app.settings.analysis.lossThreshold;
  const marked = cursor < history.actions.length ? cursor : cursor - 1;
  const entries = history.actions.map((move, i) => {
    const current = marked === i;
    const mover = history.position(i).side;
    const loss = c.analyzing ? c.analyzer.loss(history, i) : null;
    return h(
      'button',
      { type: 'button', class: ['record-entry', current && 'current', move === PASS && 'pass'], onClick: () => app.run({ type: 'goTo', index: i }), ref: current ? scrollIntoView : undefined },
      span({ class: 'record-number' }, move === PASS ? '' : moveNumber(history.position(i))),
      disc(9, mover),
      span({ class: 'record-move' }, move === PASS ? t.pass : moveName(move)),
      loss !== null && loss >= threshold ? span({ class: 'record-loss' }, `−${loss}`) : null,
    );
  });
  return card(
    { class: 'record-card' },
    div({ class: 'record-header' }, heading(t.recordHeading, { class: 'grow' }), link(app.recordCopied ? t.recordCopied : t.copy, () => app.copyRecord(), { class: 'small' })),
    div({ class: 'record-list' }, entries),
  );
}

export function renderRecord(app: App): HTMLElement {
  return div(
    { class: 'record-panel' },
    renderPlayers(app),
    div({ class: 'game-state' }, gameStateText(app)),
    renderRecordNotes(app),
    renderRecordCard(app),
  );
}

/** 現在の手が見えるよう、棋譜の一覧をスクロールする。 */
function scrollIntoView(element: HTMLElement): void {
  const list = element.parentElement;
  if (!list) return;
  const top = element.offsetTop - list.offsetTop;
  if (top < list.scrollTop) list.scrollTop = top;
  else if (top + element.offsetHeight > list.scrollTop + list.clientHeight) list.scrollTop = top + element.offsetHeight - list.clientHeight;
}

// ---- AI と解析 ----

function reportText(report: Report): string {
  const parts: string[] = [];
  if (report.reading) parts.push(readingText(report.reading));
  const seconds = report.elapsedMs / 1000;
  parts.push(`${seconds.toFixed(1)} s`);
  parts.push(nodesText(report.nodes));
  if (seconds > 0.05) parts.push(`${nodesText(Math.floor(report.nodes / seconds))}/s`);
  return parts.join(' · ');
}

export function renderAi(app: App): HTMLElement {
  const c = app.controller;
  return div({ class: 'ai-panel' }, c.analyzing ? renderAnalysis(app) : null, div({ class: 'grow' }), aiStatus(app));
}

/** エンジンの状態、知らせ、AI の思考中と解析中の行。 */
function aiStatus(app: App): Child[] {
  const t = s();
  const c = app.controller;
  const muted = (text: Child) => caption(text);
  const activity = (label: Child, detail: string | null, linkLabel: string, onClick: () => void) =>
    div(
      { class: 'activity' },
      div({ class: 'activity-line' }, span({ class: 'thinking-dot' }), span(null, label), div({ class: 'spacer' }), link(linkLabel, onClick)),
      detail ? muted(detail) : null,
    );
  const lines: Child[] = [];
  if (c.engine.state === 'loading' && app.downloadRequest) {
    lines.push(muted(t.aiNeedsDownload), div(null, link(t.download, () => app.startDownload())));
  } else if (c.engine.state === 'loading') lines.push(muted(t.aiLoading));
  else if (c.engine.state === 'unavailable') lines.push(muted(`${t.aiFailed}: ${c.engine.error}`));
  for (const notice of [c.notice, app.notice]) if (notice) lines.push(div({ class: 'notice' }, notice));
  if (c.thinking) {
    lines.push(
      activity(t.sideThinking(t.colorName(c.thinking.color)), c.thinking.report ? reportText(c.thinking.report) : null, t.moveNow, () => app.run({ type: 'moveNow' })),
    );
  }
  const position = c.history.current();
  if ((c.hasAi() || c.analyzing) && !searchable(position)) lines.push(muted(t.tooFewDiscs));
  if (c.analyzing && c.analyzer.isSearching(position)) {
    const reading = c.analyzer.readingMove(position);
    const readingLine = reading ? `${reading.level === null ? t.exactSolve : `Lv ${reading.level}`} · ${moveName(reading.move)}` : null;
    const live = c.analyzer.live(position);
    const progress = live ? reportText(live) : null;
    const detail = readingLine && progress ? `${readingLine} · ${progress}` : (readingLine ?? progress);
    lines.push(activity(t.analyzing, detail, t.stop, () => app.run({ type: 'stopAnalysis' })));
  }
  return lines;
}

function renderAnalysis(app: App): HTMLElement {
  const t = s();
  const c = app.controller;
  const history = c.history;
  const position = history.current();
  const side = position.side;
  const analyzer = c.analyzer;
  const report = analyzer.report(position);
  const searching = analyzer.isSearching(position);
  const title = div(
    { class: 'analysis-title' },
    div({ class: 'grow strong' }, t.analysisHeading),
    !searching && analyzer.get(position) && !position.mustPass() ? plainButton(t.reanalyze, () => app.run({ type: 'reanalyze' })) : null,
    !position.isTerminal() && !position.mustPass() ? plainButton(t.exactSolve, () => app.run({ type: 'analyzeExact' })) : null,
  );
  if (position.isTerminal()) return card({ class: 'analysis-card' }, title, caption(t.gameFinished));

  let value = report?.score ?? null;
  if (value === null) {
    const black = analyzer.blackValue(history, history.cursor);
    value = black === null ? null : side === BLACK ? black : -black;
  }
  const valueBlock = div(
    { class: 'value-block' },
    heading(t.valueLabel),
    div({ class: 'value-line' }, disc(20, side), div({ class: ['value-number', value === null && 'muted'] }, value === null ? '–' : signed(value))),
  );
  const field = (label: string, value: Child) => div({ class: 'field' }, heading(label), value);
  const line =
    report && report.pv.length > 0
      ? div(
          { class: 'analysis-line' },
          div(
            { class: 'analysis-fields' },
            field(t.bestMove, div({ class: 'best-move' }, report.pv[0])),
            report.reading ? field(t.readingLabel, div({ class: 'secondary' }, readingText(report.reading))) : null,
          ),
          report.pv.length > 1 ? field(t.expectedLine, div({ class: 'secondary' }, report.pv.slice(1, 9).join(' '))) : null,
        )
      : null;
  const shown = analyzer.moves(position);
  const anyValue = shown.some((m) => m.value);
  let candidates: HTMLElement | null = null;
  if (anyValue || searching) {
    const settled = shown.filter((m) => m.fresh && m.value && !m.value.provisional).map((m) => m.value!.score);
    const bestScore = settled.length > 0 ? Math.max(...settled) : null;
    const rows = shown.map((m, i) => {
      const v = m.value;
      const tone = v && m.fresh && !v.provisional && v.score === bestScore ? 'warning' : v && m.fresh && !v.provisional && i < 3 ? 'text' : v && m.fresh ? 'secondary' : 'muted';
      const reading = v?.reading ? (v.provisional ? `${readingMark(v.reading)} …` : readingMark(v.reading)) : null;
      return div(
        { class: ['candidate', `tone-${tone}`] },
        div({ class: 'candidate-move' }, moveName(m.move)),
        div({ class: 'candidate-value' }, v ? signed(v.score) : searching ? '…' : '–'),
        reading ? div({ class: 'candidate-reading' }, reading) : null,
      );
    });
    candidates = div({ class: 'candidates' }, heading(t.candidates), div({ class: 'candidate-rows' }, rows));
  }
  return card({ class: 'analysis-card' }, title, valueBlock, line, candidates);
}

// ---- グラフ ----

/** height を省くと、設定のグラフの高さを使う。 */
export function renderGraph(app: App, width: number, height = app.graphHeight()): HTMLElement {
  const t = s();
  const c = app.controller;
  const history = c.history;
  const analyzer = c.analyzer;
  const valuesOf = (h: History) => Array.from({ length: h.actions.length + 1 }, (_, k) => analyzer.blackValue(h, k));
  const shownValues = valuesOf(history);
  const mainLine = c.mainLine;
  let main: { values: (number | null)[]; shared: number } | null = null;
  if (mainLine) {
    let shared = 0;
    const limit = Math.min(mainLine.actions.length, history.actions.length);
    for (let k = 0; k <= limit && mainLine.position(k).toString() === history.position(k).toString(); k++) shared = k;
    main = { values: valuesOf(mainLine), shared };
  }
  const count = Math.max(shownValues.length, main?.values.length ?? 0);
  const slots = Math.max(count, 61);
  const plot = width - 26 - GRAPH_SCALE;
  const slot = plot / slots;
  const shownCount = shownValues.length;
  const hover = app.graphHover !== null && app.graphHover < shownCount ? app.graphHover : null;
  const all = [...shownValues, ...(main?.values ?? [])].filter((v): v is number => v !== null);
  const scale = graphScale(all.length > 0 ? Math.max(...all.map(Math.abs)) : 0);
  const palette = colors();
  const lines: GraphLine[] = main
    ? [
        { values: main.values, from: 0, color: palette.textSecondary },
        { values: shownValues, from: main.shared, color: palette.accent },
      ]
    : [{ values: shownValues, from: 0, color: palette.textSecondary }];
  const marked = [
    { k: history.cursor, color: palette.text },
    { k: hover, color: palette.accent },
  ]
    .filter((m): m is { k: number; color: string } => m.k !== null && shownValues[m.k] !== null && shownValues[m.k] !== undefined)
    .map((m) => ({ k: m.k, value: shownValues[m.k]!, color: m.color }));

  const slotAt = (event: Event) => {
    const pointer = event as PointerEvent;
    const rect = (event.currentTarget as HTMLElement).getBoundingClientRect();
    const k = Math.floor((pointer.clientX - rect.left) / slot);
    return k >= 0 && k < shownCount ? k : null;
  };
  const canvas = h('canvas', {
    class: 'graph-canvas',
    key: 'graph',
    style: { width: plot, height: height + 1 },
    onPointerMove: (event: Event) => {
      const k = slotAt(event);
      (event.currentTarget as HTMLElement).style.cursor = k === null ? 'default' : 'pointer';
      if (k !== app.graphHover) {
        app.graphHover = k;
        app.render();
      }
    },
    onPointerLeave: () => {
      app.graphHover = null;
      app.render();
    },
    onClick: (event: Event) => {
      const k = slotAt(event);
      if (k !== null) app.run({ type: 'goTo', index: k });
    },
    ref: (element) => paintGraph(element as HTMLCanvasElement, plot, height + 1, { slots, scale, lines, marked, hover, cursor: history.cursor }),
  });

  const scaleMark = (side: Side) => div({ class: 'scale-mark' }, disc(8, side), String(scale[0]));
  const scaleLabels = div({ class: 'graph-scale', style: { width: GRAPH_SCALE, height: height + 1 } }, scaleMark(BLACK), div({ style: { 'padding-left': 11 } }, '0'), scaleMark(WHITE));
  const axis = div(
    { class: 'graph-axis', style: { 'margin-left': GRAPH_SCALE, width: plot, height: GRAPH_AXIS } },
    Array.from({ length: Math.floor(slots / 10) }, (_, i) => {
      const k = (i + 1) * 10;
      return div({ class: 'axis-tick', style: { left: slot * (k + 0.5) - 8 } }, k);
    }),
  );
  const k = hover ?? history.cursor;
  const which = k === 0 ? t.startLabel : history.actions[k - 1] === PASS ? t.pass : `${t.moveNumber(moveNumber(history.position(k - 1)))} ${moveName(history.actions[k - 1])}`;
  const valueText = `${t.valueLabel}: ${shownValues[k] === null ? '–' : signed(shownValues[k]!)}`;
  const analysis = !history.position(k).isTerminal() ? analyzer.analysisAt(history, k) : undefined;
  const reading = analysis?.report?.reading;
  const how = reading ? (analysis!.level !== null ? `Lv ${analysis!.level} · ${readingText(reading)}` : readingText(reading)) : null;
  const readout = div(
    { class: 'graph-readout', style: { 'margin-left': GRAPH_SCALE, height: GRAPH_READOUT } },
    span({ class: 'secondary' }, which),
    span(null, valueText),
    div({ class: 'grow' }),
    how ? span({ class: 'muted' }, how) : null,
  );
  const progress = analyzer.batchProgress();
  const actions = progress
    ? div({ class: 'graph-actions caption' }, `${t.analyzing} ${progress.done} / ${progress.total}`, plainButton(t.stop, () => app.run({ type: 'stopAnalysis' })))
    : div({ class: 'graph-actions' }, plainButton(t.analyzeRecord, () => app.run({ type: 'analyzeRecord', redo: !shownValues.some((v) => v === null) })));
  const swatch = (color: string, label: string) => div({ class: 'swatch' }, div({ class: 'swatch-line', style: { background: color } }), label);
  const legend =
    width >= GRAPH_LEGEND_WIDTH
      ? div(
          { class: 'graph-legend' },
          main
            ? [swatch(palette.textSecondary, t.mainLine), div({ style: { width: 6 } }), swatch(palette.accent, t.studyLine)]
            : ['↑', disc(8, BLACK), t.blackAhead, div({ style: { width: 6 } }), '↓', disc(8, WHITE), t.whiteAhead],
        )
      : null;
  const grip = div(
    {
      class: 'graph-grip',
      style: { width },
      onPointerDown: (event: Event) => {
        const height = Math.round(app.graphHeight());
        app.graphDrag = { startY: (event as PointerEvent).clientY, height };
        app.graphLive = height;
        event.preventDefault();
      },
    },
    div({ class: 'grip-bar' }),
  );
  return div(
    { class: 'graph' },
    grip,
    card(
      { class: 'graph-card', style: { width } },
      div({ class: 'graph-header' }, div({ class: 'strong' }, t.graphTitle), legend, div({ class: 'grow' }), actions),
      readout,
      div({ class: 'graph-body' }, div({ class: 'graph-row' }, scaleLabels, canvas), axis),
    ),
  );
}

