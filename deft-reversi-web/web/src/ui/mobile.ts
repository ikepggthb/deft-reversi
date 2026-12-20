// スマホ向けの画面。デスクトップ版にはない Web 版だけの組み方で、部品（盤、棋譜、グラフ）は PC 向けと共用する。
//
// 縦向き: 上から 石数と手番、盤、状況の行（高さ固定）、解析中なら局面の評価とグラフ、下端に操作のバー。
// 横向き: 左に盤、右にそれ以外。
// 画面はスクロールさせず、盤の大きさで高さを合わせる。棋譜・メニュー・新規対局は下から出るシートにする。
//
// 対局と解析は同じ画面に置く。解析はいつでも 1 回で入り切りでき、終局したら「この対局を解析」を出す。

import type { Report } from '../engine/protocol';
import { searchable } from '../game/editor';
import { openingName } from '../game/openings';
import { MOVE_TIMES_MS, PRESET_KEYS, presetLevel } from '../game/players';
import { BLACK, PASS, Position, WHITE, moveName, type Side } from '../game/rules';
import { boardSize } from './board';
import { readingText, signed, strengthLabel } from './format';
import { button, div, h, span, type Child } from './h';
import { s } from './i18n';
import { levelChart } from './level-chart';
import { gameStateText, moveNumber, renderGraph } from './panels';
import type { App } from './root';
import { formStrength, type SideForm } from './settings';
import { caption, disc, link, primary, segmented, stepper } from './widgets';

const HEADER = 48;
const STATUS = 36;
const ACTIONS = 52;
/** 解析の 2 行（評価と読み筋）と、グラフの下の全棋譜の解析のリンク（上の余白つき）。 */
const SUMMARY = 36 + 20 + 8 + (8 + 20 + 8);
/** グラフの目盛りと下の余白。 */
const GRAPH_AXIS = 14 + 8;
/** これより低くしか取れないときは、グラフを出さない。 */
const GRAPH_MIN = 36;
const GRAPH_MAX = 140;
const PAD = 8;
const MIN_CELL = 24;

export const isLandscape = () => window.innerWidth > window.innerHeight;

/** 盤とほかの欄（グラフを除く）の高さの合計。 */
const fixedHeight = (app: App) => HEADER + STATUS + ACTIONS + (app.controller.analyzing ? SUMMARY : 0);

/**
 * 盤のマスの大きさ。縦向きは幅いっぱいにし、グラフのためには小さくしない（グラフは残りの高さに収める）。
 * 横向きは高さに収める。
 */
export function mobileCell(app: App): number {
  const width = window.innerWidth;
  const height = window.innerHeight;
  const chrome = boardSize(0);
  const side = isLandscape()
    ? Math.min(height - 2 * PAD, width * 0.55 - 2 * PAD)
    : Math.min(width - 2 * PAD, height - fixedHeight(app) - PAD);
  return Math.max(MIN_CELL, Math.floor((side - chrome) / 8));
}

/** 残りの高さに収まるグラフの高さ。収まらなければ null（出さない）。 */
function graphHeight(app: App, cell: number): number | null {
  const board = isLandscape() ? 0 : boardSize(cell) + PAD;
  const room = window.innerHeight - fixedHeight(app) - board - GRAPH_AXIS;
  return room < GRAPH_MIN ? null : Math.min(room, GRAPH_MAX);
}

// ---- 石数と手番 ----

function playerChip(app: App, side: Side): HTMLElement {
  const t = s();
  const c = app.controller;
  const position = c.history.current();
  const player = c.players[side === BLACK ? 0 : 1];
  const toMove = !position.isTerminal() && position.side === side;
  return div(
    { class: ['m-player', side === WHITE && 'm-player-white', toMove && 'to-move'] },
    div({ class: 'm-player-main' }, disc(16, side), span({ class: 'm-player-count' }, position.count(side))),
    div({ class: 'm-player-name' }, player.kind === 'ai' ? `${t.ai} ${strengthLabel(player.strength)}` : t.human),
  );
}

/** 手番の側に下線を付ける。中央は手数か結果。高さは変えない。 */
function renderHeader(app: App): HTMLElement {
  const position = app.controller.history.current();
  return div(
    { class: 'm-header' },
    playerChip(app, BLACK),
    div({ class: ['m-state', position.isTerminal() && 'finished'] }, gameStateText(app)),
    playerChip(app, WHITE),
  );
}

// ---- 状況の行 ----

/** 読みの深さだけの短い説明（ノード数と速さは AI ログで見る）。 */
const readingOf = (report: Report | null) => (report?.reading ? readingText(report.reading) : null);

/**
 * 状況の行。高さを固定し、いつも何かを出す（出たり消えたりしないように）。
 * 何もないときは手番を出し、要るときだけ次の一手になる操作を右に添える。
 */
function renderStatus(app: App): HTMLElement {
  const t = s();
  const c = app.controller;
  const history = c.history;
  const position = history.current();
  const line = (text: Child, ...actions: Child[]) => div({ class: 'm-status' }, div({ class: 'm-status-text' }, text), actions);
  if (c.engine.state === 'loading' && app.downloadRequest) return line(span({ class: 'muted' }, t.aiNeedsDownload), link(t.download, () => app.startDownload()));
  if (c.engine.state === 'loading') return line(span({ class: 'muted' }, t.aiLoading));
  if (c.engine.state === 'unavailable') return line(span({ class: 'danger' }, `${t.aiFailed}: ${c.engine.error}`));
  const notice = c.notice ?? app.notice;
  if (notice) return line(span({ class: 'notice' }, notice));
  if ((c.hasAi() || c.analyzing) && !searchable(position)) return line(span({ class: 'muted' }, t.tooFewDiscs));
  // AI の番なら、探索が始まる前（石を返す動きの間）も「考え中」のままにする。
  const aiTurn = c.thinking?.color ?? (c.status === 'playing' && c.aiToMove() !== null ? position.side : null);
  if (aiTurn !== null && !c.studying && history.cursor === history.actions.length) {
    const reading = readingOf(c.thinking?.report ?? null);
    return line(
      [span({ class: 'thinking-dot' }), span(null, t.sideThinking(t.colorName(aiTurn))), reading ? span({ class: 'muted' }, reading) : null],
      c.thinking ? link(t.moveNow, () => app.run({ type: 'moveNow' })) : null,
    );
  }
  const batch = c.analyzer.batchProgress();
  if (batch) return line([span({ class: 'thinking-dot' }), `${t.analyzeRecord} ${batch.done} / ${batch.total}`], link(t.stop, () => app.run({ type: 'stopAnalysis' })));
  if (c.studying) return line(span({ class: 'accent' }, t.studying), link(t.backToMain, () => app.run({ type: 'setStudy', on: false })));
  const behind = history.actions.length - history.cursor;
  if (behind > 0)
    return line(
      t.viewingPast(behind),
      link(t.studyHere, () => app.run({ type: 'setStudy', on: true })),
      link(t.latest, () => app.run({ type: 'last' })),
    );
  if (position.isTerminal())
    return line(t.gameOverPrompt, !c.analyzing && c.engine.state === 'ready' ? link(t.analyzeGame, () => analyzeGame(app)) : null);
  if (c.status === 'paused' && c.aiToMove() !== null) return line(span({ class: 'secondary' }, t.paused), link(t.resume, () => app.run({ type: 'resume' })));
  const human = c.players.filter((p) => p.kind === 'human').length === 1;
  return line(span({ class: 'secondary' }, human ? t.yourTurn(t.colorName(position.side)) : t.turnOf(t.colorName(position.side))));
}

/** 解析を入れて、棋譜全体の解析を始める。 */
function analyzeGame(app: App): void {
  if (!app.controller.analyzing) app.run({ type: 'setAnalysis', on: true });
  app.run({ type: 'analyzeRecord', redo: false });
}

// ---- 解析 ----

/**
 * 局面の評価（2 行）とグラフ。候補手ごとの値は盤の上に出ているので、ここでは繰り返さない。
 * 1 行目: 手番側から見た評価値、最善手、読み、1 手ずつの移動。2 行目: 読み筋と完全読み。
 */
function renderAnalysisPane(app: App, width: number, graph: number | null): HTMLElement {
  const t = s();
  const c = app.controller;
  const history = c.history;
  const position = history.current();
  const analyzer = c.analyzer;
  const report = position.isTerminal() ? null : analyzer.report(position);
  const searching = analyzer.isSearching(position);
  let value = report?.score ?? null;
  if (value === null && !position.isTerminal()) {
    const black = analyzer.blackValue(history, history.cursor);
    value = black === null ? null : position.side === BLACK ? black : -black;
  }
  const reading = readingOf(report);
  const best = report?.pv[0] ?? null;
  const tail = report && report.pv.length > 1 ? report.pv.slice(1, 10).join(' ') : null;
  const nav = (glyph: string, label: string, enabled: boolean, onClick: () => void) =>
    button({ class: 'm-nav', disabled: !enabled, 'aria-label': label, title: label, onClick }, glyph);
  const main = div(
    { class: 'm-summary-main' },
    position.isTerminal()
      ? span({ class: 'secondary' }, t.gameFinished)
      : [
          disc(14, position.side),
          span({ class: ['m-value', value === null && 'muted'] }, value === null ? '–' : signed(value)),
          best ? span({ class: 'm-best' }, span({ class: 'muted' }, t.bestShort), span({ class: 'm-best-move' }, best)) : null,
          reading ? span({ class: 'm-reading muted' }, reading) : null,
        ],
    div({ class: 'grow' }),
    nav('‹', t.back, history.cursor > 0, () => app.run({ type: 'step', steps: -1 })),
    nav('›', t.forward, history.canRedo(), () => app.run({ type: 'step', steps: 1 })),
  );
  const canSolve = !position.isTerminal() && !position.mustPass() && !searching;
  const sub = div(
    { class: 'm-summary-line' },
    searching ? [span({ class: 'thinking-dot' }), span(null, t.analyzing)] : null,
    span({ class: 'm-pv' }, tail ?? ''),
    div({ class: 'grow' }),
    searching && !analyzer.batchProgress() ? link(t.stop, () => app.run({ type: 'stopAnalysis' })) : canSolve ? link(t.exactSolve, () => app.run({ type: 'analyzeExact' })) : null,
  );
  // PC ではグラフの見出しにあるボタン。スマホでは見出しを省くので、ここに出す。
  // 全棋譜の解析中は、上の状態の行に進み具合と停止が出るのでリンクは出さない。行は残し、グラフの高さを変えない。
  const analyzed = Array.from({ length: history.actions.length + 1 }, (_, k) => analyzer.blackValue(history, k)).every((v) => v !== null);
  const record = div(
    { class: ['m-summary-line', 'm-analyze-record'] },
    div({ class: 'grow' }),
    analyzer.batchProgress() ? null : link(t.analyzeRecord, () => app.run({ type: 'analyzeRecord', redo: analyzed })),
  );
  return div({ class: 'm-analysis' }, main, sub, graph === null ? null : renderGraph(app, width, graph), record);
}

// ---- 操作のバー ----

/** 下端の 5 つの操作。位置は変えない。棋譜と解析は開いているかを見せる。 */
function renderActions(app: App): HTMLElement {
  const t = s();
  const c = app.controller;
  const finished = c.history.current().isTerminal();
  const action = (label: Child, onClick: () => void, props: { pressed?: boolean; primary?: boolean; disabled?: boolean } = {}) =>
    button(
      {
        class: ['m-action', props.pressed && 'on', props.primary && 'primary'],
        disabled: props.disabled ?? false,
        'aria-pressed': props.pressed === undefined ? undefined : String(props.pressed),
        onClick,
      },
      label,
    );
  return div(
    { class: 'm-actions' },
    action(t.newGame, () => app.openDialog('newGame'), { primary: finished && !c.analyzing }),
    action(t.undo, () => app.run({ type: 'undo' }), { disabled: c.history.cursor === 0 }),
    action(t.recordHeading, () => {
      app.recordOpen = true;
      app.render();
    }),
    action([t.analysis, span({ class: 'm-switch' })], () => app.toggleAnalysis(), { pressed: c.analyzing }),
    action(t.menu, () => {
      app.menuOpen = true;
      app.render();
    }),
  );
}

export function renderMobile(app: App, cell: number): HTMLElement {
  const c = app.controller;
  const landscape = isLandscape();
  const paneWidth = Math.floor((landscape ? window.innerWidth - boardSize(cell) - 2 * PAD - 1 : window.innerWidth) - 2 * PAD);
  const board = div({ class: 'm-board' }, app.renderBoard(cell));
  const side = div(
    { class: 'm-side' },
    renderHeader(app),
    landscape ? null : board,
    renderStatus(app),
    c.analyzing ? renderAnalysisPane(app, paneWidth, graphHeight(app, cell)) : null,
    div({ class: 'grow' }),
    renderActions(app),
  );
  return div({ class: ['mobile', landscape && 'landscape'], key: 'mobile' }, landscape ? board : null, side);
}

// ---- 棋譜 ----

/** 棋譜（下から出るシート）。盤が見えるよう低めにし、手順の移動もここで行う。 */
export function renderMobileRecord(app: App): HTMLElement {
  const t = s();
  const history = app.controller.history;
  const close = () => {
    app.recordOpen = false;
    app.render();
  };
  const nav = (glyph: string, label: string, enabled: boolean, onClick: () => void) =>
    button({ class: 'm-nav', disabled: !enabled, 'aria-label': label, title: label, onClick }, glyph);
  const initial = history.position(0).toString() === Position.initial().toString();
  const opening = initial ? openingName(history.actions.slice(0, history.cursor)) : null;
  return div(
    { class: ['sheet-backdrop', 'light'], key: 'record', onPointerDown: (e: Event) => e.target === e.currentTarget && close() },
    div(
      { class: ['sheet', 'm-record'], role: 'dialog', 'aria-label': t.recordHeading },
      div({ class: 'sheet-handle' }),
      div(
        { class: 'm-record-header' },
        span({ class: 'strong' }, t.recordHeading),
        opening ? span({ class: 'm-opening' }, opening) : null,
        div({ class: 'grow' }),
        link(app.recordCopied ? t.recordCopied : t.copy, () => app.copyRecord()),
        button({ class: 'dialog-close', onClick: close, 'aria-label': 'close' }, '×'),
      ),
      div(
        { class: 'm-record-nav' },
        nav('⇤', t.first, history.cursor > 0, () => app.run({ type: 'first' })),
        nav('‹', t.back, history.cursor > 0, () => app.run({ type: 'step', steps: -1 })),
        nav('›', t.forward, history.canRedo(), () => app.run({ type: 'step', steps: 1 })),
        nav('⇥', t.latest, history.canRedo(), () => app.run({ type: 'last' })),
      ),
      renderMoveList(app),
    ),
  );
}

/**
 * 手順の縦の一覧。1 行が 1 手で、押すとその手を打った後の局面に移る。先頭は開始局面。
 * 解析中は、打った後の評価値（黒から見た石差）と、悪手の損失を添える。
 */
function renderMoveList(app: App): HTMLElement {
  const t = s();
  const c = app.controller;
  const history = c.history;
  const threshold = app.settings.analysis.lossThreshold;
  const current = history.cursor;
  const row = (index: number, cells: Child[]) =>
    button(
      { class: ['m-move', index === current && 'current'], onClick: () => app.run({ type: 'goTo', index }), ref: index === current ? keepVisible : undefined },
      cells,
    );
  const rows = [row(0, [span({ class: 'm-move-number' }), span({ class: 'm-move-name muted' }, t.startLabel)])];
  history.actions.forEach((move, i) => {
    const before = history.position(i);
    const value = c.analyzing ? c.analyzer.blackValue(history, i + 1) : null;
    const loss = c.analyzing ? c.analyzer.loss(history, i) : null;
    rows.push(
      row(i + 1, [
        span({ class: 'm-move-number' }, move === PASS ? '' : moveNumber(before)),
        disc(10, before.side),
        span({ class: ['m-move-name', move === PASS && 'muted'] }, move === PASS ? t.pass : moveName(move)),
        div({ class: 'grow' }),
        loss !== null && loss >= threshold ? span({ class: 'm-move-loss' }, `−${loss}`) : null,
        value !== null ? span({ class: 'm-move-value' }, signed(value)) : null,
      ]),
    );
  });
  return div({ class: 'm-moves' }, rows);
}

/** 今の手が一覧の中に見えるよう、一覧をスクロールする。 */
function keepVisible(element: Element): void {
  const list = element.parentElement;
  if (!(element instanceof HTMLElement) || !list) return;
  const top = element.offsetTop - list.offsetTop;
  if (top < list.scrollTop) list.scrollTop = top;
  else if (top + element.offsetHeight > list.scrollTop + list.clientHeight) list.scrollTop = top + element.offsetHeight - list.clientHeight;
}

// ---- メニュー ----

/** メニュー（下から出るシート）。 */
export function renderMobileMenu(app: App): HTMLElement {
  const t = s();
  const c = app.controller;
  const close = () => {
    app.menuOpen = false;
    app.render();
  };
  const then = (action: () => void) => () => {
    app.menuOpen = false;
    action();
    app.render();
  };
  const item = (label: string, action: () => void, on: boolean | null = null) =>
    button(
      { class: ['sheet-item', on === true && 'on'], onClick: then(action) },
      span({ class: 'grow' }, label),
      on === null ? null : span({ class: 'sheet-state' }, on ? 'ON' : 'OFF'),
    );
  const group = (title: string, ...items: (HTMLElement | null)[]) => div({ class: 'sheet-group' }, div({ class: 'sheet-title' }, title), items);
  return div(
    { class: 'sheet-backdrop', key: 'menu', onPointerDown: (e: Event) => e.target === e.currentTarget && close() },
    div(
      { class: 'sheet', role: 'menu' },
      div({ class: 'sheet-handle' }),
      group(
        t.gameGroup,
        item(t.study, () => app.run({ type: 'setStudy', on: !c.studying }), c.studying),
        c.analyzing ? item(t.analyzeRecord, () => app.run({ type: 'analyzeRecord', redo: false })) : null,
        item(t.editPosition, () => app.openEditor()),
        item(t.aiLog, () => app.openDialog('aiLog')),
      ),
      group(
        t.fileMenu,
        item(t.games, () => app.openDialog('games')),
        item(t.copyRecord, () => app.copyRecord()),
        item(t.enterRecord, () => app.enterRecord()),
        item(t.open, () => app.openFile()),
        item(t.export, () => app.exportFile()),
      ),
      group(
        t.viewGroup,
        item(t.turnBoard, () => app.update((st) => (st.boardView = { ...st.boardView, turns: (st.boardView.turns + 1) % 4 }))),
        item(t.mirrorBoard, () => app.update((st) => (st.boardView = { ...st.boardView, mirrored: !st.boardView.mirrored }))),
        item(t.settings, () => app.openDialog('settings')),
      ),
    ),
  );
}

// ---- 新規対局 ----

/**
 * 新規対局（スマホ向け）。盤の上の並び（左が黒、右が白）と同じ向きで、黒と白それぞれを「人間／AI」から選ぶ。
 * AI にした側だけ、その下に強さを出す。先後の入れ替えは真ん中の ⇄。
 * 決めた内容は対局開始ボタンの上に 1 行で読み返せるようにする。設定は PC 向けと同じ形で持つ。
 */
export function renderMobileNewGame(app: App): HTMLElement {
  const t = s();
  const form = app.settings.newGame;
  const current = app.controller.history.current();
  const swap = () => app.update((st) => (st.newGame.sides = [st.newGame.sides[1], st.newGame.sides[0]]));
  const sideCard = (side: Side) => {
    const i = side === BLACK ? 0 : 1;
    const f = form.sides[i];
    const set = (ai: boolean) => app.update((st) => (st.newGame.sides[i].ai = ai));
    return div(
      { class: 'm-side-card' },
      div({ class: 'm-side-title' }, disc(18, side), span({ class: 'strong' }, t.colorName(side)), caption(side === BLACK ? t.firstPlayer : t.secondPlayer)),
      segmented(
        [
          { label: t.human, on: !f.ai, onClick: () => set(false) },
          { label: t.ai, on: f.ai, onClick: () => set(true) },
        ],
        { class: 'm-wide' },
      ),
    );
  };
  const who = (side: Side) => {
    const f = form.sides[side === BLACK ? 0 : 1];
    return f.ai ? `${t.ai} ${strengthLabel(formStrength(f))}` : t.human;
  };
  const aiSides = ([BLACK, WHITE] as Side[]).filter((side) => form.sides[side === BLACK ? 0 : 1].ai);
  const fromCurrentAvailable = current.toString() !== Position.initial().toString();
  const startFrom = form.fromCurrent && fromCurrentAvailable ? t.currentPosition(moveNumber(current)) : t.initialPosition;
  return div(
    { class: ['dialog', 'm-dialog'], role: 'dialog', 'aria-modal': 'true' },
    div({ class: 'dialog-header' }, h('h2', null, t.newGame), button({ class: 'dialog-close', onClick: () => app.closeDialog(), 'aria-label': 'close' }, '×')),
    div(
      { class: 'dialog-body' },
      div({ class: 'm-sides' }, sideCard(BLACK), button({ class: 'm-swap', onClick: swap, 'aria-label': t.swap, title: t.swap }, '⇄'), sideCard(WHITE)),
      aiSides.map((side) =>
        div(
          { class: 'm-form-section' },
          div({ class: 'm-form-label' }, aiSides.length > 1 ? span({ class: 'm-color' }, disc(14, side), t.strengthOf(t.colorName(side))) : t.aiStrength),
          strengthPicker(app, side),
        ),
      ),
      // 開始局面は普段は初期配置なので、今の局面から始める切り替えを 1 行だけ置く（初期配置のときは出さない）。
      fromCurrentAvailable
        ? button(
            { class: ['m-check', form.fromCurrent && 'on'], role: 'switch', 'aria-checked': String(form.fromCurrent), onClick: () => app.update((st) => (st.newGame.fromCurrent = !st.newGame.fromCurrent)) },
            span({ class: 'm-check-box' }),
            t.startFromCurrent(moveNumber(current)),
          )
        : null,
    ),
    div(
      { class: 'm-dialog-footer' },
      div({ class: 'm-matchup' }, disc(12, BLACK), who(BLACK), span({ class: 'muted' }, 'vs'), disc(12, WHITE), who(WHITE), span({ class: 'muted' }, `· ${startFrom}`)),
      primary(t.startGame, () => app.startNewGame()),
    ),
  );
}

/**
 * AI の強さ。5 段のプリセットを弱い順に 1 列に並べ、選んだ段の読み方を下に 1 行で添える。
 * マニュアルは段の外の「細かく設定」に分け、入れたときだけレベルか 1 手の時間を出す。
 */
function strengthPicker(app: App, side: Side): HTMLElement {
  const t = s();
  const i = side === BLACK ? 0 : 1;
  const form = app.settings.newGame.sides[i];
  const set = (change: (f: SideForm) => void) => app.update((st) => change(st.newGame.sides[i]));
  const manual = form.choice.kind === 'manual';
  const scale = segmented(
    PRESET_KEYS.map((key) => ({
      label: t.preset(key),
      on: form.choice.kind === 'preset' && form.choice.preset === key,
      onClick: () => set((f) => (f.choice = { kind: 'preset', preset: key })),
    })),
    { class: ['m-wide', 'm-scale', manual && 'off'].filter(Boolean).join(' ') },
  );
  /** マニュアルをやめるときは、レベルが同じか下で最も近いプリセットに戻す。 */
  const nearest = () => [...PRESET_KEYS].reverse().find((key) => presetLevel(key) <= form.level) ?? PRESET_KEYS[0];
  const manualSwitch = button(
    {
      class: ['m-check', manual && 'on'],
      role: 'switch',
      'aria-checked': String(manual),
      onClick: () => set((f) => (f.choice = manual ? { kind: 'preset', preset: nearest() } : { kind: 'manual' })),
    },
    span({ class: 'm-check-box' }),
    t.manualSetting,
  );
  const chips = div(
    { class: 'm-strength' },
    scale,
    manual ? null : div({ class: 'm-level-note' }, levelNote(app, presetLevel(form.choice.kind === 'preset' ? form.choice.preset : 'intermediate'))),
    manualSwitch,
  );
  if (!manual) return chips;
  chips.append(manualControls(app, side));
  return chips;
}

function manualControls(app: App, side: Side): HTMLElement {
  const t = s();
  const i = side === BLACK ? 0 : 1;
  const form = app.settings.newGame.sides[i];
  const set = (change: (f: SideForm) => void) => app.update((st) => change(st.newGame.sides[i]));
  const bump = (delta: number) => set((f) => (f.level = Math.max(1, Math.min(60, f.level + delta))));
  const mode = segmented([
    { label: t.byLevel, on: form.mode === 'level', onClick: () => set((f) => (f.mode = 'level')) },
    { label: t.byTime, on: form.mode === 'time', onClick: () => set((f) => (f.mode = 'time')) },
  ]);
  const value =
    form.mode === 'level'
      ? div(
          { class: 'm-manual-level' },
          div({ class: 'm-manual-row' }, stepper(`Lv ${form.level}`, () => bump(-1), () => bump(1)), link('−5', () => bump(-5)), link('+5', () => bump(5))),
          levelChart(app.levels?.[form.level - 1], window.innerWidth - 64),
        )
      : segmented(MOVE_TIMES_MS.map((ms, k) => ({ label: t.seconds(ms / 1000), on: form.time === k, onClick: () => set((f) => (f.time = k)) })), { class: 'm-wide' });
  return div({ class: 'm-manual' }, mode, value);
}

/** レベルの読み方の要約（例: Lv 3 · 3手読み · 空き 9 から完全読み）。読み方の表がまだ無ければレベルだけ。 */
function levelNote(app: App, level: number): string {
  const t = s();
  const phases = app.levels?.[level - 1];
  const parts = [`Lv ${level}`];
  if (phases && phases.length > 0) {
    parts.push(readingText(phases[0].reading));
    const exact = phases.find((p) => p.reading.depth === null && p.reading.selectivity === 100);
    if (exact && exact !== phases[0]) parts.push(t.exactFrom(exact.from));
  }
  return parts.join(' · ');
}
