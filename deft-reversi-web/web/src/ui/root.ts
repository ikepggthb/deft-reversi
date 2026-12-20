// 画面全体。デスクトップ版の ui/root.rs に当たる。
//
// 状態（設定、Controller、ダイアログ、局面編集、アニメーションなど）を持ち、操作を Controller に渡して、
// 返ってきた Effect をエンジン・効果音・アニメーションに振り分ける。画面は状態が変わるたびに描き直す。

import { Controller, type Command } from '../app/controller';
import { APP_VERSION, MODEL_NAME } from '../config';
import type { Effect } from '../app/effects';
import type { EngineInfo, LevelPhase, LoadPhase } from '../engine/protocol';
import { EngineService, type EngineEvent } from '../engine/service';
import { EditorDraft, type Pen } from '../game/editor';
import { transcript } from '../game/history';
import { buildRecord, isLoadError, loadErrorText, newGameInfo, parseRecord, recordJson, type RecordV1 } from '../game/record';
import { PASS, Position, type Side } from '../game/rules';
import { FlipAnimation } from './animation';
import { boardSize, drawBoard, squareAtPoint, type Candidate } from './board';
import { renderDialog, renderFileMenu, type Dialog } from './dialogs';
import { editorKeys, renderEditorBar, renderEditorBoard, renderEditorTools } from './editor';
import { div, h, morph, span, type Child } from './h';
import { s, setLang } from './i18n';
import { renderLoading } from './loading';
import { mobileCell, renderMobile, renderMobileMenu, renderMobileNewGame, renderMobileRecord } from './mobile';
import { GRAPH_CHROME, GRAPH_GRIP, renderAi, renderGraph, renderRecord } from './panels';
import { play } from './sound';
import { flushGame, newestGame, saveGame } from './storage';
import { GRAPH_HEIGHT_MIN, formPlayer, loadSettings, placeOf, saveSettings, squareAt, type Settings } from './settings';
import { applyTheme, colors } from './theme';
import { disc, link, plainButton } from './widgets';

const PASS_NOTICE_MS = 600;
const LEFT_WIDTH = 210;
const RIGHT_WIDTH = 240;
const GAP = 28;
const TOOLBAR_HEIGHT = 36;
/** 盤以外に縦に使う高さ（ツールバー、上下の余白、座標、ナビゲーション）。 */
const BOARD_CHROME = TOOLBAR_HEIGHT + 32 + 18 + 56;
const MIN_CELL = 28;
/** 狭い画面で、盤のほかに縦に要る分（ツールバー、上下の余白、座標）。 */
const NARROW_BOARD_CHROME = TOOLBAR_HEIGHT + 2 * 12 + 18;
/** これより狭い画面では、左右の列を盤の下に並べる。 */
const NARROW = 860;
/** これより低い画面（横向きのスマホなど）も、幅が狭いときと同じ組み方にする。 */
const SHORT = 520;


export interface EditorState {
  draft: EditorDraft;
  pen: Pen;
  painting: Pen | null;
  wasAnalyzing: boolean;
  notice: string | null;
}

export class App {
  settings: Settings = loadSettings();
  readonly controller = new Controller();
  readonly engine: EngineService;
  engineInfo: EngineInfo | null = null;
  levels: LevelPhase[][] | null = null;
  load: LoadPhase | null = { phase: 'wasm' };
  loadError: string | null = null;
  /** 評価関数をダウンロードしてよいかを尋ねているとき、その大きさ（不明なら bytes は null）。 */
  downloadRequest: { bytes: number | null } | null = null;
  /** 読み込み画面を閉じたか（読み込みに失敗して AI なしで続けるときも閉じる）。 */
  loadingDismissed = false;
  dialog: Dialog | null = null;
  menuOpen = false;
  /** スマホ向けの画面で、棋譜のシートを開いているか。 */
  recordOpen = false;
  notice: string | null = null;
  editor: EditorState | null = null;
  animation: FlipAnimation | null = null;
  private animationByAi = false;
  private heldMove: EngineEvent | null = null;
  graphHover: number | null = null;
  graphDrag: { startY: number; height: number } | null = null;
  graphLive: number | null = null;
  passNotice: { side: Side; at: number } | null = null;
  recordCopied = false;
  private copiedTimer = 0;
  boardCursor = 19; // d3
  boardFocused = false;
  hover: number | null = null;
  private savedRevision = 0;
  private frame = 0;
  private readonly root: HTMLElement;
  private readonly media = window.matchMedia('(prefers-color-scheme: dark)');
  /** 対局一覧ダイアログなどの一時的な状態。 */
  readonly dialogState: Record<string, unknown> = {};

  constructor(root: HTMLElement, modelUrl: string) {
    this.root = root;
    setLang(this.settings.lang);
    this.applyTheme();
    this.media.addEventListener('change', () => this.applyTheme());
    this.controller.apply({ type: 'setAnalysisSettings', settings: this.settings.analysis });
    this.engine = new EngineService(modelUrl, this.settings.ttMib, this.settings.threads, (event) => this.onEngine(event));
    this.restore();
    document.addEventListener('keydown', (event) => this.onKey(event));
    document.addEventListener('paste', (event) => this.onPaste(event));
    window.addEventListener('resize', () => this.render());
    window.addEventListener('pointermove', (event) => this.onPointerMove(event));
    window.addEventListener('pointerup', () => this.onPointerUp());
    window.addEventListener('pagehide', () => flushGame());
    document.addEventListener('visibilitychange', () => {
      if (document.visibilityState === 'hidden') flushGame();
    });
    this.render();
  }

  /** 前回の対局を続きから始める（起動直後にまだ何も操作していないときだけ）。 */
  private restore(): void {
    const newest = newestGame();
    if (newest && this.controller.revision === 0) {
      this.dispatch(this.controller.apply({ type: 'load', game: newest.loaded }));
      this.savedRevision = this.controller.revision;
    }
  }

  applyTheme(): void {
    const dark = this.settings.theme === 'system' ? this.media.matches : this.settings.theme === 'dark';
    applyTheme(dark ? 'dark' : 'light');
    this.render();
  }

  /** 設定を変えて描き直す。 */
  update(change: (settings: Settings) => void): void {
    const before = this.settings.lang;
    change(this.settings);
    if (this.settings.lang !== before) setLang(this.settings.lang);
    this.render();
  }

  /** 操作を Controller に渡す。局面編集中は受け付けない。 */
  run(command: Command): void {
    if (this.editor) return;
    this.notice = null;
    this.animation = null;
    this.passNotice = null;
    this.dispatch(this.controller.apply(command));
    this.render();
  }

  private onEngine(event: EngineEvent): void {
    switch (event.type) {
      case 'loading':
        this.load = event.load;
        break;
      case 'confirmDownload':
        this.downloadRequest = { bytes: event.bytes };
        break;
      case 'ready':
        this.load = null;
        this.engineInfo = event.info;
        this.levels = event.levels;
        console.info(`[startup] engine ready (TT ${event.info.ttMib} MiB, ${event.info.threads} threads) in ${Math.round(event.initMs)} ms`);
        break;
      case 'reconfigured':
        this.engineInfo = event.info;
        break;
      case 'loadFailed':
        this.loadError = event.error;
        break;
    }
    // 人間が打った石が返り終わるまで、AI の着手は盤に出さない。
    if (this.animation && !this.animationByAi && this.controller.isAiMove(event)) {
      this.heldMove = event;
      return;
    }
    this.dispatch(this.controller.onEngine(event));
    this.render();
  }

  dispatch(effects: Effect[]): void {
    for (const effect of effects) {
      switch (effect.type) {
        case 'start':
          this.engine.start(effect.job);
          break;
        case 'cancel':
          this.engine.cancel();
          break;
        case 'moveNow':
          this.engine.moveNow();
          break;
        case 'clearTt':
          this.engine.clearTt();
          break;
        case 'reconfigure':
          this.engine.reconfigure(effect.ttMib, effect.threads);
          break;
        case 'sound': {
          if (this.settings.sound && this.settings.volume > 0) play(effect.sound, this.settings.volume / 100);
          this.startAnimation();
          const history = this.controller.history;
          if (effect.sound === 'pass' && this.controller.players.some((p) => p.kind === 'human') && history.cursor > 0) {
            const notice = { side: history.position(history.cursor - 1).side, at: performance.now() };
            this.passNotice = notice;
            window.setTimeout(() => {
              if (this.passNotice === notice) {
                this.passNotice = null;
                this.render();
              }
            }, PASS_NOTICE_MS);
          }
          break;
        }
      }
    }
  }

  private startAnimation(): void {
    const scale = this.settings.animation === 'normal' ? 1 : this.settings.animation === 'short' ? 0.5 : 0;
    const history = this.controller.history;
    let index = -1;
    for (let i = history.cursor - 1; i >= 0; i--) {
      if (history.actions[i] !== PASS) {
        index = i;
        break;
      }
    }
    this.animation = index >= 0 ? FlipAnimation.create(history.position(index), history.actions[index], scale) : null;
    const players = this.controller.players;
    this.animationByAi = index >= 0 && players[history.position(index).side === 1 ? 0 : 1].kind === 'ai';
  }

  toggleAnalysis(): void {
    this.run({ type: 'setAnalysis', on: !this.controller.analyzing });
  }

  openDialog(dialog: Dialog): void {
    if (this.editor) return;
    for (const key of Object.keys(this.dialogState)) delete this.dialogState[key];
    this.menuOpen = false;
    this.dialog = dialog;
    this.render();
  }

  closeDialog(): void {
    this.dialog = null;
    this.render();
  }

  /** 新規対局ダイアログの内容で対局を始める。 */
  startNewGame(): void {
    const form = this.settings.newGame;
    const start = form.fromCurrent ? this.controller.history.current() : Position.initial();
    this.dialog = null;
    this.run({ type: 'newGame', game: { players: [formPlayer(form.sides[0]), formPlayer(form.sides[1])], start } });
  }

  // ---- 局面編集 ----

  openEditor(): void {
    if (this.editor) return;
    const wasAnalyzing = this.controller.analyzing;
    if (wasAnalyzing) this.run({ type: 'setAnalysis', on: false });
    this.run({ type: 'pause' });
    this.menuOpen = false;
    this.dialog = null;
    this.editor = { draft: EditorDraft.from(this.controller.history.current()), pen: 'black', painting: null, wasAnalyzing, notice: null };
    this.render();
  }

  cancelEditor(): void {
    const editor = this.editor;
    this.editor = null;
    if (editor?.wasAnalyzing) this.run({ type: 'setAnalysis', on: true });
    this.render();
  }

  startFromDraft(): void {
    const editor = this.editor;
    if (!editor) return;
    this.editor = null;
    const form = this.settings.newGame;
    this.run({ type: 'newGame', game: { players: [formPlayer(form.sides[0]), formPlayer(form.sides[1])], start: editor.draft.position() } });
  }

  edit(change: (editor: EditorState) => void): void {
    if (!this.editor) return;
    this.editor.notice = null;
    change(this.editor);
    this.render();
  }

  // ---- ファイル ----

  record(): RecordV1 {
    const c = this.controller;
    return buildRecord(c.game, c.players, c.gameRecord, { version: APP_VERSION, model: MODEL_NAME });
  }

  copyRecord(): void {
    this.menuOpen = false;
    const text = transcript(this.controller.history.actions);
    void navigator.clipboard?.writeText(text).catch(() => undefined);
    this.recordCopied = true;
    clearTimeout(this.copiedTimer);
    this.copiedTimer = window.setTimeout(() => {
      this.recordCopied = false;
      this.render();
    }, 1500);
    this.render();
  }

  /** 棋譜入力ダイアログを開く。text があれば最初から入れておく。 */
  enterRecord(text = ''): void {
    this.openDialog('enterRecord');
    this.dialogState.record = text;
    this.render();
  }

  openFile(): void {
    this.menuOpen = false;
    const input = h('input', { type: 'file', accept: '.dreversi,application/json' }) as HTMLInputElement;
    input.addEventListener('change', async () => {
      const file = input.files?.[0];
      if (!file) return;
      const text = await file.text().catch((error: unknown) => {
        this.notice = s().loadFailed(String(error));
        return null;
      });
      if (text === null) return this.render();
      const parsed = parseRecord(text);
      if (isLoadError(parsed)) {
        this.notice = s().loadFailed(loadErrorText(parsed));
        return this.render();
      }
      // 外から読んだ棋譜は、新しい対局 ID を付けた写しとして開く。
      this.dialog = null;
      this.run({ type: 'load', game: { ...parsed.loaded, game: { ...parsed.loaded.game, id: newGameInfo().id } } });
    });
    input.click();
    this.render();
  }

  exportFile(): void {
    this.menuOpen = false;
    const record = this.record();
    const name = `deft-reversi-${record.created_at.slice(0, 10) || 'game'}-${record.game_id}.dreversi`;
    const url = URL.createObjectURL(new Blob([recordJson(record)], { type: 'application/json' }));
    const a = h('a', { href: url, download: name }) as HTMLAnchorElement;
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 10_000);
    this.render();
  }

  private persist(): void {
    const revision = this.controller.revision;
    if (revision !== this.savedRevision) {
      this.savedRevision = revision;
      saveGame(this.record(), (id, error) => {
        if (id === this.controller.game.id) {
          this.notice = s().saveFailed(error);
          this.render();
        }
      });
    }
    saveSettings(this.settings);
  }

  // ---- 入力 ----

  private onKey(event: KeyboardEvent): void {
    const target = event.target as HTMLElement | null;
    const typing = !!target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.isContentEditable);
    const ctrl = event.ctrlKey || event.metaKey;
    const key = event.key;
    if (!this.loadingDismissed && this.loadingVisible()) return;
    if (this.dialog) {
      if (key === 'Escape') {
        event.preventDefault();
        this.closeDialog();
      } else if (key === 'Enter' && !event.shiftKey && !(typing && target?.tagName === 'TEXTAREA' && this.dialog !== 'enterRecord')) {
        if (target?.tagName === 'BUTTON') return;
        event.preventDefault();
        if (this.dialog === 'newGame') this.startNewGame();
        else if (this.dialog === 'enterRecord') (this.dialogState.confirm as (() => void) | undefined)?.();
        else this.closeDialog();
      }
      return;
    }
    if ((this.menuOpen || this.recordOpen) && key === 'Escape') {
      this.menuOpen = false;
      this.recordOpen = false;
      this.render();
      return;
    }
    if (this.editor) {
      if (editorKeys(this, event)) event.preventDefault();
      return;
    }
    if (typing) return;
    if (this.boardFocused) {
      const [x, y] = placeOf(this.settings.boardView, this.boardCursor);
      const move = (dx: number, dy: number) => {
        this.boardCursor = squareAt(this.settings.boardView, Math.max(0, Math.min(7, x + dx)), Math.max(0, Math.min(7, y + dy)));
        this.render();
      };
      const handled = (() => {
        if (ctrl) return false;
        switch (key) {
          case 'ArrowLeft':
            return move(-1, 0), true;
          case 'ArrowRight':
            return move(1, 0), true;
          case 'ArrowUp':
            return move(0, -1), true;
          case 'ArrowDown':
            return move(0, 1), true;
          case 'Enter':
          case ' ':
            return this.run({ type: 'play', square: this.boardCursor }), true;
          case 'Escape':
          case 'Tab':
            return (document.activeElement as HTMLElement | null)?.blur(), true;
        }
        return false;
      })();
      if (handled) {
        event.preventDefault();
        return;
      }
    }
    const lower = key.length === 1 ? key.toLowerCase() : key;
    const command = ((): (() => void) | null => {
      if (ctrl && event.shiftKey && lower === 's') return () => this.exportFile();
      if (ctrl && event.shiftKey && lower === 'z') return () => this.run({ type: 'redo' });
      if (ctrl && lower === 'n') return () => this.openDialog('newGame');
      if (ctrl && lower === 'o') return () => this.openFile();
      if (ctrl && lower === 'c') return window.getSelection()?.toString() ? null : () => this.copyRecord();
      if (ctrl && lower === 'z') return () => this.run({ type: 'undo' });
      if (ctrl && lower === 'y') return () => this.run({ type: 'redo' });
      if (ctrl && key === 'Enter') return () => this.run({ type: 'moveNow' });
      if (ctrl || event.altKey) return null;
      switch (key) {
        case 'ArrowLeft':
          return () => this.run({ type: 'step', steps: -1 });
        case 'ArrowRight':
          return () => this.run({ type: 'step', steps: 1 });
        case 'Home':
          return () => this.run({ type: 'first' });
        case 'End':
          return () => this.run({ type: 'last' });
        case ' ':
          return () => this.run({ type: this.controller.status === 'playing' ? 'pause' : 'resume' });
        case 'F2':
          return () => this.toggleAnalysis();
        case 'F3':
          return () => this.openEditor();
        case 'Tab':
          return event.shiftKey ? null : () => this.root.querySelector<HTMLElement>('.board-canvas')?.focus();
      }
      return null;
    })();
    if (command) {
      event.preventDefault();
      command();
    }
  }

  private onPaste(event: ClipboardEvent): void {
    const target = event.target as HTMLElement | null;
    if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA')) return;
    if (this.dialog || this.editor || this.loadingVisible()) return;
    const text = event.clipboardData?.getData('text/plain') ?? '';
    event.preventDefault();
    this.enterRecord(text);
  }

  private onPointerMove(event: PointerEvent): void {
    if (this.graphDrag) {
      const grown = this.graphDrag.startY - event.clientY;
      this.graphLive = Math.round(Math.max(GRAPH_HEIGHT_MIN, Math.min(this.graphMost(), this.graphDrag.height + grown)));
      this.render();
    }
  }

  private onPointerUp(): void {
    if (this.graphDrag) {
      this.graphDrag = null;
      if (this.graphLive !== null) this.settings.graphHeight = this.graphLive;
      this.graphLive = null;
      this.render();
    }
    if (this.editor?.painting) this.edit((e) => (e.painting = null));
  }

  // ---- 寸法 ----

  narrow(): boolean {
    return window.innerWidth < NARROW || window.innerHeight < SHORT;
  }

  graphHeight(): number {
    const height = this.graphLive ?? this.settings.graphHeight;
    return Math.max(GRAPH_HEIGHT_MIN, Math.min(height, this.graphMost()));
  }

  private graphMost(): number {
    const board = 8 * MIN_CELL + 11;
    return Math.min(400, window.innerHeight - BOARD_CHROME - GRAPH_CHROME - GRAPH_GRIP - board);
  }

  /** マスの大きさ。左右の列、余白、座標、ナビゲーション、グラフの分を差し引いて決める。 */
  cellSize(graph: number | null): number {
    const narrow = this.narrow();
    const width = narrow ? window.innerWidth - 24 - 18 : window.innerWidth - LEFT_WIDTH - RIGHT_WIDTH - 2 * GAP - 40 - 18;
    const graphSpace = graph === null ? 0 : graph + GRAPH_CHROME + GRAPH_GRIP;
    // 狭い画面は縦にスクロールできるので、盤が画面の高さに収まることだけを求める（横向きのスマホ）。
    const height = narrow ? window.innerHeight - NARROW_BOARD_CHROME : window.innerHeight - BOARD_CHROME - graphSpace;
    const side = Math.min(width, height, narrow ? 560 : Number.POSITIVE_INFINITY) - 7 - 4;
    return Math.max(MIN_CELL, Math.floor(side / 8));
  }

  loadingVisible(): boolean {
    return !this.loadingDismissed && (this.load !== null || this.loadError !== null);
  }

  // ---- 描画 ----

  /** 次のフレームで描き直す。 */
  render(): void {
    if (this.frame) return;
    this.frame = requestAnimationFrame(() => {
      this.frame = 0;
      this.draw();
    });
  }

  private draw(): void {
    if (this.animation?.done()) this.animation = null;
    if (!this.animation && this.heldMove) {
      const event = this.heldMove;
      this.heldMove = null;
      this.dispatch(this.controller.onEngine(event));
    }
    this.persist();
    const narrow = this.narrow();
    const mobile = narrow && !this.editor;
    const overlays = (menu: Child) => [
      this.passNotice ? this.renderPassNotice(this.passNotice.side) : null,
      this.menuOpen ? menu : null,
      this.dialog ? div({ class: 'overlay', key: 'overlay', onPointerDown: (e: Event) => e.target === e.currentTarget && this.closeDialog() }, mobile && this.dialog === 'newGame' ? renderMobileNewGame(this) : renderDialog(this, this.dialog)) : null,
      this.loadingVisible() ? renderLoading(this) : null,
    ];
    if (mobile) {
      morph(this.root, renderMobile(this, mobileCell(this)), this.recordOpen ? renderMobileRecord(this) : null, overlays(this.menuOpen ? renderMobileMenu(this) : null));
      if (this.animation) this.render();
      return;
    }
    const graph = this.controller.analyzing && !this.editor ? this.graphHeight() : null;
    const cell = this.cellSize(graph);
    const left = this.editor ? renderEditorTools(this) : renderRecord(this);
    const center = this.editor
      ? div({ class: 'center' }, renderEditorBoard(this, cell))
      : div(
          { class: 'center' },
          this.renderBoard(cell),
          this.renderNavigation(cell),
          this.controller.analyzing ? renderGraph(this, boardSize(cell)) : null,
        );
    const right = this.editor ? div({ class: 'right' }) : renderAi(this);
    morph(
      this.root,
      div(
        { class: ['workspace', narrow && 'narrow'], key: 'workspace' },
        this.editor ? div({ class: 'toolbar' }, renderEditorBar(this)) : this.renderToolbar(),
        div({ class: 'main' }, narrow ? [center, left, right] : [div({ class: 'left', style: { width: LEFT_WIDTH } }, left), center, div({ class: 'right', style: { width: RIGHT_WIDTH } }, right)]),
      ),
      overlays(this.menuOpen ? renderFileMenu(this) : null),
    );
    if (this.animation) this.render();
  }

  private renderToolbar(): HTMLElement {
    const t = s();
    const c = this.controller;
    return div(
      { class: 'toolbar' },
      link(t.fileMenu, () => {
        this.menuOpen = !this.menuOpen;
        this.render();
      }, { class: 'file-menu-button' }),
      link(t.newGame, () => this.openDialog('newGame')),
      link(t.editPosition, () => this.openEditor()),
      link(t.analysis, () => this.toggleAnalysis(), { class: { on: c.analyzing } }),
      link(t.study, () => this.run({ type: 'setStudy', on: !c.studying }), { class: { on: c.studying } }),
      div({ class: 'spacer' }),
      link(t.turnBoard, () => this.update((st) => (st.boardView = { ...st.boardView, turns: (st.boardView.turns + 1) % 4 }))),
      link(t.mirrorBoard, () => this.update((st) => (st.boardView = { ...st.boardView, mirrored: !st.boardView.mirrored }))),
      link(t.aiLog, () => this.openDialog('aiLog')),
      link(t.settings, () => this.openDialog('settings')),
    );
  }

  renderBoard(cell: number): HTMLElement {
    const c = this.controller;
    const history = c.history;
    const position = history.current();
    const aiToMove = c.aiToMove() !== null;
    const playable = !aiToMove || c.status === 'paused';
    const aiMoving = aiToMove && c.status === 'playing';
    let candidates: Map<number, Candidate> | null = null;
    if (c.analyzing && !aiMoving) {
      candidates = new Map();
      for (const m of c.analyzer.moves(position)) if (m.value) candidates.set(m.move, { score: m.value.score, reading: m.value.reading });
    }
    const size = boardSize(cell);
    const view = this.settings.boardView;
    const toSquare = (event: PointerEvent) => {
      const rect = (event.currentTarget as HTMLElement).getBoundingClientRect();
      return squareAtPoint(view, cell, event.clientX - rect.left, event.clientY - rect.top);
    };
    return h('canvas', {
      class: 'board-canvas',
      key: 'board',
      tabindex: 0,
      role: 'grid',
      'aria-label': 'board',
      style: { width: size, height: size },
      onPointerMove: (event: Event) => {
        const square = toSquare(event as PointerEvent);
        if (square !== this.hover) {
          this.hover = square;
          const legal = square !== null && playable && position.at(square) === 0 && position.legalMoves().includes(square);
          (event.currentTarget as HTMLElement).style.cursor = legal ? 'pointer' : 'default';
          this.render();
        }
      },
      onPointerLeave: () => {
        this.hover = null;
        this.render();
      },
      onPointerDown: (event: Event) => {
        const pointer = event as PointerEvent;
        if (pointer.button !== 0) return;
        const square = toSquare(pointer);
        event.preventDefault();
        if (square !== null && playable && position.legalMoves().includes(square)) this.run({ type: 'play', square });
      },
      onFocus: () => {
        this.boardFocused = true;
        this.render();
      },
      onBlur: () => {
        this.boardFocused = false;
        this.render();
      },
      ref: (canvas) =>
        drawBoard(canvas as HTMLCanvasElement, cell, {
          position,
          view,
          lastMove: history.lastMove(),
          nextMove: history.nextMove(),
          playable,
          showLegal: this.settings.showLegalMoves,
          candidates,
          showValues: this.settings.candidateValues,
          hover: this.hover,
          cursor: this.boardFocused ? this.boardCursor : null,
          animation: this.animation,
          labelColor: colors().textMuted,
        }),
    });
  }

  private renderNavigation(cell: number): HTMLElement {
    const t = s();
    const c = this.controller;
    const history = c.history;
    const back = history.cursor > 0;
    const forward = history.canRedo();
    const buttons: [string, string, boolean, Command][] = [
      ['⇤', 'first', back, { type: 'first' }],
      ['«', '-2', back, { type: 'step', steps: -2 }],
      ['‹', '-1', back, { type: 'step', steps: -1 }],
      ['›', '+1', forward, { type: 'step', steps: 1 }],
      ['»', '+2', forward, { type: 'step', steps: 2 }],
      ['⇥', 'last', forward, { type: 'last' }],
    ];
    const position = history.current();
    const showsControls = c.hasAi() && !position.isTerminal();
    const stepAi = c.status === 'paused' && c.aiToMove() !== null;
    let controls: Child = null;
    if (showsControls) {
      controls =
        c.status === 'playing'
          ? div({ class: 'nav-controls' }, plainButton(t.pause, () => this.run({ type: 'pause' })))
          : div(
              { class: 'nav-controls' },
              span({ class: 'caption nav-paused' }, t.paused),
              stepAi ? plainButton(t.stepAi, () => this.run({ type: 'stepAi' })) : null,
              plainButton(t.resume, () => this.run({ type: 'resume' })),
            );
    }
    return div(
      { class: 'navigation', style: { width: boardSize(cell) - 18, 'margin-left': 18 } },
      div(
        { class: 'nav-buttons' },
        buttons.map(([glyph, label, enabled, command]) =>
          h('button', { type: 'button', class: 'nav-button', disabled: !enabled, 'aria-label': label, onClick: () => this.run(command) }, glyph),
        ),
      ),
      controls,
    );
  }

  private renderPassNotice(side: Side): HTMLElement {
    return div(
      {
        class: 'pass-notice',
        onPointerDown: () => {
          this.passNotice = null;
          this.render();
        },
      },
      div({ class: 'pass-notice-box' }, disc(24, side), div({ class: 'pass-notice-text' }, s().passes(s().colorName(side)))),
    );
  }

  /** 評価関数のダウンロードを始める。AI なしで続けていたときも、読み込み画面で進み具合を見せる。 */
  startDownload(): void {
    this.downloadRequest = null;
    this.loadingDismissed = false;
    this.engine.allowDownload();
    this.render();
  }

  /** 読み込み画面を閉じて、AI なしで続ける。 */
  dismissLoading(): void {
    this.loadingDismissed = true;
    this.render();
  }
}

