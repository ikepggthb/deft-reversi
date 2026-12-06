// 対局の状態機械。デスクトップ版の app/mod.rs と同じ動きをする。
//
// 画面からの操作（Command）とエンジンからの知らせ（EngineEvent）を受けて状態を進め、
// 外への働きかけ（Effect）を返す。ここ自体はエンジンにも画面にも触れない。

import { Analyzer, bestSquare, type AnalysisSettings } from './analyzer';
import type { Effect } from './effects';
import type { Report } from '../engine/protocol';
import type { EngineEvent } from '../engine/service';
import { searchable } from '../game/editor';
import { History, type Grouping } from '../game/history';
import { DEFAULT_STRENGTH, HUMAN, strengthSpec, type Player, type Strength } from '../game/players';
import { BLACK, PASS, Position, WHITE, type Move, type Side } from '../game/rules';
import { newGameInfo, type GameInfo, type LoadedGame } from '../game/record';

export interface NewGame {
  players: [Player, Player];
  start: Position;
}

export type Command =
  | { type: 'newGame'; game: NewGame }
  | { type: 'play'; square: number }
  | { type: 'undo' }
  | { type: 'redo' }
  | { type: 'step'; steps: number }
  | { type: 'first' }
  | { type: 'last' }
  | { type: 'goTo'; index: number }
  | { type: 'resume' }
  | { type: 'pause' }
  | { type: 'stepAi' }
  | { type: 'moveNow' }
  | { type: 'setResources'; ttMib: number; threads: number }
  | { type: 'load'; game: LoadedGame }
  | { type: 'setAnalysis'; on: boolean }
  | { type: 'setStudy'; on: boolean }
  | { type: 'analyzeExact' }
  | { type: 'analyzeRecord'; redo: boolean }
  | { type: 'stopAnalysis' }
  | { type: 'reanalyze' }
  | { type: 'setAnalysisSettings'; settings: AnalysisSettings };

export type Status = 'playing' | 'paused';

export type EngineStatus = { state: 'loading' } | { state: 'ready' } | { state: 'unavailable'; error: string };

export interface Thinking {
  id: number;
  revision: number;
  strength: Strength;
  singleStep: boolean;
  color: Side;
  report: Report | null;
}

export interface AiMove {
  number: number;
  color: Side;
  strength: Strength;
  move: number;
  report: Report;
}

const sideIndex = (side: Side) => (side === BLACK ? 0 : 1);

export class Controller {
  game: GameInfo = newGameInfo();
  private historyValue: History = History.start(Position.initial());
  playersValue: [Player, Player] = [HUMAN, { kind: 'ai', strength: DEFAULT_STRENGTH }];
  status: Status = 'playing';
  engine: EngineStatus = { state: 'loading' };
  revision = 0;
  private nextSearch = 1;
  thinking: Thinking | null = null;
  analyzing = false;
  readonly analyzer = new Analyzer();
  notice: string | null = null;
  readonly aiLog: AiMove[] = [];
  private main: History | null = null;

  private readonly nextId = () => this.nextSearch++;

  get history(): History {
    return this.historyValue;
  }

  /** 棋譜として残る手順（検討中なら本譜）。 */
  get gameRecord(): History {
    return this.main ?? this.historyValue;
  }

  get mainLine(): History | null {
    return this.main;
  }

  get studying(): boolean {
    return this.main !== null;
  }

  get players(): [Player, Player] {
    return this.playersValue;
  }

  isAiMove(event: EngineEvent): boolean {
    return event.type === 'finished' && this.thinking?.id === event.id;
  }

  hasAi(): boolean {
    return this.playersValue.some((p) => p.kind === 'ai');
  }

  /** AI の手番なら、その強さ。 */
  aiToMove(): Strength | null {
    const position = this.historyValue.current();
    if (position.legalMoves().length === 0 || !searchable(position)) return null;
    const player = this.playersValue[sideIndex(position.side)];
    return player.kind === 'ai' ? player.strength : null;
  }

  apply(command: Command): Effect[] {
    this.notice = null;
    const effects: Effect[] = [];
    switch (command.type) {
      case 'newGame':
        this.cancel(effects);
        this.main = null;
        this.analyzer.cancel(effects);
        this.aiLog.length = 0;
        this.game = newGameInfo();
        this.historyValue = History.start(command.game.start);
        this.playersValue = command.game.players;
        this.status = 'playing';
        this.revision++;
        effects.push({ type: 'clearTt' });
        break;
      case 'play':
        this.playHuman(command.square, effects);
        break;
      case 'undo':
        this.navigate((h) => h.undo(), effects);
        break;
      case 'redo':
        this.navigate((h) => h.redo(), effects);
        break;
      case 'step':
        this.navigate((h) => h.step(command.steps), effects);
        break;
      case 'first':
        this.navigate((h) => h.goTo(0), effects);
        break;
      case 'last':
        this.navigate((h) => h.goTo(Number.MAX_SAFE_INTEGER), effects);
        break;
      case 'goTo':
        this.navigate((h) => h.goTo(command.index), effects);
        break;
      case 'resume':
        if (this.historyValue.advancePass()) this.revision++;
        this.status = 'playing';
        break;
      case 'pause':
        this.cancel(effects);
        this.status = 'paused';
        break;
      case 'stepAi': {
        const strength = this.aiToMove();
        if (this.status === 'paused' && !this.thinking && this.engine.state === 'ready' && strength) this.startSearch(strength, true, effects);
        break;
      }
      case 'moveNow':
        if (this.thinking) effects.push({ type: 'moveNow' });
        break;
      case 'setResources':
        this.cancel(effects);
        this.analyzer.cancel(effects);
        this.engine = { state: 'loading' };
        effects.push({ type: 'reconfigure', ttMib: command.ttMib, threads: command.threads });
        break;
      case 'load':
        this.cancel(effects);
        this.analyzer.cancel(effects);
        this.main = null;
        this.game = command.game.game;
        this.playersValue = command.game.players;
        this.historyValue = command.game.history;
        this.aiLog.length = 0;
        this.status = 'paused';
        this.revision++;
        effects.push({ type: 'clearTt' });
        break;
      case 'setStudy':
        this.setStudy(command.on, effects);
        break;
      case 'setAnalysis':
        if (!command.on) this.analyzer.cancel(effects);
        this.analyzing = command.on;
        break;
      case 'analyzeExact':
        if (this.analyzing && this.engine.state === 'ready') this.analyzer.exact(this.historyValue.current(), this.nextId, effects);
        break;
      case 'analyzeRecord':
        if (this.analyzing) this.analyzer.startBatch(this.historyValue, command.redo);
        break;
      case 'stopAnalysis':
        this.analyzer.stop(effects);
        break;
      case 'reanalyze':
        if (this.analyzing) this.analyzer.reanalyze(this.historyValue.current(), effects);
        break;
      case 'setAnalysisSettings':
        this.analyzer.settingsChanged(command.settings);
        break;
    }
    this.autoplay(effects);
    this.pumpAnalysis(effects);
    return effects;
  }

  onEngine(event: EngineEvent): Effect[] {
    const effects: Effect[] = [];
    switch (event.type) {
      case 'loading':
        break;
      case 'ready':
      case 'reconfigured':
        this.engine = { state: 'ready' };
        break;
      case 'loadFailed':
        this.thinking = null;
        this.analyzer.cancel([]);
        this.engine = { state: 'unavailable', error: event.error };
        break;
      case 'reconfigureFailed':
        this.engine = { state: 'ready' };
        this.notice = event.error;
        break;
      case 'progress':
        if (this.thinking?.id === event.id) this.thinking.report = event.report;
        else this.analyzer.onProgress(event.id, event.report);
        break;
      case 'finished':
        if (this.thinking?.id === event.id) {
          const thinking = this.takeThinking(event.id);
          if (thinking) this.playAi(thinking, event.report, effects);
        } else {
          this.analyzer.onFinished(event.id, event.report);
        }
        break;
      case 'failed':
        if (this.takeThinking(event.id)) {
          this.status = 'paused';
          this.notice = event.error;
        } else if (this.analyzer.onFailed(event.id)) {
          this.notice = event.error;
        }
        break;
    }
    this.autoplay(effects);
    this.pumpAnalysis(effects);
    return effects;
  }

  private takeThinking(id: number): Thinking | null {
    const current = this.thinking;
    if (!current || current.id !== id) return null;
    this.thinking = null;
    return current.revision === this.revision ? current : null;
  }

  private playHuman(square: number, effects: Effect[]): void {
    const humanTurn = !this.historyValue.current().isTerminal() && this.aiToMove() === null;
    if (!humanTurn && this.status !== 'paused') return;
    if (!this.historyValue.current().legalMoves().includes(square)) return;
    this.cancel(effects);
    this.record(square, 'new', effects);
    if (humanTurn && !this.studying) this.status = 'playing';
  }

  private playAi(thinking: Thinking, report: Report, effects: Effect[]): void {
    const move = bestSquare(report);
    const position = this.historyValue.current();
    if (move === null || !position.legalMoves().includes(move) || position.side !== thinking.color) {
      this.status = 'paused';
      return;
    }
    const discs = position.count(BLACK) + position.count(WHITE);
    this.aiLog.push({ number: Math.max(0, discs - 3), color: thinking.color, strength: thinking.strength, move, report });
    const grouping: Grouping = this.playersValue.every((p) => p.kind === 'ai') ? 'new' : 'join';
    this.record(move, grouping, effects);
    if (thinking.singleStep) this.status = 'paused';
  }

  private record(move: Move, grouping: Grouping, effects: Effect[]): void {
    this.historyValue.play(move, grouping);
    this.revision++;
    const actions = this.historyValue.actions;
    effects.push({
      type: 'sound',
      sound: this.historyValue.current().isTerminal() ? 'gameOver' : actions[actions.length - 1] === PASS ? 'pass' : 'place',
    });
  }

  private setStudy(on: boolean, effects: Effect[]): void {
    if (on === this.studying) return;
    this.cancel(effects);
    if (on) {
      this.main = this.historyValue.clone();
      this.status = 'paused';
    } else if (this.main) {
      this.historyValue = this.main;
      this.main = null;
      this.revision++;
      if (this.hasAi()) this.status = 'paused';
    }
  }

  private navigate(step: (history: History) => boolean, effects: Effect[]): void {
    if (!step(this.historyValue)) return;
    this.cancel(effects);
    this.revision++;
    if (this.hasAi()) this.status = 'paused';
  }

  private cancel(effects: Effect[]): void {
    if (this.thinking) {
      this.thinking = null;
      effects.push({ type: 'cancel' });
    }
  }

  private pumpAnalysis(effects: Effect[]): void {
    if (this.analyzing && !this.thinking && this.engine.state === 'ready') this.analyzer.pump(this.historyValue.current(), this.nextId, effects);
  }

  private autoplay(effects: Effect[]): void {
    if (this.status !== 'playing' || this.thinking || this.engine.state !== 'ready') return;
    const strength = this.aiToMove();
    if (strength) this.startSearch(strength, false, effects);
  }

  private startSearch(strength: Strength, singleStep: boolean, effects: Effect[]): void {
    this.analyzer.interrupt(effects);
    const id = this.nextId();
    const position = this.historyValue.current();
    this.thinking = { id, revision: this.revision, strength, singleStep, color: position.side, report: null };
    effects.push({ type: 'start', job: { id, position, spec: strengthSpec(strength) } });
  }
}

