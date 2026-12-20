// 局面解析。デスクトップ版の app/analysis.rs と同じ動きをする。
//
// 表示中の局面は、合法手を 1 手ずつ（root_moves で限定して）探索し、すべての手の評価値を求める。
// レベル 1, 4, 8, 12, … と設定のレベルまで段階的に深くする。完全読みは終局まで枝刈りなしで読む。
// 全棋譜の解析は、棋譜の後ろの局面から順に、その局面の評価値（最善手）だけを求める。
// 解析はエンジンが空いているときだけ走り、AI の着手が来たら中断する。

import type { Effect } from './effects';
import type { Reading, Report, SearchSpec } from '../engine/protocol';
import { History } from '../game/history';
import { searchable as enoughDiscs } from '../game/editor';
import { BLACK, PASS, Position, parseMove, type Move } from '../game/rules';

export interface AnalysisSettings {
  level: number;
  lossThreshold: number;
}

export const DEFAULT_ANALYSIS: AnalysisSettings = { level: 20, lossThreshold: 3 };

export interface MoveValue {
  move: number;
  score: number;
  reading: Reading | null;
  /** 読み終える前の途中経過の値か。 */
  provisional: boolean;
}

export interface ShownMove {
  move: number;
  value: MoveValue | null;
  /** 今回の解析で求めた値か（古い値なら false）。 */
  fresh: boolean;
}

type MovesDepth = { kind: 'none' } | { kind: 'level'; level: number } | { kind: 'exact' };

export interface Analysis {
  report: Report | null;
  level: number | null;
  moves: MoveValue[];
  movesDepth: MovesDepth;
  settled: boolean;
}

export const sameReading = (a: Reading | null | undefined, b: Reading | null | undefined) =>
  (a ?? null) === (b ?? null) || (!!a && !!b && a.depth === b.depth && a.selectivity === b.selectivity);

export const isExactReading = (r: Reading | null | undefined) => !!r && r.depth === null && r.selectivity === 100;

export const isExact = (a: Analysis) => isExactReading(a.report?.reading);

/** 次に読むレベル（1, 4, 8, 12, … で、target を超えない）。 */
export function nextLevel(searched: number, target: number): number {
  const next = searched === 0 ? 1 : searched <= 3 ? 4 : (Math.floor(searched / 4) + 1) * 4;
  return Math.min(next, target);
}

type Job = 'shown' | 'exact' | 'batch';

interface Running {
  id: number | null;
  job: Job;
  position: Position;
  level: number | null;
  pending: number[];
  current: number | null;
  values: MoveValue[];
  best: Report | null;
  live: Report | null;
  stopping: boolean;
}

const key = (position: Position) => position.toString();

function searchable(position: Position): boolean {
  return !position.isTerminal() && !position.mustPass() && enoughDiscs(position);
}

const sortBestFirst = (values: MoveValue[]) => values.sort((a, b) => b.score - a.score);

export class Analyzer {
  settings: AnalysisSettings = { ...DEFAULT_ANALYSIS };
  private cache = new Map<string, Analysis>();
  private running: Running | null = null;
  private batch: { queue: Position[]; total: number } | null = null;

  get(position: Position): Analysis | undefined {
    return this.cache.get(key(position));
  }

  private runningFor(position: Position): Running | null {
    const r = this.running;
    return r && r.job !== 'batch' && key(r.position) === key(position) ? r : null;
  }

  live(position: Position): Report | null {
    return this.runningFor(position)?.live ?? null;
  }

  /** 表示中の局面で読んでいるレベルと手。 */
  readingMove(position: Position): { level: number | null; move: number } | null {
    const r = this.runningFor(position);
    return r && r.current !== null ? { level: r.level, move: r.current } : null;
  }

  isSearching(position: Position): boolean {
    return this.runningFor(position) !== null;
  }

  report(position: Position): Report | null {
    return this.get(position)?.report ?? this.runningFor(position)?.best ?? null;
  }

  moves(position: Position): ShownMove[] {
    const running = this.runningFor(position);
    const older = this.get(position)?.moves ?? [];
    const shown: ShownMove[] = position.legalMoves().map((move) => {
      const find = (values: MoveValue[]) => values.find((v) => v.move === move) ?? null;
      const value = running ? find(running.values) : null;
      return value ? { move, value, fresh: true } : { move, value: find(older), fresh: running === null };
    });
    const rank = (m: ShownMove) => [!(m.fresh && m.value) ? 1 : 0, m.value ? 0 : 1, -(m.value?.score ?? 0)];
    return shown.sort((a, b) => {
      const [ra, rb] = [rank(a), rank(b)];
      for (let i = 0; i < 3; i++) if (ra[i] !== rb[i]) return ra[i] - rb[i];
      return 0;
    });
  }

  private wantedLevel(position: Position): number | null {
    const target = this.settings.level;
    const analysis = this.get(position);
    if (!analysis) return nextLevel(0, target);
    if (analysis.settled) return null;
    let read = 0;
    switch (analysis.movesDepth.kind) {
      case 'exact':
        return null;
      case 'level':
        // 局面の値が（全棋譜の解析で）完全読みでも、候補手の値はまだ浅いことがある。候補手が読み切れたかで止める。
        if (analysis.movesDepth.level >= target || analysis.moves.every((v) => isExactReading(v.reading))) return null;
        read = analysis.movesDepth.level;
        break;
      case 'none':
        read = 0;
    }
    return nextLevel(read, target);
  }

  batchProgress(): { done: number; total: number } | null {
    return this.batch && { done: this.batch.total - this.batch.queue.length, total: this.batch.total };
  }

  /** 棋譜の index 手目の局面の解析（パスが必要な局面ではパスした後の局面）。 */
  analysisAt(history: History, index: number): Analysis | undefined {
    let position = history.position(index);
    if (position.mustPass() && !position.isTerminal()) position = position.play(PASS);
    return this.get(position);
  }

  /** 棋譜の index 手目の局面の、黒から見た評価値。 */
  blackValue(history: History, index: number): number | null {
    let position = history.position(index);
    if (position.isTerminal()) return position.finalScore();
    if (position.mustPass()) position = position.play(PASS);
    const score = this.get(position)?.report?.score;
    if (score === undefined || score === null) return null;
    return position.side === BLACK ? score : -score;
  }

  /** 棋譜の index 番目の着手で失った石数。 */
  loss(history: History, index: number): number | null {
    if (history.actions[index] === PASS) return null;
    const mover = history.position(index).side;
    const before = this.blackValue(history, index);
    const after = this.blackValue(history, index + 1);
    if (before === null || after === null) return null;
    return mover === BLACK ? before - after : after - before;
  }

  settingsChanged(settings: AnalysisSettings): void {
    if (settings.level > this.settings.level) for (const analysis of this.cache.values()) analysis.settled = false;
    this.settings = { ...settings };
  }

  cancel(effects: Effect[]): void {
    this.batch = null;
    const running = this.running;
    this.running = null;
    if (running?.id !== null && running) effects.push({ type: 'cancel' });
  }

  /** AI の探索のために中断する。全棋譜の解析中なら、その局面を後でやり直す。 */
  interrupt(effects: Effect[]): void {
    const running = this.running;
    if (!running) return;
    this.running = null;
    if (running.id !== null) effects.push({ type: 'cancel' });
    if (running.job === 'batch' && this.batch) this.batch.queue.push(running.position);
  }

  stop(effects: Effect[]): void {
    this.batch = null;
    const running = this.running;
    if (!running) return;
    running.stopping = true;
    if (running.id !== null) {
      effects.push({ type: 'moveNow' });
      return;
    }
    this.running = null;
    this.finishMoves(running);
  }

  reanalyze(position: Position, effects: Effect[]): void {
    if (this.runningFor(position)) return;
    if (this.running?.job === 'batch') this.cancel(effects);
    this.cache.delete(key(position));
  }

  private batchDone(position: Position, redo: boolean): boolean {
    const a = this.get(position);
    return !!a && (isExact(a) || (!redo && a.level !== null && a.level >= this.settings.level));
  }

  startBatch(history: History, redo: boolean): void {
    const queue: Position[] = [];
    for (let i = 0; i <= history.actions.length; i++) {
      const p = history.position(i);
      if (searchable(p) && !this.batchDone(p, redo)) queue.push(p);
    }
    this.batch = queue.length > 0 ? { queue, total: queue.length } : null;
  }

  exact(position: Position, nextId: () => number, effects: Effect[]): void {
    if (!searchable(position)) return;
    this.cancel(effects);
    this.beginMoves('exact', position, null, nextId, effects);
  }

  pump(shown: Position, nextId: () => number, effects: Effect[]): void {
    const running = this.running;
    if (running) {
      if (running.job === 'batch' || key(running.position) === key(shown)) {
        if (running.id === null) this.nextMove(nextId, effects);
        return;
      }
      if (running.id !== null) effects.push({ type: 'cancel' });
      this.running = null;
    }
    if (this.batch) {
      const level = this.settings.level;
      for (let position = this.batch.queue.pop(); position; position = this.batch.queue.pop()) {
        const cached = this.get(position);
        if (cached && isExact(cached)) continue;
        const id = start(position, { level }, nextId, effects);
        this.running = { id, job: 'batch', position, level, pending: [], current: null, values: [], best: null, live: null, stopping: false };
        return;
      }
      this.batch = null;
    }
    if (!searchable(shown)) return;
    const level = this.wantedLevel(shown);
    if (level !== null) this.beginMoves('shown', shown, level, nextId, effects);
  }

  private beginMoves(job: Job, position: Position, level: number | null, nextId: () => number, effects: Effect[]): void {
    const legal = position.legalMoves();
    const older = this.get(position)?.moves ?? [];
    // 前回の評価が良かった手から読む。
    const order = older.map((v) => v.move).filter((m) => legal.includes(m));
    for (const m of legal) if (!order.includes(m)) order.push(m);
    order.reverse();
    this.running = { id: null, job, position, level, pending: order, current: null, values: [], best: null, live: null, stopping: false };
    this.nextMove(nextId, effects);
  }

  private nextMove(nextId: () => number, effects: Effect[]): void {
    const running = this.running;
    if (!running) return;
    const move = running.pending.pop();
    if (move === undefined) {
      this.running = null;
      this.finishMoves(running);
      return;
    }
    const base: SearchSpec = running.level !== null ? { level: running.level } : { endgame: true, selectivity: 100 };
    running.id = start(running.position, { ...base, rootMoves: [move], recoverPv: true }, nextId, effects);
    running.current = move;
    running.live = null;
  }

  private finishMoves(running: Running): void {
    const k = key(running.position);
    const previous = this.cache.get(k);
    this.cache.delete(k);
    const legal = running.position.legalMoves().length;
    const best = running.best;
    const complete =
      running.values.length === legal &&
      best !== null &&
      running.values.every((v) => sameReading(v.reading, best.reading)) &&
      (running.job !== 'exact' || isExactReading(best.reading));
    const moves = [...running.values];
    if (previous) for (const old of previous.moves) if (!running.values.some((v) => v.move === old.move)) moves.push(old);
    sortBestFirst(moves);
    let analysis: Analysis;
    if (complete) {
      const deeper =
        previous && running.job !== 'exact' && (isExact(previous) || (previous.level !== null && running.level !== null && previous.level > running.level))
          ? previous
          : null;
      analysis = {
        report: deeper ? deeper.report : running.best,
        level: deeper ? deeper.level : running.level,
        moves,
        movesDepth: running.level === null ? { kind: 'exact' } : { kind: 'level', level: running.level },
        settled: running.stopping || running.job === 'exact',
      };
    } else if (previous) {
      analysis = { ...previous, moves, settled: running.stopping || previous.settled };
    } else {
      if (moves.length === 0) return;
      analysis = { report: null, level: null, moves, movesDepth: { kind: 'none' }, settled: true };
    }
    this.cache.set(k, analysis);
  }

  onProgress(id: number, report: Report): boolean {
    const running = this.running;
    if (!running || running.id !== id) return false;
    running.live = report;
    const move = running.current;
    if (move !== null && report.score !== null) {
      running.values = running.values.filter((v) => v.move !== move);
      running.values.push({ move, score: report.score, reading: report.reading, provisional: true });
      sortBestFirst(running.values);
    }
    return true;
  }

  onFinished(id: number, report: Report): boolean {
    const running = this.running;
    if (!running || running.id !== id) return false;
    if (running.job === 'batch') {
      this.running = null;
      this.finishBatch(running, report);
      return true;
    }
    running.id = null;
    running.live = null;
    const move = running.current;
    running.current = null;
    if (move !== null) {
      running.values = running.values.filter((v) => v.move !== move);
      const score = report.score;
      if (score !== null) {
        running.values.push({ move, score, reading: report.reading, provisional: false });
        sortBestFirst(running.values);
        const bestScore = running.best?.score;
        if (!running.best || bestScore === null || bestScore === undefined || score > bestScore) {
          running.best = { ...report, bestMove: moveText(move), moves: [] };
        }
      }
    }
    if (running.stopping || running.pending.length === 0) {
      this.running = null;
      this.finishMoves(running);
    }
    return true;
  }

  private finishBatch(running: Running, report: Report): void {
    const k = key(running.position);
    const previous = this.cache.get(k);
    this.cache.delete(k);
    let analysis: Analysis;
    if (report.score === null) {
      if (!previous) return;
      analysis = previous;
    } else if (previous && isExact(previous)) {
      analysis = previous;
    } else {
      analysis = {
        movesDepth: previous?.movesDepth ?? { kind: 'none' },
        moves: previous?.moves ?? [],
        report: { ...report, moves: [] },
        level: running.level,
        settled: false,
      };
    }
    this.cache.set(k, analysis);
  }

  onFailed(id: number): boolean {
    if (this.running?.id !== id) return false;
    this.running = null;
    this.batch = null;
    return true;
  }
}

function moveText(move: Move): string {
  return String.fromCharCode(97 + (move % 8)) + String(Math.floor(move / 8) + 1);
}

function start(position: Position, spec: SearchSpec, nextId: () => number, effects: Effect[]): number {
  const id = nextId();
  effects.push({ type: 'start', job: { id, position, spec } });
  return id;
}

/** 報告の最善手をマス番号にする。 */
export function bestSquare(report: Report | null | undefined): number | null {
  if (!report?.bestMove) return null;
  try {
    const move = parseMove(report.bestMove);
    return move === PASS ? null : move;
  } catch {
    return null;
  }
}
