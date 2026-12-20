// FFO ベンチのページ（bench.html）。FFO 40〜59 を完全読みで解き、時間とノード数を測る。
//
// 1 問ごとに置換表を空にしてから解く（CLI の tools/bench/ffo.py が 1 問ごとにプロセスを分けるのに合わせる）。
// 石差と手を正解と照らし合わせ、違えばそこで止める。時間はエンジンが測った探索の時間を使う。
//
// URL の引数で設定を渡せる（?threads=4&tt=256&only=40-49&rounds=3&run=1）。run=1 なら開くとすぐ始める。
// 終わると window.ffoResult に結果を置き、TSV をコンソールに出し、document.title を「FFO done」で始める。

import { MODEL_URL } from '../config';
import type { EngineInfo, Report } from '../engine/protocol';
import { EngineService, type EngineEvent } from '../engine/service';
import { Position } from '../game/rules';
import { DEFAULT_THREADS, LOGICAL_CPUS, TT_SIZES_MIB } from '../ui/settings';
import { FFO, type Problem } from './ffo';

const DEFAULT_TT_MIB = 256;

interface Solve {
  round: number;
  problem: Problem;
  report: Report;
}

interface Row {
  problem: Problem;
  solves: Solve[];
  element: HTMLTableRowElement;
}

declare global {
  interface Window {
    ffoResult?: { info: EngineInfo; rows: { number: number; empties: number; move: string; score: number; seconds: number[]; nodes: number[] }[]; tsv: string };
  }
}

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const form = $<HTMLFormElement>('form');
const runButton = $<HTMLButtonElement>('run');
const copyButton = $<HTMLButtonElement>('copy');
const status = $('status');
const rowsBody = $('rows');
const totalFoot = $<HTMLTableSectionElement>('total');
const infoBox = $('info');

const field = (name: string) => form.elements.namedItem(name) as HTMLInputElement | HTMLSelectElement;
const params = new URLSearchParams(location.search);

function setupForm(): void {
  const threads = field('threads');
  for (let n = 1; n <= LOGICAL_CPUS; n++) threads.append(new Option(String(n), String(n)));
  threads.value = String(clamp(Number(params.get('threads') ?? DEFAULT_THREADS), 1, LOGICAL_CPUS));
  const tt = field('tt');
  for (const size of TT_SIZES_MIB) tt.append(new Option(String(size), String(size)));
  tt.value = String(TT_SIZES_MIB.find((size) => size === Number(params.get('tt'))) ?? DEFAULT_TT_MIB);
  if (params.has('only')) field('only').value = params.get('only')!;
  if (params.has('rounds')) field('rounds').value = params.get('rounds')!;
}

const clamp = (value: number, min: number, max: number) => (Number.isFinite(value) ? Math.min(max, Math.max(min, Math.round(value))) : min);

/** 「40-49,55」のような指定から問題を選ぶ。 */
function selectProblems(text: string): Problem[] {
  const wanted = new Set<number>();
  for (const part of text.split(',')) {
    const match = /^\s*(\d+)\s*(?:-\s*(\d+))?\s*$/.exec(part);
    if (!match) throw new Error(`問題の指定が読めません: ${part}`);
    const from = Number(match[1]);
    const to = Number(match[2] ?? match[1]);
    for (let n = Math.min(from, to); n <= Math.max(from, to); n++) wanted.add(n);
  }
  const problems = FFO.filter((p) => wanted.has(p.number));
  if (problems.length === 0) throw new Error('FFO 40〜59 から選んでください');
  return problems;
}

const empties = (problem: Problem) => [...problem.position.slice(0, 64)].filter((c) => c === '-').length;

const median = (values: number[]) => {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
};

// エンジン ----------------------------------------------------------------

let engine: EngineService | null = null;
let info: EngineInfo | null = null;
let listener: ((event: EngineEvent) => void) | null = null;
let searchId = 0;

function onEngine(event: EngineEvent): void {
  // ベンチを始めたことを、ダウンロードの許可とみなす。
  if (event.type === 'confirmDownload') engine?.allowDownload();
  if (event.type === 'loading') {
    const load = event.load;
    status.textContent =
      load.phase === 'download'
        ? `評価関数を読み込み中 ${(load.loaded / 2 ** 20).toFixed(0)}${load.total ? ` / ${(load.total / 2 ** 20).toFixed(0)}` : ''} MB`
        : `エンジンを準備中（${load.phase}）`;
  }
  listener?.(event);
}

/** 次に届く、条件に合うイベントを待つ。 */
function next<T extends EngineEvent['type']>(...types: T[]): Promise<Extract<EngineEvent, { type: T }>> {
  return new Promise((resolve) => {
    listener = (event) => {
      if ((types as string[]).includes(event.type)) {
        listener = null;
        resolve(event as Extract<EngineEvent, { type: T }>);
      }
    };
  });
}

/** 指定のスレッド数・置換表でエンジンを用意する。 */
async function prepare(threads: number, ttMib: number): Promise<EngineInfo> {
  if (!engine) {
    const ready = next('ready', 'loadFailed');
    engine = new EngineService(new URL(MODEL_URL, document.baseURI).href, ttMib, threads, onEngine);
    const event = await ready;
    if (event.type === 'loadFailed') {
      engine = null;
      throw new Error(`エンジンを読み込めません: ${event.error}`);
    }
    info = event.info;
  } else if (info && (info.threads !== threads || info.ttMib !== ttMib)) {
    status.textContent = 'エンジンの設定を変更中';
    const configured = next('reconfigured');
    engine.reconfigure(ttMib, threads);
    info = (await configured).info;
  }
  return info!;
}

async function solve(problem: Problem): Promise<Report> {
  const position = Position.parse(problem.position);
  if (!position) throw new Error(`FFO ${problem.number} の局面が読めません`);
  const id = ++searchId;
  const done = new Promise<Report>((resolve, reject) => {
    listener = (event) => {
      if (event.type === 'progress' && event.id === id) {
        const reading = event.report.reading;
        status.textContent = `FFO ${problem.number} を解いています — ${reading?.depth ?? '終局'}@${reading?.selectivity ?? '-'}% ${(event.report.elapsedMs / 1000).toFixed(1)} 秒`;
      } else if (event.type === 'finished' && event.id === id) {
        listener = null;
        resolve(event.report);
      } else if (event.type === 'failed' && event.id === id) {
        listener = null;
        reject(new Error(event.error));
      }
    };
  });
  engine!.clearTt();
  engine!.start({ id, position, spec: { endgame: true, selectivity: 100 } });
  return done;
}

// 実行 --------------------------------------------------------------------

let running = false;
let stopRequested = false;
let lastTsv = '';

function cell(row: HTMLTableRowElement, index: number, text: string): void {
  row.cells[index].textContent = text;
}

function makeRow(problem: Problem): Row {
  const element = document.createElement('tr');
  for (let i = 0; i < 8; i++) element.append(document.createElement('td'));
  cell(element, 0, String(problem.number));
  cell(element, 1, String(empties(problem)));
  cell(element, 4, `${problem.moves.join(' ')} ${signed(problem.score)}`);
  rowsBody.append(element);
  return { problem, solves: [], element };
}

const signed = (n: number) => (n > 0 ? `+${n}` : String(n));
const seconds = (solve: Solve) => solve.report.elapsedMs / 1000;
const mnps = (nodes: number, sec: number) => (sec > 0 ? (nodes / sec / 1e6).toFixed(2) : '-');

function showRow(row: Row): void {
  const last = row.solves.at(-1)!.report;
  const sec = median(row.solves.map(seconds));
  const nodes = Math.round(median(row.solves.map((s) => s.report.nodes)));
  cell(row.element, 2, last.bestMove ?? '-');
  cell(row.element, 3, last.score === null ? '-' : signed(last.score));
  cell(row.element, 5, sec.toFixed(3));
  cell(row.element, 6, nodes.toLocaleString('en-US'));
  cell(row.element, 7, mnps(nodes, sec));
}

/** 回ごとの合計と、問題ごとの中央値の合計。 */
function showTotal(rows: Row[], rounds: number): void {
  const done = rows.filter((r) => r.solves.length > 0);
  if (done.length === 0) return;
  const sec = done.reduce((sum, r) => sum + median(r.solves.map(seconds)), 0);
  const nodes = done.reduce((sum, r) => sum + Math.round(median(r.solves.map((s) => s.report.nodes))), 0);
  const perRound = Array.from({ length: rounds }, (_, round) =>
    done.flatMap((r) => r.solves.filter((s) => s.round === round)).reduce((sum, s) => sum + seconds(s), 0),
  ).filter((t) => t > 0);
  totalFoot.innerHTML = '';
  const row = totalFoot.insertRow();
  row.insertCell().textContent = rounds > 1 ? '合計（中央値）' : '合計';
  row.cells[0].colSpan = 5;
  row.insertCell().textContent = sec.toFixed(3);
  row.insertCell().textContent = nodes.toLocaleString('en-US');
  row.insertCell().textContent = mnps(nodes, sec);
  if (rounds > 1) {
    const each = totalFoot.insertRow();
    each.insertCell().textContent = '回ごとの合計';
    each.cells[0].colSpan = 5;
    const list = each.insertCell();
    list.colSpan = 3;
    list.style.textAlign = 'left';
    list.textContent = perRound.map((t) => t.toFixed(3)).join(' / ');
  }
}

function describe(engineInfo: EngineInfo): string {
  return [
    `engine ${engineInfo.engineVersion} (${engineInfo.gitRevision}) search r${engineInfo.searchRevision}`,
    `threads ${engineInfo.threads}${engineInfo.threaded ? '' : '（1スレッド版の wasm）'} · ${engineInfo.relaxedSimd ? 'Relaxed SIMD' : 'SIMD'} · TT ${engineInfo.ttMib} MiB · model format ${engineInfo.modelFormat}`,
    `crossOriginIsolated ${globalThis.crossOriginIsolated} · 論理CPU ${navigator.hardwareConcurrency ?? '?'}`,
    navigator.userAgent,
  ].join('\n');
}

function toTsv(engineInfo: EngineInfo, rows: Row[]): string {
  const lines = describe(engineInfo)
    .split('\n')
    .map((line) => `# ${line}`);
  lines.push('round\tposition\tempties\tmove\tscore\tseconds\tnodes');
  const solves = rows.flatMap((r) => r.solves).sort((a, b) => a.round - b.round || a.problem.number - b.problem.number);
  for (const s of solves) {
    lines.push([s.round + 1, s.problem.number, empties(s.problem), s.report.bestMove ?? '', s.report.score ?? '', seconds(s).toFixed(6), s.report.nodes].join('\t'));
  }
  return lines.join('\n') + '\n';
}

async function run(): Promise<void> {
  const threads = Number(field('threads').value);
  const ttMib = Number(field('tt').value);
  const rounds = clamp(Number(field('rounds').value), 1, 20);
  const problems = selectProblems(field('only').value);

  rowsBody.innerHTML = '';
  totalFoot.innerHTML = '';
  copyButton.disabled = true;
  const engineInfo = await prepare(threads, ttMib);
  infoBox.textContent = describe(engineInfo);
  if (engineInfo.threads !== threads) status.textContent = `スレッド数は ${engineInfo.threads} になりました`;

  const rows = problems.map(makeRow);
  for (let round = 0; round < rounds && !stopRequested; round++) {
    for (const row of rows) {
      if (stopRequested) break;
      row.element.classList.add('running');
      const report = await solve(row.problem);
      row.element.classList.remove('running');
      if (stopRequested) break;
      if (report.stopReason !== 'completed' || !report.solved) throw new Error(`FFO ${row.problem.number} を解き終えていません（${report.stopReason}）`);
      row.solves.push({ round, problem: row.problem, report });
      showRow(row);
      showTotal(rows, rounds);
      const right = report.score === row.problem.score && report.bestMove !== null && row.problem.moves.includes(report.bestMove);
      if (!right) {
        row.element.classList.add('wrong');
        throw new Error(`FFO ${row.problem.number} の答えが違います：${report.bestMove} ${report.score}（正解 ${row.problem.moves.join('/')} ${signed(row.problem.score)}）`);
      }
    }
  }

  lastTsv = toTsv(engineInfo, rows);
  copyButton.disabled = false;
  if (stopRequested) {
    status.textContent = '中止しました';
    return;
  }
  const total = rows.reduce((sum, r) => sum + median(r.solves.map(seconds)), 0);
  status.textContent = `終わりました（${rows.length} 問 × ${rounds} 回、合計 ${total.toFixed(3)} 秒）`;
  window.ffoResult = {
    info: engineInfo,
    rows: rows.map((r) => ({
      number: r.problem.number,
      empties: empties(r.problem),
      move: r.solves.at(-1)!.report.bestMove ?? '',
      score: r.solves.at(-1)!.report.score ?? 0,
      seconds: r.solves.map(seconds),
      nodes: r.solves.map((s) => s.report.nodes),
    })),
    tsv: lastTsv,
  };
  console.info(lastTsv);
  document.title = `FFO done ${total.toFixed(3)} s`;
}

form.addEventListener('submit', (event) => {
  event.preventDefault();
  if (running) {
    stopRequested = true;
    engine?.cancel();
    // 取り消した探索の結果は届かないので、待っている solve をここで終わらせる。
    listener?.({ type: 'finished', id: searchId, report: { bestMove: null, score: null, scoreIsUpperBound: false, reading: null, pv: [], moves: [], nodes: 0, elapsedMs: 0, stopReason: 'requested', solved: false } });
    return;
  }
  start();
});

function start(): void {
  running = true;
  stopRequested = false;
  runButton.textContent = '中止';
  status.classList.remove('error');
  for (const name of ['threads', 'tt', 'only', 'rounds']) field(name).disabled = true;
  run()
    .catch((error: unknown) => {
      status.classList.add('error');
      status.textContent = error instanceof Error ? error.message : String(error);
      document.title = 'FFO failed';
      console.error(error);
    })
    .finally(() => {
      running = false;
      runButton.textContent = '開始';
      for (const name of ['threads', 'tt', 'only', 'rounds']) field(name).disabled = false;
      for (const row of rowsBody.querySelectorAll('tr.running')) row.classList.remove('running');
    });
}

copyButton.addEventListener('click', () => {
  navigator.clipboard.writeText(lastTsv).then(
    () => (status.textContent = 'TSV をコピーしました'),
    () => (status.textContent = 'コピーできませんでした'),
  );
});

setupForm();
if (params.get('run') === '1') start();
