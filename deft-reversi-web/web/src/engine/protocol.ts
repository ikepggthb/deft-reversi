// メインスレッドとエンジン Worker の間でやり取りするメッセージ。

/**
 * 1 回の探索の指定。目標は level（強さレベル）、depth（固定深さ）、endgame（終局まで）のいずれか 1 つ。
 * selectivity は depth と endgame の選択率（100 で枝刈りなし）。
 */
export interface SearchSpec {
  level?: number;
  depth?: number;
  endgame?: boolean;
  selectivity?: number;
  timeMs?: number;
  allMoves?: boolean;
  /** ルートで探索する手（マス番号）。 */
  rootMoves?: number[];
  recoverPv?: boolean;
}

/** 読みの種類。depth が null なら終局まで読んでいる。selectivity は 100 なら枝刈りなし。 */
export interface Reading {
  depth: number | null;
  selectivity: number;
}

export interface MoveEval {
  move: string;
  score: number;
}

export type StopReason = 'completed' | 'requested' | 'timeLimit' | 'nodeLimit' | 'workerFailed';

/** 探索の途中経過または結果。評価値は手番側から見た石差。 */
export interface Report {
  bestMove: string | null;
  score: number | null;
  scoreIsUpperBound: boolean;
  reading: Reading | null;
  pv: string[];
  moves: MoveEval[];
  nodes: number;
  elapsedMs: number;
  /** 結果だけが持つ。 */
  stopReason?: StopReason;
  solved?: boolean;
}

/** あるレベルで、空きマス from から to まで（from ≥ to）の読み方。 */
export interface LevelPhase {
  from: number;
  to: number;
  reading: Reading;
}

export interface EngineInfo {
  engineVersion: string;
  gitRevision: string;
  searchRevision: number;
  modelFormat: number;
  /** 取得したモデルのファイルの大きさ（圧縮したままの大きさ）。 */
  modelBytes: number;
  calibrated: boolean;
  ttMib: number;
  /** 探索スレッド数。 */
  threads: number;
  /** マルチスレッド版の wasm で動いているか（スレッド数を変えられるか）。 */
  threaded: boolean;
  /** Relaxed SIMD 版の wasm で動いているか。 */
  relaxedSimd: boolean;
}

/** 読み込みの段階。download の間は loaded と total（不明なら null）で進み具合を知らせる。 */
export type LoadPhase =
  | { phase: 'wasm' }
  | { phase: 'download'; loaded: number; total: number | null; cached: boolean }
  | { phase: 'build' };

export type ToWorker =
  /** allowDownload が false なら、モデルがキャッシュになければ confirmDownload で尋ねて download を待つ。 */
  | { type: 'init'; modelUrl: string; ttMib: number; threads: number; stopFlag: SharedArrayBuffer | null; allowDownload: boolean }
  /** モデルのダウンロードを許す（confirmDownload への答え）。 */
  | { type: 'download' }
  | { type: 'search'; id: number; black: bigint; white: bigint; blackToMove: boolean; spec: SearchSpec }
  | { type: 'clear' }
  | { type: 'configure'; ttMib: number; threads: number };

export type FromWorker =
  | { type: 'phase'; load: LoadPhase }
  /** モデルがキャッシュにないので、ダウンロードしてよいかを尋ねる。bytes はダウンロードする大きさ（不明なら null）。 */
  | { type: 'confirmDownload'; bytes: number | null }
  | { type: 'ready'; info: EngineInfo; levels: LevelPhase[][]; initMs: number }
  | { type: 'progress'; id: number; report: Report }
  | { type: 'result'; id: number; report: Report }
  | { type: 'configured'; info: EngineInfo; error: string | null }
  | { type: 'error'; id: number | null; message: string };
