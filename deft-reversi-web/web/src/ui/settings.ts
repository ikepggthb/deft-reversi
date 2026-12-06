// 画面の設定と、その保存（localStorage）。デスクトップ版の domain/settings.rs に当たる。

import { DEFAULT_ANALYSIS, type AnalysisSettings } from '../app/analyzer';
import { MOVE_TIMES_MS, PRESET_KEYS, clampLevel, isPresetKey, type Player, type PresetKey, type Strength } from '../game/players';
import type { Lang } from './i18n';

export type ThemeChoice = 'system' | 'light' | 'dark';
export type Animation = 'normal' | 'short' | 'off';

/** 置換表の大きさの選択肢（MiB）。ブラウザのメモリに合わせてデスクトップ版より小さくしている。 */
export const TT_SIZES_MIB = [16, 32, 64, 128, 256, 512] as const;
export const DEFAULT_TT_MIB = 64;

/** 論理 CPU の数。探索スレッド数はこれを上限にする（エンジンの上限は 64）。 */
export const LOGICAL_CPUS = Math.max(1, Math.min(64, navigator.hardwareConcurrency || 1));
/** 探索スレッド数の既定値。デスクトップ版と同じく、画面の処理に 1 つ残して最大 8 にする。 */
export const DEFAULT_THREADS = Math.max(1, Math.min(8, LOGICAL_CPUS - 1));

export const GRAPH_HEIGHT_MIN = 60;
export const GRAPH_HEIGHT_MAX = 400;

/** 盤の向き。turns は時計回りに 90° 回した回数、mirrored は左右反転。 */
export interface BoardView {
  turns: number;
  mirrored: boolean;
}

/** 画面上の (x, y) にあるマス。 */
export function squareAt(view: BoardView, x: number, y: number): number {
  for (let i = 0; i < view.turns % 4; i++) [x, y] = [y, 7 - x];
  if (view.mirrored) x = 7 - x;
  return y * 8 + x;
}

/** マスが画面上で置かれる (x, y)。 */
export function placeOf(view: BoardView, square: number): [number, number] {
  let [x, y] = [square % 8, Math.floor(square / 8)];
  if (view.mirrored) x = 7 - x;
  for (let i = 0; i < view.turns % 4; i++) [x, y] = [7 - y, x];
  return [x, y];
}

export type AiChoice = { kind: 'preset'; preset: PresetKey } | { kind: 'manual' };
export type ManualMode = 'level' | 'time';

export interface SideForm {
  ai: boolean;
  choice: AiChoice;
  mode: ManualMode;
  level: number;
  /** MOVE_TIMES_MS の添字。 */
  time: number;
}

export interface NewGameForm {
  sides: [SideForm, SideForm];
  fromCurrent: boolean;
}

export const humanForm = (): SideForm => ({ ai: false, choice: { kind: 'preset', preset: 'intermediate' }, mode: 'level', level: 20, time: 2 });

export function formStrength(form: SideForm): Strength {
  if (form.choice.kind === 'preset') return { kind: 'preset', preset: form.choice.preset };
  if (form.mode === 'level') return { kind: 'level', level: form.level };
  return { kind: 'time', ms: MOVE_TIMES_MS[Math.min(form.time, MOVE_TIMES_MS.length - 1)] };
}

export const formPlayer = (form: SideForm): Player => (form.ai ? { kind: 'ai', strength: formStrength(form) } : { kind: 'human' });

export interface Settings {
  lang: Lang;
  showLegalMoves: boolean;
  ttMib: number;
  threads: number;
  analysis: AnalysisSettings;
  candidateValues: boolean;
  theme: ThemeChoice;
  animation: Animation;
  sound: boolean;
  volume: number;
  newGame: NewGameForm;
  boardView: BoardView;
  graphHeight: number;
}

export function defaultSettings(): Settings {
  return {
    lang: navigator.language?.toLowerCase().startsWith('ja') ? 'ja' : 'en',
    showLegalMoves: true,
    ttMib: DEFAULT_TT_MIB,
    threads: DEFAULT_THREADS,
    analysis: { ...DEFAULT_ANALYSIS },
    candidateValues: true,
    theme: 'system',
    animation: 'normal',
    sound: true,
    volume: 60,
    newGame: { sides: [humanForm(), { ...humanForm(), ai: true }], fromCurrent: false },
    boardView: { turns: 0, mirrored: false },
    graphHeight: 80,
  };
}

const KEY = 'deft-reversi.settings.v1';

const pick = <T extends string>(value: unknown, choices: readonly T[], fallback: T): T =>
  choices.includes(value as T) ? (value as T) : fallback;
const bool = (value: unknown, fallback: boolean) => (typeof value === 'boolean' ? value : fallback);
const int = (value: unknown, min: number, max: number, fallback: number) =>
  typeof value === 'number' && Number.isFinite(value) ? Math.max(min, Math.min(max, Math.round(value))) : fallback;

function sideForm(value: unknown, fallback: SideForm): SideForm {
  if (!value || typeof value !== 'object') return fallback;
  const v = value as Record<string, unknown>;
  const choice = v.choice as Record<string, unknown> | undefined;
  return {
    ai: bool(v.ai, fallback.ai),
    choice: choice?.kind === 'manual' ? { kind: 'manual' } : { kind: 'preset', preset: isPresetKey(choice?.preset) ? choice.preset : PRESET_KEYS[1] },
    mode: pick(v.mode, ['level', 'time'] as const, fallback.mode),
    level: clampLevel(int(v.level, 1, 60, fallback.level)),
    time: int(v.time, 0, MOVE_TIMES_MS.length - 1, fallback.time),
  };
}

/** 保存した設定を読む。読めない項目は既定値にする。 */
export function loadSettings(): Settings {
  const base = defaultSettings();
  let raw: Record<string, unknown>;
  try {
    raw = JSON.parse(localStorage.getItem(KEY) ?? 'null') ?? {};
  } catch {
    return base;
  }
  const analysis = (raw.analysis ?? {}) as Record<string, unknown>;
  const newGame = (raw.newGame ?? {}) as Record<string, unknown>;
  const sides = Array.isArray(newGame.sides) ? newGame.sides : [];
  const view = (raw.boardView ?? {}) as Record<string, unknown>;
  return {
    lang: pick(raw.lang, ['ja', 'en'] as const, base.lang),
    showLegalMoves: bool(raw.showLegalMoves, base.showLegalMoves),
    ttMib: (TT_SIZES_MIB as readonly number[]).includes(raw.ttMib as number) ? (raw.ttMib as number) : base.ttMib,
    threads: int(raw.threads, 1, LOGICAL_CPUS, base.threads),
    analysis: {
      level: int(analysis.level, 1, 60, base.analysis.level),
      lossThreshold: int(analysis.lossThreshold, 1, 64, base.analysis.lossThreshold),
    },
    candidateValues: bool(raw.candidateValues, base.candidateValues),
    theme: pick(raw.theme, ['system', 'light', 'dark'] as const, base.theme),
    animation: pick(raw.animation, ['normal', 'short', 'off'] as const, base.animation),
    sound: bool(raw.sound, base.sound),
    volume: int(raw.volume, 0, 100, base.volume),
    newGame: {
      sides: [sideForm(sides[0], base.newGame.sides[0]), sideForm(sides[1], base.newGame.sides[1])],
      fromCurrent: bool(newGame.fromCurrent, false),
    },
    boardView: { turns: int(view.turns, 0, 3, 0), mirrored: bool(view.mirrored, false) },
    graphHeight: int(raw.graphHeight, GRAPH_HEIGHT_MIN, GRAPH_HEIGHT_MAX, base.graphHeight),
  };
}

let saved = '';

/** 変わっていれば保存する。 */
export function saveSettings(settings: Settings): void {
  const text = JSON.stringify(settings);
  if (text === saved) return;
  saved = text;
  try {
    localStorage.setItem(KEY, text);
  } catch {
    // 保存できなくても、このページを開いている間は設定が効く。
  }
}
