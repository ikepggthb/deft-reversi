// 手番ごとのプレイヤー（人間／AI）と AI の強さ。デスクトップ版の domain/player.rs と同じ値を使う。

import type { SearchSpec } from '../engine/protocol';

export const PRESET_KEYS = ['beginner', 'intermediate', 'advanced', 'expert', 'strongest'] as const;
export type PresetKey = (typeof PRESET_KEYS)[number];

const PRESET_LEVELS: Record<PresetKey, number> = {
  beginner: 1,
  intermediate: 3,
  advanced: 6,
  expert: 10,
  strongest: 24,
};

export const LEVEL_MIN = 1;
export const LEVEL_MAX = 60;

/** 時間指定のときに反復深化を続ける上限レベル。 */
export const TIMED_LEVEL = 40;

/** 1 手の思考時間の選択肢（ミリ秒）。 */
export const MOVE_TIMES_MS = [1000, 2000, 5000, 10000, 30000] as const;

export type Strength =
  | { kind: 'preset'; preset: PresetKey }
  | { kind: 'level'; level: number }
  | { kind: 'time'; ms: number };

export type Player = { kind: 'human' } | { kind: 'ai'; strength: Strength };

export const HUMAN: Player = { kind: 'human' };

export const DEFAULT_STRENGTH: Strength = { kind: 'preset', preset: 'intermediate' };

export function presetLevel(key: PresetKey): number {
  return PRESET_LEVELS[key];
}

export function isPresetKey(key: unknown): key is PresetKey {
  return typeof key === 'string' && (PRESET_KEYS as readonly string[]).includes(key);
}

export const clampLevel = (level: number) => Math.max(LEVEL_MIN, Math.min(LEVEL_MAX, Math.round(level)));

/** AI の強さからエンジンへ渡す探索指定を作る。 */
export function strengthSpec(strength: Strength): SearchSpec {
  switch (strength.kind) {
    case 'preset':
      return { level: presetLevel(strength.preset) };
    case 'level':
      return { level: clampLevel(strength.level) };
    case 'time':
      return { level: TIMED_LEVEL, timeMs: strength.ms };
  }
}
