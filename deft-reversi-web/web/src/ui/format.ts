// 数値や読みの表示。デスクトップ版の ui/format.rs と同じ書き方。

import type { Reading } from '../engine/protocol';
import type { Strength } from '../game/players';
import { s } from './i18n';

/** 符号付きの石差。負は全角のマイナス、0 は符号なし。 */
export function signed(value: number): string {
  if (value > 0) return `+${value}`;
  if (value < 0) return `−${-value}`;
  return '0';
}

export function readingText(reading: Reading): string {
  const t = s();
  if (reading.depth !== null) return reading.selectivity === 100 ? t.depth(reading.depth) : `${t.depth(reading.depth)} @ ${reading.selectivity}%`;
  return reading.selectivity === 100 ? t.exact : `${t.selectiveEndgame} @ ${reading.selectivity}%`;
}

/** 盤上や一覧に添える短い読みの印（d24@83%、END@100% など）。 */
export function readingMark(reading: Reading): string {
  return reading.depth !== null ? `d${reading.depth}@${reading.selectivity}%` : `END@${reading.selectivity}%`;
}

export function nodesText(nodes: number): string {
  if (nodes >= 1e9) return `${(nodes / 1e9).toFixed(1)} G`;
  if (nodes >= 1e6) return `${(nodes / 1e6).toFixed(1)} M`;
  if (nodes >= 1e3) return `${(nodes / 1e3).toFixed(0)} K`;
  return String(nodes);
}

export function strengthLabel(strength: Strength): string {
  switch (strength.kind) {
    case 'preset':
      return s().preset(strength.preset);
    case 'level':
      return `Lv ${strength.level}`;
    case 'time':
      return s().seconds(Math.round(strength.ms / 1000));
  }
}

/** 読み筋の 2 手目以降。 */
export function pvTail(pv: readonly string[]): string {
  return pv.slice(1).join(' ');
}
