// 対局の自動保存と一覧（localStorage）。デスクトップ版の services/storage.rs に当たる。
//
// 1 局を 1 つのキー（deft-reversi.game.<対局ID>）に .dreversi と同じ JSON で保存する。
// 着手のたびに書かず、操作が落ち着いてから（または一定時間ごとに）まとめて書く。

import { isLoadError, parseRecord, recordJson, type LoadError, type ParsedRecord, type RecordV1 } from '../game/record';
import { movesPlayed } from '../game/record';
import type { Player } from '../game/players';

const PREFIX = 'deft-reversi.game.';
/** 最後の変更からこの時間たったら書く。 */
const QUIET_MS = 800;
/** 変更が続いても、最初の変更からこの時間たったら書く。 */
const MAX_DELAY_MS = 4000;

export interface GameSummary {
  id: string;
  updatedAt: string;
  players: [Player, Player];
  moves: number;
  outcome: [number, number] | null;
}

let pending: { record: RecordV1; first: number; timer: number } | null = null;

function write(record: RecordV1): string | null {
  try {
    localStorage.setItem(PREFIX + record.game_id, recordJson(record));
    return null;
  } catch (error) {
    return error instanceof Error ? error.message : String(error);
  }
}

/** 保存待ちの対局をすぐに書く。書けなければ理由を返す。 */
export function flushGame(): string | null {
  if (!pending) return null;
  const { record, timer } = pending;
  clearTimeout(timer);
  pending = null;
  return write(record);
}

/** 対局を保存する（少し待ってから書く）。onError は書けなかったときに呼ぶ。 */
export function saveGame(record: RecordV1, onError: (id: string, error: string) => void): void {
  const now = Date.now();
  if (pending && pending.record.game_id !== record.game_id) {
    const previous = pending.record.game_id;
    const error = flushGame();
    if (error) onError(previous, error);
  }
  const first = pending?.first ?? now;
  if (pending) clearTimeout(pending.timer);
  const delay = Math.max(0, Math.min(QUIET_MS, first + MAX_DELAY_MS - now));
  pending = {
    record,
    first,
    timer: window.setTimeout(() => {
      const error = flushGame();
      if (error) onError(record.game_id, error);
    }, delay),
  };
}

function gameKeys(): string[] {
  const keys: string[] = [];
  for (let i = 0; i < localStorage.length; i++) {
    const key = localStorage.key(i);
    if (key?.startsWith(PREFIX)) keys.push(key);
  }
  return keys;
}

function read(key: string): ParsedRecord | null {
  const text = localStorage.getItem(key);
  if (text === null) return null;
  const parsed = parseRecord(text);
  return isLoadError(parsed) ? null : parsed;
}

/** 保存した対局を新しい順に並べる。 */
export function listGames(): GameSummary[] {
  flushGame();
  const games: GameSummary[] = [];
  for (const key of gameKeys()) {
    const parsed = read(key);
    if (!parsed) continue;
    const { game, players, history } = parsed.loaded;
    games.push({ id: game.id, updatedAt: parsed.updatedAt, players, moves: movesPlayed(history), outcome: parsed.outcome });
  }
  return games.sort((a, b) => (a.updatedAt < b.updatedAt ? 1 : a.updatedAt > b.updatedAt ? -1 : 0));
}

export function loadGame(id: string): ParsedRecord | LoadError {
  flushGame();
  const text = localStorage.getItem(PREFIX + id);
  if (text === null) return { kind: 'invalid', detail: 'the game is gone' };
  return parseRecord(text);
}

/** 最後に更新した対局（起動時に続きから始めるため）。 */
export function newestGame(): ParsedRecord | null {
  const newest = listGames()[0];
  return newest ? read(PREFIX + newest.id) : null;
}

export function deleteGame(id: string): void {
  if (pending?.record.game_id === id) {
    clearTimeout(pending.timer);
    pending = null;
  } else {
    flushGame();
  }
  localStorage.removeItem(PREFIX + id);
}
