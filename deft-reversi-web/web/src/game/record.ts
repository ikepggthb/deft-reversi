// 対局棋譜ファイル v1（.dreversi、UTF-8 JSON）。デスクトップ版の persistence/record.rs と同じ形式。
//
// 初期局面と着手列を正とし、status と outcome は外から中身を見やすくするための参考情報として書く。
// 読み込むときは着手列を 1 手ずつ並べ直して、不正な手や矛盾がないかを確かめる。

import { History } from './history';
import { HUMAN, clampLevel, isPresetKey, presetLevel, type Player, type Strength } from './players';
import { BLACK, PASS, Position, WHITE, moveName, parseMove } from './rules';

export const FORMAT = 'deft-reversi-record';
export const SCHEMA_VERSION = 1;
/** 読み込むファイルの大きさの上限（1 MiB）。 */
export const MAX_BYTES = 1024 * 1024;
/** 1 局の着手（パスを含む）の上限。 */
const MAX_ACTIONS = 200;

export interface GameInfo {
  id: string;
  createdAt: string;
}

/** RFC 3339 の UTC 時刻（秒まで）。 */
export function rfc3339(date: Date = new Date()): string {
  return date.toISOString().replace(/\.\d{3}Z$/, 'Z');
}

export function newGameInfo(): GameInfo {
  const millis = Date.now();
  const salt = crypto.getRandomValues(new Uint16Array(1))[0];
  return {
    id: millis.toString(16).padStart(12, '0') + salt.toString(16).padStart(4, '0'),
    createdAt: rfc3339(new Date(millis)),
  };
}

export function validId(id: unknown): id is string {
  return typeof id === 'string' && id.length >= 1 && id.length <= 32 && /^[0-9a-fA-F]+$/.test(id);
}

type PlayerV1 = { kind: 'human' } | { kind: 'ai'; preset?: string; level?: number; time_limit_ms?: number };

export interface RecordV1 {
  format: string;
  schema_version: number;
  game_id: string;
  created_at: string;
  updated_at: string;
  initial_position: string;
  actions: string[];
  cursor: number;
  action_groups: number[];
  players: { black: PlayerV1; white: PlayerV1 };
  status: 'playing' | 'finished';
  outcome: { black: number; white: number } | null;
  engine: { version: string; model: string };
}

export interface LoadedGame {
  game: GameInfo;
  players: [Player, Player];
  history: History;
}

export interface ParsedRecord {
  loaded: LoadedGame;
  updatedAt: string;
  outcome: [number, number] | null;
}

export type LoadError =
  | { kind: 'tooLarge' }
  | { kind: 'notJson'; detail: string }
  | { kind: 'notARecord' }
  | { kind: 'newerVersion'; version: number }
  | { kind: 'invalid'; detail: string };

export function loadErrorText(error: LoadError): string {
  switch (error.kind) {
    case 'tooLarge':
      return `the file is larger than ${MAX_BYTES} bytes`;
    case 'notJson':
      return `not a valid file: ${error.detail}`;
    case 'notARecord':
      return 'not a deft-reversi record';
    case 'newerVersion':
      return `made by a newer version (schema ${error.version})`;
    case 'invalid':
      return `a broken record: ${error.detail}`;
  }
}

function playerV1(player: Player): PlayerV1 {
  if (player.kind === 'human') return { kind: 'human' };
  const s = player.strength;
  switch (s.kind) {
    // 外部のリーダーでも強さが分かるよう、プリセットでも対応するレベルを書く。
    case 'preset':
      return { kind: 'ai', preset: s.preset, level: presetLevel(s.preset) };
    case 'level':
      return { kind: 'ai', level: s.level };
    case 'time':
      return { kind: 'ai', time_limit_ms: s.ms };
  }
}

function playerFrom(value: unknown): Player {
  if (!value || typeof value !== 'object') throw invalid('a bad player');
  const p = value as Record<string, unknown>;
  if (p.kind === 'human') return HUMAN;
  if (p.kind !== 'ai') throw invalid('a bad player');
  let strength: Strength;
  const ms = p.time_limit_ms;
  const level = p.level;
  if (isPresetKey(p.preset)) strength = { kind: 'preset', preset: p.preset };
  else if (typeof ms === 'number' && Number.isInteger(ms) && ms >= 1 && ms <= 3_600_000) strength = { kind: 'time', ms };
  else if (typeof level === 'number' && Number.isInteger(level) && level >= 1 && level <= 60) strength = { kind: 'level', level: clampLevel(level) };
  else throw invalid('an AI without a strength');
  return { kind: 'ai', strength };
}

class RecordError extends Error {
  constructor(readonly error: LoadError) {
    super(loadErrorText(error));
  }
}

const invalid = (detail: string) => new RecordError({ kind: 'invalid', detail });

/** 終局していれば、空きマスを勝った側に加えた石数。 */
export function outcomeOf(position: Position): { black: number; white: number } | null {
  if (!position.isTerminal()) return null;
  let black = position.count(BLACK);
  let white = position.count(WHITE);
  const empties = 64 - black - white;
  if (black > white) black += empties;
  else if (white > black) white += empties;
  return { black, white };
}

export function buildRecord(game: GameInfo, players: [Player, Player], history: History, engine: { version: string; model: string }): RecordV1 {
  const last = history.position(history.actions.length);
  const outcome = outcomeOf(last);
  return {
    format: FORMAT,
    schema_version: SCHEMA_VERSION,
    game_id: game.id,
    created_at: game.createdAt,
    updated_at: rfc3339(),
    initial_position: history.position(0).toString(),
    actions: history.actions.map(moveName),
    cursor: history.cursor,
    action_groups: [...history.groups],
    players: { black: playerV1(players[0]), white: playerV1(players[1]) },
    status: outcome ? 'finished' : 'playing',
    outcome,
    engine,
  };
}

export function recordJson(record: RecordV1): string {
  return JSON.stringify(record, null, 2);
}

/** JSON を確かめて読む。読めなければ LoadError を返す。 */
export function parseRecord(text: string): ParsedRecord | LoadError {
  if (new TextEncoder().encode(text).length > MAX_BYTES) return { kind: 'tooLarge' };
  let value: unknown;
  try {
    value = JSON.parse(text);
  } catch (error) {
    return { kind: 'notJson', detail: error instanceof Error ? error.message : String(error) };
  }
  if (!value || typeof value !== 'object') return { kind: 'notJson', detail: 'not an object' };
  const r = value as Record<string, unknown>;
  if (typeof r.format !== 'string' || typeof r.schema_version !== 'number') return { kind: 'notJson', detail: 'missing format or schema_version' };
  if (r.format !== FORMAT) return { kind: 'notARecord' };
  if (r.schema_version > SCHEMA_VERSION) return { kind: 'newerVersion', version: r.schema_version };
  if (r.schema_version < SCHEMA_VERSION) return { kind: 'invalid', detail: 'unsupported schema version' };
  try {
    return load(r);
  } catch (error) {
    if (error instanceof RecordError) return error.error;
    return { kind: 'invalid', detail: error instanceof Error ? error.message : String(error) };
  }
}

export function isLoadError(value: ParsedRecord | LoadError): value is LoadError {
  return 'kind' in value;
}

function load(r: Record<string, unknown>): ParsedRecord {
  const str = (key: string) => {
    if (typeof r[key] !== 'string') throw new RecordError({ kind: 'notJson', detail: `missing field \`${key}\`` });
    return r[key] as string;
  };
  const gameId = str('game_id');
  const createdAt = str('created_at');
  const updatedAt = str('updated_at');
  if (!validId(gameId)) throw invalid('a bad game id');
  const actions = r.actions;
  const groups = r.action_groups;
  const cursor = r.cursor;
  if (!Array.isArray(actions) || !actions.every((a) => typeof a === 'string')) throw new RecordError({ kind: 'notJson', detail: 'bad `actions`' });
  if (!Array.isArray(groups) || !groups.every((g) => typeof g === 'number')) throw new RecordError({ kind: 'notJson', detail: 'bad `action_groups`' });
  if (typeof cursor !== 'number') throw new RecordError({ kind: 'notJson', detail: 'bad `cursor`' });
  if (actions.length > MAX_ACTIONS) throw invalid('too many actions');
  const initial = Position.parse(str('initial_position'));
  if (!initial) throw invalid('a bad initial position');
  const moves = actions.map((a: string) => {
    try {
      return parseMove(a);
    } catch {
      throw invalid('a bad action');
    }
  });
  let history: History;
  try {
    history = History.restore(initial, moves, groups as number[], cursor);
  } catch (error) {
    throw invalid(error instanceof Error ? error.message : String(error));
  }
  const players = r.players as Record<string, unknown> | undefined;
  if (!players || typeof players !== 'object') throw new RecordError({ kind: 'notJson', detail: 'missing field `players`' });
  const outcome = r.outcome as { black?: unknown; white?: unknown } | null | undefined;
  return {
    loaded: { game: { id: gameId, createdAt }, players: [playerFrom(players.black), playerFrom(players.white)], history },
    updatedAt,
    outcome: outcome && typeof outcome.black === 'number' && typeof outcome.white === 'number' ? [outcome.black, outcome.white] : null,
  };
}

/** 初期局面から打たれた手数（石の増分）。 */
export function movesPlayed(history: History): number {
  return history.actions.filter((a) => a !== PASS).length;
}
