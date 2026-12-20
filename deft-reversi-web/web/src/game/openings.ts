// 定石名。デスクトップ版と同じ一覧（assets/openings.txt）から、初手を f5 にそろえて最長一致で引く。

import list from '../assets/openings.txt?raw';
import { PASS, type Move } from './rules';

interface Opening {
  name: string;
  moves: number[];
}

let openings: Opening[] | null = null;

function parseSquare(text: string): number | null {
  const x = text.charCodeAt(0) - 97;
  const y = text.charCodeAt(1) - 49;
  return text.length === 2 && x >= 0 && x < 8 && y >= 0 && y < 8 ? y * 8 + x : null;
}

function load(): Opening[] {
  if (openings) return openings;
  openings = [];
  for (const raw of list.split('\n')) {
    const line = raw.trim();
    if (!line || line.startsWith('//')) continue;
    const eq = line.lastIndexOf('=');
    if (eq < 0) continue;
    const text = line.slice(eq + 1).trim().toLowerCase();
    if (text.length % 2 !== 0) continue;
    const moves: number[] = [];
    for (let i = 0; i < text.length; i += 2) {
      const square = parseSquare(text.slice(i, i + 2));
      if (square === null) break;
      moves.push(square);
    }
    if (moves.length * 2 !== text.length) continue;
    openings.push({ name: line.slice(0, eq).trim(), moves });
  }
  return openings;
}

/** 初手を f5 に移す盤面の変換。初手が初期配置からの合法手でなければ null。 */
function toF5(first: number): ((square: number) => number) | null {
  const [x, y] = [first % 8, Math.floor(first / 8)];
  const at = (x: number, y: number) => y * 8 + x;
  if (x === 5 && y === 4) return (s) => s;
  if (x === 2 && y === 3) return (s) => at(7 - (s % 8), 7 - Math.floor(s / 8));
  if (x === 4 && y === 5) return (s) => at(Math.floor(s / 8), s % 8);
  if (x === 3 && y === 2) return (s) => at(7 - Math.floor(s / 8), 7 - (s % 8));
  return null;
}

/** 初期局面からの着手列に当てはまる最も長い定石の名前。 */
export function openingName(moves: readonly Move[]): string | null {
  const first = moves[0];
  if (first === undefined || first === PASS) return null;
  const turn = toF5(first);
  if (!turn) return null;
  const line: number[] = [];
  for (const move of moves) {
    if (move === PASS) break;
    line.push(turn(move));
  }
  let best: Opening | null = null;
  for (const opening of load()) {
    if (opening.moves.length > line.length || (best && opening.moves.length <= best.moves.length)) continue;
    if (opening.moves.every((m, i) => line[i] === m)) best = opening;
  }
  return best?.name ?? null;
}
