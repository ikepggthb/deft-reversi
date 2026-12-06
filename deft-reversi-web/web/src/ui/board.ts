// 盤面の描画（キャンバス）。デスクトップ版の ui/board.rs と同じ寸法と色で描く。
//
// 盤の上に列、左に行の座標を書き、盤は外枠 2px・マスの間 1px の線で区切る。石はマスの 0.8 倍の円。

import type { Reading } from '../engine/protocol';
import { BLACK, WHITE, type Position, type Side } from '../game/rules';
import type { FlipAnimation } from './animation';
import { readingMark, signed } from './format';
import { squareAt, type BoardView } from './settings';

/** 座標の幅。 */
export const LABEL = 18;

export const COLORS = {
  board: '#2e7d4f',
  boardHover: '#358a5a',
  boardLine: '#1b4d30',
  black: '#111111',
  white: '#f4f4f4',
  legalDot: '#85b7eb',
  lastMove: '#e24b4a',
  focusRing: '#fac775',
  candidateMark: '#9fc2ad',
  candidateText: '#d8e8de',
};

export interface Candidate {
  score: number;
  reading: Reading | null;
}

export interface BoardScene {
  position: Position;
  view: BoardView;
  lastMove: number | null;
  nextMove: number | null;
  /** 打てる手に印を付けてクリックを受け付けるか。 */
  playable: boolean;
  showLegal: boolean;
  /** 解析中なら、打てる手の評価値（なければ null）。 */
  candidates: Map<number, Candidate> | null;
  showValues: boolean;
  hover: number | null;
  cursor: number | null;
  animation: FlipAnimation | null;
  /** 文字色（座標）。 */
  labelColor: string;
}

/** 盤の外寸（座標を含む）。 */
export const boardSize = (cell: number) => LABEL + 8 * cell + 11;

/** キャンバス上の点にあるマス。盤の外なら null。 */
export function squareAtPoint(view: BoardView, cell: number, px: number, py: number): number | null {
  const x = Math.floor((px - LABEL - 2) / (cell + 1));
  const y = Math.floor((py - LABEL - 2) / (cell + 1));
  if (x < 0 || x > 7 || y < 0 || y > 7) return null;
  return squareAt(view, x, y);
}

/** キャンバスの大きさを合わせる。高精細の画面ではその倍率で描く。 */
export function prepareCanvas(canvas: HTMLCanvasElement, width: number, height: number): CanvasRenderingContext2D {
  const ratio = window.devicePixelRatio || 1;
  const w = Math.round(width * ratio);
  const hgt = Math.round(height * ratio);
  if (canvas.width !== w || canvas.height !== hgt) {
    canvas.width = w;
    canvas.height = hgt;
  }
  canvas.style.width = `${width}px`;
  canvas.style.height = `${height}px`;
  const context = canvas.getContext('2d')!;
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  context.clearRect(0, 0, width, height);
  return context;
}

const FONT = '"Segoe UI", system-ui, -apple-system, "Hiragino Sans", "Noto Sans JP", sans-serif';

/** 座標と盤の枠を描き、マスの左上の座標を返す関数を返す。 */
export function drawFrame(context: CanvasRenderingContext2D, view: BoardView, cell: number, labelColor: string): (x: number, y: number) => [number, number] {
  const size = boardSize(cell);
  context.fillStyle = labelColor;
  context.font = `12px ${FONT}`;
  context.textAlign = 'center';
  context.textBaseline = 'middle';
  const lineLabel = (a: number, b: number) => (a % 8 === b % 8 ? String.fromCharCode(97 + (a % 8)) : String(Math.floor(a / 8) + 1));
  for (let i = 0; i < 8; i++) {
    const center = LABEL + 2 + i * (cell + 1) + cell / 2;
    context.fillText(lineLabel(squareAt(view, i, 0), squareAt(view, i, 1)), center, LABEL / 2);
    context.fillText(lineLabel(squareAt(view, 0, i), squareAt(view, 1, i)), LABEL / 2, center);
  }
  context.fillStyle = COLORS.boardLine;
  context.fillRect(LABEL, LABEL, size - LABEL, size - LABEL);
  return (x, y) => [LABEL + 2 + x * (cell + 1), LABEL + 2 + y * (cell + 1)];
}

export function drawDisc(context: CanvasRenderingContext2D, cx: number, cy: number, width: number, height: number, color: string): void {
  context.fillStyle = color;
  context.beginPath();
  context.ellipse(cx, cy, width / 2, height / 2, 0, 0, Math.PI * 2);
  context.fill();
}

const sideColor = (side: Side) => (side === BLACK ? COLORS.black : COLORS.white);

export function drawBoard(canvas: HTMLCanvasElement, cell: number, scene: BoardScene): void {
  const size = boardSize(cell);
  const context = prepareCanvas(canvas, size, size);
  const origin = drawFrame(context, scene.view, cell, scene.labelColor);
  const { position } = scene;
  const legal = new Set(position.legalMoves());
  const best = scene.candidates && scene.candidates.size > 0 ? Math.max(...[...scene.candidates.values()].map((c) => c.score)) : null;

  for (let y = 0; y < 8; y++) {
    for (let x = 0; x < 8; x++) {
      const square = squareAt(scene.view, x, y);
      const [left, top] = origin(x, y);
      const cx = left + cell / 2;
      const cy = top + cell / 2;
      const cellSide = position.at(square);
      const clickable = cellSide === 0 && scene.playable && legal.has(square);
      context.fillStyle = clickable && scene.hover === square ? COLORS.boardHover : COLORS.board;
      context.fillRect(left, top, cell, cell);

      if (cellSide === 0 && scene.nextMove === square) {
        context.strokeStyle = COLORS.focusRing;
        context.lineWidth = 2;
        context.beginPath();
        context.arc(cx, cy, cell * 0.4 - 1, 0, Math.PI * 2);
        context.stroke();
      }

      if (cellSide === BLACK || cellSide === WHITE) {
        const frame = scene.animation?.frame(square) ?? null;
        const d = cell * 0.8;
        if (frame?.kind === 'growing') drawDisc(context, cx, cy, d * frame.size, d * frame.size, sideColor(cellSide));
        else if (frame?.kind === 'turning') drawDisc(context, cx, cy, d * frame.width, d, sideColor(frame.color));
        else drawDisc(context, cx, cy, d, d, sideColor(cellSide));
        if (scene.lastMove === square) {
          const dot = cell * 0.16;
          drawDisc(context, left + cell - cell * 0.06 - dot / 2, top + cell - cell * 0.06 - dot / 2, dot, dot, COLORS.lastMove);
        }
      } else if (clickable) {
        const value = scene.showValues ? scene.candidates?.get(square) : undefined;
        if (value) {
          const exact = !!value.reading && value.reading.depth === null && value.reading.selectivity === 100;
          const mark = value.reading ? readingMark(value.reading) : null;
          const valueSize = cell * 0.3;
          const markSize = cell * 0.16;
          const total = valueSize + (mark ? cell * 0.18 : 0);
          context.textAlign = 'center';
          context.textBaseline = 'middle';
          context.fillStyle = value.score === best ? COLORS.focusRing : COLORS.candidateText;
          context.font = `500 ${valueSize}px ${FONT}`;
          context.fillText(signed(value.score), cx, cy - total / 2 + valueSize / 2);
          if (mark) {
            context.fillStyle = exact ? COLORS.candidateText : COLORS.candidateMark;
            context.font = `${exact ? '500 ' : ''}${markSize}px ${FONT}`;
            context.fillText(mark, cx, cy + total / 2 - (cell * 0.18) / 2);
          }
        } else if (scene.showLegal || scene.candidates) {
          const dot = cell * 0.2;
          drawDisc(context, cx, cy, dot, dot, COLORS.legalDot);
        }
      }

      if (scene.cursor === square) {
        context.strokeStyle = COLORS.focusRing;
        context.lineWidth = 2;
        context.strokeRect(left + 1, top + 1, cell - 2, cell - 2);
      }
    }
  }
}
