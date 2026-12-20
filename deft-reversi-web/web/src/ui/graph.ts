// 評価値の推移グラフの描画。デスクトップ版の ui/analysis_panel.rs（paint_graph）と同じ描き方。

import { prepareCanvas } from './board';
import { colors } from './theme';

export interface GraphLine {
  values: (number | null)[];
  /** この手目から描く（検討中の分岐より前は本譜と同じなので描かない）。 */
  from: number;
  color: string;
}

/** 目盛りの範囲と間隔。 */
export function graphScale(largest: number): [number, number] {
  const l = Math.max(1, largest);
  const step = l <= 8 ? 2 : l <= 20 ? 4 : l <= 40 ? 10 : 20;
  const range = Math.max(4, Math.min(64, Math.ceil(l / step) * step));
  return [range, step];
}

export interface GraphScene {
  slots: number;
  scale: [number, number];
  lines: GraphLine[];
  marked: { k: number; value: number; color: string }[];
  hover: number | null;
  cursor: number;
}

export function paintGraph(canvas: HTMLCanvasElement, width: number, height: number, scene: GraphScene): void {
  const context = prepareCanvas(canvas, width, height);
  const c = colors();
  const { slots } = scene;
  const [range, step] = scene.scale;
  const half = height / 2;
  const slot = width / slots;
  const x = (k: number) => slot * (k + 0.5);
  const y = (v: number) => half - half * (v / range);

  const column = (k: number, color: string) => {
    context.fillStyle = color;
    context.fillRect(slot * k, 0, slot, height);
  };
  if (scene.hover !== null) column(scene.hover, c.hover);
  column(scene.cursor, c.selected);

  const rule = (top: number, color: string) => {
    context.fillStyle = color;
    context.fillRect(0, Math.round(top), width, 1);
  };
  for (let v = step; v < range; v += step) {
    rule(y(v), c.hairline);
    rule(y(-v), c.hairline);
  }
  rule(half, c.border);
  for (let k = 10; k < slots; k += 10) {
    context.fillStyle = c.hairline;
    context.fillRect(Math.round(x(k)), 0, 1, height);
  }

  const dot = (k: number, v: number, r: number, color: string) => {
    context.fillStyle = color;
    context.beginPath();
    context.arc(x(k), y(v), r, 0, Math.PI * 2);
    context.fill();
  };
  for (const line of scene.lines) {
    context.strokeStyle = line.color;
    context.lineWidth = 2;
    context.lineJoin = 'round';
    context.beginPath();
    let drawing = false;
    line.values.forEach((value, k) => {
      if (k < line.from) return;
      if (value === null) {
        drawing = false;
        return;
      }
      if (drawing) context.lineTo(x(k), y(value));
      else context.moveTo(x(k), y(value));
      drawing = true;
    });
    context.stroke();
    line.values.forEach((value, k) => {
      if (k >= line.from && value !== null) dot(k, value, 2.5, line.color);
    });
  }
  for (const m of scene.marked) dot(m.k, m.value, 4, m.color);
}
