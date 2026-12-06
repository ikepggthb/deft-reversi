// 石を置いて返す動き。デスクトップ版の ui/animation.rs と同じ時間と動き方。

import { opponent, type Position, type Side } from '../game/rules';

const PLACE_MS = 140;
const FLIP_MS = 260;
const STAGGER_MS = 35;

export type Frame = { kind: 'growing'; size: number } | { kind: 'turning'; width: number; color: Side };

const easeOut = (t: number) => 1 - (1 - t) ** 3;
const easeInOut = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);

export class FlipAnimation {
  private readonly flips: Map<number, number>;
  private readonly from: Side;
  private readonly start = performance.now();
  private readonly length: number;

  private constructor(
    private readonly placed: number,
    flips: Map<number, number>,
    from: Side,
    private readonly scale: number,
  ) {
    this.flips = flips;
    this.from = from;
    this.length = Math.max(0, ...flips.values()) + FLIP_MS * scale;
  }

  /** before で square に打ったときの動き。動かさない設定（scale 0）なら null。 */
  static create(before: Position, square: number, scale: number): FlipAnimation | null {
    const flipped = before.flips(square);
    if (flipped.length === 0 || scale <= 0) return null;
    const [x0, y0] = [square % 8, Math.floor(square / 8)];
    const flips = new Map<number, number>();
    for (const s of flipped) {
      const distance = Math.max(Math.abs((s % 8) - x0), Math.abs(Math.floor(s / 8) - y0));
      flips.set(s, (PLACE_MS * 0.5 + STAGGER_MS * (distance - 1)) * scale);
    }
    return new FlipAnimation(square, flips, opponent(before.side), scale);
  }

  private elapsed(): number {
    return performance.now() - this.start;
  }

  done(): boolean {
    return this.elapsed() >= this.length;
  }

  frame(square: number): Frame | null {
    const now = this.elapsed();
    if (square === this.placed) {
      const t = Math.min(1, Math.max(0, now / (PLACE_MS * this.scale)));
      return t < 1 ? { kind: 'growing', size: 0.55 + 0.45 * easeOut(t) } : null;
    }
    const at = this.flips.get(square);
    if (at === undefined) return null;
    const raw = Math.min(1, Math.max(0, (now - at) / (FLIP_MS * this.scale)));
    if (raw >= 1) return null;
    const t = easeInOut(raw);
    return { kind: 'turning', width: Math.max(0.06, Math.abs(Math.cos(Math.PI * t))), color: t < 0.5 ? this.from : opponent(this.from) };
  }
}
