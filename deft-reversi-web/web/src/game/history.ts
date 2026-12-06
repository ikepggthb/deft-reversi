// 対局の手順と、待った・やり直しの単位（グループ）。デスクトップ版の domain/history.rs と同じ動きをする。
//
// 打つ手がなくなったときのパスは自動で記録する。待ったは「人間の 1 手と、それに続く AI の応手やパス」を
// 1 グループとして戻す。

import { PASS, Position, type Move, parseMove, moveName } from './rules';

/** 'new' は新しいグループを始め、'join' は直前のグループに含める。 */
export type Grouping = 'new' | 'join';

export class History {
  private constructor(
    private positions: Position[],
    private moves: Move[],
    private groupStarts: number[],
    private index: number,
  ) {}

  static start(initial: Position): History {
    const history = new History([initial], [], [], 0);
    history.passIfForced();
    return history;
  }

  /** 保存した手順から作り直す。手順に矛盾があれば理由を投げる。 */
  static restore(initial: Position, moves: Move[], groups: number[], cursor: number): History {
    const positions = [initial];
    for (const move of moves) {
      const position = positions[positions.length - 1];
      const forced = !position.isTerminal() && position.mustPass();
      if (forced !== (move === PASS)) throw new Error('a pass where a move was possible, or a missing pass');
      try {
        positions.push(position.play(move));
      } catch {
        throw new Error('an illegal move');
      }
    }
    const last = positions[positions.length - 1];
    if (!last.isTerminal() && last.mustPass()) throw new Error('the record ends before a forced pass');
    const ascending = groups.every((g, i) => i === 0 || groups[i - 1] < g);
    const inRange = groups.every((g) => Number.isInteger(g) && g >= 0 && g < moves.length);
    const starts = moves.length === 0 || groups[0] === 0;
    if (!ascending || !inRange || !starts) throw new Error('bad undo groups');
    if (!Number.isInteger(cursor) || cursor < 0 || cursor > moves.length) throw new Error('the cursor is past the record');
    return new History(positions, [...moves], [...groups], cursor);
  }

  clone(): History {
    return new History([...this.positions], [...this.moves], [...this.groupStarts], this.index);
  }

  get cursor(): number {
    return this.index;
  }

  get actions(): readonly Move[] {
    return this.moves;
  }

  get groups(): readonly number[] {
    return this.groupStarts;
  }

  current(): Position {
    return this.positions[this.index];
  }

  position(index: number): Position {
    return this.positions[index];
  }

  /** 直前の着手のマス。直前がパスならその前の手（2 手まで遡る）。 */
  lastMove(): number | null {
    for (let i = this.index - 1; i >= Math.max(0, this.index - 2); i--) {
      if (this.moves[i] !== PASS) return this.moves[i];
    }
    return null;
  }

  /** 現在位置の次に記録されている着手のマス（棋譜を戻して見ているとき）。 */
  nextMove(): number | null {
    for (let i = this.index; i < Math.min(this.moves.length, this.index + 2); i++) {
      if (this.moves[i] !== PASS) return this.moves[i];
    }
    return null;
  }

  /** 現在位置から着手する。それより先の手順は捨てる。不正な手なら例外を投げる。 */
  play(move: Move, grouping: Grouping): void {
    const next = this.current().play(move);
    this.moves.length = this.index;
    this.positions.length = this.index + 1;
    const cursor = this.index;
    this.groupStarts = this.groupStarts.filter((start) => start < cursor);
    this.push(move, next, grouping);
    this.passIfForced();
  }

  private passIfForced(): void {
    const position = this.current();
    if (!position.isTerminal() && position.mustPass()) this.push(PASS, position.play(PASS), 'join');
  }

  private push(move: Move, next: Position, grouping: Grouping): void {
    if (grouping === 'new' || this.groupStarts.length === 0) this.groupStarts.push(this.moves.length);
    this.moves.push(move);
    this.positions.push(next);
    this.index = this.moves.length;
  }

  undo(): boolean {
    for (let i = this.groupStarts.length - 1; i >= 0; i--) {
      if (this.groupStarts[i] < this.index) {
        this.index = this.groupStarts[i];
        return true;
      }
    }
    return false;
  }

  redo(): boolean {
    if (!this.canRedo()) return false;
    this.index = this.groupStarts.find((start) => start > this.index) ?? this.moves.length;
    return true;
  }

  /** steps 手進める（負なら戻る）。パスの直後では止まらない。 */
  step(steps: number): boolean {
    const start = this.index;
    for (let n = 0; n < Math.abs(steps); n++) {
      if (steps < 0) {
        while (this.index > 0) {
          this.index--;
          if (!this.afterPass(this.index)) break;
        }
      } else {
        while (this.index < this.moves.length) {
          this.index++;
          if (!this.afterPass(this.index) || this.index === this.moves.length) break;
        }
      }
    }
    return this.index !== start;
  }

  private afterPass(index: number): boolean {
    return index > 0 && this.moves[index - 1] === PASS;
  }

  /** 現在位置の次がパスなら、パスの後まで進める。 */
  advancePass(): boolean {
    if (this.moves[this.index] !== PASS || this.index >= this.moves.length) return false;
    this.index++;
    return true;
  }

  goTo(index: number): boolean {
    const target = Math.max(0, Math.min(index, this.moves.length));
    const moved = target !== this.index;
    this.index = target;
    return moved;
  }

  canRedo(): boolean {
    return this.index < this.moves.length;
  }
}

/** 着手列を f5d6c3… の形にする（パスは書かない）。 */
export function transcript(moves: readonly Move[]): string {
  return moves.filter((m) => m !== PASS).map(moveName).join('');
}

/**
 * 初期局面からの棋譜を読む。英数字以外は無視し、2 文字ずつ 1 手として読む。
 * 打てない手があれば、その手が何手目か（1 から数える）を投げる代わりに返す。
 */
export function parseTranscript(text: string): History | number {
  const chars = Array.from(text.normalize('NFKC'))
    .filter((c) => /^[0-9a-zA-Z]$/.test(c))
    .map((c) => c.toLowerCase());
  const history = History.start(Position.initial());
  for (let i = 0; i < chars.length; i += 2) {
    const pair = chars.slice(i, i + 2).join('');
    try {
      const move = parseMove(pair);
      if (move === PASS) return i / 2 + 1;
      history.play(move, 'new');
    } catch {
      return i / 2 + 1;
    }
  }
  return history;
}
