// リバーシのルール。マスの番号はエンジンと同じく index = y * 8 + x（A1 = 0、H8 = 63）。

export const EMPTY = 0;
export const BLACK = 1;
export const WHITE = 2;
export type Side = typeof BLACK | typeof WHITE;
export type Cell = typeof EMPTY | Side;

/** 着手。0..63 はマス、PASS はパス。 */
export const PASS = -1;
export type Move = number;

export const opponent = (side: Side): Side => (side === BLACK ? WHITE : BLACK);

const DIRECTIONS: ReadonlyArray<readonly [number, number]> = [
  [-1, -1], [0, -1], [1, -1],
  [-1, 0], [1, 0],
  [-1, 1], [0, 1], [1, 1],
];

export class Position {
  private constructor(
    readonly cells: Readonly<Uint8Array>,
    readonly side: Side,
  ) {}

  static initial(): Position {
    const cells = new Uint8Array(64);
    cells[squareIndex('d4')] = WHITE;
    cells[squareIndex('e5')] = WHITE;
    cells[squareIndex('d5')] = BLACK;
    cells[squareIndex('e4')] = BLACK;
    return new Position(cells, BLACK);
  }

  static from(cells: ArrayLike<number>, side: Side): Position {
    return new Position(Uint8Array.from(cells), side);
  }

  at(square: number): Cell {
    return this.cells[square] as Cell;
  }

  /** square に打ったときに返る石のマス。打てなければ空配列。 */
  flips(square: number): number[] {
    if (this.cells[square] !== EMPTY) return [];
    const own = this.side;
    const other = opponent(own);
    const x0 = square % 8;
    const y0 = (square - x0) / 8;
    const result: number[] = [];
    for (const [dx, dy] of DIRECTIONS) {
      const line: number[] = [];
      let x = x0 + dx;
      let y = y0 + dy;
      while (x >= 0 && x < 8 && y >= 0 && y < 8 && this.cells[y * 8 + x] === other) {
        line.push(y * 8 + x);
        x += dx;
        y += dy;
      }
      if (line.length > 0 && x >= 0 && x < 8 && y >= 0 && y < 8 && this.cells[y * 8 + x] === own) {
        result.push(...line);
      }
    }
    return result;
  }

  private legal: readonly number[] | null = null;

  /** 合法手のマス（昇順）。局面は変わらないので、一度求めたものを使い回す。 */
  legalMoves(): readonly number[] {
    if (!this.legal) {
      const moves: number[] = [];
      for (let square = 0; square < 64; square++) {
        if (this.flips(square).length > 0) moves.push(square);
      }
      this.legal = moves;
    }
    return this.legal;
  }

  mustPass(): boolean {
    return this.legalMoves().length === 0 && !this.isTerminal();
  }

  isTerminal(): boolean {
    if (this.legalMoves().length > 0) return false;
    return this.passed().legalMoves().length === 0;
  }

  passed(): Position {
    return new Position(this.cells, opponent(this.side));
  }

  /** 着手後の局面。不正な手なら例外を投げる。 */
  play(move: Move): Position {
    if (move === PASS) {
      if (this.legalMoves().length > 0) throw new Error('pass is not legal here');
      return this.passed();
    }
    const flips = this.flips(move);
    if (flips.length === 0) throw new Error(`illegal move ${squareName(move)}`);
    const cells = Uint8Array.from(this.cells);
    cells[move] = this.side;
    for (const square of flips) cells[square] = this.side;
    return new Position(cells, opponent(this.side));
  }

  count(side: Side): number {
    let n = 0;
    for (const cell of this.cells) if (cell === side) n++;
    return n;
  }

  empties(): number {
    return 64 - this.count(BLACK) - this.count(WHITE);
  }

  /** 終局時の石差（黒から見た値）。空きマスは勝った側に加える。 */
  finalScore(): number {
    const black = this.count(BLACK);
    const white = this.count(WHITE);
    const empties = 64 - black - white;
    if (black > white) return black - white + empties;
    if (white > black) return black - white - empties;
    return 0;
  }

  /** 黒から見た石差（終局していなくても数える）。 */
  discDifference(): number {
    return this.count(BLACK) - this.count(WHITE);
  }

  /** エンジンと同じ文字列表現（64 マスを X＝黒、O＝白、-＝空きで並べ、空白の後に手番の X か O）。 */
  toString(): string {
    let text = '';
    for (const cell of this.cells) text += cell === BLACK ? 'X' : cell === WHITE ? 'O' : '-';
    return `${text} ${this.side === BLACK ? 'X' : 'O'}`;
  }

  /** {@link toString} の形式を読む。読めなければ null。 */
  static parse(text: string): Position | null {
    const match = /^([-XOxo.*]{64})\s+([XOxo])$/.exec(text.trim());
    if (!match) return null;
    const cells = Array.from(match[1], (c) => (c === 'X' || c === 'x' || c === '*' ? BLACK : c === 'O' || c === 'o' ? WHITE : EMPTY));
    return Position.from(cells, match[2].toUpperCase() === 'X' ? BLACK : WHITE);
  }

  /** エンジンへ渡すビットボード。 */
  bitboards(): { black: bigint; white: bigint } {
    let black = 0n;
    let white = 0n;
    for (let square = 0; square < 64; square++) {
      const bit = 1n << BigInt(square);
      if (this.cells[square] === BLACK) black |= bit;
      else if (this.cells[square] === WHITE) white |= bit;
    }
    return { black, white };
  }
}

export function squareName(square: number): string {
  return String.fromCharCode(97 + (square % 8)) + String(Math.floor(square / 8) + 1);
}

export function moveName(move: Move): string {
  return move === PASS ? 'pass' : squareName(move);
}

export function squareIndex(name: string): number {
  const s = name.trim().toLowerCase();
  const x = s.charCodeAt(0) - 97;
  const y = s.charCodeAt(1) - 49;
  if (s.length !== 2 || x < 0 || x > 7 || y < 0 || y > 7) throw new Error(`bad square ${name}`);
  return y * 8 + x;
}

export function parseMove(name: string): Move {
  return name.trim().toLowerCase() === 'pass' ? PASS : squareIndex(name);
}
