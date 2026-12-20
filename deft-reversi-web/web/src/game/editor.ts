// 局面編集の下書き。デスクトップ版の domain/editor.rs と同じ。

import { BLACK, EMPTY, WHITE, Position, type Side } from './rules';

/** AI と解析を使うのに必要な石の数。 */
export const MIN_SEARCH_DISCS = 4;

export function searchable(position: Position): boolean {
  return position.count(BLACK) + position.count(WHITE) >= MIN_SEARCH_DISCS;
}

export type Pen = 'black' | 'white' | 'erase';

export type Caveat = { kind: 'pass'; side: Side } | { kind: 'finished' } | { kind: 'tooFewDiscs' };

export class EditorDraft {
  private constructor(
    readonly cells: Uint8Array,
    public side: Side,
  ) {}

  static from(position: Position): EditorDraft {
    return new EditorDraft(Uint8Array.from(position.cells), position.side);
  }

  static initial(): EditorDraft {
    return EditorDraft.from(Position.initial());
  }

  static empty(side: Side): EditorDraft {
    return new EditorDraft(new Uint8Array(64), side);
  }

  paint(square: number, pen: Pen): void {
    this.cells[square] = pen === 'black' ? BLACK : pen === 'white' ? WHITE : EMPTY;
  }

  position(): Position {
    return Position.from(this.cells, this.side);
  }

  caveat(): Caveat | null {
    const position = this.position();
    if (!searchable(position)) return { kind: 'tooFewDiscs' };
    if (position.isTerminal()) return { kind: 'finished' };
    if (position.mustPass()) return { kind: 'pass', side: this.side };
    return null;
  }

  text(): string {
    return this.position().toString();
  }

  static parse(text: string): EditorDraft | null {
    const position = Position.parse(text);
    return position && EditorDraft.from(position);
  }
}
