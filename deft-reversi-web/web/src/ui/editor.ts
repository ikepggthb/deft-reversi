// 局面編集。デスクトップ版の ui/editor.rs に当たる。
// ペン（黒・白・消す）でマスを塗り、ドラッグで続けて置ける。右クリックで消す。

import { EditorDraft, type Pen } from '../game/editor';
import { BLACK, WHITE, type Side } from '../game/rules';
import { COLORS, boardSize, drawDisc, drawFrame, prepareCanvas, squareAtPoint } from './board';
import { button, div, h, span } from './h';
import { s } from './i18n';
import type { App } from './root';
import { squareAt } from './settings';
import { colors } from './theme';
import { caption, disc, heading, link, plainButton, primary, segmented } from './widgets';

export function renderEditorBar(app: App): HTMLElement {
  const t = s();
  return div(
    { class: 'editor-bar' },
    div({ class: 'strong' }, t.editPosition),
    div({ class: 'grow' }),
    plainButton(t.cancel, () => app.cancelEditor()),
    primary(t.startFromHere, () => app.startFromDraft()),
  );
}

export function renderEditorTools(app: App): HTMLElement {
  const t = s();
  const editor = app.editor!;
  const draft = editor.draft;
  const pen = (choice: Pen, label: string) =>
    button(
      { class: ['pen', editor.pen === choice && 'on'], onClick: () => app.edit((e) => (e.pen = choice)) },
      choice === 'erase' ? span({ class: 'pen-erase' }) : disc(20, choice === 'black' ? BLACK : WHITE),
      span({ class: 'pen-label' }, label),
    );
  const caveat = draft.caveat();
  const notice =
    editor.notice ??
    (caveat
      ? caveat.kind === 'pass'
        ? t.passStart(t.colorName(caveat.side), t.colorName(caveat.side === BLACK ? WHITE : BLACK))
        : caveat.kind === 'finished'
          ? t.finishedPosition
          : t.tooFewDiscs
      : null);
  const position = draft.position();
  const count = (side: Side) => div({ class: 'editor-count' }, disc(20, side), div({ class: 'player-count' }, position.count(side)));
  const text = draft.text();
  return div(
    { class: 'editor-tools' },
    div({ class: 'pens' }, pen('black', t.colorName(BLACK)), pen('white', t.colorName(WHITE)), pen('erase', t.erase)),
    caption(t.paintHint.split('\n').map((line) => div(null, line))),
    div(
      { class: 'editor-side' },
      heading(t.sideToMove),
      segmented(([BLACK, WHITE] as Side[]).map((side) => ({ label: t.colorName(side), on: draft.side === side, onClick: () => app.edit((e) => (e.draft.side = side)) }))),
    ),
    div(
      { class: 'editor-links' },
      link(t.initialSetup, () => app.edit((e) => (e.draft = EditorDraft.initial()))),
      link(t.clearAll, () => app.edit((e) => (e.draft = EditorDraft.empty(e.draft.side)))),
    ),
    div({ class: 'editor-counts' }, count(BLACK), count(WHITE)),
    notice ? div({ class: 'editor-notice' }, notice) : null,
    div(
      { class: 'editor-text' },
      div({ class: 'position-text', title: text }, text),
      div(
        { class: 'editor-links' },
        link(t.copy, () => void navigator.clipboard?.writeText(text).catch(() => undefined)),
        link(t.paste, () => {
          void navigator.clipboard
            ?.readText()
            .then((pasted) => {
              const parsed = EditorDraft.parse(pasted);
              app.edit((e) => (parsed ? (e.draft = parsed) : (e.notice = t.pasteFailed)));
            })
            .catch(() => app.edit((e) => (e.notice = t.pasteFailed)));
        }),
      ),
    ),
  );
}

export function renderEditorBoard(app: App, cell: number): HTMLElement {
  const editor = app.editor!;
  const view = app.settings.boardView;
  const size = boardSize(cell);
  const toSquare = (event: PointerEvent) => {
    const rect = (event.currentTarget as HTMLElement).getBoundingClientRect();
    return squareAtPoint(view, cell, event.clientX - rect.left, event.clientY - rect.top);
  };
  const paint = (square: number | null, pen: Pen) => {
    if (square === null) return;
    const before = editor.draft.cells[square];
    editor.draft.paint(square, pen);
    if (editor.draft.cells[square] !== before) app.edit(() => undefined);
  };
  return h('canvas', {
    class: 'board-canvas editor-canvas',
    key: 'editor-board',
    style: { width: size, height: size },
    onContextMenu: (event: Event) => event.preventDefault(),
    onPointerDown: (event: Event) => {
      const pointer = event as PointerEvent;
      const pen: Pen = pointer.button === 2 ? 'erase' : editor.pen;
      if (pointer.button !== 0 && pointer.button !== 2) return;
      event.preventDefault();
      editor.painting = pen;
      paint(toSquare(pointer), pen);
    },
    onPointerMove: (event: Event) => {
      const pointer = event as PointerEvent;
      if (!editor.painting) return;
      if (pointer.buttons === 0) {
        app.edit((e) => (e.painting = null));
        return;
      }
      paint(toSquare(pointer), editor.painting);
    },
    ref: (canvas) => {
      const context = prepareCanvas(canvas as HTMLCanvasElement, size, size);
      const origin = drawFrame(context, view, cell, colors().textMuted);
      const position = editor.draft.position();
      const legal = new Set(position.legalMoves());
      for (let y = 0; y < 8; y++) {
        for (let x = 0; x < 8; x++) {
          const square = squareAt(view, x, y);
          const [left, top] = origin(x, y);
          context.fillStyle = COLORS.board;
          context.fillRect(left, top, cell, cell);
          const side = position.at(square);
          const [cx, cy] = [left + cell / 2, top + cell / 2];
          if (side === BLACK || side === WHITE) drawDisc(context, cx, cy, cell * 0.8, cell * 0.8, side === BLACK ? COLORS.black : COLORS.white);
          else if (legal.has(square)) drawDisc(context, cx, cy, cell * 0.2, cell * 0.2, COLORS.legalDot);
        }
      }
    },
  });
}

/** 局面編集中のキー操作。扱ったら true。 */
export function editorKeys(app: App, event: KeyboardEvent): boolean {
  if (event.key === 'Escape') {
    app.cancelEditor();
    return true;
  }
  return false;
}
