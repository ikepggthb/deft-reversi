// 共通の部品。デスクトップ版の ui/widgets.rs と同じ見た目にする（色と寸法は style.css）。

import { BLACK, type Side } from '../game/rules';
import { button, div, h, span, type Child, type Props } from './h';

type Click = () => void;

/** 文字だけのボタン（ツールバーやリンク）。 */
export function link(label: Child, onClick: Click, props: Props = {}): HTMLElement {
  return button({ ...props, class: ['link', props.class as string], onClick }, label);
}

/** 枠付きのボタン。 */
export function plainButton(label: Child, onClick: Click, props: Props = {}): HTMLElement {
  return button({ ...props, class: ['button', props.class as string], onClick }, label);
}

/** 主要な操作のボタン（対局開始など）。 */
export function primary(label: Child, onClick: Click, props: Props = {}): HTMLElement {
  return button({ ...props, class: ['button', 'primary', props.class as string], onClick }, label);
}

/** いくつかの選択肢から 1 つを選ぶ。 */
export function segmented(items: { label: Child; on: boolean; onClick: Click }[], props: Props = {}): HTMLElement {
  return div(
    { ...props, class: ['segmented', props.class as string], role: 'radiogroup' },
    items.map((item) => button({ class: { on: item.on }, role: 'radio', 'aria-checked': String(item.on), onClick: item.onClick }, item.label)),
  );
}

export function toggle(onLabel: string, offLabel: string, value: boolean, onChange: (value: boolean) => void): HTMLElement {
  return segmented([
    { label: onLabel, on: value, onClick: () => onChange(true) },
    { label: offLabel, on: !value, onClick: () => onChange(false) },
  ]);
}

/** − と + で値を変える。 */
export function stepper(value: Child, down: Click, up: Click, props: Props = {}): HTMLElement {
  return div(
    { ...props, class: ['stepper', props.class as string] },
    button({ onClick: down, 'aria-label': '−' }, '−'),
    span({ class: 'stepper-value' }, value),
    button({ onClick: up, 'aria-label': '+' }, '+'),
  );
}

export const card = (props: Props | null, ...children: Child[]) => div({ ...props, class: ['card', props?.class as string] }, ...children);
export const heading = (text: Child, props: Props = {}) => div({ ...props, class: ['heading', props.class as string] }, text);
export const caption = (text: Child, props: Props = {}) => div({ ...props, class: ['caption', props.class as string] }, text);

/** 石の小さな絵。 */
export function disc(size: number, side: Side, props: Props = {}): HTMLElement {
  return span({ ...props, class: ['disc', side === BLACK ? 'black' : 'white', props.class as string], style: { width: size, height: size } });
}

/** ラベルと操作を横に並べる設定の行。 */
export function formRow(labelWidth: number, label: Child, control: Child, note: Child = null): HTMLElement {
  return div({ class: 'form-row' }, div({ class: 'form-label', style: { width: labelWidth } }, label), control, note ? caption(note, { class: 'nowrap' }) : null);
}

/** ダイアログの枠。 */
export function dialogBox(width: number, title: Child, onClose: Click, ...children: Child[]): HTMLElement {
  return div(
    { class: 'dialog', role: 'dialog', 'aria-modal': 'true', style: { width: `min(${width}px, calc(100vw - 24px))` } },
    div({ class: 'dialog-header' }, h('h2', null, title), button({ class: 'dialog-close', onClick: onClose, 'aria-label': 'close' }, '×')),
    div({ class: 'dialog-body' }, ...children),
  );
}
