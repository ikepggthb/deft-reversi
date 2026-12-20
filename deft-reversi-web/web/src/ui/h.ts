// 画面を組み立てる小さな仕組み。
//
// 描画関数は毎回新しい要素の木を h() で作り、morph() で今の DOM との差分だけを書き換える。
// 入力欄やキャンバスは同じ位置にある限り同じ要素が使われるので、フォーカスや描画内容は保たれる。
// 子の並びが変わるところでは key を付けると、同じ key の要素を使い回す。

type Handler = (event: Event) => void;

interface Extra {
  handlers?: Record<string, Handler>;
  key?: string;
  /** 要素を作った直後と、差分を当てた後に呼ぶ（キャンバスの描画など）。 */
  ref?: (element: HTMLElement) => void;
}

const EXTRA = Symbol('h');

type Tagged = Element & { [EXTRA]?: Extra };

export type Child = Node | string | number | false | null | undefined | Child[];

export interface Props {
  class?: string | Record<string, boolean | undefined> | (string | false | null | undefined)[];
  style?: Partial<Record<string, string | number>>;
  key?: string;
  ref?: (element: HTMLElement) => void;
  [name: string]: unknown;
}

function className(value: Props['class']): string {
  if (!value) return '';
  if (typeof value === 'string') return value;
  if (Array.isArray(value)) return value.filter(Boolean).join(' ');
  return Object.entries(value)
    .filter(([, on]) => on)
    .map(([name]) => name)
    .join(' ');
}

function append(parent: Node, child: Child): void {
  if (child === null || child === undefined || child === false) return;
  if (Array.isArray(child)) {
    for (const c of child) append(parent, c);
  } else if (child instanceof Node) {
    parent.appendChild(child);
  } else {
    parent.appendChild(document.createTextNode(String(child)));
  }
}

/** 要素を作る。on で始まるプロパティ（onClick など）はイベント、それ以外は属性として扱う。 */
export function h(tag: string, props: Props | null = null, ...children: Child[]): HTMLElement {
  const element = document.createElement(tag) as HTMLElement & Tagged;
  const extra: Extra = {};
  for (const [name, value] of Object.entries(props ?? {})) {
    if (value === undefined || value === null || value === false) continue;
    if (name === 'class') {
      const text = className(value as Props['class']);
      if (text) element.setAttribute('class', text);
    } else if (name === 'style') {
      const style = value as Record<string, string | number>;
      element.setAttribute(
        'style',
        Object.entries(style)
          .filter(([, v]) => v !== undefined && v !== null && v !== '')
          .map(([k, v]) => `${k}:${typeof v === 'number' && !/opacity|z-index|flex|weight/.test(k) ? `${v}px` : v}`)
          .join(';'),
      );
    } else if (name === 'key') {
      extra.key = String(value);
    } else if (name === 'ref') {
      extra.ref = value as Extra['ref'];
    } else if (name.startsWith('on') && typeof value === 'function') {
      (extra.handlers ??= {})[name.slice(2).toLowerCase()] = value as Handler;
    } else if (name === 'value' || name === 'checked') {
      (element as unknown as Record<string, unknown>)[name] = value;
      element.setAttribute(name === 'value' ? 'data-value' : name, String(value));
    } else {
      element.setAttribute(name, value === true ? '' : String(value));
    }
  }
  element[EXTRA] = extra;
  append(element, children);
  return element;
}

/** 同じ見た目の部品を何度も書かないための省略形。 */
export const div = (props: Props | null, ...children: Child[]) => h('div', props, ...children);
export const span = (props: Props | null, ...children: Child[]) => h('span', props, ...children);
export const button = (props: Props | null, ...children: Child[]) => h('button', { type: 'button', ...props }, ...children);

const listening = new WeakMap<Element, Set<string>>();

function dispatch(this: Tagged, event: Event): void {
  this[EXTRA]?.handlers?.[event.type]?.(event);
}

function bind(element: Tagged, extra: Extra): void {
  element[EXTRA] = extra;
  const types = listening.get(element) ?? new Set<string>();
  for (const type of Object.keys(extra.handlers ?? {})) {
    if (types.has(type)) continue;
    types.add(type);
    element.addEventListener(type, dispatch as EventListener);
  }
  listening.set(element, types);
}

function prepare(node: Node): void {
  if (!(node instanceof Element)) return;
  const tagged = node as Tagged;
  const extra = tagged[EXTRA];
  if (extra) bind(tagged, extra);
  for (const child of Array.from(node.childNodes)) prepare(child);
}

function finish(node: Node): void {
  if (!(node instanceof Element)) return;
  for (const child of Array.from(node.childNodes)) finish(child);
  (node as Tagged)[EXTRA]?.ref?.(node as HTMLElement);
}

const keyOf = (node: Node) => (node instanceof Element ? (node as Tagged)[EXTRA]?.key : undefined);

function patch(current: Node, next: Node): Node {
  if (current.nodeType !== next.nodeType || current.nodeName !== next.nodeName || keyOf(current) !== keyOf(next)) {
    prepare(next);
    current.parentNode?.replaceChild(next, current);
    return next;
  }
  if (current.nodeType === Node.TEXT_NODE) {
    if (current.nodeValue !== next.nodeValue) current.nodeValue = next.nodeValue;
    return current;
  }
  const a = current as HTMLElement & Tagged;
  const b = next as HTMLElement & Tagged;
  for (const attr of Array.from(a.attributes)) if (!b.hasAttribute(attr.name)) a.removeAttribute(attr.name);
  for (const attr of Array.from(b.attributes)) if (a.getAttribute(attr.name) !== attr.value) a.setAttribute(attr.name, attr.value);
  if (a instanceof HTMLInputElement || a instanceof HTMLTextAreaElement || a instanceof HTMLSelectElement) {
    const value = (b as HTMLInputElement).value;
    if (b.hasAttribute('data-value') && a.value !== value) a.value = value;
    if (a instanceof HTMLInputElement) a.checked = (b as HTMLInputElement).checked;
  }
  bind(a, b[EXTRA] ?? {});
  patchChildren(a, b);
  return a;
}

function patchChildren(parent: Node, next: Node): void {
  const incoming = Array.from(next.childNodes);
  const keyed = new Map<string, Node>();
  for (const child of Array.from(parent.childNodes)) {
    const key = keyOf(child);
    if (key !== undefined) keyed.set(key, child);
  }
  let cursor: ChildNode | null = parent.firstChild;
  for (const child of incoming) {
    const key = keyOf(child);
    let match: Node | null = null;
    if (key !== undefined) {
      match = keyed.get(key) ?? null;
      keyed.delete(key);
    } else if (cursor && keyOf(cursor) === undefined) {
      match = cursor;
    }
    if (match) {
      if (match !== cursor) parent.insertBefore(match, cursor);
      else cursor = cursor.nextSibling;
      const patched = patch(match, child);
      if (patched !== match) cursor = patched.nextSibling;
    } else {
      prepare(child);
      parent.insertBefore(child, cursor);
    }
  }
  while (cursor) {
    const nextSibling: ChildNode | null = cursor.nextSibling;
    parent.removeChild(cursor);
    cursor = nextSibling;
  }
  for (const stale of keyed.values()) stale.parentNode?.removeChild(stale);
}

/** root の中身を children に合わせて書き換える。 */
export function morph(root: HTMLElement, ...children: Child[]): void {
  const next = document.createElement(root.tagName);
  append(next, children);
  patchChildren(root, next);
  finish(root);
}
