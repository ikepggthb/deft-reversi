// 画面の色。デスクトップ版の ui/theme.rs と同じ値で、CSS 変数にも同じ値を入れる。

export type Mode = 'dark' | 'light';

const PAIRS = {
  background: ['#1f2023', '#f6f6f3'],
  text: ['#ededed', '#1f2023'],
  textSecondary: ['#c4c4c4', '#4a4d53'],
  textMuted: ['#979797', '#6f7277'],
  hairline: ['#3a3c42', '#dcdcd7'],
  hover: ['#2c2e33', '#e9e9e4'],
  accent: ['#85b7eb', '#1f63ad'],
  surface: ['#27292e', '#ffffff'],
  selected: ['#2b3f57', '#d9e6f5'],
  border: ['#45484f', '#c6c6c1'],
  danger: ['#f09595', '#b3261e'],
  warning: ['#fac775', '#8a5a00'],
} as const;

export type Palette = Record<keyof typeof PAIRS, string>;

/** モードによらない色。 */
export const FIXED = {
  thinkingDot: '#1d9e75',
  readingDepth: '#85b7eb',
  readingSelective: '#ef9f27',
  readingExact: '#1d9e75',
};

let current: Palette = palette('dark');

export function palette(mode: Mode): Palette {
  const index = mode === 'dark' ? 0 : 1;
  return Object.fromEntries(Object.entries(PAIRS).map(([k, v]) => [k, v[index]])) as Palette;
}

/** 色を切り替え、CSS 変数に反映する。 */
export function applyTheme(mode: Mode): void {
  current = palette(mode);
  const root = document.documentElement;
  root.dataset.theme = mode;
  root.style.colorScheme = mode;
  for (const [name, value] of Object.entries(current)) root.style.setProperty(`--${name.replace(/[A-Z]/g, (c) => `-${c.toLowerCase()}`)}`, value);
}

export function colors(): Palette {
  return current;
}
