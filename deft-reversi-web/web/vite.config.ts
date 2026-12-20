import { defineConfig } from 'vite';
import { version } from './package.json';

// 探索を途中で止めるのに SharedArrayBuffer を使うため、開発サーバでもページを cross-origin isolated にする。
const isolation = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
};

// GitHub Pages などのサブパスにも置けるよう、相対パスで出力する。
export default defineConfig({
  base: './',
  define: { __APP_VERSION__: JSON.stringify(version) },
  worker: { format: 'es' },
  build: {
    target: 'es2022',
    // bench.html は FFO ベンチのページ（src/bench/）。
    rolldownOptions: { input: { main: 'index.html', bench: 'bench.html' } },
  },
  server: { headers: isolation },
  preview: { headers: isolation },
});
