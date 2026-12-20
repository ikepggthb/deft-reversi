import './style.css';
import { MODEL_URL } from './config';
import { App } from './ui/root';

/**
 * 探索を途中で止めるには SharedArrayBuffer が要り、それにはページが cross-origin isolated でなければならない。
 * サーバがそのためのヘッダを返さないとき（GitHub Pages など）は、Service Worker がヘッダを付けて読み直す。
 */
async function isolate(): Promise<boolean> {
  if (globalThis.crossOriginIsolated || !window.isSecureContext || !('serviceWorker' in navigator)) return false;
  try {
    await navigator.serviceWorker.register(new URL('coi-sw.js', document.baseURI).href);
    // 初めて登録したときは、Service Worker を通してページを読み直す。読み直しは 1 回だけにする。
    if (!navigator.serviceWorker.controller && !sessionStorage.getItem('deft-reversi.coi-reload')) {
      sessionStorage.setItem('deft-reversi.coi-reload', '1');
      await navigator.serviceWorker.ready;
      location.reload();
      return true;
    }
  } catch {
    // 登録できなければ、止めるたびに Worker を作り直す方式で動かす。
  }
  return false;
}

if (!(await isolate())) {
  // 評価関数の URL は、Worker の場所ではなくページを基準に解決する。
  new App(document.getElementById('app')!, new URL(MODEL_URL, document.baseURI).href);
}
