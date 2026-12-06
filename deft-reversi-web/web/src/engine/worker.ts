/// <reference lib="webworker" />
// エンジンを動かす Web Worker。
//
// 探索中は Worker のイベントループが止まるので、探索の中断はメインスレッドと共有する旗
// （SharedArrayBuffer）で知らせる。共有できない環境では、メインスレッドが Worker を作り直す（service.ts）。

import init, { WebEngine, levelTable, setStopFlag } from '../wasm/deft_engine.js';
import wasmUrl from '../wasm/deft_engine_bg.wasm?url';
import type { FromWorker, LoadPhase, Report, ToWorker } from './protocol';

declare const self: DedicatedWorkerGlobalScope;

/** モデルを入れておくキャッシュ。モデルを差し替えたら URL を変えれば古いものは使われない。 */
const MODEL_CACHE = 'deft-reversi-models-v1';

let engine: WebEngine | null = null;

const post = (message: FromWorker) => self.postMessage(message);
const phase = (load: LoadPhase) => post({ type: 'phase', load });

async function openCache(): Promise<Cache | null> {
  if (!('caches' in self)) return null;
  try {
    return await caches.open(MODEL_CACHE);
  } catch {
    return null;
  }
}

/** 応答の本文を、進み具合を知らせながら読み切る。大きさが分かっていれば一度で確保する。 */
async function readBody(response: Response, cached: boolean): Promise<Uint8Array<ArrayBuffer>> {
  // Content-Encoding が付いた応答はブラウザが展開して渡すので、Content-Length（圧縮後の大きさ）は本文の大きさと合わない。
  // vite preview などは .gz を Content-Encoding: gzip で返す。
  const encoding = response.headers.get('Content-Encoding');
  const header = encoding && encoding !== 'identity' ? NaN : Number(response.headers.get('Content-Length'));
  const total = Number.isFinite(header) && header > 0 ? header : null;
  if (!response.body) return new Uint8Array(await response.arrayBuffer());
  const reader = response.body.getReader();
  let buffer = new Uint8Array(total ?? 1 << 24);
  let loaded = 0;
  let lastReport = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (loaded + value.length > buffer.length) {
      const grown = new Uint8Array(Math.max(buffer.length * 2, loaded + value.length));
      grown.set(buffer.subarray(0, loaded));
      buffer = grown;
    }
    buffer.set(value, loaded);
    loaded += value.length;
    const now = performance.now();
    if (now - lastReport > 80) {
      lastReport = now;
      phase({ phase: 'download', loaded, total, cached });
    }
  }
  phase({ phase: 'download', loaded, total: loaded, cached });
  return loaded === buffer.length ? buffer : buffer.slice(0, loaded);
}

/** モデルを取得する。キャッシュにあればそこから読み、なければ取得してキャッシュに入れる。 */
async function fetchModel(url: string): Promise<Uint8Array<ArrayBuffer>> {
  const cache = await openCache();
  const hit = await cache?.match(url).catch(() => undefined);
  if (hit) return readBody(hit, true);

  const response = await fetch(url);
  if (!response.ok) throw new Error(`model: HTTP ${response.status} ${url}`);
  const bytes = await readBody(response, false);
  if (cache) {
    try {
      // 同じキャッシュに古い版のモデルが残っていれば消す。
      const href = new URL(url, self.location.href).href;
      for (const request of await cache.keys()) if (request.url !== href) await cache.delete(request);
      await cache.put(url, new Response(bytes, { headers: { 'Content-Type': 'application/octet-stream', 'Content-Length': String(bytes.length) } }));
    } catch {
      // キャッシュできなくても対局はできる（次回また取得する）。
    }
  }
  return bytes;
}

async function start(modelUrl: string, ttMib: number, stopFlag: SharedArrayBuffer | null): Promise<void> {
  phase({ phase: 'wasm' });
  const [, model] = await Promise.all([init({ module_or_path: wasmUrl }), fetchModel(modelUrl)]);
  if (stopFlag) setStopFlag(new Int32Array(stopFlag));
  const begin = performance.now();
  phase({ phase: 'inflate' });
  // 展開と読み込みは同期で走るので、段階の知らせが先に届くよう一度イベントループに戻す。
  await new Promise((resolve) => setTimeout(resolve, 0));
  engine = new WebEngine(model, ttMib, () => phase({ phase: 'build' }));
  post({ type: 'ready', info: engine.info(), levels: levelTable(), initMs: performance.now() - begin });
}

function message(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

self.onmessage = (event: MessageEvent<ToWorker>) => {
  const data = event.data;
  switch (data.type) {
    case 'init':
      start(data.modelUrl, data.ttMib, data.stopFlag).catch((error) => post({ type: 'error', id: null, message: message(error) }));
      break;
    case 'search': {
      if (!engine) {
        post({ type: 'error', id: data.id, message: 'engine is not ready' });
        return;
      }
      try {
        const report: Report = engine.search(data.id, data.black, data.white, data.blackToMove, data.spec, (progress: Report) =>
          post({ type: 'progress', id: data.id, report: progress }),
        );
        post({ type: 'result', id: data.id, report });
      } catch (error) {
        post({ type: 'error', id: data.id, message: message(error) });
      }
      break;
    }
    case 'clear':
      try {
        engine?.clear();
      } catch {
        // 置換表を空にできなくても探索は続けられる。
      }
      break;
    case 'setTt':
      if (!engine) return;
      try {
        post({ type: 'tt', ttMib: engine.setTtMib(data.ttMib), error: null });
      } catch (error) {
        post({ type: 'tt', ttMib: engine.info().ttMib, error: message(error) });
      }
      break;
  }
};
