/// <reference lib="webworker" />
// エンジンを動かす Web Worker。
//
// 探索中は Worker のイベントループが止まるので、探索の中断はメインスレッドと共有する旗
// （SharedArrayBuffer）で知らせる。共有できない環境では、メインスレッドが Worker を作り直す（service.ts）。
//
// ページが cross-origin isolated なら、共有メモリを使うマルチスレッド版の wasm を読み込む。
// 探索スレッドはそれぞれ別の Worker（thread.ts）で動き、同じモジュールと同じメモリを使う。
// そうでなければ（または読み込めなければ）1 スレッド版を使う。
// どちらも、ブラウザが Relaxed SIMD に対応していればその版（評価関数の積和が速い）を使う。

import type { WebEngine } from '../wasm-mt/deft_engine.js';
import stUrl from '../wasm/deft_engine_bg.wasm?url';
import stRelaxedUrl from '../wasm-relaxed/deft_engine_bg.wasm?url';
import mtUrl from '../wasm-mt/deft_engine_bg.wasm?url';
import mtRelaxedUrl from '../wasm-mt-relaxed/deft_engine_bg.wasm?url';
import type { EngineInfo, FromWorker, LoadPhase, Report, ToWorker } from './protocol';
import { loadThreadBindings, type ThreadBindings } from './bindings';
import type { ThreadInit, ThreadReply } from './thread';

declare const self: DedicatedWorkerGlobalScope;

/** モデルを入れておくキャッシュ。モデルを差し替えたら URL を変えれば古いものは使われない。 */
const MODEL_CACHE = 'deft-reversi-models-v1';

/** どの版の wasm も同じ関数を書き出す（スレッドの関数は 1 スレッド版では何もしない）。 */
type Bindings = ThreadBindings;

/**
 * Relaxed SIMD の命令（i8x16.relaxed_swizzle）を 1 つ含む関数を、ブラウザが検証できるか。
 * 中身は (func (result v128) (i8x16.relaxed_swizzle (v128.const 0) (v128.const 0)))。
 */
const RELAXED_SIMD = WebAssembly.validate(
  new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7b, 0x03, 0x02, 0x01, 0x00, 0x0a, 0x2b, 0x01, 0x29, 0x00,
    0xfd, 0x0c, ...new Array<number>(16).fill(0), 0xfd, 0x0c, ...new Array<number>(16).fill(0), 0xfd, 0x80, 0x02, 0x0b,
  ]),
);

let wasm: Bindings | null = null;
let engine: WebEngine | null = null;
/** 読み込んだ版が Relaxed SIMD 版か。 */
let relaxed = false;
/** マルチスレッド版で動いているときの、スレッドに渡すモジュールとメモリ。 */
let shared: { module: WebAssembly.Module; memory: WebAssembly.Memory } | null = null;
let stopBuffer: SharedArrayBuffer | null = null;
/** 初期化を終えて、探索スレッドの起動を待っている Worker。 */
const idleThreads: Worker[] = [];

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

/** ダウンロードの許可（download メッセージ）を待っているときに、それを知らせる関数。 */
let allowDownload: (() => void) | null = null;

/** ダウンロードする大きさを HEAD で調べる。分からなければ null。 */
async function downloadSize(url: string): Promise<number | null> {
  try {
    const response = await fetch(url, { method: 'HEAD' });
    const size = Number(response.headers.get('Content-Length'));
    return response.ok && Number.isFinite(size) && size > 0 ? size : null;
  } catch {
    return null;
  }
}

/**
 * モデルを取得する。キャッシュにあればそこから読み、なければ取得してキャッシュに入れる。
 * confirm なら、取得する前にダウンロードしてよいかを尋ね、許されるまで待つ。
 */
async function fetchModel(url: string, confirm: boolean): Promise<Uint8Array<ArrayBuffer>> {
  const cache = await openCache();
  const hit = await cache?.match(url).catch(() => undefined);
  if (hit) return readBody(hit, true);

  if (confirm) {
    const allowed = new Promise<void>((resolve) => (allowDownload = resolve));
    post({ type: 'confirmDownload', bytes: await downloadSize(url) });
    await allowed;
  }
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

async function compile(url: string): Promise<WebAssembly.Module> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`wasm: HTTP ${response.status} ${url}`);
  try {
    return await WebAssembly.compileStreaming(response.clone());
  } catch {
    // application/wasm で返さないサーバでは compileStreaming が使えない。
    return WebAssembly.compile(await response.arrayBuffer());
  }
}

/**
 * wasm を読み込む。共有メモリが使えればマルチスレッド版を試し、だめなら 1 スレッド版にする。
 * Relaxed SIMD に対応していればその版を試し、読み込めなければ通常の版にする。
 */
async function loadWasm(): Promise<Bindings> {
  if (self.crossOriginIsolated) {
    for (const withRelaxed of RELAXED_SIMD ? [true, false] : [false]) {
      try {
        const [bindings, module] = await Promise.all([loadThreadBindings(withRelaxed), compile(withRelaxed ? mtRelaxedUrl : mtUrl)]);
        const exports = await bindings.default({ module_or_path: module });
        shared = { module, memory: exports.memory };
        relaxed = withRelaxed;
        bindings.setThreadSpawner(spawnThread);
        return bindings;
      } catch (error) {
        console.warn(`[engine] multithreaded${withRelaxed ? ' relaxed-SIMD' : ''} wasm is not available:`, error);
        shared = null;
      }
    }
  }
  for (const withRelaxed of RELAXED_SIMD ? [true, false] : [false]) {
    try {
      const bindings = (await (withRelaxed ? import('../wasm-relaxed/deft_engine.js') : import('../wasm/deft_engine.js'))) as unknown as Bindings;
      await bindings.default({ module_or_path: withRelaxed ? stRelaxedUrl : stUrl });
      relaxed = withRelaxed;
      return bindings;
    } catch (error) {
      if (!withRelaxed) throw error;
      console.warn('[engine] relaxed-SIMD wasm is not available:', error);
    }
  }
  throw new Error('wasm is not available');
}

/** 探索スレッドを 1 つ起動する（エンジンから同期で呼ばれる）。用意してある Worker に起動の番号を渡す。 */
function spawnThread(start: number): boolean {
  const worker = idleThreads.pop();
  if (!worker) return false;
  worker.postMessage({ type: 'run', start } satisfies ThreadInit);
  return true;
}

/**
 * 探索スレッド用の Worker を、待機中のものが count 個になるまで用意する。
 * 起動を頼まれてから Worker を作ると、エンジンがスレッドの終わりを待って止まっている間に Worker が動き出せない
 * ことがあるので、初期化まで先に済ませておく。
 */
async function prepareThreads(count: number): Promise<void> {
  if (!shared) return;
  const { module, memory } = shared;
  const missing = Math.max(0, count - idleThreads.length);
  const started = Array.from({ length: missing }, async () => {
    const worker = new Worker(new URL('./thread.ts', import.meta.url), { type: 'module', name: 'deft-search' });
    await new Promise<void>((resolve, reject) => {
      worker.onmessage = (event: MessageEvent<ThreadReply>) => {
        if (event.data.type === 'ready') resolve();
        else reject(new Error(event.data.message));
      };
      worker.onerror = (event) => reject(new Error(event.message || 'search thread failed to start'));
      worker.postMessage({ type: 'init', module, memory, stopFlag: stopBuffer, relaxed } satisfies ThreadInit);
    });
    worker.onmessage = null;
    idleThreads.push(worker);
  });
  await Promise.all(started);
}

function info(): EngineInfo {
  return { ...(engine!.info() as Omit<EngineInfo, 'threaded' | 'relaxedSimd'>), threaded: shared !== null, relaxedSimd: relaxed };
}

async function start(modelUrl: string, ttMib: number, threads: number, stopFlag: SharedArrayBuffer | null, confirm: boolean): Promise<void> {
  phase({ phase: 'wasm' });
  stopBuffer = stopFlag;
  const [bindings, model] = await Promise.all([loadWasm(), fetchModel(modelUrl, confirm)]);
  wasm = bindings;
  if (stopFlag) wasm.setStopFlag(new Int32Array(stopFlag));
  const begin = performance.now();
  if (!shared) threads = 1;
  await prepareThreads(threads - 1).catch((error) => {
    console.warn('[engine] could not start search threads; using one thread:', error);
    threads = 1;
  });
  phase({ phase: 'build' });
  // 展開と読み込みは同期で走るので、段階の知らせが先に届くよう一度イベントループに戻す。
  await new Promise((resolve) => setTimeout(resolve, 0));
  engine = new wasm.WebEngine(model, ttMib, threads);
  post({ type: 'ready', info: info(), levels: wasm.levelTable(), initMs: performance.now() - begin });
}

/** 置換表の大きさとスレッド数を変える。スレッド数が変わるときは、新しいスレッドの分の Worker を先に用意する。 */
async function configure(ttMib: number, threads: number): Promise<void> {
  if (!engine) return;
  let error: string | null = null;
  if (!shared) threads = 1;
  if (threads !== engine.info().threads) {
    await prepareThreads(threads - 1).catch((e) => {
      error = message(e);
      threads = 1;
    });
  }
  try {
    engine.configure(ttMib, threads);
  } catch (e) {
    error = message(e);
  }
  post({ type: 'configured', info: info(), error });
}

function message(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

self.onmessage = (event: MessageEvent<ToWorker>) => {
  const data = event.data;
  switch (data.type) {
    case 'init':
      start(data.modelUrl, data.ttMib, data.threads, data.stopFlag, !data.allowDownload).catch((error) => post({ type: 'error', id: null, message: message(error) }));
      break;
    case 'download':
      allowDownload?.();
      allowDownload = null;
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
    case 'configure':
      configure(data.ttMib, data.threads).catch((error) => post({ type: 'error', id: null, message: message(error) }));
      break;
  }
};
