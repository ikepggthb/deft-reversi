/// <reference lib="webworker" />
// 探索スレッドを 1 つ動かす Web Worker（マルチスレッド版の wasm だけで使う）。
//
// エンジンの Worker（worker.ts）が作り、モジュールと共有メモリと版（Relaxed SIMD 版か）を渡して初期化させておく。
// エンジンがスレッドを起動するときに起動の番号が届き、スレッドが終わるまで threadEntry の中で動く。
// 終わったら、このスレッドのスタックと TLS を解放して Worker を閉じる。

import type { InitOutput } from '../wasm-mt/deft_engine.js';
import { loadThreadBindings } from './bindings';

declare const self: DedicatedWorkerGlobalScope;

/** 探索スレッドのスタック（64 KiB の倍数）。エンジンを持つスレッドの 1 MiB より余裕を持たせる。 */
const STACK_BYTES = 2 * 1024 * 1024;

export type ThreadInit =
  | { type: 'init'; module: WebAssembly.Module; memory: WebAssembly.Memory; stopFlag: SharedArrayBuffer | null; relaxed: boolean }
  | { type: 'run'; start: number };

export type ThreadReply = { type: 'ready' } | { type: 'error'; message: string };

let exports: InitOutput | null = null;
let threadEntry: ((start: number) => void) | null = null;

self.onmessage = async (event: MessageEvent<ThreadInit>) => {
  const data = event.data;
  switch (data.type) {
    case 'init':
      try {
        const bindings = await loadThreadBindings(data.relaxed);
        exports = bindings.initSync({ module: data.module, memory: data.memory, thread_stack_size: STACK_BYTES });
        // 停止要求の旗はスレッドごとに登録する（JavaScript の値はスレッドをまたげない）。
        if (data.stopFlag) bindings.setStopFlag(new Int32Array(data.stopFlag));
        threadEntry = bindings.threadEntry;
        self.postMessage({ type: 'ready' } satisfies ThreadReply);
      } catch (error) {
        self.postMessage({ type: 'error', message: error instanceof Error ? error.message : String(error) } satisfies ThreadReply);
      }
      break;
    case 'run':
      threadEntry!(data.start);
      exports?.__wbindgen_thread_destroy();
      self.close();
      break;
  }
};
