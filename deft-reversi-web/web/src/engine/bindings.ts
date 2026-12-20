// マルチスレッド版の wasm の JS。エンジンの Worker（worker.ts）と探索スレッド（thread.ts）は同じ版を使う。

export type ThreadBindings = typeof import('../wasm-mt/deft_engine.js');

/** Relaxed SIMD 版か通常の版の JS を読み込む。 */
export function loadThreadBindings(relaxed: boolean): Promise<ThreadBindings> {
  return relaxed ? import('../wasm-mt-relaxed/deft_engine.js') : import('../wasm-mt/deft_engine.js');
}
