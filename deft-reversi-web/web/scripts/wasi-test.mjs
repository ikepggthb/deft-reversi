// wasm32-wasip1 向けにビルドしたテストを Node の WASI で動かす（scripts/wasm-test.sh から呼ぶ）。
// 使い方: node wasi-test.mjs <テストの .wasm> [テストの引数...]
import { readFileSync } from 'node:fs';
import { WASI } from 'node:wasi';

const [file, ...args] = process.argv.slice(2);
const wasi = new WASI({ version: 'preview1', args: ['test', ...args], env: {}, returnOnExit: true });
const instance = await WebAssembly.instantiate(await WebAssembly.compile(readFileSync(file)), wasi.getImportObject());
process.exitCode = wasi.start(instance);
