// メインスレッドからエンジン Worker を動かすサービス。デスクトップ版の services/engine.rs に当たる。
//
// Worker は一度に 1 つの探索しかできず、探索中はメッセージを受け取れない。
// - 探索を止めるときは、SharedArrayBuffer の旗に探索の番号を書く（ページが cross-origin isolated のとき）。
//   探索はそれまでに読み終えた結果を返して止まる。
// - 旗を共有できないときは Worker を作り直す。モデルはキャッシュから読み直す。
// 新しい探索は、前の探索が止まって結果が返ってから Worker に送る。待っている間にさらに新しい探索が来たら、
// 古いほうは送らずに捨てる（デスクトップ版と同じ）。

import type { EngineInfo, FromWorker, LevelPhase, LoadPhase, Report, SearchSpec, ToWorker } from './protocol';
import type { Position } from '../game/rules';
import { BLACK } from '../game/rules';

export interface SearchJob {
  id: number;
  position: Position;
  spec: SearchSpec;
}

export type EngineEvent =
  | { type: 'loading'; load: LoadPhase }
  /** 評価関数がまだ保存されていないので、ダウンロードしてよいかを尋ねる（bytes は大きさ、不明なら null）。 */
  | { type: 'confirmDownload'; bytes: number | null }
  | { type: 'ready'; info: EngineInfo; levels: LevelPhase[][]; initMs: number }
  | { type: 'loadFailed'; error: string }
  | { type: 'reconfigured'; info: EngineInfo }
  | { type: 'reconfigureFailed'; error: string }
  | { type: 'progress'; id: number; report: Report }
  | { type: 'finished'; id: number; report: Report }
  | { type: 'failed'; id: number; error: string };

interface Current {
  id: number;
  /** 結果を捨てる（取り消した）探索か。 */
  dropped: boolean;
  /** 最後に届いた途中経過。旗を使えない環境で「今すぐ打つ」に使う。 */
  latest: Report | null;
}

export class EngineService {
  private worker: Worker | null = null;
  private ready = false;
  /** 初めて準備ができたか（作り直しのときは画面に読み込み中を出さない）。 */
  private loadedOnce = false;
  private current: Current | null = null;
  private next: SearchJob | null = null;
  /** 現在の探索が終わってから送るメッセージ。 */
  private deferred: ToWorker[] = [];
  private readonly flag: Int32Array | null;
  private ttMib: number;
  private threads: number;
  /** 評価関数のダウンロードを許されたか。許されたあとで Worker を作り直すときは、もう尋ねない。 */
  private downloadAllowed = false;

  constructor(
    private readonly modelUrl: string,
    ttMib: number,
    threads: number,
    private readonly emit: (event: EngineEvent) => void,
  ) {
    this.ttMib = ttMib;
    this.threads = threads;
    this.flag = globalThis.crossOriginIsolated && typeof SharedArrayBuffer === 'function' ? new Int32Array(new SharedArrayBuffer(4)) : null;
    this.spawn();
  }

  /** 探索を途中で止められるか（止められなければ Worker を作り直す）。 */
  get canInterrupt(): boolean {
    return this.flag !== null;
  }

  private spawn(): void {
    this.ready = false;
    const worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
    worker.onmessage = (event: MessageEvent<FromWorker>) => {
      if (worker === this.worker) this.receive(event.data);
    };
    worker.onerror = (event) => {
      if (worker !== this.worker) return;
      event.preventDefault();
      this.lost(event.message || 'engine worker failed');
    };
    this.worker = worker;
    if (this.flag) Atomics.store(this.flag, 0, 0);
    worker.postMessage({
      type: 'init',
      modelUrl: this.modelUrl,
      ttMib: this.ttMib,
      threads: this.threads,
      stopFlag: this.flag ? (this.flag.buffer as SharedArrayBuffer) : null,
      allowDownload: this.downloadAllowed,
    } satisfies ToWorker);
  }

  /** 評価関数のダウンロードを許す（confirmDownload への答え）。 */
  allowDownload(): void {
    this.downloadAllowed = true;
    this.post({ type: 'download' });
  }

  private post(message: ToWorker): void {
    this.worker?.postMessage(message);
  }

  private receive(data: FromWorker): void {
    switch (data.type) {
      case 'phase':
        if (!this.loadedOnce) this.emit({ type: 'loading', load: data.load });
        break;
      case 'confirmDownload':
        this.emit({ type: 'confirmDownload', bytes: data.bytes });
        break;
      case 'ready':
        this.ready = true;
        this.ttMib = data.info.ttMib;
        this.threads = data.info.threads;
        if (!this.loadedOnce) {
          this.loadedOnce = true;
          this.emit({ type: 'ready', info: data.info, levels: data.levels, initMs: data.initMs });
        }
        this.flush();
        break;
      case 'progress':
        if (this.current?.id === data.id) {
          this.current.latest = data.report;
          if (!this.current.dropped) this.emit({ type: 'progress', id: data.id, report: data.report });
        }
        break;
      case 'result':
        if (this.current?.id === data.id) {
          const { dropped } = this.current;
          this.current = null;
          if (!dropped) this.emit({ type: 'finished', id: data.id, report: data.report });
        }
        this.flush();
        break;
      case 'configured':
        this.ttMib = data.info.ttMib;
        this.threads = data.info.threads;
        this.emit({ type: 'reconfigured', info: data.info });
        if (data.error) this.emit({ type: 'reconfigureFailed', error: data.error });
        break;
      case 'error':
        if (data.id === null) {
          this.lost(data.message);
        } else if (this.current?.id === data.id) {
          const { dropped } = this.current;
          this.current = null;
          if (!dropped) this.emit({ type: 'failed', id: data.id, error: data.message });
          // wasm の中で異常終了するとエンジンの状態が壊れている可能性があるので作り直す。
          this.respawn();
        }
        break;
    }
  }

  /** Worker が使えなくなった。 */
  private lost(message: string): void {
    const current = this.current;
    this.current = null;
    this.next = null;
    this.worker?.terminate();
    this.worker = null;
    if (current && !current.dropped) this.emit({ type: 'failed', id: current.id, error: message });
    if (!this.loadedOnce) this.emit({ type: 'loadFailed', error: message });
    else this.respawn();
  }

  private respawn(): void {
    this.worker?.terminate();
    this.worker = null;
    this.current = null;
    this.spawn();
  }

  /** 探索中でなければ、待っているメッセージと次の探索を Worker に送る。 */
  private flush(): void {
    if (!this.ready || this.current) return;
    for (const message of this.deferred.splice(0)) this.post(message);
    const job = this.next;
    if (!job) return;
    this.next = null;
    const { black, white } = job.position.bitboards();
    this.current = { id: job.id, dropped: false, latest: null };
    this.post({ type: 'search', id: job.id, black, white, blackToMove: job.position.side === BLACK, spec: job.spec });
  }

  /** 実行中の探索を止める。旗を使えなければ Worker を作り直す。 */
  private interrupt(): void {
    const current = this.current;
    if (!current) return;
    if (this.flag) {
      Atomics.store(this.flag, 0, current.id);
    } else {
      this.respawn();
    }
  }

  start(job: SearchJob): void {
    this.next = job;
    if (this.current) {
      this.current.dropped = true;
      this.interrupt();
    }
    this.flush();
  }

  /** 実行中と待っている探索を取り消す。結果は知らせない。 */
  cancel(): void {
    this.next = null;
    if (this.current) {
      this.current.dropped = true;
      this.interrupt();
    }
  }

  /** 実行中の探索を止め、それまでの結果を知らせる。 */
  moveNow(): void {
    const current = this.current;
    if (!current || current.dropped) return;
    if (this.flag) {
      Atomics.store(this.flag, 0, current.id);
      return;
    }
    // 旗を使えないときは最後の途中経過を結果とする。まだ途中経過がなければ探索が終わるのを待つ。
    if (!current.latest) return;
    this.current = null;
    this.emit({ type: 'finished', id: current.id, report: { ...current.latest, stopReason: 'requested', solved: false } });
    this.respawn();
  }

  clearTt(): void {
    this.cancel();
    this.send({ type: 'clear' });
  }

  reconfigure(ttMib: number, threads: number): void {
    this.cancel();
    this.send({ type: 'configure', ttMib, threads });
  }

  private send(message: ToWorker): void {
    if (this.ready && !this.current) this.post(message);
    else this.deferred.push(message);
  }
}
