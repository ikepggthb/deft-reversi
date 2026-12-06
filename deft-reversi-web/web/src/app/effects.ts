// Controller と Analyzer が返す、外への働きかけ。デスクトップ版の app::Effect に当たる。

import type { SearchJob } from '../engine/service';

export type Sound = 'place' | 'pass' | 'gameOver';

export type Effect =
  | { type: 'start'; job: SearchJob }
  /** 実行中の探索を取り消す（結果は知らせない）。 */
  | { type: 'cancel' }
  /** 実行中の探索を止め、それまでの結果を知らせる。 */
  | { type: 'moveNow' }
  | { type: 'clearTt' }
  | { type: 'reconfigure'; ttMib: number; threads: number }
  | { type: 'sound'; sound: Sound };
