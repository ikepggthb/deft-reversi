//! スレッドローカルな各種探索キャッシュ（終盤 Deep / Shallow 置換表・中盤 1-way 置換表・静的評価キャッシュ）です。
//!
//! 終盤の残り 15 マス以下では探索速度が非常に速く、共有置換表への原子操作や競合コストが目立ちます。
//! そのため各スレッド上の `Context` がこの軽量キャッシュを専有し、
//! 空き 7〜15 マス向けの `deep` と空き 5〜6 マス向けの `shallow` の 2 層に分けて
//! 厳密な完全読みの上下界のみを 18 バイトのパック構造体で高密度に保持します。
//!
//! ## 出典
//!
//! 18 バイトのパック構造体による 2 段キャッシュ（Deep / Shallow）およびスレッド数に応じた容量配分は、
//! [Neural Reversi](https://github.com/natsutteatsuiyone/neural-reversi)（GPL-3.0-or-later）の
//! `search/endgame/cache.rs` に基づいています。

mod deep;
mod eval;
mod mid;

#[cfg(test)]
use deep::RawEntry;
pub(super) use deep::{DeepCache, ShallowCache};
pub(in crate::search) use eval::EvalCache;
pub(in crate::search) use mid::MidCache;

use crate::Board;
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};

/// スレッド全体で分け合う Deep キャッシュ（空き 7〜15 マス）の基準容量（バイト）です。
const TOTAL_DEEP_BYTES: usize = 2 * 1024 * 1024;
/// スレッド全体で分け合う Shallow キャッシュ（空き 5〜6 マス）の基準容量（バイト）です。
const TOTAL_SHALLOW_BYTES: usize = 256 * 1024;
/// 1 スレッドあたりの Deep キャッシュ最小容量（バイト）です。
const MIN_DEEP_BYTES: usize = 512 * 1024;
/// 1 スレッドあたりの Shallow キャッシュ最小・最大容量（バイト）です。
const MIN_SHALLOW_BYTES: usize = 64 * 1024;
const MAX_SHALLOW_BYTES: usize = 128 * 1024;

/// 盤面 `(player, opponent)` から高速に 64 ビットハッシュを計算します（単一 128 ビット乗算混合）。
#[inline(always)]
pub(in crate::search) fn board_hash(board: Board) -> u64 {
    const K1: u64 = 0x2d35_8dcc_aa6c_78a5;
    const K2: u64 = 0x8bb8_4b93_962e_acc9;
    let m =
        u128::from(board.player_bits() ^ K1).wrapping_mul(u128::from(board.opponent_bits() ^ K2));
    (m as u64) ^ ((m >> 64) as u64)
}

/// Deep（空き 7〜15 マス）・Shallow（空き 5〜6 マス）・評価キャッシュ・全幅中盤キャッシュ・History テーブルを束ねたスレッド専有キャッシュです。
pub(in crate::search) struct EndgameCache {
    pub(super) deep: DeepCache,
    pub(super) shallow: ShallowCache,
    pub(in crate::search) eval: EvalCache,
    pub(in crate::search) mid: MidCache,
    /// 手番パリティ（`empties & 1`）× マス番号の History Heuristic スコア（`[-4096, 4096]`）。
    pub(in crate::search) history: [[i32; 64]; 2],
    /// 最後に History を同期（減衰）したルート探索のエポック番号です。
    history_epoch: u64,
}

impl Default for EndgameCache {
    fn default() -> Self {
        Self {
            deep: DeepCache::default(),
            shallow: ShallowCache::default(),
            eval: EvalCache::default(),
            mid: MidCache::default(),
            history: [[0; 64]; 2],
            history_epoch: 0,
        }
    }
}

static NEXT_EPOCH: AtomicU64 = AtomicU64::new(1);
static NEXT_HISTORY_EPOCH: AtomicU64 = AtomicU64::new(1);
thread_local! {
    /// スレッド上のどのコンテキストも保持していない間（ヘルパージョブ間や、マスターが合流待ちで
    /// 子孫ジョブを実行している間）に一時退避されるキャッシュと、その生成エポック番号です。
    static THREAD_CACHE: RefCell<(u64, EndgameCache)> = RefCell::new((0, EndgameCache::default()));
}

/// モデル・MPC・共有置換表の 1 つの状態に対してプロセス内で一意なエポック（世代）番号を発行します。
/// 新しいエポックが発行されると、古いエポック下で作成されたキャッシュは自動的に破棄されます。
pub(in crate::search) fn new_cache_epoch() -> u64 {
    NEXT_EPOCH.fetch_add(1, Ordering::Relaxed)
}

/// 1 回のルート探索ごとに一意な History 減衰エポック番号を発行します。
pub(in crate::search) fn new_history_epoch() -> u64 {
    NEXT_HISTORY_EPOCH.fetch_add(1, Ordering::Relaxed)
}

impl EndgameCache {
    /// キャッシュ内容をすべてクリアします。
    pub(in crate::search) fn clear(&mut self) {
        *self = Self::default();
    }

    /// 次探索に向けて History テーブルを 1/8 へ減衰させます（Ymatioun 式 `/= 8` 減衰、ゼロ方向切り捨て）。
    #[inline]
    pub(in crate::search) fn decay_history(&mut self) {
        for side in &mut self.history {
            for v in side.iter_mut() {
                *v /= 8;
            }
        }
    }

    /// ルート探索エポックが変わった初回のみ History テーブルを 1 回減衰させます。
    #[inline]
    pub(in crate::search) fn sync_history_epoch(&mut self, history_epoch: u64) {
        if self.history_epoch != history_epoch {
            if self.history_epoch != 0 {
                self.decay_history();
            }
            self.history_epoch = history_epoch;
        }
    }

    /// 指定手番・マスの History スコアを返します。
    #[inline(always)]
    pub(in crate::search) fn history_score(&self, side: usize, sq: u8) -> i32 {
        debug_assert!(side < 2 && sq < 64);
        // SAFETY: `side < 2` かつ `sq < 64` です。
        unsafe {
            *self
                .history
                .get_unchecked(side)
                .get_unchecked(usize::from(sq))
        }
    }

    /// Gravity 方式で History スコアを `[-4096, 4096]` 範囲に収めながら更新します。
    #[inline(always)]
    pub(in crate::search) fn update_history(&mut self, side: usize, sq: u8, delta: i32) {
        debug_assert!(side < 2 && sq < 64);
        const MAX_HIST: i32 = 4096;
        let d = delta.clamp(-MAX_HIST, MAX_HIST);
        // SAFETY: `side < 2` かつ `sq < 64` です。
        let slot = unsafe {
            self.history
                .get_unchecked_mut(side)
                .get_unchecked_mut(usize::from(sq))
        };
        *slot += d - (*slot * d.abs()) / MAX_HIST;
    }

    /// ベータカットを起こした手に正のボーナス、先行して不発だった手に負のペナルティを与えます。
    #[inline]
    pub(in crate::search) fn record_cutoff(
        &mut self,
        side: usize,
        best_sq: u8,
        bonus: i32,
        failed: impl Iterator<Item = u8>,
    ) {
        self.update_history(side, best_sq, bonus);
        for sq in failed {
            self.update_history(side, sq, -bonus);
        }
    }

    /// 必要時にスレッド数に応じた容量で両キャッシュを確保します。
    #[inline(always)]
    pub(in crate::search) fn prepare(&mut self, threads: usize) {
        if !self.deep.is_ready() {
            self.allocate(threads);
        }
    }

    #[cold]
    #[inline(never)]
    fn allocate(&mut self, threads: usize) {
        let threads = threads.max(1);
        let deep_bytes = (TOTAL_DEEP_BYTES / threads).max(MIN_DEEP_BYTES);
        let shallow_bytes =
            (TOTAL_SHALLOW_BYTES / threads).clamp(MIN_SHALLOW_BYTES, MAX_SHALLOW_BYTES);
        self.deep.ensure(deep_bytes);
        self.shallow.ensure(shallow_bytes);
        self.eval.ensure_for(threads);
        self.mid.ensure_for(threads);
    }

    /// 評価キャッシュ・中盤キャッシュをスレッド数に応じた容量で事前確保します（中盤探索開始時用）。
    #[inline(always)]
    pub(in crate::search) fn prepare_eval(&mut self, threads: usize) {
        self.eval.ensure_for(threads);
        self.mid.ensure_for(threads);
    }

    /// Deep キャッシュから `score <= alpha` の fail-low 境界を引きます（空き 13 マスの ETC 用）。
    #[inline(always)]
    pub(in crate::search) fn deep_fail_low(&self, board: Board, alpha: i32) -> Option<i32> {
        if !self.deep.is_ready() {
            return None;
        }
        let slot = self.deep.slot(board_hash(board), board.empty_count());
        self.deep.probe(slot, board, alpha).filter(|&s| s <= alpha)
    }

    /// Deep キャッシュ上位層（空き 10〜12 マス）から厳密上下界を引きます。
    #[inline(always)]
    pub(in crate::search) fn deep_probe_hi(&self, board: Board, alpha: i32) -> Option<i32> {
        if !self.deep.is_ready() {
            return None;
        }
        let slot = self.deep.slot(board_hash(board), board.empty_count());
        self.deep.probe(slot, board, alpha)
    }

    /// このスレッドに退避されているキャッシュが `epoch` 一致であれば取り出し、不一致なら空を返します。
    pub(in crate::search) fn take_thread(epoch: u64) -> Self {
        THREAD_CACHE.with(|slot| {
            let mut slot = slot.borrow_mut();
            let cache = std::mem::take(&mut slot.1);
            if slot.0 == epoch {
                cache
            } else {
                Self::default()
            }
        })
    }

    /// `epoch` と紐づけてキャッシュをスレッドローカルスロットへ退避します。
    pub(in crate::search) fn put_thread(self, epoch: u64) {
        THREAD_CACHE.with(|slot| *slot.borrow_mut() = (epoch, self));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_entry_size_and_hash_distinction() {
        assert_eq!(std::mem::size_of::<RawEntry>(), 18);
        let a = Board::from_bits(0x5545555555555540, 0xaabaaaaaaaaaaa80).unwrap();
        let b = Board::from_bits(0x5555555555455540, 0xaaaaaaaaaabaaa80).unwrap();
        assert_ne!(board_hash(a), board_hash(b));
    }

    #[test]
    fn thread_cache_is_reused_only_under_its_epoch() {
        let board = Board::from_bits(0x5545555555555540, 0xaabaaaaaaaaaaa80).unwrap();
        let (epoch, stale) = (new_cache_epoch(), new_cache_epoch());
        let mut cache = EndgameCache::default();
        cache.prepare(1);
        let slot = cache.deep.slot(board_hash(board), 10);
        cache.deep.store(slot, board, 10, 9, 10);
        cache.put_thread(epoch);
        let cache = EndgameCache::take_thread(epoch);
        let slot = cache.deep.slot(board_hash(board), 10);
        assert_eq!(cache.deep.probe(slot, board, 9), Some(10));
        assert!(!EndgameCache::take_thread(epoch).deep.is_ready());
        cache.put_thread(epoch);
        assert!(!EndgameCache::take_thread(stale).deep.is_ready());
    }

    #[test]
    fn mid_cache_merges_bounds_and_separates_depth_tiers() {
        let board = Board::new();
        let mut mid = MidCache::default();
        let (slot_hi, bounds, best) = mid.probe(board, 4);
        assert_eq!(bounds, None);
        assert_eq!(best, 64);
        mid.store(slot_hi, board, 4, 2, 1, 2, 19);
        let (_, bounds, best) = mid.probe(board, 4);
        assert_eq!(bounds, Some((2, 64)));
        assert_eq!(best, 19);
        assert_eq!(mid.probe_child(board, 4), Some((2, 64)));
        // 下位層（depth=2..=3）への格納が上位層（depth>=4）を追い出さないことを確認します。
        let (slot_lo, _, _) = mid.probe(board, 2);
        mid.store(slot_lo, board, 2, -3, -3, -2, 64);
        assert_eq!(mid.probe_child(board, 2), Some((-64, -3)));
        assert_eq!(mid.probe_child(board, 4), Some((2, 64)));
        // 同一盤面・同一深さへの相補的な上界格納で [2, 2] にマージされ、最善手 19 も保持されます。
        mid.store(slot_hi, board, 4, 2, 2, 3, 64);
        let (_, bounds, best) = mid.probe(board, 4);
        assert_eq!(bounds, Some((2, 2)));
        assert_eq!(best, 19);
    }

    #[test]
    fn history_gravity_bounds_and_decay() {
        let mut cache = EndgameCache::default();
        for _ in 0..200 {
            cache.record_cutoff(0, 10, 512, [20u8, 21].into_iter());
        }
        let pos = cache.history_score(0, 10);
        let neg = cache.history_score(0, 20);
        assert!((1..=4096).contains(&pos), "pos={pos}");
        assert!((-4096..0).contains(&neg), "neg={neg}");
        assert_eq!(cache.history_score(1, 10), 0);
        cache.decay_history();
        assert_eq!(cache.history_score(0, 10), pos / 8);
        assert_eq!(cache.history_score(0, 20), neg / 8);
        for _ in 0..8 {
            cache.decay_history();
        }
        assert_eq!(cache.history_score(0, 10), 0);
        assert_eq!(cache.history_score(0, 20), 0);

        // sync_history_epoch は同一ルート探索内では再減衰せず、新エポックで 1 回だけ減衰する。
        let (e1, e2) = (new_history_epoch(), new_history_epoch());
        cache.sync_history_epoch(e1);
        cache.record_cutoff(0, 10, 512, [20u8].into_iter());
        let p1 = cache.history_score(0, 10);
        let n1 = cache.history_score(0, 20);
        cache.sync_history_epoch(e1);
        assert_eq!(cache.history_score(0, 10), p1);
        assert_eq!(cache.history_score(0, 20), n1);
        cache.sync_history_epoch(e2);
        assert_eq!(cache.history_score(0, 10), p1 / 8);
        assert_eq!(cache.history_score(0, 20), n1 / 8);
    }
}
