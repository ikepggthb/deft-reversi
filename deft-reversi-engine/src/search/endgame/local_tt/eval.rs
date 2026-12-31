//! 3-way 静的評価キャッシュ（[`EvalCache`]）です。

use super::board_hash;
use crate::Board;

/// 評価キャッシュ 1 スロットです（128 ビット完全盤面一致により衝突ゼロを保証します）。
/// `raw` は `-8192..=8192`（1/128 石単位）を格納し、`tag` は 0=空、1=線形パターンのみ、2=PEN 込みを表します。
#[derive(Clone, Copy)]
#[repr(C, packed)]
struct EvalEntry {
    player: u64,
    opponent: u64,
    raw: i16,
    tag: u8,
}

impl EvalEntry {
    const EMPTY: Self = Self {
        player: 0,
        opponent: 0,
        raw: 0,
        tag: 0,
    };
}

/// 64B キャッシュライン 1 本に収まる 3-way 評価キャッシュバケットです（3×19B + 1B cursor = 58B <= 64B）。
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct EvalBucket {
    entries: [EvalEntry; 3],
    cursor: u8,
    _pad: [u8; 6],
}

const _: () = assert!(std::mem::size_of::<EvalBucket>() == 64);

impl EvalBucket {
    const EMPTY: Self = Self {
        entries: [EvalEntry::EMPTY; 3],
        cursor: 0,
        _pad: [0; 6],
    };
}

/// スレッドローカルな 3-way 静的評価値キャッシュです（スレッド数に応じて容量調整、完全盤面一致）。
#[derive(Default)]
pub(in crate::search) struct EvalCache {
    table: Box<[EvalBucket]>,
    mask: usize,
}

impl EvalCache {
    const MIN_BUCKETS: usize = 1_024;
    const SINGLE_THREAD_BUCKETS: usize = 8_192;

    /// スレッド数に応じて 3-way 64B バケット数を調整します。
    /// 1T では L2 キャッシュ内に収まる 8,192 バケット（24,576 件・512 KiB）、
    /// 多スレッド（20T 等）では L3 上の NNUE 埋め込みテーブルを追い出さない 1,024 バケット（64 KiB）を使います。
    pub(super) fn ensure_for(&mut self, threads: usize) {
        if self.table.is_empty() {
            let buckets = if threads <= 1 {
                Self::SINGLE_THREAD_BUCKETS
            } else if threads <= 4 {
                4_096
            } else if threads <= 16 {
                2_048
            } else {
                Self::MIN_BUCKETS
            };
            self.allocate(buckets);
        }
    }

    #[inline(always)]
    fn ensure(&mut self) {
        if self.table.is_empty() {
            self.allocate(Self::MIN_BUCKETS);
        }
    }

    #[cold]
    #[inline(never)]
    fn allocate(&mut self, buckets: usize) {
        self.table = vec![EvalBucket::EMPTY; buckets].into_boxed_slice();
        self.mask = buckets - 1;
    }

    #[inline(always)]
    pub(in crate::search) fn probe(&mut self, board: Board, use_pen: bool) -> (usize, Option<i32>) {
        self.ensure();
        let slot = (board_hash(board) as usize) & self.mask;
        let want_tag = if use_pen { 2 } else { 1 };
        let p = board.player_bits();
        let o = board.opponent_bits();
        // SAFETY: `self.ensure()` により `slot <= self.mask < self.table.len()` です。
        // 3-way すべてが単一 64B キャッシュライン内に整列しておりライン跨ぎが発生しません。
        unsafe {
            let bucket = self.table.get_unchecked(slot);
            for i in 0..3 {
                let ptr = bucket.entries.as_ptr().add(i);
                if std::ptr::addr_of!((*ptr).player).read_unaligned() == p
                    && std::ptr::addr_of!((*ptr).opponent).read_unaligned() == o
                    && std::ptr::addr_of!((*ptr).tag).read_unaligned() == want_tag
                {
                    return (
                        slot,
                        Some(i32::from(std::ptr::addr_of!((*ptr).raw).read_unaligned())),
                    );
                }
            }
            (slot, None)
        }
    }

    #[inline(always)]
    pub(in crate::search) fn store(&mut self, slot: usize, board: Board, raw: i32, use_pen: bool) {
        debug_assert!(slot < self.table.len());
        let tag = if use_pen { 2 } else { 1 };
        // SAFETY: `slot` は `probe` により `0..self.table.len()` に収まっています。
        unsafe {
            let bucket = self.table.get_unchecked_mut(slot);
            let idx = usize::from(bucket.cursor);
            *bucket.entries.get_unchecked_mut(idx) = EvalEntry {
                player: board.player_bits(),
                opponent: board.opponent_bits(),
                raw: raw.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16,
                tag,
            };
            bucket.cursor = if idx == 2 { 0 } else { (idx + 1) as u8 };
        }
    }
}
