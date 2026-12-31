//! 全幅中盤探索（ProbCut なしの純粋ミニマックス）向け 3-way スレッドローカル置換表（[`MidCache`]）です。

use super::board_hash;
use super::deep::{LOWER_UNSET, UPPER_UNSET};
use crate::Board;

/// 全幅中盤探索（ProbCut なしの純粋ミニマックス、`probcut_shallow` など）専用のスレッドローカル置換表エントリです。
/// 128 ビット完全盤面一致で衝突ゼロを保証し、共有置換表の終盤エントリと競合せず高速に再利用できます。
#[derive(Clone, Copy)]
#[repr(C, packed)]
struct MidEntry {
    player: u64,
    opponent: u64,
    lower: i8,
    upper: i8,
    depth: u8,
    best: u8,
}

const _: () = assert!(std::mem::size_of::<MidEntry>() == 20);

impl MidEntry {
    const EMPTY: Self = Self {
        player: 0,
        opponent: 0,
        lower: LOWER_UNSET,
        upper: UPPER_UNSET,
        depth: 0,
        best: 64,
    };
}

/// 64B キャッシュライン 1 本に収まる 3-way 全幅中盤キャッシュバケットです（3×20B + 1B cursor = 61B <= 64B）。
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct MidBucket {
    entries: [MidEntry; 3],
    cursor: u8,
    _pad: [u8; 3],
}

const _: () = assert!(std::mem::size_of::<MidBucket>() == 64);

impl MidBucket {
    const EMPTY: Self = Self {
        entries: [MidEntry::EMPTY; 3],
        cursor: 0,
        _pad: [0; 3],
    };
}

/// 全幅中盤探索（`exact = false, probcut = false`）専用の L2 収容 2 層 3-way スレッドローカル置換表です。
/// 上位層（`depth >= 4`）と下位層（`depth = 2..=3`）に分離し、浅いノードが深い検証結果を追い出すのを防ぎます。
#[derive(Default)]
pub(in crate::search) struct MidCache {
    table: Box<[MidBucket]>,
    hi_mask: usize,
    lo_offset: usize,
    lo_mask: usize,
}

impl MidCache {
    const MIN_HI_BUCKETS: usize = 1_024;
    const MIN_LO_BUCKETS: usize = 2_048;

    /// スレッド数に応じて上位層（`depth >= 4`）・下位層（`depth = 2..=3`）の 3-way 64B バケット数を調整します。
    /// 1T では 2.5 MiB を使って中盤の同一局面再探索を約 6〜8% 削減し、
    /// 20T では 192 KiB/スレッドに抑えて L3 キャッシュ競合を防ぎます。
    pub(super) fn ensure_for(&mut self, threads: usize) {
        if self.table.is_empty() {
            let (hi, lo) = if threads <= 1 {
                (8_192, 32_768)
            } else if threads <= 4 {
                (4_096, 8_192)
            } else if threads <= 16 {
                (2_048, 4_096)
            } else {
                (Self::MIN_HI_BUCKETS, Self::MIN_LO_BUCKETS)
            };
            self.allocate_sized(hi, lo);
        }
    }

    #[inline(always)]
    fn ensure(&mut self) {
        if self.table.is_empty() {
            self.allocate_sized(Self::MIN_HI_BUCKETS, Self::MIN_LO_BUCKETS);
        }
    }

    #[cold]
    #[inline(never)]
    fn allocate_sized(&mut self, hi: usize, lo: usize) {
        self.table = vec![MidBucket::EMPTY; hi + lo].into_boxed_slice();
        self.hi_mask = hi - 1;
        self.lo_offset = hi;
        self.lo_mask = lo - 1;
    }

    #[inline(always)]
    fn slot_index(&self, board: Board, depth: u8) -> usize {
        let h = board_hash(board) as usize;
        if depth >= 4 {
            h & self.hi_mask
        } else {
            self.lo_offset + (h & self.lo_mask)
        }
    }

    /// 盤面・深さ一致時の `(slot, Some((lower, upper)), best)` を返します。
    /// 深さが違っても盤面一致なら最善手ヒント `best` だけを返します。
    #[inline(always)]
    pub(in crate::search) fn probe(
        &mut self,
        board: Board,
        depth: u8,
    ) -> (usize, Option<(i32, i32)>, u8) {
        self.ensure();
        let slot = self.slot_index(board, depth);
        let p = board.player_bits();
        let o = board.opponent_bits();
        // SAFETY: `self.ensure()` により `slot < self.table.len()` です。
        // 先頭 8B の `player` を最初に照合してミス時の不要な構造体コピーを避けます。
        let bucket = unsafe { self.table.get_unchecked(slot) };
        let mut hint = 64u8;
        for i in 0..3 {
            // SAFETY: `i < 3 == bucket.entries.len()` であり、`MidEntry` は `#[repr(C, packed)]` のため
            // `read_unaligned` で各フィールドを読み出します。
            unsafe {
                let ptr = bucket.entries.as_ptr().add(i);
                let ep = std::ptr::addr_of!((*ptr).player).read_unaligned();
                if ep == p {
                    let eo = std::ptr::addr_of!((*ptr).opponent).read_unaligned();
                    let ed = std::ptr::addr_of!((*ptr).depth).read_unaligned();
                    if ed != 0 && eo == o {
                        let eb = std::ptr::addr_of!((*ptr).best).read_unaligned();
                        if ed == depth {
                            let el = std::ptr::addr_of!((*ptr).lower).read_unaligned();
                            let eu = std::ptr::addr_of!((*ptr).upper).read_unaligned();
                            return (slot, Some((i32::from(el), i32::from(eu))), eb);
                        }
                        hint = eb;
                    }
                }
            }
        }
        (slot, None, hint)
    }

    /// 子ノード（ETC）用に読み取り専用で `(lower, upper)` を照会します。
    #[inline(always)]
    pub(in crate::search) fn probe_child(&self, board: Board, depth: u8) -> Option<(i32, i32)> {
        if self.table.is_empty() {
            return None;
        }
        let slot = self.slot_index(board, depth);
        let p = board.player_bits();
        let o = board.opponent_bits();
        // SAFETY: `!self.table.is_empty()` より `slot < self.table.len()` です。
        let bucket = unsafe { self.table.get_unchecked(slot) };
        for i in 0..3 {
            // SAFETY: `i < 3 == bucket.entries.len()`。packed 構造体フィールドを `read_unaligned` で参照します。
            unsafe {
                let ptr = bucket.entries.as_ptr().add(i);
                if std::ptr::addr_of!((*ptr).player).read_unaligned() == p
                    && std::ptr::addr_of!((*ptr).opponent).read_unaligned() == o
                    && std::ptr::addr_of!((*ptr).depth).read_unaligned() == depth
                {
                    let el = std::ptr::addr_of!((*ptr).lower).read_unaligned();
                    let eu = std::ptr::addr_of!((*ptr).upper).read_unaligned();
                    return Some((i32::from(el), i32::from(eu)));
                }
            }
        }
        None
    }

    /// 探索結果の厳密な上下界と最善手を格納します（同一盤面・同一深さなら上下界をマージします）。
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(in crate::search) fn store(
        &mut self,
        slot: usize,
        board: Board,
        depth: u8,
        score: i32,
        alpha: i32,
        beta: i32,
        best: u8,
    ) {
        debug_assert!(slot < self.table.len());
        let new_lower = if score > alpha {
            score.clamp(-64, 64) as i8
        } else {
            -64
        };
        let new_upper = if score < beta {
            score.clamp(-64, 64) as i8
        } else {
            64
        };
        let p = board.player_bits();
        let o = board.opponent_bits();
        // SAFETY: `slot` は `probe` により `0..self.table.len()` に収まっています。
        let bucket = unsafe { self.table.get_unchecked_mut(slot) };
        let mut match_idx: Option<usize> = None;
        let mut empty_idx: Option<usize> = None;
        for i in 0..3 {
            // SAFETY: `i < 3 == bucket.entries.len()`。
            let e = unsafe { *bucket.entries.get_unchecked(i) };
            if e.depth == 0 {
                if empty_idx.is_none() {
                    empty_idx = Some(i);
                }
            } else if e.player == p && e.opponent == o {
                match_idx = Some(i);
                break;
            }
        }
        let target = if let Some(i) = match_idx {
            // SAFETY: `match_idx` は `0..3` の有効なウェイ番号です。
            let old = unsafe { *bucket.entries.get_unchecked(i) };
            if old.depth > depth {
                return;
            }
            let (lower, upper, best_sq) = if old.depth == depth {
                let l = old.lower.max(new_lower);
                let u = old.upper.min(new_upper);
                let b = if best < 64 { best } else { old.best };
                if l <= u {
                    (l, u, b)
                } else {
                    (new_lower, new_upper, b)
                }
            } else {
                let b = if best < 64 { best } else { old.best };
                (new_lower, new_upper, b)
            };
            // SAFETY: `i < 3 == bucket.entries.len()`。
            unsafe {
                *bucket.entries.get_unchecked_mut(i) = MidEntry {
                    player: p,
                    opponent: o,
                    lower,
                    upper,
                    depth,
                    best: best_sq,
                };
            }
            return;
        } else if let Some(i) = empty_idx {
            i
        } else {
            let c = usize::from(bucket.cursor);
            debug_assert!(c < 3);
            let mut pick = c;
            // カーソル位置がより深いエントリなら、浅いウェイを優先して置き換えます。
            // SAFETY: `bucket.cursor` は常に `0..3` の範囲で更新されます。
            if unsafe { bucket.entries.get_unchecked(c).depth } > depth {
                for j in 0..3 {
                    // SAFETY: `j < 3 == bucket.entries.len()`。
                    if unsafe { bucket.entries.get_unchecked(j).depth } <= depth {
                        pick = j;
                        break;
                    }
                }
            }
            bucket.cursor = if pick == 2 { 0 } else { (pick + 1) as u8 };
            pick
        };
        // SAFETY: `target` は `0..3` の有効なウェイ番号です。
        unsafe {
            *bucket.entries.get_unchecked_mut(target) = MidEntry {
                player: p,
                opponent: o,
                lower: new_lower,
                upper: new_upper,
                depth,
                best,
            };
        }
    }
}
