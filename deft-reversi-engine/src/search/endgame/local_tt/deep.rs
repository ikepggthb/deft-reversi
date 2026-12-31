//! 終盤 Deep（空き 7〜15 マス）および Shallow（空き 5〜6 マス）スレッドローカル置換表です。

use crate::Board;

pub(super) const LOWER_UNSET: i8 = -65;
pub(super) const UPPER_UNSET: i8 = 65;

/// 18 バイトのパック構造体による 1-way 終盤キャッシュエントリです。
#[derive(Clone, Copy)]
#[repr(C, packed)]
pub(super) struct RawEntry {
    player: u64,
    opponent: u64,
    lower: i8,
    upper: i8,
}

const _: () = assert!(std::mem::size_of::<RawEntry>() == 18);

impl RawEntry {
    const EMPTY: Self = Self {
        player: 0,
        opponent: 0,
        lower: LOWER_UNSET,
        upper: UPPER_UNSET,
    };

    /// `ptr` が指すスロットを照会し、`alpha` で枝刈り可能なら確定スコアを返します。
    ///
    /// ミス率が高い（75〜85%）ため `player` を単独ロードして不一致なら即座に返すことで、
    /// 18 バイト構造体が 64 バイトキャッシュラインを跨ぐ場合（28.1%）の不要な 2 回目ロードを避けます。
    ///
    /// # Safety
    /// `ptr` は有効な初期化済み `RawEntry` を指している必要があります。
    #[inline(always)]
    unsafe fn probe_ptr(ptr: *const Self, board: Board, alpha: i32) -> Option<i32> {
        unsafe {
            if std::ptr::addr_of!((*ptr).player).read_unaligned() != board.player_bits()
                || std::ptr::addr_of!((*ptr).opponent).read_unaligned() != board.opponent_bits()
            {
                return None;
            }
            let lower = i32::from(std::ptr::addr_of!((*ptr).lower).read_unaligned());
            if lower > alpha {
                return Some(lower);
            }
            let upper = i32::from(std::ptr::addr_of!((*ptr).upper).read_unaligned());
            if upper <= alpha {
                return Some(upper);
            }
            None
        }
    }

    /// `ptr` が指すスロットへ Null-Window 探索の結果を格納します。
    ///
    /// 同一盤面への追記時は対応する 1 バイト（`lower` または `upper`）だけを更新し、
    /// 不要な 18 バイト全体の上書きを避けます。
    ///
    /// # Safety
    /// `ptr` は有効な書き込み可能 `RawEntry` を指している必要があります。
    #[inline(always)]
    unsafe fn store_ptr(ptr: *mut Self, board: Board, alpha: i32, score: i32) {
        unsafe {
            if std::ptr::addr_of!((*ptr).player).read_unaligned() == board.player_bits()
                && std::ptr::addr_of!((*ptr).opponent).read_unaligned() == board.opponent_bits()
            {
                if score > alpha {
                    let lp = std::ptr::addr_of_mut!((*ptr).lower);
                    lp.write_unaligned(lp.read_unaligned().max(score as i8));
                } else {
                    let up = std::ptr::addr_of_mut!((*ptr).upper);
                    up.write_unaligned(up.read_unaligned().min(score as i8));
                }
            } else {
                let (lower, upper) = if score > alpha {
                    (score as i8, UPPER_UNSET)
                } else {
                    (LOWER_UNSET, score as i8)
                };
                ptr.write(Self {
                    player: board.player_bits(),
                    opponent: board.opponent_bits(),
                    lower,
                    upper,
                });
            }
        }
    }
}

/// 2 MiB 境界アラインメント＋Linux `MADV_HUGEPAGE` で確保した `RawEntry` バッファです。
struct DeepBuffer {
    ptr: std::ptr::NonNull<RawEntry>,
    len: usize,
    layout: std::alloc::Layout,
}

// SAFETY: `DeepBuffer` はスレッドローカルキャッシュとして所有権単位でのみ移動され、共有されません。
unsafe impl Send for DeepBuffer {}

impl Default for DeepBuffer {
    fn default() -> Self {
        Self {
            ptr: std::ptr::NonNull::dangling(),
            len: 0,
            layout: std::alloc::Layout::new::<RawEntry>(),
        }
    }
}

impl DeepBuffer {
    fn allocate(count: usize) -> Self {
        assert!(count > 0, "DeepBuffer::allocate requires count > 0");
        let bytes = count
            .checked_mul(std::mem::size_of::<RawEntry>())
            .expect("DeepCache size overflow");
        let (layout, use_huge) =
            crate::memory::hugepage_layout(bytes, 64, crate::memory::HUGE_PAGE_BYTES / 2, true)
                .expect("valid DeepCache layout");
        // SAFETY: `layout.size() > 0` です。直後に全要素を `RawEntry::EMPTY` で初期化します。
        let raw = unsafe { std::alloc::alloc(layout) };
        let Some(ptr) = std::ptr::NonNull::new(raw.cast::<RawEntry>()) else {
            std::alloc::handle_alloc_error(layout);
        };
        if use_huge {
            // SAFETY: `ptr` は `layout.size()` バイトの有効な領域を指します。
            unsafe {
                crate::memory::advise_hugepage(ptr.as_ptr().cast(), layout.size());
            }
        }
        // SAFETY: `ptr` は `count` 個以上の `RawEntry` を格納できる有効な領域です。`MaybeUninit` 経由で初期化します。
        unsafe {
            let slice = std::slice::from_raw_parts_mut(
                ptr.as_ptr().cast::<std::mem::MaybeUninit<RawEntry>>(),
                count,
            );
            slice.fill(std::mem::MaybeUninit::new(RawEntry::EMPTY));
        }
        Self {
            ptr,
            len: count,
            layout,
        }
    }

    #[inline(always)]
    fn as_ptr(&self) -> *const RawEntry {
        self.ptr.as_ptr()
    }

    #[inline(always)]
    fn as_mut_ptr(&mut self) -> *mut RawEntry {
        self.ptr.as_ptr()
    }
}

impl Drop for DeepBuffer {
    fn drop(&mut self) {
        if self.len != 0 {
            // SAFETY: `self.ptr` は `alloc(self.layout)` で確保された領域です。
            unsafe {
                std::alloc::dealloc(self.ptr.as_ptr().cast(), self.layout);
            }
        }
    }
}

/// Deep（空き 7〜15 マス）向けの 2 層分離 1-way ハッシュキャッシュです。
///
/// 上位層（空き 10〜15 マス、37.5%）と下位層（空き 7〜9 マス、62.5%）に分離し、
/// 大量に発生する空き 7〜9 マスノードが高価値な空き 10〜15 マスエントリを追い出すのを防ぎます。
#[derive(Default)]
pub(in crate::search::endgame) struct DeepCache {
    buf: DeepBuffer,
    hi_len: usize,
    lo_len: usize,
}

#[inline(always)]
fn mul_hi64(hash: u64, len: usize) -> usize {
    ((u128::from(hash) * u128::from(len as u64)) >> 64) as usize
}

impl DeepCache {
    pub(in crate::search::endgame) fn ensure(&mut self, bytes: usize) {
        if self.buf.len == 0 {
            let total_entries = (bytes / std::mem::size_of::<RawEntry>()).max(2);
            let hi_count = ((total_entries * 3) >> 3).max(1);
            let lo_count = total_entries.saturating_sub(hi_count).max(1);
            self.buf = DeepBuffer::allocate(hi_count + lo_count);
            self.hi_len = hi_count;
            self.lo_len = lo_count;
        }
    }

    #[inline(always)]
    pub(in crate::search::endgame) fn is_ready(&self) -> bool {
        self.buf.len != 0
    }

    /// 空きマス数 `empties`（7..=15）に応じたスロット番号を返します（10..=15 は上位層、7..=9 は下位層）。
    #[inline(always)]
    pub(in crate::search::endgame) fn slot(&self, hash: u64, empties: u8) -> usize {
        debug_assert!(self.is_ready(), "DeepCache::slot called before prepare()");
        if empties >= 10 {
            mul_hi64(hash, self.hi_len)
        } else {
            self.hi_len + mul_hi64(hash, self.lo_len)
        }
    }

    /// 空き 10〜15 マス（上位層）専用のスロット番号を返します（ETC 向け）。
    #[inline(always)]
    pub(in crate::search::endgame) fn slot_hi(&self, hash: u64) -> usize {
        debug_assert!(
            self.is_ready(),
            "DeepCache::slot_hi called before prepare()"
        );
        mul_hi64(hash, self.hi_len)
    }

    #[inline(always)]
    pub(in crate::search::endgame) fn prefetch(&self, slot: usize) {
        debug_assert!(slot < self.buf.len);
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `slot < self.buf.len` です。
        unsafe {
            let ptr = self.buf.as_ptr().add(slot);
            std::arch::x86_64::_mm_prefetch(ptr.cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = slot;
    }

    #[inline(always)]
    pub(in crate::search::endgame) fn probe(
        &self,
        slot: usize,
        board: Board,
        alpha: i32,
    ) -> Option<i32> {
        debug_assert!(slot < self.buf.len);
        // SAFETY: `slot` は `self.slot(...)` により常に `0..self.buf.len` の範囲内に収まります。
        unsafe { RawEntry::probe_ptr(self.buf.as_ptr().add(slot), board, alpha) }
    }

    #[inline(always)]
    pub(in crate::search::endgame) fn store(
        &mut self,
        slot: usize,
        board: Board,
        _empties: u8,
        alpha: i32,
        score: i32,
    ) {
        debug_assert!(slot < self.buf.len);
        // SAFETY: `slot` は `self.slot(...)` により常に `0..self.buf.len` の範囲内に収まります。
        unsafe { RawEntry::store_ptr(self.buf.as_mut_ptr().add(slot), board, alpha, score) }
    }
}

/// Shallow（空き 4〜6 マス）向けの L2 常駐 1-way ハッシュキャッシュです。
/// `nodes` カウンタを同居させることで `shallow_fast` / `ordered_fast` の引数を 6 整数レジスタ以内に収めます。
#[derive(Default)]
pub(in crate::search::endgame) struct ShallowCache {
    table: Box<[RawEntry]>,
    mask: usize,
    pub(in crate::search::endgame) nodes: u64,
}

impl ShallowCache {
    pub(in crate::search::endgame) fn ensure(&mut self, bytes: usize) {
        if self.table.is_empty() {
            let raw = (bytes / std::mem::size_of::<RawEntry>()).max(1);
            let count = raw.next_power_of_two();
            self.table = vec![RawEntry::EMPTY; count].into_boxed_slice();
            self.mask = count - 1;
        }
    }

    #[inline(always)]
    pub(in crate::search::endgame) fn slot(&self, hash: u64) -> usize {
        debug_assert!(
            !self.table.is_empty(),
            "ShallowCache::slot called before prepare()"
        );
        (hash as usize) & self.mask
    }

    #[inline(always)]
    pub(in crate::search::endgame) fn probe(
        &self,
        slot: usize,
        board: Board,
        alpha: i32,
    ) -> Option<i32> {
        debug_assert!(!self.table.is_empty() && slot <= self.mask);
        // SAFETY: `slot` は `self.slot(...)` により常に `0..self.table.len()` の範囲内に収まります。
        unsafe { RawEntry::probe_ptr(self.table.as_ptr().add(slot), board, alpha) }
    }

    #[inline(always)]
    pub(in crate::search::endgame) fn store(
        &mut self,
        slot: usize,
        board: Board,
        alpha: i32,
        score: i32,
    ) {
        debug_assert!(!self.table.is_empty() && slot <= self.mask);
        // SAFETY: `slot` は `self.slot(...)` により常に `0..self.table.len()` の範囲内に収まります。
        unsafe { RawEntry::store_ptr(self.table.as_mut_ptr().add(slot), board, alpha, score) }
    }
}
