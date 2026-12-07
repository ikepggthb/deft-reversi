//! スレッドローカルな 2 段構成の終盤置換表（Deep キャッシュ + Shallow キャッシュ）です。
//!
//! 終盤の残り 12 マス以下では探索速度が非常に速く、共有置換表への原子操作や競合コストが目立ちます。
//! そのため各スレッド上の `Context` がこの軽量キャッシュを専有し、
//! 空き 7〜12 マス向けの `deep` と空き 4〜6 マス向けの `shallow` の 2 層に分けて
//! 厳密な完全読みの上下界のみを 18 バイトのパック構造体で高密度に保持します。
//!
//! ## 出典
//!
//! 18 バイトのパック構造体による 2 段キャッシュ（Deep / Shallow）およびスレッド数に応じた容量配分は、
//! [Neural Reversi](https://github.com/natsutteatsuiyone/neural-reversi)（GPL-3.0-or-later）の
//! `search/endgame/cache.rs` に基づいています。
use crate::Board;
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};

/// スレッド全体で分け合う Deep キャッシュ（空き 7〜12 マス）の基準容量（バイト）です。
const TOTAL_DEEP_BYTES: usize = 4 * 1024 * 1024;
/// スレッド全体で分け合う Shallow キャッシュ（空き 4〜6 マス）の基準容量（バイト）です。
const TOTAL_SHALLOW_BYTES: usize = 256 * 1024;
/// 1 スレッドあたりの Deep キャッシュ最小容量（バイト）です。
const MIN_DEEP_BYTES: usize = 256 * 1024;
/// 1 スレッドあたりの Shallow キャッシュ最小・最大容量（バイト）です。
const MIN_SHALLOW_BYTES: usize = 128 * 1024;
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

const LOWER_UNSET: i8 = -65;
const UPPER_UNSET: i8 = 65;

/// 18 バイトのパック構造体による 1-way 終盤キャッシュエントリです。
#[derive(Clone, Copy)]
#[repr(C, packed)]
struct RawEntry {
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
        let bytes = count * std::mem::size_of::<RawEntry>();
        const HUGE_PAGE: usize = 2 * 1024 * 1024;
        let alloc_bytes = if cfg!(target_arch = "x86_64")
            && cfg!(target_os = "linux")
            && bytes >= HUGE_PAGE / 2
        {
            (bytes + HUGE_PAGE - 1) & !(HUGE_PAGE - 1)
        } else {
            bytes
        };
        let align = if cfg!(target_os = "linux") && alloc_bytes >= HUGE_PAGE {
            HUGE_PAGE
        } else {
            64
        };
        let layout = std::alloc::Layout::from_size_align(alloc_bytes, align)
            .expect("valid DeepCache layout");
        // SAFETY: `alloc_bytes > 0` です。直後に全要素を `RawEntry::EMPTY` で初期化します。
        let raw = unsafe { std::alloc::alloc(layout) };
        let Some(ptr) = std::ptr::NonNull::new(raw.cast::<RawEntry>()) else {
            std::alloc::handle_alloc_error(layout);
        };
        #[cfg(target_os = "linux")]
        if alloc_bytes >= HUGE_PAGE {
            const MADV_HUGEPAGE: i32 = 14;
            unsafe extern "C" {
                fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: i32) -> i32;
            }
            // SAFETY: `ptr` は `alloc_bytes` バイトの有効な領域を指します。
            unsafe {
                let _ = madvise(ptr.as_ptr().cast(), alloc_bytes, MADV_HUGEPAGE);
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

/// Deep（空き 7〜12 マス）向けの 2 層分離 1-way ハッシュキャッシュです。
///
/// 単一の 2 MiB HugePage バッファを上位層（空き 10〜12 マス）と下位層（空き 7〜9 マス）に分離し、
/// 大量に発生する空き 7〜9 マスノードが高価値な空き 10〜12 マスエントリを追い出すのを防ぎます。
#[derive(Default)]
pub(super) struct DeepCache {
    buf: DeepBuffer,
    hi_mask: usize,
    lo_offset: usize,
    lo_mask: usize,
}

impl DeepCache {
    fn ensure(&mut self, bytes: usize) {
        if self.buf.len == 0 {
            let total_entries = (bytes / std::mem::size_of::<RawEntry>()).max(2);
            // 既定 2 MiB（116,508 エントリ）では hi=32,768 + lo=65,536 = 98,304 エントリ（1.69 MiB）となり、
            // 単一の 2 MiB HugePage に完全に収まります。
            let hi_raw = (total_entries / 3).max(1);
            let hi_count = 1usize << (usize::BITS - 1 - hi_raw.leading_zeros());
            let lo_raw = total_entries.saturating_sub(hi_count).max(1);
            let lo_count = 1usize << (usize::BITS - 1 - lo_raw.leading_zeros());
            self.buf = DeepBuffer::allocate(hi_count + lo_count);
            self.hi_mask = hi_count - 1;
            self.lo_offset = hi_count;
            self.lo_mask = lo_count - 1;
        }
    }

    #[inline(always)]
    pub(super) fn is_ready(&self) -> bool {
        self.buf.len != 0
    }

    /// 空きマス数 `empties`（7..=12）に応じたスロット番号を返します（10..=12 は上位層、7..=9 は下位層）。
    #[inline(always)]
    pub(super) fn slot(&self, hash: u64, empties: u8) -> usize {
        if empties >= 10 {
            (hash as usize) & self.hi_mask
        } else {
            self.lo_offset + ((hash as usize) & self.lo_mask)
        }
    }

    /// 空き 10〜12 マス（上位層）専用のスロット番号を返します（ETC 向け）。
    #[inline(always)]
    pub(super) fn slot_hi(&self, hash: u64) -> usize {
        (hash as usize) & self.hi_mask
    }

    #[inline(always)]
    pub(super) fn prefetch(&self, slot: usize) {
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
    pub(super) fn probe(&self, slot: usize, board: Board, alpha: i32) -> Option<i32> {
        debug_assert!(slot < self.buf.len);
        // SAFETY: `slot` は `self.slot(...)` により常に `0..self.buf.len` の範囲内に収まります。
        let e = unsafe { *self.buf.as_ptr().add(slot) };
        if ((e.player ^ board.player_bits()) | (e.opponent ^ board.opponent_bits())) != 0 {
            return None;
        }
        let lower = i32::from(e.lower);
        if lower > alpha {
            return Some(lower);
        }
        let upper = i32::from(e.upper);
        if upper <= alpha {
            return Some(upper);
        }
        None
    }

    #[inline(always)]
    pub(super) fn store(
        &mut self,
        slot: usize,
        board: Board,
        _empties: u8,
        alpha: i32,
        score: i32,
    ) {
        debug_assert!(slot < self.buf.len);
        // SAFETY: `slot` は `self.slot(...)` により常に `0..self.buf.len` の範囲内に収まります。
        let ptr = unsafe { self.buf.as_mut_ptr().add(slot) };
        let mut e = unsafe { *ptr };
        if ((e.player ^ board.player_bits()) | (e.opponent ^ board.opponent_bits())) != 0 {
            e = RawEntry {
                player: board.player_bits(),
                opponent: board.opponent_bits(),
                lower: LOWER_UNSET,
                upper: UPPER_UNSET,
            };
        }
        if score > alpha {
            e.lower = e.lower.max(score as i8);
        } else {
            e.upper = e.upper.min(score as i8);
        }
        unsafe { *ptr = e };
    }
}

/// Shallow（空き 4〜6 マス）向けの L2 常駐 1-way ハッシュキャッシュです。
#[derive(Default)]
pub(super) struct ShallowCache {
    table: Box<[RawEntry]>,
    mask: usize,
}

impl ShallowCache {
    fn ensure(&mut self, bytes: usize) {
        if self.table.is_empty() {
            let raw = (bytes / std::mem::size_of::<RawEntry>()).max(1);
            let count = raw.next_power_of_two();
            self.table = vec![RawEntry::EMPTY; count].into_boxed_slice();
            self.mask = count - 1;
        }
    }

    #[inline(always)]
    pub(super) fn slot(&self, hash: u64) -> usize {
        (hash as usize) & self.mask
    }

    #[inline(always)]
    pub(super) fn probe(&self, slot: usize, board: Board, alpha: i32) -> Option<i32> {
        debug_assert!(slot <= self.mask);
        // SAFETY: `slot` は `self.slot(...)` により常に `0..self.table.len()` の範囲内に収まります。
        let e = unsafe { *self.table.get_unchecked(slot) };
        if ((e.player ^ board.player_bits()) | (e.opponent ^ board.opponent_bits())) != 0 {
            return None;
        }
        let lower = i32::from(e.lower);
        if lower > alpha {
            return Some(lower);
        }
        let upper = i32::from(e.upper);
        if upper <= alpha {
            return Some(upper);
        }
        None
    }

    #[inline(always)]
    pub(super) fn store(&mut self, slot: usize, board: Board, alpha: i32, score: i32) {
        debug_assert!(slot <= self.mask);
        // SAFETY: `slot` は `self.slot(...)` により常に `0..self.table.len()` の範囲内に収まります。
        let ptr = unsafe { self.table.as_mut_ptr().add(slot) };
        let mut e = unsafe { *ptr };
        if ((e.player ^ board.player_bits()) | (e.opponent ^ board.opponent_bits())) != 0 {
            e = RawEntry {
                player: board.player_bits(),
                opponent: board.opponent_bits(),
                lower: LOWER_UNSET,
                upper: UPPER_UNSET,
            };
        }
        if score > alpha {
            e.lower = e.lower.max(score as i8);
        } else {
            e.upper = e.upper.min(score as i8);
        }
        unsafe { *ptr = e };
    }
}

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

/// スレッドローカルな静的評価値キャッシュです（スレッド数に応じて容量調整、完全盤面一致）。
#[derive(Default)]
pub(in crate::search) struct EvalCache {
    table: Box<[EvalEntry]>,
    mask: usize,
}

impl EvalCache {
    const MIN_SLOTS: usize = 8_192;
    const SINGLE_THREAD_SLOTS: usize = 131_072;

    fn ensure_for(&mut self, threads: usize) {
        if self.table.is_empty() {
            let slots = if threads <= 1 {
                Self::SINGLE_THREAD_SLOTS
            } else if threads <= 4 {
                32_768
            } else {
                Self::MIN_SLOTS
            };
            self.allocate(slots);
        }
    }

    #[inline(always)]
    fn ensure(&mut self) {
        if self.table.is_empty() {
            self.allocate(Self::MIN_SLOTS);
        }
    }

    #[cold]
    #[inline(never)]
    fn allocate(&mut self, slots: usize) {
        self.table = vec![EvalEntry::EMPTY; slots].into_boxed_slice();
        self.mask = slots - 1;
    }

    #[inline(always)]
    pub(in crate::search) fn probe(&mut self, board: Board, use_pen: bool) -> (usize, Option<i32>) {
        self.ensure();
        let slot = (board_hash(board) as usize) & self.mask;
        let want_tag = if use_pen { 2 } else { 1 };
        // SAFETY: `self.ensure()` により `slot <= self.mask < self.table.len()` です。
        let entry = unsafe { *self.table.get_unchecked(slot) };
        if entry.tag == want_tag
            && entry.player == board.player_bits()
            && entry.opponent == board.opponent_bits()
        {
            (slot, Some(i32::from(entry.raw)))
        } else {
            (slot, None)
        }
    }

    #[inline(always)]
    pub(in crate::search) fn store(&mut self, slot: usize, board: Board, raw: i32, use_pen: bool) {
        debug_assert!(slot < self.table.len());
        let tag = if use_pen { 2 } else { 1 };
        // SAFETY: `slot` は `probe` により `0..self.table.len()` に収まっています。
        unsafe {
            *self.table.get_unchecked_mut(slot) = EvalEntry {
                player: board.player_bits(),
                opponent: board.opponent_bits(),
                raw: raw as i16,
                tag,
            };
        }
    }
}

/// Deep（空き 7〜12 マス）・Shallow（空き 4〜6 マス）・評価キャッシュを束ねたスレッド専有キャッシュです。
#[derive(Default)]
pub(in crate::search) struct EndgameCache {
    pub(super) deep: DeepCache,
    pub(super) shallow: ShallowCache,
    pub(in crate::search) eval: EvalCache,
}

static NEXT_EPOCH: AtomicU64 = AtomicU64::new(1);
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

impl EndgameCache {
    /// キャッシュ内容をすべてクリアします。
    pub(in crate::search) fn clear(&mut self) {
        *self = Self::default();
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
    }

    /// 評価キャッシュだけをスレッド数に応じた容量で事前確保します（中盤探索開始時用）。
    #[inline(always)]
    pub(in crate::search) fn prepare_eval(&mut self, threads: usize) {
        self.eval.ensure_for(threads);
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
}
