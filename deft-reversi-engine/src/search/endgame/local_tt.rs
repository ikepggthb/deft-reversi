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
pub(super) struct DeepCache {
    buf: DeepBuffer,
    hi_len: usize,
    lo_len: usize,
}

#[inline(always)]
fn mul_hi64(hash: u64, len: usize) -> usize {
    ((u128::from(hash) * u128::from(len as u64)) >> 64) as usize
}

impl DeepCache {
    fn ensure(&mut self, bytes: usize) {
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
    pub(super) fn is_ready(&self) -> bool {
        self.buf.len != 0
    }

    /// 空きマス数 `empties`（7..=15）に応じたスロット番号を返します（10..=15 は上位層、7..=9 は下位層）。
    #[inline(always)]
    pub(super) fn slot(&self, hash: u64, empties: u8) -> usize {
        debug_assert!(self.is_ready(), "DeepCache::slot called before prepare()");
        if empties >= 10 {
            mul_hi64(hash, self.hi_len)
        } else {
            self.hi_len + mul_hi64(hash, self.lo_len)
        }
    }

    /// 空き 10〜15 マス（上位層）専用のスロット番号を返します（ETC 向け）。
    #[inline(always)]
    pub(super) fn slot_hi(&self, hash: u64) -> usize {
        debug_assert!(
            self.is_ready(),
            "DeepCache::slot_hi called before prepare()"
        );
        mul_hi64(hash, self.hi_len)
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
        unsafe { RawEntry::probe_ptr(self.buf.as_ptr().add(slot), board, alpha) }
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
        unsafe { RawEntry::store_ptr(self.buf.as_mut_ptr().add(slot), board, alpha, score) }
    }
}

/// Shallow（空き 4〜6 マス）向けの L2 常駐 1-way ハッシュキャッシュです。
/// `nodes` カウンタを同居させることで `shallow_fast` / `ordered_fast` の引数を 6 整数レジスタ以内に収めます。
#[derive(Default)]
pub(super) struct ShallowCache {
    table: Box<[RawEntry]>,
    mask: usize,
    pub(super) nodes: u64,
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
        debug_assert!(
            !self.table.is_empty(),
            "ShallowCache::slot called before prepare()"
        );
        (hash as usize) & self.mask
    }

    #[inline(always)]
    pub(super) fn probe(&self, slot: usize, board: Board, alpha: i32) -> Option<i32> {
        debug_assert!(!self.table.is_empty() && slot <= self.mask);
        // SAFETY: `slot` は `self.slot(...)` により常に `0..self.table.len()` の範囲内に収まります。
        unsafe { RawEntry::probe_ptr(self.table.as_ptr().add(slot), board, alpha) }
    }

    #[inline(always)]
    pub(super) fn store(&mut self, slot: usize, board: Board, alpha: i32, score: i32) {
        debug_assert!(!self.table.is_empty() && slot <= self.mask);
        // SAFETY: `slot` は `self.slot(...)` により常に `0..self.table.len()` の範囲内に収まります。
        unsafe { RawEntry::store_ptr(self.table.as_mut_ptr().add(slot), board, alpha, score) }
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
    fn ensure_for(&mut self, threads: usize) {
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
    fn ensure_for(&mut self, threads: usize) {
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

/// Deep（空き 7〜12 マス）・Shallow（空き 5〜6 マス）・評価キャッシュ・全幅中盤キャッシュ・History テーブルを束ねたスレッド専有キャッシュです。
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
