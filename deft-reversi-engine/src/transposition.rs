//! ロックフリー置換表（Transposition Table：一度調べた局面の探索結果を保存し、別の手順で同じ局面に到達したときに再利用する表）です。
//!
//! 複数スレッドから同時に読み書きしてもミューテックスで待たされないよう、
//! 各スロットを seqlock 風のシーケンス番号と全フィールドの原子操作で保護しています。
//! 読み取り中に他スレッドの書き込みと競合して整合性チェックに失敗した場合は、
//! 単にキャッシュミスとして扱い探索を続けます。
//!
//! Linux 環境で 2 MiB 以上のテーブルを確保する場合は 2 MiB 境界へ揃えて
//! `madvise(MADV_HUGEPAGE)` を発行し、ランダムアクセス時の dTLB ミスを削減します。
use crate::Board;
use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering, fence};

/// 盤面 `(player, opponent)` から高速に 64 ビットハッシュを計算します（128 ビット乗算混合）。
#[inline(always)]
fn board_hash(board: Board) -> u64 {
    const K1: u64 = 0x2d35_8dcc_aa6c_78a5;
    const K2: u64 = 0x8bb8_4b93_962e_acc9;
    const K3: u64 = 0x4b33_a62e_d433_d4a3;
    let m1 = u128::from(board.player_bits() ^ K1).wrapping_mul(u128::from(board.opponent_bits() ^ K2));
    let lo = m1 as u64;
    let hi = (m1 >> 64) as u64;
    let m2 = u128::from(lo ^ K3).wrapping_mul(u128::from(hi ^ K1));
    (m2 as u64) ^ ((m2 >> 64) as u64)
}

/// 置換表の 1 エントリに格納する探索結果です（8 バイトにパックされます）。
#[derive(Clone, Copy, Debug)]
pub(crate) struct Entry {
    /// 評価値の下界です（fail-high：スコアが探索窓の上限 β 以上であると分かったときなどに記録します）。
    pub lower: i8,
    /// 評価値の上界です（fail-low：スコアが探索窓の下限 α 以下であると分かったときなどに記録します）。
    pub upper: i8,
    /// 探索深さです（中盤では残余深さ、終盤完全読み時は空きマス数を格納します）。
    pub depth: u8,
    /// 選択率です（ProbCut の信頼度ステージや完全読みフラグをエンコードした品質値を格納します）。
    pub quality: u8,
    /// 最善手のマスインデックスです（0..63、無効時は 64 以上）。
    pub best: u8,
    /// 次善手のマスインデックスです（着手順序付けの補助に使い、無効時は 64 以上）。
    pub second: u8,
    /// 探索世代番号です（古い探索で書かれたエントリの置き換え優先度を判定するために使います）。
    pub generation: u8,
    /// 終盤完全読み（石差スコア）モードでの結果か、中盤の評価値モードでの結果かを示します。
    pub exact_mode: bool,
}
impl Entry {
    /// 8 バイトの `u64` にパックします。`b[6]` の最上位ビット（128）を有効エントリの目印として立てます。
    #[inline(always)]
    fn pack(self) -> u64 {
        u64::from_le_bytes([
            self.lower as u8,
            self.upper as u8,
            self.depth,
            self.quality,
            self.best,
            self.generation,
            128 | self.exact_mode as u8,
            self.second,
        ])
    }
    /// `u64` から `Entry` を復元します。有効フラグ（`b[6] & 128`）が立っていなければ `None` を返します。
    #[inline(always)]
    fn unpack(bits: u64) -> Option<Self> {
        let b = bits.to_le_bytes();
        (b[6] & 128 != 0).then_some(Self {
            lower: b[0] as i8,
            upper: b[1] as i8,
            depth: b[2],
            quality: b[3],
            best: b[4],
            generation: b[5],
            exact_mode: b[6] & 1 != 0,
            second: b[7],
        })
    }
}
/// 置換表内の 1 スロット（32 バイト）です。`sequence` の偶奇で書き込み中かどうかを表現します。
#[derive(Default)]
struct Slot {
    sequence: AtomicU64,
    player: AtomicU64,
    opponent: AtomicU64,
    data: AtomicU64,
}
impl Slot {
    /// 盤面 `(player_bits, opponent_bits)` に一致する場合のみ整合性検証まで進めてエントリを返します。
    /// 盤面不一致のミス時はフェンスと再検証を省略して早期リターンします。
    #[inline(always)]
    fn read_matching(&self, player_bits: u64, opponent_bits: u64) -> Option<Entry> {
        let before = self.sequence.load(Ordering::Acquire);
        if before & 1 != 0 {
            return None;
        }
        if self.player.load(Ordering::Relaxed) != player_bits {
            return None;
        }
        if self.opponent.load(Ordering::Relaxed) != opponent_bits {
            return None;
        }
        let data = self.data.load(Ordering::Relaxed);
        fence(Ordering::Acquire);
        if self.sequence.load(Ordering::Relaxed) != before {
            return None;
        }
        Entry::unpack(data)
    }

    /// 整合性の取れたスナップショットをロックフリーで読み取ります。書き込み競合中または空スロットなら `None` を返します。
    #[inline(always)]
    fn read(&self) -> Option<(u64, u64, Entry)> {
        let before = self.sequence.load(Ordering::Acquire);
        if before & 1 != 0 {
            return None;
        }
        let player = self.player.load(Ordering::Relaxed);
        let opponent = self.opponent.load(Ordering::Relaxed);
        let data = self.data.load(Ordering::Relaxed);
        fence(Ordering::Acquire);
        if self.sequence.load(Ordering::Relaxed) != before {
            return None;
        }
        Some((player, opponent, Entry::unpack(data)?))
    }

    /// シングルスレッド専用の盤面一致読み取りです（フェンス・シーケンス再検証を省きます）。
    #[inline(always)]
    fn read_matching_serial(&self, player_bits: u64, opponent_bits: u64) -> Option<Entry> {
        if self.player.load(Ordering::Relaxed) != player_bits {
            return None;
        }
        if self.opponent.load(Ordering::Relaxed) != opponent_bits {
            return None;
        }
        Entry::unpack(self.data.load(Ordering::Relaxed))
    }

    /// シングルスレッド専用のスナップショット読み取りです。
    #[inline(always)]
    fn read_serial(&self) -> Option<(u64, u64, Entry)> {
        let data = self.data.load(Ordering::Relaxed);
        let entry = Entry::unpack(data)?;
        Some((
            self.player.load(Ordering::Relaxed),
            self.opponent.load(Ordering::Relaxed),
            entry,
        ))
    }

    /// シングルスレッド専用の書き込みです（`lock cmpxchg` とフェンスを省きます）。
    #[inline(always)]
    fn write_serial(&self, board: Board, value: Entry) {
        self.player.store(board.player_bits(), Ordering::Relaxed);
        self.opponent
            .store(board.opponent_bits(), Ordering::Relaxed);
        self.data.store(value.pack(), Ordering::Relaxed);
    }

    /// スロットが空いている（`sequence` が偶数）場合だけ CAS（Compare-And-Swap）で書き込み権を取り書き込みます。
    /// 他スレッドが書き込み中なら待たずにスキップします。
    #[inline(always)]
    fn write(&self, board: Board, value: Entry) {
        let seq = self.sequence.load(Ordering::Relaxed);
        if seq & 1 != 0
            || self
                .sequence
                .compare_exchange(
                    seq,
                    seq.wrapping_add(1),
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                )
                .is_err()
        {
            return;
        }
        // 奇数（書き込み中）を公開した後にデータを書き換え、最後に偶数へ戻して Release 公開します。
        fence(Ordering::Release);
        self.player.store(board.player_bits(), Ordering::Relaxed);
        self.opponent
            .store(board.opponent_bits(), Ordering::Relaxed);
        self.data.store(value.pack(), Ordering::Relaxed);
        self.sequence.store(seq.wrapping_add(2), Ordering::Release);
    }
}
/// 64 バイトのキャッシュラインに収まる 2-way 連想クラスタ（`Slot` × 2 = 64 バイト）です。
#[repr(align(64))]
#[derive(Default)]
struct Cluster {
    slots: [Slot; 2],
}

/// ゼロ初期化済みクラスタ配列を保持するアラインバッファです（Linux では THP ヒントを付与します）。
struct ClusterBuffer {
    ptr: NonNull<Cluster>,
    len: usize,
    layout: Layout,
}

// SAFETY: `Cluster` はすべて原子型（`AtomicU64`）で構成されており、複数スレッド間で安全に共有・送信できます。
unsafe impl Send for ClusterBuffer {}
unsafe impl Sync for ClusterBuffer {}

impl ClusterBuffer {
    fn new_zeroed(count: usize) -> Result<Self, &'static str> {
        let bytes = count
            .checked_mul(std::mem::size_of::<Cluster>())
            .ok_or("TT size overflow")?;
        const HUGE_PAGE: usize = 2 * 1024 * 1024;
        let align = if cfg!(target_os = "linux") && bytes >= HUGE_PAGE {
            HUGE_PAGE
        } else {
            std::mem::align_of::<Cluster>()
        };
        let layout = Layout::from_size_align(bytes, align).map_err(|_| "invalid TT layout")?;
        // SAFETY: `bytes >= 64 > 0` かつ `Cluster` の全フィールドは 0 ビット表現が妥当な初期状態（空スロット）です。
        let raw = unsafe { alloc_zeroed(layout) };
        let Some(ptr) = NonNull::new(raw.cast::<Cluster>()) else {
            return Err("TT allocation failed");
        };
        #[cfg(target_os = "linux")]
        if bytes >= HUGE_PAGE {
            const MADV_HUGEPAGE: i32 = 14;
            unsafe extern "C" {
                fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: i32) -> i32;
            }
            // SAFETY: `ptr` は `bytes` バイトの有効なメモリ領域を指し、`MADV_HUGEPAGE` の失敗は無視して安全です。
            unsafe {
                let _ = madvise(ptr.as_ptr().cast(), bytes, MADV_HUGEPAGE);
            }
        }
        Ok(Self {
            ptr,
            len: count,
            layout,
        })
    }

    #[inline(always)]
    fn as_slice(&self) -> &[Cluster] {
        // SAFETY: `ptr` は `len` 個の初期化済み `Cluster` を所有します。
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    fn clear(&mut self) {
        // SAFETY: `ptr` は `self.layout.size()` バイトの所有済み領域であり、全 0 ビットは有効な空スロット状態です。
        unsafe {
            std::ptr::write_bytes(self.ptr.as_ptr().cast::<u8>(), 0, self.layout.size());
        }
    }
}

impl Drop for ClusterBuffer {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` は `alloc_zeroed(self.layout)` で確保された領域です。
        unsafe {
            dealloc(self.ptr.as_ptr().cast(), self.layout);
        }
    }
}

/// 2 のべき乗個のクラスタからなる共有置換表です。
pub(crate) struct Table {
    clusters: ClusterBuffer,
    mask: usize,
}
impl Table {
    /// 既存のバッファを再利用して全スロットをゼロクリアします。
    pub(crate) fn clear(&mut self) {
        self.clusters.clear();
    }

    /// 指定サイズ（MiB）以下の最大の 2 のべき乗クラスタ数で置換表を確保します。
    pub(crate) fn new(mib: usize) -> Result<Self, &'static str> {
        let bytes = mib.checked_mul(1024 * 1024).ok_or("TT size overflow")?;
        if bytes < 64 {
            return Err("TT must be at least 1 MiB");
        }
        let count = 1usize << (usize::BITS - 1 - (bytes / 64).leading_zeros());
        let clusters = ClusterBuffer::new_zeroed(count)?;
        Ok(Self {
            clusters,
            mask: count - 1,
        })
    }

    /// 盤面に対応するクラスタのインデックスを返します。
    #[inline(always)]
    pub(crate) fn index(&self, board: Board) -> usize {
        (board_hash(board) as usize) & self.mask
    }

    /// 指定クラスタを L1/L2 キャッシュへプリフェッチします。
    #[inline(always)]
    pub(crate) fn prefetch_index(&self, index: usize) {
        debug_assert!(index <= self.mask);
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `index <= self.mask` より範囲内ポインタへの読み取りヒント命令です。
        unsafe {
            let ptr = self.clusters.as_slice().get_unchecked(index) as *const Cluster;
            std::arch::x86_64::_mm_prefetch(ptr.cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = index;
    }

    /// 算出済みクラスタインデックスから盤面に一致するエントリを検索して返します。
    #[inline(always)]
    pub(crate) fn get_at(&self, index: usize, board: Board) -> Option<Entry> {
        self.get_at_mode(index, board, true)
    }

    /// `parallel` が false のときはフェンスを省いたシングルスレッド経路で検索します。
    #[inline(always)]
    pub(crate) fn get_at_mode(&self, index: usize, board: Board, parallel: bool) -> Option<Entry> {
        debug_assert!(index <= self.mask);
        // SAFETY: `index` は `self.index(...)` により常に `0..=self.mask` に収まります。
        let slots = &unsafe { self.clusters.as_slice().get_unchecked(index) }.slots;
        let p = board.player_bits();
        let o = board.opponent_bits();
        if parallel {
            slots[0]
                .read_matching(p, o)
                .or_else(|| slots[1].read_matching(p, o))
        } else {
            slots[0]
                .read_matching_serial(p, o)
                .or_else(|| slots[1].read_matching_serial(p, o))
        }
    }

    /// 盤面に一致するエントリを検索して返します。
    #[inline(always)]
    pub(crate) fn get(&self, board: Board) -> Option<Entry> {
        self.get_at(self.index(board), board)
    }

    /// 算出済みクラスタインデックスへエントリを格納します。
    #[inline(always)]
    pub(crate) fn store_at(&self, index: usize, board: Board, value: Entry) {
        self.store_at_mode(index, board, value, true);
    }

    /// `parallel` が false のときは `lock cmpxchg` を省いたシングルスレッド経路で格納します。
    #[inline(always)]
    pub(crate) fn store_at_mode(
        &self,
        index: usize,
        board: Board,
        mut value: Entry,
        parallel: bool,
    ) {
        debug_assert!(index <= self.mask);
        // SAFETY: `index` は `self.index(...)` により常に `0..=self.mask` に収まります。
        let slots = &unsafe { self.clusters.as_slice().get_unchecked(index) }.slots;
        let snapshots = if parallel {
            [slots[0].read(), slots[1].read()]
        } else {
            [slots[0].read_serial(), slots[1].read_serial()]
        };
        let same = snapshots.iter().position(|s| {
            s.is_some_and(|(p, o, _)| p == board.player_bits() && o == board.opponent_bits())
        });
        let target = if let Some(i) = same {
            let old = snapshots[i].unwrap().2;
            let entry_rank = |e: Entry| {
                let q = if e.quality == 0 { u8::MAX } else { e.quality };
                (e.exact_mode, e.depth, q)
            };
            if old.generation == value.generation && entry_rank(value) < entry_rank(old) {
                return;
            }
            if value.best >= 64 {
                value.best = old.best;
                value.second = old.second;
            } else if value.best != old.best {
                value.second = old.best;
            } else {
                value.second = old.second;
            }
            if old.depth == value.depth
                && old.quality == value.quality
                && old.exact_mode == value.exact_mode
            {
                let lower = old.lower.max(value.lower);
                let upper = old.upper.min(value.upper);
                if lower <= upper {
                    value.lower = lower;
                    value.upper = upper;
                }
            }
            i
        } else {
            snapshots
                .iter()
                .position(Option::is_none)
                .unwrap_or_else(|| {
                    let rank = |i: usize| {
                        let e = snapshots[i].unwrap().2;
                        let q = if e.quality == 0 { u8::MAX } else { e.quality };
                        (e.generation == value.generation, e.exact_mode, e.depth, q)
                    };
                    if rank(0) <= rank(1) { 0 } else { 1 }
                })
        };
        if parallel {
            slots[target].write(board, value);
        } else {
            slots[target].write_serial(board, value);
        }
    }

    /// 置換表へエントリを格納します。
    /// 同じ盤面が既にあれば最善手・次善手の履歴や上下界をマージし、
    /// なければ空きスロット、または世代が古く探索が浅い側のスロットを上書きします。
    #[inline(always)]
    pub(crate) fn store(&self, board: Board, value: Entry) {
        self.store_at(self.index(board), board, value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn layout_and_bound_merge() {
        assert_eq!(std::mem::size_of::<Cluster>(), 64);
        let table = Table::new(1).unwrap();
        let board = Board::new();
        let entry = Entry {
            lower: -10,
            upper: 64,
            depth: 5,
            quality: 0,
            best: 19,
            second: 64,
            generation: 1,
            exact_mode: false,
        };
        table.store(board, entry);
        table.store(
            board,
            Entry {
                lower: -64,
                upper: 10,
                ..entry
            },
        );
        let value = table.get(board).unwrap();
        assert_eq!((value.lower, value.upper), (-10, 10));
        assert!(table.get(board.board_after_pass()).is_none());
    }
}

#[cfg(test)]
mod concurrent_tests {
    use super::*;
    use std::{sync::Arc, thread};
    #[test]
    fn concurrent_snapshots_match_their_board() {
        let table = Arc::new(Table {
            clusters: ClusterBuffer::new_zeroed(1).unwrap(),
            mask: 0,
        });
        let mut threads = Vec::new();
        for id in 0..4 {
            let table = table.clone();
            threads.push(thread::spawn(move || {
                for n in 0..10000 {
                    let board = Board::from_bits(1u64 << id, 1u64 << (id + 8)).unwrap();
                    table.store(
                        board,
                        Entry {
                            lower: id as i8,
                            upper: id as i8,
                            depth: 5,
                            quality: 0,
                            best: 19,
                            second: 64,
                            generation: n as u8,
                            exact_mode: false,
                        },
                    );
                    if let Some(entry) = table.get(board) {
                        assert_eq!(entry.lower, id as i8);
                        assert_eq!(entry.upper, id as i8);
                    }
                }
            }));
        }
        for thread in threads {
            thread.join().unwrap();
        }
    }
}
