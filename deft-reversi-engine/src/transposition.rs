//! ロックフリー置換表（Transposition Table：一度調べた局面の探索結果を保存し、別の手順で同じ局面に到達したときに再利用する表）です。
//!
//! 複数スレッドから同時に読み書きしてもミューテックスや CAS（`lock cmpxchg`）で待たされないよう、
//! Hyatt / Mann 型の XOR ロックレスハッシング（`key_xor_data = sig ^ data`）を採用しています。
//! 1 スロットを 16 バイト（64 ビット署名 XOR データ + 64 ビットパック済みエントリ）に収めることで、
//! 64 バイトのキャッシュラインあたり 4-way 連想クラスタ（256 MiB で 1,677 万スロット）を実現します。
//!
//! Linux 環境で 2 MiB 以上のテーブルを確保する場合は 2 MiB 境界へ揃えて
//! `madvise(MADV_HUGEPAGE)` を発行し、ランダムアクセス時の dTLB ミスを削減します。
use crate::{Board, parallel::Pool};
use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ptr::NonNull;
use std::sync::{
    Arc, Condvar, Mutex,
    atomic::{AtomicU64, AtomicUsize, Ordering},
};

/// 盤面 `(player, opponent)` からクラスタ索引ハッシュと 64 ビット検証署名のペアを高速に計算します。
#[inline(always)]
fn board_hash_pair(board: Board) -> (u64, u64) {
    const K1: u64 = 0x2d35_8dcc_aa6c_78a5;
    const K2: u64 = 0x8bb8_4b93_962e_acc9;
    const K3: u64 = 0x4b33_a62e_d433_d4a3;
    let p = board.player_bits();
    let o = board.opponent_bits();
    let m1 = u128::from(p ^ K1).wrapping_mul(u128::from(o ^ K2));
    let lo1 = m1 as u64;
    let hi1 = (m1 >> 64) as u64;
    let m2 = u128::from(lo1 ^ K3).wrapping_mul(u128::from(hi1 ^ K1));
    let lo2 = m2 as u64;
    let hi2 = (m2 >> 64) as u64;
    let idx_hash = lo2 ^ hi2;
    let sig = lo1 ^ hi2.rotate_left(31) ^ p.rotate_left(17) ^ o.rotate_left(43);
    (idx_hash, sig)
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
/// 置換表内の 1 スロット（16 バイト）です。XOR ロックレスハッシングで原子性と整合性を保ちます。
#[derive(Default)]
struct Slot {
    key_xor_data: AtomicU64,
    data: AtomicU64,
}
impl Slot {
    /// 64 ビット署名 `sig` に一致する場合のみエントリを返します（並列・単一スレッド共通のロックフリー経路）。
    #[inline(always)]
    fn read_matching(&self, sig: u64) -> Option<Entry> {
        let data = self.data.load(Ordering::Relaxed);
        let key = self.key_xor_data.load(Ordering::Relaxed);
        if (key ^ data) == sig {
            Entry::unpack(data)
        } else {
            None
        }
    }

    /// スロットの `(sig, Entry)` スナップショットを読み取ります。空スロットなら `None` を返します。
    #[inline(always)]
    fn read(&self) -> Option<(u64, Entry)> {
        let data = self.data.load(Ordering::Relaxed);
        let entry = Entry::unpack(data)?;
        let key = self.key_xor_data.load(Ordering::Relaxed);
        Some((key ^ data, entry))
    }

    /// ロックフリー（`lock cmpxchg` なし）でスロットへ書き込みます。
    #[inline(always)]
    fn write(&self, sig: u64, value: Entry) {
        let packed = value.pack();
        self.key_xor_data.store(sig ^ packed, Ordering::Relaxed);
        self.data.store(packed, Ordering::Relaxed);
    }
}
/// 64 バイトのキャッシュラインに収まる 4-way 連想クラスタ（`Slot` × 4 = 64 バイト）です。
#[repr(align(64))]
#[derive(Default)]
struct Cluster {
    slots: [Slot; 4],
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
        if count == 0 {
            return Err("TT cluster count must be non-zero");
        }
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

    fn clear_parallel(&mut self, pool: &Pool, threads: usize) {
        // glibc の memset が非テンポラルストア（vmovntdq）を使う閾値（L3 の約 3/4）を確実に上回るよう、
        // 1 チャンクあたり最低 32 MiB を確保して RFO 帯域ロスを防ぎます。
        // またデスクトップ級の 2ch DDR5 では 4〜8 スレッドでメモリ帯域が飽和するため上限を 8 とします。
        const MIN_CHUNK_BYTES: usize = 32 * 1024 * 1024;
        const MAX_CLEAR_THREADS: usize = 8;
        self.clear_parallel_with_min_chunk(pool, threads.min(MAX_CLEAR_THREADS), MIN_CHUNK_BYTES);
    }

    fn clear_parallel_with_min_chunk(
        &mut self,
        pool: &Pool,
        threads: usize,
        min_chunk_bytes: usize,
    ) {
        const PAGE_BYTES: usize = 4096;
        let total_bytes = self.layout.size();
        let max_chunks = total_bytes / min_chunk_bytes.max(PAGE_BYTES);
        let num_chunks = threads.min(max_chunks);
        if num_chunks <= 1 {
            self.clear();
            return;
        }
        let total_pages = total_bytes / PAGE_BYTES;

        struct SendRange {
            ptr: *mut u8,
            len: usize,
        }
        // SAFETY: 各チャンクは互いに重複しない排他的なサブ領域のみを指し、
        // `clear_parallel_with_min_chunk(&mut self)` が完了を待つ間 `ClusterBuffer` は生存・排他所有されます。
        unsafe impl Send for SendRange {}
        impl SendRange {
            unsafe fn zero(self) {
                // SAFETY: 呼び出し元がこの非重複範囲に対する排他書き込み権を保証します。
                unsafe {
                    std::ptr::write_bytes(self.ptr, 0, self.len);
                }
            }
        }

        struct ClearBarrier {
            remaining: AtomicUsize,
            done_lock: Mutex<()>,
            done_cv: Condvar,
        }
        impl ClearBarrier {
            fn complete(&self) {
                if self.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                    let _guard = crate::parallel::lock(&self.done_lock);
                    self.done_cv.notify_all();
                }
            }
            fn wait(&self) {
                if self.remaining.load(Ordering::Acquire) == 0 {
                    return;
                }
                let mut guard = crate::parallel::lock(&self.done_lock);
                while self.remaining.load(Ordering::Acquire) > 0 {
                    guard = self.done_cv.wait(guard).unwrap_or_else(|p| p.into_inner());
                }
            }
        }
        struct BarrierGuard(Arc<ClearBarrier>);
        impl Drop for BarrierGuard {
            fn drop(&mut self) {
                self.0.complete();
            }
        }

        let base = self.ptr.as_ptr().cast::<u8>();
        let worker_chunks = num_chunks - 1;
        let barrier = Arc::new(ClearBarrier {
            remaining: AtomicUsize::new(worker_chunks),
            done_lock: Mutex::new(()),
            done_cv: Condvar::new(),
        });

        let mut jobs = Vec::with_capacity(worker_chunks);
        for chunk in 1..num_chunks {
            let start = (total_pages * chunk / num_chunks) * PAGE_BYTES;
            let end = if chunk + 1 == num_chunks {
                total_bytes
            } else {
                (total_pages * (chunk + 1) / num_chunks) * PAGE_BYTES
            };
            // SAFETY: `start <= end <= total_bytes` は所有バッファ内の互いに素な範囲です。
            let range = SendRange {
                ptr: unsafe { base.add(start) },
                len: end - start,
            };
            let guard = BarrierGuard(barrier.clone());
            jobs.push(Box::new(move || {
                let _guard = guard;
                // SAFETY: このワーカーが排他担当する非重複範囲を全 0 クリアします。
                unsafe {
                    range.zero();
                }
            }) as crate::parallel::Job);
        }

        let leftover = pool.dispatch_batch(jobs);
        for job in leftover {
            job();
        }

        // 先頭チャンクは呼び出し元スレッド自身が処理します。
        let first_end = (total_pages / num_chunks) * PAGE_BYTES;
        // SAFETY: `[0, first_end)` はワーカーに割り当てた範囲と重複しません。
        unsafe {
            std::ptr::write_bytes(base, 0, first_end);
        }

        barrier.wait();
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
    /// `empties (0..=64)` ごとの `(band_base_cluster, band_mask)` ルックアップ表です（分岐なし O(1)）。
    bands: [(usize, usize); 65],
    #[cfg(debug_assertions)]
    len: usize,
}
impl Table {
    /// ワーカースレッドプールを使って全スロットを並列ゼロクリアします。
    pub(crate) fn clear_parallel(&mut self, pool: &Pool, threads: usize) {
        self.clusters.clear_parallel(pool, threads);
    }

    /// 指定サイズ（MiB）以下の最大の 2 のべき乗クラスタ数で置換表を確保します。
    pub(crate) fn new(mib: usize) -> Result<Self, &'static str> {
        Self::new_with_layout(mib, false)
    }

    /// フェーズ（空きマス帯）分離を適用した主置換表を確保します。
    pub(crate) fn new_phased(mib: usize) -> Result<Self, &'static str> {
        Self::new_with_layout(mib, true)
    }

    fn new_with_layout(mib: usize, phased: bool) -> Result<Self, &'static str> {
        let bytes = mib.checked_mul(1024 * 1024).ok_or("TT size overflow")?;
        if bytes < 64 {
            return Err("TT must be at least 1 MiB");
        }
        let count = 1usize << (usize::BITS - 1 - (bytes / 64).leading_zeros());
        let clusters = ClusterBuffer::new_zeroed(count)?;
        let mut bands = [(0usize, count - 1); 65];
        if phased && count >= 8 {
            // 終盤特化の 5 層フェーズ分離（総容量固定・すべて 2 のべき乗で端数ゼロ）：
            // 根に近い層ほど上書きされたときの再探索被害が大きいため、浅い高頻度帯から段階的に物理隔離します。
            //   e <= 15  : 1/4（高頻度・大量ストア帯を隔離）
            //   e 16..19 : 1/4
            //   e 20..23 : 1/4
            //   e 24..29 : 1/8（上位保護帯）
            //   e >= 30  : 1/8（根近傍・永久保護帯）
            let s8 = count / 8;
            let s4 = count / 4;
            for (e, slot) in bands.iter_mut().enumerate() {
                *slot = if e <= 15 {
                    (0, s4 - 1)
                } else if e <= 19 {
                    (s4, s4 - 1)
                } else if e <= 23 {
                    (s4 * 2, s4 - 1)
                } else if e <= 29 {
                    (s4 * 3, s8 - 1)
                } else {
                    (s4 * 3 + s8, s8 - 1)
                };
            }
        }
        Ok(Self {
            clusters,
            bands,
            #[cfg(debug_assertions)]
            len: count,
        })
    }

    /// 盤面に対応する `(クラスタインデックス, 64 ビット検証署名)` を返します。
    #[inline(always)]
    pub(crate) fn slot(&self, board: Board) -> (usize, u64) {
        let (idx_hash, sig) = board_hash_pair(board);
        let empties = usize::from(board.empty_count());
        // SAFETY: `board.empty_count()` は常に `0..=64` です。
        let (base, mask) = unsafe { *self.bands.get_unchecked(empties) };
        (base + ((idx_hash as usize) & mask), sig)
    }

    /// 指定クラスタを L1/L2 キャッシュへプリフェッチします。
    #[inline(always)]
    pub(crate) fn prefetch_index(&self, index: usize) {
        #[cfg(debug_assertions)]
        debug_assert!(index < self.len);
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `index < self.len` より範囲内ポインタへの読み取りヒント命令です。
        unsafe {
            let ptr = self.clusters.as_slice().get_unchecked(index) as *const Cluster;
            std::arch::x86_64::_mm_prefetch(ptr.cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = index;
    }

    /// 算出済み `(index, sig)` から盤面に一致するエントリを検索して返します。
    #[inline(always)]
    pub(crate) fn get_slot(&self, index: usize, sig: u64) -> Option<Entry> {
        #[cfg(debug_assertions)]
        debug_assert!(index < self.len);
        // SAFETY: `index` は `self.slot(...)` により常に `0..self.len` に収まります。
        let slots = &unsafe { self.clusters.as_slice().get_unchecked(index) }.slots;
        slots[0]
            .read_matching(sig)
            .or_else(|| slots[1].read_matching(sig))
            .or_else(|| slots[2].read_matching(sig))
            .or_else(|| slots[3].read_matching(sig))
    }

    /// 盤面に一致するエントリを検索して返します。
    #[inline(always)]
    pub(crate) fn get(&self, board: Board) -> Option<Entry> {
        let (index, sig) = self.slot(board);
        self.get_slot(index, sig)
    }

    /// 算出済み `(index, sig)` へエントリを格納します（4-way 置換＋XOR ロックレス書き込み）。
    #[inline(always)]
    pub(crate) fn store_slot(&self, index: usize, sig: u64, mut value: Entry) {
        #[cfg(debug_assertions)]
        debug_assert!(index < self.len);
        // SAFETY: `index` は `self.slot(...)` により常に `0..self.len` に収まります。
        let slots = &unsafe { self.clusters.as_slice().get_unchecked(index) }.slots;
        let snapshots = [
            slots[0].read(),
            slots[1].read(),
            slots[2].read(),
            slots[3].read(),
        ];
        let same = snapshots
            .iter()
            .position(|s| s.is_some_and(|(s_sig, _)| s_sig == sig));
        let target = if let Some(i) = same {
            let old = snapshots[i].unwrap().1;
            let entry_rank = |e: Entry| {
                let q = if e.quality == 0 { u8::MAX } else { e.quality };
                (e.exact_mode, e.depth, q)
            };
            if old.generation == value.generation && entry_rank(value) < entry_rank(old) {
                return;
            }
            let same_key = old.depth == value.depth
                && old.quality == value.quality
                && old.exact_mode == value.exact_mode;
            let merged_bounds = same_key
                .then(|| (old.lower.max(value.lower), old.upper.min(value.upper)))
                .filter(|(lower, upper)| lower <= upper);
            if merged_bounds.is_some() && old.lower > value.lower {
                // 旧エントリのほうが強い下界を持つ。`old.best` が 64（手なし）であっても、
                // 弱い下界しか証明していない `value.best` を強い下界の証明手に昇格させない。
                let new_move = value.best;
                value.best = old.best;
                value.second = if new_move < 64 && new_move != old.best {
                    new_move
                } else {
                    old.second
                };
            } else if value.best >= 64 {
                if (merged_bounds.is_some() && value.lower == old.lower) || value.lower <= -64 {
                    value.best = old.best;
                    value.second = old.second;
                } else {
                    // より強い下界を手なしで書き込む場合や別条件／境界矛盾の上書き時は、
                    // 旧 `best` を下界証明手として昇格させず、並び替え候補 `second` に留める。
                    value.second = if old.best < 64 { old.best } else { old.second };
                }
            } else if value.best != old.best {
                value.second = old.best;
            } else {
                value.second = old.second;
            }
            if let Some((lower, upper)) = merged_bounds {
                value.lower = lower;
                value.upper = upper;
            }
            // 内容が全く同一なら書き込みを省き、多スレッド並列時のキャッシュライン無効化（S→M）を防ぐ。
            if value.pack() == old.pack() {
                return;
            }
            i
        } else if let Some(empty) = snapshots.iter().position(Option::is_none) {
            empty
        } else {
            let rank = |i: usize| {
                let e = snapshots[i].unwrap().1;
                let q = if e.quality == 0 { u8::MAX } else { e.quality };
                (e.generation == value.generation, e.exact_mode, e.depth, q)
            };
            let mut victim = 0;
            let mut victim_rank = rank(0);
            for i in 1..4 {
                let r = rank(i);
                if r < victim_rank {
                    victim = i;
                    victim_rank = r;
                }
            }
            if !value.exact_mode {
                let v = snapshots[victim].unwrap().1;
                if v.generation == value.generation && v.exact_mode {
                    return;
                }
            }
            victim
        };
        slots[target].write(sig, value);
    }

    /// 置換表へエントリを格納します。
    /// 同じ盤面が既にあれば最善手・次善手の履歴や上下界をマージし、
    /// なければ空きスロット、または世代が古く探索が浅い側のスロットを上書きします。
    #[inline(always)]
    pub(crate) fn store(&self, board: Board, value: Entry) {
        let (index, sig) = self.slot(board);
        self.store_slot(index, sig, value);
    }

    /// ムーブオーダリング用の低優先度エントリを格納します。
    /// 同一世代の本探索エントリ（完全読み・全幅・上位選択率）を上書き・追い出ししない範囲でのみ格納します。
    #[inline(always)]
    pub(crate) fn store_ordering_slot(&self, index: usize, sig: u64, value: Entry) {
        #[cfg(debug_assertions)]
        debug_assert!(index < self.len);
        // SAFETY: `index` は `self.slot(...)` により常に `0..self.len` に収まります。
        let slots = &unsafe { self.clusters.as_slice().get_unchecked(index) }.slots;
        let snapshots = [
            slots[0].read(),
            slots[1].read(),
            slots[2].read(),
            slots[3].read(),
        ];
        let replaceable = |e: Entry| {
            e.generation != value.generation || (!e.exact_mode && e.quality == value.quality)
        };
        if let Some(i) = snapshots
            .iter()
            .position(|s| s.is_some_and(|(s_sig, _)| s_sig == sig))
        {
            let old = snapshots[i].unwrap().1;
            if replaceable(old) {
                self.store_slot(index, sig, value);
            }
            return;
        }
        if let Some(empty) = snapshots.iter().position(Option::is_none) {
            slots[empty].write(sig, value);
            return;
        }
        let mut best_victim: Option<(usize, (bool, u8))> = None;
        for (i, snap) in snapshots.iter().enumerate() {
            let e = snap.unwrap().1;
            if !replaceable(e) {
                continue;
            }
            let r = (e.generation == value.generation, e.depth);
            if best_victim.is_none_or(|(_, br)| r < br) {
                best_victim = Some((i, r));
            }
        }
        if let Some((victim, (same_gen, old_depth))) = best_victim
            && (!same_gen || old_depth <= value.depth)
        {
            slots[victim].write(sig, value);
        }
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

    #[test]
    fn phased_table_isolates_shallow_and_deep_bands() {
        let table = Table::new_phased(1).unwrap();
        let len = table.clusters.len;
        let q = len / 4;
        let e8 = len / 8;
        let expected_range = |empties: u8| -> std::ops::Range<usize> {
            if empties <= 15 {
                0..q
            } else if empties <= 19 {
                q..(q * 2)
            } else if empties <= 23 {
                (q * 2)..(q * 3)
            } else if empties <= 29 {
                (q * 3)..(q * 3 + e8)
            } else {
                (q * 3 + e8)..len
            }
        };
        for seed in 1..=16u64 {
            for empties in [14u8, 17, 21, 26, 36] {
                let board = crate::test_util::random_board(seed, empties);
                let (idx, _) = table.slot(board);
                let range = expected_range(empties);
                assert!(
                    range.contains(&idx),
                    "e={empties} mapped to {idx}, expected {range:?}"
                );
                let entry = Entry {
                    lower: -4,
                    upper: 4,
                    depth: empties,
                    quality: 2,
                    best: 10,
                    second: 64,
                    generation: 1,
                    exact_mode: true,
                };
                table.store(board, entry);
                assert_eq!(table.get(board).unwrap().depth, empties);
            }
        }
    }

    #[test]
    fn fail_low_merge_preserves_move_that_proved_lower_bound() {
        let table = Table::new(1).unwrap();
        let board = Board::new();
        // 手 19 が下界 +4 を証明
        table.store(
            board,
            Entry {
                lower: 4,
                upper: 64,
                depth: 10,
                quality: 1,
                best: 19,
                second: 64,
                generation: 1,
                exact_mode: true,
            },
        );
        // 後続の上界のみ（fail-low）が手 26 を持ってきても、確定値 +4 の最善手は 19 のまま維持される
        table.store(
            board,
            Entry {
                lower: -64,
                upper: 4,
                depth: 10,
                quality: 1,
                best: 26,
                second: 64,
                generation: 1,
                exact_mode: true,
            },
        );
        let merged = table.get(board).unwrap();
        assert_eq!((merged.lower, merged.upper), (4, 4));
        assert_eq!(merged.best, 19);
        assert_eq!(merged.second, 26);

        // 手なし（best = 64）でより強い下界を書き込むときは、未証明の旧手を best に昇格させない
        let board2 = board.board_after_pass();
        table.store(
            board2,
            Entry {
                lower: -64,
                upper: 6,
                depth: 10,
                quality: 1,
                best: 26,
                second: 64,
                generation: 1,
                exact_mode: true,
            },
        );
        table.store(
            board2,
            Entry {
                lower: 6,
                upper: 64,
                depth: 10,
                quality: 1,
                best: 64,
                second: 64,
                generation: 1,
                exact_mode: true,
            },
        );
        let merged2 = table.get(board2).unwrap();
        assert_eq!((merged2.lower, merged2.upper), (6, 6));
        assert_eq!(merged2.best, 64);
        assert_eq!(merged2.second, 26);

        // 旧エントリが手なし（best = 64）で強い下界 +6 を持つとき、弱い下界 +4 の手 19 を best に昇格させない
        let board3 = Board::from_bits(1u64 << 2, 1u64 << 10).unwrap();
        table.store(
            board3,
            Entry {
                lower: 6,
                upper: 64,
                depth: 10,
                quality: 1,
                best: 64,
                second: 64,
                generation: 1,
                exact_mode: true,
            },
        );
        table.store(
            board3,
            Entry {
                lower: 4,
                upper: 64,
                depth: 10,
                quality: 1,
                best: 19,
                second: 64,
                generation: 1,
                exact_mode: true,
            },
        );
        table.store(
            board3,
            Entry {
                lower: -64,
                upper: 6,
                depth: 10,
                quality: 1,
                best: 64,
                second: 64,
                generation: 1,
                exact_mode: true,
            },
        );
        let merged3 = table.get(board3).unwrap();
        assert_eq!((merged3.lower, merged3.upper), (6, 6));
        assert_eq!(merged3.best, 64);
        assert_eq!(merged3.second, 19);
    }

    #[test]
    fn ordering_store_preserves_main_search_entries() {
        let table = Table {
            clusters: ClusterBuffer::new_zeroed(1).unwrap(),
            bands: [(0, 0); 65],
            #[cfg(debug_assertions)]
            len: 1,
        };
        let b0 = Board::from_bits(1u64 << 0, 1u64 << 8).unwrap();
        let b1 = Board::from_bits(1u64 << 1, 1u64 << 9).unwrap();
        let b2 = Board::from_bits(1u64 << 2, 1u64 << 10).unwrap();
        let b3 = Board::from_bits(1u64 << 3, 1u64 << 11).unwrap();
        let b4 = Board::from_bits(1u64 << 4, 1u64 << 12).unwrap();
        let main_entry = Entry {
            lower: 4,
            upper: 4,
            depth: 4,
            quality: 0,
            best: 19,
            second: 64,
            generation: 1,
            exact_mode: false,
        };
        table.store(b0, main_entry);
        // A deeper quality-1 ordering entry for the same board must not replace the depth-4 full-width entry.
        let ord_entry = Entry {
            lower: 10,
            upper: 10,
            depth: 6,
            quality: 1,
            best: 26,
            second: 64,
            generation: 1,
            exact_mode: false,
        };
        let (idx0, sig0) = table.slot(b0);
        table.store_ordering_slot(idx0, sig0, ord_entry);
        let kept = table.get(b0).unwrap();
        assert_eq!((kept.depth, kept.quality, kept.lower), (4, 0, 4));

        // Fill the remaining 3 slots of the cluster with main-search entries; a 5th board's ordering entry must not evict them.
        for b in [b1, b2, b3] {
            table.store(b, main_entry);
        }
        let (idx4, sig4) = table.slot(b4);
        table.store_ordering_slot(idx4, sig4, ord_entry);
        assert!(table.get(b4).is_none());
        for b in [b0, b1, b2, b3] {
            assert_eq!(table.get(b).unwrap().quality, 0);
        }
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
            bands: [(0, 0); 65],
            #[cfg(debug_assertions)]
            len: 1,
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

    #[test]
    fn parallel_clear_zeroes_entire_table() {
        let mut table = Table::new(4).unwrap();
        let boards: Vec<Board> = (0..256u64)
            .filter_map(|i| {
                let p = 1u64 << (i % 32);
                let o = 1u64 << (32 + ((i * 7 + 3) % 32));
                Board::from_bits(p, o)
            })
            .collect();
        let entry = Entry {
            lower: 12,
            upper: 12,
            depth: 8,
            quality: 0,
            best: 19,
            second: 26,
            generation: 1,
            exact_mode: true,
        };
        for &board in &boards {
            table.store(board, entry);
        }
        assert!(boards.iter().all(|&b| table.get(b).is_some()));

        let workers = crate::parallel::Workers::new(3).unwrap();
        table
            .clusters
            .clear_parallel_with_min_chunk(&workers.pool, 4, 256 * 1024);

        assert!(boards.iter().all(|&b| table.get(b).is_none()));
        // Verify every single byte of the 4 MiB buffer is zeroed.
        // SAFETY: `table.clusters` is exclusively owned here and valid for `layout.size()` bytes.
        let bytes = unsafe {
            std::slice::from_raw_parts(
                table.clusters.ptr.as_ptr().cast::<u8>(),
                table.clusters.layout.size(),
            )
        };
        assert!(bytes.iter().all(|&b| b == 0));
    }
}
