//! 終盤探索向けの Simplified ABDADA 並列探索モジュールです。
//!
//! 全スレッドが同一ルート・同一探索窓で同時に探索を開始し、共有置換表（TT）と
//! 探索中テーブル（[`InFlightTable`]）を通じて重複探索を避けながら合流バリアなしで並列化します。
//! 最初にルート探索を完了したスレッドがエポックを終了し、残りのスレッドを即座に巻き戻します。
//!
//! ## 出典
//!
//! - 4-way 探索中テーブル、エポック同期、PV 長男スレッド上限＋兄弟投機探索、
//!   祖先 TT の定期巻き戻し、競合 All-node 逆順分割の構成は
//!   [Neural Reversi](https://github.com/natsutteatsuiyone/neural-reversi)（GPL-3.0-or-later）の
//!   `search/threading/in_flight.rs`・`search/endgame/workers.rs`・`search/endgame/pvs/abdada.rs`・`ancestors.rs` に基づいています。
use super::*;
use crate::search::endgame::{LOCAL_END_MAX, MAX_LOCAL_END};
use std::num::NonZeroU8;

/// 探索中テーブルのバケット数（2 のべき乗）です。
const IN_FLIGHT_BUCKETS: usize = 1 << 14;
/// 探索中テーブルの各バケットの連想度です（4 × 8B = 32B）。
const IN_FLIGHT_WAYS: usize = 4;
const IN_FLIGHT_EMPTY: u64 = 0;
const IN_FLIGHT_COUNT_MASK: u64 = 0xFF;
const IN_FLIGHT_TAG_MASK: u64 = !IN_FLIGHT_COUNT_MASK;

/// 終盤 ABDADA で子が探索中テーブルへ登録・遅延される最小空きマス数です。
pub(super) const MIN_DEFER_DEPTH: u8 = LOCAL_END_MAX + 1;
/// ルートから何手下まで探索中テーブルの登録を行うかのウィンドウ幅です。
const DEFER_WINDOW_PLIES: u8 = 13;
/// ルート深さにかかわらず探索中テーブルへ登録する下限空きマス数です。
const MAX_DEFER_DEPTH: u8 = 18;
/// All-node で先頭手（TT 手）を投機遅延できる最大空きマス数です。
pub(super) const SPECULATIVE_DEFER_MAX_DEPTH: u8 = 24;
/// 遅延しない長男でも探索中テーブルへ登録して他スレッドへ可視化する最小空きマス数です。
pub(super) const DEEP_ELDEST_CLAIM_DEPTH: u8 = 19;
/// 選択的終盤の Cut-node で TT 手なし時に先頭手を遅延できる最大空きマス数です。
pub(super) const SELECTIVE_CUT_DEFER_MAX_DEPTH: u8 = 20;
/// 探索オーダリング後に親 TT を再照会して早期カットする最小空きマス数です。
pub(super) const POST_ORDER_PARENT_CUTOFF_DEPTH: u8 = 20;

/// PV 長男に 1 スレッドだけ入れる最大空きマス数です。
const PV_SINGLE_ELDEST_MAX_DEPTH: u8 = 26;
/// PV 長男にプールの半数を入れる最大空きマス数です（それ以上は 3/4）。
const PV_HALF_ELDEST_MAX_DEPTH: u8 = 30;

/// 葉待機ループのポーリング間隔（スピン回数）と最大待機時間です。
const LEAF_WAIT_CHECK_INTERVAL: u32 = 64;
const LEAF_WAIT_LIMIT: Duration = Duration::from_micros(10);

/// ヘルパーのエポック待機スピン回数です（超過後は `yield_now` します）。
const WAIT_SPINS: u32 = 2048;

/// 祖先 TT 巻き戻しスタックの最大段数・最小深さ・定期チェック間隔です。
const MAX_ANCESTORS: usize = 32;
pub(super) const ANCESTOR_MIN_DEPTH: u8 = 16;
const ANCESTOR_CHECK_INTERVAL: u64 = 1024;
const DEEP_STACK_THRESHOLD: usize = 8;

#[inline(always)]
fn tag_of(hash: u64) -> u64 {
    let t = hash & IN_FLIGHT_TAG_MASK;
    if t == 0 { 1 << 8 } else { t }
}

#[inline]
fn decrement_slot(slot: &AtomicU64, tag: u64) {
    loop {
        let val = slot.load(Ordering::Relaxed);
        let count = val & IN_FLIGHT_COUNT_MASK;
        if (val & IN_FLIGHT_TAG_MASK) != tag || count == 0 {
            break;
        }
        let next = if count == 1 {
            IN_FLIGHT_EMPTY
        } else {
            val - 1
        };
        if slot
            .compare_exchange_weak(val, next, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            break;
        }
    }
}

enum SlotLookup<'a> {
    Hit(&'a AtomicU64, u64),
    Empty(&'a AtomicU64),
    Full,
}

/// 複数スレッドが現在探索中の子局面を追跡するロックフリー 4-way ハッシュテーブルです。
pub(super) struct InFlightTable {
    buckets: Box<[[AtomicU64; IN_FLIGHT_WAYS]; IN_FLIGHT_BUCKETS]>,
}

impl InFlightTable {
    pub(super) fn new() -> Self {
        let buckets: Box<[[AtomicU64; IN_FLIGHT_WAYS]]> = (0..IN_FLIGHT_BUCKETS)
            .map(|_| std::array::from_fn(|_| AtomicU64::new(IN_FLIGHT_EMPTY)))
            .collect();
        let buckets: Box<[[AtomicU64; IN_FLIGHT_WAYS]; IN_FLIGHT_BUCKETS]> = buckets
            .try_into()
            .unwrap_or_else(|_| unreachable!("allocated exact bucket count"));
        Self { buckets }
    }

    #[inline(always)]
    fn bucket(&self, hash: u64) -> &[AtomicU64; IN_FLIGHT_WAYS] {
        &self.buckets[(hash as usize) & (IN_FLIGHT_BUCKETS - 1)]
    }

    #[inline(always)]
    fn lookup_slot(&self, hash: u64, tag: u64) -> SlotLookup<'_> {
        let mut empty_slot: Option<&AtomicU64> = None;
        for slot in self.bucket(hash) {
            let val = slot.load(Ordering::Relaxed);
            if (val & IN_FLIGHT_TAG_MASK) == tag {
                return SlotLookup::Hit(slot, val);
            }
            if val == IN_FLIGHT_EMPTY && empty_slot.is_none() {
                empty_slot = Some(slot);
            }
        }
        empty_slot.map_or(SlotLookup::Full, SlotLookup::Empty)
    }

    #[inline(always)]
    pub(super) fn active_count(&self, hash: u64) -> u8 {
        let tag = tag_of(hash);
        for slot in self.bucket(hash) {
            let val = slot.load(Ordering::Relaxed);
            if (val & IN_FLIGHT_TAG_MASK) == tag {
                return (val & IN_FLIGHT_COUNT_MASK) as u8;
            }
        }
        0
    }

    /// 誰も探索していない場合のみ獲得します。既に探索中なら読み取りのみで `Busy` を返します。
    #[inline(always)]
    pub(super) fn claim_fresh(&self, hash: u64) -> FreshClaim<'_> {
        let tag = tag_of(hash);
        match self.lookup_slot(hash, tag) {
            SlotLookup::Hit(_, _) => FreshClaim::Busy,
            SlotLookup::Full => FreshClaim::Acquired(Claim::untracked()),
            SlotLookup::Empty(slot) => match slot.compare_exchange(
                IN_FLIGHT_EMPTY,
                tag | 1,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => FreshClaim::Acquired(Claim::owned(slot, tag)),
                Err(cur) if (cur & IN_FLIGHT_TAG_MASK) == tag => FreshClaim::Busy,
                Err(_) => FreshClaim::Acquired(Claim::untracked()),
            },
        }
    }

    /// 他スレッドの探索有無にかかわらず、探索者カウントを 1 増やして参加します。
    #[inline(always)]
    pub(super) fn enter(&self, hash: u64) -> Claim<'_> {
        let tag = tag_of(hash);
        match self.lookup_slot(hash, tag) {
            SlotLookup::Hit(slot, val) => {
                let count = val & IN_FLIGHT_COUNT_MASK;
                if count == 0 || count == IN_FLIGHT_COUNT_MASK {
                    return Claim::untracked();
                }
                if slot
                    .compare_exchange(val, val + 1, Ordering::Relaxed, Ordering::Relaxed)
                    .is_ok()
                {
                    Claim::owned(slot, tag)
                } else {
                    Claim::untracked()
                }
            }
            SlotLookup::Full => Claim::untracked(),
            SlotLookup::Empty(slot) => match slot.compare_exchange(
                IN_FLIGHT_EMPTY,
                tag | 1,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => Claim::owned(slot, tag),
                Err(_) => Claim::untracked(),
            },
        }
    }
}

/// 探索中テーブル上の 1 スレッド分の所有権ハンドルです（Drop 時に自動解除されます）。
#[must_use]
pub(super) struct Claim<'a> {
    slot: Option<(&'a AtomicU64, u64)>,
}

impl<'a> Claim<'a> {
    #[inline(always)]
    pub(super) const fn untracked() -> Self {
        Self { slot: None }
    }

    #[inline(always)]
    fn owned(slot: &'a AtomicU64, tag: u64) -> Self {
        Self {
            slot: Some((slot, tag)),
        }
    }

    #[inline(always)]
    pub(super) fn release(&mut self) {
        if let Some((slot, tag)) = self.slot.take() {
            decrement_slot(slot, tag);
        }
    }
}

impl Drop for Claim<'_> {
    #[inline(always)]
    fn drop(&mut self) {
        self.release();
    }
}

#[must_use]
pub(super) enum FreshClaim<'a> {
    Acquired(Claim<'a>),
    Busy,
}

#[inline(always)]
pub(super) fn leaf_depth_for(root_empties: u8, threads: usize, selective: bool) -> u8 {
    if !selective {
        match root_empties {
            31.. => MAX_LOCAL_END,
            29..=30 => LOCAL_END_MAX + 2,
            25..=28 => LOCAL_END_MAX + 1,
            _ => {
                let reduction = match (threads, root_empties) {
                    (24.., ..=21) => 2,
                    (24.., ..=23) | (8.., ..=21) => 1,
                    _ => 0,
                };
                LOCAL_END_MAX - reduction
            }
        }
    } else {
        LOCAL_END_MAX
    }
}

#[inline(always)]
pub(super) fn defer_depth_for(root_empties: u8, leaf_depth: u8) -> u8 {
    let base = root_empties
        .saturating_sub(DEFER_WINDOW_PLIES)
        .clamp(LOCAL_END_MAX + 1, MAX_DEFER_DEPTH);
    base.max(leaf_depth + 1)
}

#[inline(always)]
pub(super) fn pv_eldest_cap(empties: u8, threads: usize) -> u8 {
    if empties <= PV_SINGLE_ELDEST_MAX_DEPTH {
        1
    } else if empties <= PV_HALF_ELDEST_MAX_DEPTH {
        (threads / 2).clamp(2, u8::MAX as usize) as u8
    } else {
        (threads * 3 / 4).clamp(2, u8::MAX as usize) as u8
    }
}

/// 窓 `(alpha, beta)` 内に厳密な偶数スコアが 1 つだけ存在する場合にその値を返します。
#[inline(always)]
pub(super) fn unique_even_score(alpha: i32, beta: i32) -> Option<i32> {
    if beta - alpha > 2 {
        return None;
    }
    let guess = (beta - 1).div_euclid(2) * 2;
    (guess > alpha).then_some(guess)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct AncestorMark(NonZeroU8);

impl AncestorMark {
    #[inline(always)]
    fn from_index(idx: usize) -> Self {
        debug_assert!(idx < MAX_ANCESTORS);
        Self(NonZeroU8::new((idx + 1) as u8).expect("nonzero ancestor index"))
    }

    #[inline(always)]
    fn index(self) -> usize {
        usize::from(self.0.get() - 1)
    }
}

#[derive(Clone, Copy)]
struct AncestorEntry {
    tt_idx: usize,
    tt_sig: u64,
    depth: u8,
    alpha: i32,
    beta: i32,
}

impl Default for AncestorEntry {
    fn default() -> Self {
        Self {
            tt_idx: 0,
            tt_sig: 0,
            depth: 0,
            alpha: -64,
            beta: 64,
        }
    }
}

#[derive(Clone, Copy)]
enum UnwindReason {
    Ancestor { mark: AncestorMark, score: i32 },
    Speculation,
}

/// 現在の探索枝の祖先 NonPV ノードを記録し、他スレッドの TT 書き込みによる早期巻き戻しを行います。
pub(super) struct AncestorStack {
    entries: [AncestorEntry; MAX_ANCESTORS],
    len: usize,
    next_check_nodes: u64,
    unwind: Option<UnwindReason>,
}

impl Default for AncestorStack {
    fn default() -> Self {
        Self {
            entries: [AncestorEntry::default(); MAX_ANCESTORS],
            len: 0,
            next_check_nodes: ANCESTOR_CHECK_INTERVAL,
            unwind: None,
        }
    }
}

impl AncestorStack {
    #[inline(always)]
    pub(super) fn is_unwinding(&self) -> bool {
        self.unwind.is_some()
    }

    #[inline(always)]
    pub(super) fn push(
        &mut self,
        tt_idx: usize,
        tt_sig: u64,
        depth: u8,
        alpha: i32,
        beta: i32,
    ) -> Option<AncestorMark> {
        let idx = self.len;
        if idx < MAX_ANCESTORS {
            self.entries[idx] = AncestorEntry {
                tt_idx,
                tt_sig,
                depth,
                alpha,
                beta,
            };
            self.len = idx + 1;
            Some(AncestorMark::from_index(idx))
        } else {
            None
        }
    }

    #[inline(always)]
    pub(super) fn pop(&mut self, mark: Option<AncestorMark>) -> Option<i32> {
        let mark = mark?;
        debug_assert_eq!(self.len, mark.index() + 1);
        self.len = mark.index();
        if let Some(UnwindReason::Ancestor {
            mark: target,
            score,
        }) = self.unwind
            && target == mark
        {
            self.unwind = None;
            return Some(score);
        }
        None
    }

    #[inline(always)]
    pub(super) fn clear(&mut self, n_nodes: u64) {
        self.len = 0;
        self.unwind = None;
        self.next_check_nodes = n_nodes + ANCESTOR_CHECK_INTERVAL;
    }

    #[inline(always)]
    pub(super) fn is_check_due(&self, n_nodes: u64) -> bool {
        n_nodes >= self.next_check_nodes
    }

    #[inline(always)]
    pub(super) fn trigger_speculation_unwind(&mut self) {
        if self.unwind.is_none() {
            self.unwind = Some(UnwindReason::Speculation);
        }
    }

    #[inline(always)]
    pub(super) fn clear_speculation_unwind(&mut self) {
        if matches!(self.unwind, Some(UnwindReason::Speculation)) {
            self.unwind = None;
        }
    }

    #[cold]
    #[inline(never)]
    pub(super) fn check_tt_due(&mut self, n_nodes: u64, table: &Table, quality: u8) -> bool {
        let interval = if self.len >= DEEP_STACK_THRESHOLD {
            ANCESTOR_CHECK_INTERVAL * 2
        } else {
            ANCESTOR_CHECK_INTERVAL
        };
        self.next_check_nodes = n_nodes + interval;

        for entry in &self.entries[..self.len] {
            table.prefetch_index(entry.tt_idx);
        }
        for (i, entry) in self.entries[..self.len].iter().enumerate() {
            if let Some(tt) = table.get_slot(entry.tt_idx, entry.tt_sig)
                && tt.exact_mode
                && tt.depth == entry.depth
                && (tt.quality == quality || tt.quality == 0 || (quality != 0 && tt.quality > quality))
            {
                let lower = i32::from(tt.lower);
                let upper = i32::from(tt.upper);
                if upper <= entry.alpha {
                    self.unwind = Some(UnwindReason::Ancestor {
                        mark: AncestorMark::from_index(i),
                        score: upper,
                    });
                    return true;
                }
                if lower >= entry.beta || lower == upper {
                    self.unwind = Some(UnwindReason::Ancestor {
                        mark: AncestorMark::from_index(i),
                        score: lower,
                    });
                    return true;
                }
            }
        }
        false
    }
}

/// PV 兄弟投機探索中に監視する長男ノードの情報です。
#[derive(Clone, Copy)]
pub(super) struct SpeculationTarget {
    pub(super) eldest_idx: usize,
    pub(super) eldest_sig: u64,
    pub(super) eldest_hash: u64,
    pub(super) eldest_depth: u8,
    pub(super) eldest_alpha: i32,
    pub(super) eldest_beta: i32,
}

/// 各スレッドの `Context` 内に保持する終盤 ABDADA 状態です。
pub(super) struct AbdadaState {
    pub(super) active: bool,
    pub(super) leaf_depth: u8,
    pub(super) defer_depth: u8,
    pub(super) defer_first_once: bool,
    pub(super) bound_epoch: u64,
    pub(super) epoch_atomic: Option<Arc<AtomicU64>>,
    pub(super) ancestors: AncestorStack,
    pub(super) speculation: Option<SpeculationTarget>,
}

impl Default for AbdadaState {
    fn default() -> Self {
        Self {
            active: false,
            leaf_depth: LOCAL_END_MAX,
            defer_depth: MIN_DEFER_DEPTH,
            defer_first_once: false,
            bound_epoch: 0,
            epoch_atomic: None,
            ancestors: AncestorStack::default(),
            speculation: None,
        }
    }
}

impl AbdadaState {
    #[inline(always)]
    pub(super) fn epoch_ended(&self) -> bool {
        if !self.active {
            return false;
        }
        self.epoch_atomic
            .as_ref()
            .is_some_and(|e| e.load(Ordering::Relaxed) != self.bound_epoch)
    }

    #[inline(always)]
    pub(super) fn take_defer_first_once(&mut self) -> bool {
        std::mem::replace(&mut self.defer_first_once, false)
    }

    pub(super) fn bind_epoch(
        &mut self,
        epoch_atomic: Arc<AtomicU64>,
        bound_epoch: u64,
        leaf_depth: u8,
        defer_depth: u8,
        n_nodes: u64,
    ) {
        self.active = true;
        self.bound_epoch = bound_epoch;
        self.epoch_atomic = Some(epoch_atomic);
        self.leaf_depth = leaf_depth;
        self.defer_depth = defer_depth;
        self.defer_first_once = false;
        self.speculation = None;
        self.ancestors.clear(n_nodes);
    }

    pub(super) fn unbind(&mut self) {
        self.active = false;
        self.bound_epoch = 0;
        self.epoch_atomic = None;
        self.defer_first_once = false;
        self.speculation = None;
        self.ancestors.clear(0);
    }
}

/// 探索中だったため後回しにした兄弟候補のリストです。
pub(super) struct DeferredMoves {
    indices: [u8; 64],
    hashes: [u64; 64],
    len: u8,
}

impl DeferredMoves {
    #[inline(always)]
    pub(super) fn new() -> Self {
        Self {
            indices: [0; 64],
            hashes: [0; 64],
            len: 0,
        }
    }

    #[inline(always)]
    pub(super) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub(super) fn push(&mut self, move_idx: usize, hash: u64) {
        let len = usize::from(self.len);
        debug_assert!(len < 64);
        self.indices[len] = move_idx as u8;
        self.hashes[len] = hash;
        self.len += 1;
    }

    /// 探索者数が最も少ない遅延手を選び `(slot, active_count)` を返します。
    #[inline(always)]
    pub(super) fn select_least_loaded(&self, table: &InFlightTable) -> (usize, u8) {
        let mut best_slot = 0usize;
        let mut min_cnt = u8::MAX;
        for (k, &hash) in self.hashes[..usize::from(self.len)].iter().enumerate() {
            let cnt = table.active_count(hash);
            if cnt < min_cnt {
                min_cnt = cnt;
                best_slot = k;
                if cnt == 0 {
                    break;
                }
            }
        }
        (best_slot, min_cnt)
    }

    #[inline(always)]
    pub(super) fn take(&mut self, slot: usize) -> (usize, u64) {
        let move_idx = usize::from(self.indices[slot]);
        let hash = self.hashes[slot];
        self.len -= 1;
        let new_len = usize::from(self.len);
        self.indices.copy_within((slot + 1)..=new_len, slot);
        self.hashes.copy_within((slot + 1)..=new_len, slot);
        (move_idx, hash)
    }
}

/// 葉の完了を上限時間（10 µs）つきで待機するためのカウンタです。
pub(super) struct LeafWaiter {
    spins: u32,
    start: Option<Instant>,
}

impl LeafWaiter {
    #[inline(always)]
    pub(super) fn new() -> Self {
        Self {
            spins: 0,
            start: None,
        }
    }

    #[inline(always)]
    pub(super) fn should_poll(&mut self) -> bool {
        self.spins += 1;
        self.spins.is_multiple_of(LEAF_WAIT_CHECK_INTERVAL)
    }

    #[inline(always)]
    pub(super) fn is_expired(&mut self) -> bool {
        self.start.get_or_insert_with(Instant::now).elapsed() > LEAF_WAIT_LIMIT
    }
}

#[inline(always)]
pub(super) fn eldest_tt_resolved(
    table: &Table,
    target: &SpeculationTarget,
    quality: u8,
) -> bool {
    let Some(tt) = table.get_slot(target.eldest_idx, target.eldest_sig) else {
        return false;
    };
    if !tt.exact_mode
        || tt.depth < target.eldest_depth
        || !(tt.quality == quality || tt.quality == 0 || (quality != 0 && tt.quality > quality))
    {
        return false;
    }
    let lower = i32::from(tt.lower);
    let upper = i32::from(tt.upper);
    lower == upper || lower >= target.eldest_beta || upper <= target.eldest_alpha
}

#[inline(always)]
fn spin_or_yield(spins: &mut u32) {
    if *spins < WAIT_SPINS {
        std::hint::spin_loop();
        *spins += 1;
    } else {
        std::thread::yield_now();
    }
}

/// 1 エポック分のルート窓探索仕様です。
#[derive(Clone)]
struct EpochSpec {
    position: Position,
    candidates: Vec<Candidate>,
    alpha: i32,
    beta: i32,
    spec: SearchSpec,
    quality: u8,
    leaf_depth: u8,
    defer_depth: u8,
}

#[derive(Default)]
enum EpochJob {
    #[default]
    Idle,
    Running {
        epoch: u64,
        spec: EpochSpec,
    },
    HelperWon {
        epoch: u64,
        line: Line,
    },
}

/// 1 回の終盤探索全体を通じてヘルパースレッド群を維持し、各 Aspiration 窓をエポックとして配布します。
pub(super) struct AbdadaSession {
    runtime: Arc<Runtime>,
    epoch: Arc<AtomicU64>,
    job: Mutex<EpochJob>,
    finished: AtomicBool,
    active_helpers: AtomicUsize,
    live_helpers: AtomicUsize,
}

struct ActiveHelperGuard<'a>(&'a AtomicUsize);
impl Drop for ActiveHelperGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

struct LiveHelperGuard<'a>(&'a AtomicUsize);
impl Drop for LiveHelperGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

impl AbdadaSession {
    /// `runtime.threads - 1` 本の常駐 ABDADA ヘルパーをプールへ投入してセッションを開始します。
    pub(super) fn start(runtime: Arc<Runtime>) -> Arc<Self> {
        let session = Arc::new(Self {
            runtime: runtime.clone(),
            epoch: Arc::new(AtomicU64::new(0)),
            job: Mutex::new(EpochJob::Idle),
            finished: AtomicBool::new(false),
            active_helpers: AtomicUsize::new(0),
            live_helpers: AtomicUsize::new(0),
        });
        let helper_count = runtime.threads.saturating_sub(1);
        for _ in 0..helper_count {
            let s = session.clone();
            s.live_helpers.fetch_add(1, Ordering::AcqRel);
            let dispatched = runtime.pool.dispatch_direct(Box::new(move || {
                s.run_helper();
            }));
            if dispatched.is_err() {
                session.live_helpers.fetch_sub(1, Ordering::AcqRel);
            }
        }
        session
    }

    /// セッションを終了し、全ヘルパーが完全に抜けるまで待機します。
    pub(super) fn shutdown(&self) {
        self.finished.store(true, Ordering::Release);
        {
            let mut job = parallel::lock(&self.job);
            if let EpochJob::Running { epoch, .. } = std::mem::take(&mut *job) {
                let _ = self.epoch.compare_exchange(
                    epoch,
                    epoch + 1,
                    Ordering::Release,
                    Ordering::Relaxed,
                );
            }
        }
        let mut spins = 0u32;
        while self.live_helpers.load(Ordering::Acquire) != 0 {
            spin_or_yield(&mut spins);
        }
    }

    fn wait_for_next_epoch(&self, last_epoch: u64) -> Option<u64> {
        let mut spins = 0u32;
        loop {
            if self.finished.load(Ordering::Acquire)
                || self.runtime.control.reason.load(Ordering::Relaxed) != 0
            {
                return None;
            }
            let cur = self.epoch.load(Ordering::Acquire);
            if (cur & 1) == 1 && cur != last_epoch {
                return Some(cur);
            }
            spin_or_yield(&mut spins);
        }
    }

    fn try_join_epoch(&self, epoch: u64) -> Option<(EpochSpec, ActiveHelperGuard<'_>)> {
        let job = parallel::lock(&self.job);
        match &*job {
            EpochJob::Running {
                epoch: running,
                spec,
            } if *running == epoch => {
                self.active_helpers.fetch_add(1, Ordering::AcqRel);
                Some((spec.clone(), ActiveHelperGuard(&self.active_helpers)))
            }
            _ => None,
        }
    }

    fn run_helper(&self) {
        let _live = LiveHelperGuard(&self.live_helpers);
        let mut context = Context::new(self.runtime.clone(), Vec::new(), Vec::new());
        let cache_epoch = self.runtime.cache_epoch;
        context.end_cache = EndgameCache::take_thread(cache_epoch);
        context
            .end_cache
            .sync_history_epoch(self.runtime.history_epoch);
        context.end_cache.prepare_eval(self.runtime.threads);

        let mut last_epoch = 0u64;
        while let Some(epoch) = self.wait_for_next_epoch(last_epoch) {
            last_epoch = epoch;
            let Some((spec, active)) = self.try_join_epoch(epoch) else {
                continue;
            };
            context.stats.helper_jobs += 1;
            let prev_quality = self.runtime.quality.load(Ordering::Relaxed);
            debug_assert_eq!(prev_quality, spec.quality);
            context.abdada.bind_epoch(
                self.epoch.clone(),
                epoch,
                spec.leaf_depth,
                spec.defer_depth,
                context.stats.nodes,
            );
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                root::search_root_window_abdada(
                    &mut context,
                    spec.position,
                    &spec.candidates,
                    spec.spec,
                    spec.alpha,
                    spec.beta,
                )
            }));
            context.abdada.unbind();
            match outcome {
                Ok(Ok(line)) if !context.aborted() && self.epoch.load(Ordering::Acquire) == epoch => {
                    let mut job = parallel::lock(&self.job);
                    if matches!(*job, EpochJob::Running { epoch: running, .. } if running == epoch)
                    {
                        *job = EpochJob::HelperWon { epoch, line };
                        let _ = self.epoch.compare_exchange(
                            epoch,
                            epoch + 1,
                            Ordering::Release,
                            Ordering::Relaxed,
                        );
                    }
                }
                Ok(_) => {}
                Err(_) => {
                    self.runtime.control.fail();
                }
            }
            drop(active);
        }

        std::mem::take(&mut context.end_cache).put_thread(cache_epoch);
    }

    /// 全スレッドでルート窓 `[alpha, beta]` を並列探索し、最初に完了したスレッドの結果を返します。
    pub(super) fn run_window(
        &self,
        context: &mut Context,
        position: Position,
        candidates: &[Candidate],
        spec: SearchSpec,
        alpha: i32,
        beta: i32,
    ) -> Result<Line, Aborted> {
        let root_empties = position.board.empty_count();
        let quality = self.runtime.quality.load(Ordering::Relaxed);
        let selective = quality != 0;
        let leaf_depth = leaf_depth_for(root_empties, self.runtime.threads, selective);
        let defer_depth = defer_depth_for(root_empties, leaf_depth);

        // 前エポックのヘルパーが完全に抜けるのを待ってから次エポックを発行します。
        let mut spins = 0u32;
        while self.active_helpers.load(Ordering::Acquire) != 0 {
            spin_or_yield(&mut spins);
        }

        let epoch = {
            let mut job = parallel::lock(&self.job);
            let cur = self.epoch.load(Ordering::Relaxed);
            // 実行中エポックは常に奇数、アイドル（終了済み）は偶数とします。
            let next = (cur + 1) | 1;
            *job = EpochJob::Running {
                epoch: next,
                spec: EpochSpec {
                    position,
                    candidates: candidates.to_vec(),
                    alpha,
                    beta,
                    spec,
                    quality,
                    leaf_depth,
                    defer_depth,
                },
            };
            self.epoch.store(next, Ordering::Release);
            next
        };
        context.stats.splits += 1;

        context.abdada.bind_epoch(
            self.epoch.clone(),
            epoch,
            leaf_depth,
            defer_depth,
            context.stats.nodes,
        );
        let main_result = root::search_root_window_abdada(
            context, position, candidates, spec, alpha, beta,
        );
        context.abdada.unbind();

        let helper_win = {
            let mut job = parallel::lock(&self.job);
            match std::mem::take(&mut *job) {
                EpochJob::Running { epoch: running, .. } => {
                    debug_assert_eq!(running, epoch);
                    let _ = self.epoch.compare_exchange(
                        running,
                        running + 1,
                        Ordering::Release,
                        Ordering::Relaxed,
                    );
                    None
                }
                EpochJob::HelperWon {
                    epoch: won_epoch,
                    line,
                } if won_epoch == epoch => Some(line),
                _ => None,
            }
        };

        let mut spins = 0u32;
        while self.active_helpers.load(Ordering::Acquire) != 0 {
            spin_or_yield(&mut spins);
        }

        if self.runtime.control.check() {
            return Err(Aborted);
        }
        if let Some(line) = helper_win {
            Ok(line)
        } else {
            main_result
        }
    }
}

/// 探索終了やパニック時に必ず [`AbdadaSession::shutdown`] を呼ぶ RAII ガードです。
pub(super) struct AbdadaSessionGuard {
    session: Arc<AbdadaSession>,
}

impl AbdadaSessionGuard {
    pub(super) fn new(session: Arc<AbdadaSession>) -> Self {
        Self { session }
    }
}

impl Drop for AbdadaSessionGuard {
    fn drop(&mut self) {
        self.session.shutdown();
    }
}

/// 競合した子ノードに入るとき一時的に `defer_depth` と `defer_first_once` を設定します。
#[inline(always)]
fn with_contended_split<R>(
    ctx: &mut Context,
    split: bool,
    child_empties: u8,
    f: impl FnOnce(&mut Context) -> R,
) -> R {
    let saved_defer = ctx.abdada.defer_depth;
    let saved_first = ctx.abdada.defer_first_once;
    if split {
        ctx.abdada.defer_depth = child_empties;
        ctx.abdada.defer_first_once = true;
    }
    let result = f(ctx);
    if split {
        ctx.abdada.defer_depth = saved_defer;
        ctx.abdada.defer_first_once = saved_first;
    }
    result
}

impl Context {
    /// 親ノード自身に対する TT カットが他スレッドによって書き込まれていないか再確認します。
    #[inline(always)]
    fn parent_tt_cutoff_exact(
        &mut self,
        tt_idx: usize,
        tt_sig: u64,
        alpha: i32,
        beta: i32,
        spec: SearchSpec,
        store_quality: u8,
    ) -> Option<i32> {
        let entry = self.runtime.table.get_slot(tt_idx, tt_sig)?;
        if !tree::entry_fits(entry, spec, store_quality) {
            return None;
        }
        let lower = i32::from(entry.lower);
        let upper = i32::from(entry.upper);
        if upper <= alpha {
            if entry.quality != 0 {
                self.selective_events += 1;
            }
            self.stats.tt_cuts += 1;
            return Some(upper);
        }
        if lower >= beta || lower == upper {
            if entry.quality != 0 {
                self.selective_events += 1;
            }
            self.stats.tt_cuts += 1;
            return Some(lower);
        }
        None
    }

    /// 葉ノードを他スレッドが探索中の場合に最大 10 µs 待機し、完了していれば TT カットを返します。
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn wait_busy_leaf_nws(
        &mut self,
        in_flight: &InFlightTable,
        parent_idx: usize,
        parent_sig: u64,
        parent_alpha: i32,
        parent_beta: i32,
        parent_spec: SearchSpec,
        child_board: Board,
        child_hash: u64,
        child_spec: SearchSpec,
        store_quality: u8,
    ) -> Result<Option<i32>, Aborted> {
        let mut waiter = LeafWaiter::new();
        while in_flight.active_count(child_hash) != 0 {
            if waiter.should_poll() {
                if self.aborted() {
                    return Err(Aborted);
                }
                if let Some(score) = self.parent_tt_cutoff_exact(
                    parent_idx,
                    parent_sig,
                    parent_alpha,
                    parent_beta,
                    parent_spec,
                    store_quality,
                ) {
                    return Ok(Some(score));
                }
                if waiter.is_expired() {
                    break;
                }
            }
            std::hint::spin_loop();
        }
        if let Some(score) = self.parent_tt_cutoff_exact(
            parent_idx,
            parent_sig,
            parent_alpha,
            parent_beta,
            parent_spec,
            store_quality,
        ) {
            return Ok(Some(score));
        }
        if let Some(entry) = self.runtime.table.get(child_board)
            && tree::entry_fits(entry, child_spec, store_quality)
        {
            let score_lo = -i32::from(entry.upper);
            if score_lo >= parent_beta {
                if entry.quality != 0 {
                    self.selective_events += 1;
                }
                self.stats.tt_cuts += 1;
                return Ok(Some(score_lo));
            }
        }
        Ok(None)
    }

    /// 終盤 Null-Window ノードの Simplified ABDADA 候補手探索ループです。
    #[allow(clippy::too_many_arguments)]
    pub(super) fn nws_search_moves_abdada(
        &mut self,
        board: Board,
        state: Option<&EvalState>,
        owned_state: &mut Option<EvalState>,
        candidates: &mut [Candidate],
        alpha: i32,
        beta: i32,
        spec: SearchSpec,
        child_spec: SearchSpec,
        cut_node: bool,
        empties: u8,
        tt_idx: usize,
        tt_sig: u64,
        tt_move: u8,
        second: u8,
        skipped_upper: i32,
        known_lower: i32,
        store_quality: u8,
        events_before: u64,
        update_child_eval: bool,
        selective: bool,
    ) -> Result<i32, Aborted> {
        use crate::board::CORNERS;

        macro_rules! ensure_st {
            () => {{
                match state {
                    Some(s) => s,
                    None => owned_state.get_or_insert_with(|| EvalState::from_board(board)),
                }
            }};
        }

        let in_flight = self
            .runtime
            .in_flight
            .as_ref()
            .expect("ABDADA requires in_flight table")
            .clone();
        let all_node = !cut_node;
        let joined_contended = self.abdada.take_defer_first_once() && all_node;
        let defer_all_tt_move =
            all_node && (LOCAL_END_MAX + 2..=SPECULATIVE_DEFER_MAX_DEPTH).contains(&empties);
        let saved_anc = if empties >= ANCESTOR_MIN_DEPTH.max(self.abdada.defer_depth)
            && candidates.len() > 1
        {
            self.abdada
                .ancestors
                .push(tt_idx, tt_sig, spec.depth, alpha, beta)
        } else {
            None
        };

        macro_rules! check_unwind {
            () => {
                if self.abdada.ancestors.is_unwinding() {
                    let anc_score = self.abdada.ancestors.pop(saved_anc);
                    return Ok(anc_score.unwrap_or(0));
                }
            };
        }

        let mut remaining_count = candidates.len();
        let mut best_score = -65;
        let mut best_sq = 64u8;
        let mut tt_move_tried = false;
        let mut exact_cutoff = false;
        let mut deferred = DeferredMoves::new();

        // 1. TT 手の先行探索（All-node では他スレッド探索中なら後回し）
        if tt_move < 64
            && !joined_contended
            && let Some(index) = candidates[..remaining_count]
                .iter()
                .position(|c| c.square.index() == tt_move)
        {
            let cand = candidates[index];
            let child_board = board.after_known_move(cand.square.bit(), cand.flips);
            let child_hash = endgame::board_hash(child_board);
            let mut claimed: Option<(Claim<'_>, bool)> = None;

            if remaining_count > 1 && defer_all_tt_move {
                if let FreshClaim::Acquired(c) = in_flight.claim_fresh(child_hash) {
                    claimed = Some((c, false));
                }
            } else if empties <= self.abdada.leaf_depth + 1 {
                if in_flight.active_count(child_hash) != 0
                    && let Some(cut_score) = self.wait_busy_leaf_nws(
                        &in_flight,
                        tt_idx,
                        tt_sig,
                        alpha,
                        beta,
                        spec,
                        child_board,
                        child_hash,
                        child_spec,
                        store_quality,
                    )?
                {
                    self.abdada.ancestors.pop(saved_anc);
                    return Ok(cut_score);
                }
                let c = match in_flight.claim_fresh(child_hash) {
                    FreshClaim::Acquired(c) => c,
                    FreshClaim::Busy => in_flight.enter(child_hash),
                };
                claimed = Some((c, false));
            } else if empties <= self.abdada.defer_depth {
                let contended = in_flight.active_count(child_hash) != 0;
                claimed = Some((in_flight.enter(child_hash), contended));
            } else if empties >= DEEP_ELDEST_CLAIM_DEPTH {
                claimed = Some((in_flight.enter(child_hash), false));
            } else {
                claimed = Some((Claim::untracked(), false));
            }

            if let Some((_claim, contended)) = claimed {
                remaining_count -= 1;
                candidates[index] = candidates[remaining_count];
                let child_state = if update_child_eval {
                    Some(ensure_st!().played(cand.square.bit(), cand.flips))
                } else {
                    None
                };
                let child_events = self.selective_events;
                let do_split = cut_node && contended;
                let score = with_contended_split(self, do_split, empties - 1, |ctx| {
                    ctx.nws_node(
                        child_board,
                        child_state.as_ref(),
                        -beta,
                        child_spec,
                        !cut_node,
                    )
                })?
                .wrapping_neg();
                drop(_claim);
                check_unwind!();
                if score >= beta {
                    self.stats.beta_cuts += 1;
                    let (final_score, q) = if self.selective_events == child_events {
                        self.selective_events = events_before;
                        (score, 0)
                    } else {
                        (score.max(known_lower), store_quality)
                    };
                    self.abdada.ancestors.pop(saved_anc);
                    if !self.aborted() {
                        self.store_nws_at(
                            tt_idx,
                            tt_sig,
                            final_score,
                            alpha,
                            beta,
                            cand.square.index(),
                            spec,
                            q,
                        );
                    }
                    return Ok(final_score);
                }
                best_score = score;
                tt_move_tried = true;
            }
        }

        // 2. 残り候補手のオーダリング
        let rem = &mut candidates[..remaining_count];
        if remaining_count > 1 {
            let hist_side = usize::from(empties & 1);
            if empties <= LOCAL_END_MAX + 1
                && (!selective || (self.runtime.exact_preparation && !cut_node))
            {
                tree::score_fast_ordering(
                    board,
                    rem,
                    second,
                    tree::ORDERING_TT,
                    &self.end_cache.history[hist_side],
                );
            } else {
                let skip_eval_ordering = !(selective && !self.runtime.exact_preparation)
                    && !cut_node
                    && (tt_move_tried || {
                        let st: &EvalState = ensure_st!();
                        let use_pen =
                            selective || !self.runtime.model.has_ord16() || empties >= 17;
                        let eval = if use_pen {
                            self.evaluate(board, st)
                        } else {
                            self.stats.evaluations += 1;
                            let (slot, cached_eval) = self.end_cache.eval.probe(board, false);
                            let raw = if let Some(raw) = cached_eval {
                                raw
                            } else {
                                let (raw, _) = self.runtime.model.evaluate_raw_indices_and_moves(
                                    &board,
                                    st.current_indices(),
                                    false,
                                );
                                self.end_cache.eval.store(slot, board, raw, false);
                                raw
                            };
                            ((raw + raw.signum() * 64) / 128).clamp(-64, 64)
                        };
                        eval + 10 < alpha
                    });
                if skip_eval_ordering {
                    for cand in rem.iter_mut() {
                        let child = board.after_known_move(cand.square.bit(), cand.flips);
                        let m = child.get_moves();
                        let mut ord = -((m.count_ones() + (m & CORNERS).count_ones()) as i32);
                        if cand.square.index() == second {
                            ord += 4;
                        }
                        cand.ordering = ord;
                    }
                } else {
                    let st: &EvalState = ensure_st!();
                    for cand in rem.iter_mut() {
                        let bit = cand.square.bit();
                        let child = board.after_known_move(bit, cand.flips);
                        let mut ord = self
                            .narrow_endgame_ordering(st, child, bit, cand.flips, empties, alpha)?;
                        if selective {
                            ord +=
                                self.end_cache.history_score(hist_side, cand.square.index()) >> 4;
                        }
                        if cand.square.index() == second {
                            ord += if selective {
                                tree::ORDERING_TT / 2
                            } else {
                                256
                            };
                        }
                        cand.ordering = ord;
                    }
                }
            }
            // All-node や逆順競合分割では全候補を降順ソートして添字アクセスできるようにします。
            if !cut_node {
                for i in 1..remaining_count {
                    let key = rem[i];
                    let mut j = i;
                    while j > 0 && rem[j - 1].ordering < key.ordering {
                        rem[j] = rem[j - 1];
                        j -= 1;
                    }
                    rem[j] = key;
                }
            }
        }

        // オーダリング後に親 TT が他スレッドで解決していれば即カット
        if empties >= POST_ORDER_PARENT_CUTOFF_DEPTH
            && let Some(score) = self.parent_tt_cutoff_exact(
                tt_idx,
                tt_sig,
                alpha,
                beta,
                spec,
                store_quality,
            )
        {
            self.abdada.ancestors.pop(saved_anc);
            return Ok(score);
        }

        // 3. 第 1 パス：未使用の候補手を優先探索し、他スレッド探索中は `deferred` へ退避
        let cut_speculation =
            cut_node && selective && empties <= SELECTIVE_CUT_DEFER_MAX_DEPTH;
        let reverse_contended = joined_contended && remaining_count > 1;
        let mut cut_found = false;

        for step in 0..remaining_count {
            let idx = if reverse_contended {
                remaining_count - 1 - step
            } else {
                if cut_node && remaining_count - step > 1 {
                    tree::pick_best(rem, step);
                }
                step
            };
            let cand = rem[idx];
            let child_board = board.after_known_move(cand.square.bit(), cand.flips);
            let child_hash = endgame::board_hash(child_board);

            let can_defer = tt_move_tried
                || step > 0
                || (all_node && empties <= SPECULATIVE_DEFER_MAX_DEPTH)
                || cut_speculation;

            let (_claim, contended) = if can_defer {
                match in_flight.claim_fresh(child_hash) {
                    FreshClaim::Acquired(c) => (c, false),
                    FreshClaim::Busy => {
                        deferred.push(idx, child_hash);
                        continue;
                    }
                }
            } else if empties <= self.abdada.leaf_depth + 1 {
                if in_flight.active_count(child_hash) != 0
                    && let Some(cut_score) = self.wait_busy_leaf_nws(
                        &in_flight,
                        tt_idx,
                        tt_sig,
                        alpha,
                        beta,
                        spec,
                        child_board,
                        child_hash,
                        child_spec,
                        store_quality,
                    )?
                {
                    self.abdada.ancestors.pop(saved_anc);
                    return Ok(cut_score);
                }
                let c = match in_flight.claim_fresh(child_hash) {
                    FreshClaim::Acquired(c) => c,
                    FreshClaim::Busy => in_flight.enter(child_hash),
                };
                (c, false)
            } else if empties <= self.abdada.defer_depth {
                let contended = in_flight.active_count(child_hash) != 0;
                (in_flight.enter(child_hash), contended)
            } else if empties >= DEEP_ELDEST_CLAIM_DEPTH {
                (in_flight.enter(child_hash), false)
            } else {
                (Claim::untracked(), false)
            };

            let child_state = if update_child_eval {
                Some(ensure_st!().played(cand.square.bit(), cand.flips))
            } else {
                None
            };
            let child_events = self.selective_events;
            let do_split = cut_node && contended;
            let score = with_contended_split(self, do_split, empties - 1, |ctx| {
                ctx.nws_node(
                    child_board,
                    child_state.as_ref(),
                    -beta,
                    child_spec,
                    !cut_node,
                )
            })?
            .wrapping_neg();
            drop(_claim);
            check_unwind!();
            if score > best_score {
                best_score = score;
                if score >= beta {
                    self.stats.beta_cuts += 1;
                    best_sq = cand.square.index();
                    exact_cutoff = self.selective_events == child_events;
                    cut_found = true;
                    break;
                }
            }
        }

        // 4. 第 2 パス：後回しにした候補手を探索者数が少ない順に探索（TT 再照会つき）
        if !cut_found && !deferred.is_empty() {
            if let Some(score) = self.parent_tt_cutoff_exact(
                tt_idx,
                tt_sig,
                alpha,
                beta,
                spec,
                store_quality,
            ) {
                self.abdada.ancestors.pop(saved_anc);
                return Ok(score);
            }
            let child_empties = empties - 1;
            while !deferred.is_empty() {
                let (idx, child_hash) = {
                    let mut waiter = LeafWaiter::new();
                    loop {
                        let (slot, active) = deferred.select_least_loaded(&in_flight);
                        if active == 0
                            || child_empties >= self.abdada.defer_depth
                            || (cut_node && child_empties > self.abdada.leaf_depth)
                        {
                            break deferred.take(slot);
                        }
                        if waiter.should_poll() {
                            if self.aborted() {
                                self.abdada.ancestors.pop(saved_anc);
                                return Err(Aborted);
                            }
                            if let Some(score) = self.parent_tt_cutoff_exact(
                                tt_idx,
                                tt_sig,
                                alpha,
                                beta,
                                spec,
                                store_quality,
                            ) {
                                self.abdada.ancestors.pop(saved_anc);
                                return Ok(score);
                            }
                            if waiter.is_expired() {
                                break deferred.take(slot);
                            }
                        }
                        std::hint::spin_loop();
                    }
                };
                let cand = rem[idx];
                let child_board = board.after_known_move(cand.square.bit(), cand.flips);

                // 他スレッドが既に子 TT を書き込んでいれば即回収
                if let Some(entry) = self.runtime.table.get(child_board)
                    && tree::entry_fits(entry, child_spec, store_quality)
                {
                    let lower = -i32::from(entry.upper);
                    let upper = -i32::from(entry.lower);
                    if lower >= beta {
                        self.stats.tt_cuts += 1;
                        best_score = lower;
                        best_sq = cand.square.index();
                        exact_cutoff = entry.quality == 0;
                        if entry.quality != 0 {
                            self.selective_events += 1;
                        }
                        break;
                    }
                    if upper <= alpha {
                        self.stats.tt_cuts += 1;
                        if entry.quality != 0 {
                            self.selective_events += 1;
                        }
                        if upper > best_score {
                            best_score = upper;
                        }
                        continue;
                    }
                }

                let contended = child_empties < self.abdada.defer_depth
                    && child_empties > self.abdada.leaf_depth
                    && in_flight.active_count(child_hash) != 0;
                let _claim = in_flight.enter(child_hash);
                let child_state = if update_child_eval {
                    Some(ensure_st!().played(cand.square.bit(), cand.flips))
                } else {
                    None
                };
                let child_events = self.selective_events;
                let do_split = cut_node && contended;
                let score = with_contended_split(self, do_split, child_empties, |ctx| {
                    ctx.nws_node(
                        child_board,
                        child_state.as_ref(),
                        -beta,
                        child_spec,
                        !cut_node,
                    )
                })?
                .wrapping_neg();
                drop(_claim);
                check_unwind!();
                if score > best_score {
                    best_score = score;
                    if score >= beta {
                        self.stats.beta_cuts += 1;
                        best_sq = cand.square.index();
                        exact_cutoff = self.selective_events == child_events;
                        break;
                    }
                }
            }
        }

        self.abdada.ancestors.pop(saved_anc);
        if self.aborted() {
            return Err(Aborted);
        }
        let (final_score, q) = if best_score >= beta && exact_cutoff {
            self.selective_events = events_before;
            (best_score, 0)
        } else if self.selective_events == events_before {
            (best_score.max(skipped_upper).max(known_lower), 0)
        } else {
            (best_score.max(skipped_upper).max(known_lower), store_quality)
        };
        let store_sq = if final_score >= beta { best_sq } else { 64 };
        self.store_nws_at(
            tt_idx,
            tt_sig,
            final_score,
            alpha,
            beta,
            store_sq,
            spec,
            q,
        );
        Ok(final_score)
    }

    /// 終盤 PV（広域窓）ノードの Simplified ABDADA 探索ループです。
    #[allow(clippy::too_many_arguments)]
    pub(super) fn node_search_moves_abdada(
        &mut self,
        position: Position,
        candidates: &mut [Candidate],
        window: (i32, i32),
        mut alpha: i32,
        beta: i32,
        search_alpha: i32,
        known_lower: i32,
        skipped_upper: i32,
        spec: SearchSpec,
        child_spec: SearchSpec,
        quality: u8,
        tt_move: u8,
        second: u8,
    ) -> Result<Line, Aborted> {
        let board = position.board;
        let empties = board.empty_count();
        let in_flight = self
            .runtime
            .in_flight
            .as_ref()
            .expect("ABDADA requires in_flight table")
            .clone();

        // TT 手があれば先頭へ移動し、残り候補をオーダリングして降順ソートします。
        let has_tt = if let Some(idx) = candidates.iter().position(|c| c.square.index() == tt_move)
        {
            candidates.swap(0, idx);
            true
        } else {
            false
        };
        let order_start = usize::from(has_tt);
        if candidates.len() - order_start > 1 {
            self.score_moves(
                position,
                &mut candidates[order_start..],
                alpha,
                beta,
                spec,
                second,
            )?;
            for i in (order_start + 1)..candidates.len() {
                let key = candidates[i];
                let mut j = i;
                while j > order_start && candidates[j - 1].ordering < key.ordering {
                    candidates[j] = candidates[j - 1];
                    j -= 1;
                }
                candidates[j] = key;
            }
        }

        let cap = pv_eldest_cap(empties, self.runtime.threads);
        let pv_guess = unique_even_score(alpha, beta);

        let eldest_cand = candidates[0];
        let eldest_board = board.after_known_move(eldest_cand.square.bit(), eldest_cand.flips);
        let eldest_hash = endgame::board_hash(eldest_board);
        let (eldest_idx, eldest_sig) = self.runtime.table.slot(eldest_board);

        let mut best = Line::leaf(-65);
        let mut deferred = DeferredMoves::new();
        let mut eldest_deferred = false;

        if pv_guess.is_some() && in_flight.active_count(eldest_hash) >= cap {
            eldest_deferred = true;
        } else {
            let _claim = if pv_guess.is_some() {
                in_flight.enter(eldest_hash)
            } else {
                Claim::untracked()
            };
            let child = self.node(
                eldest_cand.child(position, self.child_needs_eval(board, true, false)),
                -beta,
                -alpha,
                child_spec,
            )?;
            drop(_claim);
            if self.aborted() {
                return Err(Aborted);
            }
            best = Line::prepend(eldest_cand.action(), &child);
            alpha = alpha.max(best.score);
            if alpha >= beta {
                self.stats.beta_cuts += 1;
                best.score = best.score.max(known_lower);
                self.store_node_line(board, &best, window, search_alpha, spec, quality);
                return Ok(best);
            }
        }

        let eldest_target = SpeculationTarget {
            eldest_idx,
            eldest_sig,
            eldest_hash,
            eldest_depth: child_spec.depth,
            eldest_alpha: -beta,
            eldest_beta: -alpha,
        };

        for (idx, &cand) in candidates.iter().enumerate().skip(1) {
            if self.aborted() {
                return Err(Aborted);
            }
            let child_board = board.after_known_move(cand.square.bit(), cand.flips);
            let child_hash = endgame::board_hash(child_board);

            if eldest_deferred {
                deferred.push(idx, child_hash);
                if let Some(guess) = pv_guess
                    && in_flight.active_count(eldest_hash) != 0
                    && !eldest_tt_resolved(&self.runtime.table, &eldest_target, quality)
                    && let FreshClaim::Acquired(_claim) = in_flight.claim_fresh(child_hash)
                {
                    let saved = self.abdada.speculation.replace(eldest_target);
                    let child_state = if self.child_needs_eval(board, true, true) {
                        Some(position.state.played(cand.square.bit(), cand.flips))
                    } else {
                        None
                    };
                    let res = self.nws_node(
                        child_board,
                        child_state.as_ref(),
                        -guess - 1,
                        child_spec,
                        true,
                    );
                    self.abdada.ancestors.clear_speculation_unwind();
                    self.abdada.speculation = saved;
                    res?;
                    if self.aborted() {
                        return Err(Aborted);
                    }
                }
                continue;
            }

            match in_flight.claim_fresh(child_hash) {
                FreshClaim::Busy => {
                    deferred.push(idx, child_hash);
                }
                FreshClaim::Acquired(mut claim) => {
                    let (line, _) =
                        self.sibling(position, cand, (alpha, beta), child_spec, true, None)?;
                    claim.release();
                    if self.aborted() {
                        return Err(Aborted);
                    }
                    if line.score > best.score {
                        best = line;
                    }
                    alpha = alpha.max(best.score);
                    if alpha >= beta {
                        self.stats.beta_cuts += 1;
                        best.score = best.score.max(known_lower);
                        self.store_node_line(board, &best, window, search_alpha, spec, quality);
                        return Ok(best);
                    }
                }
            }
        }

        if eldest_deferred {
            let tt_hit = self
                .runtime
                .table
                .get_slot(eldest_idx, eldest_sig)
                .filter(|&e| tree::entry_fits(e, child_spec, quality));
            let mut resolved = None;
            if let Some(e) = tt_hit {
                let score_lo = -i32::from(e.upper);
                let score_hi = -i32::from(e.lower);
                if score_lo >= beta || e.lower == e.upper {
                    if e.quality != 0 {
                        self.selective_events += 1;
                    }
                    resolved = Some(score_lo);
                } else if score_hi <= alpha {
                    if e.quality != 0 {
                        self.selective_events += 1;
                    }
                    resolved = Some(score_hi);
                }
            }
            best = if let Some(score) = resolved {
                let mut l = Line::leaf(score);
                l.actions[0] = Some(eldest_cand.action());
                l.len = 1;
                l
            } else {
                let _claim = in_flight.enter(eldest_hash);
                let child = self.node(
                    eldest_cand.child(position, self.child_needs_eval(board, true, false)),
                    -beta,
                    -alpha,
                    child_spec,
                )?;
                Line::prepend(eldest_cand.action(), &child)
            };
            if self.aborted() {
                return Err(Aborted);
            }
            alpha = alpha.max(best.score);
            if alpha >= beta {
                self.stats.beta_cuts += 1;
                best.score = best.score.max(known_lower);
                self.store_node_line(board, &best, window, search_alpha, spec, quality);
                return Ok(best);
            }
        }

        while !deferred.is_empty() {
            if self.aborted() {
                return Err(Aborted);
            }
            let (slot, _) = deferred.select_least_loaded(&in_flight);
            let (idx, child_hash) = deferred.take(slot);
            let cand = candidates[idx];
            let child_board = board.after_known_move(cand.square.bit(), cand.flips);

            if let Some(entry) = self.runtime.table.get(child_board)
                && tree::entry_fits(entry, child_spec, quality)
            {
                let score_lo = -i32::from(entry.upper);
                let score_hi = -i32::from(entry.lower);
                if score_lo >= beta {
                    if entry.quality != 0 {
                        self.selective_events += 1;
                    }
                    let mut l = Line::leaf(score_lo.max(known_lower));
                    l.actions[0] = Some(cand.action());
                    l.len = 1;
                    self.store_node_line(board, &l, window, search_alpha, spec, quality);
                    return Ok(l);
                }
                if score_hi <= alpha {
                    if entry.quality != 0 {
                        self.selective_events += 1;
                    }
                    if score_hi > best.score {
                        let mut l = Line::leaf(score_hi);
                        l.actions[0] = Some(cand.action());
                        l.len = 1;
                        best = l;
                    }
                    continue;
                }
                if entry.lower == entry.upper {
                    if entry.quality != 0 {
                        self.selective_events += 1;
                    }
                    let mut l = Line::leaf(score_lo);
                    l.actions[0] = Some(cand.action());
                    l.len = 1;
                    if l.score > best.score {
                        best = l;
                    }
                    alpha = alpha.max(best.score);
                    if alpha >= beta {
                        self.stats.beta_cuts += 1;
                        best.score = best.score.max(known_lower);
                        self.store_node_line(board, &best, window, search_alpha, spec, quality);
                        return Ok(best);
                    }
                    continue;
                }
            }

            let mut claim = in_flight.enter(child_hash);
            let (line, _) =
                self.sibling(position, cand, (alpha, beta), child_spec, true, None)?;
            claim.release();
            if self.aborted() {
                return Err(Aborted);
            }
            if line.score > best.score {
                best = line;
            }
            alpha = alpha.max(best.score);
            if alpha >= beta {
                self.stats.beta_cuts += 1;
                break;
            }
        }

        if self.aborted() {
            return Err(Aborted);
        }
        if skipped_upper > best.score {
            best = Line::leaf(skipped_upper);
        }
        best.score = best.score.max(known_lower);
        self.store_node_line(board, &best, window, search_alpha, spec, quality);
        Ok(best)
    }
}
