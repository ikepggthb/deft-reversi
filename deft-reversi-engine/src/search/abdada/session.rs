//! ABDADA の祖先 TT 巻き戻し（[`AncestorStack`]）・スレッド状態（[`AbdadaState`]）・エポック並列制御（[`AbdadaSession`]）です。

use super::*;
use std::num::NonZeroU8;

/// ヘルパーのエポック待機スピン回数です（超過後は `yield_now` します）。
const WAIT_SPINS: u32 = 64;

/// 祖先 TT 巻き戻しスタックの最大段数・最小深さ・定期チェック間隔です。
/// 終盤は 2048 ノード（約 18 µs）、中盤は 1 ノードあたり約 8 倍重いため 256 ノード（約 18 µs）とし、
/// どちらも実時間約 18 µs 間隔で解決済み部分木の無駄な探索を早期に打ち切ります。
const MAX_ANCESTORS: usize = 32;
pub(in crate::search) const ANCESTOR_MIN_DEPTH: u8 = 16;
const ANCESTOR_CHECK_INTERVAL: u64 = 2048;
const MIDGAME_ANCESTOR_CHECK_INTERVAL: u64 = 256;
const DEEP_STACK_THRESHOLD: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::search) struct AncestorMark(NonZeroU8);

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
    exact_mode: bool,
    alpha: i32,
    beta: i32,
}

impl Default for AncestorEntry {
    fn default() -> Self {
        Self {
            tt_idx: 0,
            tt_sig: 0,
            depth: 0,
            exact_mode: true,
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
pub(in crate::search) struct AncestorStack {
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
    pub(in crate::search) fn is_unwinding(&self) -> bool {
        self.unwind.is_some()
    }

    #[inline(always)]
    pub(in crate::search) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub(in crate::search) fn push(
        &mut self,
        tt_idx: usize,
        tt_sig: u64,
        depth: u8,
        exact_mode: bool,
        alpha: i32,
        beta: i32,
    ) -> Option<AncestorMark> {
        let idx = self.len;
        if idx < MAX_ANCESTORS {
            self.entries[idx] = AncestorEntry {
                tt_idx,
                tt_sig,
                depth,
                exact_mode,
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
    pub(in crate::search) fn pop(&mut self, mark: Option<AncestorMark>) -> Option<i32> {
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
    pub(in crate::search) fn clear(&mut self, n_nodes: u64, exact: bool) {
        self.len = 0;
        self.unwind = None;
        let base_iv = if exact {
            ANCESTOR_CHECK_INTERVAL
        } else {
            MIDGAME_ANCESTOR_CHECK_INTERVAL
        };
        self.next_check_nodes = n_nodes + base_iv;
    }

    #[inline(always)]
    pub(in crate::search) fn is_check_due(&self, n_nodes: u64) -> bool {
        n_nodes >= self.next_check_nodes
    }

    #[inline(always)]
    pub(in crate::search) fn trigger_speculation_unwind(&mut self) {
        if self.unwind.is_none() {
            self.unwind = Some(UnwindReason::Speculation);
        }
    }

    #[inline(always)]
    pub(in crate::search) fn clear_speculation_unwind(&mut self) {
        if matches!(self.unwind, Some(UnwindReason::Speculation)) {
            self.unwind = None;
        }
    }

    #[cold]
    #[inline(never)]
    pub(in crate::search) fn check_tt_due(
        &mut self,
        n_nodes: u64,
        table: &Table,
        quality: u8,
        exact: bool,
    ) -> bool {
        let base_iv = if exact {
            ANCESTOR_CHECK_INTERVAL
        } else {
            MIDGAME_ANCESTOR_CHECK_INTERVAL
        };
        let interval = if self.len >= DEEP_STACK_THRESHOLD {
            base_iv * 2
        } else {
            base_iv
        };
        self.next_check_nodes = n_nodes + interval;

        for entry in &self.entries[..self.len] {
            table.prefetch_index(entry.tt_idx);
        }
        for (i, entry) in self.entries[..self.len].iter().enumerate() {
            if let Some(tt) = table.get_slot(entry.tt_idx, entry.tt_sig)
                && tt.exact_mode == entry.exact_mode
                && tt.depth == entry.depth
                && (tt.quality == quality
                    || tt.quality == 0
                    || (quality != 0 && tt.quality > quality))
            {
                let lower = i32::from(tt.lower);
                let upper = i32::from(tt.upper);
                let score = if upper <= entry.alpha {
                    upper
                } else if lower >= entry.beta || lower == upper {
                    lower
                } else {
                    continue;
                };
                self.unwind = Some(UnwindReason::Ancestor {
                    mark: AncestorMark::from_index(i),
                    score,
                });
                return true;
            }
        }
        false
    }
}

#[test]
fn ancestor_cutoff_respects_quality_filter() {
    for (entry_q, req_q, lower, upper, expected) in [
        (1, 1, -64, -2, Some(-2)),
        (1, 1, 2, 64, Some(2)),
        (0, 1, 2, 64, Some(2)),
        (1, 0, 2, 64, None),
        (0, 0, 2, 64, Some(2)),
        (1, 1, -2, 2, None),
    ] {
        let table = Table::new(1).unwrap();
        let (idx, sig) = table.slot(Board::new());
        table.store_slot(
            idx,
            sig,
            Entry {
                lower,
                upper,
                depth: 18,
                quality: entry_q,
                best: 64,
                second: 64,
                generation: 1,
                exact_mode: true,
            },
        );
        let mut stack = AncestorStack::default();
        let mark = stack.push(idx, sig, 18, true, 0, 1);
        assert_eq!(
            stack.check_tt_due(ANCESTOR_CHECK_INTERVAL, &table, req_q, true),
            expected.is_some()
        );
        assert_eq!(stack.pop(mark), expected);
    }
}

/// PV 兄弟投機探索中に監視する長男ノードの情報です。
#[derive(Clone, Copy)]
pub(in crate::search) struct SpeculationTarget {
    pub(in crate::search) eldest_idx: usize,
    pub(in crate::search) eldest_sig: u64,
    pub(in crate::search) eldest_hash: u64,
    pub(in crate::search) eldest_depth: u8,
    pub(in crate::search) eldest_exact: bool,
    pub(in crate::search) eldest_alpha: i32,
    pub(in crate::search) eldest_beta: i32,
}

/// 各スレッドの `Context` 内に保持する ABDADA 探索状態です（中盤・終盤共通）。
pub(in crate::search) struct AbdadaState {
    pub(in crate::search) active: bool,
    pub(in crate::search) in_shallow: bool,
    pub(in crate::search) thread_id: u8,
    pub(in crate::search) epoch_quality: u8,
    pub(in crate::search) leaf_depth: u8,
    pub(in crate::search) defer_depth: u8,
    pub(in crate::search) defer_first_once: bool,
    pub(in crate::search) bound_epoch: u64,
    epoch_atomic: Option<Arc<Padded<AtomicU64>>>,
    /// `in_flight_ptr` の参照先寿命を `AbdadaState` 自身で保証するための所有ハンドルです。
    in_flight_arc: Option<Arc<InFlightTable>>,
    epoch_ptr: *const AtomicU64,
    in_flight_ptr: *const InFlightTable,
    pub(in crate::search) ancestors: AncestorStack,
    pub(in crate::search) speculation: Option<SpeculationTarget>,
}

impl Default for AbdadaState {
    fn default() -> Self {
        Self {
            active: false,
            in_shallow: false,
            thread_id: 0,
            epoch_quality: 0,
            leaf_depth: LOCAL_END_MAX,
            defer_depth: MIN_DEFER_DEPTH,
            defer_first_once: false,
            bound_epoch: 0,
            epoch_atomic: None,
            in_flight_arc: None,
            epoch_ptr: std::ptr::null(),
            in_flight_ptr: std::ptr::null(),
            ancestors: AncestorStack::default(),
            speculation: None,
        }
    }
}

impl AbdadaState {
    #[cfg(not(feature = "endgame-pattern-ordering"))]
    #[inline(always)]
    pub(in crate::search) fn epoch_ref(&self) -> &AtomicU64 {
        debug_assert!(self.active && !self.epoch_ptr.is_null());
        // SAFETY: `active == true` の間は `self.epoch_atomic` が同じ `Padded<AtomicU64>` を所有しています。
        unsafe { &*self.epoch_ptr }
    }

    #[inline(always)]
    pub(in crate::search) fn in_flight_raw(&self) -> *const InFlightTable {
        debug_assert!(self.active && !self.in_flight_ptr.is_null());
        self.in_flight_ptr
    }

    #[inline(always)]
    pub(in crate::search) fn epoch_ended(&self) -> bool {
        if !self.active {
            return false;
        }
        // SAFETY: `active == true` の間は `epoch_ptr` が有効な `AtomicU64` を指します。
        unsafe { (*self.epoch_ptr).load(Ordering::Relaxed) != self.bound_epoch }
    }

    #[inline(always)]
    pub(in crate::search) fn take_defer_first_once(&mut self) -> bool {
        std::mem::replace(&mut self.defer_first_once, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::search) fn bind_epoch(
        &mut self,
        epoch_atomic: Arc<Padded<AtomicU64>>,
        in_flight: Arc<InFlightTable>,
        thread_id: u8,
        bound_epoch: u64,
        epoch_quality: u8,
        leaf_depth: u8,
        defer_depth: u8,
        n_nodes: u64,
    ) {
        self.epoch_ptr = &epoch_atomic.0 as *const AtomicU64;
        self.in_flight_ptr = Arc::as_ptr(&in_flight);
        self.epoch_atomic = Some(epoch_atomic);
        self.in_flight_arc = Some(in_flight);
        self.active = true;
        self.in_shallow = false;
        self.thread_id = thread_id;
        self.epoch_quality = epoch_quality;
        self.bound_epoch = bound_epoch;
        self.leaf_depth = leaf_depth;
        self.defer_depth = defer_depth;
        self.defer_first_once = false;
        self.speculation = None;
        self.ancestors.clear(n_nodes, leaf_depth != 0);
    }

    pub(in crate::search) fn unbind(&mut self) {
        self.active = false;
        self.in_shallow = false;
        self.epoch_quality = 0;
        self.bound_epoch = 0;
        self.epoch_ptr = std::ptr::null();
        self.in_flight_ptr = std::ptr::null();
        self.epoch_atomic = None;
        self.in_flight_arc = None;
        self.defer_first_once = false;
        self.speculation = None;
        self.ancestors.clear(0, true);
    }
}

/// パニック時を含めて必ず `context.abdada.unbind()` を実行する RAII ガードです。
struct EpochBindGuard<'a>(&'a mut Context);
impl Drop for EpochBindGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.abdada.unbind();
    }
}

#[inline(always)]
pub(in crate::search) fn eldest_tt_resolved(
    table: &Table,
    target: &SpeculationTarget,
    quality: u8,
) -> bool {
    let Some(tt) = table.get_slot(target.eldest_idx, target.eldest_sig) else {
        return false;
    };
    if tt.exact_mode != target.eldest_exact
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
        spec: Arc<EpochSpec>,
    },
    HelperWon {
        epoch: u64,
        line: Box<Line>,
    },
}

/// 1 回の探索全体を通じてヘルパースレッド群を維持し、各 Aspiration 窓をバリアなしで配布します（中盤・終盤共通）。
pub(in crate::search) struct AbdadaSession {
    runtime: Arc<Runtime>,
    epoch: Arc<Padded<AtomicU64>>,
    job: Mutex<EpochJob>,
    finished: Padded<AtomicBool>,
    live_helpers: Padded<AtomicUsize>,
    /// セッション稼働中のヘルパー累計訪問ノード数（反復完了時の `Progress::nodes` 報告用）。
    helper_nodes: Padded<AtomicU64>,
}

struct LiveHelperGuard<'a>(&'a Padded<AtomicUsize>);
impl Drop for LiveHelperGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.0.fetch_sub(1, Ordering::Release);
    }
}

impl AbdadaSession {
    /// `runtime.threads - 1` 本の常駐 ABDADA ヘルパーをプールへ一括投入してセッションを開始します。
    pub(in crate::search) fn start(runtime: Arc<Runtime>) -> Arc<Self> {
        let session = Arc::new(Self {
            runtime: runtime.clone(),
            epoch: Arc::new(Padded(AtomicU64::new(0))),
            job: Mutex::new(EpochJob::Idle),
            finished: Padded(AtomicBool::new(false)),
            live_helpers: Padded(AtomicUsize::new(0)),
            helper_nodes: Padded(AtomicU64::new(0)),
        });
        let helper_count = runtime.threads.saturating_sub(1);
        if helper_count > 0 {
            session
                .live_helpers
                .0
                .store(helper_count, Ordering::Release);
            let mut jobs = Vec::with_capacity(helper_count);
            for helper_idx in 0..helper_count {
                let s = session.clone();
                let tid = (helper_idx + 1).min(u8::MAX as usize) as u8;
                jobs.push(Box::new(move || {
                    s.run_helper(tid);
                }) as parallel::Job);
            }
            let leftover = runtime.pool.dispatch_batch(jobs);
            if !leftover.is_empty() {
                session
                    .live_helpers
                    .0
                    .fetch_sub(leftover.len(), Ordering::AcqRel);
            }
        }
        session
    }

    /// セッション稼働中にヘルパーが報告した累計訪問ノード数を返します。
    #[inline]
    pub(in crate::search) fn helper_nodes(&self) -> u64 {
        self.helper_nodes.0.load(Ordering::Relaxed)
    }

    /// セッションを終了し、全ヘルパーが完全に抜けるまで待機します。
    pub(in crate::search) fn shutdown(&self) {
        self.finished.0.store(true, Ordering::Release);
        {
            let mut job = parallel::lock(&self.job);
            if let EpochJob::Running { epoch, .. } = std::mem::take(&mut *job) {
                let _ = self.epoch.0.compare_exchange(
                    epoch,
                    epoch + 1,
                    Ordering::Release,
                    Ordering::Relaxed,
                );
            }
        }
        let mut spins = 0u32;
        while self.live_helpers.0.load(Ordering::Acquire) != 0 {
            spin_or_yield(&mut spins);
        }
    }

    fn wait_for_next_epoch(&self, last_epoch: u64) -> Option<u64> {
        let mut spins = 0u32;
        loop {
            if self.finished.0.load(Ordering::Acquire)
                || self.runtime.control.reason.load(Ordering::Relaxed) != 0
            {
                return None;
            }
            let cur = self.epoch.0.load(Ordering::Acquire);
            if (cur & 1) == 1 && cur != last_epoch {
                return Some(cur);
            }
            spin_or_yield(&mut spins);
        }
    }

    fn try_join_epoch(&self, epoch: u64) -> Option<Arc<EpochSpec>> {
        let job = parallel::lock(&self.job);
        match &*job {
            EpochJob::Running {
                epoch: running,
                spec,
            } if *running == epoch => Some(spec.clone()),
            _ => None,
        }
    }

    fn run_helper(&self, thread_id: u8) {
        let _live = LiveHelperGuard(&self.live_helpers);
        let outer = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut context = Context::new(self.runtime.clone());
            let cache_epoch = self.runtime.cache_epoch;
            context.end_cache = EndgameCache::take_thread(cache_epoch);
            context
                .end_cache
                .sync_history_epoch(self.runtime.history_epoch);
            context.end_cache.prepare_eval(self.runtime.cache_threads);
            let in_flight = self
                .runtime
                .in_flight
                .clone()
                .expect("ABDADA requires in_flight table");

            let mut last_epoch = 0u64;
            let mut reported_nodes = 0u64;
            while let Some(epoch) = self.wait_for_next_epoch(last_epoch) {
                last_epoch = epoch;
                let Some(spec) = self.try_join_epoch(epoch) else {
                    continue;
                };
                context.stats.helper_jobs += 1;
                context.abdada.bind_epoch(
                    self.epoch.clone(),
                    in_flight.clone(),
                    thread_id,
                    epoch,
                    spec.quality,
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
                let delta_nodes = context.stats.nodes.saturating_sub(reported_nodes);
                if delta_nodes != 0 {
                    self.helper_nodes
                        .0
                        .fetch_add(delta_nodes, Ordering::Relaxed);
                    reported_nodes = context.stats.nodes;
                }
                match outcome {
                    Ok(Ok(line))
                        if !context.aborted() && self.epoch.0.load(Ordering::Acquire) == epoch =>
                    {
                        let mut job = parallel::lock(&self.job);
                        if matches!(*job, EpochJob::Running { epoch: running, .. } if running == epoch)
                        {
                            *job = EpochJob::HelperWon {
                                epoch,
                                line: Box::new(line),
                            };
                            let _ = self.epoch.0.compare_exchange(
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
            }

            std::mem::take(&mut context.end_cache).put_thread(cache_epoch);
        }));
        if outer.is_err() {
            self.runtime.control.fail();
        }
    }

    /// 全スレッドでルート窓 `[alpha, beta]` を並列探索し、最初に完了したスレッドの結果を返します。
    pub(in crate::search) fn run_window(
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
        let leaf_depth = if spec.exact {
            leaf_depth_for(
                root_empties,
                self.runtime.threads,
                selective,
                quality,
                self.runtime.exact_preparation,
            )
        } else {
            0
        };
        let defer_depth = if spec.exact {
            defer_depth_for(
                root_empties,
                leaf_depth,
                selective && !self.runtime.exact_preparation,
            )
        } else {
            midgame_defer_depth()
        };
        let in_flight = self
            .runtime
            .in_flight
            .clone()
            .expect("ABDADA requires in_flight table");

        let epoch_spec = Arc::new(EpochSpec {
            position,
            candidates: candidates.to_vec(),
            alpha,
            beta,
            spec,
            quality,
            leaf_depth,
            defer_depth,
        });

        let epoch = {
            let mut job = parallel::lock(&self.job);
            let cur = self.epoch.0.load(Ordering::Relaxed);
            // 実行中エポックは常に奇数、アイドル（終了済み）は偶数とします。
            let next = (cur + 1) | 1;
            *job = EpochJob::Running {
                epoch: next,
                spec: epoch_spec.clone(),
            };
            self.epoch.0.store(next, Ordering::Release);
            next
        };
        context.stats.splits += 1;

        context.abdada.bind_epoch(
            self.epoch.clone(),
            in_flight,
            0,
            epoch,
            quality,
            leaf_depth,
            defer_depth,
            context.stats.nodes,
        );
        let main_result = {
            let guard = EpochBindGuard(context);
            root::search_root_window_abdada(
                guard.0,
                position,
                &epoch_spec.candidates,
                spec,
                alpha,
                beta,
            )
        };

        let helper_win = {
            let mut job = parallel::lock(&self.job);
            match std::mem::take(&mut *job) {
                EpochJob::Running { epoch: running, .. } => {
                    debug_assert_eq!(running, epoch);
                    let _ = self.epoch.0.compare_exchange(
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
                } if won_epoch == epoch => Some(*line),
                _ => None,
            }
        };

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
pub(in crate::search) struct AbdadaSessionGuard {
    session: Arc<AbdadaSession>,
}

impl AbdadaSessionGuard {
    pub(in crate::search) fn new(session: Arc<AbdadaSession>) -> Self {
        Self { session }
    }
}

impl Drop for AbdadaSessionGuard {
    fn drop(&mut self) {
        self.session.shutdown();
    }
}
