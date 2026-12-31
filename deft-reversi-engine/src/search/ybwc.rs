//! YBWC（Young Brothers Wait Concept）＋ Stockfish 型 Pull / Late-Join 並列分割点（[`Split`]）です。
//!
//! 最初の有力な手（長男）を探索し終えて探索窓を狭めたあと、残りの兄弟候補を [`Split`] として
//! プールの公開レジストリへ登録します。空いているワーカーおよび合流待ちの祖先マスターが
//! 優先度（空きマス数／残り深さ）の高い分割点へ途中参加（Late-Join）して並列に探索します。
//! 途中でベータカットが発生したら残りの兄弟探索を即座に中断して合流します。
use super::*;
use crate::parallel::SplitWork;
use std::sync::atomic::AtomicI32;

/// 1 つの分割点へ同時に参加できる最大ヘルパー数です（All-node / PV・Root / Cut-node 別）。
const MAX_HELPERS_ALL: usize = 15;
const MAX_HELPERS_CUT: usize = 6;
const MAX_HELPERS_ROOT: usize = 15;

impl Context {
    /// 現在のノードを分割点（[`Split`]）として残りの候補手を並列探索します。
    #[allow(clippy::too_many_arguments)]
    pub(super) fn split(
        &mut self,
        position: Position,
        candidates: Vec<Candidate>,
        window: (i32, i32),
        spec: SearchSpec,
        best: Line,
        root_bounds: Option<Arc<Mutex<[root::RootBound; 64]>>>,
        cut_node: bool,
    ) -> Result<Line, Aborted> {
        let (alpha, beta) = window;
        let SearchSpec {
            depth,
            exact,
            probcut: allow_probcut,
            strict_probcut,
        } = spec;
        let id = parallel::next_split_id();
        let cut = Arc::new(Padded(AtomicBool::new(false)));
        let helper = Arc::new(Helper::new(id));
        let mut ancestors = self.ancestors.clone();
        ancestors.push(helper.clone());
        let mut ancestor_ids = Vec::with_capacity(ancestors.len());
        let mut ancestor_mask = 0u64;
        for h in &ancestors {
            let hid = h.id();
            ancestor_ids.push(hid);
            ancestor_mask |= 1u64 << (hid & 63);
        }
        let mut cuts = self.cuts.clone();
        cuts.push(cut.clone());
        let mut candidates = candidates;
        // 候補手は分割点生成時に 1 度だけ降順ソートし、`split_loop` 内のロックと走査を完全に排除します。
        for i in 1..candidates.len() {
            let key = candidates[i];
            let mut j = i;
            while j > 0 && candidates[j - 1].ordering < key.ordering {
                candidates[j] = candidates[j - 1];
                j -= 1;
            }
            candidates[j] = key;
        }
        let remaining_moves = candidates.len();
        let empties = position.board.empty_count();
        let selective_endgame =
            exact && self.runtime.selective() && !self.runtime.exact_preparation;
        let high_threads = self.runtime.threads >= 8;
        let child_cut_node = !cut_node;
        let base_priority = if exact { empties } else { depth };
        // All-node（`!cut_node`）は全手探索の確率が高く投機無駄が少ないため、Cut-node より優先します。
        // 8 スレッド以上の終盤では Cut-node に -1 空きマス分のペナルティを与え、直下の All-node（e-1）を親 Cut-node（e）より優先します。
        let priority = if exact && high_threads && cut_node {
            base_priority.saturating_sub(1) << 1
        } else {
            (base_priority << 1) | u8::from(!cut_node)
        };
        let max_helpers = if root_bounds.is_some() || beta - alpha > 1 {
            if selective_endgame && high_threads && beta - alpha > 1 {
                // 幅 2 以上の PV/Root 分割では全候補手を一斉展開せず上位 4 手にスレッドを集中し、
                // 早期に `alpha` の引き上げや βカットを成立させて後続候補の投機無駄を抑えます。
                3
            } else {
                MAX_HELPERS_ROOT
            }
        } else if cut_node {
            if exact && high_threads {
                match empties {
                    ..=17 => 2,
                    18..=21 => 3,
                    _ => 4,
                }
            } else {
                MAX_HELPERS_CUT
            }
        } else if selective_endgame && high_threads {
            match empties {
                ..=17 => 4,
                18..=21 => 8,
                _ => MAX_HELPERS_ALL,
            }
        } else {
            MAX_HELPERS_ALL
        };
        let initial_best_score = best.score;
        let point = Arc::new(Split {
            id,
            runtime: self.runtime.clone(),
            position,
            root_bounds,
            candidates: candidates.into_boxed_slice(),
            next: AtomicUsize::new(0),
            alpha: AtomicI32::new(alpha),
            best_score: AtomicI32::new(initial_best_score),
            best: Mutex::new(best),
            helpers: AtomicUsize::new(0),
            max_helpers,
            closed: AtomicBool::new(false),
            priority,
            ancestor_mask,
            beta,
            depth,
            exact,
            allow_probcut,
            strict_probcut,
            child_cut_node,
            cut,
            helper,
            active: AtomicUsize::new(0),
            ancestors,
            ancestor_ids,
            cuts,
        });
        // パニックによるスタックの巻き戻しが起きた場合でも、レジストリから除去し全ヘルパー完了まで待機します。
        let _join_on_unwind = JoinOnUnwind {
            point: point.clone(),
            runtime: self.runtime.clone(),
        };
        self.stats.splits += 1;
        // 公開レジストリへ登録し、空きワーカーと待機中の祖先へ通知します。
        let wake_count = remaining_moves.saturating_sub(1).min(max_helpers);
        self.runtime
            .pool
            .register_split(point.clone(), &self.ancestors, wake_count);

        // マスター自身も候補手を探索し、終了後は配下の子孫分割点をスティーリングしながら合流待ちします。
        let old_ancestors = std::mem::replace(&mut self.ancestors, point.ancestors.clone());
        let old_cuts = std::mem::replace(&mut self.cuts, point.cuts.clone());
        self.split_loop(&point);
        point.closed.store(true, Ordering::SeqCst);
        self.runtime.pool.unregister_split(point.id);

        if point.active.load(Ordering::SeqCst) != 0 {
            let join_start = Instant::now();
            let epoch = self.runtime.cache_epoch;
            std::mem::take(&mut self.end_cache).put_thread(epoch);
            point.helper.wait(&self.runtime.pool, || {
                point.active.load(Ordering::SeqCst) == 0
            });
            self.end_cache = EndgameCache::take_thread(epoch);
            self.end_cache
                .sync_history_epoch(self.runtime.history_epoch);
            self.stats.join_time += join_start.elapsed();
        }
        self.ancestors = old_ancestors;
        self.cuts = old_cuts;
        if self.aborted() {
            return Err(Aborted);
        }
        let result = parallel::lock(&point.best).clone();
        Ok(result)
    }

    /// 分割点から未探索の候補手をロックフリーに 1 手ずつ取り出して探索し、最善手・α値・ベータカットを更新するループです。
    fn split_loop(&mut self, point: &Split) {
        let len = point.candidates.len();
        loop {
            if self.aborted() {
                break;
            }
            let alpha = point.alpha.load(Ordering::Acquire);
            if alpha >= point.beta {
                break;
            }
            let idx = point.next.fetch_add(1, Ordering::AcqRel);
            if idx >= len {
                break;
            }
            let candidate = point.candidates[idx];
            let Ok((line, effective_alpha)) = self.sibling(
                point.position,
                candidate,
                (alpha, point.beta),
                SearchSpec {
                    depth: point.depth,
                    exact: point.exact,
                    probcut: point.allow_probcut,
                    strict_probcut: point.strict_probcut,
                },
                point.child_cut_node,
                Some(&point.alpha),
            ) else {
                break;
            };
            if effective_alpha >= point.beta {
                break;
            }
            if let Some(bounds) = &point.root_bounds {
                parallel::lock(bounds)[candidate.square.index() as usize].update(
                    line.score,
                    effective_alpha,
                    point.beta,
                );
            }
            if line.score > point.best_score.load(Ordering::Acquire) || line.score >= point.beta {
                let mut best = parallel::lock(&point.best);
                if line.score > best.score {
                    *best = line;
                    point.best_score.store(best.score, Ordering::Release);
                }
                let updated_alpha = point
                    .alpha
                    .fetch_max(best.score, Ordering::AcqRel)
                    .max(best.score);
                if updated_alpha >= point.beta {
                    point.cut.store(true, Ordering::Release);
                    self.stats.beta_cuts += 1;
                    point.helper.wake();
                    break;
                }
            }
        }
    }
}

impl SplitWork for Split {
    #[inline(always)]
    fn id(&self) -> u64 {
        self.id
    }

    #[inline(always)]
    fn is_joinable(&self) -> bool {
        !self.closed.load(Ordering::Acquire)
            && !self.cut.load(Ordering::Acquire)
            && self.next.load(Ordering::Acquire) < self.candidates.len()
            && self.helpers.load(Ordering::Acquire) < self.max_helpers
    }

    #[inline(always)]
    fn priority(&self) -> u8 {
        self.priority
    }

    #[inline(always)]
    fn ancestor_mask(&self) -> u64 {
        self.ancestor_mask
    }

    #[inline(always)]
    fn has_ancestor(&self, ancestor_id: u64) -> bool {
        self.ancestor_ids.contains(&ancestor_id)
    }

    fn try_run_helper(&self) -> bool {
        // Dekker 順序（SeqCst）で `active` を先に増やしてから `closed` を確認し、
        // マスターの `closed = true` → `active == 0` 合流判定との競合を完全に防ぎます。
        self.active.fetch_add(1, Ordering::SeqCst);
        if self.closed.load(Ordering::SeqCst)
            || self.cut.load(Ordering::Acquire)
            || self.next.load(Ordering::Acquire) >= self.candidates.len()
        {
            if self.active.fetch_sub(1, Ordering::SeqCst) == 1 {
                self.helper.wake();
            }
            return false;
        }
        // ヘルパー枠をロックなしで予約します。
        let mut current = self.helpers.load(Ordering::Acquire);
        loop {
            if current >= self.max_helpers
                || self.closed.load(Ordering::Acquire)
                || self.cut.load(Ordering::Acquire)
                || self.next.load(Ordering::Acquire) >= self.candidates.len()
            {
                if self.active.fetch_sub(1, Ordering::SeqCst) == 1 {
                    self.helper.wake();
                }
                return false;
            }
            match self.helpers.compare_exchange_weak(
                current,
                current + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => current = actual,
            }
        }

        self.runtime.pending.fetch_add(1, Ordering::AcqRel);

        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut context = Context::new(
                self.runtime.clone(),
                self.ancestors.clone(),
                self.cuts.clone(),
            );
            context.end_cache = EndgameCache::take_thread(self.runtime.cache_epoch);
            context
                .end_cache
                .sync_history_epoch(self.runtime.history_epoch);
            context.end_cache.prepare_eval(self.runtime.cache_threads);
            context.stats.helper_jobs += 1;
            context.split_loop(self);
            std::mem::take(&mut context.end_cache).put_thread(self.runtime.cache_epoch);
        }));
        if result.is_err() {
            self.runtime.control.fail();
            self.cut.store(true, Ordering::Release);
        }

        self.helpers.fetch_sub(1, Ordering::AcqRel);
        if self.active.fetch_sub(1, Ordering::SeqCst) == 1 {
            self.helper.wake();
        }
        self.runtime.finish_pending();
        true
    }
}

#[repr(align(128))]
/// YBWC の 1 つの並列分割点です。
struct Split {
    id: u64,
    runtime: Arc<Runtime>,
    position: Position,
    root_bounds: Option<Arc<Mutex<[root::RootBound; 64]>>>,
    candidates: Box<[Candidate]>,
    next: AtomicUsize,
    alpha: AtomicI32,
    best_score: AtomicI32,
    best: Mutex<Line>,
    helpers: AtomicUsize,
    max_helpers: usize,
    closed: AtomicBool,
    priority: u8,
    ancestor_mask: u64,
    beta: i32,
    depth: u8,
    exact: bool,
    allow_probcut: bool,
    strict_probcut: bool,
    child_cut_node: bool,
    cut: Arc<Padded<AtomicBool>>,
    helper: Arc<Helper>,
    active: AtomicUsize,
    /// この分割点のヘルパージョブが引き継ぐリストです（末尾が自身の `helper` と `cut`）。
    ancestors: Vec<Arc<Helper>>,
    /// 祖先判定用の ID 一覧（`ancestors` と同期）。
    ancestor_ids: Vec<u64>,
    cuts: Vec<Arc<Padded<AtomicBool>>>,
}

/// パニックによるスタック巻き戻し時に分割点登録解除と子孫ヘルパージョブ完了を待機する RAII ガードです。
struct JoinOnUnwind {
    point: Arc<Split>,
    runtime: Arc<Runtime>,
}
impl Drop for JoinOnUnwind {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.runtime.control.fail();
            self.point.closed.store(true, Ordering::SeqCst);
            self.point.cut.store(true, Ordering::Release);
            self.runtime.pool.unregister_split(self.point.id);
            self.point.helper.wait(&self.runtime.pool, || {
                self.point.active.load(Ordering::SeqCst) == 0
            });
        }
    }
}
