//! Stockfish 型の Pull / Late-Join ワークスティーリング対応スレッドプールです。
//!
//! 並列探索では YBWC（Young Brothers Wait Concept：長男を探索して窓を狭めたあと、残りの兄弟候補を
//! 並列探索する手法）を使います。
//!
//! - 空いているワーカースレッドはプール内の公開分割点（[`SplitWork`]）から最も優先度が高い（空きマス数／深さが大きい）
//!   分割点へ **自ら途中参加（Late-Join）** します。
//! - 子タスクの完了を待つ親スレッド（[`Helper`]）は、デッドロックを防ぐため **自分の配下にある子孫分割点だけ** を
//!   能動的にスティーリングして手伝います。
use std::{
    collections::VecDeque,
    sync::{
        Arc, Condvar, Mutex, MutexGuard,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    thread::{self, JoinHandle},
    time::Duration,
};

/// ジョブの投入先種別です。
#[derive(Clone, Copy)]
pub(crate) enum Dispatch {
    /// プール内のワーカースレッドへ渡されました。
    Worker,
}

/// ルート全手並列評価（`all_moves`）などで使う 1 回限りのクロージャです。
pub(crate) type Job = Box<dyn FnOnce() + Send + 'static>;

/// ワークスティーリング（Late-Join）で他スレッドから途中参加できる分割点トレイトです。
pub(crate) trait SplitWork: Send + Sync {
    /// この分割点の一意な ID です（祖先・子孫判定と登録解除に使います）。
    fn id(&self) -> u64;
    /// 現在の分割点が途中参加を受け入れ可能かをロックなしで概算判定します。
    fn is_joinable(&self) -> bool;
    /// 優先度（大きいほど優先して盗まれます。空きマス数または残り探索深さ）。
    fn priority(&self) -> u8;
    /// 祖先 ID 群の 64 ビットブルームフィルタです（非子孫を 1 命令で除外します）。
    fn ancestor_mask(&self) -> u64;
    /// 指定された祖先 ID の配下にある子孫分割点かを返します。
    fn has_ancestor(&self, ancestor_id: u64) -> bool;
    /// ヘルパーとして参加を試み、参加できた場合はその場で探索を実行して `true` を返します。
    fn try_run_helper(&self) -> bool;
}

static NEXT_SPLIT_ID: AtomicU64 = AtomicU64::new(1);

/// プロセス内で一意な分割点 ID を発行します。
pub(crate) fn next_split_id() -> u64 {
    NEXT_SPLIT_ID.fetch_add(1, Ordering::Relaxed)
}

/// 値を 128 バイトのキャッシュライン境界に配置するラッパーです（隣接ラインプリフェッチャ対策を含みます）。
#[repr(align(128))]
pub(crate) struct Padded<T>(pub T);
impl<T> std::ops::Deref for Padded<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}

/// ミューテックスのポイズン化（他スレッドのパニックによるロック汚染）を無視してロックを取得します。
pub(crate) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|p| p.into_inner())
}

struct WakeState {
    shutdown: bool,
    direct_jobs: VecDeque<Job>,
}

/// 公開レジストリ内にキャッシュする分割点メタデータです（ロック下の仮想呼び出しとキャッシュミスを削減します）。
struct SplitEntry {
    id: u64,
    priority: u8,
    ancestor_mask: u64,
    work: Arc<dyn SplitWork>,
}

/// Pull / Late-Join 型ワーカープールです。
pub(crate) struct Pool {
    splits: Mutex<Vec<SplitEntry>>,
    open_splits: Padded<AtomicUsize>,
    work_epoch: Padded<AtomicU64>,
    idle_workers: Padded<AtomicUsize>,
    sleeping_workers: Padded<AtomicUsize>,
    direct_pending: Padded<AtomicUsize>,
    /// 現在実行中の探索数です（0 より大きい間はワーカーを短時間スピンさせてから休眠します）。
    thinking: Padded<AtomicUsize>,
    wake_state: Mutex<WakeState>,
    wake_cv: Condvar,
}

/// 探索中は [`Pool::thinking`] を加算しておき、Drop 時に自動で減算する RAII ガードです。
pub(crate) struct ThinkingGuard {
    pool: Arc<Pool>,
}

impl Drop for ThinkingGuard {
    fn drop(&mut self) {
        self.pool.thinking.fetch_sub(1, Ordering::AcqRel);
        self.pool.work_epoch.fetch_add(1, Ordering::Release);
    }
}

/// 探索用ワーカースレッド群のライフサイクルを管理し、Drop 時に全スレッドを終了して join します。
pub(crate) struct Workers {
    pub pool: Arc<Pool>,
    threads: Vec<JoinHandle<()>>,
}

impl Workers {
    /// 指定数 `count` のワーカースレッド（各 8 MiB スタック）を起動し、プールを生成します。
    pub(crate) fn new(count: usize) -> std::io::Result<Self> {
        let pool = Arc::new(Pool {
            splits: Mutex::new(Vec::with_capacity(64)),
            open_splits: Padded(AtomicUsize::new(0)),
            work_epoch: Padded(AtomicU64::new(0)),
            idle_workers: Padded(AtomicUsize::new(0)),
            sleeping_workers: Padded(AtomicUsize::new(0)),
            direct_pending: Padded(AtomicUsize::new(0)),
            thinking: Padded(AtomicUsize::new(0)),
            wake_state: Mutex::new(WakeState {
                shutdown: false,
                direct_jobs: VecDeque::new(),
            }),
            wake_cv: Condvar::new(),
        });
        let mut threads = Vec::with_capacity(count);
        for index in 0..count {
            let worker_pool = pool.clone();
            let handle = thread::Builder::new()
                .name(format!("deft-search-{index}"))
                .stack_size(8 * 1024 * 1024)
                .spawn(move || {
                    worker_loop(&worker_pool);
                })?;
            threads.push(handle);
        }
        Ok(Self { pool, threads })
    }
}

fn worker_loop(pool: &Pool) {
    const SPIN_ITERS: u32 = 1024;
    const MAX_SPIN_ROUNDS: u32 = 512;
    let mut spin_rounds = 0u32;
    loop {
        let epoch = pool.work_epoch.load(Ordering::SeqCst);
        if pool.steal_any() {
            spin_rounds = 0;
            continue;
        }
        if pool.direct_pending.load(Ordering::Acquire) > 0 {
            let job = {
                let mut state = lock(&pool.wake_state);
                let job = state.direct_jobs.pop_front();
                if job.is_some() {
                    pool.direct_pending.fetch_sub(1, Ordering::AcqRel);
                }
                job
            };
            if let Some(job) = job {
                spin_rounds = 0;
                job();
                continue;
            }
        }

        // アイドル状態へ移行します。探索中（`thinking > 0`）は一定回数まで短時間スピン＋yield で
        // 即応待機し、それでも仕事が来ない場合は futex 休眠して CPU 資源を譲ります。
        pool.idle_workers.fetch_add(1, Ordering::AcqRel);
        if pool.thinking.load(Ordering::Acquire) > 0 && spin_rounds < MAX_SPIN_ROUNDS {
            let mut found = false;
            for _ in 0..SPIN_ITERS {
                if pool.work_epoch.load(Ordering::Acquire) != epoch
                    || pool.direct_pending.load(Ordering::Acquire) > 0
                    || pool.thinking.load(Ordering::Acquire) == 0
                {
                    found = true;
                    break;
                }
                std::hint::spin_loop();
            }
            if found {
                spin_rounds = 0;
            } else {
                spin_rounds += 1;
                thread::yield_now();
            }
            pool.idle_workers.fetch_sub(1, Ordering::AcqRel);
            continue;
        }
        {
            let mut state = lock(&pool.wake_state);
            pool.sleeping_workers.fetch_add(1, Ordering::SeqCst);
            loop {
                if state.shutdown && state.direct_jobs.is_empty() {
                    pool.sleeping_workers.fetch_sub(1, Ordering::SeqCst);
                    drop(state);
                    pool.idle_workers.fetch_sub(1, Ordering::AcqRel);
                    return;
                }
                if !state.direct_jobs.is_empty() || pool.work_epoch.load(Ordering::SeqCst) != epoch
                {
                    break;
                }
                state = pool.wake_cv.wait(state).unwrap_or_else(|p| p.into_inner());
            }
            pool.sleeping_workers.fetch_sub(1, Ordering::SeqCst);
        }
        spin_rounds = 0;
        pool.idle_workers.fetch_sub(1, Ordering::AcqRel);
    }
}

impl Drop for Workers {
    fn drop(&mut self) {
        {
            let mut state = lock(&self.pool.wake_state);
            state.shutdown = true;
            self.pool.wake_cv.notify_all();
        }
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}

impl Pool {
    /// 探索開始を宣言します。戻り値のガードを Drop すると終了し、スピン中のワーカーは休眠へ戻ります。
    pub(crate) fn begin_thinking(self: &Arc<Self>) -> ThinkingGuard {
        self.thinking.fetch_add(1, Ordering::AcqRel);
        ThinkingGuard { pool: self.clone() }
    }

    /// 空いているワーカーまたは待機中の祖先スレッドが存在するかをロックなしで概算判定します。
    #[inline(always)]
    pub(crate) fn can_offer(&self, ancestors: &[Arc<Helper>]) -> bool {
        self.idle_workers.load(Ordering::Relaxed) > 0
            || ancestors
                .iter()
                .any(|h| h.available.load(Ordering::Relaxed))
    }

    /// 公開レジストリに登録されている現在の分割点数を返します。
    #[inline(always)]
    pub(crate) fn open_splits(&self) -> usize {
        self.open_splits.load(Ordering::Relaxed)
    }

    /// 分割点を公開レジストリへ登録し、待機中のワーカーと祖先へ通知します。
    pub(crate) fn register_split(
        &self,
        split: Arc<dyn SplitWork>,
        ancestors: &[Arc<Helper>],
        wake_workers: usize,
    ) {
        let entry = SplitEntry {
            id: split.id(),
            priority: split.priority(),
            ancestor_mask: split.ancestor_mask(),
            work: split,
        };
        {
            let mut splits = lock(&self.splits);
            splits.push(entry);
            self.open_splits.store(splits.len(), Ordering::Release);
        }
        self.work_epoch.fetch_add(1, Ordering::SeqCst);
        for ancestor in ancestors.iter().rev() {
            if ancestor.waiting.load(Ordering::SeqCst) {
                ancestor.descendant_epoch.fetch_add(1, Ordering::SeqCst);
                if ancestor.available.load(Ordering::Acquire) {
                    ancestor.wake();
                }
            }
        }
        let sleeping = self.sleeping_workers.load(Ordering::SeqCst);
        if sleeping > 0 && wake_workers > 0 {
            let _guard = lock(&self.wake_state);
            if wake_workers >= sleeping {
                self.wake_cv.notify_all();
            } else {
                for _ in 0..wake_workers {
                    self.wake_cv.notify_one();
                }
            }
        }
    }

    /// 完了またはカットされた分割点を公開レジストリから除去します。
    pub(crate) fn unregister_split(&self, id: u64) {
        let mut splits = lock(&self.splits);
        if let Some(pos) = splits.iter().position(|s| s.id == id) {
            splits.swap_remove(pos);
            self.open_splits.store(splits.len(), Ordering::Release);
        }
    }

    /// 公開レジストリから最も優先度が高い参加可能分割点を 1 つ選んで実行します（ワーカー用）。
    pub(crate) fn steal_any(&self) -> bool {
        for _ in 0..8 {
            if self.open_splits.load(Ordering::Acquire) == 0 {
                return false;
            }
            let candidate = {
                let splits = lock(&self.splits);
                let mut best: Option<&SplitEntry> = None;
                for s in splits.iter() {
                    if best.is_some_and(|b| s.priority <= b.priority) {
                        continue;
                    }
                    if s.work.is_joinable() {
                        best = Some(s);
                    }
                }
                best.map(|s| s.work.clone())
            };
            let Some(split) = candidate else {
                return false;
            };
            if split.try_run_helper() {
                return true;
            }
        }
        false
    }

    /// 指定された祖先 ID の配下にある最も優先度が高い参加可能分割点を 1 つ選んで実行します（待機中マスター用）。
    pub(crate) fn steal_descendant(&self, ancestor_id: u64) -> bool {
        let mask_bit = 1u64 << (ancestor_id & 63);
        for _ in 0..8 {
            if self.open_splits.load(Ordering::Acquire) == 0 {
                return false;
            }
            let candidate = {
                let splits = lock(&self.splits);
                let mut best: Option<&SplitEntry> = None;
                for s in splits.iter() {
                    if (s.ancestor_mask & mask_bit) == 0
                        || best.is_some_and(|b| s.priority <= b.priority)
                    {
                        continue;
                    }
                    if s.work.has_ancestor(ancestor_id) && s.work.is_joinable() {
                        best = Some(s);
                    }
                }
                best.map(|s| s.work.clone())
            };
            let Some(split) = candidate else {
                return false;
            };
            if split.try_run_helper() {
                return true;
            }
        }
        false
    }

    /// ルート全手並列評価（`all_moves`）向けに 1 回限りのジョブを空きワーカーへ投入します。
    pub(crate) fn offer(&self, job: Job, _ancestors: &[Arc<Helper>]) -> Result<Dispatch, Job> {
        if self.idle_workers.load(Ordering::Acquire) == 0 {
            return Err(job);
        }
        let mut state = lock(&self.wake_state);
        if state.shutdown {
            return Err(job);
        }
        state.direct_jobs.push_back(job);
        self.direct_pending.fetch_add(1, Ordering::AcqRel);
        self.work_epoch.fetch_add(1, Ordering::Release);
        self.wake_cv.notify_one();
        Ok(Dispatch::Worker)
    }

    /// 終盤 ABDADA ヘルパーなど、空きの有無にかかわらずワーカープールへ直接ジョブを投入します。
    pub(crate) fn dispatch_direct(&self, job: Job) -> Result<(), Job> {
        let mut state = lock(&self.wake_state);
        if state.shutdown {
            return Err(job);
        }
        state.direct_jobs.push_back(job);
        self.direct_pending.fetch_add(1, Ordering::AcqRel);
        self.work_epoch.fetch_add(1, Ordering::Release);
        self.wake_cv.notify_one();
        Ok(())
    }

    /// 複数の直接ジョブを 1 回のロック取得で投入し、休眠中のワーカーを一斉に起床させます。
    /// シャットダウン済みで投入できなかったジョブはそのまま返します。
    pub(crate) fn dispatch_batch(&self, jobs: Vec<Job>) -> Vec<Job> {
        if jobs.is_empty() {
            return jobs;
        }
        let mut state = lock(&self.wake_state);
        if state.shutdown {
            return jobs;
        }
        let count = jobs.len();
        state.direct_jobs.extend(jobs);
        self.direct_pending.fetch_add(count, Ordering::AcqRel);
        self.work_epoch.fetch_add(1, Ordering::Release);
        let sleeping = self.sleeping_workers.load(Ordering::SeqCst);
        if count >= sleeping {
            self.wake_cv.notify_all();
        } else {
            for _ in 0..count {
                self.wake_cv.notify_one();
            }
        }
        Vec::new()
    }
}

/// 待機中の祖先ヘルパーの内部状態です。
struct HelpState;

#[repr(align(128))]
/// 子タスクの完了を待つ間、子孫分割点をスティーリングしながら合流待機するための同期プリミティブです。
pub(crate) struct Helper {
    id: u64,
    descendant_epoch: AtomicU64,
    waiting: AtomicBool,
    available: AtomicBool,
    sleeping: AtomicBool,
    state: Mutex<HelpState>,
    ready: Condvar,
}

impl Helper {
    /// 指定 ID の新しい [`Helper`] を生成します。
    pub(crate) fn new(id: u64) -> Self {
        Self {
            id,
            descendant_epoch: AtomicU64::new(0),
            waiting: AtomicBool::new(false),
            available: AtomicBool::new(false),
            sleeping: AtomicBool::new(false),
            state: Mutex::new(HelpState),
            ready: Condvar::new(),
        }
    }

    /// このヘルパーに対応する分割点 ID を返します。
    #[inline(always)]
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// 待機中のスレッドに完了または新規子孫分割点の登録を通知して起こします。
    #[inline(always)]
    pub(crate) fn wake(&self) {
        if self.sleeping.load(Ordering::SeqCst) {
            let _state = lock(&self.state);
            self.ready.notify_all();
        }
    }

    /// `complete()` が真を返すまで待機し、その間に配下の子孫分割点があれば能動的にスティーリングして手伝います。
    pub(crate) fn wait(&self, pool: &Pool, complete: impl Fn() -> bool) {
        const SPIN_ITERS: u32 = 2000;
        const MAX_WAIT_YIELDS: u32 = 256;
        self.waiting.store(true, Ordering::SeqCst);
        let mut yields = 0u32;
        let mut need_steal = true;
        let mut depoch = self.descendant_epoch.load(Ordering::SeqCst);
        loop {
            if complete() {
                self.available.store(false, Ordering::Release);
                self.waiting.store(false, Ordering::Release);
                return;
            }
            if need_steal {
                self.available.store(false, Ordering::Release);
                depoch = self.descendant_epoch.load(Ordering::SeqCst);
                if pool.steal_descendant(self.id) {
                    yields = 0;
                    continue;
                }
                need_steal = false;
            }
            self.available.store(true, Ordering::Release);
            let mut woke = false;
            for _ in 0..SPIN_ITERS {
                if complete() {
                    self.available.store(false, Ordering::Release);
                    self.waiting.store(false, Ordering::Release);
                    return;
                }
                if self.descendant_epoch.load(Ordering::Acquire) != depoch {
                    woke = true;
                    break;
                }
                std::hint::spin_loop();
            }
            if woke {
                yields = 0;
                need_steal = true;
                self.available.store(false, Ordering::Release);
                continue;
            }
            if pool.thinking.load(Ordering::Acquire) > 0 && yields < MAX_WAIT_YIELDS {
                yields += 1;
                thread::yield_now();
                if self.descendant_epoch.load(Ordering::Acquire) != depoch {
                    need_steal = true;
                }
                continue;
            }
            let state = lock(&self.state);
            self.sleeping.store(true, Ordering::SeqCst);
            if complete() || self.descendant_epoch.load(Ordering::SeqCst) != depoch {
                self.sleeping.store(false, Ordering::Release);
                self.available.store(false, Ordering::Release);
                drop(state);
                yields = 0;
                need_steal = true;
                continue;
            }
            let (_state, _) = self
                .ready
                .wait_timeout(state, Duration::from_millis(2))
                .unwrap_or_else(|p| p.into_inner());
            self.sleeping.store(false, Ordering::Release);
            self.available.store(false, Ordering::Release);
            yields = 0;
            need_steal = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummySplit {
        id: u64,
        ancestors: Vec<u64>,
        done: AtomicBool,
    }

    impl SplitWork for DummySplit {
        fn id(&self) -> u64 {
            self.id
        }
        fn is_joinable(&self) -> bool {
            !self.done.load(Ordering::Acquire)
        }
        fn priority(&self) -> u8 {
            10
        }
        fn ancestor_mask(&self) -> u64 {
            self.ancestors
                .iter()
                .fold(0u64, |acc, &id| acc | (1u64 << (id & 63)))
        }
        fn has_ancestor(&self, ancestor_id: u64) -> bool {
            self.ancestors.contains(&ancestor_id)
        }
        fn try_run_helper(&self) -> bool {
            if self.done.swap(true, Ordering::AcqRel) {
                return false;
            }
            true
        }
    }

    #[test]
    fn waiting_ancestor_steals_descendant_split() {
        let workers = Workers::new(0).unwrap();
        let pool = workers.pool.clone();
        let parent_id = next_split_id();
        let helper = Arc::new(Helper::new(parent_id));
        let child = Arc::new(DummySplit {
            id: next_split_id(),
            ancestors: vec![parent_id],
            done: AtomicBool::new(false),
        });
        pool.register_split(child.clone(), &[], 0);
        helper.wait(&pool, || child.done.load(Ordering::Acquire));
        pool.unregister_split(child.id);
        assert!(child.done.load(Ordering::Acquire));
    }
}
