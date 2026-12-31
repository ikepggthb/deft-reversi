//! 探索用の常駐ワーカースレッドプールです。
//!
//! 並列探索（ABDADA ヘルパー群の投入）、ルート全手並列評価（`all_moves`）、
//! および置換表の並列クリア（`Table::clear_parallel`）向けに、
//! 1 回のロックで複数ジョブをまとめて投入できる [`Pool::dispatch_batch`] を提供します。
use std::{
    collections::VecDeque,
    sync::{
        Arc, Condvar, Mutex, MutexGuard,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    thread::{self, JoinHandle},
};

/// ワーカースレッドプールへ投入する 1 回限りのクロージャです。
pub(crate) type Job = Box<dyn FnOnce() + Send + 'static>;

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

/// 探索用ワーカースレッドプールです。
pub(crate) struct Pool {
    work_epoch: Padded<AtomicU64>,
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
            work_epoch: Padded(AtomicU64::new(0)),
            sleeping_workers: Padded(AtomicUsize::new(0)),
            direct_pending: Padded(AtomicUsize::new(0)),
            thinking: Padded(AtomicUsize::new(0)),
            wake_state: Mutex::new(WakeState {
                shutdown: false,
                direct_jobs: VecDeque::new(),
            }),
            wake_cv: Condvar::new(),
        });
        // 途中のスレッド生成に失敗しても `Drop for Workers` が起動済みワーカーを確実に終了・join できるよう、
        // 先に `Workers` を構築してからハンドルを順次追加します。
        let mut workers = Self {
            pool,
            threads: Vec::with_capacity(count),
        };
        for index in 0..count {
            let worker_pool = workers.pool.clone();
            let handle = thread::Builder::new()
                .name(format!("deft-search-{index}"))
                .stack_size(8 * 1024 * 1024)
                .spawn(move || {
                    worker_loop(&worker_pool);
                })?;
            workers.threads.push(handle);
        }
        Ok(workers)
    }
}

fn worker_loop(pool: &Pool) {
    const SPIN_ITERS: u32 = 1024;
    const MAX_SPIN_ROUNDS: u32 = 512;
    let mut spin_rounds = 0u32;
    loop {
        let epoch = pool.work_epoch.load(Ordering::SeqCst);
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
                // 投入ジョブ内で万一パニックしてもワーカースレッド自体を消滅させないため捕捉します。
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
                continue;
            }
        }

        // 探索中（`thinking > 0`）は一定回数まで短時間スピン＋yield で即応待機し、
        // それでも仕事が来ない場合は futex 休眠して CPU 資源を譲ります。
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
            continue;
        }
        {
            let mut state = lock(&pool.wake_state);
            pool.sleeping_workers.fetch_add(1, Ordering::SeqCst);
            loop {
                if state.shutdown && state.direct_jobs.is_empty() {
                    pool.sleeping_workers.fetch_sub(1, Ordering::SeqCst);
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

    /// 複数の直接ジョブを 1 回のロック取得で投入し、休眠中のワーカーを必要数だけ起床させます。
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispatch_batch_executes_all_jobs_on_workers() {
        let workers = Workers::new(2).unwrap();
        let done = Arc::new(AtomicUsize::new(0));
        let latch = Arc::new((Mutex::new(0usize), Condvar::new()));
        let mut jobs: Vec<Job> = Vec::new();
        for _ in 0..8 {
            let done = done.clone();
            let latch = latch.clone();
            jobs.push(Box::new(move || {
                done.fetch_add(1, Ordering::AcqRel);
                let mut g = lock(&latch.0);
                *g += 1;
                if *g == 8 {
                    latch.1.notify_all();
                }
            }));
        }
        let leftover = workers.pool.dispatch_batch(jobs);
        assert!(leftover.is_empty());
        let mut g = lock(&latch.0);
        while *g < 8 {
            g = latch.1.wait(g).unwrap_or_else(|p| p.into_inner());
        }
        assert_eq!(done.load(Ordering::Acquire), 8);
    }
}
