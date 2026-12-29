//! 1 局全体の持ち時間配分と、Edax / Neural Reversi 型の探索打ち切り制御モジュール。
//!
//! 通信遅延や応答マージンなどのプロトコル固有の余裕時間は呼び出し側（`gtp` や `flipsight`）が
//! 差し引いたうえで [`Budget::for_threads`] に渡す。
//!
//! ## 時間制御の仕組み（モデル非依存）
//! 各手番には 3 つの時間上限を与える：
//! - `soft`: 平常時に次の反復へ進むかを判断する基準時間（中盤は `soft` の 38%、終盤は 45% を目安に反復を終了）
//! - `max`: 平常時に反復の**途中であっても**打ち切る上限時間（基準時間の 4/3 倍。先読み的中時や重い次段での暴走を防ぐ）
//! - `hard`: 最善手変更や評価急落（3 石以上）が起きたときだけ段階的に延長できる絶対上限（基準時間の 3 倍）
//!
//! 次段階のコスト倍率テーブルを持たないため、評価モデル・スレッド数・持ち時間が変わっても再調整が不要になる。

use crate::stop;
use deft_reversi_engine::{
    Action, Engine, EngineError, Goal, Position, Progress, ResultKind, SearchRequest, SearchResult,
    StopHandle, StopReason,
};
use std::sync::{Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

/// 1 手分の探索時間予算。
#[derive(Clone, Copy, Debug)]
pub(crate) struct Budget {
    /// 平常時に次の反復へ進むかを判断する基準時間。
    pub soft: Duration,
    /// 平常時に反復の途中でも打ち切る上限時間。最善手変更・評価急落時のみ `hard` へ延長する。
    pub max: Duration,
    /// いかなる場合も超えてはならない絶対上限時間。
    pub hard: Duration,
}

/// 空きマス数と中盤ピーク位置 `center` に応じた持ち時間配分の重み（非対称ガウス曲線）。
/// 終盤完全読みが軽くなる空きマス帯（`horizon`）から約 12 手手前の中盤に厚く配分する。
fn phase_weight(empties: i32, center: f64) -> f64 {
    const SIGMA_EARLY: f64 = 12.0;
    const SIGMA_LATE: f64 = 8.0;
    const BASE: f64 = 0.25;
    const AMP: f64 = 1.75;
    let x = f64::from(empties.max(1));
    let sigma = if x >= center { SIGMA_EARLY } else { SIGMA_LATE };
    let d = x - center;
    BASE + AMP * (-d * d / (2.0 * sigma * sigma)).exp()
}

impl Budget {
    /// 空きマス数 `empties`、残り持ち時間 `remaining`、1 手上限 `cap` から探索時間予算を決める（1 スレッド基準）。
    #[cfg(test)]
    pub fn new(empties: u8, remaining: Duration, cap: Duration) -> Self {
        Self::for_threads(empties, remaining, cap, 1)
    }

    /// スレッド数 `threads` も考慮して探索時間予算を決める。
    ///
    /// マルチスレッドや長持ち時間ほど終盤完全読みが早く完了するため、
    /// 安く読み切れる終盤ホライゾン（`horizon`）を自動推定して中盤ピークを前倒しする。
    pub fn for_threads(empties: u8, remaining: Duration, cap: Duration, threads: usize) -> Self {
        // 1 スレッド基準の完全読みは 17 空きで約 6 ms（安全率 3 倍）、空きマスが 1 増えるごとに約 2 倍。
        // マルチスレッド時は並列高速化（threads^0.75）で終盤予約を見積もる。
        let mt_speedup = (threads.max(1) as f64).powf(0.75);
        let turns = u32::from(empties.div_ceil(2)).max(1);
        let mut pool = remaining;
        let mut turns_left = turns;
        let mut horizon = 0i32;
        for distance in (1..turns).rev() {
            let future = i32::from(empties) - 2 * distance as i32;
            // 低速な環境、冷えた置換表、局面の難易度のばらつきを見込む。
            // また、どれほど軽い終盤手番でも整数ミリ秒時計上で往復分の余裕が必要になる。
            let solve = Duration::from_millis(2).saturating_add(Duration::from_secs_f64(
                (3.0 * 0.006 / mt_speedup) * 2_f64.powi(future - 17),
            ));
            if solve >= pool / turns_left {
                break;
            }
            pool -= solve;
            turns_left -= 1;
            horizon = future;
        }
        // 安く完全読みできる空きマス数から約 12 空き手前を中盤の勝負所ピークとする。
        // 短持ち時間 1T では従来と同じ 32 空き付近、60 秒 4T では 38 空き付近へ自動前倒しされる。
        let center = f64::from(horizon + 12).clamp(32.0, 40.0);
        let share = if turns_left <= 1 {
            pool
        } else {
            let current_w = phase_weight(i32::from(empties), center);
            let total_w: f64 = (0..turns_left)
                .map(|d| phase_weight(i32::from(empties) - 2 * d as i32, center))
                .sum();
            Duration::from_secs_f64(
                (pool.as_secs_f64() * (current_w / total_w)).min(pool.as_secs_f64()),
            )
        };
        // 将来の予算の半分以上を残す範囲で、最大 2 手番分まで前借りして `hard` 上限とする。
        // すでに差し引いた終盤完全読み用の確保時間はそのまま維持される。
        let borrow = share.saturating_mul(2).min(pool.saturating_sub(share) / 2);
        let hard = share.saturating_add(borrow).min(cap);
        let soft = share.min(hard);
        // 平常時の途中打ち切り上限は `4/3 * share`（`hard` 以内）。
        // Edax（0.75 倍）や Neural Reversi（0.90 倍）ほど締めすぎて持ち時間を余らせず、
        // かつ静かな局面で重い次段（e85%→e95% 等）に 2 倍近く浪費するのを防ぎつつ、異常時は `hard` まで延長できる余地を残す。
        let max = (share.saturating_mul(4) / 3).min(hard).max(soft);
        Self { soft, max, hard }
    }

    /// 先読みで相手の最善応手（PV）が的中した場合に、先読み済み時間に応じて `soft` と平常時上限 `max` を短縮する。
    /// 先読み済みの段が 0 ms で完了して重い次段で `max` まで浪費するのを防ぎつつ、
    /// `soft <= max <= hard`（`soft` 下限は元の 75%、異常時の `hard` 延長余地は維持）を保つ。
    pub fn with_ponder_hit(mut self, ponder_elapsed: Duration) -> Self {
        let min_soft = self.soft.saturating_mul(3) / 4;
        self.soft = self.soft.saturating_sub(ponder_elapsed / 4).max(min_soft);
        self.max = self.max.saturating_sub(ponder_elapsed / 2).max(self.soft);
        self
    }

    /// 前の探索や先読みが使えない初手（冷えた置換表）では、`soft` 目標を 2 倍へ引き上げ、
    /// 平常時の途中打ち切り上限 `max` も初手向けに余裕を持たせる（`hard` 上限を超えない範囲でクランプする）。
    pub fn with_cold_start(mut self) -> Self {
        self.soft = self.soft.saturating_mul(2).min(self.hard);
        self.max = (self.soft.saturating_mul(4) / 3)
            .min(self.hard)
            .max(self.soft);
        self
    }

    /// 予算 `self` に従って反復深化探索を実行し、時間制御ルールに従って停止する。
    pub fn search(
        self,
        engine: &mut Engine,
        pos: Position,
        reuse_pv: bool,
        report: impl FnMut(&Progress),
    ) -> Result<SearchResult, EngineError> {
        self.search_with_options(engine, pos, reuse_pv, false, 60, report)
    }

    /// `reuse_pv`・`keep_generation`・最大探索レベル `max_level` を指定して反復深化探索を実行する。
    pub fn search_with_options(
        self,
        engine: &mut Engine,
        pos: Position,
        reuse_pv: bool,
        keep_generation: bool,
        max_level: u8,
        report: impl FnMut(&Progress),
    ) -> Result<SearchResult, EngineError> {
        self.search_with_stop_hook(
            engine,
            pos,
            reuse_pv,
            keep_generation,
            max_level,
            |_| {},
            report,
        )
    }

    /// 外部キャンセル用の [`StopHandle`] 受け取りフック付きで反復深化探索を実行する。
    #[allow(clippy::too_many_arguments)]
    pub fn search_with_stop_hook(
        self,
        engine: &mut Engine,
        pos: Position,
        reuse_pv: bool,
        keep_generation: bool,
        max_level: u8,
        on_stop_handle: impl FnOnce(StopHandle),
        mut report: impl FnMut(&Progress),
    ) -> Result<SearchResult, EngineError> {
        let mut request = SearchRequest::timed_levels(max_level, self.hard).skip_pv_recovery();
        if reuse_pv {
            request = request.reuse_pv();
        }
        if keep_generation {
            request = request.keep_generation();
        }
        let handle = request.stop_handle();
        let _armed = stop::arm(handle.clone());
        on_stop_handle(handle.clone());
        let mut controller = TimeController::new(self);
        let start = Instant::now();
        let watchdog = (
            Mutex::new(WatchdogState {
                deadline: start.checked_add(self.max).unwrap_or(start),
                // 最低 1 反復が完了するまで `max` 締切を保留する（`hard` 上限はエンジン側で常時効く）。
                // 先読み的中時の正常な確認段は 0 ms 付近で即完了して `armed = true` になる一方、
                // 暫定手が fail-low して初回反復が長引いたときだけ `hard` まで粘って検証できる。
                armed: false,
                fired: false,
                done: false,
            }),
            Condvar::new(),
        );
        let mut stopped_by_clock = false;

        let search_result = thread::scope(|scope| {
            // 探索本体や `report` コールバックが panic してもウォッチドッグスレッドが
            // 確実に起床・終了できるよう RAII ガードで終了通知を保証する。
            struct WatchdogGuard<'a>(&'a (Mutex<WatchdogState>, Condvar));
            impl Drop for WatchdogGuard<'_> {
                fn drop(&mut self) {
                    let (lock, cvar) = self.0;
                    let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                    guard.done = true;
                    cvar.notify_one();
                }
            }

            if self.max < self.hard {
                let wd = &watchdog;
                let stop_handle = handle.clone();
                scope.spawn(move || {
                    let (lock, cvar) = wd;
                    let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                    while !guard.done {
                        if !guard.armed {
                            guard = cvar.wait(guard).unwrap_or_else(|e| e.into_inner());
                            continue;
                        }
                        let now = Instant::now();
                        if now >= guard.deadline {
                            guard.fired = true;
                            drop(guard);
                            stop_handle.stop();
                            return;
                        }
                        let wait = guard.deadline.saturating_duration_since(now);
                        let (next, _) = cvar
                            .wait_timeout(guard, wait)
                            .unwrap_or_else(|e| e.into_inner());
                        guard = next;
                    }
                });
            }
            let _watchdog_guard = WatchdogGuard(&watchdog);

            engine.search_with(pos, &request, |p| {
                // `report` より先に延長・締切更新を完了させ、旧締切付近での発火競合窓を最小化する。
                let decision =
                    controller.on_progress(p.elapsed, p.kind, p.next, p.best_move, p.score);
                if self.max < self.hard {
                    let (lock, cvar) = &watchdog;
                    let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                    guard.armed = true;
                    guard.deadline = start.checked_add(decision.deadline).unwrap_or(start);
                    cvar.notify_one();
                }
                report(p);
                if decision.stop {
                    stopped_by_clock = true;
                    handle.stop();
                }
            })
        });

        let mut result = search_result?;
        let watchdog_fired = watchdog.0.lock().unwrap_or_else(|e| e.into_inner()).fired;
        // 内部時間制御による停止も Ctrl-C と同じ StopHandle を使うため、ログ上は TimeLimit へ揃える。
        if (stopped_by_clock || watchdog_fired) && result.stop_reason == StopReason::Requested {
            result.stop_reason = StopReason::TimeLimit;
        }
        Ok(result)
    }
}

/// 途中打ち切り用ウォッチドッグスレッドと探索コールバック間で共有する状態。
struct WatchdogState {
    deadline: Instant,
    armed: bool,
    fired: bool,
    done: bool,
}

/// 予算を組めないほど残り時間が短いときに使う 2 手読み探索。
///
/// 数マイクロ秒程度で終わり、合法手の最小マスを機械的に選ぶことによる大悪手を防ぐ。
pub(crate) fn reflex(engine: &mut Engine, pos: Position) -> Result<SearchResult, EngineError> {
    engine.search(pos, &SearchRequest::new(Goal::Depth(2)).skip_pv_recovery())
}

/// 評価急落（石数差）とみなして延長を発動するしきい値。
const SCORE_DROP_THRESHOLD: i32 = 3;
/// 1 手番あたりの最大段階延長ステップ数（最善手変更で 1、評価急落で 2 消費）。
const MAX_EXTENSION_STEPS: u8 = 4;
/// 中盤反復で次の段階へ進むかの基準比率（`soft` に対する割合。Edax の `mini/maxi ≈ 1/3` に相当）。
const CONTINUE_RATIO_MIDGAME: f64 = 0.38;
/// 終盤反復で次の段階へ進むかの基準比率（`soft` に対する割合）。
const CONTINUE_RATIO_ENDGAME: f64 = 0.45;

/// 1 段階完了時の時間制御判定結果。
#[derive(Clone, Copy, Debug)]
struct Decision {
    /// 次の段階へ進まず、ここで探索を終了すべきなら `true`。
    stop: bool,
    /// 反復の途中であっても必ず打ち切る現在の締切時間（探索開始からの経過時間）。
    deadline: Duration,
}

/// 反復深化中の最善手安定性と評価変化を追跡し、継続可否と動的締切（`current_max`）を決める制御器。
struct TimeController {
    budget: Budget,
    current_max: Duration,
    extension_steps: u8,
    best: Option<Action>,
    last_score: Option<i32>,
    stable_steps: u32,
}

impl TimeController {
    fn new(budget: Budget) -> Self {
        Self {
            budget,
            current_max: budget.max.min(budget.hard),
            extension_steps: 0,
            best: None,
            last_score: None,
            stable_steps: 0,
        }
    }

    /// 1 段階の探索が完了したときに呼び出し、次段階への継続可否と更新後の動的締切を返す。
    fn on_progress(
        &mut self,
        elapsed: Duration,
        kind: ResultKind,
        next: Option<ResultKind>,
        best: Option<Action>,
        score: i32,
    ) -> Decision {
        let meaningful = match kind {
            ResultKind::Depth { depth, .. } => depth >= 8,
            ResultKind::Endgame { .. } => true,
        };
        let pv_changed = meaningful && self.best.is_some() && self.best != best;
        let score_drop = meaningful
            && self
                .last_score
                .is_some_and(|prev| score <= prev - SCORE_DROP_THRESHOLD);

        let mut extended_for_drop = false;
        if score_drop {
            self.stable_steps = 0;
            extended_for_drop = self.extend(2);
        } else if pv_changed {
            self.stable_steps = 0;
            self.extend(1);
        } else if meaningful && self.best.is_some() {
            self.stable_steps = self.stable_steps.saturating_add(1);
        }

        if best.is_some() {
            self.best = best;
        }
        if meaningful {
            self.last_score = Some(score);
        }

        // 最終段階が完了した場合はもう次の反復がない。
        if next.is_none() {
            return Decision {
                stop: false,
                deadline: self.current_max,
            };
        }

        // すでに現在の締切を超えていれば次段階へ進まない。
        if elapsed >= self.current_max {
            return Decision {
                stop: true,
                deadline: self.current_max,
            };
        }

        // 評価急落で延長が認められた直後は、確認のための再探索を最低 1 回は開始する。
        if extended_for_drop {
            return Decision {
                stop: false,
                deadline: self.current_max,
            };
        }

        let base_ratio = match next {
            Some(ResultKind::Endgame { .. }) => CONTINUE_RATIO_ENDGAME,
            _ => CONTINUE_RATIO_MIDGAME,
        };
        let stability_scale = match self.stable_steps {
            0..=1 => 1.0,
            2 => 0.92,
            3 => 0.86,
            _ => 0.80,
        };
        let extension_scale = if !self.budget.max.is_zero() {
            (self.current_max.as_secs_f64() / self.budget.max.as_secs_f64()).max(1.0)
        } else {
            1.0
        };
        let continue_limit =
            (self.budget.soft.as_secs_f64() * base_ratio * stability_scale * extension_scale)
                .min(self.current_max.as_secs_f64());

        Decision {
            stop: elapsed.as_secs_f64() >= continue_limit,
            deadline: self.current_max,
        }
    }

    /// 残りの延長余地（`hard - current_max`）から `steps` 段階ぶん `current_max` を引き上げる。
    fn extend(&mut self, steps: u8) -> bool {
        if self.extension_steps >= MAX_EXTENSION_STEPS || self.current_max >= self.budget.hard {
            return false;
        }
        let remaining_steps = u32::from(MAX_EXTENSION_STEPS - self.extension_steps);
        let consume = u32::from(steps).min(remaining_steps);
        let reserve = self.budget.hard.saturating_sub(self.current_max);
        let add = reserve.saturating_mul(consume) / remaining_steps;
        if add.is_zero() {
            return false;
        }
        self.current_max = self.current_max.saturating_add(add).min(self.budget.hard);
        self.extension_steps = self.extension_steps.saturating_add(consume as u8);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use deft_reversi_engine::{Color, EngineOptions, Model, PatternModel, Selectivity};

    /// Final disc difference for `me` under best play from both sides.
    fn exact(pos: Position, me: Color) -> i32 {
        if pos.is_terminal() {
            return pos.final_score(me);
        }
        if pos.must_pass() {
            return exact(pos.play(Action::Pass).unwrap(), me);
        }
        let values = pos
            .legal_moves()
            .map(|sq| exact(pos.play(Action::Place(sq)).unwrap(), me));
        if pos.side_to_move() == me {
            values.max().unwrap()
        } else {
            values.min().unwrap()
        }
    }

    const fn depth(d: u8) -> ResultKind {
        ResultKind::Depth {
            depth: d,
            selectivity: Selectivity::Percent83,
        }
    }

    const fn stage(selectivity: Selectivity) -> ResultKind {
        ResultKind::Endgame { selectivity }
    }

    #[test]
    fn the_reflex_move_is_not_the_lowest_square_when_that_loses() {
        let mut engine = Engine::new(
            Model::from_pattern(PatternModel::zero()),
            EngineOptions::default().tt_mib(1),
        )
        .unwrap();
        let mut checked = 0;
        for game in 0..400_usize {
            let mut pos = Position::initial();
            let mut ply = 0;
            while pos.empty_count() > 2 && !pos.is_terminal() {
                if pos.must_pass() {
                    pos = pos.play(Action::Pass).unwrap();
                    continue;
                }
                let moves: Vec<_> = pos.legal_moves().collect();
                ply += 1;
                pos = pos
                    .play(Action::Place(moves[(game * 7 + ply * ply) % moves.len()]))
                    .unwrap();
            }
            if pos.is_terminal() || pos.must_pass() || pos.legal_moves().count() < 2 {
                continue;
            }
            let me = pos.side_to_move();
            let value = |sq| exact(pos.play(Action::Place(sq)).unwrap(), me);
            let best = pos.legal_moves().map(value).max().unwrap();
            let lowest = pos.legal_moves().next().unwrap();
            if value(lowest) == best {
                continue;
            }
            let Some(Action::Place(chosen)) = reflex(&mut engine, pos).unwrap().best_move else {
                panic!("no move");
            };
            // Two plies from two empties reach the end, so even the zero
            // model finds the best move.
            assert_eq!(value(chosen), best, "{pos:?}");
            checked += 1;
        }
        assert!(checked > 5, "only {checked} positions");
    }

    #[test]
    fn a_long_think_preserves_round_trips_for_cheap_future_solves() {
        let left = Duration::from_millis(80);
        let budget = Budget::new(12, left, left);
        assert!(left - budget.hard >= Duration::from_millis(10));
    }

    #[test]
    fn pv_change_extends_deadline_and_allows_confirmation_within_hard_cap() {
        let ms = Duration::from_millis;
        let budget = Budget {
            soft: ms(1000),
            max: ms(2000),
            hard: ms(3000),
        };
        let first = Some("d3".parse().unwrap());
        let second = Some("c4".parse().unwrap());

        // Stable move stops once elapsed reaches 38% of soft (380 ms).
        let mut stable = TimeController::new(budget);
        assert!(
            !stable
                .on_progress(ms(100), depth(8), Some(depth(10)), first, 0)
                .stop
        );
        let d_stable = stable.on_progress(ms(400), depth(10), Some(depth(12)), first, 0);
        assert!(d_stable.stop);
        assert_eq!(d_stable.deadline, ms(2000));

        // PV change at 400 ms extends deadline from 2000 ms to 2250 ms and raises
        // continue_limit to 380 * (2250 / 2000) = 427.5 ms, allowing confirmation.
        let mut flipped = TimeController::new(budget);
        assert!(
            !flipped
                .on_progress(ms(100), depth(8), Some(depth(10)), first, 0)
                .stop
        );
        let d_flip = flipped.on_progress(ms(400), depth(10), Some(depth(12)), second, 0);
        assert!(!d_flip.stop);
        assert_eq!(d_flip.deadline, ms(2250));
    }

    #[test]
    fn score_drop_grants_double_extension_and_forces_reconfirmation() {
        let ms = Duration::from_millis;
        let budget = Budget {
            soft: ms(1000),
            max: ms(2000),
            hard: ms(3000),
        };
        let mv = Some("d3".parse().unwrap());
        let mut ctrl = TimeController::new(budget);
        assert!(
            !ctrl
                .on_progress(ms(100), depth(8), Some(depth(10)), mv, 2)
                .stop
        );
        // 4-stone drop at 900 ms extends deadline halfway to hard (2500 ms) and continues.
        let d = ctrl.on_progress(ms(900), depth(10), Some(depth(12)), mv, -2);
        assert!(!d.stop);
        assert_eq!(d.deadline, ms(2500));
        // Even with a score drop, once elapsed reaches current_max it stops.
        let d_cap = ctrl.on_progress(ms(2500), depth(12), Some(depth(14)), mv, -6);
        assert_eq!(d_cap.deadline, ms(3000));
        assert!(!d_cap.stop);
        let d_hard = ctrl.on_progress(ms(3000), depth(14), Some(depth(16)), mv, -10);
        assert!(d_hard.stop);
        assert_eq!(d_hard.deadline, ms(3000));
    }

    #[test]
    fn endgame_iterations_have_higher_continue_threshold_than_midgame() {
        let ms = Duration::from_millis;
        let budget = Budget {
            soft: ms(1000),
            max: ms(2000),
            hard: ms(3000),
        };
        let mv = Some("d3".parse().unwrap());
        let mut mid = TimeController::new(budget);
        assert!(
            mid.on_progress(ms(400), depth(16), Some(depth(18)), mv, 0)
                .stop
        );
        let mut end = TimeController::new(budget);
        assert!(
            !end.on_progress(
                ms(400),
                depth(16),
                Some(stage(Selectivity::Percent85)),
                mv,
                0
            )
            .stop
        );
        assert!(
            end.on_progress(
                ms(500),
                stage(Selectivity::Percent85),
                Some(stage(Selectivity::Percent95)),
                mv,
                0,
            )
            .stop
        );
    }

    #[test]
    fn the_last_iteration_has_nothing_to_stop() {
        let ms = Duration::from_millis;
        let budget = Budget {
            soft: ms(1),
            max: ms(2),
            hard: ms(3),
        };
        let mut ctrl = TimeController::new(budget);
        assert!(
            !ctrl
                .on_progress(ms(50), stage(Selectivity::Full), None, None, 0)
                .stop
        );
    }

    #[test]
    fn cold_start_never_stops_under_one_second_on_60s_game() {
        let ms = Duration::from_millis;
        let budget = Budget::for_threads(52, Duration::from_secs(57), Duration::from_secs(60), 4)
            .with_cold_start();
        let mv = Some("c4".parse().unwrap());
        let mut ctrl = TimeController::new(budget);
        for (t, d) in [
            (20, 18),
            (39, 20),
            (74, 22),
            (127, 24),
            (175, 26),
            (855, 28),
        ] {
            assert!(
                !ctrl
                    .on_progress(ms(t), depth(d), Some(depth(d + 2)), mv, 3)
                    .stop,
                "cold start stopped too early at {t} ms (depth {d})"
            );
        }
        // Once past ~30% of cold soft (~1.7s), a stable iteration stops cleanly.
        assert!(
            ctrl.on_progress(ms(1900), depth(30), Some(depth(32)), mv, 3)
                .stop
        );
    }

    #[test]
    fn stability_trims_continue_threshold_gently() {
        let ms = Duration::from_millis;
        let budget = Budget {
            soft: ms(1000),
            max: ms(2000),
            hard: ms(3000),
        };
        let mv = Some("d3".parse().unwrap());
        let mut ctrl = TimeController::new(budget);
        assert!(
            !ctrl
                .on_progress(ms(10), depth(8), Some(depth(10)), mv, 0)
                .stop
        );
        assert!(
            !ctrl
                .on_progress(ms(30), depth(10), Some(depth(12)), mv, 0)
                .stop
        );
        assert!(
            !ctrl
                .on_progress(ms(60), depth(12), Some(depth(14)), mv, 0)
                .stop
        );
        assert!(
            !ctrl
                .on_progress(ms(110), depth(14), Some(depth(16)), mv, 0)
                .stop
        );
        // 4 consecutive stable steps -> scale 0.80 -> continue_limit = 304 ms.
        assert!(
            !ctrl
                .on_progress(ms(280), depth(16), Some(depth(18)), mv, 0)
                .stop
        );
        assert!(
            ctrl.on_progress(ms(320), depth(18), Some(depth(20)), mv, 0)
                .stop
        );
    }

    #[test]
    fn future_exact_solves_release_time_as_the_clock_grows() {
        let share = |sec| {
            let left = Duration::from_secs(sec);
            Budget::new(40, left, left).soft.as_secs_f64() / sec as f64
        };
        assert!(share(1) > 1.0 / 20.0);
        assert!(share(60) > share(1));
    }

    #[test]
    fn protocol_cap_and_future_turns_bound_borrowing() {
        let left = Duration::from_secs(1);
        let cap = Duration::from_millis(5);
        for empty in 1..=60 {
            let b = Budget::new(empty, left, cap);
            assert!(b.soft <= b.max && b.max <= b.hard && b.hard <= cap);
            assert_eq!(Budget::new(empty, Duration::ZERO, cap).hard, Duration::ZERO);
        }
        assert!(Budget::new(22, left, left).hard < left);
        assert_eq!(Budget::new(1, left, left).soft, left);
    }

    #[test]
    fn phase_weighting_concentrates_budget_in_critical_midgame() {
        let left = Duration::from_secs(10);
        let opening = Budget::new(52, left, left).soft;
        let critical = Budget::new(32, left, left).soft;
        assert!(critical > opening * 2);
    }

    #[test]
    fn multi_thread_shifts_long_clock_budget_earlier_into_midgame() {
        let clock = Duration::from_secs(60);
        let single = Budget::for_threads(50, clock, clock, 1).soft;
        let quad = Budget::for_threads(50, clock, clock, 4).soft;
        assert!(
            quad > single,
            "expected 4T opening/midgame budget {quad:?} > 1T {single:?}"
        );
    }

    #[test]
    fn ponder_hit_trims_soft_and_max_within_soft_and_hard() {
        let ms = Duration::from_millis;
        let base = Budget {
            soft: ms(2000),
            max: ms(4000),
            hard: ms(6000),
        };
        let partial = base.with_ponder_hit(ms(1000));
        assert_eq!(partial.soft, ms(1750));
        assert_eq!(partial.max, ms(3500));
        assert_eq!(partial.hard, ms(6000));
        let capped = base.with_ponder_hit(ms(10_000));
        assert_eq!(capped.soft, ms(1500));
        assert_eq!(capped.max, ms(1500));
        assert_eq!(capped.hard, ms(6000));
    }

    #[test]
    fn cold_start_doubles_soft_and_sets_generous_max_within_hard() {
        let ms = Duration::from_millis;
        let base = Budget {
            soft: ms(3000),
            max: ms(6000),
            hard: ms(9000),
        };
        let cold = base.with_cold_start();
        assert_eq!(cold.soft, ms(6000));
        assert_eq!(cold.max, ms(8000));
        assert_eq!(cold.hard, ms(9000));

        let tight = Budget {
            soft: ms(2800),
            max: ms(4000),
            hard: ms(4000),
        };
        let cold_tight = tight.with_cold_start();
        assert_eq!(cold_tight.soft, ms(4000));
        assert_eq!(cold_tight.max, ms(4000));
        assert_eq!(cold_tight.hard, ms(4000));
    }

    #[test]
    fn watchdog_exits_cleanly_when_report_panics() {
        let mut engine = Engine::new(
            Model::from_pattern(PatternModel::zero()),
            EngineOptions::default().threads(1).tt_mib(1),
        )
        .unwrap();
        let budget = Budget {
            soft: Duration::from_secs(5),
            max: Duration::from_secs(10),
            hard: Duration::from_secs(15),
        };
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = budget.search(&mut engine, Position::initial(), false, |_| {
                panic!("simulated report panic");
            });
        }));
        assert!(panicked.is_err());
    }
}
