//! 1 局全体の持ち時間配分と、反復深化の次段階コスト予測による探索打ち切り制御モジュール。
//!
//! 通信遅延や応答マージンなどのプロトコル固有の余裕時間は呼び出し側（`gtp` や `flipsight`）が
//! 差し引いたうえで [`Budget::new`] に渡す。

use crate::stop;
use deft_reversi_engine::{
    Action, Engine, EngineError, Goal, Position, Progress, ResultKind, SearchRequest, SearchResult,
    Selectivity, StopReason,
};
use std::time::Duration;

/// 1 手分の探索時間予算。
#[derive(Clone, Copy)]
pub(crate) struct Budget {
    /// 平常時の目標時間。最善手が揺らいでいるときは `hard` を上限に延長を許す。
    pub soft: Duration,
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
        // 将来の予算の半分以上を残す範囲で、最大 1.5 手番分まで前借りして `hard` 上限とする（`hard = 2.5 * share`）。
        // すでに差し引いた終盤完全読み用の確保時間はそのまま維持される。
        let borrow = (share.saturating_mul(3) / 2).min(pool.saturating_sub(share) / 2);
        let hard = share.saturating_add(borrow).min(cap);
        Self {
            soft: share.min(hard),
            hard,
        }
    }

    /// 先読みで相手の最善応手（PV）が的中した場合に、先読み済み時間に応じて `soft` 目標と `hard` 上限を
    /// 同じ比率で緩やかに短縮する（過度な早期打ち切りを防ぐため下限を元の 75% とし、`hard / soft` 比を維持する）。
    pub fn with_ponder_hit(mut self, ponder_elapsed: Duration) -> Self {
        let old_soft = self.soft;
        let min_soft = old_soft.saturating_mul(3) / 4;
        let new_soft = old_soft.saturating_sub(ponder_elapsed / 4).max(min_soft);
        if !old_soft.is_zero() && new_soft < old_soft {
            let scale = new_soft.as_secs_f64() / old_soft.as_secs_f64();
            self.hard = Duration::from_secs_f64(self.hard.as_secs_f64() * scale).max(new_soft);
        }
        self.soft = new_soft;
        self
    }

    /// 前の探索や先読みが使えない初手（冷えた置換表）では、`soft` 目標を 2 倍へ引き上げる
    /// （`hard` 上限を超えない範囲でクランプする）。
    pub fn with_cold_start(mut self) -> Self {
        self.soft = self.soft.saturating_mul(2).min(self.hard);
        self
    }

    /// 予算 `self` に従って反復深化探索を実行し、次段階が予算を超えると予測した時点で停止する。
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
        let mut forecast = Forecast {
            empties: pos.empty_count(),
            ..Forecast::default()
        };
        let mut forecast_stopped = false;
        let mut result = engine.search_with(pos, &request, |p| {
            report(p);
            if forecast.stop(p.elapsed, p.kind, p.next, p.best_move, p.score, self) {
                forecast_stopped = true;
                handle.stop();
            }
        })?;
        // 予測停止も Ctrl-C と同じ StopHandle で止めるため、ログで区別できるよう TimeLimit へ変換する。
        if forecast_stopped && result.stop_reason == StopReason::Requested {
            result.stop_reason = StopReason::TimeLimit;
        }
        Ok(result)
    }
}

/// 予算を組めないほど残り時間が短いときに使う 2 手読み探索。
///
/// 数マイクロ秒程度で終わり、合法手の最小マスを機械的に選ぶことによる大悪手を防ぐ。
pub(crate) fn reflex(engine: &mut Engine, pos: Position) -> Result<SearchResult, EngineError> {
    engine.search(pos, &SearchRequest::new(Goal::Depth(2)).skip_pv_recovery())
}

/// 反復深化の各段階の所要時間と最善手・評価値の変化を追跡し、次段階に進むべきかを判定する状態。
#[derive(Default)]
struct Forecast {
    empties: u8,
    elapsed: Duration,
    best: Option<Action>,
    last_score: Option<i32>,
    instability: f64,
    stable_steps: u32,
}

impl Forecast {
    /// 反復が 1 段階完了したときに、次の段階 `next` が予算を超える見込みなら `true` を返す。
    fn stop(
        &mut self,
        elapsed: Duration,
        kind: ResultKind,
        next: Option<ResultKind>,
        best: Option<Action>,
        score: i32,
        budget: Budget,
    ) -> bool {
        let cost = elapsed.saturating_sub(self.elapsed);
        let growth = next.map(|next| self.growth(kind, next));
        let changed = self.best.is_some() && self.best != best;
        let meaningful = match kind {
            ResultKind::Depth { depth, .. } => depth >= 8,
            ResultKind::Endgame { .. } => true,
        };
        let score_drop = meaningful && self.last_score.is_some_and(|prev| score <= prev - 3);
        // 評価値の急落（3 石以上）は最善手変更以上に危険なため大きく延長し、
        // 同じ手が安定して連続一致したときは目標時間を縮めて持ち時間を貯金する。
        if score_drop {
            self.instability = self.instability.max(1.5);
            self.stable_steps = 0;
        } else if changed {
            self.instability = self.instability.max(1.0);
            self.stable_steps = 0;
        } else {
            self.instability *= 0.5;
            if self.best.is_some() && meaningful {
                self.stable_steps = self.stable_steps.saturating_add(1);
            }
        }
        self.best = best;
        self.last_score = Some(score);
        self.elapsed = elapsed;
        // 最終段階が完了した場合は、もう予測すべき次段階がない。
        let Some(growth) = growth else {
            return false;
        };
        let stability_scale = match self.stable_steps {
            0..=1 => 1.0,
            2 => 0.92,
            3 => 0.84,
            _ => 0.76,
        };
        let target = budget.soft.as_secs_f64() * (stability_scale + self.instability);
        let predicted = elapsed.as_secs_f64() + cost.as_secs_f64() * growth;
        predicted > target.min(budget.hard.as_secs_f64())
    }

    /// 段階 `kind` から次の段階 `next` へ進む際の推定コスト倍率を返す。
    fn growth(&self, kind: ResultKind, next: ResultKind) -> f64 {
        let empties = f64::from(self.empties);
        match (kind, next) {
            (ResultKind::Depth { depth, .. }, ResultKind::Depth { depth: deeper, .. }) => {
                // 中盤の 2 手あたり伸び率は実測で深さによらず約 2.0〜2.5 倍で推移し、
                // 直前 1 段階だけの比率（cost / last_cost）は置換表ヒットや再探索の反動で逆相関になるため
                // 固定倍率を使う。
                MIDGAME_PER_TWO_PLIES.powf(f64::from(deeper.saturating_sub(depth)) / 2.0)
            }
            // 最初の終盤ステージは終局まで読み切るため、直前の中盤探索より大幅に重くなる。
            (
                ResultKind::Depth { .. },
                ResultKind::Endgame {
                    selectivity: Selectivity::Full,
                },
            ) => ENTRY.at(empties) * EXACT.at(empties),
            (ResultKind::Depth { .. }, ResultKind::Endgame { .. }) => ENTRY.at(empties),
            (
                ResultKind::Endgame { .. },
                ResultKind::Endgame {
                    selectivity: Selectivity::Full,
                },
            ) => EXACT.at(empties),
            // 同じ終盤深さをより高い MPC 信頼度で再探索する段階。
            // 空きマスが多い帯（32 空き以上）ほど選択率引き上げの倍率が高くなる。
            (
                ResultKind::Endgame { .. },
                ResultKind::Endgame {
                    selectivity: Selectivity::Percent99,
                },
            ) => STAGE_99.at(empties),
            (
                ResultKind::Endgame { .. },
                ResultKind::Endgame {
                    selectivity: Selectivity::Percent98,
                },
            ) => STAGE_98.at(empties),
            (ResultKind::Endgame { .. }, ResultKind::Endgame { .. }) => STAGE_95.at(empties),
            // 計画上、終盤から中盤へ戻ることはないが、万一戻った場合に備えて安全な倍率を返す。
            (ResultKind::Endgame { .. }, ResultKind::Depth { .. }) => ENTRY.at(empties),
        }
    }
}

/// 空きマス数に応じて幾何級数的に増加し、下限 `floor` を下回らないコスト倍率モデル。
struct Ratio {
    floor: f64,
    base: f64,
    pivot: f64,
    per_empty: f64,
}

impl Ratio {
    /// 空きマス数 `empties` における推定コスト倍率を返す。
    fn at(&self, empties: f64) -> f64 {
        (self.base * self.per_empty.powf(empties - self.pivot)).max(self.floor)
    }
}

// 冷えた置換表（probe、1/4 スレッド）および実戦（`trace` 機能付き GTP）で計測した中央値に基づく倍率。
// `soft` 目標は、上振れ時に `hard` 上限まで許容できるよう余裕を持たせてある。
// スレッド数を変えても中央値はほとんど変化しない。
/// 中盤探索の 2 手あたりコスト倍率（FlipSight 実戦ログの深さ別中央値および誤差最小化から設定）。
const MIDGAME_PER_TWO_PLIES: f64 = 2.5;
/// 最終中盤深さ → 最初の終盤ステージのコスト倍率（20〜31 空きで約 4.4 倍、空きが少なく置換表が温まっていればより小さい）。
const ENTRY: Ratio = Ratio {
    floor: 2.0,
    base: 4.4,
    pivot: 24.0,
    per_empty: 1.06,
};
/// 最後の選択的終盤ステージ（99%）→ 完全読みのコスト倍率（実戦 378 局中央値: 24〜27 空きで約 12 倍、28〜31 空きで約 23 倍）。
const EXACT: Ratio = Ratio {
    floor: 1.5,
    base: 5.5,
    pivot: 22.0,
    per_empty: 1.20,
};
/// 選択的終盤 85% → 95% のコスト倍率（実戦中央値: 28〜31 空きで 1.4〜2.0 倍、32〜35 空きで 2.8 倍、36〜39 空きで 8.9 倍、40〜43 空きで 16.7 倍）。
const STAGE_95: Ratio = Ratio {
    floor: 1.25,
    base: 1.6,
    pivot: 30.0,
    per_empty: 1.24,
};
/// 選択的終盤 95% → 98% のコスト倍率（実戦中央値: 28〜31 空きで 1.1〜1.2 倍、32〜35 空きで 2.0〜3.7 倍、36〜39 空きで 4.6〜9.1 倍）。
const STAGE_98: Ratio = Ratio {
    floor: 1.15,
    base: 1.3,
    pivot: 30.0,
    per_empty: 1.22,
};
/// 選択的終盤 98% → 99% のコスト倍率（実戦中央値: 28〜31 空きで 1.0 倍、32〜35 空きで 1.1〜1.3 倍、36〜39 空きで 1.6〜5.7 倍）。
const STAGE_99: Ratio = Ratio {
    floor: 1.05,
    base: 1.1,
    pivot: 30.0,
    per_empty: 1.15,
};

#[cfg(test)]
mod tests {
    use super::*;
    use deft_reversi_engine::{Color, EngineOptions, Model, PatternModel};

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
    fn move_change_can_extend_soft_target_only_within_the_cap() {
        let ms = Duration::from_millis;
        let decision = |mv: &str, hard| {
            let mut forecast = Forecast {
                elapsed: ms(10),
                best: Some("d3".parse().unwrap()),
                ..Forecast::default()
            };
            // Last step took 10 ms. The projected completion at 45 ms lies
            // beyond the normal 32 ms share.
            forecast.stop(
                ms(20),
                ResultKind::Depth {
                    depth: 10,
                    selectivity: Selectivity::Percent83,
                },
                Some(ResultKind::Depth {
                    depth: 12,
                    selectivity: Selectivity::Percent83,
                }),
                Some(mv.parse().unwrap()),
                0,
                Budget {
                    soft: ms(32),
                    hard: ms(hard),
                },
            )
        };
        assert!(decision("d3", 60));
        assert!(!decision("c4", 60));
        assert!(decision("c4", 35));
    }

    #[test]
    fn a_recent_reversal_keeps_some_time_for_confirmation() {
        let ms = Duration::from_millis;
        let budget = Budget {
            soft: ms(32),
            hard: ms(64),
        };
        let depth = |depth| ResultKind::Depth {
            depth,
            selectivity: Selectivity::Percent83,
        };
        let mut forecast = Forecast::default();
        let first = Some("d3".parse().unwrap());
        let second = Some("c4".parse().unwrap());
        let next = |d: u8| Some(depth(d + 2));
        assert!(!forecast.stop(ms(4), depth(6), next(6), first, 0, budget));
        assert!(!forecast.stop(ms(10), depth(8), next(8), second, 0, budget));
        // 20 + 10 * 2.5 = 45 ms exceeds the ordinary 32 ms share, but fits
        // after a single confirmation of the new best move (target 48 ms).
        assert!(!forecast.stop(ms(20), depth(10), next(10), second, 0, budget));
        assert!(forecast.stop(ms(35), depth(12), next(12), second, 0, budget));
    }

    const fn stage(selectivity: Selectivity) -> ResultKind {
        ResultKind::Endgame { selectivity }
    }

    /// Whether a forecast whose last midgame step took 6 ms (ending at 12 ms)
    /// stops before `next`.
    fn after_midgame(empties: u8, next: Option<ResultKind>) -> bool {
        let ms = Duration::from_millis;
        let mut forecast = Forecast {
            empties,
            elapsed: ms(6),
            ..Forecast::default()
        };
        let depth = ResultKind::Depth {
            depth: 16,
            selectivity: Selectivity::Percent83,
        };
        let budget = Budget {
            soft: ms(32),
            hard: ms(64),
        };
        forecast.stop(ms(12), depth, next, None, 0, budget)
    }

    #[test]
    fn the_first_endgame_stage_is_not_priced_like_a_midgame_step() {
        let deeper = ResultKind::Depth {
            depth: 18,
            selectivity: Selectivity::Percent83,
        };
        // 12 + 6 * 2.5 = 27 ms fits in the 32 ms share, 12 + 6 * 3.9 does not.
        assert!(!after_midgame(22, Some(deeper)));
        assert!(after_midgame(22, Some(stage(Selectivity::Percent85))));
        assert!(after_midgame(22, Some(stage(Selectivity::Full))));
    }

    #[test]
    fn the_last_iteration_has_nothing_to_forecast() {
        let ms = Duration::from_millis;
        let mut forecast = Forecast::default();
        let budget = Budget {
            soft: ms(1),
            hard: ms(2),
        };
        assert!(!forecast.stop(ms(50), stage(Selectivity::Full), None, None, 0, budget));
        assert!(!forecast.stop(ms(90), stage(Selectivity::Percent99), None, None, 0, budget));
    }

    #[test]
    fn an_exact_solve_costs_more_than_another_selective_stage() {
        let ms = Duration::from_millis;
        let budget = Budget {
            soft: ms(32),
            hard: ms(64),
        };
        let decide = |next| {
            let mut forecast = Forecast {
                empties: 22,
                elapsed: ms(12),
                ..Forecast::default()
            };
            // The 99% stage took 8 ms, ending at 20 ms.
            forecast.stop(
                ms(20),
                stage(Selectivity::Percent99),
                Some(next),
                None,
                0,
                budget,
            )
        };
        assert!(!decide(stage(Selectivity::Percent99)));
        assert!(decide(stage(Selectivity::Full)));
    }

    #[test]
    fn transition_ratios_grow_with_the_empties_above_their_floor() {
        for ratio in [&ENTRY, &EXACT, &STAGE_95, &STAGE_98, &STAGE_99] {
            assert!(ratio.at(10.0) >= ratio.floor);
            assert!(ratio.at(38.0) > ratio.at(30.0));
        }
        assert!(EXACT.at(22.0) > STAGE_99.at(22.0));
        assert!(STAGE_95.at(38.0) > STAGE_98.at(38.0));
        assert!(STAGE_98.at(38.0) > STAGE_99.at(38.0));
    }

    #[test]
    fn high_empty_selective_endgame_step_does_not_underprice_next_stage() {
        let ms = Duration::from_millis;
        let budget = Budget {
            soft: ms(3000),
            hard: ms(7500),
        };
        let mut forecast = Forecast {
            empties: 38,
            elapsed: ms(200),
            ..Forecast::default()
        };
        // At 38 empties, e85% -> e95% costs ~8.9x; finishing e85% in 600 ms
        // (cost 400 ms) projects ~4176 ms > 3000 ms and stops before blowing hard.
        assert!(forecast.stop(
            ms(600),
            stage(Selectivity::Percent85),
            Some(stage(Selectivity::Percent95)),
            None,
            0,
            budget,
        ));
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
            assert!(b.soft <= b.hard && b.hard <= cap);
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
    fn score_drop_extends_and_stability_trims_target() {
        let ms = Duration::from_millis;
        let depth = |d| ResultKind::Depth {
            depth: d,
            selectivity: Selectivity::Percent83,
        };
        let budget = Budget {
            soft: ms(32),
            hard: ms(80),
        };
        let mv = Some("d3".parse().unwrap());
        // Score drop of 4 stones extends beyond soft even when best move stays the same.
        let mut drop_f = Forecast {
            elapsed: ms(10),
            best: mv,
            last_score: Some(2),
            ..Forecast::default()
        };
        assert!(!drop_f.stop(ms(20), depth(10), Some(depth(12)), mv, -2, budget));
        // 4 consecutive stable iterations trim soft target to 76% (~24.3ms).
        let mut stable_f = Forecast::default();
        assert!(!stable_f.stop(ms(1), depth(8), Some(depth(10)), mv, 0, budget));
        assert!(!stable_f.stop(ms(3), depth(10), Some(depth(12)), mv, 0, budget));
        assert!(!stable_f.stop(ms(6), depth(12), Some(depth(14)), mv, 0, budget));
        assert!(!stable_f.stop(ms(11), depth(14), Some(depth(16)), mv, 0, budget));
        // Next predicted: 18 + 7 * 2.5 = 35.5ms > 24.3ms -> early stop!
        assert!(stable_f.stop(ms(18), depth(16), Some(depth(18)), mv, 0, budget));
    }

    #[test]
    fn single_step_spike_does_not_prematurely_stop_midgame() {
        let ms = Duration::from_millis;
        let depth = |d| ResultKind::Depth {
            depth: d,
            selectivity: Selectivity::Percent83,
        };
        let mv = Some("d3".parse().unwrap());
        let budget = Budget {
            soft: ms(5562),
            hard: ms(8343),
        };
        let mut forecast = Forecast {
            empties: 52,
            ..Forecast::default()
        };
        // Reproduces a cheap step (48 ms) followed by a sudden 680 ms step.
        // Fixed 2.5x growth projects 855 + 680 * 2.5 = 2555 ms <= 4227 ms, so
        // the search continues instead of stopping below 1 second.
        assert!(!forecast.stop(ms(20), depth(18), Some(depth(20)), mv, 3, budget));
        assert!(!forecast.stop(ms(39), depth(20), Some(depth(22)), mv, 3, budget));
        assert!(!forecast.stop(ms(74), depth(22), Some(depth(24)), mv, 3, budget));
        assert!(!forecast.stop(ms(127), depth(24), Some(depth(26)), mv, 3, budget));
        assert!(!forecast.stop(ms(175), depth(26), Some(depth(28)), mv, 3, budget));
        assert!(!forecast.stop(ms(855), depth(28), Some(depth(30)), mv, 3, budget));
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
    fn ponder_hit_trims_soft_and_hard_proportionally() {
        let ms = Duration::from_millis;
        let base = Budget {
            soft: ms(2000),
            hard: ms(5000),
        };
        let partial = base.with_ponder_hit(ms(1000));
        assert_eq!(partial.soft, ms(1750));
        assert_eq!(partial.hard, ms(4375));
        let capped = base.with_ponder_hit(ms(10_000));
        assert_eq!(capped.soft, ms(1500));
        assert_eq!(capped.hard, ms(3750));
    }

    #[test]
    fn cold_start_doubles_soft_budget_within_hard_cap() {
        let ms = Duration::from_millis;
        let base = Budget {
            soft: ms(2800),
            hard: ms(8400),
        };
        let cold = base.with_cold_start();
        assert_eq!(cold.soft, ms(5600));
        assert_eq!(cold.hard, ms(8400));

        let tight = Budget {
            soft: ms(2800),
            hard: ms(4000),
        };
        let cold_tight = tight.with_cold_start();
        assert_eq!(cold_tight.soft, ms(4000));
        assert_eq!(cold_tight.hard, ms(4000));
    }
}
