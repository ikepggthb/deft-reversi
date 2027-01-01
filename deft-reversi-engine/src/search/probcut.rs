//! Multi-ProbCut（MPC：浅い探索の結果と線形回帰モデルを用いた確率的前向き枝刈り）モジュールです。

use super::*;

/// 静的評価からの回帰予測値が現在の探索境界のこのマージン（石数）以内に収まるときだけ
/// ProbCut の浅い探索を実行します。
const PROBCUT_MIDGAME_UPPER_MARGIN: f64 = 8.0;
const PROBCUT_EXACT_UPPER_MARGIN: f64 = 2.0;
const PROBCUT_LOWER_MARGIN: f64 = 4.0;

/// Multi-ProbCut 照会の入力パラメータです。
pub(super) struct ProbCutQuery<'a> {
    pub board: Board,
    pub state: &'a EvalState,
    pub depth: u8,
    pub alpha: i32,
    pub beta: i32,
    pub exact: bool,
    pub moves: u64,
    pub strict_probcut: bool,
    pub hints: Option<&'a mut super::endgame::E12EvalHints>,
    pub cut_node: bool,
    pub skip_fail_high: bool,
}

impl Context {
    /// Multi-ProbCut（MPC）：浅い探索結果と回帰モデルを用いて、高い確率でベータカットまたはアルファカットを判定します。
    pub(super) fn probcut(&mut self, query: ProbCutQuery<'_>) -> Result<Option<i32>, Aborted> {
        let ProbCutQuery {
            board,
            state,
            depth,
            alpha,
            beta,
            exact,
            moves,
            strict_probcut,
            mut hints,
            cut_node,
            skip_fail_high,
        } = query;
        let quality = self.active_quality(strict_probcut);
        if quality == 0 {
            return Ok(None);
        }
        if beta - alpha > 1 && self.quality_override == 0 {
            return Ok(None);
        }
        let empties = board.empty_count();
        let Some(rule) = self
            .runtime
            .rules
            .get(rule_index(exact, depth, empties))
            .copied()
            .flatten()
        else {
            return Ok(None);
        };
        self.stats.probcut_tries += 1;
        // 空き 25 マス以上からの完全読みでは、直前の 99% 探索で ProbCut を控えます。
        let l4_bridge = exact
            && self.runtime.exact_preparation
            && quality == Selectivity::Percent99.quality()
            && self.runtime.exact_leaf_max > super::endgame::LOCAL_END_MAX;
        let l4_mult = if l4_bridge {
            let delta = f64::from(empties) - 20.0;
            // ABDADA では深い部分木の再探索が複数スレッドに及ぶため、
            // 空き 20 マス超で判定の余裕幅を広げ、共有置換表に厳密な上下界を残します。
            let slope = if delta <= 0.0 {
                0.045
            } else if self.abdada.active {
                0.15
            } else {
                0.095
            };
            let factor = (1.0 + slope * delta).max(0.25);
            1.5 * factor
        } else {
            1.0
        };
        let use_sm = self.runtime.sigma_mult.as_ref().is_some_and(|sm| {
            if exact {
                sm.apply_exact
            } else {
                sm.apply_midgame
            }
        });
        // 完全読み準備の 99% ステージでは最終完全読み向けの上界・最善手品質を保つため fail-high 専用とし、
        // 初期準備ステージ（83%・95%）では fail-low ProbCut も許可して準備コストを削減します。
        let fh_only = exact
            && self.runtime.exact_preparation
            && (!self.runtime.exact_early_prep || quality >= Selectivity::Percent99.quality());
        if fh_only {
            let base_sigma = if use_sm {
                let sm = self.runtime.sigma_mult.as_ref().unwrap();
                let s = if sm.use_recal_sigmas {
                    sm.sigmas.get(exact, quality)
                } else {
                    self.runtime.sigmas.get(exact, quality)
                };
                s * sm.scale * l4_mult
            } else {
                self.runtime.sigmas.get(exact, quality) * l4_mult
            };
            let min_mult = if use_sm {
                if l4_bridge { 0.35 } else { 0.15 }
            } else {
                1.0
            };
            let min_high = ((f64::from(beta) - rule.intercept
                + base_sigma * rule.deviation * min_mult)
                / rule.slope)
                .ceil();
            if min_high >= 64.0 {
                return Ok(None);
            }
        }
        let (mut sigma, eff_dev, eval_opt) = if use_sm {
            let need_l1 = self.runtime.sigma_mult.as_ref().unwrap().requires_opn4_l1();
            let (eval, l1_opt) = if need_l1 {
                self.evaluate_with_moves_and_l1(board, state, moves)
            } else {
                (self.evaluate_with_moves(board, state, moves), None)
            };
            let sm = self.runtime.sigma_mult.as_ref().unwrap();
            let mob1 = (moves.count_ones() as usize).min(21);
            let mob2 = (board.get_opponent_moves().count_ones() as usize).min(21);
            let mult = sm.multiplier(
                empties,
                mob1,
                mob2,
                eval,
                state.current_indices(),
                l1_opt.as_ref(),
                exact,
                depth,
                rule.shallow_depth,
            );
            let base_sigma = if sm.use_recal_sigmas {
                sm.sigmas.get(exact, quality)
            } else {
                self.runtime.sigmas.get(exact, quality)
            };
            (base_sigma * sm.scale, rule.deviation * mult, Some(eval))
        } else {
            (
                self.runtime.sigmas.get(exact, quality),
                rule.deviation,
                None,
            )
        };
        sigma *= l4_mult;
        let high = ((f64::from(beta) - rule.intercept + sigma * eff_dev) / rule.slope).ceil();
        let low = ((f64::from(alpha) - rule.intercept - sigma * eff_dev) / rule.slope).floor();
        let try_high = high < 64.0;
        let try_low = low > -64.0;
        if !try_high && !try_low {
            return Ok(None);
        }
        let eval = match eval_opt {
            Some(v) => v,
            None => self.evaluate_with_moves(board, state, moves),
        };
        // `high / low` は浅い探索（`shallow_depth`）側の尺度のため、0-ply 静的評価 `eval` も
        // 回帰式の逆変換 `(eval - intercept) / slope` で浅い探索尺度へ揃えて比較します。
        let expected_shallow = (f64::from(eval) - rule.intercept) / rule.slope;
        let (upper_margin, lower_margin) = if exact {
            if !self.runtime.exact_preparation {
                (128.0, 128.0)
            } else if empties >= 34 {
                (12.0, 12.0)
            } else if empties >= 28 {
                if !cut_node { (3.5, 8.0) } else { (8.0, 8.0) }
            } else if empties >= 25 {
                (4.0, 5.0)
            } else {
                (PROBCUT_EXACT_UPPER_MARGIN, PROBCUT_LOWER_MARGIN)
            }
        } else {
            (PROBCUT_MIDGAME_UPPER_MARGIN, PROBCUT_LOWER_MARGIN)
        };
        let bound_hi = high.max(-64.0) as i32;
        let bound_lo = low.min(64.0) as i32;
        let do_high = try_high && !skip_fail_high && expected_shallow >= high - upper_margin;
        let do_low = !fh_only && try_low && expected_shallow <= low + lower_margin;
        if rule.shallow_depth <= 1 {
            if do_high {
                let score = if rule.shallow_depth == 0 {
                    eval
                } else if let Some(h) = hints.as_mut() {
                    self.ordering_search_d1_hints(board, state, moves, bound_hi - 1, bound_hi, h)?
                } else {
                    self.probcut_shallow(
                        board,
                        state,
                        bound_hi - 1,
                        rule.shallow_depth,
                        exact,
                        strict_probcut,
                    )?
                };
                if score >= bound_hi {
                    self.stats.probcut_cuts += 1;
                    return Ok(Some(if exact { beta + (beta & 1) } else { beta }));
                }
                // `shallow_depth <= 1` で high 側が不成立なら全合法手を評価済みのため `score` は厳密な浅い評価値。
                // 2 回目の `d = 1` 探索を省き、low 側のマージン条件を保ったまま 1 パスで判定を完結させます。
                if do_low && score <= bound_lo {
                    self.stats.probcut_cuts += 1;
                    return Ok(Some(if exact { alpha - (alpha & 1) } else { alpha }));
                }
                return Ok(None);
            }
            if do_low {
                let score = if rule.shallow_depth == 0 {
                    eval
                } else if let Some(h) = hints.as_mut() {
                    self.ordering_search_d1_hints(board, state, moves, bound_lo, bound_lo + 1, h)?
                } else {
                    self.probcut_shallow(
                        board,
                        state,
                        bound_lo,
                        rule.shallow_depth,
                        exact,
                        strict_probcut,
                    )?
                };
                if score <= bound_lo {
                    self.stats.probcut_cuts += 1;
                    return Ok(Some(if exact { alpha - (alpha & 1) } else { alpha }));
                }
            }
            return Ok(None);
        }
        // `shallow_depth >= 2` では 0-ply 静的評価に近い側（カット期待度が高い側）から先に検証し、
        // 逆側への無駄な浅い探索を省きます。
        let prefer_low = do_low && (!do_high || expected_shallow < 0.5 * (high + low));
        if prefer_low {
            let score = self.probcut_shallow(
                board,
                state,
                bound_lo,
                rule.shallow_depth,
                exact,
                strict_probcut,
            )?;
            if score <= bound_lo {
                self.stats.probcut_cuts += 1;
                return Ok(Some(if exact { alpha - (alpha & 1) } else { alpha }));
            }
            if do_high {
                let score = self.probcut_shallow(
                    board,
                    state,
                    bound_hi - 1,
                    rule.shallow_depth,
                    exact,
                    strict_probcut,
                )?;
                if score >= bound_hi {
                    self.stats.probcut_cuts += 1;
                    return Ok(Some(if exact { beta + (beta & 1) } else { beta }));
                }
            }
        } else {
            if do_high {
                let score = self.probcut_shallow(
                    board,
                    state,
                    bound_hi - 1,
                    rule.shallow_depth,
                    exact,
                    strict_probcut,
                )?;
                if score >= bound_hi {
                    self.stats.probcut_cuts += 1;
                    return Ok(Some(if exact { beta + (beta & 1) } else { beta }));
                }
            }
            if do_low {
                let score = self.probcut_shallow(
                    board,
                    state,
                    bound_lo,
                    rule.shallow_depth,
                    exact,
                    strict_probcut,
                )?;
                if score <= bound_lo {
                    self.stats.probcut_cuts += 1;
                    return Ok(Some(if exact { alpha - (alpha & 1) } else { alpha }));
                }
            }
        }
        Ok(None)
    }

    /// ProbCut 用の浅い探索です。
    /// 深さ 4 以上では Edax と同様に、中盤・終盤ともに 1 段限りの再帰中盤 ProbCut を許可します
    /// （単独選択探索時は常に 99% 信頼度で検証し、83%→95%→99% ステージ間で高信頼度な中盤 TT エントリも共有します）。
    fn probcut_shallow(
        &mut self,
        board: Board,
        state: &EvalState,
        alpha: i32,
        depth: u8,
        from_exact: bool,
        in_strict_probcut: bool,
    ) -> Result<i32, Aborted> {
        if depth == 1 {
            return self.ordering_search(board, state, alpha, alpha + 1, 1);
        }
        let (probcut, strict_probcut) = if depth < 4 || self.quality_override != 0 {
            (false, false)
        } else if self.runtime.exact_preparation {
            // 終盤準備パスでは終盤ノード直下の 1 段のみ外側の選択率で再帰 ProbCut を許可する。
            (from_exact, false)
        } else if !in_strict_probcut {
            // 通常の中盤・終盤探索では 1 段限り 99% 信頼度（strict_probcut）で再帰 ProbCut を許可する。
            (true, true)
        } else {
            (false, false)
        };
        let spec = SearchSpec {
            depth,
            exact: false,
            probcut,
            strict_probcut,
        };
        let prev_shallow = self.abdada.in_shallow;
        self.abdada.in_shallow = true;
        let res = self.nws_node(board, Some(state), alpha, spec, true);
        self.abdada.in_shallow = prev_shallow;
        res
    }
}
