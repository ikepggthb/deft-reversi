//! 中盤および終盤探索ノード向けのムーブオーダリング（有望そうな手から先に探索するための並び替えスコア算出）モジュールです。
//! Alpha-Beta 法では、良い手から先に調べるほど枝刈り（カット）が増えて探索が速くなります。
//!
//! ## 出典
//!
//! 着手順序の評価に使う探索の深さ・窓・重みは、[Egaroucid](https://github.com/Nyanyan/Egaroucid)（山名琢翔、GPL-3.0-or-later）の `move_ordering.hpp` の値を移植したものです。
//! - Null-Window 終盤オーダリングの重み設計は [Neural Reversi](https://github.com/natsutteatsuiyone/neural-reversi)（GPL-3.0-or-later）の `move_list/ordering.rs` に基づいています。
use super::endgame::endgame_ordering as fast_endgame_ordering;
use super::*;
use crate::board::CORNERS;
use std::mem::MaybeUninit;

/// 終盤完全読みで軽量オーダリング評価関数（`EndgameOrd16`）を適用する空きマス数の上限しきい値（未満で適用）。
///
/// 4 バケット Pairwise 2 層 `EndgameOrd16`（空き 7〜30 マス学習）を用いた 20 スレッド FFO 40–59 の計測で、
/// `19`（空き 18 マス以下）まで広げた条件がノード増を +1.0% に抑えつつ最速となり、
/// `20`（空き 19 マス以下）では FFO #55・#57 のノード数悪化が評価軽量化を上回ったため `19` を採用しています。
pub(super) const ORD16_EXACT_EMPTIES_THRESHOLD: u8 = 19;

/// 深さ 1 の浅い探索で有力なマス（隅→良辺→内周→C/X打ち）から順に調べるための静的ビットマスク列です。
const SHALLOW_MOVE_ORDER_MASKS: [u64; 10] = [
    0x8100_0000_0000_0081,
    0x2400_8100_0081_0024,
    0x0000_2400_0024_0000,
    0x1800_0081_8100_0018,
    0x0000_1824_2418_0000,
    0x0018_0042_4200_1800,
    0x0024_4200_0042_2400,
    0x4281_0000_0000_8142,
    0x0042_0000_0000_4200,
    0x0000_0018_1800_0000,
];

impl Context {
    /// 終盤完全読み・終盤選択探索向けのムーブオーダリングスコアを計算します（広域窓・PV ノード向け）。
    /// Null-Window ノードは [`narrow_endgame_ordering`](Self::narrow_endgame_ordering) を使います。
    pub(super) fn endgame_ordering(
        &mut self,
        parent: Position,
        child: Board,
        bit: u64,
        flips: u64,
        alpha: i32,
        beta: i32,
    ) -> Result<i32, Aborted> {
        let empties = parent.board.empty_count();
        if beta - alpha == 1 {
            return self.narrow_endgame_ordering(&parent.state, child, bit, flips, empties, alpha);
        }
        if (28..=31).contains(&empties) {
            return self.pv_endgame_ordering_unified(&parent.state, child, bit, flips, empties);
        }
        let selective = self.is_selective();
        let has_cal = !self.runtime.rules.is_empty();
        let depth = if empties >= 25 && selective && has_cal {
            (((empties / 3) & !1) | (empties & 1)).clamp(4, 12)
        } else {
            (empties >> 3).max(1)
        };
        let (low, high) = ((-beta - 8).max(-64), (-alpha + 12).min(64));
        let value_weight = 269 + 94 * i32::from(depth);
        let mobility_weight = 35;
        let presence = if depth > 2 && self.runtime.table.get(child).is_some() {
            1 << 15
        } else {
            0
        };
        let (value, moves) = if depth <= 1 {
            self.count_work(1)?;
            self.stats.evaluations += 1;
            let (raw, moves) =
                self.runtime
                    .model
                    .evaluate_raw_child(&parent.state, &child, bit, flips, true);
            (((raw + raw.signum() * 64) / 128).clamp(-64, 64), moves)
        } else {
            let state = parent.state.played(bit, flips);
            let value = if depth >= 5 && has_cal {
                self.ordering_mpc_search(child, state, low, high, depth - 1)?
            } else {
                self.ordering_search(child, &state, low, high, depth - 1)?
            };
            (value, child.get_moves())
        };
        let mobility = -2 * moves.count_ones() as i32 - (moves & CORNERS).count_ones() as i32;
        Ok(-value * value_weight + mobility * mobility_weight + presence)
    }

    /// 広域窓・PV ノード向け統合終盤オーダリング（1/128 石単位、NR7 `evaluate_moves::<PV>` 相当）。
    pub(super) fn pv_endgame_ordering_unified(
        &mut self,
        parent_state: &EvalState,
        child: Board,
        bit: u64,
        flips: u64,
        empties: u8,
    ) -> Result<i32, Aborted> {
        const MOBILITY_SELECTIVE: i32 = 160;
        const MOBILITY_EXACT_SEARCH: i32 = 320;
        const MOBILITY_EXACT_STATIC: i32 = 400;
        const POTENTIAL: i32 = 128;
        const CORNER: i32 = 128;
        let selective = self.is_selective();
        let d1_min = 20u8;
        let (value, moves) = if empties < d1_min {
            self.count_work(1)?;
            let ord_thr: u8 = if self.runtime.model.has_ord16() {
                ORD16_EXACT_EMPTIES_THRESHOLD
            } else {
                15
            };
            let use_pen = selective || empties >= ord_thr;
            self.stats.evaluations += 1;
            if !use_pen {
                self.runtime
                    .model
                    .evaluate_raw_child(parent_state, &child, bit, flips, false)
            } else {
                let (slot, cached) = self.end_cache.eval.probe(child, true);
                if let Some(raw) = cached {
                    (raw, child.get_moves())
                } else {
                    let (raw, moves) = self.runtime.model.evaluate_raw_child(
                        parent_state,
                        &child,
                        bit,
                        flips,
                        true,
                    );
                    self.end_cache.eval.store(slot, child, raw, true);
                    (raw, moves)
                }
            }
        } else {
            let moves = child.get_moves();
            let value =
                self.evaluate_depth1_from_parent(parent_state, child, bit, flips, moves, 65 * 128)?;
            (value, moves)
        };
        let mover = child.opponent_bits();
        let empty = !(mover | child.player_bits());
        let weighted = |m: u64| (m.count_ones() + (m & CORNERS).count_ones()) as i32;
        let mobility_scale = if selective {
            MOBILITY_SELECTIVE
        } else if empties < d1_min {
            MOBILITY_EXACT_STATIC
        } else {
            MOBILITY_EXACT_SEARCH
        };
        Ok(-value
            - weighted(moves) * mobility_scale
            - weighted(potential_moves(mover, empty)) * POTENTIAL
            + corner_stability(mover) * CORNER)
    }

    /// Null-Window ノードの終盤オーダリングスコアを 1/128 石単位で計算します。
    ///
    /// 子局面の評価値（丸める前の値）から、相手の隅重み付きモビリティ（1 手あたり 2 石）と
    /// 潜在モビリティ（1 マスあたり 1 石）を引き、着手側の隅の確定石（1 個あたり 1 石）を足します。
    /// 選択的終盤では 16〜26 空きで 1 手先・27 空き以上で 2 手先を用い、
    /// 完全読みではビットボード探索の高 NPS を維持するため 22〜28 空きで 1 手先・14 空きは線形のみとします。
    pub(super) fn narrow_endgame_ordering(
        &mut self,
        parent_state: &EvalState,
        child: Board,
        bit: u64,
        flips: u64,
        empties: u8,
        alpha: i32,
    ) -> Result<i32, Aborted> {
        const MOBILITY_SELECTIVE: i32 = 256;
        const MOBILITY_EXACT_SEARCH: i32 = 320;
        const MOBILITY_EXACT_STATIC: i32 = 400;
        const POTENTIAL: i32 = 128;
        const CORNER: i32 = 128;
        let selective = self.is_selective();
        let standalone_selective = selective && !self.runtime.exact_preparation;
        // 単独選択終盤（MPC）では Cut/All を問わず先頭手カットを引く価値が極めて高いため
        // 15 空きから段階的に深いオーダリングを前倒しします。完全読みは 20 空きから 1 手先を用います。
        let (d1_min, d1_max) = if standalone_selective {
            (15, 19)
        } else if selective {
            (16, 26)
        } else {
            (20, 31)
        };
        let tt_bonus = if empties > d1_max && self.runtime.table.get(child).is_some() {
            256
        } else {
            0
        };
        let (value, moves) = if empties < d1_min {
            self.count_work(1)?;
            let ord_thr: u8 = if self.runtime.model.has_ord16() {
                ORD16_EXACT_EMPTIES_THRESHOLD
            } else {
                15
            };
            let use_pen = selective || empties >= ord_thr;
            self.stats.evaluations += 1;
            if !use_pen {
                self.runtime
                    .model
                    .evaluate_raw_child(parent_state, &child, bit, flips, false)
            } else {
                let (slot, cached) = self.end_cache.eval.probe(child, true);
                if let Some(raw) = cached {
                    (raw, child.get_moves())
                } else {
                    let (raw, moves) = self.runtime.model.evaluate_raw_child(
                        parent_state,
                        &child,
                        bit,
                        flips,
                        true,
                    );
                    self.end_cache.eval.store(slot, child, raw, true);
                    (raw, moves)
                }
            }
        } else if empties <= d1_max {
            let moves = child.get_moves();
            let margin = if selective { 12 } else { 6 };
            let beta_raw = (-alpha + margin).clamp(-64, 64) * 128;
            let value =
                self.evaluate_depth1_from_parent(parent_state, child, bit, flips, moves, beta_raw)?;
            (value, moves)
        } else {
            let state = parent_state.played(bit, flips);
            let (low, high) = ((-alpha - 6).max(-64), (-alpha + 16).min(64));
            let value = if standalone_selective {
                if empties <= 24 {
                    self.ordering_search(child, &state, low, high, 2)?
                } else if empties <= 29 || self.runtime.rules.is_empty() {
                    self.ordering_search(child, &state, low, high, 3)?
                } else {
                    let ord_depth = if empties >= 36 { 6 } else { 4 };
                    self.ordering_mpc_search(child, state, low, high, ord_depth)?
                }
            } else if empties <= 31 {
                self.ordering_search(child, &state, low, high, 2)?
            } else if empties <= 35 || self.runtime.rules.is_empty() {
                self.ordering_search(child, &state, low, high, 3)?
            } else {
                let ord_depth = if empties >= 42 { 6 } else { 4 };
                self.ordering_mpc_search(child, state, low, high, ord_depth)?
            };
            (value * 128, child.get_moves())
        };
        let mover = child.opponent_bits();
        let empty = !(mover | child.player_bits());
        let weighted = |m: u64| (m.count_ones() + (m & CORNERS).count_ones()) as i32;
        let mobility_scale = if selective {
            MOBILITY_SELECTIVE
        } else if empties < d1_min {
            MOBILITY_EXACT_STATIC
        } else {
            MOBILITY_EXACT_SEARCH
        };
        let mut score = -value;
        let alpha_raw = alpha * 128;
        if score < alpha_raw {
            score -= (alpha_raw - score) * 2;
        }
        Ok(score
            - weighted(moves) * mobility_scale
            - weighted(potential_moves(mover, empty)) * POTENTIAL
            + corner_stability(mover) * CORNER
            + tt_bonus)
    }

    /// 親の `EvalState` から子局面の片側視点（`swapped` のみ）を差分計算し、1 手先ミニマックス評価を行います。
    #[inline(always)]
    fn evaluate_depth1_from_parent(
        &mut self,
        parent_state: &EvalState,
        child: Board,
        bit: u64,
        flips: u64,
        moves: u64,
        beta_raw: i32,
    ) -> Result<i32, Aborted> {
        if moves == 0 {
            let opp_moves = child.get_opponent_moves();
            if opp_moves == 0 {
                return Ok(child.final_score() * 128);
            }
            let passed_swapped = parent_state.played_current(bit, flips);
            return Ok(-self.evaluate_depth1_raw_swapped(
                child.board_after_pass(),
                &passed_swapped,
                opp_moves,
                65 * 128,
            )?);
        }
        let swapped = parent_state.played_swapped(bit, flips);
        self.evaluate_depth1_raw_swapped(child, &swapped, moves, beta_raw)
    }

    /// 1 手先までの丸めなしミニマックス評価値（1/128 石単位）を返します（終盤オーダリング用）。
    /// 隅を優先して調べ、`beta_raw` 以上の応手が見つかった時点で打ち切ります。
    fn evaluate_depth1_raw_swapped(
        &mut self,
        board: Board,
        swapped: &[u16; 64],
        moves: u64,
        beta_raw: i32,
    ) -> Result<i32, Aborted> {
        let opponent = board.opponent_bits();
        let flip_ctx = crate::board::flip::BoardFlipCtx::new(board.player_bits(), opponent);
        let mut best = -65 * 128;
        for &mask in &SHALLOW_MOVE_ORDER_MASKS {
            let mut group = moves & mask;
            while group != 0 {
                let sq = group.trailing_zeros() as usize;
                let bit = 1u64 << sq;
                group &= group - 1;
                let flips = flip_ctx.flip1(sq);
                if flips == opponent {
                    return Ok(64 * 128);
                }
                let child = board.after_known_move(bit, flips);
                self.enter()?;
                self.stats.evaluations += 1;
                let (slot, cached) = self.end_cache.eval.probe(child, true);
                let child_val = if let Some(raw) = cached {
                    raw
                } else {
                    let (raw, child_moves) = self
                        .runtime
                        .model
                        .evaluate_raw_from_swapped(swapped, &child, bit, flips, true);
                    let val = if child_moves == 0 && child.get_opponent_moves() == 0 {
                        child.final_score() * 128
                    } else {
                        raw
                    };
                    self.end_cache.eval.store(slot, child, val, true);
                    val
                };
                let score = -child_val;
                if score > best {
                    best = score;
                    if best >= beta_raw {
                        return Ok(best);
                    }
                }
            }
        }
        Ok(best)
    }

    /// 中盤探索および終盤準備イテレーション向けのムーブオーダリングスコアを計算します。
    pub(super) fn midgame_ordering(
        &mut self,
        parent_state: &EvalState,
        child: Board,
        bit: u64,
        flips: u64,
        alpha: i32,
        depth: u8,
    ) -> Result<i32, Aborted> {
        let ordering_depth = match depth {
            0..=4 => 0,
            5..=14 => 1,
            15..=23 => 2,
            _ => 5,
        };
        let (raw_value, legal) = if ordering_depth <= 1 {
            self.count_work(1)?;
            self.stats.evaluations += 1;
            let (slot, cached) = self.end_cache.eval.probe(child, true);
            if let Some(raw) = cached {
                (raw, child.get_moves())
            } else {
                let (raw, legal) =
                    self.runtime
                        .model
                        .evaluate_raw_child(parent_state, &child, bit, flips, true);
                self.end_cache.eval.store(slot, child, raw, true);
                (raw, legal)
            }
        } else {
            let state = parent_state.played(bit, flips);
            let (low, high) = ((-alpha - 6).max(-64), (-alpha + 16).min(64));
            let value = if ordering_depth >= 5 && !self.runtime.rules.is_empty() {
                self.ordering_mpc_search(child, state, low, high, ordering_depth - 1)?
            } else {
                self.ordering_search(child, &state, low, high, ordering_depth - 1)?
            };
            (value * 128, child.get_moves())
        };
        Ok(-raw_value
            - (2 * legal.count_ones() as i32 + (legal & CORNERS).count_ones() as i32) * 128)
    }

    /// ムーブオーダリング専用の 83% MPC＋共有 TT 探索です（本探索エントリ非上書き・並列分割なし）。
    fn ordering_mpc_search(
        &mut self,
        board: Board,
        state: EvalState,
        alpha: i32,
        beta: i32,
        depth: u8,
    ) -> Result<i32, Aborted> {
        if self.runtime.rules.is_empty() || depth < 4 {
            return self.ordering_search(board, &state, alpha, beta, depth);
        }
        let prev = self.quality_override;
        self.quality_override = Selectivity::Percent83.quality();
        let res = self.node(
            Position { board, state },
            alpha,
            beta,
            SearchSpec {
                depth,
                exact: false,
                probcut: true,
                strict_probcut: false,
            },
        );
        self.quality_override = prev;
        res.map(|line| line.score)
    }

    /// `depth == 1` の ProbCut 検証を実行しつつ、評価した各合法手の 1/128 石スコアを `hints` へ記録します。
    pub(super) fn ordering_search_d1_hints(
        &mut self,
        board: Board,
        state: &EvalState,
        moves: u64,
        mut alpha: i32,
        beta: i32,
        hints: &mut super::endgame::E12EvalHints,
    ) -> Result<i32, Aborted> {
        self.enter()?;
        let mut best = -65;
        let opponent = board.opponent_bits();
        let flip_ctx = crate::board::flip::BoardFlipCtx::new(board.player_bits(), opponent);
        let record = !hints.complete;
        if record {
            hints.len = 0;
        }
        for &mask in &SHALLOW_MOVE_ORDER_MASKS {
            let mut group = moves & mask;
            while group != 0 {
                let sq = group.trailing_zeros() as usize;
                let bit = 1u64 << sq;
                group &= group - 1;
                let flips = flip_ctx.flip1(sq);
                if flips == opponent {
                    return Ok(64);
                }
                let child = board.after_known_move(bit, flips);
                self.enter()?;
                self.stats.evaluations += 1;
                let (slot, cached) = self.end_cache.eval.probe(child, true);
                // 終局局面も `final_score() * 128` として格納し、`EvalCache` ヒット時の
                // 不要な `child.get_moves()` 再計算を排除します（`evaluate_depth1_raw_swapped` と一貫）。
                let val = if let Some(raw) = cached {
                    raw
                } else {
                    let (raw, child_moves) = self
                        .runtime
                        .model
                        .evaluate_raw_child(state, &child, bit, flips, true);
                    let val = if child_moves == 0 && child.get_opponent_moves() == 0 {
                        child.final_score() * 128
                    } else {
                        raw
                    };
                    self.end_cache.eval.store(slot, child, val, true);
                    val
                };
                let child_val = ((val + val.signum() * 64) / 128).clamp(-64, 64);
                let raw_player = (-val).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                if record {
                    hints.push(sq as u8, raw_player);
                }
                let score = -child_val;
                best = best.max(score);
                if score >= beta {
                    return Ok(best);
                }
                alpha = alpha.max(score);
            }
        }
        if record {
            hints.complete = true;
        }
        Ok(best)
    }

    /// 静的評価（`EvalCache` 経由）で `[alpha, beta]` 窓の外側 `margin` 石以上にある場合に即座に枝刈りします。
    /// 呼び出し元で `moves != 0`（非終局）を保証してから呼びます。
    #[inline]
    pub(super) fn try_static_futility(
        &mut self,
        board: Board,
        state: &EvalState,
        moves: u64,
        alpha: i32,
        beta: i32,
        margin: i32,
    ) -> Option<i32> {
        let (slot, cached) = self.end_cache.eval.probe(board, true);
        let raw = if let Some(r) = cached {
            r
        } else {
            self.stats.evaluations += 1;
            let val = self.runtime.model.evaluate_raw_indices_with_moves(
                &board,
                state.current_indices(),
                moves,
                true,
            );
            self.end_cache.eval.store(slot, board, val, true);
            val
        };
        let eval = ((raw + raw.signum() * 64) / 128).clamp(-64, 64);
        if eval >= beta + margin {
            Some(beta)
        } else if eval <= alpha - margin {
            Some(alpha)
        } else {
            None
        }
    }

    /// オーダリング専用の軽量な Alpha-Beta 探索です（置換表への書き込みや ProbCut 枝刈りを行いません）。
    /// `depth == 1` では子局面の片側視点（`played_current`）だけを更新して再帰と両視点更新を省略します。
    pub(super) fn ordering_search(
        &mut self,
        board: Board,
        state: &EvalState,
        alpha: i32,
        beta: i32,
        depth: u8,
    ) -> Result<i32, Aborted> {
        self.ordering_search_ex(board, state, alpha, beta, depth, 0)
    }

    /// `depth == 2` の選択的中盤葉近傍向けに静的 Futility マージン（`futility_d2`、0 で無効）を
    /// 指定できる [`ordering_search`](Self::ordering_search) の内部実装です。
    pub(super) fn ordering_search_ex(
        &mut self,
        board: Board,
        state: &EvalState,
        mut alpha: i32,
        mut beta: i32,
        depth: u8,
        futility_d2: i32,
    ) -> Result<i32, Aborted> {
        self.enter()?;
        if depth == 0 {
            let (value, moves) = self.evaluate_and_moves(board, state);
            if moves == 0 && board.get_opponent_moves() == 0 {
                return Ok(board.final_score());
            }
            return Ok(value);
        }
        let moves = board.get_moves();
        if moves == 0 {
            if board.get_opponent_moves() == 0 {
                return Ok(board.final_score());
            }
            let passed = state.passed();
            return self
                .ordering_search_ex(
                    board.board_after_pass(),
                    &passed,
                    -beta,
                    -alpha,
                    depth,
                    futility_d2,
                )
                .map(|value| -value);
        }
        let mut best = -65;
        let opponent = board.opponent_bits();
        let flip_ctx = crate::board::flip::BoardFlipCtx::new(board.player_bits(), opponent);
        if depth == 1 {
            for &mask in &SHALLOW_MOVE_ORDER_MASKS {
                let mut group = moves & mask;
                while group != 0 {
                    let sq = group.trailing_zeros() as usize;
                    let bit = 1u64 << sq;
                    group &= group - 1;
                    let flips = flip_ctx.flip1(sq);
                    if flips == opponent {
                        return Ok(64);
                    }
                    let child = board.after_known_move(bit, flips);
                    self.enter()?;
                    self.stats.evaluations += 1;
                    let (slot, cached) = self.end_cache.eval.probe(child, true);
                    // 終局スコアを `EvalCache` へ直接格納し、キャッシュヒット時の終局判定再計算を省きます。
                    let val = if let Some(raw) = cached {
                        raw
                    } else {
                        let indices = state.played_current(bit, flips);
                        let (raw, child_moves) = self
                            .runtime
                            .model
                            .evaluate_raw_indices_and_moves(&child, &indices, true);
                        let val = if child_moves == 0 && child.get_opponent_moves() == 0 {
                            child.final_score() * 128
                        } else {
                            raw
                        };
                        self.end_cache.eval.store(slot, child, val, true);
                        val
                    };
                    let child_val = ((val + val.signum() * 64) / 128).clamp(-64, 64);
                    let score = -child_val;
                    best = best.max(score);
                    if score >= beta {
                        return Ok(best);
                    }
                    alpha = alpha.max(score);
                }
            }
            return Ok(best);
        }
        let orig_alpha = alpha;
        let orig_beta = beta;
        let mut known_lower = -64;
        let (mid_slot, mid_bounds, mid_best) = self.end_cache.mid.probe(board, depth);
        if let Some((lower, upper)) = mid_bounds {
            if upper <= alpha {
                return Ok(upper);
            }
            if lower >= beta || lower == upper {
                return Ok(lower);
            }
            alpha = alpha.max(lower);
            beta = beta.min(upper);
            known_lower = lower;
        }
        // `MidCache` ミス時のみ `depth == 2` の静的 Futility を判定し、
        // 枝刈りした近似境界は `MidCache` へ書き込まないようにします。
        if depth == 2
            && futility_d2 > 0
            && let Some(cut) =
                self.try_static_futility(board, state, moves, alpha, beta, futility_d2)
        {
            return Ok(cut);
        }
        if moves.is_power_of_two() {
            let sq = moves.trailing_zeros() as usize;
            let bit = moves;
            let flips = flip_ctx.flip1(sq);
            let score = if flips == opponent {
                64
            } else {
                let child_board = board.after_known_move(bit, flips);
                let child_state = state.played(bit, flips);
                -self.ordering_search_ex(child_board, &child_state, -beta, -alpha, depth - 1, 0)?
            };
            let final_score = score.max(known_lower);
            self.end_cache.mid.store(
                mid_slot,
                board,
                depth,
                final_score,
                orig_alpha,
                orig_beta,
                sq as u8,
            );
            return Ok(final_score);
        }
        let mut best_sq = 64u8;
        let mut rem_moves = moves;
        if mid_best < 64 {
            let bit = 1u64 << mid_best;
            if (rem_moves & bit) != 0 {
                rem_moves &= !bit;
                let flips = flip_ctx.flip1(usize::from(mid_best));
                if flips == opponent {
                    self.end_cache
                        .mid
                        .store(mid_slot, board, depth, 64, orig_alpha, orig_beta, mid_best);
                    return Ok(64);
                }
                let child_board = board.after_known_move(bit, flips);
                let child_state = state.played(bit, flips);
                let score = -self.ordering_search_ex(
                    child_board,
                    &child_state,
                    -beta,
                    -alpha,
                    depth - 1,
                    0,
                )?;
                best = score;
                best_sq = mid_best;
                if score >= beta {
                    let final_score = best.max(known_lower);
                    self.end_cache.mid.store(
                        mid_slot,
                        board,
                        depth,
                        final_score,
                        orig_alpha,
                        orig_beta,
                        best_sq,
                    );
                    return Ok(final_score);
                }
                alpha = alpha.max(score);
            }
        }
        #[derive(Clone, Copy)]
        struct ShallowCand {
            sq: u8,
            bit: u64,
            flips: u64,
            child: Board,
            ordering: i32,
        }
        let hist_side = usize::from(board.empty_count() & 1);
        let mut cands = [const { MaybeUninit::<ShallowCand>::uninit() }; 64];
        let mut count = 0usize;
        while rem_moves != 0 {
            let sq = rem_moves.trailing_zeros() as usize;
            let bit = 1u64 << sq;
            rem_moves &= rem_moves - 1;
            let flips = flip_ctx.flip1(sq);
            if flips == opponent {
                self.end_cache
                    .mid
                    .store(mid_slot, board, depth, 64, orig_alpha, orig_beta, sq as u8);
                return Ok(64);
            }
            let child = board.after_known_move(bit, flips);
            let ordering = fast_endgame_ordering(child, child.get_moves(), bit, 0)
                + self.end_cache.history_score(hist_side, sq as u8);
            // SAFETY: 合法手数は最大 64 です。
            unsafe {
                cands.get_unchecked_mut(count).write(ShallowCand {
                    sq: sq as u8,
                    bit,
                    flips,
                    child,
                    ordering,
                });
            }
            count += 1;
        }
        // SAFETY: `0..count` はすべて初期化済みです。
        let cands = unsafe {
            std::slice::from_raw_parts_mut(cands.as_mut_ptr() as *mut ShallowCand, count)
        };
        for i in 0..count {
            if count - i > 1 {
                let mut best_idx = i;
                let mut best_ord = cands[i].ordering;
                for (j, cand) in cands.iter().enumerate().skip(i + 1) {
                    if cand.ordering > best_ord {
                        best_ord = cand.ordering;
                        best_idx = j;
                    }
                }
                cands.swap(i, best_idx);
            }
            let m = cands[i];
            let child_state = state.played(m.bit, m.flips);
            let score =
                -self.ordering_search_ex(m.child, &child_state, -beta, -alpha, depth - 1, 0)?;
            if score > best {
                best = score;
                best_sq = m.sq;
                if score >= beta {
                    self.end_cache.record_cutoff(
                        hist_side,
                        m.sq,
                        i32::from(depth) * 16,
                        cands[..i].iter().map(|c| c.sq),
                    );
                    let final_score = best.max(known_lower);
                    self.end_cache.mid.store(
                        mid_slot,
                        board,
                        depth,
                        final_score,
                        orig_alpha,
                        orig_beta,
                        best_sq,
                    );
                    return Ok(final_score);
                }
                alpha = alpha.max(score);
            }
        }
        let final_score = best.max(known_lower);
        let store_sq = if final_score > orig_alpha {
            best_sq
        } else {
            64
        };
        self.end_cache.mid.store(
            mid_slot,
            board,
            depth,
            final_score,
            orig_alpha,
            orig_beta,
            store_sq,
        );
        Ok(final_score)
    }
}

/// 相手石（`opponent`）に隣接する空きマス、つまり潜在的な着手候補です。
#[inline(always)]
fn potential_moves(opponent: u64, empty: u64) -> u64 {
    let horizontal = opponent & 0x7e7e7e7e7e7e7e7e;
    let vertical = opponent & 0x00ffffffffffff00;
    let diagonal = opponent & 0x007e7e7e7e7e7e00;
    ((horizontal << 1)
        | (horizontal >> 1)
        | (vertical << 8)
        | (vertical >> 8)
        | (diagonal << 7)
        | (diagonal >> 7)
        | (diagonal << 9)
        | (diagonal >> 9))
        & empty
}

/// 隅の石と、自分の隅に隣接する辺上の石の数です（Edax の `get_corner_stability` と同じ数え方）。
#[inline(always)]
fn corner_stability(discs: u64) -> i32 {
    let stable = discs
        & (((discs & 0x0100000000000001) << 1)
            | ((discs & 0x8000000000000080) >> 1)
            | ((discs & 0x0000000000000081) << 8)
            | ((discs & 0x8100000000000000) >> 8)
            | CORNERS);
    stable.count_ones() as i32
}

#[cfg(test)]
mod tests {
    use super::super::session::test_context;
    use super::*;

    #[test]
    fn static_ordering_preserves_visits_and_hard_budget() {
        let board = Board::new();
        let bit = board.get_moves() & board.get_moves().wrapping_neg();
        let flips = board.flip_mask(bit);
        let child = board.after_known_move(bit, flips);
        let state = EvalState::from_board(board);
        for depth in [4u8, 7u8] {
            let mut context = test_context();
            context
                .midgame_ordering(&state, child, bit, flips, 0, depth)
                .unwrap();
            assert_eq!(context.stats.nodes, 1);
            assert_eq!(context.stats.evaluations, 1);

            let mut limited = test_context();
            Arc::get_mut(&mut limited.runtime)
                .unwrap()
                .control
                .node_limit = Some(0);
            limited.node_limited = true;
            let result = limited.midgame_ordering(&state, child, bit, flips, 0, depth);
            assert!(result.is_err());
            assert_eq!(limited.stats.nodes, 0);
            assert_eq!(limited.stats.evaluations, 0);
        }
    }
}
