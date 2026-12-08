//! 中盤および終盤探索ノード向けのムーブオーダリング（有望そうな手から先に探索するための並び替えスコア算出）モジュールです。
//! Alpha-Beta 法では、良い手から先に調べるほど枝刈り（カット）が増えて探索が速くなります。
//!
//! ## 出典
//!
//! 着手順序の評価に使う探索の深さ・窓・重みは、[Egaroucid](https://github.com/Nyanyan/Egaroucid)（山名琢翔、GPL-3.0-or-later）の `move_ordering.hpp` の値を移植したものです。
//! - Null-Window 終盤オーダリングの重み設計は [Neural Reversi](https://github.com/natsutteatsuiyone/neural-reversi)（GPL-3.0-or-later）の `move_list/ordering.rs` に基づいています。
use super::*;
use crate::board::CORNERS;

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
        let depth = (empties >> 3).max(1);
        let (low, high) = ((-beta - 8).max(-64), (-alpha + 12).min(64));
        let value_weight = 269 + 94 * i32::from(depth);
        let mobility_weight = 35;
        let (value, moves) = if depth <= 1 {
            if depth == 1 {
                // depth == 0 の `ordering_search` と同様のノード訪問カウントとノード上限チェックを保ちます。
                self.enter()?;
            }
            let indices = parent.state.played_current(bit, flips);
            self.stats.evaluations += 1;
            let (raw, moves) = self
                .runtime
                .model
                .evaluate_raw_indices_and_moves(&child, &indices, true);
            (((raw + raw.signum() * 64) / 128).clamp(-64, 64), moves)
        } else {
            let state = parent.state.played(bit, flips);
            let value = self.ordering_search(child, &state, low, high, depth - 1)?;
            (value, child.get_moves())
        };
        let mobility = -2 * moves.count_ones() as i32 - (moves & CORNERS).count_ones() as i32;
        let presence = if depth > 2 && self.runtime.table.get(child).is_some() {
            1 << 15
        } else {
            0
        };
        Ok(-value * value_weight + mobility * mobility_weight + presence)
    }

    /// Null-Window ノードの終盤オーダリングスコアを 1/128 石単位で計算します。
    ///
    /// 子局面の評価値（丸める前の値）から、相手の隅重み付きモビリティ（1 手あたり 2 石）と
    /// 潜在モビリティ（1 マスあたり 1 石）を引き、着手側の隅の確定石（1 個あたり 1 石）を足します。
    /// 空き 14 マス以下では評価回数が多いため、補助ニューラルネット（PEN）を省いて評価コストを下げます。
    pub(super) fn narrow_endgame_ordering(
        &mut self,
        parent_state: &EvalState,
        child: Board,
        bit: u64,
        flips: u64,
        empties: u8,
        alpha: i32,
    ) -> Result<i32, Aborted> {
        const MOBILITY: i32 = 256;
        const POTENTIAL: i32 = 128;
        const CORNER: i32 = 128;
        let (value, moves) = if empties < 22 {
            let use_pen = empties >= 15;
            self.stats.evaluations += 1;
            let (slot, cached) = self.end_cache.eval.probe(child, use_pen);
            if let Some(raw) = cached {
                (raw, child.get_moves())
            } else {
                let indices = parent_state.played_current(bit, flips);
                let (raw, moves) = self
                    .runtime
                    .model
                    .evaluate_raw_indices_and_moves(&child, &indices, use_pen);
                self.end_cache.eval.store(slot, child, raw, use_pen);
                (raw, moves)
            }
        } else if empties <= 28 {
            let state = parent_state.played(bit, flips);
            let moves = child.get_moves();
            let beta_raw = (-alpha + 12).clamp(-64, 64) * 128;
            let value = self.evaluate_depth1_raw(child, &state, moves, beta_raw)?;
            (value, moves)
        } else {
            let state = parent_state.played(bit, flips);
            let (low, high) = ((-alpha - 6).max(-64), (-alpha + 16).min(64));
            let value = self.ordering_search(child, &state, low, high, 2)?;
            (value * 128, child.get_moves())
        };
        let mover = child.opponent_bits();
        let empty = !(mover | child.player_bits());
        let weighted = |m: u64| (m.count_ones() + (m & CORNERS).count_ones()) as i32;
        Ok(-value
            - weighted(moves) * MOBILITY
            - weighted(potential_moves(mover, empty)) * POTENTIAL
            + corner_stability(mover) * CORNER)
    }

    /// 1 手先までの丸めなしミニマックス評価値（1/128 石単位）を返します（終盤オーダリング用）。
    /// 隅を優先して調べ、`beta_raw` 以上の応手が見つかった時点で打ち切ります。
    fn evaluate_depth1_raw(
        &mut self,
        board: Board,
        state: &EvalState,
        moves: u64,
        beta_raw: i32,
    ) -> Result<i32, Aborted> {
        if moves == 0 {
            let opp_moves = board.get_opponent_moves();
            if opp_moves == 0 {
                return Ok(board.final_score() * 128);
            }
            let passed = state.passed();
            return Ok(-self.evaluate_depth1_raw(
                board.board_after_pass(),
                &passed,
                opp_moves,
                65 * 128,
            )?);
        }
        let opponent = board.opponent_bits();
        let flip_ctx = crate::board::flip::BoardFlipCtx::new(board.player_bits(), opponent);
        let mut best = -65 * 128;
        for mut group in [moves & CORNERS, moves & !CORNERS] {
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
            _ => 3,
        };
        let (value, legal) = if ordering_depth <= 1 {
            if ordering_depth == 1 {
                self.enter()?;
            }
            self.stats.evaluations += 1;
            let (slot, cached) = self.end_cache.eval.probe(child, true);
            let (raw, legal) = if let Some(raw) = cached {
                (raw, child.get_moves())
            } else {
                let indices = parent_state.played_current(bit, flips);
                let (raw, legal) = self
                    .runtime
                    .model
                    .evaluate_raw_indices_and_moves(&child, &indices, true);
                self.end_cache.eval.store(slot, child, raw, true);
                (raw, legal)
            };
            (((raw + raw.signum() * 64) / 128).clamp(-64, 64), legal)
        } else {
            let state = parent_state.played(bit, flips);
            let value = self.ordering_search(
                child,
                &state,
                (-alpha - 6).max(-64),
                (-alpha + 16).min(64),
                ordering_depth - 1,
            )?;
            (value, child.get_moves())
        };
        Ok(-value - 2 * legal.count_ones() as i32 - (legal & CORNERS).count_ones() as i32)
    }

    /// オーダリング専用の軽量な Alpha-Beta 探索です（置換表への書き込みや ProbCut 枝刈りを行いません）。
    /// `depth == 1` では子局面の片側視点（`played_current`）だけを更新して再帰と両視点更新を省略します。
    pub(super) fn ordering_search(
        &mut self,
        board: Board,
        state: &EvalState,
        mut alpha: i32,
        beta: i32,
        depth: u8,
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
                .ordering_search(board.board_after_pass(), &passed, -beta, -alpha, depth)
                .map(|value| -value);
        }
        let mut best = -65;
        let opponent = board.opponent_bits();
        let flip_ctx = crate::board::flip::BoardFlipCtx::new(board.player_bits(), opponent);
        if depth == 1 {
            for mut group in [moves & CORNERS, moves & !CORNERS] {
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
                    let (raw, child_moves) = if let Some(raw) = cached {
                        (raw, child.get_moves())
                    } else {
                        let indices = state.played_current(bit, flips);
                        let (raw, child_moves) = self
                            .runtime
                            .model
                            .evaluate_raw_indices_and_moves(&child, &indices, true);
                        self.end_cache.eval.store(slot, child, raw, true);
                        (raw, child_moves)
                    };
                    let child_val = if child_moves == 0 && child.get_opponent_moves() == 0 {
                        child.final_score()
                    } else {
                        ((raw + raw.signum() * 64) / 128).clamp(-64, 64)
                    };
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
        for mut group in [moves & CORNERS, moves & !CORNERS] {
            while group != 0 {
                let sq = group.trailing_zeros() as usize;
                let bit = 1u64 << sq;
                group &= group - 1;
                let flips = flip_ctx.flip1(sq);
                if flips == opponent {
                    return Ok(64);
                }
                let child_board = board.after_known_move(bit, flips);
                let child_state = state.played(bit, flips);
                let score =
                    -self.ordering_search(child_board, &child_state, -beta, -alpha, depth - 1)?;
                best = best.max(score);
                if score >= beta {
                    return Ok(best);
                }
                alpha = alpha.max(score);
            }
        }
        Ok(best)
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
        for (depth, visits) in [(4, 0), (7, 1)] {
            let mut context = test_context();
            context
                .midgame_ordering(&state, child, bit, flips, 0, depth)
                .unwrap();
            assert_eq!(context.stats.nodes, visits);
            assert_eq!(context.stats.evaluations, 1);

            let mut limited = test_context();
            Arc::get_mut(&mut limited.runtime)
                .unwrap()
                .control
                .node_limit = Some(0);
            limited.node_limited = true;
            let result = limited.midgame_ordering(&state, child, bit, flips, 0, depth);
            assert_eq!(result.is_err(), visits != 0);
            assert_eq!(limited.stats.nodes, 0);
            assert_eq!(limited.stats.evaluations, u64::from(visits == 0));
        }
    }
}
