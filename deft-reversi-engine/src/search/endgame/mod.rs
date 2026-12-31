//! 終盤完全読みおよび終盤ローカル探索のディスパッチャ（振り分け役）です。
//!
//! 終盤の残り空きマス数が少なくなると、汎用探索木と共有置換表のオーバーヘッドが大きくなるため、
//! 空きマス数に応じて 4 マス以下（`last_four` / `small`）・5〜6 マス（`shallow`）・7〜15 マス（`ordered`）の
//! 専用カーネルへ振り分けます。
//! スレッドローカルキャッシュ（`local_tt`）は厳密な完全読みの上下界のみを保持します。
#[cfg(feature = "endgame-pattern-ordering")]
use super::EvalState;
use super::{Aborted, Action, Board, Context, Line, Square};
mod last_four;
mod local_tt;
mod ordered;
pub(super) mod parity;
mod shallow;
mod small;
pub(in crate::search) use local_tt::board_hash;
pub(super) use local_tt::{EndgameCache, new_cache_epoch, new_history_epoch};
pub(in crate::search) use ordered::E12EvalHints;
pub(super) use ordered::endgame_ordering;
#[cfg(not(feature = "endgame-pattern-ordering"))]
pub(in crate::search) use ordered::{
    AbdadaStop, FastStop, NeverStop, endgame_ordering_sq, is_aborted_score, ordered_fast,
    ordered_fast_boundary,
};
use parity::{Empties, odd_quadrants, odd_regions, sort_last4};
#[cfg(not(feature = "endgame-pattern-ordering"))]
pub(in crate::search) use shallow::isolated_empties;

/// 浅い専用カーネル（5〜6 マス）の上限空きマス数です。
pub(in crate::search) const TAIL_EMPTIES: u8 = 6;
/// スレッドローカル終盤ソルバが通常担当する最大空きマス数です（選択探索や浅いルートでの基準値）。
pub(in crate::search) const LOCAL_END_MAX: u8 = 12;
/// 深い完全読みルートで動的に拡大するスレッドローカル終盤ソルバの最大空きマス数です。
pub(in crate::search) const MAX_LOCAL_END: u8 = 15;
/// 選択的終盤探索（MPC）が終盤 ProbCut を試行する最小空きマス数です。
pub(in crate::search) const PROBCUT_MIN_EMPTIES: u8 = 12;
/// 完全読み直前の選択的準備ステージでは空き 13 マス以下で終盤 ProbCut を打ち切ります。
/// これにより 13 マス以下を高速な専用パス（`nws_13_exact` / ローカル終盤キャッシュ）で完全読み扱いとし、
/// 最終完全読みステージへそのまま持ち越せます。
pub(in crate::search) const EXACT_PREPARATION_PROBCUT_MIN: u8 = 14;

impl Context {
    /// PV（最善応手手順）の取得を伴う終盤末尾探索のエントリポイントです（全幅ウィンドウやルート付近で使います）。
    pub(super) fn tail_entered(
        &mut self,
        board: Board,
        mut alpha: i32,
        beta: i32,
    ) -> Result<Line, Aborted> {
        if beta - alpha == 1 {
            return self.tail_score_entered(board, alpha, beta).map(Line::leaf);
        }
        let mut moves = board.get_moves();
        if moves == 0 {
            if board.get_opponent_moves() == 0 {
                self.stats.leaves += 1;
                return Ok(Line::leaf(board.final_score()));
            }
            self.enter()?;
            let child = self.tail_entered(board.board_after_pass(), -beta, -alpha)?;
            return Ok(Line::prepend(Action::Pass, &child));
        }
        if board.empty_count() == 1 {
            self.stats.leaves += 1;
            let bit = moves.isolate_lowest_one();
            let flips = board.flip_mask(bit);
            let mut line = Line::leaf(
                2 * (board.player_bits().count_ones() + flips.count_ones() + 1) as i32 - 64,
            );
            line.actions[0] = Some(Action::Place(Square::lowest(bit)));
            line.len = 1;
            return Ok(line);
        }
        let mut preferred = moves & odd_regions(board);
        let mut best = Line::leaf(-65);
        while moves != 0 {
            let options = if preferred != 0 { preferred } else { moves };
            let bit = options.isolate_lowest_one();
            preferred &= !bit;
            moves &= !bit;
            let child_board = board.after_known_move(bit, board.flip_mask(bit));
            self.enter()?;
            let child = self.tail_entered(child_board, -beta, -alpha)?;
            if -child.score > best.score {
                best = Line::prepend(Action::Place(Square::lowest(bit)), &child);
            }
            alpha = alpha.max(best.score);
            if alpha >= beta {
                self.stats.beta_cuts += 1;
                break;
            }
        }
        Ok(best)
    }

    /// 空き 12 マスの選択的探索で `d=1` ProbCut 評価ヒントを引き継いで完全読みを実行します。
    #[cfg_attr(feature = "endgame-pattern-ordering", allow(unused_variables))]
    pub(super) fn tail_score_entered_with_moves_and_hints(
        &mut self,
        board: Board,
        alpha: i32,
        beta: i32,
        moves: u64,
        hints: &ordered::E12EvalHints,
    ) -> Result<(i32, u64), Aborted> {
        debug_assert_eq!(beta, alpha + 1);
        #[cfg(not(feature = "endgame-pattern-ordering"))]
        if !self.node_limited && hints.complete && hints.len > 0 {
            let empty = !(board.player_bits() | board.opponent_bits());
            let count = empty.count_ones() as u8;
            if count == LOCAL_END_MAX {
                self.end_cache.prepare(self.runtime.cache_threads);
                let empties = Empties::from_mask(empty);
                let mut nodes = 0u64;
                let score = if self.abdada.active {
                    let stop = ordered::AbdadaStop {
                        reason: &self.runtime.control.reason,
                        epoch: self.abdada.epoch_ref(),
                        bound: self.abdada.bound_epoch,
                    };
                    ordered::ordered_fast_with_hints(
                        board,
                        alpha,
                        moves,
                        empties,
                        hints,
                        &mut self.end_cache,
                        &mut nodes,
                        &stop,
                    )
                } else {
                    ordered::ordered_fast_with_hints(
                        board,
                        alpha,
                        moves,
                        empties,
                        hints,
                        &mut self.end_cache,
                        &mut nodes,
                        &ordered::NeverStop,
                    )
                };
                let prev_bucket = self.stats.nodes >> 8;
                self.stats.nodes += nodes;
                if ordered::is_aborted_score(score)
                    || self.abdada_aborted()
                    || ((self.stats.nodes >> 8) != prev_bucket && self.aborted())
                {
                    return Err(Aborted);
                }
                return Ok((score, nodes));
            }
        }
        self.tail_score_entered_with_moves(board, alpha, beta, moves)
    }

    /// 既に計算済みの合法手 `moves` を受け取って空き 12 マス以下の Null-Window 終盤探索を実行し、
    /// `(スコア, サブツリー訪問ノード数)` を返します。
    #[cfg_attr(feature = "endgame-pattern-ordering", allow(unused_variables))]
    pub(super) fn tail_score_entered_with_moves(
        &mut self,
        board: Board,
        alpha: i32,
        beta: i32,
        moves: u64,
    ) -> Result<(i32, u64), Aborted> {
        debug_assert_eq!(beta, alpha + 1);
        let before = self.stats.nodes;
        #[cfg(not(feature = "endgame-pattern-ordering"))]
        if !self.node_limited {
            let empty = !(board.player_bits() | board.opponent_bits());
            let count = empty.count_ones() as u8;
            if count >= 7 {
                self.end_cache.prepare(self.runtime.cache_threads);
                let empties = Empties::from_mask(empty);
                let mut nodes = 0u64;
                let score = if self.abdada.active && count >= LOCAL_END_MAX {
                    let stop = ordered::AbdadaStop {
                        reason: &self.runtime.control.reason,
                        epoch: self.abdada.epoch_ref(),
                        bound: self.abdada.bound_epoch,
                    };
                    ordered::ordered_fast_stop(
                        board,
                        alpha,
                        moves,
                        empties,
                        &mut self.end_cache,
                        &mut nodes,
                        &stop,
                    )
                } else {
                    ordered::ordered_fast(
                        board,
                        alpha,
                        moves,
                        empties,
                        &mut self.end_cache,
                        &mut nodes,
                    )
                };
                let prev_bucket = self.stats.nodes >> 8;
                self.stats.nodes += nodes;
                if ordered::is_aborted_score(score)
                    || self.abdada_aborted()
                    || ((self.stats.nodes >> 8) != prev_bucket && self.aborted())
                {
                    return Err(Aborted);
                }
                return Ok((score, nodes));
            }
        }
        let score = self.tail_score_entered(board, alpha, beta)?;
        Ok((score, self.stats.nodes.saturating_sub(before)))
    }

    /// スコアだけを返す Null-Window 終盤探索のエントリポイントです（呼び出し元で既に `enter()` 済み）。
    ///
    /// 厳密完全読み（ProbCut なし）の局面でのみ呼び出す前提で、
    /// 空き 4〜12 マスの結果をスレッドローカルキャッシュ（Deep / Shallow）へ格納します。
    pub(super) fn tail_score_entered(
        &mut self,
        board: Board,
        alpha: i32,
        beta: i32,
    ) -> Result<i32, Aborted> {
        debug_assert_eq!(beta, alpha + 1);
        let empty = !(board.player_bits() | board.opponent_bits());
        let count = empty.count_ones() as u8;
        if count <= 3 {
            return self.small_score(
                small::SmallPosition {
                    board,
                    empty,
                    odd: odd_quadrants(empty),
                    count,
                },
                alpha,
                beta,
                false,
            );
        }
        debug_assert!(count <= MAX_LOCAL_END);
        self.end_cache.prepare(self.runtime.cache_threads);
        let empties = Empties::from_mask(empty);
        #[cfg(not(feature = "endgame-pattern-ordering"))]
        if !self.node_limited {
            let mut nodes = 0u64;
            let score = if count >= 7 {
                let moves = board.get_moves();
                if self.abdada.active && count >= LOCAL_END_MAX {
                    let stop = ordered::AbdadaStop {
                        reason: &self.runtime.control.reason,
                        epoch: self.abdada.epoch_ref(),
                        bound: self.abdada.bound_epoch,
                    };
                    ordered::ordered_fast_stop(
                        board,
                        alpha,
                        moves,
                        empties,
                        &mut self.end_cache,
                        &mut nodes,
                        &stop,
                    )
                } else {
                    ordered::ordered_fast(
                        board,
                        alpha,
                        moves,
                        empties,
                        &mut self.end_cache,
                        &mut nodes,
                    )
                }
            } else if count == 6 {
                let moves = board.get_moves();
                self.end_cache.shallow.nodes = 0;
                let s = shallow::shallow_fast::<6>(
                    board,
                    alpha,
                    moves,
                    empties.presorted(),
                    &mut self.end_cache.shallow,
                );
                nodes = self.end_cache.shallow.nodes;
                s
            } else if count == 5 {
                let moves = board.get_moves();
                self.end_cache.shallow.nodes = 0;
                let s = shallow::shallow_fast::<5>(
                    board,
                    alpha,
                    moves,
                    empties.presorted(),
                    &mut self.end_cache.shallow,
                );
                nodes = self.end_cache.shallow.nodes;
                s
            } else {
                debug_assert_eq!(count, 4);
                let sc = &mut self.end_cache.shallow;
                let slot = sc.slot(board_hash(board));
                if let Some(score) = sc.probe(slot, board, alpha) {
                    score
                } else if let Some(score) = crate::board::stability::null_window_upper(board, alpha)
                {
                    score
                } else {
                    let (sq1, sq2, sq3, sq4) = sort_last4(empties, odd_quadrants(empty));
                    let score =
                        last_four::solve_four_fast(board, alpha, sq1, sq2, sq3, sq4, &mut nodes);
                    sc.store(slot, board, alpha, score);
                    score
                }
            };
            let prev_bucket = self.stats.nodes >> 8;
            self.stats.nodes += nodes;
            if ordered::is_aborted_score(score)
                || self.abdada_aborted()
                || ((self.stats.nodes >> 8) != prev_bucket && self.aborted())
            {
                return Err(Aborted);
            }
            return Ok(score);
        }
        if count >= 7 {
            let moves = board.get_moves();
            self.ordered_endgame(board, alpha, moves, empties)
        } else if count == 6 {
            let moves = board.get_moves();
            self.shallow_score::<6>(board, alpha, moves, empties)
        } else if count == 5 {
            let moves = board.get_moves();
            self.shallow_score::<5>(board, alpha, moves, empties)
        } else {
            debug_assert_eq!(count, 4);
            let slot = self.end_cache.shallow.slot(board_hash(board));
            if let Some(score) = self.end_cache.shallow.probe(slot, board, alpha) {
                self.stats.tt_hits += 1;
                self.stats.tt_cuts += 1;
                return Ok(score);
            }
            if let Some(score) = crate::board::stability::null_window_upper(board, alpha) {
                self.stats.stability_cuts += 1;
                return Ok(score);
            }
            let (sq1, sq2, sq3, sq4) = sort_last4(empties, odd_quadrants(empty));
            let score = self.solve_four_sorted(board, alpha, sq1, sq2, sq3, sq4)?;
            self.end_cache.shallow.store(slot, board, alpha, score);
            Ok(score)
        }
    }
}

/// 残り 1 マス（`empty` の単一ビット）を葉として即座に評価します（または上界カットオフを返します）。
#[inline(always)]
pub(super) fn last_square_bound(board: Board, empty: u64, alpha: i32) -> i32 {
    if empty == 0 {
        return board.final_score();
    }
    crate::board::last::solve_last_one(board.player_bits(), alpha, empty.trailing_zeros() as usize)
}

#[cfg(test)]
mod tests {
    use super::super::session::test_context as context;
    use super::*;
    use crate::test_util::random_board;

    fn brute(board: Board) -> i32 {
        let mut moves = board.get_moves();
        if moves == 0 {
            return if board.is_terminal() {
                board.final_score()
            } else {
                -brute(board.board_after_pass())
            };
        }
        let mut best = -65;
        while moves != 0 {
            let bit = moves.isolate_lowest_one();
            moves &= moves - 1;
            best = best.max(-brute(board.board_after_move(bit)));
        }
        best
    }

    #[test]
    fn five_and_six_empty_kernels_match_exhaustive_for_both_turns_and_boundary_windows() {
        for empties in [4u8, 5, 6] {
            let empty_mask = (1u64 << empties) - 1;
            let mut boards = vec![
                Board::from_bits(!empty_mask, 0).unwrap(),
                Board::from_bits(0, !empty_mask).unwrap(),
            ];
            for seed in 1..=48u64 {
                let board = random_board(seed, empties);
                if board.empty_count() == empties {
                    boards.push(board);
                    boards.push(board.board_after_pass());
                }
            }
            let mut pass_positions = 0;
            for board in boards {
                if board.get_moves() == 0 && board.get_opponent_moves() != 0 {
                    pass_positions += 1;
                }
                let expected = brute(board);
                for alpha in [expected - 1, expected] {
                    let mut context = context();
                    let actual = context.tail_score_entered(board, alpha, alpha + 1).unwrap();
                    if expected <= alpha {
                        assert!(
                            expected <= actual && actual <= alpha,
                            "empties={empties} upper: board={board:?} alpha={alpha} actual={actual} expected={expected}"
                        );
                    } else {
                        assert!(
                            alpha < actual && actual <= expected,
                            "empties={empties} lower: board={board:?} alpha={alpha} actual={actual} expected={expected}"
                        );
                    }
                }
            }
            assert!(pass_positions > 0);
        }
    }

    #[test]
    fn deep_cache_preserves_bounds_and_supports_fail_low_etc() {
        assert_eq!(std::mem::size_of::<ordered::EndMove>(), 32);
        let board = random_board(1, 7);
        assert_eq!(board.empty_count(), 7);
        let expected = brute(board);
        let mut context = context();
        let actual = context
            .tail_score_entered(board, expected, expected + 1)
            .unwrap();
        assert!(actual <= expected);
        assert_eq!(
            context.end_cache.deep_fail_low(board, expected),
            Some(actual)
        );
        assert_eq!(context.end_cache.deep_fail_low(board, expected - 1), None);
        context.end_cache.clear();
        assert_eq!(context.end_cache.deep_fail_low(board, expected), None);
    }

    #[test]
    fn score_tail_preserves_upper_and_lower_bounds() {
        let mut context = context();
        let mut boards = vec![
            Board::from_bits(1u64 << 62, !(1u64 << 62 | 1u64 << 63)).unwrap(),
            Board::from_bits(!(1u64 << 63), 0).unwrap(),
            Board::from_bits(u64::MAX, 0).unwrap(),
        ];
        for seed in 1..=8u64 {
            let board = random_board(seed, 8);
            boards.push(board);
            boards.push(board.board_after_pass());
        }
        for board in boards {
            let expected = brute(board);
            for alpha in [-65, -21, -1, 0, 20, 63, 64] {
                let actual = context.tail_score_entered(board, alpha, alpha + 1).unwrap();
                if expected <= alpha {
                    assert!(
                        expected <= actual && actual <= alpha,
                        "upper: expected={expected} actual={actual} alpha={alpha}"
                    );
                } else {
                    assert!(
                        alpha < actual && actual <= expected,
                        "lower: expected={expected} actual={actual} alpha={alpha}"
                    );
                }
            }
        }
    }
}
