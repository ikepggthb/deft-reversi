//! 空き 5 マスおよび 6 マス専用の Null-Window 終盤カーネルです。
//!
//! 孤立空きマス → 奇数象限の隅 → 奇数象限の非隅 → 偶数象限の隅 → 偶数象限の非隅 の 5 段階で
//! 候補手を試し、空き 5〜6 マスでスレッドローカルの Shallow キャッシュを参照・更新します
//! （空き 4 マスは高速カーネル `solve4` へ直行させ、キャッシュ汚染を防ぎます）。
//!
//! ## 出典
//!
//! - 孤立空きマス優先は [Egaroucid](https://github.com/Nyanyan/Egaroucid)（山名琢翔、GPL-3.0-or-later）の `endsearch_nws.hpp` に基づきます。
//! - 5 段階のビットマスク分割と空き 4〜6 マス共通の Shallow キャッシュ構成は
//!   [Neural Reversi](https://github.com/natsutteatsuiyone/neural-reversi)（GPL-3.0-or-later）の `search/endgame.rs` に基づきます。
use super::last_four::solve_four_fast;
use super::local_tt::{ShallowCache, board_hash};
use super::parity::{Empties, odd_quadrants, quadrant_mask, sort_last4};
use super::{Aborted, Board, Context};
use crate::board::CORNERS;
use crate::board::flip::{BoardFlipCtx, flip_square};

#[derive(Clone, Copy)]
struct ShallowNode {
    empties: Empties,
    odd: u64,
    beta: i32,
}

/// ノード上限・分割カットなしの空き 5〜6 マス高速 Null-Window カーネルです。
/// `Result`・`Context` 参照・統計カウンタ更新を省き、直接 `i32` を返します。
#[cfg_attr(feature = "endgame-pattern-ordering", allow(dead_code))]
pub(super) fn shallow_fast<const EMPTIES: u8>(
    board: Board,
    alpha: i32,
    moves: u64,
    empties: Empties,
    sc: &mut ShallowCache,
    nodes: &mut u64,
) -> i32 {
    const { assert!(EMPTIES == 5 || EMPTIES == 6) };
    debug_assert_eq!(board.empty_count(), EMPTIES);
    debug_assert_eq!(empties.count(), EMPTIES);
    let beta = alpha + 1;

    if moves == 0 {
        let passed = board.board_after_pass();
        let next_moves = passed.get_moves();
        if next_moves == 0 {
            return board.final_score();
        }
        *nodes += 1;
        return -shallow_fast::<EMPTIES>(passed, -beta, next_moves, empties, sc, nodes);
    }

    let slot = sc.slot(board_hash(board));
    if let Some(score) = sc.probe(slot, board, alpha) {
        return score;
    }

    if let Some(score) =
        crate::board::stability::null_window_upper_with_empties(board, EMPTIES, alpha)
    {
        return score;
    }

    let empty = !(board.player_bits() | board.opponent_bits());
    let node = ShallowNode {
        empties,
        odd: odd_quadrants(empty),
        beta,
    };

    if moves.is_power_of_two() {
        let sq = moves.trailing_zeros() as usize;
        let flips = flip_square(sq, board.player_bits(), board.opponent_bits());
        let score = shallow_move_flips::<EMPTIES>(board, sq, flips, node, sc, nodes);
        sc.store(slot, board, alpha, score);
        return score;
    }

    let flip_ctx = BoardFlipCtx::new(board.player_bits(), board.opponent_bits());
    let mut best = -65;

    let isolated = moves & isolated_empties(empty);
    let rest = moves & !isolated;

    if let Some(score) = shallow_move_group_fast::<EMPTIES>(
        board, &flip_ctx, isolated, slot, node, &mut best, sc, nodes,
    ) {
        return score;
    }

    let odd_moves = rest & node.odd;
    let even_moves = rest & !node.odd;

    if let Some(score) = shallow_move_group_fast::<EMPTIES>(
        board,
        &flip_ctx,
        odd_moves & CORNERS,
        slot,
        node,
        &mut best,
        sc,
        nodes,
    ) {
        return score;
    }
    if let Some(score) = shallow_move_group_fast::<EMPTIES>(
        board,
        &flip_ctx,
        odd_moves & !CORNERS,
        slot,
        node,
        &mut best,
        sc,
        nodes,
    ) {
        return score;
    }
    if let Some(score) = shallow_move_group_fast::<EMPTIES>(
        board,
        &flip_ctx,
        even_moves & CORNERS,
        slot,
        node,
        &mut best,
        sc,
        nodes,
    ) {
        return score;
    }
    if let Some(score) = shallow_move_group_fast::<EMPTIES>(
        board,
        &flip_ctx,
        even_moves & !CORNERS,
        slot,
        node,
        &mut best,
        sc,
        nodes,
    ) {
        return score;
    }

    sc.store(slot, board, alpha, best);
    best
}

#[cfg_attr(feature = "endgame-pattern-ordering", allow(dead_code))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn shallow_move_group_fast<const EMPTIES: u8>(
    board: Board,
    flip_ctx: &BoardFlipCtx,
    mut moves: u64,
    slot: usize,
    node: ShallowNode,
    best: &mut i32,
    sc: &mut ShallowCache,
    nodes: &mut u64,
) -> Option<i32> {
    while moves != 0 {
        let sq = moves.trailing_zeros() as usize;
        moves &= moves - 1;
        let flips = flip_ctx.flip1(sq);
        let score = shallow_move_flips::<EMPTIES>(board, sq, flips, node, sc, nodes);
        if score >= node.beta {
            sc.store(slot, board, node.beta - 1, score);
            return Some(score);
        }
        *best = (*best).max(score);
    }
    None
}

#[cfg_attr(feature = "endgame-pattern-ordering", allow(dead_code))]
#[inline(never)]
fn shallow_move_flips<const EMPTIES: u8>(
    board: Board,
    sq: usize,
    flips: u64,
    node: ShallowNode,
    sc: &mut ShallowCache,
    nodes: &mut u64,
) -> i32 {
    let child = board.after_known_move(1u64 << sq, flips);
    let next_alpha = -node.beta;
    let next_empties = node.empties.without(sq);
    *nodes += 1;
    if EMPTIES == 5 {
        if let Some(score) =
            crate::board::stability::null_window_upper_with_empties(child, 4, next_alpha)
        {
            return -score;
        }
        let (sq1, sq2, sq3, sq4) = sort_last4(next_empties, node.odd ^ quadrant_mask(sq));
        let score = solve_four_fast(child, next_alpha, sq1, sq2, sq3, sq4, nodes);
        -score
    } else {
        let next_moves = child.get_moves();
        -shallow_fast::<5>(child, next_alpha, next_moves, next_empties, sc, nodes)
    }
}

impl Context {
    /// 空き 5 マスまたは 6 マス局面の Null-Window 探索（`[alpha, alpha + 1]`）を実行します。
    #[cold]
    pub(super) fn shallow_score<const EMPTIES: u8>(
        &mut self,
        board: Board,
        alpha: i32,
        moves: u64,
        empties: Empties,
    ) -> Result<i32, Aborted> {
        const { assert!(EMPTIES == 5 || EMPTIES == 6) };
        debug_assert_eq!(board.empty_count(), EMPTIES);
        debug_assert_eq!(empties.count(), EMPTIES);
        let beta = alpha + 1;

        if moves == 0 {
            let passed = board.board_after_pass();
            let next_moves = passed.get_moves();
            if next_moves == 0 {
                self.stats.leaves += 1;
                return Ok(board.final_score());
            }
            self.enter()?;
            return self
                .shallow_score::<EMPTIES>(passed, -beta, next_moves, empties)
                .map(|s| -s);
        }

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

        let empty = !(board.player_bits() | board.opponent_bits());
        let node = ShallowNode {
            empties,
            odd: odd_quadrants(empty),
            beta,
        };

        if moves.is_power_of_two() {
            let sq = moves.trailing_zeros() as usize;
            let score = self.shallow_move::<EMPTIES>(board, sq, node)?;
            self.end_cache.shallow.store(slot, board, alpha, score);
            return Ok(score);
        }

        let mut best = -65;

        let isolated = moves & isolated_empties(empty);
        let rest = moves & !isolated;

        if let Some(score) =
            self.shallow_move_group::<EMPTIES>(board, isolated, slot, node, &mut best)?
        {
            return Ok(score);
        }

        let odd_moves = rest & node.odd;
        let even_moves = rest & !node.odd;

        if let Some(score) =
            self.shallow_move_group::<EMPTIES>(board, odd_moves & CORNERS, slot, node, &mut best)?
        {
            return Ok(score);
        }
        if let Some(score) =
            self.shallow_move_group::<EMPTIES>(board, odd_moves & !CORNERS, slot, node, &mut best)?
        {
            return Ok(score);
        }
        if let Some(score) =
            self.shallow_move_group::<EMPTIES>(board, even_moves & CORNERS, slot, node, &mut best)?
        {
            return Ok(score);
        }
        if let Some(score) =
            self.shallow_move_group::<EMPTIES>(board, even_moves & !CORNERS, slot, node, &mut best)?
        {
            return Ok(score);
        }

        self.end_cache.shallow.store(slot, board, alpha, best);
        Ok(best)
    }

    #[inline(always)]
    fn shallow_move_group<const EMPTIES: u8>(
        &mut self,
        board: Board,
        mut moves: u64,
        slot: usize,
        node: ShallowNode,
        best: &mut i32,
    ) -> Result<Option<i32>, Aborted> {
        while moves != 0 {
            let sq = moves.trailing_zeros() as usize;
            moves &= moves - 1;
            let score = self.shallow_move::<EMPTIES>(board, sq, node)?;
            if score >= node.beta {
                self.stats.beta_cuts += 1;
                self.end_cache
                    .shallow
                    .store(slot, board, node.beta - 1, score);
                return Ok(Some(score));
            }
            *best = (*best).max(score);
        }
        Ok(None)
    }

    #[cold]
    #[inline(never)]
    fn shallow_move<const EMPTIES: u8>(
        &mut self,
        board: Board,
        sq: usize,
        node: ShallowNode,
    ) -> Result<i32, Aborted> {
        let flips = flip_square(sq, board.player_bits(), board.opponent_bits());
        let child = board.after_known_move(1u64 << sq, flips);
        let next_alpha = -node.beta;
        let next_empties = node.empties.without(sq);
        self.enter()?;
        if EMPTIES == 5 {
            let child_slot = self.end_cache.shallow.slot(board_hash(child));
            if let Some(score) = self.end_cache.shallow.probe(child_slot, child, next_alpha) {
                self.stats.tt_hits += 1;
                self.stats.tt_cuts += 1;
                return Ok(-score);
            }
            if let Some(score) = crate::board::stability::null_window_upper(child, next_alpha) {
                self.stats.stability_cuts += 1;
                return Ok(-score);
            }
            let (sq1, sq2, sq3, sq4) = sort_last4(next_empties, node.odd ^ quadrant_mask(sq));
            let score = self.solve_four_sorted(child, next_alpha, sq1, sq2, sq3, sq4)?;
            self.end_cache
                .shallow
                .store(child_slot, child, next_alpha, score);
            Ok(-score)
        } else {
            let next_moves = child.get_moves();
            self.shallow_score::<5>(child, next_alpha, next_moves, next_empties)
                .map(|s| -s)
        }
    }
}

/// 周囲 8 マス（キングの移動範囲）に他の空きマスが存在しない「孤立空きマス」のマスクを返します。
#[inline(always)]
fn isolated_empties(empty: u64) -> u64 {
    let horizontal = ((empty >> 1) & 0x7f7f7f7f7f7f7f7f) | ((empty << 1) & 0xfefefefefefefefe);
    let row = horizontal | empty;
    let around = horizontal | (row >> 8) | (row << 8);
    empty & !around
}
