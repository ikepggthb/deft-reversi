//! 空き 7〜12 マス向けの、ムーブオーダリング付き Null-Window 終盤探索モジュールです。
//!
//! ## 出典
//!
//! - `endgame_ordering` の重みと隅の確定石の数え方は、[Edax](https://github.com/abulmo/edax-reversi)（Richard Delorme・奥原俊彦、GPL-3.0）の `move.c`（高速な終盤の着手順序と `get_corner_stability`）に基づいています。
//! - 生成・ETC・評価を分離した未初期化固定長リスト（`SmallMoveList`）と空き 12 マス限定の Deep キャッシュ ETC は、
//!   [Neural Reversi](https://github.com/natsutteatsuiyone/neural-reversi)（GPL-3.0-or-later）の `search/endgame.rs`・`small_move_list.rs` に基づいています。
#[cfg(feature = "endgame-pattern-ordering")]
use super::EvalState;
#[cfg(not(feature = "endgame-pattern-ordering"))]
use super::local_tt::EndgameCache;
use super::local_tt::board_hash;
use super::parity::{Empties, odd_quadrants};
#[cfg(not(feature = "endgame-pattern-ordering"))]
use super::shallow::shallow_fast;
use super::{Aborted, Board, Context, LOCAL_END_MAX, MAX_LOCAL_END};
use crate::board::CORNERS;
use crate::board::flip::{BoardFlipCtx, flip_square};
use std::mem::MaybeUninit;

/// 空き 12 マスの `d=1` ProbCut 評価で得られた各候補手の 1/128 石単位スコア（手番側視点）です。
#[derive(Clone, Copy)]
pub(in crate::search) struct E12EvalHints {
    pub entries: [(u8, i16); LOCAL_END_MAX as usize],
    pub len: u8,
    pub complete: bool,
}

impl E12EvalHints {
    #[inline(always)]
    pub(in crate::search) const fn new() -> Self {
        Self {
            entries: [(64, 0); LOCAL_END_MAX as usize],
            len: 0,
            complete: false,
        }
    }

    #[inline(always)]
    pub(in crate::search) fn push(&mut self, sq: u8, raw_score: i16) {
        let idx = usize::from(self.len);
        if idx < self.entries.len() {
            self.entries[idx] = (sq, raw_score);
            self.len += 1;
        }
    }

    #[cfg(not(feature = "endgame-pattern-ordering"))]
    #[inline(always)]
    fn score_of(&self, sq: u8) -> Option<i32> {
        let len = usize::from(self.len);
        for &(s, v) in &self.entries[..len] {
            if s == sq {
                return Some(i32::from(v));
            }
        }
        None
    }
}

/// 空き 12 マスの選択的探索入口専用：`d=1` ProbCut で評価済みのスコアをオーダリングに再利用します。
/// 子ノード（空き 11 マス以下）は既存の `ordered_fast` をそのまま呼ぶため、完全読みカーネルへの影響はゼロです。
#[cfg(not(feature = "endgame-pattern-ordering"))]
pub(in crate::search) fn ordered_fast_with_hints(
    board: Board,
    alpha: i32,
    moves: u64,
    empties: Empties,
    hints: &E12EvalHints,
    cache: &mut EndgameCache,
    nodes: &mut u64,
) -> i32 {
    let n_empties = empties.count();
    debug_assert_eq!(n_empties, LOCAL_END_MAX);
    let beta = alpha + 1;

    let slot = cache.deep.slot(board_hash(board), n_empties);
    if let Some(score) = cache.deep.probe(slot, board, alpha) {
        return score;
    }

    if let Some(score) =
        crate::board::stability::null_window_upper_with_empties(board, n_empties, alpha)
    {
        return score;
    }

    if moves.is_power_of_two() {
        return ordered_fast(board, alpha, moves, empties, cache, nodes);
    }

    let mut list = SmallMoveList::new();
    if !list.generate(board, moves) {
        return 64;
    }

    let mut skipped_upper = -65;
    let mut write = 0usize;
    let len = list.len;
    for i in 0..len {
        let mv = unsafe { list.items.get_unchecked(i).assume_init() };
        let child_slot = cache.deep.slot_hi(board_hash(mv.child));
        if let Some(child_score) = cache.deep.probe(child_slot, mv.child, -beta) {
            let score = -child_score;
            if score >= beta {
                cache.deep.store(slot, board, n_empties, alpha, score);
                return score;
            }
            skipped_upper = skipped_upper.max(score);
            continue;
        }
        if write != i {
            unsafe {
                list.items.get_unchecked_mut(write).write(mv);
            }
        }
        write += 1;
    }
    list.len = write;
    if write == 0 {
        cache
            .deep
            .store(slot, board, n_empties, alpha, skipped_upper);
        return skipped_upper;
    }
    if list.len == 1 {
        let mut action = unsafe { list.items.get_unchecked(0).assume_init() };
        action.next_moves = action.child.get_moves();
        let score = search_ordered_child(action, n_empties, beta, empties, cache, nodes);
        let final_score = score.max(skipped_upper);
        cache.deep.store(slot, board, n_empties, alpha, final_score);
        return final_score;
    }

    let use_hints = hints.complete;
    for mv in list.as_mut_slice() {
        let next_moves = mv.child.get_moves();
        mv.next_moves = next_moves;
        let mut ord = endgame_ordering_sq(mv.child, next_moves, usize::from(mv.square));
        if use_hints && let Some(raw) = hints.score_of(mv.square) {
            // raw は 1/128 石単位。* 96 により 1 石 = 12288（モビリティ 0.75 手相当）で合成。
            ord += raw * 96;
        }
        mv.ordering = ord;
    }

    let mut best = skipped_upper;
    for from in 0..list.len {
        let action = if from + 1 < list.len {
            list.take_best(from)
        } else {
            unsafe { list.items.get_unchecked(from).assume_init() }
        };
        let score = search_ordered_child(action, n_empties, beta, empties, cache, nodes);
        if score >= beta {
            best = score;
            break;
        }
        best = best.max(score);
    }

    cache.deep.store(slot, board, n_empties, alpha, best);
    best
}

/// 並列 YBWC でのベータカット・停止要求を `ordered_fast` 内で軽量検査するためのトレイトです。
/// 1 スレッド時（[`NeverStop`]）はコンパイル時に完全消去されます。
#[cfg(not(feature = "endgame-pattern-ordering"))]
pub(in crate::search) trait FastStop {
    fn stopped(&self) -> bool;
}

#[cfg(not(feature = "endgame-pattern-ordering"))]
pub(in crate::search) struct NeverStop;

#[cfg(not(feature = "endgame-pattern-ordering"))]
impl FastStop for NeverStop {
    #[inline(always)]
    fn stopped(&self) -> bool {
        false
    }
}

/// ノード上限・分割カットなしの空き 7〜15 マス高速 Null-Window 探索です。
/// `Result`・`Context` 参照・統計カウンタ更新を省き、直接 `i32` を返します。
#[cfg(not(feature = "endgame-pattern-ordering"))]
pub(in crate::search) fn ordered_fast(
    board: Board,
    alpha: i32,
    moves: u64,
    empties: Empties,
    cache: &mut EndgameCache,
    nodes: &mut u64,
) -> i32 {
    ordered_fast_stop(board, alpha, moves, empties, cache, nodes, &NeverStop)
}

#[cfg(not(feature = "endgame-pattern-ordering"))]
pub(in crate::search) fn ordered_fast_stop<S: FastStop>(
    board: Board,
    alpha: i32,
    moves: u64,
    empties: Empties,
    cache: &mut EndgameCache,
    nodes: &mut u64,
    stop: &S,
) -> i32 {
    let n_empties = empties.count();
    debug_assert!((7..=MAX_LOCAL_END).contains(&n_empties));
    debug_assert_eq!(board.empty_count(), n_empties);
    let beta = alpha + 1;

    if moves == 0 {
        let passed = board.board_after_pass();
        let next_moves = passed.get_moves();
        if next_moves == 0 {
            return board.final_score();
        }
        *nodes += 1;
        return -ordered_fast_stop(passed, -beta, next_moves, empties, cache, nodes, stop);
    }

    let slot = cache.deep.slot(board_hash(board), n_empties);
    if let Some(score) = cache.deep.probe(slot, board, alpha) {
        return score;
    }

    if let Some(score) =
        crate::board::stability::null_window_upper_with_empties(board, n_empties, alpha)
    {
        return score;
    }

    if moves.is_power_of_two() {
        let sq = moves.trailing_zeros() as usize;
        let flips = flip_square(sq, board.player_bits(), board.opponent_bits());
        let score = if flips == board.opponent_bits() {
            64
        } else {
            let child = board.after_known_move(moves, flips);
            let next_moves = child.get_moves();
            let next_empties = empties.without(sq);
            *nodes += 1;
            if n_empties == 7 {
                -shallow_fast::<6>(
                    child,
                    -beta,
                    next_moves,
                    next_empties,
                    &mut cache.shallow,
                    nodes,
                )
            } else {
                -ordered_fast_stop(child, -beta, next_moves, next_empties, cache, nodes, stop)
            }
        };
        if n_empties >= 12 && stop.stopped() {
            return 0;
        }
        cache.deep.store(slot, board, n_empties, alpha, score);
        return score;
    }

    let mut list = SmallMoveList::new();
    if !list.generate(board, moves) {
        return 64;
    }

    // 空き 11〜15 マスでは子局面（10〜14 マス）を専用の上位 Deep キャッシュで事前照会（ETC）します。
    // fail-high なら即座に親へも格納して返し、fail-low が確定した子手は候補リストから除外して
    // 合法手生成・オーダリング・再帰の無駄を省きます。
    let mut skipped_upper = -65;
    if n_empties >= 11 {
        let mut write = 0usize;
        let len = list.len;
        for i in 0..len {
            // SAFETY: `0..len` は `generate` により初期化済みです。
            let mv = unsafe { list.items.get_unchecked(i).assume_init() };
            let child_slot = cache.deep.slot(board_hash(mv.child), n_empties - 1);
            if let Some(child_score) = cache.deep.probe(child_slot, mv.child, -beta) {
                let score = -child_score;
                if score >= beta {
                    cache.deep.store(slot, board, n_empties, alpha, score);
                    return score;
                }
                skipped_upper = skipped_upper.max(score);
                continue;
            }
            if write != i {
                // SAFETY: `write < i < len` は有効範囲内です。
                unsafe {
                    list.items.get_unchecked_mut(write).write(mv);
                }
            }
            write += 1;
        }
        list.len = write;
        if write == 0 {
            cache
                .deep
                .store(slot, board, n_empties, alpha, skipped_upper);
            return skipped_upper;
        }
    }

    if list.len == 1 {
        // SAFETY: `list.len == 1` のため先頭は初期化済みです。
        let mut action = unsafe { list.items.get_unchecked(0).assume_init() };
        action.next_moves = action.child.get_moves();
        let score = search_ordered_child_stop(action, n_empties, beta, empties, cache, nodes, stop);
        if n_empties >= 12 && stop.stopped() {
            return 0;
        }
        let final_score = score.max(skipped_upper);
        cache.deep.store(slot, board, n_empties, alpha, final_score);
        return final_score;
    }

    for mv in list.as_mut_slice() {
        let next_moves = mv.child.get_moves();
        mv.next_moves = next_moves;
        mv.ordering = endgame_ordering_sq(mv.child, next_moves, usize::from(mv.square));
    }

    let mut best = skipped_upper;
    if list.len == 2 {
        let s = list.as_slice();
        let (first, second) = if s[0].ordering >= s[1].ordering {
            (s[0], s[1])
        } else {
            (s[1], s[0])
        };
        for action in [first, second] {
            if n_empties >= 12 && stop.stopped() {
                return 0;
            }
            let score =
                search_ordered_child_stop(action, n_empties, beta, empties, cache, nodes, stop);
            if score >= beta {
                best = score;
                break;
            }
            best = best.max(score);
        }
    } else {
        for from in 0..list.len {
            if n_empties >= 12 && stop.stopped() {
                return 0;
            }
            let action = if from + 1 < list.len {
                list.take_best(from)
            } else {
                // SAFETY: `from == list.len - 1` は初期化済みです。
                unsafe { list.items.get_unchecked(from).assume_init() }
            };
            let score =
                search_ordered_child_stop(action, n_empties, beta, empties, cache, nodes, stop);
            if score >= beta {
                best = score;
                break;
            }
            best = best.max(score);
        }
    }

    if n_empties >= 12 && stop.stopped() {
        return 0;
    }
    cache.deep.store(slot, board, n_empties, alpha, best);
    best
}

/// 共有 TT 境界ノード（空き 12〜15 マス）向けの高速 Null-Window 探索です。
/// 共有 TT の最善手 `tt_move` があれば候補リスト生成前に最優先で試し、
/// ベータカットを起こした手（なければ `64`）を `(score, best_sq)` で返します。
#[cfg(not(feature = "endgame-pattern-ordering"))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(in crate::search) fn ordered_fast_boundary<S: FastStop>(
    board: Board,
    alpha: i32,
    moves: u64,
    empties: Empties,
    tt_move: u8,
    cache: &mut EndgameCache,
    nodes: &mut u64,
    stop: &S,
) -> (i32, u8) {
    let n_empties = empties.count();
    debug_assert!((7..=MAX_LOCAL_END).contains(&n_empties));
    debug_assert_eq!(board.empty_count(), n_empties);
    let beta = alpha + 1;

    if moves == 0 {
        let passed = board.board_after_pass();
        let next_moves = passed.get_moves();
        if next_moves == 0 {
            return (board.final_score(), 64);
        }
        *nodes += 1;
        return (
            -ordered_fast_stop(passed, -beta, next_moves, empties, cache, nodes, stop),
            64,
        );
    }

    let slot = cache.deep.slot(board_hash(board), n_empties);
    if let Some(score) =
        crate::board::stability::null_window_upper_with_empties(board, n_empties, alpha)
    {
        return (score, 64);
    }

    if moves.is_power_of_two() {
        let sq = moves.trailing_zeros() as usize;
        let flips = flip_square(sq, board.player_bits(), board.opponent_bits());
        if flips == board.opponent_bits() {
            return (64, sq as u8);
        }
        let child = board.after_known_move(moves, flips);
        let next_moves = child.get_moves();
        let next_empties = empties.without(sq);
        *nodes += 1;
        let score = if n_empties == 7 {
            -shallow_fast::<6>(
                child,
                -beta,
                next_moves,
                next_empties,
                &mut cache.shallow,
                nodes,
            )
        } else {
            -ordered_fast_stop(child, -beta, next_moves, next_empties, cache, nodes, stop)
        };
        if stop.stopped() {
            return (0, 64);
        }
        cache.deep.store(slot, board, n_empties, alpha, score);
        return (score, if score >= beta { sq as u8 } else { 64 });
    }

    let mut best = -65;
    let mut rem_moves = moves;
    if tt_move < 64 {
        let bit = 1u64 << tt_move;
        if (moves & bit) != 0 {
            let flips =
                flip_square(usize::from(tt_move), board.player_bits(), board.opponent_bits());
            if flips == board.opponent_bits() {
                return (64, tt_move);
            }
            let child = board.after_known_move(bit, flips);
            let next_moves = child.get_moves();
            let next_empties = empties.without(usize::from(tt_move));
            *nodes += 1;
            let score = if n_empties == 7 {
                -shallow_fast::<6>(
                    child,
                    -beta,
                    next_moves,
                    next_empties,
                    &mut cache.shallow,
                    nodes,
                )
            } else {
                -ordered_fast_stop(child, -beta, next_moves, next_empties, cache, nodes, stop)
            };
            if stop.stopped() {
                return (0, 64);
            }
            if score >= beta {
                cache.deep.store(slot, board, n_empties, alpha, score);
                return (score, tt_move);
            }
            best = score;
            rem_moves = moves & !bit;
        }
    }

    let mut list = SmallMoveList::new();
    if !list.generate(board, rem_moves) {
        return (64, 64);
    }

    if n_empties >= 11 {
        let mut write = 0usize;
        let len = list.len;
        for i in 0..len {
            // SAFETY: `0..len` は `generate` により初期化済みです。
            let mv = unsafe { list.items.get_unchecked(i).assume_init() };
            let child_slot = cache.deep.slot(board_hash(mv.child), n_empties - 1);
            if let Some(child_score) = cache.deep.probe(child_slot, mv.child, -beta) {
                let score = -child_score;
                if score >= beta {
                    cache.deep.store(slot, board, n_empties, alpha, score);
                    return (score, mv.square);
                }
                best = best.max(score);
                continue;
            }
            if write != i {
                // SAFETY: `write < i < len` は有効範囲内です。
                unsafe {
                    list.items.get_unchecked_mut(write).write(mv);
                }
            }
            write += 1;
        }
        list.len = write;
        if write == 0 {
            cache.deep.store(slot, board, n_empties, alpha, best);
            return (best, 64);
        }
    }

    let mut best_sq = 64u8;
    if list.len == 1 {
        // SAFETY: `list.len == 1` のため先頭は初期化済みです。
        let mut action = unsafe { list.items.get_unchecked(0).assume_init() };
        action.next_moves = action.child.get_moves();
        let score = search_ordered_child_stop(action, n_empties, beta, empties, cache, nodes, stop);
        if stop.stopped() {
            return (0, 64);
        }
        if score >= beta {
            best = score;
            best_sq = action.square;
        } else {
            best = best.max(score);
        }
        cache.deep.store(slot, board, n_empties, alpha, best);
        return (best, best_sq);
    }

    for mv in list.as_mut_slice() {
        let next_moves = mv.child.get_moves();
        mv.next_moves = next_moves;
        mv.ordering = endgame_ordering_sq(mv.child, next_moves, usize::from(mv.square));
    }

    for from in 0..list.len {
        if stop.stopped() {
            return (0, 64);
        }
        let action = if from + 1 < list.len {
            list.take_best(from)
        } else {
            // SAFETY: `from == list.len - 1` は初期化済みです。
            unsafe { list.items.get_unchecked(from).assume_init() }
        };
        let score = search_ordered_child_stop(action, n_empties, beta, empties, cache, nodes, stop);
        if stop.stopped() {
            return (0, 64);
        }
        if score >= beta {
            best = score;
            best_sq = action.square;
            break;
        }
        best = best.max(score);
    }

    cache.deep.store(slot, board, n_empties, alpha, best);
    (best, best_sq)
}

#[cfg(not(feature = "endgame-pattern-ordering"))]
#[inline(always)]
fn search_ordered_child(
    action: EndMove,
    n_empties: u8,
    beta: i32,
    empties: Empties,
    cache: &mut EndgameCache,
    nodes: &mut u64,
) -> i32 {
    search_ordered_child_stop(action, n_empties, beta, empties, cache, nodes, &NeverStop)
}

#[cfg(not(feature = "endgame-pattern-ordering"))]
#[inline(always)]
fn search_ordered_child_stop<S: FastStop>(
    action: EndMove,
    n_empties: u8,
    beta: i32,
    empties: Empties,
    cache: &mut EndgameCache,
    nodes: &mut u64,
    stop: &S,
) -> i32 {
    let next_empties = empties.without(usize::from(action.square));
    *nodes += 1;
    if n_empties == 7 {
        -shallow_fast::<6>(
            action.child,
            -beta,
            action.next_moves,
            next_empties,
            &mut cache.shallow,
            nodes,
        )
    } else {
        -ordered_fast_stop(
            action.child,
            -beta,
            action.next_moves,
            next_empties,
            cache,
            nodes,
            stop,
        )
    }
}

impl Context {
    /// 空き 7〜12 マスの局面を Null-Window（`[alpha, alpha + 1]`）で探索します。
    /// スレッドローカル Deep キャッシュの参照・更新、確定石上界カット、1 手確定時の即座探索、
    /// `SmallMoveList` による生成・ETC・評価分離、および高速終盤オーダリングを行います。
    #[cold]
    pub(super) fn ordered_endgame(
        &mut self,
        board: Board,
        alpha: i32,
        moves: u64,
        empties: Empties,
    ) -> Result<i32, Aborted> {
        let n_empties = empties.count();
        debug_assert!((7..=MAX_LOCAL_END).contains(&n_empties));
        debug_assert_eq!(board.empty_count(), n_empties);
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
                .ordered_endgame(passed, -beta, next_moves, empties)
                .map(|s| -s);
        }

        let slot = self.end_cache.deep.slot(board_hash(board), n_empties);
        self.end_cache.deep.prefetch(slot);

        if let Some(score) = crate::board::stability::null_window_upper(board, alpha) {
            self.stats.stability_cuts += 1;
            return Ok(score);
        }

        if let Some(score) = self.end_cache.deep.probe(slot, board, alpha) {
            self.stats.tt_hits += 1;
            self.stats.tt_cuts += 1;
            return Ok(score);
        }

        if moves.is_power_of_two() {
            let sq = moves.trailing_zeros() as usize;
            let flips = flip_square(sq, board.player_bits(), board.opponent_bits());
            let score = if flips == board.opponent_bits() {
                self.stats.leaves += 1;
                64
            } else {
                let child = board.after_known_move(moves, flips);
                let next_moves = child.get_moves();
                let next_empties = empties.without(sq);
                self.enter()?;
                if n_empties == 7 {
                    -self.shallow_score::<6>(child, -beta, next_moves, next_empties)?
                } else {
                    -self.ordered_endgame(child, -beta, next_moves, next_empties)?
                }
            };
            self.end_cache
                .deep
                .store(slot, board, n_empties, alpha, score);
            return Ok(score);
        }

        let mut list = SmallMoveList::new();
        if !list.generate(board, moves) {
            self.stats.leaves += 1;
            self.end_cache.deep.store(slot, board, n_empties, alpha, 64);
            return Ok(64);
        }

        // 空き 12 マスのみ、子局面を Deep キャッシュで事前照会（ETC）します。
        // 空き 11 マス以下はノード数が急増し、L2 を超える Deep キャッシュへの参照コストが勝るため行いません。
        if n_empties >= LOCAL_END_MAX {
            for mv in list.as_slice() {
                let child_slot = self.end_cache.deep.slot_hi(board_hash(mv.child));
                if let Some(child_score) = self.end_cache.deep.probe(child_slot, mv.child, -beta)
                    && child_score <= -beta
                {
                    let score = -child_score;
                    self.stats.tt_hits += 1;
                    self.stats.tt_cuts += 1;
                    self.end_cache
                        .deep
                        .store(slot, board, n_empties, alpha, score);
                    return Ok(score);
                }
            }
        }

        let odd = odd_quadrants(!(board.player_bits() | board.opponent_bits()));
        #[cfg(feature = "endgame-pattern-ordering")]
        let ordering_state = if n_empties >= 11 {
            Some(self.end_ordering_state(board))
        } else {
            None
        };

        for mv in list.as_mut_slice() {
            let next_moves = mv.child.get_moves();
            mv.next_moves = next_moves;
            #[cfg(feature = "endgame-pattern-ordering")]
            {
                if let Some(state) = ordering_state {
                    let bit = 1u64 << mv.square;
                    let flips = board.flip_mask(bit);
                    self.stats.evaluations += 1;
                    let value = self
                        .runtime
                        .model
                        .end_ordering_child_value(mv.child, &state, bit, flips);
                    let mobility = next_moves.count_ones() + (next_moves & CORNERS).count_ones();
                    mv.ordering = -(mobility as i32) * 40 - value * 12;
                    continue;
                }
            }
            mv.ordering = endgame_ordering(mv.child, next_moves, 1u64 << mv.square, odd);
        }

        let mut best = -65;
        for from in 0..list.len {
            let action = list.take_best(from);
            #[cfg(feature = "endgame-pattern-ordering")]
            if n_empties >= 12
                && let Some(state) = ordering_state
            {
                let bit = 1u64 << action.square;
                let flips = board.flip_mask(bit);
                self.end_ordering[usize::from(n_empties - 12)] =
                    Some((action.child, state.played(bit, flips)));
            }
            let next_empties = empties.without(usize::from(action.square));
            self.enter()?;
            let score = if n_empties == 7 {
                -self.shallow_score::<6>(action.child, -beta, action.next_moves, next_empties)?
            } else {
                -self.ordered_endgame(action.child, -beta, action.next_moves, next_empties)?
            };
            if score >= beta {
                self.stats.beta_cuts += 1;
                self.end_cache
                    .deep
                    .store(slot, board, n_empties, alpha, score);
                return Ok(score);
            }
            best = best.max(score);
        }

        self.end_cache
            .deep
            .store(slot, board, n_empties, alpha, best);
        Ok(best)
    }

    #[cfg(feature = "endgame-pattern-ordering")]
    fn end_ordering_state(&mut self, board: Board) -> EvalState {
        let slot = &mut self.end_ordering[usize::from(board.empty_count() - 11)];
        if let Some((cached, state)) = *slot
            && cached == board
        {
            return state;
        }
        let state = EvalState::from_board(board);
        *slot = Some((board, state));
        state
    }
}

/// Edax 由来の高速な終盤ムーブオーダリングスコアを計算します。
/// 相手の隅重み付き合法手数（少ないほど良い）を最も重視し、次いで自石の隅および隅に隣接する確定辺石、
/// 同点時のタイブレークとしてマス価値と象限パリティ（奇数個空き領域の優先）を用います。
#[inline(always)]
pub(in crate::search) fn endgame_ordering(child: Board, legal: u64, bit: u64, _odd: u64) -> i32 {
    endgame_ordering_sq(child, legal, bit.trailing_zeros() as usize)
}

#[inline(always)]
pub(in crate::search) fn endgame_ordering_sq(child: Board, legal: u64, sq: usize) -> i32 {
    #[rustfmt::skip]
    const SQUARE_VALUE: [i32; 64] = [
        18,  4, 16, 12, 12, 16,  4, 18,
         4,  2,  6,  8,  8,  6,  2,  4,
        16,  6, 14, 10, 10, 14,  6, 16,
        12,  8, 10,  0,  0, 10,  8, 12,
        12,  8, 10,  0,  0, 10,  8, 12,
        16,  6, 14, 10, 10, 14,  6, 16,
         4,  2,  6,  8,  8,  6,  2,  4,
        18,  4, 16, 12, 12, 16,  4, 18,
    ];
    let mobility = (legal.count_ones() + (legal & CORNERS).count_ones()) as i32;
    let mover = child.opponent_bits();
    let corner = mover
        & (((mover & 0x0100000000000001) << 1)
            | ((mover & 0x8000000000000080) >> 1)
            | ((mover & 0x0000000000000081) << 8)
            | ((mover & 0x8100000000000000) >> 8)
            | CORNERS);
    // SAFETY: `sq < 64` が常に成り立ちます。
    let sq_value = unsafe { *SQUARE_VALUE.get_unchecked(sq) };
    (36 - mobility) * 16384 + corner.count_ones() as i32 * 2048 + sq_value * 128
}

/// オーダリング済みの終盤候補手 1 手分の作業データです。
#[derive(Clone, Copy)]
pub(super) struct EndMove {
    child: Board,
    next_moves: u64,
    ordering: i32,
    square: u8,
}

/// ゼロ初期化コストを省いた空き `MAX_LOCAL_END` マス以下専用の固定長候補手リストです。
struct SmallMoveList {
    items: [MaybeUninit<EndMove>; MAX_LOCAL_END as usize],
    len: usize,
}

impl SmallMoveList {
    #[inline(always)]
    fn new() -> Self {
        Self {
            items: [const { MaybeUninit::uninit() }; MAX_LOCAL_END as usize],
            len: 0,
        }
    }

    /// 全合法手の反転マスクと子局面だけを生成します。相手石を全滅させる手を見つけた場合は即座に `false` を返します。
    #[inline(always)]
    fn generate(&mut self, board: Board, mut moves: u64) -> bool {
        let player = board.player_bits();
        let opponent = board.opponent_bits();
        let flip_ctx = BoardFlipCtx::new(player, opponent);
        while moves != 0 {
            let sq = moves.trailing_zeros() as usize;
            let bit = 1u64 << sq;
            moves &= moves - 1;
            let flips = flip_ctx.flip1(sq);
            if flips == opponent {
                return false;
            }
            debug_assert!(self.len < MAX_LOCAL_END as usize);
            // SAFETY: 空きマスは最大 `MAX_LOCAL_END` 個のため、合法手数も必ず収まります。
            unsafe {
                self.items.get_unchecked_mut(self.len).write(EndMove {
                    child: board.after_known_move(bit, flips),
                    next_moves: 0,
                    ordering: 0,
                    square: sq as u8,
                });
            }
            self.len += 1;
        }
        true
    }

    #[inline(always)]
    fn as_slice(&self) -> &[EndMove] {
        // SAFETY: `0..self.len` は初期化済みです。
        unsafe { std::slice::from_raw_parts(self.items.as_ptr().cast(), self.len) }
    }

    #[inline(always)]
    fn as_mut_slice(&mut self) -> &mut [EndMove] {
        // SAFETY: `0..self.len` は初期化済みです。
        unsafe { std::slice::from_raw_parts_mut(self.items.as_mut_ptr().cast(), self.len) }
    }

    /// `from..self.len` の中で最もオーダリングスコアが高い候補手を取り出し、`from` 位置の要素で埋めます。
    #[inline(always)]
    fn take_best(&mut self, from: usize) -> EndMove {
        debug_assert!(from < self.len);
        // SAFETY: `0..self.len` はすべて初期化済みで、`from < self.len` です。
        unsafe {
            let first: *mut EndMove = self.items.as_mut_ptr().add(from).cast();
            let end = first.add(self.len - from);
            let mut best = first;
            let mut best_score = (*first).ordering;
            let mut ptr = first.add(1);
            while ptr < end {
                let score = (*ptr).ordering;
                if score > best_score {
                    best_score = score;
                    best = ptr;
                }
                ptr = ptr.add(1);
            }
            let mv = *best;
            *best = *first;
            mv
        }
    }
}
