//! 空き 7〜15 マス向けの、ムーブオーダリング付き Null-Window 終盤探索モジュールです。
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
#[cfg(not(feature = "endgame-pattern-ordering"))]
use super::parity::without_presorted;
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

#[cfg(not(feature = "endgame-pattern-ordering"))]
#[inline(always)]
fn pack_alpha_empties(alpha: i32, n_empties: u8) -> u64 {
    u64::from(alpha as u32) | (u64::from(n_empties) << 32)
}

#[cfg(not(feature = "endgame-pattern-ordering"))]
#[inline(always)]
fn unpack_alpha(alpha_n: u64) -> i32 {
    alpha_n as u32 as i32
}

#[cfg(not(feature = "endgame-pattern-ordering"))]
#[inline(always)]
fn unpack_empties(alpha_n: u64) -> u8 {
    (alpha_n >> 32) as u8
}

/// `ordered_fast_high` のキャッシュ参照と停止検査を 1 本のポインタへ束ね、
/// System V ABI の 6 整数レジスタ以内に収めるための環境構造体です。
#[cfg(not(feature = "endgame-pattern-ordering"))]
struct LeafEnv<'a, S> {
    cache: &'a mut EndgameCache,
    stop: &'a S,
}

/// 空き 12 マスの選択的探索入口専用：`d=1` ProbCut で評価済みのスコアをオーダリングに再利用します。
/// 子ノード（空き 11 マス以下）は既存の `ordered_fast` をそのまま呼ぶため、完全読みカーネルへの影響はゼロです。
#[cfg(not(feature = "endgame-pattern-ordering"))]
#[allow(clippy::too_many_arguments)]
pub(in crate::search) fn ordered_fast_with_hints<S: FastStop>(
    board: Board,
    alpha: i32,
    moves: u64,
    empties: Empties,
    hints: &E12EvalHints,
    cache: &mut EndgameCache,
    nodes: &mut u64,
    stop: &S,
) -> i32 {
    cache.shallow.nodes = 0;
    let score = ordered_fast_with_hints_inner(board, alpha, moves, empties, hints, cache, stop);
    *nodes += cache.shallow.nodes;
    score
}

#[cfg(not(feature = "endgame-pattern-ordering"))]
fn ordered_fast_with_hints_inner<S: FastStop>(
    board: Board,
    alpha: i32,
    moves: u64,
    empties: Empties,
    hints: &E12EvalHints,
    cache: &mut EndgameCache,
    stop: &S,
) -> i32 {
    let n_empties = empties.count();
    let presorted = empties.presorted();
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
        let mut env = LeafEnv { cache, stop };
        return ordered_fast_high(
            board,
            pack_alpha_empties(alpha, n_empties),
            moves,
            presorted,
            &mut env,
        );
    }

    let mut list = SmallMoveList::<{ MAX_LOCAL_END as usize }>::new();
    if list.generate(board, moves).is_some() {
        return 64;
    }

    let mut skipped_upper = -65;
    let mut write = 0usize;
    let len = list.len;
    for i in 0..len {
        // SAFETY: `0..len` は `SmallMoveList::generate` により初期化済みです。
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
            // SAFETY: `write < i < len <= CAP` のため境界内です。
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
        // SAFETY: `list.len == 1` より先頭要素は初期化済みです。
        let mut action = unsafe { list.items.get_unchecked(0).assume_init() };
        action.next_moves = action.child.get_moves();
        let mut env = LeafEnv { cache, stop };
        let score = search_ordered_child_high(action, n_empties, beta, presorted, &mut env);
        if is_aborted_score(score) {
            return score;
        }
        let final_score = score.max(skipped_upper);
        env.cache
            .deep
            .store(slot, board, n_empties, alpha, final_score);
        return final_score;
    }

    cache.shallow.nodes += list.len as u64;
    let isolated = super::shallow::isolated_empties(!(board.player_bits() | board.opponent_bits()));
    let use_hints = hints.complete;
    for mv in list.as_mut_slice() {
        let sq = usize::from(mv.square);
        let next_moves = mv.child.get_moves();
        mv.next_moves = next_moves;
        let mut ord =
            endgame_ordering_sq(mv.child, next_moves, sq) + ((((isolated >> sq) & 1) as i32) << 12);
        if use_hints && let Some(raw) = hints.score_of(mv.square) {
            // raw は 1/128 石単位。* 96 により 1 石 = 12288（モビリティ 0.75 手相当）で合成。
            ord += raw * 96;
        }
        mv.ordering = ord;
    }

    let mut env = LeafEnv { cache, stop };
    let mut best = skipped_upper;
    for from in 0..list.len {
        if env.stop.stopped() {
            return ABORTED_SCORE;
        }
        let action = if from + 1 < list.len {
            list.take_best(from)
        } else {
            // SAFETY: `from < list.len` は初期化済みです。
            unsafe { list.items.get_unchecked(from).assume_init() }
        };
        let score = search_ordered_child_high(action, n_empties, beta, presorted, &mut env);
        if is_aborted_score(score) {
            return score;
        }
        if score >= beta {
            best = score;
            break;
        }
        best = best.max(score);
    }

    env.cache.deep.store(slot, board, n_empties, alpha, best);
    best
}

/// 並列探索でのエポック終了・停止要求を `ordered_fast` 内で軽量検査するためのトレイトです。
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

/// ABDADA 探索中の外部停止要求またはエポック終了を検知する共通 [`FastStop`] 実装です。
#[cfg(not(feature = "endgame-pattern-ordering"))]
pub(in crate::search) struct AbdadaStop<'a> {
    pub(in crate::search) reason: &'a std::sync::atomic::AtomicU8,
    pub(in crate::search) epoch: &'a std::sync::atomic::AtomicU64,
    pub(in crate::search) bound: u64,
}

#[cfg(not(feature = "endgame-pattern-ordering"))]
impl FastStop for AbdadaStop<'_> {
    #[inline(always)]
    fn stopped(&self) -> bool {
        self.reason.load(std::sync::atomic::Ordering::Relaxed) != 0
            || self.epoch.load(std::sync::atomic::Ordering::Relaxed) != self.bound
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

/// 高速終盤探索が中断（停止要求・エポック終了・YBWC カット）で早期終了したときに返すセンチネル値です。
/// オセロの有効な石差（`-64..=64`）の範囲外であり、パス等による符号反転（`-ABORTED_SCORE = +127`）後も
/// 範囲外のまま維持されるため、正当な引き分け（`0`）と誤認されません。
#[cfg(not(feature = "endgame-pattern-ordering"))]
const ABORTED_SCORE: i32 = -127;

/// 高速終盤探索の戻り値が中断センチネルかどうかを返します。
#[cfg(not(feature = "endgame-pattern-ordering"))]
#[inline(always)]
pub(in crate::search) fn is_aborted_score(score: i32) -> bool {
    score.abs() > 64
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
    cache.shallow.nodes = 0;
    let score = if n_empties <= 10 {
        ordered_fast_low(
            board,
            pack_alpha_empties(alpha, n_empties),
            moves,
            empties.presorted(),
            cache,
        )
    } else {
        let mut env = LeafEnv { cache, stop };
        ordered_fast_high(
            board,
            pack_alpha_empties(alpha, n_empties),
            moves,
            empties.presorted(),
            &mut env,
        )
    };
    *nodes += cache.shallow.nodes;
    score
}

/// 空き 7〜10 マス専用の非ジェネリック 6 整数レジスタ ABI カーネルです。
/// - 2 パス（`SmallMoveList::generate` → `get_moves` + オーダリング）を維持して AVX2 YMM スピルを防ぎます。
/// - `FastStop` を排除して単一実体に保ち、`e >= 11` ETC や `e >= 12` 停止判定の分岐を省きます。
/// - 引数を 6 整数レジスタ（`board(2), alpha_n, moves, presorted, cache`）に収め、再帰時のスタック退避をゼロにします。
#[cfg(not(feature = "endgame-pattern-ordering"))]
#[inline(never)]
fn ordered_fast_low(
    board: Board,
    alpha_n: u64,
    moves: u64,
    presorted: u64,
    cache: &mut EndgameCache,
) -> i32 {
    let alpha = unpack_alpha(alpha_n);
    let n_empties = unpack_empties(alpha_n);
    debug_assert!((7..=10).contains(&n_empties));
    debug_assert_eq!(board.empty_count(), n_empties);
    let beta = alpha + 1;

    if moves == 0 {
        let passed = board.board_after_pass();
        let next_moves = passed.get_moves();
        if next_moves == 0 {
            return board.final_score();
        }
        cache.shallow.nodes += 1;
        return -ordered_fast_low(
            passed,
            pack_alpha_empties(-beta, n_empties),
            next_moves,
            presorted,
            cache,
        );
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
            search_ordered_child_low(
                child,
                next_moves,
                sq,
                n_empties,
                beta,
                pack_alpha_empties(-beta, n_empties - 1),
                presorted,
                cache,
            )
        };
        cache.deep.store(slot, board, n_empties, alpha, score);
        return score;
    }

    let mut list = SmallMoveList::<10>::new();
    if list.generate(board, moves).is_some() {
        return 64;
    }

    list.evaluate_moves(
        !(board.player_bits() | board.opponent_bits()),
        &mut cache.shallow.nodes,
    );

    let mut best = -65;
    let next_alpha_n = pack_alpha_empties(-beta, n_empties - 1);
    if list.len == 2 {
        let s = list.as_slice();
        let (first, second) = if s[0].ordering >= s[1].ordering {
            (s[0], s[1])
        } else {
            (s[1], s[0])
        };
        for action in [first, second] {
            let score = search_ordered_child_low(
                action.child,
                action.next_moves,
                usize::from(action.square),
                n_empties,
                beta,
                next_alpha_n,
                presorted,
                cache,
            );
            if score >= beta {
                best = score;
                break;
            }
            best = best.max(score);
        }
    } else {
        for from in 0..list.len {
            let action = if from + 1 < list.len {
                list.take_best(from)
            } else {
                // SAFETY: `from == list.len - 1` は初期化済みです。
                unsafe { list.items.get_unchecked(from).assume_init() }
            };
            let score = search_ordered_child_low(
                action.child,
                action.next_moves,
                usize::from(action.square),
                n_empties,
                beta,
                next_alpha_n,
                presorted,
                cache,
            );
            if score >= beta {
                best = score;
                break;
            }
            best = best.max(score);
        }
    }

    cache.deep.store(slot, board, n_empties, alpha, best);
    best
}

#[cfg(not(feature = "endgame-pattern-ordering"))]
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn search_ordered_child_low(
    child: Board,
    next_moves: u64,
    sq: usize,
    n_empties: u8,
    beta: i32,
    next_alpha_n: u64,
    presorted: u64,
    cache: &mut EndgameCache,
) -> i32 {
    let next_presorted = without_presorted(presorted, sq);
    cache.shallow.nodes += 1;
    if n_empties == 7 {
        -shallow_fast::<6>(child, -beta, next_moves, next_presorted, &mut cache.shallow)
    } else {
        -ordered_fast_low(child, next_alpha_n, next_moves, next_presorted, cache)
    }
}

/// 空き 11〜15 マス専用の 6 整数レジスタ ABI カーネルです（ETC・停止検査付き）。
/// 空き 10 マスへ降りた瞬間に非ジェネリックの [`ordered_fast_low`] へ切り替えます。
#[cfg(not(feature = "endgame-pattern-ordering"))]
#[inline(never)]
fn ordered_fast_high<S: FastStop>(
    board: Board,
    alpha_n: u64,
    moves: u64,
    presorted: u64,
    env: &mut LeafEnv<'_, S>,
) -> i32 {
    let alpha = unpack_alpha(alpha_n);
    let n_empties = unpack_empties(alpha_n);
    debug_assert!((11..=MAX_LOCAL_END).contains(&n_empties));
    debug_assert_eq!(board.empty_count(), n_empties);
    let beta = alpha + 1;

    if moves == 0 {
        let passed = board.board_after_pass();
        let next_moves = passed.get_moves();
        if next_moves == 0 {
            return board.final_score();
        }
        env.cache.shallow.nodes += 1;
        return -ordered_fast_high(
            passed,
            pack_alpha_empties(-beta, n_empties),
            next_moves,
            presorted,
            env,
        );
    }

    let slot = env.cache.deep.slot_hi(board_hash(board));
    if let Some(score) = env.cache.deep.probe(slot, board, alpha) {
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
            let next_presorted = without_presorted(presorted, sq);
            env.cache.shallow.nodes += 1;
            if n_empties == 11 {
                -ordered_fast_low(
                    child,
                    pack_alpha_empties(-beta, 10),
                    next_moves,
                    next_presorted,
                    env.cache,
                )
            } else {
                -ordered_fast_high(
                    child,
                    pack_alpha_empties(-beta, n_empties - 1),
                    next_moves,
                    next_presorted,
                    env,
                )
            }
        };
        if n_empties >= 12 && env.stop.stopped() {
            return ABORTED_SCORE;
        }
        env.cache.deep.store(slot, board, n_empties, alpha, score);
        return score;
    }

    let mut list = SmallMoveList::<{ MAX_LOCAL_END as usize }>::new();
    if list.generate(board, moves).is_some() {
        return 64;
    }

    // 空き 11〜15 マスでは子局面（10〜14 マス）を専用の上位 Deep キャッシュで事前照会（ETC）します。
    let mut skipped_upper = -65;
    let mut write = 0usize;
    let len = list.len;
    for i in 0..len {
        // SAFETY: `0..len` は `generate` により初期化済みです。
        let mv = unsafe { list.items.get_unchecked(i).assume_init() };
        let child_slot = env.cache.deep.slot_hi(board_hash(mv.child));
        if let Some(child_score) = env.cache.deep.probe(child_slot, mv.child, -beta) {
            let score = -child_score;
            if score >= beta {
                env.cache.deep.store(slot, board, n_empties, alpha, score);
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
        env.cache
            .deep
            .store(slot, board, n_empties, alpha, skipped_upper);
        return skipped_upper;
    }

    if list.len == 1 {
        // SAFETY: `list.len == 1` のため先頭は初期化済みです。
        let mut action = unsafe { list.items.get_unchecked(0).assume_init() };
        action.next_moves = action.child.get_moves();
        let score = search_ordered_child_high(action, n_empties, beta, presorted, env);
        if n_empties >= 12 && env.stop.stopped() {
            return ABORTED_SCORE;
        }
        let final_score = score.max(skipped_upper);
        env.cache
            .deep
            .store(slot, board, n_empties, alpha, final_score);
        return final_score;
    }

    list.evaluate_moves(
        !(board.player_bits() | board.opponent_bits()),
        &mut env.cache.shallow.nodes,
    );

    let mut best = skipped_upper;
    for from in 0..list.len {
        if n_empties >= 12 && env.stop.stopped() {
            return ABORTED_SCORE;
        }
        let action = if from + 1 < list.len {
            list.take_best(from)
        } else {
            // SAFETY: `from == list.len - 1` は初期化済みです。
            unsafe { list.items.get_unchecked(from).assume_init() }
        };
        let score = search_ordered_child_high(action, n_empties, beta, presorted, env);
        if score >= beta {
            best = score;
            break;
        }
        best = best.max(score);
    }

    if n_empties >= 12 && env.stop.stopped() {
        return ABORTED_SCORE;
    }
    env.cache.deep.store(slot, board, n_empties, alpha, best);
    best
}

/// 共有 TT 境界ノード（空き 12〜15 マス）向けの高速 Null-Window 探索です。
/// 共有 TT の最善手 `tt_move` があれば候補リスト生成前に最優先で試し、
/// ベータカットを起こした手（なければ `64`）を `(score, best_sq)` で返します。
#[cfg(not(feature = "endgame-pattern-ordering"))]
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
    cache.shallow.nodes = 0;
    let mut env = LeafEnv { cache, stop };
    let res = ordered_fast_boundary_inner(board, alpha, moves, empties, tt_move, &mut env);
    *nodes += env.cache.shallow.nodes;
    res
}

#[cfg(not(feature = "endgame-pattern-ordering"))]
#[inline(never)]
fn ordered_fast_boundary_inner<S: FastStop>(
    board: Board,
    alpha: i32,
    moves: u64,
    empties: Empties,
    tt_move: u8,
    env: &mut LeafEnv<'_, S>,
) -> (i32, u8) {
    let n_empties = empties.count();
    let presorted = empties.presorted();
    debug_assert!((7..=MAX_LOCAL_END).contains(&n_empties));
    debug_assert_eq!(board.empty_count(), n_empties);
    let beta = alpha + 1;

    if moves == 0 {
        let passed = board.board_after_pass();
        let next_moves = passed.get_moves();
        if next_moves == 0 {
            return (board.final_score(), 64);
        }
        env.cache.shallow.nodes += 1;
        let score = if n_empties <= 10 {
            -ordered_fast_low(
                passed,
                pack_alpha_empties(-beta, n_empties),
                next_moves,
                presorted,
                env.cache,
            )
        } else {
            -ordered_fast_high(
                passed,
                pack_alpha_empties(-beta, n_empties),
                next_moves,
                presorted,
                env,
            )
        };
        return (score, 64);
    }

    let slot = env.cache.deep.slot(board_hash(board), n_empties);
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
        let next_presorted = without_presorted(presorted, sq);
        env.cache.shallow.nodes += 1;
        let score = search_child_dispatch(child, n_empties, beta, next_moves, next_presorted, env);
        if env.stop.stopped() {
            return (ABORTED_SCORE, 64);
        }
        env.cache.deep.store(slot, board, n_empties, alpha, score);
        return (score, if score >= beta { sq as u8 } else { 64 });
    }

    let mut best = -65;
    let mut rem_moves = moves;
    if tt_move < 64 {
        let bit = 1u64 << tt_move;
        if (moves & bit) != 0 {
            let flips = flip_square(
                usize::from(tt_move),
                board.player_bits(),
                board.opponent_bits(),
            );
            if flips == board.opponent_bits() {
                return (64, tt_move);
            }
            let child = board.after_known_move(bit, flips);
            let next_moves = child.get_moves();
            let next_presorted = without_presorted(presorted, usize::from(tt_move));
            env.cache.shallow.nodes += 1;
            let score =
                search_child_dispatch(child, n_empties, beta, next_moves, next_presorted, env);
            if env.stop.stopped() {
                return (ABORTED_SCORE, 64);
            }
            if score >= beta {
                env.cache.deep.store(slot, board, n_empties, alpha, score);
                return (score, tt_move);
            }
            best = score;
            rem_moves = moves & !bit;
        }
    }

    let mut list = SmallMoveList::<{ MAX_LOCAL_END as usize }>::new();
    if let Some(wipeout_sq) = list.generate(board, rem_moves) {
        return (64, wipeout_sq);
    }

    if n_empties >= 11 {
        let mut write = 0usize;
        let len = list.len;
        for i in 0..len {
            // SAFETY: `0..len` は `generate` により初期化済みです。
            let mv = unsafe { list.items.get_unchecked(i).assume_init() };
            let child_slot = env.cache.deep.slot_hi(board_hash(mv.child));
            if let Some(child_score) = env.cache.deep.probe(child_slot, mv.child, -beta) {
                let score = -child_score;
                if score >= beta {
                    env.cache.deep.store(slot, board, n_empties, alpha, score);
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
            env.cache.deep.store(slot, board, n_empties, alpha, best);
            return (best, 64);
        }
    }

    let mut best_sq = 64u8;
    if list.len == 1 {
        // SAFETY: `list.len == 1` のため先頭は初期化済みです。
        let mut action = unsafe { list.items.get_unchecked(0).assume_init() };
        action.next_moves = action.child.get_moves();
        let next_presorted = without_presorted(presorted, usize::from(action.square));
        env.cache.shallow.nodes += 1;
        let score = search_child_dispatch(
            action.child,
            n_empties,
            beta,
            action.next_moves,
            next_presorted,
            env,
        );
        if env.stop.stopped() {
            return (ABORTED_SCORE, 64);
        }
        if score >= beta {
            best = score;
            best_sq = action.square;
        } else {
            best = best.max(score);
        }
        env.cache.deep.store(slot, board, n_empties, alpha, best);
        return (best, best_sq);
    }

    list.evaluate_moves(
        !(board.player_bits() | board.opponent_bits()),
        &mut env.cache.shallow.nodes,
    );

    for from in 0..list.len {
        if env.stop.stopped() {
            return (ABORTED_SCORE, 64);
        }
        let action = if from + 1 < list.len {
            list.take_best(from)
        } else {
            // SAFETY: `from == list.len - 1` は初期化済みです。
            unsafe { list.items.get_unchecked(from).assume_init() }
        };
        let next_presorted = without_presorted(presorted, usize::from(action.square));
        env.cache.shallow.nodes += 1;
        let score = search_child_dispatch(
            action.child,
            n_empties,
            beta,
            action.next_moves,
            next_presorted,
            env,
        );
        if env.stop.stopped() {
            return (ABORTED_SCORE, 64);
        }
        if score >= beta {
            best = score;
            best_sq = action.square;
            break;
        }
        best = best.max(score);
    }

    env.cache.deep.store(slot, board, n_empties, alpha, best);
    (best, best_sq)
}

#[cfg(not(feature = "endgame-pattern-ordering"))]
#[inline(always)]
fn search_ordered_child_high<S: FastStop>(
    action: EndMove,
    n_empties: u8,
    beta: i32,
    presorted: u64,
    env: &mut LeafEnv<'_, S>,
) -> i32 {
    let next_presorted = without_presorted(presorted, usize::from(action.square));
    env.cache.shallow.nodes += 1;
    if n_empties == 11 {
        -ordered_fast_low(
            action.child,
            pack_alpha_empties(-beta, 10),
            action.next_moves,
            next_presorted,
            env.cache,
        )
    } else {
        -ordered_fast_high(
            action.child,
            pack_alpha_empties(-beta, n_empties - 1),
            action.next_moves,
            next_presorted,
            env,
        )
    }
}

#[cfg(not(feature = "endgame-pattern-ordering"))]
#[inline(always)]
fn search_child_dispatch<S: FastStop>(
    child: Board,
    n_empties: u8,
    beta: i32,
    next_moves: u64,
    next_presorted: u64,
    env: &mut LeafEnv<'_, S>,
) -> i32 {
    if n_empties == 7 {
        -shallow_fast::<6>(
            child,
            -beta,
            next_moves,
            next_presorted,
            &mut env.cache.shallow,
        )
    } else if n_empties <= 11 {
        -ordered_fast_low(
            child,
            pack_alpha_empties(-beta, n_empties - 1),
            next_moves,
            next_presorted,
            env.cache,
        )
    } else {
        -ordered_fast_high(
            child,
            pack_alpha_empties(-beta, n_empties - 1),
            next_moves,
            next_presorted,
            env,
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

        let mut list = SmallMoveList::<{ MAX_LOCAL_END as usize }>::new();
        if list.generate(board, moves).is_some() {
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

        self.count_work(list.len as u64)?;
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
    // 値域は 0..=18 のため `u8`（64 バイト＝1 キャッシュライン）に収め、L1 データキャッシュ専有を抑えます。
    #[rustfmt::skip]
    const SQUARE_VALUE: [u8; 64] = [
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
    let sq_value = i32::from(unsafe { *SQUARE_VALUE.get_unchecked(sq) });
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

/// ゼロ初期化コストを省いた空き `CAP` マス以下専用の固定長候補手リストです。
struct SmallMoveList<const CAP: usize = { MAX_LOCAL_END as usize }> {
    items: [MaybeUninit<EndMove>; CAP],
    len: usize,
}

impl<const CAP: usize> SmallMoveList<CAP> {
    #[inline(always)]
    fn new() -> Self {
        Self {
            items: [const { MaybeUninit::uninit() }; CAP],
            len: 0,
        }
    }

    /// 全合法手の反転マスクと子局面だけを生成します。相手石を全滅させる手を見つけた場合は即座にそのマス番号 `Some(sq)` を返します。
    #[inline(always)]
    fn generate(&mut self, board: Board, mut moves: u64) -> Option<u8> {
        let player = board.player_bits();
        let opponent = board.opponent_bits();
        let flip_ctx = BoardFlipCtx::new(player, opponent);
        while moves != 0 {
            let sq = moves.trailing_zeros() as usize;
            let bit = 1u64 << sq;
            moves &= moves - 1;
            let flips = flip_ctx.flip1(sq);
            if flips == opponent {
                return Some(sq as u8);
            }
            debug_assert!(self.len < CAP);
            // SAFETY: 空きマスは最大 `CAP` 個のため、合法手数も必ず収まります。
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
        None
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

    /// 全候補手の合法手マスクと高速終盤オーダリングスコアを計算し、評価した候補手数をノード数へ計上します。
    /// 同じ相手合法手数帯では孤立 1 空きマス（周囲 8 マスに他の空きがない手止まり確定マス）を
    /// `+4096`（合法手数 1 段階 `16384` 未満・隅確定辺石 2 段分）だけ優先します。
    #[cfg(not(feature = "endgame-pattern-ordering"))]
    #[inline(always)]
    fn evaluate_moves(&mut self, empty: u64, nodes: &mut u64) {
        let isolated = super::shallow::isolated_empties(empty);
        *nodes += self.len as u64;
        for mv in self.as_mut_slice() {
            let sq = usize::from(mv.square);
            let next_moves = mv.child.get_moves();
            mv.next_moves = next_moves;
            mv.ordering = endgame_ordering_sq(mv.child, next_moves, sq)
                + ((((isolated >> sq) & 1) as i32) << 12);
        }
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
