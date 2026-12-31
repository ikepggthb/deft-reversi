//! 終盤ローカル境界（空き 12〜15 マス）の Null-Window 専用高速探索経路です。

use super::*;
use crate::board::flip::BoardFlipCtx;
#[cfg(not(feature = "endgame-pattern-ordering"))]
use std::mem::MaybeUninit;

impl Context {
    /// 選択的終盤（`selective`）における空き 12 マス専用 Null-Window 高速経路です。
    /// スレッドローカル `DeepCache` を最優先照会し、共有 TT・ProbCut・ローカル終盤カーネルを順に適用します。
    #[inline(never)]
    pub(super) fn nws_12_selective(
        &mut self,
        board: Board,
        state: Option<&EvalState>,
        alpha: i32,
        spec: SearchSpec,
        cut_node: bool,
    ) -> Result<i32, Aborted> {
        let beta = alpha + 1;
        // スレッドローカル Deep キャッシュは厳密完全読み結果のみを保持しているため、
        // 共有 TT アクセス・ProbCut 評価よりも先に L2 キャッシュで即座に照会します。
        if let Some(score) = self.end_cache.deep_probe_hi(board, alpha) {
            self.stats.tt_hits += 1;
            self.stats.tt_cuts += 1;
            return Ok(score);
        }
        let (tt_idx, tt_sig) = self.runtime.table.slot(board);
        self.runtime.table.prefetch_index(tt_idx);
        let moves = board.get_moves();
        if moves == 0 {
            if board.get_opponent_moves() == 0 {
                self.stats.leaves += 1;
                return Ok(board.final_score());
            }
            let passed_state = state.map(EvalState::passed);
            return self
                .nws_node(
                    board.board_after_pass(),
                    passed_state.as_ref(),
                    -beta,
                    spec,
                    !cut_node,
                )
                .map(|s| -s);
        }
        let opponent = board.opponent_bits();
        let flip_ctx = BoardFlipCtx::new(board.player_bits(), opponent);
        let mut rem = moves;
        while rem != 0 {
            let sq = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            if flip_ctx.flip1(sq) == opponent {
                self.stats.leaves += 1;
                return Ok(64);
            }
        }
        let mut known_lower = -64;
        if let Some(entry) = self.runtime.table.get_slot(tt_idx, tt_sig) {
            self.stats.tt_hits += 1;
            if tree::entry_fits(entry, spec, 0) {
                let lower = i32::from(entry.lower);
                let upper = i32::from(entry.upper);
                if upper <= alpha {
                    self.stats.tt_cuts += 1;
                    return Ok(upper);
                }
                if lower >= beta || lower == upper {
                    self.stats.tt_cuts += 1;
                    return Ok(lower);
                }
                known_lower = lower;
            }
        }
        let mut hints = super::endgame::E12EvalHints::new();
        if spec.probcut {
            let owned;
            let st = match state {
                Some(s) => s,
                None => {
                    owned = EvalState::from_board(board);
                    &owned
                }
            };
            if let Some(score) = self.probcut(probcut::ProbCutQuery {
                board,
                state: st,
                depth: spec.depth,
                alpha,
                beta,
                exact: true,
                moves,
                strict_probcut: false,
                hints: Some(&mut hints),
                cut_node: true,
                skip_fail_high: false,
            })? {
                return Ok(score);
            }
        }
        let (score, subtree_nodes) =
            self.tail_score_entered_with_moves_and_hints(board, alpha, beta, moves, &hints)?;
        let final_score = score.max(known_lower);
        // 小規模サブツリーはローカル Deep キャッシュに任せて共有 TT のキャッシュライン競合・追い出しを防ぎます。
        let min_tt_nodes = if self.abdada.active { 64 } else { 256 };
        if subtree_nodes >= min_tt_nodes {
            self.store_nws_at(tt_idx, tt_sig, final_score, alpha, beta, 64, spec, 0);
        }
        Ok(final_score)
    }

    /// 共有 TT 境界（空き `leaf_max` = 13〜15 マス）の厳密 Null-Window 専用パスです。
    /// まずスレッドローカル Deep キャッシュを確認し、未ヒットなら共有 TT を参照して `tt_move` を
    /// `ordered_fast_boundary` へ引き継ぎます。64 ノード以上のサブツリーのみ共有 TT へ書き戻します。
    #[cfg(not(feature = "endgame-pattern-ordering"))]
    #[inline(never)]
    pub(super) fn nws_leaf_boundary_exact(
        &mut self,
        board: Board,
        alpha: i32,
        spec: SearchSpec,
        n_empties: u8,
    ) -> Result<i32, Aborted> {
        use super::endgame::ordered_fast_boundary;
        use super::endgame::parity::Empties;

        const BOUNDARY_TT_MIN_NODES: u64 = 64;

        let beta = alpha + 1;
        self.end_cache.prepare(self.runtime.cache_threads);
        if let Some(score) = self.end_cache.deep_probe_hi(board, alpha) {
            return Ok(score);
        }

        let (tt_idx, tt_sig) = self.runtime.table.slot(board);
        let cached = self.runtime.table.get_slot(tt_idx, tt_sig);
        let mut known_lower = -64;
        if let Some(entry) = cached {
            self.stats.tt_hits += 1;
            if tree::entry_fits(entry, spec, 0) {
                let lower = i32::from(entry.lower);
                let upper = i32::from(entry.upper);
                if upper <= alpha {
                    self.stats.tt_cuts += 1;
                    return Ok(upper);
                }
                if lower >= beta || lower == upper {
                    self.stats.tt_cuts += 1;
                    return Ok(lower);
                }
                known_lower = lower;
            }
        }

        let moves = board.get_moves();
        let tt_move = cached.map_or(64, |e| e.best);
        let empties = Empties::from_mask(!(board.player_bits() | board.opponent_bits()));
        debug_assert_eq!(empties.count(), n_empties);
        let mut child_nodes = 0u64;
        let (score, best_sq) = if self.abdada.active {
            let stop = super::endgame::AbdadaStop {
                reason: &self.runtime.control.reason,
                epoch: self.abdada.epoch_ref(),
                bound: self.abdada.bound_epoch,
            };
            ordered_fast_boundary(
                board,
                alpha,
                moves,
                empties,
                tt_move,
                &mut self.end_cache,
                &mut child_nodes,
                &stop,
            )
        } else {
            ordered_fast_boundary(
                board,
                alpha,
                moves,
                empties,
                tt_move,
                &mut self.end_cache,
                &mut child_nodes,
                &super::endgame::NeverStop,
            )
        };
        let prev_bucket = self.stats.nodes >> 8;
        self.stats.nodes += child_nodes;
        if super::endgame::is_aborted_score(score)
            || self.runtime.control.reason.load(Ordering::Relaxed) != 0
            || self.abdada.epoch_ended()
            || ((self.stats.nodes >> 8) != prev_bucket && self.aborted())
        {
            return Err(Aborted);
        }
        let final_score = score.max(known_lower);
        if child_nodes >= BOUNDARY_TT_MIN_NODES {
            self.store_nws_at(
                tt_idx,
                tt_sig,
                final_score,
                alpha,
                beta,
                if final_score >= beta { best_sq } else { 64 },
                spec,
                0,
            );
        }
        Ok(final_score)
    }

    /// 空き 13 マス（`LOCAL_END_MAX + 1`）の厳密 Null-Window 融合パスです。
    /// 子盤面生成・ローカル Deep キャッシュ ETC・`ordered_fast` への直接受け渡しを 1 パスで処理します。
    #[cfg(not(feature = "endgame-pattern-ordering"))]
    #[inline(never)]
    pub(super) fn nws_pre_leaf_exact(
        &mut self,
        board: Board,
        alpha: i32,
        spec: SearchSpec,
        n_empties: u8,
    ) -> Result<i32, Aborted> {
        use super::endgame::parity::Empties;
        use super::endgame::{LOCAL_END_MAX, endgame_ordering_sq, ordered_fast};
        use crate::board::flip::flip_square;

        const MAX_PRE_LEAF: usize = LOCAL_END_MAX as usize + 1;
        const BOUNDARY_TT_MIN_NODES: u64 = 64;

        #[derive(Clone, Copy)]
        struct PreLeafMove {
            child: Board,
            next_moves: u64,
            ordering: i32,
            square: u8,
        }

        debug_assert_eq!(n_empties, LOCAL_END_MAX + 1);
        let beta = alpha + 1;
        let (tt_idx, tt_sig) = self.runtime.table.slot(board);
        self.runtime.table.prefetch_index(tt_idx);

        let moves = board.get_moves();
        if moves == 0 {
            if board.get_opponent_moves() == 0 {
                self.stats.leaves += 1;
                return Ok(board.final_score());
            }
            let passed = board.board_after_pass();
            self.enter()?;
            if let Some(score) =
                crate::board::stability::null_window_upper_with_empties(passed, n_empties, -beta)
            {
                self.stats.stability_cuts += 1;
                return Ok(-score);
            }
            return self
                .nws_pre_leaf_exact(passed, -beta, spec, n_empties)
                .map(|s| -s);
        }

        let player = board.player_bits();
        let opponent = board.opponent_bits();
        let cached = self.runtime.table.get_slot(tt_idx, tt_sig);
        let mut known_lower = -64;
        if let Some(entry) = cached {
            self.stats.tt_hits += 1;
            if tree::entry_fits(entry, spec, 0) {
                let lower = i32::from(entry.lower);
                let upper = i32::from(entry.upper);
                if upper <= alpha {
                    self.stats.tt_cuts += 1;
                    return Ok(upper);
                }
                if lower >= beta || lower == upper {
                    self.stats.tt_cuts += 1;
                    return Ok(lower);
                }
                known_lower = lower;
            }
        }

        self.end_cache.prepare(self.runtime.cache_threads);
        let empties_mask = Empties::from_mask(!(player | opponent));
        let nodes_before = self.stats.nodes;

        if moves.is_power_of_two() {
            let sq = moves.trailing_zeros() as usize;
            let flips = flip_square(sq, player, opponent);
            if flips == opponent {
                self.stats.leaves += 1;
                return Ok(64);
            }
            let child = board.after_known_move(moves, flips);
            let next_moves = child.get_moves();
            let mut child_nodes = 1u64;
            let score = -ordered_fast(
                child,
                -beta,
                next_moves,
                empties_mask.without(sq),
                &mut self.end_cache,
                &mut child_nodes,
            );
            let prev_bucket = self.stats.nodes >> 8;
            self.stats.nodes += child_nodes;
            if (self.stats.nodes >> 8) != prev_bucket && self.aborted() {
                return Err(Aborted);
            }
            let final_score = score.max(known_lower);
            let best_sq = if score >= beta {
                self.stats.beta_cuts += 1;
                sq as u8
            } else {
                64
            };
            if self.stats.nodes.saturating_sub(nodes_before) >= BOUNDARY_TT_MIN_NODES {
                self.store_nws_at(tt_idx, tt_sig, final_score, alpha, beta, best_sq, spec, 0);
            }
            return Ok(final_score);
        }

        let flip_ctx = BoardFlipCtx::new(player, opponent);
        let mut items = [const { MaybeUninit::<PreLeafMove>::uninit() }; MAX_PRE_LEAF];
        let mut count = 0usize;
        let mut rem_moves = moves;
        while rem_moves != 0 {
            let sq = rem_moves.trailing_zeros() as usize;
            let bit = 1u64 << sq;
            rem_moves &= rem_moves - 1;
            let flips = flip_ctx.flip1(sq);
            if flips == opponent {
                self.stats.leaves += 1;
                return Ok(64);
            }
            let child = board.after_known_move(bit, flips);
            debug_assert!(count < MAX_PRE_LEAF);
            // SAFETY: 空き `n_empties == MAX_PRE_LEAF` のため合法手数は必ず収まります。
            unsafe {
                items.get_unchecked_mut(count).write(PreLeafMove {
                    child,
                    next_moves: 0,
                    ordering: 0,
                    square: sq as u8,
                });
            }
            count += 1;
        }
        // SAFETY: `0..count` はすべて初期化済みです。
        let list = unsafe {
            std::slice::from_raw_parts_mut(items.as_mut_ptr() as *mut PreLeafMove, count)
        };

        // スレッドローカル Deep キャッシュによる ETC。
        let mut skipped_upper = -65;
        let mut write = 0usize;
        for i in 0..count {
            let mv = list[i];
            if let Some(child_score) = self.end_cache.deep_probe_hi(mv.child, -beta) {
                let score = -child_score;
                self.stats.tt_cuts += 1;
                if score >= beta {
                    self.store_nws_at(
                        tt_idx,
                        tt_sig,
                        score.max(known_lower),
                        alpha,
                        beta,
                        mv.square,
                        spec,
                        0,
                    );
                    return Ok(score);
                }
                skipped_upper = skipped_upper.max(score);
                continue;
            }
            if write != i {
                list[write] = mv;
            }
            write += 1;
        }
        if write == 0 {
            let score = skipped_upper.max(known_lower);
            self.store_nws_at(tt_idx, tt_sig, score, alpha, beta, 64, spec, 0);
            return Ok(score);
        }

        let tt_move = cached.map_or(64, |e| e.best);
        let mut best_score = skipped_upper;
        let mut best_sq = 64u8;
        let mut rem_count = write;

        if tt_move < 64 {
            let mut found = None;
            for (i, mv) in list[..rem_count].iter().enumerate() {
                if mv.square == tt_move {
                    found = Some(i);
                    break;
                }
            }
            if let Some(index) = found {
                let mv = list[index];
                rem_count -= 1;
                list[index] = list[rem_count];
                let next_moves = mv.child.get_moves();
                let mut child_nodes = 1u64;
                let score = -ordered_fast(
                    mv.child,
                    -beta,
                    next_moves,
                    empties_mask.without(usize::from(mv.square)),
                    &mut self.end_cache,
                    &mut child_nodes,
                );
                let prev_bucket = self.stats.nodes >> 8;
                self.stats.nodes += child_nodes;
                if (self.stats.nodes >> 8) != prev_bucket && self.aborted() {
                    return Err(Aborted);
                }
                if score >= beta {
                    self.stats.beta_cuts += 1;
                    let final_score = score.max(known_lower);
                    if self.stats.nodes.saturating_sub(nodes_before) >= BOUNDARY_TT_MIN_NODES {
                        self.store_nws_at(
                            tt_idx,
                            tt_sig,
                            final_score,
                            alpha,
                            beta,
                            mv.square,
                            spec,
                            0,
                        );
                    }
                    return Ok(final_score);
                }
                best_score = best_score.max(score);
            }
        }

        let rem = &mut list[..rem_count];
        if rem_count == 1 {
            let mv = rem[0];
            let next_moves = mv.child.get_moves();
            let mut child_nodes = 1u64;
            let score = -ordered_fast(
                mv.child,
                -beta,
                next_moves,
                empties_mask.without(usize::from(mv.square)),
                &mut self.end_cache,
                &mut child_nodes,
            );
            let prev_bucket = self.stats.nodes >> 8;
            self.stats.nodes += child_nodes;
            if (self.stats.nodes >> 8) != prev_bucket && self.aborted() {
                return Err(Aborted);
            }
            if score > best_score {
                best_score = score;
                if score >= beta {
                    self.stats.beta_cuts += 1;
                    best_sq = mv.square;
                }
            }
        } else if rem_count > 1 {
            self.count_work(rem_count as u64)?;
            let isolated = super::endgame::isolated_empties(!(player | opponent));
            let second = cached.map_or(64, |e| e.second);
            for mv in rem.iter_mut() {
                let sq = usize::from(mv.square);
                let next_moves = mv.child.get_moves();
                mv.next_moves = next_moves;
                let mut ord = endgame_ordering_sq(mv.child, next_moves, sq)
                    + ((((isolated >> sq) & 1) as i32) << 12);
                if mv.square == second {
                    ord += tree::ORDERING_TT / 2;
                }
                mv.ordering = ord;
            }
            for from in 0..rem_count {
                // SAFETY: `rem` は長さ `rem_count` の初期化済みスライスであり、`from < rem_count` の範囲内で
                // 選択ソートにより最大オーダリング手を取り出しています。
                let mv = unsafe {
                    let first = rem.as_mut_ptr().add(from);
                    let end = first.add(rem_count - from);
                    let mut best = first;
                    let mut best_ord = (*first).ordering;
                    let mut ptr = first.add(1);
                    while ptr < end {
                        let ord = (*ptr).ordering;
                        if ord > best_ord {
                            best_ord = ord;
                            best = ptr;
                        }
                        ptr = ptr.add(1);
                    }
                    let chosen = *best;
                    *best = *first;
                    chosen
                };
                let mut child_nodes = 1u64;
                let score = -ordered_fast(
                    mv.child,
                    -beta,
                    mv.next_moves,
                    empties_mask.without(usize::from(mv.square)),
                    &mut self.end_cache,
                    &mut child_nodes,
                );
                let prev_bucket = self.stats.nodes >> 8;
                self.stats.nodes += child_nodes;
                if (self.stats.nodes >> 8) != prev_bucket && self.aborted() {
                    return Err(Aborted);
                }
                if score > best_score {
                    best_score = score;
                    if score >= beta {
                        self.stats.beta_cuts += 1;
                        best_sq = mv.square;
                        break;
                    }
                }
            }
        }

        if self.runtime.control.reason.load(Ordering::Relaxed) != 0 {
            return Err(Aborted);
        }
        let final_score = best_score.max(skipped_upper).max(known_lower);
        if self.stats.nodes.saturating_sub(nodes_before) >= BOUNDARY_TT_MIN_NODES {
            self.store_nws_at(
                tt_idx,
                tt_sig,
                final_score,
                alpha,
                beta,
                if final_score >= beta { best_sq } else { 64 },
                spec,
                0,
            );
        }
        Ok(final_score)
    }
}
