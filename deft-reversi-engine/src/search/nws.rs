//! 中盤および広域終盤の Null-Window 探索（[`Context::nws_node`]）および浅い簡易探索（[`Context::simple_search`]）です。

use super::endgame::endgame_ordering as fast_endgame_ordering;
use super::*;
use crate::board::flip::BoardFlipCtx;
use std::mem::MaybeUninit;

/// 中盤の選択的 Null-Window 葉近傍（`depth == 2 / 3`）における静的 Futility / Reverse Futility の
/// マージン（石数、`(depth2, depth3)`）を選択率品質に応じて返します。
///
/// ProbCut の最小適用深さ（`depth >= 4`）直下にある `depth == 2 / 3` は通常探索のままでは
/// 窓外へ大きく外れた枝まで全展開するため、`MidCache` ミス時に `EvalCache` 経由の静的評価が
/// `[alpha - margin, beta + margin]` の外側にあれば即座に枝刈りします。
/// XOT 等時間 1 秒対局 240 局（調整 120 局 + 未見評価 120 局）で `(8, 12)` が
/// `88勝 80分 72敗`（勝率 53.3%、+23 Elo、平均石差 +0.18）かつ 1T/20T 固定深さ -17〜18% を達成し、
/// `(6, 10)` は -23 Elo へ悪化したため `83%/85%` は `(8, 12)`、`95%` は安全側の `(12, 16)`、
/// `98%/99%/100%` は無効としています。
#[inline(always)]
const fn midgame_futility_margins(quality: u8) -> (i32, i32) {
    if quality == 0 {
        (0, 0)
    } else if quality <= 2 {
        // Percent83 / Percent85
        (8, 12)
    } else if quality == 3 {
        // Percent95
        (12, 16)
    } else {
        // Percent98 / Percent99
        (0, 0)
    }
}

/// 中盤の選択的 Non-PV ノードにおける LMR（Late Move Reductions）の深さ削減量を返します。
///
/// オセロは 1 手ごとの葉パリティ振動が大きいため、奇数の削減量ではパリティ反転による偽の
/// fail-high 再探索と評価誤差が増えます。
/// - `allow_deep_lmr`（中盤単体探索）かつ `depth >= 12`・7 手目以降（`move_index >= 6`）・候補 7 手以上:
///   `reduction = 4`（パリティ保存）。1T 決定論的計測（`mid150` L18 / `mid40` L21）で参照解 MAE の悪化ゼロ
///   （一致率 88.0% → 88.7%）のまま 1T 約 -2.2%、20T L21 で追加約 -5% 高速化することを確認しました。
///   終盤ジョブ直前の中盤準備探索（`d6〜d28@83%`）では置換表充填密度を保つため 2 段目を抑止します。
/// - `depth >= 6`・4 手目以降（`move_index >= 3`）・候補 4 手以上: `reduction = 2`（パリティ保存）。
#[inline(always)]
pub(super) const fn midgame_lmr_reduction(
    depth: u8,
    move_index: usize,
    total_moves: usize,
    allow_deep_lmr: bool,
) -> u8 {
    if allow_deep_lmr && depth >= 12 && move_index >= 6 && total_moves >= 7 {
        4
    } else if depth >= 6 && move_index >= 3 && total_moves >= 4 {
        2
    } else {
        0
    }
}

impl Context {
    /// Null-Window（幅 1 の窓 `[alpha, alpha + 1]`）専用の高速探索ノードです。
    /// PV（`Line`、272 バイト）の構築や固定配列のゼロ初期化を省き、スコア（`i32`）だけを返します。
    pub(super) fn nws_node(
        &mut self,
        board: Board,
        state: Option<&EvalState>,
        alpha: i32,
        spec: SearchSpec,
        cut_node: bool,
    ) -> Result<i32, Aborted> {
        let beta = alpha + 1;
        let SearchSpec {
            depth,
            exact,
            probcut: allow_probcut,
            strict_probcut,
        } = spec;

        if !exact && (1..tree::SIMPLE_SEARCH_DEPTH).contains(&depth) {
            let owned;
            let st = match state {
                Some(s) => s,
                None => {
                    owned = EvalState::from_board(board);
                    &owned
                }
            };
            return self.simple_search(board, st, alpha, depth, allow_probcut, strict_probcut);
        }

        self.enter()?;
        let empties = board.empty_count();
        let leaf_max = self.exact_leaf_max();
        let pc_min = self.active_endgame_probcut_min();
        if exact && empties <= leaf_max && (!self.is_selective() || empties < pc_min) {
            #[cfg(not(feature = "endgame-pattern-ordering"))]
            if empties == leaf_max
                && (leaf_max > super::endgame::LOCAL_END_MAX || self.abdada.active)
                && !self.node_limited
            {
                return self.nws_leaf_boundary_exact(board, alpha, spec, empties);
            }
            #[cfg(feature = "endgame-pattern-ordering")]
            if empties == super::endgame::LOCAL_END_MAX
                && let Some(st) = state
            {
                self.end_ordering[1] = Some((board, *st));
            }
            return self.tail_score_entered(board, alpha, beta);
        }

        if exact
            && let Some(score) =
                crate::board::stability::null_window_upper_with_empties(board, empties, alpha)
        {
            self.stats.stability_cuts += 1;
            return Ok(score);
        }

        if self.abdada.active
            && !self.abdada.in_shallow
            && self.quality_override == 0
            && (exact || (allow_probcut && !strict_probcut))
            && (!self.abdada.ancestors.is_empty() || self.abdada.speculation.is_some())
            && self.abdada.ancestors.is_check_due(self.stats.nodes)
        {
            let q = if allow_probcut {
                self.active_quality(strict_probcut)
            } else {
                0
            };
            if self.check_abdada_unwind(q, exact) {
                return Ok(0);
            }
        }

        if exact && empties == super::endgame::LOCAL_END_MAX && self.is_selective() {
            return self.nws_12_selective(board, state, alpha, spec, cut_node);
        }

        #[cfg(not(feature = "endgame-pattern-ordering"))]
        if exact
            && leaf_max == super::endgame::LOCAL_END_MAX
            && empties == super::endgame::LOCAL_END_MAX + 1
            && (!self.is_selective() || empties < pc_min)
            && !self.node_limited
            && !self.abdada.active
        {
            return self.nws_pre_leaf_exact(board, alpha, spec, empties);
        }

        if depth == 0 {
            self.stats.leaves += 1;
            let owned;
            let st = match state {
                Some(s) => s,
                None => {
                    owned = EvalState::from_board(board);
                    &owned
                }
            };
            return Ok(self.evaluate(board, st));
        }

        // 親 TT のメモリレイテンシを合法手生成の後ろへ隠すため先にプリフェッチします。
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

        let player = board.player_bits();
        let opponent = board.opponent_bits();
        let selective = self.is_selective();
        let use_main_etc = if exact {
            empties >= super::endgame::LOCAL_END_MAX + 2
                || (empties == leaf_max + 1 && selective && leaf_max >= pc_min)
        } else {
            depth >= tree::MIDGAME_ETC_DEPTH
        };
        let use_local_etc =
            exact && empties == leaf_max + 1 && !use_main_etc && (!selective || leaf_max < pc_min);

        let quality = if allow_probcut {
            self.active_quality(strict_probcut)
        } else {
            0
        };
        // ProbCut が構造上発生し得ない浅い帯（`empties <= pc_min`）のみ静的に
        // `quality = 0`（完全読み）として TT へ保存する。それより深い帯での動的昇格は
        // 速度寄与がなく、1 箇所の追跡漏れで完全読み誤答を招くため行わない。
        let exact_children = exact && empties <= pc_min;
        let store_quality = if exact_children { 0 } else { quality };
        let use_mid_cache = !exact && !allow_probcut;
        let mut mid_slot: Option<usize> = None;
        let mut mid_best = 64u8;
        let mut known_lower = -64;

        let flip_ctx = BoardFlipCtx::new(player, opponent);
        let mut raw_candidates = [const { MaybeUninit::<Candidate>::uninit() }; 64];
        let mut child_tt_slots = [const { MaybeUninit::<(usize, u64)>::uninit() }; 64];
        let mut raw_count = 0usize;
        let mut remaining = moves;
        while remaining != 0 {
            let sq = remaining.trailing_zeros() as usize;
            let bit = 1u64 << sq;
            remaining &= remaining - 1;
            let flips = flip_ctx.flip1(sq);
            if flips == opponent {
                self.stats.leaves += 1;
                return Ok(64);
            }
            if use_main_etc {
                let child = board.after_known_move(bit, flips);
                let c_slot = self.runtime.table.slot(child);
                self.runtime.table.prefetch_index(c_slot.0);
                // SAFETY: 合法手数は最大 64 です。
                unsafe {
                    child_tt_slots.get_unchecked_mut(raw_count).write(c_slot);
                }
            }
            // SAFETY: 合法手数は最大 64 です。
            unsafe {
                raw_candidates
                    .get_unchecked_mut(raw_count)
                    .write(Candidate {
                        square: Square::lowest(bit),
                        flips,
                        ordering: 0,
                    });
            }
            raw_count += 1;
        }

        if use_mid_cache {
            let (ms, bounds, mb) = self.end_cache.mid.probe(board, depth);
            mid_slot = Some(ms);
            mid_best = mb;
            if let Some((lower, upper)) = bounds {
                if upper <= alpha {
                    self.stats.tt_cuts += 1;
                    return Ok(upper);
                }
                if lower >= beta || lower == upper {
                    self.stats.tt_cuts += 1;
                    return Ok(lower);
                }
                known_lower = known_lower.max(lower);
            }
        }
        let cached = self.runtime.table.get_slot(tt_idx, tt_sig);
        if let Some(entry) = cached {
            self.stats.tt_hits += 1;
            if tree::entry_fits(entry, spec, store_quality) {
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
                if entry.quality == 0 && lower > known_lower {
                    known_lower = lower;
                }
            }
        }

        // 子 TT / スレッドローカル Deep キャッシュによる ETC（Enhanced Transposition Cutoff）
        // SAFETY: `0..raw_count` はすべて初期化済みです。
        let candidates_slice = unsafe {
            std::slice::from_raw_parts_mut(raw_candidates.as_mut_ptr() as *mut Candidate, raw_count)
        };
        let mut count = raw_count;
        let mut skipped_upper = -65;
        let mut prior_cut: Option<(u8, u8, i32)> = None;
        let mut tt_move_etc_failed_low = false;
        let cached_best_for_etc = cached.map_or(64, |e| e.best);

        if use_main_etc {
            let mut write = 0usize;
            for i in 0..raw_count {
                let cand = candidates_slice[i];
                // SAFETY: `use_main_etc` 時は `0..raw_count` の `child_tt_slots` が初期化済みです。
                let (c_idx, c_sig) = unsafe { child_tt_slots.get_unchecked(i).assume_init() };
                self.count_work(1)?;
                if let Some(entry) = self.runtime.table.get_slot(c_idx, c_sig)
                    && entry.exact_mode == exact
                    && entry.depth == depth - 1
                {
                    let lower = -i32::from(entry.upper);
                    let upper = -i32::from(entry.lower);
                    let usable = if exact_children {
                        entry.quality == 0
                    } else {
                        entry.quality == quality
                            || entry.quality == 0
                            || (quality != 0 && entry.quality > quality)
                    };
                    if usable {
                        if lower >= beta {
                            self.stats.tt_cuts += 1;
                            let final_score = lower.max(known_lower);
                            self.store_nws_caches(
                                mid_slot,
                                tt_idx,
                                tt_sig,
                                board,
                                final_score,
                                alpha,
                                beta,
                                cand.square.index(),
                                spec,
                                store_quality,
                            );
                            return Ok(lower);
                        }
                        if upper <= alpha {
                            if cand.square.index() == cached_best_for_etc {
                                tt_move_etc_failed_low = true;
                            }
                            self.stats.tt_cuts += 1;
                            skipped_upper = skipped_upper.max(upper);
                            continue;
                        }
                        if entry.quality == 0 && lower > known_lower {
                            known_lower = lower;
                        }
                    } else if lower >= beta {
                        let better = match prior_cut {
                            None => true,
                            Some((_, best_q, best_score)) => {
                                entry.quality > best_q
                                    || (entry.quality == best_q && lower > best_score)
                            }
                        };
                        if better {
                            prior_cut = Some((cand.square.index(), entry.quality, lower));
                        }
                    }
                }
                if exact
                    && empties == leaf_max + 1
                    && let Some(child_score) = self
                        .end_cache
                        .deep_probe_hi(board.after_known_move(cand.square.bit(), cand.flips), -beta)
                {
                    let score = -child_score;
                    self.stats.tt_cuts += 1;
                    if score >= beta {
                        self.store_nws_at(
                            tt_idx,
                            tt_sig,
                            score,
                            alpha,
                            beta,
                            cand.square.index(),
                            spec,
                            0,
                        );
                        return Ok(score);
                    }
                    skipped_upper = skipped_upper.max(score);
                    continue;
                }
                if use_mid_cache
                    && let Some((c_lo, c_hi)) = self.end_cache.mid.probe_child(
                        board.after_known_move(cand.square.bit(), cand.flips),
                        depth - 1,
                    )
                {
                    let lower = -c_hi;
                    let upper = -c_lo;
                    if lower >= beta {
                        self.stats.tt_cuts += 1;
                        let final_score = lower.max(known_lower);
                        self.store_nws_caches(
                            mid_slot,
                            tt_idx,
                            tt_sig,
                            board,
                            final_score,
                            alpha,
                            beta,
                            cand.square.index(),
                            spec,
                            store_quality,
                        );
                        return Ok(lower);
                    }
                    if upper <= alpha {
                        self.stats.tt_cuts += 1;
                        skipped_upper = skipped_upper.max(upper);
                        continue;
                    }
                    known_lower = known_lower.max(lower);
                }
                candidates_slice[write] = cand;
                write += 1;
            }
            count = write;
            if count == 0 {
                let score = skipped_upper.max(known_lower);
                self.store_nws_caches(
                    mid_slot,
                    tt_idx,
                    tt_sig,
                    board,
                    score,
                    alpha,
                    beta,
                    64,
                    spec,
                    store_quality,
                );
                return Ok(score);
            }
        } else if use_mid_cache {
            let mut write = 0usize;
            for i in 0..raw_count {
                let cand = candidates_slice[i];
                let child = board.after_known_move(cand.square.bit(), cand.flips);
                if let Some((c_lo, c_hi)) = self.end_cache.mid.probe_child(child, depth - 1) {
                    let lower = -c_hi;
                    let upper = -c_lo;
                    if lower >= beta {
                        self.stats.tt_cuts += 1;
                        let final_score = lower.max(known_lower);
                        self.store_nws_caches(
                            mid_slot,
                            tt_idx,
                            tt_sig,
                            board,
                            final_score,
                            alpha,
                            beta,
                            cand.square.index(),
                            spec,
                            store_quality,
                        );
                        return Ok(lower);
                    }
                    if upper <= alpha {
                        self.stats.tt_cuts += 1;
                        skipped_upper = skipped_upper.max(upper);
                        continue;
                    }
                    known_lower = known_lower.max(lower);
                }
                candidates_slice[write] = cand;
                write += 1;
            }
            count = write;
            if count == 0 {
                let score = skipped_upper.max(known_lower);
                self.store_nws_caches(
                    mid_slot,
                    tt_idx,
                    tt_sig,
                    board,
                    score,
                    alpha,
                    beta,
                    64,
                    spec,
                    store_quality,
                );
                return Ok(score);
            }
        } else if use_local_etc {
            let mut write = 0usize;
            for i in 0..raw_count {
                let cand = candidates_slice[i];
                let child = board.after_known_move(cand.square.bit(), cand.flips);
                if let Some(child_score) = self.end_cache.deep_fail_low(child, -beta) {
                    let score = -child_score;
                    self.stats.tt_cuts += 1;
                    self.store_nws_at(
                        tt_idx,
                        tt_sig,
                        score,
                        alpha,
                        beta,
                        cand.square.index(),
                        spec,
                        0,
                    );
                    return Ok(score);
                }
                candidates_slice[write] = cand;
                write += 1;
            }
            count = write;
        }

        let mut owned_state: Option<EvalState> = None;
        macro_rules! ensure_state {
            () => {{
                match state {
                    Some(s) => s,
                    None => owned_state.get_or_insert_with(|| EvalState::from_board(board)),
                }
            }};
        }

        let probcut_selective = self.quality_override != 0 || selective;
        let skip_fh_by_tt = exact
            && cached
                .is_some_and(|e| e.exact_mode && e.depth == empties && i32::from(e.upper) < beta);
        let skip_fh_for_node = skip_fh_by_tt
            && self.runtime.exact_preparation
            && (!self.runtime.exact_early_prep || quality >= Selectivity::Percent99.quality());
        // 中盤単体探索の ABDADA 並列探索中に複数スレッドが同一ノードへ同時合流したとき（`active_count >= 2`）、
        // 先着スレッドがすでに ProbCut 浅い探索を実行しているため、後続スレッドは重複する ProbCut を省く。
        // 選択的終盤や終盤直前の中盤準備探索（`endgame_job`）では、ProbCut 省略や準備 TT の希薄化が
        // `e40 85%` 等で完全読み下層への波及を招くため、中盤単体探索のみに限定する。
        let skip_contended_pc = !exact
            && !self.runtime.endgame_job
            && self.abdada.active
            && !self.abdada.in_shallow
            && self.quality_override == 0
            && {
                // SAFETY: `self.abdada.active` の間は `in_flight` が有効です。
                let in_flight: &abdada::InFlightTable = unsafe { &*self.abdada.in_flight_raw() };
                in_flight.active_count(abdada::in_flight_hash(board, spec)) >= 2
            };
        if allow_probcut
            && probcut_selective
            && (!exact || empties >= pc_min)
            && !skip_fh_for_node
            && !skip_contended_pc
        {
            let st = ensure_state!();
            if let Some(score) = self.probcut(probcut::ProbCutQuery {
                board,
                state: st,
                depth,
                alpha,
                beta,
                exact,
                moves,
                strict_probcut,
                hints: None,
                cut_node,
                skip_fail_high: skip_fh_by_tt,
            })? {
                if self.abdada.active && store_quality != 0 && !self.abdada_aborted() {
                    let keep_best = cached.map_or(64, |e| e.best);
                    self.store_nws_at(
                        tt_idx,
                        tt_sig,
                        score,
                        alpha,
                        beta,
                        keep_best,
                        spec,
                        store_quality,
                    );
                }
                return Ok(score);
            }
        }

        let candidates = &mut candidates_slice[..count];
        let child_spec = SearchSpec {
            depth: depth - 1,
            ..spec
        };
        let update_child_eval = self.child_needs_eval_nws(board, exact);

        let use_abdada_here = self.abdada.active
            && !self.abdada.in_shallow
            && self.quality_override == 0
            && if exact {
                empties >= self.abdada.defer_depth
            } else {
                allow_probcut && !strict_probcut && depth >= self.abdada.defer_depth
            };

        // 1 手確定時の即座探索（オーダリング不要；ABDADA 実行中は葉待機・探索中通知に参加）
        if count == 1 {
            let cand = candidates[0];
            let child_board = board.after_known_move(cand.square.bit(), cand.flips);
            let _claim = if use_abdada_here {
                // SAFETY: `self.abdada.active` の間は `self.runtime.in_flight` が不変に生存する。
                let in_flight: &abdada::InFlightTable = unsafe { &*self.abdada.in_flight_raw() };
                let child_hash = abdada::in_flight_hash(child_board, child_spec);
                if exact && empties <= self.abdada.leaf_depth + 1 {
                    if in_flight.active_count(child_hash) != 0
                        && let Some(cut_score) = self.wait_busy_leaf_nws(
                            in_flight,
                            abdada::ParentTt {
                                idx: tt_idx,
                                sig: tt_sig,
                                alpha,
                                beta,
                                spec,
                                store_quality,
                            },
                            child_board,
                            child_hash,
                            child_spec,
                        )?
                    {
                        return Ok(cut_score);
                    }
                    match in_flight.claim_fresh(child_hash) {
                        abdada::FreshClaim::Acquired(c) => c,
                        abdada::FreshClaim::Busy => in_flight.enter(child_hash),
                    }
                } else if (exact && empties >= abdada::DEEP_ELDEST_CLAIM_DEPTH)
                    || (!exact && depth >= abdada::MIDGAME_DEEP_ELDEST_CLAIM_DEPTH)
                {
                    in_flight.enter(child_hash)
                } else {
                    abdada::Claim::untracked()
                }
            } else {
                abdada::Claim::untracked()
            };
            let child_state = if update_child_eval {
                Some(ensure_state!().played(cand.square.bit(), cand.flips))
            } else {
                None
            };
            let score = -self.nws_node(
                child_board,
                child_state.as_ref(),
                -beta,
                child_spec,
                !cut_node,
            )?;
            drop(_claim);
            if self.abdada.active && self.abdada.ancestors.is_unwinding() {
                return Ok(0);
            }
            let best_sq = if score >= beta {
                self.stats.beta_cuts += 1;
                cand.square.index()
            } else {
                64
            };
            let final_score = score.max(skipped_upper).max(known_lower);
            self.store_nws_caches(
                mid_slot,
                tt_idx,
                tt_sig,
                board,
                final_score,
                alpha,
                beta,
                best_sq,
                spec,
                store_quality,
            );
            return Ok(final_score);
        }

        // 置換表に記録された最善手（および次善手）をオーダリング前に先行探索します。
        let cached_tt_move = cached.map_or(64, |e| e.best);
        let main_tt_move = if cached_tt_move < 64 {
            cached_tt_move
        } else {
            prior_cut.map_or(64, |(sq, _, _)| sq)
        };
        let cached_second = cached.map_or(64, |e| e.second);
        let main_second = if cached_second < 64 {
            cached_second
        } else if let Some((sq, _, _)) = prior_cut
            && sq != main_tt_move
        {
            sq
        } else {
            64
        };
        let (tt_move, second) = if mid_best < 64 {
            let sec = if main_tt_move < 64 && main_tt_move != mid_best {
                main_tt_move
            } else {
                main_second
            };
            (mid_best, sec)
        } else {
            (main_tt_move, main_second)
        };

        if use_abdada_here {
            return self.nws_search_moves_abdada(abdada::NwsAbdadaArgs {
                board,
                state,
                owned_state: &mut owned_state,
                candidates,
                raw_count,
                alpha,
                beta,
                spec,
                child_spec,
                cut_node,
                empties,
                mid_slot,
                tt_idx,
                tt_sig,
                tt_move,
                second,
                tt_move_etc_failed_low,
                skipped_upper,
                known_lower,
                store_quality,
                update_child_eval,
                selective,
            });
        }

        let mut best_score = -65;
        let mut best_sq = 64u8;
        let mut tt_move_tried = tt_move_etc_failed_low;
        let mut remaining_count = count;

        // 置換表に記録された最善手をオーダリング前に先行探索します（中盤のみ次善手 `second` も先行）。
        let try_second_eager = !exact;
        for (pass, try_move) in [(0usize, tt_move), (1usize, second)] {
            if pass == 1 && (!try_second_eager || remaining_count <= 1 || try_move == tt_move) {
                break;
            }
            if try_move < 64 {
                let mut found = None;
                for (i, c) in candidates[..remaining_count].iter().enumerate() {
                    if c.square.index() == try_move {
                        found = Some(i);
                        break;
                    }
                }
                if let Some(index) = found {
                    let cand = candidates[index];
                    remaining_count -= 1;
                    candidates[index] = candidates[remaining_count];
                    let child_board = board.after_known_move(cand.square.bit(), cand.flips);
                    let child_state = if update_child_eval {
                        Some(ensure_state!().played(cand.square.bit(), cand.flips))
                    } else {
                        None
                    };
                    let score = -self.nws_node(
                        child_board,
                        child_state.as_ref(),
                        -beta,
                        child_spec,
                        !cut_node,
                    )?;
                    if self.abdada.active && self.abdada.ancestors.is_unwinding() {
                        return Ok(0);
                    }
                    if score >= beta {
                        self.stats.beta_cuts += 1;
                        let final_score = score.max(known_lower);
                        self.store_nws_caches(
                            mid_slot,
                            tt_idx,
                            tt_sig,
                            board,
                            final_score,
                            alpha,
                            beta,
                            cand.square.index(),
                            spec,
                            store_quality,
                        );
                        return Ok(final_score);
                    }
                    if score > best_score {
                        best_score = score;
                    }
                    tt_move_tried = true;
                }
            }
        }

        let rem = &mut candidates[..remaining_count];

        if remaining_count > 1 {
            let tt_priority = if exact {
                tree::ORDERING_TT
            } else {
                tree::MIDGAME_TT_PRIORITY
            };
            let hist_side = usize::from(empties & 1);
            if !exact {
                if !cut_node && depth <= 5 {
                    self.score_fast_ordering(board, rem, second, tt_priority, hist_side)?;
                } else {
                    let st: &EvalState = ensure_state!();
                    for cand in rem.iter_mut() {
                        let bit = cand.square.bit();
                        let child = board.after_known_move(bit, cand.flips);
                        let mut ord = self
                            .midgame_ordering(st, child, bit, cand.flips, alpha, depth)?
                            + (self.end_cache.history_score(hist_side, cand.square.index()) >> 4);
                        if cand.square.index() == second {
                            ord += tt_priority / 2;
                        }
                        cand.ordering = ord;
                    }
                }
            } else if empties <= super::endgame::LOCAL_END_MAX + 1
                && (!selective || (self.runtime.exact_preparation && !cut_node))
            {
                // 空き 13 マス以下の狭域完全読み（および完全読み準備の All-node）は高速なモビリティ＋隅確定石オーダリングのみ用います。
                self.score_fast_ordering(board, rem, second, tt_priority, hist_side)?;
            } else {
                // All-node（`!cut_node`）では全手を探索する可能性が高いため、
                // 完全読み（および完全読み準備ステージ）では TT 手 fail-low 済み・低評価時に評価関数オーダリングを省きます。
                let skip_eval_ordering = !(selective && !self.runtime.exact_preparation)
                    && !cut_node
                    && (tt_move_tried || {
                        let st: &EvalState = ensure_state!();
                        let use_pen = selective
                            || !self.runtime.model.has_ord16()
                            || empties >= super::ordering::ORD16_EXACT_EMPTIES_THRESHOLD;
                        let eval = self.evaluate_mode(board, st, use_pen);
                        eval + 10 < alpha
                    });
                if skip_eval_ordering {
                    self.score_mobility_only(board, rem, second)?;
                } else {
                    let st: &EvalState = ensure_state!();
                    for cand in rem.iter_mut() {
                        let bit = cand.square.bit();
                        let child = board.after_known_move(bit, cand.flips);
                        let mut ord = self
                            .narrow_endgame_ordering(st, child, bit, cand.flips, empties, alpha)?;
                        if selective {
                            ord +=
                                self.end_cache.history_score(hist_side, cand.square.index()) >> 4;
                        }
                        if cand.square.index() == second {
                            // 完全読みでは古い次善手 `second` が有望手を無条件に上書きしないよう +2 石（256）に抑えます。
                            ord += if selective { tt_priority / 2 } else { 256 };
                        }
                        cand.ordering = ord;
                    }
                }
            }
        }

        let can_lmr = !exact
            && allow_probcut
            && !strict_probcut
            && selective
            && self.quality_override == 0
            && !self.abdada.in_shallow;
        let base_move_index = raw_count - remaining_count;
        let mut index = 0usize;
        while index < remaining_count {
            if remaining_count - index > 1 {
                tree::pick_best(rem, index);
            }
            let cand = rem[index];
            index += 1;
            let child_board = board.after_known_move(cand.square.bit(), cand.flips);
            let child_state = if update_child_eval {
                Some(ensure_state!().played(cand.square.bit(), cand.flips))
            } else {
                None
            };
            let move_index = base_move_index + index - 1;
            let lmr_r = if can_lmr {
                midgame_lmr_reduction(depth, move_index, raw_count, !self.runtime.endgame_job)
            } else {
                0
            };
            let mut score = if lmr_r > 0 {
                let reduced_spec = SearchSpec {
                    depth: child_spec.depth.saturating_sub(lmr_r),
                    ..child_spec
                };
                -self.nws_node(
                    child_board,
                    child_state.as_ref(),
                    -beta,
                    reduced_spec,
                    !cut_node,
                )?
            } else {
                -self.nws_node(
                    child_board,
                    child_state.as_ref(),
                    -beta,
                    child_spec,
                    !cut_node,
                )?
            };
            if self.abdada.active && self.abdada.ancestors.is_unwinding() {
                return Ok(0);
            }
            if lmr_r > 0 && score >= beta {
                score = -self.nws_node(
                    child_board,
                    child_state.as_ref(),
                    -beta,
                    child_spec,
                    !cut_node,
                )?;
                if self.abdada.active && self.abdada.ancestors.is_unwinding() {
                    return Ok(0);
                }
            }
            if score > best_score {
                best_score = score;
                if score >= beta {
                    self.stats.beta_cuts += 1;
                    best_sq = cand.square.index();
                    if !exact || selective {
                        self.end_cache.record_cutoff(
                            usize::from(empties & 1),
                            best_sq,
                            i32::from(depth.min(20)) * 24,
                            rem[..index - 1].iter().map(|c| c.square.index()),
                        );
                    }
                    break;
                }
            }
        }

        if self.runtime.control.reason.load(Ordering::Relaxed) != 0 || self.abdada.epoch_ended() {
            return Err(Aborted);
        }
        let final_score = best_score.max(skipped_upper).max(known_lower);
        let store_sq = if final_score >= beta { best_sq } else { 64 };
        self.store_nws_caches(
            mid_slot,
            tt_idx,
            tt_sig,
            board,
            final_score,
            alpha,
            beta,
            store_sq,
            spec,
            store_quality,
        );
        Ok(final_score)
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn store_nws_caches(
        &mut self,
        mid_slot: Option<usize>,
        tt_idx: usize,
        tt_sig: u64,
        board: Board,
        score: i32,
        alpha: i32,
        beta: i32,
        best_move: u8,
        spec: SearchSpec,
        quality: u8,
    ) {
        if let Some(ms) = mid_slot {
            self.end_cache
                .mid
                .store(ms, board, spec.depth, score, alpha, beta, best_move);
        }
        self.store_nws_at(tt_idx, tt_sig, score, alpha, beta, best_move, spec, quality);
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn store_nws_at(
        &mut self,
        tt_idx: usize,
        tt_sig: u64,
        score: i32,
        alpha: i32,
        beta: i32,
        best_move: u8,
        spec: SearchSpec,
        quality: u8,
    ) {
        debug_assert!((-64..=64).contains(&score), "invalid NWS TT score: {score}");
        // fail-low（上界のみ）ではどの手も下界を証明していないため `best` は未指定（64）とする。
        let (lower, upper, best) = if score <= alpha {
            (-64, score as i8, 64)
        } else if score >= beta {
            (score as i8, 64, best_move)
        } else {
            (score as i8, score as i8, best_move)
        };
        let entry = Entry {
            lower,
            upper,
            depth: spec.depth,
            quality,
            best,
            second: 64,
            generation: self.runtime.generation,
            exact_mode: spec.exact,
        };
        if self.quality_override != 0 {
            self.runtime
                .table
                .store_ordering_slot(tt_idx, tt_sig, entry);
        } else {
            self.runtime.table.store_slot(tt_idx, tt_sig, entry);
        }
    }

    /// 葉近傍の Null-Window 中盤探索です（置換表を使わず、評価値とモビリティでオーダリングします）。
    pub(super) fn simple_search(
        &mut self,
        board: Board,
        state: &EvalState,
        alpha: i32,
        depth: u8,
        allow_probcut: bool,
        strict_probcut: bool,
    ) -> Result<i32, Aborted> {
        let beta = alpha + 1;
        // 終盤ジョブ・ProbCut 浅い検証（`in_shallow` / `strict_probcut`）・非選択探索には一切適用せず、
        // 中盤単体の選択的メイン探索木（`depth == 2 / 3`）のみ静的 Futility を許可します。
        let (fut_d2, fut_d3) = if allow_probcut
            && !strict_probcut
            && self.is_selective()
            && !self.runtime.endgame_job
            && self.quality_override == 0
            && !self.abdada.in_shallow
        {
            midgame_futility_margins(self.active_quality(false))
        } else {
            (0, 0)
        };
        if depth < tree::ORDERED_SEARCH_DEPTH {
            return self.ordering_search_ex(board, state, alpha, beta, depth, fut_d2);
        }
        self.enter()?;
        let mut moves = board.get_moves();
        if moves == 0 {
            if board.get_opponent_moves() == 0 {
                self.stats.leaves += 1;
                return Ok(board.final_score());
            }
            let passed = state.passed();
            return Ok(-self.simple_search(
                board.board_after_pass(),
                &passed,
                -beta,
                depth,
                allow_probcut,
                strict_probcut,
            )?);
        }
        let can_probcut = allow_probcut
            && (self.quality_override != 0 || self.is_selective())
            && depth >= self.runtime.midgame_probcut_min;
        if can_probcut
            && let Some(score) = self.probcut(probcut::ProbCutQuery {
                board,
                state,
                depth,
                alpha,
                beta,
                exact: false,
                moves,
                strict_probcut,
                hints: None,
                cut_node: true,
                skip_fail_high: false,
            })?
        {
            return Ok(score);
        }
        let use_mid_cache = !can_probcut;
        let mut mid_slot: Option<usize> = None;
        let mut mid_best = 64u8;
        let mut known_lower = -64;
        if use_mid_cache {
            let (ms, bounds, mb) = self.end_cache.mid.probe(board, depth);
            mid_slot = Some(ms);
            mid_best = mb;
            if let Some((lower, upper)) = bounds {
                if upper <= alpha {
                    return Ok(upper);
                }
                if lower >= beta || lower == upper {
                    return Ok(lower);
                }
                known_lower = known_lower.max(lower);
            }
        }
        // `MidCache` 照会後に評価することでキャッシュヒット時の無駄な評価呼び出しを避け、
        // 枝刈り成立時は近似境界を `MidCache` へ書き込まずに返します。
        if depth == 3
            && fut_d3 > 0
            && let Some(cut) = self.try_static_futility(board, state, moves, alpha, beta, fut_d3)
        {
            return Ok(cut);
        }
        let opponent = board.opponent_bits();
        let flip_ctx = BoardFlipCtx::new(board.player_bits(), opponent);
        let mut best = -65;
        let mut best_sq = 64u8;
        if mid_best < 64 {
            let bit = 1u64 << mid_best;
            if (moves & bit) != 0 {
                moves &= !bit;
                let flips = flip_ctx.flip1(usize::from(mid_best));
                if flips == opponent {
                    if let Some(ms) = mid_slot {
                        self.end_cache
                            .mid
                            .store(ms, board, depth, 64, alpha, beta, mid_best);
                    }
                    return Ok(64);
                }
                let child_board = board.after_known_move(bit, flips);
                let child_state = state.played(bit, flips);
                let score = -self.simple_search(
                    child_board,
                    &child_state,
                    -beta,
                    depth - 1,
                    allow_probcut,
                    strict_probcut,
                )?;
                if score >= beta {
                    self.stats.beta_cuts += 1;
                    let final_score = score.max(known_lower);
                    if let Some(ms) = mid_slot {
                        self.end_cache.mid.store(
                            ms,
                            board,
                            depth,
                            final_score,
                            alpha,
                            beta,
                            mid_best,
                        );
                    }
                    return Ok(final_score);
                }
                best = score;
                best_sq = mid_best;
            }
        }
        let mut raw_candidates = [const { MaybeUninit::<Candidate>::uninit() }; 64];
        let mut count = 0;
        while moves != 0 {
            let sq = moves.trailing_zeros() as usize;
            let bit = 1u64 << sq;
            moves &= moves - 1;
            let flips = flip_ctx.flip1(sq);
            if flips == opponent {
                if let Some(ms) = mid_slot {
                    self.end_cache
                        .mid
                        .store(ms, board, depth, 64, alpha, beta, sq as u8);
                }
                return Ok(64);
            }
            // SAFETY: 合法手数は最大 64 です。
            unsafe {
                raw_candidates.get_unchecked_mut(count).write(Candidate {
                    square: Square::lowest(bit),
                    flips,
                    ordering: 0,
                });
            }
            count += 1;
        }
        // SAFETY: `0..count` は初期化済みです。
        let candidates = unsafe {
            std::slice::from_raw_parts_mut(raw_candidates.as_mut_ptr() as *mut Candidate, count)
        };
        let hist_side = usize::from(board.empty_count() & 1);
        if count > 1 {
            for candidate in candidates.iter_mut() {
                let bit = candidate.square.bit();
                let child = board.after_known_move(bit, candidate.flips);
                candidate.ordering = fast_endgame_ordering(child, child.get_moves(), bit)
                    + self
                        .end_cache
                        .history_score(hist_side, candidate.square.index());
            }
        }
        for index in 0..count {
            if count - index > 1 {
                tree::pick_best(candidates, index);
            }
            let cand = candidates[index];
            let bit = cand.square.bit();
            let child_board = board.after_known_move(bit, cand.flips);
            let child_state = state.played(bit, cand.flips);
            let score = -self.simple_search(
                child_board,
                &child_state,
                -beta,
                depth - 1,
                allow_probcut,
                strict_probcut,
            )?;
            if score >= beta {
                self.stats.beta_cuts += 1;
                self.end_cache.record_cutoff(
                    hist_side,
                    cand.square.index(),
                    i32::from(depth) * 16,
                    candidates[..index].iter().map(|c| c.square.index()),
                );
                let final_score = score.max(known_lower);
                if let Some(ms) = mid_slot {
                    self.end_cache.mid.store(
                        ms,
                        board,
                        depth,
                        final_score,
                        alpha,
                        beta,
                        cand.square.index(),
                    );
                }
                return Ok(final_score);
            }
            if score > best {
                best = score;
                best_sq = cand.square.index();
            }
        }
        let final_score = best.max(known_lower);
        if let Some(ms) = mid_slot {
            self.end_cache.mid.store(
                ms,
                board,
                depth,
                final_score,
                alpha,
                beta,
                if final_score >= beta { best_sq } else { 64 },
            );
        }
        Ok(final_score)
    }
}
