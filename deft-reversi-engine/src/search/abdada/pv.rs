//! ルートおよび内部 PV（広域窓）ノードで共有する Simplified ABDADA 探索ループです。

use super::*;

/// PV（広域窓）ノードでの TT 書き戻し情報です（ルート探索では `None`）。
#[derive(Clone, Copy)]
pub(in crate::search) struct PvTtStore {
    pub window: (i32, i32),
    pub search_alpha: i32,
    pub known_lower: i32,
    pub skipped_upper: i32,
}

/// 統一 PV（広域窓）ABDADA 探索ループの入力パラメータです。
pub(in crate::search) struct PvAbdadaArgs<'a> {
    pub position: Position,
    pub candidates: &'a [Candidate],
    pub alpha: i32,
    pub beta: i32,
    pub spec: SearchSpec,
    pub child_spec: SearchSpec,
    pub quality: u8,
    pub tt_store: Option<PvTtStore>,
}

/// 内部 PV ノード向け ABDADA 探索の入力パラメータです。
pub(in crate::search) struct NodePvAbdadaArgs<'a> {
    pub position: Position,
    pub candidates: &'a mut [Candidate],
    pub window: (i32, i32),
    pub alpha: i32,
    pub beta: i32,
    pub search_alpha: i32,
    pub known_lower: i32,
    pub skipped_upper: i32,
    pub spec: SearchSpec,
    pub child_spec: SearchSpec,
    pub quality: u8,
    pub tt_move: u8,
    pub second: u8,
}

#[inline(always)]
fn single_move_line(action: Action, score: i32) -> Line {
    let mut line = Line::leaf(score);
    line.actions[0] = Some(action);
    line.len = 1;
    line
}

impl Context {
    /// 内部 PV（広域窓）ノードの候補手を整列して共通 PV ABDADA ループへ委譲します。
    pub(in crate::search) fn node_search_moves_abdada(
        &mut self,
        args: NodePvAbdadaArgs<'_>,
    ) -> Result<Line, Aborted> {
        let NodePvAbdadaArgs {
            position,
            candidates,
            window,
            alpha,
            beta,
            search_alpha,
            known_lower,
            skipped_upper,
            spec,
            child_spec,
            quality,
            tt_move,
            second,
        } = args;

        // TT 手があれば先頭へ移動し、残り候補をオーダリングして降順ソートします。
        let has_tt = if let Some(idx) = candidates.iter().position(|c| c.square.index() == tt_move)
        {
            candidates.swap(0, idx);
            true
        } else {
            false
        };
        let order_start = usize::from(has_tt);
        if candidates.len() - order_start > 1 {
            self.score_moves(
                position,
                &mut candidates[order_start..],
                alpha,
                beta,
                spec,
                second,
            )?;
            for i in (order_start + 1)..candidates.len() {
                let key = candidates[i];
                let mut j = i;
                while j > order_start && candidates[j - 1].ordering < key.ordering {
                    candidates[j] = candidates[j - 1];
                    j -= 1;
                }
                candidates[j] = key;
            }
        }

        self.pv_search_moves_abdada(PvAbdadaArgs {
            position,
            candidates,
            alpha,
            beta,
            spec,
            child_spec,
            quality,
            tt_store: Some(PvTtStore {
                window,
                search_alpha,
                known_lower,
                skipped_upper,
            }),
        })
    }

    /// ルートおよび内部 PV（広域窓）ノードで共有する Simplified ABDADA 探索ループです。
    pub(in crate::search) fn pv_search_moves_abdada(
        &mut self,
        args: PvAbdadaArgs<'_>,
    ) -> Result<Line, Aborted> {
        let PvAbdadaArgs {
            position,
            candidates,
            mut alpha,
            beta,
            spec,
            child_spec,
            quality,
            tt_store,
        } = args;
        let board = position.board;
        let empties = board.empty_count();
        // SAFETY: `self.abdada.active` の間は `self.runtime.in_flight` が不変に生存し続ける。
        let in_flight: &InFlightTable = unsafe { &*self.abdada.in_flight_raw() };

        let standalone_selective = spec.exact && quality != 0 && !self.runtime.exact_preparation;
        let cap = pv_eldest_cap(spec, empties, self.runtime.threads, standalone_selective);
        // 中盤の Aspiration 窓（`alpha > -64 && beta < 64`）では、長男上限を超えたスレッドが
        // 窓中央 `(alpha + beta).div_euclid(2)`（前回予測値）で兄弟を投機探索する。
        // 単独選択終盤でも同様に、`beta - alpha > 2` の広い窓で偶数予測中心の兄弟投機を有効化する。
        let pv_guess = if spec.exact {
            if standalone_selective {
                unique_even_score(alpha, beta).or_else(|| selective_even_guess(alpha, beta))
            } else {
                unique_even_score(alpha, beta)
            }
        } else {
            (alpha > -64 && beta < 64).then_some((alpha + beta).div_euclid(2))
        };
        let is_null_window = beta - alpha == 1;

        let finish_beta_cut = |ctx: &mut Context, mut line: Line| -> Result<Line, Aborted> {
            ctx.stats.beta_cuts += 1;
            if let Some(tt) = tt_store {
                line.score = line.score.max(tt.known_lower);
                ctx.store_node_line(board, &line, tt.window, tt.search_alpha, spec, quality);
            }
            Ok(line)
        };

        let eldest_cand = candidates[0];
        let eldest_board = board.after_known_move(eldest_cand.square.bit(), eldest_cand.flips);
        let eldest_hash = in_flight_hash(eldest_board, child_spec);
        let (eldest_idx, eldest_sig) = self.runtime.table.slot(eldest_board);

        let mut best = Line::leaf(-65);
        let mut deferred = DeferredMoves::new();
        let mut eldest_deferred = false;

        if !is_null_window && pv_guess.is_some() && in_flight.active_count(eldest_hash) >= cap {
            eldest_deferred = true;
        } else {
            let _claim = if pv_guess.is_some() || is_null_window {
                in_flight.enter(eldest_hash)
            } else {
                Claim::untracked()
            };
            let line = if is_null_window {
                let child_state = if self.child_needs_eval_nws(board, spec.exact) {
                    Some(
                        position
                            .state
                            .played(eldest_cand.square.bit(), eldest_cand.flips),
                    )
                } else {
                    None
                };
                let score =
                    -self.nws_node(eldest_board, child_state.as_ref(), -beta, child_spec, true)?;
                single_move_line(eldest_cand.action(), score)
            } else {
                let child = self.node(eldest_cand.child(position), -beta, -alpha, child_spec)?;
                Line::prepend(eldest_cand.action(), &child)
            };
            drop(_claim);
            if self.abdada_aborted() {
                return Err(Aborted);
            }
            best = line;
            alpha = alpha.max(best.score);
            if alpha >= beta {
                return finish_beta_cut(self, best);
            }
        }

        let eldest_target = SpeculationTarget {
            eldest_idx,
            eldest_sig,
            eldest_hash,
            eldest_depth: child_spec.depth,
            eldest_exact: child_spec.exact,
            eldest_alpha: -beta,
            eldest_beta: -alpha,
        };

        for (idx, &cand) in candidates.iter().enumerate().skip(1) {
            if self.abdada_aborted() {
                return Err(Aborted);
            }
            let child_board = board.after_known_move(cand.square.bit(), cand.flips);
            let child_hash = in_flight_hash(child_board, child_spec);

            if eldest_deferred {
                deferred.push(idx, child_hash);
                if let Some(guess) = pv_guess
                    && in_flight.active_count(eldest_hash) != 0
                    && !eldest_tt_resolved(&self.runtime.table, &eldest_target, quality)
                    && let FreshClaim::Acquired(_claim) = in_flight.claim_fresh(child_hash)
                {
                    let saved = self.abdada.speculation.replace(eldest_target);
                    let child_state = if self.child_needs_eval_nws(board, spec.exact) {
                        Some(position.state.played(cand.square.bit(), cand.flips))
                    } else {
                        None
                    };
                    let res = self.nws_node(
                        child_board,
                        child_state.as_ref(),
                        -guess - 1,
                        child_spec,
                        true,
                    );
                    let unwound = self.abdada.ancestors.is_unwinding();
                    self.abdada.ancestors.clear_speculation_unwind();
                    self.abdada.speculation = saved;
                    let child_score = res?;
                    if self.abdada_aborted() {
                        return Err(Aborted);
                    }
                    // 巻き戻しなしで `-child_score >= beta` が成立したら
                    // 長男の完了を待たずに PV ベータカットを即確定できる。
                    if !unwound && -child_score >= beta {
                        return finish_beta_cut(
                            self,
                            single_move_line(cand.action(), -child_score),
                        );
                    }
                }
                continue;
            }

            match in_flight.claim_fresh(child_hash) {
                FreshClaim::Busy => {
                    deferred.push(idx, child_hash);
                }
                FreshClaim::Acquired(claim) => {
                    let line =
                        self.sibling(position, cand, (alpha, beta), child_spec, true, Some(claim))?;
                    if self.abdada_aborted() {
                        return Err(Aborted);
                    }
                    if line.score > best.score {
                        best = line;
                    }
                    alpha = alpha.max(best.score);
                    if alpha >= beta {
                        return finish_beta_cut(self, best);
                    }
                }
            }
        }

        if eldest_deferred {
            let tt_hit = self
                .runtime
                .table
                .get_slot(eldest_idx, eldest_sig)
                .filter(|&e| tree::entry_fits(e, child_spec, quality));
            let mut resolved = None;
            if let Some(e) = tt_hit {
                let score_lo = -i32::from(e.upper);
                let score_hi = -i32::from(e.lower);
                if score_lo >= beta || e.lower == e.upper {
                    resolved = Some(score_lo);
                } else if score_hi <= alpha {
                    resolved = Some(score_hi);
                }
            }
            best = if let Some(score) = resolved {
                single_move_line(eldest_cand.action(), score)
            } else {
                let _claim = in_flight.enter(eldest_hash);
                let child = self.node(eldest_cand.child(position), -beta, -alpha, child_spec)?;
                Line::prepend(eldest_cand.action(), &child)
            };
            if self.abdada_aborted() {
                return Err(Aborted);
            }
            alpha = alpha.max(best.score);
            if alpha >= beta {
                return finish_beta_cut(self, best);
            }
        }

        while !deferred.is_empty() {
            if self.abdada_aborted() {
                return Err(Aborted);
            }
            let (slot, _) = deferred.select_least_loaded(in_flight, self.abdada.thread_id);
            let (idx, child_hash) = deferred.take(slot);
            let cand = candidates[idx];
            let child_board = board.after_known_move(cand.square.bit(), cand.flips);

            if let Some(entry) = self.runtime.table.get(child_board)
                && tree::entry_fits(entry, child_spec, quality)
            {
                let score_lo = -i32::from(entry.upper);
                let score_hi = -i32::from(entry.lower);
                if score_lo >= beta {
                    self.stats.tt_cuts += 1;
                    let mut line = single_move_line(cand.action(), score_lo);
                    if let Some(tt) = tt_store {
                        line.score = line.score.max(tt.known_lower);
                        self.store_node_line(
                            board,
                            &line,
                            tt.window,
                            tt.search_alpha,
                            spec,
                            quality,
                        );
                    }
                    return Ok(line);
                }
                if score_hi <= alpha {
                    if score_hi > best.score {
                        best = single_move_line(cand.action(), score_hi);
                    }
                    continue;
                }
                if entry.lower == entry.upper {
                    let line = single_move_line(cand.action(), score_lo);
                    if line.score > best.score {
                        best = line;
                    }
                    alpha = alpha.max(best.score);
                    if alpha >= beta {
                        return finish_beta_cut(self, best);
                    }
                    continue;
                }
            }

            let claim = in_flight.enter(child_hash);
            let line =
                self.sibling(position, cand, (alpha, beta), child_spec, true, Some(claim))?;
            if self.abdada_aborted() {
                return Err(Aborted);
            }
            if line.score > best.score {
                best = line;
            }
            alpha = alpha.max(best.score);
            if alpha >= beta {
                return finish_beta_cut(self, best);
            }
        }

        if self.abdada_aborted() {
            return Err(Aborted);
        }
        if let Some(tt) = tt_store {
            if tt.skipped_upper > best.score {
                best = Line::leaf(tt.skipped_upper);
            }
            best.score = best.score.max(tt.known_lower);
            self.store_node_line(board, &best, tt.window, tt.search_alpha, spec, quality);
        }
        Ok(best)
    }
}
