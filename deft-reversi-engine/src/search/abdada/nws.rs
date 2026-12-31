//! 中盤・終盤 Null-Window ノードの Simplified ABDADA 探索ループです。

use super::*;

/// 競合した子ノードに入るとき一時的に `defer_depth` と `defer_first_once` を設定します。
#[inline(always)]
fn with_contended_split<R>(
    ctx: &mut Context,
    split: bool,
    child_empties: u8,
    f: impl FnOnce(&mut Context) -> R,
) -> R {
    let saved_defer = ctx.abdada.defer_depth;
    let saved_first = ctx.abdada.defer_first_once;
    if split {
        ctx.abdada.defer_depth = child_empties;
        ctx.abdada.defer_first_once = true;
    }
    let result = f(ctx);
    if split {
        ctx.abdada.defer_depth = saved_defer;
        ctx.abdada.defer_first_once = saved_first;
    }
    result
}

/// 親ノードの共有置換表（TT）照会に必要な情報を束ねた構造体です。
#[derive(Clone, Copy)]
pub(in crate::search) struct ParentTt {
    pub idx: usize,
    pub sig: u64,
    pub alpha: i32,
    pub beta: i32,
    pub spec: SearchSpec,
    pub store_quality: u8,
}

/// NWS ABDADA 探索ループ（[`Context::nws_search_moves_abdada`]）の入力パラメータです。
pub(in crate::search) struct NwsAbdadaArgs<'a> {
    pub board: Board,
    pub state: Option<&'a EvalState>,
    pub owned_state: &'a mut Option<EvalState>,
    pub candidates: &'a mut [Candidate],
    pub raw_count: usize,
    pub alpha: i32,
    pub beta: i32,
    pub spec: SearchSpec,
    pub child_spec: SearchSpec,
    pub cut_node: bool,
    pub empties: u8,
    pub mid_slot: Option<usize>,
    pub tt_idx: usize,
    pub tt_sig: u64,
    pub tt_move: u8,
    pub second: u8,
    pub tt_move_etc_failed_low: bool,
    pub skipped_upper: i32,
    pub known_lower: i32,
    pub store_quality: u8,
    pub update_child_eval: bool,
    pub selective: bool,
}

/// ABDADA NWS の第 1・第 2 パスで共有する子ノード探索パラメータです。
struct NwsChildSearch<'a> {
    board: Board,
    state: Option<&'a EvalState>,
    beta: i32,
    spec: SearchSpec,
    cut_node: bool,
    lmr_r: u8,
    do_split: bool,
    child_key: u8,
}

impl Context {
    /// 親ノード自身に対する TT カットが他スレッドによって書き込まれていないか再確認します。
    #[inline(always)]
    fn parent_tt_cutoff(&mut self, parent: ParentTt) -> Option<i32> {
        let entry = self.runtime.table.get_slot(parent.idx, parent.sig)?;
        if !tree::entry_fits(entry, parent.spec, parent.store_quality) {
            return None;
        }
        let lower = i32::from(entry.lower);
        let upper = i32::from(entry.upper);
        if upper <= parent.alpha {
            self.stats.tt_cuts += 1;
            return Some(upper);
        }
        if lower >= parent.beta || lower == upper {
            self.stats.tt_cuts += 1;
            return Some(lower);
        }
        None
    }

    /// 葉ノードを他スレッドが探索中の場合に待機（終盤 10 µs・中盤 30 µs）し、完了していれば TT カットを返します。
    #[cold]
    #[inline(never)]
    pub(in crate::search) fn wait_busy_leaf_nws(
        &mut self,
        in_flight: &InFlightTable,
        parent: ParentTt,
        child_board: Board,
        child_hash: u64,
        child_spec: SearchSpec,
    ) -> Result<Option<i32>, Aborted> {
        let mut waiter = LeafWaiter::new();
        let wait_limit = if parent.spec.exact {
            LEAF_WAIT_LIMIT
        } else {
            MIDGAME_LEAF_WAIT_LIMIT
        };
        while in_flight.active_count(child_hash) != 0 {
            if waiter.should_poll() {
                if self.abdada_aborted() {
                    return Err(Aborted);
                }
                if let Some(score) = self.parent_tt_cutoff(parent) {
                    return Ok(Some(score));
                }
                if waiter.is_expired_limit(wait_limit) {
                    break;
                }
            }
            std::hint::spin_loop();
        }
        if let Some(score) = self.parent_tt_cutoff(parent) {
            return Ok(Some(score));
        }
        if let Some(entry) = self.runtime.table.get(child_board)
            && tree::entry_fits(entry, child_spec, parent.store_quality)
        {
            let score_lo = -i32::from(entry.upper);
            if score_lo >= parent.beta {
                self.stats.tt_cuts += 1;
                return Ok(Some(score_lo));
            }
        }
        Ok(None)
    }

    /// ABDADA NWS の第 1・第 2 パス共通の子手探索（LMR 縮小探索＋必要時の全深さ再探索＋競合分割）です。
    #[inline(always)]
    fn search_nws_child_abdada(&mut self, args: NwsChildSearch<'_>) -> Result<i32, Aborted> {
        let mut score = if args.lmr_r > 0 {
            let reduced_spec = SearchSpec {
                depth: args.spec.depth.saturating_sub(args.lmr_r),
                ..args.spec
            };
            self.nws_node(
                args.board,
                args.state,
                -args.beta,
                reduced_spec,
                !args.cut_node,
            )?
            .wrapping_neg()
        } else {
            with_contended_split(self, args.do_split, args.child_key, |ctx| {
                ctx.nws_node(
                    args.board,
                    args.state,
                    -args.beta,
                    args.spec,
                    !args.cut_node,
                )
            })?
            .wrapping_neg()
        };
        if args.lmr_r > 0 && score >= args.beta && !self.abdada.ancestors.is_unwinding() {
            score = self
                .nws_node(
                    args.board,
                    args.state,
                    -args.beta,
                    args.spec,
                    !args.cut_node,
                )?
                .wrapping_neg();
        }
        Ok(score)
    }

    /// 中盤・終盤 Null-Window ノードの Simplified ABDADA 候補手探索ループです。
    pub(in crate::search) fn nws_search_moves_abdada(
        &mut self,
        args: NwsAbdadaArgs<'_>,
    ) -> Result<i32, Aborted> {
        let NwsAbdadaArgs {
            board,
            state,
            owned_state,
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
        } = args;

        macro_rules! ensure_st {
            () => {{
                match state {
                    Some(s) => s,
                    None => owned_state.get_or_insert_with(|| EvalState::from_board(board)),
                }
            }};
        }

        let parent_tt = ParentTt {
            idx: tt_idx,
            sig: tt_sig,
            alpha,
            beta,
            spec,
            store_quality,
        };

        // SAFETY: `self.abdada.active` の間は `self.runtime.in_flight` が不変に生存し続けるため、
        // `Arc::clone` による共有参照カウントのキャッシュライン競合を完全に回避して直接借用できる。
        let in_flight: &InFlightTable = unsafe { &*self.abdada.in_flight_raw() };
        let exact = spec.exact;
        let depth_key = if exact { empties } else { spec.depth };
        let all_node = !cut_node;
        let joined_contended = self.abdada.take_defer_first_once() && all_node;
        let standalone_selective = exact && selective && !self.runtime.exact_preparation;
        // 単独選択終盤では空き 25〜40 マス帯でも All-node 先頭手（TT 手）を投機遅延し、
        // 32〜40 空きの上位階層での複数スレッド重複衝突を抑える。
        let spec_defer_max = if standalone_selective {
            60
        } else {
            SPECULATIVE_DEFER_MAX_DEPTH
        };
        let defer_all_tt_move = all_node
            && if exact {
                (LOCAL_END_MAX + 2..=spec_defer_max).contains(&empties)
            } else {
                spec.depth >= self.abdada.defer_depth
            };
        let anc_min = if exact {
            ANCESTOR_MIN_DEPTH.max(self.abdada.defer_depth)
        } else {
            MIDGAME_ANCESTOR_MIN_DEPTH.max(self.abdada.defer_depth)
        };
        let saved_anc = if depth_key >= anc_min && candidates.len() > 1 {
            self.abdada
                .ancestors
                .push(tt_idx, tt_sig, spec.depth, exact, alpha, beta)
        } else {
            None
        };

        macro_rules! check_unwind {
            () => {
                if self.abdada.ancestors.is_unwinding() {
                    let anc_score = self.abdada.ancestors.pop(saved_anc);
                    return Ok(anc_score.unwrap_or(0));
                }
            };
        }

        let mut remaining_count = candidates.len();
        let mut best_score = -65;
        let mut best_sq = 64u8;
        let mut tt_move_tried = tt_move_etc_failed_low;
        let mut tt_move_deferred = false;

        // 1. TT 手の先行探索（All-node では他スレッド探索中なら後回し）
        if tt_move < 64
            && !joined_contended
            && let Some(index) = candidates[..remaining_count]
                .iter()
                .position(|c| c.square.index() == tt_move)
        {
            let cand = candidates[index];
            let child_board = board.after_known_move(cand.square.bit(), cand.flips);
            let child_hash = in_flight_hash(child_board, child_spec);
            let mut claimed: Option<(Claim<'_>, bool)> = None;

            if remaining_count > 1 && defer_all_tt_move {
                match in_flight.claim_fresh(child_hash) {
                    FreshClaim::Acquired(c) => claimed = Some((c, false)),
                    FreshClaim::Busy => tt_move_deferred = true,
                }
            } else if (exact && empties <= self.abdada.leaf_depth + 1)
                || (!exact && spec.depth == self.abdada.defer_depth)
            {
                if in_flight.active_count(child_hash) != 0
                    && let Some(cut_score) = self.wait_busy_leaf_nws(
                        in_flight,
                        parent_tt,
                        child_board,
                        child_hash,
                        child_spec,
                    )?
                {
                    self.abdada.ancestors.pop(saved_anc);
                    return Ok(cut_score);
                }
                let c = match in_flight.claim_fresh(child_hash) {
                    FreshClaim::Acquired(c) => c,
                    FreshClaim::Busy => in_flight.enter(child_hash),
                };
                claimed = Some((c, false));
            } else if exact && empties <= self.abdada.defer_depth {
                let contended = in_flight.active_count(child_hash) != 0;
                claimed = Some((in_flight.enter(child_hash), contended));
            } else if (exact && empties >= DEEP_ELDEST_CLAIM_DEPTH)
                || (!exact && spec.depth >= MIDGAME_DEEP_ELDEST_CLAIM_DEPTH)
            {
                claimed = Some((in_flight.enter(child_hash), false));
            } else {
                claimed = Some((Claim::untracked(), false));
            }

            if let Some((_claim, contended)) = claimed {
                remaining_count -= 1;
                candidates[index] = candidates[remaining_count];
                let child_state = if update_child_eval {
                    Some(ensure_st!().played(cand.square.bit(), cand.flips))
                } else {
                    None
                };
                // 中盤は `defer_depth = 5` で共有 TT 帯の下端まで既に ABDADA が届くため、
                // 競合時の逆順分割は終盤のみに限定する（中盤では `defer_first_once` のみでもノード増となった）。
                let do_split = exact && cut_node && contended;
                let score = with_contended_split(self, do_split, depth_key - 1, |ctx| {
                    ctx.nws_node(
                        child_board,
                        child_state.as_ref(),
                        -beta,
                        child_spec,
                        !cut_node,
                    )
                })?
                .wrapping_neg();
                drop(_claim);
                check_unwind!();
                if score >= beta {
                    self.stats.beta_cuts += 1;
                    let final_score = score.max(known_lower);
                    self.abdada.ancestors.pop(saved_anc);
                    if !self.abdada_aborted() {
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
                    }
                    return Ok(final_score);
                }
                best_score = score;
                tt_move_tried = true;
            }
        }

        // 2. 残り候補手のオーダリング
        let mut deferred = DeferredMoves::new();
        let rem = &mut candidates[..remaining_count];
        // 中盤単体探索（`!endgame_job`）の競合ノード（`active_count >= 2`）では先着スレッドが通常の評価
        // オーダリングを実行しているため、後続スレッドは All-node（TT 最善手を書かない）で軽量オーダリングへ
        // 切り替えて重複する NNUE 評価を省く。Cut-node では TT 最善手品質を保つため `d=1` 評価を維持し、
        // `depth >= 15` の `d=2` 昇格のみ抑止する（終盤準備探索では TT 品質保護のため無効）。
        let node_contended = !exact
            && !self.runtime.endgame_job
            && in_flight.active_count(in_flight_hash(board, spec)) >= 2;
        if remaining_count > 1 {
            let hist_side = usize::from(empties & 1);
            if !exact {
                if !cut_node && (spec.depth <= 5 || node_contended) {
                    self.score_fast_ordering(
                        board,
                        rem,
                        second,
                        tree::MIDGAME_TT_PRIORITY,
                        hist_side,
                    )?;
                } else {
                    let st: &EvalState = ensure_st!();
                    let ord_depth = if node_contended {
                        spec.depth.min(14)
                    } else {
                        spec.depth
                    };
                    for cand in rem.iter_mut() {
                        let bit = cand.square.bit();
                        let child = board.after_known_move(bit, cand.flips);
                        let mut ord = self
                            .midgame_ordering(st, child, bit, cand.flips, alpha, ord_depth)?
                            + (self.end_cache.history_score(hist_side, cand.square.index()) >> 4);
                        if cand.square.index() == second {
                            ord += tree::MIDGAME_TT_PRIORITY / 2;
                        }
                        cand.ordering = ord;
                    }
                }
            } else if empties <= LOCAL_END_MAX + 1
                && (!selective || (self.runtime.exact_preparation && !cut_node))
            {
                self.score_fast_ordering(board, rem, second, tree::ORDERING_TT, hist_side)?;
            } else {
                let skip_eval_ordering = !(selective && !self.runtime.exact_preparation)
                    && !cut_node
                    && (tt_move_tried || tt_move_deferred || {
                        let st: &EvalState = ensure_st!();
                        let use_pen = selective
                            || !self.runtime.model.has_ord16()
                            || empties >= super::ordering::ORD16_EXACT_EMPTIES_THRESHOLD;
                        let eval = self.evaluate_mode(board, st, use_pen);
                        eval + 10 < alpha
                    });
                if skip_eval_ordering {
                    self.score_mobility_only(board, rem, second)?;
                } else {
                    let st: &EvalState = ensure_st!();
                    // 単独選択終盤の競合 All-node（`active_count >= 2`）では先着スレッドが通常の
                    // 深いオーダリングを実行しているため、後続スレッドは 1 段階浅いオーダリング深さ
                    // （`d6→d4, d4→d2, d3/d2→d1`）へ抑えて重複コストを削る。
                    // Cut-node は TT 最善手品質（特に `e40 85%`）を保つため通常深さを維持する。
                    let sel_contended_all = standalone_selective
                        && !cut_node
                        && in_flight.active_count(in_flight_hash(board, spec)) >= 2;
                    // `empties >= 20` の単独選択終盤は 1 手あたり `d=2〜6` のオーダリング探索が重いため、
                    // 候補手間で親 TT カット・エポック終了・祖先 TT 巻き戻しを確認して無駄な継続を防ぐ。
                    let check_mid_order = standalone_selective && empties >= 20;
                    let ord_empties = if sel_contended_all {
                        match empties {
                            36.. => 30,
                            30..=35 => 24,
                            20..=29 => 19,
                            _ => empties,
                        }
                    } else {
                        empties
                    };
                    for (ci, cand) in rem.iter_mut().enumerate() {
                        if check_mid_order && ci > 0 {
                            if self.abdada_aborted() {
                                self.abdada.ancestors.pop(saved_anc);
                                return Err(Aborted);
                            }
                            if let Some(score) = self.parent_tt_cutoff(parent_tt) {
                                self.abdada.ancestors.pop(saved_anc);
                                return Ok(score);
                            }
                            if empties >= 25
                                && (!self.abdada.ancestors.is_empty()
                                    || self.abdada.speculation.is_some())
                                && self.abdada.ancestors.is_check_due(self.stats.nodes)
                                && self.check_abdada_unwind(store_quality, true)
                            {
                                let anc_score = self.abdada.ancestors.pop(saved_anc);
                                return Ok(anc_score.unwrap_or(0));
                            }
                        }
                        let bit = cand.square.bit();
                        let child = board.after_known_move(bit, cand.flips);
                        let mut ord = self.narrow_endgame_ordering(
                            st,
                            child,
                            bit,
                            cand.flips,
                            ord_empties,
                            alpha,
                        )?;
                        if selective {
                            ord +=
                                self.end_cache.history_score(hist_side, cand.square.index()) >> 4;
                        }
                        if cand.square.index() == second {
                            ord += if selective {
                                tree::ORDERING_TT / 2
                            } else {
                                256
                            };
                        }
                        cand.ordering = ord;
                    }
                }
            }
            // All-node や逆順競合分割では全候補を降順ソートして添字アクセスできるようにします。
            if !cut_node {
                for i in 1..remaining_count {
                    let key = rem[i];
                    let mut j = i;
                    while j > 0 && rem[j - 1].ordering < key.ordering {
                        rem[j] = rem[j - 1];
                        j -= 1;
                    }
                    rem[j] = key;
                }
            }
        }

        // オーダリング後に親 TT が他スレッドで解決していれば即カット
        let post_order_min = if exact {
            POST_ORDER_PARENT_CUTOFF_DEPTH
        } else {
            MIDGAME_ANCESTOR_MIN_DEPTH
        };
        if depth_key >= post_order_min
            && let Some(score) = self.parent_tt_cutoff(parent_tt)
        {
            self.abdada.ancestors.pop(saved_anc);
            return Ok(score);
        }

        let can_lmr = !exact
            && spec.probcut
            && !spec.strict_probcut
            && selective
            && self.quality_override == 0
            && !self.abdada.in_shallow;
        // 3. 第 1 パス：未使用の候補手を優先探索し、他スレッド探索中は `deferred` へ退避
        let cut_speculation =
            cut_node && selective && exact && empties <= SELECTIVE_CUT_DEFER_MAX_DEPTH;
        let reverse_contended = joined_contended && remaining_count > 1;
        let base_move_index = raw_count - remaining_count;
        let child_key = depth_key - 1;
        let mut cut_found = false;

        for step in 0..remaining_count {
            let idx = if reverse_contended {
                remaining_count - 1 - step
            } else {
                if cut_node && remaining_count - step > 1 {
                    tree::pick_best(rem, step);
                }
                step
            };
            let cand = rem[idx];
            let child_board = board.after_known_move(cand.square.bit(), cand.flips);
            let child_hash = in_flight_hash(child_board, child_spec);

            let can_defer = tt_move_tried
                || tt_move_deferred
                || step > 0
                || (all_node && (!exact || empties <= spec_defer_max))
                || cut_speculation;

            let (_claim, contended) = if can_defer {
                match in_flight.claim_fresh(child_hash) {
                    FreshClaim::Acquired(c) => (c, false),
                    FreshClaim::Busy => {
                        deferred.push(idx, child_hash);
                        continue;
                    }
                }
            } else if (exact && empties <= self.abdada.leaf_depth + 1)
                || (!exact && spec.depth == self.abdada.defer_depth)
            {
                if in_flight.active_count(child_hash) != 0
                    && let Some(cut_score) = self.wait_busy_leaf_nws(
                        in_flight,
                        parent_tt,
                        child_board,
                        child_hash,
                        child_spec,
                    )?
                {
                    self.abdada.ancestors.pop(saved_anc);
                    return Ok(cut_score);
                }
                let c = match in_flight.claim_fresh(child_hash) {
                    FreshClaim::Acquired(c) => c,
                    FreshClaim::Busy => in_flight.enter(child_hash),
                };
                (c, false)
            } else if exact && empties <= self.abdada.defer_depth {
                let contended = in_flight.active_count(child_hash) != 0;
                (in_flight.enter(child_hash), contended)
            } else if (exact && empties >= DEEP_ELDEST_CLAIM_DEPTH)
                || (!exact && spec.depth >= MIDGAME_DEEP_ELDEST_CLAIM_DEPTH)
            {
                (in_flight.enter(child_hash), false)
            } else {
                (Claim::untracked(), false)
            };

            let child_state = if update_child_eval {
                Some(ensure_st!().played(cand.square.bit(), cand.flips))
            } else {
                None
            };
            let move_index = base_move_index + idx;
            let lmr_r = if can_lmr {
                super::super::nws::midgame_lmr_reduction(
                    spec.depth,
                    move_index,
                    raw_count,
                    !self.runtime.endgame_job,
                )
            } else {
                0
            };
            let score = self.search_nws_child_abdada(NwsChildSearch {
                board: child_board,
                state: child_state.as_ref(),
                beta,
                spec: child_spec,
                cut_node,
                lmr_r,
                do_split: exact && cut_node && contended,
                child_key,
            })?;
            drop(_claim);
            check_unwind!();
            if score > best_score {
                best_score = score;
                if score >= beta {
                    self.stats.beta_cuts += 1;
                    best_sq = cand.square.index();
                    if !exact || selective {
                        let failed = if reverse_contended {
                            &rem[idx + 1..remaining_count]
                        } else {
                            &rem[..step]
                        };
                        self.end_cache.record_cutoff(
                            usize::from(empties & 1),
                            best_sq,
                            i32::from(spec.depth.min(20)) * 24,
                            failed.iter().map(|c| c.square.index()),
                        );
                    }
                    cut_found = true;
                    break;
                }
            }
        }

        // 4. 第 2 パス：後回しにした候補手を探索者数が少ない順に探索（TT 再照会つき）
        if !cut_found && !deferred.is_empty() {
            if let Some(score) = self.parent_tt_cutoff(parent_tt) {
                self.abdada.ancestors.pop(saved_anc);
                return Ok(score);
            }
            let wait_limit = if exact {
                LEAF_WAIT_LIMIT
            } else {
                MIDGAME_LEAF_WAIT_LIMIT
            };
            while !deferred.is_empty() {
                let (idx, child_hash) = {
                    let mut waiter = LeafWaiter::new();
                    loop {
                        let (slot, active) =
                            deferred.select_least_loaded(in_flight, self.abdada.thread_id);
                        let no_wait = if exact {
                            active == 0
                                || child_key >= self.abdada.defer_depth
                                || (cut_node && child_key > self.abdada.leaf_depth)
                        } else {
                            // 中盤の `child_depth == 4`（`defer_depth - 1`）はシリアル実行の TT 書き込み葉のため、
                            // 最大 30 µs 待機して他スレッドの TT 結果を回収し重複探索を抑える。
                            active == 0 || child_key >= self.abdada.defer_depth
                        };
                        if no_wait {
                            break deferred.take(slot);
                        }
                        if waiter.should_poll() {
                            if self.abdada_aborted() {
                                self.abdada.ancestors.pop(saved_anc);
                                return Err(Aborted);
                            }
                            if let Some(score) = self.parent_tt_cutoff(parent_tt) {
                                self.abdada.ancestors.pop(saved_anc);
                                return Ok(score);
                            }
                            if waiter.is_expired_limit(wait_limit) {
                                break deferred.take(slot);
                            }
                        }
                        std::hint::spin_loop();
                    }
                };
                let cand = rem[idx];
                let child_board = board.after_known_move(cand.square.bit(), cand.flips);
                let move_index = base_move_index + idx;
                let lmr_r = if can_lmr {
                    super::super::nws::midgame_lmr_reduction(
                        spec.depth,
                        move_index,
                        raw_count,
                        !self.runtime.endgame_job,
                    )
                } else {
                    0
                };

                // 他スレッドが既に子 TT を書き込んでいれば即回収する。
                // 中盤 LMR 対象手（`lmr_r > 0`）は縮小深さで fail-low した TT エントリも有効なため、
                // `reduced_spec` で上界 `upper <= alpha` を満たしていれば再探索と EvalState 更新を省く。
                if let Some(entry) = self.runtime.table.get(child_board) {
                    if tree::entry_fits(entry, child_spec, store_quality) {
                        let lower = -i32::from(entry.upper);
                        let upper = -i32::from(entry.lower);
                        if lower >= beta {
                            self.stats.tt_cuts += 1;
                            best_score = lower;
                            best_sq = cand.square.index();
                            break;
                        }
                        if upper <= alpha {
                            self.stats.tt_cuts += 1;
                            if upper > best_score {
                                best_score = upper;
                            }
                            continue;
                        }
                    } else if lmr_r > 0 {
                        let reduced_spec = SearchSpec {
                            depth: child_spec.depth.saturating_sub(lmr_r),
                            ..child_spec
                        };
                        if tree::entry_fits(entry, reduced_spec, store_quality) {
                            let upper = -i32::from(entry.lower);
                            if upper <= alpha {
                                self.stats.tt_cuts += 1;
                                if upper > best_score {
                                    best_score = upper;
                                }
                                continue;
                            }
                        }
                    }
                }

                let contended = exact
                    && child_key < self.abdada.defer_depth
                    && child_key > self.abdada.leaf_depth
                    && in_flight.active_count(child_hash) != 0;
                let _claim = in_flight.enter(child_hash);
                let child_state = if update_child_eval {
                    Some(ensure_st!().played(cand.square.bit(), cand.flips))
                } else {
                    None
                };
                let score = self.search_nws_child_abdada(NwsChildSearch {
                    board: child_board,
                    state: child_state.as_ref(),
                    beta,
                    spec: child_spec,
                    cut_node,
                    lmr_r,
                    do_split: exact && cut_node && contended,
                    child_key,
                })?;
                drop(_claim);
                check_unwind!();
                if score > best_score {
                    best_score = score;
                    if score >= beta {
                        self.stats.beta_cuts += 1;
                        best_sq = cand.square.index();
                        if !exact || selective {
                            self.end_cache.record_cutoff(
                                usize::from(empties & 1),
                                best_sq,
                                i32::from(spec.depth.min(20)) * 24,
                                std::iter::empty(),
                            );
                        }
                        break;
                    }
                }
            }
        }

        self.abdada.ancestors.pop(saved_anc);
        if self.abdada_aborted() {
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
}
