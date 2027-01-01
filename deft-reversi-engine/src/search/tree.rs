//! 中盤および広域終盤ノードの Alpha-Beta / PVS 探索木を実装するモジュールです。
//!
//! 置換表（TT：一度調べた局面の再利用）、ETC（Enhanced Transposition Cutoff：子局面を事前に置換表で調べて
//! 枝刈りする手法）、確定石による上界枝刈り、Multi-ProbCut（MPC：浅い探索から枝刈りを統計予測する手法）、
//! および葉近傍の簡易探索（`simple_search`）を統合しています。
//!
//! ## 出典
//!
//! - Null-Window 専用探索経路での親・子置換表プリフェッチ、`cut_node` 追跡による All-node の評価オーダリング省略、
//!   および空き 13 マスでのスレッドローカル Deep キャッシュ ETC は、
//!   [Neural Reversi](https://github.com/natsutteatsuiyone/neural-reversi)（GPL-3.0-or-later）の `search/pvs.rs`・`move_list/ordering.rs` に基づいています。
use super::endgame::endgame_ordering as fast_endgame_ordering;
use super::endgame::parity::odd_regions;
use super::*;
use crate::board::CORNERS;
use crate::board::flip::BoardFlipCtx;
use std::ops::ControlFlow;

/// Null-Window（幅 1 の窓）の中盤ノードでこの深さ未満なら置換表をスキップし、`ORDERED_SEARCH_DEPTH` 未満なら
/// ムーブオーダリング（候補手の並び替え）もスキップします。
pub(super) const SIMPLE_SEARCH_DEPTH: u8 = 4;
pub(super) const ORDERED_SEARCH_DEPTH: u8 = 3;
/// Null-Window の中盤ノードで子 TT 事前照会（ETC）を行う最小深さです。
pub(super) const MIDGAME_ETC_DEPTH: u8 = SIMPLE_SEARCH_DEPTH + 2;
/// 終盤ノード（汎用探索木）のムーブオーダリング重みです。
struct OrderingWeights {
    mobility: i32,
    corner: i32,
    tt: i32,
    parity: i32,
}
pub(super) const ORDERING_TT: i32 = 1 << 20;
const ORDERING: OrderingWeights = OrderingWeights {
    mobility: 16,
    corner: 128,
    tt: ORDERING_TT,
    parity: 17,
};
/// 中盤オーダリング（1/128 石単位）で置換表の候補手（`second` 等）へ与える優先度です。
pub(super) const MIDGAME_TT_PRIORITY: i32 = 1 << 15;

impl Context {
    /// スレッドローカルな探索コンテキストを生成します。
    pub(super) fn new(runtime: Arc<Runtime>) -> Self {
        Self {
            node_limited: runtime.control.node_limit.is_some(),
            quality_override: 0,
            runtime,
            stats: SearchStats::default(),
            end_cache: EndgameCache::default(),
            abdada: abdada::AbdadaState::default(),
        }
    }
    /// 現在のステージでスレッドローカル終盤ソルバが担当する最大空きマス数を返します。
    ///
    /// 完全読み準備の 99% ステージ（ルート空き 25 マス以上）では、`probcut_min = 14` で
    /// 空き 13 マスに ProbCut が発生しないため、空き 13 マスを直接ローカル終盤ソルバ（`DeepCache`）へ
    /// 委譲し、共有 TT の圧迫を抑えつつ最終 100% ステージへ `DeepCache` を引き継ぎます。
    #[inline(always)]
    pub(super) fn exact_leaf_max(&self) -> u8 {
        if self.abdada.active {
            self.abdada.leaf_depth
        } else if self.is_selective() {
            if self.runtime.exact_preparation
                && self.runtime.exact_leaf_max > super::endgame::LOCAL_END_MAX
                && self.active_quality(false) >= Selectivity::Percent99.quality()
            {
                super::endgame::LOCAL_END_MAX + 1
            } else {
                super::endgame::LOCAL_END_MAX
            }
        } else {
            self.runtime.exact_leaf_max
        }
    }
    /// 現在の探索が選択的（ProbCut 有効）かどうかを返します。
    /// ABDADA 実行中はエポック固有の `epoch_quality` を参照し、次ステージへの切替と競合しないようにします。
    #[inline(always)]
    pub(super) fn is_selective(&self) -> bool {
        if self.abdada.active {
            self.abdada.epoch_quality != 0
        } else {
            self.runtime.selective()
        }
    }
    /// ABDADA ホットパス向けの軽量中断チェックです（時刻確認を省き、停止要求とエポック終了のみ確認します）。
    #[inline(always)]
    pub(super) fn abdada_aborted(&self) -> bool {
        self.runtime.control.reason.load(Ordering::Relaxed) != 0 || self.abdada.epoch_ended()
    }
    /// 現在のステージで終盤 ProbCut を適用する最小空きマス数を返します。
    ///
    /// 完全読み準備の初期ステージ（83%・95%）は概算スコアと TT 最善手の高速取得が目的のため
    /// 空き 12 マスまで ProbCut を許可し、直前の 99% ステージのみ空き 14 マス以上に絞って
    /// 空き 13 マス以下を完全読み境界（`quality = 0` / `DeepCache`）として 100% ステージへ引き継ぎます。
    #[inline(always)]
    pub(super) fn active_endgame_probcut_min(&self) -> u8 {
        if self.runtime.exact_early_prep
            && self.is_selective()
            && self.active_quality(false) < Selectivity::Percent99.quality()
        {
            self.runtime.endgame_early_probcut_min
        } else {
            self.runtime.endgame_probcut_min
        }
    }
    /// 現在のノードで適用する ProbCut 選択率品質を返します（`quality_override` はスレッド専有）。
    #[inline(always)]
    pub(super) fn active_quality(&self, strict_probcut: bool) -> u8 {
        if strict_probcut {
            Selectivity::Percent99.quality()
        } else if self.quality_override != 0 {
            self.quality_override
        } else if self.abdada.active {
            self.abdada.epoch_quality
        } else {
            self.runtime.quality.load(Ordering::Relaxed)
        }
    }
    /// 全体の停止条件、または ABDADA エポック終了が発生しているかを返します。
    pub(super) fn aborted(&self) -> bool {
        self.runtime.control.check() || self.abdada.epoch_ended()
    }

    #[cold]
    #[inline(never)]
    pub(super) fn check_abdada_unwind(&mut self, quality: u8, exact: bool) -> bool {
        if self
            .abdada
            .ancestors
            .check_tt_due(self.stats.nodes, &self.runtime.table, quality, exact)
        {
            return true;
        }
        if let Some(target) = self.abdada.speculation
            && let Some(in_flight) = self.runtime.in_flight.as_deref()
            && (in_flight.active_count(target.eldest_hash) == 0
                || abdada::eldest_tt_resolved(&self.runtime.table, &target, quality))
        {
            self.abdada.ancestors.trigger_speculation_unwind();
            return true;
        }
        false
    }
    /// ノード訪問時に呼び出し、中断チェックとノード数上限の予約を行います。
    #[inline(always)]
    pub(super) fn enter(&mut self) -> Result<(), Aborted> {
        if !self.node_limited {
            if self.stats.nodes & 255 == 0 && self.aborted() {
                return Err(Aborted);
            }
            self.stats.nodes += 1;
            return Ok(());
        }
        self.enter_limited(1)
    }

    /// ムーブオーダリングの子局面評価や共有 TT の ETC 子照会をノード数へ計上します
    /// （Edax `COUNT_NODES = 7` / Neural Reversi 互換）。
    ///
    /// `node_limit` 未設定時は加算のみで終え、設定時のみ厳密な予算予約を行います。
    #[inline(always)]
    pub(super) fn count_work(&mut self, count: u64) -> Result<(), Aborted> {
        if !self.node_limited {
            self.stats.nodes += count;
            return Ok(());
        }
        self.enter_limited(count)
    }

    #[cold]
    #[inline(never)]
    fn enter_limited(&mut self, count: u64) -> Result<(), Aborted> {
        // 停止要求・時間制限のポーリングは負荷軽減のため 256 ノードバケット単位に間引きますが、
        // ハードなノード上限（`node_limit`）は検査・訪問ノードごとに厳密に予約します。
        if count == 0 {
            return Ok(());
        }
        let prev_bucket = self.stats.nodes >> 8;
        if (self.stats.nodes & 255 == 0
            || (self.stats.nodes.wrapping_add(count) >> 8) != prev_bucket)
            && self.aborted()
        {
            return Err(Aborted);
        }
        if let Some(limit) = self.runtime.control.node_limit
            && self
                .runtime
                .control
                .issued
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
                    n.checked_add(count).filter(|&next| next <= limit)
                })
                .is_err()
        {
            self.runtime.control.set(StopReason::NodeLimit);
            return Err(Aborted);
        }
        self.stats.nodes += count;
        Ok(())
    }
    /// 差分評価状態と指定評価モード（`use_pen`: フル評価 / `false`: 終盤軽量オーダリング）で
    /// 静的評価値を計算します（スレッドローカル評価キャッシュを使用）。
    #[inline(never)]
    pub(super) fn evaluate_mode(&mut self, board: Board, state: &EvalState, use_pen: bool) -> i32 {
        self.stats.evaluations += 1;
        let (slot, cached) = self.end_cache.eval.probe(board, use_pen);
        let raw = if let Some(raw) = cached {
            raw
        } else {
            let (raw, _) = self.runtime.model.evaluate_raw_indices_and_moves(
                &board,
                state.current_indices(),
                use_pen,
            );
            self.end_cache.eval.store(slot, board, raw, use_pen);
            raw
        };
        round_raw(raw)
    }
    /// 差分評価状態を用いて静的評価値を計算します（スレッドローカル評価キャッシュを使用）。
    #[inline(always)]
    pub(super) fn evaluate(&mut self, board: Board, state: &EvalState) -> i32 {
        self.evaluate_mode(board, state, true)
    }
    /// 計算済みの合法手マスク `moves` を再利用して静的評価値と `OPN4` 1 層目中間特徴量を返します（`SM2` ProbCut 用）。
    #[inline(never)]
    pub(super) fn evaluate_with_moves_and_l1(
        &mut self,
        board: Board,
        state: &EvalState,
        moves: u64,
    ) -> (i32, Option<crate::evaluation::Opn4L1Features>) {
        self.stats.evaluations += 1;
        let (slot, cached) = self.end_cache.eval.probe(board, true);
        let (raw, l1) = if let Some(raw) = cached {
            let l1 =
                self.runtime
                    .model
                    .extract_l1_with_moves(&board, state.current_indices(), moves);
            (raw, l1)
        } else {
            let (raw, l1) = self.runtime.model.evaluate_raw_indices_with_moves_and_l1(
                &board,
                state.current_indices(),
                moves,
            );
            self.end_cache.eval.store(slot, board, raw, true);
            (raw, l1)
        };
        (round_raw(raw), l1)
    }
    /// 計算済みの合法手マスク `moves` を再利用して静的評価値を計算します（スレッドローカル評価キャッシュを使用）。
    #[inline(never)]
    pub(super) fn evaluate_with_moves(
        &mut self,
        board: Board,
        state: &EvalState,
        moves: u64,
    ) -> i32 {
        self.stats.evaluations += 1;
        let (slot, cached) = self.end_cache.eval.probe(board, true);
        let raw = if let Some(raw) = cached {
            raw
        } else {
            let raw = self.runtime.model.evaluate_raw_indices_with_moves(
                &board,
                state.current_indices(),
                moves,
                true,
            );
            self.end_cache.eval.store(slot, board, raw, true);
            raw
        };
        round_raw(raw)
    }
    /// 静的評価値と、そのモビリティ計算で副産物として得られた合法手ビットマスクを返します。
    #[inline(never)]
    pub(super) fn evaluate_and_moves(&mut self, board: Board, state: &EvalState) -> (i32, u64) {
        self.stats.evaluations += 1;
        let (slot, cached) = self.end_cache.eval.probe(board, true);
        let (raw, moves) = if let Some(raw) = cached {
            (raw, board.get_moves())
        } else {
            let (raw, moves) = self.runtime.model.evaluate_raw_indices_and_moves(
                &board,
                state.current_indices(),
                true,
            );
            self.end_cache.eval.store(slot, board, raw, true);
            (raw, moves)
        };
        (round_raw(raw), moves)
    }
    /// Null-Window 子ノードで `EvalState` の差分更新が必要かを判定します。
    /// 広域窓の `node()` へ渡す `Position` には常に最新の `EvalState` が必要なため、この判定は
    /// `Option<&EvalState>` を受け取る Null-Window 経路専用です。
    #[inline(always)]
    pub(super) fn child_needs_eval_nws(&self, board: Board, exact: bool) -> bool {
        if !exact {
            return true;
        }
        let empties = board.empty_count();
        let leaf_max = self.exact_leaf_max();
        if empties <= leaf_max + 1 {
            return false;
        }
        // `leaf_max == LOCAL_END_MAX`（12）では `empties == 13` が `nws_pre_leaf_exact` へ直行し、
        // `leaf_max >= 13` では `empties >= 14` が常に `nws_node` の `narrow_endgame_ordering` を通ります。
        if empties == super::endgame::LOCAL_END_MAX + 2 && leaf_max == super::endgame::LOCAL_END_MAX
        {
            let selective = self.is_selective();
            let direct_pre = !selective || leaf_max + 1 < self.active_endgame_probcut_min();
            return !direct_pre;
        }
        true
    }

    /// 汎用探索ノード（PVS / Alpha-Beta）のエントリポイントです。
    /// Null-Window（`beta - alpha == 1`）の場合は軽量な [`nws_node`](Self::nws_node) へ委譲します。
    pub(super) fn node(
        &mut self,
        position: Position,
        mut alpha: i32,
        mut beta: i32,
        spec: SearchSpec,
    ) -> Result<Line, Aborted> {
        if beta - alpha == 1 {
            return self
                .nws_node(position.board, Some(&position.state), alpha, spec, true)
                .map(Line::leaf);
        }
        let Position { board, state } = position;
        let SearchSpec {
            depth,
            exact,
            probcut: allow_probcut,
            strict_probcut,
        } = spec;
        self.enter()?;
        if exact && board.empty_count() <= super::endgame::TAIL_EMPTIES {
            return self.tail_entered(board, alpha, beta);
        }
        // 呼び出し元の元の窓幅を保持します（置換表格納時の上下界種別判定に使います）。
        let window = (alpha, beta);
        let moves = board.get_moves();
        if moves == 0 {
            if board.get_opponent_moves() == 0 {
                self.stats.leaves += 1;
                return Ok(Line::leaf(board.final_score()));
            }
            let child = self.node(
                Position {
                    board: board.board_after_pass(),
                    state: state.passed(),
                },
                -beta,
                -alpha,
                spec,
            )?;
            return Ok(Line::prepend(Action::Pass, &child));
        }
        if depth == 0 {
            self.stats.leaves += 1;
            return Ok(Line::leaf(self.evaluate(board, &state)));
        }
        if !exact && depth == 1 {
            return self.one_ply(position, alpha, beta, allow_probcut);
        }
        let quality = if allow_probcut {
            self.active_quality(strict_probcut)
        } else {
            0
        };
        let cached = self.probe_tables(board, spec, quality, true);
        let mut known_lower = -64;
        if let Some(entry) = cached {
            self.stats.tt_hits += 1;
            if fits(entry, spec, quality) {
                let lower = i32::from(entry.lower);
                let upper = i32::from(entry.upper);
                let cut = if upper <= alpha {
                    Some(upper)
                } else if lower >= beta || lower == upper {
                    Some(lower)
                } else {
                    None
                };
                if let Some(score) = cut {
                    self.stats.tt_cuts += 1;
                    return Ok(Line::leaf(score));
                }
                alpha = alpha.max(lower);
                beta = beta.min(upper);
                if entry.quality == 0 || lower > window.0 {
                    known_lower = lower;
                }
            }
        }
        if self.quality_override != 0
            && allow_probcut
            && (!exact || board.empty_count() >= self.active_endgame_probcut_min())
            && let Some(score) = self.probcut(probcut::ProbCutQuery {
                board,
                state: &state,
                depth,
                alpha,
                beta,
                exact,
                moves,
                strict_probcut,
                hints: None,
                cut_node: true,
                skip_fail_high: false,
            })?
        {
            return Ok(Line::leaf(score));
        }
        let mut candidates = [Candidate {
            square: Square::lowest(1),
            flips: 0,
            ordering: 0,
        }; 64];
        let bounds = ChildBounds {
            original_alpha: window.0,
            alpha,
            beta,
            known_lower,
        };
        let (mut count, skipped_upper, bounds) =
            match self.child_tt_pass(board, moves, spec, quality, bounds, &mut candidates)? {
                ControlFlow::Continue(pass) => pass,
                ControlFlow::Break(score) => {
                    self.stats.tt_cuts += 1;
                    return Ok(Line::leaf(score));
                }
            };
        let ChildBounds {
            mut alpha,
            known_lower,
            ..
        } = bounds;
        // TT・子 TT による窓縮小後の `alpha`。これを超えた手だけが下界を証明した最善手になる。
        let search_alpha = alpha;
        let child_spec = SearchSpec {
            depth: depth - 1,
            ..spec
        };
        let tt_move = cached.map_or(64, |e| e.best);
        let second = cached.map_or(64, |e| e.second);
        let use_abdada_pv = self.abdada.active
            && !self.abdada.in_shallow
            && self.quality_override == 0
            && if exact {
                board.empty_count() >= self.abdada.defer_depth
            } else {
                allow_probcut && !strict_probcut && depth >= self.abdada.defer_depth
            };
        if use_abdada_pv {
            let candidates = &mut candidates[..count];
            return self.node_search_moves_abdada(abdada::NodePvAbdadaArgs {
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
            });
        }
        let preferred =
            if let Some(index) = (0..count).find(|&i| candidates[i].square.index() == tt_move) {
                let candidate = candidates[index];
                candidates.copy_within(index + 1..count, index);
                count -= 1;
                let child = self.node(candidate.child(position), -beta, -alpha, child_spec)?;
                let mut line = Line::prepend(candidate.action(), &child);
                alpha = alpha.max(line.score);
                if alpha >= beta {
                    self.stats.beta_cuts += 1;
                    if self.aborted() {
                        return Err(Aborted);
                    }
                    line.score = line.score.max(known_lower);
                    self.store_node_line(board, &line, window, search_alpha, spec, quality);
                    return Ok(line);
                }
                Some(line)
            } else {
                None
            };
        let candidates = &mut candidates[..count];
        self.score_moves(position, candidates, alpha, beta, spec, second)?;
        let (start, first) = if let Some(line) = preferred {
            (0, line)
        } else {
            pick_best(candidates, 0);
            let first = candidates[0];
            let child = self.node(first.child(position), -beta, -alpha, child_spec)?;
            (1, Line::prepend(first.action(), &child))
        };
        let mut best = self.search_siblings(
            position,
            candidates,
            start,
            first,
            (alpha, beta),
            child_spec,
        )?;
        if self.aborted() {
            return Err(Aborted);
        }
        if skipped_upper > best.score {
            best = Line::leaf(skipped_upper);
        }
        best.score = best.score.max(known_lower);
        self.store_node_line(board, &best, window, search_alpha, spec, quality);
        Ok(best)
    }

    /// `board` に対応する置換表エントリを取得します。
    #[inline(always)]
    fn probe_tables(
        &self,
        board: Board,
        spec: SearchSpec,
        quality: u8,
        wide: bool,
    ) -> Option<Entry> {
        let main = self.runtime.table.get(board);
        let pv = if spec.exact && wide {
            self.runtime.pv_table.get(board)
        } else {
            None
        };
        let matches = |entry: Entry| fits(entry, spec, quality);
        match (pv, main) {
            (Some(pv), Some(main)) if matches(pv) && matches(main) => Some(
                if i32::from(pv.upper) - i32::from(pv.lower)
                    <= i32::from(main.upper) - i32::from(main.lower)
                {
                    pv
                } else {
                    main
                },
            ),
            (Some(pv), _) if matches(pv) => Some(pv),
            (_, Some(main)) if matches(main) => Some(main),
            _ => pv.or(main),
        }
    }

    /// 広域窓ノード向けの Enhanced Transposition Cutoff（ETC）です。
    #[inline(always)]
    fn child_tt_pass(
        &mut self,
        board: Board,
        mut moves: u64,
        spec: SearchSpec,
        quality: u8,
        mut bounds: ChildBounds,
        candidates: &mut [Candidate; 64],
    ) -> Result<ControlFlow<i32, (usize, i32, ChildBounds)>, Aborted> {
        let SearchSpec { depth, exact, .. } = spec;
        let mut count = 0;
        let mut skipped_upper = -65;
        let flip_ctx = BoardFlipCtx::new(board.player_bits(), board.opponent_bits());
        while moves != 0 {
            let sq = moves.trailing_zeros() as usize;
            let bit = 1u64 << sq;
            moves &= moves - 1;
            let flips = flip_ctx.flip1(sq);
            let probe = if exact {
                board.empty_count()
                    > super::endgame::LOCAL_END_MAX + u8::from(bounds.beta - bounds.alpha == 1)
            } else {
                depth >= 4
            };
            if probe {
                self.count_work(1)?;
                if let Some(entry) = self.runtime.table.get(board.after_known_move(bit, flips))
                    && entry.exact_mode == exact
                    && entry.depth == depth - 1
                    && (entry.quality == quality
                        || entry.quality == 0
                        || (quality != 0 && entry.quality > quality))
                {
                    let lower = -i32::from(entry.upper);
                    let upper = -i32::from(entry.lower);
                    if lower >= bounds.beta {
                        return Ok(ControlFlow::Break(lower));
                    }
                    if upper <= bounds.original_alpha {
                        skipped_upper = skipped_upper.max(upper);
                        continue;
                    }
                    bounds.alpha = bounds.alpha.max(lower);
                    if entry.quality == 0 || lower > bounds.original_alpha {
                        bounds.known_lower = bounds.known_lower.max(lower);
                    }
                }
            }
            candidates[count] = Candidate {
                square: Square::lowest(bit),
                flips,
                ordering: 0,
            };
            count += 1;
        }
        if count == 0 {
            return Ok(ControlFlow::Break(skipped_upper));
        }
        Ok(ControlFlow::Continue((count, skipped_upper, bounds)))
    }

    /// 各候補手にオーダリングキーを付与します（広域窓ノード向け）。
    #[inline(always)]
    pub(super) fn score_moves(
        &mut self,
        position: Position,
        candidates: &mut [Candidate],
        alpha: i32,
        beta: i32,
        spec: SearchSpec,
        second: u8,
    ) -> Result<(), Aborted> {
        let SearchSpec { depth, exact, .. } = spec;
        let board = position.board;
        let only_move = candidates.len() <= 1;
        let odd_regions = if exact { odd_regions(board) } else { 0 };
        let tt_priority = if exact {
            ORDERING.tt
        } else {
            MIDGAME_TT_PRIORITY
        };
        for candidate in candidates {
            let bit = candidate.square.bit();
            let flips = candidate.flips;
            let child = board.after_known_move(bit, flips);
            let mut ordering = if only_move {
                0
            } else if !exact {
                self.midgame_ordering(&position.state, child, bit, flips, alpha, depth)?
            } else if board.empty_count() >= super::endgame::LOCAL_END_MAX {
                self.endgame_ordering(position, child, bit, flips, alpha, beta)?
            } else {
                self.count_work(1)?;
                let mut value = -(child.get_moves().count_ones() as i32) * ORDERING.mobility;
                if bit & odd_regions != 0 {
                    value += ORDERING.parity;
                }
                if bit & CORNERS != 0 {
                    value += ORDERING.corner;
                }
                value
            };
            if candidate.square.index() == second {
                ordering += tt_priority / 2;
            }
            candidate.ordering = ordering;
        }
        Ok(())
    }

    /// 先頭手探索後、残りの兄弟候補 `candidates[start..]` を探索します。
    #[inline(always)]
    fn search_siblings(
        &mut self,
        position: Position,
        candidates: &mut [Candidate],
        start: usize,
        mut best: Line,
        (alpha, beta): (i32, i32),
        child_spec: SearchSpec,
    ) -> Result<Line, Aborted> {
        let mut alpha = alpha.max(best.score);
        if alpha >= beta {
            self.stats.beta_cuts += 1;
            return Ok(best);
        }
        let count = candidates.len();
        let mut index = start;
        while index < count {
            pick_best(candidates, index);
            let line = self.sibling(
                position,
                candidates[index],
                (alpha, beta),
                child_spec,
                true,
                None,
            )?;
            index += 1;
            if line.score > best.score {
                best = line;
            }
            alpha = alpha.max(best.score);
            if alpha >= beta {
                self.stats.beta_cuts += 1;
                break;
            }
        }
        Ok(best)
    }

    pub(super) fn store_node_line(
        &mut self,
        board: Board,
        line: &Line,
        (alpha, beta): (i32, i32),
        search_alpha: i32,
        spec: SearchSpec,
        quality: u8,
    ) {
        debug_assert!(
            (-64..=64).contains(&line.score),
            "invalid node TT score: {}",
            line.score
        );
        let (lower, upper) = if line.score <= alpha {
            (-64, line.score as i8)
        } else if line.score >= beta {
            (line.score as i8, 64)
        } else {
            (line.score as i8, line.score as i8)
        };
        // 窓縮小後の `search_alpha` を真に上回った手だけが下界を証明しているため、
        // `line.score <= search_alpha`（探索上の fail-low）では未証明の手を `best` に保存しない。
        let best_move = if line.score <= search_alpha {
            64
        } else {
            match line.actions[0] {
                Some(Action::Place(s)) => s.index(),
                _ => 64,
            }
        };
        let entry = Entry {
            lower,
            upper,
            depth: spec.depth,
            quality,
            best: best_move,
            second: 64,
            generation: self.runtime.generation,
            exact_mode: spec.exact,
        };
        if self.quality_override != 0 {
            let (idx, sig) = self.runtime.table.slot(board);
            self.runtime.table.store_ordering_slot(idx, sig, entry);
        } else {
            self.runtime.table.store(board, entry);
        }
        if spec.exact && beta - alpha > 1 {
            self.runtime.pv_table.store(board, entry);
        }
    }

    /// 2 番目以降の手を Null-Window で探索し、窓内（`alpha < score < beta`）に入った場合だけフルウィンドウで再探索します。
    /// ABDADA から呼ばれる場合は、高コストなフルウィンドウ再探索に入る前に `claim` を解放して他スレッドの協力を許します。
    pub(super) fn sibling(
        &mut self,
        position: Position,
        candidate: Candidate,
        (alpha, beta): (i32, i32),
        spec: SearchSpec,
        child_cut_node: bool,
        mut claim: Option<abdada::Claim<'_>>,
    ) -> Result<Line, Aborted> {
        let bit = candidate.square.bit();
        let child_board = position.board.after_known_move(bit, candidate.flips);
        let update_eval = self.child_needs_eval_nws(position.board, spec.exact);
        let child_state = if update_eval {
            Some(position.state.played(bit, candidate.flips))
        } else {
            None
        };
        let score = -self.nws_node(
            child_board,
            child_state.as_ref(),
            -alpha - 1,
            spec,
            child_cut_node,
        )?;
        if self.abdada_aborted() {
            return Err(Aborted);
        }
        if score > alpha && score < beta {
            if spec.exact && self.is_selective() && beta - alpha == 2 && (alpha & 1) != 0 {
                let score2 = -self.nws_node(
                    child_board,
                    child_state.as_ref(),
                    -beta,
                    spec,
                    child_cut_node,
                )?;
                if self.abdada_aborted() {
                    return Err(Aborted);
                }
                if score2 >= beta {
                    let mut line = Line::leaf(score2);
                    line.actions[0] = Some(candidate.action());
                    line.len = 1;
                    return Ok(line);
                }
            }
            if let Some(c) = claim.take() {
                drop(c);
            }
            let next_state = match child_state {
                Some(s) => s,
                None => position.state.played(bit, candidate.flips),
            };
            let child = self.node(
                Position {
                    board: child_board,
                    state: next_state,
                },
                -beta,
                -alpha,
                spec,
            )?;
            return Ok(Line::prepend(candidate.action(), &child));
        }
        let mut line = Line::leaf(score);
        line.actions[0] = Some(candidate.action());
        line.len = 1;
        Ok(line)
    }
}

/// 置換表エントリが現在の探索仕様（深さ・品質・完全読みモード）に適合し、その上下界が有効かを判定します。
#[inline(always)]
pub(super) fn entry_fits(entry: Entry, spec: SearchSpec, quality: u8) -> bool {
    fits(entry, spec, quality)
}

fn fits(entry: Entry, spec: SearchSpec, quality: u8) -> bool {
    entry.depth == spec.depth
        && entry.exact_mode == spec.exact
        && (entry.quality == quality
            || entry.quality == 0
            || (quality != 0 && entry.quality > quality))
}

/// 子 TT パス（ETC）が読み取り・更新する境界値です。
#[derive(Clone, Copy)]
struct ChildBounds {
    original_alpha: i32,
    alpha: i32,
    beta: i32,
    known_lower: i32,
}

impl Context {
    /// `candidates` に高速なモビリティ＋隅確定石ベースのオーダリングスコアを付与し、
    /// 評価した候補手数をノード数へ計上します。
    #[inline(always)]
    pub(super) fn score_fast_ordering(
        &mut self,
        board: Board,
        candidates: &mut [Candidate],
        second: u8,
        tt_priority: i32,
        hist_side: usize,
    ) -> Result<(), Aborted> {
        self.count_work(candidates.len() as u64)?;
        let history = &self.end_cache.history[hist_side];
        for cand in candidates.iter_mut() {
            let bit = cand.square.bit();
            let child = board.after_known_move(bit, cand.flips);
            let mut ord = fast_endgame_ordering(child, child.get_moves(), bit)
                + history[usize::from(cand.square.index())];
            if cand.square.index() == second {
                ord += tt_priority / 2;
            }
            cand.ordering = ord;
        }
        Ok(())
    }

    /// All-node で評価関数オーダリングを省く場合の軽量モビリティ並び替えを行い、
    /// 評価した候補手数をノード数へ計上します。
    #[inline(always)]
    pub(super) fn score_mobility_only(
        &mut self,
        board: Board,
        candidates: &mut [Candidate],
        second: u8,
    ) -> Result<(), Aborted> {
        self.count_work(candidates.len() as u64)?;
        for cand in candidates.iter_mut() {
            let child = board.after_known_move(cand.square.bit(), cand.flips);
            let m = child.get_moves();
            let mut ord = -((m.count_ones() + (m & CORNERS).count_ones()) as i32);
            if cand.square.index() == second {
                ord += 4;
            }
            cand.ordering = ord;
        }
        Ok(())
    }
}

/// 1/128 石単位の生評価値を `[-64, 64]` の整数石差へ四捨五入します。
#[inline(always)]
pub(super) fn round_raw(raw: i32) -> i32 {
    ((raw + raw.signum() * 64) / 128).clamp(-64, 64)
}

/// `candidates[index..]` の中で最もオーダリングスコアが高い要素を `index` 位置へスワップします。
#[inline(always)]
pub(super) fn pick_best(candidates: &mut [Candidate], index: usize) {
    let mut best = index;
    let mut best_score = candidates[index].ordering;
    for (i, cand) in candidates.iter().enumerate().skip(index + 1) {
        let s = cand.ordering;
        if s > best_score {
            best_score = s;
            best = i;
        }
    }
    candidates.swap(index, best);
}

impl Context {
    // 深さ 1 ではオーダリングのために子局面を評価すると同じ葉を 2 回評価することになるため、直接探索します。
    fn one_ply(
        &mut self,
        position: Position,
        mut alpha: i32,
        beta: i32,
        probcut: bool,
    ) -> Result<Line, Aborted> {
        let mut moves = position.board.get_moves();
        let mut best = Line::leaf(-65);
        while moves != 0 {
            let bit = moves.isolate_lowest_one();
            moves &= moves - 1;
            let flips = position.board.flip_mask(bit);
            let next = Position {
                board: position.board.after_known_move(bit, flips),
                state: position.state.played(bit, flips),
            };
            let child = self.node(
                next,
                -beta,
                -alpha,
                SearchSpec {
                    depth: 0,
                    exact: false,
                    probcut,
                    strict_probcut: false,
                },
            )?;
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
}

#[cfg(test)]
mod tt_tests {
    use super::super::session::test_context;
    use super::*;
    #[test]
    fn thirteen_empty_research_matches_eager_evaluation_state() {
        let model = Arc::new(PatternModel::nonzero_for_tests());
        for seed in [17u64, 101] {
            let board = crate::test_util::random_board(seed, 14);
            assert_eq!(board.empty_count(), 14);
            let moves = board.get_moves();
            assert_ne!(moves, 0);
            let bit = moves.isolate_lowest_one();
            let candidate = Candidate {
                square: Square::lowest(bit),
                flips: board.flip_mask(bit),
                ordering: 0,
            };
            let position = Position {
                board,
                state: EvalState::from_board(board),
            };
            let next = candidate.child(position);
            let spec = SearchSpec {
                depth: 13,
                exact: true,
                probcut: false,
                strict_probcut: false,
            };
            let make_context = || {
                let mut context = test_context();
                Arc::get_mut(&mut context.runtime).unwrap().model = model.clone();
                context
            };
            // sibling() がフルウィンドウ再探索を行う必要があるため、窓の内側のスコアを探します。
            let expected = -make_context().node(next, -64, 64, spec).unwrap().score;
            assert!((-64..64).contains(&expected));
            let alpha = expected - 1;
            let beta = 64;
            let mut eager = make_context();
            let narrow = eager.node(next, -alpha - 1, -alpha, spec).unwrap();
            assert!(-narrow.score > alpha && -narrow.score < beta);
            let reference = eager.node(next, -beta, -alpha, spec).unwrap();

            let mut lazy = make_context();
            let actual = lazy
                .sibling(position, candidate, (alpha, beta), spec, true, None)
                .unwrap();
            assert_eq!(actual.score, -reference.score);
            assert_eq!(
                actual.moves(),
                Line::prepend(candidate.action(), &reference).moves()
            );
            assert!(lazy.stats.evaluations > 0);
            assert_eq!(lazy.stats.nodes, eager.stats.nodes);
            assert_eq!(lazy.stats.evaluations, eager.stats.evaluations);
        }
    }
    #[test]
    fn forced_move_skips_ordering_evaluation() {
        let board = Board::from_bits(1, 2).unwrap();
        assert!(board.get_moves().is_power_of_two());
        let mut context = test_context();
        let line = context
            .node(
                Position {
                    board,
                    state: EvalState::from_board(board),
                },
                -64,
                64,
                SearchSpec {
                    depth: 3,
                    exact: false,
                    probcut: false,
                    strict_probcut: false,
                },
            )
            .unwrap();
        assert_eq!(line.score, 64);
        assert_eq!(context.stats.evaluations, 0);
        assert_eq!(context.stats.nodes, 2);
    }
    fn entry(depth: u8, lower: i8, upper: i8) -> Entry {
        Entry {
            lower,
            upper,
            depth,
            quality: 0,
            best: 19,
            second: 64,
            generation: 1,
            exact_mode: false,
        }
    }
    #[test]
    fn tt_move_cuts_before_other_moves_are_evaluated() {
        let board = Board::new();
        let bit = 1u64 << (63 - board.get_moves().leading_zeros());
        let mut context = test_context();
        let mut hint = entry(1, -64, 64);
        hint.best = bit.trailing_zeros() as u8;
        context.runtime.table.store(board, hint);
        context
            .runtime
            .table
            .store(board.board_after_move(bit), entry(2, -7, -7));
        // 広域窓: 浅い Null-Window 中盤ノードは TT をスキップし、深さ 4 以上では子 TT パスが先に枝刈りします。
        let line = context
            .node(
                Position {
                    board,
                    state: EvalState::from_board(board),
                },
                -1,
                1,
                SearchSpec {
                    depth: 3,
                    exact: false,
                    probcut: false,
                    strict_probcut: false,
                },
            )
            .unwrap();
        assert_eq!(line.score, 7);
        assert_eq!(context.stats.nodes, 2);
        assert_eq!(context.stats.evaluations, 0);
        let saved = context.runtime.table.get(board).unwrap();
        assert_eq!(saved.best, hint.best);
        assert_eq!(saved.lower, 7);
        assert_eq!(saved.depth, 3);
    }
    #[test]
    fn child_tt_cut_precedes_tt_move_search() {
        let board = Board::new();
        let bit = 1u64 << (63 - board.get_moves().leading_zeros());
        let mut context = test_context();
        context.runtime.table.store(board, entry(1, -64, 64));
        context.runtime.table.store(
            board.board_after_move(bit),
            entry(MIDGAME_ETC_DEPTH - 1, -7, -7),
        );
        let spec = SearchSpec {
            depth: MIDGAME_ETC_DEPTH,
            exact: false,
            probcut: true,
            strict_probcut: false,
        };
        let position = Position {
            board,
            state: EvalState::from_board(board),
        };
        assert_eq!(context.node(position, -1, 0, spec).unwrap().score, 7);
        // 親ノード訪問 1 ＋ ETC で照会した子局面数（最大 4、最上位ビットの合法手ヒットで即座に終了）。
        assert_eq!(context.stats.nodes, 5);
        assert_eq!(context.stats.evaluations, 0);
    }
    fn search(context: &mut Context, alpha: i32, beta: i32) -> i32 {
        let board = Board::new();
        context
            .node(
                Position {
                    board,
                    state: EvalState::from_board(board),
                },
                alpha,
                beta,
                SearchSpec {
                    depth: 4,
                    exact: false,
                    probcut: true,
                    strict_probcut: false,
                },
            )
            .unwrap()
            .score
    }
    #[test]
    fn shallow_null_window_midgame_nodes_skip_the_tt() {
        let board = Board::new();
        let mut context = test_context();
        context
            .runtime
            .table
            .store(board, entry(SIMPLE_SEARCH_DEPTH - 1, 7, 7));
        let spec = SearchSpec {
            depth: SIMPLE_SEARCH_DEPTH - 1,
            exact: false,
            probcut: false,
            strict_probcut: false,
        };
        let position = Position {
            board,
            state: EvalState::from_board(board),
        };
        let score = context.node(position, -1, 0, spec).unwrap().score;
        assert_eq!(context.stats.tt_cuts, 0);
        assert!(context.stats.nodes > 1);
        // TT を使った全幅探索と同じ値になることを確かめます。
        let mut wide = test_context();
        let full = wide.node(position, -64, 64, spec).unwrap().score;
        assert_eq!(score >= 0, full >= 0);
    }
    #[test]
    fn wide_window_tt_cuts_require_matching_depth_mode_and_selectivity() {
        let mut context = test_context();
        context.runtime.table.store(Board::new(), entry(4, 7, 7));
        assert_eq!(search(&mut context, -10, 10), 7);
        assert_eq!(context.stats.nodes, 1);
        assert_eq!(context.stats.tt_cuts, 1);
        for mismatch in 0..3 {
            let mut context = test_context();
            let mut value = entry(4, 7, 7);
            match mismatch {
                0 => value.depth = 5,
                1 => value.quality = 3,
                _ => value.exact_mode = true,
            }
            context.runtime.table.store(Board::new(), value);
            assert_eq!(search(&mut context, -10, 10), 0);
            assert!(context.stats.nodes > 1);
        }
    }
    #[test]
    fn wide_window_narrowing_combines_complementary_bounds() {
        for (lower, upper) in [(-64, 0), (0, 64)] {
            let mut context = test_context();
            context
                .runtime
                .table
                .store(Board::new(), entry(4, lower, upper));
            assert_eq!(search(&mut context, -10, 10), 0);
            let value = context.runtime.table.get(Board::new()).unwrap();
            assert_eq!((value.lower, value.upper), (0, 0));
        }
    }
    #[test]
    fn wide_etc_retains_the_largest_skipped_upper_bound() {
        let mut context = test_context();
        let board = Board::new();
        let mut moves = board.get_moves();
        let mut first = true;
        while moves != 0 {
            let bit = moves.isolate_lowest_one();
            moves &= moves - 1;
            context.runtime.table.store(
                board.board_after_move(bit),
                entry(3, if first { 0 } else { 5 }, 64),
            );
            first = false;
        }
        assert_eq!(search(&mut context, 0, 10), 0);
        // 親ノード訪問 1 ＋ 初期局面の 4 合法手を ETC で全照会。
        assert_eq!(context.stats.nodes, 5);
        assert_eq!(context.stats.evaluations, 0);
    }
    #[test]
    fn selective_narrowed_beta_pv_cutoff_does_not_promote_to_exact() {
        // 7 空き局面を作り、選択的 TT により狭まった beta (< window.1) での preferred child カットが
        // `quality = 0` の exact 値へ誤昇格しないことを検証する。
        let mut board = Board::new();
        while board.empty_count() > 7 {
            let moves = board.get_moves();
            if moves == 0 {
                board = board.board_after_pass();
            } else {
                board = board.board_after_move(moves.isolate_lowest_one());
            }
        }
        let moves = board.get_moves();
        assert!(moves != 0);
        let first_bit = moves.isolate_lowest_one();
        let first_sq = first_bit.trailing_zeros() as u8;
        let spec = SearchSpec {
            depth: board.empty_count(),
            exact: true,
            probcut: true,
            strict_probcut: false,
        };
        let child_board = board.board_after_move(first_bit);
        let mut ref_ctx = test_context();
        let child_score = -ref_ctx
            .node(
                Position {
                    board: child_board,
                    state: EvalState::from_board(child_board),
                },
                -64,
                64,
                SearchSpec {
                    depth: spec.depth - 1,
                    exact: true,
                    probcut: false,
                    strict_probcut: false,
                },
            )
            .unwrap()
            .score;
        assert!(child_score > -60 && child_score < 64);

        let narrowed_upper = (child_score - 2) as i8;
        let mut context = test_context();
        context.quality_override = 1;
        context.runtime.table.store(
            board,
            Entry {
                lower: -64,
                upper: narrowed_upper,
                depth: spec.depth,
                quality: 1,
                best: first_sq,
                second: 64,
                generation: 1,
                exact_mode: true,
            },
        );
        let line = context
            .node(
                Position {
                    board,
                    state: EvalState::from_board(board),
                },
                -64,
                64,
                spec,
            )
            .unwrap();
        assert!(line.score >= i32::from(narrowed_upper) && line.score < 64);
        let saved = context.runtime.table.get(board).unwrap();
        assert_ne!(
            saved.quality, 0,
            "selective wide-window node must never be promoted to an exact (quality=0) TT entry"
        );
    }

    #[test]
    fn thirteen_to_twelve_pv_keeps_eval_state_in_bounds() {
        // C1 回帰テスト: 空き 13→12 マスの PV 遷移で `EvalState` 更新が省略されると
        // パターン添字が `u16` ラップして範囲外アクセス（UB）になる。
        let board = Board::from_bits(0xa557_0d1d_1519_a142, 0x10a0_f2e2_ea66_1408).unwrap();
        assert_eq!(board.empty_count(), 13);
        let c1 = Square::from_xy(2, 0).unwrap();
        assert_ne!(board.get_moves() & c1.bit(), 0);
        let model = Arc::new(PatternModel::nonzero_for_tests());
        let mut context = test_context();
        Arc::get_mut(&mut context.runtime).unwrap().model = model;
        context.runtime.table.store(
            board,
            Entry {
                lower: -64,
                upper: 64,
                depth: 13,
                quality: 0,
                best: c1.index(),
                second: 64,
                generation: 1,
                exact_mode: true,
            },
        );
        let spec = SearchSpec {
            depth: 13,
            exact: true,
            probcut: false,
            strict_probcut: false,
        };
        let line = context
            .node(
                Position {
                    board,
                    state: EvalState::from_board(board),
                },
                -64,
                64,
                spec,
            )
            .unwrap();
        assert!((-64..=64).contains(&line.score));
    }

    #[test]
    fn pre_leaf_exact_preserves_skipped_upper_after_tt_move_fail_low() {
        // C2 回帰テスト: `nws_pre_leaf_exact` で ETC により上界 +16 で省略した手がある状態で
        // TT 候補手（D6、スコア -64）が fail-low しても `skipped_upper`（+16）を失わないこと。
        let board = Board::from_bits(0x0000_0000_0800_0000, 0xf2fe_f6f9_f3bf_ff7c).unwrap();
        assert_eq!(board.empty_count(), 13);
        let a1 = Square::from_xy(0, 0).unwrap();
        let d6 = Square::from_xy(3, 5).unwrap();
        assert_ne!(board.get_moves() & a1.bit(), 0);
        assert_ne!(board.get_moves() & d6.bit(), 0);
        let a1_child = board.board_after_move(a1.bit());

        let mut context = test_context();
        // A1 の子局面（空き 12 マス）を先に探索して、ローカル Deep キャッシュへ下界 -16 を登録する。
        let child_score = context.tail_score_entered(a1_child, -17, -16).unwrap();
        assert_eq!(child_score, -16);
        context.runtime.table.store(
            board,
            Entry {
                lower: -64,
                upper: 64,
                depth: 4,
                quality: 0,
                best: d6.index(),
                second: 64,
                generation: 1,
                exact_mode: false,
            },
        );
        let spec = SearchSpec {
            depth: 13,
            exact: true,
            probcut: false,
            strict_probcut: false,
        };
        let score = context.nws_node(board, None, 16, spec, true).unwrap();
        assert_eq!(
            score, 16,
            "skipped_upper (+16) must not be overwritten by -64"
        );
    }

    #[test]
    fn abdada_tail_stop_never_leaks_zero_on_control_reason() {
        // H1 回帰テスト: ABDADA のエポック未変更かつ 256 ノード未満でも、`Control.reason != 0` で
        // 早期終了した `ordered_fast_stop` が中断センチネルを正常スコア 0 として漏らさないこと。
        let parent = Board::from_bits(0x0cc5_c321_01ff_ac12, 0xf038_3cde_fe00_0000).unwrap();
        assert_eq!(parent.empty_count(), 13);
        let moves = parent.get_moves();
        assert!(moves.is_power_of_two());
        let child = parent.board_after_move(moves);
        assert_eq!(child.empty_count(), 12);

        let mut context = test_context();
        let in_flight = Arc::new(abdada::InFlightTable::new());
        let epoch = Arc::new(Padded(AtomicU64::new(1)));
        Arc::get_mut(&mut context.runtime).unwrap().in_flight = Some(in_flight.clone());
        context
            .abdada
            .bind_epoch(epoch, in_flight, 0, 1, 1, 12, 13, 0);
        // エポックは 1 のまま、`Control.reason` だけを停止状態にする。
        context.runtime.control.set(StopReason::Requested);
        let res = context.tail_score_entered_with_moves(child, 0, 1, child.get_moves());
        context.abdada.unbind();
        assert!(
            res.is_err(),
            "aborted ordered_fast_stop must return Err(Aborted), not Ok((0, _))"
        );
    }

    #[test]
    fn selective_wide_window_never_stores_exact_tt_or_pv_entry() {
        // C3 回帰テスト: 選択ステージの広い探索窓で探索しても、
        // 共有 TT および `pv_table` に `quality = 0`（完全読み）で誤昇格されないこと。
        let board = crate::test_util::random_board(19, 15);
        assert_eq!(board.empty_count(), 15);
        let workers = Workers::new(0).unwrap();
        let runtime = Arc::new(Runtime {
            model: Arc::new(PatternModel::zero()),
            table: Arc::new(Table::new(1).unwrap()),
            pv_table: Arc::new(Table::new(1).unwrap()),
            pool: workers.pool.clone(),
            in_flight: None,
            control: Control {
                reason: AtomicU8::new(0),
                stop: StopHandle::new(),
                deadline: None,
                node_limit: None,
                issued: Padded(AtomicU64::new(0)),
            },
            generation: 1,
            stats: Padded(Mutex::new(SearchStats::default())),
            parallel: false,
            threads: 1,
            cache_threads: 1,
            exact_leaf_max: super::endgame::LOCAL_END_MAX,
            quality: AtomicU8::new(Selectivity::Percent83.quality()),
            rules: Arc::from([]),
            sigmas: ProbCutSigmas::NORMAL,
            sigma_mult: None,
            endgame_probcut_min: super::endgame::EXACT_PREPARATION_PROBCUT_MIN,
            endgame_early_probcut_min: super::endgame::EXACT_PREPARATION_PROBCUT_MIN,
            midgame_probcut_min: u8::MAX,
            exact_preparation: true,
            endgame_job: true,
            exact_early_prep: false,
            cache_epoch: 0,
            history_epoch: 0,
        });
        let mut context = Context::new(runtime.clone());
        let spec = SearchSpec {
            depth: 15,
            exact: true,
            probcut: true,
            strict_probcut: false,
        };
        let line = context
            .node(
                Position {
                    board,
                    state: EvalState::from_board(board),
                },
                -64,
                64,
                spec,
            )
            .unwrap();
        assert!((-64..=64).contains(&line.score));
        let main_entry = runtime.table.get(board).unwrap();
        let pv_entry = runtime.pv_table.get(board).unwrap();
        assert_eq!(main_entry.quality, Selectivity::Percent83.quality());
        assert_eq!(pv_entry.quality, Selectivity::Percent83.quality());
    }

    #[test]
    fn selective_depth3_futility_never_pollutes_mid_cache() {
        let board = crate::test_util::random_board(42, 36);
        let state = EvalState::from_board(board);
        let mut context = test_context();
        {
            let rt = Arc::get_mut(&mut context.runtime).unwrap();
            rt.quality
                .store(Selectivity::Percent83.quality(), Ordering::Relaxed);
            rt.midgame_probcut_min = 4;
            rt.endgame_job = false;
        }
        // 深さ 3 の選択探索では子（深さ 2）で静的 Futility が有効になるため、
        // 品質タグを持たない MidCache へ近似境界を書き込まないこと。
        let _ = context
            .simple_search(board, &state, 0, 3, true, false)
            .unwrap();
        let (_, bounds, _) = context.end_cache.mid.probe(board, 3);
        assert!(
            bounds.is_none(),
            "selective depth-3 simple_search polluted MidCache with {bounds:?}"
        );

        // 一方、全幅探索（quality = 0）では引き続き MidCache に保存されること。
        context.runtime.quality.store(0, Ordering::Relaxed);
        let _ = context
            .simple_search(board, &state, 0, 3, false, false)
            .unwrap();
        let (_, full_bounds, _) = context.end_cache.mid.probe(board, 3);
        assert!(full_bounds.is_some());
    }

    #[test]
    fn abdada_probcut_fail_high_never_promotes_unverified_tt_move_to_best() {
        // 盤面の評価が常に +20 になるモデルと、深さ 6 の浅い検証（depth 2）で
        // alpha = 0 / beta = 1 を確実に ProbCut fail-high させるルールを構築する。
        let board = crate::test_util::random_board(77, 34);
        let state = EvalState::from_board(board);
        let empties = board.empty_count();
        let first_move = Square::lowest(board.get_moves().isolate_lowest_one()).index();
        let model = Arc::new(
            PatternModel::from_phase_meta(
                &[[0; 128]; crate::evaluation::PHASE_COUNT],
                &[20 * 128; crate::evaluation::PHASE_COUNT],
            )
            .unwrap(),
        );
        let rule = ProbCutRule {
            exact: false,
            depth: 6,
            empties,
            shallow_depth: 2,
            slope: 1.0,
            intercept: 0.0,
            deviation: 1.0,
        };
        let mut context = test_context();
        {
            let rt = Arc::get_mut(&mut context.runtime).unwrap();
            rt.model = model;
            rt.quality
                .store(Selectivity::Percent83.quality(), Ordering::Relaxed);
            rt.rules = crate::search::indexed_rules(vec![rule]);
            rt.midgame_probcut_min = 6;
            rt.table.store(
                board,
                Entry {
                    lower: -2,
                    upper: 64,
                    depth: 4,
                    quality: Selectivity::Percent83.quality(),
                    best: first_move,
                    second: 64,
                    generation: 1,
                    exact_mode: false,
                },
            );
        }
        // ABDADA 有効状態（epoch 継続中）で nws_node を呼び、ProbCut fail-high 経路を通す。
        let epoch = Arc::new(parallel::Padded(std::sync::atomic::AtomicU64::new(1)));
        let in_flight = Arc::new(abdada::InFlightTable::new());
        context.abdada.bind_epoch(
            epoch,
            in_flight,
            0,
            1,
            Selectivity::Percent83.quality(),
            super::endgame::LOCAL_END_MAX,
            4,
            0,
        );

        let spec = SearchSpec {
            depth: 6,
            exact: false,
            probcut: true,
            strict_probcut: false,
        };
        let score = context
            .nws_node(board, Some(&state), 0, spec, true)
            .unwrap();
        assert!(score >= 1, "expected ProbCut fail-high, got {score}");
        assert!(context.stats.probcut_cuts > 0);
        let stored = context.runtime.table.get(board).unwrap();
        assert_eq!(stored.depth, 6);
        assert!(stored.lower >= 1);
        assert_eq!(
            stored.best, 64,
            "ProbCut fail-high must not promote unverified old TT move to `best`"
        );
        assert_eq!(
            stored.second, first_move,
            "old TT move should be preserved in `second` for ordering"
        );
    }
}
