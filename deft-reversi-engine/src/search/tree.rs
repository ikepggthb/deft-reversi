//! 中盤および広域終盤ノードの Alpha-Beta / PVS 探索木を実装するモジュールです。
//!
//! 置換表（TT：一度調べた局面の再利用）、ETC（Enhanced Transposition Cutoff：子局面を事前に置換表で調べて
//! 枝刈りする手法）、確定石による上界枝刈り、Multi-ProbCut（MPC：浅い探索から枝刈りを統計予測する手法）、
//! YBWC 並列分割、および葉近傍の簡易探索（`simple_search`）を統合しています。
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
use std::mem::MaybeUninit;
use std::ops::ControlFlow;

// 中盤ノードは残り深さ 4 手（4 プライ）まで並列分割を許可します。
// 終盤完全読み直前の浅い準備イテレーションでスレッドが遊ばないようにするためです。
pub(super) const SPLIT_DEPTH: u8 = 4;
/// スレッド数が少ない場合、および完全読み前の選択ステージにおいて、
/// 完全読みノードが YBWC 分割を行う最小空きマス数です。
/// 14 マス未満ではルートだけ分割可能で、ローカル終盤ソルバ（`LOCAL_END_MAX`）は分割しません。
pub(super) const SPLIT_EMPTIES: u8 = 10;
/// 最終完全読みステージで YBWC 分割を行う最小空きマス数をスレッド数・ルート空きマス数に応じて返します。
pub(super) fn split_empties_for_root(threads: usize, root_empties: u8) -> u8 {
    if threads < 8 {
        SPLIT_EMPTIES
    } else {
        let cap = 12 + threads.min(16) as u8 / 4;
        root_empties.saturating_sub(12).clamp(14, cap)
    }
}

/// 公開レジストリへ事前に分割点を登録しておく上限数です（Late-Join 供給用）。
const PROACTIVE_SPLIT_LIMIT: usize = 16;
/// Null-Window（幅 1 の窓）の中盤ノードでこの深さ未満なら置換表をスキップし、`ORDERED_SEARCH_DEPTH` 未満なら
/// ムーブオーダリング（候補手の並び替え）もスキップします。
pub(super) const SIMPLE_SEARCH_DEPTH: u8 = 4;
pub(super) const ORDERED_SEARCH_DEPTH: u8 = 3;
/// Null-Window の中盤ノードで子 TT 事前照会（ETC）を行う最小深さです。
pub(super) const MIDGAME_ETC_DEPTH: u8 = SIMPLE_SEARCH_DEPTH + 2;
/// 静的評価からの回帰予測値が現在の探索境界のこのマージン（石数）以内に収まるときだけ
/// ProbCut の浅い探索を実行します。
const PROBCUT_MIDGAME_UPPER_MARGIN: f64 = 8.0;
const PROBCUT_EXACT_UPPER_MARGIN: f64 = 2.0;
const PROBCUT_LOWER_MARGIN: f64 = 4.0;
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
    pub(super) fn new(
        runtime: Arc<Runtime>,
        ancestors: Vec<Arc<Helper>>,
        cuts: Vec<Arc<Padded<AtomicBool>>>,
    ) -> Self {
        Self {
            node_limited: runtime.control.node_limit.is_some(),
            quality_override: 0,
            runtime,
            stats: SearchStats::default(),
            ancestors,
            cuts,
            end_cache: EndgameCache::default(),
            abdada: abdada::AbdadaState::default(),
            #[cfg(feature = "endgame-pattern-ordering")]
            end_ordering: [None; 2],
        }
    }
    /// 現在のステージにおいて中盤の内部ノード（`nws_node` / `search_siblings`）が並列分割を行う最小残り深さを返します。
    /// ルートノード（`RootSearch::window`）は浅い深さ指定でもルート並列化を維持するため `SPLIT_DEPTH` を使います。
    pub(super) fn midgame_split_depth(&self) -> u8 {
        if self.is_selective() && !self.runtime.exact_preparation {
            if self.runtime.threads >= 8 {
                8
            } else if self.runtime.threads >= 4 {
                6
            } else {
                SPLIT_DEPTH
            }
        } else {
            SPLIT_DEPTH
        }
    }
    /// 現在のステージにおいて空きワーカー不在時でも事前分割（proactive split）を許可する最小空きマス数を返します。
    pub(super) fn proactive_split_empties(&self) -> u8 {
        if self.runtime.threads >= 8 {
            if self.is_selective() && !self.runtime.exact_preparation {
                19
            } else {
                18
            }
        } else {
            0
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
    /// 現在のステージにおいて完全読みノードが並列分割を行う最小空きマス数を返します。
    pub(super) fn exact_split_empties(&self) -> u8 {
        if self.is_selective() {
            if !self.runtime.exact_preparation && self.runtime.threads >= 8 {
                16
            } else {
                (super::endgame::LOCAL_END_MAX + 2).max(SPLIT_EMPTIES)
            }
        } else {
            self.runtime
                .split_empties
                .max(self.runtime.exact_leaf_max + 1)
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
    /// ABDADA ホットパス向けの軽量中断チェックです（時刻確認や YBWC カット配列を省きます）。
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
    /// 全体の停止条件、ABDADA エポック終了、または祖先分割点でのベータカットが発生しているかを返します。
    pub(super) fn aborted(&self) -> bool {
        self.runtime.control.check()
            || self.abdada.epoch_ended()
            || self.cuts.iter().any(|cut| cut.load(Ordering::Acquire))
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
    /// 差分評価状態を用いて静的評価値を計算します（スレッドローカル評価キャッシュを使用）。
    #[inline(never)]
    pub(super) fn evaluate(&mut self, board: Board, state: &EvalState) -> i32 {
        self.stats.evaluations += 1;
        let (slot, cached) = self.end_cache.eval.probe(board, true);
        let raw = if let Some(raw) = cached {
            raw
        } else {
            let (raw, _) = self.runtime.model.evaluate_raw_indices_and_moves(
                &board,
                state.current_indices(),
                true,
            );
            self.end_cache.eval.store(slot, board, raw, true);
            raw
        };
        ((raw + raw.signum() * 64) / 128).clamp(-64, 64)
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
        ((raw + raw.signum() * 64) / 128).clamp(-64, 64)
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
        (((raw + raw.signum() * 64) / 128).clamp(-64, 64), moves)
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
            return !direct_pre || cfg!(feature = "endgame-pattern-ordering");
        }
        true
    }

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

        if !exact && (1..SIMPLE_SEARCH_DEPTH).contains(&depth) {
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
                return self.nws_leaf_boundary_exact(board, alpha, spec, empties, None, None);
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
            && (!self.abdada.active || empties < self.abdada.defer_depth)
            && (!self.runtime.parallel
                || self.abdada.active
                || self.exact_split_empties() > leaf_max + 1)
        {
            return self.nws_pre_leaf_exact(board, alpha, spec, empties, leaf_max);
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
            depth >= MIDGAME_ETC_DEPTH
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
            if fits(entry, spec, store_quality) {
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
            if let Some(score) = self.probcut_ex(
                board,
                st,
                depth,
                alpha,
                beta,
                exact,
                moves,
                strict_probcut,
                cut_node,
                skip_fh_by_tt,
            )? {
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
                            tt_idx,
                            tt_sig,
                            alpha,
                            beta,
                            spec,
                            child_board,
                            child_hash,
                            child_spec,
                            store_quality,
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
            return self.nws_search_moves_abdada(
                board,
                state,
                &mut owned_state,
                candidates,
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
            );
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
                ORDERING.tt
            } else {
                MIDGAME_TT_PRIORITY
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
                        let eval = if use_pen {
                            self.evaluate(board, st)
                        } else {
                            self.stats.evaluations += 1;
                            let (slot, cached) = self.end_cache.eval.probe(board, false);
                            let raw = if let Some(raw) = cached {
                                raw
                            } else {
                                let (raw, _) = self.runtime.model.evaluate_raw_indices_and_moves(
                                    &board,
                                    st.current_indices(),
                                    false,
                                );
                                self.end_cache.eval.store(slot, board, raw, false);
                                raw
                            };
                            ((raw + raw.signum() * 64) / 128).clamp(-64, 64)
                        };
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

        let can_split = self.runtime.parallel
            && !self.abdada.active
            && self.quality_override == 0
            && if exact {
                child_spec.probcut && empties >= self.exact_split_empties()
            } else if strict_probcut {
                !cut_node && depth >= 6
            } else if allow_probcut {
                depth >= self.midgame_split_depth()
            } else {
                !cut_node && depth >= 6
            };

        let can_lmr = !exact
            && allow_probcut
            && !strict_probcut
            && selective
            && self.quality_override == 0
            && !self.abdada.in_shallow;
        let base_move_index = raw_count - remaining_count;
        let proactive_min_empties = self.proactive_split_empties();
        let mut index = 0usize;
        while index < remaining_count {
            let searched_eldest = tt_move_tried || index > 0;
            if can_split
                && searched_eldest
                && remaining_count - index >= 2
                && (self.runtime.pool.can_offer(&self.ancestors)
                    || (exact
                        && !cut_node
                        && empties >= proactive_min_empties
                        && self.runtime.pool.open_splits() < PROACTIVE_SPLIT_LIMIT))
            {
                let st = *ensure_state!();
                let split_line = self.split(
                    Position { board, state: st },
                    rem[index..].to_vec(),
                    (alpha, beta),
                    child_spec,
                    Line::leaf(best_score),
                    None,
                    cut_node,
                )?;
                let final_score = split_line.score.max(skipped_upper).max(known_lower);
                let sq = match split_line.actions[0] {
                    Some(Action::Place(s)) if final_score >= beta => s.index(),
                    _ => 64,
                };
                self.store_nws_caches(
                    mid_slot,
                    tt_idx,
                    tt_sig,
                    board,
                    final_score,
                    alpha,
                    beta,
                    sq,
                    spec,
                    store_quality,
                );
                return Ok(final_score);
            }
            if remaining_count - index > 1 {
                pick_best(rem, index);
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

        if self.runtime.control.reason.load(Ordering::Relaxed) != 0
            || (!self.cuts.is_empty() && self.aborted())
        {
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

    /// 選択的終盤（`selective`）における空き 12 マス専用 Null-Window 高速経路です。
    /// スレッドローカル `DeepCache` を最優先照会し、共有 TT・ProbCut・ローカル終盤カーネルを順に適用します。
    #[inline(never)]
    fn nws_12_selective(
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
            if fits(entry, spec, 0) {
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
            if let Some(score) = self.probcut_with_hints(
                board,
                st,
                spec.depth,
                alpha,
                beta,
                true,
                moves,
                false,
                Some(&mut hints),
            )? {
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

    /// 共有 TT 境界（空き `leaf_max` = 13〜15 マス）の厳密 Null-Window 専用パスです。
    /// まずスレッドローカル Deep キャッシュを確認し、未ヒットなら共有 TT を参照して `tt_move` を
    /// `ordered_fast_boundary` へ引き継ぎます。64 ノード以上のサブツリーのみ共有 TT へ書き戻します。
    #[cfg(not(feature = "endgame-pattern-ordering"))]
    #[inline(never)]
    fn nws_leaf_boundary_exact(
        &mut self,
        board: Board,
        alpha: i32,
        spec: SearchSpec,
        n_empties: u8,
        precomputed_slot: Option<(usize, u64)>,
        precomputed_moves: Option<u64>,
    ) -> Result<i32, Aborted> {
        use super::endgame::ordered_fast_boundary;
        use super::endgame::parity::Empties;

        const BOUNDARY_TT_MIN_NODES: u64 = 64;

        let beta = alpha + 1;
        self.end_cache.prepare(self.runtime.cache_threads);
        if let Some(score) = self.end_cache.deep_probe_hi(board, alpha) {
            return Ok(score);
        }

        let (tt_idx, tt_sig) = precomputed_slot.unwrap_or_else(|| self.runtime.table.slot(board));
        let cached = self.runtime.table.get_slot(tt_idx, tt_sig);
        let mut known_lower = -64;
        if let Some(entry) = cached {
            self.stats.tt_hits += 1;
            if fits(entry, spec, 0) {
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

        let moves = precomputed_moves.unwrap_or_else(|| board.get_moves());
        let tt_move = cached.map_or(64, |e| e.best);
        let empties = Empties::from_mask(!(board.player_bits() | board.opponent_bits()));
        debug_assert_eq!(empties.count(), n_empties);
        let mut child_nodes = 0u64;
        let (score, best_sq) = if self.cuts.is_empty() && !self.runtime.parallel {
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
        } else if self.abdada.active {
            struct AbdadaStop<'a> {
                reason: &'a AtomicU8,
                epoch: &'a AtomicU64,
                bound: u64,
            }
            impl super::endgame::FastStop for AbdadaStop<'_> {
                #[inline(always)]
                fn stopped(&self) -> bool {
                    self.reason.load(Ordering::Relaxed) != 0
                        || self.epoch.load(Ordering::Relaxed) != self.bound
                }
            }
            let stop = AbdadaStop {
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
            struct YbwcStop<'a> {
                reason: &'a AtomicU8,
                cuts: &'a [Arc<Padded<AtomicBool>>],
            }
            impl super::endgame::FastStop for YbwcStop<'_> {
                #[inline(always)]
                fn stopped(&self) -> bool {
                    self.reason.load(Ordering::Relaxed) != 0
                        || self.cuts.iter().any(|c| c.0.load(Ordering::Relaxed))
                }
            }
            let stop = YbwcStop {
                reason: &self.runtime.control.reason,
                cuts: &self.cuts,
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
        };
        let prev_bucket = self.stats.nodes >> 8;
        self.stats.nodes += child_nodes;
        if super::endgame::is_aborted_score(score)
            || self.runtime.control.reason.load(Ordering::Relaxed) != 0
            || self.abdada.epoch_ended()
            || (!self.cuts.is_empty() && self.cuts.iter().any(|c| c.0.load(Ordering::Relaxed)))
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

    /// 共有 TT 境界の 1 手上（`empties == leaf_max + 1`, 空き 13〜16 マス）の厳密 Null-Window 融合パスです。
    /// 子盤面・共有 TT スロットプリフェッチ・ローカル Deep キャッシュ ETC・`child.get_moves()` を 1 パスで処理し、
    /// `leaf_max == 12` 時は `ordered_fast` へ、`leaf_max >= 13` 時は `nws_leaf_boundary_exact` へ直接受け渡します。
    #[cfg(not(feature = "endgame-pattern-ordering"))]
    #[inline(never)]
    fn nws_pre_leaf_exact(
        &mut self,
        board: Board,
        alpha: i32,
        spec: SearchSpec,
        n_empties: u8,
        leaf_max: u8,
    ) -> Result<i32, Aborted> {
        use super::endgame::parity::Empties;
        use super::endgame::{MAX_LOCAL_END, endgame_ordering_sq, ordered_fast};
        use crate::board::flip::flip_square;

        const MAX_PRE_LEAF: usize = MAX_LOCAL_END as usize + 1;
        const BOUNDARY_TT_MIN_NODES: u64 = 64;

        #[derive(Clone, Copy)]
        struct PreLeafMove {
            child: Board,
            tt_slot: (usize, u64),
            next_moves: u64,
            ordering: i32,
            square: u8,
        }

        let beta = alpha + 1;
        let use_child_boundary = leaf_max > super::endgame::LOCAL_END_MAX;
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
                .nws_pre_leaf_exact(passed, -beta, spec, n_empties, leaf_max)
                .map(|s| -s);
        }

        let player = board.player_bits();
        let opponent = board.opponent_bits();
        let cached = self.runtime.table.get_slot(tt_idx, tt_sig);
        let mut known_lower = -64;
        if let Some(entry) = cached {
            self.stats.tt_hits += 1;
            if fits(entry, spec, 0) {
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
        let child_spec = SearchSpec {
            depth: spec.depth.saturating_sub(1),
            ..spec
        };
        let nodes_before = self.stats.nodes;

        if moves.is_power_of_two() {
            let sq = moves.trailing_zeros() as usize;
            let flips = flip_square(sq, player, opponent);
            if flips == opponent {
                self.stats.leaves += 1;
                return Ok(64);
            }
            let child = board.after_known_move(moves, flips);
            let score = if use_child_boundary {
                self.enter()?;
                -self.nws_leaf_boundary_exact(child, -beta, child_spec, leaf_max, None, None)?
            } else {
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
                score
            };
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
            let c_slot = if use_child_boundary {
                let s = self.runtime.table.slot(child);
                self.runtime.table.prefetch_index(s.0);
                s
            } else {
                (0, 0)
            };
            debug_assert!(count < MAX_PRE_LEAF);
            // SAFETY: 空き `n_empties <= MAX_PRE_LEAF` のため合法手数は必ず収まります。
            unsafe {
                items.get_unchecked_mut(count).write(PreLeafMove {
                    child,
                    tt_slot: c_slot,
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

        // スレッドローカル Deep キャッシュおよび（境界子ノード時は）共有 TT による ETC。
        let mut skipped_upper = -65;
        let mut prior_cut: Option<(u8, u8, i32)> = None;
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
            if use_child_boundary {
                self.count_work(1)?;
                if let Some(entry) = self.runtime.table.get_slot(mv.tt_slot.0, mv.tt_slot.1)
                    && entry.exact_mode
                    && entry.depth >= child_spec.depth
                {
                    let lower = -i32::from(entry.upper);
                    let upper = -i32::from(entry.lower);
                    if entry.quality == 0 {
                        if lower >= beta {
                            self.stats.tt_cuts += 1;
                            let final_score = lower.max(known_lower);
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
                            return Ok(final_score);
                        }
                        if upper <= alpha {
                            self.stats.tt_cuts += 1;
                            skipped_upper = skipped_upper.max(upper);
                            continue;
                        }
                        known_lower = known_lower.max(lower);
                    } else if lower >= beta {
                        let better = match prior_cut {
                            None => true,
                            Some((_, best_q, best_score)) => {
                                entry.quality > best_q
                                    || (entry.quality == best_q && lower > best_score)
                            }
                        };
                        if better {
                            prior_cut = Some((mv.square, entry.quality, lower));
                        }
                    }
                }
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

        let cached_tt_move = cached.map_or(64, |e| e.best);
        let tt_move = if cached_tt_move < 64 {
            cached_tt_move
        } else {
            prior_cut.map_or(64, |(sq, _, _)| sq)
        };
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
                let score = if use_child_boundary {
                    self.enter()?;
                    -self.nws_leaf_boundary_exact(
                        mv.child,
                        -beta,
                        child_spec,
                        leaf_max,
                        Some(mv.tt_slot),
                        None,
                    )?
                } else {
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
                    score
                };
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
            let score = if use_child_boundary {
                self.enter()?;
                -self.nws_leaf_boundary_exact(
                    mv.child,
                    -beta,
                    child_spec,
                    leaf_max,
                    Some(mv.tt_slot),
                    None,
                )?
            } else {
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
                score
            };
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
                    ord += ORDERING.tt / 2;
                }
                mv.ordering = ord;
            }
            for from in 0..rem_count {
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
                let score = if use_child_boundary {
                    self.enter()?;
                    -self.nws_leaf_boundary_exact(
                        mv.child,
                        -beta,
                        child_spec,
                        leaf_max,
                        Some(mv.tt_slot),
                        Some(mv.next_moves),
                    )?
                } else {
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
                    score
                };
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

        if self.runtime.control.reason.load(Ordering::Relaxed) != 0
            || (!self.cuts.is_empty() && self.aborted())
        {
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
            && let Some(score) = self.probcut(
                board,
                &state,
                depth,
                alpha,
                beta,
                exact,
                moves,
                strict_probcut,
            )?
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
            return self.node_search_moves_abdada(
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
            );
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
        let depth = child_spec.depth + 1;
        let empties = position.board.empty_count();
        let can_split = self.runtime.parallel
            && !self.abdada.active
            && self.quality_override == 0
            && child_spec.probcut
            && if child_spec.exact {
                empties >= self.exact_split_empties()
            } else {
                depth >= self.midgame_split_depth()
            };
        let proactive_min_empties = self.proactive_split_empties();
        let mut index = start;
        while index < count {
            if can_split
                && count - index >= 2
                && (self.runtime.pool.can_offer(&self.ancestors)
                    || (child_spec.exact
                        && empties >= proactive_min_empties
                        && self.runtime.pool.open_splits() < PROACTIVE_SPLIT_LIMIT))
            {
                return self.split(
                    position,
                    candidates[index..].to_vec(),
                    (alpha, beta),
                    child_spec,
                    best,
                    None,
                    false,
                );
            }
            pick_best(candidates, index);
            let (line, _) = self.sibling(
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
    /// 戻り値は探索結果と、実際に使用した実効 `alpha`（共有 `alpha` が途中で引き上げられた場合は更新後の値、
    /// すでに `beta` に達して打ち切った場合は `beta`）のペアです。
    pub(super) fn sibling(
        &mut self,
        position: Position,
        candidate: Candidate,
        (mut alpha, beta): (i32, i32),
        spec: SearchSpec,
        child_cut_node: bool,
        shared_alpha: Option<&std::sync::atomic::AtomicI32>,
    ) -> Result<(Line, i32), Aborted> {
        let bit = candidate.square.bit();
        let child_board = position.board.after_known_move(bit, candidate.flips);
        let update_eval = self.child_needs_eval_nws(position.board, spec.exact);
        let child_state = if update_eval {
            Some(position.state.played(bit, candidate.flips))
        } else {
            None
        };
        let mut score = -self.nws_node(
            child_board,
            child_state.as_ref(),
            -alpha - 1,
            spec,
            child_cut_node,
        )?;
        if score > alpha && score < beta {
            // 並列分割点では、NWS 探索中に他スレッドが `alpha` を引き上げている場合があるため
            // 高価なフルウィンドウ再探索に入る前に最新の `alpha` を再確認します。
            // fail-high スコアは下界に過ぎないため、`latest < beta` の間は必ず最新 `alpha` で NWS 再検証します。
            if let Some(sa) = shared_alpha {
                let latest = sa.load(Ordering::Acquire);
                if latest >= beta {
                    let mut line = Line::leaf(score);
                    line.actions[0] = Some(candidate.action());
                    line.len = 1;
                    return Ok((line, beta));
                }
                if latest > alpha {
                    alpha = latest;
                    score = -self.nws_node(
                        child_board,
                        child_state.as_ref(),
                        -alpha - 1,
                        spec,
                        child_cut_node,
                    )?;
                    if score <= alpha || score >= beta {
                        let mut line = Line::leaf(score);
                        line.actions[0] = Some(candidate.action());
                        line.len = 1;
                        return Ok((line, alpha));
                    }
                }
            }
            if spec.exact && self.is_selective() && beta - alpha == 2 && (alpha & 1) != 0 {
                let score2 = -self.nws_node(
                    child_board,
                    child_state.as_ref(),
                    -beta,
                    spec,
                    child_cut_node,
                )?;
                if score2 >= beta {
                    let mut line = Line::leaf(score2);
                    line.actions[0] = Some(candidate.action());
                    line.len = 1;
                    return Ok((line, alpha));
                }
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
            return Ok((Line::prepend(candidate.action(), &child), alpha));
        }
        let mut line = Line::leaf(score);
        line.actions[0] = Some(candidate.action());
        line.len = 1;
        Ok((line, alpha))
    }

    /// Multi-ProbCut（MPC）：浅い探索結果と回帰モデルを用いて、高い確率でベータカットまたはアルファカットを判定します。
    #[allow(clippy::too_many_arguments)]
    pub(super) fn probcut(
        &mut self,
        board: Board,
        state: &EvalState,
        depth: u8,
        alpha: i32,
        beta: i32,
        exact: bool,
        moves: u64,
        strict_probcut: bool,
    ) -> Result<Option<i32>, Aborted> {
        self.probcut_with_hints_ex(
            board,
            state,
            depth,
            alpha,
            beta,
            exact,
            moves,
            strict_probcut,
            None,
            true,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn probcut_ex(
        &mut self,
        board: Board,
        state: &EvalState,
        depth: u8,
        alpha: i32,
        beta: i32,
        exact: bool,
        moves: u64,
        strict_probcut: bool,
        cut_node: bool,
        skip_fail_high: bool,
    ) -> Result<Option<i32>, Aborted> {
        self.probcut_with_hints_ex(
            board,
            state,
            depth,
            alpha,
            beta,
            exact,
            moves,
            strict_probcut,
            None,
            cut_node,
            skip_fail_high,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn probcut_with_hints(
        &mut self,
        board: Board,
        state: &EvalState,
        depth: u8,
        alpha: i32,
        beta: i32,
        exact: bool,
        moves: u64,
        strict_probcut: bool,
        hints: Option<&mut super::endgame::E12EvalHints>,
    ) -> Result<Option<i32>, Aborted> {
        self.probcut_with_hints_ex(
            board,
            state,
            depth,
            alpha,
            beta,
            exact,
            moves,
            strict_probcut,
            hints,
            true,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn probcut_with_hints_ex(
        &mut self,
        board: Board,
        state: &EvalState,
        depth: u8,
        alpha: i32,
        beta: i32,
        exact: bool,
        moves: u64,
        strict_probcut: bool,
        mut hints: Option<&mut super::endgame::E12EvalHints>,
        cut_node: bool,
        skip_fail_high: bool,
    ) -> Result<Option<i32>, Aborted> {
        let quality = self.active_quality(strict_probcut);
        if quality == 0 {
            return Ok(None);
        }
        if beta - alpha > 1 && self.quality_override == 0 {
            return Ok(None);
        }
        let empties = board.empty_count();
        let Some(rule) = self
            .runtime
            .rules
            .get(rule_index(exact, depth, empties))
            .copied()
            .flatten()
        else {
            return Ok(None);
        };
        self.stats.probcut_tries += 1;
        // 空き 25 マス以上からの完全読みでは、直前の 99% 探索で ProbCut を控えます。
        let l4_bridge = exact
            && self.runtime.exact_preparation
            && quality == Selectivity::Percent99.quality()
            && self.runtime.exact_leaf_max > super::endgame::LOCAL_END_MAX;
        let l4_mult = if l4_bridge {
            let delta = f64::from(empties) - 20.0;
            // ABDADA では深い部分木の再探索が複数スレッドに及ぶため、
            // 空き 20 マス超で判定の余裕幅を広げ、共有置換表に厳密な上下界を残します。
            let slope = if delta <= 0.0 {
                0.045
            } else if self.abdada.active {
                0.15
            } else {
                0.095
            };
            let factor = (1.0 + slope * delta).max(0.25);
            1.5 * factor
        } else {
            1.0
        };
        let use_sm = self.runtime.sigma_mult.as_ref().is_some_and(|sm| {
            if exact {
                sm.apply_exact
            } else {
                sm.apply_midgame
            }
        });
        // 完全読み準備の 99% ステージでは最終完全読み向けの上界・最善手品質を保つため fail-high 専用とし、
        // 初期準備ステージ（83%・95%）では fail-low ProbCut も許可して準備コストを削減します。
        let fh_only = exact
            && self.runtime.exact_preparation
            && (!self.runtime.exact_early_prep || quality >= Selectivity::Percent99.quality());
        if fh_only {
            let base_sigma = if use_sm {
                let sm = self.runtime.sigma_mult.as_ref().unwrap();
                let s = if sm.use_recal_sigmas {
                    sm.sigmas.get(exact, quality)
                } else {
                    self.runtime.sigmas.get(exact, quality)
                };
                s * sm.scale * l4_mult
            } else {
                self.runtime.sigmas.get(exact, quality) * l4_mult
            };
            let min_mult = if use_sm {
                if l4_bridge { 0.35 } else { 0.15 }
            } else {
                1.0
            };
            let min_high = ((f64::from(beta) - rule.intercept
                + base_sigma * rule.deviation * min_mult)
                / rule.slope)
                .ceil();
            if min_high >= 64.0 {
                return Ok(None);
            }
        }
        let (mut sigma, eff_dev, eval_opt) = if use_sm {
            let eval = self.evaluate_with_moves(board, state, moves);
            let sm = self.runtime.sigma_mult.as_ref().unwrap();
            let mob1 = (moves.count_ones() as usize).min(21);
            let mob2 = (board.get_opponent_moves().count_ones() as usize).min(21);
            let mult = sm.multiplier(
                empties,
                mob1,
                mob2,
                eval,
                state.current_indices(),
                exact,
                depth,
                rule.shallow_depth,
            );
            let base_sigma = if sm.use_recal_sigmas {
                sm.sigmas.get(exact, quality)
            } else {
                self.runtime.sigmas.get(exact, quality)
            };
            (base_sigma * sm.scale, rule.deviation * mult, Some(eval))
        } else {
            (
                self.runtime.sigmas.get(exact, quality),
                rule.deviation,
                None,
            )
        };
        sigma *= l4_mult;
        let high = ((f64::from(beta) - rule.intercept + sigma * eff_dev) / rule.slope).ceil();
        let low = ((f64::from(alpha) - rule.intercept - sigma * eff_dev) / rule.slope).floor();
        let try_high = high < 64.0;
        let try_low = low > -64.0;
        if !try_high && !try_low {
            return Ok(None);
        }
        let eval = match eval_opt {
            Some(v) => v,
            None => self.evaluate_with_moves(board, state, moves),
        };
        // `high / low` は浅い探索（`shallow_depth`）側の尺度のため、0-ply 静的評価 `eval` も
        // 回帰式の逆変換 `(eval - intercept) / slope` で浅い探索尺度へ揃えて比較します。
        let expected_shallow = (f64::from(eval) - rule.intercept) / rule.slope;
        let (upper_margin, lower_margin) = if exact {
            if !self.runtime.exact_preparation {
                (128.0, 128.0)
            } else if empties >= 34 {
                (12.0, 12.0)
            } else if empties >= 28 {
                if !cut_node { (3.5, 8.0) } else { (8.0, 8.0) }
            } else if empties >= 25 {
                (4.0, 5.0)
            } else {
                (PROBCUT_EXACT_UPPER_MARGIN, PROBCUT_LOWER_MARGIN)
            }
        } else {
            (PROBCUT_MIDGAME_UPPER_MARGIN, PROBCUT_LOWER_MARGIN)
        };
        let bound_hi = high.max(-64.0) as i32;
        let bound_lo = low.min(64.0) as i32;
        let do_high = try_high && !skip_fail_high && expected_shallow >= high - upper_margin;
        let do_low = !fh_only && try_low && expected_shallow <= low + lower_margin;
        if rule.shallow_depth <= 1 {
            if do_high {
                let score = if rule.shallow_depth == 0 {
                    eval
                } else if let Some(h) = hints.as_mut() {
                    self.ordering_search_d1_hints(board, state, moves, bound_hi - 1, bound_hi, h)?
                } else {
                    self.probcut_shallow(
                        board,
                        state,
                        bound_hi - 1,
                        rule.shallow_depth,
                        exact,
                        strict_probcut,
                    )?
                };
                if score >= bound_hi {
                    self.stats.probcut_cuts += 1;
                    return Ok(Some(if exact { beta + (beta & 1) } else { beta }));
                }
                // `shallow_depth <= 1` で high 側が不成立なら全合法手を評価済みのため `score` は厳密な浅い評価値。
                // 2 回目の `d = 1` 探索を省き、low 側のマージン条件を保ったまま 1 パスで判定を完結させます。
                if do_low && score <= bound_lo {
                    self.stats.probcut_cuts += 1;
                    return Ok(Some(if exact { alpha - (alpha & 1) } else { alpha }));
                }
                return Ok(None);
            }
            if do_low {
                let score = if rule.shallow_depth == 0 {
                    eval
                } else if let Some(h) = hints.as_mut() {
                    self.ordering_search_d1_hints(board, state, moves, bound_lo, bound_lo + 1, h)?
                } else {
                    self.probcut_shallow(
                        board,
                        state,
                        bound_lo,
                        rule.shallow_depth,
                        exact,
                        strict_probcut,
                    )?
                };
                if score <= bound_lo {
                    self.stats.probcut_cuts += 1;
                    return Ok(Some(if exact { alpha - (alpha & 1) } else { alpha }));
                }
            }
            return Ok(None);
        }
        // `shallow_depth >= 2` では 0-ply 静的評価に近い側（カット期待度が高い側）から先に検証し、
        // 逆側への無駄な浅い探索を省きます。
        let prefer_low = do_low && (!do_high || expected_shallow < 0.5 * (high + low));
        if prefer_low {
            let score = self.probcut_shallow(
                board,
                state,
                bound_lo,
                rule.shallow_depth,
                exact,
                strict_probcut,
            )?;
            if score <= bound_lo {
                self.stats.probcut_cuts += 1;
                return Ok(Some(if exact { alpha - (alpha & 1) } else { alpha }));
            }
            if do_high {
                let score = self.probcut_shallow(
                    board,
                    state,
                    bound_hi - 1,
                    rule.shallow_depth,
                    exact,
                    strict_probcut,
                )?;
                if score >= bound_hi {
                    self.stats.probcut_cuts += 1;
                    return Ok(Some(if exact { beta + (beta & 1) } else { beta }));
                }
            }
        } else {
            if do_high {
                let score = self.probcut_shallow(
                    board,
                    state,
                    bound_hi - 1,
                    rule.shallow_depth,
                    exact,
                    strict_probcut,
                )?;
                if score >= bound_hi {
                    self.stats.probcut_cuts += 1;
                    return Ok(Some(if exact { beta + (beta & 1) } else { beta }));
                }
            }
            if do_low {
                let score = self.probcut_shallow(
                    board,
                    state,
                    bound_lo,
                    rule.shallow_depth,
                    exact,
                    strict_probcut,
                )?;
                if score <= bound_lo {
                    self.stats.probcut_cuts += 1;
                    return Ok(Some(if exact { alpha - (alpha & 1) } else { alpha }));
                }
            }
        }
        Ok(None)
    }

    /// ProbCut 用の浅い探索です。
    /// 深さ 4 以上では Edax と同様に、中盤・終盤ともに 1 段限りの再帰中盤 ProbCut を許可します
    /// （単独選択探索時は常に 99% 信頼度で検証し、83%→95%→99% ステージ間で高信頼度な中盤 TT エントリも共有します）。
    fn probcut_shallow(
        &mut self,
        board: Board,
        state: &EvalState,
        alpha: i32,
        depth: u8,
        from_exact: bool,
        in_strict_probcut: bool,
    ) -> Result<i32, Aborted> {
        if depth == 1 {
            return self.ordering_search(board, state, alpha, alpha + 1, 1);
        }
        let (probcut, strict_probcut) = if depth < 4 || self.quality_override != 0 {
            (false, false)
        } else if self.runtime.exact_preparation {
            // 終盤準備パスでは終盤ノード直下の 1 段のみ外側の選択率で再帰 ProbCut を許可する。
            (from_exact, false)
        } else if !in_strict_probcut {
            // 通常の中盤・終盤探索では 1 段限り 99% 信頼度（strict_probcut）で再帰 ProbCut を許可する。
            (true, true)
        } else {
            (false, false)
        };
        let spec = SearchSpec {
            depth,
            exact: false,
            probcut,
            strict_probcut,
        };
        let prev_shallow = self.abdada.in_shallow;
        self.abdada.in_shallow = true;
        let res = self.nws_node(board, Some(state), alpha, spec, true);
        self.abdada.in_shallow = prev_shallow;
        res
    }

    /// 葉近傍の Null-Window 中盤探索です（置換表を使わず、評価値とモビリティでオーダリングします）。
    fn simple_search(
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
        if depth < ORDERED_SEARCH_DEPTH {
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
            && let Some(score) = self.probcut(
                board,
                state,
                depth,
                alpha,
                beta,
                false,
                moves,
                strict_probcut,
            )?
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
                candidate.ordering = fast_endgame_ordering(child, child.get_moves(), bit, 0)
                    + self
                        .end_cache
                        .history_score(hist_side, candidate.square.index());
            }
        }
        for index in 0..count {
            if count - index > 1 {
                pick_best(candidates, index);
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
            let mut ord = fast_endgame_ordering(child, child.get_moves(), bit, 0)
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
            let (actual, _) = lazy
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
            .bind_epoch(epoch, &in_flight, 0, 1, 1, 12, 13, 0);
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
    fn selective_wide_window_ybwc_split_never_stores_exact_tt_or_pv_entry() {
        // C3 回帰テスト: 選択ステージの広い探索窓で YBWC 分割を行っても、
        // 共有 TT および `pv_table` に `quality = 0`（完全読み）で誤昇格されないこと。
        let board = crate::test_util::random_board(19, 15);
        assert_eq!(board.empty_count(), 15);
        let workers = Workers::new(3).unwrap();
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
            pending: Padded(AtomicUsize::new(0)),
            pending_lock: Mutex::new(()),
            pending_ready: Padded(std::sync::Condvar::new()),
            parallel: true,
            threads: 4,
            cache_threads: 4,
            split_empties: SPLIT_EMPTIES,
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
        let mut context = Context::new(runtime.clone(), Vec::new(), Vec::new());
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
        runtime.drain();
        assert!((-64..=64).contains(&line.score));
        let main_entry = runtime.table.get(board).unwrap();
        let pv_entry = runtime.pv_table.get(board).unwrap();
        assert_eq!(main_entry.quality, Selectivity::Percent83.quality());
        assert_eq!(pv_entry.quality, Selectivity::Percent83.quality());
    }
}
