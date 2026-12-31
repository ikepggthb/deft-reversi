//! 探索エンジン本体（[`Engine`]）と、反復深化スケジューラ・置換表からのウォームスタート・PV（最善応手列）復元を制御するモジュールです。

use crate::{
    Action, Board, Model, Square,
    evaluation::{EvalState, PatternModel},
    parallel::{self, Helper, Padded, Pool, Workers},
    transposition::{Entry, Table},
};
use std::{
    fmt,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

mod api;
pub use api::*;
mod abdada;
mod session;
use session::*;
mod endgame;
use endgame::{EndgameCache, new_cache_epoch, new_history_epoch};
mod level;
pub use level::level_reading;
mod ordering;
mod pv;
mod root;
mod tree;
mod ybwc;

/// ワーカースレッドプールと ABDADA 用の探索中テーブルを対で管理し、
/// `threads > 1` のとき必ず `in_flight` が存在する不変条件を型レベルで保証します。
struct ThreadResources {
    workers: Workers,
    in_flight: Option<Arc<abdada::InFlightTable>>,
}

impl ThreadResources {
    fn new(threads: usize) -> Result<Self, EngineError> {
        let workers = Workers::new(threads - 1).map_err(EngineError::Thread)?;
        let in_flight = (threads > 1).then(|| Arc::new(abdada::InFlightTable::new()));
        Ok(Self { workers, in_flight })
    }

    fn resize(&mut self, threads: usize) -> Result<(), EngineError> {
        // 旧ワーカーを先に join してから新スレッドを起動し、一時的なスレッド数倍増を防ぎます。
        self.workers = Workers::new(0).map_err(EngineError::Thread)?;
        self.in_flight = None;
        *self = Self::new(threads)?;
        Ok(())
    }
}

/// 評価モデル・置換表（TT）・ワーカースレッドプールを所有する探索エンジンです。
/// 1 インスタンスにつき同時に 1 つの探索を実行できます（非同期実行には [`EngineWorker`](crate::EngineWorker) を使います）。
pub struct Engine {
    model: Arc<PatternModel>,
    table: Arc<Table>,
    pv_table: Arc<Table>,
    resources: ThreadResources,
    options: EngineOptions,
    generation: u8,
    calibration: Arc<[Option<ProbCutRule>]>,
    sigmas: ProbCutSigmas,
    sigma_mult: Option<Arc<crate::SigmaMultModel>>,
    /// 現在の `sigma_mult` が読み込んだ [`Model`] 由来か（明示的な `set_sigma_mult` 上書きなら `false`）。
    sigma_mult_from_model: bool,
    end_cache: EndgameCache,
    /// 現在のモデル・較正・置換表状態に対して有効なローカル終盤キャッシュを識別するエポック番号です。
    cache_epoch: u64,
}
impl Engine {
    /// 指定されたモデルとオプション（スレッド数・置換表サイズ）で [`Engine`] を構築します。
    pub fn new(model: Model, options: EngineOptions) -> Result<Self, EngineError> {
        if options.threads == 0 || options.threads > 256 {
            return Err(EngineError::InvalidOptions("threads must be 1..=256"));
        }
        if let Some(sm) = &model.sigma_mult
            && !sm.is_valid()
        {
            return Err(EngineError::InvalidCalibration(
                "sigma_mult scale or sigmas are invalid",
            ));
        }
        let (table, pv_table) = new_tables(options.tt_mib)?;
        let resources = ThreadResources::new(options.threads)?;
        let (rules, sigmas) = split_calibration(model.calibration);
        Ok(Self {
            model: Arc::new(model.pattern),
            calibration: indexed_rules(rules),
            sigmas,
            sigma_mult_from_model: model.sigma_mult.is_some(),
            sigma_mult: model.sigma_mult,
            table,
            pv_table,
            resources,
            options,
            generation: 0,
            end_cache: EndgameCache::default(),
            cache_epoch: new_cache_epoch(),
        })
    }
    /// 不変な評価モデル・ProbCut 較正データを共有しつつ、独立した置換表とワーカースレッドを持つ
    /// 新しい [`Engine`] インスタンスを複製します。バッチ処理用に独立したワーカープールを構築したい場合に便利です。
    pub fn fork(&self, options: EngineOptions) -> Result<Self, EngineError> {
        if options.threads == 0 || options.threads > 256 {
            return Err(EngineError::InvalidOptions("threads must be 1..=256"));
        }
        let (table, pv_table) = new_tables(options.tt_mib)?;
        let resources = ThreadResources::new(options.threads)?;
        Ok(Self {
            model: self.model.clone(),
            calibration: self.calibration.clone(),
            sigmas: self.sigmas,
            sigma_mult: self.sigma_mult.clone(),
            sigma_mult_from_model: self.sigma_mult_from_model,
            table,
            pv_table,
            resources,
            options,
            generation: 0,
            end_cache: EndgameCache::default(),
            cache_epoch: new_cache_epoch(),
        })
    }
    /// 待機中のエンジンのスレッド数と置換表サイズを再構成します。
    /// 置換表サイズが変わらない場合は既存のテーブルを保持し、スレッド数変更時は旧ワーカーを join してから再生成します。
    pub fn set_resources(&mut self, options: EngineOptions) -> Result<(), EngineError> {
        if options.threads == 0 || options.threads > 256 {
            return Err(EngineError::InvalidOptions("threads must be 1..=256"));
        }
        if options.tt_mib != self.options.tt_mib {
            (self.table, self.pv_table) = new_tables(options.tt_mib)?;
            self.invalidate_end_caches();
            self.options.tt_mib = options.tt_mib;
        }
        if options.threads != self.options.threads {
            self.options.threads = 1;
            self.resources.resize(options.threads)?;
        }
        self.options = options;
        debug_assert_eq!(self.options.threads > 1, self.resources.in_flight.is_some());
        Ok(())
    }
    /// 現在の [`EngineOptions`] を返します。
    pub fn options(&self) -> EngineOptions {
        self.options
    }
    /// 評価モデル・ProbCut 較正データ・同梱 `sigma_mult` を差し替え、すべての置換表をクリアします。
    pub fn set_model(&mut self, model: Model) -> Result<(), EngineError> {
        if let Some(sm) = &model.sigma_mult
            && !sm.is_valid()
        {
            return Err(EngineError::InvalidCalibration(
                "sigma_mult scale or sigmas are invalid",
            ));
        }
        let (rules, sigmas) = split_calibration(model.calibration);
        self.set_rules(rules, sigmas)?;
        self.model = Arc::new(model.pattern);
        self.sigma_mult_from_model = model.sigma_mult.is_some();
        self.sigma_mult = model.sigma_mult;
        Ok(())
    }
    /// 現在のエンジンが局面依存 MPC 倍率モデル（`sigma_mult`）を有効にしているかを返します。
    pub fn has_sigma_mult(&self) -> bool {
        self.sigma_mult.is_some()
    }
    /// 現在のエンジンに設定されている局面依存 MPC 倍率モデルへの参照を返します。
    pub fn sigma_mult(&self) -> Option<&Arc<crate::SigmaMultModel>> {
        self.sigma_mult.as_ref()
    }
    /// 局面依存 MPC 倍率モデル（Ymatioun 式 `sigma_mult`）を設定し、置換表をクリアします。
    pub fn set_sigma_mult(
        &mut self,
        sigma_mult: Option<Arc<crate::SigmaMultModel>>,
    ) -> Result<(), EngineError> {
        if let Some(sm) = &sigma_mult
            && !sm.is_valid()
        {
            return Err(EngineError::InvalidCalibration(
                "sigma_mult scale or sigmas are invalid",
            ));
        }
        self.clear_tt()?;
        self.sigma_mult = sigma_mult;
        self.sigma_mult_from_model = false;
        Ok(())
    }
    /// すべての置換表とローカル終盤キャッシュをクリアします（新規対局の開始時など）。
    pub fn clear_tt(&mut self) -> Result<(), EngineError> {
        if let (Some(table), Some(pv_table)) = (
            Arc::get_mut(&mut self.table),
            Arc::get_mut(&mut self.pv_table),
        ) {
            table.clear_parallel(&self.resources.workers.pool, self.options.threads);
            pv_table.clear_parallel(&self.resources.workers.pool, self.options.threads);
        } else {
            (self.table, self.pv_table) = new_tables(self.options.tt_mib)?;
        }
        self.invalidate_end_caches();
        Ok(())
    }
    /// 探索を実行せずに、指定局面とリクエストが解決する目標深さ・モード・選択率を返します。
    /// ここでの検証はリクエストの妥当性だけを確認し、MPC 較正の有無は実際の選択探索開始時に検査します。
    pub fn search_plan(
        &self,
        position: impl Into<Board>,
        request: &SearchRequest,
    ) -> Result<ResultKind, EngineError> {
        let job = self.resolve(position.into(), request)?;
        Ok(match job.mode {
            SearchMode::Depth(depth) => ResultKind::Depth {
                depth: depth.min(job.board.empty_count()),
                selectivity: job.selectivity,
            },
            SearchMode::Exact | SearchMode::SelectiveEndgame => ResultKind::Endgame {
                selectivity: job.selectivity,
            },
        })
    }
    /// 呼び出し元スレッドをブロックして `position` を探索します。
    pub fn search(
        &mut self,
        position: impl Into<Board>,
        request: &SearchRequest,
    ) -> Result<SearchResult, EngineError> {
        self.search_with(position, request, |_| {})
    }
    /// `search` と同様ですが、反復深化の各段階が終わるたびに呼び出し元スレッド上で `on_progress` を呼び出します。
    pub fn search_with(
        &mut self,
        position: impl Into<Board>,
        request: &SearchRequest,
        mut on_progress: impl FnMut(&Progress),
    ) -> Result<SearchResult, EngineError> {
        let job = self.resolve(position.into(), request)?;
        if job.selectivity != Selectivity::Full && self.calibration.is_empty() {
            return Err(EngineError::InvalidCalibration(
                "ProbCut requires model-specific calibration",
            ));
        }
        self.run(job, &mut on_progress)
    }
    /// 旧メインブランチ互換の MPC テーブルをインストールします（`data/eval/eval.json` 変換モデル用の明示的オプトインです）。
    #[cfg(feature = "tuning")]
    pub fn set_legacy_main_mpc(&mut self) -> Result<(), EngineError> {
        self.set_rules(crate::mpc::legacy_main_rules(), ProbCutSigmas::NORMAL)
    }
    /// 正規分布の偏差倍率で ProbCut ルールをインストールします。
    #[cfg(feature = "tuning")]
    pub fn set_probcut_rules(&mut self, rules: Vec<ProbCutRule>) -> Result<(), EngineError> {
        self.set_probcut_calibration(rules, ProbCutSigmas::NORMAL)
    }
    /// 実測した各ステージの偏差倍率と合わせて ProbCut ルールをインストールします。
    #[cfg(feature = "tuning")]
    pub fn set_probcut_calibration(
        &mut self,
        rules: Vec<ProbCutRule>,
        sigmas: ProbCutSigmas,
    ) -> Result<(), EngineError> {
        validate_calibration(&rules, &sigmas)?;
        self.set_rules(rules, sigmas)
    }
    /// 新しい ProbCut ルールを適用します。既存のキャッシュ結果は旧ルールに依存しているため、先に置換表をクリアします。
    fn set_rules(
        &mut self,
        rules: Vec<ProbCutRule>,
        sigmas: ProbCutSigmas,
    ) -> Result<(), EngineError> {
        self.clear_tt()?;
        self.calibration = indexed_rules(rules);
        self.sigmas = sigmas;
        if self.sigma_mult_from_model {
            self.sigma_mult = None;
            self.sigma_mult_from_model = false;
        }
        Ok(())
    }
    /// メインスレッドのローカル終盤キャッシュを破棄し、新しいエポック番号を発行して全ワーカーのキャッシュも無効化します。
    fn invalidate_end_caches(&mut self) {
        self.end_cache.clear();
        self.cache_epoch = new_cache_epoch();
    }
    /// リクエストを検証し、ルート局面に対する実行ジョブ [`Job`] へ解決します。
    fn resolve(&self, board: Board, request: &SearchRequest) -> Result<Job, EngineError> {
        let (mode, selectivity, level) = match request.goal {
            Goal::Depth(depth) if depth > 60 => {
                return Err(EngineError::InvalidRequest("depth must be 0..=60"));
            }
            Goal::Depth(depth) => (
                SearchMode::Depth(depth),
                request.selectivity.unwrap_or_default(),
                None,
            ),
            Goal::Endgame => {
                let selectivity = request.selectivity.unwrap_or_default();
                let mode = if selectivity == Selectivity::Full {
                    SearchMode::Exact
                } else {
                    SearchMode::SelectiveEndgame
                };
                (mode, selectivity, None)
            }
            Goal::Level(_) | Goal::Plan(_) => {
                let plan = match request.goal {
                    Goal::Plan(plan) => plan,
                    Goal::Level(level) => SearchPlan::level(level)?,
                    _ => unreachable!(),
                };
                plan.validate()?;
                if request.selectivity.is_some() {
                    return Err(EngineError::InvalidRequest(
                        "a level or plan chooses its own selectivity",
                    ));
                }
                let (mode, selectivity) = plan.at(board.empty_count());
                (mode, selectivity, Some(plan.midgame_depth()))
            }
        };
        if let Some(mask) = request.root_moves {
            let legal = board.get_moves();
            if mask & !legal != 0 || (legal != 0 && mask == 0) {
                return Err(EngineError::InvalidRequest(
                    "root move mask must be a nonempty legal subset",
                ));
            }
        }
        if request.review_move.is_some_and(|square| {
            request.root_moves.unwrap_or_else(|| board.get_moves()) & square.bit() == 0
        }) {
            return Err(EngineError::InvalidRequest(
                "review move must be in the legal root mask",
            ));
        }
        if request.minimum_score.is_some_and(|score| {
            !(-63..=64).contains(&score)
                || request.all_moves
                || request.review_move.is_some()
                || board.get_moves() == 0
                || !matches!(mode, SearchMode::Depth(d) if d > 0 && d < board.empty_count())
        }) {
            return Err(EngineError::InvalidRequest(
                "minimum score requires a positive midgame depth and legal root moves",
            ));
        }
        Ok(Job {
            minimum_score: request.minimum_score,
            reuse_pv: request.reuse_pv,
            keep_generation: request.keep_generation,
            recover_endgame_pv: request.recover_endgame_pv,
            recover_pv: request.recover_pv,
            skip_pv_recovery: request.skip_pv_recovery,
            root_moves: request.root_moves,
            preferred_move: request.preferred_move,
            board,
            mode,
            selectivity,
            level,
            time_limit: request.time_limit,
            timed_levels: request.timed_levels && !self.calibration.is_empty(),
            node_limit: request.node_limit,
            all_moves: request.all_moves,
            move_pvs: request.move_pvs,
            review_move: request.review_move,
            stop: request.stop.clone(),
        })
    }
    /// 探索ドライバー本体です（反復深化・PV 復元・全手評価を実行します）。
    fn run(
        &mut self,
        job: Job,
        on_progress: &mut dyn FnMut(&Progress),
    ) -> Result<SearchResult, EngineError> {
        // ルート局面が強制パスの場合は、探索ドライバーを起動する前に 1 手パスした局面へ委譲して結果を反転します。
        if job.board.must_pass() {
            let pass_start = Instant::now();
            let all_moves = job.all_moves;
            let move_pvs = job.move_pvs;
            let passed = Job {
                board: job.board.board_after_pass(),
                all_moves: false,
                move_pvs: false,
                root_moves: None,
                preferred_move: None,
                ..job
            };
            let mut forward = |progress: &Progress| {
                let mut progress = progress.clone();
                progress.score = -progress.score;
                progress.best_move = Some(Action::Pass);
                if searched(progress.kind) {
                    progress.pv.insert(0, Action::Pass);
                }
                on_progress(&progress);
            };
            let mut result = self.run(passed, &mut forward)?;
            result.score = result.score.map(|score| -score);
            result.warm_score = result.warm_score.map(|score| -score);
            result.best_move = Some(Action::Pass);
            if result.kind.is_some_and(searched) {
                result.pv.insert(0, Action::Pass);
            }
            if all_moves
                && result.stop_reason == StopReason::Completed
                && let Some(score) = result.score
            {
                result.moves = vec![MoveScore {
                    action: Action::Pass,
                    score,
                }];
                if move_pvs {
                    let pv = if result.pv.is_empty() {
                        vec![Action::Pass]
                    } else {
                        result.pv.clone()
                    };
                    result.move_pvs.push(pv);
                }
            }
            result.root_moves = 0;
            result.root_restricted = false;
            result.elapsed = pass_start.elapsed();
            return Ok(result);
        }
        // 各 TT エントリは自身の品質タグ (`quality`) と完全読みモードを保持しており、
        // 同一条件のエントリだけが枝刈りに使われます。そのため異なるステージ間でも置換表をクリアせずに維持できます
        // （較正パラメータが変更された場合だけクリアします）。
        if !job.keep_generation {
            self.generation = self.generation.wrapping_add(1);
        }
        let start = Instant::now();
        let deadline = match job.time_limit {
            Some(d) => Some(
                start
                    .checked_add(d)
                    .ok_or(EngineError::InvalidRequest("time limit overflow"))?,
            ),
            None => None,
        };
        let board = job.board;
        let mut result = initial_result(board);
        let mask = job.root_moves.unwrap_or_else(|| board.get_moves());
        result.root_moves = mask;
        result.root_restricted = mask != board.get_moves();
        if mask != 0 {
            result.best_move = Some(Action::Place(Square::lowest(mask)));
        }
        if result.best_move.is_none() {
            result.score = Some(board.final_score());
            result.kind = Some(ResultKind::Endgame {
                selectivity: Selectivity::Full,
            });
            result.elapsed = start.elapsed();
            return Ok(result);
        }
        let runtime = self.runtime(&job, deadline);
        let _thinking = self
            .options
            .threads
            .gt(&1)
            .then(|| runtime.pool.begin_thinking());
        let state = EvalState::from_board(board);
        let mut root = root::RootSearch::new(Position { board, state });
        root.restrict(mask, job.preferred_move);
        let mut context = Context::new(runtime.clone(), Vec::new(), Vec::new());
        // 探索中はこのコンテキストが `end_cache` を所有し、リクエスト終了後に Engine へ戻します。
        context.end_cache = std::mem::take(&mut self.end_cache);
        context.end_cache.sync_history_epoch(runtime.history_epoch);
        context.end_cache.prepare_eval(runtime.cache_threads);
        let mut last = None;
        let plan = self.plan(&job);
        let warm = self.warm_start(&job, mask, &plan);
        let (skip, mut prediction) = if let Some((skip, square, score)) = warm {
            // キャッシュされていない最初の反復中に時間切れになった場合、
            // 最小合法マスよりも互換性のあるキャッシュ済みの手のほうがよい暫定手になります。
            result.best_move = Some(Action::Place(square));
            result.warm_score = Some(score);
            root.restrict(mask, Some(square));
            // 時間制御付き反復深化では TT 到達深さの 1 段階手前から再開し、
            // 浅い反復の無駄を省きつつ予測器（Forecast）へ実測コストを渡して未完了タイムアウトを防ぎます。
            let skip = if job.timed_levels {
                skip.saturating_sub(1)
            } else {
                skip
            };
            context.stats.reused_iterations += skip as u64;
            (skip, score)
        } else {
            (0, self.model.evaluate(&board))
        };
        // `RootSearch::window` が ABDADA を使う条件（候補 2 手以上・ノード上限なし）と一致させ、
        // ルート 1 手の局面でワーカーが待機ループに占有されるのを防ぎます。
        // 中盤（深さ `MIN_MIDGAME_ROOT_DEPTH` 以上）と終盤（空き `MIN_DEFER_DEPTH` 超）で
        // 同じ `AbdadaSession` を継続利用し、YBWC の分割点ロック競合を排除します。
        let can_use_abdada =
            self.options.threads > 1 && job.node_limit.is_none() && mask.count_ones() >= 2;
        let mut abdada_session: Option<(Arc<abdada::AbdadaSession>, abdada::AbdadaSessionGuard)> =
            None;
        for (index, &iteration) in plan.iter().enumerate().skip(skip) {
            runtime.drain();
            runtime.set_stage(iteration.selectivity);
            let iter_uses_abdada = can_use_abdada
                && if iteration.exact {
                    board.empty_count() > abdada::MIN_DEFER_DEPTH
                } else {
                    iteration.depth >= abdada::MIN_MIDGAME_ROOT_DEPTH
                };
            if iter_uses_abdada && abdada_session.is_none() {
                let s = abdada::AbdadaSession::start(runtime.clone());
                let g = abdada::AbdadaSessionGuard::new(s.clone());
                abdada_session = Some((s, g));
            } else if !iter_uses_abdada && abdada_session.is_some() {
                abdada_session = None;
            }
            let session_ref = if iter_uses_abdada {
                abdada_session.as_ref().map(|(s, _)| s.as_ref())
            } else {
                None
            };
            let attempt = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                if index + 1 == plan.len()
                    && let Some(minimum) = job.minimum_score
                    && root.below_minimum(&mut context, iteration.spec(), minimum, session_ref)?
                {
                    return Ok((Line::leaf(minimum - 1), true));
                }
                root.iteration(&mut context, iteration.spec(), prediction, session_ref)
                    .map(|line| (line, false))
            }));
            let completed = match attempt {
                Ok(Ok(line)) if !context.aborted() => Some(line),
                Ok(_) => None,
                Err(_) => {
                    runtime.control.fail();
                    None
                }
            };
            let Some((line, upper)) = completed else {
                break;
            };
            iteration.record(&mut result, &line);
            if upper {
                result.score_is_upper_bound = true;
                result.best_move = Some(Action::Place(Square::lowest(mask)));
                break;
            }
            prediction = line.score;
            last = Some(iteration);
            // ヘルパースレッドは完了時に自身のカウンタを合算します。
            runtime.drain();
            // 稼働中の ABDADA ヘルパーが報告済みのノード数も合算して進捗へ通知します。
            let active_helper_nodes = abdada_session.as_ref().map_or(0, |(s, _)| s.helper_nodes());
            on_progress(&Progress {
                kind: result.kind.unwrap(),
                score: line.score,
                best_move: result.best_move,
                pv: result.pv.clone(),
                nodes: context.stats.nodes
                    + parallel::lock(&runtime.stats).nodes
                    + active_helper_nodes,
                elapsed: start.elapsed(),
                next: plan.get(index + 1).map(|next| next.kind()),
                moves: Vec::new(),
            });
        }
        drop(abdada_session);
        runtime.drain();
        // 置換表で枝刈り（カットオフ）が起きたときは再帰によって PV が構築されないため、
        // 確定スコアと一致する手を置換表や再探索から個別に辿って PV を復元します。
        if !job.skip_pv_recovery
            && !result.score_is_upper_bound
            && !context.aborted()
            && let Some(last) = last
            && (job.review_move.is_none() || job.all_moves)
            && last.depth > 0
            && let Some(score) = result.score
        {
            let full = last.selectivity == Selectivity::Full;
            let selective_recovery = if last.exact {
                (job.recover_endgame_pv || job.recover_pv)
                    && result.pv_final_score(board) != Some(score)
            } else {
                job.recover_pv && result.pv.len() < usize::from(last.depth)
            };
            if (full || selective_recovery)
                && let Ok(pv) =
                    context.extract_pv(board, score, last.depth, last.exact, result.best_move)
                && (full
                    || pv::terminal_score(board, &pv) == Some(score)
                    || (result.pv_final_score(board).is_none() && pv.len() > result.pv.len()))
            {
                result.pv = pv;
            }
        }
        runtime.drain();
        let score_mask = if job.all_moves {
            mask
        } else if let (Some(played), Some(Action::Place(best))) =
            (job.review_move, result.best_move)
        {
            played.bit() | best.bit()
        } else {
            0
        };
        if score_mask != 0
            && !context.aborted()
            && let Some(last) = last
            && last.depth > 0
            && let Ok(moves) = root.move_scores(
                &mut context,
                last.spec(),
                score_mask,
                job.move_pvs,
                &mut |context, moves| {
                    on_progress(&Progress {
                        kind: result.kind.unwrap(),
                        score: result.score.unwrap_or_default(),
                        best_move: result.best_move,
                        pv: result.pv.clone(),
                        nodes: context.stats.nodes + parallel::lock(&runtime.stats).nodes,
                        elapsed: start.elapsed(),
                        next: None,
                        moves: moves.to_vec(),
                    })
                },
            )
            && !context.aborted()
        {
            for (score, pv) in moves {
                result.moves.push(score);
                if job.move_pvs {
                    let pv = if result.best_move == Some(score.action)
                        && result.score == Some(score.score)
                        && result.pv.len() > pv.len()
                    {
                        result.pv.clone()
                    } else {
                        pv
                    };
                    result.move_pvs.push(pv);
                }
            }
        }
        runtime.drain();
        if runtime.control.reason() != StopReason::WorkerFailed {
            self.end_cache = std::mem::take(&mut context.end_cache);
        }
        drop(context);
        result.stop_reason = runtime.control.reason();
        result.stats = parallel::lock(&runtime.stats).clone();
        result.elapsed = start.elapsed();
        Ok(result)
    }
    /// 置換表に直前（または引き継ぎ中）世代の互換性のある完了済みイテレーション結果があれば、
    /// 初期の反復をスキップして最善手と予測スコアをウォームスタートとして再利用します。
    fn warm_start(&self, job: &Job, mask: u64, plan: &[Iteration]) -> Option<(usize, Square, i32)> {
        if !job.reuse_pv || plan.len() < 2 {
            return None;
        }
        // `keep_generation` 時は先読みと同じ世代、それ以外は直前探索の世代（1 つ前）だけを許可し、
        // 数手前の古い TT エントリで極端に深い反復へスキップするのを防ぎます。
        let expected_gen = if job.keep_generation {
            self.generation
        } else {
            self.generation.wrapping_sub(1)
        };
        [self.pv_table.get(job.board), self.table.get(job.board)]
            .into_iter()
            .flatten()
            .filter_map(|entry| {
                let best = Square::new(entry.best)?;
                if entry.generation != expected_gen
                    || mask & best.bit() == 0
                    || entry.lower != entry.upper
                {
                    return None;
                }
                // 同じ探索モードで同等以上の精度（`quality == 0` の完全読み、または選択率の品質値が
                // 目標イテレーション以上）のエントリだけをスキップ対象とし、最終イテレーション自体は必ず残します。
                // これにより、直前の 85% 終盤や完全読みの置換表結果から次手の準備反復を省略できます。
                let index = plan[..plan.len() - 1].iter().rposition(|iteration| {
                    let iter_q = iteration.selectivity.quality();
                    let quality_ok = entry.quality == 0 || (iter_q != 0 && entry.quality >= iter_q);
                    entry.exact_mode == iteration.exact
                        && quality_ok
                        && entry.depth >= iteration.depth
                })?;
                Some((index + 1, best, i32::from(entry.lower)))
            })
            .max_by_key(|(skip, _, _)| *skip)
    }
    fn runtime(&self, job: &Job, deadline: Option<Instant>) -> Arc<Runtime> {
        Arc::new(Runtime {
            model: self.model.clone(),
            table: self.table.clone(),
            pv_table: self.pv_table.clone(),
            pool: self.resources.workers.pool.clone(),
            in_flight: self.resources.in_flight.clone(),
            control: Control {
                reason: AtomicU8::new(0),
                stop: job.stop.clone(),
                deadline,
                node_limit: job.node_limit,
                issued: Padded(AtomicU64::new(0)),
            },
            generation: self.generation,
            stats: Padded(Mutex::new(SearchStats::default())),
            pending: Padded(AtomicUsize::new(0)),
            pending_lock: Mutex::new(()),
            pending_ready: Padded(std::sync::Condvar::new()),
            parallel: self.options.threads > 1,
            threads: self.options.threads,
            cache_threads: self.options.cache_threads.max(self.options.threads),
            exact_leaf_max: match job.board.empty_count() {
                31.. => endgame::MAX_LOCAL_END,
                29..=30 => endgame::LOCAL_END_MAX + 2,
                25..=28 => endgame::LOCAL_END_MAX + 1,
                _ => endgame::LOCAL_END_MAX,
            },
            split_empties: tree::split_empties_for_root(
                self.options.threads,
                job.board.empty_count(),
            ),
            // 各イテレーションが開始前に自身の選択率ステージを設定します。
            quality: AtomicU8::new(0),
            rules: self.calibration.clone(),
            sigmas: self.sigmas,
            sigma_mult: self.sigma_mult.clone(),
            // 時間制限付きレベル（timed_levels）では、選択ステージをそれ自体が目標レベルとして扱い
            // 通常の ProbCut 範囲を使います。固定の完全読み探索では準備段階として扱います。
            cache_epoch: self.cache_epoch,
            history_epoch: new_history_epoch(),
            exact_preparation: job.mode == SearchMode::Exact && !job.timed_levels,
            endgame_job: matches!(job.mode, SearchMode::Exact | SearchMode::SelectiveEndgame)
                && !job.timed_levels,
            exact_early_prep: job.mode == SearchMode::Exact
                && !job.timed_levels
                && job.board.empty_count() >= 20,
            endgame_probcut_min: if (job.mode == SearchMode::Exact && !job.timed_levels)
                || self
                    .calibration
                    .get(rule_index(
                        true,
                        endgame::PROBCUT_MIN_EMPTIES,
                        endgame::PROBCUT_MIN_EMPTIES,
                    ))
                    .copied()
                    .flatten()
                    .is_none()
            {
                endgame::EXACT_PREPARATION_PROBCUT_MIN
            } else {
                endgame::PROBCUT_MIN_EMPTIES
            },
            endgame_early_probcut_min: if self
                .calibration
                .get(rule_index(
                    true,
                    endgame::PROBCUT_MIN_EMPTIES,
                    endgame::PROBCUT_MIN_EMPTIES,
                ))
                .copied()
                .flatten()
                .is_some()
            {
                endgame::PROBCUT_MIN_EMPTIES
            } else {
                endgame::EXACT_PREPARATION_PROBCUT_MIN
            },
            midgame_probcut_min: midgame_probcut_min(&self.calibration),
        })
    }
    /// 反復深化スケジュール（評価探索のイテレーション群、および終盤要求時は選択ステージ＋最終完全読み）を構築します。
    fn plan(&self, job: &Job) -> Vec<Iteration> {
        let board = job.board;
        if job.timed_levels {
            let max_level = job.level.expect("timed levels use a level goal");
            return timed_level_iterations(max_level, board.empty_count());
        }
        let target = match job.mode {
            SearchMode::Depth(d) => d.min(board.empty_count()),
            SearchMode::Exact | SearchMode::SelectiveEndgame => board.empty_count(),
        };
        let midgame = |depth, selectivity| Iteration {
            depth,
            exact: false,
            selectivity,
        };
        let endgame = |selectivity| Iteration {
            depth: board.empty_count(),
            exact: true,
            selectivity,
        };
        let exact = matches!(job.mode, SearchMode::Exact | SearchMode::SelectiveEndgame);
        let prepare = exact && !self.calibration.is_empty();
        let depths = if prepare {
            // 深い終盤（28 空き以上）では Edax/Egaroucid と同様に目標空きマス数と同パリティの中盤反復深化で
            // TT 最善手と予測値をウォームスタートしてから終盤選択ステージへ入ります（浅い終盤は深さ 2 のみ）。
            // `Goal::Plan` の未使用な中盤深さ（例: CLI `--endgame` の既定値 10）で準備探索が切られないよう、
            // 較正済み終盤ステージでは目標空きマス数から直接ウォームアップ深さを決定します。
            // 多スレッド ABDADA 終盤（`e <= 34`）のうち `end@83%` を経由する 95%〜完全読みは、
            // `e <= 28` を深さ 2、`e = 29..34` を最大深さ 12 の軽量ウォームアップで即終盤ステージへ移行する。
            // 一方、単独選択終盤 85% 以下は `end@83%` を経ずに直接 `end@85%` へ入るため、
            // ABDADA 化で高速になった中盤ウォームアップ（`d20@83%` 等）をフル実行して
            // 初期予測と共有 TT を整える（20T `e32 85%` で -17.4%・ノード -23.3%、L24 一致率 85%→95%）。
            let full_sel_warmup = job.mode == SearchMode::SelectiveEndgame
                && job.selectivity <= Selectivity::Percent85;
            let use_abdada_fast_warmup = self.options.threads > 1
                && job.node_limit.is_none()
                && target <= 34
                && !full_sel_warmup;
            if use_abdada_fast_warmup {
                if target >= 29 {
                    let mut warmup = target.saturating_sub(12).clamp(5, 12);
                    if (warmup & 1) != (target & 1) {
                        warmup -= 1;
                    }
                    iterative_depths(warmup)
                } else {
                    vec![2u8.min(target)]
                }
            } else if target >= 28 {
                let mut warmup = target.saturating_sub(12).clamp(5, 30);
                if (warmup & 1) != (target & 1) {
                    warmup -= 1;
                }
                iterative_depths(warmup)
            } else {
                vec![2u8.min(target)]
            }
        } else if exact {
            let warmup = target
                .saturating_sub(8)
                .clamp(2, 24)
                .min(target)
                .min(job.level.unwrap_or(60));
            iterative_depths(warmup)
        } else {
            iterative_depths(target)
        };
        let warmup = if prepare {
            Selectivity::Percent83
        } else {
            job.selectivity
        };
        let mut iterations: Vec<Iteration> = depths
            .into_iter()
            .map(|depth| midgame(depth, warmup))
            .collect();
        if prepare && job.selectivity > Selectivity::Percent85 {
            let mut stage = job.selectivity.min(Selectivity::Percent83);
            while stage < job.selectivity {
                iterations.push(endgame(stage));
                stage = next_stage(stage, job.selectivity, target);
            }
        }
        if exact {
            iterations.push(endgame(job.selectivity));
        }
        iterations
    }
}

/// ルート局面に対して解決された実行ジョブです。
struct Job {
    minimum_score: Option<i32>,
    reuse_pv: bool,
    keep_generation: bool,
    recover_endgame_pv: bool,
    recover_pv: bool,
    skip_pv_recovery: bool,
    board: Board,
    mode: SearchMode,
    selectivity: Selectivity,
    /// `Goal::Level` または `Goal::Plan` で指定された中盤の探索深さです（終盤準備探索の深さ上限も兼ねます）。
    level: Option<u8>,
    time_limit: Option<Duration>,
    timed_levels: bool,
    node_limit: Option<u64>,
    all_moves: bool,
    move_pvs: bool,
    review_move: Option<Square>,
    root_moves: Option<u64>,
    preferred_move: Option<Square>,
    stop: StopHandle,
}

fn new_tables(tt_mib: usize) -> Result<(Arc<Table>, Arc<Table>), EngineError> {
    let table = Table::new_phased(tt_mib).map_err(EngineError::Memory)?;
    let pv_table = Table::new((tt_mib / 16).max(1)).map_err(EngineError::Memory)?;
    Ok((Arc::new(table), Arc::new(pv_table)))
}

/// 最初の反復が完了する前の初期結果です（合法手があれば先頭の合法手を仮の最善手とします）。
fn initial_result(board: Board) -> SearchResult {
    let moves = board.get_moves();
    let best_move = if moves != 0 {
        Some(Action::Place(Square::lowest(moves)))
    } else if board.get_opponent_moves() != 0 {
        Some(Action::Pass)
    } else {
        None
    };
    SearchResult {
        best_move,
        score: None,
        warm_score: None,
        score_is_upper_bound: false,
        kind: None,
        pv: Vec::new(),
        moves: Vec::new(),
        move_pvs: Vec::new(),
        stop_reason: StopReason::Completed,
        stats: SearchStats::default(),
        elapsed: Duration::ZERO,
        root_moves: moves,
        root_restricted: false,
    }
}

/// イテレーションが実際に手を探索したかを返します（深さ 0 は静的評価だけを行います）。
fn searched(kind: ResultKind) -> bool {
    !matches!(kind, ResultKind::Depth { depth: 0, .. })
}

/// `Engine::search` におけるルート探索の 1 イテレーション分の設定です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Iteration {
    depth: u8,
    /// 静的評価ではなく終局まで読み切るかどうかを表します。
    exact: bool,
    selectivity: Selectivity,
}
impl Iteration {
    fn spec(self) -> SearchSpec {
        SearchSpec {
            depth: self.depth,
            exact: self.exact,
            probcut: true,
            strict_probcut: false,
        }
    }
    fn kind(self) -> ResultKind {
        let selectivity = self.selectivity;
        if self.exact {
            ResultKind::Endgame { selectivity }
        } else {
            ResultKind::Depth {
                depth: self.depth,
                selectivity,
            }
        }
    }
    /// 完了したイテレーションの結果 `line` を `SearchResult` に反映します。
    fn record(self, result: &mut SearchResult, line: &Line) {
        result.kind = Some(self.kind());
        result.score = Some(line.score);
        result.pv = line.moves();
        if let Some(action) = result.pv.first() {
            result.best_move = Some(*action)
        }
        // 深さ 0 は局面を静的評価するだけなので、探索した最善手順（PV）としては記録しません。
        if self.depth == 0 {
            result.pv.clear();
        }
    }
}

fn timed_level_iterations(max_level: u8, empties: u8) -> Vec<Iteration> {
    let mut steps: Vec<_> = (1..=max_level)
        .map(|level| {
            let (mode, selectivity) = level::plan(level).at(empties);
            let (depth, exact) = match mode {
                SearchMode::Depth(depth) => (depth.min(empties), false),
                SearchMode::Exact | SearchMode::SelectiveEndgame => (empties, true),
            };
            Iteration {
                depth,
                exact,
                selectivity,
            }
        })
        .collect();
    steps.dedup();
    let endgame_start = steps.partition_point(|step| !step.exact);
    if let Some(&target) = steps[..endgame_start].last() {
        let mut target_depth = target.depth;
        // 終盤ステージへ移行する時間制限付きスケジュールでは、Edax と同様に
        // 中盤反復深化の深さ偶奇を空きマス数の偶奇に揃え、手番ごとの葉パリティ反転を防ぎます。
        if endgame_start < steps.len() && (target_depth & 1) != (empties & 1) {
            target_depth = target_depth.saturating_sub(1);
        }
        // 空き 28 マス以上から終盤ステージへ移行する時間制限付き探索では、中盤深さを
        // `empties - 18` で打ち止めにして 95% 選択率へ引き上げてから終盤 `e85%` へ進みます。
        let midgame_cap = empties.saturating_sub(18);
        let escalate =
            endgame_start < steps.len() && midgame_cap >= 10 && target_depth > midgame_cap;
        if escalate {
            target_depth = midgame_cap;
        }
        let depths = if target_depth == 0 {
            Vec::new()
        } else {
            iterative_depths(target_depth)
        };
        let mut midgame: Vec<_> = depths
            .into_iter()
            .map(|depth| Iteration { depth, ..target })
            .collect();
        if escalate {
            midgame.push(Iteration {
                depth: target_depth,
                exact: false,
                selectivity: Selectivity::Percent95,
            });
        }
        steps.splice(..endgame_start, midgame);
    }
    steps
}

/// 目標深さの偶奇を保ったまま、可能であれば深さ 5 または 6 から 2 手刻みで反復深化の深さ列を生成します。
fn iterative_depths(target: u8) -> Vec<u8> {
    if target <= 1 {
        return vec![target];
    }
    let start = (6 - (target & 1)).min(target - 2);
    let start = if start == 0 { 2 - (target & 1) } else { start };
    (start..=target).step_by(2).collect()
}

fn split_calibration(c: Option<crate::model::Calibration>) -> (Vec<ProbCutRule>, ProbCutSigmas) {
    c.map_or((Vec::new(), ProbCutSigmas::NORMAL), |c| (c.rules, c.sigmas))
}

/// ProbCut ルール群と偏差倍率の整合性を検証します。
/// すべてのルールが盤面範囲内（`empties <= 60`, `shallow_depth < depth`）で、有限かつ正の傾き・偏差を持ち、
/// `(exact, depth, empties)` の重複がなく、各ステージ倍率が正・有限・単調非減少であることを確認します。
pub(crate) fn validate_calibration(
    rules: &[ProbCutRule],
    sigmas: &ProbCutSigmas,
) -> Result<(), EngineError> {
    if !sigmas.is_valid() {
        return Err(EngineError::InvalidCalibration(
            "ProbCut multiples must be positive, finite and non-decreasing",
        ));
    }
    let mut seen = vec![false; 2 * 61 * 61];
    for r in rules {
        if r.empties > 60
            || r.depth > r.empties
            || (r.exact && r.depth != r.empties)
            || r.depth < 2
            || r.shallow_depth >= r.depth
            || !r.slope.is_finite()
            || r.slope <= 0.0
            || !r.intercept.is_finite()
            || !r.deviation.is_finite()
            || r.deviation < 0.0
        {
            return Err(EngineError::InvalidCalibration(
                "invalid ProbCut regression",
            ));
        }
        let i = rule_index(r.exact, r.depth, r.empties);
        if std::mem::replace(&mut seen[i], true) {
            return Err(EngineError::InvalidCalibration(
                "duplicate ProbCut regression",
            ));
        }
    }
    Ok(())
}

fn rule_index(exact: bool, depth: u8, empties: u8) -> usize {
    (usize::from(exact) * 61 + usize::from(depth)) * 61 + usize::from(empties)
}

fn midgame_probcut_min(rules: &[Option<ProbCutRule>]) -> u8 {
    if rules.is_empty() {
        return u8::MAX;
    }
    for depth in 1u8..=60 {
        let start = rule_index(false, depth, 0);
        let end = start + 61;
        if rules[start..end].iter().any(Option::is_some) {
            return depth;
        }
    }
    u8::MAX
}

fn aspiration_window(pivot: i32, left: i32, right: i32, exact: bool) -> (i32, i32) {
    let mut alpha = pivot - left;
    let mut beta = pivot + right;
    if exact {
        alpha -= alpha.rem_euclid(2);
        beta += (-beta).rem_euclid(2);
    }
    (alpha.max(-65), beta.min(65))
}

fn indexed_rules(rules: Vec<ProbCutRule>) -> Arc<[Option<ProbCutRule>]> {
    let mut indexed = if rules.is_empty() {
        Vec::new()
    } else {
        vec![None; 2 * 61 * 61]
    };
    for rule in rules {
        indexed[rule_index(rule.exact, rule.depth, rule.empties)] = Some(rule);
    }
    indexed.into()
}

/// `current`（83% 以上）の次の終盤選択ステージを返します。
/// 空き 20 マス未満では即座に `target` へ飛び、20 マス以上では 85% と 98% を飛ばして
/// 83%→95%→99%→`target` の順で進めます。
fn next_stage(current: Selectivity, target: Selectivity, empties: u8) -> Selectivity {
    let next = current.next();
    if empties < 20 {
        target
    } else if next == Selectivity::Percent85 {
        Selectivity::Percent95.min(target)
    } else if next == Selectivity::Percent98 {
        Selectivity::Percent99.min(target)
    } else {
        next.min(target)
    }
}

impl Engine {
    /// 評価重み（補助ニューラルネットを持つ場合はそれも含みます）を DPR2 形式で書き出します（較正データは含みません）。
    /// [`write_analysis_settings`](Self::write_analysis_settings) と組み合わせることで、
    /// Book ファイルなどに記録する解析値の互換性を識別できます。
    pub fn write_evaluation_model(&self, out: impl std::io::Write) -> std::io::Result<()> {
        self.model.write_to(out)
    }

    /// 現在の探索セマンティクス設定（互換性リビジョン、コンパイル時評価バリアント、
    /// 展開済み ProbCut 較正ルール・倍率）を安定した順序でシリアライズします。
    pub fn write_analysis_settings(&self, mut out: impl std::io::Write) -> std::io::Result<()> {
        out.write_all(b"deft-search-semantics")?;
        out.write_all(&SEARCH_SEMANTICS_REVISION.to_le_bytes())?;
        out.write_all(&[u8::from(cfg!(feature = "endgame-pattern-ordering"))])?;
        for rule in self.calibration.iter().flatten() {
            out.write_all(&[
                u8::from(rule.exact),
                rule.depth,
                rule.empties,
                rule.shallow_depth,
            ])?;
            for value in [rule.slope, rule.intercept, rule.deviation] {
                out.write_all(&value.to_bits().to_le_bytes())?;
            }
        }
        // 標準の倍率（ProbCutSigmas::NORMAL）のときは何も書かず、従来の設定バイト列と同じにします。
        if self.sigmas != ProbCutSigmas::NORMAL {
            out.write_all(b"sigmas")?;
            for value in self.sigmas.midgame.iter().chain(&self.sigmas.exact) {
                out.write_all(&value.to_bits().to_le_bytes())?;
            }
        }
        if let Some(sm) = &self.sigma_mult {
            out.write_all(b"sigma_mult")?;
            sm.write_settings(&mut out)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod resource_tests {
    use super::*;
    #[test]
    fn forks_share_only_immutable_weights_and_stable_resize_keeps_tables() {
        let mut engine = Engine::new(
            Model::from_pattern(PatternModel::zero()),
            EngineOptions::default().tt_mib(1),
        )
        .unwrap();
        let fork = engine
            .fork(EngineOptions::default().threads(2).tt_mib(1))
            .unwrap();
        assert!(Arc::ptr_eq(&engine.model, &fork.model));
        assert!(Arc::ptr_eq(&engine.calibration, &fork.calibration));
        assert!(!Arc::ptr_eq(&engine.table, &fork.table));
        assert!(!Arc::ptr_eq(&engine.pv_table, &fork.pv_table));
        let table = engine.table.clone();
        engine.set_resources(engine.options()).unwrap();
        assert!(Arc::ptr_eq(&engine.table, &table));
    }

    #[test]
    fn resize_from_single_to_multi_thread_initializes_abdada_and_completes_repeated_searches() {
        // H2 回帰テスト: 1 スレッドで初期化後に複数スレッドへ変更しても
        // `in_flight` が正しく生成され、ABDADA 終盤探索・並列 clear_tt を連続実行できること。
        let mut engine = Engine::new(
            Model::from_pattern(PatternModel::zero()),
            EngineOptions::default().threads(1).tt_mib(1),
        )
        .unwrap();
        assert!(engine.resources.in_flight.is_none());

        let board = crate::test_util::random_board(42, 15);
        assert_eq!(board.empty_count(), 15);
        let req = SearchRequest::new(Goal::Endgame).selectivity(Selectivity::Full);
        let exact_1t = engine.search(board, &req).unwrap();
        assert_eq!(exact_1t.stop_reason, StopReason::Completed);

        engine
            .set_resources(EngineOptions::default().threads(4).tt_mib(1))
            .unwrap();
        assert!(engine.resources.in_flight.is_some());

        for _ in 0..2 {
            engine.clear_tt().unwrap();
            let res = engine.search(board, &req).unwrap();
            assert_eq!(res.stop_reason, StopReason::Completed);
            assert_eq!(res.score, exact_1t.score);
        }

        // L2 回帰テスト: ルート候補を 1 手に制限しても複数スレッド完全読みが正常完了すること。
        let first_bit = board.get_moves().isolate_lowest_one();
        let restricted = engine
            .search(board, &req.clone().root_moves(first_bit))
            .unwrap();
        assert_eq!(restricted.stop_reason, StopReason::Completed);

        engine
            .set_resources(EngineOptions::default().threads(1).tt_mib(1))
            .unwrap();
        assert!(engine.resources.in_flight.is_none());
    }
}

#[cfg(test)]
mod timed_level_tests {
    use super::*;

    #[test]
    fn depth_and_endgame_stages_follow_the_level_table() {
        use Selectivity::*;
        for (empties, level, first_depth, max_depth, escalate_95, endgame) in [
            (7, 60, 1, 0, false, &[Full][..]),
            (14, 1, 1, 1, false, &[]),
            (14, 60, 2, 4, false, &[Percent85, Full]),
            (
                24,
                60,
                6,
                18,
                false,
                &[Percent85, Percent98, Percent99, Full],
            ),
            (28, 21, 5, 21, false, &[]),
            (28, 22, 6, 10, true, &[Percent85]),
            (
                28,
                60,
                6,
                10,
                true,
                &[Percent85, Percent95, Percent98, Percent99, Full],
            ),
            (
                40,
                60,
                6,
                22,
                true,
                &[Percent85, Percent95, Percent98, Percent99, Full],
            ),
            (
                45,
                60,
                5,
                27,
                true,
                &[Percent85, Percent95, Percent98, Percent99, Full],
            ),
            (
                60,
                60,
                6,
                42,
                true,
                &[Percent85, Percent95, Percent98, Percent99, Full],
            ),
        ] {
            let expected: Vec<_> = (first_depth..=max_depth)
                .step_by(2)
                .map(|depth| Iteration {
                    depth,
                    exact: false,
                    selectivity: Percent83,
                })
                .chain(escalate_95.then_some(Iteration {
                    depth: max_depth,
                    exact: false,
                    selectivity: Percent95,
                }))
                .chain(endgame.iter().map(|&selectivity| Iteration {
                    depth: empties,
                    exact: true,
                    selectivity,
                }))
                .collect();
            assert_eq!(timed_level_iterations(level, empties), expected);
        }
    }

    #[test]
    fn timed_levels_align_midgame_parity_with_empties() {
        for empties in 1..=60 {
            let steps = timed_level_iterations(60, empties);
            let midgame: Vec<u8> = steps.iter().filter(|s| !s.exact).map(|s| s.depth).collect();
            for &depth in &midgame {
                assert!(
                    depth <= empties,
                    "midgame depth {depth} exceeds empties {empties}"
                );
                assert_eq!(
                    depth & 1,
                    empties & 1,
                    "parity mismatch at empties={empties}: depth={depth}"
                );
            }
        }
        // XOT 序盤帯（空き 52..=45）で深さの偶奇が空きマス数と一致することを確認します。
        for (empties, first_depth) in [
            (52, 6),
            (51, 5),
            (50, 6),
            (49, 5),
            (48, 6),
            (47, 5),
            (46, 6),
            (45, 5),
        ] {
            let steps = timed_level_iterations(60, empties);
            let first = steps.iter().find(|s| !s.exact).expect("midgame step");
            assert_eq!(first.depth, first_depth, "empties={empties}");
        }
    }
}

#[cfg(test)]
mod warm_start_tests {
    use super::*;

    #[test]
    fn warm_start_keeps_the_target_and_requires_the_cached_move_in_the_mask() {
        let mut engine = Engine::new(
            crate::Model::from_pattern(crate::PatternModel::zero()),
            EngineOptions::default().tt_mib(1),
        )
        .unwrap();
        let board = Board::new();
        let best = board.legal_moves().last().unwrap();
        engine.pv_table.store(
            board,
            crate::transposition::Entry {
                lower: 0,
                upper: 0,
                depth: 6,
                quality: Selectivity::Full.quality(),
                best: best.index(),
                second: 255,
                generation: 0,
                exact_mode: false,
            },
        );
        let request = SearchRequest::new(Goal::Depth(8)).reuse_pv();
        let stopped = engine
            .search(board, &request.clone().time_limit(Duration::ZERO))
            .unwrap();
        assert_eq!(stopped.best_move, Some(Action::Place(best)));
        assert_eq!(stopped.kind, None);
        assert_eq!(stopped.score, None);
        assert_eq!(stopped.warm_score, Some(0));

        // `stopped` で世代が 1 進んでいるため、`keep_generation()` なし（期待世代 = 1）では
        // 古い世代 0 のエントリは無視される。
        let stale = engine.search(board, &request).unwrap();
        assert_eq!(stale.stats.reused_iterations, 0);

        // 現在世代と一致するエントリを用意し、マスク除外ではスキップされないことと、
        // マスク一致ではウォームスタートが効くことをそれぞれ検証する。
        let current_gen = engine.generation;
        engine.pv_table.store(
            board,
            crate::transposition::Entry {
                lower: 0,
                upper: 0,
                depth: 6,
                quality: Selectivity::Full.quality(),
                best: best.index(),
                second: 255,
                generation: current_gen,
                exact_mode: false,
            },
        );
        let excluded = engine
            .search(
                board,
                &request
                    .clone()
                    .keep_generation()
                    .root_moves(board.get_moves() & !best.bit()),
            )
            .unwrap();
        assert_eq!(excluded.stats.reused_iterations, 0);

        let warmed = engine
            .search(board, &request.clone().keep_generation())
            .unwrap();
        assert_eq!(warmed.stats.reused_iterations, 1);
        assert_eq!(
            warmed.kind,
            Some(ResultKind::Depth {
                depth: 8,
                selectivity: Selectivity::Full,
            })
        );
        assert_eq!(warmed.score, Some(0));
        assert!(!warmed.score_is_upper_bound);
    }

    #[test]
    fn warm_start_accepts_stronger_quality_and_keeps_final_target() {
        let mut engine = Engine::new(
            crate::Model::from_pattern(crate::PatternModel::zero()),
            EngineOptions::default().tt_mib(1).cache_threads(4),
        )
        .unwrap();
        engine.calibration = indexed_rules(vec![ProbCutRule {
            exact: true,
            depth: 20,
            empties: 20,
            shallow_depth: 4,
            slope: 1.0,
            intercept: 0.0,
            deviation: 3.0,
        }]);
        let board = crate::test_util::random_board(7, 20);
        let best = board.legal_moves().next().unwrap();
        let req = SearchRequest::new(Goal::Endgame)
            .reuse_pv()
            .keep_generation();
        let job = engine.resolve(board, &req).unwrap();
        let plan = engine.plan(&job);
        // plan = [d2@83%, end@83%, end@95%, end@99%, end@100%]
        assert!(plan.len() >= 4);

        // 85% 終盤キャッシュがあれば d2@83% と end@83% をスキップして end@95% から再開する。
        let current_gen = engine.generation;
        engine.pv_table.store(
            board,
            crate::transposition::Entry {
                lower: 2,
                upper: 2,
                depth: 20,
                quality: Selectivity::Percent85.quality(),
                best: best.index(),
                second: 255,
                generation: current_gen,
                exact_mode: true,
            },
        );
        let (skip_85, sq_85, sc_85) = engine
            .warm_start(&job, board.get_moves(), &plan)
            .expect("85% entry should warm-start 83% prep");
        assert_eq!(sq_85, best);
        assert_eq!(sc_85, 2);
        assert_eq!(plan[skip_85].selectivity, Selectivity::Percent95);

        // Full (quality == 0) エントリがあれば全準備ステージをスキップし、最終 Full 反復だけを残す。
        engine.pv_table.store(
            board,
            crate::transposition::Entry {
                lower: -4,
                upper: -4,
                depth: 20,
                quality: Selectivity::Full.quality(),
                best: best.index(),
                second: 255,
                generation: current_gen,
                exact_mode: true,
            },
        );
        let (skip_full, sq_full, sc_full) = engine
            .warm_start(&job, board.get_moves(), &plan)
            .expect("Full entry should skip all prep stages");
        assert_eq!(sq_full, best);
        assert_eq!(sc_full, -4);
        assert_eq!(skip_full, plan.len() - 1);
        assert_eq!(plan[skip_full].selectivity, Selectivity::Full);
    }

    #[test]
    fn keep_generation_preserves_tt_generation() {
        let mut engine = Engine::new(
            crate::Model::from_pattern(crate::PatternModel::zero()),
            EngineOptions::default().tt_mib(1),
        )
        .unwrap();
        let board = Board::new();
        engine
            .search(board, &SearchRequest::new(Goal::Depth(2)))
            .unwrap();
        let gen_after_first = engine.generation;
        engine
            .search(board, &SearchRequest::new(Goal::Depth(2)).keep_generation())
            .unwrap();
        assert_eq!(engine.generation, gen_after_first);
        engine
            .search(board, &SearchRequest::new(Goal::Depth(2)))
            .unwrap();
        assert_eq!(engine.generation, gen_after_first.wrapping_add(1));
    }

    #[test]
    fn calibrated_endgame_warmup_uses_same_parity_depth_for_deep_endgames() {
        let mut engine = Engine::new(
            crate::Model::from_pattern(crate::PatternModel::zero()),
            EngineOptions::default().tt_mib(1),
        )
        .unwrap();
        engine.calibration = indexed_rules(vec![ProbCutRule {
            exact: true,
            depth: 35,
            empties: 35,
            shallow_depth: 4,
            slope: 1.0,
            intercept: 0.0,
            deviation: 3.0,
        }]);
        let deep = crate::test_util::random_board(7, 35);
        assert_eq!(deep.empty_count(), 35);
        let plan = SearchPlan::midgame(10, Selectivity::Full).endgame(Selectivity::Percent95, 35);
        let job = engine
            .resolve(deep, &SearchRequest::new(Goal::Plan(plan)))
            .unwrap();
        let steps = engine.plan(&job);
        let mid_depths: Vec<u8> = steps.iter().filter(|s| !s.exact).map(|s| s.depth).collect();
        assert_eq!(mid_depths.last().copied(), Some(23));
        assert!(mid_depths.iter().all(|&d| (d & 1) == 1));

        let shallow = crate::test_util::random_board(7, 24);
        assert_eq!(shallow.empty_count(), 24);
        let job_shallow = engine
            .resolve(shallow, &SearchRequest::new(Goal::Endgame))
            .unwrap();
        let steps_shallow = engine.plan(&job_shallow);
        let mid_shallow: Vec<u8> = steps_shallow
            .iter()
            .filter(|s| !s.exact)
            .map(|s| s.depth)
            .collect();
        assert_eq!(mid_shallow, vec![2]);

        let e48 = crate::test_util::random_board(11, 48);
        assert_eq!(e48.empty_count(), 48);
        let plan85 = SearchPlan::midgame(10, Selectivity::Full).endgame(Selectivity::Percent85, 48);
        let job85 = engine
            .resolve(e48, &SearchRequest::new(Goal::Plan(plan85)))
            .unwrap();
        let steps85 = engine.plan(&job85);
        let mid85: Vec<u8> = steps85
            .iter()
            .filter(|s| !s.exact)
            .map(|s| s.depth)
            .collect();
        assert_eq!(mid85.last().copied(), Some(30));
        let end85: Vec<Selectivity> = steps85
            .iter()
            .filter(|s| s.exact)
            .map(|s| s.selectivity)
            .collect();
        assert_eq!(end85, vec![Selectivity::Percent85]);
    }
}
