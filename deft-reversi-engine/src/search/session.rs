//! 1 回の探索セッション全体で共有するランタイム状態（[`Runtime`]）と、
//! スレッドローカルな探索コンテキスト（[`Context`]）、中断制御（[`Control`]）を定義するモジュールです。
use super::*;

/// 全探索スレッドが共有する停止・制限・予算管理状態です。
pub(super) struct Control {
    /// 最初の停止理由です（[`StopReason`] の `u8` 表現、0 は未停止）。
    pub(super) reason: AtomicU8,
    pub(super) stop: StopHandle,
    pub(super) deadline: Option<Instant>,
    pub(super) node_limit: Option<u64>,
    /// ノード予算をチャンク単位で払い出すためのカウンタです（偽共有防止のためパディングしています）。
    pub(super) issued: Padded<AtomicU64>,
}
impl Control {
    /// 最初の停止理由を記録します（2 回目以降は先着理由を保持します）。
    pub(super) fn set(&self, reason: StopReason) {
        let _ = self
            .reason
            .compare_exchange(0, reason as u8, Ordering::AcqRel, Ordering::Relaxed);
    }
    /// ワーカーのパニックなどによる失敗を記録します（結果は破棄されるため他の停止理由を上書きします）。
    pub(super) fn fail(&self) {
        self.reason
            .store(StopReason::WorkerFailed as u8, Ordering::Release);
    }
    /// 外部停止要求または時間制限に達していないかを確認し、達していれば停止状態へ遷移させます。
    pub(super) fn check(&self) -> bool {
        if self.stop.is_stopped() {
            self.set(StopReason::Requested)
        }
        if self
            .deadline
            .is_some_and(|deadline| Instant::now() >= deadline)
        {
            self.set(StopReason::TimeLimit)
        }
        self.reason.load(Ordering::Acquire) != 0
    }
    /// 記録された [`StopReason`] を返します。
    pub(super) fn reason(&self) -> StopReason {
        [
            StopReason::Completed,
            StopReason::Requested,
            StopReason::TimeLimit,
            StopReason::NodeLimit,
            StopReason::WorkerFailed,
        ][usize::from(self.reason.load(Ordering::Acquire))]
    }
}
/// 全探索ノードで各スレッドが参照する共有ランタイム状態です。
/// 探索中に書き換えられるフィールドは [`Padded`] で分離し、読み取り専用フィールドとの偽共有（キャッシュライン競合）を防ぎます。
#[repr(align(128))]
pub(super) struct Runtime {
    pub(super) model: Arc<PatternModel>,
    pub(super) table: Arc<Table>,
    pub(super) pv_table: Arc<Table>,
    pub(super) pool: Arc<Pool>,
    pub(super) in_flight: Option<Arc<abdada::InFlightTable>>,
    pub(super) control: Control,
    pub(super) generation: u8,
    pub(super) stats: Padded<Mutex<SearchStats>>,
    pub(super) pending: Padded<AtomicUsize>,
    pub(super) pending_lock: Mutex<()>,
    pub(super) pending_ready: Padded<std::sync::Condvar>,
    pub(super) parallel: bool,
    pub(super) threads: usize,
    /// スレッドローカルキャッシュ容量の算出に使う実効並列数（`options.cache_threads.max(options.threads)`）。
    pub(super) cache_threads: usize,
    /// 終盤完全読みにおいてノード分割（YBWC による並列化）を許可する最小空きマス数（`tree::split_empties`）です。
    pub(super) split_empties: u8,
    /// 完全読みステージでスレッドローカル終盤ソルバが担当する最大空きマス数（ルート空き数に応じて 12〜15）です。
    pub(super) exact_leaf_max: u8,
    /// 実行中イテレーションの選択率タグ（`Selectivity::quality`）です。0 なら ProbCut なしの全幅探索を行います。
    pub(super) quality: AtomicU8,
    pub(super) rules: Arc<[Option<ProbCutRule>]>,
    /// 各選択率ステージにおける偏差倍率（σ 倍率）です。
    pub(super) sigmas: ProbCutSigmas,
    /// 任意: Ymatioun 式の局面依存 MPC 倍率モデルです。
    pub(super) sigma_mult: Option<Arc<crate::SigmaMultModel>>,
    /// ローカル終盤ソルバが ProbCut を試みる最小空きマス数です（99% 準備や単独選択探索の基準値）。
    pub(super) endgame_probcut_min: u8,
    /// 完全読み準備の初期ステージ（83%・95%）で ProbCut を試みる最小空きマス数です。
    /// 較正ルールが空き 12 マスにあれば `12`（なければ `endgame_probcut_min`）とし、初期準備を高速化します。
    pub(super) endgame_early_probcut_min: u8,
    /// 較正データに中盤 ProbCut ルールが存在する最小深さです（存在しない場合は `u8::MAX`）。
    pub(super) midgame_probcut_min: u8,
    /// 完全読み（`Selectivity::Full`）直前の準備ステージとして選択探索を実行しているかを表します。
    pub(super) exact_preparation: bool,
    /// 終盤ステージ（`Exact` / `SelectiveEndgame`）を含む探索かどうかを表します。
    /// `true` のとき、終盤直前の中盤準備探索（`d6〜d28@83%` 等）は置換表充填と予測精度を保つため
    /// 競合ノード省略や 2 段目 LMR を適用せず、中盤単体探索のみで有効にします。
    pub(super) endgame_job: bool,
    /// 空き 20 マス以上の完全読み（83%→95%→99%→100% の多段準備）かどうかを表します。
    /// `true` のとき初期準備（83%・95%）で fail-low ProbCut と `endgame_early_probcut_min` を有効にします。
    pub(super) exact_early_prep: bool,
    /// スレッドローカル終盤キャッシュを再利用できるエポック番号です。
    pub(super) cache_epoch: u64,
    /// このルート探索の History 減衰エポック番号です（各スレッド初回利用時に 1 回だけ `/= 8` 減衰します）。
    pub(super) history_epoch: u64,
}
impl Runtime {
    /// 実行中のイテレーションで ProbCut 枝刈りを行うかを返します。
    pub(super) fn selective(&self) -> bool {
        self.quality.load(Ordering::Relaxed) != 0
    }
    /// イテレーションの選択率を設定します。前イテレーションの全ワーカー完了後にのみ呼び出してください。
    pub(super) fn set_stage(&self, selectivity: Selectivity) {
        self.quality.store(selectivity.quality(), Ordering::Relaxed);
    }

    /// `pending` に計上されたヘルパージョブを 1 つ完了させます。
    /// 最後の 1 つが完了したときは、`drain` が状態確認と待機の間で保持するロック下で通知することで
    /// 通知の取りこぼし（lost wakeup）を防ぎます。
    pub(super) fn finish_pending(&self) {
        if self.pending.fetch_sub(1, Ordering::AcqRel) == 1 {
            let _guard = parallel::lock(&self.pending_lock);
            self.pending_ready.notify_all();
        }
    }
    /// 投入済みのすべてのヘルパージョブが完了するまで待機します。
    pub(super) fn drain(&self) {
        let mut guard = parallel::lock(&self.pending_lock);
        while self.pending.load(Ordering::Acquire) != 0 {
            let (next, _) = self
                .pending_ready
                .wait_timeout(guard, Duration::from_millis(5))
                .unwrap_or_else(|p| p.into_inner());
            guard = next;
        }
    }
}
/// 停止要求・制限到達・ワーカー失敗・祖先分割でのベータカット（より良い手が既に確定したことによる枝刈り）により
/// 探索が中断されたことを示すマーカーです。中断された部分結果は使用してはなりません。
#[derive(Debug)]
pub(super) struct Aborted;
/// 探索から返される評価値と最善応手手順（PV）です。
#[derive(Clone)]
pub(super) struct Line {
    pub(super) score: i32,
    pub(super) actions: [Option<Action>; 128],
    pub(super) len: usize,
}
impl Line {
    /// 手順が空の葉ノード結果を生成します。
    pub(super) fn leaf(score: i32) -> Self {
        Self {
            score,
            actions: [None; 128],
            len: 0,
        }
    }
    /// 子ノードの `Line` の先頭に `action` を付加し、手番反転のためスコア符号を反転します。
    pub(super) fn prepend(action: Action, child: &Self) -> Self {
        let mut line = Self::leaf(-child.score);
        line.actions[0] = Some(action);
        line.len = (child.len + 1).min(128);
        line.actions[1..line.len].copy_from_slice(&child.actions[..line.len - 1]);
        line
    }
    /// 保持している手順を `Vec<Action>` として取り出します。
    pub(super) fn moves(&self) -> Vec<Action> {
        self.actions[..self.len].iter().flatten().copied().collect()
    }
}
/// ビットボードと差分パターン評価状態（[`EvalState`]）をまとめた探索用局面表現です。
#[derive(Clone, Copy)]
pub(super) struct Position {
    pub(super) board: Board,
    pub(super) state: EvalState,
}
/// オーダリング済みの 1 合法手候補です。
#[derive(Clone, Copy)]
pub(super) struct Candidate {
    pub(super) square: Square,
    pub(super) flips: u64,
    pub(super) ordering: i32,
}
impl Candidate {
    /// 候補手を適用した子局面を生成します。
    /// `Position` は常に盤面と一致した `EvalState` を保持する不変条件を守るため、差分評価状態も必ず更新します。
    /// （評価状態が不要な Null-Window 経路では `Position` ではなく `Board` と `Option<&EvalState>` を使います。）
    pub(super) fn child(self, parent: Position) -> Position {
        let bit = self.square.bit();
        Position {
            board: parent.board.after_known_move(bit, self.flips),
            state: parent.state.played(bit, self.flips),
        }
    }
    /// 候補手を [`Action`] に変換します。
    pub(super) fn action(self) -> Action {
        Action::Place(self.square)
    }
}
/// 各探索スレッド（およびヘルパージョブ）が保持するローカル探索コンテキストです。
/// Drop 時にローカル統計を [`Runtime::stats`] へマージします。
pub(super) struct Context {
    pub(super) runtime: Arc<Runtime>,
    pub(super) stats: SearchStats,
    pub(super) ancestors: Vec<Arc<Helper>>,
    pub(super) cuts: Vec<Arc<Padded<AtomicBool>>>,
    pub(super) end_cache: EndgameCache,
    pub(super) abdada: abdada::AbdadaState,
    /// ノード数上限が設定されているか（`enter` の高速経路用）。
    pub(super) node_limited: bool,
    /// ムーブオーダリング専用 MPC 探索中の一時的な選択率品質上書き（0 なら `runtime.quality` を使用）。
    pub(super) quality_override: u8,
    #[cfg(feature = "endgame-pattern-ordering")]
    pub(super) end_ordering: [Option<(Board, EvalState)>; 2],
}
impl Drop for Context {
    fn drop(&mut self) {
        parallel::lock(&self.runtime.stats).merge(&self.stats)
    }
}

/// 探索ノードの探索仕様（深さ・完全読みフラグ・ProbCut 許可フラグ）です。
#[derive(Clone, Copy)]
pub(super) struct SearchSpec {
    pub(super) depth: u8,
    pub(super) exact: bool,
    pub(super) probcut: bool,
    /// `probcut_shallow` 内部からの再帰中盤 ProbCut（常に 99% 品質で検証・TT 共有）かどうかを表します。
    pub(super) strict_probcut: bool,
}

#[cfg(test)]
pub(super) fn test_context() -> Context {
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
        pending: Padded(AtomicUsize::new(0)),
        pending_lock: Mutex::new(()),
        pending_ready: Padded(std::sync::Condvar::new()),
        parallel: false,
        threads: 1,
        cache_threads: 1,
        split_empties: u8::MAX,
        exact_leaf_max: super::endgame::LOCAL_END_MAX,
        quality: AtomicU8::new(0),
        rules: Arc::from([]),
        sigmas: ProbCutSigmas::NORMAL,
        sigma_mult: None,
        endgame_probcut_min: super::endgame::PROBCUT_MIN_EMPTIES,
        endgame_early_probcut_min: super::endgame::PROBCUT_MIN_EMPTIES,
        midgame_probcut_min: u8::MAX,
        exact_preparation: false,
        endgame_job: false,
        exact_early_prep: false,
        cache_epoch: 0,
        history_epoch: 0,
    });
    Context::new(runtime, Vec::new(), Vec::new())
}
