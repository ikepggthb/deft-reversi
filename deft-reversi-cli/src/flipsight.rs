//! FlipSight ボットコネクタ向けの JSON Lines 対局プロトコル実装モジュール。
//!
//! 標準入力から 1 行 1 手番の JSON を受け取り、Book または時間制御付き探索で
//! 最善手を選んで標準出力へ JSON として返す。

use crate::{
    EngineArgs, Result, book_view,
    game_clock::{self, Budget},
};
use clap::Args;
use deft_reversi_book::{BookPlayer, MovePolicy};
use deft_reversi_engine::{
    Action, Color, EngineWorker, Moves, Position, ResultKind, SearchHandle, SearchRequest,
    Selectivity, Square, StopHandle, StopReason,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashSet, VecDeque},
    fs::OpenOptions,
    io::{self, BufRead, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        mpsc::{self, Receiver, RecvTimeoutError},
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

/// 応答の書き出しとフラッシュに備えて残す安全余裕時間（ミリ秒）。
const REPLY_MARGIN: Duration = Duration::from_millis(50);
// コネクタ側の 750 ms 打ち切りの 1.5 倍と、それまでの各手番で見込まれる 300 ms の通信遅延分を確保する。
const FINAL_TURN_RESERVE: Duration = Duration::from_millis(1_125);
/// 最終手より前の各手番で通信遅延として差し引く既定の予約時間（ミリ秒）。
const DEFAULT_COMMUNICATION_PER_TURN_MS: u64 = 450;
/// 先読み探索に与える時間上限（次の手番到着時に `StopHandle` で即座に停止する）。
const PONDER_LIMIT: Duration = Duration::from_secs(3_600);

/// 残り空きマス数・残り時間・コネクタ上限・1 手あたり通信予約時間・スレッド数から、この手番の探索予算 [`Budget`] を算出する。
fn search_budget(
    empties: u8,
    remaining: Duration,
    cap: Duration,
    comm_per_turn: Duration,
    threads: usize,
) -> Budget {
    let turns_before_final = u32::from(empties.div_ceil(2).saturating_sub(1));
    // 最終手番の時計と、それ以前の各手番の通信コストを差し引いて持ち時間を見積もる。
    // 最終手番と見積もられる手では、コネクタ側の cap で探索時間が制限される。
    let search_clock = if turns_before_final == 0 {
        remaining
    } else {
        remaining.saturating_sub(FINAL_TURN_RESERVE + comm_per_turn * turns_before_final)
    };
    Budget::for_threads(empties, search_clock, cap, threads)
}

/// `flipsight` サブコマンドの引数。
#[derive(Args, Clone, Debug)]
pub struct FlipsightArgs {
    #[command(flatten)]
    engine: EngineArgs,
    /// 探索の前に参照する Book ファイル（`.dbook`）。
    #[arg(long)]
    book: Option<PathBuf>,
    /// 相手の手番中もバックグラウンドで先読み探索を行う。
    #[arg(long)]
    ponder: bool,
    /// 探索レベルの上限（1〜60。既定は 60 で持ち時間内の全力探索）。
    #[arg(short, long, default_value_t = 60, value_parser = clap::value_parser!(u8).range(1..=60))]
    level: u8,
    /// 最終手より前の 1 手番あたりに通信遅延として差し引く予約時間（ミリ秒）。
    #[arg(long, default_value_t = DEFAULT_COMMUNICATION_PER_TURN_MS)]
    comm_ms: u64,
    /// 各手番の到達深さ・終盤段階・イテレーション推移を JSONL 形式で追記するログファイル。
    #[arg(long, env = "DEFT_FLIPSIGHT_LOG")]
    search_log: Option<PathBuf>,
}

/// コネクタから 1 行ごとに送られる手番リクエスト。
#[derive(Deserialize)]
struct Turn {
    #[serde(default)]
    id: Option<u64>,
    board: Vec<u8>,
    color: u8,
    legal_moves: Option<Vec<u8>>,
    game_mode: Option<String>,
    board_size: Option<u8>,
    #[serde(default)]
    blocked_squares: Vec<u8>,
    remaining_ms: u64,
    budget_ms: u64,
    #[serde(default)]
    match_id: Option<i64>,
    #[serde(default)]
    leg: Option<i64>,
    #[serde(default)]
    revision: Option<i64>,
}

/// 1 エンジン複数局（プロトコル 2）でボードを識別するキー `(match_id, leg)`。
type BoardKey = (Option<i64>, Option<i64>);

impl Turn {
    /// この手番が属するボードの識別キーを返す。
    fn board_key(&self) -> BoardKey {
        (self.match_id, self.leg)
    }

    /// 受信した盤面・手番・合法手を検証し、エンジンの [`Position`] と合法手集合 [`Moves`] に変換する。
    fn position(&self) -> Result<(Position, Moves)> {
        if self.game_mode.as_deref().unwrap_or("std") != "std"
            || self.board_size.unwrap_or(8) != 8
            || !self.blocked_squares.is_empty()
        {
            return Err("FlipSight engine supports the standard 8x8 board only".into());
        }
        if self.board.len() != 64 {
            return Err("FlipSight board must have 64 cells".into());
        }
        let side = match self.color {
            1 => Color::Black,
            2 => Color::White,
            _ => return Err("invalid FlipSight color".into()),
        };
        let mut black = 0;
        let mut white = 0;
        // 両プロトコルとも A1..H8 を 0 始まりの行優先順で番号付けしている。
        for (index, cell) in self.board.iter().enumerate() {
            match cell {
                0 => {}
                1 => black |= 1 << index,
                2 => white |= 1 << index,
                _ => return Err("invalid FlipSight board cell".into()),
            }
        }
        let position = Position::from_colors(black, white, side).ok_or("invalid board")?;
        let moves = position.legal_moves();
        if let Some(indices) = &self.legal_moves {
            let mut mask = 0;
            for &index in indices {
                mask |= Square::new(index).ok_or("invalid legal move index")?.bit();
            }
            if mask != moves.bits() {
                return Err("FlipSight legal moves disagree with the engine".into());
            }
        }
        Ok((position, moves))
    }
}

/// コネクタから標準入力経由で届く 1 行分のメッセージ。
enum Incoming {
    Turn(Box<Turn>),
    Cancel {
        id: u64,
    },
    End {
        match_id: Option<i64>,
        leg: Option<i64>,
    },
    Ignore,
}

/// JSON の整数（または整数値を持つ浮動小数点数）を `u64` として取り出す。
fn json_u64(value: Option<&serde_json::Value>) -> Option<u64> {
    let v = value?;
    if let Some(n) = v.as_u64() {
        return Some(n);
    }
    if let Some(f) = v.as_f64()
        && f.is_finite()
        && f >= 0.0
        && f.fract() == 0.0
        && f <= u64::MAX as f64
    {
        return Some(f as u64);
    }
    None
}

/// 1 行の JSON 文字列を FlipSight メッセージ（手番・キャンセル・対局終了）へ分類する。
fn parse_incoming(line: &str) -> Result<Incoming> {
    let value: serde_json::Value = serde_json::from_str(line)?;
    if let Some(kind) = value.get("type").and_then(serde_json::Value::as_str) {
        return Ok(match kind {
            "cancel" => match json_u64(value.get("id")) {
                Some(id) => Incoming::Cancel { id },
                None => Incoming::Ignore,
            },
            "end" => Incoming::End {
                match_id: value.get("match_id").and_then(serde_json::Value::as_i64),
                leg: value.get("leg").and_then(serde_json::Value::as_i64),
            },
            _ => Incoming::Ignore,
        });
    }
    let turn: Turn = serde_json::from_value(value)?;
    Ok(Incoming::Turn(Box::new(turn)))
}

/// コネクタへ 1 行で返す応答 JSON。
#[derive(Serialize)]
struct Reply {
    /// FlipSight コネクタ v1.7.0 のプロトコル 2 宣言（`id` 付きリクエスト時のみ付与）。
    #[serde(skip_serializing_if = "Option::is_none")]
    protocol: Option<u8>,
    /// 対応するリクエスト ID（プロトコル 2 でリクエストと応答を紐づける）。
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<u64>,
    /// 着手マス番号（0〜63）。パス時は `-1`。
    #[serde(rename = "move")]
    square: i16,
    /// 手番側から見た評価値（石差）。Book 利用時や未確定時は省略する。
    #[serde(skip_serializing_if = "Option::is_none")]
    eval: Option<i32>,
}

impl Reply {
    /// 手番リクエストに対する応答 JSON を組み立てる。
    fn for_turn(id: Option<u64>, square: i16, eval: Option<i32>) -> Self {
        Self {
            protocol: id.map(|_| 2),
            id,
            square,
            eval,
        }
    }
}

/// 1 回の反復深化ステップ（完了した探索段階）の記録。
#[derive(Clone, Debug, Serialize)]
struct StepLog {
    kind: String,
    score: i32,
    ms: u64,
    nodes: u64,
}

/// 1 手番分の探索詳細ログ（NDJSON 1 行分）。
#[derive(Debug, Serialize)]
struct SearchLogEntry {
    ts_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    match_id: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    leg: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    revision: Option<i64>,
    empties: u8,
    color: &'static str,
    #[serde(rename = "move")]
    move_str: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    eval: Option<i32>,
    source: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    kind: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    depth: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    exact: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    selectivity: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    next: Option<String>,
    elapsed_ms: u64,
    nodes: u64,
    remaining_ms: u64,
    budget_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    soft_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    hard_ms: Option<u64>,
    cold_start: bool,
    ponder_hit: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    ponder_ms: Option<u64>,
    reused_iterations: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    stop_reason: Option<&'static str>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    steps: Vec<StepLog>,
}

fn format_kind(kind: ResultKind) -> String {
    match kind {
        ResultKind::Depth { depth, selectivity } => {
            format!("d{depth}@{}%", selectivity.percent())
        }
        ResultKind::Endgame {
            selectivity: Selectivity::Full,
        } => "exact".into(),
        ResultKind::Endgame { selectivity } => format!("e{}%", selectivity.percent()),
    }
}

fn kind_parts(kind: ResultKind, empties: u8) -> (u8, bool, u8) {
    match kind {
        ResultKind::Depth { depth, selectivity } => (depth, false, selectivity.percent()),
        ResultKind::Endgame { selectivity } => (empties, true, selectivity.percent()),
    }
}

fn stop_reason_name(reason: StopReason) -> &'static str {
    match reason {
        StopReason::Completed => "completed",
        StopReason::TimeLimit => "time_limit",
        StopReason::NodeLimit => "node_limit",
        StopReason::Requested => "requested",
        StopReason::WorkerFailed => "worker_failed",
    }
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

fn append_search_log(path: &Path, entry: &SearchLogEntry) {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        let _ = std::fs::create_dir_all(parent);
    }
    let Ok(mut line) = serde_json::to_vec(entry) else {
        return;
    };
    line.push(b'\n');
    if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path) {
        let _ = file.write_all(&line);
    }
}

/// プロトコル 2 の `cancel` 通知を `flipsight-stdin` スレッドから進行中探索へ即座に伝える共有状態。
#[derive(Default)]
struct CancelTracker {
    state: Mutex<CancelState>,
}

#[derive(Default)]
struct CancelState {
    active_id: Option<u64>,
    active_stop: Option<StopHandle>,
    cancelled_ids: HashSet<u64>,
}

impl CancelTracker {
    /// 指定リクエスト ID へのキャンセルを記録し、探索中であれば即座に停止要求を送る。
    fn cancel(&self, id: u64) {
        let stop = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.cancelled_ids.insert(id);
            if guard.active_id == Some(id) {
                guard.active_stop.clone()
            } else {
                None
            }
        };
        if let Some(stop) = stop {
            stop.stop();
        }
    }

    /// これから処理する手番リクエストを開始登録し、すでにキャンセル済みなら `true` を返す。
    fn begin_turn(&self, id: Option<u64>) -> bool {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.active_id = id;
        guard.active_stop = None;
        id.is_some_and(|n| guard.cancelled_ids.contains(&n))
    }

    /// 進行中探索の [`StopHandle`] を登録する。登録時点で既にキャンセル済みなら即座に停止する。
    fn register_stop(&self, id: Option<u64>, stop: StopHandle) {
        let Some(id) = id else {
            return;
        };
        let already_cancelled = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if guard.active_id == Some(id) {
                guard.active_stop = Some(stop.clone());
            }
            guard.cancelled_ids.contains(&id)
        };
        if already_cancelled {
            stop.stop();
        }
    }

    /// 指定リクエスト ID がキャンセル済みかどうかを返す。
    fn is_cancelled(&self, id: Option<u64>) -> bool {
        let Some(id) = id else {
            return false;
        };
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.cancelled_ids.contains(&id)
    }

    /// 手番リクエストの処理完了時に状態を片付け、キャンセル済みだったかを返す。
    fn finish_turn(&self, id: Option<u64>) -> bool {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.active_id == id {
            guard.active_id = None;
            guard.active_stop = None;
        }
        id.is_some_and(|n| guard.cancelled_ids.remove(&n))
    }

    /// キュー待ちのリクエストがキャンセル済みならフラグを消費して `true` を返す。
    fn take_cancelled(&self, id: u64) -> bool {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.cancelled_ids.remove(&id)
    }
}

/// 相手手番待ちで先読み候補となっているボード 1 局分の状態。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WaitingBoard {
    key: BoardKey,
    position: Position,
    /// この局面に対する先読みが上限レベルまたは終局読み切りまで完了したか。
    completed: bool,
}

/// 相手手番待ちの複数ボードを FIFO 順（最も古くから相手待ちの局が先頭）で管理する先読みキュー。
#[derive(Default)]
struct PonderQueue {
    boards: VecDeque<WaitingBoard>,
}

impl PonderQueue {
    /// 自分が打ち終えた局を末尾へ追加する（同一ボードの古いエントリは置き換える）。
    fn push_waiting(&mut self, key: BoardKey, position: Position) {
        self.remove(key);
        if !position.is_terminal() {
            self.boards.push_back(WaitingBoard {
                key,
                position,
                completed: false,
            });
        }
    }

    /// 指定ボードを先読み候補から外す（自分の手番到着時や `end` 通知時）。
    fn remove(&mut self, key: BoardKey) {
        self.boards.retain(|b| b.key != key);
    }

    /// 指定ボード・局面の先読みが上限まで完了したことを記録する。
    fn mark_completed(&mut self, key: BoardKey, position: Position) {
        if let Some(board) = self
            .boards
            .iter_mut()
            .find(|b| b.key == key && b.position == position)
        {
            board.completed = true;
        }
    }

    /// 未完了のうち最も古くから相手待ちになっている局を返す。
    fn next_candidate(&self) -> Option<(BoardKey, Position)> {
        self.boards
            .iter()
            .find(|b| !b.completed)
            .map(|b| (b.key, b.position))
    }

    /// `key` 以外の未完了ボードが他に存在するかを返す。
    fn has_uncompleted_other_than(&self, key: BoardKey) -> bool {
        self.boards.iter().any(|b| b.key != key && !b.completed)
    }
}

/// エンジンおよび Book の初期化状態。
enum SearchEngine {
    /// 別スレッドでモデルと Book を読み込み中。
    Loading {
        receive: Receiver<std::result::Result<ReadyEngine, String>>,
        /// 読み込み完了後にすぐ先読みを開始する保留局面。
        pending_ponder: Option<(BoardKey, Position)>,
    },
    // Box 化する理由: Engine はチャネル型に比べてサイズが非常に大きいため。
    /// 読み込みが完了し探索可能な状態。
    Ready(Box<ReadyEngine>),
}

/// 実行中の先読み探索の対象ボード・局面・ハンドル。
struct PonderState {
    key: BoardKey,
    position: Position,
    handle: SearchHandle,
}

/// 先読み探索の停止結果。
#[derive(Clone, Copy, Debug)]
struct PonderOutcome {
    /// 先読みで予測した相手最善応手（またはパス後局面）と実際の手番局面が一致したか。
    hit: bool,
    /// 先読み探索に費やした実時間。
    elapsed: Duration,
}

/// 先読み停止時の詳細情報（どのボードの先読みが完了／中断したかを含む）。
#[derive(Clone, Copy, Debug)]
struct PonderStop {
    key: BoardKey,
    position: Position,
    outcome: PonderOutcome,
    /// 外部停止ではなく上限レベル／終局読み切りで自然完了していたか。
    completed: bool,
}

/// 初期化済みのエンジンと省略可能な Book プレイヤー。
struct ReadyEngine {
    worker: EngineWorker,
    book: Option<BookPlayer>,
    ponder: Option<PonderState>,
    has_searched: bool,
    max_level: u8,
    threads: usize,
}

impl ReadyEngine {
    /// モデルファイルと指定された Book を読み込む。
    fn load(args: FlipsightArgs) -> Result<Self> {
        let max_level = args.level;
        let threads = args.engine.resolved_threads();
        let engine = args.engine.engine()?;
        let book = args
            .book
            .map(|path| book_view::load(&engine, &path, MovePolicy::Best, 0))
            .transpose()?
            .map(|(player, _, _)| player);
        Ok(Self {
            worker: EngineWorker::new(engine),
            book,
            ponder: None,
            has_searched: false,
            max_level,
            threads,
        })
    }

    /// 相手手番（または強制パス後の局面）に対してバックグラウンドの先読み探索を開始する。
    fn start_ponder(&mut self, key: BoardKey, position: Position) {
        if position.is_terminal() {
            return;
        }
        let request = SearchRequest::timed_levels(self.max_level, PONDER_LIMIT).skip_pv_recovery();
        if let Ok(handle) = self.worker.start(position, request) {
            self.ponder = Some(PonderState {
                key,
                position,
                handle,
            });
        }
    }

    /// 実行中の先読み探索があれば停止し、ワーカースレッドの終了を待って先読み結果を返す。
    fn stop_ponder(&mut self, next_position: Option<Position>) -> Result<Option<PonderStop>> {
        let Some(state) = self.ponder.take() else {
            return Ok(None);
        };
        state.handle.stop();
        let result = state.handle.wait()?;
        if result.stop_reason == StopReason::WorkerFailed {
            return Err("ponder worker failed".into());
        }
        let hit = is_ponder_hit(state.position, next_position, result.kind, result.best_move);
        Ok(Some(PonderStop {
            key: state.key,
            position: state.position,
            outcome: PonderOutcome {
                hit,
                elapsed: result.elapsed,
            },
            completed: result.stop_reason == StopReason::Completed,
        }))
    }
}

/// 先読みが少なくとも 1 反復完了しており、予測した相手最善応手（またはパス後局面）が
/// 実際の手番局面と一致した場合に `true` を返す。
fn is_ponder_hit(
    ponder_position: Position,
    next_position: Option<Position>,
    kind: Option<deft_reversi_engine::ResultKind>,
    best_move: Option<Action>,
) -> bool {
    match (next_position, kind, best_move) {
        (Some(actual), Some(_), _) if actual == ponder_position => true,
        (Some(actual), Some(_), Some(predicted)) => {
            ponder_position.play(predicted).ok() == Some(actual)
        }
        _ => false,
    }
}

impl SearchEngine {
    /// バックグラウンドスレッドでエンジンと Book の読み込みを開始し、完了時に `notify` へ通知する。
    fn start(args: FlipsightArgs, notify: mpsc::Sender<LoopEvent>) -> Result<Self> {
        let (send, receive) = mpsc::channel();
        thread::Builder::new()
            .name("flipsight-model".into())
            .spawn(move || {
                let loaded = ReadyEngine::load(args).map_err(|error| error.to_string());
                let _ = send.send(loaded);
                let _ = notify.send(LoopEvent::ModelReady);
            })?;
        Ok(Self::Loading {
            receive,
            pending_ponder: None,
        })
    }

    /// 最大 `timeout` まで初期化完了を待ち、間に合えば [`ReadyEngine`] を返す。
    ///
    /// タイムアウトまたはキャンセルされた場合は `Ok(None)` を返し、呼び出し側でフォールバック手を返せるようにする。
    fn wait(
        &mut self,
        timeout: Duration,
        cancel_tracker: &CancelTracker,
        request_id: Option<u64>,
    ) -> Result<Option<&mut ReadyEngine>> {
        if let Self::Loading { receive, .. } = self {
            let deadline = Instant::now() + timeout;
            loop {
                if cancel_tracker.is_cancelled(request_id) {
                    return Ok(None);
                }
                let remaining = deadline.saturating_duration_since(Instant::now());
                let slice = remaining.min(Duration::from_millis(50));
                match receive.recv_timeout(slice) {
                    Ok(engine) => {
                        *self = Self::Ready(Box::new(engine?));
                        break;
                    }
                    Err(RecvTimeoutError::Timeout) => {
                        if Instant::now() >= deadline {
                            return Ok(None);
                        }
                    }
                    Err(RecvTimeoutError::Disconnected) => {
                        return Err("engine initialization failed".into());
                    }
                }
            }
        }
        match self {
            Self::Ready(engine) => Ok(Some(engine)),
            Self::Loading { .. } => Ok(None),
        }
    }

    /// モデル読み込み完了通知を受け取り、保留中の先読み局面があれば即座に開始する。
    fn on_model_ready(&mut self) -> Result<()> {
        let Self::Loading {
            receive,
            pending_ponder,
        } = self
        else {
            return Ok(());
        };
        let pending = *pending_ponder;
        match receive.try_recv() {
            Ok(engine) => {
                let mut ready = Box::new(engine?);
                if let Some((key, position)) = pending {
                    ready.start_ponder(key, position);
                }
                *self = Self::Ready(ready);
                Ok(())
            }
            Err(mpsc::TryRecvError::Empty) => Ok(()),
            Err(mpsc::TryRecvError::Disconnected) => Err("engine initialization failed".into()),
        }
    }

    /// エンジンが初期化済みであれば実行中の先読み探索を停止し、結果を返す。
    /// 読み込み中の場合は保留していた先読み局面を取り消す。
    fn stop_ponder(&mut self, next_position: Option<Position>) -> Result<Option<PonderStop>> {
        match self {
            Self::Ready(engine) => engine.stop_ponder(next_position),
            Self::Loading { pending_ponder, .. } => {
                *pending_ponder = None;
                Ok(None)
            }
        }
    }

    /// 指定ボード・局面での先読み探索を開始する。モデル読み込み中の場合は完了時に開始できるよう保留する。
    fn start_ponder(&mut self, key: BoardKey, position: Position) -> Result<()> {
        if position.is_terminal() {
            return Ok(());
        }
        if let Self::Loading {
            receive,
            pending_ponder,
        } = self
        {
            match receive.try_recv() {
                Ok(engine) => *self = Self::Ready(Box::new(engine?)),
                Err(mpsc::TryRecvError::Empty) => {
                    *pending_ponder = Some((key, position));
                    return Ok(());
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    return Err("engine initialization failed".into());
                }
            }
        }
        if let Self::Ready(engine) = self {
            engine.start_ponder(key, position);
        }
        Ok(())
    }

    /// 現在先読み中（またはモデル読込後に先読み予定）のボードキーを返す。
    fn ponder_key(&self) -> Option<BoardKey> {
        match self {
            Self::Ready(engine) => engine.ponder.as_ref().map(|p| p.key),
            Self::Loading { pending_ponder, .. } => pending_ponder.map(|(k, _)| k),
        }
    }

    /// 先読みが実行中または予約済みかを返す。
    fn is_ponder_active(&self) -> bool {
        self.ponder_key().is_some()
    }

    /// 実行中の先読みワーカースレッドがすでに終了しているかを返す。
    fn is_ponder_finished(&self) -> bool {
        match self {
            Self::Ready(engine) => engine
                .ponder
                .as_ref()
                .is_some_and(|p| p.handle.is_finished()),
            Self::Loading { .. } => false,
        }
    }
}

/// メインループで処理するイベント。
enum LoopEvent {
    Turn(Box<Turn>, Instant),
    Cancel(u64),
    End {
        match_id: Option<i64>,
        leg: Option<i64>,
    },
    ParseError(String),
    StdinError(io::Error),
    StdinClosed,
    ModelReady,
}

/// 応答 JSON を 1 行書き出してフラッシュする。
fn write_reply(out: &mut impl Write, reply: &Reply) -> Result<()> {
    serde_json::to_writer(&mut *out, reply)?;
    writeln!(out)?;
    out.flush()?;
    Ok(())
}

/// 受信イベントを状態へ反映する。
#[allow(clippy::too_many_arguments)]
fn apply_event(
    event: LoopEvent,
    pending_turns: &mut VecDeque<(Turn, Instant)>,
    waiting_boards: &mut PonderQueue,
    engine: &mut SearchEngine,
    cancel_tracker: &CancelTracker,
    out: &mut impl Write,
    stdin_closed: &mut bool,
) -> Result<()> {
    match event {
        LoopEvent::Turn(turn, received) => {
            waiting_boards.remove(turn.board_key());
            pending_turns.push_back((*turn, received));
        }
        LoopEvent::Cancel(id) => {
            if let Some(pos) = pending_turns.iter().position(|(t, _)| t.id == Some(id)) {
                pending_turns.remove(pos);
                cancel_tracker.take_cancelled(id);
                write_reply(out, &Reply::for_turn(Some(id), -1, None))?;
            } else {
                cancel_tracker.take_cancelled(id);
            }
        }
        LoopEvent::End { match_id, leg } => {
            let key = (match_id, leg);
            waiting_boards.remove(key);
            if engine.ponder_key() == Some(key) {
                let _ = engine.stop_ponder(None)?;
            }
        }
        LoopEvent::ModelReady => {
            engine.on_model_ready()?;
        }
        LoopEvent::ParseError(msg) => return Err(msg.into()),
        LoopEvent::StdinError(err) => return Err(err.into()),
        LoopEvent::StdinClosed => *stdin_closed = true,
    }
    Ok(())
}

/// 標準入力から手番リクエスト・制御通知を逐次読み取り、決定した手を標準出力へ書き出すメインループ。
pub fn run(args: FlipsightArgs) -> Result<()> {
    let comm_per_turn = Duration::from_millis(args.comm_ms);
    let ponder = args.ponder;
    let search_log = args.search_log.clone();
    let (event_tx, event_rx) = mpsc::channel();
    let cancel_tracker = Arc::new(CancelTracker::default());
    // 初手 JSON 到着前からモデルと Book の読み込みをバックグラウンドで先行開始する。
    let mut engine = SearchEngine::start(args, event_tx.clone())?;
    let stdin_cancel = Arc::clone(&cancel_tracker);
    thread::Builder::new()
        .name("flipsight-stdin".into())
        .spawn(move || {
            for line in io::stdin().lock().lines() {
                let event = match line {
                    Ok(line) => {
                        if line.trim().is_empty() {
                            continue;
                        }
                        let received = Instant::now();
                        match parse_incoming(&line) {
                            Ok(Incoming::Turn(turn)) => LoopEvent::Turn(turn, received),
                            Ok(Incoming::Cancel { id }) => {
                                stdin_cancel.cancel(id);
                                LoopEvent::Cancel(id)
                            }
                            Ok(Incoming::End { match_id, leg }) => LoopEvent::End { match_id, leg },
                            Ok(Incoming::Ignore) => continue,
                            Err(err) => LoopEvent::ParseError(err.to_string()),
                        }
                    }
                    Err(err) => LoopEvent::StdinError(err),
                };
                if event_tx.send(event).is_err() {
                    return;
                }
            }
            let _ = event_tx.send(LoopEvent::StdinClosed);
        })?;

    let mut out = io::stdout().lock();
    let mut pending_turns: VecDeque<(Turn, Instant)> = VecDeque::new();
    let mut waiting_boards = PonderQueue::default();
    let mut stdin_closed = false;

    let result = (|| -> Result<()> {
        loop {
            while pending_turns.is_empty() {
                if stdin_closed {
                    return Ok(());
                }
                if ponder {
                    if engine.is_ponder_finished()
                        && let Some(stop) = engine.stop_ponder(None)?
                        && stop.completed
                    {
                        waiting_boards.mark_completed(stop.key, stop.position);
                    }
                    if !engine.is_ponder_active()
                        && let Some((key, pos)) = waiting_boards.next_candidate()
                    {
                        engine.start_ponder(key, pos)?;
                    }
                }
                let poll_for_next_board = ponder
                    && engine.is_ponder_active()
                    && engine
                        .ponder_key()
                        .is_some_and(|k| waiting_boards.has_uncompleted_other_than(k));
                let event = if poll_for_next_board {
                    match event_rx.recv_timeout(Duration::from_millis(100)) {
                        Ok(ev) => ev,
                        Err(RecvTimeoutError::Timeout) => continue,
                        Err(RecvTimeoutError::Disconnected) => return Ok(()),
                    }
                } else {
                    match event_rx.recv() {
                        Ok(ev) => ev,
                        Err(_) => return Ok(()),
                    }
                };
                apply_event(
                    event,
                    &mut pending_turns,
                    &mut waiting_boards,
                    &mut engine,
                    &cancel_tracker,
                    &mut out,
                    &mut stdin_closed,
                )?;
                while let Ok(ev) = event_rx.try_recv() {
                    apply_event(
                        ev,
                        &mut pending_turns,
                        &mut waiting_boards,
                        &mut engine,
                        &cancel_tracker,
                        &mut out,
                        &mut stdin_closed,
                    )?;
                }
            }

            let Some((turn, received)) = pending_turns.pop_front() else {
                continue;
            };
            if let Some(id) = turn.id
                && cancel_tracker.take_cancelled(id)
            {
                write_reply(&mut out, &Reply::for_turn(Some(id), -1, None))?;
                continue;
            }
            let (position, mut moves) = turn.position()?;
            let ponder_stop = engine.stop_ponder(Some(position))?;
            if let Some(ref stop) = ponder_stop
                && stop.completed
            {
                waiting_boards.mark_completed(stop.key, stop.position);
            }
            let ponder_outcome = ponder_stop.map(|s| s.outcome);
            let log_enabled = search_log.is_some();
            let already_cancelled = cancel_tracker.begin_turn(turn.id);
            let (square, eval, log_entry) = match moves.next() {
                None => (
                    -1,
                    None,
                    log_enabled.then(|| {
                        trivial_log_entry(&turn, position, "pass", "pass", received, ponder_outcome)
                    }),
                ),
                // 合法手が 1 手しかない場合はエンジン初期化を待たずに即座に返す。
                Some(only) if moves.is_empty() => (
                    i16::from(only.index()),
                    None,
                    log_enabled.then(|| {
                        trivial_log_entry(
                            &turn,
                            position,
                            &only.to_string().to_ascii_lowercase(),
                            "only",
                            received,
                            ponder_outcome,
                        )
                    }),
                ),
                Some(first) if already_cancelled => (i16::from(first.index()), None, None),
                Some(first) => {
                    let (square, eval, entry) = choose(
                        &mut engine,
                        &turn,
                        position,
                        first,
                        received,
                        comm_per_turn,
                        ponder_outcome,
                        log_enabled,
                        &cancel_tracker,
                    )?;
                    (i16::from(square.index()), eval, entry)
                }
            };
            let was_cancelled = cancel_tracker.finish_turn(turn.id);
            write_reply(&mut out, &Reply::for_turn(turn.id, square, eval))?;
            // ログ書き出しは応答のフラッシュ後に行い、着手送信の遅延を増やさない。
            if !was_cancelled
                && let (Some(path), Some(entry)) = (search_log.as_deref(), log_entry.as_ref())
            {
                append_search_log(path, entry);
            }
            if ponder && !was_cancelled {
                let action = if square < 0 {
                    Action::Pass
                } else {
                    Action::Place(Square::new(square as u8).ok_or("invalid move square")?)
                };
                if let Ok(next_position) = position.play(action) {
                    waiting_boards.push_waiting(turn.board_key(), next_position);
                }
            }
            // 探索中に届いたイベント（他局の手番・cancel・end 等）を先読み開始前に反映する。
            while let Ok(ev) = event_rx.try_recv() {
                apply_event(
                    ev,
                    &mut pending_turns,
                    &mut waiting_boards,
                    &mut engine,
                    &cancel_tracker,
                    &mut out,
                    &mut stdin_closed,
                )?;
            }
        }
    })();
    let _ = engine.stop_ponder(None);
    result
}

fn trivial_log_entry(
    turn: &Turn,
    position: Position,
    move_str: &str,
    source: &'static str,
    received: Instant,
    ponder_outcome: Option<PonderOutcome>,
) -> SearchLogEntry {
    SearchLogEntry {
        ts_ms: now_unix_ms(),
        match_id: turn.match_id,
        leg: turn.leg,
        revision: turn.revision,
        empties: position.empty_count(),
        color: if position.side_to_move() == Color::Black {
            "B"
        } else {
            "W"
        },
        move_str: move_str.to_string(),
        eval: None,
        source,
        kind: None,
        depth: None,
        exact: None,
        selectivity: None,
        next: None,
        elapsed_ms: received.elapsed().as_millis() as u64,
        nodes: 0,
        remaining_ms: turn.remaining_ms,
        budget_ms: turn.budget_ms,
        soft_ms: None,
        max_ms: None,
        hard_ms: None,
        cold_start: false,
        ponder_hit: ponder_outcome.is_some_and(|p| p.hit),
        ponder_ms: ponder_outcome.map(|p| p.elapsed.as_millis() as u64),
        reused_iterations: 0,
        stop_reason: None,
        steps: Vec::new(),
    }
}

/// 複数の合法手がある局面で、Book 参照または時間予算付き探索により着手と評価値を決定する。
#[allow(clippy::too_many_arguments)]
fn choose(
    engine: &mut SearchEngine,
    turn: &Turn,
    position: Position,
    first: Square,
    received: Instant,
    comm_per_turn: Duration,
    ponder_outcome: Option<PonderOutcome>,
    log_enabled: bool,
    cancel_tracker: &CancelTracker,
) -> Result<(Square, Option<i32>, Option<SearchLogEntry>)> {
    let hard_limit = Duration::from_millis(turn.budget_ms.min(turn.remaining_ms));
    let time_left = || hard_limit.saturating_sub(received.elapsed() + REPLY_MARGIN);
    // コネクタは初手時にプロセスを起動するため、モデル読込もこの手番の締切内に収める必要がある。
    let Some(engine) = engine.wait(time_left(), cancel_tracker, turn.id)? else {
        let entry = log_enabled.then(|| {
            trivial_log_entry(
                turn,
                position,
                &first.to_string().to_ascii_lowercase(),
                "timeout_fallback",
                received,
                ponder_outcome,
            )
        });
        return Ok((first, None, entry));
    };
    if let Some(choice) = engine.book.as_mut().and_then(|book| book.choose(position))
        && let Action::Place(square) = choice.action
    {
        let entry = log_enabled.then(|| {
            trivial_log_entry(
                turn,
                position,
                &square.to_string().to_ascii_lowercase(),
                "book",
                received,
                ponder_outcome,
            )
        });
        return Ok((square, None, entry));
    }
    let remaining =
        Duration::from_millis(turn.remaining_ms).saturating_sub(received.elapsed() + REPLY_MARGIN);
    let mut budget = search_budget(
        position.empty_count(),
        remaining,
        time_left(),
        comm_per_turn,
        engine.threads,
    );
    let cold_start = !engine.has_searched;
    if cold_start {
        budget = budget.with_cold_start();
    } else if let Some(outcome) = ponder_outcome
        && outcome.hit
    {
        budget = budget.with_ponder_hit(outcome.elapsed);
    }
    // 先読みが実際に的中した場合だけ置換表の世代引き継ぎとウォームスタートを有効化する。
    // 先読み外れ時に古い置換表エントリで深い段までスキップすると、未検証の暫定手を指す危険がある。
    let ponder_hit = ponder_outcome.is_some_and(|outcome| outcome.hit);
    let reuse_pv = ponder_hit;
    let keep_generation = ponder_hit;
    let max_level = engine.max_level;
    let mut steps: Vec<StepLog> = Vec::new();
    let mut next_kind: Option<ResultKind> = None;
    let mut source = "search";
    let result = engine.worker.with(|eng| {
        if budget.hard.is_zero() {
            if reuse_pv {
                let cached = SearchRequest::timed_levels(max_level, Duration::ZERO)
                    .skip_pv_recovery()
                    .reuse_pv()
                    .keep_generation();
                let res = eng.search(position, &cached)?;
                if res.warm_score.is_some() {
                    source = "warm_cache";
                    return Ok(res);
                }
            }
            source = "reflex";
            game_clock::reflex(eng, position)
        } else {
            budget.search_with_stop_hook(
                eng,
                position,
                reuse_pv,
                keep_generation,
                max_level,
                |handle| cancel_tracker.register_stop(turn.id, handle),
                |p| {
                    if log_enabled {
                        steps.push(StepLog {
                            kind: format_kind(p.kind),
                            score: p.score,
                            ms: p.elapsed.as_millis() as u64,
                            nodes: p.nodes,
                        });
                        next_kind = p.next;
                    }
                },
            )
        }
    })?;
    if !budget.hard.is_zero() {
        engine.has_searched = true;
    }
    match (result.stop_reason, result.best_move) {
        (StopReason::WorkerFailed, _) => Err("search worker failed".into()),
        (_, Some(Action::Place(square))) => {
            // ルートの評価値はすでに手番側から見た値になっている。
            // ウォームスタート後の初段途中で時間切れになった場合は置換表の暫定評価値を使う。
            let eval = result
                .score
                .filter(|_| !result.score_is_upper_bound)
                .or(result.warm_score)
                .filter(|score| (-64..=64).contains(score));
            let entry = log_enabled.then(|| {
                let empties = position.empty_count();
                let (depth, exact, selectivity) = match result.kind {
                    Some(k) => {
                        let (d, ex, sel) = kind_parts(k, empties);
                        (Some(d), Some(ex), Some(sel))
                    }
                    None => (None, None, None),
                };
                SearchLogEntry {
                    ts_ms: now_unix_ms(),
                    match_id: turn.match_id,
                    leg: turn.leg,
                    revision: turn.revision,
                    empties,
                    color: if position.side_to_move() == Color::Black {
                        "B"
                    } else {
                        "W"
                    },
                    move_str: square.to_string().to_ascii_lowercase(),
                    eval,
                    source,
                    kind: result.kind.map(format_kind),
                    depth,
                    exact,
                    selectivity,
                    next: next_kind.map(format_kind),
                    elapsed_ms: result.elapsed.as_millis() as u64,
                    nodes: result.stats.nodes,
                    remaining_ms: turn.remaining_ms,
                    budget_ms: turn.budget_ms,
                    soft_ms: Some(budget.soft.as_millis() as u64),
                    max_ms: Some(budget.max.as_millis() as u64),
                    hard_ms: Some(budget.hard.as_millis() as u64),
                    cold_start,
                    ponder_hit: ponder_outcome.is_some_and(|p| p.hit),
                    ponder_ms: ponder_outcome.map(|p| p.elapsed.as_millis() as u64),
                    reused_iterations: result.stats.reused_iterations,
                    stop_reason: Some(stop_reason_name(result.stop_reason)),
                    steps,
                }
            });
            Ok((square, eval, entry))
        }
        _ => Err("search returned no placement for a playable position".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use deft_reversi_engine::{Engine, EngineOptions, Model, PatternModel};

    #[test]
    fn move_reply_includes_only_available_evaluation() {
        let scored = Reply::for_turn(None, 19, Some(-2));
        let unscored = Reply::for_turn(None, 19, None);
        assert_eq!(
            serde_json::to_value(scored).unwrap(),
            serde_json::json!({"move": 19, "eval": -2})
        );
        assert_eq!(
            serde_json::to_value(unscored).unwrap(),
            serde_json::json!({"move": 19})
        );
        let proto2 = Reply::for_turn(Some(7), 19, Some(4));
        assert_eq!(
            serde_json::to_value(proto2).unwrap(),
            serde_json::json!({"protocol": 2, "id": 7, "move": 19, "eval": 4})
        );
    }

    #[test]
    fn search_protects_the_final_turn_and_communication() {
        let comm = Duration::from_millis(DEFAULT_COMMUNICATION_PER_TURN_MS);
        for (empties, reserve_ms) in [(3, 1_575), (6, 2_025), (10, 2_925), (60, 14_175)] {
            let reserve = Duration::from_millis(reserve_ms);
            let cap = Duration::from_secs(60);
            assert!(search_budget(empties, reserve, cap, comm, 1).hard.is_zero());
            let remaining = reserve + Duration::from_secs(1);
            let hard = search_budget(empties, remaining, cap, comm, 1).hard;
            assert!(hard > Duration::ZERO && remaining - hard >= reserve);
        }
    }

    #[test]
    fn estimated_final_turn_can_use_the_connector_cap() {
        let comm = Duration::from_millis(DEFAULT_COMMUNICATION_PER_TURN_MS);
        let cap = Duration::from_millis(350);
        for empties in [1, 2] {
            let budget = search_budget(empties, FINAL_TURN_RESERVE, cap, comm, 1);
            assert_eq!(budget.hard, cap);
        }
    }

    #[test]
    fn ponder_starts_and_stops_cleanly() {
        let engine = Engine::new(
            Model::from_pattern(PatternModel::zero()),
            EngineOptions::default().threads(1).tt_mib(1),
        )
        .unwrap();
        let mut ready = ReadyEngine {
            worker: EngineWorker::new(engine),
            book: None,
            ponder: None,
            has_searched: false,
            max_level: 60,
            threads: 1,
        };
        let pos = Position::initial()
            .play(Action::Place(Square::new(19).unwrap()))
            .unwrap();
        let key = (Some(1), Some(1));
        ready.start_ponder(key, pos);
        assert!(ready.ponder.is_some());
        thread::sleep(Duration::from_millis(30));
        let stop = ready.stop_ponder(Some(pos)).unwrap().unwrap();
        assert_eq!(stop.key, key);
        assert!(stop.outcome.hit);
        assert!(ready.ponder.is_none());
        assert!(!ready.worker.is_busy());
    }

    #[test]
    fn ponder_hit_requires_completed_iteration() {
        let pos = Position::initial()
            .play(Action::Place(Square::new(19).unwrap()))
            .unwrap();
        let first_reply = Action::Place(pos.legal_moves().next().unwrap());
        let after_reply = pos.play(first_reply).unwrap();
        assert!(!is_ponder_hit(
            pos,
            Some(after_reply),
            None,
            Some(first_reply)
        ));
        let completed = Some(deft_reversi_engine::ResultKind::Depth {
            depth: 6,
            selectivity: deft_reversi_engine::Selectivity::Full,
        });
        assert!(is_ponder_hit(
            pos,
            Some(after_reply),
            completed,
            Some(first_reply)
        ));
    }

    #[test]
    fn pending_ponder_starts_when_model_finishes_loading() {
        let (send, receive) = mpsc::channel();
        let mut search_engine = SearchEngine::Loading {
            receive,
            pending_ponder: None,
        };
        let pos = Position::initial()
            .play(Action::Place(Square::new(19).unwrap()))
            .unwrap();
        search_engine.start_ponder((Some(1), Some(1)), pos).unwrap();
        let engine = Engine::new(
            Model::from_pattern(PatternModel::zero()),
            EngineOptions::default().threads(1).tt_mib(1),
        )
        .unwrap();
        send.send(Ok(ReadyEngine {
            worker: EngineWorker::new(engine),
            book: None,
            ponder: None,
            has_searched: false,
            max_level: 60,
            threads: 1,
        }))
        .unwrap();
        search_engine.on_model_ready().unwrap();
        let SearchEngine::Ready(ready) = &search_engine else {
            panic!("engine should be ready");
        };
        assert!(ready.ponder.is_some());
        let _ = search_engine.stop_ponder(None).unwrap();
    }

    #[test]
    fn budget_search_respects_max_level() {
        let model = Model::from_pattern(PatternModel::zero())
            .with_calibration(
                deft_reversi_engine::legacy_main_rules(),
                deft_reversi_engine::ProbCutSigmas::default(),
            )
            .unwrap();
        let mut engine = Engine::new(model, EngineOptions::default().threads(1).tt_mib(1)).unwrap();
        let pos = Position::initial();
        let budget = Budget::new(
            pos.empty_count(),
            Duration::from_secs(60),
            Duration::from_secs(10),
        );
        let res = budget
            .search_with_options(&mut engine, pos, false, false, 4, |_| {})
            .unwrap();
        match res.kind {
            Some(deft_reversi_engine::ResultKind::Depth { depth, .. }) => {
                assert!(depth <= 4, "expected depth <= 4, got {depth}");
            }
            other => panic!("expected bounded depth result, got {other:?}"),
        }
    }

    #[test]
    fn choose_records_search_stages_when_logging_is_enabled() {
        let model = Model::from_pattern(PatternModel::zero())
            .with_calibration(
                deft_reversi_engine::legacy_main_rules(),
                deft_reversi_engine::ProbCutSigmas::default(),
            )
            .unwrap();
        let engine = Engine::new(model, EngineOptions::default().threads(1).tt_mib(1)).unwrap();
        let mut search_engine = SearchEngine::Ready(Box::new(ReadyEngine {
            worker: EngineWorker::new(engine),
            book: None,
            ponder: None,
            has_searched: false,
            max_level: 6,
            threads: 1,
        }));
        let pos = Position::initial();
        let mut board = vec![0u8; 64];
        board[27] = 2;
        board[28] = 1;
        board[35] = 1;
        board[36] = 2;
        let turn = Turn {
            id: Some(42),
            board,
            color: 1,
            legal_moves: None,
            game_mode: Some("std".into()),
            board_size: Some(8),
            blocked_squares: Vec::new(),
            remaining_ms: 60_000,
            budget_ms: 5_000,
            match_id: Some(12345),
            leg: Some(0),
            revision: Some(9),
        };
        let first = pos.legal_moves().next().unwrap();
        let cancel_tracker = CancelTracker::default();
        let (_, _, entry) = choose(
            &mut search_engine,
            &turn,
            pos,
            first,
            Instant::now(),
            Duration::from_millis(120),
            None,
            true,
            &cancel_tracker,
        )
        .unwrap();
        let entry = entry.expect("log entry should be produced");
        assert_eq!(entry.match_id, Some(12345));
        assert_eq!(entry.leg, Some(0));
        assert_eq!(entry.revision, Some(9));
        assert_eq!(entry.empties, 60);
        assert_eq!(entry.color, "B");
        assert_eq!(entry.source, "search");
        assert!(entry.cold_start);
        assert_eq!(entry.depth, Some(6));
        assert_eq!(entry.exact, Some(false));
        assert_eq!(entry.kind.as_deref(), Some("d6@83%"));
        assert!(!entry.steps.is_empty());
        assert_eq!(entry.steps.last().unwrap().kind, "d6@83%");

        let tmp = std::env::temp_dir().join(format!(
            "deft-flipsight-log-test-{}.ndjson",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&tmp);
        append_search_log(&tmp, &entry);
        let text = std::fs::read_to_string(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        let parsed: serde_json::Value = serde_json::from_str(text.trim()).unwrap();
        assert_eq!(parsed["match_id"], 12345);
        assert_eq!(parsed["kind"], "d6@83%");
        assert_eq!(parsed["depth"], 6);
    }

    #[test]
    fn ponder_miss_does_not_skip_iterations_via_warm_start() {
        let model = Model::from_pattern(PatternModel::zero())
            .with_calibration(
                deft_reversi_engine::legacy_main_rules(),
                deft_reversi_engine::ProbCutSigmas::default(),
            )
            .unwrap();
        let engine = Engine::new(model, EngineOptions::default().threads(1).tt_mib(1)).unwrap();
        let mut search_engine = SearchEngine::Ready(Box::new(ReadyEngine {
            worker: EngineWorker::new(engine),
            book: None,
            ponder: None,
            has_searched: true,
            max_level: 10,
            threads: 1,
        }));
        // Prime TT by searching the parent position so the child position is stored in TT.
        let parent = Position::initial();
        let reply = parent.legal_moves().next().unwrap();
        let child = parent.play(Action::Place(reply)).unwrap();
        let child_turn = Turn {
            id: Some(43),
            board: vec![0u8; 64],
            color: 2,
            legal_moves: None,
            game_mode: Some("std".into()),
            board_size: Some(8),
            blocked_squares: Vec::new(),
            remaining_ms: 60_000,
            budget_ms: 5_000,
            match_id: Some(12346),
            leg: Some(1),
            revision: Some(8),
        };
        if let SearchEngine::Ready(ready) = &mut search_engine {
            let req = SearchRequest::timed_levels(10, Duration::from_secs(5)).skip_pv_recovery();
            ready.worker.with(|eng| eng.search(parent, &req)).unwrap();
        }
        let first = child.legal_moves().next().unwrap();
        let cancel_tracker = CancelTracker::default();

        // Immediately after pondering the parent, a ponder hit reuses the cached shallow iterations.
        let (_, _, hit) = choose(
            &mut search_engine,
            &child_turn,
            child,
            first,
            Instant::now(),
            Duration::from_millis(120),
            Some(PonderOutcome {
                hit: true,
                elapsed: Duration::from_millis(500),
            }),
            true,
            &cancel_tracker,
        )
        .unwrap();
        let hit = hit.unwrap();
        assert!(hit.ponder_hit);
        assert!(hit.reused_iterations > 0, "hit={hit:?}");

        // On a ponder miss, `reuse_pv` stays off and TT generation advances.
        let (_, _, miss) = choose(
            &mut search_engine,
            &child_turn,
            child,
            first,
            Instant::now(),
            Duration::from_millis(120),
            Some(PonderOutcome {
                hit: false,
                elapsed: Duration::from_millis(500),
            }),
            true,
            &cancel_tracker,
        )
        .unwrap();
        let miss = miss.unwrap();
        assert!(!miss.ponder_hit);
        assert_eq!(miss.reused_iterations, 0);

        // Once generation has advanced past the old ponder entry, even a ponder hit
        // must ignore stale-generation TT entries.
        let (_, _, stale_hit) = choose(
            &mut search_engine,
            &child_turn,
            child,
            first,
            Instant::now(),
            Duration::from_millis(120),
            Some(PonderOutcome {
                hit: true,
                elapsed: Duration::from_millis(500),
            }),
            true,
            &cancel_tracker,
        )
        .unwrap();
        let stale_hit = stale_hit.unwrap();
        assert!(stale_hit.ponder_hit);
        assert_eq!(stale_hit.reused_iterations, 0);
    }

    #[test]
    fn parse_incoming_handles_protocol_2_control_messages() {
        let cancel = parse_incoming(r#"{"type":"cancel","id":12}"#).unwrap();
        assert!(matches!(cancel, Incoming::Cancel { id: 12 }));

        let cancel_float = parse_incoming(r#"{"type":"cancel","id":12.0}"#).unwrap();
        assert!(matches!(cancel_float, Incoming::Cancel { id: 12 }));

        let end = parse_incoming(r#"{"type":"end","match_id":99,"leg":2}"#).unwrap();
        assert!(matches!(
            end,
            Incoming::End {
                match_id: Some(99),
                leg: Some(2)
            }
        ));

        let unknown = parse_incoming(r#"{"type":"future_event","x":1}"#).unwrap();
        assert!(matches!(unknown, Incoming::Ignore));
    }

    #[test]
    fn ponder_queue_prioritizes_oldest_waiting_board_and_handles_end() {
        let pos_a = Position::initial()
            .play(Action::Place(Square::new(19).unwrap()))
            .unwrap();
        let pos_b = Position::initial()
            .play(Action::Place(Square::new(26).unwrap()))
            .unwrap();
        let key_a = (Some(10), Some(1));
        let key_b = (Some(10), Some(2));
        let mut queue = PonderQueue::default();

        queue.push_waiting(key_a, pos_a);
        queue.push_waiting(key_b, pos_b);
        // 一番古くから相手待ちの局（key_a）を優先する。
        assert_eq!(queue.next_candidate(), Some((key_a, pos_a)));
        assert!(queue.has_uncompleted_other_than(key_a));

        // key_a が完了したらもう片方の key_b へ切り替わる。
        queue.mark_completed(key_a, pos_a);
        assert_eq!(queue.next_candidate(), Some((key_b, pos_b)));
        assert!(!queue.has_uncompleted_other_than(key_b));

        // key_a に新しい手が来て打ち終えると末尾に回り、未完了の key_b が先に残る。
        queue.remove(key_a);
        queue.push_waiting(key_a, pos_a);
        assert_eq!(queue.next_candidate(), Some((key_b, pos_b)));

        // end 通知で key_b が終わると key_a へ移り、両方終わると空になる。
        queue.remove(key_b);
        assert_eq!(queue.next_candidate(), Some((key_a, pos_a)));
        queue.remove(key_a);
        assert_eq!(queue.next_candidate(), None);
    }

    #[test]
    fn cancel_tracker_stops_active_search_and_tracks_queued_cancel() {
        let tracker = CancelTracker::default();
        let stop = StopHandle::new();

        // 探索中に cancel が届くと即座に StopHandle が停止される。
        assert!(!tracker.begin_turn(Some(5)));
        tracker.register_stop(Some(5), stop.clone());
        assert!(!stop.is_stopped());
        tracker.cancel(5);
        assert!(stop.is_stopped());
        assert!(tracker.finish_turn(Some(5)));

        // 探索開始前に cancel が届いていた場合も登録時に即停止される。
        let stop2 = StopHandle::new();
        tracker.cancel(6);
        assert!(tracker.begin_turn(Some(6)));
        tracker.register_stop(Some(6), stop2.clone());
        assert!(stop2.is_stopped());
        assert!(tracker.finish_turn(Some(6)));
    }

    #[test]
    fn end_event_stops_ponder_for_ended_board_only() {
        let engine = Engine::new(
            Model::from_pattern(PatternModel::zero()),
            EngineOptions::default().threads(1).tt_mib(1),
        )
        .unwrap();
        let mut search_engine = SearchEngine::Ready(Box::new(ReadyEngine {
            worker: EngineWorker::new(engine),
            book: None,
            ponder: None,
            has_searched: false,
            max_level: 60,
            threads: 1,
        }));
        let pos_a = Position::initial()
            .play(Action::Place(Square::new(19).unwrap()))
            .unwrap();
        let key_a = (Some(77), Some(1));
        let key_b = (Some(77), Some(2));
        let mut pending_turns = VecDeque::new();
        let mut waiting_boards = PonderQueue::default();
        let cancel_tracker = CancelTracker::default();
        let mut out = Vec::new();
        let mut stdin_closed = false;

        waiting_boards.push_waiting(key_a, pos_a);
        search_engine.start_ponder(key_a, pos_a).unwrap();
        assert_eq!(search_engine.ponder_key(), Some(key_a));

        // 別ボードの end では key_a の先読みは止まらない。
        apply_event(
            LoopEvent::End {
                match_id: Some(77),
                leg: Some(2),
            },
            &mut pending_turns,
            &mut waiting_boards,
            &mut search_engine,
            &cancel_tracker,
            &mut out,
            &mut stdin_closed,
        )
        .unwrap();
        assert_eq!(search_engine.ponder_key(), Some(key_a));
        assert_eq!(waiting_boards.next_candidate(), Some((key_a, pos_a)));
        assert_ne!(key_a, key_b);

        // 対象ボードの end で即座に先読み停止＆キューから除去される。
        apply_event(
            LoopEvent::End {
                match_id: Some(77),
                leg: Some(1),
            },
            &mut pending_turns,
            &mut waiting_boards,
            &mut search_engine,
            &cancel_tracker,
            &mut out,
            &mut stdin_closed,
        )
        .unwrap();
        assert_eq!(search_engine.ponder_key(), None);
        assert_eq!(waiting_boards.next_candidate(), None);
    }
}
