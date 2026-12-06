//! Web 版から Deft Reversi エンジンを呼び出すための WebAssembly バインディングです。
//! エンジンは本体の `deft-reversi-engine` ではなく、Web 版で持つコピー（`engine/`）を使います。
//!
//! 探索は Web Worker の中で実行します。共有メモリ（`atomics`）を有効にしたビルドでは、探索スレッドを
//! それぞれ別の Web Worker で動かします（起動は JavaScript 側が [`set_thread_spawner`] で引き受けます）。
//! 盤面は黒石・白石のビットボード（A1 が最下位ビット、H8 が最上位ビット）で受け取り、
//! 評価値は手番側から見た石差で返します。
use deft_reversi_web_engine::{
    Action, Color, Engine, EngineOptions, Goal, Model, MoveScore, Position, Progress, ResultKind,
    SEARCH_SEMANTICS_REVISION, SearchRequest, SearchResult, Selectivity, StopReason, interrupt,
    level_reading, thread,
};
use serde::{Deserialize, Serialize};
use std::{
    cell::RefCell,
    io::Read,
    sync::atomic::{AtomicI32, Ordering},
    time::Duration,
};
use wasm_bindgen::prelude::*;

/// 置換表の最小サイズ（MiB）です。これより大きな置換表を確保できなければ、この大きさで動かします。
const MIN_TT_MIB: usize = 16;

/// 1 回の探索の指定です。JavaScript からはオブジェクトとして渡します。
///
/// 目標は `level`（強さレベル）、`depth`（固定深さ）、`endgame`（終局まで）のいずれか 1 つを指定します。
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct SearchSpec {
    #[serde(default)]
    level: Option<u8>,
    #[serde(default)]
    depth: Option<u8>,
    #[serde(default)]
    endgame: bool,
    /// `depth` と `endgame` の選択率（83, 85, 95, 98, 99, 100）です。省略すると 100 です。
    #[serde(default)]
    selectivity: Option<u8>,
    /// 制限時間（ミリ秒）です。`level` と組み合わせると、時間内で読めるところまで反復深化します。
    #[serde(default)]
    time_ms: Option<u32>,
    /// すべての合法手の評価値を求めます。
    #[serde(default)]
    all_moves: bool,
    /// ルートで探索する手をマス番号（0..64）で限定します。
    #[serde(default)]
    root_moves: Option<Vec<u8>>,
    /// 読み筋を置換表から延長します。
    #[serde(default)]
    recover_pv: bool,
}

impl SearchSpec {
    fn request(&self) -> Result<SearchRequest, JsError> {
        let goal = match (self.level, self.depth, self.endgame) {
            (Some(level), None, false) => Goal::Level(level),
            (None, Some(depth), false) => Goal::Depth(depth),
            (None, None, true) => Goal::Endgame,
            _ => return Err(JsError::new("give exactly one of level, depth or endgame")),
        };
        let mut request = match (goal, self.time_ms) {
            (Goal::Level(level), Some(time)) => {
                SearchRequest::timed_levels(level, Duration::from_millis(time.into()))
            }
            (goal, Some(time)) => {
                SearchRequest::new(goal).time_limit(Duration::from_millis(time.into()))
            }
            (goal, None) => SearchRequest::new(goal),
        };
        if let Some(percent) = self.selectivity {
            let selectivity = Selectivity::from_percent(percent)
                .ok_or_else(|| JsError::new("selectivity must be 83, 85, 95, 98, 99 or 100"))?;
            request = request.selectivity(selectivity);
        }
        if self.all_moves {
            request = request.all_moves();
        }
        if let Some(squares) = &self.root_moves {
            let mask = squares
                .iter()
                .filter(|&&s| s < 64)
                .fold(0u64, |mask, &s| mask | 1 << s);
            request = request.root_moves(mask);
        }
        if self.recover_pv {
            request = request.recover_pv();
        }
        Ok(request)
    }
}

/// 読みの種類です。`depth` が `null` なら終局まで読んでいます。
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Reading {
    depth: Option<u8>,
    selectivity: u8,
}

impl From<ResultKind> for Reading {
    fn from(kind: ResultKind) -> Self {
        match kind {
            ResultKind::Depth { depth, selectivity } => Self {
                depth: Some(depth),
                selectivity: selectivity.percent(),
            },
            ResultKind::Endgame { selectivity } => Self {
                depth: None,
                selectivity: selectivity.percent(),
            },
        }
    }
}

#[derive(Serialize)]
struct MoveEval {
    #[serde(rename = "move")]
    action: String,
    score: i32,
}

/// 探索の途中経過と最終結果に共通する形です（途中経過は `stopReason` と `solved` を持ちません）。
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ReportOut {
    best_move: Option<String>,
    score: Option<i32>,
    score_is_upper_bound: bool,
    reading: Option<Reading>,
    pv: Vec<String>,
    moves: Vec<MoveEval>,
    nodes: f64,
    elapsed_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    stop_reason: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    solved: Option<bool>,
}

fn action(action: Action) -> String {
    action.to_string().to_ascii_lowercase()
}

fn actions(list: &[Action]) -> Vec<String> {
    list.iter().copied().map(action).collect()
}

fn moves(list: &[MoveScore]) -> Vec<MoveEval> {
    list.iter()
        .map(|m| MoveEval {
            action: action(m.action),
            score: m.score,
        })
        .collect()
}

fn ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

impl From<&Progress> for ReportOut {
    fn from(p: &Progress) -> Self {
        Self {
            best_move: p.best_move.map(action),
            score: Some(p.score),
            score_is_upper_bound: false,
            reading: Some(p.kind.into()),
            pv: actions(&p.pv),
            moves: moves(&p.moves),
            nodes: p.nodes as f64,
            elapsed_ms: ms(p.elapsed),
            stop_reason: None,
            solved: None,
        }
    }
}

impl From<&SearchResult> for ReportOut {
    fn from(r: &SearchResult) -> Self {
        Self {
            best_move: r.best_move.map(action),
            score: r.score,
            score_is_upper_bound: r.score_is_upper_bound,
            reading: r.kind.map(Reading::from),
            pv: actions(&r.pv),
            moves: moves(&r.moves),
            nodes: r.stats.nodes as f64,
            elapsed_ms: ms(r.elapsed),
            stop_reason: Some(match r.stop_reason {
                StopReason::Completed => "completed",
                StopReason::Requested => "requested",
                StopReason::TimeLimit => "timeLimit",
                StopReason::NodeLimit => "nodeLimit",
                StopReason::WorkerFailed => "workerFailed",
            }),
            solved: Some(r.is_solved()),
        }
    }
}

/// `Option` の `None` を `undefined` ではなく `null` として渡します（TypeScript 側の型と合わせるため）。
fn to_js(value: &impl Serialize) -> Result<JsValue, serde_wasm_bindgen::Error> {
    value.serialize(&serde_wasm_bindgen::Serializer::new().serialize_missing_as_null(true))
}

fn js_error(error: impl std::fmt::Display) -> JsError {
    JsError::new(&error.to_string())
}

thread_local! {
    /// メインスレッドと共有する停止要求の旗（SharedArrayBuffer 上の Int32Array）です。
    /// JavaScript の値はスレッドをまたげないので、探索スレッドごとに [`set_stop_flag`] で登録します。
    static STOP_FLAG: RefCell<Option<js_sys::Int32Array>> = const { RefCell::new(None) };
    /// スレッドを起動する JavaScript の関数です。エンジンを持つスレッドだけが登録します。
    static SPAWNER: RefCell<Option<js_sys::Function>> = const { RefCell::new(None) };
}

/// 実行中の探索の番号です。どの探索スレッドからも読みます。
static CURRENT_SEARCH: AtomicI32 = AtomicI32::new(0);

fn stop_requested() -> bool {
    let current = CURRENT_SEARCH.load(Ordering::Relaxed);
    STOP_FLAG.with(|flag| {
        flag.borrow()
            .as_ref()
            .is_some_and(|flag| js_sys::Atomics::load(flag, 0).is_ok_and(|v| v >= current))
    })
}

/// 停止要求の旗を登録します。旗の 0 番目に探索の番号を書くと、その番号以下の探索は次の確認で止まり、
/// それまでに読み終えた最も深い結果を返します。`undefined` で解除します。
#[wasm_bindgen(js_name = setStopFlag)]
pub fn set_stop_flag(flag: Option<js_sys::Int32Array>) {
    let registered = flag.is_some();
    STOP_FLAG.with(|slot| *slot.borrow_mut() = flag);
    interrupt::set_hook(registered.then_some(stop_requested as fn() -> bool));
}

/// このビルドで探索スレッドを増やせるか（共有メモリを使うビルドか）を返します。
#[wasm_bindgen(js_name = threadsSupported)]
pub fn threads_supported() -> bool {
    cfg!(target_feature = "atomics")
}

fn spawn_thread(start: usize) -> bool {
    SPAWNER.with(|spawner| {
        spawner.borrow().as_ref().is_some_and(|spawner| {
            spawner
                .call1(&JsValue::NULL, &JsValue::from_f64(start as f64))
                .is_ok_and(|ok| ok.as_bool() == Some(true))
        })
    })
}

/// 探索スレッドを起動する関数を登録します。関数は起動の番号（数値）を受け取り、同じモジュールと同じメモリで
/// Web Worker を立ち上げてその中で [`thread_entry`] に番号を渡し、起動できたかを返します。`undefined` で解除します。
#[wasm_bindgen(js_name = setThreadSpawner)]
pub fn set_thread_spawner(spawner: Option<js_sys::Function>) {
    let registered = spawner.is_some();
    SPAWNER.with(|slot| *slot.borrow_mut() = spawner);
    thread::set_spawn_hook(registered.then_some(spawn_thread as fn(usize) -> bool));
}

/// 探索スレッドの本体です。スレッド用の Web Worker が、起動の番号を受け取って呼びます。
/// スレッドが終わる（エンジンがスレッドを減らすか破棄される）まで戻りません。
#[wasm_bindgen(js_name = threadEntry)]
pub fn thread_entry(start: f64) {
    // SAFETY: 番号は `spawn_thread` が JavaScript に渡したもので、Worker は 1 つの番号で 1 回だけ呼びます。
    unsafe { thread::run(start as usize) }
}

#[derive(Serialize)]
struct LevelPhase {
    /// 空きマス数の範囲（`from` から `to` へ減っていく向き）。
    from: u8,
    to: u8,
    reading: Reading,
}

/// 強さレベル 1..=60 それぞれについて、空きマス 60 から 1 までの読み方を区間にまとめて返します。
#[wasm_bindgen(js_name = levelTable)]
pub fn level_table() -> Result<JsValue, JsError> {
    let table: Vec<Vec<LevelPhase>> = (1..=60u8)
        .map(|level| {
            let mut phases: Vec<(u8, u8, ResultKind)> = Vec::new();
            for empties in (1..=60u8).rev() {
                let reading = level_reading(level, empties);
                match phases.last_mut() {
                    Some(last) if last.2 == reading => last.1 = empties,
                    _ => phases.push((empties, empties, reading)),
                }
            }
            phases
                .into_iter()
                .map(|(from, to, reading)| LevelPhase {
                    from,
                    to,
                    reading: reading.into(),
                })
                .collect()
        })
        .collect();
    to_js(&table).map_err(js_error)
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct EngineInfo {
    engine_version: &'static str,
    git_revision: &'static str,
    search_revision: u32,
    model_format: u32,
    model_bytes: f64,
    calibrated: bool,
    tt_mib: usize,
    threads: usize,
}

/// ブラウザで使う探索エンジンです。
#[wasm_bindgen]
pub struct WebEngine {
    engine: Engine,
    info: EngineInfo,
}

#[wasm_bindgen]
impl WebEngine {
    /// `.dpr2` モデル（gzip で圧縮したものでもよい）、置換表サイズ（MiB）、探索スレッド数からエンジンを作ります。
    ///
    /// `on_phase` は、展開を終えてモデルを読み始めるときに `"build"` を引数に呼ばれます。
    /// モデルを二重に持たないよう、最小の置換表でエンジンを作ってから広げます。
    /// 置換表を確保できなければ、半分ずつ減らして確保できる大きさで動かします。
    /// スレッドを起動できなければ 1 スレッドで動かします。
    #[wasm_bindgen(constructor)]
    pub fn new(
        model: Vec<u8>,
        tt_mib: usize,
        threads: usize,
        on_phase: &js_sys::Function,
    ) -> Result<WebEngine, JsError> {
        let model = inflate(model)?;
        let _ = on_phase.call1(&JsValue::NULL, &JsValue::from_str("build"));
        let format = model
            .get(4..8)
            .map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        let parsed = Model::from_bytes(&model).map_err(js_error)?;
        let calibrated = parsed.has_calibration();
        let options = |threads, tt_mib| EngineOptions::default().threads(threads).tt_mib(tt_mib);
        let mut engine = Engine::new(parsed, options(1, MIN_TT_MIB)).map_err(js_error)?;
        let mut size = tt_mib.max(MIN_TT_MIB);
        while size > MIN_TT_MIB && engine.set_resources(options(1, size)).is_err() {
            size /= 2;
        }
        let size = engine.options().tt_mib;
        let threads = clamp_threads(threads);
        if threads > 1 && engine.set_resources(options(threads, size)).is_err() {
            // スレッドを起動できなければ 1 スレッドで動かします。
            let _ = engine.set_resources(options(1, size));
        }
        let threads = engine.options().threads;
        Ok(Self {
            engine,
            info: EngineInfo {
                engine_version: deft_reversi_web_engine::VERSION,
                git_revision: deft_reversi_web_engine::GIT_REVISION,
                search_revision: SEARCH_SEMANTICS_REVISION,
                model_format: format,
                model_bytes: model.len() as f64,
                calibrated,
                tt_mib: size,
                threads,
            },
        })
    }

    /// エンジンとモデルの情報を返します。
    pub fn info(&self) -> Result<JsValue, JsError> {
        to_js(&self.info).map_err(js_error)
    }

    /// 置換表の大きさ（MiB）と探索スレッド数を変えます。
    ///
    /// 失敗したときもエンジンは使えます（置換表は元の大きさ、スレッドは 1 本になることがある）。
    /// 今の大きさとスレッド数は [`WebEngine::info`] で分かります。
    pub fn configure(&mut self, tt_mib: usize, threads: usize) -> Result<(), JsError> {
        let options = EngineOptions::default()
            .threads(clamp_threads(threads))
            .tt_mib(tt_mib.max(MIN_TT_MIB));
        let result = self.engine.set_resources(options);
        self.info.tt_mib = self.engine.options().tt_mib;
        self.info.threads = self.engine.options().threads;
        result.map_err(js_error)
    }

    /// 局面を探索して結果を返します。
    ///
    /// `on_progress` は読みが 1 段深くなるたびに途中経過を引数に呼ばれます。
    ///
    /// `id` は停止要求の旗と照らし合わせる探索の番号で、呼ぶたびに大きくします。
    pub fn search(
        &mut self,
        id: i32,
        black: u64,
        white: u64,
        black_to_move: bool,
        spec: JsValue,
        on_progress: &js_sys::Function,
    ) -> Result<JsValue, JsError> {
        let spec: SearchSpec = serde_wasm_bindgen::from_value(spec).map_err(js_error)?;
        let request = spec.request()?;
        let side = if black_to_move {
            Color::Black
        } else {
            Color::White
        };
        let position = Position::from_colors(black, white, side)
            .ok_or_else(|| JsError::new("black and white discs overlap"))?;
        CURRENT_SEARCH.store(id, Ordering::Relaxed);
        let result = self
            .engine
            .search_with(position, &request, |progress| {
                if let Ok(value) = to_js(&ReportOut::from(progress)) {
                    // 途中経過を渡せなくても探索は続けます。
                    let _ = on_progress.call1(&JsValue::NULL, &value);
                }
            })
            .map_err(js_error)?;
        to_js(&ReportOut::from(&result)).map_err(js_error)
    }

    /// 置換表を空にします（新しい対局を始めるときに使います）。
    pub fn clear(&mut self) -> Result<(), JsError> {
        self.engine.clear_tt().map_err(js_error)
    }
}

/// スレッド数を、このビルドで使える範囲（共有メモリがなければ 1、あれば 1..=64）に収めます。
fn clamp_threads(threads: usize) -> usize {
    if threads_supported() {
        threads.clamp(1, 64)
    } else {
        1
    }
}

/// gzip で圧縮されていれば展開します。展開後の大きさは gzip の末尾（ISIZE）から読み、一度で確保します。
fn inflate(bytes: Vec<u8>) -> Result<Vec<u8>, JsError> {
    if !bytes.starts_with(&[0x1f, 0x8b]) {
        return Ok(bytes);
    }
    let size = bytes
        .last_chunk::<4>()
        .map_or(0, |b| u32::from_le_bytes(*b) as usize);
    let mut out = Vec::with_capacity(size);
    flate2::read::GzDecoder::new(bytes.as_slice())
        .read_to_end(&mut out)
        .map_err(|e| JsError::new(&format!("could not inflate the model: {e}")))?;
    Ok(out)
}
