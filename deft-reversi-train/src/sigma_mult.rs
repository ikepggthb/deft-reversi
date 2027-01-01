//! 局面依存 MPC 倍率モデル（`SM1` / [`SigmaMultModel`]）の教師データ生成（`sm-datagen`）と
//! 学習・評価（`sm-train`）を提供するモジュール。
//!
//! `sm-datagen` は [`crate::mpc::exact_shallow`] を直接共有し、`sm-train` は
//! `rules.json` に記録された `shallow_depth` をそのまま参照して検証・学習するため、
//! ベース MPC 校正（`rules.json`）との食い違いを構造的に防ぎます。
//!
//! - **`sm-datagen`**: `.rd` データセットから 32 バイト固定長のコンパクトバイナリ
//!   （`SMD1` 形式）シャードを生成します。`--mode exact` では 0-ply 静的評価と
//!   `exact_shallow(empties)` 探索スコアを、`--mode mid` では深さ `0..=max_depth` の
//!   全幅探索スコアを記録します。
//! - **`sm-train`**: `.smd` シャード（または `positions.tsv`）から NLL 損失
//!   $\ln m + u^2 / (2 m^2)$ で埋め込み＋ヘッド重みを Adam 学習し、ホールドアウト
//!   検証セット上の実測残差 $|u| / m$ の 83%〜99% 分位点を再較正 $\sigma$ として
//!   `.sm1` バイナリへ書き出します。

use crate::{
    Result,
    mpc::{Calibration, Rule, exact_shallow},
    rd,
};
use clap::{Args, ValueEnum};
use deft_reversi_engine::{
    Board, Engine, EngineOptions, Features, Goal, Model, ProbCutSigmas, SearchRequest,
    SigmaMultModel, mirror_weights, pattern_table_sizes,
};
use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    fs::{self, File},
    io::{self, BufRead, BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
    sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Instant,
};

const HIDDEN: usize = 16;
const MIN_MULT: f32 = 0.15;
const MAX_MULT: f32 = 5.0;
const SCALE_I16: f32 = 512.0;
/// 83%〜99% テール分位点の推定に必要な最小検証ターゲット数（`mpc.rs` と同一基準）。
const MIN_TAIL_SAMPLES: usize = 100;
/// エンジン検証（`sigma > 0`）を満たす最小エクスポート σ 下限。
const MIN_EXPORT_SIGMA: f64 = 1e-4;

const OFF_EMPTIES: usize = 0; // 61 entries (0..=60)
const OFF_MOB1: usize = 61; // 22 entries (0..=21)
const OFF_MOB2: usize = 83; // 22 entries (0..=21)
const OFF_EVAL: usize = 105; // 32 entries (0..=31)
const GLOBALS_ROWS: usize = 137;

const SMD_MAGIC: &[u8; 4] = b"SMD1";
const SMD_REC_SIZE: usize = 32;
const SMD_ON_DISK_VALS: usize = 12;
const MAX_TRAIN_VALS: usize = 16; // d = 0..=15 (TSV 直接学習で max-depth=14 まで欠落なく保持)
const EXACT_NONE: i8 = i8::MIN;
const KIND_EXACT_ONLY: u8 = 1;
const KIND_MID_FULL: u8 = 2;

/// 学習レコード（オンディスク `SMD1` は 32 バイト固定長で `values[0..12]` を格納し、
/// TSV 直接入力時は `d = 0..=15` まで保持する）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SmdRecord {
    player: u64,
    opponent: u64,
    exact: i8,
    eval_d0: i8,
    kind: u8,
    depth_arg: u8,
    values: [i8; MAX_TRAIN_VALS],
}

impl SmdRecord {
    #[inline]
    fn to_bytes(self) -> [u8; SMD_REC_SIZE] {
        let mut b = [0u8; SMD_REC_SIZE];
        b[0..8].copy_from_slice(&self.player.to_le_bytes());
        b[8..16].copy_from_slice(&self.opponent.to_le_bytes());
        b[16] = self.exact as u8;
        b[17] = self.eval_d0 as u8;
        b[18] = self.kind;
        b[19] = self.depth_arg;
        for i in 0..SMD_ON_DISK_VALS {
            b[20 + i] = self.values[i] as u8;
        }
        b
    }

    #[inline]
    fn from_bytes(b: &[u8; SMD_REC_SIZE]) -> Self {
        let player = u64::from_le_bytes(b[0..8].try_into().unwrap());
        let opponent = u64::from_le_bytes(b[8..16].try_into().unwrap());
        let exact = b[16] as i8;
        let eval_d0 = b[17] as i8;
        let kind = b[18];
        let depth_arg = b[19];
        let mut values = [0i8; MAX_TRAIN_VALS];
        for i in 0..SMD_ON_DISK_VALS {
            values[i] = b[20 + i] as i8;
        }
        Self {
            player,
            opponent,
            exact,
            eval_d0,
            kind,
            depth_arg,
            values,
        }
    }
}

fn write_smd_header(w: &mut impl Write) -> io::Result<()> {
    w.write_all(SMD_MAGIC)
}

fn read_smd_file(path: &Path, out: &mut Vec<SmdRecord>) -> io::Result<usize> {
    let f = File::open(path)?;
    let len = f.metadata()?.len();
    if len < 4 || !(len - 4).is_multiple_of(SMD_REC_SIZE as u64) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid smd file size {len} for {}", path.display()),
        ));
    }
    let n = usize::try_from((len - 4) / SMD_REC_SIZE as u64).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("smd record count overflow in {}", path.display()),
        )
    })?;
    let mut r = BufReader::with_capacity(4 << 20, f);
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != SMD_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("bad SMD magic in {}", path.display()),
        ));
    }
    out.reserve(n);
    let mut buf = [0u8; SMD_REC_SIZE];
    for idx in 0..n {
        r.read_exact(&mut buf)?;
        let rec = SmdRecord::from_bytes(&buf);
        let board = Board::from_bits(rec.player, rec.opponent)
            .filter(|b| b.empty_count() <= 60)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "invalid board or empties > 60 at record {idx} in {}",
                        path.display()
                    ),
                )
            })?;
        let _ = board;
        if rec.kind == KIND_MID_FULL && usize::from(rec.depth_arg) >= SMD_ON_DISK_VALS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "midgame SMD record depth_arg={} exceeds on-disk limit {} at record {idx} in {}",
                    rec.depth_arg,
                    SMD_ON_DISK_VALS - 1,
                    path.display()
                ),
            ));
        }
        out.push(rec);
    }
    Ok(n)
}

/// `sm-datagen` の生成モード。
#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum DatagenMode {
    /// 終盤完全読みターゲット用（0-ply 評価＋`exact_shallow(e)` スコア＋完全読みラベル）。
    Exact,
    /// 中盤全幅ターゲット用（深さ `0..=max_depth` の全幅探索スコア群）。
    Mid,
}

/// `sm-datagen` サブコマンドの CLI 引数。
#[derive(Args, Debug)]
pub struct DatagenArgs {
    /// 生成モード（`exact` / `mid`）。
    #[arg(long, value_enum)]
    mode: DatagenMode,
    /// 評価に使う `.dpr2` モデルファイル。
    #[arg(short, long)]
    model: PathBuf,
    /// `phase_XX/<split>.rd` を含むデータセットディレクトリ。
    #[arg(long)]
    dataset: PathBuf,
    /// 読み込むデータセット分割名（既定 `train`）。
    #[arg(long, default_value = "train")]
    split: String,
    /// `.smd` シャードの出力先ディレクトリ。
    #[arg(long)]
    out_dir: PathBuf,
    /// 対象最小空きマス数（含む）。
    #[arg(long)]
    min_empties: u8,
    /// 対象最大空きマス数（含む）。
    #[arg(long)]
    max_empties: u8,
    /// 空きマス数あたりの抽出局面数。
    #[arg(long)]
    per_empty: usize,
    /// `.rd` 内の開始レコードオフセット（別シャードと重複しない分割用）。
    #[arg(long, default_value_t = 0)]
    offset: u64,
    /// `empties <= 20` にのみ追加するオフセット（`mid` モードで `exact` 用レコードを避ける用途）。
    #[arg(long, default_value_t = 0)]
    offset_le20: u64,
    /// `mid` モードでの最大探索深さ（全幅・MPC なし、上限 11）。
    #[arg(long, default_value_t = 10)]
    max_depth: u8,
    /// 並列ワーカー数。
    #[arg(short, long, default_value_t = 16)]
    threads: usize,
    /// ワーカー 1 スレッドあたりの置換表サイズ（MiB）。
    #[arg(long, default_value_t = 64)]
    tt_mib: usize,
    /// `.rd` のラベルを信頼せず、自エンジン（`Goal::Endgame`）で 100% 完全読みスコアを直接計算する。
    #[arg(long, default_value_t = false)]
    solve_exact: bool,
    /// 生成条件（モデル・データセット・オフセット・深さ等）が一致する既存 `.smd` シャードをスキップして再開する。
    #[arg(long, default_value_t = false)]
    resume: bool,
    /// 既存の `.smd` シャードが存在する場合に明示的に上書きを許可する。
    #[arg(long, default_value_t = false)]
    overwrite: bool,
}

fn sha256_file_hex(path: &Path) -> Result<String> {
    let mut f = BufReader::with_capacity(1 << 20, File::open(path)?);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

#[derive(Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
struct ShardProvenance {
    mode: String,
    empties: u8,
    split: String,
    offset: u64,
    per_empty: usize,
    depth_arg: u8,
    solve_exact: bool,
    model_sha256: String,
    records_sha256: String,
    #[serde(default)]
    output_sha256: String,
}

fn meta_path_for(smd_path: &Path) -> PathBuf {
    let mut os = smd_path.as_os_str().to_os_string();
    os.push(".meta");
    PathBuf::from(os)
}

fn sha256_boards_hex(boards: &[(Board, i8)]) -> String {
    let mut hasher = Sha256::new();
    for &(board, lbl) in boards {
        hasher.update(board.player_bits().to_le_bytes());
        hasher.update(board.opponent_bits().to_le_bytes());
        hasher.update([lbl as u8]);
    }
    format!("{:x}", hasher.finalize())
}

fn search_score(engine: &mut Engine, board: Board, goal: Goal) -> Result<i8> {
    let res = engine.search(board, &SearchRequest::new(goal).skip_pv_recovery())?;
    let score = res
        .score
        .ok_or_else(|| io::Error::other("engine returned no score during sm-datagen"))?;
    Ok(score.clamp(-64, 64) as i8)
}

/// `.rd` の生レコード区間 `[start, start + limit)` から合法手を持つ局面のみを抽出する。
/// オフセットと上限の両方を生レコード数基準に揃えることで、連続区間同士の重複を防ぐ。
fn read_rd_legal_boards(
    path: &Path,
    expected_empties: u8,
    start: u64,
    limit: usize,
) -> Result<Vec<(Board, i8)>> {
    let stones = 64u8
        .checked_sub(expected_empties)
        .ok_or_else(|| format!("invalid empties {expected_empties}"))?;
    let total = rd::count(path)?;
    let end = start.saturating_add(limit as u64).min(total);
    let mut cursor = start;
    let mut out = Vec::with_capacity(end.saturating_sub(start) as usize);
    while cursor < end {
        let rem = (end - cursor) as usize;
        let batch = rem.min(65_536);
        let recs = rd::read_slice(path, stones, cursor, batch)?;
        if recs.is_empty() {
            break;
        }
        cursor += recs.len() as u64;
        for rec in recs {
            if !rec.board.legal_moves().is_empty() {
                out.push((rec.board, rec.value));
            }
        }
    }
    Ok(out)
}

/// `sm-datagen` サブコマンドのエントリポイント。
pub fn run_datagen(args: DatagenArgs) -> Result<()> {
    if args.min_empties == 0 || args.min_empties > args.max_empties || args.max_empties > 60 {
        return Err(format!(
            "empties range {}..={} must be within 1..=60",
            args.min_empties, args.max_empties
        )
        .into());
    }
    if matches!(args.mode, DatagenMode::Mid) && args.max_depth > 11 {
        return Err(format!("mid --max-depth {} exceeds SMD1 limit 11", args.max_depth).into());
    }
    fs::create_dir_all(&args.out_dir)?;

    let t_all = Instant::now();
    let model_sha256 = sha256_file_hex(&args.model)?;
    let model = Model::from_file(&args.model)?;
    let threads = args.threads.max(1);
    println!(
        "Loaded model {} | mode={:?} empties={}..={} per_empty={} threads={} tt_mib={}",
        args.model.display(),
        args.mode,
        args.min_empties,
        args.max_empties,
        args.per_empty,
        threads,
        args.tt_mib
    );

    let mut total_written = 0usize;

    for empties in args.min_empties..=args.max_empties {
        let stones = 64 - empties;
        let out_name = match args.mode {
            DatagenMode::Exact => format!("ex_e{empties:02}.smd"),
            DatagenMode::Mid => format!("mid_e{empties:02}.smd"),
        };
        let out_path = args.out_dir.join(&out_name);
        let meta_path = args.out_dir.join(format!("{out_name}.meta"));
        let rd_path = rd::path(&args.dataset, stones, &args.split);
        let off = args.offset + if empties <= 20 { args.offset_le20 } else { 0 };
        let shallow_d = exact_shallow(empties);
        let deepest = args.max_depth.min(empties.saturating_sub(1));
        let depth_arg = match args.mode {
            DatagenMode::Exact => shallow_d,
            DatagenMode::Mid => deepest,
        };
        let t0 = Instant::now();
        let boards = read_rd_legal_boards(&rd_path, empties, off, args.per_empty)?;
        let n = boards.len();
        if n == 0 {
            return Err(format!(
                "no legal records for e={empties} in {} (offset={off}, per_empty={})",
                rd_path.display(),
                args.per_empty
            )
            .into());
        }
        let records_sha256 = sha256_boards_hex(&boards);
        let mut expected_meta = ShardProvenance {
            mode: match args.mode {
                DatagenMode::Exact => "exact",
                DatagenMode::Mid => "mid",
            }
            .to_owned(),
            empties,
            split: args.split.clone(),
            offset: off,
            per_empty: args.per_empty,
            depth_arg,
            solve_exact: args.solve_exact,
            model_sha256: model_sha256.clone(),
            records_sha256,
            output_sha256: String::new(),
        };

        if args.resume && out_path.exists() && meta_path.exists() {
            let sz = fs::metadata(&out_path)?.len();
            if sz == 4 + (n as u64) * (SMD_REC_SIZE as u64)
                && let Ok(saved) =
                    serde_json::from_str::<ShardProvenance>(&fs::read_to_string(&meta_path)?)
                && !saved.output_sha256.is_empty()
            {
                let mut check = ShardProvenance {
                    output_sha256: saved.output_sha256.clone(),
                    ..ShardProvenance {
                        mode: expected_meta.mode.clone(),
                        empties: expected_meta.empties,
                        split: expected_meta.split.clone(),
                        offset: expected_meta.offset,
                        per_empty: expected_meta.per_empty,
                        depth_arg: expected_meta.depth_arg,
                        solve_exact: expected_meta.solve_exact,
                        model_sha256: expected_meta.model_sha256.clone(),
                        records_sha256: expected_meta.records_sha256.clone(),
                        output_sha256: String::new(),
                    }
                };
                if saved == check && sha256_file_hex(&out_path)? == saved.output_sha256 {
                    check.output_sha256.clear();
                    println!("[e={empties:2}] resume verified {out_name} ({n} records)");
                    total_written += n;
                    continue;
                }
            }
        }

        if out_path.exists() && !args.overwrite {
            return Err(format!(
                "{} already exists (pass --resume to reuse a verified matching shard, \
                 --overwrite to replace it, or use a different --out-dir)",
                out_path.display()
            )
            .into());
        }

        // シャード全体から均等抽出した 40 局面を自エンジン完全読みと突き合わせ、選択読み混入ラベルを検出する。
        // （全件を厳密に再計算したい場合は `--solve-exact` を使用する）
        if !args.solve_exact && (matches!(args.mode, DatagenMode::Exact) || empties <= 20) {
            let mut verify_eng = Engine::new(model.clone(), EngineOptions::default().tt_mib(32))?;
            let check_n = n.min(40);
            let mut mismatches = 0usize;
            for k in 0..check_n {
                let idx = (k * n) / check_n;
                let (board, lbl) = boards[idx];
                let got = search_score(&mut verify_eng, board, Goal::Endgame)?;
                if got != lbl {
                    mismatches += 1;
                    if mismatches <= 3 {
                        eprintln!(
                            "EXACT MISMATCH e={empties} (idx={idx}): rd={lbl}, engine={got} ({:016x} {:016x})",
                            board.player_bits(),
                            board.opponent_bits()
                        );
                    }
                }
            }
            if mismatches > 0 {
                return Err(format!(
                    "{mismatches}/{check_n} exact label mismatches on {} (pass --solve-exact to recompute exact labels)",
                    rd_path.display()
                )
                .into());
            }
        }

        let chunk_size = match args.mode {
            DatagenMode::Exact => {
                if args.solve_exact {
                    64usize
                } else if shallow_d >= 6 {
                    256usize
                } else {
                    4096usize
                }
            }
            DatagenMode::Mid => 256usize,
        };
        let n_chunks = n.div_ceil(chunk_size);
        let next_chunk = AtomicUsize::new(0);
        let done_pos = AtomicUsize::new(0);
        let chunk_slots: Mutex<Vec<Option<Vec<SmdRecord>>>> = Mutex::new(vec![None; n_chunks]);
        let failure: Mutex<Option<String>> = Mutex::new(None);
        let solve_exact = args.solve_exact;
        let mode = args.mode;
        let tt_mib = args.tt_mib;

        std::thread::scope(|s| {
            for _ in 0..threads {
                let boards_ref = &boards;
                let model_ref = &model;
                let next_chunk_ref = &next_chunk;
                let done_pos_ref = &done_pos;
                let chunk_slots_ref = &chunk_slots;
                let failure_ref = &failure;

                s.spawn(move || {
                    let mut engine = match Engine::new(
                        model_ref.clone(),
                        EngineOptions::default().tt_mib(tt_mib),
                    ) {
                        Ok(e) => e,
                        Err(e) => {
                            let mut f = failure_ref.lock().unwrap();
                            if f.is_none() {
                                *f = Some(e.to_string());
                            }
                            return;
                        }
                    };

                    loop {
                        if failure_ref.lock().unwrap().is_some() {
                            break;
                        }
                        let cid = next_chunk_ref.fetch_add(1, Ordering::Relaxed);
                        if cid >= n_chunks {
                            break;
                        }
                        let lo = cid * chunk_size;
                        let hi = (lo + chunk_size).min(n);
                        let mut chunk_out = Vec::with_capacity(hi - lo);

                        for &(board, lbl) in &boards_ref[lo..hi] {
                            let rec = match mode {
                                DatagenMode::Exact => {
                                    let d0 = match search_score(&mut engine, board, Goal::Depth(0))
                                    {
                                        Ok(v) => v,
                                        Err(e) => {
                                            *failure_ref.lock().unwrap() = Some(e.to_string());
                                            return;
                                        }
                                    };
                                    let sh = match search_score(
                                        &mut engine,
                                        board,
                                        Goal::Depth(shallow_d),
                                    ) {
                                        Ok(v) => v,
                                        Err(e) => {
                                            *failure_ref.lock().unwrap() = Some(e.to_string());
                                            return;
                                        }
                                    };
                                    let exact_lbl = if solve_exact {
                                        match search_score(&mut engine, board, Goal::Endgame) {
                                            Ok(v) => v,
                                            Err(e) => {
                                                *failure_ref.lock().unwrap() = Some(e.to_string());
                                                return;
                                            }
                                        }
                                    } else {
                                        lbl
                                    };
                                    let mut values = [0i8; MAX_TRAIN_VALS];
                                    values[0] = sh;
                                    SmdRecord {
                                        player: board.player_bits(),
                                        opponent: board.opponent_bits(),
                                        exact: exact_lbl,
                                        eval_d0: d0,
                                        kind: KIND_EXACT_ONLY,
                                        depth_arg: shallow_d,
                                        values,
                                    }
                                }
                                DatagenMode::Mid => {
                                    let mut values = [0i8; MAX_TRAIN_VALS];
                                    for d in 0..=deepest {
                                        match search_score(&mut engine, board, Goal::Depth(d)) {
                                            Ok(v) => values[usize::from(d)] = v,
                                            Err(e) => {
                                                *failure_ref.lock().unwrap() = Some(e.to_string());
                                                return;
                                            }
                                        }
                                    }
                                    let exact_lbl = if solve_exact {
                                        match search_score(&mut engine, board, Goal::Endgame) {
                                            Ok(v) => v,
                                            Err(e) => {
                                                *failure_ref.lock().unwrap() = Some(e.to_string());
                                                return;
                                            }
                                        }
                                    } else if empties <= 20 {
                                        lbl
                                    } else {
                                        EXACT_NONE
                                    };
                                    SmdRecord {
                                        player: board.player_bits(),
                                        opponent: board.opponent_bits(),
                                        exact: exact_lbl,
                                        eval_d0: values[0],
                                        kind: KIND_MID_FULL,
                                        depth_arg: deepest,
                                        values,
                                    }
                                }
                            };
                            chunk_out.push(rec);
                        }

                        chunk_slots_ref.lock().unwrap()[cid] = Some(chunk_out);
                        let done = done_pos_ref.fetch_add(hi - lo, Ordering::Relaxed) + (hi - lo);
                        let prog_step = if solve_exact { 10_000 } else { 100_000 };
                        if (matches!(mode, DatagenMode::Mid) || shallow_d >= 4 || solve_exact)
                            && (done % prog_step < chunk_size || done == n)
                        {
                            let dt = t0.elapsed().as_secs_f64();
                            println!(
                                "  [e={empties:2}] {done}/{n} ({:.1}%) {:.0} pos/s [{:.1}s]",
                                100.0 * done as f64 / n as f64,
                                done as f64 / dt.max(0.001),
                                dt
                            );
                        }
                    }
                });
            }
        });

        if let Some(err) = failure.into_inner().unwrap() {
            return Err(err.into());
        }

        let tmp_path = args.out_dir.join(format!("{out_name}.tmp"));
        {
            let mut w = BufWriter::with_capacity(4 << 20, File::create(&tmp_path)?);
            write_smd_header(&mut w)?;
            let slots = chunk_slots.into_inner().unwrap();
            for slot in slots {
                let chunk = slot.ok_or("missing sm-datagen chunk")?;
                for rec in chunk {
                    w.write_all(&rec.to_bytes())?;
                }
            }
            w.flush()?;
        }
        // 先に旧メタ情報を無効化してからシャードを差し替え、出力ダイジェスト付きの新メタを書き出す。
        if meta_path.exists() {
            fs::remove_file(&meta_path)?;
        }
        expected_meta.output_sha256 = sha256_file_hex(&tmp_path)?;
        fs::rename(&tmp_path, &out_path)?;
        let tmp_meta = args.out_dir.join(format!("{out_name}.meta.tmp"));
        fs::write(&tmp_meta, serde_json::to_string(&expected_meta)?)?;
        fs::rename(&tmp_meta, &meta_path)?;

        let dt = t0.elapsed().as_secs_f64();
        println!(
            "[e={empties:2}] DONE {out_name}: {n} records in {dt:.1}s ({:.0} pos/s) | total_elapsed={:.1}s",
            n as f64 / dt.max(0.001),
            t_all.elapsed().as_secs_f64()
        );
        total_written += n;
    }

    println!(
        "ALL DONE: {total_written} records in {:.1}s",
        t_all.elapsed().as_secs_f64()
    );
    Ok(())
}

// =========================================================================
// SM1 Trainer (`sm-train`)
// =========================================================================

/// `SM1` 入力特徴セットの種別（エンジン `SigmaMultModel` の `feature_set` ID と 1 対 1 対応）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum FeatureSet {
    /// 空きマス＋双方の合法手数（＋任意の静的 `|eval|`）。
    Globals,
    /// globals + 8 マス 4 ライン（p0/9, p1/9, p2, p3）。
    Lines8,
    /// globals + 8 マス 4 ライン + p8/3 + p5。
    Lines8C9,
    /// globals + 8 マス 4 ライン + p8（角三角10）+ p11（4隅10）。
    YmatiounNative,
    /// 推奨既定: globals + p0(辺+2X) + p1(2行目+2隅) + p2(3行目) + p3(4行目) + p8(角三角) + p11(4隅)。
    Core6,
    /// globals + 全 14 評価パターン。
    All14,
}

/// `SM1` 出力ヘッドの構成（エンジン `SigmaMultModel` の `head_mode` ID と 1 対 1 対応）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum HeadMode {
    /// 中盤・終盤共有の単一ヘッド（1 ヘッド）。
    Unified1,
    /// 浅探索の偶奇で分けた 2 ヘッド（中盤・終盤共有）。
    UnifiedParity,
    /// 中盤 1 ヘッド＋終盤 1 ヘッド（2 ヘッド）。
    Shared1,
    /// 中盤偶奇 2 ヘッド＋終盤偶奇 2 ヘッド（4 ヘッド）。
    Parity,
    /// 推奨既定: 中盤 `d=4..=10`（7 ヘッド、`d>10` は偶奇折返し）＋終盤偶奇 2 ヘッド（9 ヘッド）。
    PerDepth,
    /// `per-depth` の各ヘッドを空きマス数 3 段階に分けた 27 ヘッド
    /// （中盤 `e<=25` / `26..=38` / `e>=39`、終盤 `e<=14` / `15..=17` / `e>=18`）。
    PerDepthPhase,
}

/// `sm-train` サブコマンドの CLI 引数。
#[derive(Args, Debug)]
pub struct TrainArgs {
    /// 学習用 `positions.tsv`（`--smd` 指定時は省略可）。
    #[arg(long)]
    train: Option<PathBuf>,
    /// 学習用 `.smd` ファイルまたはディレクトリ（複数回指定可）。
    #[arg(long)]
    smd: Vec<PathBuf>,
    /// ホールドアウト検証兼 σ 再較正用 `positions.tsv`（`mpc` サブコマンドの出力）。
    #[arg(long)]
    valid: PathBuf,
    /// ベース MPC の `rules.json`（`slope` / `intercept` / `deviation` の参照元）。
    #[arg(long)]
    rules: PathBuf,
    /// 特徴セット（既定 `core6`）。
    #[arg(long, value_enum, default_value = "core6")]
    features: FeatureSet,
    /// 出力ヘッド構成（既定 `per-depth`）。
    #[arg(long, value_enum, default_value = "per-depth")]
    heads: HeadMode,
    /// 静的評価 `|eval|` バケット特徴を除外する。
    #[arg(long, default_value_t = false)]
    no_eval: bool,
    /// パターン状態の最小出現回数（未満の状態は重み 0 に固定）。
    #[arg(long, default_value_t = 30)]
    min_count: u32,
    /// 学習エポック数（既定 12）。
    #[arg(long, default_value_t = 12)]
    epochs: usize,
    /// ミニバッチサイズ（既定 4096）。
    #[arg(long, default_value_t = 4096)]
    batch_size: usize,
    /// 初期学習率（コサイン減衰、既定 0.02）。
    #[arg(long, default_value_t = 0.02)]
    lr: f32,
    /// 埋め込み重みの L2 正則化係数（既定 3e-4）。
    #[arg(long, default_value_t = 3e-4)]
    l2: f32,
    /// 終盤完全読みターゲットの損失重み（既定 2.0）。
    #[arg(long, default_value_t = 2.0)]
    exact_weight: f32,
    /// 並列勾配計算スレッド数。
    #[arg(short, long, default_value_t = 16)]
    threads: usize,
    /// 出力 `.sm1` バイナリファイルパス。
    #[arg(short, long)]
    out: Option<PathBuf>,
    /// 既存の `.sm1` ファイルを `--valid`＋`--rules` 上で評価して終了する。
    #[arg(long)]
    eval_sm1: Option<PathBuf>,
    /// `.meta` サイドカーを持たない旧来 `.smd` シャードの読み込みを明示的に許可する。
    #[arg(long, default_value_t = false)]
    allow_unverified_smd: bool,
    /// 乱数シード。
    #[arg(long, default_value_t = 13)]
    seed: u64,
    /// 実験用: ReLU とヘッドの間に 16 → 16 の全結合層（ReLU 付き）を置く（`.sm1` には `SL2` ブロックとして書き出す）。
    #[arg(long, default_value_t = false)]
    head2: bool,
    /// 実験用: `--head2` の全結合層だけ学習率を `lr` の何倍にするか。
    #[arg(long, default_value_t = 1.0)]
    head2_lr_scale: f32,
}

struct RuleTable {
    map: HashMap<(bool, u8, u8), Rule>,
    model_sha256: Option<String>,
}

impl RuleTable {
    fn load(path: &Path) -> Result<Self> {
        let cal: Calibration = serde_json::from_slice(&fs::read(path)?)?;
        let expected: Vec<u8> = ProbCutSigmas::STAGES.iter().map(|s| s.percent()).collect();
        if cal.stages != expected {
            return Err(format!(
                "{}: stages {:?} do not match engine stages {:?}",
                path.display(),
                cal.stages,
                expected
            )
            .into());
        }
        let mut map = HashMap::with_capacity(cal.rules.len());
        for r in cal.rules {
            map.insert((r.exact, r.depth, r.empties), r);
        }
        Ok(Self {
            map,
            model_sha256: cal.model_sha256,
        })
    }

    fn get(&self, exact: bool, depth: u8, empties: u8) -> Option<Rule> {
        self.map.get(&(exact, depth, empties)).copied()
    }
}

fn reverse_base3(mut v: usize, digits: usize) -> usize {
    let mut out = 0usize;
    for _ in 0..digits {
        out = out * 3 + (v % 3);
        v /= 3;
    }
    out
}

struct FeatureSpec {
    set: FeatureSet,
    use_eval: bool,
    patterns: Vec<(usize, usize, usize)>,
    pat_offsets: Vec<usize>,
    lin_offs: [u32; 14],
    mirror_map: Vec<usize>,
    total_rows: usize,
}

impl FeatureSpec {
    fn new(set: FeatureSet, use_eval: bool) -> Self {
        let sizes = pattern_table_sizes();
        let mut lin_offs = [0usize; 14];
        let mut acc = 0usize;
        for p in 0..14 {
            lin_offs[p] = acc;
            acc += sizes[p];
        }
        let engine_mirror = mirror_weights();

        let patterns: Vec<(usize, usize, usize)> = match set {
            FeatureSet::Globals => vec![],
            FeatureSet::Lines8 => vec![(0, 9, 6561), (1, 9, 6561), (2, 1, 6561), (3, 1, 6561)],
            FeatureSet::Lines8C9 => vec![
                (0, 9, 6561),
                (1, 9, 6561),
                (2, 1, 6561),
                (3, 1, 6561),
                (8, 3, 19683),
                (5, 1, 19683),
            ],
            FeatureSet::YmatiounNative => vec![
                (0, 9, 6561),
                (1, 9, 6561),
                (2, 1, 6561),
                (3, 1, 6561),
                (8, 1, 59049),
                (11, 1, 59049),
            ],
            FeatureSet::Core6 => vec![
                (0, 1, 59049),
                (1, 1, 59049),
                (2, 1, 6561),
                (3, 1, 6561),
                (8, 1, 59049),
                (11, 1, 59049),
            ],
            FeatureSet::All14 => (0..14).map(|p| (p, 1, sizes[p])).collect(),
        };

        let mut pat_offsets = Vec::with_capacity(patterns.len());
        let mut total_rows = GLOBALS_ROWS;
        for &(_, _, sz) in &patterns {
            pat_offsets.push(total_rows);
            total_rows += sz;
        }

        let mut mirror_map: Vec<usize> = (0..total_rows).collect();
        for (slot, &(p, div, sz)) in patterns.iter().enumerate() {
            let off = pat_offsets[slot];
            if div == 1 {
                let lo = lin_offs[p];
                for s in 0..sz {
                    let m = (engine_mirror[lo + s] as usize) - lo;
                    mirror_map[off + s] = off + m.min(s);
                }
            } else if div == 9 && (p == 0 || p == 1) {
                for s in 0..sz {
                    let m = reverse_base3(s, 8);
                    mirror_map[off + s] = off + m.min(s);
                }
            }
        }

        let mut lin_offs_u32 = [0u32; 14];
        for p in 0..14 {
            lin_offs_u32[p] = lin_offs[p] as u32;
        }
        Self {
            set,
            use_eval,
            patterns,
            pat_offsets,
            lin_offs: lin_offs_u32,
            mirror_map,
            total_rows,
        }
    }

    fn extract(&self, board: &Board, eval_d0: i32, use_mirror: bool, out: &mut Vec<u32>) {
        out.clear();
        let emp = usize::from(board.empty_count()).min(60);
        let mob1 = board.legal_moves().len().min(21);
        let opp_board = Board::from_bits(board.opponent_bits(), board.player_bits()).unwrap();
        let mob2 = opp_board.legal_moves().len().min(21);
        out.push((OFF_EMPTIES + emp) as u32);
        out.push((OFF_MOB1 + mob1) as u32);
        out.push((OFF_MOB2 + mob2) as u32);
        if self.use_eval {
            let eb = (eval_d0.unsigned_abs() as usize).min(63) / 2;
            out.push((OFF_EVAL + eb) as u32);
        }
        if !self.patterns.is_empty() {
            let feat = Features::of(board);
            for (slot, &(p, div, _)) in self.patterns.iter().enumerate() {
                let off = self.pat_offsets[slot];
                let lo = self.lin_offs[p];
                for r in 0..4 {
                    let raw = (feat.patterns[p * 4 + r] - lo) as usize;
                    let idx = off + raw / div;
                    let mapped = if use_mirror {
                        self.mirror_map[idx]
                    } else {
                        idx
                    };
                    out.push(mapped as u32);
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Target {
    head: u8,
    exact: bool,
    depth: u8,
    empties: u8,
    u: f32,
}

struct SamplePos {
    board: Board,
    eval_d0: i32,
    feats: Vec<u32>,
    targets: Vec<Target>,
}

fn head_count(mode: HeadMode) -> usize {
    deft_reversi_engine::sigma_mult_head_count(head_mode_id(mode)).expect("known head mode")
}

/// エンジンと同じ規則でヘッド番号を求めます（`depth` は中盤なら深い探索の深さ、終盤なら空きマス数）。
fn head_index(mode: HeadMode, exact: bool, depth: u8, shallow: u8, empties: u8) -> u8 {
    deft_reversi_engine::sigma_mult_head_index(head_mode_id(mode), exact, depth, shallow, empties)
        as u8
}

fn read_tsv_model_sha256(path: &Path) -> Result<Option<String>> {
    let reader = BufReader::new(File::open(path)?);
    for line in reader.lines() {
        let line = line?;
        if let Some(rest) = line.strip_prefix('#') {
            for tok in rest.split_whitespace() {
                if let Some(sha) = tok.strip_prefix("model_sha256=")
                    && !sha.is_empty()
                {
                    return Ok(Some(sha.to_owned()));
                }
            }
        } else if !line.is_empty() {
            break;
        }
    }
    Ok(None)
}

fn load_positions(
    path: &Path,
    rules: &RuleTable,
    spec: &FeatureSpec,
    head_mode: HeadMode,
    use_mirror: bool,
) -> Result<Vec<SamplePos>> {
    let mut reader = BufReader::new(File::open(path)?);
    let mut out = Vec::new();
    let mut feat_buf = Vec::with_capacity(64);
    let mut raw_line = String::new();
    let mut line_no = 0usize;
    loop {
        raw_line.clear();
        if reader.read_line(&mut raw_line)? == 0 {
            break;
        }
        line_no += 1;
        // `mpc` と同様、末尾改行の無い中断途中行は未コミット行として無視する。
        if !raw_line.ends_with('\n') {
            break;
        }
        let line = raw_line.trim_end_matches(['\r', '\n']);
        if line.starts_with('#') || line.starts_with("empties") || line.is_empty() {
            continue;
        }
        let mut it = line.split('\t');
        let parse_err = |field| format!("{}:{line_no}: missing {field}", path.display());
        let empties: u8 = it.next().ok_or_else(|| parse_err("empties"))?.parse()?;
        let _idx = it.next().ok_or_else(|| parse_err("index"))?;
        let player = u64::from_str_radix(it.next().ok_or_else(|| parse_err("player"))?, 16)?;
        let opponent = u64::from_str_radix(it.next().ok_or_else(|| parse_err("opponent"))?, 16)?;
        let exact_str = it.next().ok_or_else(|| parse_err("exact"))?;
        let vals_str = it.next().ok_or_else(|| parse_err("values"))?;
        let Some(board) = Board::from_bits(player, opponent) else {
            continue;
        };
        let vals: Vec<i32> = vals_str
            .split(',')
            .map(str::parse::<i32>)
            .collect::<std::result::Result<_, _>>()?;
        if vals.is_empty() {
            continue;
        }

        let mut targets = Vec::with_capacity(vals.len());
        for d in 4..vals.len() {
            let depth = d as u8;
            if let Some(rule) = rules.get(false, depth, empties)
                && rule.deviation > 1e-6
            {
                let s = rule.shallow_depth;
                if usize::from(s) >= vals.len() {
                    continue;
                }
                let pred = rule.slope * f64::from(vals[usize::from(s)]) + rule.intercept;
                let u = ((f64::from(vals[d]) - pred) / rule.deviation) as f32;
                targets.push(Target {
                    head: head_index(head_mode, false, depth, s, empties),
                    exact: false,
                    depth,
                    empties,
                    u,
                });
            }
        }
        if exact_str != "-" && !exact_str.is_empty() {
            let exact_val: i32 = exact_str.parse()?;
            if let Some(rule) = rules.get(true, empties, empties)
                && rule.deviation > 1e-6
            {
                let s = rule.shallow_depth;
                if usize::from(s) < vals.len() {
                    let pred = rule.slope * f64::from(vals[usize::from(s)]) + rule.intercept;
                    let u = ((f64::from(exact_val) - pred) / rule.deviation) as f32;
                    targets.push(Target {
                        head: head_index(head_mode, true, empties, s, empties),
                        exact: true,
                        depth: empties,
                        empties,
                        u,
                    });
                }
            }
        }
        if targets.is_empty() {
            continue;
        }
        spec.extract(&board, vals[0], use_mirror, &mut feat_buf);
        out.push(SamplePos {
            board,
            eval_d0: vals[0],
            feats: feat_buf.clone(),
            targets,
        });
    }
    Ok(out)
}

/// 実験用: ReLU の後に置く 16 → 16 の全結合層（ReLU 付き）。
#[derive(Clone)]
struct Layer2 {
    v: [[f32; HIDDEN]; HIDDEN],
    c: [f32; HIDDEN],
}

impl Layer2 {
    /// 単位行列で初期化する（学習開始時は 1 層の SM1 と同じ出力になる）。
    fn identity(rng: &mut StdRng) -> Self {
        let mut v = [[0.0f32; HIDDEN]; HIDDEN];
        for (j, row) in v.iter_mut().enumerate() {
            for (k, x) in row.iter_mut().enumerate() {
                *x = if j == k { 1.0 } else { 0.0 } + rng.gen_range(-0.01f32..0.01f32);
            }
        }
        Self {
            v,
            c: [0.0; HIDDEN],
        }
    }

    /// `(z, z の ReLU 前)` を返す。
    #[inline]
    fn forward(&self, h: &[f32; HIDDEN]) -> ([f32; HIDDEN], [f32; HIDDEN]) {
        let mut pre = self.c;
        for (j, row) in self.v.iter().enumerate() {
            for k in 0..HIDDEN {
                pre[j] += row[k] * h[k];
            }
        }
        let mut z = [0.0f32; HIDDEN];
        for j in 0..HIDDEN {
            z[j] = pre[j].max(0.0);
        }
        (z, pre)
    }
}

struct ModelParams {
    emb: Vec<[f32; HIDDEN]>,
    head_w: Vec<[f32; HIDDEN]>,
    active_mask: Vec<bool>,
    layer2: Option<Layer2>,
}

impl ModelParams {
    fn new(total_rows: usize, n_heads: usize, seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut emb = vec![[0.0f32; HIDDEN]; total_rows];
        for row in &mut emb {
            for v in row.iter_mut() {
                *v = rng.gen_range(-0.02f32..0.02f32);
            }
        }
        let mut head_w = vec![[0.0f32; HIDDEN]; n_heads];
        for row in &mut head_w {
            for v in row.iter_mut() {
                *v = rng.gen_range(-0.02f32..0.02f32);
            }
        }
        Self {
            emb,
            head_w,
            active_mask: vec![true; total_rows],
            layer2: None,
        }
    }

    #[inline]
    fn forward_hidden(&self, feats: &[u32]) -> [f32; HIDDEN] {
        let mut h = [0.0f32; HIDDEN];
        for &idx in feats {
            let i = idx as usize;
            if self.active_mask[i] {
                let row = &self.emb[i];
                for k in 0..HIDDEN {
                    h[k] += row[k];
                }
            }
        }
        for v in &mut h {
            if *v < 0.0 {
                *v = 0.0;
            }
        }
        h
    }

    #[inline]
    fn predict_mult(&self, h: &[f32; HIDDEN], head: usize) -> f32 {
        let z;
        let h = if let Some(l2) = &self.layer2 {
            z = l2.forward(h).0;
            &z
        } else {
            h
        };
        let w = &self.head_w[head];
        let mut s = 0.0f32;
        for k in 0..HIDDEN {
            s += h[k] * w[k];
        }
        (1.0 + s).clamp(MIN_MULT, MAX_MULT)
    }

    /// エンジン推論（`SigmaMultModel` の `i16` 飽和加算・ReLU・前除算ヘッド内積）と
    /// 完全に同一の演算で倍率を算出する。
    fn quantize_eval(&self, feats: &[u32], head: usize) -> f32 {
        let mut acc = [0i16; HIDDEN];
        for &idx in feats {
            let i = idx as usize;
            if self.active_mask[i] {
                let row = &self.emb[i];
                for k in 0..HIDDEN {
                    let q = (row[k] * SCALE_I16).round().clamp(-32767.0, 32767.0) as i16;
                    acc[k] = acc[k].saturating_add(q);
                }
            }
        }
        if self.layer2.is_some() {
            let mut r = [0.0f32; HIDDEN];
            for k in 0..HIDDEN {
                r[k] = f32::from(acc[k].max(0)) / SCALE_I16;
            }
            return self.predict_mult(&r, head);
        }
        let w = &self.head_w[head];
        let mut s = 0.0f32;
        for k in 0..HIDDEN {
            let r = f32::from(acc[k].max(0));
            s += r * (w[k] / SCALE_I16);
        }
        (1.0 + s).clamp(MIN_MULT, MAX_MULT)
    }
}

fn quantile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 1.0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * p).clamp(0.0, (sorted.len() - 1) as f64);
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

struct EvalStats {
    n: usize,
    base_nll: f64,
    model_nll: f64,
    quant_nll: f64,
    min_mult: f64,
    max_mult: f64,
    p10_mult: f64,
    p50_mult: f64,
    p90_mult: f64,
    base_q: [f64; 5],
    model_q: [f64; 5],
    quant_q: [f64; 5],
    width_ratio: [f64; 5],
}

fn eval_slice(
    data: &[SamplePos],
    params: &ModelParams,
    filter: impl Fn(&SamplePos, &Target) -> bool,
) -> EvalStats {
    let mut base_nll = 0.0f64;
    let mut model_nll = 0.0f64;
    let mut quant_nll = 0.0f64;
    let mut base_abs = Vec::new();
    let mut model_abs = Vec::new();
    let mut quant_abs = Vec::new();
    let mut mults = Vec::new();
    for pos in data {
        let h = params.forward_hidden(&pos.feats);
        for t in &pos.targets {
            if !filter(pos, t) {
                continue;
            }
            let u = f64::from(t.u);
            let u2 = u * u;
            let m = f64::from(params.predict_mult(&h, t.head as usize));
            let mq = f64::from(params.quantize_eval(&pos.feats, t.head as usize));
            base_nll += 0.5 * u2;
            model_nll += m.ln() + 0.5 * u2 / (m * m);
            quant_nll += mq.ln() + 0.5 * u2 / (mq * mq);
            base_abs.push(u.abs());
            model_abs.push(u.abs() / m);
            quant_abs.push(u.abs() / mq);
            mults.push(m);
        }
    }
    let n = mults.len().max(1);
    base_abs.sort_by(f64::total_cmp);
    model_abs.sort_by(f64::total_cmp);
    quant_abs.sort_by(f64::total_cmp);
    mults.sort_by(f64::total_cmp);
    let mean_mult = mults.iter().sum::<f64>() / n as f64;
    let probs = ProbCutSigmas::STAGES.map(|s| f64::from(s.percent()) / 100.0);
    let mut base_q = [0.0; 5];
    let mut model_q = [0.0; 5];
    let mut quant_q = [0.0; 5];
    let mut width_ratio = [0.0; 5];
    for i in 0..5 {
        base_q[i] = quantile(&base_abs, probs[i]);
        model_q[i] = quantile(&model_abs, probs[i]);
        quant_q[i] = quantile(&quant_abs, probs[i]);
        width_ratio[i] = if base_q[i] > 1e-9 {
            mean_mult * model_q[i] / base_q[i]
        } else {
            1.0
        };
    }
    EvalStats {
        n: mults.len(),
        base_nll: base_nll / n as f64,
        model_nll: model_nll / n as f64,
        quant_nll: quant_nll / n as f64,
        min_mult: *mults.first().unwrap_or(&1.0),
        max_mult: *mults.last().unwrap_or(&1.0),
        p10_mult: quantile(&mults, 0.10),
        p50_mult: quantile(&mults, 0.50),
        p90_mult: quantile(&mults, 0.90),
        base_q,
        model_q,
        quant_q,
        width_ratio,
    }
}

fn print_eval(label: &str, s: &EvalStats) {
    if s.n == 0 {
        return;
    }
    println!(
        "  {label:<18} N={:<7} NLL: {:.4} -> {:.4} (d={:+.4}, q={:.4}) | mult: med={:.2} [p10={:.2}, p90={:.2}, rng={:.2}..{:.2}]",
        s.n,
        s.base_nll,
        s.model_nll,
        s.model_nll - s.base_nll,
        s.quant_nll,
        s.p50_mult,
        s.p10_mult,
        s.p90_mult,
        s.min_mult,
        s.max_mult,
    );
    println!(
        "    width@83/85/95/98/99: {:.3} / {:.3} / {:.3} / {:.3} / {:.3} | q95: {:.2}->{:.2} q98: {:.2}->{:.2} q99: {:.2}->{:.2}",
        s.width_ratio[0],
        s.width_ratio[1],
        s.width_ratio[2],
        s.width_ratio[3],
        s.width_ratio[4],
        s.base_q[2],
        s.model_q[2],
        s.base_q[3],
        s.model_q[3],
        s.base_q[4],
        s.model_q[4],
    );
}

fn feature_set_id(set: FeatureSet) -> u8 {
    match set {
        FeatureSet::Globals => 0,
        FeatureSet::Lines8 => 1,
        FeatureSet::Lines8C9 => 2,
        FeatureSet::YmatiounNative => 3,
        FeatureSet::Core6 => 4,
        FeatureSet::All14 => 5,
    }
}

fn head_mode_id(mode: HeadMode) -> u8 {
    match mode {
        HeadMode::Shared1 => 0,
        HeadMode::Parity => 1,
        HeadMode::PerDepth => 2,
        HeadMode::Unified1 => 3,
        HeadMode::UnifiedParity => 4,
        HeadMode::PerDepthPhase => 5,
    }
}

fn save_sm1_binary(
    path: &Path,
    spec: &FeatureSpec,
    head_mode: HeadMode,
    params: &ModelParams,
    sigmas_mid: [f64; 5],
    sigmas_ex: [f64; 5],
) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let tmp_path = path.with_extension("sm1.tmp");
    {
        let mut w = BufWriter::new(File::create(&tmp_path)?);
        w.write_all(b"SM1\0")?;
        let fset_id = feature_set_id(spec.set);
        let hmode_id = head_mode_id(head_mode);
        w.write_all(&[fset_id, hmode_id, u8::from(spec.use_eval), HIDDEN as u8])?;
        w.write_all(&(params.head_w.len() as u32).to_le_bytes())?;
        w.write_all(&(spec.total_rows as u32).to_le_bytes())?;
        for &s in &sigmas_mid {
            w.write_all(&s.to_le_bytes())?;
        }
        for &s in &sigmas_ex {
            w.write_all(&s.to_le_bytes())?;
        }

        let mut max_abs = 0i32;
        for row_idx in 0..spec.total_rows {
            let src = spec.mirror_map[row_idx];
            let vals = if params.active_mask[src] {
                params.emb[src]
            } else {
                [0.0; HIDDEN]
            };
            for &val in &vals {
                let q = (val * SCALE_I16).round().clamp(-32767.0, 32767.0) as i16;
                max_abs = max_abs.max(i32::from(q).abs());
                w.write_all(&q.to_le_bytes())?;
            }
        }
        for hw in &params.head_w {
            for &v in hw {
                let scaled = v / SCALE_I16;
                w.write_all(&scaled.to_le_bytes())?;
            }
        }
        if let Some(l2) = &params.layer2 {
            // 実験用の 2 層目（エンジンの `SL2\0` 拡張ブロック）。入力は `acc / 512`。
            w.write_all(b"SL2\0")?;
            for v in l2.v.iter().flatten().chain(&l2.c) {
                w.write_all(&v.to_le_bytes())?;
            }
        }
        w.flush()?;
        drop(w);

        // 出力先を上書きする前に、一時ファイルをエンジン側パーサ・バリデータで検証する。
        let loaded = match SigmaMultModel::from_file(&tmp_path) {
            Ok(m) if m.is_valid() && m.has_default_runtime_config() => m,
            Ok(_) => {
                let _ = fs::remove_file(&tmp_path);
                return Err(
                    format!("saved SM1 failed engine validation: {}", path.display()).into(),
                );
            }
            Err(e) => {
                let _ = fs::remove_file(&tmp_path);
                return Err(e.into());
            }
        };
        let _ = loaded;
        fs::rename(&tmp_path, path)?;

        println!(
            "saved {} ({} rows, {} heads, max_abs_i16={}, headroom={:.1}x)",
            path.display(),
            spec.total_rows,
            params.head_w.len(),
            max_abs,
            32767.0 / max_abs.max(1) as f32
        );
    }
    Ok(())
}

fn load_sm1_for_eval(
    path: &Path,
    spec: &FeatureSpec,
    head_mode: HeadMode,
    n_heads: usize,
) -> Result<ModelParams> {
    // エンジン本体のパーサ・バリデータ（σ の正値性・有限性・重み上限等）を先に通す。
    let engine_sm = SigmaMultModel::from_file(path)?;
    if !engine_sm.is_valid() || !engine_sm.has_default_runtime_config() {
        return Err(format!("SM1 failed engine validation: {}", path.display()).into());
    }
    let raw = fs::read(path)?;
    if raw.len() < 96 || &raw[0..4] != b"SM1\0" {
        return Err(format!("invalid SM1 header in {}", path.display()).into());
    }
    let fset_f = raw[4];
    let hmode_f = raw[5];
    let use_eval_f = raw[6];
    let hidden_f = raw[7];
    let exp_fset = feature_set_id(spec.set);
    let exp_hmode = head_mode_id(head_mode);
    let exp_eval = u8::from(spec.use_eval);
    if fset_f != exp_fset
        || hmode_f != exp_hmode
        || use_eval_f != exp_eval
        || usize::from(hidden_f) != HIDDEN
    {
        return Err(format!(
            "{}: config mismatch (file feature_set={fset_f}, head_mode={hmode_f}, use_eval={use_eval_f}, hidden={hidden_f}; \
             CLI expects feature_set={exp_fset}, head_mode={exp_hmode}, use_eval={exp_eval}, hidden={HIDDEN})",
            path.display()
        )
        .into());
    }
    let n_heads_f = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
    let total_rows_f = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
    if n_heads_f != n_heads || total_rows_f != spec.total_rows {
        return Err(format!(
            "{}: shape mismatch (file heads={n_heads_f}, rows={total_rows_f}; expected heads={n_heads}, rows={})",
            path.display(),
            spec.total_rows
        )
        .into());
    }
    let expected_len = 96 + total_rows_f * HIDDEN * 2 + n_heads_f * HIDDEN * 4;
    let layer2_len = 4 + (HIDDEN * HIDDEN + HIDDEN) * 4;
    let has_layer2 =
        raw.len() == expected_len + layer2_len && &raw[expected_len..expected_len + 4] == b"SL2\0";
    if raw.len() != expected_len && !has_layer2 {
        return Err(format!(
            "{}: byte length {} != expected {expected_len}",
            path.display(),
            raw.len()
        )
        .into());
    }
    let mut params = ModelParams::new(spec.total_rows, n_heads, 0);
    let mut off = 96usize;
    for row in 0..spec.total_rows {
        for k in 0..HIDDEN {
            let q = i16::from_le_bytes([raw[off], raw[off + 1]]);
            params.emb[row][k] = f32::from(q) / SCALE_I16;
            off += 2;
        }
    }
    for hd in 0..n_heads {
        for k in 0..HIDDEN {
            let v = f32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
            params.head_w[hd][k] = v * SCALE_I16;
            off += 4;
        }
    }
    if has_layer2 {
        off += 4;
        let mut next = || {
            let v = f32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
            off += 4;
            v
        };
        let mut l2 = Layer2 {
            v: [[0.0; HIDDEN]; HIDDEN],
            c: [0.0; HIDDEN],
        };
        for row in &mut l2.v {
            for v in row.iter_mut() {
                *v = next();
            }
        }
        for v in &mut l2.c {
            *v = next();
        }
        params.layer2 = Some(l2);
    }
    Ok(params)
}

fn load_tsv_as_smd(path: &Path, out: &mut Vec<SmdRecord>) -> Result<usize> {
    let mut reader = BufReader::with_capacity(4 << 20, File::open(path)?);
    let mut added = 0usize;
    let mut raw_line = String::new();
    let mut line_no = 0usize;
    loop {
        raw_line.clear();
        if reader.read_line(&mut raw_line)? == 0 {
            break;
        }
        line_no += 1;
        // `mpc` と同様、末尾改行の無い中断途中行は未コミット行として無視する。
        if !raw_line.ends_with('\n') {
            break;
        }
        let line = raw_line.trim_end_matches(['\r', '\n']);
        if line.starts_with('#') || line.starts_with("empties") || line.is_empty() {
            continue;
        }
        let mut it = line.split('\t');
        let parse_err = |field| format!("{}:{line_no}: missing {field}", path.display());
        let _empties: u8 = it.next().ok_or_else(|| parse_err("empties"))?.parse()?;
        let _idx = it.next().ok_or_else(|| parse_err("index"))?;
        let player = u64::from_str_radix(it.next().ok_or_else(|| parse_err("player"))?, 16)?;
        let opponent = u64::from_str_radix(it.next().ok_or_else(|| parse_err("opponent"))?, 16)?;
        let exact_str = it.next().ok_or_else(|| parse_err("exact"))?;
        let vals_str = it.next().ok_or_else(|| parse_err("values"))?;
        let Some(board) = Board::from_bits(player, opponent).filter(|b| b.empty_count() <= 60)
        else {
            continue;
        };
        let _ = board;
        let mut values = [0i8; MAX_TRAIN_VALS];
        let mut n_vals = 0usize;
        for s in vals_str.split(',') {
            if n_vals >= MAX_TRAIN_VALS {
                return Err(format!(
                    "{}:{}: too many depth scores (max {})",
                    path.display(),
                    line_no + 1,
                    MAX_TRAIN_VALS
                )
                .into());
            }
            values[n_vals] = s.parse::<i32>()?.clamp(-64, 64) as i8;
            n_vals += 1;
        }
        if n_vals == 0 {
            continue;
        }
        let exact = if exact_str != "-" && !exact_str.is_empty() {
            exact_str.parse::<i32>()?.clamp(-64, 64) as i8
        } else {
            EXACT_NONE
        };
        out.push(SmdRecord {
            player,
            opponent,
            exact,
            eval_d0: values[0],
            kind: KIND_MID_FULL,
            depth_arg: (n_vals - 1) as u8,
            values,
        });
        added += 1;
    }
    Ok(added)
}

struct FastRules {
    mid: [[Option<Rule>; 61]; MAX_TRAIN_VALS],
    exact: [Option<Rule>; 61],
}

impl FastRules {
    fn from_table(rt: &RuleTable) -> Self {
        let mut mid = [[None; 61]; MAX_TRAIN_VALS];
        let mut exact = [None; 61];
        for e in 0..=60u8 {
            if let Some(r) = rt.get(true, e, e)
                && r.deviation > 1e-6
            {
                exact[usize::from(e)] = Some(r);
            }
            for d in 4..MAX_TRAIN_VALS as u8 {
                if let Some(r) = rt.get(false, d, e)
                    && r.deviation > 1e-6
                {
                    mid[usize::from(d)][usize::from(e)] = Some(r);
                }
            }
        }
        Self { mid, exact }
    }
}

struct WorkerBuf {
    g_emb: Vec<[f32; HIDDEN]>,
    touched: Vec<u32>,
    touched_flag: Vec<bool>,
    g_head: Vec<[f32; HIDDEN]>,
    g_v: [[f32; HIDDEN]; HIDDEN],
    g_c: [f32; HIDDEN],
    feats: Vec<u32>,
    loss: f64,
    w_sum: f64,
}

impl WorkerBuf {
    fn new(total_rows: usize, n_heads: usize) -> Self {
        Self {
            g_emb: vec![[0.0; HIDDEN]; total_rows],
            touched: Vec::with_capacity(32_768),
            touched_flag: vec![false; total_rows],
            g_head: vec![[0.0; HIDDEN]; n_heads],
            g_v: [[0.0; HIDDEN]; HIDDEN],
            g_c: [0.0; HIDDEN],
            feats: Vec::with_capacity(64),
            loss: 0.0,
            w_sum: 0.0,
        }
    }
}

fn print_validation_breakdown(
    val_data: &[SamplePos],
    params: &ModelParams,
) -> (EvalStats, EvalStats) {
    let s_all = eval_slice(val_data, params, |_, _| true);
    let s_mid = eval_slice(val_data, params, |_, t| !t.exact);
    let s_ex = eval_slice(val_data, params, |_, t| t.exact);
    print_eval("ALL", &s_all);
    print_eval(
        "ALL close(|e|<=16)",
        &eval_slice(val_data, params, |p, _| p.eval_d0.abs() <= 16),
    );
    print_eval(
        "mid d=4..10",
        &eval_slice(val_data, params, |_, t| !t.exact && t.depth <= 10),
    );
    print_eval(
        "mid d=11..12(OOD)",
        &eval_slice(val_data, params, |_, t| !t.exact && t.depth >= 11),
    );
    print_eval(
        "mid close(|e|<=16)",
        &eval_slice(val_data, params, |p, t| !t.exact && p.eval_d0.abs() <= 16),
    );
    for (label, lo, hi) in [
        ("mid e=12..25", 12, 25),
        ("mid e=26..38", 26, 38),
        ("mid e=39..52", 39, 52),
    ] {
        print_eval(
            label,
            &eval_slice(val_data, params, |_, t| {
                !t.exact && t.depth <= 10 && (lo..=hi).contains(&t.empties)
            }),
        );
    }
    print_eval(
        "exact e=12..15",
        &eval_slice(val_data, params, |_, t| t.exact && t.empties <= 15),
    );
    print_eval(
        "exact e=16..19",
        &eval_slice(val_data, params, |_, t| {
            t.exact && (16..=19).contains(&t.empties)
        }),
    );
    print_eval(
        "exact e=20..23",
        &eval_slice(val_data, params, |_, t| {
            t.exact && (20..=23).contains(&t.empties)
        }),
    );
    print_eval(
        "exact e=24..28",
        &eval_slice(val_data, params, |_, t| t.exact && t.empties >= 24),
    );
    print_eval(
        "ex close(|e|<=16)",
        &eval_slice(val_data, params, |p, t| t.exact && p.eval_d0.abs() <= 16),
    );
    (s_mid, s_ex)
}

/// `sm-train` サブコマンドのエントリポイント。
pub fn run_train(args: TrainArgs) -> Result<()> {
    let t0 = Instant::now();
    let rules = RuleTable::load(&args.rules)?;
    let fast_rules = FastRules::from_table(&rules);
    let spec = FeatureSpec::new(args.features, !args.no_eval);
    let n_heads = head_count(args.heads);
    let threads = args.threads.max(1);
    let batch_size = args.batch_size.max(1);

    println!(
        "features={:?} (eval={}) rows={} ({:.2} MiB i16) heads={:?} ({}) min_count={} lr={} l2={} batch={} threads={}",
        args.features,
        !args.no_eval,
        spec.total_rows,
        (spec.total_rows * HIDDEN * 2) as f64 / (1024.0 * 1024.0),
        args.heads,
        n_heads,
        args.min_count,
        args.lr,
        args.l2,
        batch_size,
        threads
    );

    let valid_model_sha = read_tsv_model_sha256(&args.valid)?;
    let mut seen_model_sha: Option<(String, PathBuf)> = None;
    let mut check_model_sha = |sha: String, source: PathBuf, label: &str| -> Result<()> {
        if let Some((ref expected_sha, ref first_path)) = seen_model_sha {
            if &sha != expected_sha {
                return Err(format!(
                    "inconsistent {label} provenance: {} was generated with model_sha256={sha}, \
                     but {} used {expected_sha}",
                    source.display(),
                    first_path.display()
                )
                .into());
            }
        } else {
            seen_model_sha = Some((sha, source));
        }
        Ok(())
    };
    if let Some(rules_sha) = rules.model_sha256.clone() {
        check_model_sha(rules_sha, args.rules.clone(), "rules.json")?;
    }
    if let Some(valid_sha) = valid_model_sha {
        check_model_sha(valid_sha, args.valid.clone(), "validation TSV")?;
    }

    if let Some(sm1_path) = &args.eval_sm1 {
        let val_data = load_positions(&args.valid, &rules, &spec, args.heads, false)?;
        let va_targets: usize = val_data.iter().map(|p| p.targets.len()).sum();
        if va_targets == 0 {
            return Err(format!(
                "validation file {} yielded 0 targets matching {}",
                args.valid.display(),
                args.rules.display()
            )
            .into());
        }
        let params = load_sm1_for_eval(sm1_path, &spec, args.heads, n_heads)?;
        println!(
            "=== EVAL EXISTING SM1: {} ({} valid pos, {} targets) ===",
            sm1_path.display(),
            val_data.len(),
            va_targets
        );
        print_validation_breakdown(&val_data, &params);
        return Ok(());
    }

    let val_data = load_positions(&args.valid, &rules, &spec, args.heads, true)?;
    let va_mid: usize = val_data
        .iter()
        .flat_map(|p| &p.targets)
        .filter(|t| !t.exact)
        .count();
    let va_ex: usize = val_data
        .iter()
        .flat_map(|p| &p.targets)
        .filter(|t| t.exact)
        .count();
    let va_targets = va_mid + va_ex;
    if va_targets == 0 {
        return Err(format!(
            "validation file {} yielded 0 targets matching {}",
            args.valid.display(),
            args.rules.display()
        )
        .into());
    }
    if args.out.is_some() && (va_mid < MIN_TAIL_SAMPLES || va_ex < MIN_TAIL_SAMPLES) {
        return Err(format!(
            "validation file {} needs at least {MIN_TAIL_SAMPLES} midgame and {MIN_TAIL_SAMPLES} exact targets \
             to export recalibrated sigmas (mid={va_mid}, exact={va_ex})",
            args.valid.display()
        )
        .into());
    }

    let mut val_boards: HashSet<(u64, u64)> = HashSet::with_capacity(val_data.len() * 8);
    for pos in &val_data {
        for sym in pos.board.symmetries() {
            val_boards.insert((sym.player_bits(), sym.opponent_bits()));
        }
    }

    let mut train_recs: Vec<SmdRecord> = Vec::new();
    if let Some(tr_path) = &args.train {
        if let Some(tr_sha) = read_tsv_model_sha256(tr_path)? {
            check_model_sha(tr_sha, tr_path.clone(), "training TSV")?;
        }
        let added = load_tsv_as_smd(tr_path, &mut train_recs)?;
        println!("  loaded TSV {}: {} pos", tr_path.display(), added);
    }
    let allow_unverified_smd = args.allow_unverified_smd;
    let mut load_checked_smd = |p: &Path, out: &mut Vec<SmdRecord>| -> Result<usize> {
        let mp = meta_path_for(p);
        if mp.exists() {
            let meta: ShardProvenance = serde_json::from_str(&fs::read_to_string(&mp)?)?;
            if !meta.output_sha256.is_empty() {
                let actual = sha256_file_hex(p)?;
                if actual != meta.output_sha256 {
                    return Err(format!(
                        "SMD checksum mismatch for {}: expected output_sha256={}, got {actual}",
                        p.display(),
                        meta.output_sha256
                    )
                    .into());
                }
            }
            check_model_sha(meta.model_sha256, p.to_path_buf(), "SMD")?;
        } else if !allow_unverified_smd {
            return Err(format!(
                "missing provenance sidecar {} for {} (pass --allow-unverified-smd to load legacy unverified shards)",
                mp.display(),
                p.display()
            )
            .into());
        }
        Ok(read_smd_file(p, out)?)
    };
    for smd_path in &args.smd {
        if smd_path.is_dir() {
            let mut entries: Vec<PathBuf> = fs::read_dir(smd_path)?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("smd"))
                .collect();
            entries.sort();
            for p in entries {
                let added = load_checked_smd(&p, &mut train_recs)?;
                println!("  loaded SMD {}: {} pos", p.display(), added);
            }
        } else {
            let added = load_checked_smd(smd_path, &mut train_recs)?;
            println!("  loaded SMD {}: {} pos", smd_path.display(), added);
        }
    }
    if train_recs.is_empty() {
        return Err("no training data loaded (pass --train and/or --smd)".into());
    }

    // 特徴量の出現回数とターゲット件数を並列集計し、ホールドアウト重複と exact-only 深さ一致も検証する。
    let mut counts = vec![0u32; spec.total_rows];
    let mut mid_targets_total = 0u64;
    let mut ex_targets_total = 0u64;
    let scan_error: Mutex<Option<String>> = Mutex::new(None);
    {
        let chunk_len = train_recs.len().div_ceil(threads);
        let mut partial: Vec<(Vec<u32>, u64, u64)> = (0..threads)
            .map(|_| (vec![0u32; spec.total_rows], 0u64, 0u64))
            .collect();
        std::thread::scope(|s| {
            for (part, chunk) in partial.iter_mut().zip(train_recs.chunks(chunk_len)) {
                let spec_ref = &spec;
                let fr_ref = &fast_rules;
                let val_boards_ref = &val_boards;
                let err_ref = &scan_error;
                s.spawn(move || {
                    let mut fbuf = Vec::with_capacity(64);
                    for rec in chunk {
                        if val_boards_ref.contains(&(rec.player, rec.opponent)) {
                            let mut slot = err_ref.lock().unwrap();
                            if slot.is_none() {
                                *slot = Some(format!(
                                    "training data overlaps with --valid holdout board ({:016x} {:016x})",
                                    rec.player, rec.opponent
                                ));
                            }
                            return;
                        }
                        let Some(board) = Board::from_bits(rec.player, rec.opponent) else {
                            continue;
                        };
                        let empties = board.empty_count();
                        spec_ref.extract(&board, i32::from(rec.eval_d0), true, &mut fbuf);
                        for &idx in &fbuf {
                            part.0[idx as usize] = part.0[idx as usize].saturating_add(1);
                        }
                        if rec.kind == KIND_EXACT_ONLY {
                            if rec.exact != EXACT_NONE
                                && let Some(rule) = fr_ref.exact[usize::from(empties)]
                            {
                                if rec.depth_arg != rule.shallow_depth {
                                    let mut slot = err_ref.lock().unwrap();
                                    if slot.is_none() {
                                        *slot = Some(format!(
                                            "exact-only SMD record for e={empties} stores shallow_depth={}, but rules.json expects {}",
                                            rec.depth_arg, rule.shallow_depth
                                        ));
                                    }
                                    return;
                                }
                                part.2 += 1;
                            }
                        } else if rec.kind == KIND_MID_FULL {
                            let max_d = usize::from(rec.depth_arg).min(MAX_TRAIN_VALS - 1);
                            for d in 4..=max_d {
                                if let Some(rule) = fr_ref.mid[d][usize::from(empties)]
                                    && usize::from(rule.shallow_depth) <= max_d
                                {
                                    part.1 += 1;
                                }
                            }
                            if rec.exact != EXACT_NONE
                                && let Some(rule) = fr_ref.exact[usize::from(empties)]
                                && usize::from(rule.shallow_depth) <= max_d
                            {
                                part.2 += 1;
                            }
                        }
                    }
                });
            }
        });
        if let Some(err) = scan_error.into_inner().unwrap() {
            return Err(err.into());
        }
        for (c, mt, et) in partial {
            for i in 0..spec.total_rows {
                counts[i] = counts[i].saturating_add(c[i]);
            }
            mid_targets_total += mt;
            ex_targets_total += et;
        }
    }

    if mid_targets_total + ex_targets_total == 0 {
        return Err("loaded training data yielded 0 matching targets against rules.json".into());
    }

    println!(
        "loaded train={} pos (mid_targets={}, exact_targets={}), valid={} pos ({} targets) in {:.2}s",
        train_recs.len(),
        mid_targets_total,
        ex_targets_total,
        val_data.len(),
        va_targets,
        t0.elapsed().as_secs_f64()
    );

    let mut params = ModelParams::new(spec.total_rows, n_heads, args.seed);
    if args.head2 {
        let mut rng = StdRng::seed_from_u64(args.seed ^ 0x7777);
        params.layer2 = Some(Layer2::identity(&mut rng));
    }
    let mut m_v = [[0.0f32; HIDDEN]; HIDDEN];
    let mut v_v = [[0.0f32; HIDDEN]; HIDDEN];
    let mut m_c = [0.0f32; HIDDEN];
    let mut v_c = [0.0f32; HIDDEN];
    let mut active_pat = 0usize;
    for (i, &count) in counts.iter().enumerate().skip(GLOBALS_ROWS) {
        if count < args.min_count {
            params.active_mask[i] = false;
            params.emb[i] = [0.0; HIDDEN];
        } else {
            active_pat += 1;
        }
    }
    println!(
        "active pattern states: {} / {} ({:.1}%, min_count={})",
        active_pat,
        spec.total_rows - GLOBALS_ROWS,
        100.0 * active_pat as f64 / (spec.total_rows - GLOBALS_ROWS).max(1) as f64,
        args.min_count
    );

    let mut m_emb = vec![[0.0f32; HIDDEN]; spec.total_rows];
    let mut v_emb = vec![[0.0f32; HIDDEN]; spec.total_rows];
    let mut m_head = vec![[0.0f32; HIDDEN]; n_heads];
    let mut v_head = vec![[0.0f32; HIDDEN]; n_heads];
    let mut g_emb = vec![[0.0f32; HIDDEN]; spec.total_rows];
    let mut touched = Vec::with_capacity(65_536);
    let mut touched_flag = vec![false; spec.total_rows];

    let mut workers: Vec<WorkerBuf> = (0..threads)
        .map(|_| WorkerBuf::new(spec.total_rows, n_heads))
        .collect();

    let mut order: Vec<u32> = (0..train_recs.len() as u32).collect();
    let mut rng = StdRng::seed_from_u64(args.seed ^ 0x5555_aaaa);
    let mut step = 0u64;
    let beta1 = 0.9f32;
    let beta2 = 0.999f32;
    let eps = 1e-8f32;

    let mut best_val_nll = f64::INFINITY;
    let mut best_emb = params.emb.clone();
    let mut best_head = params.head_w.clone();
    let mut best_layer2 = params.layer2.clone();

    let head_mode = args.heads;
    let exact_weight = args.exact_weight;

    for ep in 1..=args.epochs {
        order.shuffle(&mut rng);
        let prog = (ep - 1) as f32 / args.epochs.max(1) as f32;
        let lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos()));

        let mut ep_loss = 0.0f64;
        let mut ep_w = 0.0f64;

        for batch_ids in order.chunks(batch_size) {
            step += 1;
            let sub_len = batch_ids.len().div_ceil(threads);
            let recs_ref = &train_recs;
            let params_ref = &params;
            let spec_ref = &spec;
            let fr_ref = &fast_rules;

            std::thread::scope(|s| {
                for (wb, sub) in workers.iter_mut().zip(batch_ids.chunks(sub_len)) {
                    s.spawn(move || {
                        wb.loss = 0.0;
                        wb.w_sum = 0.0;
                        wb.g_head.fill([0.0; HIDDEN]);
                        wb.g_v = [[0.0; HIDDEN]; HIDDEN];
                        wb.g_c = [0.0; HIDDEN];
                        wb.touched.clear();

                        for &rid in sub {
                            let rec = recs_ref[rid as usize];
                            let Some(board) = Board::from_bits(rec.player, rec.opponent) else {
                                continue;
                            };
                            let empties = board.empty_count();
                            spec_ref.extract(&board, i32::from(rec.eval_d0), true, &mut wb.feats);

                            let mut pre = [0.0f32; HIDDEN];
                            for &idx in &wb.feats {
                                let i = idx as usize;
                                if params_ref.active_mask[i] {
                                    let row = &params_ref.emb[i];
                                    for k in 0..HIDDEN {
                                        pre[k] += row[k];
                                    }
                                }
                            }
                            let mut h0 = [0.0f32; HIDDEN];
                            for k in 0..HIDDEN {
                                h0[k] = pre[k].max(0.0);
                            }
                            // 2 層目があればヘッドへの入力は z、なければ h0。
                            let (h, zpre) = match &params_ref.layer2 {
                                Some(l2) => l2.forward(&h0),
                                None => (h0, [1.0f32; HIDDEN]),
                            };

                            let mut dh = [0.0f32; HIDDEN];
                            let mut any_t = false;

                            let mut apply_target = |hd: usize, u: f32, w: f32| {
                                any_t = true;
                                let hw = &params_ref.head_w[hd];
                                let mut dot = 0.0f32;
                                for k in 0..HIDDEN {
                                    dot += h[k] * hw[k];
                                }
                                let raw_m = 1.0 + dot;
                                let (m, dm_draw) = if raw_m < MIN_MULT {
                                    (MIN_MULT, 0.05f32)
                                } else if raw_m > MAX_MULT {
                                    (MAX_MULT, 0.05f32)
                                } else {
                                    (raw_m, 1.0f32)
                                };
                                let u2 = u * u;
                                let loss = m.ln() + 0.5 * u2 / (m * m);
                                wb.loss += f64::from(loss * w);
                                wb.w_sum += f64::from(w);

                                let dl_dm = (1.0 / m - u2 / (m * m * m)).clamp(-20.0, 20.0);
                                let dl_draw = dl_dm * dm_draw * w;
                                let gh = &mut wb.g_head[hd];
                                for k in 0..HIDDEN {
                                    gh[k] += dl_draw * h[k];
                                    dh[k] += dl_draw * hw[k];
                                }
                            };

                            if rec.kind == KIND_EXACT_ONLY {
                                if rec.exact != EXACT_NONE
                                    && let Some(rule) = fr_ref.exact[usize::from(empties)]
                                {
                                    let sh = f64::from(rec.values[0]);
                                    let pred = rule.slope * sh + rule.intercept;
                                    let u = ((f64::from(rec.exact) - pred) / rule.deviation) as f32;
                                    let hd = head_index(
                                        head_mode,
                                        true,
                                        empties,
                                        rule.shallow_depth,
                                        empties,
                                    ) as usize;
                                    apply_target(hd, u, exact_weight);
                                }
                            } else if rec.kind == KIND_MID_FULL {
                                let max_d = usize::from(rec.depth_arg).min(MAX_TRAIN_VALS - 1);
                                for d in 4..=max_d {
                                    if let Some(rule) = fr_ref.mid[d][usize::from(empties)]
                                        && usize::from(rule.shallow_depth) <= max_d
                                    {
                                        let s = rule.shallow_depth;
                                        let sh = f64::from(rec.values[usize::from(s)]);
                                        let pred = rule.slope * sh + rule.intercept;
                                        let u = ((f64::from(rec.values[d]) - pred) / rule.deviation)
                                            as f32;
                                        let hd = head_index(head_mode, false, d as u8, s, empties)
                                            as usize;
                                        apply_target(hd, u, 1.0);
                                    }
                                }
                                if rec.exact != EXACT_NONE
                                    && let Some(rule) = fr_ref.exact[usize::from(empties)]
                                    && usize::from(rule.shallow_depth) <= max_d
                                {
                                    let s = rule.shallow_depth;
                                    let sh = f64::from(rec.values[usize::from(s)]);
                                    let pred = rule.slope * sh + rule.intercept;
                                    let u = ((f64::from(rec.exact) - pred) / rule.deviation) as f32;
                                    let hd =
                                        head_index(head_mode, true, empties, s, empties) as usize;
                                    apply_target(hd, u, exact_weight);
                                }
                            }

                            if !any_t {
                                continue;
                            }
                            if let Some(l2) = &params_ref.layer2 {
                                // dh はここまで z に対する勾配。2 層目を通して h0 へ戻す。
                                let mut dz = dh;
                                for (d, &zp) in dz.iter_mut().zip(&zpre) {
                                    if zp <= 0.0 {
                                        *d = 0.0;
                                    }
                                }
                                let mut d0 = [0.0f32; HIDDEN];
                                for (j, &dzj) in dz.iter().enumerate() {
                                    wb.g_c[j] += dzj;
                                    for k in 0..HIDDEN {
                                        wb.g_v[j][k] += dzj * h0[k];
                                        d0[k] += dzj * l2.v[j][k];
                                    }
                                }
                                dh = d0;
                            }
                            for k in 0..HIDDEN {
                                if pre[k] <= 0.0 {
                                    dh[k] = 0.0;
                                }
                            }
                            for &idx in &wb.feats {
                                let i = idx as usize;
                                if params_ref.active_mask[i] {
                                    if !wb.touched_flag[i] {
                                        wb.touched_flag[i] = true;
                                        wb.touched.push(idx);
                                    }
                                    let ge = &mut wb.g_emb[i];
                                    for k in 0..HIDDEN {
                                        ge[k] += dh[k];
                                    }
                                }
                            }
                        }
                    });
                }
            });

            let active_workers = batch_ids.chunks(sub_len).len();
            let mut g_head = vec![[0.0f32; HIDDEN]; n_heads];
            let mut g_v = [[0.0f32; HIDDEN]; HIDDEN];
            let mut g_c = [0.0f32; HIDDEN];
            touched.clear();
            let mut batch_w = 0.0f64;
            for wb in &mut workers[..active_workers] {
                for (dst, src) in g_c.iter_mut().zip(&wb.g_c) {
                    *dst += src;
                }
                for (dst_r, src_r) in g_v.iter_mut().zip(&wb.g_v) {
                    for (dst, src) in dst_r.iter_mut().zip(src_r) {
                        *dst += src;
                    }
                }
                ep_loss += wb.loss;
                ep_w += wb.w_sum;
                batch_w += wb.w_sum;
                for (dst_h, src_h) in g_head.iter_mut().zip(&wb.g_head) {
                    for (dst_v, &src_v) in dst_h.iter_mut().zip(src_h) {
                        *dst_v += src_v;
                    }
                }
                for &idx in &wb.touched {
                    let i = idx as usize;
                    wb.touched_flag[i] = false;
                    if !touched_flag[i] {
                        touched_flag[i] = true;
                        touched.push(i);
                    }
                    let src = &mut wb.g_emb[i];
                    let dst = &mut g_emb[i];
                    for k in 0..HIDDEN {
                        dst[k] += src[k];
                        src[k] = 0.0;
                    }
                }
            }

            let inv_bw = 1.0 / (batch_w as f32).max(1.0);
            let bc1 = 1.0 - beta1.powi(step as i32);
            let bc2 = 1.0 - beta2.powi(step as i32);

            let l2_head = args.l2 * 0.05;
            for hd in 0..n_heads {
                for k in 0..HIDDEN {
                    let g = g_head[hd][k] * inv_bw + l2_head * params.head_w[hd][k];
                    m_head[hd][k] = beta1 * m_head[hd][k] + (1.0 - beta1) * g;
                    v_head[hd][k] = beta2 * v_head[hd][k] + (1.0 - beta2) * g * g;
                    let mh = m_head[hd][k] / bc1;
                    let vh = v_head[hd][k] / bc2;
                    params.head_w[hd][k] -= lr * mh / (vh.sqrt() + eps);
                }
            }
            if let Some(l2) = &mut params.layer2 {
                let lr2 = lr * args.head2_lr_scale;
                for j in 0..HIDDEN {
                    let g = g_c[j] * inv_bw;
                    m_c[j] = beta1 * m_c[j] + (1.0 - beta1) * g;
                    v_c[j] = beta2 * v_c[j] + (1.0 - beta2) * g * g;
                    l2.c[j] -= lr2 * (m_c[j] / bc1) / ((v_c[j] / bc2).sqrt() + eps);
                    for k in 0..HIDDEN {
                        let ident = if j == k { 1.0 } else { 0.0 };
                        // 単位行列からのずれに L2 をかける。
                        let g = g_v[j][k] * inv_bw + l2_head * (l2.v[j][k] - ident);
                        m_v[j][k] = beta1 * m_v[j][k] + (1.0 - beta1) * g;
                        v_v[j][k] = beta2 * v_v[j][k] + (1.0 - beta2) * g * g;
                        l2.v[j][k] -= lr2 * (m_v[j][k] / bc1) / ((v_v[j][k] / bc2).sqrt() + eps);
                    }
                }
            }
            for &i in &touched {
                touched_flag[i] = false;
                let ge = &mut g_emb[i];
                for k in 0..HIDDEN {
                    let g = ge[k] * inv_bw + args.l2 * params.emb[i][k];
                    ge[k] = 0.0;
                    m_emb[i][k] = beta1 * m_emb[i][k] + (1.0 - beta1) * g;
                    v_emb[i][k] = beta2 * v_emb[i][k] + (1.0 - beta2) * g * g;
                    let mh = m_emb[i][k] / bc1;
                    let vh = v_emb[i][k] / bc2;
                    params.emb[i][k] -= lr * mh / (vh.sqrt() + eps);
                }
            }
        }

        let va_all = eval_slice(&val_data, &params, |_, _| true);
        let improved = if va_all.model_nll < best_val_nll {
            best_val_nll = va_all.model_nll;
            best_emb = params.emb.clone();
            best_head = params.head_w.clone();
            best_layer2 = params.layer2.clone();
            "*"
        } else {
            ""
        };
        if ep == 1 || ep == args.epochs || ep % 3 == 0 || !improved.is_empty() {
            println!(
                "ep {:2}/{} lr={:.4} | train_nll={:.4} | val_nll={:.4} (base={:.4}, d={:+.4}) {} [{:.1}s]",
                ep,
                args.epochs,
                lr,
                ep_loss / ep_w.max(1.0),
                va_all.model_nll,
                va_all.base_nll,
                va_all.model_nll - va_all.base_nll,
                improved,
                t0.elapsed().as_secs_f64()
            );
        }
    }

    params.emb = best_emb;
    params.head_w = best_head;
    params.layer2 = best_layer2;

    println!("\n=== BEST VALIDATION BREAKDOWN ===");
    let (s_mid, s_ex) = print_validation_breakdown(&val_data, &params);

    if let Some(out) = &args.out {
        if s_mid.n < MIN_TAIL_SAMPLES || s_ex.n < MIN_TAIL_SAMPLES {
            return Err(format!(
                "validation set needs at least {MIN_TAIL_SAMPLES} midgame and {MIN_TAIL_SAMPLES} exact targets \
                 to export recalibrated sigmas (mid={}, exact={})",
                s_mid.n, s_ex.n
            )
            .into());
        }
        let mut sm = s_mid.quant_q.map(|v| v.max(MIN_EXPORT_SIGMA));
        let mut se = s_ex.quant_q.map(|v| v.max(MIN_EXPORT_SIGMA));
        for i in 1..5 {
            sm[i] = sm[i].max(sm[i - 1]);
            se[i] = se[i].max(se[i - 1]);
        }
        save_sm1_binary(out, &spec, args.heads, &params, sm, se)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smd_round_trip_and_invalid_rejected() {
        let dir = crate::test_dir("smd");
        let path = dir.join("sample.smd");
        let rec = SmdRecord {
            player: 0x0000_0008_1000_0000,
            opponent: 0x0000_0010_0800_0000,
            exact: -6,
            eval_d0: -4,
            kind: KIND_MID_FULL,
            depth_arg: 10,
            values: [-4, -2, -5, -3, -6, -4, -6, -5, -6, -5, -6, 0, 0, 0, 0, 0],
        };
        {
            let mut f = File::create(&path).unwrap();
            write_smd_header(&mut f).unwrap();
            f.write_all(&rec.to_bytes()).unwrap();
        }
        let mut loaded = Vec::new();
        assert_eq!(read_smd_file(&path, &mut loaded).unwrap(), 1);
        assert_eq!(loaded[0], rec);

        // 末尾 1 バイト欠損は不正サイズとして拒否する。
        let mut raw = fs::read(&path).unwrap();
        raw.pop();
        fs::write(&path, &raw).unwrap();
        assert!(read_smd_file(&path, &mut Vec::new()).is_err());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn sm1_save_loads_in_engine_and_round_trips_bytes() {
        let dir = crate::test_dir("sm1");
        for (fset, hmode) in [
            (FeatureSet::Core6, HeadMode::PerDepth),
            (FeatureSet::Lines8, HeadMode::Parity),
            (FeatureSet::Globals, HeadMode::Unified1),
            (FeatureSet::Globals, HeadMode::PerDepthPhase),
        ] {
            let spec = FeatureSpec::new(fset, true);
            let n_heads = head_count(hmode);
            let params = ModelParams::new(spec.total_rows, n_heads, 42);
            let sm = [1.35, 1.43, 2.03, 2.52, 2.90];
            let se = [1.34, 1.42, 2.01, 2.48, 2.81];
            let path = dir.join(format!("{fset:?}_{hmode:?}.sm1"));
            save_sm1_binary(&path, &spec, hmode, &params, sm, se).unwrap();

            // エンジン側で読み込み・再書き出ししてバイト一致を検証する。
            let engine_sm = SigmaMultModel::from_file(&path).unwrap();
            assert!(engine_sm.is_valid());
            assert!(engine_sm.has_default_runtime_config());
            assert_eq!(engine_sm.sigmas.midgame, sm);
            assert_eq!(engine_sm.sigmas.exact, se);
            let mut reserialized = Vec::new();
            engine_sm.write_to(&mut reserialized).unwrap();
            assert_eq!(reserialized, fs::read(&path).unwrap());

            // `load_sm1_for_eval` でも問題なく復元でき、構成不一致は拒否されることを確認する。
            let reloaded = load_sm1_for_eval(&path, &spec, hmode, n_heads).unwrap();
            assert_eq!(reloaded.emb.len(), spec.total_rows);
            assert_eq!(reloaded.head_w.len(), n_heads);
            let no_eval_spec = FeatureSpec::new(fset, false);
            assert!(load_sm1_for_eval(&path, &no_eval_spec, hmode, n_heads).is_err());
        }

        // 同ヘッド数（2 ヘッド）の `Shared1` と `UnifiedParity` の取り違えも拒否されることを検証する。
        let spec = FeatureSpec::new(FeatureSet::Globals, true);
        let params = ModelParams::new(spec.total_rows, 2, 7);
        let p = dir.join("shared1.sm1");
        save_sm1_binary(
            &p,
            &spec,
            HeadMode::Shared1,
            &params,
            [1.3, 1.4, 2.0, 2.5, 2.9],
            [1.3, 1.4, 2.0, 2.5, 2.9],
        )
        .unwrap();
        assert!(load_sm1_for_eval(&p, &spec, HeadMode::UnifiedParity, 2).is_err());
        fs::remove_dir_all(dir).unwrap();
    }
}

/// 実験用: SM1 と同じ学習目標（標準化残差 `u`）に、評価関数（OPN4）の中間値と既存 SM1 の値を並べて書き出す。
#[derive(Args, Debug)]
pub struct DumpArgs {
    /// 評価モデル（OPN4 純 NNUE を含む DPR2）。
    #[arg(short, long)]
    model: PathBuf,
    /// 学習用 `.smd` ファイルまたはディレクトリ（複数回指定可）。
    #[arg(long)]
    smd: Vec<PathBuf>,
    /// 検証用 `positions.tsv`。
    #[arg(long)]
    valid: PathBuf,
    /// ベース MPC の `rules.json`。
    #[arg(long)]
    rules: PathBuf,
    /// 比べる SM1（`core6` / `per-depth`、複数回指定可）。隠れ層の値は最初のものから取る。
    #[arg(long)]
    sm1: Vec<PathBuf>,
    /// 出力ディレクトリ。
    #[arg(short, long)]
    out: PathBuf,
}

struct DumpPos {
    board: Board,
    eval_d0: i32,
    feats: Vec<u32>,
    targets: Vec<Target>,
}

fn smd_records_to_dump(recs: &[SmdRecord], fr: &FastRules, spec: &FeatureSpec) -> Vec<DumpPos> {
    let mode = HeadMode::PerDepth;
    let mut out = Vec::with_capacity(recs.len());
    for rec in recs {
        let Some(board) = Board::from_bits(rec.player, rec.opponent) else {
            continue;
        };
        let empties = board.empty_count();
        let mut targets = Vec::new();
        let mut push = |exact: bool, depth: u8, s: u8, sh: i8, deep: i8, rule: &Rule| {
            let pred = rule.slope * f64::from(sh) + rule.intercept;
            let u = ((f64::from(deep) - pred) / rule.deviation) as f32;
            targets.push(Target {
                head: head_index(mode, exact, depth, s, empties),
                exact,
                depth,
                empties,
                u,
            });
        };
        if rec.kind == KIND_EXACT_ONLY {
            if rec.exact != EXACT_NONE
                && let Some(rule) = fr.exact[usize::from(empties)]
            {
                push(
                    true,
                    empties,
                    rule.shallow_depth,
                    rec.values[0],
                    rec.exact,
                    &rule,
                );
            }
        } else if rec.kind == KIND_MID_FULL {
            let max_d = usize::from(rec.depth_arg).min(MAX_TRAIN_VALS - 1);
            for d in 4..=max_d {
                if let Some(rule) = fr.mid[d][usize::from(empties)]
                    && usize::from(rule.shallow_depth) <= max_d
                {
                    let s = rule.shallow_depth;
                    push(
                        false,
                        d as u8,
                        s,
                        rec.values[usize::from(s)],
                        rec.values[d],
                        &rule,
                    );
                }
            }
            if rec.exact != EXACT_NONE
                && let Some(rule) = fr.exact[usize::from(empties)]
                && usize::from(rule.shallow_depth) <= max_d
            {
                let s = rule.shallow_depth;
                push(
                    true,
                    empties,
                    s,
                    rec.values[usize::from(s)],
                    rec.exact,
                    &rule,
                );
            }
        }
        if targets.is_empty() {
            continue;
        }
        let mut feats = Vec::with_capacity(64);
        spec.extract(&board, i32::from(rec.eval_d0), false, &mut feats);
        out.push(DumpPos {
            board,
            eval_d0: i32::from(rec.eval_d0),
            feats,
            targets,
        });
    }
    out
}

pub fn run_dump(args: DumpArgs) -> Result<()> {
    let rules = RuleTable::load(&args.rules)?;
    let fr = FastRules::from_table(&rules);
    let spec = FeatureSpec::new(FeatureSet::Core6, true);
    let mode = HeadMode::PerDepth;
    let n_heads = head_count(mode);
    let model = Model::from_file(&args.model)?;
    let net = model
        .pattern()
        .pure_nnue()
        .ok_or("model has no OPN4 pure NNUE network")?;
    let sm1s: Vec<ModelParams> = args
        .sm1
        .iter()
        .map(|p| load_sm1_for_eval(p, &spec, mode, n_heads))
        .collect::<Result<_>>()?;
    if sm1s.is_empty() {
        return Err("pass at least one --sm1".into());
    }
    fs::create_dir_all(&args.out)?;

    let valid: Vec<DumpPos> = load_positions(&args.valid, &rules, &spec, mode, false)?
        .into_iter()
        .map(|p| DumpPos {
            board: p.board,
            eval_d0: p.eval_d0,
            feats: p.feats,
            targets: p.targets,
        })
        .collect();
    let mut recs = Vec::new();
    for p in &args.smd {
        if p.is_dir() {
            let mut entries: Vec<PathBuf> = fs::read_dir(p)?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|e| e.extension().is_some_and(|x| x == "smd"))
                .collect();
            entries.sort();
            for e in entries {
                read_smd_file(&e, &mut recs)?;
            }
        } else {
            read_smd_file(p, &mut recs)?;
        }
    }
    let train = smd_records_to_dump(&recs, &fr, &spec);

    let mut x_dim = 0usize;
    for (name, data) in [("valid", &valid), ("train", &train)] {
        let mut xw = BufWriter::new(File::create(args.out.join(format!("{name}_x.f32")))?);
        let mut tw = BufWriter::new(File::create(args.out.join(format!("{name}_t.f32")))?);
        let mut n_t = 0usize;
        for (pi, pos) in data.iter().enumerate() {
            let b = pos.board;
            let deft_reversi_engine::L2Taps {
                value,
                pw,
                views,
                skip,
            } = net.extract_l2_taps(&b);
            let mut x: Vec<f32> = vec![
                value as f32 / 128.0,
                pos.eval_d0 as f32,
                f32::from(b.empty_count()),
                b.legal_moves().len() as f32,
                Board::from_bits(b.opponent_bits(), b.player_bits())
                    .map_or(0, |o| o.legal_moves().len()) as f32,
            ];
            x.extend(skip.iter().map(|&v| f32::from(v) / 256.0));
            let slot_pw = net.config().slot_pw();
            for dir in &pw {
                x.extend(dir[..slot_pw].iter().map(|&v| f32::from(v)));
            }
            for v in &views {
                x.extend(v.iter().map(|&h| h as f32 / 1024.0));
            }
            let h = sm1s[0].forward_hidden(&pos.feats);
            x.extend_from_slice(&h);
            if x_dim == 0 {
                x_dim = x.len();
            }
            for v in &x {
                xw.write_all(&v.to_le_bytes())?;
            }
            for t in &pos.targets {
                let mut row = vec![
                    pi as f32,
                    f32::from(t.head),
                    f32::from(u8::from(t.exact)),
                    f32::from(t.depth),
                    f32::from(t.empties),
                    t.u,
                ];
                for sm in &sm1s {
                    let hs = sm.forward_hidden(&pos.feats);
                    row.push(sm.predict_mult(&hs, usize::from(t.head)));
                }
                for v in &row {
                    tw.write_all(&v.to_le_bytes())?;
                }
                n_t += 1;
            }
        }
        println!("{name}: {} positions, {n_t} targets", data.len());
    }
    let cfg = net.config();
    let meta = format!(
        "{{\"x_dim\": {x_dim}, \"t_dim\": {}, \"slot_pw\": {}, \"w2_dim\": {}, \"skip_len\": {}, \"n_heads\": {n_heads}, \"n_sm1\": {}}}\n",
        6 + sm1s.len(),
        cfg.slot_pw(),
        cfg.w2_dim,
        if cfg.shared_skip {
            cfg.main_dim
        } else {
            cfg.skip_dim
        },
        sm1s.len()
    );
    fs::write(args.out.join("meta.json"), meta)?;
    Ok(())
}
