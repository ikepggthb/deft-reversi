//! 評価関数強化用の学習データ生成・統合パイプライン。
//!
//! 以下の 3 サブコマンドを提供する：
//! - `generate-opening`: 初期局面から指定手数（既定 10 手・4..=14 石）まで 8 対称正規形で全展開し、
//!   末端を探索評価したうえでボトムアップ Negamax 伝播して整合した序盤データと 8 手目シードを生成する。
//! - `generate-selfplay`: 8 手目シードから `K` 手目まで Multi-PV Softmax＋低確率ランダム手で揺らし、
//!   `K` 手目以降は中盤 `d=11/12@83%`（50:50）・終盤完全読み（既定空き 20 以下）で本気対局を行う。
//!   揺らぎ区間（11 手目〜`K-1` 手目）は探索値（`SEARCH_ONLY`）、ガチ対局区間は探索値と最終石差の両方
//!   （`BOTH` / `EXACT`）を 24 バイトの中間バイナリ（`.dgen`）へ保存する。
//! - `build-dataset`: `.dgen` ファイル群を石数 60 パーティション別に正規形重複排除・`game_id` 単位リーク防止分割・
//!   ブレンドラベル算出して既存学習器互換の `.rd`（`RDGBBVAL1`）へ書き出す。

use crate::{Result, rd};
use clap::Args;
use deft_reversi_engine::{
    Action, Board, Engine, EngineOptions, Goal, Model, SearchRequest, Selectivity, Square,
};
use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde::Serialize;
use std::{
    collections::HashMap,
    fs::{self, File},
    io::{self, BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

const DGEN_MAGIC: &[u8] = b"DFTGENDAT1\n";
const DGEN_RECORD_SIZE: usize = 24;

const SEED_MAGIC: &[u8] = b"DFTSEED01\n";
const SEED_RECORD_SIZE: usize = 17;

pub const FLAG_SEARCH_ONLY: u8 = 0;
pub const FLAG_BOTH: u8 = 1;
pub const FLAG_EXACT: u8 = 2;

/// `.dgen` 形式の 1 局面レコード（24 バイト固定長）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DgenRecord {
    player: u64,
    opponent: u64,
    game_id: u32,
    search_score: i8,
    final_score: i8,
    flags: u8,
    meta: u8,
}

impl DgenRecord {
    fn to_bytes(self) -> [u8; DGEN_RECORD_SIZE] {
        let mut out = [0u8; DGEN_RECORD_SIZE];
        out[0..8].copy_from_slice(&self.player.to_le_bytes());
        out[8..16].copy_from_slice(&self.opponent.to_le_bytes());
        out[16..20].copy_from_slice(&self.game_id.to_le_bytes());
        out[20] = self.search_score as u8;
        out[21] = self.final_score as u8;
        out[22] = self.flags;
        out[23] = self.meta;
        out
    }

    fn from_bytes(b: &[u8; DGEN_RECORD_SIZE]) -> Self {
        Self {
            player: u64::from_le_bytes(b[0..8].try_into().unwrap()),
            opponent: u64::from_le_bytes(b[8..16].try_into().unwrap()),
            game_id: u32::from_le_bytes(b[16..20].try_into().unwrap()),
            search_score: b[20] as i8,
            final_score: b[21] as i8,
            flags: b[22],
            meta: b[23],
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct OpeningSeed {
    player: u64,
    opponent: u64,
    score: i8,
}

#[derive(Args, Debug)]
pub struct GenerateOpeningArgs {
    /// 探索に使う DPR2 モデルファイル。
    #[arg(long)]
    model: PathBuf,
    /// `opening.dgen` および `ply08_seeds.bin` の出力先ディレクトリ。
    #[arg(long)]
    out_dir: PathBuf,
    /// 全展開する最大手数（0..=10、既定 10 手＝14 石まで）。
    #[arg(long, default_value_t = 10)]
    max_ply: u8,
    /// 末端手数を評価する中盤探索深さ。
    #[arg(long, default_value_t = 12)]
    depth: u8,
    /// 中盤探索の MPC 選択率（83, 85, 95, 98, 99, 100）。
    #[arg(long, default_value_t = 83)]
    selectivity: u8,
    /// 並列ワーカー数（省略時は利用可能な論理コア数）。
    #[arg(long)]
    threads: Option<usize>,
    /// 各ワーカーに割り当てる置換表サイズ（MiB）。
    #[arg(long, default_value_t = 16)]
    tt_mib: usize,
}

#[derive(Args, Debug)]
pub struct GenerateSelfplayArgs {
    /// 探索に使う DPR2 モデルファイル。
    #[arg(long)]
    model: PathBuf,
    /// `generate-opening` が生成した `ply08_seeds.bin` ファイル。
    #[arg(long)]
    seeds: PathBuf,
    /// シャード `.dgen` ファイルの出力先ディレクトリ。
    #[arg(long)]
    out_dir: PathBuf,
    /// 生成する総対局数。
    #[arg(long, default_value_t = 100_000)]
    games: u64,
    /// 乱数シード（異なるシードで再実行すれば別シャードとして追記可能）。
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// 対局 ID の開始オフセット（複数回実行時に `game_id` が衝突しないよう加算）。
    #[arg(long, default_value_t = 0)]
    game_id_offset: u32,
    /// 並列ワーカー数（省略時は利用可能な論理コア数）。
    #[arg(long)]
    threads: Option<usize>,
    /// 各ワーカーに割り当てる置換表サイズ（MiB）。
    #[arg(long, default_value_t = 32)]
    tt_mib: usize,
    /// 完全読みを開始する空きマス数（既定 20）。
    #[arg(long, default_value_t = 20)]
    exact_empties: u8,
    /// 完全読みの手前で選択的終盤探索（例: 95% MPC 終盤）を開始する空きマス数（0 または exact_empties 以下で無効）。
    #[arg(long, default_value_t = 0)]
    selective_empties: u8,
    /// `selective_empties` 区間の選択的終盤探索で使う MPC 選択率（83, 85, 95, 98, 99）。
    #[arg(long, default_value_t = 95)]
    selective_endgame_pct: u8,
    /// 互角帯シード（`|score| <= balanced_max_abs`）から開始する比率（0.0..=1.0）。
    #[arg(long, default_value_t = 0.35)]
    balanced_ratio: f64,
    /// 互角帯シードとみなす 8 手目評価値の絶対値上限。
    #[arg(long, default_value_t = 4)]
    balanced_max_abs: i8,
    /// 任意: 追加で互角帯シードへ混ぜる XOT 序盤ファイル（1 行 1 棋譜）。
    #[arg(long)]
    xot: Option<PathBuf>,
    /// 揺らぎ区間で許容する最善手からの石差上限（`d=4` 評価）。
    #[arg(long, default_value_t = 6)]
    delta: i32,
    /// 揺らぎ区間で許容する上位候補手数。
    #[arg(long, default_value_t = 4)]
    top_k: usize,
    /// 揺らぎ区間の Softmax 温度（石単位）。
    #[arg(long, default_value_t = 2.0)]
    temp: f64,
    /// 切替手数 `K` と対局比率の指定（例: `20:1.0,30:0.67,40:0.44,50:0.20`）。
    #[arg(long, default_value = "20:1.0,30:0.67,40:0.44,50:0.20")]
    k_weights: String,
    /// 中盤探索の MPC 選択率（83, 85, 95, 98, 99, 100）。
    #[arg(long, default_value_t = 83)]
    selectivity: u8,
    /// 中盤探索の基準深さ（偶奇バランスを取るため `mid_depth - 1` と `mid_depth` を 50:50 で切替。既定 12 = 11/12）。
    #[arg(long, default_value_t = 12, value_parser = clap::value_parser!(u8).range(2..=60))]
    mid_depth: u8,
    /// 揺らぎ区間（`ply < K`）の着手選択を `d=4` Softmax ではなく純粋な一様ランダム手にする。
    #[arg(long, default_value_t = false)]
    pure_random_perturb: bool,
    /// 揺らぎ区間（`ply < K`）での `FLAG_SEARCH_ONLY` 探索・記録を省略し、`K` 手目以降の本気対局（`BOTH` / `EXACT`）のみを高速生成する。
    #[arg(long, default_value_t = false)]
    skip_perturbed_search: bool,
}

#[derive(Args, Debug)]
pub struct BuildDatasetArgs {
    /// 入力となる `.dgen` ファイルまたは `.dgen` を含むディレクトリ（複数指定可）。
    #[arg(long, required = true)]
    input: Vec<PathBuf>,
    /// `phase_00..phase_59/{train,valid,test}.rd` の出力先ディレクトリ。
    #[arg(long)]
    out_dir: PathBuf,
    /// `BOTH`（ガチ対局中盤）レコードにおける探索値のブレンド重み `w`（`0.0`=最終石差 100%、`1.0`=探索値 100%）。
    #[arg(long, default_value_t = 0.0)]
    blend_search: f64,
    /// 20 手目以降（24 石以上）の揺らぎ中盤面（`SEARCH_ONLY`）を学習へ含めるか。
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    include_perturbed_midgame: bool,
    /// 15 石以上で間引き対象とする極端石差の絶対値閾値。
    #[arg(long, default_value_t = 48)]
    extreme_threshold: i8,
    /// 極端石差の残存率（0.0..=1.0、既定 0.20）。
    #[arg(long, default_value_t = 0.20)]
    extreme_keep: f64,
    /// `valid` 分割の千分率（既定 10 = 1.0%）。
    #[arg(long, default_value_t = 10)]
    valid_permille: u32,
    /// `test` 分割の千分率（既定 10 = 1.0%）。
    #[arg(long, default_value_t = 10)]
    test_permille: u32,
    /// 各石数（フェーズ）の `train.rd` 最大レコード数（省略時は無制限）。
    #[arg(long)]
    max_per_phase: Option<usize>,
    /// シャッフルおよび間引き用の決定論的シード。
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// フェーズ並列処理に使うスレッド数（メモリを抑えるため既定 8）。
    #[arg(long, default_value_t = 8)]
    threads: usize,
}

fn parse_selectivity(pct: u8) -> Result<Selectivity> {
    match pct {
        83 => Ok(Selectivity::Percent83),
        85 => Ok(Selectivity::Percent85),
        95 => Ok(Selectivity::Percent95),
        98 => Ok(Selectivity::Percent98),
        99 => Ok(Selectivity::Percent99),
        100 => Ok(Selectivity::Full),
        _ => {
            Err(format!("unsupported selectivity {pct} (expected 83, 85, 95, 98, 99, 100)").into())
        }
    }
}

fn default_threads(opt: Option<usize>) -> usize {
    opt.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
    })
    .max(1)
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn board_key(board: Board) -> (u64, u64) {
    let c = board.canonical();
    (c.player_bits(), c.opponent_bits())
}

#[inline]
fn hash_board_key(key: (u64, u64)) -> u64 {
    splitmix64(key.0 ^ splitmix64(key.1))
}

/// 初期局面から `0..=max_ply` 手までのユニーク正規形盤面（合法手ありの非終局局面のみ）を層ごとに展開する。
/// 相手がパスを強制される手は即座にパス適用後の同石数局面を次層へ格納する。
fn enumerate_opening_layers(max_ply: u8) -> Vec<Vec<(u64, u64)>> {
    let mut layers: Vec<Vec<(u64, u64)>> = Vec::with_capacity(usize::from(max_ply) + 1);
    layers.push(vec![board_key(Board::new())]);
    for ply in 0..max_ply {
        let prev = &layers[usize::from(ply)];
        let mut next: Vec<(u64, u64)> = Vec::with_capacity(prev.len().saturating_mul(6));
        for &(p, o) in prev {
            let b = Board::from_bits(p, o).expect("valid canonical board");
            for sq in b.legal_moves() {
                if let Ok(mut child) = b.play(Action::Place(sq)) {
                    if child.is_terminal() {
                        continue;
                    }
                    if child.must_pass() {
                        if let Ok(passed) = child.play(Action::Pass) {
                            child = passed;
                        } else {
                            continue;
                        }
                    }
                    next.push(board_key(child));
                }
            }
        }
        next.sort_unstable();
        next.dedup();
        layers.push(next);
    }
    layers
}

/// 末端層 `layers[max_ply]` のスコアから `layers[max_ply - 1..=0]` へボトムアップ Negamax 伝播する。
/// 早期終局（全滅）および強制パス時の手番符号を正しく扱う。
fn propagate_opening_scores(
    layers: &[Vec<(u64, u64)>],
    leaf_scores: Vec<i8>,
) -> Result<Vec<Vec<i8>>> {
    let max_ply = layers.len() - 1;
    let mut scores: Vec<Vec<i8>> = vec![Vec::new(); layers.len()];
    scores[max_ply] = leaf_scores;
    for ply in (0..max_ply).rev() {
        let cur = &layers[ply];
        let nxt = &layers[ply + 1];
        let nxt_scores = &scores[ply + 1];
        let mut out = Vec::with_capacity(cur.len());
        for &(p, o) in cur {
            let b = Board::from_bits(p, o).expect("valid canonical board");
            if b.is_terminal() {
                out.push(b.final_score().clamp(-64, 64) as i8);
                continue;
            }
            let mut best = i8::MIN;
            for sq in b.legal_moves() {
                let child = b.play(Action::Place(sq)).map_err(|e| e.to_string())?;
                let val = if child.is_terminal() {
                    (-child.final_score()).clamp(-64, 64) as i8
                } else if child.must_pass() {
                    let passed = child.play(Action::Pass).map_err(|e| e.to_string())?;
                    let key = board_key(passed);
                    let idx = nxt
                        .binary_search(&key)
                        .map_err(|_| format!("passed child missing at ply {}", ply + 1))?;
                    nxt_scores[idx]
                } else {
                    let key = board_key(child);
                    let idx = nxt
                        .binary_search(&key)
                        .map_err(|_| format!("child missing at ply {}", ply + 1))?;
                    -nxt_scores[idx]
                };
                if val > best {
                    best = val;
                }
            }
            if best == i8::MIN {
                return Err(format!("unexpected pass at opening ply {ply}").into());
            }
            out.push(best);
        }
        scores[ply] = out;
    }
    Ok(scores)
}

pub fn run_generate_opening(args: GenerateOpeningArgs) -> Result<()> {
    if args.max_ply == 0 || args.max_ply > 12 {
        return Err("max_ply must be within 1..=12".into());
    }
    let sel = parse_selectivity(args.selectivity)?;
    let threads = default_threads(args.threads);
    fs::create_dir_all(&args.out_dir)?;

    let t0 = Instant::now();
    let layers = enumerate_opening_layers(args.max_ply);
    let mut total_positions = 0usize;
    for (ply, layer) in layers.iter().enumerate() {
        total_positions += layer.len();
        eprintln!(
            "opening ply {:2} ({:2} stones): {:>10} unique canonical",
            ply,
            ply + 4,
            layer.len()
        );
    }
    eprintln!(
        "enumerated {} total positions up to ply {} in {:.2}s",
        total_positions,
        args.max_ply,
        t0.elapsed().as_secs_f64()
    );

    let model = Model::from_file(&args.model)?;
    let root_engine = Engine::new(
        model,
        EngineOptions::default().threads(1).tt_mib(args.tt_mib),
    )?;

    let leaf_layer = &layers[usize::from(args.max_ply)];
    let leaf_count = leaf_layer.len();
    let leaf_scores = vec![0i8; leaf_count];
    let leaf_scores_ptr = Mutex::new(leaf_scores);
    let next_idx = AtomicUsize::new(0);
    let done_cnt = AtomicUsize::new(0);
    let failure: Mutex<Option<String>> = Mutex::new(None);
    let eval_start = Instant::now();

    let mut worker_engines = Vec::with_capacity(threads);
    for _ in 0..threads {
        worker_engines
            .push(root_engine.fork(EngineOptions::default().threads(1).tt_mib(args.tt_mib))?);
    }
    drop(root_engine);

    eprintln!(
        "evaluating {} ply-{} boards with d={}@{}% on {} threads...",
        leaf_count, args.max_ply, args.depth, args.selectivity, threads
    );

    let req = SearchRequest::new(Goal::Depth(args.depth))
        .selectivity(sel)
        .skip_pv_recovery();

    std::thread::scope(|scope| {
        let next_ref = &next_idx;
        let done_ref = &done_cnt;
        let fail_ref = &failure;
        let scores_ref = &leaf_scores_ptr;
        let req_ref = &req;

        // 進捗レポータスレッド
        let reporter = scope.spawn(move || {
            loop {
                std::thread::sleep(Duration::from_secs(5));
                let done = done_ref.load(Ordering::Relaxed);
                let elapsed = eval_start.elapsed().as_secs_f64().max(1e-6);
                let rate = done as f64 / elapsed;
                let rem = leaf_count.saturating_sub(done) as f64 / rate.max(1e-6);
                eprintln!(
                    "  opening eval: {}/{} ({:.1}%) | {:.0} pos/s | elapsed {:.0}s | ETA {:.0}s",
                    done,
                    leaf_count,
                    100.0 * done as f64 / leaf_count.max(1) as f64,
                    rate,
                    elapsed,
                    rem
                );
                if done >= leaf_count || fail_ref.lock().unwrap().is_some() {
                    break;
                }
            }
        });

        for mut engine in worker_engines {
            scope.spawn(move || {
                const CHUNK: usize = 128;
                let mut local = Vec::with_capacity(CHUNK);
                loop {
                    if fail_ref.lock().unwrap().is_some() {
                        return;
                    }
                    let start = next_ref.fetch_add(CHUNK, Ordering::Relaxed);
                    if start >= leaf_count {
                        return;
                    }
                    let end = (start + CHUNK).min(leaf_count);
                    local.clear();
                    for &(p, o) in &leaf_layer[start..end] {
                        let b = Board::from_bits(p, o).expect("valid canonical board");
                        match engine.search(b, req_ref) {
                            Ok(res) => {
                                let sc = res.score.unwrap_or(0).clamp(-64, 64) as i8;
                                local.push(sc);
                            }
                            Err(e) => {
                                *fail_ref.lock().unwrap() = Some(format!("search failed: {e}"));
                                return;
                            }
                        }
                    }
                    {
                        let mut guard = scores_ref.lock().unwrap();
                        guard[start..end].copy_from_slice(&local);
                    }
                    done_ref.fetch_add(end - start, Ordering::Relaxed);
                }
            });
        }
        let _ = reporter.join();
    });

    if let Some(err) = failure.into_inner().unwrap() {
        return Err(err.into());
    }

    let leaf_scores = leaf_scores_ptr.into_inner().unwrap();
    // 末端スコアをチェックポイント保存しておく（後段の失敗時に再評価を省くため）
    let ckpt_path = args
        .out_dir
        .join(format!("leaf_scores_ply{:02}.bin", args.max_ply));
    {
        let raw_u8: Vec<u8> = leaf_scores.iter().map(|&s| s as u8).collect();
        fs::write(&ckpt_path, raw_u8)?;
    }
    let t_prop = Instant::now();
    let all_scores = propagate_opening_scores(&layers, leaf_scores)?;
    eprintln!(
        "propagated scores bottom-up in {:.2}s (initial root score = {:+})",
        t_prop.elapsed().as_secs_f64(),
        all_scores[0][0]
    );

    // opening.dgen 書き出し
    let dgen_path = args.out_dir.join("opening.dgen");
    {
        let mut out = BufWriter::with_capacity(1 << 20, File::create(&dgen_path)?);
        out.write_all(DGEN_MAGIC)?;
        for (ply, (layer, scs)) in layers.iter().zip(all_scores.iter()).enumerate() {
            for (&(player, opponent), &score) in layer.iter().zip(scs.iter()) {
                let rec = DgenRecord {
                    player,
                    opponent,
                    game_id: 0,
                    search_score: score,
                    final_score: 0,
                    flags: FLAG_SEARCH_ONLY,
                    meta: (ply as u8).min(15),
                };
                out.write_all(&rec.to_bytes())?;
            }
        }
        out.flush()?;
    }

    // ply08_seeds.bin 書き出し（max_ply < 8 の場合は max_ply を使用）
    let seed_ply = usize::from(args.max_ply.min(8));
    let seed_path = args.out_dir.join(format!("ply{:02}_seeds.bin", seed_ply));
    {
        let mut out = BufWriter::with_capacity(1 << 20, File::create(&seed_path)?);
        out.write_all(SEED_MAGIC)?;
        for (&(player, opponent), &score) in
            layers[seed_ply].iter().zip(all_scores[seed_ply].iter())
        {
            out.write_all(&player.to_le_bytes())?;
            out.write_all(&opponent.to_le_bytes())?;
            out.write_all(&[score as u8])?;
        }
        out.flush()?;
    }

    eprintln!(
        "wrote {} ({} records) and {} ({} seeds) in {:.1}s total",
        dgen_path.display(),
        total_positions,
        seed_path.display(),
        layers[seed_ply].len(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn load_seeds(path: &Path) -> Result<Vec<OpeningSeed>> {
    let mut input = BufReader::with_capacity(1 << 20, File::open(path)?);
    let mut magic = [0u8; SEED_MAGIC.len()];
    input.read_exact(&mut magic)?;
    if magic != SEED_MAGIC {
        return Err(format!("{}: invalid seed magic", path.display()).into());
    }
    let mut buf = Vec::new();
    input.read_to_end(&mut buf)?;
    if buf.len() % SEED_RECORD_SIZE != 0 {
        return Err(format!("{}: truncated seed file", path.display()).into());
    }
    let mut seeds = Vec::with_capacity(buf.len() / SEED_RECORD_SIZE);
    for chunk in buf.as_chunks::<SEED_RECORD_SIZE>().0 {
        let player = u64::from_le_bytes(chunk[0..8].try_into().unwrap());
        let opponent = u64::from_le_bytes(chunk[8..16].try_into().unwrap());
        let score = chunk[16] as i8;
        seeds.push(OpeningSeed {
            player,
            opponent,
            score,
        });
    }
    Ok(seeds)
}

fn load_xot_boards(path: &Path) -> Result<Vec<Board>> {
    let text = fs::read_to_string(path)?;
    let mut out = Vec::new();
    for line in text.lines() {
        let s = line.trim();
        if s.is_empty() || s.starts_with('#') {
            continue;
        }
        let bytes = s.as_bytes();
        if bytes.len() < 2 || bytes.len() % 2 != 0 {
            continue;
        }
        let mut board = Board::new();
        let mut ok = true;
        for pair in bytes.as_chunks::<2>().0 {
            if board.must_pass() {
                if let Ok(b) = board.play(Action::Pass) {
                    board = b;
                } else {
                    ok = false;
                    break;
                }
            }
            let Ok(txt) = std::str::from_utf8(pair) else {
                ok = false;
                break;
            };
            let Ok(sq) = txt.parse::<Square>() else {
                ok = false;
                break;
            };
            match board.play(Action::Place(sq)) {
                Ok(b) => board = b,
                Err(_) => {
                    ok = false;
                    break;
                }
            }
        }
        if ok && !board.is_terminal() && 64 - board.empty_count() == 12 {
            out.push(board.canonical());
        }
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug)]
struct KBand {
    k: u8,
    band_id: u8,
    cum_weight: f64,
}

fn parse_k_weights(spec: &str) -> Result<Vec<KBand>> {
    let mut entries = Vec::new();
    let mut total = 0.0f64;
    for (i, part) in spec.split(',').enumerate() {
        let (k_str, w_str) = part
            .trim()
            .split_once(':')
            .ok_or_else(|| format!("bad k_weights item `{part}`, expected K:W"))?;
        let k: u8 = k_str.trim().parse()?;
        let w: f64 = w_str.trim().parse()?;
        if !(10..=58).contains(&k) || !(w > 0.0 && w.is_finite()) {
            return Err(format!("invalid K:W `{part}`").into());
        }
        total += w;
        entries.push((k, (i as u8 + 1).min(15), total));
    }
    if entries.is_empty() {
        return Err("k_weights must not be empty".into());
    }
    Ok(entries
        .into_iter()
        .map(|(k, band_id, cum)| KBand {
            k,
            band_id,
            cum_weight: cum / total,
        })
        .collect())
}

fn choose_k_band(bands: &[KBand], u: f64) -> KBand {
    for &b in bands {
        if u <= b.cum_weight {
            return b;
        }
    }
    *bands.last().unwrap()
}

/// `d=4` の全合法手評価から「最善差 `delta` 以内・上位 `top_k` 手」を温度 `temp` の Softmax で 1 手選ぶ。
fn pick_perturbed_move(
    engine: &mut Engine,
    board: Board,
    delta: i32,
    top_k: usize,
    temp: f64,
    rng: &mut StdRng,
) -> Result<Action> {
    let req = SearchRequest::new(Goal::Depth(4))
        .selectivity(Selectivity::Full)
        .all_moves()
        .skip_pv_recovery();
    let res = engine.search(board, &req)?;
    if res.moves.is_empty() {
        return res
            .best_move
            .ok_or_else(|| "no legal move returned in perturbation".into());
    }
    let best_score = res.moves[0].score;
    let limit = top_k.max(1).min(res.moves.len());
    let mut cands: Vec<(Action, f64)> = Vec::with_capacity(limit);
    let inv_t = 1.0 / temp.max(0.05);
    let mut sum_w = 0.0f64;
    for m in res.moves.iter().take(limit) {
        if best_score - m.score <= delta {
            let w = ((f64::from(m.score - best_score)) * inv_t).exp();
            sum_w += w;
            cands.push((m.action, sum_w));
        }
    }
    if cands.is_empty() {
        return Ok(res.moves[0].action);
    }
    let r = rng.gen_range(0.0..sum_w);
    for &(act, cw) in &cands {
        if r <= cw {
            return Ok(act);
        }
    }
    Ok(cands.last().unwrap().0)
}

/// 1 対局を実行し、全レコード（11 手目〜終局）を `out` へ追加する。
#[allow(clippy::too_many_arguments)]
fn play_one_game(
    engine: &mut Engine,
    start_board: Board,
    game_id: u32,
    band: KBand,
    mid_depth: u8,
    sel: Selectivity,
    exact_empties: u8,
    selective_empties: u8,
    selective_endgame_sel: Selectivity,
    delta: i32,
    top_k: usize,
    temp: f64,
    pure_random_perturb: bool,
    skip_perturbed_search: bool,
    rng: &mut StdRng,
    out: &mut Vec<DgenRecord>,
) -> Result<()> {
    let mut board = start_board;
    let mut side: i8 = 1; // 初期開始局面の手番側を +1 とする

    // ランダム手を打つ手数（ply = stones - 4）を 8..K の中から選択
    let mut rand_plies: [u8; 2] = [255, 255];
    let (eff_delta, eff_top_k, eff_temp) = if band.k >= 50 {
        // K=50 帯は極端な崩壊を防ぐためランダム手なし・狭め許容
        (delta.min(3), top_k.min(3), temp.min(1.2))
    } else {
        let u: f64 = rng.r#gen();
        let n_rand = if u < 0.20 {
            0
        } else if u < 0.85 {
            1
        } else {
            2
        };
        let lo = 8u8;
        let hi = band.k;
        if n_rand >= 1 && hi > lo {
            let p1 = rng.gen_range(lo..hi);
            rand_plies[0] = p1;
            if n_rand >= 2 && hi - lo >= 2 {
                let mut p2 = rng.gen_range(lo..hi);
                if p2 == p1 {
                    p2 = lo + ((p1 - lo + 1) % (hi - lo));
                }
                rand_plies[1] = p2;
            }
        }
        (delta, top_k, temp)
    };

    let depth_bit = u8::from(mid_depth % 2 == 1) << 4;
    let meta = (band.band_id & 0x0F) | depth_bit;

    // 連続する手番間で直前手の置換表・PV を引き継ぎ（`reuse_pv`）、中盤の浅い準備反復（d5/6..9/10）や
    // 終盤移行時の重複ステージを省略する。完全読み（`exact_req`）は終局までの検証済み PV を復元して
    // 残り手番（e19..1）の再探索を丸ごと省くため `skip_pv_recovery` を外す。
    let mid_req = SearchRequest::new(Goal::Depth(mid_depth))
        .selectivity(sel)
        .reuse_pv()
        .skip_pv_recovery();
    let sel_end_req = SearchRequest::new(Goal::Endgame)
        .selectivity(selective_endgame_sel)
        .reuse_pv()
        .skip_pv_recovery();
    let exact_req = SearchRequest::new(Goal::Endgame).reuse_pv();

    // K 以降の空き > exact_empties 局面を一時保持（終局時に final_score を埋める）
    let mut pending_serious: Vec<(Board, i8, i8)> = Vec::with_capacity(32);

    while !board.is_terminal() {
        if board.must_pass() {
            board = board.play(Action::Pass).map_err(|e| e.to_string())?;
            side = -side;
            continue;
        }
        let empties = board.empty_count();
        let stones = 64 - empties;
        let ply = stones - 4;

        if ply < band.k {
            // 揺らぎフェーズ：`skip_perturbed_search` が無効な場合のみ 11 手目以降を探索記録する
            if !skip_perturbed_search && ply >= 11 {
                if empties <= exact_empties {
                    let res = engine.search(board, &exact_req)?;
                    let sc = res.score.unwrap_or(0).clamp(-64, 64) as i8;
                    out.push(DgenRecord {
                        player: board.player_bits(),
                        opponent: board.opponent_bits(),
                        game_id,
                        search_score: sc,
                        final_score: sc,
                        flags: FLAG_EXACT,
                        meta,
                    });
                } else {
                    let res = engine.search(board, &mid_req)?;
                    let sc = res.score.unwrap_or(0).clamp(-64, 64) as i8;
                    out.push(DgenRecord {
                        player: board.player_bits(),
                        opponent: board.opponent_bits(),
                        game_id,
                        search_score: sc,
                        final_score: 0,
                        flags: FLAG_SEARCH_ONLY,
                        meta,
                    });
                }
            }
            // 着手選択
            let action = if pure_random_perturb || ply == rand_plies[0] || ply == rand_plies[1] {
                let moves: Vec<Square> = board.legal_moves().into_iter().collect();
                Action::Place(moves[rng.gen_range(0..moves.len())])
            } else {
                pick_perturbed_move(engine, board, eff_delta, eff_top_k, eff_temp, rng)?
            };
            board = board.play(action).map_err(|e| e.to_string())?;
            side = -side;
        } else {
            // ガチ対局フェーズ（揺らぎゼロ）
            if empties <= exact_empties {
                let res = engine.search(board, &exact_req)?;
                let sc = res.score.unwrap_or(0).clamp(-64, 64) as i8;
                // 完全読みで終局まで検証済みの PV が得られた場合、PV 上の各局面は
                // 全幅探索の帰納法により厳密値 `±sc` が数学的に保証されるため、
                // 残り全手（e19..1）の `engine.search` 呼び出しを省略してそのまま記録する。
                if res.is_solved() && res.pv_final_score(board) == Some(i32::from(sc)) {
                    let mut cur_sc = sc;
                    for &act in &res.pv {
                        if !board.must_pass() {
                            out.push(DgenRecord {
                                player: board.player_bits(),
                                opponent: board.opponent_bits(),
                                game_id,
                                search_score: cur_sc,
                                final_score: cur_sc,
                                flags: FLAG_EXACT,
                                meta,
                            });
                        }
                        board = board.play(act).map_err(|e| e.to_string())?;
                        side = -side;
                        cur_sc = -cur_sc;
                    }
                    continue;
                }
                let action = res.best_move.ok_or("exact search returned no best_move")?;
                out.push(DgenRecord {
                    player: board.player_bits(),
                    opponent: board.opponent_bits(),
                    game_id,
                    search_score: sc,
                    final_score: sc,
                    flags: FLAG_EXACT,
                    meta,
                });
                board = board.play(action).map_err(|e| e.to_string())?;
                side = -side;
            } else if empties <= selective_empties {
                let res = engine.search(board, &sel_end_req)?;
                let sc = res.score.unwrap_or(0).clamp(-64, 64) as i8;
                let action = res
                    .best_move
                    .ok_or("selective endgame search returned no best_move")?;
                pending_serious.push((board, sc, side));
                board = board.play(action).map_err(|e| e.to_string())?;
                side = -side;
            } else {
                let res = engine.search(board, &mid_req)?;
                let sc = res.score.unwrap_or(0).clamp(-64, 64) as i8;
                let action = res
                    .best_move
                    .ok_or("midgame search returned no best_move")?;
                pending_serious.push((board, sc, side));
                board = board.play(action).map_err(|e| e.to_string())?;
                side = -side;
            }
        }
    }

    // 終局時の初期手番（side == +1）視点の最終石差を算出してガチ対局中盤へ反映
    let root_final = i32::from(side) * board.final_score();
    for (b, search_score, b_side) in pending_serious {
        let final_score = (i32::from(b_side) * root_final).clamp(-64, 64) as i8;
        out.push(DgenRecord {
            player: b.player_bits(),
            opponent: b.opponent_bits(),
            game_id,
            search_score,
            final_score,
            flags: FLAG_BOTH,
            meta,
        });
    }
    Ok(())
}

pub fn run_generate_selfplay(args: GenerateSelfplayArgs) -> Result<()> {
    if !(2..=60).contains(&args.mid_depth) {
        return Err(format!("invalid --mid-depth {}: expected 2..=60", args.mid_depth).into());
    }
    let sel = parse_selectivity(args.selectivity)?;
    let sel_end_sel = parse_selectivity(args.selective_endgame_pct)?;
    let bands = parse_k_weights(&args.k_weights)?;
    let threads = default_threads(args.threads);
    fs::create_dir_all(&args.out_dir)?;

    let all_seeds = load_seeds(&args.seeds)?;
    if all_seeds.is_empty() {
        return Err("seed file is empty".into());
    }
    let mut balanced_boards: Vec<Board> = all_seeds
        .iter()
        .filter(|s| s.score.abs() <= args.balanced_max_abs)
        .filter_map(|s| Board::from_bits(s.player, s.opponent))
        .collect();
    if let Some(xot_path) = &args.xot {
        let xot_boards = load_xot_boards(xot_path)?;
        eprintln!(
            "loaded {} XOT 8-ply boards from {}",
            xot_boards.len(),
            xot_path.display()
        );
        balanced_boards.extend(xot_boards);
    }
    let all_boards: Vec<Board> = all_seeds
        .iter()
        .filter_map(|s| Board::from_bits(s.player, s.opponent))
        .collect();
    if balanced_boards.is_empty() {
        balanced_boards = all_boards.clone();
    }
    eprintln!(
        "seeds: {} total, {} balanced (|score|<={}) | bands: {:?} | threads: {} | games: {}",
        all_boards.len(),
        balanced_boards.len(),
        args.balanced_max_abs,
        bands.iter().map(|b| b.k).collect::<Vec<_>>(),
        threads,
        args.games
    );

    let model = Model::from_file(&args.model)?;
    // 独立した `threads(1)` ワーカーを `threads` 本並走させるため、`cache_threads(threads)` を渡して
    // 各ワーカーのローカルキャッシュ（Deep/Mid/Eval/Shallow）を L3 キャッシュに収まるサイズへ抑える。
    let worker_opts = EngineOptions::default()
        .threads(1)
        .tt_mib(args.tt_mib)
        .cache_threads(threads);
    let root_engine = Engine::new(model, worker_opts)?;
    let mut worker_engines = Vec::with_capacity(threads);
    for _ in 0..threads {
        worker_engines.push(root_engine.fork(worker_opts)?);
    }
    drop(root_engine);

    let all_boards = Arc::new(all_boards);
    let balanced_boards = Arc::new(balanced_boards);
    let bands = Arc::new(bands);
    let next_game = AtomicU64::new(0);
    let done_games = AtomicU64::new(0);
    let done_records = AtomicU64::new(0);
    let stop = Arc::new(AtomicBool::new(false));
    {
        let stop_flag = Arc::clone(&stop);
        let _ = ctrlc::set_handler(move || {
            stop_flag.store(true, Ordering::Relaxed);
        });
    }
    let failure: Mutex<Option<String>> = Mutex::new(None);
    let t0 = Instant::now();

    std::thread::scope(|scope| {
        let next_ref = &next_game;
        let done_g_ref = &done_games;
        let done_r_ref = &done_records;
        let stop_ref = &stop;
        let fail_ref = &failure;
        let total_games = args.games;

        let reporter = scope.spawn(move || {
            let mut last_report = Instant::now();
            loop {
                std::thread::sleep(Duration::from_millis(500));
                let g = done_g_ref.load(Ordering::Relaxed);
                let stopping = stop_ref.load(Ordering::Relaxed);
                let failed = fail_ref.lock().unwrap().is_some();
                if last_report.elapsed() >= Duration::from_secs(10)
                    || g >= total_games
                    || stopping
                    || failed
                {
                    last_report = Instant::now();
                    let r = done_r_ref.load(Ordering::Relaxed);
                    let dt = t0.elapsed().as_secs_f64().max(1e-6);
                    let g_rate = g as f64 / dt;
                    let r_rate = r as f64 / dt;
                    let eta = total_games.saturating_sub(g) as f64 / g_rate.max(1e-6);
                    eprintln!(
                        "  selfplay: {}/{} games ({:.1}%) | {} records | {:.1} games/s ({:.0} pos/s) | elapsed {:.0}s | ETA {:.0}s",
                        g,
                        total_games,
                        100.0 * g as f64 / total_games.max(1) as f64,
                        r,
                        g_rate,
                        r_rate,
                        dt,
                        eta
                    );
                }
                if g >= total_games || stopping || failed {
                    break;
                }
            }
        });

        for (wid, mut engine) in worker_engines.into_iter().enumerate() {
            let all_b = Arc::clone(&all_boards);
            let bal_b = Arc::clone(&balanced_boards);
            let bands = Arc::clone(&bands);
            let shard_path = args
                .out_dir
                .join(format!("selfplay_s{}_w{:02}.dgen", args.seed, wid));
            let base_seed = args.seed;
            let gid_off = args.game_id_offset;
            let exact_emp = args.exact_empties;
            let sel_emp = args.selective_empties;
            let bal_ratio = args.balanced_ratio;
            let delta = args.delta;
            let top_k = args.top_k;
            let temp = args.temp;
            let mid_depth_hi = args.mid_depth;
            let pure_rand = args.pure_random_perturb;
            let skip_pert = args.skip_perturbed_search;

            scope.spawn(move || {
                let file = match File::create(&shard_path) {
                    Ok(f) => f,
                    Err(e) => {
                        *fail_ref.lock().unwrap() = Some(format!("{}: {e}", shard_path.display()));
                        return;
                    }
                };
                let mut writer = BufWriter::with_capacity(1 << 20, file);
                if let Err(e) = writer.write_all(DGEN_MAGIC) {
                    *fail_ref.lock().unwrap() = Some(format!("{}: {e}", shard_path.display()));
                    return;
                }
                let mut rng = StdRng::seed_from_u64(splitmix64(
                    base_seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (wid as u64 + 1),
                ));
                let mut buf: Vec<DgenRecord> = Vec::with_capacity(64);
                let mut local_games = 0u64;

                loop {
                    if stop_ref.load(Ordering::Relaxed) || fail_ref.lock().unwrap().is_some() {
                        break;
                    }
                    let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= total_games {
                        break;
                    }
                    let game_id = gid_off.wrapping_add(idx as u32).wrapping_add(1);
                    let game_id = if game_id == 0 { 1 } else { game_id };
                    let band = choose_k_band(&bands, rng.r#gen());
                    let mid_depth = if idx.is_multiple_of(2) {
                        mid_depth_hi
                    } else {
                        mid_depth_hi - 1
                    };
                    let start_board = if rng.r#gen::<f64>() < bal_ratio {
                        bal_b[rng.gen_range(0..bal_b.len())]
                    } else {
                        all_b[rng.gen_range(0..all_b.len())]
                    };

                    buf.clear();
                    if let Err(e) = play_one_game(
                        &mut engine,
                        start_board,
                        game_id,
                        band,
                        mid_depth,
                        sel,
                        exact_emp,
                        sel_emp,
                        sel_end_sel,
                        delta,
                        top_k,
                        temp,
                        pure_rand,
                        skip_pert,
                        &mut rng,
                        &mut buf,
                    ) {
                        *fail_ref.lock().unwrap() = Some(format!("game {game_id} failed: {e}"));
                        break;
                    }
                    for rec in &buf {
                        if let Err(e) = writer.write_all(&rec.to_bytes()) {
                            *fail_ref.lock().unwrap() =
                                Some(format!("{}: {e}", shard_path.display()));
                            return;
                        }
                    }
                    done_g_ref.fetch_add(1, Ordering::Relaxed);
                    done_r_ref.fetch_add(buf.len() as u64, Ordering::Relaxed);
                    local_games += 1;
                    if local_games.is_multiple_of(64) {
                        let _ = writer.flush();
                    }
                }
                let _ = writer.flush();
            });
        }
        let _ = reporter.join();
    });

    if let Some(err) = failure.into_inner().unwrap() {
        return Err(err.into());
    }
    let dt = t0.elapsed().as_secs_f64();
    let total_g = done_games.load(Ordering::Relaxed);
    let total_r = done_records.load(Ordering::Relaxed);
    if stop.load(Ordering::Relaxed) {
        eprintln!(
            "selfplay stopped gracefully by signal: {}/{} games, {} records flushed in {:.1}s",
            total_g, args.games, total_r, dt
        );
    } else {
        eprintln!(
            "selfplay complete: {} games, {} records in {:.1}s ({:.1} games/s, {:.0} pos/s)",
            total_g,
            total_r,
            dt,
            total_g as f64 / dt.max(1e-6),
            total_r as f64 / dt.max(1e-6)
        );
    }
    Ok(())
}

fn collect_dgen_files(inputs: &[PathBuf]) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for p in inputs {
        if p.is_file() {
            files.push(p.clone());
        } else if p.is_dir() {
            let mut entries: Vec<PathBuf> = fs::read_dir(p)?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|path| path.extension().and_then(|s| s.to_str()) == Some("dgen"))
                .collect();
            entries.sort();
            files.extend(entries);
        } else {
            return Err(format!("{}: path does not exist", p.display()).into());
        }
    }
    if files.is_empty() {
        return Err("no .dgen files found in --input".into());
    }
    Ok(files)
}

#[derive(Clone, Copy, Default)]
struct Accum {
    exact_sum: i64,
    exact_cnt: u32,
    both_search_sum: i64,
    both_final_sum: i64,
    both_cnt: u32,
    search_only_sum: i64,
    search_only_cnt: u32,
}

impl Accum {
    fn add(&mut self, rec: DgenRecord) {
        match rec.flags {
            FLAG_EXACT => {
                self.exact_sum += i64::from(rec.search_score);
                self.exact_cnt += 1;
            }
            FLAG_BOTH => {
                self.both_search_sum += i64::from(rec.search_score);
                self.both_final_sum += i64::from(rec.final_score);
                self.both_cnt += 1;
            }
            _ => {
                self.search_only_sum += i64::from(rec.search_score);
                self.search_only_cnt += 1;
            }
        }
    }

    fn resolve(self, blend_search: f64, include_search_only: bool) -> Option<i8> {
        if self.exact_cnt > 0 {
            let v = (self.exact_sum as f64 / f64::from(self.exact_cnt)).round();
            return Some(v.clamp(-64.0, 64.0) as i8);
        }
        let mut weighted_sum = 0.0f64;
        let mut total_cnt = 0.0f64;
        if self.both_cnt > 0 {
            let s = self.both_search_sum as f64;
            let f = self.both_final_sum as f64;
            weighted_sum += blend_search * s + (1.0 - blend_search) * f;
            total_cnt += f64::from(self.both_cnt);
        }
        if include_search_only && self.search_only_cnt > 0 {
            weighted_sum += self.search_only_sum as f64;
            total_cnt += f64::from(self.search_only_cnt);
        }
        if total_cnt == 0.0 {
            return None;
        }
        let v = (weighted_sum / total_cnt).round();
        Some(v.clamp(-64.0, 64.0) as i8)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Split {
    Train,
    Valid,
    Test,
}

fn assign_split(game_id: u32, key: (u64, u64), valid_permille: u32, test_permille: u32) -> Split {
    let h = if game_id == 0 {
        hash_board_key(key)
    } else {
        splitmix64(u64::from(game_id))
    };
    let bucket = (h % 1000) as u32;
    if bucket < test_permille {
        Split::Test
    } else if bucket < test_permille + valid_permille {
        Split::Valid
    } else {
        Split::Train
    }
}

fn write_rd_file(path: &Path, records: &[((u64, u64), i8)]) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut out = BufWriter::with_capacity(1 << 20, File::create(path)?);
    out.write_all(rd::MAGIC)?;
    for &((p, o), val) in records {
        out.write_all(&p.to_le_bytes())?;
        out.write_all(&o.to_le_bytes())?;
        out.write_all(&i16::from(val).to_le_bytes())?;
    }
    out.flush()
}

#[derive(Serialize)]
struct PhaseReport {
    phase: u8,
    stones: u8,
    raw_total: u64,
    raw_exact: u64,
    raw_both: u64,
    raw_search_only: u64,
    train: usize,
    valid: usize,
    test: usize,
    mean_abs_train: f64,
}

#[derive(Serialize)]
struct DatasetSummary {
    blend_search: f64,
    include_perturbed_midgame: bool,
    extreme_threshold: i8,
    extreme_keep: f64,
    valid_permille: u32,
    test_permille: u32,
    total_raw: u64,
    total_train: usize,
    total_valid: usize,
    total_test: usize,
    phases: Vec<PhaseReport>,
}

pub fn run_build_dataset(args: BuildDatasetArgs) -> Result<()> {
    if !(0.0..=1.0).contains(&args.blend_search) {
        return Err("blend_search must be within 0.0..=1.0".into());
    }
    if !(0.0..=1.0).contains(&args.extreme_keep) {
        return Err("extreme_keep must be within 0.0..=1.0".into());
    }
    if args.valid_permille + args.test_permille >= 1000 {
        return Err("valid_permille + test_permille must be < 1000".into());
    }

    let files = collect_dgen_files(&args.input)?;
    fs::create_dir_all(&args.out_dir)?;
    let tmp_dir = args.out_dir.join(".tmp_buckets");
    if tmp_dir.exists() {
        fs::remove_dir_all(&tmp_dir)?;
    }
    fs::create_dir_all(&tmp_dir)?;

    let t0 = Instant::now();
    eprintln!(
        "pass 1: partitioning {} .dgen file(s) into 60 stone buckets...",
        files.len()
    );

    // 60 石数バケット（4..=63 石）へストリーミング振り分け
    let mut writers: Vec<BufWriter<File>> = Vec::with_capacity(60);
    for phase in 0..60u8 {
        let p = tmp_dir.join(format!("phase_{phase:02}.raw"));
        writers.push(BufWriter::with_capacity(64 * 1024, File::create(p)?));
    }

    let mut total_raw = 0u64;
    let mut skipped_corrupt = 0u64;
    let mut raw_buf = [0u8; DGEN_RECORD_SIZE];
    for path in &files {
        let mut reader = BufReader::with_capacity(1 << 20, File::open(path)?);
        let mut magic = [0u8; DGEN_MAGIC.len()];
        if reader.read_exact(&mut magic).is_err() || magic != DGEN_MAGIC {
            return Err(format!("{}: not a DFTGENDAT1 file", path.display()).into());
        }
        loop {
            match reader.read_exact(&mut raw_buf) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
                Err(e) => return Err(e.into()),
            }
            let rec = DgenRecord::from_bytes(&raw_buf);
            let Some(board) = Board::from_bits(rec.player, rec.opponent) else {
                skipped_corrupt += 1;
                continue;
            };
            let stones = 64 - board.empty_count();
            if !(4..=63).contains(&stones) {
                skipped_corrupt += 1;
                continue;
            }
            writers[usize::from(stones - 4)].write_all(&raw_buf)?;
            total_raw += 1;
        }
    }
    for w in &mut writers {
        w.flush()?;
    }
    drop(writers);

    eprintln!(
        "pass 1 done: {} raw records partitioned ({} skipped) in {:.1}s",
        total_raw,
        skipped_corrupt,
        t0.elapsed().as_secs_f64()
    );

    let phases: Vec<u8> = (0..60).collect();
    let reports: Mutex<Vec<PhaseReport>> = Mutex::new(Vec::with_capacity(60));
    let out_dir = &args.out_dir;
    let tmp_ref = &tmp_dir;

    crate::for_each_parallel(&phases, args.threads.max(1), |&phase| {
        let stones = phase + 4;
        let raw_path = tmp_ref.join(format!("phase_{phase:02}.raw"));
        let mut reader = BufReader::with_capacity(1 << 20, File::open(&raw_path)?);
        let mut raw_buf = [0u8; DGEN_RECORD_SIZE];

        let mut train_map: HashMap<(u64, u64), Accum> = HashMap::new();
        let mut valid_map: HashMap<(u64, u64), Accum> = HashMap::new();
        let mut test_map: HashMap<(u64, u64), Accum> = HashMap::new();
        let mut raw_total = 0u64;
        let mut raw_exact = 0u64;
        let mut raw_both = 0u64;
        let mut raw_search_only = 0u64;

        loop {
            match reader.read_exact(&mut raw_buf) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
                Err(e) => return Err(e.into()),
            }
            let rec = DgenRecord::from_bytes(&raw_buf);
            let board = Board::from_bits(rec.player, rec.opponent).expect("validated board");
            let key = board_key(board);
            raw_total += 1;
            match rec.flags {
                FLAG_EXACT => raw_exact += 1,
                FLAG_BOTH => raw_both += 1,
                _ => raw_search_only += 1,
            }
            let split = assign_split(rec.game_id, key, args.valid_permille, args.test_permille);
            let map = match split {
                Split::Train => &mut train_map,
                Split::Valid => &mut valid_map,
                Split::Test => &mut test_map,
            };
            map.entry(key).or_default().add(rec);
        }
        drop(reader);
        let _ = fs::remove_file(&raw_path);

        // リーク完全防止：valid/test に現れた正規形盤面は train から除外、test に現れた盤面は valid から除外
        valid_map.retain(|k, _| !test_map.contains_key(k));
        train_map.retain(|k, _| !valid_map.contains_key(k) && !test_map.contains_key(k));

        let include_so = stones <= 23 || args.include_perturbed_midgame;
        let keep_thresh = (args.extreme_keep * 10_000.0).round() as u64;

        let finalize_map = |map: HashMap<(u64, u64), Accum>,
                            apply_thinning: bool,
                            cap: Option<usize>,
                            salt: u64|
         -> Vec<((u64, u64), i8)> {
            let mut vec = Vec::with_capacity(map.len());
            for (key, acc) in map {
                let Some(val) = acc.resolve(args.blend_search, include_so) else {
                    continue;
                };
                if apply_thinning
                    && stones >= 15
                    && val.abs() > args.extreme_threshold
                    && (hash_board_key(key) % 10_000) >= keep_thresh
                {
                    continue;
                }
                vec.push((key, val));
            }
            let mut rng = StdRng::seed_from_u64(splitmix64(args.seed ^ u64::from(stones) ^ salt));
            vec.shuffle(&mut rng);
            if let Some(limit) = cap
                && vec.len() > limit
            {
                vec.truncate(limit);
            }
            vec
        };

        let train_vec = finalize_map(train_map, true, args.max_per_phase, 0x1111);
        let valid_vec = finalize_map(valid_map, false, None, 0x2222);
        let test_vec = finalize_map(test_map, false, None, 0x3333);

        let mean_abs_train = if train_vec.is_empty() {
            0.0
        } else {
            train_vec
                .iter()
                .map(|&(_, v)| f64::from(v.abs()))
                .sum::<f64>()
                / train_vec.len() as f64
        };

        write_rd_file(&rd::path(out_dir, stones, "train"), &train_vec)?;
        write_rd_file(&rd::path(out_dir, stones, "valid"), &valid_vec)?;
        write_rd_file(&rd::path(out_dir, stones, "test"), &test_vec)?;

        reports.lock().unwrap().push(PhaseReport {
            phase,
            stones,
            raw_total,
            raw_exact,
            raw_both,
            raw_search_only,
            train: train_vec.len(),
            valid: valid_vec.len(),
            test: test_vec.len(),
            mean_abs_train,
        });
        Ok(())
    })?;

    let _ = fs::remove_dir_all(&tmp_dir);
    let mut phases_out = reports.into_inner().unwrap();
    phases_out.sort_by_key(|r| r.phase);

    let total_train: usize = phases_out.iter().map(|r| r.train).sum();
    let total_valid: usize = phases_out.iter().map(|r| r.valid).sum();
    let total_test: usize = phases_out.iter().map(|r| r.test).sum();

    let summary = DatasetSummary {
        blend_search: args.blend_search,
        include_perturbed_midgame: args.include_perturbed_midgame,
        extreme_threshold: args.extreme_threshold,
        extreme_keep: args.extreme_keep,
        valid_permille: args.valid_permille,
        test_permille: args.test_permille,
        total_raw,
        total_train,
        total_valid,
        total_test,
        phases: phases_out,
    };
    let summary_path = args.out_dir.join("summary.json");
    fs::write(&summary_path, serde_json::to_string_pretty(&summary)?)?;

    eprintln!(
        "build-dataset complete in {:.1}s: raw={} -> train={} valid={} test={} (summary: {})",
        t0.elapsed().as_secs_f64(),
        total_raw,
        total_train,
        total_valid,
        total_test,
        summary_path.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use deft_reversi_engine::{PatternModel, ProbCutSigmas, legacy_main_rules};

    fn test_engine() -> Engine {
        let model = Model::from_pattern(PatternModel::zero())
            .with_calibration(legacy_main_rules(), ProbCutSigmas::NORMAL)
            .unwrap();
        Engine::new(model, EngineOptions::default().threads(1).tt_mib(1)).unwrap()
    }

    #[test]
    fn opening_enumeration_counts_match_known_canonical_perft() {
        let layers = enumerate_opening_layers(6);
        let counts: Vec<usize> = layers.iter().map(Vec::len).collect();
        assert_eq!(counts, [1, 1, 3, 14, 60, 322, 1773]);
    }

    #[test]
    fn opening_propagation_handles_ply8_pass_and_ply9_wipeout() {
        let layers = enumerate_opening_layers(9);
        assert!(layers[9].len() > 400_000);
        let leaf_scores = vec![0i8; layers[9].len()];
        let all = propagate_opening_scores(&layers, leaf_scores).unwrap();
        assert_eq!(all.len(), 10);
        // 8 手目シードにパス強制局面や終局局面が混ざっていないことを検証
        for &(p, o) in &layers[8] {
            let b = Board::from_bits(p, o).unwrap();
            assert!(!b.is_terminal() && !b.must_pass());
        }
    }

    #[test]
    fn opening_propagation_negamax_is_exact() {
        let layers = enumerate_opening_layers(3);
        let leaf_scores: Vec<i8> = (0..layers[3].len()).map(|i| (i as i8) * 2 - 12).collect();
        let all = propagate_opening_scores(&layers, leaf_scores.clone()).unwrap();
        assert_eq!(all[3], leaf_scores);
        for ply in 0..3 {
            for (idx, &(p, o)) in layers[ply].iter().enumerate() {
                let b = Board::from_bits(p, o).unwrap();
                let expected = b
                    .legal_moves()
                    .into_iter()
                    .map(|sq| {
                        let c = b.play(Action::Place(sq)).unwrap();
                        let ci = layers[ply + 1].binary_search(&board_key(c)).unwrap();
                        -all[ply + 1][ci]
                    })
                    .max()
                    .unwrap();
                assert_eq!(all[ply][idx], expected);
            }
        }
    }

    #[test]
    fn selfplay_final_score_sign_and_build_dataset_anti_leak() {
        let mut engine = test_engine();
        let bands = parse_k_weights("20:1.0,30:0.67").unwrap();
        let mut rng = StdRng::seed_from_u64(42);
        let layers = enumerate_opening_layers(8);
        let start = Board::from_bits(layers[8][0].0, layers[8][0].1).unwrap();

        let mut recs = Vec::new();
        for g in 1..=4u32 {
            let band = choose_k_band(&bands, rng.r#gen());
            play_one_game(
                &mut engine,
                start,
                g,
                band,
                if g % 2 == 0 { 2 } else { 1 },
                Selectivity::Percent83,
                4,
                0,
                Selectivity::Percent95,
                6,
                4,
                2.0,
                false,
                false,
                &mut rng,
                &mut recs,
            )
            .unwrap();
        }
        assert!(!recs.is_empty());

        // `pure_random_perturb + skip_perturbed_search` では `FLAG_SEARCH_ONLY` が出ず、
        // `K` 手目以降の `FLAG_BOTH` / `FLAG_EXACT` のみが記録されることを検証
        let mut skip_recs = Vec::new();
        for g in 1..=4u32 {
            let band = choose_k_band(&bands, rng.r#gen());
            play_one_game(
                &mut engine,
                start,
                g,
                band,
                2,
                Selectivity::Percent83,
                4,
                0,
                Selectivity::Percent95,
                6,
                4,
                2.0,
                true,
                true,
                &mut rng,
                &mut skip_recs,
            )
            .unwrap();
        }
        assert!(!skip_recs.is_empty());
        assert!(skip_recs.iter().all(|r| r.flags != FLAG_SEARCH_ONLY));
        // EXACT レコードは search_score == final_score かつ有効範囲であり、
        // 検証済み PV 展開で生成された各局面が独立した完全読み値と完全一致することを検証
        for r in &recs {
            assert!((-64..=64).contains(&r.search_score));
            assert!((-64..=64).contains(&r.final_score));
            if r.flags == FLAG_EXACT {
                assert_eq!(r.search_score, r.final_score);
                let b = Board::from_bits(r.player, r.opponent).unwrap();
                let exact = engine
                    .search(b, &SearchRequest::new(Goal::Endgame))
                    .unwrap()
                    .score
                    .unwrap();
                assert_eq!(i32::from(r.search_score), exact);
            }
        }

        // build-dataset の重複排除・リーク防止・.rd ラウンドトリップ検証
        let dir = crate::test_dir("datagen_e2e");
        let dgen_path = dir.join("sample.dgen");
        {
            let mut f = File::create(&dgen_path).unwrap();
            f.write_all(DGEN_MAGIC).unwrap();
            for r in &recs {
                f.write_all(&r.to_bytes()).unwrap();
            }
            // 同一局面を別 game_id でも重複投入してリーク除外をテスト
            let mut dup = recs[0];
            dup.game_id = 999_999;
            f.write_all(&dup.to_bytes()).unwrap();
        }
        let out_dir = dir.join("rd_out");
        run_build_dataset(BuildDatasetArgs {
            input: vec![dgen_path],
            out_dir: out_dir.clone(),
            blend_search: 0.3,
            include_perturbed_midgame: true,
            extreme_threshold: 48,
            extreme_keep: 1.0,
            valid_permille: 250,
            test_permille: 250,
            max_per_phase: None,
            seed: 7,
            threads: 2,
        })
        .unwrap();

        // 全フェーズで train/valid/test に正規形盤面の重複がゼロであることを検証
        for stones in 4..=63u8 {
            let tr = rd::read(&rd::path(&out_dir, stones, "train"), stones).unwrap();
            let va = rd::read(&rd::path(&out_dir, stones, "valid"), stones).unwrap();
            let te = rd::read(&rd::path(&out_dir, stones, "test"), stones).unwrap();
            let va_set: std::collections::HashSet<_> =
                va.iter().map(|r| board_key(r.board)).collect();
            let te_set: std::collections::HashSet<_> =
                te.iter().map(|r| board_key(r.board)).collect();
            for r in &tr {
                let k = board_key(r.board);
                assert!(!va_set.contains(&k), "leak between train and valid");
                assert!(!te_set.contains(&k), "leak between train and test");
            }
            for r in &va {
                assert!(!te_set.contains(&board_key(r.board)), "leak valid/test");
            }
        }
        let _ = fs::remove_dir_all(dir);
    }
}
