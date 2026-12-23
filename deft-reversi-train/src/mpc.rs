//! モデルの Multi-ProbCut（MPC）パラメータを調整（校正）するモジュール。
//!
//! ProbCut（MPC）はまず「浅い探索」を行って「深い探索」のスコアを一次式
//! `deep ≈ slope * shallow + intercept` で予測し、その予測値が探索窓（α-β 窓）から
//! `sigma * deviation` 以上外れていて見込みがないと判断した手を早めに切り落とす（枝刈りする）手法である。
//! 予測の傾き・切片・ばらつき（`deviation`）は評価関数モデルの精度によって変わるため、
//! モデルごとに実測データから校正する必要がある。
//!
//! - **中盤ルール**（空きマス `empties`、探索深さ `depth`）: 深さ `4..=max_depth` を実際に探索して計測し、
//!   全同偶奇ペア `(empties, depth, shallow_depth)` の `ln(deviation)` を
//!   `[1, empties, ln(depth - shallow_depth), ln(shallow_depth + 1)]` で対数線形回帰して全深さへ外挿する。
//! - **終盤ルール**（完全読み）: 実測した完全読みスコアと浅い深さ `s` の評価値ペアから、
//!   浅い深さ `s` の偶奇別に空きマス `e` と浅い深さ `s` の数式（[`ExactFormula`]）をフィットする。
//!   `slope` と `intercept` は `(e, s)` の一次関数（実測範囲で頭打ち）、
//!   `ln(deviation) = c0 + c1·ln(e − s) + c2·ln(s + 1)` としてフィッティングする。
//!   これにより `e > 24` の深い終盤でも `e − s` の増大に対して飽和せず、[`exact_shallow`] で選んだ浅い深さへ滑らかに外挿できる。
use crate::{Result, for_each_parallel, rd};
use clap::Args;
use deft_reversi_engine::{
    Board, Engine, EngineOptions, Goal, Model, ProbCutRule, ProbCutSigmas, SearchRequest,
};
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashSet},
    fmt::Write as _,
    fs,
    io::Write as _,
    path::{Path, PathBuf},
    sync::Mutex,
};

/// `mpc` サブコマンドの CLI 引数。
#[derive(Args, Debug)]
pub struct MpcArgs {
    /// 校正対象のモデルファイル（エンジンが読み込める任意の形式）。
    #[arg(short, long)]
    model: PathBuf,
    /// データセットディレクトリ（`--split` から局面を取得）。`--fit-only` 時は不要。
    #[arg(long, required_unless_present = "fit_only")]
    data: Option<PathBuf>,
    /// 局面を取得するデータセット分割名。
    #[arg(long, default_value = "valid")]
    split: String,
    /// `positions.tsv`, `cells.tsv`, `tails.tsv`, `rules.json`, `model.dpr2`
    /// （校正パラメータを埋め込んだモデル）の出力先ディレクトリ。
    #[arg(long)]
    out: PathBuf,
    /// 空きマス数ごとの計測局面数。
    #[arg(long, default_value_t = 64)]
    positions: usize,
    /// 計測対象の空きマス数範囲（両端含む）。
    #[arg(long, default_value = "12..=52")]
    empties: EmptiesRange,
    /// 実測する最大探索深さ（`empties - 1` でも上限制限される）。
    #[arg(long, default_value_t = 14)]
    max_depth: u8,
    /// 完全読みも併せて実測する空きマス数範囲（両端含む）。
    #[arg(long, default_value = "12..=24")]
    exact_empties: EmptiesRange,
    /// 探索を行わず、既存の `--out/positions.tsv` からルールのみを再フィッティングする。
    #[arg(long)]
    fit_only: bool,
    /// 局面抽出の乱数シード。
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// 並列計測スレッド数。
    #[arg(short, long)]
    threads: Option<usize>,
}

/// 空きマス数範囲 `a..=b`（または両端含む `a..b`、単一値 `a`）。有効範囲は `1..=60`。
#[derive(Clone, Copy, Debug)]
pub struct EmptiesRange {
    first: u8,
    last: u8,
}

impl std::str::FromStr for EmptiesRange {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, String> {
        let (a, b) = match s.split_once("..") {
            Some((a, b)) => (a, b.strip_prefix('=').unwrap_or(b)),
            None => (s, s),
        };
        let parse = |x: &str| {
            x.trim()
                .parse::<u8>()
                .map_err(|_| format!("bad empties count `{x}`"))
        };
        let (first, last) = (parse(a)?, parse(b)?);
        if !(1..=60).contains(&first) || !(first..=60).contains(&last) {
            return Err(format!("empties counts must be within 1..=60: {s}"));
        }
        Ok(Self { first, last })
    }
}

/// 各中盤深さに対応する浅い探索深さ（純数式：Egaroucid の `d/2` より浅い `d/3` + 偶奇一致）。
fn midgame_shallow(depth: u8) -> u8 {
    match depth {
        ..=3 => 0,
        d => ((d / 3) & !1) + (d & 1),
    }
}

/// 終盤完全読み用の浅い探索深さ（`e <= 15` は 1、`16..=19` は 2/3、`20..=23` は 4/5、`e >= 24` は Egaroucid 式の `e/3` + 偶奇一致）。
pub(crate) fn exact_shallow(empties: u8) -> u8 {
    match empties {
        ..=15 => 1,
        16..=19 => 2 + (empties & 1),
        20..=23 => 4 + (empties & 1),
        e => ((e / 3) & !1) + (e & 1),
    }
}

/// 実測された浅い探索と深い探索の評価値ペア 1 件。
#[derive(Clone, Copy, Debug)]
struct Sample {
    exact: bool,
    empties: u8,
    depth: u8,
    shallow_depth: u8,
    shallow: i32,
    deep: i32,
}

/// `rules.json` に書き出される 1 件の ProbCut ルール。
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Rule {
    pub exact: bool,
    pub depth: u8,
    pub empties: u8,
    pub shallow_depth: u8,
    pub slope: f64,
    pub intercept: f64,
    pub deviation: f64,
}

/// `rules.json` に書き出されるエンジンの選択性ステージ（[`ProbCutSigmas::STAGES`]、精度低い順）ごとの偏差倍率。
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct Sigmas {
    pub midgame: [f64; 5],
    pub exact: [f64; 5],
}

impl From<ProbCutSigmas> for Sigmas {
    fn from(s: ProbCutSigmas) -> Self {
        Sigmas {
            midgame: s.midgame,
            exact: s.exact,
        }
    }
}

impl From<Sigmas> for ProbCutSigmas {
    fn from(s: Sigmas) -> Self {
        ProbCutSigmas {
            midgame: s.midgame,
            exact: s.exact,
        }
    }
}

/// `rules.json` の全体構造。`stages` に各倍率の信頼確率（%）を記録し、
/// 異なるステージ構成向けに校正されたファイルの誤読込を防止する。
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Calibration {
    pub stages: Vec<u8>,
    pub sigmas: Sigmas,
    pub rules: Vec<Rule>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_sha256: Option<String>,
}

/// エンジンの各選択性ステージの信頼確率（%）。
fn stage_percents() -> Vec<u8> {
    ProbCutSigmas::STAGES.iter().map(|s| s.percent()).collect()
}

/// エンジンの各選択性ステージの信頼確率（0..=1）。
fn stage_probabilities() -> [f64; 5] {
    ProbCutSigmas::STAGES.map(|s| f64::from(s.percent()) / 100.0)
}

/// ソート済み `values` から各ステージ確率の分位点を求め、単調非減少に補正する。
fn stage_quantiles(sorted: &[f64]) -> [f64; 5] {
    let mut t = stage_probabilities().map(|p| quantile(sorted, p));
    for i in 1..t.len() {
        t[i] = t[i].max(t[i - 1]);
    }
    t
}

impl From<Rule> for ProbCutRule {
    fn from(r: Rule) -> Self {
        ProbCutRule {
            exact: r.exact,
            depth: r.depth,
            empties: r.empties,
            shallow_depth: r.shallow_depth,
            slope: r.slope,
            intercept: r.intercept,
            deviation: r.deviation,
        }
    }
}

/// `pack` サブコマンドの CLI 引数。
#[derive(Args, Debug)]
pub struct PackArgs {
    /// 重み（または較正済みデータ）を保持する入力モデル（任意の DPR2 バージョン）。
    #[arg(short, long)]
    model: PathBuf,
    /// `mpc` サブコマンドが生成した校正ファイル（`rules.json`）。
    #[arg(long, conflicts_with = "legacy_main")]
    rules: Option<PathBuf>,
    /// main ブランチ由来のレガシールールを埋め込む（旧モデル変換用）。
    #[arg(long)]
    legacy_main: bool,
    /// 任意: 同梱する局面依存 MPC 倍率モデル（`.sm1`）。
    #[arg(long)]
    sigma_mult: Option<PathBuf>,
    /// 校正パラメータ付きモデルの出力パス（DPR2 形式）。
    #[arg(short, long)]
    out: PathBuf,
}

/// モデル・ProbCut 校正パラメータ・任意の `sigma_mult` を 1 ファイルに統合して書き出す。
pub fn pack(args: PackArgs) -> Result<()> {
    let model = match (&args.rules, args.legacy_main, &args.sigma_mult) {
        (Some(path), false, _) => {
            let model = Model::weights_from_file(&args.model)?;
            let c: Calibration = serde_json::from_slice(&fs::read(path)?).map_err(|e| {
                format!(
                    "{}: {e}; refit it with `train mpc --fit-only`",
                    path.display()
                )
            })?;
            if c.stages != stage_percents() {
                return Err(format!(
                    "{}: multiples for the stages {:?}, the engine has {:?}; \
                     refit it with `train mpc --fit-only`",
                    path.display(),
                    c.stages,
                    stage_percents()
                )
                .into());
            }
            model.with_calibration(
                c.rules.into_iter().map(Into::into).collect(),
                c.sigmas.into(),
            )?
        }
        (None, true, _) => Model::weights_from_file(&args.model)?.with_calibration(
            deft_reversi_engine::legacy_main_rules(),
            ProbCutSigmas::NORMAL,
        )?,
        (None, false, Some(_)) => {
            let model = Model::from_file(&args.model)?;
            if !model.has_calibration() {
                return Err(format!(
                    "{}: input model has no ProbCut calibration; also pass --rules or --legacy-main",
                    args.model.display()
                )
                .into());
            }
            model
        }
        _ => return Err("give --rules, --legacy-main, or --sigma-mult".into()),
    };
    let model = if let Some(sm_path) = &args.sigma_mult {
        let sm = deft_reversi_engine::SigmaMultModel::from_file(sm_path)
            .map_err(|e| format!("{}: {e}", sm_path.display()))?;
        model.with_sigma_mult(sm)?
    } else {
        model
    };
    let mut bytes = Vec::new();
    model.write_to(&mut bytes)?;
    fs::write(&args.out, bytes)?;
    if model.has_sigma_mult() {
        println!(
            "{} written with calibration and sigma_mult",
            args.out.display()
        );
    } else {
        println!("{} written with its calibration", args.out.display());
    }
    Ok(())
}

/// `mpc` サブコマンドを実行し、局面探索計測・回帰フィッティング・テール倍率算出・モデル書き出しを行う。
pub fn run(args: MpcArgs) -> Result<()> {
    fs::create_dir_all(&args.out)?;
    if args.max_depth < 4 || args.max_depth > 60 {
        return Err("--max-depth must be within 4..=60".into());
    }
    let positions_path = args.out.join("positions.tsv");
    if !args.fit_only {
        measure(&args, &positions_path)?;
    }
    let (settings_header, positions) = read_positions(&positions_path)?;
    let model_sha256 = settings_header
        .split_whitespace()
        .find_map(|tok| tok.strip_prefix("model_sha256="))
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let samples = pairs(&positions);
    let midgame_all = midgame_cells(&positions);
    let formula = ExactFormula::fit(&positions)?;
    let (rules, mut report) = fit(&samples, &midgame_all, &formula)?;
    report.push_str(&formula.describe());
    let exact_multiples = formula.multiples(&positions)?;
    let (sigmas, tails) = tail_sigmas(&samples, &rules, Some(exact_multiples))?;
    // The model checks the calibration as the engine does.
    let model = Model::weights_from_file(&args.model)?.with_calibration(
        rules.iter().copied().map(Into::into).collect(),
        sigmas.into(),
    )?;
    let mut packed = Vec::new();
    model.write_to(&mut packed)?;
    fs::write(args.out.join("model.dpr2"), packed)?;
    fs::write(args.out.join("cells.tsv"), report)?;
    fs::write(args.out.join("tails.tsv"), tails)?;
    fs::write(
        args.out.join("rules.json"),
        serde_json::to_string_pretty(&Calibration {
            stages: stage_percents(),
            sigmas,
            rules: rules.clone(),
            model_sha256,
        })?,
    )?;
    println!(
        "{} positions, {} samples, {} rules written to {}",
        positions.len(),
        samples.len(),
        rules.len(),
        args.out.display()
    );
    Ok(())
}

/// 1 局面分の計測結果：深さ `0..values.len()` の全幅探索値および（完全読み対象なら）完全読みスコア。
/// `index` は空きマス数ごとのシード付きシャッフル順における位置であり、
/// `--positions` を増やして再実行した際に既存の選択を拡張できるようになっている。
#[derive(Clone, Debug, PartialEq)]
struct Position {
    empties: u8,
    index: usize,
    board: Board,
    exact: Option<i32>,
    values: Vec<i32>,
}

/// 計測条件ヘッダ行を生成する（中断後の再開時に同一条件であることを検証するため）。
fn settings_line(args: &MpcArgs) -> Result<String> {
    use sha2::{Digest, Sha256};
    let bytes = fs::read(&args.model)?;
    let digest = format!("{:x}", Sha256::digest(&bytes));
    let mut data = Vec::new();
    if let Some(root) = &args.data {
        for stones in 4..=63 {
            let path = rd::path(root, stones, &args.split);
            if path.exists() {
                data.push((stones, rd::fingerprint(&path)?));
            }
        }
    }
    let data_digest = format!("{:x}", Sha256::digest(serde_json::to_vec(&data)?));
    Ok(format!(
        "# split={} seed={} max_depth={} exact_empties={}..={} model_bytes={} model_sha256={} data_sha256={}",
        args.split,
        args.seed,
        args.max_depth,
        args.exact_empties.first,
        args.exact_empties.last,
        bytes.len(),
        digest,
        data_digest
    ))
}

#[cfg(test)]
mod identity_test {
    use super::*;
    use clap::Parser;
    #[test]
    fn calibration_cannot_resume_against_different_weights_of_the_same_size() {
        let dir = crate::test_dir("mpc-weight-identity");
        let path = dir.join("model.dpr2");
        let cli = crate::Cli::try_parse_from([
            "train",
            "mpc",
            "--model",
            path.to_str().unwrap(),
            "--data",
            dir.to_str().unwrap(),
            "--out",
            dir.to_str().unwrap(),
        ])
        .unwrap();
        let crate::Command::Mpc(args) = cli.command else {
            unreachable!()
        };
        fs::write(&path, b"weight A").unwrap();
        let before = settings_line(&args).unwrap();
        let positions = dir.join("positions.tsv");
        fs::write(&positions, format!("{before}\n{HEADER}\n")).unwrap();
        fs::write(&path, b"weight B").unwrap();
        assert_ne!(before, settings_line(&args).unwrap());
        let error = measure(&args, &positions).unwrap_err().to_string();
        assert!(error.contains("was measured with"));
        fs::remove_dir_all(dir).unwrap();
    }
}

/// `path` に未計測の選択局面をすべて計測し、ジョブ完了ごとに追記する（中断時のレジューム対応）。
fn measure(args: &MpcArgs, path: &Path) -> Result<()> {
    let settings = settings_line(args)?;
    let done: HashSet<(u8, usize)> = if path.exists() {
        let (found, positions) = read_positions(path)?;
        if found != settings {
            return Err(format!(
                "{} was measured with `{found}`, not `{settings}`",
                path.display()
            )
            .into());
        }
        repair_positions_tail(path)?;
        positions.iter().map(|p| (p.empties, p.index)).collect()
    } else {
        fs::write(path, format!("{settings}\n{HEADER}\n"))?;
        HashSet::new()
    };
    let data = args.data.as_ref().ok_or("--data is required to measure")?;
    let model = Model::weights_from_file(&args.model)?;
    let mut jobs: Vec<(u8, Vec<(usize, Board)>)> = Vec::new();
    for empties in args.empties.first..=args.empties.last {
        let stones = 64 - empties;
        let path = rd::path(data, stones, &args.split);
        let mut boards: Vec<Board> = rd::read(&path, stones)?
            .into_iter()
            .map(|r| r.board)
            .filter(|b| !b.is_terminal() && !b.must_pass())
            .collect();
        // 空きマス数ごとに独立してシャッフルし、ある空きマス数の選択が他に影響しないようにする。
        let mut random = StdRng::seed_from_u64(args.seed ^ (u64::from(empties) << 32));
        boards.shuffle(&mut random);
        boards.truncate(args.positions);
        if boards.len() < args.positions {
            return Err(
                format!("{}: only {} usable positions", path.display(), boards.len()).into(),
            );
        }
        let todo: Vec<(usize, Board)> = boards
            .into_iter()
            .enumerate()
            .filter(|&(i, _)| !done.contains(&(empties, i)))
            .collect();
        // 小さなチャンクに分割し、終盤まで全スレッドが遊ばないようにする。
        for chunk in todo.chunks(4) {
            jobs.push((empties, chunk.to_vec()));
        }
    }
    let solved =
        |empties: u8| (args.exact_empties.first..=args.exact_empties.last).contains(&empties);
    // 最も重いジョブ（空きマスの多い完全読み → 深い探索）から先に投入する。
    jobs.sort_by_key(|&(empties, _)| std::cmp::Reverse((solved(empties), empties)));
    println!(
        "{} positions already measured, {} jobs to go",
        done.len(),
        jobs.len()
    );
    let file = Mutex::new(fs::OpenOptions::new().append(true).open(path)?);
    let finished = Mutex::new(0usize);
    let threads = args
        .threads
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()));
    // スレッドごとに 1 つの Engine をプールして使い回す：
    // 置換表エントリは同一深さ・同一選択性の探索のみをカットするため他局面の残留エントリは結果を変えず、
    // 局面ごとに 512 MiB の置換表を確保し直すコストを避けられる。
    let engines: Mutex<Vec<Engine>> = Mutex::new(Vec::new());
    for_each_parallel(&jobs, threads, |(empties, boards)| {
        let empties = *empties;
        let pooled = engines.lock().unwrap().pop();
        let mut engine = match pooled {
            Some(engine) => engine,
            None => Engine::new(model.clone(), EngineOptions::default().tt_mib(512))?,
        };
        let value = |engine: &mut Engine, board: Board, goal: Goal| -> Result<i32> {
            // Calibration stores scores only. Reconstructing a verified PV
            // after a TT hit can repeat substantial search without changing it.
            let result = engine.search(board, &SearchRequest::new(goal).skip_pv_recovery())?;
            result.score.ok_or_else(|| "search gave no score".into())
        };
        let mut text = String::new();
        for &(index, board) in boards {
            let deepest = args.max_depth.min(empties - 1);
            let values = (0..=deepest)
                .map(|d| value(&mut engine, board, Goal::Depth(d)))
                .collect::<Result<Vec<_>>>()?;
            let exact = if solved(empties) {
                Some(value(&mut engine, board, Goal::Endgame)?)
            } else {
                None
            };
            write_position(
                &mut text,
                &Position {
                    empties,
                    index,
                    board,
                    exact,
                    values,
                },
            )?;
        }
        {
            let mut file = file.lock().unwrap();
            file.write_all(text.as_bytes())?;
            file.flush()?;
        }
        engines.lock().unwrap().push(engine);
        let mut finished = finished.lock().unwrap();
        *finished += 1;
        if finished.is_multiple_of(50) || *finished == jobs.len() {
            println!("{}/{} jobs", *finished, jobs.len());
        }
        Ok(())
    })
}

/// 参照ルールが用いる `(浅い探索値, 深い探索値)` ペアを抽出する：
/// 中盤深さはテーブル対応する浅い深さ、完全読みは [`exact_shallow`] で決まる浅い深さと組にする。
fn pairs(positions: &[Position]) -> Vec<Sample> {
    let mut samples = Vec::new();
    for p in positions {
        if let Some(exact) = p.exact {
            let shallow_depth = exact_shallow(p.empties);
            if let Some(&shallow) = p.values.get(usize::from(shallow_depth)) {
                samples.push(Sample {
                    exact: true,
                    empties: p.empties,
                    depth: p.empties,
                    shallow_depth,
                    shallow,
                    deep: exact,
                });
            }
        }
        for depth in 4..p.values.len() as u8 {
            let shallow_depth = midgame_shallow(depth);
            samples.push(Sample {
                exact: false,
                empties: p.empties,
                depth,
                shallow_depth,
                shallow: p.values[usize::from(shallow_depth)],
                deep: p.values[usize::from(depth)],
            });
        }
    }
    samples.sort_by_key(|s| (s.exact, s.empties, s.depth));
    samples
}

const HEADER: &str = "empties\tindex\tplayer\topponent\texact\tvalues";

fn write_position(text: &mut String, p: &Position) -> std::fmt::Result {
    let exact = p.exact.map_or("-".to_string(), |v| v.to_string());
    let values: Vec<String> = p.values.iter().map(i32::to_string).collect();
    writeln!(
        text,
        "{}\t{}\t{:016x}\t{:016x}\t{exact}\t{}",
        p.empties,
        p.index,
        p.board.player_bits(),
        p.board.opponent_bits(),
        values.join(",")
    )
}

/// 設定行と局面データを（ジョブ完了順に依存しない固定順で）読み込む。
/// 書き込み中断による不完全な最終行は読み飛ばす。
fn read_positions(path: &Path) -> Result<(String, Vec<Position>)> {
    let text = fs::read_to_string(path)?;
    let mut lines = text.lines();
    let settings = lines.next().unwrap_or_default().to_string();
    if !settings.starts_with("# ") || lines.next() != Some(HEADER) {
        return Err(format!("{}: not a positions file", path.display()).into());
    }
    let complete = text.ends_with('\n');
    let lines: Vec<&str> = lines.collect();
    let count = lines.len();
    let mut positions = Vec::new();
    for (i, line) in lines.into_iter().enumerate() {
        // Newline is the record commit marker. A torn values list can still
        // parse as integers, so syntax alone cannot prove the write completed.
        if i + 1 == count && !complete {
            break;
        }
        match parse_position(line) {
            Some(p) => positions.push(p),
            None => return Err(format!("{}: bad line `{line}`", path.display()).into()),
        }
    }
    positions.sort_by_key(|p| (p.empties, p.index));
    positions.dedup_by_key(|p| (p.empties, p.index));
    Ok((settings, positions))
}

/// Remove an uncommitted last write before appending. Merely skipping that
/// record while reading would concatenate the next measurement onto its prefix.
fn repair_positions_tail(path: &Path) -> Result<()> {
    let text = fs::read_to_string(path)?;
    if text.ends_with('\n') {
        return Ok(());
    }
    let start = text.rfind('\n').map_or(0, |i| i + 1);
    fs::OpenOptions::new()
        .write(true)
        .open(path)?
        .set_len(start as u64)?;
    Ok(())
}

fn parse_position(line: &str) -> Option<Position> {
    let f: Vec<&str> = line.split('\t').collect();
    let [empties, index, player, opponent, exact, values] = f[..] else {
        return None;
    };
    let board = Board::from_bits(
        u64::from_str_radix(player, 16).ok()?,
        u64::from_str_radix(opponent, 16).ok()?,
    )?;
    let values: Vec<i32> = values
        .split(',')
        .map(|v| v.parse().ok())
        .collect::<Option<_>>()?;
    let empties: u8 = empties.parse().ok()?;
    if board.empty_count() != empties || values.is_empty() {
        return None;
    }
    Some(Position {
        empties,
        index: index.parse().ok()?,
        board,
        exact: match exact {
            "-" => None,
            v => Some(v.parse().ok()?),
        },
        values,
    })
}

/// 1 セル（同一 `(exact, empties, depth)`）のサンプル群に対する最小二乗直線と残差標準偏差。
#[derive(Clone, Copy, Debug)]
struct Cell {
    exact: bool,
    empties: u8,
    depth: u8,
    shallow_depth: u8,
    samples: usize,
    slope: f64,
    intercept: f64,
    deviation: f64,
    /// `slope = 1.0, intercept = 0.0` 固定時（`deep - shallow`）の残差 RMSD。
    zero_deviation: f64,
}

fn cell(samples: &[Sample]) -> Option<Cell> {
    let n = samples.len() as f64;
    if samples.len() < 8 {
        return None;
    }
    let mx = samples.iter().map(|s| f64::from(s.shallow)).sum::<f64>() / n;
    let my = samples.iter().map(|s| f64::from(s.deep)).sum::<f64>() / n;
    let sxx: f64 = samples
        .iter()
        .map(|s| (f64::from(s.shallow) - mx).powi(2))
        .sum();
    let sxy: f64 = samples
        .iter()
        .map(|s| (f64::from(s.shallow) - mx) * (f64::from(s.deep) - my))
        .sum();
    if sxx == 0.0 {
        return None;
    }
    let slope = sxy / sxx;
    let intercept = my - slope * mx;
    let residuals: f64 = samples
        .iter()
        .map(|s| (f64::from(s.deep) - slope * f64::from(s.shallow) - intercept).powi(2))
        .sum();
    let zero_residuals: f64 = samples
        .iter()
        .map(|s| (f64::from(s.deep) - f64::from(s.shallow)).powi(2))
        .sum();
    let s = samples[0];
    Some(Cell {
        exact: s.exact,
        empties: s.empties,
        depth: s.depth,
        shallow_depth: s.shallow_depth,
        samples: samples.len(),
        slope,
        intercept,
        deviation: (residuals / (n - 2.0)).sqrt(),
        zero_deviation: (zero_residuals / n).sqrt(),
    })
}

/// 正規方程式をガウス・ジョルダン法で解き、最小二乗解 `x · β ≈ y` を求める。
fn least_squares(x: &[Vec<f64>], y: &[f64]) -> Option<Vec<f64>> {
    let k = x[0].len();
    let mut a = vec![vec![0.0; k + 1]; k];
    for (row, &target) in x.iter().zip(y) {
        for i in 0..k {
            for j in 0..k {
                a[i][j] += row[i] * row[j];
            }
            a[i][k] += row[i] * target;
        }
    }
    for c in 0..k {
        let pivot = (c..k).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))?;
        a.swap(c, pivot);
        if a[c][c].abs() < 1e-12 {
            return None;
        }
        let pivot_row = a[c].clone();
        for (r, row) in a.iter_mut().enumerate() {
            if r != c {
                let f = row[c] / pivot_row[c];
                for (x, p) in row[c..].iter_mut().zip(&pivot_row[c..]) {
                    *x -= f * p;
                }
            }
        }
    }
    Some((0..k).map(|i| a[i][k] / a[i][i]).collect())
}

/// 局面一覧を空きマス数ごとに昇順でグルーピングする。
fn group_by_empties<'a>(
    positions: impl IntoIterator<Item = &'a Position>,
) -> BTreeMap<u8, Vec<&'a Position>> {
    let mut by_empties: BTreeMap<u8, Vec<&'a Position>> = BTreeMap::new();
    for p in positions {
        by_empties.entry(p.empties).or_default().push(p);
    }
    by_empties
}

/// 実測済みの全空きマス数および同偶奇の全 `(depth, shallow_depth)` ペア（`depth - shallow_depth >= 2`）について
/// 中盤回帰用の [`Cell`] 一覧を生成する（`depth` と `shallow_depth` の多重共線性を防ぐため）。
fn midgame_cells(positions: &[Position]) -> Vec<Cell> {
    let mut cells = Vec::new();
    for (e, group) in group_by_empties(positions) {
        let max_depths = group.iter().map(|p| p.values.len()).max().unwrap_or(0);
        for d in 4..max_depths as u8 {
            let mut s = d % 2;
            while s + 2 <= d {
                let samples: Vec<Sample> = group
                    .iter()
                    .filter(|p| p.values.len() > usize::from(d))
                    .map(|p| Sample {
                        exact: false,
                        empties: e,
                        depth: d,
                        shallow_depth: s,
                        shallow: p.values[usize::from(s)],
                        deep: p.values[usize::from(d)],
                    })
                    .collect();
                cells.extend(cell(&samples));
                s += 2;
            }
        }
    }
    cells
}

fn fit(
    samples: &[Sample],
    midgame_all: &[Cell],
    formula: &ExactFormula,
) -> Result<(Vec<Rule>, String)> {
    let cells: Vec<Cell> = samples
        .chunk_by(|a, b| (a.exact, a.empties, a.depth) == (b.exact, b.empties, b.depth))
        .filter_map(cell)
        .collect();
    let midgame_default: Vec<Cell> = cells.iter().filter(|c| !c.exact).copied().collect();
    let midgame: &[Cell] = if midgame_all.len() >= 8 {
        midgame_all
    } else {
        &midgame_default
    };
    if midgame.len() < 8 {
        return Err("too few measured cells to fit".into());
    }
    // 中盤：深い深さへの外挿で切片・傾きが暴走するのを防ぐため Edax と同様に `slope = 1.0, intercept = 0.0` を固定し、
    // `ln(zero_deviation) = b0 + b1·e + b2·ln(d - s) + b3·ln(s + 1)` を重み付き最小二乗で当てはめる。
    // 対数線形（べき乗則）にすることで深部でも常に正の有限値を保ち、`high` クランプ不要で滑らかに外挿できる。
    let features = |e: f64, d: f64, s: f64| vec![1.0, e, (d - s).max(1.0).ln(), (s + 1.0).ln()];
    let x: Vec<Vec<f64>> = midgame
        .iter()
        .map(|c| features(c.empties.into(), c.depth.into(), c.shallow_depth.into()))
        .collect();
    let y_log_dev: Vec<f64> = midgame
        .iter()
        .map(|c| c.zero_deviation.max(0.1).ln())
        .collect();
    let w: Vec<f64> = midgame.iter().map(|c| c.samples as f64).collect();
    let deviation = weighted_least_squares(&x, &y_log_dev, &w)
        .ok_or_else(|| "midgame regression is singular".to_string())?;
    let dot = |b: &[f64], f: &[f64]| b.iter().zip(f).map(|(b, f)| b * f).sum::<f64>();
    let mut rules = Vec::new();
    for depth in 4..=60u8 {
        let shallow_depth = midgame_shallow(depth);
        for empties in depth..=60u8 {
            let f = features(empties.into(), depth.into(), shallow_depth.into());
            rules.push(Rule {
                exact: false,
                depth,
                empties,
                shallow_depth,
                slope: 1.0,
                intercept: 0.0,
                deviation: dot(&deviation, &f).exp().max(0.5),
            });
        }
    }
    // Endgame: the formula at the table's shallow depths.
    rules.extend((12..=60u8).map(|e| formula.rule(e, exact_shallow(e))));

    let mut report = String::from(
        "exact\tempties\tdepth\tshallow_depth\tsamples\tslope\tintercept\tdeviation\tfit_slope\tfit_intercept\tfit_deviation\n",
    );
    for c in &cells {
        let fitted = rules
            .iter()
            .find(|r| (r.exact, r.depth, r.empties) == (c.exact, c.depth, c.empties));
        let (a, b, e) = fitted.map_or((f64::NAN, f64::NAN, f64::NAN), |r| {
            (r.slope, r.intercept, r.deviation)
        });
        writeln!(
            report,
            "{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}",
            u8::from(c.exact),
            c.empties,
            c.depth,
            c.shallow_depth,
            c.samples,
            c.slope,
            c.intercept,
            c.deviation,
            a,
            b,
            e
        )?;
    }
    writeln!(
        report,
        "# midgame regression [1, empties, ln(depth-shallow), ln(shallow+1)]: slope 1.0 (fixed), intercept 0.0 (fixed), ln_deviation {deviation:?}"
    )?;
    Ok((rules, report))
}

/// ソート済み配列 `sorted` の `p` 分位点を隣接要素間の線形補間で求める。
fn quantile(sorted: &[f64], p: f64) -> f64 {
    let x = p * (sorted.len() - 1) as f64;
    let (i, f) = (x.floor() as usize, x.fract());
    let next = sorted[(i + 1).min(sorted.len() - 1)];
    sorted[i] * (1.0 - f) + next * f
}

/// 各選択性ステージで所定の確率通りに枝刈りを行うための偏差倍率（`sigma`）を求める。
///
/// 実際の探索誤差は正規分布よりも裾が重いため、理論値ではなく実測ペア上の標準化残差
/// `|deep - predicted| / deviation` の分位点を中盤・終盤別に算出する。
/// あわせて、空きマス帯域ごとの超過率レポートも生成する。
fn tail_sigmas(
    samples: &[Sample],
    rules: &[Rule],
    exact_multiples: Option<[f64; 5]>,
) -> Result<(Sigmas, String)> {
    let rule = |s: &Sample| {
        rules
            .iter()
            .find(|r| (r.exact, r.depth, r.empties) == (s.exact, s.depth, s.empties))
    };
    let z = |s: &Sample, r: &Rule| {
        (f64::from(s.deep) - r.slope * f64::from(s.shallow) - r.intercept).abs() / r.deviation
    };
    let scores = |exact: bool, band: (u8, u8)| -> Vec<f64> {
        let mut v: Vec<f64> = samples
            .iter()
            .filter(|s| s.exact == exact && (band.0..=band.1).contains(&s.empties))
            .filter_map(|s| rule(s).filter(|r| r.deviation > 0.0).map(|r| z(s, r)))
            .collect();
        v.sort_by(f64::total_cmp);
        v
    };
    let measured = |exact: bool| -> Result<[f64; 5]> {
        let all = scores(exact, (0, 60));
        if all.len() < 100 {
            return Err(format!("too few pairs to measure the tails (exact: {exact})").into());
        }
        Ok(stage_quantiles(&all))
    };
    let sigmas = Sigmas {
        midgame: measured(false)?,
        exact: match exact_multiples {
            Some(t) => t,
            None => measured(true)?,
        },
    };
    let normal = ProbCutSigmas::NORMAL.midgame;
    let mut report = String::from(
        "exact\tempties\tpairs\tprobability\tnormal_sigma\tbeyond_normal\tsigma\tbeyond_sigma\n",
    );
    let bands: &[(u8, u8)] = &[(0, 60), (12, 24), (25, 36), (37, 52)];
    for exact in [false, true] {
        let t = if exact { sigmas.exact } else { sigmas.midgame };
        for &band in bands {
            let v = scores(exact, band);
            if v.is_empty() {
                continue;
            }
            let beyond = |x: f64| v.iter().filter(|&&z| z > x).count() as f64 / v.len() as f64;
            for (i, probability) in stage_probabilities().into_iter().enumerate() {
                writeln!(
                    report,
                    "{}\t{}..={}\t{}\t{:.2}\t{:.4}\t{:.4}\t{:.4}\t{:.4}",
                    u8::from(exact),
                    band.0,
                    band.1,
                    v.len(),
                    probability,
                    normal[i],
                    beyond(normal[i]),
                    t[i],
                    beyond(t[i])
                )?;
            }
        }
    }
    Ok((sigmas, report))
}

/// 空きマス `e` と浅い深さ `s` による終盤完全読みルール式（`s` の偶奇別）。
/// 奇数深さの探索値は「手番側が評価誤差の乗った最善子ノードを選ぶ」ことで生じる未相殺のバイアスを含むため、
/// 偶数深さとは `s` に対する傾きの向きが逆になる。そのため偶奇で別の式をフィットする。
#[derive(Clone, Copy, Debug)]
struct ExactFormula {
    parity: [ParityFit; 2],
}

#[derive(Clone, Copy, Debug, Default)]
struct ParityFit {
    slope: [f64; 3],
    intercept: [f64; 3],
    /// `ln(deviation) = c0 + c1·ln(e − s) + c2·ln(s + 1)`。
    deviation: [f64; 3],
    /// この偶奇で実測した最大の空きマス数（傾き・切片の外挿頭打ち用）。
    last_empties: u8,
    /// この偶奇で実測した最大の浅い深さ（傾き・切片の外挿頭打ち用）。
    max_shallow: u8,
}

/// ルールが必要としうる最小の残り深さ（プライ）。これ未満のセルは除外する。
const EXACT_MIN_REMAINING: u8 = 4;

impl ParityFit {
    fn slope(&self, e: f64, s: f64) -> f64 {
        self.slope[0] + self.slope[1] * e + self.slope[2] * s
    }
    fn intercept(&self, e: f64, s: f64) -> f64 {
        self.intercept[0] + self.intercept[1] * e + self.intercept[2] * s
    }
    fn deviation(&self, e: f64, s: f64) -> f64 {
        let c = self.deviation;
        (c[0] + c[1] * (e - s).max(1.0).ln() + c[2] * (s + 1.0).ln())
            .exp()
            .max(0.5)
    }
}

/// 各行に重み `w` を付けた重み付き最小二乗法 `x · β ≈ y`。
fn weighted_least_squares(x: &[Vec<f64>], y: &[f64], w: &[f64]) -> Option<Vec<f64>> {
    let xs: Vec<Vec<f64>> = x
        .iter()
        .zip(w)
        .map(|(row, w)| row.iter().map(|v| v * w.sqrt()).collect())
        .collect();
    let ys: Vec<f64> = y.iter().zip(w).map(|(y, w)| y * w.sqrt()).collect();
    least_squares(&xs, &ys)
}

/// 完全読み済みの全空きマス数および十分な残り深さを持つ全浅い深さ `s` について、
/// 完全読みスコアを深さ `s` 評価値に回帰した [`Cell`] 一覧を生成する。
fn exact_cells(positions: &[Position]) -> Vec<Cell> {
    let mut cells = Vec::new();
    for (e, group) in group_by_empties(positions.iter().filter(|p| p.exact.is_some())) {
        let max_depths = group.iter().map(|p| p.values.len()).max().unwrap_or(0);
        for s in 0..max_depths as u8 {
            if s + EXACT_MIN_REMAINING > e {
                break;
            }
            let samples: Vec<Sample> = group
                .iter()
                .filter(|p| p.values.len() > usize::from(s))
                .map(|p| Sample {
                    exact: true,
                    empties: e,
                    depth: e,
                    shallow_depth: s,
                    shallow: p.values[usize::from(s)],
                    deep: p.exact.unwrap(),
                })
                .collect();
            cells.extend(cell(&samples));
        }
    }
    cells
}

impl ExactFormula {
    fn fit(positions: &[Position]) -> Result<Self> {
        let cells = exact_cells(positions);
        let mut parity = [ParityFit::default(); 2];
        for (par, fit) in parity.iter_mut().enumerate() {
            let cells: Vec<&Cell> = cells
                .iter()
                .filter(|c| usize::from(c.shallow_depth % 2) == par)
                .collect();
            if cells.len() < 6 {
                return Err("too few exact cells to fit the endgame formula".into());
            }
            let w: Vec<f64> = cells.iter().map(|c| c.samples as f64).collect();
            let x: Vec<Vec<f64>> = cells
                .iter()
                .map(|c| vec![1.0, c.empties.into(), c.shallow_depth.into()])
                .collect();
            let linear = |f: fn(&Cell) -> f64| -> Result<[f64; 3]> {
                let y: Vec<f64> = cells.iter().map(|c| f(c)).collect();
                weighted_least_squares(&x, &y, &w)
                    .map(|b| [b[0], b[1], b[2]])
                    .ok_or_else(|| "endgame regression is singular".into())
            };
            fit.slope = linear(|c| c.slope)?;
            fit.intercept = linear(|c| c.intercept)?;
            // `ln(deviation) = c0 + c1·ln(e - s) + c2·ln(s + 1)` を重み付き最小二乗で当てはめる。
            let x_dev: Vec<Vec<f64>> = cells
                .iter()
                .map(|c| {
                    let (e, s) = (f64::from(c.empties), f64::from(c.shallow_depth));
                    vec![1.0, (e - s).max(1.0).ln(), (s + 1.0).ln()]
                })
                .collect();
            let y_dev: Vec<f64> = cells.iter().map(|c| c.deviation.max(0.1).ln()).collect();
            let b =
                weighted_least_squares(&x_dev, &y_dev, &w).ok_or("endgame deviation fit failed")?;
            fit.deviation = [b[0], b[1], b[2]];
            fit.last_empties = cells.iter().map(|c| c.empties).max().unwrap();
            fit.max_shallow = cells.iter().map(|c| c.shallow_depth).max().unwrap();
        }
        Ok(Self { parity })
    }

    /// 空きマス `empties`・浅い深さ `shallow` の完全読みルールを生成する。
    /// 浅い深さは同じ偶奇を保ちつつ最小残り深さ制約内に収まるよう調整する。
    /// `slope`/`intercept` のみ当該偶奇の実測範囲で頭打ちにし、`deviation` は真の `(e, s)` でべき乗外挿する。
    fn rule(&self, empties: u8, shallow: u8) -> Rule {
        let mut s = shallow;
        while s >= 2 && s + EXACT_MIN_REMAINING > empties {
            s -= 2;
        }
        let f = &self.parity[usize::from(s % 2)];
        let (e, sf) = (f64::from(empties), f64::from(s));
        let measured_e = f64::from(empties.min(f.last_empties));
        let measured_s = f64::from(s.min(f.max_shallow));
        Rule {
            exact: true,
            depth: empties,
            empties,
            shallow_depth: s,
            slope: f.slope(measured_e, measured_s),
            intercept: f.intercept(measured_e, measured_s),
            deviation: f.deviation(e, sf),
        }
    }

    /// 終盤ステージの偏差倍率を算出する：任意の浅い深さテーブルに適用できるよう、
    /// すべての実測 `(empties, shallow_depth)` ペア上の標準化残差 `|z|` から分位点を求める。
    fn multiples(&self, positions: &[Position]) -> Result<[f64; 5]> {
        let mut z = Vec::new();
        for p in positions {
            let Some(exact) = p.exact else { continue };
            for (s, &v) in p.values.iter().enumerate() {
                let s = s as u8;
                if s + EXACT_MIN_REMAINING > p.empties {
                    break;
                }
                let f = &self.parity[usize::from(s % 2)];
                let (e, sf) = (f64::from(p.empties), f64::from(s));
                let predicted = f.slope(e, sf) * f64::from(v) + f.intercept(e, sf);
                z.push((f64::from(exact) - predicted).abs() / f.deviation(e, sf));
            }
        }
        if z.len() < 100 {
            return Err("too few exact pairs to measure the tails".into());
        }
        z.sort_by(f64::total_cmp);
        Ok(stage_quantiles(&z))
    }

    fn describe(&self) -> String {
        let mut out = String::new();
        for (par, f) in self.parity.iter().enumerate() {
            let _ = writeln!(
                out,
                "# exact formula, {} shallow depth: slope {:?} intercept {:?} (in [1, e, s], capped at e={}, s={}) ln_deviation {:?} (in [1, ln(e-s), ln(s+1)])",
                if par == 0 { "even" } else { "odd" },
                f.slope,
                f.intercept,
                f.last_empties,
                f.max_shallow,
                f.deviation
            );
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cells_recover_a_line_and_regression_solves() {
        let samples: Vec<Sample> = (0..40)
            .map(|i| Sample {
                exact: true,
                empties: 20,
                depth: 20,
                shallow_depth: 6,
                shallow: i - 20,
                deep: 2 * (i - 20) + 3 + if i % 2 == 0 { 1 } else { -1 },
            })
            .collect();
        let c = cell(&samples).unwrap();
        assert!((c.slope - 2.0).abs() < 0.01 && (c.intercept - 3.0).abs() < 0.1);
        assert!((c.deviation - 1.0).abs() < 0.05);
        let x = vec![vec![1.0, 0.0], vec![1.0, 1.0], vec![1.0, 2.0]];
        let b = least_squares(&x, &[1.0, 3.0, 5.0]).unwrap();
        assert!((b[0] - 1.0).abs() < 1e-9 && (b[1] - 2.0).abs() < 1e-9);
        assert_eq!(
            (
                exact_shallow(12),
                exact_shallow(16),
                exact_shallow(20),
                exact_shallow(24),
                exact_shallow(32),
                exact_shallow(40),
                exact_shallow(45)
            ),
            (1, 2, 4, 8, 10, 12, 15)
        );
        assert_eq!(
            (
                midgame_shallow(4),
                midgame_shallow(5),
                midgame_shallow(8),
                midgame_shallow(12),
                midgame_shallow(20),
                midgame_shallow(30),
                midgame_shallow(40)
            ),
            (0, 1, 2, 4, 6, 10, 12)
        );
        for d in 4..=60u8 {
            let s = midgame_shallow(d);
            assert!(s < d && d - s >= 4 && s % 2 == d % 2, "mid d={d} s={s}");
        }
        for e in 12..=60u8 {
            let s = exact_shallow(e);
            assert!(s + EXACT_MIN_REMAINING <= e, "exact e={e} s={s}");
            if e >= 16 {
                assert_eq!(s % 2, e % 2, "exact parity e={e} s={s}");
            }
        }
        assert!("12..=24".parse::<EmptiesRange>().is_ok());
        assert!("0..3".parse::<EmptiesRange>().is_err());
    }

    #[test]
    fn calibrations_name_the_engine_stages() {
        assert_eq!(stage_percents(), [83, 85, 95, 98, 99]);
        let c = Calibration {
            stages: stage_percents(),
            sigmas: ProbCutSigmas::NORMAL.into(),
            rules: Vec::new(),
            model_sha256: None,
        };
        let text = serde_json::to_string(&c).unwrap();
        let back: Calibration = serde_json::from_str(&text).unwrap();
        assert_eq!(back.stages, c.stages);
        assert_eq!(back.sigmas, c.sigmas);
        // A file from before the stages were recorded (six multiples, no
        // `stages`) is not read.
        let old = r#"{"sigmas":{"midgame":[1,2,3,4,5,6],"exact":[1,2,3,4,5,6]},"rules":[]}"#;
        assert!(serde_json::from_str::<Calibration>(old).is_err());
    }

    #[test]
    fn tail_sigmas_are_the_quantiles_of_standardized_errors() {
        // Errors -50..=50 with deviation 10: |z| is uniform on 0..=5.
        let rule = Rule {
            exact: false,
            depth: 8,
            empties: 30,
            shallow_depth: 2,
            slope: 1.0,
            intercept: 0.0,
            deviation: 10.0,
        };
        let exact = Rule {
            exact: true,
            depth: 20,
            empties: 20,
            shallow_depth: 6,
            ..rule
        };
        let samples: Vec<Sample> = (-50..=50)
            .flat_map(|e| {
                [rule, exact].map(|r| Sample {
                    exact: r.exact,
                    empties: r.empties,
                    depth: r.depth,
                    shallow_depth: r.shallow_depth,
                    shallow: 0,
                    deep: e,
                })
            })
            .collect();
        let (sigmas, report) = tail_sigmas(&samples, &[rule, exact], None).unwrap();
        for (t, p) in sigmas.midgame.iter().zip(stage_probabilities()) {
            assert!((t - 5.0 * p).abs() < 0.06, "{t} {p}");
        }
        assert_eq!(sigmas.midgame, sigmas.exact);
        assert!(report.lines().count() > 12);
        assert_eq!(quantile(&[1.0, 2.0, 3.0], 0.5), 2.0);
        assert_eq!(quantile(&[1.0, 2.0], 0.25), 1.25);
    }

    #[test]
    fn positions_round_trip_and_a_torn_last_line_is_skipped() {
        let p = Position {
            empties: 60,
            index: 7,
            board: Board::new(),
            exact: Some(-4),
            values: vec![0, 3, -1],
        };
        let q = Position {
            index: 2,
            exact: None,
            ..p.clone()
        };
        let mut text = format!("# settings\n{HEADER}\n");
        write_position(&mut text, &p).unwrap();
        write_position(&mut text, &q).unwrap();
        write_position(&mut text, &p).unwrap();
        let dir = std::env::temp_dir().join(format!("mpc-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("positions.tsv");
        fs::write(&path, format!("{text}60\t9\t00")).unwrap();
        let (settings, read) = read_positions(&path).unwrap();
        assert_eq!(settings, "# settings");
        assert_eq!(read, vec![q, p]);
        repair_positions_tail(&path).unwrap();
        let mut file = fs::OpenOptions::new().append(true).open(&path).unwrap();
        let mut more = String::new();
        write_position(
            &mut more,
            &Position {
                index: 11,
                ..read[0].clone()
            },
        )
        .unwrap();
        file.write_all(more.trim_end_matches('\n').as_bytes())
            .unwrap();
        drop(file);
        assert_eq!(read_positions(&path).unwrap().1.len(), 2);
        repair_positions_tail(&path).unwrap();
        fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap()
            .write_all(more.as_bytes())
            .unwrap();
        assert_eq!(read_positions(&path).unwrap().1.len(), 3);
        assert!(fs::read_to_string(&path).unwrap().ends_with('\n'));
        fs::write(&path, format!("{text}60\t9\t00\n")).unwrap();
        assert!(read_positions(&path).is_err());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn midgame_fit_fixes_slope_one_and_intercept_zero() {
        let mut samples = Vec::new();
        for empties in [16u8, 24, 36, 48] {
            for depth in [4u8, 6, 8, 10, 12] {
                let shallow_depth = midgame_shallow(depth);
                for i in 0..20 {
                    let shallow = (i - 10) * 2;
                    let bias = if depth % 2 == 0 { 2 } else { -2 };
                    let noise = if i % 2 == 0 { 2 } else { -2 };
                    samples.push(Sample {
                        exact: false,
                        empties,
                        depth,
                        shallow_depth,
                        shallow,
                        deep: shallow + bias + noise,
                    });
                }
            }
        }
        for i in 0..20 {
            let shallow = (i - 10) * 2;
            samples.push(Sample {
                exact: true,
                empties: 20,
                depth: 20,
                shallow_depth: 6,
                shallow,
                deep: shallow + if i % 2 == 0 { 2 } else { -2 },
            });
        }
        let pfit = ParityFit {
            slope: [1.0, 0.0, 0.0],
            intercept: [0.0, 0.0, 0.0],
            deviation: [4.0f64.ln(), 0.0, 0.0],
            last_empties: 20,
            max_shallow: 6,
        };
        let formula = ExactFormula {
            parity: [pfit, pfit],
        };
        let (rules, report) = fit(&samples, &[], &formula).unwrap();
        let mid: Vec<&Rule> = rules.iter().filter(|r| !r.exact).collect();
        assert!(!mid.is_empty());
        for r in &mid {
            assert_eq!(r.slope, 1.0);
            assert_eq!(r.intercept, 0.0);
            assert!(r.deviation > 0.0);
        }
        assert!(report.contains("slope 1.0 (fixed), intercept 0.0 (fixed)"));
    }

    #[test]
    fn exact_formula_clamps_slope_and_intercept_per_parity_without_clamping_deviation() {
        let even = ParityFit {
            slope: [1.0, 0.0, 0.01],
            intercept: [0.0, 0.0, 0.5],
            deviation: [0.0, 0.5, -0.25],
            last_empties: 24,
            max_shallow: 12,
        };
        let odd = ParityFit {
            slope: [1.0, 0.0, -0.02],
            intercept: [0.0, 0.0, -1.0],
            deviation: [0.0, 0.5, -0.25],
            last_empties: 23,
            max_shallow: 11,
        };
        let formula = ExactFormula {
            parity: [even, odd],
        };
        // Odd rule at s=13 must clamp slope/intercept to odd.max_shallow (11), not even.max_shallow (12).
        let r_odd = formula.rule(55, 13);
        assert_eq!(r_odd.shallow_depth, 13);
        assert!((r_odd.slope - odd.slope(23.0, 11.0)).abs() < 1e-12);
        assert!((r_odd.intercept - odd.intercept(23.0, 11.0)).abs() < 1e-12);
        assert!((r_odd.deviation - odd.deviation(55.0, 13.0)).abs() < 1e-12);

        let r_even = formula.rule(56, 14);
        assert_eq!(r_even.shallow_depth, 14);
        assert!((r_even.slope - even.slope(24.0, 12.0)).abs() < 1e-12);
        assert!((r_even.intercept - even.intercept(24.0, 12.0)).abs() < 1e-12);
        assert!((r_even.deviation - even.deviation(56.0, 14.0)).abs() < 1e-12);
    }
}
