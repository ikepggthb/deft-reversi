//! データセットの指定分割（`test` など）を使って、複数モデルの評価誤差（MAE）を計測・比較するサブコマンド。
//!
//! モデルの予測スコアと実際の終局石差が平均して何石ずれているかを石数ごとに表示する。

use crate::{Result, StoneRange, for_each_parallel, rd};
use clap::Args;
use deft_reversi_engine::{Model, PatternModel};
use std::{path::PathBuf, sync::Mutex};

/// `eval` サブコマンドの CLI 引数。
#[derive(Args, Debug)]
pub struct EvalArgs {
    /// 比較対象のモデルファイル（エンジンが読み込める任意の形式）。
    #[arg(short, long, required = true)]
    model: Vec<PathBuf>,
    /// `.rd` データセットのルートディレクトリ。
    #[arg(long)]
    data: PathBuf,
    /// 評価に使うデータ分割名（`train` / `valid` / `test`）。
    #[arg(long, default_value = "test")]
    split: String,
    /// 評価対象とする石数の範囲（両端含む）。
    #[arg(long, default_value = "12..=63")]
    stones: StoneRange,
    /// 各石数ファイルから先頭最大この件数だけを評価する。
    #[arg(long)]
    limit: Option<usize>,
    /// 並列実行するスレッド数。
    #[arg(short, long)]
    threads: Option<usize>,
    /// MAE に加えて RMSE と鏡映ずれ（`|eval(b) - eval(mirror(b))|`）も表示する。
    #[arg(long)]
    details: bool,
}

/// 各石数と各モデルについて、予測スコアと正解ラベルの平均絶対誤差（MAE、石単位）を計算して表示する。
pub fn run(args: EvalArgs) -> Result<()> {
    let models = args
        .model
        .iter()
        .map(|path| {
            Model::weights_from_file(path)
                .map(|m| m.pattern().clone())
                .map_err(|e| format!("{}: {e}", path.display()).into())
        })
        .collect::<Result<Vec<PatternModel>>>()?;
    let stones: Vec<u8> = args.stones.iter().collect();
    let rows = Mutex::new(Vec::new());
    let threads = args
        .threads
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()));
    for_each_parallel(&stones, threads, |&s| {
        let mut records = rd::read(&rd::path(&args.data, s, &args.split), s)?;
        records.truncate(args.limit.unwrap_or(usize::MAX));
        let stats = models
            .iter()
            .map(|m| metrics(m, &records, args.details))
            .collect::<Vec<_>>();
        rows.lock().unwrap().push((s, records.len(), stats));
        Ok(())
    })?;
    let mut rows = rows.into_inner().unwrap();
    rows.sort_by_key(|r| r.0);

    print!("{:>6} {:>10}", "stones", "positions");
    for i in 0..models.len() {
        if args.details {
            print!(
                " {:>9} {:>9} {:>9}",
                format!("m{} mae", i + 1),
                "rmse",
                "mirror"
            );
        } else {
            print!(" {:>9}", format!("model {}", i + 1));
        }
    }
    println!();
    for (s, n, stats) in &rows {
        print!("{s:>6} {n:>10}");
        for st in stats {
            if args.details {
                print!(" {:>9.3} {:>9.3} {:>9.3}", st.mae, st.rmse, st.mirror);
            } else {
                print!(" {:>9.3}", st.mae);
            }
        }
        println!();
    }
    let total: usize = rows.iter().map(|r| r.1).sum();
    print!("{:>6} {total:>10}", "mean");
    for i in 0..models.len() {
        let count = rows.len().max(1) as f64;
        let mean_mae = rows.iter().map(|r| r.2[i].mae).sum::<f64>() / count;
        if args.details {
            let mean_rmse = (rows.iter().map(|r| r.2[i].mse).sum::<f64>() / count).sqrt();
            let mean_mirror = rows.iter().map(|r| r.2[i].mirror).sum::<f64>() / count;
            print!(" {mean_mae:>9.3} {mean_rmse:>9.3} {mean_mirror:>9.3}");
        } else {
            print!(" {mean_mae:>9.3}");
        }
    }
    println!();
    for (i, path) in args.model.iter().enumerate() {
        println!("model {}: {}", i + 1, path.display());
    }
    Ok(())
}

struct EvalMetrics {
    mae: f64,
    mse: f64,
    rmse: f64,
    mirror: f64,
}

fn metrics(model: &PatternModel, records: &[rd::Record], include_mirror: bool) -> EvalMetrics {
    let mut abs_sum = 0.0;
    let mut sq_sum = 0.0;
    let mut mir_sum = 0.0;
    for r in records {
        let pred = model.evaluate(&r.board);
        let err = f64::from(pred - i32::from(r.value));
        abs_sum += err.abs();
        sq_sum += err * err;
        if include_mirror {
            let mirrored = deft_reversi_engine::Board::from_bits(
                r.board.player_bits().swap_bytes(),
                r.board.opponent_bits().swap_bytes(),
            )
            .expect("vertical reflection preserves disjointness");
            let pred_m = model.evaluate(&mirrored);
            mir_sum += f64::from((pred - pred_m).abs());
        }
    }
    let n = records.len().max(1) as f64;
    let mse = sq_sum / n;
    EvalMetrics {
        mae: abs_sum / n,
        mse,
        rmse: mse.sqrt(),
        mirror: mir_sum / n,
    }
}
