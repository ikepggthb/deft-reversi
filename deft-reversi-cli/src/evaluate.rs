//! Static evaluation and reproducible latency measurement through the CLI.
use crate::{Result, solve};
use clap::Args;
use deft_reversi_engine::Model;
use std::{hint::black_box, path::PathBuf, time::Instant};

#[derive(Args, Debug)]
pub struct EvaluateArgs {
    /// OBF position file; answers, if present, are ignored.
    file: PathBuf,
    #[arg(short, long, env = "DEFT_MODEL", default_value_os_t = crate::bundled_model())]
    model: PathBuf,
    /// Repetitions, excluding the warmup pass. Model loading is outside timing.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..))]
    repeat: u32,
    /// OBFに現れるフェーズだけ、第1層までを起動時に融合する（方向共有PEN用）。
    #[arg(long)]
    fuse_pen: bool,
    /// 融合表の最大MiB。モデル読込と融合表作成の時間は計時に含めない。
    #[arg(long, default_value_t = 256)]
    fused_mib: usize,
}

pub fn run(args: EvaluateArgs) -> Result<()> {
    let model = Model::from_file(&args.model)?;
    let problems = solve::read(&args.file)?;
    if problems.is_empty() {
        return Err("empty position file".into());
    }
    let boards: Vec<_> = problems.iter().map(|p| p.position.board()).collect();
    let mut pattern = model.pattern().clone();
    if args.fuse_pen {
        let phases: Vec<_> = boards
            .iter()
            .map(|b| (60u8.saturating_sub(b.empty_count()) as usize).min(59))
            .collect();
        let start = Instant::now();
        pattern = pattern.with_fused_pen(&phases, args.fused_mib)?;
        eprintln!(
            "fused_bytes={} build_seconds={:.6}",
            pattern.fused_pen_bytes(),
            start.elapsed().as_secs_f64()
        );
    }
    println!("position\tscore");
    for (i, board) in boards.iter().enumerate() {
        println!("{}\t{}", i + 1, pattern.evaluate(board));
    }
    let start = Instant::now();
    let mut checksum = 0i64;
    for _ in 0..args.repeat {
        for board in &boards {
            checksum += i64::from(black_box(pattern.evaluate(black_box(board))));
        }
    }
    let elapsed = start.elapsed().as_secs_f64();
    let count = u64::from(args.repeat) * boards.len() as u64;
    eprintln!("{}", crate::settings::versions());
    eprintln!(
        "evaluations={count} seconds={elapsed:.9} us_per_position={:.6} checksum={checksum}",
        elapsed * 1e6 / count as f64
    );
    // Outside the timed region; useful when judging phase-specific fused tables.
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        for line in status
            .lines()
            .filter(|s| s.starts_with("VmRSS:") || s.starts_with("VmHWM:"))
        {
            eprintln!("{line}");
        }
    }
    Ok(())
}
