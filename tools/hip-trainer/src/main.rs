use clap::{Parser, ValueEnum};
use deft_reversi_engine::{
    Board, Features, MOBILITY_WEIGHT_COUNT, Model, NN_WEIGHT_COUNT, OrientedArchitecture,
    OrientedNetwork, PATTERN_WEIGHT_COUNT, PEN_DIM, PHASE_COUNT, PatternModel, PatternPhase,
    global_inputs, mirror_weights, nn_table_sizes, pattern_table_sizes,
};
use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use std::{
    f64::consts::PI,
    fs::{self, File},
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    time::Instant,
};

const M3_DIRS: usize = 4;
const M3_BLOCK: usize = 32;
const M3_CHUNKS: usize = 4;
const M3_BUCKETS: usize = 6;
const M3_SOURCE: usize = 16;
const M3_SECOND: usize = 16;
const N_PATTERNS: usize = 14;
const N_FEATURES: usize = 56;
const MAX_PAT_SQ: usize = 10;
const HEAD_LEN: usize = OrientedArchitecture::Direct128PwB6W2_16.layout().len;
const RD_MAGIC: &[u8] = b"RDGBBVAL1\n";
const RD_RECORD_SIZE: usize = 18;

const PATTERN_COORDS: [&[u8]; N_PATTERNS] = [
    &[0, 1, 2, 3, 4, 5, 6, 7, 9, 14],
    &[8, 9, 10, 11, 12, 13, 14, 15, 0, 7],
    &[16, 17, 18, 19, 20, 21, 22, 23],
    &[24, 25, 26, 27, 28, 29, 30, 31],
    &[7, 14, 21, 28, 35, 42, 49, 56, 6, 15],
    &[6, 13, 20, 27, 34, 41, 48, 7, 56],
    &[5, 12, 19, 26, 33, 40, 6, 48, 9],
    &[4, 11, 18, 25, 32, 14, 49],
    &[3, 10, 17, 24, 0, 1, 2, 8, 9, 16],
    &[0, 2, 3, 4, 5, 7, 10, 11, 12, 13],
    &[0, 9, 29, 36, 37, 43, 44, 45, 46, 53],
    &[0, 7, 8, 15, 17, 22, 49, 54, 56, 63],
    &[0, 1, 8, 9, 10, 17, 18, 19, 26, 27],
    &[2, 3, 4, 5, 11, 12, 18, 19, 20, 21],
];

fn rotate_coord(coord: u8, rot: usize) -> u8 {
    let file = coord % 8;
    let rank = coord / 8;
    match rot {
        0 => rank * 8 + file,
        1 => (7 - file) * 8 + rank,
        2 => (7 - rank) * 8 + (7 - file),
        3 => file * 8 + (7 - rank),
        _ => unreachable!(),
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RawRecord {
    player: u64,
    opponent: u64,
    value: i8,
    pad: [u8; 7],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GroupMeta {
    phase: u32,
    count: u32,
    offset: u32,
    emb_lr: f32,
    dense_lr: f32,
    lin_lr: f32,
}

#[repr(C)]
struct M3HipState {
    _opaque: [u8; 0],
}

unsafe extern "C" {
    fn m3_hip_upload_pattern_tables(
        pat_nsq: *const u8,
        pat_coords: *const u8,
        pat_offsets: *const u32,
    ) -> i32;

    fn m3_hip_verify_features(
        n: i32,
        h_players: *const u64,
        h_opps: *const u64,
        h_out_pats: *mut u32,
        h_out_mob: *mut u32,
        h_out_globals: *mut u8,
    ) -> i32;

    fn m3_hip_create(
        weight_count: u32,
        block_cap: u32,
        batch_size: u32,
        emb_decay: f32,
        dense_decay: f32,
        lin_l2: f32,
        huber_delta: f32,
        update_linear: i32,
        h_lin_mirror: *const u32,
        h_init_emb: *const f32,
        h_init_heads: *const f32,
        h_init_bias: *const f32,
    ) -> *mut M3HipState;

    fn m3_hip_load_linear(
        s: *mut M3HipState,
        h_lin_w: *const f32,
        h_mob_w: *const f32,
        sq_prior: f32,
    ) -> i32;

    fn m3_hip_reset_epoch_stats(s: *mut M3HipState) -> i32;

    fn m3_hip_train_superblock(
        s: *mut M3HipState,
        num_groups: i32,
        h_groups: *const GroupMeta,
        h_records: *const RawRecord,
        total_records: u32,
        h_bucket_emb_lr: *const f32,
        h_phase_lin_lr: *const f32,
    ) -> i32;

    fn m3_hip_download_epoch(
        s: *mut M3HipState,
        h_metrics: *mut f64,
        h_phase_out_sum: *mut f64,
        h_phase_out_cnt: *mut u64,
        h_emb: *mut f32,
        h_emb_seen: *mut u32,
        h_heads: *mut f32,
        h_lin_w: *mut f32,
        h_lin_seen: *mut u32,
        h_mob_w: *mut f32,
        h_mob_seen: *mut u32,
        h_bias_w: *mut f32,
        h_bias_seen: *mut u32,
    ) -> i32;

    fn m3_hip_upload_recentered(
        s: *mut M3HipState,
        h_heads: *const f32,
        h_lin_w: *const f32,
        h_mob_w: *const f32,
        h_bias_w: *const f32,
    ) -> i32;

    fn m3_hip_destroy(s: *mut M3HipState);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum MirrorMode {
    Random,
    Alternate,
    Expand2x,
}

#[derive(Parser, Debug)]
struct Args {
    #[arg(long)]
    data: PathBuf,
    #[arg(long)]
    out_dir: PathBuf,
    #[arg(long, default_value = "4..=63")]
    stones: String,
    #[arg(long, default_value_t = 4)]
    epochs: u32,
    #[arg(long)]
    schedule_epochs: Option<u32>,
    #[arg(long)]
    limit: Option<u64>,
    #[arg(long, default_value_t = 8192)]
    block_records: usize,
    #[arg(long, default_value_t = 256)]
    batch: usize,
    /// Number of concurrent distinct-phase blocks per GPU superblock (<= 16; <= 6 guarantees distinct buckets).
    #[arg(long, default_value_t = 6)]
    groups: usize,
    #[arg(long, default_value_t = 0.0015)]
    embedding_lr: f32,
    #[arg(long, default_value_t = 0.08)]
    emb_decay: f32,
    #[arg(long, default_value_t = 0.005)]
    dense_lr: f32,
    #[arg(long, default_value_t = 0.002)]
    decay: f32,
    #[arg(long, default_value_t = 0.3)]
    linear_lr: f32,
    #[arg(long, default_value_t = 0.0001)]
    l2: f32,
    #[arg(long, default_value_t = 8.0)]
    huber_delta: f32,
    #[arg(long, default_value_t = 0.01)]
    min_lr_ratio: f32,
    #[arg(long, default_value_t = 32.0)]
    shrink: f32,
    #[arg(long, value_enum, default_value_t = MirrorMode::Alternate)]
    mirror_mode: MirrorMode,
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// Only run bit-exact GPU feature verification against CPU engine and exit.
    #[arg(long)]
    verify_only: bool,
    /// Optional validation `.rd` dataset for per-bucket overfitting monitor & best-bucket merging.
    #[arg(long)]
    val_data: Option<PathBuf>,
    /// Split name inside `--val-data` (`valid` or `test`).
    #[arg(long, default_value = "test")]
    val_split: String,
    /// Optional per-stone cap on `--val-data` positions.
    #[arg(long)]
    val_limit: Option<usize>,
    /// Stop a bucket if its validation MAE fails to improve for this many epochs (`0` = never stop, still merges best).
    #[arg(long, default_value_t = 0)]
    early_stop_patience: u32,
    /// Minimum 1-based epoch before early-stopping patience begins counting.
    #[arg(long, default_value_t = 8)]
    min_stop_epoch: u32,
    /// Optional pre-trained `.dpr2` model to initialize weights from (fine-tuning mode; preserves unseen weights).
    #[arg(long)]
    init_model: Option<PathBuf>,
    /// Initial Adagrad squared-gradient prior for linear weights when `--init-model` is set.
    #[arg(long, default_value_t = 100.0)]
    init_sq_prior: f32,
    /// Number of evenly strided training positions per phase used to zero-center exported quantized phase biases (`0` = disabled).
    #[arg(long, default_value_t = 4096)]
    bias_cal_samples: usize,
}

fn parse_stones(s: &str) -> (u8, u8) {
    let (a, b) = s.split_once("..=").expect("stones format: start..=end");
    (a.parse().unwrap(), b.parse().unwrap())
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn cosine_scale(progress: f64, min_ratio: f32) -> f32 {
    let t = progress.clamp(0.0, 1.0);
    let min_r = f64::from(min_ratio);
    (min_r + (1.0 - min_r) * 0.5 * (1.0 + (PI * t).cos())) as f32
}

fn rd_path(data: &Path, stones: u8, split: &str) -> PathBuf {
    data.join(format!("phase_{:02}", stones - 4))
        .join(format!("{split}.rd"))
}

fn rd_count(path: &Path) -> u64 {
    let len = fs::metadata(path).unwrap().len();
    assert!(len >= RD_MAGIC.len() as u64);
    (len - RD_MAGIC.len() as u64) / RD_RECORD_SIZE as u64
}

fn rd_read_slice(file: &mut File, start: u64, count: usize, buf: &mut Vec<u8>) -> Vec<RawRecord> {
    let bytes = count * RD_RECORD_SIZE;
    buf.resize(bytes, 0);
    file.seek(SeekFrom::Start(
        RD_MAGIC.len() as u64 + start * RD_RECORD_SIZE as u64,
    ))
    .unwrap();
    file.read_exact(buf).unwrap();
    let mut out = Vec::with_capacity(count);
    for chunk in buf.as_chunks::<RD_RECORD_SIZE>().0 {
        let player = u64::from_le_bytes(chunk[0..8].try_into().unwrap());
        let opponent = u64::from_le_bytes(chunk[8..16].try_into().unwrap());
        let val = i16::from_le_bytes(chunk[16..18].try_into().unwrap()) as i8;
        out.push(RawRecord {
            player,
            opponent,
            value: val,
            pad: [0; 7],
        });
    }
    out
}

fn upload_tables() {
    let mut nsq = [0u8; N_PATTERNS];
    let mut coords = [0u8; N_PATTERNS * M3_DIRS * MAX_PAT_SQ];
    let mut offsets = [0u32; N_PATTERNS];
    let sizes = pattern_table_sizes();
    let mut off = 0u32;
    for p in 0..N_PATTERNS {
        nsq[p] = PATTERN_COORDS[p].len() as u8;
        offsets[p] = off;
        off += sizes[p] as u32;
        for rot in 0..M3_DIRS {
            for (i, &c) in PATTERN_COORDS[p].iter().enumerate() {
                coords[(p * M3_DIRS + rot) * MAX_PAT_SQ + i] = rotate_coord(c, rot);
            }
        }
    }
    let rc =
        unsafe { m3_hip_upload_pattern_tables(nsq.as_ptr(), coords.as_ptr(), offsets.as_ptr()) };
    assert_eq!(rc, 0, "m3_hip_upload_pattern_tables failed");
}

fn verify_gpu_features(data: &Path) {
    let mut players = Vec::new();
    let mut opps = Vec::new();
    let mut buf = Vec::new();
    for s in [14u8, 24, 34, 44, 54, 62] {
        let p = rd_path(data, s, "train");
        if !p.exists() {
            continue;
        }
        let mut f = File::open(&p).unwrap();
        let n = rd_count(&p).min(2000) as usize;
        let recs = rd_read_slice(&mut f, 0, n, &mut buf);
        for r in recs {
            players.push(r.player);
            opps.push(r.opponent);
        }
    }
    let n = players.len();
    let mut gpu_pats = vec![0u32; n * N_FEATURES];
    let mut gpu_mob = vec![0u32; n];
    let mut gpu_glob = vec![0u8; n * 3];
    let rc = unsafe {
        m3_hip_verify_features(
            n as i32,
            players.as_ptr(),
            opps.as_ptr(),
            gpu_pats.as_mut_ptr(),
            gpu_mob.as_mut_ptr(),
            gpu_glob.as_mut_ptr(),
        )
    };
    assert_eq!(rc, 0, "m3_hip_verify_features failed");
    for i in 0..n {
        let board = Board::from_bits(players[i], opps[i]).unwrap();
        let feat = Features::of(&board);
        let glob = global_inputs(&board);
        assert_eq!(
            &gpu_pats[i * N_FEATURES..(i + 1) * N_FEATURES],
            &feat.patterns[..],
            "pattern mismatch at board {i}"
        );
        assert_eq!(
            gpu_mob[i] as usize, feat.mobility,
            "mob mismatch at board {i}"
        );
        assert_eq!(
            &gpu_glob[i * 3..(i + 1) * 3],
            &glob[..],
            "global mismatch at board {i}"
        );
    }
    eprintln!("VERIFY OK: {n} boards matched CPU Features::of + global_inputs 100% bit-exactly!");
}

fn mobility_targets(w: &[f32], seen: &[u32], reliable: f32) -> Vec<f32> {
    let anchors: Vec<usize> = (0..w.len())
        .filter(|&i| seen[i] as f32 >= reliable)
        .collect();
    let (Some(&first), Some(&last)) = (anchors.first(), anchors.last()) else {
        return vec![0.0; w.len()];
    };
    (0..w.len())
        .map(|i| {
            if i <= first {
                return w[first];
            }
            if i >= last {
                return w[last];
            }
            let pos = anchors.partition_point(|&a| a < i);
            let left = anchors[pos - 1];
            let right = anchors[pos];
            let t = (i - left) as f32 / (right - left) as f32;
            w[left] + (w[right] - w[left]) * t
        })
        .collect()
}

struct ExportedParts {
    bytes: Vec<u8>,
    model: Model,
    embeddings: Vec<[f32; PEN_DIM]>,
    phases: Vec<PatternPhase>,
    heads: Vec<Vec<f32>>,
    bias_cal_max_before: f64,
}

#[allow(clippy::too_many_arguments)]
fn recenter_and_export(
    trained: &[usize],
    active_buckets: &[bool; M3_BUCKETS],
    shared: &[u32],
    shrink: f32,
    preserve_unseen: bool,
    cal_samples: Option<&[Vec<(Board, i8)>; PHASE_COUNT]>,
    phase_out_sum: &[f64],
    phase_out_cnt: &[u64],
    emb_flat: &[f32],
    emb_seen: &[u32],
    heads_flat: &mut [f32],
    lin_w: &mut [f32],
    lin_seen: &[u32],
    mob_w: &mut [f32],
    mob_seen: &[u32],
    bias_w: &mut [f32],
) -> ExportedParts {
    let a = OrientedArchitecture::Direct128PwB6W2_16;
    let l = a.layout();
    let pat_sizes = pattern_table_sizes();

    // 1. Transfer mean NN output to linear bias & recenter linear tables (active buckets only)
    for &p in trained {
        if !active_buckets[a.emb_bucket(p)] || phase_out_cnt[p] == 0 {
            continue;
        }
        let mean_out = (phase_out_sum[p] / phase_out_cnt[p].max(1) as f64) as f32;
        heads_flat[p * HEAD_LEN + l.bias] -= mean_out;
        bias_w[p] += mean_out;

        let p_off = p * PATTERN_WEIGHT_COUNT;
        let mut t_off = 0;
        for size in pat_sizes {
            let mut sum = 0.0f64;
            let mut n = 0.0f64;
            for i in 0..size {
                let c = f64::from(lin_seen[p_off + t_off + i]);
                if c > 0.0 {
                    sum += c * f64::from(lin_w[p_off + t_off + i]);
                    n += c;
                }
            }
            let m = if n > 0.0 { (sum / n) as f32 } else { 0.0 };
            for i in 0..size {
                lin_w[p_off + t_off + i] -= m;
            }
            bias_w[p] += 4.0 * m;
            t_off += size;
        }
        let m_off = p * MOBILITY_WEIGHT_COUNT;
        let mut msum = 0.0f64;
        let mut mn = 0.0f64;
        for i in 0..MOBILITY_WEIGHT_COUNT {
            let c = f64::from(mob_seen[m_off + i]);
            if c > 0.0 {
                msum += c * f64::from(mob_w[m_off + i]);
                mn += c;
            }
        }
        let mm = if mn > 0.0 { (msum / mn) as f32 } else { 0.0 };
        for i in 0..MOBILITY_WEIGHT_COUNT {
            mob_w[m_off + i] -= mm;
        }
        bias_w[p] += mm;
    }

    // 2. Shrink embeddings toward table mean
    let state_count = NN_WEIGHT_COUNT * M3_BUCKETS;
    let mut embeddings = vec![[0.0f32; PEN_DIM]; state_count * M3_CHUNKS];
    for bucket in 0..M3_BUCKETS {
        let mut offset = bucket * NN_WEIGHT_COUNT;
        for size in nn_table_sizes() {
            let mut mean = [0.0f64; M3_BLOCK];
            let mut count = 0.0f64;
            for (i, &seen_u32) in emb_seen.iter().enumerate().skip(offset).take(size) {
                let n = f64::from(seen_u32);
                if n > 0.0 {
                    count += n;
                    let base = i * M3_BLOCK;
                    for (k, m) in mean.iter_mut().enumerate() {
                        *m += n * f64::from(emb_flat[base + k]);
                    }
                }
            }
            for (i, &seen_u32) in emb_seen.iter().enumerate().skip(offset).take(size) {
                let seen = seen_u32 as f32;
                let keep = if preserve_unseen {
                    1.0
                } else if seen + shrink > 0.0 {
                    seen / (seen + shrink)
                } else {
                    0.0
                };
                let base = i * M3_BLOCK;
                for c in 0..M3_CHUNKS {
                    let row = i * M3_CHUNKS + c;
                    for (j, slot) in embeddings[row].iter_mut().enumerate() {
                        let k = c * PEN_DIM + j;
                        let avg = if count > 0.0 {
                            (mean[k] / count) as f32
                        } else {
                            0.0
                        };
                        *slot = avg + keep * (emb_flat[base + k] - avg);
                    }
                }
            }
            offset += size;
        }
    }

    // 3. Export 60 linear phases + 60 dense heads (copying nearest trained phase)
    let nearest = |p: usize| *trained.iter().min_by_key(|&&q| (p.abs_diff(q), q)).unwrap();
    let mut raw_phases: Vec<(Vec<i16>, [i16; MOBILITY_WEIGHT_COUNT], i16)> =
        Vec::with_capacity(PHASE_COUNT);
    let mut heads = Vec::with_capacity(PHASE_COUNT);
    for p in 0..PHASE_COUNT {
        let q = nearest(p);
        let q_off = q * PATTERN_WEIGHT_COUNT;
        let patterns: Vec<i16> = (0..PATTERN_WEIGHT_COUNT)
            .map(|i| {
                let idx = q_off + shared[i] as usize;
                let seen = lin_seen[idx] as f32;
                let w = if preserve_unseen {
                    lin_w[idx]
                } else if seen + shrink > 0.0 {
                    lin_w[idx] * seen / (seen + shrink)
                } else {
                    0.0
                };
                (w * 128.0).round().clamp(i16::MIN.into(), i16::MAX.into()) as i16
            })
            .collect();
        let mq = q * MOBILITY_WEIGHT_COUNT;
        let mw = &mob_w[mq..mq + MOBILITY_WEIGHT_COUNT];
        let ms = &mob_seen[mq..mq + MOBILITY_WEIGHT_COUNT];
        let targets = if preserve_unseen {
            Vec::new()
        } else {
            mobility_targets(mw, ms, shrink.max(1.0))
        };
        let mobility = std::array::from_fn(|i| {
            let w = if preserve_unseen {
                mw[i]
            } else {
                let seen = ms[i] as f32;
                let keep = if seen + shrink > 0.0 {
                    seen / (seen + shrink)
                } else {
                    0.0
                };
                targets[i] + (mw[i] - targets[i]) * keep
            };
            (w * 128.0).round().clamp(i16::MIN.into(), i16::MAX.into()) as i16
        });
        let bias = (bias_w[q] * 128.0)
            .round()
            .clamp(i16::MIN.into(), i16::MAX.into()) as i16;
        raw_phases.push((patterns, mobility, bias));
        heads.push(heads_flat[q * HEAD_LEN..(q + 1) * HEAD_LEN].to_vec());
    }

    let build_phases = |raw: &[(Vec<i16>, [i16; MOBILITY_WEIGHT_COUNT], i16)]| -> Vec<PatternPhase> {
        raw.iter()
            .map(|(pat, mob, bias)| PatternPhase::from_flat(pat.clone(), *mob, *bias).unwrap())
            .collect()
    };

    let mut phases = build_phases(&raw_phases);
    let net = OrientedNetwork::from_f32(a, &embeddings, &heads).unwrap();
    let mut model = Model::from_pattern(
        PatternModel::new(phases.clone())
            .unwrap()
            .with_oriented(net)
            .unwrap(),
    );

    // 4. Post-quantization per-phase bias zero-centering on evenly strided training samples.
    //    Eliminates residual bias from shrink, int8/int16 quantization, and unshuffled end-of-epoch blocks.
    let mut bias_cal_max_before = 0.0f64;
    if let Some(samples) = cal_samples {
        let pat = model.pattern();
        let mut phase_err = [0.0f64; PHASE_COUNT];
        for &q in trained {
            let recs = &samples[q];
            if recs.is_empty() {
                continue;
            }
            let sum_err: f64 = recs
                .iter()
                .map(|&(board, target)| f64::from(pat.evaluate(&board)) - f64::from(target))
                .sum();
            let mean_err = sum_err / recs.len() as f64;
            phase_err[q] = mean_err;
            bias_cal_max_before = bias_cal_max_before.max(mean_err.abs());
        }
        for (p, slot) in raw_phases.iter_mut().enumerate() {
            let q = nearest(p);
            let delta = (phase_err[q] * 128.0).round() as i32;
            slot.2 = (i32::from(slot.2) - delta).clamp(i32::from(i16::MIN), i32::from(i16::MAX))
                as i16;
        }
        phases = build_phases(&raw_phases);
        let net2 = OrientedNetwork::from_f32(a, &embeddings, &heads).unwrap();
        model = Model::from_pattern(
            PatternModel::new(phases.clone())
                .unwrap()
                .with_oriented(net2)
                .unwrap(),
        );
    }

    let mut bytes = Vec::new();
    model.write_to(&mut bytes).unwrap();
    ExportedParts {
        bytes,
        model,
        embeddings,
        phases,
        heads,
        bias_cal_max_before,
    }
}

fn load_val_buckets(
    val_dir: &Path,
    split: &str,
    s_lo: u8,
    s_hi: u8,
    limit: Option<usize>,
) -> [Vec<(Board, i8)>; M3_BUCKETS] {
    let a = OrientedArchitecture::Direct128PwB6W2_16;
    let mut buckets: [Vec<(Board, i8)>; M3_BUCKETS] = std::array::from_fn(|_| Vec::new());
    let mut buf = Vec::new();
    for s in s_lo..=s_hi {
        let path = rd_path(val_dir, s, split);
        if !path.exists() {
            continue;
        }
        let n = rd_count(&path) as usize;
        let take = limit.map_or(n, |l| l.min(n));
        if take == 0 {
            continue;
        }
        let mut f = File::open(&path).unwrap();
        let recs = rd_read_slice(&mut f, 0, take, &mut buf);
        let p = s as usize - 4;
        let b = a.emb_bucket(p);
        for r in recs {
            if let Some(board) = Board::from_bits(r.player, r.opponent) {
                buckets[b].push((board, r.value));
            }
        }
    }
    buckets
}

fn eval_buckets(
    model: &Model,
    val_buckets: &[Vec<(Board, i8)>; M3_BUCKETS],
) -> [(f64, f64, usize); M3_BUCKETS] {
    let pat = model.pattern();
    let mut out = [(0.0f64, 0.0f64, 0usize); M3_BUCKETS];
    for b in 0..M3_BUCKETS {
        let recs = &val_buckets[b];
        if recs.is_empty() {
            continue;
        }
        let mut abs_sum = 0.0f64;
        let mut sq_sum = 0.0f64;
        for &(board, target) in recs {
            let err = f64::from(pat.evaluate(&board)) - f64::from(target);
            abs_sum += err.abs();
            sq_sum += err * err;
        }
        let n = recs.len() as f64;
        out[b] = (abs_sum / n, (sq_sum / n).sqrt(), recs.len());
    }
    out
}

fn write_best_merged(
    path: &Path,
    best_emb: &[Vec<[f32; PEN_DIM]>; M3_BUCKETS],
    best_phases: &[Vec<PatternPhase>; M3_BUCKETS],
    best_heads: &[Vec<Vec<f32>>; M3_BUCKETS],
) {
    let a = OrientedArchitecture::Direct128PwB6W2_16;
    let bucket_rows = NN_WEIGHT_COUNT * M3_CHUNKS;
    let mut embeddings = Vec::with_capacity(bucket_rows * M3_BUCKETS);
    let mut phases = Vec::with_capacity(PHASE_COUNT);
    let mut heads = Vec::with_capacity(PHASE_COUNT);
    for b in 0..M3_BUCKETS {
        embeddings.extend_from_slice(&best_emb[b]);
        phases.extend(best_phases[b].iter().cloned());
        heads.extend(best_heads[b].iter().cloned());
    }
    let net = OrientedNetwork::from_f32(a, &embeddings, &heads).unwrap();
    let model = PatternModel::new(phases)
        .unwrap()
        .with_oriented(net)
        .unwrap();
    let mut bytes = Vec::new();
    Model::from_pattern(model).write_to(&mut bytes).unwrap();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(path, &bytes).unwrap();
}

fn main() {
    let args = Args::parse();
    assert_eq!(PATTERN_WEIGHT_COUNT, NN_WEIGHT_COUNT);
    upload_tables();
    verify_gpu_features(&args.data);
    if args.verify_only {
        return;
    }

    fs::create_dir_all(&args.out_dir).unwrap();
    let (s_lo, s_hi) = parse_stones(&args.stones);
    let schedule_epochs = args.schedule_epochs.unwrap_or(args.epochs);
    let max_groups = args.groups.clamp(1, 16);

    let mut files: Vec<(u8, File, u64)> = Vec::new();
    let mut init_bias = [0.0f32; PHASE_COUNT];
    let mut trained = Vec::new();
    let mut cal_samples: [Vec<(Board, i8)>; PHASE_COUNT] = std::array::from_fn(|_| Vec::new());
    let mut tmp_buf = Vec::new();
    for s in s_lo..=s_hi {
        let path = rd_path(&args.data, s, "train");
        if !path.exists() {
            continue;
        }
        let n = rd_count(&path).min(args.limit.unwrap_or(u64::MAX));
        if n == 0 {
            continue;
        }
        let mut f = File::open(&path).unwrap();
        let p = s as usize - 4;
        // Sample evenly across the entire file (16 chunks) so unshuffled `.rd` files still give an unbiased mean & calibration set.
        let target_cal = args.bias_cal_samples.max(256).min(n as usize);
        let chunks = 16usize.min(target_cal);
        let per_chunk = target_cal.div_ceil(chunks);
        let mut mean_sum = 0.0f64;
        let mut mean_cnt = 0usize;
        for c in 0..chunks {
            let start = if chunks > 1 && n as usize > per_chunk {
                ((n as usize - per_chunk) * c) / (chunks - 1)
            } else {
                0
            } as u64;
            let take = per_chunk.min((n - start) as usize);
            let slice = rd_read_slice(&mut f, start, take, &mut tmp_buf);
            for r in slice {
                mean_sum += f64::from(r.value);
                mean_cnt += 1;
                if args.bias_cal_samples > 0
                    && cal_samples[p].len() < args.bias_cal_samples
                    && let Some(board) = Board::from_bits(r.player, r.opponent)
                {
                    cal_samples[p].push((board, r.value));
                }
            }
        }
        init_bias[p] = (mean_sum / mean_cnt.max(1) as f64) as f32;
        trained.push(p);
        files.push((s, f, n));
    }
    assert!(!files.is_empty(), "no training records found");

    let a = OrientedArchitecture::Direct128PwB6W2_16;
    let emb_states = NN_WEIGHT_COUNT * M3_BUCKETS;
    let preserve_unseen = args.init_model.is_some();
    let (init_emb, init_heads, init_lin_pair, init_model_loaded) =
        if let Some(init_path) = &args.init_model {
            let loaded = Model::weights_from_file(init_path)
                .unwrap_or_else(|e| panic!("failed to load --init-model {}: {e}", init_path.display()));
            let pat = loaded.pattern();
            let oriented = pat
                .oriented()
                .expect("--init-model must contain an OPN3/M3 oriented network");
            let (emb, heads) = oriented.to_f32();
            let (lin_w, mob_w, bias_w) = pat.export_linear_f32();
            assert_eq!(emb.len(), emb_states * M3_BLOCK);
            assert_eq!(heads.len(), PHASE_COUNT * HEAD_LEN);
            init_bias = bias_w;
            eprintln!(
                "Initialized weights from {} (init_sq_prior={})",
                init_path.display(),
                args.init_sq_prior
            );
            (emb, heads, Some((lin_w, mob_w)), Some(loaded))
        } else {
            let mut rng = StdRng::seed_from_u64(args.seed);
            let a = OrientedArchitecture::Direct128PwB6W2_16;
            let l = a.layout();
            let mut base_head = vec![0.0f32; HEAD_LEN];
            let bound = 0.5 * (6.0 / (3 + M3_BLOCK) as f32).sqrt();
            for x in &mut base_head[..l.b1] {
                *x = rng.gen_range(-bound..bound);
            }
            base_head[l.b1..l.w2].fill(0.35);
            let b2 = (6.0 / (M3_SOURCE * M3_DIRS + M3_SECOND) as f32).sqrt();
            for x in &mut base_head[l.w2..l.b2] {
                *x = rng.gen_range(-b2..b2);
            }
            for x in &mut base_head[l.output..l.bias] {
                *x = rng.gen_range(-0.25..0.25);
            }
            let mut heads = Vec::with_capacity(PHASE_COUNT * HEAD_LEN);
            for _ in 0..PHASE_COUNT {
                heads.extend_from_slice(&base_head);
            }
            let mut emb = vec![0.0f32; emb_states * M3_BLOCK];
            for x in &mut emb {
                *x = rng.gen_range(-0.02..0.02);
            }
            (emb, heads, None, None)
        };

    let mirror = mirror_weights();
    let shared: Vec<u32> = (0..mirror.len() as u32)
        .map(|i| i.min(mirror[i as usize]))
        .collect();

    let block_cap = if args.mirror_mode == MirrorMode::Expand2x {
        args.block_records * 2
    } else {
        args.block_records
    };
    let hip = unsafe {
        m3_hip_create(
            NN_WEIGHT_COUNT as u32,
            block_cap as u32,
            args.batch as u32,
            args.emb_decay,
            args.decay,
            args.l2,
            args.huber_delta,
            1,
            shared.as_ptr(),
            init_emb.as_ptr(),
            init_heads.as_ptr(),
            init_bias.as_ptr(),
        )
    };
    assert!(!hip.is_null(), "m3_hip_create failed");
    if let Some((lin_w, mob_w)) = init_lin_pair {
        let rc = unsafe {
            m3_hip_load_linear(hip, lin_w.as_ptr(), mob_w.as_ptr(), args.init_sq_prior)
        };
        assert_eq!(rc, 0, "m3_hip_load_linear failed");
    }
    drop(init_emb);
    drop(init_heads);

    let blocks_per_epoch: usize = files
        .iter()
        .map(|(_, _, n)| (*n as usize).div_ceil(args.block_records))
        .sum();

    // Reusable host buffers for epoch download
    let mut h_emb = vec![0.0f32; emb_states * M3_BLOCK];
    let mut h_emb_seen = vec![0u32; emb_states];
    let mut h_heads = vec![0.0f32; PHASE_COUNT * HEAD_LEN];
    let mut h_lin_w = vec![0.0f32; PHASE_COUNT * PATTERN_WEIGHT_COUNT];
    let mut h_lin_seen = vec![0u32; PHASE_COUNT * PATTERN_WEIGHT_COUNT];
    let mut h_mob_w = vec![0.0f32; PHASE_COUNT * MOBILITY_WEIGHT_COUNT];
    let mut h_mob_seen = vec![0u32; PHASE_COUNT * MOBILITY_WEIGHT_COUNT];
    let mut h_bias_w = vec![0.0f32; PHASE_COUNT];
    let mut h_bias_seen = vec![0u32; PHASE_COUNT];

    let mut super_records: Vec<RawRecord> = Vec::with_capacity(max_groups * block_cap);
    let mut super_groups: Vec<GroupMeta> = Vec::with_capacity(max_groups);

    // Optional per-bucket validation & early stopping state
    let val_buckets = args.val_data.as_ref().map(|dir| {
        let vb = load_val_buckets(dir, &args.val_split, s_lo, s_hi, args.val_limit);
        let total_v: usize = vb.iter().map(Vec::len).sum();
        eprintln!(
            "Loaded validation set ({total_v} positions across buckets: {:?})",
            vb.iter().map(Vec::len).collect::<Vec<_>>()
        );
        vb
    });
    let mut active_buckets = [true; M3_BUCKETS];
    let mut best_mae = [f64::INFINITY; M3_BUCKETS];
    let mut best_ep = [0u32; M3_BUCKETS];
    let mut stale_ep = [0u32; M3_BUCKETS];
    let mut best_emb: [Vec<[f32; PEN_DIM]>; M3_BUCKETS] = std::array::from_fn(|_| Vec::new());
    let mut best_phases: [Vec<PatternPhase>; M3_BUCKETS] = std::array::from_fn(|_| Vec::new());
    let mut best_heads: [Vec<Vec<f32>>; M3_BUCKETS] = std::array::from_fn(|_| Vec::new());

    if let (Some(vb), Some(init_m)) = (&val_buckets, &init_model_loaded) {
        let stats = eval_buckets(init_m, vb);
        let mut summary = String::new();
        for (b, &(b_mae, b_rmse, cnt)) in stats.iter().enumerate() {
            if cnt > 0 {
                summary.push_str(&format!(" b{b}:{b_mae:.3}/{b_rmse:.3}"));
            }
        }
        eprintln!("epoch 0 (init-model) val-buckets:{summary}");
    }

    for ep in 0..args.epochs {
        if active_buckets.iter().all(|&x| !x) {
            eprintln!("All buckets stopped early; finishing after epoch {}", ep);
            break;
        }
        let ep_t0 = Instant::now();
        assert_eq!(unsafe { m3_hip_reset_epoch_stats(hip) }, 0);
        let mut random = StdRng::seed_from_u64(args.seed.wrapping_add(u64::from(ep)));

        // Proportional global block schedule across [0.0, 1.0) for ACTIVE buckets only
        let mut schedule: Vec<(f64, usize, u64)> = Vec::with_capacity(blocks_per_epoch);
        for (index, (s, _, n)) in files.iter().enumerate() {
            let p = *s as usize - 4;
            if !active_buckets[a.emb_bucket(p)] {
                continue;
            }
            let mut b: Vec<u64> = (0..*n).step_by(args.block_records).collect();
            b.shuffle(&mut random);
            let k = b.len() as f64;
            for (j, start) in b.into_iter().enumerate() {
                let pos = (j as f64 + random.r#gen::<f64>()) / k;
                schedule.push((pos, index, start));
            }
        }
        schedule.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let active_blocks_in_ep = schedule.len().max(1) as f64;

        // Pack into superblocks of up to `max_groups` distinct phases (and distinct buckets when max_groups <= 6).
        let distinct_buckets = max_groups <= M3_BUCKETS;
        let mut cursor = 0usize;
        let mut pending: Vec<(usize, u64)> = Vec::new();
        let mut block_done = 0usize;

        while cursor < schedule.len() || !pending.is_empty() {
            super_records.clear();
            super_groups.clear();
            let mut used_phase = [false; PHASE_COUNT];
            let mut used_bucket = [false; M3_BUCKETS];
            let mut bucket_emb_lr = [0.0f32; M3_BUCKETS];
            let mut phase_lin_lr = [0.0f32; PHASE_COUNT];

            let mut next_pending = Vec::new();
            let mut try_add = |index: usize, start: u64| -> bool {
                let s = files[index].0;
                let p = s as usize - 4;
                let b = a.emb_bucket(p);
                if super_groups.len() >= max_groups
                    || used_phase[p]
                    || (distinct_buckets && used_bucket[b])
                {
                    return false;
                }
                used_phase[p] = true;
                used_bucket[b] = true;

                let progress = (f64::from(ep) + (block_done as f64) / active_blocks_in_ep)
                    / f64::from(schedule_epochs).max(1.0);
                let lr_scale = cosine_scale(progress, args.min_lr_ratio);
                block_done += 1;

                let emb_lr = args.embedding_lr * lr_scale;
                let dense_lr = args.dense_lr * lr_scale;
                let lin_lr = args.linear_lr * lr_scale;
                bucket_emb_lr[b] = emb_lr;
                phase_lin_lr[p] = lin_lr;

                let count = args.block_records.min((files[index].2 - start) as usize);
                let mut batch = rd_read_slice(&mut files[index].1, start, count, &mut tmp_buf);
                match args.mirror_mode {
                    MirrorMode::Expand2x => {
                        let orig_len = batch.len();
                        batch.reserve(orig_len);
                        for i in 0..orig_len {
                            let mut m = batch[i];
                            m.player = m.player.swap_bytes();
                            m.opponent = m.opponent.swap_bytes();
                            batch.push(m);
                        }
                    }
                    MirrorMode::Alternate => {
                        let odd_ep = (ep & 1) == 1;
                        let phase_salt =
                            u64::from(s).wrapping_mul(0x517c_c1b7_2722_0a95) ^ args.seed;
                        for (i, r) in batch.iter_mut().enumerate() {
                            let base_flip = (splitmix64((start + i as u64) ^ phase_salt) & 1) != 0;
                            if base_flip ^ odd_ep {
                                r.player = r.player.swap_bytes();
                                r.opponent = r.opponent.swap_bytes();
                            }
                        }
                    }
                    MirrorMode::Random => {
                        for r in &mut batch {
                            if random.r#gen::<bool>() {
                                r.player = r.player.swap_bytes();
                                r.opponent = r.opponent.swap_bytes();
                            }
                        }
                    }
                }
                batch.shuffle(&mut random);

                let off = super_records.len() as u32;
                let cnt = batch.len() as u32;
                super_records.extend_from_slice(&batch);
                super_groups.push(GroupMeta {
                    phase: p as u32,
                    count: cnt,
                    offset: off,
                    emb_lr,
                    dense_lr,
                    lin_lr,
                });
                true
            };

            let mut added = 0usize;
            for (index, start) in pending.drain(..) {
                if try_add(index, start) {
                    added += 1;
                } else {
                    next_pending.push((index, start));
                }
            }
            while cursor < schedule.len() && added < max_groups {
                let (_, index, start) = schedule[cursor];
                cursor += 1;
                if try_add(index, start) {
                    added += 1;
                } else {
                    next_pending.push((index, start));
                    if next_pending.len() >= 64 {
                        break;
                    }
                }
            }
            drop(try_add);
            pending = next_pending;

            let rc = unsafe {
                m3_hip_train_superblock(
                    hip,
                    super_groups.len() as i32,
                    super_groups.as_ptr(),
                    super_records.as_ptr(),
                    super_records.len() as u32,
                    bucket_emb_lr.as_ptr(),
                    phase_lin_lr.as_ptr(),
                )
            };
            assert_eq!(rc, 0, "m3_hip_train_superblock failed");
        }

        let mut metrics = [0.0f64; 3];
        let mut phase_out_sum = [0.0f64; PHASE_COUNT];
        let mut phase_out_cnt = [0u64; PHASE_COUNT];
        assert_eq!(
            unsafe {
                m3_hip_download_epoch(
                    hip,
                    metrics.as_mut_ptr(),
                    phase_out_sum.as_mut_ptr(),
                    phase_out_cnt.as_mut_ptr(),
                    h_emb.as_mut_ptr(),
                    h_emb_seen.as_mut_ptr(),
                    h_heads.as_mut_ptr(),
                    h_lin_w.as_mut_ptr(),
                    h_lin_seen.as_mut_ptr(),
                    h_mob_w.as_mut_ptr(),
                    h_mob_seen.as_mut_ptr(),
                    h_bias_w.as_mut_ptr(),
                    h_bias_seen.as_mut_ptr(),
                )
            },
            0
        );

        let cal_ref = (args.bias_cal_samples > 0).then_some(&cal_samples);
        let exported = recenter_and_export(
            &trained,
            &active_buckets,
            &shared,
            args.shrink,
            preserve_unseen,
            cal_ref,
            &phase_out_sum,
            &phase_out_cnt,
            &h_emb,
            &h_emb_seen,
            &mut h_heads,
            &mut h_lin_w,
            &h_lin_seen,
            &mut h_mob_w,
            &h_mob_seen,
            &mut h_bias_w,
        );
        // Upload recentered weights back to GPU for next epoch
        assert_eq!(
            unsafe {
                m3_hip_upload_recentered(
                    hip,
                    h_heads.as_ptr(),
                    h_lin_w.as_ptr(),
                    h_mob_w.as_ptr(),
                    h_bias_w.as_ptr(),
                )
            },
            0
        );

        let ep_dir = args.out_dir.join(format!("epoch-{}", ep + 1));
        fs::create_dir_all(&ep_dir).unwrap();
        let out_path = ep_dir.join("model.dpr2");
        fs::write(&out_path, &exported.bytes).unwrap();
        fs::write(args.out_dir.join("model.dpr2"), &exported.bytes).unwrap();

        let dt = ep_t0.elapsed().as_secs_f64();
        let samples = metrics[2];
        let mae = metrics[0] / samples.max(1.0);
        let loss = metrics[1] / samples.max(1.0);
        eprintln!(
            "epoch {} samples {:.0} train_MAE {:.6} loss {:.6} bias_cal_max_before {:.3} elapsed {:.2}s ({:.2}M samples/s)",
            ep + 1,
            samples,
            mae,
            loss,
            exported.bias_cal_max_before,
            dt,
            samples / dt / 1e6
        );

        if let Some(vb) = &val_buckets {
            let stats = eval_buckets(&exported.model, vb);
            let bucket_rows = NN_WEIGHT_COUNT * M3_CHUNKS;
            let mut summary = String::new();
            for b in 0..M3_BUCKETS {
                let (b_mae, b_rmse, cnt) = stats[b];
                let p_lo = b * 10;
                let p_hi = p_lo + 10;
                let improved = if cnt > 0 {
                    b_mae + 1e-4 < best_mae[b]
                } else {
                    // Buckets with 0 val records (e.g. bucket 0: stones 4..13) track bucket 1.
                    best_ep[b] == 0 || (b == 0 && best_ep[1] == ep + 1)
                };
                if improved && active_buckets[b] {
                    if cnt > 0 {
                        best_mae[b] = b_mae;
                    }
                    best_ep[b] = ep + 1;
                    stale_ep[b] = 0;
                    best_emb[b] =
                        exported.embeddings[b * bucket_rows..(b + 1) * bucket_rows].to_vec();
                    best_phases[b] = exported.phases[p_lo..p_hi].to_vec();
                    best_heads[b] = exported.heads[p_lo..p_hi].to_vec();
                } else if cnt > 0 && active_buckets[b] && ep + 1 >= args.min_stop_epoch {
                    stale_ep[b] += 1;
                    if args.early_stop_patience > 0 && stale_ep[b] >= args.early_stop_patience {
                        active_buckets[b] = false;
                        if b == 1 && stats[0].2 == 0 {
                            active_buckets[0] = false;
                        }
                    }
                }
                let tag = if active_buckets[b] { "ON" } else { "STOP" };
                if cnt > 0 {
                    summary.push_str(&format!(
                        " b{b}:{b_mae:.3}/{b_rmse:.3}(best@{},st={},{tag})",
                        best_ep[b], stale_ep[b]
                    ));
                } else {
                    summary.push_str(&format!(" b{b}:n/a(ep{},{tag})", best_ep[b]));
                }
            }
            // Keep bucket 0 synced to bucket 1's best epoch if bucket 0 had no validation records
            if stats[0].2 == 0 && best_ep[1] == ep + 1 && active_buckets[0] {
                best_ep[0] = ep + 1;
                best_emb[0] = exported.embeddings[0..bucket_rows].to_vec();
                best_phases[0] = exported.phases[0..10].to_vec();
                best_heads[0] = exported.heads[0..10].to_vec();
            }
            write_best_merged(
                &args.out_dir.join("best-merged/model.dpr2"),
                &best_emb,
                &best_phases,
                &best_heads,
            );
            eprintln!("  val-buckets:{summary}");
        }
    }

    unsafe { m3_hip_destroy(hip) };
}
