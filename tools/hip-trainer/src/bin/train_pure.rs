use clap::{Parser, ValueEnum};
use deft_reversi_engine::{
    Board, EndgameOrd16, EndgameOrderingHead, MOBILITY_WEIGHT_COUNT, Model, OPN4_ORD16_DIM,
    OPN4_ORD16_PHASE_START, OPN4_STATES, PHASE_COUNT, PatternModel, PureNnueConfig,
    PureNnueNetwork, opn4_ord16_head_len_ext,
};
const OPN4_PAT_SLOT: [usize; 14] = [0, 0, 1, 1, 0, 1, 1, 1, 0, 0, 1, 0, 0, 1];
use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use std::{
    f64::consts::PI,
    fs::{self, File},
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    time::Instant,
};

const DIRS: usize = 4;
const MAX_PAT: usize = 14;
const MAX_PAT_SQ: usize = 10;
const RD_MAGIC: &[u8] = b"RDGBBVAL1\n";
const RD_RECORD_SIZE: usize = 18;

const PLAN_A_COORDS: [&[u8]; 14] = [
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum ArchChoice {
    /// 24d main + 8d skip = 32B/state (W2 48->16)
    P1,
    /// 32d main + 0d skip = 32B/state (W2 64->16)
    P2a,
    /// 32d main + 8d skip = 40B/state (W2 64->16)
    P2b,
    /// 56d main + 8d skip = 64B/state (W2 112->16)
    P3,
    /// 48d main + 8d skip = 56B/state (W2 96->16)
    P4,
    /// 64d main + 0d skip = 64B/state (W2 128->16)
    P5,
}

impl ArchChoice {
    fn id_and_dims(self) -> (i32, usize, usize) {
        match self {
            Self::P1 => (0, 24, 8),
            Self::P2a => (1, 32, 0),
            Self::P2b => (2, 32, 8),
            Self::P3 => (3, 56, 8),
            Self::P4 => (4, 48, 8),
            Self::P5 => (5, 64, 0),
        }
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
struct PureNnueState {
    _opaque: [u8; 0],
}

unsafe extern "C" {
    fn pure_nnue_head_len(
        main_dim: i32,
        skip_dim: i32,
        use_film: i32,
        n_slots: i32,
        w2_dim: i32,
        shared_skip: i32,
        ord_pw: i32,
    ) -> i32;
    fn pure_nnue_upload_tables(
        pat_nsq: *const u8,
        pat_coords: *const u8,
        pat_offsets: *const u32,
    ) -> i32;
    fn pure_nnue_create(
        arch_id: i32,
        main_dim: i32,
        skip_dim: i32,
        n_buckets: i32,
        use_film: i32,
        n_slots: i32,
        w2_dim: i32,
        shared_skip: i32,
        parity_buckets: i32,
        ord_pw: i32,
        weight_count: u32,
        block_cap: u32,
        batch_size: u32,
        emb_decay: f32,
        dense_decay: f32,
        lin_l2: f32,
        huber_delta: f32,
        h_init_emb: *const f32,
        h_init_heads: *const f32,
        h_init_mob: *const f32,
        h_init_bias: *const f32,
    ) -> *mut PureNnueState;
    fn pure_nnue_set_ord16_range(s: *mut PureNnueState, phase_start: i32, num_phases: i32);
    fn pure_nnue_reset_epoch_stats(s: *mut PureNnueState) -> i32;
    fn pure_nnue_train_superblock(
        s: *mut PureNnueState,
        num_groups: i32,
        h_groups: *const GroupMeta,
        h_records: *const RawRecord,
        total_records: u32,
        h_bucket_emb_lr: *const f32,
    ) -> i32;
    fn pure_nnue_get_metrics(s: *mut PureNnueState, h_metrics: *mut f64) -> i32;
    fn pure_nnue_download_weights(
        s: *mut PureNnueState,
        h_emb: *mut f32,
        h_emb_seen: *mut u32,
        h_heads: *mut f32,
        h_mob_w: *mut f32,
        h_mob_seen: *mut u32,
        h_bias_w: *mut f32,
    ) -> i32;
    fn pure_nnue_destroy(s: *mut PureNnueState);
}

#[derive(Parser, Debug)]
struct Args {
    #[arg(long, value_enum, default_value_t = ArchChoice::P3)]
    arch: ArchChoice,
    #[arg(long, default_value_t = 6)]
    buckets: usize,
    #[arg(long)]
    film: bool,
    #[arg(long, default_value_t = 1)]
    slots: usize,
    #[arg(long, default_value_t = 16)]
    w2: usize,
    /// Shared pre-clamp linear skip over all `main_dim` accumulator channels (requires `skip_dim == 0`).
    #[arg(long)]
    shared_skip: bool,
    /// Split buckets by turn parity `(phase / group_len) * 2 + (phase & 1)` (requires even `--buckets`).
    #[arg(long)]
    parity_buckets: bool,
    /// Train a dedicated EndgameOrd16 ordering NN (stones 40..=63) and attach to this OPN4 `.dpr2`.
    #[arg(long)]
    train_ord16: Option<PathBuf>,
    /// EndgameOrd16 Layer-2 width: 0 = 1-layer SCReLU; 8/16 = CReLU 64->W2; with --ord16-pairwise: 8/16/32 = Pairwise 32->W2.
    #[arg(long, default_value_t = 8)]
    ord16_w2: usize,
    /// Use Pairwise (16->8) activation in EndgameOrd16 Layer-1 before C4-shared W2 (32->W2) + 16ch shared skip.
    #[arg(long)]
    ord16_pairwise: bool,
    /// EndgameOrd16 bucket count: 1 = shared endgame (8.94 MiB), 2 = parity split (17.88 MiB).
    #[arg(long, default_value_t = 2)]
    ord16_buckets: usize,
    #[arg(long)]
    data: Option<PathBuf>,
    #[arg(long)]
    val_data: Option<PathBuf>,
    #[arg(long, default_value = "valid")]
    val_split: String,
    #[arg(long)]
    val_limit: Option<usize>,
    #[arg(long)]
    out_dir: PathBuf,
    #[arg(long, default_value = "4..=63")]
    stones: String,
    #[arg(long, default_value_t = 12)]
    epochs: u32,
    #[arg(long)]
    limit: Option<u64>,
    #[arg(long, default_value_t = 8192)]
    block_records: usize,
    #[arg(long, default_value_t = 256)]
    batch: usize,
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
    #[arg(long, default_value_t = 1)]
    seed: u64,
    #[arg(long, default_value_t = 4096)]
    bias_cal_samples: usize,
    #[arg(long, default_value_t = 2)]
    eval_every: u32,
    /// Write an initialized dummy model.dpr2 for CPU NPS benchmarking without GPU training.
    #[arg(long)]
    export_dummy: bool,
    /// Skip GPU training and only fit/export Ord-1/2/3 heads onto an existing model.dpr2.
    #[arg(long)]
    fit_ordering_only: Option<PathBuf>,
    /// Optional warm-start OPN4 `.dpr2` checkpoint (for Stage-2 fine-tuning after pretraining).
    #[arg(long)]
    init_from: Option<PathBuf>,
}

fn rotate_coord(coord: u8, rot: usize) -> u8 {
    let f = coord % 8;
    let r = coord / 8;
    match rot {
        0 => r * 8 + f,
        1 => (7 - f) * 8 + r,
        2 => (7 - r) * 8 + (7 - f),
        3 => f * 8 + (7 - r),
        _ => unreachable!(),
    }
}

fn build_tables() -> ([u8; MAX_PAT], [u8; MAX_PAT * DIRS * MAX_PAT_SQ], [u32; MAX_PAT], Vec<usize>) {
    let mut pat_nsq = [0u8; MAX_PAT];
    let mut pat_coords = [0u8; MAX_PAT * DIRS * MAX_PAT_SQ];
    let mut pat_offsets = [0u32; MAX_PAT];
    let mut pat_sizes = Vec::with_capacity(MAX_PAT);
    let mut off = 0u32;
    for p in 0..MAX_PAT {
        let len = PLAN_A_COORDS[p].len();
        let sz = 3usize.pow(len as u32);
        pat_nsq[p] = len as u8;
        pat_offsets[p] = off;
        pat_sizes.push(sz);
        off += sz as u32;
        for rot in 0..DIRS {
            for (i, &c) in PLAN_A_COORDS[p].iter().enumerate() {
                pat_coords[(p * DIRS + rot) * MAX_PAT_SQ + i] = rotate_coord(c, rot);
            }
        }
    }
    assert_eq!(off as usize, OPN4_STATES);
    (pat_nsq, pat_coords, pat_offsets, pat_sizes)
}

fn rd_path(dir: &Path, stones: u8, split: &str) -> PathBuf {
    let phase = stones - 4;
    dir.join(format!("phase_{phase:02}")).join(format!("{split}.rd"))
}

fn rd_count(path: &Path) -> u64 {
    let len = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    if len < RD_MAGIC.len() as u64 { 0 } else { (len - RD_MAGIC.len() as u64) / RD_RECORD_SIZE as u64 }
}

fn rd_read_slice(file: &mut File, start: u64, count: usize, buf: &mut Vec<u8>) -> Vec<RawRecord> {
    let bytes = count * RD_RECORD_SIZE;
    buf.resize(bytes, 0);
    file.seek(SeekFrom::Start(RD_MAGIC.len() as u64 + start * RD_RECORD_SIZE as u64)).unwrap();
    file.read_exact(buf).unwrap();
    let mut out = Vec::with_capacity(count);
    for c in buf.chunks_exact(RD_RECORD_SIZE) {
        let player = u64::from_le_bytes(c[0..8].try_into().unwrap());
        let opponent = u64::from_le_bytes(c[8..16].try_into().unwrap());
        let value = c[16] as i8;
        out.push(RawRecord { player, opponent, value, pad: [0; 7] });
    }
    out
}

fn parse_stones(spec: &str) -> (u8, u8) {
    if let Some((a, b)) = spec.split_once("..=") {
        (a.parse().unwrap(), b.parse().unwrap())
    } else if let Some((a, b)) = spec.split_once("..") {
        (a.parse().unwrap(), b.parse().unwrap())
    } else {
        let v: u8 = spec.parse().unwrap();
        (v, v)
    }
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn cosine_scale(progress: f64, min_ratio: f64) -> f32 {
    let p = progress.clamp(0.0, 1.0);
    (min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + (PI * p).cos())) as f32
}

fn init_weights(cfg: PureNnueConfig, seed: u64) -> (Vec<f32>, Vec<f32>) {
    let mut rng = StdRng::seed_from_u64(seed ^ 0x4f50_4e34_u64);
    let stride = cfg.stride();
    let mut emb = vec![0.0f32; cfg.n_buckets * OPN4_STATES * stride];
    for x in &mut emb {
        *x = rng.gen_range(-0.02f32..0.02f32);
    }
    let hlen = cfg.head_len();
    let mut heads = vec![0.0f32; PHASE_COUNT * hlen];
    let w2_in = cfg.w2_in();
    let w2_s = (2.0 / w2_in as f32).sqrt();
    let out_s = (2.0 / (4 * cfg.w2_dim) as f32).sqrt();
    for p in 0..PHASE_COUNT {
        let h = &mut heads[p * hlen..(p + 1) * hlen];
        for i in 0..(cfg.n_slots * 3 * cfg.main_dim) {
            h[i] = rng.gen_range(-0.05..0.05);
        }
        for i in 0..(cfg.n_slots * cfg.main_dim) {
            h[cfg.off_b1() + i] = 0.5;
        }
        if cfg.use_film {
            for i in 0..(cfg.n_slots * cfg.main_dim) {
                h[cfg.off_gamma() + i] = 1.0;
            }
        }
        for i in cfg.off_w2()..cfg.off_b2() {
            h[i] = rng.gen_range(-w2_s..w2_s);
        }
        for i in cfg.off_b2()..cfg.off_out() {
            h[i] = 0.1;
        }
        for i in cfg.off_out()..cfg.off_skip_w() {
            h[i] = rng.gen_range(-out_s..out_s);
        }
        let skip_s = if cfg.shared_skip { 0.05 } else { 0.1 };
        for i in cfg.off_skip_w()..cfg.off_bias() {
            h[i] = rng.gen_range(-skip_s..skip_s);
        }
        h[cfg.off_bias()] = 0.0;
    }
    (emb, heads)
}

fn mobility_targets(weights: &[f32], seen: &[u32], shrink: f32) -> [f32; MOBILITY_WEIGHT_COUNT] {
    let (mut sw, mut sx, mut sy, mut sxx, mut sxy) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (i, (&w, &c)) in weights.iter().zip(seen.iter()).enumerate() {
        if c > 0 {
            let wt = f64::from(c) / (f64::from(c) + f64::from(shrink));
            let x = i as f64 - 64.0;
            let y = f64::from(w);
            sw += wt; sx += wt * x; sy += wt * y; sxx += wt * x * x; sxy += wt * x * y;
        }
    }
    let den = sw * sxx - sx * sx;
    let (slope, intercept) = if sw > 0.0 && den.abs() > 1e-9 {
        let a = (sw * sxy - sx * sy) / den;
        (a, (sy - a * sx) / sw)
    } else if sw > 0.0 {
        (0.0, sy / sw)
    } else {
        (0.0, 0.0)
    };
    std::array::from_fn(|i| (intercept + slope * (i as f64 - 64.0)) as f32)
}

fn fit_ridge(x_rows: &[Vec<f64>], y: &[f64], lambda: f64) -> Vec<f64> {
    let n = x_rows.len();
    let d = x_rows[0].len() + 1;
    let mut a = vec![vec![0.0f64; d + 1]; d];
    for r in 0..n {
        let xr = &x_rows[r];
        let yr = y[r];
        for i in 0..d {
            let xi = if i + 1 < d { xr[i] } else { 1.0 };
            a[i][d] += xi * yr;
            for j in i..d {
                let xj = if j + 1 < d { xr[j] } else { 1.0 };
                a[i][j] += xi * xj;
            }
        }
    }
    for i in 0..d {
        for j in 0..i { a[i][j] = a[j][i]; }
        a[i][i] += if i + 1 < d { lambda } else { 1e-9 };
    }
    for col in 0..d {
        let mut piv = col;
        let mut mv = a[col][col].abs();
        for r in (col + 1)..d {
            if a[r][col].abs() > mv { mv = a[r][col].abs(); piv = r; }
        }
        a.swap(col, piv);
        let diag = a[col][col];
        if diag.abs() < 1e-12 { continue; }
        for j in col..=d { a[col][j] /= diag; }
        for r in 0..d {
            if r == col { continue; }
            let f = a[r][col];
            if f != 0.0 {
                for j in col..=d { a[r][j] -= f * a[col][j]; }
            }
        }
    }
    (0..d).map(|i| a[i][d]).collect()
}

#[allow(clippy::too_many_arguments)]
fn build_exported_model(
    cfg: PureNnueConfig,
    pat_sizes: &[usize],
    trained: &[usize],
    shrink: f32,
    cal_samples: Option<&[Vec<(Board, i8)>; PHASE_COUNT]>,
    h_emb: &[f32],
    h_emb_seen: &[u32],
    h_heads: &[f32],
    h_mob_w: &[f32],
    h_mob_seen: &[u32],
    h_bias_w: &[f32],
) -> (Model, Vec<f32>, Vec<Vec<f32>>, Vec<[i16; 128]>, Vec<i16>, f64) {
    let stride = cfg.stride();
    let hlen = cfg.head_len();
    let mut shrunk_emb = vec![0.0f32; cfg.n_buckets * OPN4_STATES * stride];
    for bkt in 0..cfg.n_buckets {
        let mut offset = bkt * OPN4_STATES;
        for &sz in pat_sizes {
            let mut mean = [0.0f64; 72];
            let mut count = 0.0f64;
            for i in offset..(offset + sz) {
                let n = f64::from(h_emb_seen[i]);
                if n > 0.0 {
                    count += n;
                    let base = i * stride;
                    for k in 0..stride { mean[k] += n * f64::from(h_emb[base + k]); }
                }
            }
            for i in offset..(offset + sz) {
                let seen = h_emb_seen[i] as f32;
                let keep = if seen + shrink > 0.0 { seen / (seen + shrink) } else { 0.0 };
                let base = i * stride;
                for k in 0..stride {
                    let avg = if count > 0.0 { (mean[k] / count) as f32 } else { 0.0 };
                    shrunk_emb[base + k] = avg + keep * (h_emb[base + k] - avg);
                }
            }
            offset += sz;
        }
    }

    let nearest = |p: usize| *trained.iter().min_by_key(|&&q| (p.abs_diff(q), q)).unwrap();
    let mut heads = Vec::with_capacity(PHASE_COUNT);
    let mut mob_i16 = Vec::with_capacity(PHASE_COUNT);
    let mut bias_i16 = Vec::with_capacity(PHASE_COUNT);
    for p in 0..PHASE_COUNT {
        let q = nearest(p);
        heads.push(h_heads[q * hlen..(q + 1) * hlen].to_vec());
        let mq = q * MOBILITY_WEIGHT_COUNT;
        let mw = &h_mob_w[mq..mq + MOBILITY_WEIGHT_COUNT];
        let ms = &h_mob_seen[mq..mq + MOBILITY_WEIGHT_COUNT];
        let targets = mobility_targets(mw, ms, shrink.max(1.0));
        let mob = std::array::from_fn(|i| {
            let seen = ms[i] as f32;
            let keep = if seen + shrink > 0.0 { seen / (seen + shrink) } else { 0.0 };
            let w = targets[i] + (mw[i] - targets[i]) * keep;
            (w * 128.0).round().clamp(i16::MIN.into(), i16::MAX.into()) as i16
        });
        mob_i16.push(mob);
        bias_i16.push((h_bias_w[q] * 128.0).round().clamp(i16::MIN.into(), i16::MAX.into()) as i16);
    }

    let make_model = |emb: &[f32], hs: &[Vec<f32>], mob: &[[i16; 128]], bias: &[i16]| -> Model {
        let net = PureNnueNetwork::from_f32(cfg, emb, hs, EndgameOrderingHead::default()).unwrap();
        let pm = PatternModel::from_pure_nnue(mob, bias, net).unwrap();
        Model::from_pattern(pm)
    };

    let mut model = make_model(&shrunk_emb, &heads, &mob_i16, &bias_i16);
    // Parity sanity check: compare pure FP32 forward (using h_emb/h_heads/h_mob_w/h_bias_w) vs integer OPN4!
    if let Some(samples) = cal_samples {
        let q = 30usize; // stones 34
        if !samples[q].is_empty() {
            let pat = model.pattern();
            let bkt_off = cfg.bucket_of(q) * OPN4_STATES;
            let hh = &heads[q];
            let sizes = deft_reversi_engine::pattern_table_sizes();
            let mut max_diff = 0.0f64;
            let mut sum_fp32_err = 0.0f64;
            let mut sum_int_err = 0.0f64;
            let nchk = samples[q].len().min(500);
            for &(b, t) in &samples[q][..nchk] {
                let feats = deft_reversi_engine::Features::of(&b);
                let mut idx = [0usize; 56];
                let mut off = 0u32;
                for p in 0..14 {
                    for r in 0..4 { idx[p * 4 + r] = (feats.patterns[p * 4 + r] - off) as usize; }
                    off += sizes[p] as u32;
                }
                let my_m = b.legal_moves().len() as u32;
                let opp_m = Board::from_bits(b.opponent_bits(), b.player_bits()).unwrap().legal_moves().len() as u32;
                let mob_idx = 64 + my_m as usize - opp_m as usize;
                let g = deft_reversi_engine::global_inputs(&b);
                let gf = [g[0] as f64 / 127.0, g[1] as f64 / 127.0, g[2] as f64 / 127.0];
                let mut pw = vec![[0.0f64; 64]; 4];
                let mut skip_sum = [0.0f64; 8];
                let mut pat_off = 0usize;
                let mut acc = vec![[[0.0f64; 64]; 2]; 4];
                for p in 0..14 {
                    let slot = if cfg.n_slots == 1 { 0 } else { OPN4_PAT_SLOT[p] };
                    for r in 0..4 {
                        let st = bkt_off + pat_off + idx[p * 4 + r];
                        let base = st * stride;
                        for k in 0..cfg.main_dim { acc[r][slot][k] += shrunk_emb[base + k] as f64; }
                        for k in 0..cfg.skip_dim { skip_sum[k] += shrunk_emb[base + cfg.main_dim + k] as f64; }
                    }
                    pat_off += sizes[p];
                }
                for r in 0..4 {
                    for slot in 0..cfg.n_slots {
                        let mut pre = [0.0f64; 64];
                        let w1_base = slot * 3 * cfg.main_dim;
                        for k in 0..cfg.main_dim {
                            let bk = hh[cfg.off_b1() + slot * cfg.main_dim + k] as f64
                                + gf[0] * hh[w1_base + k] as f64
                                + gf[1] * hh[w1_base + cfg.main_dim + k] as f64
                                + gf[2] * hh[w1_base + 2 * cfg.main_dim + k] as f64;
                            let gm = if cfg.use_film { hh[cfg.off_gamma() + slot * cfg.main_dim + k] as f64 } else { 1.0 };
                            pre[k] = (acc[r][slot][k] * gm + bk).clamp(0.0, 1.0);
                        }
                        for j in 0..cfg.pw_dim() {
                            pw[r][slot * cfg.pw_dim() + j] = pre[j] * pre[j + cfg.pw_dim()];
                        }
                    }
                }
                let mut nn = hh[cfg.off_bias()] as f64;
                let slot_pw = cfg.slot_pw();
                let w2_dim = cfg.w2_dim;
                for r in 0..4 {
                    for j in 0..w2_dim {
                        let mut p2 = hh[cfg.off_b2() + j] as f64;
                        for d in 0..4 {
                            for s in 0..slot_pw {
                                p2 += pw[(d + r) & 3][s] * hh[cfg.off_w2() + (d * slot_pw + s) * w2_dim + j] as f64;
                            }
                        }
                        let c = p2.clamp(0.0, 1.0);
                        nn += c * c * hh[cfg.off_out() + j] as f64;
                    }
                }
                if cfg.shared_skip {
                    for k in 0..cfg.main_dim {
                        let a_sum = acc[0][0][k] + acc[1][0][k] + acc[2][0][k] + acc[3][0][k];
                        nn += a_sum * hh[cfg.off_skip_w() + k] as f64;
                    }
                } else {
                    for k in 0..cfg.skip_dim { nn += skip_sum[k] * hh[cfg.off_skip_w() + k] as f64; }
                }
                let fp32_pred = (f64::from(bias_i16[q]) / 128.0 + f64::from(mob_i16[q][mob_idx]) / 128.0 + nn).clamp(-64.0, 64.0);
                let int_pred = f64::from(pat.evaluate_f32(&b));
                max_diff = max_diff.max((fp32_pred - int_pred).abs());
                sum_fp32_err += (fp32_pred - f64::from(t)).abs();
                sum_int_err += (int_pred - f64::from(t)).abs();
            }
            let fp32_mae = sum_fp32_err / nchk as f64;
            let int_mae = sum_int_err / nchk as f64;
            eprintln!(
                "  [parity s34] fp32_MAE={:.4} int_MAE={:.4} max|fp32-int|={:.4}",
                fp32_mae, int_mae, max_diff
            );
            assert!(
                (fp32_mae - int_mae).abs() < 0.08 && max_diff < 3.5,
                "FP32 vs INT8 parity error too large: fp32_mae={fp32_mae:.4} int_mae={int_mae:.4} max_diff={max_diff:.4}"
            );
        }
    }
    let mut max_err_before = 0.0f64;
    if let Some(samples) = cal_samples {
        let pat = model.pattern();
        let mut phase_err = [0.0f64; PHASE_COUNT];
        for &q in trained {
            let recs = &samples[q];
            if recs.is_empty() { continue; }
            let sum_err: f64 = recs.iter().map(|&(b, t)| f64::from(pat.evaluate_f32(&b)) - f64::from(t)).sum();
            let mean_err = sum_err / recs.len() as f64;
            phase_err[q] = mean_err;
            max_err_before = max_err_before.max(mean_err.abs());
        }
        for (p, bslot) in bias_i16.iter_mut().enumerate() {
            let q = nearest(p);
            let delta = (phase_err[q] * 128.0).round() as i32;
            *bslot = (i32::from(*bslot) - delta).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
        }
        model = make_model(&shrunk_emb, &heads, &mob_i16, &bias_i16);
    }
    (model, shrunk_emb, heads, mob_i16, bias_i16, max_err_before)
}

fn load_val_buckets(
    cfg: PureNnueConfig,
    dir: &Path,
    split: &str,
    s_lo: u8,
    s_hi: u8,
    limit: Option<usize>,
) -> Vec<Vec<(Board, i8)>> {
    let mut buckets = vec![Vec::new(); cfg.n_buckets];
    let mut buf = Vec::new();
    for s in s_lo..=s_hi {
        let path = rd_path(dir, s, split);
        if !path.exists() { continue; }
        let n = rd_count(&path) as usize;
        let take = limit.map_or(n, |l| l.min(n));
        if take == 0 { continue; }
        let mut f = File::open(&path).unwrap();
        let b = cfg.bucket_of((s - 4) as usize);
        for r in rd_read_slice(&mut f, 0, take, &mut buf) {
            if let Some(board) = Board::from_bits(r.player, r.opponent) {
                buckets[b].push((board, r.value));
            }
        }
    }
    buckets
}

fn eval_buckets(model: &Model, vb: &[Vec<(Board, i8)>]) -> Vec<(f64, f64, usize)> {
    let pat = model.pattern();
    vb.iter()
        .map(|recs| {
            if recs.is_empty() {
                return (0.0, 0.0, 0);
            }
            let mut abs_s = 0.0f64;
            let mut sq_s = 0.0f64;
            for &(board, target) in recs {
                let err = f64::from(pat.evaluate_f32(&board)) - f64::from(target);
                abs_s += err.abs();
                sq_s += err * err;
            }
            let n = recs.len() as f64;
            (abs_s / n, (sq_s / n).sqrt(), recs.len())
        })
        .collect()
}

fn fit_and_write_ordering_variants(base_model: &Model, data: &Path, out_dir: &Path) {
    let pat = base_model.pattern();
    let net = pat.pure_nnue().expect("expected OPN4 model");
    let cfg = net.config();
    let mut buf = Vec::new();
    let mut tr_boards: Vec<(Board, usize, f64)> = Vec::new();
    let mut te_boards: Vec<(Board, usize, f64)> = Vec::new();
    for stones in [50u8, 51u8] {
        let tr_p = rd_path(data, stones, "train");
        let te_p = rd_path(data, stones, "test");
        if !tr_p.exists() || !te_p.exists() { continue; }
        let phase = (stones - 4) as usize;
        let mut f_tr = File::open(&tr_p).unwrap();
        let mut f_te = File::open(&te_p).unwrap();
        let n_tr = 25_000.min(rd_count(&tr_p) as usize);
        let n_te = 15_000.min(rd_count(&te_p) as usize);
        for r in rd_read_slice(&mut f_tr, 0, n_tr, &mut buf) {
            if let Some(b) = Board::from_bits(r.player, r.opponent) {
                tr_boards.push((b, phase, f64::from(r.value)));
            }
        }
        for r in rd_read_slice(&mut f_te, 0, n_te, &mut buf) {
            if let Some(b) = Board::from_bits(r.player, r.opponent) {
                te_boards.push((b, phase, f64::from(r.value)));
            }
        }
    }
    if tr_boards.is_empty() || te_boards.is_empty() { return; }

    let (_, mob_f32, bias_f32) = pat.export_linear_f32();
    let base_of = |b: &Board, phase: usize| -> (u32, u32, f64) {
        let my_m = b.legal_moves().len() as u32;
        let opp_m = Board::from_bits(b.opponent_bits(), b.player_bits()).unwrap().legal_moves().len() as u32;
        let mob_idx = 64 + my_m as usize - opp_m as usize;
        let base = f64::from(bias_f32[phase]) + f64::from(mob_f32[phase * MOBILITY_WEIGHT_COUNT + mob_idx]);
        (my_m, opp_m, base)
    };
    let full_mae = te_boards.iter().map(|&(b, _, t)| (f64::from(pat.evaluate_f32(&b)) - t).abs()).sum::<f64>()
        / te_boards.len() as f64;
    eprintln!("Endgame e13-14 (phases 46..=47) ordering head fitting (Full MAE = {full_mae:.4}):");

    let modes: &[u8] = if cfg.skip_dim == 8 { &[1, 2, 3] } else { &[2, 3] };
    for &mode in modes {
        let mut x_tr = Vec::with_capacity(tr_boards.len());
        let mut y_tr = Vec::with_capacity(tr_boards.len());
        for &(b, phase, t) in &tr_boards {
            let (_, _, base) = base_of(&b, phase);
            x_tr.push(net.extract_ord_features(phase, &b, mode));
            y_tr.push(t - base);
        }
        let w = fit_ridge(&x_tr, &y_tr, 10.0);
        let d = w.len() - 1;
        let w_f32: Vec<f32> = w[..d].iter().map(|&v| v as f32).collect();
        let oh = EndgameOrderingHead::from_f32(mode, &w_f32, w[d] as f32);
        let pat_m = pat.clone().with_ordering_head(oh);

        let mut mae_s = 0.0f64;
        let sizes = deft_reversi_engine::pattern_table_sizes();
        for &(b, phase, t) in &te_boards {
            let (my_m, opp_m, base) = base_of(&b, phase);
            let feats = deft_reversi_engine::Features::of(&b);
            let mut idx = [0u16; 56];
            let mut off = 0u32;
            for p in 0..14 {
                for r in 0..4 { idx[p * 4 + r] = (feats.patterns[p * 4 + r] - off) as u16; }
                off += sizes[p] as u32;
            }
            let raw = pat_m.pure_nnue().unwrap().evaluate_ordering(phase, &b, &idx, my_m, opp_m);
            let pred = (base + raw as f64 / 128.0).clamp(-64.0, 64.0);
            mae_s += (pred - t).abs();
        }
        eprintln!("  Ord-{mode} (dim={d}) e13-14 test MAE = {:.4}", mae_s / te_boards.len() as f64);
        let mut bytes = Vec::new();
        Model::from_pattern(pat_m).write_to(&mut bytes).unwrap();
        fs::write(out_dir.join(format!("model_ord{mode}.dpr2")), &bytes).unwrap();
    }
}

fn train_ord16_mode(args: &Args, base_path: &Path) {
    let data_dir = args.data.as_ref().expect("--data is required for --train-ord16");
    let base_bytes = fs::read(base_path).expect("read --train-ord16 base model");
    let base_model = Model::from_bytes(&base_bytes).expect("parse --train-ord16 base model");
    let base_pat = base_model.pattern();
    assert!(base_pat.pure_nnue().is_some(), "--train-ord16 base model must be OPN4");
    let (_, mob_f32, bias_f32) = base_pat.export_linear_f32();

    let ord_w2 = args.ord16_w2;
    let ord_pw = args.ord16_pairwise;
    let ord_bkt = args.ord16_buckets;
    if ord_pw {
        assert!(matches!(ord_w2, 8 | 16 | 32), "--ord16-pairwise requires --ord16-w2 in {{8, 16, 32}}");
    } else {
        assert!(matches!(ord_w2, 0 | 8 | 16), "--ord16-w2 must be 0, 8, or 16");
    }
    assert!((1..=16).contains(&ord_bkt), "--ord16-buckets must be in 1..=16");
    let ord_hlen = opn4_ord16_head_len_ext(ord_w2, ord_pw);

    let (pat_nsq, pat_coords, pat_offsets, pat_sizes) = build_tables();
    let hlen_gpu = unsafe {
        pure_nnue_head_len(OPN4_ORD16_DIM as i32, 0, 0, 1, ord_w2 as i32, 1, i32::from(ord_pw))
    } as usize;
    assert_eq!(hlen_gpu, ord_hlen, "GPU/CPU Ord16 head_len mismatch!");
    assert_eq!(
        unsafe { pure_nnue_upload_tables(pat_nsq.as_ptr(), pat_coords.as_ptr(), pat_offsets.as_ptr()) },
        0
    );

    let (raw_lo, raw_hi) = parse_stones(&args.stones);
    let (s_lo, s_hi) = if args.stones == "4..=63" {
        ((OPN4_ORD16_PHASE_START + 4) as u8, 63u8)
    } else {
        (raw_lo.max(4), raw_hi.min(63))
    };
    assert!(s_lo <= s_hi, "no endgame stones in {s_lo}..={s_hi}");
    let ord_phase_start = usize::from(s_lo - 4);
    let ord_phase_end = usize::from(s_hi - 4);
    let ord_num_phases = ord_phase_end - ord_phase_start + 1;
    assert!(
        ord_bkt <= 2 || ord_bkt <= ord_num_phases,
        "--ord16-buckets ({ord_bkt}) exceeds phase count ({ord_num_phases})"
    );
    let ord_bucket_of = |p: usize| -> usize {
        if ord_bkt <= 1 {
            0
        } else if ord_bkt == 2 {
            p & 1
        } else {
            let rel = p.saturating_sub(ord_phase_start);
            ((rel * ord_bkt) / ord_num_phases).min(ord_bkt - 1)
        }
    };

    let max_groups = args.groups.clamp(1, 16);
    let mut files: Vec<(u8, File, u64)> = Vec::new();
    let mut trained = Vec::new();
    let mut cal_samples: [Vec<(Board, i8)>; PHASE_COUNT] = std::array::from_fn(|_| Vec::new());
    let mut tmp_buf = Vec::new();

    for s in s_lo..=s_hi {
        let path = rd_path(data_dir, s, "train");
        if !path.exists() { continue; }
        let n = rd_count(&path).min(args.limit.unwrap_or(u64::MAX));
        if n == 0 { continue; }
        let mut f = File::open(&path).unwrap();
        let p = (s - 4) as usize;
        let target_cal = args.bias_cal_samples.max(256).min(n as usize);
        let chunks = 16usize.min(target_cal);
        let per_chunk = target_cal.div_ceil(chunks);
        for c in 0..chunks {
            let start = if chunks > 1 && (n as usize) > per_chunk {
                ((n as usize - per_chunk) * c) / (chunks - 1)
            } else { 0 } as u64;
            let take = per_chunk.min((n - start) as usize);
            for r in rd_read_slice(&mut f, start, take, &mut tmp_buf) {
                if args.bias_cal_samples > 0 && cal_samples[p].len() < args.bias_cal_samples {
                    if let Some(b) = Board::from_bits(r.player, r.opponent) {
                        cal_samples[p].push((b, r.value));
                    }
                }
            }
        }
        trained.push(p);
        files.push((s, f, n));
    }
    let total_train_records: u64 = files.iter().map(|(_, _, n)| *n).sum();
    eprintln!(
        "EndgameOrd16 (w2={} pw={} bkt={} head_len={}, frozen mob+bias from {}): stones {}..={}, {} phases, {} records/ep, {} epochs",
        ord_w2, ord_pw, ord_bkt, ord_hlen, base_path.display(), s_lo, s_hi, files.len(), total_train_records, args.epochs
    );

    let mut rng = StdRng::seed_from_u64(args.seed ^ 0x4f31_3641_u64);
    let mut init_emb = vec![0.0f32; ord_bkt * OPN4_STATES * OPN4_ORD16_DIM];
    for x in &mut init_emb { *x = rng.gen_range(-0.02f32..0.02f32); }
    let mut init_heads = vec![0.0f32; PHASE_COUNT * ord_hlen];
    for p in 0..PHASE_COUNT {
        let h = &mut init_heads[p * ord_hlen..(p + 1) * ord_hlen];
        for i in 0..(3 * OPN4_ORD16_DIM) { h[i] = rng.gen_range(-0.05..0.05); }
        for i in 0..OPN4_ORD16_DIM { h[3 * OPN4_ORD16_DIM + i] = 0.5; }
        if ord_w2 == 0 {
            let out_s = (2.0 / (4 * OPN4_ORD16_DIM) as f32).sqrt();
            for i in 0..OPN4_ORD16_DIM {
                h[4 * OPN4_ORD16_DIM + i] = rng.gen_range(-out_s..out_s);
                h[5 * OPN4_ORD16_DIM + i] = rng.gen_range(-0.05..0.05);
            }
        } else {
            let w2_in = if ord_pw { 32 } else { 64 };
            let off_w2 = 4 * OPN4_ORD16_DIM;
            let off_b2 = off_w2 + w2_in * ord_w2;
            let off_out = off_b2 + ord_w2;
            let off_skip = off_out + ord_w2;
            let w2_s = (2.0 / w2_in as f32).sqrt();
            let out_s = (2.0 / (4 * ord_w2) as f32).sqrt();
            for i in off_w2..off_b2 { h[i] = rng.gen_range(-w2_s..w2_s); }
            for i in off_b2..off_out { h[i] = 0.1; }
            for i in off_out..off_skip { h[i] = rng.gen_range(-out_s..out_s); }
            for i in off_skip..(off_skip + OPN4_ORD16_DIM) { h[i] = rng.gen_range(-0.05..0.05); }
        }
        h[ord_hlen - 1] = 0.0;
    }

    let st = unsafe {
        pure_nnue_create(
            0, OPN4_ORD16_DIM as i32, 0, ord_bkt as i32, 0, 1, ord_w2 as i32, 1, 0, i32::from(ord_pw),
            OPN4_STATES as u32, args.block_records as u32, args.batch as u32,
            args.emb_decay, args.decay, args.l2, args.huber_delta,
            init_emb.as_ptr(), init_heads.as_ptr(), mob_f32.as_ptr(), bias_f32.as_ptr(),
        )
    };
    assert!(!st.is_null());
    unsafe { pure_nnue_set_ord16_range(st, ord_phase_start as i32, ord_num_phases as i32); }
    drop(init_emb);
    drop(init_heads);

    // Load validation samples per phase for endgame evaluation (e1..=24).
    let mut val_by_phase: Vec<Vec<(Board, i8)>> = vec![Vec::new(); PHASE_COUNT];
    if let Some(val_dir) = &args.val_data {
        let mut vbuf = Vec::new();
        for s in s_lo..=s_hi {
            let p = rd_path(val_dir, s, &args.val_split);
            if !p.exists() { continue; }
            let n = rd_count(&p) as usize;
            let take = args.val_limit.map_or(n, |l| l.min(n));
            if take == 0 { continue; }
            let mut f = File::open(&p).unwrap();
            let ph = (s - 4) as usize;
            for r in rd_read_slice(&mut f, 0, take, &mut vbuf) {
                if let Some(b) = Board::from_bits(r.player, r.opponent) {
                    val_by_phase[ph].push((b, r.value));
                }
            }
        }
    }

    let sizes = deft_reversi_engine::pattern_table_sizes();
    let eval_ord16_set = |model: &Model, phases: std::ops::RangeInclusive<usize>| -> (f64, f64, usize) {
        let pat = model.pattern();
        let net = pat.pure_nnue().unwrap();
        let mut ord_abs = 0.0f64;
        let mut full_abs = 0.0f64;
        let mut cnt = 0usize;
        for ph in phases {
            for &(b, t) in &val_by_phase[ph] {
                let my_m = b.legal_moves().len() as u32;
                let opp_m = Board::from_bits(b.opponent_bits(), b.player_bits()).unwrap().legal_moves().len() as u32;
                let mob_idx = 64 + my_m as usize - opp_m as usize;
                let base = f64::from(bias_f32[ph]) + f64::from(mob_f32[ph * MOBILITY_WEIGHT_COUNT + mob_idx]);
                let feats = deft_reversi_engine::Features::of(&b);
                let mut idx = [0u16; 56];
                let mut off = 0u32;
                for p in 0..14 {
                    for r in 0..4 { idx[p * 4 + r] = (feats.patterns[p * 4 + r] - off) as u16; }
                    off += sizes[p] as u32;
                }
                let raw = net.evaluate_ordering(ph, &b, &idx, my_m, opp_m);
                let pred = (base + raw as f64 / 128.0).clamp(-64.0, 64.0);
                ord_abs += (pred - f64::from(t)).abs();
                full_abs += (f64::from(pat.evaluate_f32(&b)) - f64::from(t)).abs();
                cnt += 1;
            }
        }
        if cnt == 0 { (0.0, 0.0, 0) } else { (ord_abs / cnt as f64, full_abs / cnt as f64, cnt) }
    };

    let blocks_per_epoch: usize = files.iter().map(|(_, _, n)| (*n as usize).div_ceil(args.block_records)).sum();
    let mut super_records = Vec::with_capacity(max_groups * args.block_records);
    let mut super_groups = Vec::with_capacity(max_groups);
    let mut h_emb = vec![0.0f32; ord_bkt * OPN4_STATES * OPN4_ORD16_DIM];
    let mut h_emb_seen = vec![0u32; ord_bkt * OPN4_STATES];
    let mut h_heads = vec![0.0f32; PHASE_COUNT * ord_hlen];
    let mut h_mob_w = vec![0.0f32; PHASE_COUNT * MOBILITY_WEIGHT_COUNT];
    let mut h_mob_seen = vec![0u32; PHASE_COUNT * MOBILITY_WEIGHT_COUNT];
    let mut h_bias_w = vec![0.0f32; PHASE_COUNT];
    let mut best_val = f64::INFINITY;
    let mut best_ep = 0u32;

    for ep in 0..args.epochs {
        let ep_t0 = Instant::now();
        assert_eq!(unsafe { pure_nnue_reset_epoch_stats(st) }, 0);
        let mut random = StdRng::seed_from_u64(args.seed.wrapping_add(u64::from(ep)));
        let mut schedule: Vec<(f64, usize, u64)> = Vec::with_capacity(blocks_per_epoch);
        for (index, (_, _, n)) in files.iter().enumerate() {
            let mut b: Vec<u64> = (0..*n).step_by(args.block_records).collect();
            b.shuffle(&mut random);
            let k = b.len() as f64;
            for (j, start) in b.into_iter().enumerate() {
                schedule.push(((j as f64 + random.r#gen::<f64>()) / k, index, start));
            }
        }
        schedule.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let active_blocks = schedule.len().max(1) as f64;
        let mut cursor = 0usize;
        let mut pending: Vec<(usize, u64)> = Vec::new();
        let mut block_done = 0usize;

        while cursor < schedule.len() || !pending.is_empty() {
            super_records.clear();
            super_groups.clear();
            let mut used_phase = [false; PHASE_COUNT];
            let mut bucket_emb_lr = vec![0.0f32; ord_bkt];
            let mut next_pending = Vec::new();
            let mut try_add = |index: usize, start: u64| -> bool {
                let s = files[index].0;
                let p = (s - 4) as usize;
                if super_groups.len() >= max_groups || used_phase[p] { return false; }
                used_phase[p] = true;
                let progress = (f64::from(ep) + (block_done as f64) / active_blocks) / f64::from(args.epochs).max(1.0);
                let lr_scale = cosine_scale(progress, f64::from(args.min_lr_ratio));
                block_done += 1;
                let emb_lr = args.embedding_lr * lr_scale;
                let dense_lr = args.dense_lr * lr_scale;
                let b = ord_bucket_of(p);
                bucket_emb_lr[b] = emb_lr;

                let count = args.block_records.min((files[index].2 - start) as usize);
                let mut batch = rd_read_slice(&mut files[index].1, start, count, &mut tmp_buf);
                let odd_ep = (ep & 1) == 1;
                let phase_salt = u64::from(s).wrapping_mul(0x517c_c1b7_2722_0a95) ^ args.seed;
                for (i, r) in batch.iter_mut().enumerate() {
                    let base_flip = (splitmix64((start + i as u64) ^ phase_salt) & 1) != 0;
                    if base_flip ^ odd_ep {
                        r.player = r.player.swap_bytes();
                        r.opponent = r.opponent.swap_bytes();
                    }
                }
                batch.shuffle(&mut random);
                let off = super_records.len() as u32;
                let cnt = batch.len() as u32;
                super_records.extend_from_slice(&batch);
                super_groups.push(GroupMeta { phase: p as u32, count: cnt, offset: off, emb_lr, dense_lr, lin_lr: 0.0 });
                true
            };
            let mut added = 0usize;
            for (index, start) in pending.drain(..) {
                if try_add(index, start) { added += 1; } else { next_pending.push((index, start)); }
            }
            while cursor < schedule.len() && added < max_groups {
                let (_, index, start) = schedule[cursor];
                cursor += 1;
                if try_add(index, start) { added += 1; }
                else {
                    next_pending.push((index, start));
                    if next_pending.len() >= 64 { break; }
                }
            }
            drop(try_add);
            pending = next_pending;
            assert_eq!(
                unsafe {
                    pure_nnue_train_superblock(
                        st, super_groups.len() as i32, super_groups.as_ptr(),
                        super_records.as_ptr(), super_records.len() as u32, bucket_emb_lr.as_ptr(),
                    )
                },
                0
            );
        }

        let mut metrics = [0.0f64; 3];
        assert_eq!(unsafe { pure_nnue_get_metrics(st, metrics.as_mut_ptr()) }, 0);
        let dt = ep_t0.elapsed().as_secs_f64();
        let samples = metrics[2];
        eprintln!(
            "ord16 ep {}/{} samples={:.0} train_MAE={:.4} loss={:.4} ({:.1}s, {:.2}M/s)",
            ep + 1, args.epochs, samples, metrics[0] / samples.max(1.0), metrics[1] / samples.max(1.0), dt, samples / dt / 1e6
        );

        let should_eval = ((ep + 1) % args.eval_every == 0) || (ep + 1 == args.epochs);
        if should_eval {
            assert_eq!(
                unsafe {
                    pure_nnue_download_weights(
                        st, h_emb.as_mut_ptr(), h_emb_seen.as_mut_ptr(), h_heads.as_mut_ptr(),
                        h_mob_w.as_mut_ptr(), h_mob_seen.as_mut_ptr(), h_bias_w.as_mut_ptr(),
                    )
                },
                0
            );
            // Shrink embeddings per bucket and per pattern
            let mut shrunk_emb = vec![0.0f32; ord_bkt * OPN4_STATES * OPN4_ORD16_DIM];
            for bkt in 0..ord_bkt {
                let mut offset = bkt * OPN4_STATES;
                for &sz in &pat_sizes {
                    let mut mean = [0.0f64; OPN4_ORD16_DIM];
                    let mut count = 0.0f64;
                    for i in offset..(offset + sz) {
                        let n = f64::from(h_emb_seen[i]);
                        if n > 0.0 {
                            count += n;
                            let base = i * OPN4_ORD16_DIM;
                            for k in 0..OPN4_ORD16_DIM { mean[k] += n * f64::from(h_emb[base + k]); }
                        }
                    }
                    for i in offset..(offset + sz) {
                        let seen = h_emb_seen[i] as f32;
                        let keep = if seen + args.shrink > 0.0 { seen / (seen + args.shrink) } else { 0.0 };
                        let base = i * OPN4_ORD16_DIM;
                        for k in 0..OPN4_ORD16_DIM {
                            let avg = if count > 0.0 { (mean[k] / count) as f32 } else { 0.0 };
                            shrunk_emb[base + k] = avg + keep * (h_emb[base + k] - avg);
                        }
                    }
                    offset += sz;
                }
            }
            let nearest = |p: usize| *trained.iter().min_by_key(|&&q| (p.abs_diff(q), q)).unwrap();
            let mut ord_heads: Vec<Vec<f32>> = Vec::with_capacity(ord_num_phases);
            for i in 0..ord_num_phases {
                let q = nearest(ord_phase_start + i);
                ord_heads.push(h_heads[q * ord_hlen..(q + 1) * ord_hlen].to_vec());
            }
            let ord16 = EndgameOrd16::from_f32_range_ext(
                ord_w2,
                ord_bkt,
                ord_phase_start,
                ord_pw,
                &shrunk_emb,
                &ord_heads,
            )
            .unwrap();
            let attached = base_model.clone().with_ord16(Some(ord16));

            // Parity check on phase 46 (stones 50, e=14) if covered, else midpoint of trained phases
            let q = if (ord_phase_start..=ord_phase_end).contains(&46) && !cal_samples[46].is_empty() {
                46usize
            } else {
                trained[trained.len() / 2]
            };
            if !cal_samples[q].is_empty() {
                let hh = &ord_heads[q - ord_phase_start];
                let bkt_off = ord_bucket_of(q) * OPN4_STATES;
                let net = attached.pattern().pure_nnue().unwrap();
                let mut max_diff = 0.0f64;
                let mut sum_fp = 0.0f64;
                let mut sum_int = 0.0f64;
                let nchk = cal_samples[q].len().min(500);
                for &(b, t) in &cal_samples[q][..nchk] {
                    let feats = deft_reversi_engine::Features::of(&b);
                    let mut idx = [0u16; 56];
                    let mut off = 0u32;
                    for p in 0..14 {
                        for r in 0..4 { idx[p * 4 + r] = (feats.patterns[p * 4 + r] - off) as u16; }
                        off += sizes[p] as u32;
                    }
                    let my_m = b.legal_moves().len() as u32;
                    let opp_m = Board::from_bits(b.opponent_bits(), b.player_bits()).unwrap().legal_moves().len() as u32;
                    let mob_idx = 64 + my_m as usize - opp_m as usize;
                    let base = f64::from(bias_f32[q]) + f64::from(mob_f32[q * MOBILITY_WEIGHT_COUNT + mob_idx]);
                    let g = deft_reversi_engine::global_inputs(&b);
                    let gf = [g[0] as f64 / 127.0, g[1] as f64 / 127.0, g[2] as f64 / 127.0];
                    let mut a_sum = [0.0f64; OPN4_ORD16_DIM];
                    let mut h_sum = [0.0f64; OPN4_ORD16_DIM];
                    let mut c_dir = [[0.0f64; OPN4_ORD16_DIM]; 4];
                    for r in 0..4 {
                        let mut a = [0.0f64; OPN4_ORD16_DIM];
                        let mut poff = 0usize;
                        for p in 0..14 {
                            let st_i = bkt_off + poff + usize::from(idx[p * 4 + r]);
                            for k in 0..OPN4_ORD16_DIM { a[k] += shrunk_emb[st_i * OPN4_ORD16_DIM + k] as f64; }
                            poff += sizes[p];
                        }
                        for k in 0..OPN4_ORD16_DIM {
                            a_sum[k] += a[k];
                            let bk = hh[3 * OPN4_ORD16_DIM + k] as f64
                                + gf[0] * hh[k] as f64
                                + gf[1] * hh[OPN4_ORD16_DIM + k] as f64
                                + gf[2] * hh[2 * OPN4_ORD16_DIM + k] as f64;
                            let c = (a[k] + bk).clamp(0.0, 1.0);
                            c_dir[r][k] = c;
                            h_sum[k] += c * c;
                        }
                    }
                    let mut nn = hh[ord_hlen - 1] as f64;
                    if ord_w2 == 0 {
                        for k in 0..OPN4_ORD16_DIM {
                            nn += h_sum[k] * hh[4 * OPN4_ORD16_DIM + k] as f64
                                + a_sum[k] * hh[5 * OPN4_ORD16_DIM + k] as f64;
                        }
                    } else if ord_pw {
                        let off_w2 = 4 * OPN4_ORD16_DIM;
                        let off_b2 = off_w2 + 32 * ord_w2;
                        let off_out = off_b2 + ord_w2;
                        let off_skip = off_out + ord_w2;
                        let mut pw_dir = [[0.0f64; 8]; 4];
                        for r in 0..4 {
                            for k in 0..8 {
                                pw_dir[r][k] = c_dir[r][k] * c_dir[r][k + 8];
                            }
                        }
                        for r in 0..4 {
                            for j in 0..ord_w2 {
                                let mut p2 = hh[off_b2 + j] as f64;
                                for d in 0..4 {
                                    for k in 0..8 {
                                        p2 += pw_dir[(d + r) & 3][k] * hh[off_w2 + (d * 8 + k) * ord_w2 + j] as f64;
                                    }
                                }
                                let c2 = p2.clamp(0.0, 1.0);
                                nn += c2 * c2 * hh[off_out + j] as f64;
                            }
                        }
                        for k in 0..OPN4_ORD16_DIM {
                            nn += a_sum[k] * hh[off_skip + k] as f64;
                        }
                    } else {
                        let off_w2 = 4 * OPN4_ORD16_DIM;
                        let off_b2 = off_w2 + 64 * ord_w2;
                        let off_out = off_b2 + ord_w2;
                        let off_skip = off_out + ord_w2;
                        for r in 0..4 {
                            for j in 0..ord_w2 {
                                let mut p2 = hh[off_b2 + j] as f64;
                                for d in 0..4 {
                                    for k in 0..OPN4_ORD16_DIM {
                                        p2 += c_dir[(d + r) & 3][k] * hh[off_w2 + (d * OPN4_ORD16_DIM + k) * ord_w2 + j] as f64;
                                    }
                                }
                                let c2 = p2.clamp(0.0, 1.0);
                                nn += c2 * c2 * hh[off_out + j] as f64;
                            }
                        }
                        for k in 0..OPN4_ORD16_DIM {
                            nn += a_sum[k] * hh[off_skip + k] as f64;
                        }
                    }
                    let fp_pred = (base + nn).clamp(-64.0, 64.0);
                    let int_pred = (base + net.evaluate_ordering(q, &b, &idx, my_m, opp_m) as f64 / 128.0).clamp(-64.0, 64.0);
                    max_diff = max_diff.max((fp_pred - int_pred).abs());
                    sum_fp += (fp_pred - f64::from(t)).abs();
                    sum_int += (int_pred - f64::from(t)).abs();
                }
                let fp_mae = sum_fp / nchk as f64;
                let int_mae = sum_int / nchk as f64;
                eprintln!(
                    "  [ord16 parity s{}/e{}] fp32_MAE={fp_mae:.4} int_MAE={int_mae:.4} max|fp32-int|={max_diff:.4}",
                    q + 4,
                    60usize.saturating_sub(q)
                );
                assert!(
                    (fp_mae - int_mae).abs() < 0.08 && max_diff < 2.5,
                    "Ord16 FP32 vs INT8 parity error too large: fp={fp_mae:.4} int={int_mae:.4} max_diff={max_diff:.4}"
                );
            }

            let (o_all, f_all, n_all) = eval_ord16_set(&attached, ord_phase_start..=ord_phase_end);
            if n_all > 0 {
                let bands: &[(&str, usize, usize)] = &[
                    ("e1-6", 54, 59),
                    ("e7-12", 48, 53),
                    ("e13-14", 46, 47),
                    ("e15-18", 42, 45),
                    ("e19-24", 36, 41),
                    ("e25-30", 30, 35),
                ];
                let mut parts = vec![format!(
                    "all(p{}..={})={o_all:.4}/{f_all:.4}",
                    ord_phase_start, ord_phase_end
                )];
                for &(label, lo, hi) in bands {
                    let a = lo.max(ord_phase_start);
                    let b = hi.min(ord_phase_end);
                    if a <= b {
                        let (oo, ff, nn) = eval_ord16_set(&attached, a..=b);
                        if nn > 0 {
                            parts.push(format!("{label}={oo:.4}/{ff:.4}"));
                        }
                    }
                }
                eprintln!("  val ord16/full: {}", parts.join(" | "));
            }
            let mut bytes = Vec::new();
            attached.write_to(&mut bytes).unwrap();
            let out_path = args.out_dir.join("model_ord16.dpr2");
            fs::write(&out_path, &bytes).unwrap();
            let reloaded = Model::from_bytes(&bytes).expect("Ord16 round-trip failed");
            assert!(reloaded.pattern().pure_nnue().unwrap().ord16().is_some());
            assert_eq!(reloaded.calibration().is_some(), base_model.calibration().is_some());
            if n_all == 0 || o_all < best_val {
                best_val = o_all;
                best_ep = ep + 1;
                fs::write(args.out_dir.join("best_ord16.dpr2"), &bytes).unwrap();
            }
            eprintln!(
                "  wrote {} ({:.1} MiB, best={:.4}@ep{}, cal={})",
                out_path.display(),
                bytes.len() as f64 / (1024.0 * 1024.0),
                best_val,
                best_ep,
                reloaded.calibration().is_some()
            );
        }
    }
    unsafe { pure_nnue_destroy(st); }
}

fn main() {
    let args = Args::parse();
    fs::create_dir_all(&args.out_dir).unwrap();
    if let Some(base_path) = &args.train_ord16 {
        train_ord16_mode(&args, base_path);
        return;
    }
    let (arch_id, main_dim, skip_dim) = args.arch.id_and_dims();
    let cfg = PureNnueConfig::new(main_dim, skip_dim, args.buckets, args.film)
        .with_extensions(args.w2, args.slots)
        .with_shared_skip(args.shared_skip)
        .with_parity_buckets(args.parity_buckets);
    cfg.validate().expect("invalid OPN4 config");

    if let Some(model_path) = &args.fit_ordering_only {
        let data = args.data.as_ref().expect("--data required for --fit-ordering-only");
        let bytes = fs::read(model_path).expect("read model");
        let base_model = Model::from_bytes(&bytes).expect("parse model");
        fit_and_write_ordering_variants(&base_model, data, &args.out_dir);
        return;
    }

    if args.export_dummy {
        let (emb, heads_flat) = init_weights(cfg, args.seed);
        let hlen = cfg.head_len();
        let heads: Vec<Vec<f32>> = (0..PHASE_COUNT).map(|p| heads_flat[p * hlen..(p + 1) * hlen].to_vec()).collect();
        let mob = vec![[0i16; 128]; PHASE_COUNT];
        let bias = vec![0i16; PHASE_COUNT];
        let net = PureNnueNetwork::from_f32(cfg, &emb, &heads, EndgameOrderingHead::default()).unwrap();
        let model = Model::from_pattern(PatternModel::from_pure_nnue(&mob, &bias, net).unwrap());
        let mut bytes = Vec::new();
        model.write_to(&mut bytes).unwrap();
        let out_path = args.out_dir.join("model.dpr2");
        fs::write(&out_path, &bytes).unwrap();
        let reloaded = Model::from_bytes(&bytes).expect("round-trip failed");
        assert_eq!(reloaded.pattern().evaluate(&Board::new()), model.pattern().evaluate(&Board::new()));
        eprintln!(
            "Exported dummy {:?} (main={} skip={} bkt={} film={}) -> {} ({:.1} MiB)",
            args.arch, main_dim, skip_dim, args.buckets, args.film, out_path.display(),
            bytes.len() as f64 / (1024.0 * 1024.0)
        );
        return;
    }

    let data_dir = args.data.as_ref().expect("--data is required");
    let (pat_nsq, pat_coords, pat_offsets, pat_sizes) = build_tables();
    let hlen_gpu = unsafe {
        pure_nnue_head_len(
            main_dim as i32,
            skip_dim as i32,
            i32::from(args.film),
            args.slots as i32,
            args.w2 as i32,
            i32::from(args.shared_skip),
            0,
        )
    } as usize;
    assert_eq!(hlen_gpu, cfg.head_len(), "GPU/CPU head_len mismatch!");
    assert_eq!(unsafe { pure_nnue_upload_tables(pat_nsq.as_ptr(), pat_coords.as_ptr(), pat_offsets.as_ptr()) }, 0);

    let (s_lo, s_hi) = parse_stones(&args.stones);
    let max_groups = args.groups.clamp(1, 16);
    let mut files: Vec<(u8, File, u64)> = Vec::new();
    let mut init_bias = [0.0f32; PHASE_COUNT];
    let mut trained = Vec::new();
    let mut cal_samples: [Vec<(Board, i8)>; PHASE_COUNT] = std::array::from_fn(|_| Vec::new());
    let mut tmp_buf = Vec::new();

    for s in s_lo..=s_hi {
        let path = rd_path(data_dir, s, "train");
        if !path.exists() { continue; }
        let n = rd_count(&path).min(args.limit.unwrap_or(u64::MAX));
        if n == 0 { continue; }
        let mut f = File::open(&path).unwrap();
        let p = (s - 4) as usize;
        let target_cal = args.bias_cal_samples.max(256).min(n as usize);
        let chunks = 16usize.min(target_cal);
        let per_chunk = target_cal.div_ceil(chunks);
        let mut mean_sum = 0.0f64;
        let mut mean_cnt = 0usize;
        for c in 0..chunks {
            let start = if chunks > 1 && (n as usize) > per_chunk {
                ((n as usize - per_chunk) * c) / (chunks - 1)
            } else { 0 } as u64;
            let take = per_chunk.min((n - start) as usize);
            for r in rd_read_slice(&mut f, start, take, &mut tmp_buf) {
                mean_sum += f64::from(r.value);
                mean_cnt += 1;
                if args.bias_cal_samples > 0 && cal_samples[p].len() < args.bias_cal_samples {
                    if let Some(b) = Board::from_bits(r.player, r.opponent) {
                        cal_samples[p].push((b, r.value));
                    }
                }
            }
        }
        init_bias[p] = (mean_sum / mean_cnt.max(1) as f64) as f32;
        trained.push(p);
        files.push((s, f, n));
    }
    let total_train_records: u64 = files.iter().map(|(_, _, n)| *n).sum();
    eprintln!(
        "PureNNUE {:?} (main={} skip={} shared_skip={} parity_bkt={} stride={}B bkt={} film={} slots={} w2={} head_len={}): {} phases, {} train records/epoch, {} epochs",
        args.arch, main_dim, skip_dim, args.shared_skip, args.parity_buckets, cfg.stride(), args.buckets, args.film, args.slots, args.w2, cfg.head_len(),
        files.len(), total_train_records, args.epochs
    );

    let (init_emb, init_heads) = if let Some(init_path) = &args.init_from {
        let bytes = fs::read(init_path).expect("read --init-from model");
        let base_model = Model::from_bytes(&bytes).expect("parse --init-from model");
        let net = base_model
            .pattern()
            .pure_nnue()
            .expect("--init-from model is not OPN4");
        assert_eq!(
            net.config(),
            cfg,
            "--init-from config mismatch: loaded={:?} requested={:?}",
            net.config(),
            cfg
        );
        let emb = net.embeddings_f32();
        let mut heads = Vec::with_capacity(PHASE_COUNT * cfg.head_len());
        for h in net.raw_heads() {
            heads.extend_from_slice(h);
        }
        eprintln!("Warm-starting OPN4 weights from {}", init_path.display());
        (emb, heads)
    } else {
        init_weights(cfg, args.seed)
    };
    let st = unsafe {
        pure_nnue_create(
            arch_id, main_dim as i32, skip_dim as i32, args.buckets as i32, i32::from(args.film),
            args.slots as i32, args.w2 as i32, i32::from(args.shared_skip), i32::from(args.parity_buckets), 0,
            OPN4_STATES as u32, args.block_records as u32, args.batch as u32,
            args.emb_decay, args.decay, args.l2, args.huber_delta,
            init_emb.as_ptr(), init_heads.as_ptr(), std::ptr::null(), init_bias.as_ptr(),
        )
    };
    assert!(!st.is_null());
    drop(init_emb);
    drop(init_heads);

    let stride = cfg.stride();
    let blocks_per_epoch: usize = files.iter().map(|(_, _, n)| (*n as usize).div_ceil(args.block_records)).sum();
    let mut super_records = Vec::with_capacity(max_groups * args.block_records);
    let mut super_groups = Vec::with_capacity(max_groups);

    let mut h_emb = vec![0.0f32; args.buckets * OPN4_STATES * stride];
    let mut h_emb_seen = vec![0u32; args.buckets * OPN4_STATES];
    let mut h_heads = vec![0.0f32; PHASE_COUNT * cfg.head_len()];
    let mut h_mob_w = vec![0.0f32; PHASE_COUNT * MOBILITY_WEIGHT_COUNT];
    let mut h_mob_seen = vec![0u32; PHASE_COUNT * MOBILITY_WEIGHT_COUNT];
    let mut h_bias_w = vec![0.0f32; PHASE_COUNT];

    let val_buckets = args.val_data.as_ref().map(|d| load_val_buckets(cfg, d, &args.val_split, s_lo, s_hi, args.val_limit));
    let mut best_mae = vec![f64::INFINITY; args.buckets];
    let mut best_ep = vec![0u32; args.buckets];
    let mut best_emb: Vec<Vec<f32>> = vec![Vec::new(); args.buckets];
    let mut best_heads: Vec<Vec<f32>> = vec![Vec::new(); PHASE_COUNT];
    let mut best_mob: Vec<[i16; 128]> = vec![[0; 128]; PHASE_COUNT];
    let mut best_bias: Vec<i16> = vec![0; PHASE_COUNT];

    for ep in 0..args.epochs {
        let ep_t0 = Instant::now();
        assert_eq!(unsafe { pure_nnue_reset_epoch_stats(st) }, 0);
        let mut random = StdRng::seed_from_u64(args.seed.wrapping_add(u64::from(ep)));
        let mut schedule: Vec<(f64, usize, u64)> = Vec::with_capacity(blocks_per_epoch);
        for (index, (_, _, n)) in files.iter().enumerate() {
            let mut b: Vec<u64> = (0..*n).step_by(args.block_records).collect();
            b.shuffle(&mut random);
            let k = b.len() as f64;
            for (j, start) in b.into_iter().enumerate() {
                schedule.push(((j as f64 + random.r#gen::<f64>()) / k, index, start));
            }
        }
        schedule.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let active_blocks = schedule.len().max(1) as f64;
        let mut cursor = 0usize;
        let mut pending: Vec<(usize, u64)> = Vec::new();
        let mut block_done = 0usize;

        while cursor < schedule.len() || !pending.is_empty() {
            super_records.clear();
            super_groups.clear();
            let mut used_phase = [false; PHASE_COUNT];
            let mut bucket_emb_lr = vec![0.0f32; args.buckets];
            let mut next_pending = Vec::new();
            let mut try_add = |index: usize, start: u64| -> bool {
                let s = files[index].0;
                let p = (s - 4) as usize;
                let b = cfg.bucket_of(p);
                if super_groups.len() >= max_groups || used_phase[p] { return false; }
                used_phase[p] = true;
                let progress = (f64::from(ep) + (block_done as f64) / active_blocks) / f64::from(args.epochs).max(1.0);
                let lr_scale = cosine_scale(progress, f64::from(args.min_lr_ratio));
                block_done += 1;
                let emb_lr = args.embedding_lr * lr_scale;
                let dense_lr = args.dense_lr * lr_scale;
                let lin_lr = args.linear_lr * lr_scale;
                bucket_emb_lr[b] = emb_lr;

                let count = args.block_records.min((files[index].2 - start) as usize);
                let mut batch = rd_read_slice(&mut files[index].1, start, count, &mut tmp_buf);
                let odd_ep = (ep & 1) == 1;
                let phase_salt = u64::from(s).wrapping_mul(0x517c_c1b7_2722_0a95) ^ args.seed;
                for (i, r) in batch.iter_mut().enumerate() {
                    let base_flip = (splitmix64((start + i as u64) ^ phase_salt) & 1) != 0;
                    if base_flip ^ odd_ep {
                        r.player = r.player.swap_bytes();
                        r.opponent = r.opponent.swap_bytes();
                    }
                }
                batch.shuffle(&mut random);
                let off = super_records.len() as u32;
                let cnt = batch.len() as u32;
                super_records.extend_from_slice(&batch);
                super_groups.push(GroupMeta { phase: p as u32, count: cnt, offset: off, emb_lr, dense_lr, lin_lr });
                true
            };
            let mut added = 0usize;
            for (index, start) in pending.drain(..) {
                if try_add(index, start) { added += 1; } else { next_pending.push((index, start)); }
            }
            while cursor < schedule.len() && added < max_groups {
                let (_, index, start) = schedule[cursor];
                cursor += 1;
                if try_add(index, start) { added += 1; }
                else {
                    next_pending.push((index, start));
                    if next_pending.len() >= 64 { break; }
                }
            }
            drop(try_add);
            pending = next_pending;
            assert_eq!(
                unsafe {
                    pure_nnue_train_superblock(
                        st, super_groups.len() as i32, super_groups.as_ptr(),
                        super_records.as_ptr(), super_records.len() as u32, bucket_emb_lr.as_ptr(),
                    )
                },
                0
            );
        }

        let mut metrics = [0.0f64; 3];
        assert_eq!(unsafe { pure_nnue_get_metrics(st, metrics.as_mut_ptr()) }, 0);
        let dt = ep_t0.elapsed().as_secs_f64();
        let samples = metrics[2];
        eprintln!(
            "ep {}/{} samples={:.0} train_MAE={:.4} loss={:.4} ({:.1}s, {:.2}M/s)",
            ep + 1, args.epochs, samples, metrics[0] / samples.max(1.0), metrics[1] / samples.max(1.0), dt, samples / dt / 1e6
        );

        let should_eval = ((ep + 1) % args.eval_every == 0) || (ep + 1 == args.epochs);
        if should_eval {
            assert_eq!(
                unsafe {
                    pure_nnue_download_weights(
                        st, h_emb.as_mut_ptr(), h_emb_seen.as_mut_ptr(), h_heads.as_mut_ptr(),
                        h_mob_w.as_mut_ptr(), h_mob_seen.as_mut_ptr(), h_bias_w.as_mut_ptr(),
                    )
                },
                0
            );
            let cal_ref = (args.bias_cal_samples > 0).then_some(&cal_samples);
            let (model, emb_s, heads_s, mob_s, bias_s, max_cal) = build_exported_model(
                cfg, &pat_sizes, &trained, args.shrink, cal_ref,
                &h_emb, &h_emb_seen, &h_heads, &h_mob_w, &h_mob_seen, &h_bias_w,
            );
            let mut bytes = Vec::new();
            model.write_to(&mut bytes).unwrap();
            fs::write(args.out_dir.join("model.dpr2"), &bytes).unwrap();
            eprintln!("  exported model.dpr2 ({:.1} MiB, bias_cal_max={max_cal:.3})", bytes.len() as f64 / (1024.0 * 1024.0));

            let b_floats = OPN4_STATES * stride;
            if let Some(vb) = &val_buckets {
                let stats = eval_buckets(&model, vb);
                let mut sum_abs = 0.0f64;
                let mut sum_n = 0usize;
                let mut line = String::new();
                for (b, &(b_mae, b_rmse, cnt)) in stats.iter().enumerate() {
                    sum_abs += b_mae * cnt as f64;
                    sum_n += cnt;
                    if (cnt > 0 && b_mae + 1e-4 < best_mae[b]) || best_emb[b].is_empty() {
                        if cnt > 0 { best_mae[b] = b_mae; }
                        best_ep[b] = ep + 1;
                        best_emb[b] = emb_s[b * b_floats..(b + 1) * b_floats].to_vec();
                        for p in 0..PHASE_COUNT {
                            if cfg.bucket_of(p) == b {
                                best_heads[p] = heads_s[p].clone();
                                best_mob[p] = mob_s[p];
                                best_bias[p] = bias_s[p];
                            }
                        }
                    }
                    line.push_str(&format!(" b{b}:{b_mae:.4}/{b_rmse:.4}(@{})", best_ep[b]));
                }
                eprintln!("  val overall={:.4}{line}", sum_abs / sum_n.max(1) as f64);
            } else {
                for b in 0..args.buckets {
                    best_ep[b] = ep + 1;
                    best_emb[b] = emb_s[b * b_floats..(b + 1) * b_floats].to_vec();
                }
                for p in 0..PHASE_COUNT {
                    best_heads[p] = heads_s[p].clone();
                    best_mob[p] = mob_s[p];
                    best_bias[p] = bias_s[p];
                }
            }
        }
    }

    let best_dir = args.out_dir.join("best-merged");
    fs::create_dir_all(&best_dir).unwrap();
    let mut m_emb = Vec::with_capacity(args.buckets * OPN4_STATES * stride);
    for b in 0..args.buckets {
        m_emb.extend_from_slice(&best_emb[b]);
    }
    let best_net = PureNnueNetwork::from_f32(cfg, &m_emb, &best_heads, EndgameOrderingHead::default()).unwrap();
    let best_model = Model::from_pattern(PatternModel::from_pure_nnue(&best_mob, &best_bias, best_net).unwrap());
    let mut bytes = Vec::new();
    best_model.write_to(&mut bytes).unwrap();
    fs::write(best_dir.join("model.dpr2"), &bytes).unwrap();
    eprintln!(
        "Wrote best-merged/model.dpr2 ({:.1} MiB, best epochs={:?})",
        bytes.len() as f64 / (1024.0 * 1024.0),
        best_ep
    );
    let reloaded = Model::from_bytes(&bytes).expect("OPN4 round-trip failed");
    assert_eq!(reloaded.pattern().evaluate(&Board::new()), best_model.pattern().evaluate(&Board::new()));
    fit_and_write_ordering_variants(&best_model, data_dir, &best_dir);
    unsafe { pure_nnue_destroy(st); }
}
