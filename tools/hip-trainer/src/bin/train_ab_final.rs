use clap::{Parser, ValueEnum};
use deft_reversi_engine::{
    Board, EndgameOrderingHead, MOBILITY_WEIGHT_COUNT, Model, PA_BUCKETS, PA_HEAD_LEN, PA_STATES,
    PB_BUCKETS, PB_HEAD_LEN, PB_STATES, PHASE_COUNT, PatternModel, PlanANetwork, PlanBNetwork,
    mirror_weights,
};
use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use std::{
    f64::consts::PI,
    fs::{self, File},
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    time::Instant,
};

const DIRS: usize = 4;
const MAX_BUCKETS: usize = 6;
const MAX_PAT: usize = 14;
const MAX_PAT_SQ: usize = 10;
const MAX_GLOB: usize = 11;
const SKIP_DIM: usize = 8;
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
const PLAN_A_SLOT: [u8; 14] = [0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 1, 0, 0, 1];
const PLAN_A_GRP4: [u8; 14] = [0, 0, 2, 2, 3, 3, 3, 3, 1, 0, 2, 1, 1, 2];

const LINE46_PLUS_COORDS: [&[u8]; 12] = [
    &[0, 1, 2, 3, 4, 5, 6, 7],
    &[8, 9, 10, 11, 12, 13, 14, 15, 0, 7],
    &[16, 17, 18, 19, 20, 21, 22, 23],
    &[24, 25, 26, 27, 28, 29, 30, 31],
    &[0, 1, 2, 3, 4, 5, 6, 7, 9, 14],
    &[0, 1, 2, 3, 8, 9, 10, 16, 17, 24],
    &[16, 9, 2],
    &[24, 17, 10, 3],
    &[32, 25, 18, 11, 4],
    &[40, 33, 26, 19, 12, 5],
    &[48, 41, 34, 27, 20, 13, 6],
    &[56, 49, 42, 35, 28, 21, 14, 7],
];
const PLAN_B_SLOT: [u8; 12] = [0, 0, 0, 0, 1, 3, 2, 2, 2, 2, 2, 2];

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum PlanChoice {
    A,
    B,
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
struct PlanAB2State {
    _opaque: [u8; 0],
}

unsafe extern "C" {
    fn plan_ab2_head_len(arch_id: i32) -> i32;
    fn plan_ab2_upload_tables(
        n_patterns: i32,
        n_features: i32,
        pat_nsq: *const u8,
        pat_coords: *const u8,
        pat_offsets: *const u32,
        pat_slot: *const u8,
        pat_grp4: *const u8,
        edge_stab: *const u8,
    ) -> i32;
    fn plan_ab2_create(
        arch_id: i32,
        weight_count: u32,
        block_cap: u32,
        batch_size: u32,
        emb_decay: f32,
        dense_decay: f32,
        lin_l2: f32,
        huber_delta: f32,
        h_mirror_idx: *const u32,
        h_is_mir_flag: *const u8,
        h_init_emb: *const f32,
        h_init_heads: *const f32,
        h_init_bias: *const f32,
    ) -> *mut PlanAB2State;
    fn plan_ab2_reset_epoch_stats(s: *mut PlanAB2State) -> i32;
    fn plan_ab2_train_superblock(
        s: *mut PlanAB2State,
        num_groups: i32,
        h_groups: *const GroupMeta,
        h_records: *const RawRecord,
        total_records: u32,
        h_bucket_emb_lr: *const f32,
    ) -> i32;
    fn plan_ab2_get_metrics(s: *mut PlanAB2State, h_metrics: *mut f64) -> i32;
    fn plan_ab2_download_weights(
        s: *mut PlanAB2State,
        h_emb: *mut f32,
        h_emb_seen: *mut u32,
        h_heads: *mut f32,
        h_mob_w: *mut f32,
        h_mob_seen: *mut u32,
        h_bias_w: *mut f32,
    ) -> i32;
    fn plan_ab2_destroy(s: *mut PlanAB2State);
}

#[derive(Parser, Debug)]
struct Args {
    #[arg(long, value_enum)]
    plan: PlanChoice,
    #[arg(long)]
    data: PathBuf,
    #[arg(long)]
    val_data: Option<PathBuf>,
    #[arg(long, default_value = "test")]
    val_split: String,
    #[arg(long)]
    val_limit: Option<usize>,
    #[arg(long)]
    out_dir: PathBuf,
    #[arg(long, default_value = "4..=63")]
    stones: String,
    #[arg(long, default_value_t = 16)]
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
    /// Evaluate & export checkpoint every N epochs (plus final epoch).
    #[arg(long, default_value_t = 2)]
    eval_every: u32,
    /// Skip GPU training and only fit/export Ord-1/2/3 heads onto an existing model.dpr2.
    #[arg(long)]
    fit_ordering_only: Option<PathBuf>,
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
fn h_mirror_coord(coord: u8) -> u8 {
    (coord / 8) * 8 + (7 - (coord % 8))
}
const fn edge_index(p: u32, o: u32) -> usize {
    (((p | o) as usize) << 8) | (p as usize)
}
const fn edge_move(mut p: u32, mut o: u32, x: u32, by_player: bool) -> (u32, u32) {
    let (m, oth) = if by_player { (&mut p, &mut o) } else { (&mut o, &mut p) };
    *m |= 1 << x;
    if x > 1 {
        let mut y = x - 1;
        while y > 0 && (*oth & (1 << y)) != 0 { y -= 1; }
        if (*m & (1 << y)) != 0 {
            let mut y = x - 1;
            while y > 0 && (*oth & (1 << y)) != 0 { *oth ^= 1 << y; *m ^= 1 << y; y -= 1; }
        }
    }
    if x < 6 {
        let mut y = x + 1;
        while y < 8 && (*oth & (1 << y)) != 0 { y += 1; }
        if y < 8 && (*m & (1 << y)) != 0 {
            let mut y = x + 1;
            while y < 8 && (*oth & (1 << y)) != 0 { *oth ^= 1 << y; *m ^= 1 << y; y += 1; }
        }
    }
    (p, o)
}
fn build_edge_stab() -> Vec<u8> {
    let mut table = vec![0u8; 65536];
    for empties in 0..=8u32 {
        for p in 0..256u32 {
            for o in 0..256u32 {
                let empty = !(p | o) & 0xff;
                if (p & o) == 0 && empty.count_ones() == empties {
                    let mut st = p;
                    for x in 0..8u32 {
                        if (empty & (1 << x)) != 0 {
                            let (cp, co) = edge_move(p, o, x, true);
                            st &= table[edge_index(cp, co)] as u32;
                            let (cp, co) = edge_move(p, o, x, false);
                            st &= table[edge_index(cp, co)] as u32;
                        }
                    }
                    table[edge_index(p, o)] = st as u8;
                }
            }
        }
    }
    table
}

struct PatternSpec {
    n_patterns: usize,
    n_features: usize,
    weight_count: u32,
    pat_sizes: Vec<usize>,
    pat_nsq: [u8; MAX_PAT],
    pat_coords: [u8; MAX_PAT * DIRS * MAX_PAT_SQ],
    pat_offsets: [u32; MAX_PAT],
    pat_slot: [u8; MAX_PAT],
    pat_grp4: [u8; MAX_PAT],
    mirror_idx: Vec<u32>,
    is_mir_flag: Vec<u8>,
}

fn build_spec(plan: PlanChoice) -> PatternSpec {
    let mut pat_nsq = [0u8; MAX_PAT];
    let mut pat_coords = [0u8; MAX_PAT * DIRS * MAX_PAT_SQ];
    let mut pat_offsets = [0u32; MAX_PAT];
    let mut pat_slot = [0u8; MAX_PAT];
    let mut pat_grp4 = [0u8; MAX_PAT];
    let mut pat_sizes = Vec::new();

    match plan {
        PlanChoice::A => {
            let mut off = 0u32;
            for p in 0..14 {
                let len = PLAN_A_COORDS[p].len();
                let sz = 3usize.pow(len as u32);
                pat_nsq[p] = len as u8;
                pat_offsets[p] = off;
                pat_slot[p] = PLAN_A_SLOT[p];
                pat_grp4[p] = PLAN_A_GRP4[p];
                pat_sizes.push(sz);
                off += sz as u32;
                for rot in 0..DIRS {
                    for (i, &c) in PLAN_A_COORDS[p].iter().enumerate() {
                        pat_coords[(p * DIRS + rot) * MAX_PAT_SQ + i] = rotate_coord(c, rot);
                    }
                }
            }
            assert_eq!(off as usize, PA_STATES);
            let raw_mir = mirror_weights();
            let mirror_idx: Vec<u32> = (0..raw_mir.len() as u32).map(|i| i.min(raw_mir[i as usize])).collect();
            PatternSpec {
                n_patterns: 14, n_features: 56, weight_count: off, pat_sizes,
                pat_nsq, pat_coords, pat_offsets, pat_slot, pat_grp4,
                mirror_idx, is_mir_flag: vec![0u8; off as usize],
            }
        }
        PlanChoice::B => {
            let mut off = 0u32;
            let mut mirror_idx = Vec::with_capacity(PB_STATES);
            let mut is_mir_flag = Vec::with_capacity(PB_STATES);
            for p in 0..12 {
                let base = LINE46_PLUS_COORDS[p];
                let len = base.len();
                let sz = 3usize.pow(len as u32);
                pat_nsq[p] = len as u8;
                pat_offsets[p] = off;
                pat_slot[p] = PLAN_B_SLOT[p];
                pat_sizes.push(sz);
                for rot in 0..DIRS {
                    for (i, &c) in base.iter().enumerate() {
                        pat_coords[(p * DIRS + rot) * MAX_PAT_SQ + i] = rotate_coord(c, rot);
                    }
                }
                let is_card = PLAN_B_SLOT[p] <= 1;
                let target_rot = if is_card { 0 } else { 3 };
                let mut perm = vec![0usize; len];
                for i in 0..len {
                    let hc = h_mirror_coord(rotate_coord(base[i], 0));
                    perm[i] = (0..len).find(|&j| rotate_coord(base[j], target_rot) == hc).unwrap();
                }
                for s in 0..sz {
                    let mut digits = [0usize; 10];
                    let mut tmp = s;
                    for i in (0..len).rev() { digits[i] = tmp % 3; tmp /= 3; }
                    let mut ms = 0usize;
                    for i in 0..len { ms = ms * 3 + digits[perm[i]]; }
                    if s == ms { mirror_idx.push(off + s as u32); is_mir_flag.push(2); }
                    else if s < ms { mirror_idx.push(off + s as u32); is_mir_flag.push(0); }
                    else { mirror_idx.push(off + ms as u32); is_mir_flag.push(1); }
                }
                off += sz as u32;
            }
            assert_eq!(off as usize, PB_STATES);
            PatternSpec {
                n_patterns: 12, n_features: 48, weight_count: off, pat_sizes,
                pat_nsq, pat_coords, pat_offsets, pat_slot, pat_grp4, mirror_idx, is_mir_flag,
            }
        }
    }
}

fn init_weights(plan: PlanChoice, seed: u64) -> (Vec<f32>, Vec<f32>) {
    let arch_id = match plan { PlanChoice::A => 8, PlanChoice::B => 9 };
    let head_len = unsafe { plan_ab2_head_len(arch_id) } as usize;
    let (n_bkt, states, is_b, main_pw, n_c4, local_in, n_b1) = match plan {
        PlanChoice::A => (PA_BUCKETS, PA_STATES, false, 24usize, 1usize, 64usize, 80usize),
        PlanChoice::B => (PB_BUCKETS, PB_STATES, true, 28usize, 2usize, 112usize, 112usize),
    };
    let second = 16usize;
    let off_b1 = MAX_GLOB * n_b1;
    let off_gamma = off_b1 + n_b1;
    let off_w2_c4 = off_gamma + n_b1;
    let off_w2_loc = off_w2_c4 + n_c4 * 4 * main_pw * second;
    let off_b2 = off_w2_loc + local_in * second;
    let off_out = off_b2 + second;
    let off_bias = off_out + second + SKIP_DIM;
    assert_eq!(off_bias + 1, head_len);

    let mut rng = StdRng::seed_from_u64(seed);
    let mut base = vec![0.0f32; head_len];
    let b1_b = 0.5 * (6.0 / (MAX_GLOB + n_b1) as f32).sqrt();
    for x in &mut base[..off_b1] { *x = rng.gen_range(-b1_b..b1_b); }
    base[off_b1..off_gamma].fill(0.35);
    base[off_gamma..off_w2_c4].fill(1.0);
    let w2_b = (6.0 / (n_c4 * 4 * main_pw + local_in + second) as f32).sqrt();
    for x in &mut base[off_w2_c4..off_b2] { *x = rng.gen_range(-w2_b..w2_b); }
    for x in &mut base[off_out..off_bias] { *x = rng.gen_range(-0.25..0.25); }
    if is_b {
        for i in (0..off_w2_c4).step_by(2) {
            let a = 0.5 * (base[i] + base[i + 1]);
            base[i] = a; base[i + 1] = a;
        }
        let w2_blk = 4 * main_pw * second;
        for blk in 0..n_c4 {
            for d in 0..4 {
                let md = if blk == 0 { (4 - d) & 3 } else { 3 - d };
                for s in 0..main_pw {
                    for j in 0..second {
                        let idx = blk * w2_blk + (d * main_pw + s) * second + j;
                        let midx = blk * w2_blk + (md * main_pw + (s ^ 1)) * second + (j ^ 1);
                        if idx < midx {
                            let a = 0.5 * (base[off_w2_c4 + idx] + base[off_w2_c4 + midx]);
                            base[off_w2_c4 + idx] = a; base[off_w2_c4 + midx] = a;
                        }
                    }
                }
            }
        }
        for s in 0..local_in {
            for j in 0..second {
                let idx = s * second + j;
                let midx = (s ^ 1) * second + (j ^ 1);
                if idx < midx {
                    let a = 0.5 * (base[off_w2_loc + idx] + base[off_w2_loc + midx]);
                    base[off_w2_loc + idx] = a; base[off_w2_loc + midx] = a;
                }
            }
        }
        for j in (0..second).step_by(2) {
            let ab = 0.5 * (base[off_b2 + j] + base[off_b2 + j + 1]);
            base[off_b2 + j] = ab; base[off_b2 + j + 1] = ab;
            let ao = 0.5 * (base[off_out + j] + base[off_out + j + 1]);
            base[off_out + j] = ao; base[off_out + j + 1] = ao;
        }
    }
    let mut heads = Vec::with_capacity(PHASE_COUNT * head_len);
    for _ in 0..PHASE_COUNT { heads.extend_from_slice(&base); }
    let mut emb = vec![0.0f32; n_bkt * states * 64];
    for x in &mut emb { *x = rng.gen_range(-0.02..0.02); }
    (emb, heads)
}

fn parse_stones(s: &str) -> (u8, u8) {
    let (a, b) = s.split_once("..=").unwrap();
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
    let m = f64::from(min_ratio);
    (m + (1.0 - m) * 0.5 * (1.0 + (PI * t).cos())) as f32
}
fn rd_path(data: &Path, stones: u8, split: &str) -> PathBuf {
    data.join(format!("phase_{:02}", stones - 4)).join(format!("{split}.rd"))
}
fn rd_count(path: &Path) -> u64 {
    (fs::metadata(path).unwrap().len() - RD_MAGIC.len() as u64) / RD_RECORD_SIZE as u64
}
fn rd_read_slice(file: &mut File, start: u64, count: usize, buf: &mut Vec<u8>) -> Vec<RawRecord> {
    buf.resize(count * RD_RECORD_SIZE, 0);
    file.seek(SeekFrom::Start(RD_MAGIC.len() as u64 + start * RD_RECORD_SIZE as u64)).unwrap();
    file.read_exact(buf).unwrap();
    let mut out = Vec::with_capacity(count);
    for chunk in buf.as_chunks::<RD_RECORD_SIZE>().0 {
        out.push(RawRecord {
            player: u64::from_le_bytes(chunk[0..8].try_into().unwrap()),
            opponent: u64::from_le_bytes(chunk[8..16].try_into().unwrap()),
            value: i16::from_le_bytes(chunk[16..18].try_into().unwrap()) as i8,
            pad: [0; 7],
        });
    }
    out
}

fn mobility_targets(w: &[f32], seen: &[u32], reliable: f32) -> Vec<f32> {
    let anchors: Vec<usize> = (0..w.len()).filter(|&i| seen[i] as f32 >= reliable).collect();
    let (Some(&first), Some(&last)) = (anchors.first(), anchors.last()) else {
        return vec![0.0; w.len()];
    };
    (0..w.len())
        .map(|i| {
            if i <= first { return w[first]; }
            if i >= last { return w[last]; }
            let pos = anchors.partition_point(|&a| a < i);
            let left = anchors[pos - 1];
            let right = anchors[pos];
            let t = (i - left) as f32 / (right - left) as f32;
            w[left] + (w[right] - w[left]) * t
        })
        .collect()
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
    plan: PlanChoice,
    spec: &PatternSpec,
    trained: &[usize],
    shrink: f32,
    cal_samples: Option<&[Vec<(Board, i8)>; PHASE_COUNT]>,
    h_emb: &[f32],
    h_emb_seen: &[u32],
    h_heads: &[f32],
    h_mob_w: &[f32],
    h_mob_seen: &[u32],
    h_bias_w: &[f32],
    ord_head: EndgameOrderingHead,
) -> (Model, Vec<f32>, Vec<Vec<f32>>, Vec<[i16; 128]>, Vec<i16>, f64) {
    let states = spec.weight_count as usize;
    let head_len = match plan { PlanChoice::A => PA_HEAD_LEN, PlanChoice::B => PB_HEAD_LEN };
    let n_bkt = 3usize;
    let emb_dim = 64usize;

    // 1. Shrink embeddings toward table mean
    let mut shrunk_emb = vec![0.0f32; n_bkt * states * emb_dim];
    for bkt in 0..n_bkt {
        let mut offset = bkt * states;
        for &sz in &spec.pat_sizes {
            let mut mean = [0.0f64; 64];
            let mut count = 0.0f64;
            for i in offset..(offset + sz) {
                let n = f64::from(h_emb_seen[i]);
                if n > 0.0 {
                    count += n;
                    let base = i * emb_dim;
                    for k in 0..emb_dim { mean[k] += n * f64::from(h_emb[base + k]); }
                }
            }
            for i in offset..(offset + sz) {
                let seen = h_emb_seen[i] as f32;
                let keep = if seen + shrink > 0.0 { seen / (seen + shrink) } else { 0.0 };
                let base = i * emb_dim;
                for k in 0..emb_dim {
                    let avg = if count > 0.0 { (mean[k] / count) as f32 } else { 0.0 };
                    shrunk_emb[base + k] = avg + keep * (h_emb[base + k] - avg);
                }
            }
            offset += sz;
        }
    }

    // 2. Build 60 heads, mobility, bias (copying nearest trained phase)
    let nearest = |p: usize| *trained.iter().min_by_key(|&&q| (p.abs_diff(q), q)).unwrap();
    let mut heads = Vec::with_capacity(PHASE_COUNT);
    let mut mob_i16 = Vec::with_capacity(PHASE_COUNT);
    let mut bias_i16 = Vec::with_capacity(PHASE_COUNT);
    for p in 0..PHASE_COUNT {
        let q = nearest(p);
        heads.push(h_heads[q * head_len..(q + 1) * head_len].to_vec());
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

    let make_model = |emb: &[f32], hs: &[Vec<f32>], mob: &[[i16; 128]], bias: &[i16], oh: EndgameOrderingHead| -> Model {
        let pm = match plan {
            PlanChoice::A => PatternModel::from_plan_a(mob, bias, PlanANetwork::from_f32(emb, hs, oh).unwrap()).unwrap(),
            PlanChoice::B => PatternModel::from_plan_b(mob, bias, PlanBNetwork::from_f32_canonical(emb, hs, oh).unwrap()).unwrap(),
        };
        Model::from_pattern(pm)
    };

    let mut model = make_model(&shrunk_emb, &heads, &mob_i16, &bias_i16, ord_head.clone());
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
        model = make_model(&shrunk_emb, &heads, &mob_i16, &bias_i16, ord_head);
    }
    (model, shrunk_emb, heads, mob_i16, bias_i16, max_err_before)
}

fn load_val_3buckets(dir: &Path, split: &str, s_lo: u8, s_hi: u8, limit: Option<usize>) -> [Vec<(Board, i8)>; 3] {
    let mut buckets: [Vec<(Board, i8)>; 3] = std::array::from_fn(|_| Vec::new());
    let mut buf = Vec::new();
    for s in s_lo..=s_hi {
        let path = rd_path(dir, s, split);
        if !path.exists() { continue; }
        let n = rd_count(&path) as usize;
        let take = limit.map_or(n, |l| l.min(n));
        if take == 0 { continue; }
        let mut f = File::open(&path).unwrap();
        let b = (((s - 4) as usize) / 20).min(2);
        for r in rd_read_slice(&mut f, 0, take, &mut buf) {
            if let Some(board) = Board::from_bits(r.player, r.opponent) {
                buckets[b].push((board, r.value));
            }
        }
    }
    buckets
}

fn eval_3buckets(model: &Model, vb: &[Vec<(Board, i8)>; 3]) -> [(f64, f64, usize); 3] {
    let pat = model.pattern();
    let mut out = [(0.0f64, 0.0f64, 0usize); 3];
    for b in 0..3 {
        let recs = &vb[b];
        if recs.is_empty() { continue; }
        let mut abs_s = 0.0f64;
        let mut sq_s = 0.0f64;
        for &(board, target) in recs {
            let err = f64::from(pat.evaluate_f32(&board)) - f64::from(target);
            abs_s += err.abs();
            sq_s += err * err;
        }
        let n = recs.len() as f64;
        out[b] = (abs_s / n, (sq_s / n).sqrt(), recs.len());
    }
    out
}

fn fit_and_write_ordering_variants(plan: PlanChoice, base_model: &Model, data: &Path, out_dir: &Path) {
    let mut buf = Vec::new();
    let mut tr_boards: Vec<(Board, usize, f64)> = Vec::new();
    let mut te_boards: Vec<(Board, usize, f64)> = Vec::new();
    // narrow_endgame_ordering calls use_pen=false at parent empties==14 (child empties==13 -> stones==51, phase 47)
    // and empties==14 (stones==50, phase 46). Fit jointly on stones 50..=51 against residual (target - base).
    for stones in [50u8, 51u8] {
        let tr_p = rd_path(data, stones, "train");
        let te_p = rd_path(data, stones, "test");
        if !tr_p.exists() || !te_p.exists() {
            continue;
        }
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
    if tr_boards.is_empty() || te_boards.is_empty() {
        return;
    }

    let pat = base_model.pattern();
    let (_, mob_f32, bias_f32) = pat.export_linear_f32();
    let base_of = |b: &Board, phase: usize| -> (u32, u32, f64) {
        let my_m = b.legal_moves().len() as u32;
        let opp_m = Board::from_bits(b.opponent_bits(), b.player_bits())
            .unwrap()
            .legal_moves()
            .len() as u32;
        let mob_idx = 64 + my_m as usize - opp_m as usize;
        let base = f64::from(bias_f32[phase]) + f64::from(mob_f32[phase * MOBILITY_WEIGHT_COUNT + mob_idx]);
        (my_m, opp_m, base)
    };
    let full_mae = te_boards
        .iter()
        .map(|&(b, _, t)| (f64::from(pat.evaluate_f32(&b)) - t).abs())
        .sum::<f64>()
        / te_boards.len() as f64;
    eprintln!("Endgame e13-14 (phases 46..=47) ordering head fitting (Full MAE = {full_mae:.4}):");

    for mode in 1..=3u8 {
        let mut x_tr = Vec::with_capacity(tr_boards.len());
        let mut y_tr = Vec::with_capacity(tr_boards.len());
        for &(b, phase, t) in &tr_boards {
            let (_, _, base) = base_of(&b, phase);
            let feat = match plan {
                PlanChoice::A => pat.plan_a().unwrap().extract_ord_features(phase, &b, mode),
                PlanChoice::B => pat.plan_b().unwrap().extract_ord_features(phase, &b, mode),
            };
            x_tr.push(feat);
            y_tr.push(t - base);
        }
        let w = fit_ridge(&x_tr, &y_tr, 10.0);
        let d = w.len() - 1;
        let w_f32: Vec<f32> = w[..d].iter().map(|&v| v as f32).collect();
        let oh = EndgameOrderingHead::from_f32(mode, &w_f32, w[d] as f32);

        // Evaluate quantized integer ordering head directly (base + evaluate_ordering == exact engine use_pen=false)!
        let mut mae_s = 0.0f64;
        let pat_m = pat.clone().with_ordering_head(oh);
        for &(b, phase, t) in &te_boards {
            let (my_m, opp_m, base) = base_of(&b, phase);
            let raw = match plan {
                PlanChoice::A => {
                    let feats = deft_reversi_engine::Features::of(&b);
                    let mut idx = [0u16; 56];
                    let sizes = deft_reversi_engine::pattern_table_sizes();
                    let mut off = 0u32;
                    for p in 0..14 {
                        for r in 0..4 { idx[p * 4 + r] = (feats.patterns[p * 4 + r] - off) as u16; }
                        off += sizes[p] as u32;
                    }
                    pat_m.plan_a().unwrap().evaluate_ordering(phase, &b, &idx, my_m, opp_m)
                }
                PlanChoice::B => pat_m.plan_b().unwrap().evaluate_ordering(phase, &b, my_m, opp_m),
            };
            let pred = (base + raw as f64 / 128.0).clamp(-64.0, 64.0);
            mae_s += (pred - t).abs();
        }
        let ord_mae = mae_s / te_boards.len() as f64;
        eprintln!("  Ord-{mode} (dim={d}) e13-14 test MAE = {ord_mae:.4}");
        let m_out = Model::from_pattern(pat_m);
        let mut bytes = Vec::new();
        m_out.write_to(&mut bytes).unwrap();
        fs::write(out_dir.join(format!("model_ord{mode}.dpr2")), &bytes).unwrap();
    }
}

fn main() {
    let args = Args::parse();
    fs::create_dir_all(&args.out_dir).unwrap();
    if let Some(model_path) = &args.fit_ordering_only {
        let bytes = fs::read(model_path).expect("failed to read --fit-ordering-only model");
        let base_model = Model::from_bytes(&bytes).expect("failed to parse model");
        fit_and_write_ordering_variants(args.plan, &base_model, &args.data, &args.out_dir);
        return;
    }
    let edge_stab = build_edge_stab();
    let spec = build_spec(args.plan);
    let arch_id = match args.plan { PlanChoice::A => 8, PlanChoice::B => 9 };
    let head_len = unsafe { plan_ab2_head_len(arch_id) } as usize;
    let states = spec.weight_count as usize;
    let n_bkt = 3usize;

    assert_eq!(
        unsafe {
            plan_ab2_upload_tables(
                spec.n_patterns as i32, spec.n_features as i32,
                spec.pat_nsq.as_ptr(), spec.pat_coords.as_ptr(), spec.pat_offsets.as_ptr(),
                spec.pat_slot.as_ptr(), spec.pat_grp4.as_ptr(), edge_stab.as_ptr(),
            )
        },
        0
    );

    let (s_lo, s_hi) = parse_stones(&args.stones);
    let max_groups = args.groups.clamp(1, 16);
    let mut files: Vec<(u8, File, u64)> = Vec::new();
    let mut init_bias = [0.0f32; PHASE_COUNT];
    let mut trained = Vec::new();
    let mut cal_samples: [Vec<(Board, i8)>; PHASE_COUNT] = std::array::from_fn(|_| Vec::new());
    let mut tmp_buf = Vec::new();

    for s in s_lo..=s_hi {
        let path = rd_path(&args.data, s, "train");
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
        "Plan {:?} Final (arch_id={arch_id}, states={states}, 3 buckets): {} phases, {} train records/epoch, {} epochs",
        args.plan, files.len(), total_train_records, args.epochs
    );

    let (init_emb, init_heads) = init_weights(args.plan, args.seed);
    let st = unsafe {
        plan_ab2_create(
            arch_id, spec.weight_count, args.block_records as u32, args.batch as u32,
            args.emb_decay, args.decay, args.l2, args.huber_delta,
            spec.mirror_idx.as_ptr(), spec.is_mir_flag.as_ptr(),
            init_emb.as_ptr(), init_heads.as_ptr(), init_bias.as_ptr(),
        )
    };
    assert!(!st.is_null());
    drop(init_emb);
    drop(init_heads);

    let blocks_per_epoch: usize = files.iter().map(|(_, _, n)| (*n as usize).div_ceil(args.block_records)).sum();
    let mut super_records = Vec::with_capacity(max_groups * args.block_records);
    let mut super_groups = Vec::with_capacity(max_groups);

    let mut h_emb = vec![0.0f32; n_bkt * states * 64];
    let mut h_emb_seen = vec![0u32; n_bkt * states];
    let mut h_heads = vec![0.0f32; PHASE_COUNT * head_len];
    let mut h_mob_w = vec![0.0f32; PHASE_COUNT * MOBILITY_WEIGHT_COUNT];
    let mut h_mob_seen = vec![0u32; PHASE_COUNT * MOBILITY_WEIGHT_COUNT];
    let mut h_bias_w = vec![0.0f32; PHASE_COUNT];

    let val_buckets = args.val_data.as_ref().map(|d| load_val_3buckets(d, &args.val_split, s_lo, s_hi, args.val_limit));
    let mut best_mae = [f64::INFINITY; 3];
    let mut best_ep = [0u32; 3];
    let mut best_emb: [Vec<f32>; 3] = std::array::from_fn(|_| Vec::new());
    let mut best_heads: [Vec<Vec<f32>>; 3] = std::array::from_fn(|_| Vec::new());
    let mut best_mob: [Vec<[i16; 128]>; 3] = std::array::from_fn(|_| Vec::new());
    let mut best_bias: [Vec<i16>; 3] = std::array::from_fn(|_| Vec::new());

    for ep in 0..args.epochs {
        let ep_t0 = Instant::now();
        assert_eq!(unsafe { plan_ab2_reset_epoch_stats(st) }, 0);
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
            let mut bucket_emb_lr = [0.0f32; MAX_BUCKETS];
            let mut next_pending = Vec::new();
            let mut try_add = |index: usize, start: u64| -> bool {
                let s = files[index].0;
                let p = (s - 4) as usize;
                let b = (p / 20).min(2);
                if super_groups.len() >= max_groups || used_phase[p] {
                    return false;
                }
                used_phase[p] = true;
                let progress = (f64::from(ep) + (block_done as f64) / active_blocks) / f64::from(args.epochs).max(1.0);
                let lr_scale = cosine_scale(progress, args.min_lr_ratio);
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
                    plan_ab2_train_superblock(
                        st, super_groups.len() as i32, super_groups.as_ptr(),
                        super_records.as_ptr(), super_records.len() as u32, bucket_emb_lr.as_ptr(),
                    )
                },
                0
            );
        }

        let mut metrics = [0.0f64; 3];
        assert_eq!(unsafe { plan_ab2_get_metrics(st, metrics.as_mut_ptr()) }, 0);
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
                    plan_ab2_download_weights(
                        st, h_emb.as_mut_ptr(), h_emb_seen.as_mut_ptr(), h_heads.as_mut_ptr(),
                        h_mob_w.as_mut_ptr(), h_mob_seen.as_mut_ptr(), h_bias_w.as_mut_ptr(),
                    )
                },
                0
            );
            let cal_ref = (args.bias_cal_samples > 0).then_some(&cal_samples);
            let (model, emb_s, heads_s, mob_s, bias_s, max_cal) = build_exported_model(
                args.plan, &spec, &trained, args.shrink, cal_ref,
                &h_emb, &h_emb_seen, &h_heads, &h_mob_w, &h_mob_seen, &h_bias_w,
                EndgameOrderingHead::default(),
            );
            let mut bytes = Vec::new();
            model.write_to(&mut bytes).unwrap();
            fs::write(args.out_dir.join("model.dpr2"), &bytes).unwrap();
            eprintln!("  exported model.dpr2 ({:.1} MiB, bias_cal_max={max_cal:.3})", bytes.len() as f64 / (1024.0 * 1024.0));

            if let Some(vb) = &val_buckets {
                let stats = eval_3buckets(&model, vb);
                let mut sum_abs = 0.0f64;
                let mut sum_n = 0usize;
                let mut line = String::new();
                for b in 0..3 {
                    let (b_mae, b_rmse, cnt) = stats[b];
                    sum_abs += b_mae * cnt as f64;
                    sum_n += cnt;
                    if cnt > 0 && b_mae + 1e-4 < best_mae[b] {
                        best_mae[b] = b_mae;
                        best_ep[b] = ep + 1;
                        let b_floats = states * 64;
                        best_emb[b] = emb_s[b * b_floats..(b + 1) * b_floats].to_vec();
                        best_heads[b] = heads_s[b * 20..(b + 1) * 20].to_vec();
                        best_mob[b] = mob_s[b * 20..(b + 1) * 20].to_vec();
                        best_bias[b] = bias_s[b * 20..(b + 1) * 20].to_vec();
                    }
                    line.push_str(&format!(" B{b}:{b_mae:.4}/{b_rmse:.4}(best@{})", best_ep[b]));
                }
                eprintln!("  val overall={:.4}{line}", sum_abs / sum_n.max(1) as f64);
            } else {
                // No val_data: store latest as best
                let b_floats = states * 64;
                for b in 0..3 {
                    best_ep[b] = ep + 1;
                    best_emb[b] = emb_s[b * b_floats..(b + 1) * b_floats].to_vec();
                    best_heads[b] = heads_s[b * 20..(b + 1) * 20].to_vec();
                    best_mob[b] = mob_s[b * 20..(b + 1) * 20].to_vec();
                    best_bias[b] = bias_s[b * 20..(b + 1) * 20].to_vec();
                }
            }
        }
    }

    // Write best-merged model + Ord-1/2/3 variants!
    let best_dir = args.out_dir.join("best-merged");
    fs::create_dir_all(&best_dir).unwrap();
    let mut m_emb = Vec::with_capacity(n_bkt * states * 64);
    let mut m_heads = Vec::with_capacity(PHASE_COUNT);
    let mut m_mob = Vec::with_capacity(PHASE_COUNT);
    let mut m_bias = Vec::with_capacity(PHASE_COUNT);
    for b in 0..3 {
        m_emb.extend_from_slice(&best_emb[b]);
        m_heads.extend(best_heads[b].iter().cloned());
        m_mob.extend_from_slice(&best_mob[b]);
        m_bias.extend_from_slice(&best_bias[b]);
    }
    let best_pm = match args.plan {
        PlanChoice::A => PatternModel::from_plan_a(&m_mob, &m_bias, PlanANetwork::from_f32(&m_emb, &m_heads, EndgameOrderingHead::default()).unwrap()).unwrap(),
        PlanChoice::B => PatternModel::from_plan_b(&m_mob, &m_bias, PlanBNetwork::from_f32_canonical(&m_emb, &m_heads, EndgameOrderingHead::default()).unwrap()).unwrap(),
    };
    let best_model = Model::from_pattern(best_pm);
    let mut bytes = Vec::new();
    best_model.write_to(&mut bytes).unwrap();
    fs::write(best_dir.join("model.dpr2"), &bytes).unwrap();
    eprintln!(
        "Wrote best-merged/model.dpr2 ({:.1} MiB, best epochs={:?})",
        bytes.len() as f64 / (1024.0 * 1024.0),
        best_ep
    );
    // Verify round-trip load!
    let reloaded = Model::from_bytes(&bytes).expect("DPR2 v6 round-trip load failed");
    assert_eq!(
        reloaded.pattern().evaluate(&Board::new()),
        best_model.pattern().evaluate(&Board::new())
    );
    fit_and_write_ordering_variants(args.plan, &best_model, &args.data, &best_dir);

    unsafe { plan_ab2_destroy(st) };
}
