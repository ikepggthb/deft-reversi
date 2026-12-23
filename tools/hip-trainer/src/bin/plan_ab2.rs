use clap::{Parser, ValueEnum};
use deft_reversi_engine::{NN_WEIGHT_COUNT, PATTERN_WEIGHT_COUNT, PHASE_COUNT, mirror_weights};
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

const LINE46_COORDS: [&[u8]; 12] = [
    &[0, 1, 2, 3, 4, 5, 6, 7],
    &[8, 9, 10, 11, 12, 13, 14, 15],
    &[16, 17, 18, 19, 20, 21, 22, 23],
    &[24, 25, 26, 27, 28, 29, 30, 31],
    &[0, 1, 2, 3, 4, 5, 6, 7, 9, 14],
    &[0, 1, 2, 8, 9, 10, 16, 17, 18],
    &[16, 9, 2],
    &[24, 17, 10, 3],
    &[32, 25, 18, 11, 4],
    &[40, 33, 26, 19, 12, 5],
    &[48, 41, 34, 27, 20, 13, 6],
    &[56, 49, 42, 35, 28, 21, 14, 7],
];

// Line46+: upgrades row1 -> row2+2C (10sq H-sym) and corner33 -> corner10 (10sq Diag-sym)! Still 46 feats & exact D4!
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
enum ArchArg {
    A5,
    A6,
    A7,
    A8,
    B3,
    B4,
    B5,
    B6,
    A8w16,
    B5w16,
    B5w16c,
    All,
    Fast,
}

impl ArchArg {
    fn ids(self) -> &'static [i32] {
        match self {
            Self::A5 => &[0],
            Self::A6 => &[1],
            Self::A7 => &[2],
            Self::A8 => &[3],
            Self::B3 => &[4],
            Self::B4 => &[5],
            Self::B5 => &[6],
            Self::B6 => &[7],
            Self::A8w16 => &[8],
            Self::B5w16 => &[9],
            Self::B5w16c => &[10],
            Self::All => &[0, 1, 2, 3, 4, 5, 6, 7],
            Self::Fast => &[8, 9, 10],
        }
    }
}

fn arch_name(id: i32) -> &'static str {
    match id {
        0 => "A5_4Grp64B_Ax",
        1 => "A6_56d_Axis",
        2 => "A7_4G_W32_S256",
        3 => "A8_3Bkt_FiLM",
        4 => "B3_L46_Geo32",
        5 => "B4_L46P_Geo32",
        6 => "B5_L46P_3BFiLM",
        7 => "B6_L46P_1BFiLM",
        8 => "A8_W16_3BFiLM",
        9 => "B5_W16_3BFiLM",
        10 => "B5_W16_224",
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
struct PlanAB2State {
    _opaque: [u8; 0],
}

unsafe extern "C" {
    fn plan_ab2_head_len(arch_id: i32) -> i32;
    fn plan_ab2_n_buckets(arch_id: i32) -> i32;
    fn plan_ab2_upload_tables(
        n_patterns: i32, n_features: i32,
        pat_nsq: *const u8, pat_coords: *const u8, pat_offsets: *const u32,
        pat_slot: *const u8, pat_grp4: *const u8, edge_stab: *const u8,
    ) -> i32;
    fn plan_ab2_create(
        arch_id: i32, weight_count: u32, block_cap: u32, batch_size: u32,
        emb_decay: f32, dense_decay: f32, lin_l2: f32, huber_delta: f32,
        h_mirror_idx: *const u32, h_is_mir_flag: *const u8,
        h_init_emb: *const f32, h_init_heads: *const f32, h_init_bias: *const f32,
    ) -> *mut PlanAB2State;
    fn plan_ab2_reset_epoch_stats(s: *mut PlanAB2State) -> i32;
    fn plan_ab2_train_superblock(
        s: *mut PlanAB2State, num_groups: i32, h_groups: *const GroupMeta,
        h_records: *const RawRecord, total_records: u32, h_bucket_emb_lr: *const f32,
    ) -> i32;
    fn plan_ab2_get_metrics(s: *mut PlanAB2State, h_metrics: *mut f64) -> i32;
    fn plan_ab2_eval_batch(
        s: *mut PlanAB2State, phase: u32, n: i32, quant_q8: i32,
        h_records: *const RawRecord, h_out_preds: *mut f32,
    ) -> i32;
    fn plan_ab2_apply_bias_deltas(s: *mut PlanAB2State, h_deltas: *const f32) -> i32;
    fn plan_ab2_destroy(s: *mut PlanAB2State);
}

#[derive(Parser, Debug)]
struct Args {
    #[arg(long)]
    data: PathBuf,
    #[arg(long)]
    ext_data: Option<PathBuf>,
    #[arg(long, value_enum, default_value_t = ArchArg::All)]
    arch: ArchArg,
    #[arg(long, default_value = "12..=62")]
    stones: String,
    #[arg(long, default_value_t = 6)]
    epochs: u32,
    #[arg(long, default_value_t = 1_000_000)]
    limit: u64,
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
    #[arg(long, default_value_t = 1)]
    seed: u64,
    #[arg(long, default_value_t = 4096)]
    bias_cal_samples: usize,
    #[arg(long)]
    verify_only: bool,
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
fn h_mirror_coord(coord: u8) -> u8 { (coord / 8) * 8 + (7 - (coord % 8)) }
fn transform_bb(bb: u64, rot: usize, mh: bool) -> u64 {
    let mut out = 0u64;
    let mut x = bb;
    while x != 0 {
        let sq = x.trailing_zeros() as u8;
        x &= x - 1;
        let mut t = rotate_coord(sq, rot);
        if mh { t = h_mirror_coord(t); }
        out |= 1u64 << t;
    }
    out
}

const fn edge_index(p: u32, o: u32) -> usize { (((p | o) as usize) << 8) | (p as usize) }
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
    pat_nsq: [u8; MAX_PAT],
    pat_coords: [u8; MAX_PAT * DIRS * MAX_PAT_SQ],
    pat_offsets: [u32; MAX_PAT],
    pat_slot: [u8; MAX_PAT],
    pat_grp4: [u8; MAX_PAT],
    mirror_idx: Vec<u32>,
    is_mir_flag: Vec<u8>,
}

fn build_plan_a() -> PatternSpec {
    let mut pat_nsq = [0u8; MAX_PAT];
    let mut pat_coords = [0u8; MAX_PAT * DIRS * MAX_PAT_SQ];
    let mut pat_offsets = [0u32; MAX_PAT];
    let mut off = 0u32;
    for p in 0..14 {
        let len = PLAN_A_COORDS[p].len();
        pat_nsq[p] = len as u8;
        pat_offsets[p] = off;
        off += 3u32.pow(len as u32);
        for rot in 0..DIRS {
            for (i, &c) in PLAN_A_COORDS[p].iter().enumerate() {
                pat_coords[(p * DIRS + rot) * MAX_PAT_SQ + i] = rotate_coord(c, rot);
            }
        }
    }
    assert_eq!(off as usize, PATTERN_WEIGHT_COUNT);
    assert_eq!(off as usize, NN_WEIGHT_COUNT);
    let raw_mir = mirror_weights();
    let mirror_idx: Vec<u32> = (0..raw_mir.len() as u32).map(|i| i.min(raw_mir[i as usize])).collect();
    PatternSpec {
        n_patterns: 14, n_features: 56, weight_count: off,
        pat_nsq, pat_coords, pat_offsets, pat_slot: PLAN_A_SLOT, pat_grp4: PLAN_A_GRP4,
        mirror_idx, is_mir_flag: vec![0u8; off as usize],
    }
}

fn build_plan_b(coords: [&[u8]; 12]) -> PatternSpec {
    let mut pat_nsq = [0u8; MAX_PAT];
    let mut pat_coords = [0u8; MAX_PAT * DIRS * MAX_PAT_SQ];
    let mut pat_offsets = [0u32; MAX_PAT];
    let mut pat_slot = [0u8; MAX_PAT];
    let pat_grp4 = [0u8; MAX_PAT];
    let mut off = 0u32;
    let mut mirror_idx = Vec::new();
    let mut is_mir_flag = Vec::new();

    for p in 0..12 {
        let base = coords[p];
        let len = base.len();
        let sz = 3usize.pow(len as u32);
        pat_nsq[p] = len as u8;
        pat_offsets[p] = off;
        pat_slot[p] = PLAN_B_SLOT[p];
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
            perm[i] = (0..len)
                .find(|&j| rotate_coord(base[j], target_rot) == hc)
                .unwrap_or_else(|| panic!("D4 perm failed pat={p} i={i}"));
        }
        for rot in 0..DIRS {
            let t_rot = if is_card { (4 - rot) & 3 } else { 3 - rot };
            for i in 0..len {
                assert_eq!(h_mirror_coord(rotate_coord(base[i], rot)), rotate_coord(base[perm[i]], t_rot));
            }
        }
        for s in 0..sz {
            let mut digits = vec![0usize; len];
            let mut tmp = s;
            for i in (0..len).rev() { digits[i] = tmp % 3; tmp /= 3; }
            let mut ms = 0usize;
            for i in 0..len { ms = ms * 3 + digits[perm[i]]; }
            if s == ms { mirror_idx.push(off + s as u32); is_mir_flag.push(2u8); }
            else if s < ms { mirror_idx.push(off + s as u32); is_mir_flag.push(0u8); }
            else { mirror_idx.push(off + ms as u32); is_mir_flag.push(1u8); }
        }
        off += sz as u32;
    }
    PatternSpec {
        n_patterns: 12, n_features: 48, weight_count: off,
        pat_nsq, pat_coords, pat_offsets, pat_slot, pat_grp4, mirror_idx, is_mir_flag,
    }
}

fn upload_spec(spec: &PatternSpec, edge_stab: &[u8]) {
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
}

fn phase_to_bucket(phase: usize, n_buckets: usize) -> usize {
    if n_buckets == 1 { 0 }
    else if n_buckets == 3 { (phase / 20).min(2) }
    else { (phase / 10).min(5) }
}

fn init_weights2(arch_id: i32, weight_count: u32, seed: u64) -> (Vec<f32>, Vec<f32>) {
    let head_len = unsafe { plan_ab2_head_len(arch_id) } as usize;
    let n_buckets = unsafe { plan_ab2_n_buckets(arch_id) } as usize;
    let is_b = arch_id >= 4 && arch_id != 8;
    let use_film = arch_id == 3 || arch_id == 6 || arch_id >= 7;
    let second = if arch_id >= 2 && arch_id <= 7 { 32usize } else { 16usize };
    let local_dim = if arch_id == 0 || arch_id == 2 || arch_id == 3 || arch_id == 8 { 8usize } else { 0usize };
    let main_dim = if local_dim == 8 { 48usize } else { 56usize };
    let main_pw = main_dim / 2;
    let n_c4 = if is_b { 2usize } else { 1usize };
    let local_in = if !is_b { if local_dim == 8 { 64 } else { 56 } } else if arch_id == 10 { 56 } else { 112 };
    let n_b1 = if !is_b { if local_dim == 8 { 80 } else { 56 } } else { 112 };
    let n_gamma = if use_film { n_b1 } else { 0 };

    let off_b1 = MAX_GLOB * n_b1;
    let off_gamma = off_b1 + n_b1;
    let off_w2_c4 = off_gamma + n_gamma;
    let off_w2_loc = off_w2_c4 + n_c4 * 4 * main_pw * second;
    let off_b2 = off_w2_loc + local_in * second;
    let off_out = off_b2 + second;
    let off_skip = off_out + second;
    let off_bias = off_skip + SKIP_DIM;
    assert_eq!(off_bias + 1, head_len);

    let mut rng = StdRng::seed_from_u64(seed);
    let mut base = vec![0.0f32; head_len];
    let b1_b = 0.5 * (6.0 / (MAX_GLOB + n_b1) as f32).sqrt();
    for x in &mut base[..off_b1] { *x = rng.gen_range(-b1_b..b1_b); }
    base[off_b1..off_gamma].fill(0.35);
    base[off_gamma..off_w2_c4].fill(1.0); // FiLM gamma starts at identity 1.0!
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
    let mut emb = vec![0.0f32; n_buckets * weight_count as usize * 64];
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

fn verify_stage2(data: &Path, spec_a: &PatternSpec, spec_b: &PatternSpec, spec_bp: &PatternSpec, edge_stab: &[u8]) {
    let mut buf = Vec::new();
    let p30 = rd_path(data, 34, "train");
    let mut f30 = File::open(&p30).unwrap();
    let sample = rd_read_slice(&mut f30, 0, 2048, &mut buf);
    let test_n = 100usize;
    let mut sym_recs = Vec::with_capacity(test_n * 8);
    for i in 0..test_n {
        for &mh in &[false, true] {
            for rot in 0..4 {
                sym_recs.push(RawRecord {
                    player: transform_bb(sample[i].player, rot, mh),
                    opponent: transform_bb(sample[i].opponent, rot, mh),
                    value: 0,
                    pad: [0; 7],
                });
            }
        }
    }
    for aid in 8..11i32 {
        let spec = if aid == 8 { spec_a } else { spec_bp };
        upload_spec(spec, edge_stab);
        let (emb, heads) = init_weights2(aid, spec.weight_count, 77 + aid as u64);
        let init_bias = [0.0f32; PHASE_COUNT];
        let st = unsafe {
            plan_ab2_create(
                aid, spec.weight_count, 2048, 256, 0.08, 0.002, 0.0001, 8.0,
                spec.mirror_idx.as_ptr(), spec.is_mir_flag.as_ptr(),
                emb.as_ptr(), heads.as_ptr(), init_bias.as_ptr(),
            )
        };
        assert!(!st.is_null());
        let mut p0 = vec![0.0f32; sample.len()];
        assert_eq!(unsafe { plan_ab2_eval_batch(st, 30, sample.len() as i32, 0, sample.as_ptr(), p0.as_mut_ptr()) }, 0);
        let mae0: f64 = p0.iter().zip(&sample).map(|(&pr, r)| (f64::from(pr) - f64::from(r.value)).abs()).sum::<f64>() / sample.len() as f64;
        let gm = GroupMeta { phase: 30, count: sample.len() as u32, offset: 0, emb_lr: 0.0015, dense_lr: 0.005, lin_lr: 0.3 };
        let b_lr = [0.0015f32; MAX_BUCKETS];
        for _ in 0..4 {
            assert_eq!(unsafe { plan_ab2_train_superblock(st, 1, &gm, sample.as_ptr(), sample.len() as u32, b_lr.as_ptr()) }, 0);
        }
        let mut p1 = vec![0.0f32; sample.len()];
        assert_eq!(unsafe { plan_ab2_eval_batch(st, 30, sample.len() as i32, 0, sample.as_ptr(), p1.as_mut_ptr()) }, 0);
        let mae1: f64 = p1.iter().zip(&sample).map(|(&pr, r)| (f64::from(pr) - f64::from(r.value)).abs()).sum::<f64>() / sample.len() as f64;
        assert!(mae1.is_finite() && mae1 < mae0, "{} failed smoke train: {mae0} -> {mae1}", arch_name(aid));

        // Verify exact forward parity between fwd_bwd (lr=0) and eval_batch (quant_q8=0)!
        let gm0 = GroupMeta { phase: 30, count: sample.len() as u32, offset: 0, emb_lr: 0.0, dense_lr: 0.0, lin_lr: 0.0 };
        let zero_lr = [0.0f32; MAX_BUCKETS];
        assert_eq!(unsafe { plan_ab2_reset_epoch_stats(st) }, 0);
        assert_eq!(unsafe { plan_ab2_train_superblock(st, 1, &gm0, sample.as_ptr(), sample.len() as u32, zero_lr.as_ptr()) }, 0);
        let mut m0 = [0.0f64; 3];
        assert_eq!(unsafe { plan_ab2_get_metrics(st, m0.as_mut_ptr()) }, 0);
        let fb_mae = m0[0] / m0[2].max(1.0);
        assert!(
            (fb_mae - mae1).abs() < 1e-4,
            "{} fwd_bwd vs eval_batch mismatch! fb_mae={fb_mae:.6} eval_mae={mae1:.6}",
            arch_name(aid)
        );

        if aid >= 4 && aid != 8 {
            for &q8 in &[0i32, 1] {
                let mut sp = vec![0.0f32; sym_recs.len()];
                assert_eq!(unsafe { plan_ab2_eval_batch(st, 30, sym_recs.len() as i32, q8, sym_recs.as_ptr(), sp.as_mut_ptr()) }, 0);
                let mut md = 0.0f32;
                for i in 0..test_n {
                    for s in 1..8 { md = md.max((sp[i * 8 + s] - sp[i * 8]).abs()); }
                }
                assert!(md < 1e-4, "{} post-train D4 failed (q8={q8}): {md}", arch_name(aid));
            }
            eprintln!("VERIFY2 OK: {:15} smoke MAE {:.3} -> {:.3} (post-train D4 FP32 & Q8 EXACT!)", arch_name(aid), mae0, mae1);
        } else {
            eprintln!("VERIFY2 OK: {:15} smoke MAE {:.3} -> {:.3}", arch_name(aid), mae0, mae1);
        }
        unsafe { plan_ab2_destroy(st) };
    }
}

fn eval_dir2(st: *mut PlanAB2State, dir: &Path, split: &str, s_lo: u8, s_hi: u8, quant_q8: i32) -> (f64, f64, [f64; 6]) {
    let mut tot_abs = 0.0f64;
    let mut tot_sq = 0.0f64;
    let mut tot_n = 0u64;
    let mut b_abs = [0.0f64; 6];
    let mut b_n = [0u64; 6];
    let mut buf = Vec::new();
    const CHUNK: usize = 65536;
    let mut preds = vec![0.0f32; CHUNK];
    for s in s_lo..=s_hi {
        let path = rd_path(dir, s, split);
        if !path.exists() { continue; }
        let p = (s - 4) as usize;
        let b = (p / 10).min(5);
        let n = rd_count(&path);
        let mut f = File::open(&path).unwrap();
        let mut pos = 0u64;
        while pos < n {
            let take = CHUNK.min((n - pos) as usize);
            let recs = rd_read_slice(&mut f, pos, take, &mut buf);
            assert_eq!(unsafe { plan_ab2_eval_batch(st, p as u32, take as i32, quant_q8, recs.as_ptr(), preds.as_mut_ptr()) }, 0);
            for i in 0..take {
                let err = f64::from(preds[i]) - f64::from(recs[i].value);
                let ae = err.abs();
                tot_abs += ae; tot_sq += err * err; b_abs[b] += ae;
            }
            tot_n += take as u64; b_n[b] += take as u64; pos += take as u64;
        }
    }
    let mut b_mae = [0.0f64; 6];
    for b in 0..6 { if b_n[b] > 0 { b_mae[b] = b_abs[b] / b_n[b] as f64; } }
    (tot_abs / tot_n.max(1) as f64, (tot_sq / tot_n.max(1) as f64).sqrt(), b_mae)
}

struct Summary2 {
    name: &'static str,
    states_k: f64,
    ram_mb: f64,
    train_sec: f64,
    fp32_mae: f64,
    q8_mae: f64,
    q8_rmse: f64,
    ext_q8_mae: f64,
    mir_drift: f64,
    bkt: [f64; 6],
}

fn run_arch2(arch_id: i32, args: &Args, spec: &PatternSpec, edge_stab: &[u8]) -> Summary2 {
    let name = arch_name(arch_id);
    let n_buckets = unsafe { plan_ab2_n_buckets(arch_id) } as usize;
    let ram_mb = (n_buckets as f64 * spec.weight_count as f64 * 64.0) / (1024.0 * 1024.0);
    eprintln!("\n==================== START {name} (arch_id={arch_id}, bkt={n_buckets}, states={}, RAM={ram_mb:.1} MiB) ====================", spec.weight_count);
    upload_spec(spec, edge_stab);

    let (s_lo, s_hi) = parse_stones(&args.stones);
    let max_groups = args.groups.clamp(1, 16);
    let mut files: Vec<(u8, File, u64)> = Vec::new();
    let mut init_bias = [0.0f32; PHASE_COUNT];
    let mut trained = Vec::new();
    let mut cal_samples: [Vec<RawRecord>; PHASE_COUNT] = std::array::from_fn(|_| Vec::new());
    let mut tmp_buf = Vec::new();

    for s in s_lo..=s_hi {
        let path = rd_path(&args.data, s, "train");
        if !path.exists() { continue; }
        let n = rd_count(&path).min(args.limit);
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
                    cal_samples[p].push(r);
                }
            }
        }
        init_bias[p] = (mean_sum / mean_cnt.max(1) as f64) as f32;
        trained.push(p);
        files.push((s, f, n));
    }

    let (init_emb, init_heads) = init_weights2(arch_id, spec.weight_count, args.seed);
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

    let t0 = Instant::now();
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
        // For n_buckets==6, enforce distinct buckets; for 1 or 3 buckets, allow distinct phases (up to max_groups=6)!
        let distinct_buckets = n_buckets == 6 && max_groups <= 6;
        let mut cursor = 0usize;
        let mut pending: Vec<(usize, u64)> = Vec::new();
        let mut block_done = 0usize;

        while cursor < schedule.len() || !pending.is_empty() {
            super_records.clear();
            super_groups.clear();
            let mut used_phase = [false; PHASE_COUNT];
            let mut used_bucket = [false; MAX_BUCKETS];
            let mut bucket_emb_lr = [0.0f32; MAX_BUCKETS];
            let mut next_pending = Vec::new();
            let mut try_add = |index: usize, start: u64| -> bool {
                let s = files[index].0;
                let p = (s - 4) as usize;
                let b = phase_to_bucket(p, n_buckets);
                if super_groups.len() >= max_groups || used_phase[p] || (distinct_buckets && used_bucket[b]) {
                    return false;
                }
                used_phase[p] = true;
                used_bucket[b] = true;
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
            "  [{name}] ep {}/{} samples={:.0} train_MAE={:.4} loss={:.4} ({:.1}s, {:.2}M/s)",
            ep + 1, args.epochs, samples, metrics[0] / samples.max(1.0), metrics[1] / samples.max(1.0), dt, samples / dt / 1e6
        );
    }
    let train_sec = t0.elapsed().as_secs_f64();

    if args.bias_cal_samples > 0 {
        let mut deltas = [0.0f32; PHASE_COUNT];
        for &p in &trained {
            let recs = &cal_samples[p];
            if recs.is_empty() { continue; }
            let mut preds = vec![0.0f32; recs.len()];
            assert_eq!(unsafe { plan_ab2_eval_batch(st, p as u32, recs.len() as i32, 1, recs.as_ptr(), preds.as_mut_ptr()) }, 0);
            deltas[p] = (preds.iter().zip(recs).map(|(&pr, r)| f64::from(pr) - f64::from(r.value)).sum::<f64>() / recs.len() as f64) as f32;
        }
        assert_eq!(unsafe { plan_ab2_apply_bias_deltas(st, deltas.as_ptr()) }, 0);
    }

    let (fp32_mae, _, _) = eval_dir2(st, &args.data, "test", s_lo, s_hi, 0);
    let (q8_mae, q8_rmse, bkt) = eval_dir2(st, &args.data, "test", s_lo, s_hi, 1);
    let ext_q8_mae = args.ext_data.as_ref().map_or(0.0, |d| eval_dir2(st, d, "test", 14, 59, 1).0);

    let mut drift_sum = 0.0f64;
    let mut drift_cnt = 0usize;
    for s in [16u8, 26, 36, 46, 56] {
        let path = rd_path(&args.data, s, "test");
        if !path.exists() { continue; }
        let mut f = File::open(&path).unwrap();
        let take = 1000.min(rd_count(&path) as usize);
        let recs = rd_read_slice(&mut f, 0, take, &mut tmp_buf);
        let mir: Vec<RawRecord> = recs.iter().map(|r| RawRecord {
            player: transform_bb(r.player, 0, true), opponent: transform_bb(r.opponent, 0, true), value: r.value, pad: [0; 7]
        }).collect();
        let mut p1 = vec![0.0f32; take];
        let mut p2 = vec![0.0f32; take];
        assert_eq!(unsafe { plan_ab2_eval_batch(st, (s - 4) as u32, take as i32, 1, recs.as_ptr(), p1.as_mut_ptr()) }, 0);
        assert_eq!(unsafe { plan_ab2_eval_batch(st, (s - 4) as u32, take as i32, 1, mir.as_ptr(), p2.as_mut_ptr()) }, 0);
        for i in 0..take { drift_sum += f64::from((p1[i] - p2[i]).abs()); drift_cnt += 1; }
    }
    let mir_drift = drift_sum / drift_cnt.max(1) as f64;

    eprintln!("RESULT [{name}]: Iter2 FP32={fp32_mae:.4} Q8={q8_mae:.4} (RMSE {q8_rmse:.4}) | ExtQ8={ext_q8_mae:.4} | MirDrift={mir_drift:.4}");
    eprintln!("  Buckets Q8: B0={:.4} B1={:.4} B2={:.4} B3={:.4} B4={:.4} B5={:.4}", bkt[0], bkt[1], bkt[2], bkt[3], bkt[4], bkt[5]);

    unsafe { plan_ab2_destroy(st) };
    Summary2 {
        name, states_k: spec.weight_count as f64 / 1000.0, ram_mb, train_sec,
        fp32_mae, q8_mae, q8_rmse, ext_q8_mae, mir_drift, bkt,
    }
}

fn main() {
    let args = Args::parse();
    let edge_stab = build_edge_stab();
    let spec_a = build_plan_a();
    let spec_b = build_plan_b(LINE46_COORDS);
    let spec_bp = build_plan_b(LINE46_PLUS_COORDS);

    verify_stage2(&args.data, &spec_a, &spec_b, &spec_bp, &edge_stab);
    if args.verify_only { return; }

    let mut out = Vec::new();
    for &aid in args.arch.ids() {
        let spec = if aid < 4 || aid == 8 { &spec_a } else if aid == 4 { &spec_b } else { &spec_bp };
        out.push(run_arch2(aid, &args, spec, &edge_stab));
    }
    println!("\n| Arch | States(k) | RAM(MiB) | Time(s) | Iter2 FP32 | Iter2 Q8 | RMSE | Ext Q8 | MirDrift | B0 | B1 | B2 | B3 | B4 | B5 |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for s in &out {
        println!(
            "| {} | {:.1} | {:.1} | {:.1} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} |",
            s.name, s.states_k, s.ram_mb, s.train_sec, s.fp32_mae, s.q8_mae, s.q8_rmse, s.ext_q8_mae, s.mir_drift,
            s.bkt[0], s.bkt[1], s.bkt[2], s.bkt[3], s.bkt[4], s.bkt[5]
        );
    }
}
