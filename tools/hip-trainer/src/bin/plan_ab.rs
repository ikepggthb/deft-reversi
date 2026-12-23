use clap::{Parser, ValueEnum};
use deft_reversi_engine::{
    Board, Features, NN_WEIGHT_COUNT, PATTERN_WEIGHT_COUNT, PHASE_COUNT, global_inputs,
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
const BUCKETS: usize = 6;
const MAX_PAT: usize = 14;
const MAX_PAT_SQ: usize = 10;
const MAX_GLOB: usize = 11;
const SECOND: usize = 16;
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

const PLAN_B_COORDS: [&[u8]; 12] = [
    &[0, 1, 2, 3, 4, 5, 6, 7],             // 0: row0 (Card Row)
    &[8, 9, 10, 11, 12, 13, 14, 15],       // 1: row1 (Card Row)
    &[16, 17, 18, 19, 20, 21, 22, 23],     // 2: row2 (Card Row)
    &[24, 25, 26, 27, 28, 29, 30, 31],     // 3: row3 (Card Row)
    &[0, 1, 2, 3, 4, 5, 6, 7, 9, 14],      // 4: edge+2X (Card Edge)
    &[0, 1, 2, 8, 9, 10, 16, 17, 18],      // 5: corner33 (Diag Corner)
    &[16, 9, 2],                           // 6: diag3 (Diag Line)
    &[24, 17, 10, 3],                      // 7: diag4 (Diag Line)
    &[32, 25, 18, 11, 4],                  // 8: diag5 (Diag Line)
    &[40, 33, 26, 19, 12, 5],              // 9: diag6 (Diag Line)
    &[48, 41, 34, 27, 20, 13, 6],          // 10: diag7 (Diag Line)
    &[56, 49, 42, 35, 28, 21, 14, 7],      // 11: diag8 (Diag Line)
];
// 0=Card Row, 1=Card Edge, 2=Diag Line, 3=Diag Corner
const PLAN_B_SLOT: [u8; 12] = [0, 0, 0, 0, 1, 3, 2, 2, 2, 2, 2, 2];

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum ArchArg {
    A0,
    A1,
    A2,
    A3,
    A4,
    B1,
    B2,
    All,
}

impl ArchArg {
    fn ids(self) -> &'static [i32] {
        match self {
            Self::A0 => &[0],
            Self::A1 => &[1],
            Self::A2 => &[2],
            Self::A3 => &[3],
            Self::A4 => &[4],
            Self::B1 => &[5],
            Self::B2 => &[6],
            Self::All => &[0, 1, 2, 3, 4, 5, 6],
        }
    }
}

fn arch_name(id: i32) -> &'static str {
    match id {
        0 => "A0_M3Base",
        1 => "A1_M3_2Slot",
        2 => "A2_M3_11Glob",
        3 => "A3_Spatial40",
        4 => "A4_Pure48_8s",
        5 => "B1_Line46_D4",
        6 => "B2_Line46_4G",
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
struct PlanABState {
    _opaque: [u8; 0],
}

unsafe extern "C" {
    fn plan_ab_head_len(arch_id: i32) -> i32;
    fn plan_ab_emb_dim(arch_id: i32) -> i32;
    fn plan_ab_ord_stride(arch_id: i32) -> i32;
    fn plan_ab_upload_tables(
        n_patterns: i32,
        n_features: i32,
        pat_nsq: *const u8,
        pat_coords: *const u8,
        pat_offsets: *const u32,
        pat_slot: *const u8,
        pat_grp4: *const u8,
        edge_stab: *const u8,
    ) -> i32;
    fn plan_ab_verify_features(
        n: i32,
        n_glob: i32,
        n_features: i32,
        h_players: *const u64,
        h_opps: *const u64,
        h_out_pats: *mut u32,
        h_out_mob: *mut u32,
        h_out_globs: *mut f32,
    ) -> i32;
    fn plan_ab_create(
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
    ) -> *mut PlanABState;
    fn plan_ab_reset_epoch_stats(s: *mut PlanABState) -> i32;
    fn plan_ab_train_superblock(
        s: *mut PlanABState,
        num_groups: i32,
        h_groups: *const GroupMeta,
        h_records: *const RawRecord,
        total_records: u32,
        h_bucket_emb_lr: *const f32,
        h_phase_lin_lr: *const f32,
    ) -> i32;
    fn plan_ab_get_metrics(s: *mut PlanABState, h_metrics: *mut f64) -> i32;
    fn plan_ab_eval_batch(
        s: *mut PlanABState,
        phase: u32,
        n: i32,
        quant_q8: i32,
        h_records: *const RawRecord,
        h_out_preds: *mut f32,
    ) -> i32;
    fn plan_ab_extract_ord_features(
        s: *mut PlanABState,
        phase: u32,
        n: i32,
        h_records: *const RawRecord,
        h_out_feats: *mut f32,
    ) -> i32;
    fn plan_ab_apply_bias_deltas(s: *mut PlanABState, h_deltas: *const f32) -> i32;
    fn plan_ab_destroy(s: *mut PlanABState);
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

fn h_mirror_coord(coord: u8) -> u8 {
    let file = coord % 8;
    let rank = coord / 8;
    rank * 8 + (7 - file)
}

fn transform_bitboard(bb: u64, rot: usize, mirror_h: bool) -> u64 {
    let mut out = 0u64;
    let mut x = bb;
    while x != 0 {
        let sq = x.trailing_zeros() as u8;
        x &= x - 1;
        let mut t = rotate_coord(sq, rot);
        if mirror_h {
            t = h_mirror_coord(t);
        }
        out |= 1u64 << t;
    }
    out
}

const fn edge_index(p: u32, o: u32) -> usize {
    (((p | o) as usize) << 8) | (p as usize)
}

const fn edge_move(mut p: u32, mut o: u32, x: u32, by_player: bool) -> (u32, u32) {
    let (mover, other) = if by_player {
        (&mut p, &mut o)
    } else {
        (&mut o, &mut p)
    };
    *mover |= 1 << x;
    if x > 1 {
        let mut y = x - 1;
        while y > 0 && (*other & (1 << y)) != 0 {
            y -= 1;
        }
        if (*mover & (1 << y)) != 0 {
            let mut y = x - 1;
            while y > 0 && (*other & (1 << y)) != 0 {
                *other ^= 1 << y;
                *mover ^= 1 << y;
                y -= 1;
            }
        }
    }
    if x < 6 {
        let mut y = x + 1;
        while y < 8 && (*other & (1 << y)) != 0 {
            y += 1;
        }
        if y < 8 && (*mover & (1 << y)) != 0 {
            let mut y = x + 1;
            while y < 8 && (*other & (1 << y)) != 0 {
                *other ^= 1 << y;
                *mover ^= 1 << y;
                y += 1;
            }
        }
    }
    (p, o)
}

fn build_edge_stability_table() -> Vec<u8> {
    let mut table = vec![0u8; 256 * 256];
    for empties in 0..=8u32 {
        for p in 0..256u32 {
            for o in 0..256u32 {
                let empty = !(p | o) & 0xff;
                if (p & o) == 0 && empty.count_ones() == empties {
                    let mut stable = p;
                    for x in 0..8u32 {
                        if (empty & (1 << x)) != 0 {
                            let (cp, co) = edge_move(p, o, x, true);
                            stable &= table[edge_index(cp, co)] as u32;
                            let (cp, co) = edge_move(p, o, x, false);
                            stable &= table[edge_index(cp, co)] as u32;
                        }
                    }
                    table[edge_index(p, o)] = stable as u8;
                }
            }
        }
    }
    table
}

fn cpu_adj8(b: u64) -> u64 {
    const NOT_A: u64 = 0xfefe_fefe_fefe_fefe;
    const NOT_H: u64 = 0x7f7f_7f7f_7f7f_7f7f;
    let lr = ((b & NOT_H) << 1) | ((b & NOT_A) >> 1);
    let h = b | lr;
    lr | (h << 8) | (h >> 8)
}

fn cpu_stable_edge_count(p: u64, o: u64, lut: &[u8]) -> u32 {
    let extract_col = |b: u64, col: usize| -> usize {
        let mut out = 0usize;
        for r in 0..8 {
            out |= (((b >> (r * 8 + col)) & 1) as usize) << r;
        }
        out
    };
    let top_p = (p & 0xff) as usize;
    let top_o = (o & 0xff) as usize;
    let bot_p = ((p >> 56) & 0xff) as usize;
    let bot_o = ((o >> 56) & 0xff) as usize;
    let lft_p = extract_col(p, 0);
    let lft_o = extract_col(o, 0);
    let rgt_p = extract_col(p, 7);
    let rgt_o = extract_col(o, 7);

    let st_top = lut[((top_p | top_o) << 8) | top_p];
    let st_bot = lut[((bot_p | bot_o) << 8) | bot_p];
    let st_lft = lut[((lft_p | lft_o) << 8) | lft_p] & 0x7e;
    let st_rgt = lut[((rgt_p | rgt_o) << 8) | rgt_p] & 0x7e;
    st_top.count_ones() + st_bot.count_ones() + st_lft.count_ones() + st_rgt.count_ones()
}

fn cpu_globals_11(p: u64, o: u64, lut: &[u8]) -> [f32; MAX_GLOB] {
    let board = Board::from_bits(p, o).unwrap();
    let g3 = global_inputs(&board);
    let empty = !(p | o);
    let adj_e = cpu_adj8(empty);
    let my_f = (p & adj_e).count_ones();
    let op_f = (o & adj_e).count_ones();
    let my_pm = (empty & cpu_adj8(o)).count_ones();
    let op_pm = (empty & cpu_adj8(p)).count_ones();
    const CORNERS: u64 = 0x8100_0000_0000_0081;
    let my_c = (p & CORNERS).count_ones();
    let op_c = (o & CORNERS).count_ones();
    let my_se = cpu_stable_edge_count(p, o, lut);
    let op_se = cpu_stable_edge_count(o, p, lut);
    [
        f32::from(g3[0]) / 127.0,
        f32::from(g3[1]) / 127.0,
        f32::from(g3[2]) / 127.0,
        (my_f * 4).min(127) as f32 / 127.0,
        (op_f * 4).min(127) as f32 / 127.0,
        (my_pm * 4).min(127) as f32 / 127.0,
        (op_pm * 4).min(127) as f32 / 127.0,
        my_c as f32 * 0.25,
        op_c as f32 * 0.25,
        my_se as f32 / 28.0,
        op_se as f32 / 28.0,
    ]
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

fn build_plan_a_spec() -> PatternSpec {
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
    let mirror_idx: Vec<u32> = (0..raw_mir.len() as u32)
        .map(|i| i.min(raw_mir[i as usize]))
        .collect();
    let is_mir_flag = vec![0u8; mirror_idx.len()];
    PatternSpec {
        n_patterns: 14,
        n_features: 56,
        weight_count: off,
        pat_nsq,
        pat_coords,
        pat_offsets,
        pat_slot: PLAN_A_SLOT,
        pat_grp4: PLAN_A_GRP4,
        mirror_idx,
        is_mir_flag,
    }
}

fn build_plan_b_spec() -> PatternSpec {
    let mut pat_nsq = [0u8; MAX_PAT];
    let mut pat_coords = [0u8; MAX_PAT * DIRS * MAX_PAT_SQ];
    let mut pat_offsets = [0u32; MAX_PAT];
    let mut pat_slot = [0u8; MAX_PAT];
    let pat_grp4 = [0u8; MAX_PAT];
    let mut off = 0u32;
    let mut mirror_idx = Vec::new();
    let mut is_mir_flag = Vec::new();

    for p in 0..12 {
        let base = PLAN_B_COORDS[p];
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
        // Automatically derive mirror digit permutation under Horizontal Mirror H!
        // Cardinal (slot 0,1): H(rot0) == perm(rot0); Diagonal (slot 2,3): H(rot0) == perm(rot3)
        let is_card = PLAN_B_SLOT[p] <= 1;
        let target_rot = if is_card { 0 } else { 3 };
        let mut perm = vec![0usize; len];
        for i in 0..len {
            let hc = h_mirror_coord(rotate_coord(base[i], 0));
            let pos = (0..len)
                .find(|&j| rotate_coord(base[j], target_rot) == hc)
                .unwrap_or_else(|| panic!("D4 mirror perm failed for pat {p} idx {i}"));
            perm[i] = pos;
        }
        // Verify exact equivariance across all 4 rotations!
        for rot in 0..DIRS {
            let t_rot = if is_card { (4 - rot) & 3 } else { 3 - rot };
            for i in 0..len {
                let hc = h_mirror_coord(rotate_coord(base[i], rot));
                assert_eq!(
                    hc,
                    rotate_coord(base[perm[i]], t_rot),
                    "D4 check failed pat={p} rot={rot} i={i}"
                );
            }
        }
        // Build canonical mirror index & flag (0: raw < mir, 1: raw > mir, 2: raw == mir)
        let mut pow3 = vec![1usize; len];
        for i in (0..len - 1).rev() {
            pow3[i] = pow3[i + 1] * 3;
        }
        for s in 0..sz {
            let mut digits = vec![0usize; len];
            let mut tmp = s;
            for i in (0..len).rev() {
                digits[i] = tmp % 3;
                tmp /= 3;
            }
            let mut ms = 0usize;
            for i in 0..len {
                ms = ms * 3 + digits[perm[i]];
            }
            if s == ms {
                mirror_idx.push(off + s as u32);
                is_mir_flag.push(2u8);
            } else if s < ms {
                mirror_idx.push(off + s as u32);
                is_mir_flag.push(0u8);
            } else {
                mirror_idx.push(off + ms as u32);
                is_mir_flag.push(1u8);
            }
        }
        off += sz as u32;
    }
    assert_eq!(off, 114_804);
    PatternSpec {
        n_patterns: 12,
        n_features: 48,
        weight_count: off,
        pat_nsq,
        pat_coords,
        pat_offsets,
        pat_slot,
        pat_grp4,
        mirror_idx,
        is_mir_flag,
    }
}

fn upload_spec(spec: &PatternSpec, edge_stab: &[u8]) {
    let rc = unsafe {
        plan_ab_upload_tables(
            spec.n_patterns as i32,
            spec.n_features as i32,
            spec.pat_nsq.as_ptr(),
            spec.pat_coords.as_ptr(),
            spec.pat_offsets.as_ptr(),
            spec.pat_slot.as_ptr(),
            spec.pat_grp4.as_ptr(),
            edge_stab.as_ptr(),
        )
    };
    assert_eq!(rc, 0, "plan_ab_upload_tables failed");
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

fn enforce_d4_head_host(arch_id: i32, h: &mut [f32]) {
    let n_glob = 11usize;
    let n_b1 = 96usize;
    let main_pw = 24usize;
    let n_c4 = 2usize;
    let local_in = if arch_id == 6 { 48usize } else { 0usize };
    let off_w2_c4 = n_glob * n_b1 + n_b1;
    let off_w2_loc = off_w2_c4 + n_c4 * 4 * main_pw * SECOND;
    let off_b2 = off_w2_loc + local_in * SECOND;
    let off_out = off_b2 + SECOND;

    for i in (0..off_w2_c4).step_by(2) {
        let avg = 0.5 * (h[i] + h[i + 1]);
        h[i] = avg;
        h[i + 1] = avg;
    }
    let w2_per_blk = 4 * main_pw * SECOND;
    for blk in 0..n_c4 {
        for d in 0..4 {
            let md = if blk == 0 { (4 - d) & 3 } else { 3 - d };
            for s in 0..main_pw {
                for j in 0..SECOND {
                    let idx = blk * w2_per_blk + (d * main_pw + s) * SECOND + j;
                    let midx = blk * w2_per_blk + (md * main_pw + (s ^ 1)) * SECOND + (j ^ 1);
                    if idx < midx {
                        let avg = 0.5 * (h[off_w2_c4 + idx] + h[off_w2_c4 + midx]);
                        h[off_w2_c4 + idx] = avg;
                        h[off_w2_c4 + midx] = avg;
                    }
                }
            }
        }
    }
    for s in 0..local_in {
        for j in 0..SECOND {
            let idx = s * SECOND + j;
            let midx = (s ^ 1) * SECOND + (j ^ 1);
            if idx < midx {
                let avg = 0.5 * (h[off_w2_loc + idx] + h[off_w2_loc + midx]);
                h[off_w2_loc + idx] = avg;
                h[off_w2_loc + midx] = avg;
            }
        }
    }
    for j in (0..SECOND).step_by(2) {
        let ab = 0.5 * (h[off_b2 + j] + h[off_b2 + j + 1]);
        h[off_b2 + j] = ab;
        h[off_b2 + j + 1] = ab;
        let ao = 0.5 * (h[off_out + j] + h[off_out + j + 1]);
        h[off_out + j] = ao;
        h[off_out + j + 1] = ao;
    }
}

fn init_weights(
    arch_id: i32,
    weight_count: u32,
    seed: u64,
) -> (Vec<f32>, Vec<f32>) {
    let head_len = unsafe { plan_ab_head_len(arch_id) } as usize;
    let emb_dim = unsafe { plan_ab_emb_dim(arch_id) } as usize;
    let mut rng = StdRng::seed_from_u64(seed);

    let n_glob = if arch_id <= 1 { 3usize } else { 11usize };
    let n_b1 = if arch_id == 3 {
        64usize
    } else if arch_id >= 5 {
        96usize
    } else if arch_id == 4 {
        48usize
    } else {
        32usize
    };
    let main_pw = if arch_id >= 4 { 24usize } else { 16usize };
    let n_c4 = if arch_id >= 5 { 2usize } else { 1usize };
    let local_in = match arch_id {
        0 | 2 | 5 => 0usize,
        1 => 16,
        3 => 32,
        4 => 24,
        6 => 48,
        _ => unreachable!(),
    };
    let skip_dim = if arch_id >= 4 { SKIP_DIM } else { 0usize };
    let off_b1 = n_glob * n_b1;
    let off_w2 = off_b1 + n_b1;
    let off_b2 = off_w2 + (n_c4 * 4 * main_pw + local_in) * SECOND;
    let off_out = off_b2 + SECOND;
    let off_skip = off_out + SECOND;
    let off_bias = off_skip + skip_dim;
    assert_eq!(off_bias + 1, head_len);

    let mut base_head = vec![0.0f32; head_len];
    let b1_bound = 0.5 * (6.0 / (n_glob + n_b1) as f32).sqrt();
    for x in &mut base_head[..off_b1] {
        *x = rng.gen_range(-b1_bound..b1_bound);
    }
    base_head[off_b1..off_w2].fill(0.35);
    let w2_fan_in = n_c4 * 4 * main_pw + local_in;
    let b2_bound = (6.0 / (w2_fan_in + SECOND) as f32).sqrt();
    for x in &mut base_head[off_w2..off_b2] {
        *x = rng.gen_range(-b2_bound..b2_bound);
    }
    for x in &mut base_head[off_out..off_skip] {
        *x = rng.gen_range(-0.25..0.25);
    }
    for x in &mut base_head[off_skip..off_bias] {
        *x = rng.gen_range(-0.25..0.25);
    }
    if arch_id >= 5 {
        enforce_d4_head_host(arch_id, &mut base_head);
    }

    let mut heads = Vec::with_capacity(PHASE_COUNT * head_len);
    for _ in 0..PHASE_COUNT {
        heads.extend_from_slice(&base_head);
    }
    let emb_states = BUCKETS * weight_count as usize;
    let mut emb = vec![0.0f32; emb_states * emb_dim];
    for x in &mut emb {
        *x = rng.gen_range(-0.02..0.02);
    }
    (emb, heads)
}

fn verify_all(data: &Path, spec_a: &PatternSpec, spec_b: &PatternSpec, edge_stab: &[u8]) {
    let mut players = Vec::new();
    let mut opps = Vec::new();
    let mut buf = Vec::new();
    for s in [14u8, 24, 34, 44, 54, 62] {
        let p = rd_path(data, s, "train");
        if !p.exists() {
            continue;
        }
        let mut f = File::open(&p).unwrap();
        let n = rd_count(&p).min(400) as usize;
        let recs = rd_read_slice(&mut f, 0, n, &mut buf);
        for r in recs {
            players.push(r.player);
            opps.push(r.opponent);
        }
    }
    let n = players.len();
    // 1. Verify Plan A features & all 11 globals against CPU
    upload_spec(spec_a, edge_stab);
    let mut gpu_pats = vec![0u32; n * 56];
    let mut gpu_mob = vec![0u32; n];
    let mut gpu_globs = vec![0.0f32; n * MAX_GLOB];
    assert_eq!(
        unsafe {
            plan_ab_verify_features(
                n as i32,
                MAX_GLOB as i32,
                56,
                players.as_ptr(),
                opps.as_ptr(),
                gpu_pats.as_mut_ptr(),
                gpu_mob.as_mut_ptr(),
                gpu_globs.as_mut_ptr(),
            )
        },
        0
    );
    for i in 0..n {
        let board = Board::from_bits(players[i], opps[i]).unwrap();
        let feat = Features::of(&board);
        assert_eq!(&gpu_pats[i * 56..(i + 1) * 56], &feat.patterns[..]);
        assert_eq!(gpu_mob[i] as usize, feat.mobility);
        let cg = cpu_globals_11(players[i], opps[i], edge_stab);
        for k in 0..MAX_GLOB {
            assert!(
                (gpu_globs[i * MAX_GLOB + k] - cg[k]).abs() < 1e-6,
                "global {k} mismatch at board {i}: gpu={} cpu={}",
                gpu_globs[i * MAX_GLOB + k],
                cg[k]
            );
        }
    }
    eprintln!("VERIFY [1/3] OK: Plan A 14-pat + 11 globals matched CPU bit-exactly on {n} boards!");

    // 2. Verify exact D4 8-symmetry invariance on B1 (5) and B2 (6) in both FP32 & Q8!
    upload_spec(spec_b, edge_stab);
    let test_n = 100.min(n);
    let mut sym_recs = Vec::with_capacity(test_n * 8);
    for i in 0..test_n {
        for &mh in &[false, true] {
            for rot in 0..4 {
                sym_recs.push(RawRecord {
                    player: transform_bitboard(players[i], rot, mh),
                    opponent: transform_bitboard(opps[i], rot, mh),
                    value: 0,
                    pad: [0; 7],
                });
            }
        }
    }
    for &aid in &[5i32, 6] {
        let (emb, heads) = init_weights(aid, spec_b.weight_count, 42 + aid as u64);
        let init_bias = [0.0f32; PHASE_COUNT];
        let st = unsafe {
            plan_ab_create(
                aid,
                spec_b.weight_count,
                1024,
                256,
                0.08,
                0.002,
                0.0001,
                8.0,
                spec_b.mirror_idx.as_ptr(),
                spec_b.is_mir_flag.as_ptr(),
                emb.as_ptr(),
                heads.as_ptr(),
                init_bias.as_ptr(),
            )
        };
        assert!(!st.is_null());
        for &q8 in &[0i32, 1] {
            let mut preds = vec![0.0f32; sym_recs.len()];
            assert_eq!(
                unsafe {
                    plan_ab_eval_batch(st, 30, sym_recs.len() as i32, q8, sym_recs.as_ptr(), preds.as_mut_ptr())
                },
                0
            );
            let mut max_diff = 0.0f32;
            for i in 0..test_n {
                let p0 = preds[i * 8];
                for s in 1..8 {
                    max_diff = max_diff.max((preds[i * 8 + s] - p0).abs());
                }
            }
            assert!(
                max_diff < 1e-4,
                "{} D4 invariance failed (q8={q8}): max_diff={max_diff}",
                arch_name(aid)
            );
            eprintln!(
                "VERIFY [2/3] OK: {} exact D4 8-sym (q8={q8}) max_diff = {:.2e} across {test_n}x8 boards!",
                arch_name(aid),
                max_diff
            );
        }
        unsafe { plan_ab_destroy(st) };
    }

    // 3. Smoke-test forward+backward training (loss decreases) on ALL 7 architectures!
    let p30 = rd_path(data, 34, "train");
    let mut f30 = File::open(&p30).unwrap();
    let sample = rd_read_slice(&mut f30, 0, 2048, &mut buf);
    for aid in 0..7i32 {
        let spec = if aid >= 5 { spec_b } else { spec_a };
        upload_spec(spec, edge_stab);
        let (emb, heads) = init_weights(aid, spec.weight_count, 7);
        let init_bias = [0.0f32; PHASE_COUNT];
        let st = unsafe {
            plan_ab_create(
                aid,
                spec.weight_count,
                2048,
                256,
                0.08,
                0.002,
                0.0001,
                8.0,
                spec.mirror_idx.as_ptr(),
                spec.is_mir_flag.as_ptr(),
                emb.as_ptr(),
                heads.as_ptr(),
                init_bias.as_ptr(),
            )
        };
        assert!(!st.is_null());
        let mut p_before = vec![0.0f32; sample.len()];
        assert_eq!(
            unsafe { plan_ab_eval_batch(st, 30, sample.len() as i32, 0, sample.as_ptr(), p_before.as_mut_ptr()) },
            0
        );
        let mae0: f64 = p_before
            .iter()
            .zip(&sample)
            .map(|(&pr, r)| (f64::from(pr) - f64::from(r.value)).abs())
            .sum::<f64>()
            / sample.len() as f64;

        let gm = GroupMeta {
            phase: 30,
            count: sample.len() as u32,
            offset: 0,
            emb_lr: 0.0015,
            dense_lr: 0.005,
            lin_lr: 0.3,
        };
        let b_lr = [0.0015f32; BUCKETS];
        let p_lr = [0.3f32; PHASE_COUNT];
        for _ in 0..4 {
            assert_eq!(
                unsafe {
                    plan_ab_train_superblock(
                        st,
                        1,
                        &gm,
                        sample.as_ptr(),
                        sample.len() as u32,
                        b_lr.as_ptr(),
                        p_lr.as_ptr(),
                    )
                },
                0
            );
        }
        let mut p_after = vec![0.0f32; sample.len()];
        assert_eq!(
            unsafe { plan_ab_eval_batch(st, 30, sample.len() as i32, 0, sample.as_ptr(), p_after.as_mut_ptr()) },
            0
        );
        let mae1: f64 = p_after
            .iter()
            .zip(&sample)
            .map(|(&pr, r)| (f64::from(pr) - f64::from(r.value)).abs())
            .sum::<f64>()
            / sample.len() as f64;
        assert!(
            mae1.is_finite() && mae1 < mae0,
            "{} smoke train failed: mae0={mae0:.3} -> mae1={mae1:.3}",
            arch_name(aid)
        );
        // Also verify B1/B2 STILL hold exact D4 invariance AFTER gradient updates!
        if aid >= 5 {
            let mut preds = vec![0.0f32; sym_recs.len()];
            assert_eq!(
                unsafe {
                    plan_ab_eval_batch(st, 30, sym_recs.len() as i32, 0, sym_recs.as_ptr(), preds.as_mut_ptr())
                },
                0
            );
            let mut max_diff = 0.0f32;
            for i in 0..test_n {
                let p0 = preds[i * 8];
                for s in 1..8 {
                    max_diff = max_diff.max((preds[i * 8 + s] - p0).abs());
                }
            }
            assert!(
                max_diff < 1e-4,
                "{} post-train D4 invariance broken: max_diff={max_diff}",
                arch_name(aid)
            );
            eprintln!(
                "VERIFY [3/3] OK: {:13} smoke MAE {:.3} -> {:.3} (post-train D4 max_diff={:.2e})",
                arch_name(aid),
                mae0,
                mae1,
                max_diff
            );
        } else {
            eprintln!(
                "VERIFY [3/3] OK: {:13} smoke MAE {:.3} -> {:.3}",
                arch_name(aid),
                mae0,
                mae1
            );
        }
        unsafe { plan_ab_destroy(st) };
    }
}

// Simple Cholesky / Gauss-Jordan Ridge regression solver: (X^T X + lambda*I) w = X^T y (last col = bias, unregularized)
fn fit_ridge(x_rows: &[Vec<f64>], y: &[f64], lambda: f64) -> Vec<f64> {
    let n = x_rows.len();
    let d = x_rows[0].len() + 1; // +1 for bias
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
        for j in 0..i {
            a[i][j] = a[j][i];
        }
        if i + 1 < d {
            a[i][i] += lambda;
        } else {
            a[i][i] += 1e-9;
        }
    }
    // Gauss-Jordan elimination with partial pivoting
    for col in 0..d {
        let mut piv = col;
        let mut max_v = a[col][col].abs();
        for r in (col + 1)..d {
            if a[r][col].abs() > max_v {
                max_v = a[r][col].abs();
                piv = r;
            }
        }
        a.swap(col, piv);
        let diag = a[col][col];
        if diag.abs() < 1e-12 {
            continue;
        }
        for j in col..=d {
            a[col][j] /= diag;
        }
        for r in 0..d {
            if r == col {
                continue;
            }
            let f = a[r][col];
            if f != 0.0 {
                for j in col..=d {
                    a[r][j] -= f * a[col][j];
                }
            }
        }
    }
    (0..d).map(|i| a[i][d]).collect()
}

fn eval_ridge(w: &[f64], x_rows: &[Vec<f64>], y: &[f64]) -> (f64, f64) {
    let n = x_rows.len() as f64;
    let d = w.len() - 1;
    let mut abs_sum = 0.0f64;
    let mut sx = 0.0f64;
    let mut sy = 0.0f64;
    let mut sxx = 0.0f64;
    let mut syy = 0.0f64;
    let mut sxy = 0.0f64;
    for (xr, &yr) in x_rows.iter().zip(y) {
        let mut pr = w[d];
        for i in 0..d {
            pr += w[i] * xr[i];
        }
        abs_sum += (pr - yr).abs();
        sx += pr;
        sy += yr;
        sxx += pr * pr;
        syy += yr * yr;
        sxy += pr * yr;
    }
    let mae = abs_sum / n;
    let cov = sxy - sx * sy / n;
    let vx = (sxx - sx * sx / n).max(1e-12);
    let vy = (syy - sy * sy / n).max(1e-12);
    (mae, cov / (vx * vy).sqrt())
}

struct ArchSummary {
    name: &'static str,
    train_sec: f64,
    iter2_fp32_mae: f64,
    iter2_q8_mae: f64,
    iter2_q8_rmse: f64,
    bkt_q8_mae: [f64; BUCKETS],
    ext_q8_mae: f64,
    mirror_drift_q8: f64,
    ord1_mae: f64,
    ord2_mae: f64,
    ord3_mae: f64,
    e14_full_mae: f64,
}

fn eval_dataset_dir(
    st: *mut PlanABState,
    dir: &Path,
    split: &str,
    s_lo: u8,
    s_hi: u8,
    quant_q8: i32,
) -> (f64, f64, [f64; BUCKETS]) {
    let mut total_abs = 0.0f64;
    let mut total_sq = 0.0f64;
    let mut total_n = 0u64;
    let mut b_abs = [0.0f64; BUCKETS];
    let mut b_n = [0u64; BUCKETS];
    let mut buf = Vec::new();
    const CHUNK: usize = 65536;
    let mut preds = vec![0.0f32; CHUNK];

    for s in s_lo..=s_hi {
        let path = rd_path(dir, s, split);
        if !path.exists() {
            continue;
        }
        let p = (s - 4) as usize;
        let b = (p / 10).min(BUCKETS - 1);
        let n = rd_count(&path);
        let mut f = File::open(&path).unwrap();
        let mut pos = 0u64;
        while pos < n {
            let take = CHUNK.min((n - pos) as usize);
            let recs = rd_read_slice(&mut f, pos, take, &mut buf);
            assert_eq!(
                unsafe {
                    plan_ab_eval_batch(st, p as u32, take as i32, quant_q8, recs.as_ptr(), preds.as_mut_ptr())
                },
                0
            );
            for i in 0..take {
                let err = f64::from(preds[i]) - f64::from(recs[i].value);
                let ae = err.abs();
                total_abs += ae;
                total_sq += err * err;
                b_abs[b] += ae;
            }
            total_n += take as u64;
            b_n[b] += take as u64;
            pos += take as u64;
        }
    }
    let mut b_mae = [0.0f64; BUCKETS];
    for b in 0..BUCKETS {
        if b_n[b] > 0 {
            b_mae[b] = b_abs[b] / b_n[b] as f64;
        }
    }
    (
        total_abs / total_n.max(1) as f64,
        (total_sq / total_n.max(1) as f64).sqrt(),
        b_mae,
    )
}

fn run_one_arch(
    arch_id: i32,
    args: &Args,
    spec: &PatternSpec,
    edge_stab: &[u8],
) -> ArchSummary {
    let name = arch_name(arch_id);
    eprintln!("\n==================== START {name} (arch_id={arch_id}) ====================");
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
        if !path.exists() {
            continue;
        }
        let n = rd_count(&path).min(args.limit);
        if n == 0 {
            continue;
        }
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
            } else {
                0
            } as u64;
            let take = per_chunk.min((n - start) as usize);
            let slice = rd_read_slice(&mut f, start, take, &mut tmp_buf);
            for r in slice {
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

    let (init_emb, init_heads) = init_weights(arch_id, spec.weight_count, args.seed);
    let st = unsafe {
        plan_ab_create(
            arch_id,
            spec.weight_count,
            args.block_records as u32,
            args.batch as u32,
            args.emb_decay,
            args.decay,
            args.l2,
            args.huber_delta,
            spec.mirror_idx.as_ptr(),
            spec.is_mir_flag.as_ptr(),
            init_emb.as_ptr(),
            init_heads.as_ptr(),
            init_bias.as_ptr(),
        )
    };
    assert!(!st.is_null(), "plan_ab_create failed for {name}");
    drop(init_emb);
    drop(init_heads);

    let blocks_per_epoch: usize = files
        .iter()
        .map(|(_, _, n)| (*n as usize).div_ceil(args.block_records))
        .sum();
    let mut super_records: Vec<RawRecord> = Vec::with_capacity(max_groups * args.block_records);
    let mut super_groups: Vec<GroupMeta> = Vec::with_capacity(max_groups);

    let train_t0 = Instant::now();
    for ep in 0..args.epochs {
        let ep_t0 = Instant::now();
        assert_eq!(unsafe { plan_ab_reset_epoch_stats(st) }, 0);
        let mut random = StdRng::seed_from_u64(args.seed.wrapping_add(u64::from(ep)));

        let mut schedule: Vec<(f64, usize, u64)> = Vec::with_capacity(blocks_per_epoch);
        for (index, (_, _, n)) in files.iter().enumerate() {
            let mut b: Vec<u64> = (0..*n).step_by(args.block_records).collect();
            b.shuffle(&mut random);
            let k = b.len() as f64;
            for (j, start) in b.into_iter().enumerate() {
                let pos = (j as f64 + random.r#gen::<f64>()) / k;
                schedule.push((pos, index, start));
            }
        }
        schedule.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let active_blocks = schedule.len().max(1) as f64;

        let distinct_buckets = max_groups <= BUCKETS;
        let mut cursor = 0usize;
        let mut pending: Vec<(usize, u64)> = Vec::new();
        let mut block_done = 0usize;

        while cursor < schedule.len() || !pending.is_empty() {
            super_records.clear();
            super_groups.clear();
            let mut used_phase = [false; PHASE_COUNT];
            let mut used_bucket = [false; BUCKETS];
            let mut bucket_emb_lr = [0.0f32; BUCKETS];
            let mut phase_lin_lr = [0.0f32; PHASE_COUNT];

            let mut next_pending = Vec::new();
            let mut try_add = |index: usize, start: u64| -> bool {
                let s = files[index].0;
                let p = (s - 4) as usize;
                let b = (p / 10).min(BUCKETS - 1);
                if super_groups.len() >= max_groups
                    || used_phase[p]
                    || (distinct_buckets && used_bucket[b])
                {
                    return false;
                }
                used_phase[p] = true;
                used_bucket[b] = true;

                let progress = (f64::from(ep) + (block_done as f64) / active_blocks)
                    / f64::from(args.epochs).max(1.0);
                let lr_scale = cosine_scale(progress, args.min_lr_ratio);
                block_done += 1;

                let emb_lr = args.embedding_lr * lr_scale;
                let dense_lr = args.dense_lr * lr_scale;
                let lin_lr = args.linear_lr * lr_scale;
                bucket_emb_lr[b] = emb_lr;
                phase_lin_lr[p] = lin_lr;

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
                plan_ab_train_superblock(
                    st,
                    super_groups.len() as i32,
                    super_groups.as_ptr(),
                    super_records.as_ptr(),
                    super_records.len() as u32,
                    bucket_emb_lr.as_ptr(),
                    phase_lin_lr.as_ptr(),
                )
            };
            assert_eq!(rc, 0, "plan_ab_train_superblock failed");
        }

        let mut metrics = [0.0f64; 3];
        assert_eq!(unsafe { plan_ab_get_metrics(st, metrics.as_mut_ptr()) }, 0);
        let dt = ep_t0.elapsed().as_secs_f64();
        let samples = metrics[2];
        eprintln!(
            "  [{name}] ep {}/{} samples={:.0} train_MAE={:.4} loss={:.4} ({:.1}s, {:.2}M/s)",
            ep + 1,
            args.epochs,
            samples,
            metrics[0] / samples.max(1.0),
            metrics[1] / samples.max(1.0),
            dt,
            samples / dt / 1e6
        );
    }
    let train_sec = train_t0.elapsed().as_secs_f64();

    // Per-phase Q8 bias zero-centering on evenly strided training samples
    if args.bias_cal_samples > 0 {
        let mut deltas = [0.0f32; PHASE_COUNT];
        for &p in &trained {
            let recs = &cal_samples[p];
            if recs.is_empty() {
                continue;
            }
            let mut preds = vec![0.0f32; recs.len()];
            assert_eq!(
                unsafe { plan_ab_eval_batch(st, p as u32, recs.len() as i32, 1, recs.as_ptr(), preds.as_mut_ptr()) },
                0
            );
            let mean_err: f64 = preds
                .iter()
                .zip(recs)
                .map(|(&pr, r)| f64::from(pr) - f64::from(r.value))
                .sum::<f64>()
                / recs.len() as f64;
            deltas[p] = mean_err as f32;
        }
        assert_eq!(unsafe { plan_ab_apply_bias_deltas(st, deltas.as_ptr()) }, 0);
    }

    // Evaluate Iter 2 test.rd (FP32 and Q8)
    let (iter2_fp32_mae, _, _) = eval_dataset_dir(st, &args.data, "test", s_lo, s_hi, 0);
    let (iter2_q8_mae, iter2_q8_rmse, bkt_q8_mae) = eval_dataset_dir(st, &args.data, "test", s_lo, s_hi, 1);

    // Evaluate external Egaroucid test.rd (stones 14..=59) if provided
    let ext_q8_mae = if let Some(ext_dir) = &args.ext_data {
        eval_dataset_dir(st, ext_dir, "test", 14, 59, 1).0
    } else {
        0.0
    };

    // Measure mirror drift |V(s) - V(H(s))| on 5,000 test boards (1000 each across phases 10,20,30,40,50)
    let mut drift_sum = 0.0f64;
    let mut drift_cnt = 0usize;
    for s in [16u8, 26, 36, 46, 56] {
        let path = rd_path(&args.data, s, "test");
        if !path.exists() {
            continue;
        }
        let mut f = File::open(&path).unwrap();
        let take = 1000.min(rd_count(&path) as usize);
        let recs = rd_read_slice(&mut f, 0, take, &mut tmp_buf);
        let mir_recs: Vec<RawRecord> = recs
            .iter()
            .map(|r| RawRecord {
                player: transform_bitboard(r.player, 0, true),
                opponent: transform_bitboard(r.opponent, 0, true),
                value: r.value,
                pad: [0; 7],
            })
            .collect();
        let mut p1 = vec![0.0f32; take];
        let mut p2 = vec![0.0f32; take];
        assert_eq!(unsafe { plan_ab_eval_batch(st, (s - 4) as u32, take as i32, 1, recs.as_ptr(), p1.as_mut_ptr()) }, 0);
        assert_eq!(unsafe { plan_ab_eval_batch(st, (s - 4) as u32, take as i32, 1, mir_recs.as_ptr(), p2.as_mut_ptr()) }, 0);
        for i in 0..take {
            drift_sum += f64::from((p1[i] - p2[i]).abs());
            drift_cnt += 1;
        }
    }
    let mirror_drift_q8 = drift_sum / drift_cnt.max(1) as f64;

    // Endgame lightweight ordering benchmark at empties == 14 (stones == 50, phase == 46)
    let e14_phase = 46u32;
    let tr_p = rd_path(&args.data, 50, "train");
    let te_p = rd_path(&args.data, 50, "test");
    let mut f_tr = File::open(&tr_p).unwrap();
    let mut f_te = File::open(&te_p).unwrap();
    let n_tr = 20_000.min(rd_count(&tr_p) as usize);
    let n_te = 20_000.min(rd_count(&te_p) as usize);
    let tr_recs = rd_read_slice(&mut f_tr, 0, n_tr, &mut tmp_buf);
    let te_recs = rd_read_slice(&mut f_te, 0, n_te, &mut tmp_buf);
    let stride = unsafe { plan_ab_ord_stride(arch_id) } as usize;
    let emb_dim = unsafe { plan_ab_emb_dim(arch_id) } as usize;
    let mut tr_feats = vec![0.0f32; n_tr * stride];
    let mut te_feats = vec![0.0f32; n_te * stride];
    assert_eq!(unsafe { plan_ab_extract_ord_features(st, e14_phase, n_tr as i32, tr_recs.as_ptr(), tr_feats.as_mut_ptr()) }, 0);
    assert_eq!(unsafe { plan_ab_extract_ord_features(st, e14_phase, n_te as i32, te_recs.as_ptr(), te_feats.as_mut_ptr()) }, 0);

    let mut te_full_preds = vec![0.0f32; n_te];
    assert_eq!(unsafe { plan_ab_eval_batch(st, e14_phase, n_te as i32, 1, te_recs.as_ptr(), te_full_preds.as_mut_ptr()) }, 0);
    let e14_full_mae = te_full_preds
        .iter()
        .zip(&te_recs)
        .map(|(&pr, r)| (f64::from(pr) - f64::from(r.value)).abs())
        .sum::<f64>()
        / n_te as f64;

    let y_tr: Vec<f64> = tr_recs.iter().map(|r| f64::from(r.value)).collect();
    let y_te: Vec<f64> = te_recs.iter().map(|r| f64::from(r.value)).collect();
    let glob_off = stride - MAX_GLOB;
    let pw_off = 1 + emb_dim;
    let skip_start = if arch_id >= 4 { 1 + emb_dim - SKIP_DIM } else { 1 };
    let skip_end = if arch_id >= 4 { 1 + emb_dim } else { 1 };

    let build_rows = |flat: &[f32], n: usize, mode: usize| -> Vec<Vec<f64>> {
        (0..n)
            .map(|i| {
                let row = &flat[i * stride..(i + 1) * stride];
                let mut v = Vec::new();
                v.push(f64::from(row[0])); // lin_pred (A0..A3) or mob+bias (A4/B1/B2)
                match mode {
                    1 => {
                        // Ord-1: 8d skip (for pure NNUE) + globals
                        for &x in &row[skip_start..skip_end] {
                            v.push(f64::from(x));
                        }
                    }
                    2 => {
                        // Ord-2: ALL emb_dim channels + globals
                        for &x in &row[1..1 + emb_dim] {
                            v.push(f64::from(x));
                        }
                    }
                    3 => {
                        // Ord-3: skip (if any) + ALL Pairwise Q8 sums + globals (skipping W2!)
                        for &x in &row[skip_start..skip_end] {
                            v.push(f64::from(x));
                        }
                        for &x in &row[pw_off..glob_off] {
                            v.push(f64::from(x));
                        }
                    }
                    _ => unreachable!(),
                }
                for &x in &row[glob_off..stride] {
                    v.push(f64::from(x));
                }
                v
            })
            .collect()
    };

    let (ord1_mae, ord1_r) = {
        let xtr = build_rows(&tr_feats, n_tr, 1);
        let xte = build_rows(&te_feats, n_te, 1);
        let w = fit_ridge(&xtr, &y_tr, 10.0);
        eval_ridge(&w, &xte, &y_te)
    };
    let (ord2_mae, ord2_r) = {
        let xtr = build_rows(&tr_feats, n_tr, 2);
        let xte = build_rows(&te_feats, n_te, 2);
        let w = fit_ridge(&xtr, &y_tr, 10.0);
        eval_ridge(&w, &xte, &y_te)
    };
    let (ord3_mae, ord3_r) = {
        let xtr = build_rows(&tr_feats, n_tr, 3);
        let xte = build_rows(&te_feats, n_te, 3);
        let w = fit_ridge(&xtr, &y_tr, 10.0);
        eval_ridge(&w, &xte, &y_te)
    };

    eprintln!(
        "RESULT [{name}]: Iter2 FP32={iter2_fp32_mae:.4} Q8={iter2_q8_mae:.4} (RMSE {iter2_q8_rmse:.4}) | ExtQ8={ext_q8_mae:.4} | MirDrift={mirror_drift_q8:.4}"
    );
    eprintln!(
        "  Buckets Q8: B0={:.4} B1={:.4} B2={:.4} B3={:.4} B4={:.4} B5={:.4}",
        bkt_q8_mae[0], bkt_q8_mae[1], bkt_q8_mae[2], bkt_q8_mae[3], bkt_q8_mae[4], bkt_q8_mae[5]
    );
    eprintln!(
        "  Endgame e14 (phase 46): Ord1={ord1_mae:.3}(r={ord1_r:.4}) Ord2={ord2_mae:.3}(r={ord2_r:.4}) Ord3={ord3_mae:.3}(r={ord3_r:.4}) Full={e14_full_mae:.3}"
    );

    unsafe { plan_ab_destroy(st) };
    ArchSummary {
        name,
        train_sec,
        iter2_fp32_mae,
        iter2_q8_mae,
        iter2_q8_rmse,
        bkt_q8_mae,
        ext_q8_mae,
        mirror_drift_q8,
        ord1_mae,
        ord2_mae,
        ord3_mae,
        e14_full_mae,
    }
}

fn main() {
    let args = Args::parse();
    let edge_stab = build_edge_stability_table();
    let spec_a = build_plan_a_spec();
    let spec_b = build_plan_b_spec();

    verify_all(&args.data, &spec_a, &spec_b, &edge_stab);
    if args.verify_only {
        return;
    }

    let mut summaries = Vec::new();
    for &aid in args.arch.ids() {
        let spec = if aid >= 5 { &spec_b } else { &spec_a };
        summaries.push(run_one_arch(aid, &args, spec, &edge_stab));
    }

    println!("\n| Arch | Time(s) | Iter2 FP32 | Iter2 Q8 | RMSE | Ext Q8 | MirDrift | B0 | B1 | B2 | B3 | B4 | B5 | Ord1 | Ord2 | Ord3 | e14Full |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for s in &summaries {
        println!(
            "| {} | {:.1} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} |",
            s.name,
            s.train_sec,
            s.iter2_fp32_mae,
            s.iter2_q8_mae,
            s.iter2_q8_rmse,
            s.ext_q8_mae,
            s.mirror_drift_q8,
            s.bkt_q8_mae[0],
            s.bkt_q8_mae[1],
            s.bkt_q8_mae[2],
            s.bkt_q8_mae[3],
            s.bkt_q8_mae[4],
            s.bkt_q8_mae[5],
            s.ord1_mae,
            s.ord2_mae,
            s.ord3_mae,
            s.e14_full_mae
        );
    }
}
