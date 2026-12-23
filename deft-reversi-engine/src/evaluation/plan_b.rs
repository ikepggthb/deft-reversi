#![allow(unsafe_op_in_unsafe_fn, clippy::needless_range_loop)]
//! Plan B Final (`OPB5` = `B5_W16_3BFiLM`): `Line46+`（206,658 状態・46 特徴）・3 バケット＋Phase FiLM・
//! 64B/状態（56d main + 8d スキップ）・構造的完全 D4 対称（鏡像ブレ 0.000）・行×列＆辺×隅直接交差・W2 (`336 -> 16`)。
//!
//! - 総メモリ: 3 バケット × 206,658 状態 × 64B = **37.8 MiB**（1 バケット `12.6 MiB` → 30 MiB L3 キャッシュ完全常駐）。
//! - 真の遅延差分更新（Thread-Local 16 スロット同手番兄弟／祖父母キャッシュ）: 変化特徴数 `<= 22` で差分更新、
//!   それ以外は全取得へ自動切替し、全取得と 100% ビット完全一致を保証。
//! - 推論カーネル: 4 方向重み共有 `AVX-VNNI` (`vpdpbusd`) / 飽和回避 `AVX2` / スカラー完全一致。

use super::{
    HugeSlice, PHASE_COUNT,
    globals11::{EndgameOrderingHead, GLOBALS11_COUNT, compute_globals11_q10},
};
use crate::Board;
use std::{
    cell::RefCell,
    io::{self, Read, Write},
    sync::Arc,
};

pub const PB_TAG: &[u8; 4] = b"OPB5";
pub const PB_BUCKETS: usize = 3;
pub const PB_PATTERNS: usize = 12;
pub const PB_FEATURES: usize = 48; // 12 pats x 4 rots (pat 11 diag8 has 2 unique lines for skip)
pub const PB_STATES: usize = 206_658;
pub const PB_EMB_DIM: usize = 64;
pub const PB_MAIN_DIM: usize = 56;
pub const PB_SKIP_DIM: usize = 8;
pub const PB_PW: usize = 28;
pub const PB_LOCAL_IN: usize = 112; // 28 Dc + 28 Dd + 28 RowxCol + 28 EdgexCorner
pub const PB_W2_IN: usize = 2 * 4 * PB_PW + PB_LOCAL_IN; // 336
pub const PB_SECOND: usize = 16;
pub const PB_B1_TOTAL: usize = 112; // 56 Card + 56 Diag

pub const PB_OFF_W1_GLOB: usize = 0;
pub const PB_OFF_B1: usize = GLOBALS11_COUNT * PB_B1_TOTAL; // 1232
pub const PB_OFF_GAMMA: usize = PB_OFF_B1 + PB_B1_TOTAL; // 1344
pub const PB_OFF_W2_C4: usize = PB_OFF_GAMMA + PB_B1_TOTAL; // 1456
pub const PB_OFF_W2_LOC: usize = PB_OFF_W2_C4 + 2 * 4 * PB_PW * PB_SECOND; // 5040
pub const PB_OFF_B2: usize = PB_OFF_W2_LOC + PB_LOCAL_IN * PB_SECOND; // 6832
pub const PB_OFF_OUT: usize = PB_OFF_B2 + PB_SECOND; // 6848
pub const PB_OFF_SKIP_W: usize = PB_OFF_OUT + PB_SECOND; // 6864
pub const PB_OFF_BIAS: usize = PB_OFF_SKIP_W + PB_SKIP_DIM; // 6872
pub const PB_HEAD_LEN: usize = PB_OFF_BIAS + 1; // 6873

pub const LINE46_PLUS_COORDS: [&[u8]; PB_PATTERNS] = [
    &[0, 1, 2, 3, 4, 5, 6, 7],               // 0: row0 (Card Row)
    &[8, 9, 10, 11, 12, 13, 14, 15, 0, 7],   // 1: row2+2C (Card Row)
    &[16, 17, 18, 19, 20, 21, 22, 23],       // 2: row2 (Card Row)
    &[24, 25, 26, 27, 28, 29, 30, 31],       // 3: row3 (Card Row)
    &[0, 1, 2, 3, 4, 5, 6, 7, 9, 14],        // 4: edge+2X (Card Edge)
    &[0, 1, 2, 3, 8, 9, 10, 16, 17, 24],     // 5: corner10 (Diag Corner)
    &[16, 9, 2],                             // 6: diag3 (Diag Line)
    &[24, 17, 10, 3],                        // 7: diag4 (Diag Line)
    &[32, 25, 18, 11, 4],                    // 8: diag5 (Diag Line)
    &[40, 33, 26, 19, 12, 5],                // 9: diag6 (Diag Line)
    &[48, 41, 34, 27, 20, 13, 6],            // 10: diag7 (Diag Line)
    &[56, 49, 42, 35, 28, 21, 14, 7],        // 11: diag8 (Diag Line)
];
pub const PB_SLOT: [u8; PB_PATTERNS] = [0, 0, 0, 0, 1, 3, 2, 2, 2, 2, 2, 2];

const fn rotate_sq(coord: u8, rot: usize) -> u8 {
    let f = coord % 8;
    let r = coord / 8;
    match rot {
        0 => r * 8 + f,
        1 => (7 - f) * 8 + r,
        2 => (7 - r) * 8 + (7 - f),
        3 => f * 8 + (7 - r),
        _ => 0,
    }
}

const fn h_mirror_sq(coord: u8) -> u8 {
    (coord / 8) * 8 + (7 - (coord % 8))
}

const PB_OFFSETS: [usize; PB_PATTERNS] = {
    let mut out = [0usize; PB_PATTERNS];
    let mut off = 0usize;
    let mut p = 0;
    while p < PB_PATTERNS {
        out[p] = off;
        let mut sz = 1usize;
        let mut i = 0;
        while i < LINE46_PLUS_COORDS[p].len() {
            sz *= 3;
            i += 1;
        }
        off += sz;
        p += 1;
    }
    out
};

const PB_ROT_COORDS: [[[u8; 10]; 4]; PB_PATTERNS] = {
    let mut out = [[[0u8; 10]; 4]; PB_PATTERNS];
    let mut p = 0;
    while p < PB_PATTERNS {
        let base = LINE46_PLUS_COORDS[p];
        let mut r = 0;
        while r < 4 {
            let mut i = 0;
            while i < base.len() {
                out[p][r][i] = rotate_sq(base[i], r);
                i += 1;
            }
            r += 1;
        }
        p += 1;
    }
    out
};

const PB_NSQ: [usize; PB_PATTERNS] = {
    let mut out = [0usize; PB_PATTERNS];
    let mut p = 0;
    while p < PB_PATTERNS {
        out[p] = LINE46_PLUS_COORDS[p].len();
        p += 1;
    }
    out
};

/// `SQUARE_FEAT_MASK_B[sq]` has bit `f` (`0..48`) set iff feature `f` contains square `sq`.
const SQUARE_FEAT_MASK_B: [u64; 64] = {
    let mut out = [0u64; 64];
    let mut p = 0;
    while p < PB_PATTERNS {
        let len = PB_NSQ[p];
        let mut r = 0;
        while r < 4 {
            let f = p * 4 + r;
            let mut i = 0;
            while i < len {
                let sq = PB_ROT_COORDS[p][r][i] as usize;
                out[sq] |= 1u64 << f;
                i += 1;
            }
            r += 1;
        }
        p += 1;
    }
    out
};

#[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
const PEXT_MASK_B: [u64; PB_FEATURES] = {
    let mut out = [0u64; PB_FEATURES];
    let mut f = 0;
    while f < PB_FEATURES {
        let pat = f >> 2;
        let rot = f & 3;
        let len = PB_NSQ[pat];
        let mut mask = 0u64;
        let mut i = 0;
        while i < len {
            mask |= 1u64 << PB_ROT_COORDS[pat][rot][i];
            i += 1;
        }
        out[f] = mask;
        f += 1;
    }
    out
};

#[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
const PEXT_LUTS_B: ([[u16; 32]; PB_FEATURES], [[u16; 32]; PB_FEATURES]) = {
    let mut lo = [[0u16; 32]; PB_FEATURES];
    let mut hi = [[0u16; 32]; PB_FEATURES];
    let pow3 = [1u16, 3, 9, 27, 81, 243, 729, 2187, 6561, 19683];
    let mut f = 0;
    while f < PB_FEATURES {
        let pat = f >> 2;
        let rot = f & 3;
        let len = PB_NSQ[pat];
        let coords = &PB_ROT_COORDS[pat][rot];
        // Build bit-order weights: pext bit k corresponds to the k-th smallest square in coords[0..len].
        let mut bit_w = [0u16; 10];
        let mut bit_idx = 0usize;
        let mut sq = 0u8;
        while sq < 64 {
            let mut i = 0;
            while i < len {
                if coords[i] == sq {
                    bit_w[bit_idx] = pow3[len - 1 - i];
                    bit_idx += 1;
                    break;
                }
                i += 1;
            }
            sq += 1;
        }
        let mut m = 0usize;
        while m < 32 {
            let mut s_lo = 0u16;
            let mut s_hi = 0u16;
            let mut k = 0;
            while k < 5 {
                if ((m >> k) & 1) != 0 {
                    s_lo += bit_w[k];
                    s_hi += bit_w[k + 5];
                }
                k += 1;
            }
            lo[f][m] = s_lo;
            hi[f][m] = s_hi;
            m += 1;
        }
        f += 1;
    }
    (lo, hi)
};

#[inline(always)]
pub const fn pb_bucket(phase: usize) -> usize {
    let b = phase / 20;
    if b < PB_BUCKETS { b } else { PB_BUCKETS - 1 }
}

#[inline(always)]
fn extract_feat_b(p: u64, o: u64, f: usize) -> u32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    unsafe {
        use std::arch::x86_64::_pext_u64;
        let mask = *PEXT_MASK_B.get_unchecked(f);
        let pm = _pext_u64(p, mask) as usize;
        let om = _pext_u64(o, mask) as usize;
        let lo = PEXT_LUTS_B.0.get_unchecked(f);
        let hi = PEXT_LUTS_B.1.get_unchecked(f);
        let pt = *lo.get_unchecked(pm & 31) as u32 + *hi.get_unchecked(pm >> 5) as u32;
        let ot = *lo.get_unchecked(om & 31) as u32 + *hi.get_unchecked(om >> 5) as u32;
        *PB_OFFSETS.get_unchecked(f >> 2) as u32 + 2 * pt + ot
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
    {
        let pat = f >> 2;
        let rot = f & 3;
        let len = PB_NSQ[pat];
        let coords = &PB_ROT_COORDS[pat][rot];
        let mut idx = 0u32;
        for &sq in &coords[..len] {
            let digit = (2 * ((p >> sq) & 1) + ((o >> sq) & 1)) as u32;
            idx = idx * 3 + digit;
        }
        PB_OFFSETS[pat] as u32 + idx
    }
}

#[inline(always)]
fn extract_all_b(p: u64, o: u64) -> [u32; PB_FEATURES] {
    let mut out = [0u32; PB_FEATURES];
    for f in 0..PB_FEATURES {
        out[f] = extract_feat_b(p, o, f);
    }
    out
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct PlanBState {
    pub emb: [i8; PB_EMB_DIM],
}

#[derive(Clone)]
#[repr(align(64))]
struct PackedHeadB {
    /// Input-quad-major `W2`: `[336 / 4 = 84 quads][16 outputs][4]` = 5,376 bytes.
    w2_i8: [i8; PB_W2_IN * PB_SECOND],
    w1_glob: [[i16; PB_B1_TOTAL]; GLOBALS11_COUNT],
    w1_glob_pairs: [[[i16; 16]; 6]; PB_B1_TOTAL / 8],
    b1_q256: [i16; PB_B1_TOTAL],
    gamma_q8192: [i16; PB_B1_TOTAL],
    b2_q10: [i32; PB_SECOND],
    out_i16: [i16; PB_SECOND],
    skip_w_q10: [i16; PB_SKIP_DIM],
    w2_scale: i32,
    bias_128: i32,
}

/// 4-group spatial accumulator (`CardRow, CardEdge, DiagLine, DiagCorner` × 4 dirs × 56 `i16` + 8 `i16` skip = 1,808 bytes).
#[derive(Clone, Copy)]
#[repr(align(64))]
struct PlanBAcc {
    slots: [[[i16; PB_MAIN_DIM]; 4]; 4], // [slot 0..4][dir 0..4][56]
    skip: [i16; PB_SKIP_DIM],
}

impl Default for PlanBAcc {
    fn default() -> Self {
        Self {
            slots: [[[0i16; PB_MAIN_DIM]; 4]; 4],
            skip: [0i16; PB_SKIP_DIM],
        }
    }
}

#[derive(Clone, Copy)]
struct CachedAccSlot {
    net_id: usize,
    player: u64,
    opponent: u64,
    bucket: u8,
    valid: bool,
    feats: [u32; PB_FEATURES],
    acc: PlanBAcc,
}

impl Default for CachedAccSlot {
    fn default() -> Self {
        Self {
            net_id: 0,
            player: 0,
            opponent: 0,
            bucket: 0,
            valid: false,
            feats: [0; PB_FEATURES],
            acc: PlanBAcc::default(),
        }
    }
}

thread_local! {
    /// 16-slot per-thread lazy incremental accumulator ring indexed by `empties & 15`.
    /// Shares accumulator across same-ply siblings (`E`) and same-side grandparents (`E + 2`) with ZERO lock contention!
    static PB_LAZY_CACHE: RefCell<[CachedAccSlot; 16]> = RefCell::new([CachedAccSlot::default(); 16]);
}

#[derive(Clone)]
pub struct PlanBNetwork {
    /// D4-materialized 64B states (`emb[raw][k]` already incorporates exact mirror swap & self-sym avg!).
    embeddings: Arc<HugeSlice<PlanBState>>,
    raw_heads: Vec<Vec<f32>>,
    packed: Vec<PackedHeadB>,
    ordering_head: EndgameOrderingHead,
}

impl PlanBNetwork {
    /// Build `PlanBNetwork` from raw GPU-trained D4 canonical embeddings (`[3 * 206,658 * 64]`) and heads (`[60 * 6,873]`).
    /// Materializes exact D4 mirror symmetries into all `206,658` states at build time so inference is 100% branchless!
    pub fn from_f32_canonical(
        embeddings_f32: &[f32],
        heads_f32: &[Vec<f32>],
        ordering_head: EndgameOrderingHead,
    ) -> Result<Self, &'static str> {
        let total_states = PB_BUCKETS * PB_STATES;
        if embeddings_f32.len() != total_states * PB_EMB_DIM
            || heads_f32.len() != PHASE_COUNT
            || heads_f32.iter().any(|h| h.len() != PB_HEAD_LEN)
        {
            return Err("invalid PlanB (OPB5) dimensions");
        }
        let (mirror_idx, is_mir_flag) = Self::build_d4_maps();
        let mut emb = HugeSlice::new_filled(total_states, PlanBState { emb: [0; PB_EMB_DIM] });
        let dst = emb.as_mut_slice();
        for bkt in 0..PB_BUCKETS {
            let b_off = bkt * PB_STATES;
            for raw in 0..PB_STATES {
                let c = mirror_idx[raw] as usize;
                let fl = is_mir_flag[raw];
                let src = &embeddings_f32[(b_off + c) * PB_EMB_DIM..][..PB_EMB_DIM];
                let row = &mut dst[b_off + raw].emb;
                for k in 0..PB_MAIN_DIM {
                    let v = if fl == 1 {
                        src[k ^ 1]
                    } else if fl == 2 {
                        0.5 * (src[k] + src[k ^ 1])
                    } else {
                        src[k]
                    };
                    row[k] = (v.clamp(-0.5, 0.5) * 256.0).round().clamp(-127.0, 127.0) as i8;
                }
                for k in PB_MAIN_DIM..PB_EMB_DIM {
                    row[k] = (src[k].clamp(-1.0, 1.0) * 128.0).round().clamp(-127.0, 127.0) as i8;
                }
            }
        }
        let packed = heads_f32.iter().map(|h| Self::pack_head(h)).collect();
        Ok(Self {
            embeddings: Arc::new(emb),
            raw_heads: heads_f32.to_vec(),
            packed,
            ordering_head,
        })
    }

    pub fn set_ordering_head(&mut self, head: EndgameOrderingHead) {
        self.ordering_head = head;
    }

    pub fn ordering_head(&self) -> &EndgameOrderingHead {
        &self.ordering_head
    }

    fn build_d4_maps() -> (Vec<u32>, Vec<u8>) {
        let mut mirror_idx = Vec::with_capacity(PB_STATES);
        let mut is_mir_flag = Vec::with_capacity(PB_STATES);
        for p in 0..PB_PATTERNS {
            let base = LINE46_PLUS_COORDS[p];
            let len = base.len();
            let sz = 3usize.pow(len as u32);
            let off = PB_OFFSETS[p] as u32;
            let is_card = PB_SLOT[p] <= 1;
            let target_rot = if is_card { 0 } else { 3 };
            let mut perm = vec![0usize; len];
            for i in 0..len {
                let hc = h_mirror_sq(rotate_sq(base[i], 0));
                perm[i] = (0..len)
                    .find(|&j| rotate_sq(base[j], target_rot) == hc)
                    .unwrap();
            }
            for s in 0..sz {
                let mut digits = [0usize; 10];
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
                    is_mir_flag.push(2);
                } else if s < ms {
                    mirror_idx.push(off + s as u32);
                    is_mir_flag.push(0);
                } else {
                    mirror_idx.push(off + ms as u32);
                    is_mir_flag.push(1);
                }
            }
        }
        (mirror_idx, is_mir_flag)
    }

    fn pack_head(h: &[f32]) -> PackedHeadB {
        let mut w1_glob = [[0i16; PB_B1_TOTAL]; GLOBALS11_COUNT];
        for g in 0..GLOBALS11_COUNT {
            for ch in 0..PB_B1_TOTAL {
                w1_glob[g][ch] = (h[PB_OFF_W1_GLOB + g * PB_B1_TOTAL + ch] * 1024.0)
                    .round()
                    .clamp(-32767.0, 32767.0) as i16;
            }
        }
        let mut w1_glob_pairs = [[[0i16; 16]; 6]; PB_B1_TOTAL / 8];
        for cg in 0..(PB_B1_TOTAL / 8) {
            for gp in 0..6 {
                let g0 = gp * 2;
                let g1 = g0 + 1;
                for lane in 0..8 {
                    let ch = cg * 8 + lane;
                    w1_glob_pairs[cg][gp][lane * 2] = w1_glob[g0][ch];
                    w1_glob_pairs[cg][gp][lane * 2 + 1] =
                        if g1 < GLOBALS11_COUNT { w1_glob[g1][ch] } else { 0 };
                }
            }
        }
        let mut b1_q256 = [0i16; PB_B1_TOTAL];
        let mut gamma_q8192 = [0i16; PB_B1_TOTAL];
        for ch in 0..PB_B1_TOTAL {
            b1_q256[ch] = (h[PB_OFF_B1 + ch] * 256.0)
                .round()
                .clamp(-32767.0, 32767.0) as i16;
            gamma_q8192[ch] = (h[PB_OFF_GAMMA + ch] * 8192.0)
                .round()
                .clamp(-32767.0, 32767.0) as i16;
        }
        let w2_slice = &h[PB_OFF_W2_C4..PB_OFF_B2];
        let max_abs = w2_slice.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let w2_scale = ((max_abs * 1024.0 / 127.0).ceil() as i32).max(1);
        let inv_scale = 1024.0 / w2_scale as f32;
        let mut w2_i8 = [0i8; PB_W2_IN * PB_SECOND];
        for s in 0..PB_W2_IN {
            let quad = s / 4;
            let lane = s % 4;
            for j in 0..PB_SECOND {
                let wf = w2_slice[s * PB_SECOND + j];
                w2_i8[(quad * PB_SECOND + j) * 4 + lane] =
                    (wf * inv_scale).round().clamp(-127.0, 127.0) as i8;
            }
        }
        let mut b2_q10 = [0i32; PB_SECOND];
        let mut out_i16 = [0i16; PB_SECOND];
        for j in 0..PB_SECOND {
            b2_q10[j] = (h[PB_OFF_B2 + j] * 1024.0).round() as i32;
            out_i16[j] = (h[PB_OFF_OUT + j] * 128.0)
                .round()
                .clamp(-32767.0, 32767.0) as i16;
        }
        let mut skip_w_q10 = [0i16; PB_SKIP_DIM];
        for k in 0..PB_SKIP_DIM {
            skip_w_q10[k] = (h[PB_OFF_SKIP_W + k] * 1024.0)
                .round()
                .clamp(-32767.0, 32767.0) as i16;
        }
        let bias_128 = (h[PB_OFF_BIAS] * 128.0).round() as i32;
        PackedHeadB {
            w2_i8,
            w1_glob,
            w1_glob_pairs,
            b1_q256,
            gamma_q8192,
            b2_q10,
            out_i16,
            skip_w_q10,
            w2_scale,
            bias_128,
        }
    }

    pub fn write(&self, mut out: impl Write) -> io::Result<()> {
        out.write_all(PB_TAG)?;
        let slice = self.embeddings.as_slice();
        let emb_bytes = unsafe {
            std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), slice.len() * PB_EMB_DIM)
        };
        out.write_all(emb_bytes)?;
        for h in &self.raw_heads {
            for &v in h {
                out.write_all(&v.to_le_bytes())?;
            }
        }
        self.ordering_head.write(&mut out)
    }

    pub fn read(mut input: impl Read) -> io::Result<Self> {
        let total_states = PB_BUCKETS * PB_STATES;
        let mut emb = HugeSlice::new_filled(total_states, PlanBState { emb: [0; PB_EMB_DIM] });
        {
            let slice = emb.as_mut_slice();
            let emb_bytes = unsafe {
                std::slice::from_raw_parts_mut(
                    slice.as_mut_ptr().cast::<u8>(),
                    slice.len() * PB_EMB_DIM,
                )
            };
            input.read_exact(emb_bytes)?;
        }
        let mut raw_heads = Vec::with_capacity(PHASE_COUNT);
        let mut hbuf = vec![0u8; PB_HEAD_LEN * 4];
        for _ in 0..PHASE_COUNT {
            input.read_exact(&mut hbuf)?;
            let h: Vec<f32> = hbuf
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            raw_heads.push(h);
        }
        let ordering_head = EndgameOrderingHead::read(&mut input)?;
        let packed = raw_heads.iter().map(|h| Self::pack_head(h)).collect();
        Ok(Self {
            embeddings: Arc::new(emb),
            raw_heads,
            packed,
            ordering_head,
        })
    }

    #[inline(always)]
    fn net_id(&self) -> usize {
        Arc::as_ptr(&self.embeddings) as usize
    }

    /// Full gather of `PlanBAcc` from 48 features (used on cache miss or >22 changed features).
    #[inline]
    fn gather_acc_full(&self, bucket: usize, feats: &[u32; PB_FEATURES]) -> PlanBAcc {
        let table = &self.embeddings.as_slice()[bucket * PB_STATES..][..PB_STATES];
        let mut acc = PlanBAcc::default();
        for pat in 0..PB_PATTERNS {
            let sl = PB_SLOT[pat] as usize;
            let skip_end = if pat == 11 { 2 } else { 4 };
            for r in 0..4 {
                let st = &table[feats[pat * 4 + r] as usize].emb;
                Self::add_emb_56(&mut acc.slots[sl][r], st);
                if r < skip_end {
                    for k in 0..PB_SKIP_DIM {
                        acc.skip[k] = acc.skip[k].wrapping_add(i16::from(st[56 + k]));
                    }
                }
            }
        }
        acc
    }

    /// True Zero-Copy In-Place Lazy Incremental Accumulator: updates `cache[cur_slot]` in-place
    /// and invokes `f(&acc)` directly inside the thread-local borrow (ZERO 1.8 KiB `PlanBAcc` copies!).
    #[inline]
    fn with_lazy_acc<R>(&self, phase: usize, board: &Board, f: impl FnOnce(&PlanBAcc) -> R) -> R {
        let p = board.player_bits();
        let o = board.opponent_bits();
        let bucket = pb_bucket(phase);
        let nid = self.net_id();
        let empties = board.empty_count() as usize;
        let cur_slot = empties & 15;
        let gp_slot = (empties + 2) & 15;

        PB_LAZY_CACHE.with(|cell| {
            let mut cache = cell.borrow_mut();
            let mut best_idx: Option<(usize, u64, u32)> = None;
            for &si in &[cur_slot, gp_slot] {
                let c = &cache[si];
                if c.valid && c.net_id == nid && c.bucket as usize == bucket {
                    let diff_sq = (c.player ^ p) | (c.opponent ^ o);
                    if diff_sq == 0 {
                        return f(&c.acc);
                    }
                    let mut feat_mask = 0u64;
                    let mut m = diff_sq;
                    while m != 0 {
                        let sq = m.trailing_zeros() as usize;
                        m &= m - 1;
                        feat_mask |= SQUARE_FEAT_MASK_B[sq];
                    }
                    let n_chg = feat_mask.count_ones();
                    if n_chg <= 28 && best_idx.is_none_or(|(_, _, prev)| n_chg < prev) {
                        best_idx = Some((si, feat_mask, n_chg));
                    }
                }
            }

            let table = &self.embeddings.as_slice()[bucket * PB_STATES..][..PB_STATES];
            if let Some((src_si, mut feat_mask, _)) = best_idx {
                if src_si != cur_slot {
                    cache[cur_slot] = cache[src_si];
                }
                let dst = &mut cache[cur_slot];
                while feat_mask != 0 {
                    let fi = feat_mask.trailing_zeros() as usize;
                    feat_mask &= feat_mask - 1;
                    let old_idx = dst.feats[fi] as usize;
                    let new_idx = extract_feat_b(p, o, fi) as usize;
                    if old_idx != new_idx {
                        dst.feats[fi] = new_idx as u32;
                        let pat = fi >> 2;
                        let r = fi & 3;
                        let sl = PB_SLOT[pat] as usize;
                        let old_e = &table[old_idx].emb;
                        let new_e = &table[new_idx].emb;
                        Self::delta_emb_56(&mut dst.acc.slots[sl][r], old_e, new_e);
                        if pat != 11 || r < 2 {
                            for k in 0..PB_SKIP_DIM {
                                dst.acc.skip[k] = dst.acc.skip[k]
                                    .wrapping_add(i16::from(new_e[56 + k]) - i16::from(old_e[56 + k]));
                            }
                        }
                    }
                }
                dst.player = p;
                dst.opponent = o;
                dst.net_id = nid;
                dst.bucket = bucket as u8;
                dst.valid = true;
            } else {
                let dst = &mut cache[cur_slot];
                dst.acc = PlanBAcc::default();
                for pat in 0..PB_PATTERNS {
                    let sl = PB_SLOT[pat] as usize;
                    let skip_end = if pat == 11 { 2 } else { 4 };
                    for r in 0..4 {
                        let fi = pat * 4 + r;
                        let idx = extract_feat_b(p, o, fi);
                        dst.feats[fi] = idx;
                        let st = &table[idx as usize].emb;
                        Self::add_emb_56(&mut dst.acc.slots[sl][r], st);
                        if r < skip_end {
                            for k in 0..PB_SKIP_DIM {
                                dst.acc.skip[k] = dst.acc.skip[k].wrapping_add(i16::from(st[56 + k]));
                            }
                        }
                    }
                }
                dst.net_id = nid;
                dst.player = p;
                dst.opponent = o;
                dst.bucket = bucket as u8;
                dst.valid = true;
            }
            f(&cache[cur_slot].acc)
        })
    }

    #[inline(always)]
    fn add_emb_56(dst: &mut [i16; PB_MAIN_DIM], emb: &[i8; PB_EMB_DIM]) {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        unsafe {
            use std::arch::x86_64::*;
            let dp = dst.as_mut_ptr();
            let sp = emb.as_ptr();
            let v0 = _mm256_add_epi16(_mm256_loadu_si256(dp.cast()), _mm256_cvtepi8_epi16(_mm_load_si128(sp.cast())));
            let v1 = _mm256_add_epi16(_mm256_loadu_si256(dp.add(16).cast()), _mm256_cvtepi8_epi16(_mm_load_si128(sp.add(16).cast())));
            let v2 = _mm256_add_epi16(_mm256_loadu_si256(dp.add(32).cast()), _mm256_cvtepi8_epi16(_mm_load_si128(sp.add(32).cast())));
            _mm256_storeu_si256(dp.cast(), v0);
            _mm256_storeu_si256(dp.add(16).cast(), v1);
            _mm256_storeu_si256(dp.add(32).cast(), v2);
            let e3 = _mm_cvtepi8_epi16(_mm_loadl_epi64(sp.add(48).cast()));
            let v3 = _mm_add_epi16(_mm_loadu_si128(dp.add(48).cast()), e3);
            _mm_storeu_si128(dp.add(48).cast(), v3);
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            for k in 0..PB_MAIN_DIM {
                dst[k] = dst[k].wrapping_add(i16::from(emb[k]));
            }
        }
    }

    #[inline(always)]
    fn delta_emb_56(dst: &mut [i16; PB_MAIN_DIM], old_e: &[i8; PB_EMB_DIM], new_e: &[i8; PB_EMB_DIM]) {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        unsafe {
            use std::arch::x86_64::*;
            let dp = dst.as_mut_ptr();
            let op = old_e.as_ptr();
            let np = new_e.as_ptr();
            let d0 = _mm256_sub_epi16(_mm256_cvtepi8_epi16(_mm_load_si128(np.cast())), _mm256_cvtepi8_epi16(_mm_load_si128(op.cast())));
            let d1 = _mm256_sub_epi16(_mm256_cvtepi8_epi16(_mm_load_si128(np.add(16).cast())), _mm256_cvtepi8_epi16(_mm_load_si128(op.add(16).cast())));
            let d2 = _mm256_sub_epi16(_mm256_cvtepi8_epi16(_mm_load_si128(np.add(32).cast())), _mm256_cvtepi8_epi16(_mm_load_si128(op.add(32).cast())));
            _mm256_storeu_si256(dp.cast(), _mm256_add_epi16(_mm256_loadu_si256(dp.cast()), d0));
            _mm256_storeu_si256(dp.add(16).cast(), _mm256_add_epi16(_mm256_loadu_si256(dp.add(16).cast()), d1));
            _mm256_storeu_si256(dp.add(32).cast(), _mm256_add_epi16(_mm256_loadu_si256(dp.add(32).cast()), d2));
            let d3 = _mm_sub_epi16(_mm_cvtepi8_epi16(_mm_loadl_epi64(np.add(48).cast())), _mm_cvtepi8_epi16(_mm_loadl_epi64(op.add(48).cast())));
            _mm_storeu_si128(dp.add(48).cast(), _mm_add_epi16(_mm_loadu_si128(dp.add(48).cast()), d3));
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            for k in 0..PB_MAIN_DIM {
                dst[k] = dst[k].wrapping_add(i16::from(new_e[k]) - i16::from(old_e[k]));
            }
        }
    }

    #[inline(always)]
    fn mulhrs_i16(a: i16, b: i16) -> i16 {
        (((i32::from(a) * i32::from(b)) + 16384) >> 15) as i16
    }

    #[inline(always)]
    fn pw_q8(a: i16, b: i16) -> u8 {
        let h0 = a.clamp(0, 255) as u16;
        let h1 = b.clamp(0, 255) as u16;
        ((h0.wrapping_mul(h1).saturating_add(128)) >> 8) as u8
    }

    #[inline]
    fn compute_base_q256(head: &PackedHeadB, globals: [i16; GLOBALS11_COUNT]) -> [i16; PB_B1_TOTAL] {
        let mut base = head.b1_q256;
        for ch in 0..PB_B1_TOTAL {
            let mut acc = 0i32;
            for g in 0..GLOBALS11_COUNT {
                acc += i32::from(globals[g]) * i32::from(head.w1_glob[g][ch]);
            }
            base[ch] = base[ch].wrapping_add((acc >> 12) as i16);
        }
        base
    }

    #[inline]
    fn build_l1_src(&self, phase: usize, acc: &PlanBAcc, globals: [i16; GLOBALS11_COUNT]) -> (i32, [[u8; PB_W2_IN]; 4]) {
        let head = &self.packed[phase];
        let mut skip_acc = 0i32;
        for k in 0..PB_SKIP_DIM {
            skip_acc += i32::from(acc.skip[k]) * i32::from(head.skip_w_q10[k]);
        }
        let skip_out_128 = (skip_acc + 512) >> 10;

        let base = Self::compute_base_q256(head, globals);
        let c_row = &acc.slots[0];
        let c_edge = &acc.slots[1];
        let d_line = &acc.slots[2];
        let d_corn = &acc.slots[3];

        let mut sc_pw = [[0u8; PB_PW]; 4];
        let mut sd_pw = [[0u8; PB_PW]; 4];
        let mut dc_pw = [[0u8; PB_PW]; 4];
        let mut dd_raw = [[0u8; PB_PW]; 4];
        let mut ec_pw = [[0u8; PB_PW]; 4];

        for r in 0..4 {
            let mut pre_sc = [0i16; PB_MAIN_DIM];
            let mut pre_sd = [0i16; PB_MAIN_DIM];
            let mut pre_dc = [0i16; PB_MAIN_DIM];
            let mut pre_dd = [0i16; PB_MAIN_DIM];
            let mut pre_e = [0i16; PB_MAIN_DIM];
            let mut pre_k = [0i16; PB_MAIN_DIM];
            let rp3 = (r + 3) & 3;
            for k in 0..PB_MAIN_DIM {
                let gmc = head.gamma_q8192[k];
                let gmd = head.gamma_q8192[PB_MAIN_DIM + k];
                let bkc = base[k];
                let bkd = base[PB_MAIN_DIM + k];
                let ca = c_row[r][k];
                let cb = c_edge[r][k];
                let da = d_line[r][k];
                let db = d_corn[r][k];
                let k_raw = db.wrapping_add(d_corn[rp3][k]) >> 1;
                pre_sc[k] = Self::mulhrs_i16(ca.wrapping_add(cb).wrapping_shl(2), gmc).wrapping_add(bkc);
                pre_dc[k] = Self::mulhrs_i16(cb.wrapping_sub(ca).wrapping_shl(2), gmc).wrapping_add(bkc);
                pre_sd[k] = Self::mulhrs_i16(da.wrapping_add(db).wrapping_shl(2), gmd).wrapping_add(bkd);
                pre_dd[k] = Self::mulhrs_i16(db.wrapping_sub(da).wrapping_shl(2), gmd).wrapping_add(bkd);
                pre_e[k] = Self::mulhrs_i16(cb.wrapping_shl(2), gmc).wrapping_add(bkc);
                pre_k[k] = Self::mulhrs_i16(k_raw.wrapping_shl(2), gmd).wrapping_add(bkd);
            }
            for j in 0..PB_PW {
                sc_pw[r][j] = Self::pw_q8(pre_sc[j], pre_sc[j + PB_PW]);
                sd_pw[r][j] = Self::pw_q8(pre_sd[j], pre_sd[j + PB_PW]);
                dc_pw[r][j] = Self::pw_q8(pre_dc[j], pre_dc[j + PB_PW]);
                dd_raw[r][j] = Self::pw_q8(pre_dd[j], pre_dd[j + PB_PW]);
                ec_pw[r][j] = Self::pw_q8(pre_e[j], pre_k[j + PB_PW]);
            }
        }

        let mut pre_row = [0i16; PB_MAIN_DIM];
        let mut pre_col = [0i16; PB_MAIN_DIM];
        for k in 0..PB_MAIN_DIM {
            let gmc = head.gamma_q8192[k];
            let bkc = base[k];
            let rr = c_row[0][k].wrapping_add(c_row[2][k]) >> 1;
            let cc = c_row[1][k].wrapping_add(c_row[3][k]) >> 1;
            pre_row[k] = Self::mulhrs_i16(rr.wrapping_shl(2), gmc).wrapping_add(bkc);
            pre_col[k] = Self::mulhrs_i16(cc.wrapping_shl(2), gmc).wrapping_add(bkc);
        }
        let mut rc_pw = [[0u8; PB_PW]; 2];
        for j in 0..PB_PW {
            rc_pw[0][j] = Self::pw_q8(pre_row[j], pre_col[j + PB_PW]);
            rc_pw[1][j] = Self::pw_q8(pre_col[j], pre_row[j + PB_PW]);
        }

        let mut src = [[0u8; PB_W2_IN]; 4];
        for r in 0..4 {
            for d in 0..4 {
                src[r][d * PB_PW..(d + 1) * PB_PW].copy_from_slice(&sc_pw[(d + r) & 3]);
                src[r][112 + d * PB_PW..112 + (d + 1) * PB_PW].copy_from_slice(&sd_pw[(d + r) & 3]);
            }
            src[r][224..252].copy_from_slice(&dc_pw[r]);
            let rp3 = (r + 3) & 3;
            for j in 0..PB_PW {
                // Exact D4 symmetric average of the two adjacent corners
                src[r][252 + j] = ((u16::from(dd_raw[r][j]) + u16::from(dd_raw[rp3][j])) >> 1) as u8;
            }
            src[r][280..308].copy_from_slice(&rc_pw[r & 1]);
            src[r][308..336].copy_from_slice(&ec_pw[r]);
        }
        (skip_out_128, src)
    }

    #[inline]
    pub fn evaluate(&self, phase: usize, board: &Board, my_m: u32, opp_m: u32) -> i32 {
        let globals = compute_globals11_q10(board, my_m, opp_m);
        self.with_lazy_acc(phase, board, |acc| self.evaluate_from_acc(phase, acc, globals))
    }

    /// 終盤軽量オーダリング専用経路（`use_pen == false` 用：`Ord-1 / Ord-2 / Ord-3`）。
    #[inline]
    pub fn evaluate_ordering(&self, phase: usize, board: &Board, my_m: u32, opp_m: u32) -> i32 {
        let globals = compute_globals11_q10(board, my_m, opp_m);
        self.with_lazy_acc(phase, board, |acc| {
            let oh = &self.ordering_head;
            match oh.mode {
                1 => {
                    let mut sacc = 0i32;
                    for k in 0..PB_SKIP_DIM {
                        sacc += i32::from(acc.skip[k]) * i32::from(oh.weights[k]);
                    }
                    let mut gacc = 0i32;
                    for g in 0..GLOBALS11_COUNT {
                        gacc += i32::from(globals[g]) * i32::from(oh.weights[PB_SKIP_DIM + g]);
                    }
                    ((sacc + 512) >> 10) + ((gacc + 4096) >> 13) + oh.bias
                }
                2 => {
                    let mut main_acc = 0i32;
                    for k in 0..PB_MAIN_DIM {
                        let mut s = 0i32;
                        for sl in 0..4 {
                            for r in 0..4 {
                                s += i32::from(acc.slots[sl][r][k]);
                            }
                        }
                        main_acc += s * i32::from(oh.weights[k]);
                    }
                    let mut sacc = 0i32;
                    for k in 0..PB_SKIP_DIM {
                        sacc += i32::from(acc.skip[k]) * i32::from(oh.weights[PB_MAIN_DIM + k]);
                    }
                    let mut gacc = 0i32;
                    for g in 0..GLOBALS11_COUNT {
                        gacc += i32::from(globals[g]) * i32::from(oh.weights[PB_EMB_DIM + g]);
                    }
                    ((main_acc + 1024) >> 11) + ((sacc + 512) >> 10) + ((gacc + 4096) >> 13) + oh.bias
                }
                3 => {
                    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
                    let (_, sc_pw, sd_pw, dc_pw, dd_avg, rc_pw, ec_pw) =
                        unsafe { self.build_l1_b_avx2(phase, acc, globals) };
                    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
                    let (_, sc_pw, sd_pw, dc_pw, dd_avg, rc_pw, ec_pw) = {
                        let (_, src) = self.build_l1_src(phase, acc, globals);
                        let mut sc = [[0u8; 32]; 4];
                        let mut sd = [[0u8; 32]; 4];
                        let mut dc = [[0u8; 32]; 4];
                        let mut dd = [[0u8; 32]; 4];
                        let mut rc = [[0u8; 32]; 2];
                        let mut ec = [[0u8; 32]; 4];
                        for r in 0..4 {
                            sc[r][..28].copy_from_slice(&src[r][..28]);
                            sd[r][..28].copy_from_slice(&src[r][112..140]);
                            dc[r][..28].copy_from_slice(&src[r][224..252]);
                            dd[r][..28].copy_from_slice(&src[r][252..280]);
                            ec[r][..28].copy_from_slice(&src[r][308..336]);
                        }
                        rc[0][..28].copy_from_slice(&src[0][280..308]);
                        rc[1][..28].copy_from_slice(&src[1][280..308]);
                        (0, sc, sd, dc, dd, rc, ec)
                    };
                    let mut sacc = 0i32;
                    for k in 0..PB_SKIP_DIM {
                        sacc += i32::from(acc.skip[k]) * i32::from(oh.weights[k]);
                    }
                    let mut pw_acc = 0i32;
                    for j in 0..28 {
                        let s = i32::from(sc_pw[0][j]) + i32::from(sc_pw[1][j]) + i32::from(sc_pw[2][j]) + i32::from(sc_pw[3][j]);
                        pw_acc += s * i32::from(oh.weights[8 + j]);
                    }
                    for j in 0..28 {
                        let s = i32::from(sd_pw[0][j]) + i32::from(sd_pw[1][j]) + i32::from(sd_pw[2][j]) + i32::from(sd_pw[3][j]);
                        pw_acc += s * i32::from(oh.weights[36 + j]);
                    }
                    for j in 0..28 {
                        let s = i32::from(dc_pw[0][j]) + i32::from(dc_pw[1][j]) + i32::from(dc_pw[2][j]) + i32::from(dc_pw[3][j]);
                        pw_acc += s * i32::from(oh.weights[64 + j]);
                    }
                    for j in 0..28 {
                        let s = i32::from(dd_avg[0][j]) + i32::from(dd_avg[1][j]) + i32::from(dd_avg[2][j]) + i32::from(dd_avg[3][j]);
                        pw_acc += s * i32::from(oh.weights[92 + j]);
                    }
                    for j in 0..28 {
                        let s = 2 * (i32::from(rc_pw[0][j]) + i32::from(rc_pw[1][j]));
                        pw_acc += s * i32::from(oh.weights[120 + j]);
                    }
                    for j in 0..28 {
                        let s = i32::from(ec_pw[0][j]) + i32::from(ec_pw[1][j]) + i32::from(ec_pw[2][j]) + i32::from(ec_pw[3][j]);
                        pw_acc += s * i32::from(oh.weights[148 + j]);
                    }
                    let mut gacc = 0i32;
                    for g in 0..GLOBALS11_COUNT {
                        gacc += i32::from(globals[g]) * i32::from(oh.weights[176 + g]);
                    }
                    ((sacc + 512) >> 10) + ((pw_acc + 1024) >> 11) + ((gacc + 4096) >> 13) + oh.bias
                }
                _ => self.evaluate_from_acc(phase, acc, globals),
            }
        })
    }

    /// 終盤軽量オーダリング専用ヘッド学習用: 指定 `mode` (`1`, `2`, `3`) の実数特徴量ベクトルを抽出します。
    #[cfg(feature = "tuning")]
    pub fn extract_ord_features(&self, phase: usize, board: &Board, mode: u8) -> Vec<f64> {
        let feats = extract_all_b(board.player_bits(), board.opponent_bits());
        let acc = self.gather_acc_full(pb_bucket(phase), &feats);
        let my_m = board.get_moves().count_ones();
        let opp_m = board.get_opponent_moves().count_ones();
        let globals = compute_globals11_q10(board, my_m, opp_m);
        let mut out = Vec::new();
        match mode {
            1 => {
                for k in 0..PB_SKIP_DIM {
                    out.push(f64::from(acc.skip[k]) / 128.0);
                }
            }
            2 => {
                for k in 0..PB_MAIN_DIM {
                    let mut s = 0i32;
                    for sl in 0..4 {
                        for r in 0..4 {
                            s += i32::from(acc.slots[sl][r][k]);
                        }
                    }
                    out.push(s as f64 / 256.0);
                }
                for k in 0..PB_SKIP_DIM {
                    out.push(f64::from(acc.skip[k]) / 128.0);
                }
            }
            3 => {
                for k in 0..PB_SKIP_DIM {
                    out.push(f64::from(acc.skip[k]) / 128.0);
                }
                let (_, src) = self.build_l1_src(phase, &acc, globals);
                for j in 0..28 {
                    let s = i32::from(src[0][j]) + i32::from(src[1][j]) + i32::from(src[2][j]) + i32::from(src[3][j]);
                    out.push(s as f64 / 256.0);
                }
                for j in 0..28 {
                    let s = i32::from(src[0][112 + j]) + i32::from(src[1][112 + j]) + i32::from(src[2][112 + j]) + i32::from(src[3][112 + j]);
                    out.push(s as f64 / 256.0);
                }
                for j in 0..112 {
                    let s = i32::from(src[0][224 + j]) + i32::from(src[1][224 + j]) + i32::from(src[2][224 + j]) + i32::from(src[3][224 + j]);
                    out.push(s as f64 / 256.0);
                }
            }
            _ => {}
        }
        for g in 0..GLOBALS11_COUNT {
            out.push(f64::from(globals[g]) / 1024.0);
        }
        out
    }

    #[inline]
    fn evaluate_from_acc(&self, phase: usize, acc: &PlanBAcc, globals: [i16; GLOBALS11_COUNT]) -> i32 {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            if std::arch::is_x86_feature_detected!("avxvnni") {
                unsafe { self.evaluate_acc_avxvnni(phase, acc, globals) }
            } else {
                unsafe { self.evaluate_acc_avx2(phase, acc, globals) }
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            self.evaluate_acc_scalar(phase, acc, globals)
        }
    }

    pub fn evaluate_full_scalar(&self, phase: usize, board: &Board, my_m: u32, opp_m: u32) -> i32 {
        let feats = extract_all_b(board.player_bits(), board.opponent_bits());
        let acc = self.gather_acc_full(pb_bucket(phase), &feats);
        let globals = compute_globals11_q10(board, my_m, opp_m);
        self.evaluate_acc_scalar(phase, &acc, globals)
    }

    fn evaluate_acc_scalar(&self, phase: usize, acc: &PlanBAcc, globals: [i16; GLOBALS11_COUNT]) -> i32 {
        let (skip_out_128, src) = self.build_l1_src(phase, acc, globals);
        let head = &self.packed[phase];
        let mut out_acc = 0i32;
        for r in 0..4 {
            let mut l2 = [0i32; PB_SECOND];
            for q in 0..(PB_W2_IN / 4) {
                let u0 = i32::from(src[r][q * 4]);
                let u1 = i32::from(src[r][q * 4 + 1]);
                let u2 = i32::from(src[r][q * 4 + 2]);
                let u3 = i32::from(src[r][q * 4 + 3]);
                for j in 0..PB_SECOND {
                    let w = &head.w2_i8[(q * PB_SECOND + j) * 4..][..4];
                    l2[j] += u0 * i32::from(w[0])
                        + u1 * i32::from(w[1])
                        + u2 * i32::from(w[2])
                        + u3 * i32::from(w[3]);
                }
            }
            for j in 0..PB_SECOND {
                let p2 = ((l2[j] * head.w2_scale) >> 8) + head.b2_q10[j];
                let c = p2.clamp(0, 1024);
                let h2 = (c * c + 512) >> 10;
                out_acc += h2 * i32::from(head.out_i16[j]);
            }
        }
        skip_out_128 + ((out_acc + 512) >> 10) + head.bias_128
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn finish_l2_b_avx2(head: &PackedHeadB, accs: [[std::arch::x86_64::__m256i; 2]; 4]) -> i32 {
        use std::arch::x86_64::*;
        let sc = _mm256_set1_epi32(head.w2_scale);
        let b2_0 = _mm256_loadu_si256(head.b2_q10.as_ptr().cast());
        let b2_1 = _mm256_loadu_si256(head.b2_q10.as_ptr().add(8).cast());
        let z = _mm256_setzero_si256();
        let q10 = _mm256_set1_epi32(1024);
        let half = _mm256_set1_epi32(512);
        let mut sum0 = z;
        let mut sum1 = z;
        for r in 0..4 {
            let p0 = _mm256_add_epi32(_mm256_srai_epi32(_mm256_mullo_epi32(accs[r][0], sc), 8), b2_0);
            let p1 = _mm256_add_epi32(_mm256_srai_epi32(_mm256_mullo_epi32(accs[r][1], sc), 8), b2_1);
            let c0 = _mm256_min_epi32(_mm256_max_epi32(p0, z), q10);
            let c1 = _mm256_min_epi32(_mm256_max_epi32(p1, z), q10);
            let h0 = _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(c0, c0), half), 10);
            let h1 = _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(c1, c1), half), 10);
            sum0 = _mm256_add_epi32(sum0, h0);
            sum1 = _mm256_add_epi32(sum1, h1);
        }
        let ow0 = _mm256_cvtepi16_epi32(_mm_loadu_si128(head.out_i16.as_ptr().cast()));
        let ow1 = _mm256_cvtepi16_epi32(_mm_loadu_si128(head.out_i16.as_ptr().add(8).cast()));
        let prod = _mm256_add_epi32(_mm256_mullo_epi32(sum0, ow0), _mm256_mullo_epi32(sum1, ow1));
        let lo = _mm256_castsi256_si128(prod);
        let hi = _mm256_extracti128_si256(prod, 1);
        let s4 = _mm_add_epi32(lo, hi);
        let s2 = _mm_add_epi32(s4, _mm_srli_si128(s4, 8));
        let s1 = _mm_add_epi32(s2, _mm_srli_si128(s2, 4));
        ((_mm_cvtsi128_si32(s1) + 512) >> 10) + head.bias_128
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn compute_base_b_avx2(head: &PackedHeadB, globals: [i16; GLOBALS11_COUNT]) -> [i16; PB_B1_TOTAL] {
        use std::arch::x86_64::*;
        let mut gp_v = [_mm256_setzero_si256(); 6];
        for p in 0..5 {
            let pair = (globals[p * 2] as u16 as u32) | ((globals[p * 2 + 1] as u16 as u32) << 16);
            gp_v[p] = _mm256_set1_epi32(pair as i32);
        }
        gp_v[5] = _mm256_set1_epi32(globals[10] as u16 as i32);

        let mut base = [0i16; PB_B1_TOTAL];
        for v in 0..(PB_B1_TOTAL / 16) {
            let cg0 = v * 2;
            let cg1 = cg0 + 1;
            let mut acc0 = _mm256_setzero_si256();
            let mut acc1 = _mm256_setzero_si256();
            for p in 0..6 {
                let w0 = _mm256_loadu_si256(head.w1_glob_pairs[cg0][p].as_ptr().cast());
                let w1 = _mm256_loadu_si256(head.w1_glob_pairs[cg1][p].as_ptr().cast());
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(gp_v[p], w0));
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(gp_v[p], w1));
            }
            let s0 = _mm256_srai_epi32(acc0, 12);
            let s1 = _mm256_srai_epi32(acc1, 12);
            let packed = _mm256_permute4x64_epi64(_mm256_packs_epi32(s0, s1), 0xD8);
            let b1 = _mm256_loadu_si256(head.b1_q256.as_ptr().add(v * 16).cast());
            _mm256_storeu_si256(base.as_mut_ptr().add(v * 16).cast(), _mm256_add_epi16(b1, packed));
        }
        base
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    #[allow(clippy::type_complexity)]
    unsafe fn build_l1_b_avx2(
        &self,
        phase: usize,
        acc: &PlanBAcc,
        globals: [i16; GLOBALS11_COUNT],
    ) -> (
        i32,
        [[u8; 32]; 4],
        [[u8; 32]; 4],
        [[u8; 32]; 4],
        [[u8; 32]; 4],
        [[u8; 32]; 2],
        [[u8; 32]; 4],
    ) {
        use std::arch::x86_64::*;
        let head = &self.packed[phase];
        let skip_v = _mm_loadu_si128(acc.skip.as_ptr().cast());
        let sw = _mm_loadu_si128(head.skip_w_q10.as_ptr().cast());
        let sp = _mm_madd_epi16(skip_v, sw);
        let sp2 = _mm_add_epi32(sp, _mm_srli_si128(sp, 8));
        let sp1 = _mm_add_epi32(sp2, _mm_srli_si128(sp2, 4));
        let skip_out_128 = (_mm_cvtsi128_si32(sp1) + 512) >> 10;

        let base = Self::compute_base_b_avx2(head, globals);
        let c0 = _mm256_setzero_si256();
        let c255 = _mm256_set1_epi16(255);
        let c128 = _mm256_set1_epi16(128);
        let c0_128 = _mm_setzero_si128();
        let c255_128 = _mm_set1_epi16(255);

        let gmc0 = _mm256_loadu_si256(head.gamma_q8192.as_ptr().cast());
        let gmc1 = _mm256_loadu_si256(head.gamma_q8192.as_ptr().add(16).cast());
        let gmc2 = _mm256_loadu_si256(head.gamma_q8192.as_ptr().add(32).cast());
        let gmc3 = _mm_loadu_si128(head.gamma_q8192.as_ptr().add(48).cast());
        let bkc0 = _mm256_loadu_si256(base.as_ptr().cast());
        let bkc1 = _mm256_loadu_si256(base.as_ptr().add(16).cast());
        let bkc2 = _mm256_loadu_si256(base.as_ptr().add(32).cast());
        let bkc3 = _mm_loadu_si128(base.as_ptr().add(48).cast());

        let gmd0 = _mm256_loadu_si256(head.gamma_q8192.as_ptr().add(56).cast());
        let gmd1 = _mm256_loadu_si256(head.gamma_q8192.as_ptr().add(72).cast());
        let gmd2 = _mm256_loadu_si256(head.gamma_q8192.as_ptr().add(88).cast());
        let gmd3 = _mm_loadu_si128(head.gamma_q8192.as_ptr().add(104).cast());
        let bkd0 = _mm256_loadu_si256(base.as_ptr().add(56).cast());
        let bkd1 = _mm256_loadu_si256(base.as_ptr().add(72).cast());
        let bkd2 = _mm256_loadu_si256(base.as_ptr().add(88).cast());
        let bkd3 = _mm_loadu_si128(base.as_ptr().add(104).cast());

        let film56_reg = |x0: __m256i, x1: __m256i, x2: __m256i, x3: __m128i,
                          g0: __m256i, g1: __m256i, g2: __m256i, g3: __m128i,
                          b0: __m256i, b1: __m256i, b2: __m256i, b3: __m128i| -> (__m256i, __m256i, __m256i, __m128i) {
            let p0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_add_epi16(_mm256_mulhrs_epi16(_mm256_slli_epi16(x0, 2), g0), b0), c0), c255);
            let p1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_add_epi16(_mm256_mulhrs_epi16(_mm256_slli_epi16(x1, 2), g1), b1), c0), c255);
            let p2 = _mm256_min_epi16(_mm256_max_epi16(_mm256_add_epi16(_mm256_mulhrs_epi16(_mm256_slli_epi16(x2, 2), g2), b2), c0), c255);
            let p3 = _mm_min_epi16(_mm_max_epi16(_mm_add_epi16(_mm_mulhrs_epi16(_mm_slli_epi16(x3, 2), g3), b3), c0_128), c255_128);
            (p0, p1, p2, p3)
        };
        // Register-only 28-element pairwise product: lo[0..28] * hi[28..56] with ZERO stack spills / ZERO STLF stalls!
        let pw28_cross_reg = |lo0: __m256i, lo1: __m256i, hi_p1: __m256i, hi_p2: __m256i, hi_p3: __m128i, dst: &mut [u8; 32]| {
            let p1_hi = _mm256_extracti128_si256(hi_p1, 1);
            let p2_lo = _mm256_castsi256_si128(hi_p2);
            let p2_hi = _mm256_extracti128_si256(hi_p2, 1);
            let hi0 = _mm256_set_m128i(_mm_alignr_epi8(p2_hi, p2_lo, 8), _mm_alignr_epi8(p2_lo, p1_hi, 8));
            let hi1 = _mm256_set_m128i(_mm_srli_si128(hi_p3, 8), _mm_alignr_epi8(hi_p3, p2_hi, 8));
            let m0 = _mm256_srli_epi16(_mm256_adds_epu16(_mm256_mullo_epi16(lo0, hi0), c128), 8);
            let m1 = _mm256_srli_epi16(_mm256_adds_epu16(_mm256_mullo_epi16(lo1, hi1), c128), 8);
            let pk = _mm256_permute4x64_epi64(_mm256_packus_epi16(m0, m1), 0xD8);
            _mm256_storeu_si256(dst.as_mut_ptr().cast(), pk);
        };

        let c_row = &acc.slots[0];
        let c_edge = &acc.slots[1];
        let d_line = &acc.slots[2];
        let d_corn = &acc.slots[3];

        let mut sc_pw = [[0u8; 32]; 4];
        let mut sd_pw = [[0u8; 32]; 4];
        let mut dc_pw = [[0u8; 32]; 4];
        let mut dd_raw = [[0u8; 32]; 4];
        let mut ec_pw = [[0u8; 32]; 4];

        for r in 0..4 {
            let rp3 = (r + 3) & 3;
            let ca0 = _mm256_loadu_si256(c_row[r].as_ptr().cast());
            let ca1 = _mm256_loadu_si256(c_row[r].as_ptr().add(16).cast());
            let ca2 = _mm256_loadu_si256(c_row[r].as_ptr().add(32).cast());
            let ca3 = _mm_loadu_si128(c_row[r].as_ptr().add(48).cast());
            let cb0 = _mm256_loadu_si256(c_edge[r].as_ptr().cast());
            let cb1 = _mm256_loadu_si256(c_edge[r].as_ptr().add(16).cast());
            let cb2 = _mm256_loadu_si256(c_edge[r].as_ptr().add(32).cast());
            let cb3 = _mm_loadu_si128(c_edge[r].as_ptr().add(48).cast());

            let (p0, p1, p2, p3) = film56_reg(
                _mm256_add_epi16(ca0, cb0), _mm256_add_epi16(ca1, cb1), _mm256_add_epi16(ca2, cb2), _mm_add_epi16(ca3, cb3),
                gmc0, gmc1, gmc2, gmc3, bkc0, bkc1, bkc2, bkc3,
            );
            pw28_cross_reg(p0, p1, p1, p2, p3, &mut sc_pw[r]);

            let (p0, p1, p2, p3) = film56_reg(
                _mm256_sub_epi16(cb0, ca0), _mm256_sub_epi16(cb1, ca1), _mm256_sub_epi16(cb2, ca2), _mm_sub_epi16(cb3, ca3),
                gmc0, gmc1, gmc2, gmc3, bkc0, bkc1, bkc2, bkc3,
            );
            pw28_cross_reg(p0, p1, p1, p2, p3, &mut dc_pw[r]);

            let (e0, e1, _, _) = film56_reg(cb0, cb1, cb2, cb3, gmc0, gmc1, gmc2, gmc3, bkc0, bkc1, bkc2, bkc3);

            let da0 = _mm256_loadu_si256(d_line[r].as_ptr().cast());
            let da1 = _mm256_loadu_si256(d_line[r].as_ptr().add(16).cast());
            let da2 = _mm256_loadu_si256(d_line[r].as_ptr().add(32).cast());
            let da3 = _mm_loadu_si128(d_line[r].as_ptr().add(48).cast());
            let db0 = _mm256_loadu_si256(d_corn[r].as_ptr().cast());
            let db1 = _mm256_loadu_si256(d_corn[r].as_ptr().add(16).cast());
            let db2 = _mm256_loadu_si256(d_corn[r].as_ptr().add(32).cast());
            let db3 = _mm_loadu_si128(d_corn[r].as_ptr().add(48).cast());
            let dp0 = _mm256_loadu_si256(d_corn[rp3].as_ptr().cast());
            let dp1 = _mm256_loadu_si256(d_corn[rp3].as_ptr().add(16).cast());
            let dp2 = _mm256_loadu_si256(d_corn[rp3].as_ptr().add(32).cast());
            let dp3 = _mm_loadu_si128(d_corn[rp3].as_ptr().add(48).cast());

            let (_, k1, k2, k3) = film56_reg(
                _mm256_srai_epi16(_mm256_add_epi16(db0, dp0), 1),
                _mm256_srai_epi16(_mm256_add_epi16(db1, dp1), 1),
                _mm256_srai_epi16(_mm256_add_epi16(db2, dp2), 1),
                _mm_srai_epi16(_mm_add_epi16(db3, dp3), 1),
                gmd0, gmd1, gmd2, gmd3, bkd0, bkd1, bkd2, bkd3,
            );
            pw28_cross_reg(e0, e1, k1, k2, k3, &mut ec_pw[r]);

            let (p0, p1, p2, p3) = film56_reg(
                _mm256_add_epi16(da0, db0), _mm256_add_epi16(da1, db1), _mm256_add_epi16(da2, db2), _mm_add_epi16(da3, db3),
                gmd0, gmd1, gmd2, gmd3, bkd0, bkd1, bkd2, bkd3,
            );
            pw28_cross_reg(p0, p1, p1, p2, p3, &mut sd_pw[r]);

            let (p0, p1, p2, p3) = film56_reg(
                _mm256_sub_epi16(db0, da0), _mm256_sub_epi16(db1, da1), _mm256_sub_epi16(db2, da2), _mm_sub_epi16(db3, da3),
                gmd0, gmd1, gmd2, gmd3, bkd0, bkd1, bkd2, bkd3,
            );
            pw28_cross_reg(p0, p1, p1, p2, p3, &mut dd_raw[r]);
        }

        // Exact floor-average dd_avg[r] = (dd_raw[r] + dd_raw[(r+3)&3]) >> 1
        let mut dd_avg = [[0u8; 32]; 4];
        let mask7f = _mm256_set1_epi8(0x7f);
        for r in 0..4 {
            let a = _mm256_loadu_si256(dd_raw[r].as_ptr().cast());
            let b = _mm256_loadu_si256(dd_raw[(r + 3) & 3].as_ptr().cast());
            let avg = _mm256_add_epi8(
                _mm256_and_si256(a, b),
                _mm256_and_si256(_mm256_srli_epi16(_mm256_xor_si256(a, b), 1), mask7f),
            );
            _mm256_storeu_si256(dd_avg[r].as_mut_ptr().cast(), avg);
        }

        // Row x Col direct cross
        let (r0, r1, r2, r3) = film56_reg(
            _mm256_srai_epi16(_mm256_add_epi16(_mm256_loadu_si256(c_row[0].as_ptr().cast()), _mm256_loadu_si256(c_row[2].as_ptr().cast())), 1),
            _mm256_srai_epi16(_mm256_add_epi16(_mm256_loadu_si256(c_row[0].as_ptr().add(16).cast()), _mm256_loadu_si256(c_row[2].as_ptr().add(16).cast())), 1),
            _mm256_srai_epi16(_mm256_add_epi16(_mm256_loadu_si256(c_row[0].as_ptr().add(32).cast()), _mm256_loadu_si256(c_row[2].as_ptr().add(32).cast())), 1),
            _mm_srai_epi16(_mm_add_epi16(_mm_loadu_si128(c_row[0].as_ptr().add(48).cast()), _mm_loadu_si128(c_row[2].as_ptr().add(48).cast())), 1),
            gmc0, gmc1, gmc2, gmc3, bkc0, bkc1, bkc2, bkc3,
        );
        let (q0, q1, q2, q3) = film56_reg(
            _mm256_srai_epi16(_mm256_add_epi16(_mm256_loadu_si256(c_row[1].as_ptr().cast()), _mm256_loadu_si256(c_row[3].as_ptr().cast())), 1),
            _mm256_srai_epi16(_mm256_add_epi16(_mm256_loadu_si256(c_row[1].as_ptr().add(16).cast()), _mm256_loadu_si256(c_row[3].as_ptr().add(16).cast())), 1),
            _mm256_srai_epi16(_mm256_add_epi16(_mm256_loadu_si256(c_row[1].as_ptr().add(32).cast()), _mm256_loadu_si256(c_row[3].as_ptr().add(32).cast())), 1),
            _mm_srai_epi16(_mm_add_epi16(_mm_loadu_si128(c_row[1].as_ptr().add(48).cast()), _mm_loadu_si128(c_row[3].as_ptr().add(48).cast())), 1),
            gmc0, gmc1, gmc2, gmc3, bkc0, bkc1, bkc2, bkc3,
        );
        let mut rc_pw = [[0u8; 32]; 2];
        pw28_cross_reg(r0, r1, q1, q2, q3, &mut rc_pw[0]);
        pw28_cross_reg(q0, q1, r1, r2, r3, &mut rc_pw[1]);

        (skip_out_128, sc_pw, sd_pw, dc_pw, dd_avg, rc_pw, ec_pw)
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn evaluate_acc_avxvnni(&self, phase: usize, acc: &PlanBAcc, globals: [i16; GLOBALS11_COUNT]) -> i32 {
        use std::arch::x86_64::*;
        let (skip_out_128, sc_pw, sd_pw, dc_pw, dd_avg, rc_pw, ec_pw) =
            self.build_l1_b_avx2(phase, acc, globals);
        let head = &self.packed[phase];
        let mut a0_0 = _mm256_setzero_si256();
        let mut a0_1 = _mm256_setzero_si256();
        let mut a1_0 = _mm256_setzero_si256();
        let mut a1_1 = _mm256_setzero_si256();
        let mut a2_0 = _mm256_setzero_si256();
        let mut a2_1 = _mm256_setzero_si256();
        let mut a3_0 = _mm256_setzero_si256();
        let mut a3_1 = _mm256_setzero_si256();

        let mut wp = head.w2_i8.as_ptr();
        macro_rules! dpbusd {
            ($acc:ident, $u:ident, $w:ident) => {
                core::arch::asm!(
                    "{{vex}} vpdpbusd {acc}, {u}, {w}",
                    acc = inout(ymm_reg) $acc,
                    u = in(ymm_reg) $u,
                    w = in(ymm_reg) $w,
                    options(pure, nomem, nostack)
                );
            };
        }
        macro_rules! quad7 {
            ($p0:expr, $p1:expr, $p2:expr, $p3:expr) => {{
                for q in 0..7 {
                    let o = q * 4;
                    let w0 = _mm256_load_si256(wp.cast());
                    let w1 = _mm256_load_si256(wp.add(32).cast());
                    wp = wp.add(64);
                    let u0 = _mm256_set1_epi32(std::ptr::read_unaligned($p0.add(o) as *const i32));
                    let u1 = _mm256_set1_epi32(std::ptr::read_unaligned($p1.add(o) as *const i32));
                    let u2 = _mm256_set1_epi32(std::ptr::read_unaligned($p2.add(o) as *const i32));
                    let u3 = _mm256_set1_epi32(std::ptr::read_unaligned($p3.add(o) as *const i32));
                    dpbusd!(a0_0, u0, w0); dpbusd!(a0_1, u0, w1);
                    dpbusd!(a1_0, u1, w0); dpbusd!(a1_1, u1, w1);
                    dpbusd!(a2_0, u2, w0); dpbusd!(a2_1, u2, w1);
                    dpbusd!(a3_0, u3, w0); dpbusd!(a3_1, u3, w1);
                }
            }};
        }
        for d in 0..4 {
            quad7!(sc_pw[d].as_ptr(), sc_pw[(d + 1) & 3].as_ptr(), sc_pw[(d + 2) & 3].as_ptr(), sc_pw[(d + 3) & 3].as_ptr());
        }
        for d in 0..4 {
            quad7!(sd_pw[d].as_ptr(), sd_pw[(d + 1) & 3].as_ptr(), sd_pw[(d + 2) & 3].as_ptr(), sd_pw[(d + 3) & 3].as_ptr());
        }
        quad7!(dc_pw[0].as_ptr(), dc_pw[1].as_ptr(), dc_pw[2].as_ptr(), dc_pw[3].as_ptr());
        quad7!(dd_avg[0].as_ptr(), dd_avg[1].as_ptr(), dd_avg[2].as_ptr(), dd_avg[3].as_ptr());
        quad7!(rc_pw[0].as_ptr(), rc_pw[1].as_ptr(), rc_pw[0].as_ptr(), rc_pw[1].as_ptr());
        quad7!(ec_pw[0].as_ptr(), ec_pw[1].as_ptr(), ec_pw[2].as_ptr(), ec_pw[3].as_ptr());
        skip_out_128 + Self::finish_l2_b_avx2(head, [[a0_0, a0_1], [a1_0, a1_1], [a2_0, a2_1], [a3_0, a3_1]])
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe fn evaluate_acc_avx2(&self, phase: usize, acc: &PlanBAcc, globals: [i16; GLOBALS11_COUNT]) -> i32 {
        use std::arch::x86_64::*;
        let (skip_out_128, sc_pw, sd_pw, dc_pw, dd_avg, rc_pw, ec_pw) =
            self.build_l1_b_avx2(phase, acc, globals);
        let head = &self.packed[phase];
        let mut a0_0 = _mm256_setzero_si256();
        let mut a0_1 = _mm256_setzero_si256();
        let mut a1_0 = _mm256_setzero_si256();
        let mut a1_1 = _mm256_setzero_si256();
        let mut a2_0 = _mm256_setzero_si256();
        let mut a2_1 = _mm256_setzero_si256();
        let mut a3_0 = _mm256_setzero_si256();
        let mut a3_1 = _mm256_setzero_si256();

        let mask7f = _mm256_set1_epi8(0x7f);
        let mask1 = _mm256_set1_epi8(1);
        let ones16 = _mm256_set1_epi16(1);
        let mut wp = head.w2_i8.as_ptr();
        macro_rules! quad7_avx2 {
            ($p0:expr, $p1:expr, $p2:expr, $p3:expr) => {{
                for q in 0..7 {
                    let o = q * 4;
                    let w0 = _mm256_load_si256(wp.cast());
                    let w1 = _mm256_load_si256(wp.add(32).cast());
                    wp = wp.add(64);
                    macro_rules! one {
                        ($p:expr, $acc0:ident, $acc1:ident) => {
                            let u = _mm256_set1_epi32(std::ptr::read_unaligned($p.add(o) as *const i32));
                            let uh = _mm256_and_si256(_mm256_srli_epi16(u, 1), mask7f);
                            let ul = _mm256_and_si256(u, mask1);
                            let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(uh, w0), ones16);
                            let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(uh, w1), ones16);
                            let q0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ul, w0), ones16);
                            let q1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ul, w1), ones16);
                            $acc0 = _mm256_add_epi32($acc0, _mm256_add_epi32(_mm256_slli_epi32(p0, 1), q0));
                            $acc1 = _mm256_add_epi32($acc1, _mm256_add_epi32(_mm256_slli_epi32(p1, 1), q1));
                        };
                    }
                    one!($p0, a0_0, a0_1);
                    one!($p1, a1_0, a1_1);
                    one!($p2, a2_0, a2_1);
                    one!($p3, a3_0, a3_1);
                }
            }};
        }
        for d in 0..4 {
            quad7_avx2!(sc_pw[d].as_ptr(), sc_pw[(d + 1) & 3].as_ptr(), sc_pw[(d + 2) & 3].as_ptr(), sc_pw[(d + 3) & 3].as_ptr());
        }
        for d in 0..4 {
            quad7_avx2!(sd_pw[d].as_ptr(), sd_pw[(d + 1) & 3].as_ptr(), sd_pw[(d + 2) & 3].as_ptr(), sd_pw[(d + 3) & 3].as_ptr());
        }
        quad7_avx2!(dc_pw[0].as_ptr(), dc_pw[1].as_ptr(), dc_pw[2].as_ptr(), dc_pw[3].as_ptr());
        quad7_avx2!(dd_avg[0].as_ptr(), dd_avg[1].as_ptr(), dd_avg[2].as_ptr(), dd_avg[3].as_ptr());
        quad7_avx2!(rc_pw[0].as_ptr(), rc_pw[1].as_ptr(), rc_pw[0].as_ptr(), rc_pw[1].as_ptr());
        quad7_avx2!(ec_pw[0].as_ptr(), ec_pw[1].as_ptr(), ec_pw[2].as_ptr(), ec_pw[3].as_ptr());
        skip_out_128 + Self::finish_l2_b_avx2(head, [[a0_0, a0_1], [a1_0, a1_1], [a2_0, a2_1], [a3_0, a3_1]])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn transform_bb(bb: u64, rot: usize, mh: bool) -> u64 {
        let mut out = 0u64;
        let mut x = bb;
        while x != 0 {
            let sq = x.trailing_zeros() as u8;
            x &= x - 1;
            let mut t = rotate_sq(sq, rot);
            if mh {
                t = h_mirror_sq(t);
            }
            out |= 1u64 << t;
        }
        out
    }

    fn tie_d4_head(h: &mut [f32]) {
        for i in (0..PB_OFF_W2_C4).step_by(2) {
            let a = 0.5 * (h[i] + h[i + 1]);
            h[i] = a;
            h[i + 1] = a;
        }
        let w2_blk = 4 * PB_PW * PB_SECOND;
        for blk in 0..2 {
            for d in 0..4 {
                let md = if blk == 0 { (4 - d) & 3 } else { 3 - d };
                for s in 0..PB_PW {
                    for j in 0..PB_SECOND {
                        let idx = blk * w2_blk + (d * PB_PW + s) * PB_SECOND + j;
                        let midx = blk * w2_blk + (md * PB_PW + (s ^ 1)) * PB_SECOND + (j ^ 1);
                        if idx < midx {
                            let a = 0.5 * (h[PB_OFF_W2_C4 + idx] + h[PB_OFF_W2_C4 + midx]);
                            h[PB_OFF_W2_C4 + idx] = a;
                            h[PB_OFF_W2_C4 + midx] = a;
                        }
                    }
                }
            }
        }
        for s in 0..PB_LOCAL_IN {
            for j in 0..PB_SECOND {
                let idx = s * PB_SECOND + j;
                let midx = (s ^ 1) * PB_SECOND + (j ^ 1);
                if idx < midx {
                    let a = 0.5 * (h[PB_OFF_W2_LOC + idx] + h[PB_OFF_W2_LOC + midx]);
                    h[PB_OFF_W2_LOC + idx] = a;
                    h[PB_OFF_W2_LOC + midx] = a;
                }
            }
        }
        for j in (0..PB_SECOND).step_by(2) {
            let ab = 0.5 * (h[PB_OFF_B2 + j] + h[PB_OFF_B2 + j + 1]);
            h[PB_OFF_B2 + j] = ab;
            h[PB_OFF_B2 + j + 1] = ab;
            let ao = 0.5 * (h[PB_OFF_OUT + j] + h[PB_OFF_OUT + j + 1]);
            h[PB_OFF_OUT + j] = ao;
            h[PB_OFF_OUT + j + 1] = ao;
        }
    }

    #[test]
    fn plan_b_lazy_incremental_and_d4_exact_and_simd_parity() {
        let mut rng = 0xfeed_face_cafe_babeu64;
        let mut next_f = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((rng >> 32) as i32) as f32 / i32::MAX as f32) * 0.35
        };
        let mut emb = vec![0.0f32; PB_BUCKETS * PB_STATES * PB_EMB_DIM];
        for i in (0..emb.len()).step_by(17) {
            emb[i] = next_f();
        }
        let mut heads = vec![vec![0.0f32; PB_HEAD_LEN]; PHASE_COUNT];
        for h in &mut heads {
            for x in h.iter_mut() {
                *x = next_f();
            }
            for k in PB_OFF_GAMMA..PB_OFF_W2_C4 {
                h[k] = 1.0 + next_f();
            }
            tie_d4_head(h);
        }
        let net = PlanBNetwork::from_f32_canonical(&emb, &heads, EndgameOrderingHead::default()).unwrap();

        let mut board = Board::new();
        for step in 0..30 {
            let moves = board.get_moves();
            if moves == 0 {
                break;
            }
            let phase = (step + 4).min(59);
            // Evaluate all legal siblings sequentially (exercises sibling lazy incremental cache!)
            let mut m = moves;
            let mut first_child = None;
            while m != 0 {
                let sq = crate::Square::new(m.trailing_zeros() as u8).unwrap();
                m &= m - 1;
                let child = board.play(crate::Action::Place(sq)).unwrap();
                if first_child.is_none() {
                    first_child = Some(child);
                }
                let cm = child.get_moves().count_ones();
                let om = child.get_opponent_moves().count_ones();
                let lazy = net.evaluate(phase, &child, cm, om);
                let full_sc = net.evaluate_full_scalar(phase, &child, cm, om);
                assert_eq!(lazy, full_sc, "Lazy incremental != full scalar at step {step}");
            }
            // Verify exact bit-level D4 8-symmetry invariance!
            let my_m = board.get_moves().count_ones();
            let opp_m = board.get_opponent_moves().count_ones();
            let base_v = net.evaluate(phase, &board, my_m, opp_m);
            for &mh in &[false, true] {
                for rot in 0..4 {
                    let sb = Board::from_bits(
                        transform_bb(board.player_bits(), rot, mh),
                        transform_bb(board.opponent_bits(), rot, mh),
                    )
                    .unwrap();
                    let sv = net.evaluate(phase, &sb, my_m, opp_m);
                    assert_eq!(base_v, sv, "D4 invariance broken at step {step} rot={rot} mh={mh}");
                }
            }
            board = first_child.unwrap();
        }
    }
}
