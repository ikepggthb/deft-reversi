#![allow(unsafe_op_in_unsafe_fn, clippy::needless_range_loop)]
//! 純 NNUE 評価ネットワーク（`OPN4` — 案 A 基礎・6 バケット以上・線形パターン表なし・軽量 3 補助特徴）。
//!
//! 現行 14 パターン基盤のまま 60 フェーズ線形表を廃止し、1 状態 = 1 回の埋め込み参照（`i8` scale 256）
//! ＋方向共有 Pairwise CReLU ＋ 4 方向重み共有 `W2`（`AVX-VNNI` `vpdpbusd` / 飽和回避 `AVX2` / スカラー完全一致）
//! で高速推論します。
//!
//! - 対応幅: `main_dim ∈ {24, 32, 48, 56, 64}` × `skip_dim ∈ {0, 8}`
//!   - `P1`: `24 + 8 = 32B/状態`（W2 `48 -> 16`、6 バケット `107.3 MiB`）
//!   - `P2a`: `32 + 0 = 32B/状態`（W2 `64 -> 16`、6 バケット `107.3 MiB`）
//!   - `P2b`: `32 + 8 = 40B/状態`（W2 `64 -> 16`、6 バケット `134.2 MiB`）
//!   - `P3`: `56 + 8 = 64B/状態`（W2 `112 -> 16`、6 バケット `214.6 MiB`）
//! - Phase 3 拡張対応: 任意バケット数（6 / 10 / 12 等）およびオプションの Phase FiLM（`use_film`）を同一形式でサポート。

use super::{
    FEATURE_COUNT, HugeSlice, NN_OFFSETS, NN_WEIGHT_COUNT, PHASE_COUNT,
    globals11::EndgameOrderingHead,
    pen::{PEN_GLOBALS, global_inputs_with_moves},
};
use crate::Board;
use std::{
    io::{self, Read, Write},
    sync::Arc,
};

pub const OPN4_TAG: &[u8; 4] = b"OPN4";
pub const OPN4_STATES: usize = NN_WEIGHT_COUNT; // 586,116
pub const OPN4_SECOND: usize = 16;
pub const OPN4_MAX_SECOND: usize = 32;
pub const OPN4_SLOT_PATTERNS: [[usize; 7]; 2] = [
    [0, 1, 4, 8, 9, 11, 12],
    [2, 3, 5, 6, 7, 10, 13],
];
pub const OPN4_PAT_SLOT: [usize; 14] = [0, 0, 1, 1, 0, 1, 1, 1, 0, 0, 1, 0, 0, 1];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PureNnueConfig {
    pub main_dim: usize,
    pub skip_dim: usize,
    pub n_buckets: usize,
    pub use_film: bool,
    pub w2_dim: usize,
    pub n_slots: usize,
}

impl PureNnueConfig {
    pub const fn new(main_dim: usize, skip_dim: usize, n_buckets: usize, use_film: bool) -> Self {
        Self {
            main_dim,
            skip_dim,
            n_buckets,
            use_film,
            w2_dim: OPN4_SECOND,
            n_slots: 1,
        }
    }

    pub const fn with_extensions(mut self, w2_dim: usize, n_slots: usize) -> Self {
        self.w2_dim = w2_dim;
        self.n_slots = n_slots;
        self
    }

    pub const fn stride(&self) -> usize {
        self.main_dim + self.skip_dim
    }

    pub const fn pw_dim(&self) -> usize {
        self.main_dim / 2
    }

    pub const fn slot_pw(&self) -> usize {
        self.n_slots * self.pw_dim()
    }

    pub const fn w2_in(&self) -> usize {
        4 * self.slot_pw()
    }

    pub const fn off_w1_glob(&self) -> usize {
        0
    }

    pub const fn off_b1(&self) -> usize {
        self.n_slots * PEN_GLOBALS * self.main_dim
    }

    pub const fn off_gamma(&self) -> usize {
        self.off_b1() + self.n_slots * self.main_dim
    }

    pub const fn off_w2(&self) -> usize {
        self.off_gamma() + if self.use_film { self.n_slots * self.main_dim } else { 0 }
    }

    pub const fn off_b2(&self) -> usize {
        self.off_w2() + self.w2_in() * self.w2_dim
    }

    pub const fn off_out(&self) -> usize {
        self.off_b2() + self.w2_dim
    }

    pub const fn off_skip_w(&self) -> usize {
        self.off_out() + self.w2_dim
    }

    pub const fn off_bias(&self) -> usize {
        self.off_skip_w() + self.skip_dim
    }

    pub const fn head_len(&self) -> usize {
        self.off_bias() + 1
    }

    #[inline(always)]
    pub const fn bucket_of(&self, phase: usize) -> usize {
        let b = (phase * self.n_buckets) / PHASE_COUNT;
        if b < self.n_buckets {
            b
        } else {
            self.n_buckets - 1
        }
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        if !matches!(self.main_dim, 24 | 32 | 48 | 56 | 64) {
            return Err("OPN4 main_dim must be one of 24, 32, 48, 56, 64");
        }
        if !matches!(self.skip_dim, 0 | 8) {
            return Err("OPN4 skip_dim must be 0 or 8");
        }
        if self.n_buckets == 0 || self.n_buckets > PHASE_COUNT {
            return Err("OPN4 n_buckets must be in 1..=60");
        }
        if !matches!(self.w2_dim, 16 | 32) {
            return Err("OPN4 w2_dim must be 16 or 32");
        }
        if !matches!(self.n_slots, 1 | 2) {
            return Err("OPN4 n_slots must be 1 or 2");
        }
        Ok(())
    }
}

#[derive(Clone)]
#[repr(align(64))]
struct PackedHeadPure {
    /// Tile-major input-quad-major `W2`: `[o_tile][quad][16 outputs][4 inputs]` (max 256 * 32 = 8192 bytes).
    w2_i8: [i8; 256 * OPN4_MAX_SECOND],
    /// Global weights `[slot][3][64]` (`i16` at Q8 = 256, unused lanes zeroed).
    w1_glob_q256: [[[i16; 64]; PEN_GLOBALS]; 2],
    /// Layer 1 bias `[slot][64]` (`i16` at Q8 = 256).
    b1_q256: [[i16; 64]; 2],
    /// Phase FiLM channel scale `[slot][64]` (`i16` at Q13 = 8192).
    gamma_q8192: [[i16; 64]; 2],
    /// Layer 2 bias (`i32` at Q10 = 1024).
    b2_q10: [i32; OPN4_MAX_SECOND],
    /// Output weights (`i16` at Q7 = 128).
    out_i16: [i16; OPN4_MAX_SECOND],
    /// Skip weights (`i16` at Q10 = 1024).
    skip_w_q10: [i16; 8],
    w2_scale: i32,
    bias_128: i32,
}

#[derive(Clone)]
pub struct PureNnueNetwork {
    cfg: PureNnueConfig,
    /// Flat `[n_buckets * OPN4_STATES * stride]` `i8` embeddings (+ 32B safety tail for SIMD loads).
    embeddings: Arc<HugeSlice<i8>>,
    raw_heads: Vec<Vec<f32>>,
    packed: Vec<PackedHeadPure>,
    ordering_head: EndgameOrderingHead,
}

impl PureNnueNetwork {
    pub fn from_f32(
        cfg: PureNnueConfig,
        embeddings_f32: &[f32],
        heads_f32: &[Vec<f32>],
        ordering_head: EndgameOrderingHead,
    ) -> Result<Self, &'static str> {
        cfg.validate()?;
        let stride = cfg.stride();
        let total_states = cfg.n_buckets * OPN4_STATES;
        let expected_emb = total_states * stride;
        let expected_head = cfg.head_len();
        if embeddings_f32.len() != expected_emb
            || heads_f32.len() != PHASE_COUNT
            || heads_f32.iter().any(|h| h.len() != expected_head)
        {
            return Err("invalid OPN4 dimensions");
        }
        // Allocate +32 bytes tail padding so unaligned 128/256-bit SIMD loads near end never over-read.
        let mut emb = HugeSlice::new_filled(expected_emb + 32, 0i8);
        let dst = emb.as_mut_slice();
        for st in 0..total_states {
            let off = st * stride;
            for k in 0..cfg.main_dim {
                dst[off + k] = (embeddings_f32[off + k].clamp(-0.5, 0.5) * 256.0)
                    .round()
                    .clamp(-127.0, 127.0) as i8;
            }
            for k in cfg.main_dim..stride {
                dst[off + k] = (embeddings_f32[off + k].clamp(-1.0, 1.0) * 128.0)
                    .round()
                    .clamp(-127.0, 127.0) as i8;
            }
        }
        let packed = heads_f32.iter().map(|h| Self::pack_head(cfg, h)).collect();
        Ok(Self {
            cfg,
            embeddings: Arc::new(emb),
            raw_heads: heads_f32.to_vec(),
            packed,
            ordering_head,
        })
    }

    pub fn config(&self) -> PureNnueConfig {
        self.cfg
    }

    pub fn raw_heads(&self) -> &[Vec<f32>] {
        &self.raw_heads
    }

    pub fn embeddings_f32(&self) -> Vec<f32> {
        let cfg = self.cfg;
        let stride = cfg.stride();
        let total_states = cfg.n_buckets * OPN4_STATES;
        let src = self.embeddings.as_slice();
        let mut out = vec![0.0f32; total_states * stride];
        for st in 0..total_states {
            let off = st * stride;
            for k in 0..cfg.main_dim {
                out[off + k] = f32::from(src[off + k]) / 256.0;
            }
            for k in cfg.main_dim..stride {
                out[off + k] = f32::from(src[off + k]) / 128.0;
            }
        }
        out
    }

    pub fn set_ordering_head(&mut self, head: EndgameOrderingHead) {
        self.ordering_head = head;
    }

    pub fn ordering_head(&self) -> &EndgameOrderingHead {
        &self.ordering_head
    }

    fn pack_head(cfg: PureNnueConfig, h: &[f32]) -> PackedHeadPure {
        let mut w1_glob_q256 = [[[0i16; 64]; PEN_GLOBALS]; 2];
        let mut b1_q256 = [[0i16; 64]; 2];
        let mut gamma_q8192 = [[8192i16; 64]; 2];
        for slot in 0..cfg.n_slots {
            for g in 0..PEN_GLOBALS {
                let base = cfg.off_w1_glob() + (slot * PEN_GLOBALS + g) * cfg.main_dim;
                for ch in 0..cfg.main_dim {
                    w1_glob_q256[slot][g][ch] = (h[base + ch] * 256.0)
                        .round()
                        .clamp(-32767.0, 32767.0) as i16;
                }
            }
            for ch in 0..cfg.main_dim {
                b1_q256[slot][ch] = (h[cfg.off_b1() + slot * cfg.main_dim + ch] * 256.0)
                    .round()
                    .clamp(-32767.0, 32767.0) as i16;
                if cfg.use_film {
                    gamma_q8192[slot][ch] = (h[cfg.off_gamma() + slot * cfg.main_dim + ch] * 8192.0)
                        .round()
                        .clamp(-32767.0, 32767.0) as i16;
                }
            }
        }
        let w2_in = cfg.w2_in();
        let w2_dim = cfg.w2_dim;
        let n_quads = w2_in / 4;
        let w2_slice = &h[cfg.off_w2()..cfg.off_b2()];
        let max_abs = w2_slice.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let w2_scale = ((max_abs * 1024.0 / 127.0).ceil() as i32).max(1);
        let inv_scale = 1024.0 / w2_scale as f32;
        let mut w2_i8 = [0i8; 256 * OPN4_MAX_SECOND];
        for s in 0..w2_in {
            let quad = s / 4;
            let lane = s % 4;
            for j in 0..w2_dim {
                let o_tile = j / 16;
                let jt = j % 16;
                let wf = w2_slice[s * w2_dim + j];
                w2_i8[((o_tile * n_quads + quad) * 16 + jt) * 4 + lane] =
                    (wf * inv_scale).round().clamp(-127.0, 127.0) as i8;
            }
        }
        let mut b2_q10 = [0i32; OPN4_MAX_SECOND];
        let mut out_i16 = [0i16; OPN4_MAX_SECOND];
        for j in 0..w2_dim {
            b2_q10[j] = (h[cfg.off_b2() + j] * 1024.0).round() as i32;
            out_i16[j] = (h[cfg.off_out() + j] * 128.0)
                .round()
                .clamp(-32767.0, 32767.0) as i16;
        }
        let mut skip_w_q10 = [0i16; 8];
        for k in 0..cfg.skip_dim {
            skip_w_q10[k] = (h[cfg.off_skip_w() + k] * 1024.0)
                .round()
                .clamp(-32767.0, 32767.0) as i16;
        }
        let bias_128 = (h[cfg.off_bias()] * 128.0).round() as i32;
        PackedHeadPure {
            w2_i8,
            w1_glob_q256,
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
        out.write_all(OPN4_TAG)?;
        let header = [
            self.cfg.main_dim as u8,
            self.cfg.skip_dim as u8,
            self.cfg.n_buckets as u8,
            u8::from(self.cfg.use_film),
            self.cfg.w2_dim as u8,
            self.cfg.n_slots as u8,
            0,
            0,
        ];
        out.write_all(&header)?;
        let n_emb = self.cfg.n_buckets * OPN4_STATES * self.cfg.stride();
        let slice = &self.embeddings.as_slice()[..n_emb];
        // SAFETY: `&[i8]` -> `&[u8]` of identical length.
        let bytes = unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), n_emb) };
        out.write_all(bytes)?;
        for h in &self.raw_heads {
            for &v in h {
                out.write_all(&v.to_le_bytes())?;
            }
        }
        self.ordering_head.write(&mut out)
    }

    pub fn read(mut input: impl Read) -> io::Result<Self> {
        let mut header = [0u8; 8];
        input.read_exact(&mut header)?;
        let w2_dim = usize::from(header[4]);
        let n_slots = if header[5] == 0 { 1 } else { usize::from(header[5]) };
        let cfg = PureNnueConfig {
            main_dim: usize::from(header[0]),
            skip_dim: usize::from(header[1]),
            n_buckets: usize::from(header[2]),
            use_film: (header[3] & 1) != 0,
            w2_dim,
            n_slots,
        };
        cfg.validate()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let n_emb = cfg.n_buckets * OPN4_STATES * cfg.stride();
        let mut emb = HugeSlice::new_filled(n_emb + 32, 0i8);
        {
            let slice = &mut emb.as_mut_slice()[..n_emb];
            let bytes =
                unsafe { std::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<u8>(), n_emb) };
            input.read_exact(bytes)?;
        }
        let hlen = cfg.head_len();
        let mut raw_heads = Vec::with_capacity(PHASE_COUNT);
        let mut hbuf = vec![0u8; hlen * 4];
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
        let packed = raw_heads.iter().map(|h| Self::pack_head(cfg, h)).collect();
        Ok(Self {
            cfg,
            embeddings: Arc::new(emb),
            raw_heads,
            packed,
            ordering_head,
        })
    }

    #[inline(always)]
    fn globals_q15(board: &Board, my_m: u32, opp_m: u32) -> [i16; PEN_GLOBALS] {
        let g = global_inputs_with_moves(board, my_m, opp_m);
        [
            ((i32::from(g[0]) * 32767 + 63) / 127) as i16,
            ((i32::from(g[1]) * 32767 + 63) / 127) as i16,
            ((i32::from(g[2]) * 32767 + 63) / 127) as i16,
        ]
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
    pub fn evaluate(
        &self,
        phase: usize,
        board: &Board,
        indices: &[u16; FEATURE_COUNT],
        my_m: u32,
        opp_m: u32,
    ) -> i32 {
        let gq = Self::globals_q15(board, my_m, opp_m);
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            if std::arch::is_x86_feature_detected!("avxvnni") {
                return unsafe { self.dispatch_avxvnni(phase, indices, gq) };
            }
            unsafe { self.dispatch_avx2(phase, indices, gq) }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            self.evaluate_scalar(phase, indices, gq)
        }
    }

    /// 終盤軽量オーダリング専用経路（`use_pen == false` 用：`Ord-1 / Ord-2 / Ord-3`、未設定時はフル評価）。
    #[inline]
    pub fn evaluate_ordering(
        &self,
        phase: usize,
        board: &Board,
        indices: &[u16; FEATURE_COUNT],
        my_m: u32,
        opp_m: u32,
    ) -> i32 {
        match self.ordering_head.mode {
            1 if self.cfg.skip_dim == 8 => self.eval_ord1(phase, board, indices, my_m, opp_m),
            2 => self.eval_ord2(phase, board, indices, my_m, opp_m),
            3 => self.eval_ord3(phase, board, indices, my_m, opp_m),
            _ => self.evaluate(phase, board, indices, my_m, opp_m),
        }
    }

    /// スカラー参照実装（全幅・全 SIMD カーネルとのビット完全一致テスト基準）。
    pub fn evaluate_scalar(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> i32 {
        let cfg = self.cfg;
        let main_dim = cfg.main_dim;
        let skip_dim = cfg.skip_dim;
        let stride = cfg.stride();
        let pw_dim = cfg.pw_dim();
        let n_slots = cfg.n_slots;
        let slot_pw = cfg.slot_pw();
        let w2_dim = cfg.w2_dim;
        let head = &self.packed[phase];
        let bkt_off = cfg.bucket_of(phase) * OPN4_STATES;
        let emb = self.embeddings.as_slice();

        let mut base = [[0i16; 64]; 2];
        for slot in 0..n_slots {
            for ch in 0..main_dim {
                let mut b = head.b1_q256[slot][ch];
                for g in 0..PEN_GLOBALS {
                    b = b.wrapping_add(Self::mulhrs_i16(gq[g], head.w1_glob_q256[slot][g][ch]));
                }
                base[slot][ch] = b;
            }
        }

        let mut pw = [[0u8; 64]; 4];
        let mut skip_sum = [0i16; 8];
        for r in 0..4 {
            let mut acc = [[0i16; 64]; 2];
            for pat in 0..14 {
                let slot = if n_slots == 1 { 0 } else { OPN4_PAT_SLOT[pat] };
                let st = bkt_off + NN_OFFSETS[pat] + usize::from(indices[pat * 4 + r]);
                let row = &emb[st * stride..st * stride + stride];
                for k in 0..main_dim {
                    acc[slot][k] = acc[slot][k].wrapping_add(i16::from(row[k]));
                }
                for k in 0..skip_dim {
                    skip_sum[k] = skip_sum[k].wrapping_add(i16::from(row[main_dim + k]));
                }
            }
            for slot in 0..n_slots {
                let mut pre = [0i16; 64];
                if cfg.use_film {
                    for k in 0..main_dim {
                        pre[k] = Self::mulhrs_i16(acc[slot][k].wrapping_shl(2), head.gamma_q8192[slot][k])
                            .wrapping_add(base[slot][k]);
                    }
                } else {
                    for k in 0..main_dim {
                        pre[k] = acc[slot][k].wrapping_add(base[slot][k]);
                    }
                }
                for j in 0..pw_dim {
                    pw[r][slot * pw_dim + j] = Self::pw_q8(pre[j], pre[j + pw_dim]);
                }
            }
        }

        let skip_out_128 = if skip_dim == 8 {
            let mut sa = 0i32;
            for k in 0..8 {
                sa += i32::from(skip_sum[k]) * i32::from(head.skip_w_q10[k]);
            }
            (sa + 512) >> 10
        } else {
            0
        };

        let q_per_dir = slot_pw / 4;
        let n_quads = 4 * q_per_dir;
        let mut out_acc = 0i32;
        for r in 0..4 {
            let mut l2 = [0i32; OPN4_MAX_SECOND];
            let mut q_idx = 0usize;
            for d in 0..4 {
                let src = &pw[(d + r) & 3];
                for q in 0..q_per_dir {
                    let u0 = i32::from(src[q * 4]);
                    let u1 = i32::from(src[q * 4 + 1]);
                    let u2 = i32::from(src[q * 4 + 2]);
                    let u3 = i32::from(src[q * 4 + 3]);
                    for j in 0..w2_dim {
                        let o_tile = j / 16;
                        let jt = j % 16;
                        let w = &head.w2_i8[((o_tile * n_quads + q_idx) * 16 + jt) * 4..][..4];
                        l2[j] += u0 * i32::from(w[0])
                            + u1 * i32::from(w[1])
                            + u2 * i32::from(w[2])
                            + u3 * i32::from(w[3]);
                    }
                    q_idx += 1;
                }
            }
            for j in 0..w2_dim {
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
    unsafe fn dispatch_avxvnni(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> i32 {
        match (
            self.cfg.main_dim,
            self.cfg.skip_dim,
            self.cfg.use_film,
            self.cfg.n_slots,
            self.cfg.w2_dim,
        ) {
            (24, 8, false, 1, 16) => self.eval_avxvnni::<24, 8, false, 1, 16>(phase, indices, gq),
            (24, 8, true, 1, 16) => self.eval_avxvnni::<24, 8, true, 1, 16>(phase, indices, gq),
            (32, 0, false, 1, 16) => self.eval_avxvnni::<32, 0, false, 1, 16>(phase, indices, gq),
            (32, 0, true, 1, 16) => self.eval_avxvnni::<32, 0, true, 1, 16>(phase, indices, gq),
            (32, 8, false, 1, 16) => self.eval_avxvnni::<32, 8, false, 1, 16>(phase, indices, gq),
            (32, 8, true, 1, 16) => self.eval_avxvnni::<32, 8, true, 1, 16>(phase, indices, gq),
            (32, 8, false, 2, 16) => self.eval_avxvnni::<32, 8, false, 2, 16>(phase, indices, gq),
            (32, 8, false, 1, 32) => self.eval_avxvnni::<32, 8, false, 1, 32>(phase, indices, gq),
            (32, 8, false, 2, 32) => self.eval_avxvnni::<32, 8, false, 2, 32>(phase, indices, gq),
            (48, 8, false, 1, 16) => self.eval_avxvnni::<48, 8, false, 1, 16>(phase, indices, gq),
            (48, 8, true, 1, 16) => self.eval_avxvnni::<48, 8, true, 1, 16>(phase, indices, gq),
            (56, 8, false, 1, 16) => self.eval_avxvnni::<56, 8, false, 1, 16>(phase, indices, gq),
            (56, 8, true, 1, 16) => self.eval_avxvnni::<56, 8, true, 1, 16>(phase, indices, gq),
            (56, 8, false, 2, 16) => self.eval_avxvnni::<56, 8, false, 2, 16>(phase, indices, gq),
            (56, 8, false, 1, 32) => self.eval_avxvnni::<56, 8, false, 1, 32>(phase, indices, gq),
            (56, 8, false, 2, 32) => self.eval_avxvnni::<56, 8, false, 2, 32>(phase, indices, gq),
            (64, 0, false, 1, 16) => self.eval_avxvnni::<64, 0, false, 1, 16>(phase, indices, gq),
            (64, 0, true, 1, 16) => self.eval_avxvnni::<64, 0, true, 1, 16>(phase, indices, gq),
            _ => self.evaluate_scalar(phase, indices, gq),
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn dispatch_avx2(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> i32 {
        match (
            self.cfg.main_dim,
            self.cfg.skip_dim,
            self.cfg.use_film,
            self.cfg.n_slots,
            self.cfg.w2_dim,
        ) {
            (24, 8, false, 1, 16) => self.eval_avx2::<24, 8, false, 1, 16>(phase, indices, gq),
            (24, 8, true, 1, 16) => self.eval_avx2::<24, 8, true, 1, 16>(phase, indices, gq),
            (32, 0, false, 1, 16) => self.eval_avx2::<32, 0, false, 1, 16>(phase, indices, gq),
            (32, 0, true, 1, 16) => self.eval_avx2::<32, 0, true, 1, 16>(phase, indices, gq),
            (32, 8, false, 1, 16) => self.eval_avx2::<32, 8, false, 1, 16>(phase, indices, gq),
            (32, 8, true, 1, 16) => self.eval_avx2::<32, 8, true, 1, 16>(phase, indices, gq),
            (32, 8, false, 2, 16) => self.eval_avx2::<32, 8, false, 2, 16>(phase, indices, gq),
            (32, 8, false, 1, 32) => self.eval_avx2::<32, 8, false, 1, 32>(phase, indices, gq),
            (32, 8, false, 2, 32) => self.eval_avx2::<32, 8, false, 2, 32>(phase, indices, gq),
            (48, 8, false, 1, 16) => self.eval_avx2::<48, 8, false, 1, 16>(phase, indices, gq),
            (48, 8, true, 1, 16) => self.eval_avx2::<48, 8, true, 1, 16>(phase, indices, gq),
            (56, 8, false, 1, 16) => self.eval_avx2::<56, 8, false, 1, 16>(phase, indices, gq),
            (56, 8, true, 1, 16) => self.eval_avx2::<56, 8, true, 1, 16>(phase, indices, gq),
            (56, 8, false, 2, 16) => self.eval_avx2::<56, 8, false, 2, 16>(phase, indices, gq),
            (56, 8, false, 1, 32) => self.eval_avx2::<56, 8, false, 1, 32>(phase, indices, gq),
            (56, 8, false, 2, 32) => self.eval_avx2::<56, 8, false, 2, 32>(phase, indices, gq),
            (64, 0, false, 1, 16) => self.eval_avx2::<64, 0, false, 1, 16>(phase, indices, gq),
            (64, 0, true, 1, 16) => self.eval_avx2::<64, 0, true, 1, 16>(phase, indices, gq),
            _ => self.evaluate_scalar(phase, indices, gq),
        }
    }

    /// Zero-spill AVX2 L1 gather (1 or 2 spatial slots) + optional FiLM + register-only Pairwise CReLU!
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn build_l1_avx2<const MAIN: usize, const SKIP: usize, const FILM: bool, const SLOTS: usize>(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> ([i16; 8], i32, [[u8; 64]; 4]) {
        use std::arch::x86_64::*;
        let head = &self.packed[phase];
        let bkt_off = self.cfg.bucket_of(phase) * OPN4_STATES;
        let stride = MAIN + SKIP;
        let emb_base = self.embeddings.as_slice().as_ptr().add(bkt_off * stride);

        let g0 = _mm256_set1_epi16(gq[0]);
        let g1 = _mm256_set1_epi16(gq[1]);
        let g2 = _mm256_set1_epi16(gq[2]);
        let c0 = _mm256_setzero_si256();
        let c255 = _mm256_set1_epi16(255);
        let c128 = _mm256_set1_epi16(128);

        let load_base = |slot: usize, off: usize| -> __m256i {
            let mut b = _mm256_loadu_si256(head.b1_q256[slot].as_ptr().add(off).cast());
            b = _mm256_add_epi16(b, _mm256_mulhrs_epi16(g0, _mm256_loadu_si256(head.w1_glob_q256[slot][0].as_ptr().add(off).cast())));
            b = _mm256_add_epi16(b, _mm256_mulhrs_epi16(g1, _mm256_loadu_si256(head.w1_glob_q256[slot][1].as_ptr().add(off).cast())));
            b = _mm256_add_epi16(b, _mm256_mulhrs_epi16(g2, _mm256_loadu_si256(head.w1_glob_q256[slot][2].as_ptr().add(off).cast())));
            b
        };
        let act = |x: __m256i, gm: __m256i, bk: __m256i| -> __m256i {
            let p = if FILM {
                _mm256_add_epi16(_mm256_mulhrs_epi16(_mm256_slli_epi16(x, 2), gm), bk)
            } else {
                _mm256_add_epi16(x, bk)
            };
            _mm256_min_epi16(_mm256_max_epi16(p, c0), c255)
        };

        let mut pw = [[0u8; 64]; 4];
        let mut skip_v = _mm_setzero_si128();
        let pw_dim = MAIN / 2;

        for slot in 0..SLOTS {
            let bk0 = load_base(slot, 0);
            let bk1 = load_base(slot, 16);
            let bk2 = if MAIN > 32 { load_base(slot, 32) } else { c0 };
            let bk3 = if MAIN > 48 { load_base(slot, 48) } else { c0 };

            let gm0 = if FILM { _mm256_loadu_si256(head.gamma_q8192[slot].as_ptr().cast()) } else { c0 };
            let gm1 = if FILM { _mm256_loadu_si256(head.gamma_q8192[slot].as_ptr().add(16).cast()) } else { c0 };
            let gm2 = if FILM && MAIN > 32 { _mm256_loadu_si256(head.gamma_q8192[slot].as_ptr().add(32).cast()) } else { c0 };
            let gm3 = if FILM && MAIN > 48 { _mm256_loadu_si256(head.gamma_q8192[slot].as_ptr().add(48).cast()) } else { c0 };

            let pat_list: &[usize] = if SLOTS == 1 {
                &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
            } else {
                &OPN4_SLOT_PATTERNS[slot]
            };

            for r in 0..4 {
                let mut a0 = c0;
                let mut a1 = c0;
                let mut a2 = c0;
                let mut a3 = c0;
                let mut sk_r = _mm_setzero_si128();

                for &pat in pat_list {
                    let idx = usize::from(*indices.get_unchecked(pat * 4 + r));
                    let ptr = emb_base.add((NN_OFFSETS[pat] + idx) * stride);
                    a0 = _mm256_add_epi16(a0, _mm256_cvtepi8_epi16(_mm_loadu_si128(ptr.cast())));
                    if (MAIN == 24 && SKIP == 8) || (MAIN == 32 && SKIP == 0) {
                        a1 = _mm256_add_epi16(a1, _mm256_cvtepi8_epi16(_mm_loadu_si128(ptr.add(16).cast())));
                    } else if MAIN == 32 && SKIP == 8 {
                        a1 = _mm256_add_epi16(a1, _mm256_cvtepi8_epi16(_mm_loadu_si128(ptr.add(16).cast())));
                        sk_r = _mm_add_epi16(sk_r, _mm_cvtepi8_epi16(_mm_loadl_epi64(ptr.add(32).cast())));
                    } else if MAIN == 48 && SKIP == 8 {
                        a1 = _mm256_add_epi16(a1, _mm256_cvtepi8_epi16(_mm_loadu_si128(ptr.add(16).cast())));
                        a2 = _mm256_add_epi16(a2, _mm256_cvtepi8_epi16(_mm_loadu_si128(ptr.add(32).cast())));
                        sk_r = _mm_add_epi16(sk_r, _mm_cvtepi8_epi16(_mm_loadl_epi64(ptr.add(48).cast())));
                    } else if (MAIN == 56 && SKIP == 8) || (MAIN == 64 && SKIP == 0) {
                        a1 = _mm256_add_epi16(a1, _mm256_cvtepi8_epi16(_mm_loadu_si128(ptr.add(16).cast())));
                        a2 = _mm256_add_epi16(a2, _mm256_cvtepi8_epi16(_mm_loadu_si128(ptr.add(32).cast())));
                        a3 = _mm256_add_epi16(a3, _mm256_cvtepi8_epi16(_mm_loadu_si128(ptr.add(48).cast())));
                    }
                }

                let dst_ptr = pw[r].as_mut_ptr().add(slot * pw_dim);
                if MAIN == 24 && SKIP == 8 {
                    skip_v = _mm_add_epi16(skip_v, _mm256_extracti128_si256(a1, 1));
                    let p0 = act(a0, gm0, bk0);
                    let p1 = act(a1, gm1, bk1);
                    let p0_lo = _mm256_castsi256_si128(p0);
                    let p0_hi = _mm256_extracti128_si256(p0, 1);
                    let p1_lo = _mm256_castsi256_si128(p1);
                    let hi0 = _mm_alignr_epi8(p1_lo, p0_hi, 8);
                    let hi1 = _mm_srli_si128(p1_lo, 8);
                    let lo_v = _mm256_set_m128i(p0_hi, p0_lo);
                    let hi_v = _mm256_set_m128i(hi1, hi0);
                    let m = _mm256_srli_epi16(_mm256_adds_epu16(_mm256_mullo_epi16(lo_v, hi_v), c128), 8);
                    let pk = _mm256_packus_epi16(m, c0);
                    let bytes16 = _mm_unpacklo_epi64(_mm256_castsi256_si128(pk), _mm256_extracti128_si256(pk, 1));
                    _mm_storeu_si128(dst_ptr.cast(), bytes16);
                } else if MAIN == 32 {
                    if SKIP == 8 {
                        skip_v = _mm_add_epi16(skip_v, sk_r);
                    }
                    let p0 = act(a0, gm0, bk0);
                    let p1 = act(a1, gm1, bk1);
                    let m = _mm256_srli_epi16(_mm256_adds_epu16(_mm256_mullo_epi16(p0, p1), c128), 8);
                    let pk = _mm256_packus_epi16(m, c0);
                    let bytes16 = _mm_unpacklo_epi64(_mm256_castsi256_si128(pk), _mm256_extracti128_si256(pk, 1));
                    _mm_storeu_si128(dst_ptr.cast(), bytes16);
                } else if MAIN == 48 {
                    if SKIP == 8 {
                        skip_v = _mm_add_epi16(skip_v, sk_r);
                    }
                    let p0 = act(a0, gm0, bk0);
                    let p1 = act(a1, gm1, bk1);
                    let p2 = act(a2, gm2, bk2);
                    let hi0 = _mm256_permute2x128_si256(p1, p2, 0x21);
                    let m0 = _mm256_srli_epi16(_mm256_adds_epu16(_mm256_mullo_epi16(p0, hi0), c128), 8);
                    let m1 = _mm_srli_epi16(
                        _mm_adds_epu16(
                            _mm_mullo_epi16(_mm256_castsi256_si128(p1), _mm256_extracti128_si256(p2, 1)),
                            _mm_set1_epi16(128),
                        ),
                        8,
                    );
                    let pk0 = _mm256_packus_epi16(m0, c0);
                    let bytes16 = _mm_unpacklo_epi64(_mm256_castsi256_si128(pk0), _mm256_extracti128_si256(pk0, 1));
                    _mm_storeu_si128(dst_ptr.cast(), bytes16);
                    let pk1 = _mm_packus_epi16(m1, _mm_setzero_si128());
                    std::ptr::copy_nonoverlapping(&pk1 as *const __m128i as *const u8, dst_ptr.add(16), 8);
                } else if MAIN == 56 && SKIP == 8 {
                    skip_v = _mm_add_epi16(skip_v, _mm256_extracti128_si256(a3, 1));
                    let p0 = act(a0, gm0, bk0);
                    let p1 = act(a1, gm1, bk1);
                    let p2 = act(a2, gm2, bk2);
                    let p3 = act(a3, gm3, bk3);
                    let p1_hi = _mm256_extracti128_si256(p1, 1);
                    let p2_lo = _mm256_castsi256_si128(p2);
                    let p2_hi = _mm256_extracti128_si256(p2, 1);
                    let p3_lo = _mm256_castsi256_si128(p3);
                    let hi0 = _mm256_set_m128i(_mm_alignr_epi8(p2_hi, p2_lo, 8), _mm_alignr_epi8(p2_lo, p1_hi, 8));
                    let hi1 = _mm256_set_m128i(_mm_srli_si128(p3_lo, 8), _mm_alignr_epi8(p3_lo, p2_hi, 8));
                    let m0 = _mm256_srli_epi16(_mm256_adds_epu16(_mm256_mullo_epi16(p0, hi0), c128), 8);
                    let m1 = _mm256_srli_epi16(_mm256_adds_epu16(_mm256_mullo_epi16(p1, hi1), c128), 8);
                    let pk = _mm256_permute4x64_epi64(_mm256_packus_epi16(m0, m1), 0xD8);
                    _mm256_storeu_si256(dst_ptr.cast(), pk);
                } else if MAIN == 64 && SKIP == 0 {
                    let p0 = act(a0, gm0, bk0);
                    let p1 = act(a1, gm1, bk1);
                    let p2 = act(a2, gm2, bk2);
                    let p3 = act(a3, gm3, bk3);
                    let m0 = _mm256_srli_epi16(_mm256_adds_epu16(_mm256_mullo_epi16(p0, p2), c128), 8);
                    let m1 = _mm256_srli_epi16(_mm256_adds_epu16(_mm256_mullo_epi16(p1, p3), c128), 8);
                    let pk = _mm256_permute4x64_epi64(_mm256_packus_epi16(m0, m1), 0xD8);
                    _mm256_storeu_si256(dst_ptr.cast(), pk);
                }
            }
        }

        let mut skip_sum = [0i16; 8];
        let skip_out_128 = if SKIP == 8 {
            _mm_storeu_si128(skip_sum.as_mut_ptr().cast(), skip_v);
            let sw = _mm_loadu_si128(head.skip_w_q10.as_ptr().cast());
            let sp = _mm_madd_epi16(skip_v, sw);
            let sp2 = _mm_add_epi32(sp, _mm_srli_si128(sp, 8));
            let sp1 = _mm_add_epi32(sp2, _mm_srli_si128(sp2, 4));
            (_mm_cvtsi128_si32(sp1) + 512) >> 10
        } else {
            0
        };
        (skip_sum, skip_out_128, pw)
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn finish_l2_tile_avx2(
        head: &PackedHeadPure,
        accs: [[std::arch::x86_64::__m256i; 2]; 4],
        o_tile: usize,
    ) -> i32 {
        use std::arch::x86_64::*;
        let off = o_tile * 16;
        let sc = _mm256_set1_epi32(head.w2_scale);
        let b2_0 = _mm256_loadu_si256(head.b2_q10.as_ptr().add(off).cast());
        let b2_1 = _mm256_loadu_si256(head.b2_q10.as_ptr().add(off + 8).cast());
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
        let ow0 = _mm256_cvtepi16_epi32(_mm_loadu_si128(head.out_i16.as_ptr().add(off).cast()));
        let ow1 = _mm256_cvtepi16_epi32(_mm_loadu_si128(head.out_i16.as_ptr().add(off + 8).cast()));
        let prod = _mm256_add_epi32(_mm256_mullo_epi32(sum0, ow0), _mm256_mullo_epi32(sum1, ow1));
        let lo = _mm256_castsi256_si128(prod);
        let hi = _mm256_extracti128_si256(prod, 1);
        let s4 = _mm_add_epi32(lo, hi);
        let s2 = _mm_add_epi32(s4, _mm_srli_si128(s4, 8));
        let s1 = _mm_add_epi32(s2, _mm_srli_si128(s2, 4));
        _mm_cvtsi128_si32(s1)
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn eval_avxvnni<
        const MAIN: usize,
        const SKIP: usize,
        const FILM: bool,
        const SLOTS: usize,
        const W2: usize,
    >(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> i32 {
        use std::arch::x86_64::*;
        let (_, skip_out_128, pw) =
            self.build_l1_avx2::<MAIN, SKIP, FILM, SLOTS>(phase, indices, gq);
        let head = &self.packed[phase];
        let q_per_dir = (SLOTS * MAIN) / 8;
        let mut wp = head.w2_i8.as_ptr();
        let mut out_acc = 0i32;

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

        for o_tile in 0..(W2 / 16) {
            let mut a0_0 = _mm256_setzero_si256();
            let mut a0_1 = _mm256_setzero_si256();
            let mut a1_0 = _mm256_setzero_si256();
            let mut a1_1 = _mm256_setzero_si256();
            let mut a2_0 = _mm256_setzero_si256();
            let mut a2_1 = _mm256_setzero_si256();
            let mut a3_0 = _mm256_setzero_si256();
            let mut a3_1 = _mm256_setzero_si256();
            for d in 0..4 {
                let p0 = pw[d].as_ptr();
                let p1 = pw[(d + 1) & 3].as_ptr();
                let p2 = pw[(d + 2) & 3].as_ptr();
                let p3 = pw[(d + 3) & 3].as_ptr();
                for q in 0..q_per_dir {
                    let o = q * 4;
                    let w0 = _mm256_load_si256(wp.cast());
                    let w1 = _mm256_load_si256(wp.add(32).cast());
                    wp = wp.add(64);
                    let u0 = _mm256_set1_epi32(std::ptr::read_unaligned(p0.add(o) as *const i32));
                    let u1 = _mm256_set1_epi32(std::ptr::read_unaligned(p1.add(o) as *const i32));
                    let u2 = _mm256_set1_epi32(std::ptr::read_unaligned(p2.add(o) as *const i32));
                    let u3 = _mm256_set1_epi32(std::ptr::read_unaligned(p3.add(o) as *const i32));
                    dpbusd!(a0_0, u0, w0); dpbusd!(a0_1, u0, w1);
                    dpbusd!(a1_0, u1, w0); dpbusd!(a1_1, u1, w1);
                    dpbusd!(a2_0, u2, w0); dpbusd!(a2_1, u2, w1);
                    dpbusd!(a3_0, u3, w0); dpbusd!(a3_1, u3, w1);
                }
            }
            out_acc += Self::finish_l2_tile_avx2(
                head,
                [[a0_0, a0_1], [a1_0, a1_1], [a2_0, a2_1], [a3_0, a3_1]],
                o_tile,
            );
        }
        skip_out_128 + ((out_acc + 512) >> 10) + head.bias_128
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe fn eval_avx2<
        const MAIN: usize,
        const SKIP: usize,
        const FILM: bool,
        const SLOTS: usize,
        const W2: usize,
    >(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> i32 {
        use std::arch::x86_64::*;
        let (_, skip_out_128, pw) =
            self.build_l1_avx2::<MAIN, SKIP, FILM, SLOTS>(phase, indices, gq);
        let head = &self.packed[phase];
        let mask7f = _mm256_set1_epi8(0x7f);
        let mask1 = _mm256_set1_epi8(1);
        let ones16 = _mm256_set1_epi16(1);
        let q_per_dir = (SLOTS * MAIN) / 8;
        let mut wp = head.w2_i8.as_ptr();
        let mut out_acc = 0i32;

        for o_tile in 0..(W2 / 16) {
            let mut a0_0 = _mm256_setzero_si256();
            let mut a0_1 = _mm256_setzero_si256();
            let mut a1_0 = _mm256_setzero_si256();
            let mut a1_1 = _mm256_setzero_si256();
            let mut a2_0 = _mm256_setzero_si256();
            let mut a2_1 = _mm256_setzero_si256();
            let mut a3_0 = _mm256_setzero_si256();
            let mut a3_1 = _mm256_setzero_si256();
            for d in 0..4 {
                let p0 = pw[d].as_ptr();
                let p1 = pw[(d + 1) & 3].as_ptr();
                let p2 = pw[(d + 2) & 3].as_ptr();
                let p3 = pw[(d + 3) & 3].as_ptr();
                for q in 0..q_per_dir {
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
                    one!(p0, a0_0, a0_1);
                    one!(p1, a1_0, a1_1);
                    one!(p2, a2_0, a2_1);
                    one!(p3, a3_0, a3_1);
                }
            }
            out_acc += Self::finish_l2_tile_avx2(
                head,
                [[a0_0, a0_1], [a1_0, a1_1], [a2_0, a2_1], [a3_0, a3_1]],
                o_tile,
            );
        }
        skip_out_128 + ((out_acc + 512) >> 10) + head.bias_128
    }

    fn build_l1_scalar_ord(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> ([i16; 8], [[u8; 64]; 4]) {
        let cfg = self.cfg;
        let main_dim = cfg.main_dim;
        let skip_dim = cfg.skip_dim;
        let stride = cfg.stride();
        let pw_dim = cfg.pw_dim();
        let n_slots = cfg.n_slots;
        let head = &self.packed[phase];
        let bkt_off = cfg.bucket_of(phase) * OPN4_STATES;
        let emb = self.embeddings.as_slice();
        let mut base = [[0i16; 64]; 2];
        for slot in 0..n_slots {
            for ch in 0..main_dim {
                let mut b = head.b1_q256[slot][ch];
                for g in 0..PEN_GLOBALS {
                    b = b.wrapping_add(Self::mulhrs_i16(gq[g], head.w1_glob_q256[slot][g][ch]));
                }
                base[slot][ch] = b;
            }
        }
        let mut pw = [[0u8; 64]; 4];
        let mut skip_sum = [0i16; 8];
        for r in 0..4 {
            let mut acc = [[0i16; 64]; 2];
            for pat in 0..14 {
                let slot = if n_slots == 1 { 0 } else { OPN4_PAT_SLOT[pat] };
                let st = bkt_off + NN_OFFSETS[pat] + usize::from(indices[pat * 4 + r]);
                let row = &emb[st * stride..st * stride + stride];
                for k in 0..main_dim {
                    acc[slot][k] = acc[slot][k].wrapping_add(i16::from(row[k]));
                }
                for k in 0..skip_dim {
                    skip_sum[k] = skip_sum[k].wrapping_add(i16::from(row[main_dim + k]));
                }
            }
            for slot in 0..n_slots {
                let mut pre = [0i16; 64];
                if cfg.use_film {
                    for k in 0..main_dim {
                        pre[k] = Self::mulhrs_i16(acc[slot][k].wrapping_shl(2), head.gamma_q8192[slot][k])
                            .wrapping_add(base[slot][k]);
                    }
                } else {
                    for k in 0..main_dim {
                        pre[k] = acc[slot][k].wrapping_add(base[slot][k]);
                    }
                }
                for j in 0..pw_dim {
                    pw[r][slot * pw_dim + j] = Self::pw_q8(pre[j], pre[j + pw_dim]);
                }
            }
        }
        (skip_sum, pw)
    }

    /// 終盤軽量オーダリング専用ヘッド学習用: 指定 `mode` (`1`, `2`, `3`) の実数特徴量ベクトルを抽出します。
    #[cfg(feature = "tuning")]
    pub fn extract_ord_features(&self, phase: usize, board: &Board, mode: u8) -> Vec<f64> {
        let st = super::EvalState::from_board(*board);
        let idx: &[u16; FEATURE_COUNT] = st.current_indices()[..FEATURE_COUNT].try_into().unwrap();
        let my_m = board.get_moves().count_ones();
        let opp_m = board.get_opponent_moves().count_ones();
        let g = global_inputs_with_moves(board, my_m, opp_m);
        let gq = Self::globals_q15(board, my_m, opp_m);
        let cfg = self.cfg;
        let stride = cfg.stride();
        let bkt_off = cfg.bucket_of(phase) * OPN4_STATES;
        let emb = self.embeddings.as_slice();

        let mut emb_sum = [0i32; 72];
        for pat in 0..14 {
            let off = NN_OFFSETS[pat];
            for r in 0..4 {
                let s = bkt_off + off + usize::from(idx[pat * 4 + r]);
                let row = &emb[s * stride..s * stride + stride];
                for k in 0..stride {
                    emb_sum[k] += i32::from(row[k]);
                }
            }
        }
        let mut out = Vec::new();
        match mode {
            1 => {
                for k in 0..cfg.skip_dim {
                    out.push(emb_sum[cfg.main_dim + k] as f64 / 128.0);
                }
            }
            2 => {
                for k in 0..cfg.main_dim {
                    out.push(emb_sum[k] as f64 / 256.0);
                }
                for k in 0..cfg.skip_dim {
                    out.push(emb_sum[cfg.main_dim + k] as f64 / 128.0);
                }
            }
            3 => {
                let (skip_sum, pw) = self.build_l1_scalar_ord(phase, idx, gq);
                for k in 0..cfg.skip_dim {
                    out.push(f64::from(skip_sum[k]) / 128.0);
                }
                for j in 0..cfg.slot_pw() {
                    let s = i32::from(pw[0][j]) + i32::from(pw[1][j]) + i32::from(pw[2][j]) + i32::from(pw[3][j]);
                    out.push(s as f64 / 256.0);
                }
            }
            _ => {}
        }
        for &gv in &g {
            out.push(f64::from(gv) / 127.0);
        }
        out
    }

    fn eval_ord1(
        &self,
        phase: usize,
        board: &Board,
        indices: &[u16; FEATURE_COUNT],
        my_m: u32,
        opp_m: u32,
    ) -> i32 {
        let oh = &self.ordering_head;
        let cfg = self.cfg;
        let stride = cfg.stride();
        let bkt_off = cfg.bucket_of(phase) * OPN4_STATES;
        let emb = self.embeddings.as_slice();
        let mut skip_sum = [0i16; 8];
        for pat in 0..14 {
            let off = NN_OFFSETS[pat];
            for r in 0..4 {
                let s = bkt_off + off + usize::from(indices[pat * 4 + r]);
                let base = s * stride + cfg.main_dim;
                for k in 0..8 {
                    skip_sum[k] = skip_sum[k].wrapping_add(i16::from(emb[base + k]));
                }
            }
        }
        let g = global_inputs_with_moves(board, my_m, opp_m);
        let mut sacc = 0i32;
        for k in 0..8 {
            sacc += i32::from(skip_sum[k]) * i32::from(oh.weights[k]);
        }
        let mut gacc = 0i32;
        for i in 0..PEN_GLOBALS {
            let g10 = (i32::from(g[i]) * 1024 + 63) / 127;
            gacc += g10 * i32::from(oh.weights[8 + i]);
        }
        ((sacc + 512) >> 10) + ((gacc + 4096) >> 13) + oh.bias
    }

    fn eval_ord2(
        &self,
        phase: usize,
        board: &Board,
        indices: &[u16; FEATURE_COUNT],
        my_m: u32,
        opp_m: u32,
    ) -> i32 {
        let oh = &self.ordering_head;
        let cfg = self.cfg;
        let stride = cfg.stride();
        let bkt_off = cfg.bucket_of(phase) * OPN4_STATES;
        let emb = self.embeddings.as_slice();
        let mut sum = [0i16; 72];
        for pat in 0..14 {
            let off = NN_OFFSETS[pat];
            for r in 0..4 {
                let s = bkt_off + off + usize::from(indices[pat * 4 + r]);
                let row = &emb[s * stride..s * stride + stride];
                for k in 0..stride {
                    sum[k] = sum[k].wrapping_add(i16::from(row[k]));
                }
            }
        }
        let g = global_inputs_with_moves(board, my_m, opp_m);
        let mut macc = 0i32;
        for k in 0..cfg.main_dim {
            macc += i32::from(sum[k]) * i32::from(oh.weights[k]);
        }
        let mut sacc = 0i32;
        for k in 0..cfg.skip_dim {
            sacc += i32::from(sum[cfg.main_dim + k]) * i32::from(oh.weights[cfg.main_dim + k]);
        }
        let mut gacc = 0i32;
        for i in 0..PEN_GLOBALS {
            let g10 = (i32::from(g[i]) * 1024 + 63) / 127;
            gacc += g10 * i32::from(oh.weights[stride + i]);
        }
        ((macc + 1024) >> 11) + ((sacc + 512) >> 10) + ((gacc + 4096) >> 13) + oh.bias
    }

    fn eval_ord3(
        &self,
        phase: usize,
        board: &Board,
        indices: &[u16; FEATURE_COUNT],
        my_m: u32,
        opp_m: u32,
    ) -> i32 {
        let oh = &self.ordering_head;
        let cfg = self.cfg;
        let g = global_inputs_with_moves(board, my_m, opp_m);
        let gq = Self::globals_q15(board, my_m, opp_m);
        let (skip_sum, pw) = self.build_l1_scalar_ord(phase, indices, gq);
        let mut sacc = 0i32;
        for k in 0..cfg.skip_dim {
            sacc += i32::from(skip_sum[k]) * i32::from(oh.weights[k]);
        }
        let mut pacc = 0i32;
        let slot_pw = cfg.slot_pw();
        for j in 0..slot_pw {
            let s = i32::from(pw[0][j]) + i32::from(pw[1][j]) + i32::from(pw[2][j]) + i32::from(pw[3][j]);
            pacc += s * i32::from(oh.weights[cfg.skip_dim + j]);
        }
        let mut gacc = 0i32;
        for i in 0..PEN_GLOBALS {
            let g10 = (i32::from(g[i]) * 1024 + 63) / 127;
            gacc += g10 * i32::from(oh.weights[cfg.skip_dim + slot_pw + i]);
        }
        ((sacc + 512) >> 10) + ((pacc + 1024) >> 11) + ((gacc + 4096) >> 13) + oh.bias
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::evaluation::{EvalState, phase_of};

    #[test]
    fn opn4_all_widths_simd_matches_scalar_bit_exactly() {
        let configs = [
            PureNnueConfig::new(24, 8, 6, false),
            PureNnueConfig::new(32, 0, 6, false),
            PureNnueConfig::new(32, 8, 6, false),
            PureNnueConfig::new(56, 8, 6, false),
            PureNnueConfig::new(32, 0, 6, true),
            PureNnueConfig::new(56, 8, 10, true),
            PureNnueConfig::new(32, 8, 6, false).with_extensions(16, 2),
            PureNnueConfig::new(56, 8, 6, false).with_extensions(16, 2),
            PureNnueConfig::new(56, 8, 6, false).with_extensions(32, 1),
            PureNnueConfig::new(56, 8, 6, false).with_extensions(32, 2),
        ];
        for cfg in configs {
            let stride = cfg.stride();
            let mut emb = vec![0.0f32; cfg.n_buckets * OPN4_STATES * stride];
            let mut rng = 0x517cc1b727220a95u64 ^ (cfg.main_dim as u64);
            let mut next_f = || -> f32 {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                ((rng & 0xffff) as f32 / 32768.0 - 1.0) * 0.45
            };
            // Populate active entries across all patterns
            for s in 0..(cfg.n_buckets * OPN4_STATES) {
                if (s & 63) == 0 || s < 4096 {
                    for k in 0..stride {
                        emb[s * stride + k] = next_f();
                    }
                }
            }
            let hlen = cfg.head_len();
            let heads: Vec<Vec<f32>> = (0..PHASE_COUNT)
                .map(|_| (0..hlen).map(|_| next_f() * 2.0).collect())
                .collect();
            let net = PureNnueNetwork::from_f32(cfg, &emb, &heads, EndgameOrderingHead::default())
                .unwrap();

            // Round-trip serialization check
            let mut buf = Vec::new();
            net.write(&mut buf).unwrap();
            assert_eq!(&buf[..4], OPN4_TAG);
            let loaded = PureNnueNetwork::read(&buf[4..]).unwrap();

            let mut board = Board::new();
            for step in 0..48 {
                let st = EvalState::from_board(board);
                let idx: &[u16; FEATURE_COUNT] = st.current_indices()[..FEATURE_COUNT].try_into().unwrap();
                let my_m = board.get_moves().count_ones();
                let opp_m = board.get_opponent_moves().count_ones();
                let gq = PureNnueNetwork::globals_q15(&board, my_m, opp_m);
                let phase = phase_of(&board);
                let ref_v = loaded.evaluate_scalar(phase, idx, gq);
                let fast_v = loaded.evaluate(phase, &board, idx, my_m, opp_m);
                assert_eq!(ref_v, fast_v, "cfg={cfg:?} step={step}");
                #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
                unsafe {
                    let avx2_v = loaded.dispatch_avx2(phase, idx, gq);
                    assert_eq!(ref_v, avx2_v, "avx2 mismatch cfg={cfg:?} step={step}");
                }
                let moves = board.get_moves();
                if moves == 0 {
                    if board.get_opponent_moves() == 0 {
                        break;
                    }
                    board = board.board_after_pass();
                } else {
                    let sq = moves.trailing_zeros() as usize;
                    let bit = 1u64 << sq;
                    board = board.after_known_move(bit, board.flip_mask(bit));
                }
            }
        }
    }
}
