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
pub const OPN4_ORD16_TAG: &[u8; 4] = b"O16A";
pub const OPN4_ORD16_V2_TAG: &[u8; 4] = b"O16B";
pub const OPN4_STATES: usize = NN_WEIGHT_COUNT; // 586,116
pub const OPN4_SECOND: usize = 16;
pub const OPN4_MAX_SECOND: usize = 32;
pub const OPN4_PAT_SLOT: [usize; 14] = [0, 0, 1, 1, 0, 1, 1, 1, 0, 0, 1, 0, 0, 1];
pub const OPN4_ORD16_PHASE_START: usize = 36; // stones 40..=63 (empties 1..=24)
pub const OPN4_ORD16_PHASES: usize = PHASE_COUNT - OPN4_ORD16_PHASE_START; // 24
pub const OPN4_ORD16_DIM: usize = 16;
pub const OPN4_ORD16_HEAD_LEN: usize = PEN_GLOBALS * OPN4_ORD16_DIM + OPN4_ORD16_DIM * 3 + 1; // 97

pub const fn opn4_ord16_head_len_ext(w2_dim: usize, pairwise: bool) -> usize {
    if w2_dim == 0 {
        OPN4_ORD16_HEAD_LEN
    } else {
        let w2_in = if pairwise {
            4 * (OPN4_ORD16_DIM / 2)
        } else {
            4 * OPN4_ORD16_DIM
        };
        PEN_GLOBALS * OPN4_ORD16_DIM
            + OPN4_ORD16_DIM
            + w2_in * w2_dim
            + w2_dim
            + w2_dim
            + OPN4_ORD16_DIM
            + 1
    }
}

pub const fn opn4_ord16_head_len(w2_dim: usize) -> usize {
    opn4_ord16_head_len_ext(w2_dim, false)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PureNnueConfig {
    pub main_dim: usize,
    pub skip_dim: usize,
    pub n_buckets: usize,
    pub use_film: bool,
    pub w2_dim: usize,
    pub n_slots: usize,
    pub shared_skip: bool,
    pub parity_buckets: bool,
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
            shared_skip: false,
            parity_buckets: false,
        }
    }

    pub const fn with_extensions(mut self, w2_dim: usize, n_slots: usize) -> Self {
        self.w2_dim = w2_dim;
        self.n_slots = n_slots;
        self
    }

    pub const fn with_shared_skip(mut self, shared_skip: bool) -> Self {
        self.shared_skip = shared_skip;
        self
    }

    pub const fn with_parity_buckets(mut self, parity_buckets: bool) -> Self {
        self.parity_buckets = parity_buckets;
        self
    }

    pub const fn stride(&self) -> usize {
        self.main_dim + self.skip_dim
    }

    pub const fn skip_w_len(&self) -> usize {
        if self.shared_skip {
            self.main_dim
        } else {
            self.skip_dim
        }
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
        self.off_gamma()
            + if self.use_film {
                self.n_slots * self.main_dim
            } else {
                0
            }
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
        self.off_skip_w() + self.skip_w_len()
    }

    pub const fn head_len(&self) -> usize {
        self.off_bias() + 1
    }

    #[inline(always)]
    pub const fn bucket_of(&self, phase: usize) -> usize {
        if self.parity_buckets {
            let groups = self.n_buckets / 2;
            let g = (phase * groups) / PHASE_COUNT;
            let g = if g < groups { g } else { groups - 1 };
            g * 2 + (phase & 1)
        } else {
            let b = (phase * self.n_buckets) / PHASE_COUNT;
            if b < self.n_buckets {
                b
            } else {
                self.n_buckets - 1
            }
        }
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        if !matches!(self.main_dim, 24 | 32 | 48 | 56 | 64) {
            return Err("OPN4 main_dim must be one of 24, 32, 48, 56, 64");
        }
        if !matches!(self.skip_dim, 0 | 8) {
            return Err("OPN4 skip_dim must be 0 or 8");
        }
        if self.shared_skip && self.skip_dim != 0 {
            return Err("OPN4 shared_skip requires skip_dim == 0");
        }
        if self.n_buckets == 0 || self.n_buckets > PHASE_COUNT {
            return Err("OPN4 n_buckets must be in 1..=60");
        }
        if self.parity_buckets && !self.n_buckets.is_multiple_of(2) {
            return Err("OPN4 parity_buckets requires even n_buckets");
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

/// 終盤軽量オーダリング専用 16ch NN（`use_pen == false` 用、L3 常駐）。
/// - `w2_dim == 0`: 1 層 SCReLU + 16ch 共有スキップ（`O16A`）
/// - `!pairwise, w2_dim ∈ {8, 16}`: 方向別 16ch CReLU + C4 回転共有 `W2`（`64 -> w2_dim`）+ SCReLU + 16ch 共有スキップ（`O16B`）
/// - `pairwise, w2_dim ∈ {8, 16, 32}`: 方向別 Pairwise `16 -> 8` + C4 回転共有 `W2`（`32 -> w2_dim`）+ SCReLU + 16ch 共有スキップ（`軽量PW`）
/// - `n_buckets ∈ 1..=16`: `1` = 終盤共通（`8.94 MiB`）、`2` = 手番パリティ偶奇分離（`17.88 MiB`）、
///   `3..=16` = 対象フェーズ範囲（`phase_start..phase_start + num_phases`）を均等分割（例：`e7..30` で 4 バケット＝各 6 相、`35.75 MiB`）
#[derive(Clone)]
#[repr(align(64))]
struct PackedOrd16Head {
    /// Input-quad-major `W2`: `[quads][w2_dim][4]`（最大 `1024 B`, 64B アライン）。
    w2_i8: [i8; 64 * 16],
    w1_glob_q256: [[i16; OPN4_ORD16_DIM]; PEN_GLOBALS],
    b1_q256: [i16; OPN4_ORD16_DIM],
    b2_q10: [i32; 32],
    out_w_q10: [i16; OPN4_ORD16_DIM],
    out_i16: [i16; 32],
    skip_w_q10: [i16; OPN4_ORD16_DIM],
    w2_scale: i32,
    bias_128: i32,
}

const _: () = assert!(std::mem::offset_of!(PackedOrd16Head, w2_i8) % 32 == 0);

#[derive(Clone)]
pub struct EndgameOrd16 {
    w2_dim: usize,
    n_buckets: usize,
    phase_start: usize,
    num_phases: usize,
    pairwise: bool,
    embeddings: Arc<HugeSlice<i8>>,
    raw_heads: Vec<Vec<f32>>,
    packed: Vec<PackedOrd16Head>,
}

impl EndgameOrd16 {
    pub fn from_f32(
        embeddings_f32: &[f32],
        heads_f32: &[[f32; OPN4_ORD16_HEAD_LEN]],
    ) -> Result<Self, &'static str> {
        let heads_vec: Vec<Vec<f32>> = heads_f32.iter().map(|h| h.to_vec()).collect();
        Self::from_f32_range(0, 1, OPN4_ORD16_PHASE_START, embeddings_f32, &heads_vec)
    }

    pub fn from_f32_v2(
        w2_dim: usize,
        n_buckets: usize,
        embeddings_f32: &[f32],
        heads_f32: &[Vec<f32>],
    ) -> Result<Self, &'static str> {
        if heads_f32.len() != OPN4_ORD16_PHASES {
            return Err("invalid EndgameOrd16 dimensions");
        }
        Self::from_f32_range(
            w2_dim,
            n_buckets,
            OPN4_ORD16_PHASE_START,
            embeddings_f32,
            heads_f32,
        )
    }

    pub fn from_f32_range(
        w2_dim: usize,
        n_buckets: usize,
        phase_start: usize,
        embeddings_f32: &[f32],
        heads_f32: &[Vec<f32>],
    ) -> Result<Self, &'static str> {
        Self::from_f32_range_ext(
            w2_dim,
            n_buckets,
            phase_start,
            false,
            embeddings_f32,
            heads_f32,
        )
    }

    pub fn from_f32_range_ext(
        w2_dim: usize,
        n_buckets: usize,
        phase_start: usize,
        pairwise: bool,
        embeddings_f32: &[f32],
        heads_f32: &[Vec<f32>],
    ) -> Result<Self, &'static str> {
        let valid_w2 = if pairwise {
            matches!(w2_dim, 8 | 16 | 32)
        } else {
            matches!(w2_dim, 0 | 8 | 16)
        };
        let num_phases = heads_f32.len();
        if num_phases == 0 || phase_start + num_phases > PHASE_COUNT {
            return Err("invalid EndgameOrd16 phase range");
        }
        if !valid_w2 || !(1..=16).contains(&n_buckets) || (n_buckets > 2 && n_buckets > num_phases)
        {
            return Err("invalid EndgameOrd16 w2_dim/pairwise/n_buckets");
        }
        let expected = n_buckets * OPN4_STATES * OPN4_ORD16_DIM;
        let hlen = opn4_ord16_head_len_ext(w2_dim, pairwise);
        if embeddings_f32.len() != expected || heads_f32.iter().any(|h| h.len() != hlen) {
            return Err("invalid EndgameOrd16 dimensions");
        }
        let mut emb = HugeSlice::new_filled(expected + 32, 0i8);
        let dst = emb.as_mut_slice();
        for i in 0..expected {
            dst[i] = (embeddings_f32[i].clamp(-0.5, 0.5) * 256.0)
                .round()
                .clamp(-127.0, 127.0) as i8;
        }
        let packed = heads_f32
            .iter()
            .map(|h| Self::pack_head(w2_dim, pairwise, h))
            .collect();
        Ok(Self {
            w2_dim,
            n_buckets,
            phase_start,
            num_phases,
            pairwise,
            embeddings: Arc::new(emb),
            raw_heads: heads_f32.to_vec(),
            packed,
        })
    }

    pub fn pairwise(&self) -> bool {
        self.pairwise
    }

    pub fn w2_dim(&self) -> usize {
        self.w2_dim
    }

    pub fn n_buckets(&self) -> usize {
        self.n_buckets
    }

    pub fn phase_start(&self) -> usize {
        self.phase_start
    }

    pub fn num_phases(&self) -> usize {
        self.num_phases
    }

    #[inline(always)]
    pub fn covers_phase(&self, phase: usize) -> bool {
        phase >= self.phase_start && phase < self.phase_start + self.num_phases
    }

    #[inline(always)]
    fn bucket_of(&self, phase: usize) -> usize {
        if self.n_buckets <= 1 {
            0
        } else if self.n_buckets == 2 {
            phase & 1
        } else {
            let rel = phase.saturating_sub(self.phase_start);
            ((rel * self.n_buckets) / self.num_phases).min(self.n_buckets - 1)
        }
    }

    fn pack_head(w2_dim: usize, pairwise: bool, h: &[f32]) -> PackedOrd16Head {
        let mut w1_glob_q256 = [[0i16; OPN4_ORD16_DIM]; PEN_GLOBALS];
        for g in 0..PEN_GLOBALS {
            for k in 0..OPN4_ORD16_DIM {
                w1_glob_q256[g][k] = (h[g * OPN4_ORD16_DIM + k] * 256.0)
                    .round()
                    .clamp(-32767.0, 32767.0) as i16;
            }
        }
        let mut b1_q256 = [0i16; OPN4_ORD16_DIM];
        let mut out_w_q10 = [0i16; OPN4_ORD16_DIM];
        let mut skip_w_q10 = [0i16; OPN4_ORD16_DIM];
        let mut w2_i8 = [0i8; 64 * 16];
        let mut b2_q10 = [0i32; 32];
        let mut out_i16 = [0i16; 32];
        let mut w2_scale = 1i32;
        let off_b1 = PEN_GLOBALS * OPN4_ORD16_DIM;
        for k in 0..OPN4_ORD16_DIM {
            b1_q256[k] = (h[off_b1 + k] * 256.0).round().clamp(-32767.0, 32767.0) as i16;
        }
        if w2_dim == 0 {
            let off_out = off_b1 + OPN4_ORD16_DIM;
            let off_skip = off_out + OPN4_ORD16_DIM;
            for k in 0..OPN4_ORD16_DIM {
                out_w_q10[k] = (h[off_out + k] * 1024.0).round().clamp(-32767.0, 32767.0) as i16;
                skip_w_q10[k] = (h[off_skip + k] * 1024.0).round().clamp(-32767.0, 32767.0) as i16;
            }
        } else {
            let w2_in = if pairwise { 32 } else { 64 };
            let off_w2 = off_b1 + OPN4_ORD16_DIM;
            let off_b2 = off_w2 + w2_in * w2_dim;
            let off_out = off_b2 + w2_dim;
            let off_skip = off_out + w2_dim;
            let w2_slice = &h[off_w2..off_b2];
            let max_abs = w2_slice.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            w2_scale = ((max_abs * 1024.0 / 127.0).ceil() as i32).max(1);
            let inv_scale = 1024.0 / w2_scale as f32;
            for s in 0..w2_in {
                let quad = s / 4;
                let lane = s % 4;
                for j in 0..w2_dim {
                    let wf = w2_slice[s * w2_dim + j];
                    w2_i8[(quad * w2_dim + j) * 4 + lane] =
                        (wf * inv_scale).round().clamp(-127.0, 127.0) as i8;
                }
            }
            for j in 0..w2_dim {
                b2_q10[j] = (h[off_b2 + j] * 1024.0).round() as i32;
                out_i16[j] = (h[off_out + j] * 128.0).round().clamp(-32767.0, 32767.0) as i16;
            }
            for k in 0..OPN4_ORD16_DIM {
                skip_w_q10[k] = (h[off_skip + k] * 1024.0).round().clamp(-32767.0, 32767.0) as i16;
            }
        }
        let bias_128 = (h[h.len() - 1] * 128.0).round() as i32;
        PackedOrd16Head {
            w2_i8,
            w1_glob_q256,
            b1_q256,
            b2_q10,
            out_w_q10,
            out_i16,
            skip_w_q10,
            w2_scale,
            bias_128,
        }
    }

    pub fn write(&self, mut out: impl Write) -> io::Result<()> {
        let is_legacy_range =
            self.phase_start == OPN4_ORD16_PHASE_START && self.num_phases == OPN4_ORD16_PHASES;
        if self.w2_dim == 0 && self.n_buckets == 1 && !self.pairwise && is_legacy_range {
            out.write_all(OPN4_ORD16_TAG)?;
        } else {
            out.write_all(OPN4_ORD16_V2_TAG)?;
            let (ps, np) = if is_legacy_range {
                (0u8, 0u8)
            } else {
                (self.phase_start as u8, self.num_phases as u8)
            };
            let bkt_flags = (self.n_buckets as u8) | if self.pairwise { 0x80 } else { 0 };
            out.write_all(&[self.w2_dim as u8, bkt_flags, ps, np])?;
        }
        let n_emb = self.n_buckets * OPN4_STATES * OPN4_ORD16_DIM;
        let slice = &self.embeddings.as_slice()[..n_emb];
        let bytes = unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), n_emb) };
        out.write_all(bytes)?;
        for h in &self.raw_heads {
            for &v in h {
                out.write_all(&v.to_le_bytes())?;
            }
        }
        Ok(())
    }

    pub fn read(mut input: impl Read) -> io::Result<Self> {
        let mut tag = [0u8; 4];
        input.read_exact(&mut tag)?;
        let (w2_dim, n_buckets, pairwise, phase_start, num_phases) = if &tag == OPN4_ORD16_TAG {
            (
                0usize,
                1usize,
                false,
                OPN4_ORD16_PHASE_START,
                OPN4_ORD16_PHASES,
            )
        } else if &tag == OPN4_ORD16_V2_TAG {
            let mut hdr = [0u8; 4];
            input.read_exact(&mut hdr)?;
            let (ps, np) = if hdr[2] == 0 && hdr[3] == 0 {
                (OPN4_ORD16_PHASE_START, OPN4_ORD16_PHASES)
            } else {
                (usize::from(hdr[2]), usize::from(hdr[3]))
            };
            let pw = (hdr[1] & 0x80) != 0;
            let nb = usize::from(hdr[1] & 0x7f);
            (usize::from(hdr[0]), nb, pw, ps, np)
        } else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid EndgameOrd16 tag",
            ));
        };
        let valid_w2 = if pairwise {
            matches!(w2_dim, 8 | 16 | 32)
        } else {
            matches!(w2_dim, 0 | 8 | 16)
        };
        if !valid_w2
            || !(1..=16).contains(&n_buckets)
            || num_phases == 0
            || phase_start + num_phases > PHASE_COUNT
            || (n_buckets > 2 && n_buckets > num_phases)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid EndgameOrd16 config",
            ));
        }
        let n_emb = n_buckets * OPN4_STATES * OPN4_ORD16_DIM;
        let mut emb = HugeSlice::new_filled(n_emb + 32, 0i8);
        {
            let slice = &mut emb.as_mut_slice()[..n_emb];
            let bytes =
                unsafe { std::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<u8>(), n_emb) };
            input.read_exact(bytes)?;
        }
        let hlen = opn4_ord16_head_len_ext(w2_dim, pairwise);
        let mut raw_heads = Vec::with_capacity(num_phases);
        let mut hbuf = vec![0u8; hlen * 4];
        for _ in 0..num_phases {
            input.read_exact(&mut hbuf)?;
            let h: Vec<f32> = hbuf
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            if h.iter().any(|v| !v.is_finite()) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "non-finite EndgameOrd16 head weight",
                ));
            }
            raw_heads.push(h);
        }
        let packed = raw_heads
            .iter()
            .map(|h| Self::pack_head(w2_dim, pairwise, h))
            .collect();
        Ok(Self {
            w2_dim,
            n_buckets,
            phase_start,
            num_phases,
            pairwise,
            embeddings: Arc::new(emb),
            raw_heads,
            packed,
        })
    }

    #[inline(always)]
    pub fn evaluate(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> i32 {
        debug_assert!(
            self.covers_phase(phase),
            "EndgameOrd16 phase {phase} out of range {}..{}",
            self.phase_start,
            self.phase_start + self.num_phases
        );
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            match (self.pairwise, self.w2_dim) {
                (false, 0) => unsafe { self.evaluate_l1_avx2(phase, indices, gq) },
                (false, 8) => {
                    if std::arch::is_x86_feature_detected!("avxvnni") {
                        return unsafe { self.evaluate_v2_w8_avxvnni(phase, indices, gq) };
                    }
                    unsafe { self.evaluate_v2_w8_avx2(phase, indices, gq) }
                }
                (false, 16) => {
                    if std::arch::is_x86_feature_detected!("avxvnni") {
                        return unsafe { self.evaluate_v2_w16_avxvnni(phase, indices, gq) };
                    }
                    unsafe { self.evaluate_v2_w16_avx2(phase, indices, gq) }
                }
                (true, 8) => {
                    if std::arch::is_x86_feature_detected!("avxvnni") {
                        return unsafe { self.evaluate_pw_w8_avxvnni(phase, indices, gq) };
                    }
                    unsafe { self.evaluate_pw_w8_avx2(phase, indices, gq) }
                }
                (true, 16) => {
                    if std::arch::is_x86_feature_detected!("avxvnni") {
                        return unsafe { self.evaluate_pw_w16_avxvnni(phase, indices, gq) };
                    }
                    unsafe { self.evaluate_pw_w16_avx2(phase, indices, gq) }
                }
                (true, 32) => {
                    if std::arch::is_x86_feature_detected!("avxvnni") {
                        return unsafe { self.evaluate_pw_w32_avxvnni(phase, indices, gq) };
                    }
                    unsafe { self.evaluate_pw_w32_avx2(phase, indices, gq) }
                }
                _ => self.evaluate_scalar(phase, indices, gq),
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            self.evaluate_scalar(phase, indices, gq)
        }
    }

    pub fn evaluate_scalar(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> i32 {
        let head = &self.packed[phase - self.phase_start];
        let bkt_off = self.bucket_of(phase) * OPN4_STATES;
        let emb = self.embeddings.as_slice();
        let mut base = [0i16; OPN4_ORD16_DIM];
        for k in 0..OPN4_ORD16_DIM {
            let mut b = head.b1_q256[k];
            for g in 0..PEN_GLOBALS {
                b = b.wrapping_add(PureNnueNetwork::mulhrs_i16(gq[g], head.w1_glob_q256[g][k]));
            }
            base[k] = b;
        }
        let mut a_sum = [0i16; OPN4_ORD16_DIM];
        if self.w2_dim == 0 {
            let mut h_sum = [0i16; OPN4_ORD16_DIM];
            for r in 0..4 {
                let mut a = [0i16; OPN4_ORD16_DIM];
                for pat in 0..14 {
                    let st = bkt_off + NN_OFFSETS[pat] + usize::from(indices[pat * 4 + r]);
                    let row = &emb[st * OPN4_ORD16_DIM..st * OPN4_ORD16_DIM + OPN4_ORD16_DIM];
                    for k in 0..OPN4_ORD16_DIM {
                        a[k] = a[k].wrapping_add(i16::from(row[k]));
                    }
                }
                for k in 0..OPN4_ORD16_DIM {
                    a_sum[k] = a_sum[k].wrapping_add(a[k]);
                    let c = a[k].wrapping_add(base[k]).clamp(0, 255) as u16;
                    let h = ((c.wrapping_mul(c).saturating_add(128)) >> 8) as i16;
                    h_sum[k] = h_sum[k].wrapping_add(h);
                }
            }
            let mut acc = 0i32;
            for k in 0..OPN4_ORD16_DIM {
                acc += i32::from(h_sum[k]) * i32::from(head.out_w_q10[k])
                    + i32::from(a_sum[k]) * i32::from(head.skip_w_q10[k]);
            }
            return ((acc + 1024) >> 11) + head.bias_128;
        }

        if self.pairwise {
            let mut pw_u8 = [[0u8; 8]; 4];
            for r in 0..4 {
                let mut a = [0i16; OPN4_ORD16_DIM];
                for pat in 0..14 {
                    let st = bkt_off + NN_OFFSETS[pat] + usize::from(indices[pat * 4 + r]);
                    let row = &emb[st * OPN4_ORD16_DIM..st * OPN4_ORD16_DIM + OPN4_ORD16_DIM];
                    for k in 0..OPN4_ORD16_DIM {
                        a[k] = a[k].wrapping_add(i16::from(row[k]));
                    }
                }
                for k in 0..OPN4_ORD16_DIM {
                    a_sum[k] = a_sum[k].wrapping_add(a[k]);
                }
                for k in 0..8 {
                    let c_lo = a[k].wrapping_add(base[k]).clamp(0, 255) as u16;
                    let c_hi = a[k + 8].wrapping_add(base[k + 8]).clamp(0, 255) as u16;
                    pw_u8[r][k] = ((c_lo.wrapping_mul(c_hi).saturating_add(256)) >> 9) as u8;
                }
            }
            let mut skip_acc = 0i32;
            for k in 0..OPN4_ORD16_DIM {
                skip_acc += i32::from(a_sum[k]) * i32::from(head.skip_w_q10[k]);
            }
            let skip_out_128 = (skip_acc + 1024) >> 11;

            let w2_dim = self.w2_dim;
            let mut out_acc = 0i32;
            for r in 0..4 {
                let mut l2 = [0i32; 32];
                for d in 0..4 {
                    let src = &pw_u8[(d + r) & 3];
                    for q in 0..2 {
                        let q_idx = d * 2 + q;
                        let u0 = i32::from(src[q * 4]);
                        let u1 = i32::from(src[q * 4 + 1]);
                        let u2 = i32::from(src[q * 4 + 2]);
                        let u3 = i32::from(src[q * 4 + 3]);
                        for j in 0..w2_dim {
                            let w = &head.w2_i8[(q_idx * w2_dim + j) * 4..][..4];
                            l2[j] += u0 * i32::from(w[0])
                                + u1 * i32::from(w[1])
                                + u2 * i32::from(w[2])
                                + u3 * i32::from(w[3]);
                        }
                    }
                }
                for j in 0..w2_dim {
                    let p2 = ((l2[j] * head.w2_scale) >> 7) + head.b2_q10[j];
                    let c = p2.clamp(0, 1024);
                    let h2 = (c * c + 512) >> 10;
                    out_acc += h2 * i32::from(head.out_i16[j]);
                }
            }
            return ((out_acc + 512) >> 10) + skip_out_128 + head.bias_128;
        }

        let mut c_u8 = [[0u8; OPN4_ORD16_DIM]; 4];
        for r in 0..4 {
            let mut a = [0i16; OPN4_ORD16_DIM];
            for pat in 0..14 {
                let st = bkt_off + NN_OFFSETS[pat] + usize::from(indices[pat * 4 + r]);
                let row = &emb[st * OPN4_ORD16_DIM..st * OPN4_ORD16_DIM + OPN4_ORD16_DIM];
                for k in 0..OPN4_ORD16_DIM {
                    a[k] = a[k].wrapping_add(i16::from(row[k]));
                }
            }
            for k in 0..OPN4_ORD16_DIM {
                a_sum[k] = a_sum[k].wrapping_add(a[k]);
                c_u8[r][k] = (a[k].wrapping_add(base[k]).clamp(0, 255) >> 1) as u8;
            }
        }
        let mut skip_acc = 0i32;
        for k in 0..OPN4_ORD16_DIM {
            skip_acc += i32::from(a_sum[k]) * i32::from(head.skip_w_q10[k]);
        }
        let skip_out_128 = (skip_acc + 1024) >> 11;

        let w2_dim = self.w2_dim;
        let mut out_acc = 0i32;
        for r in 0..4 {
            let mut l2 = [0i32; 16];
            for d in 0..4 {
                let src = &c_u8[(d + r) & 3];
                for q in 0..4 {
                    let q_idx = d * 4 + q;
                    let u0 = i32::from(src[q * 4]);
                    let u1 = i32::from(src[q * 4 + 1]);
                    let u2 = i32::from(src[q * 4 + 2]);
                    let u3 = i32::from(src[q * 4 + 3]);
                    for j in 0..w2_dim {
                        let w = &head.w2_i8[(q_idx * w2_dim + j) * 4..][..4];
                        l2[j] += u0 * i32::from(w[0])
                            + u1 * i32::from(w[1])
                            + u2 * i32::from(w[2])
                            + u3 * i32::from(w[3]);
                    }
                }
            }
            for j in 0..w2_dim {
                let p2 = ((l2[j] * head.w2_scale) >> 7) + head.b2_q10[j];
                let c = p2.clamp(0, 1024);
                let h2 = (c * c + 512) >> 10;
                out_acc += h2 * i32::from(head.out_i16[j]);
            }
        }
        ((out_acc + 512) >> 10) + skip_out_128 + head.bias_128
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn evaluate_l1_avx2(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> i32 {
        use std::arch::x86_64::*;
        let head = &self.packed[phase - self.phase_start];
        let bkt_off = self.bucket_of(phase) * OPN4_STATES;
        let emb_base = self.embeddings.as_slice().as_ptr();
        let g0 = _mm256_set1_epi16(gq[0]);
        let g1 = _mm256_set1_epi16(gq[1]);
        let g2 = _mm256_set1_epi16(gq[2]);
        let c0 = _mm256_setzero_si256();
        let c255 = _mm256_set1_epi16(255);
        let c128 = _mm256_set1_epi16(128);

        let mut base = _mm256_loadu_si256(head.b1_q256.as_ptr().cast());
        base = _mm256_add_epi16(
            base,
            _mm256_mulhrs_epi16(g0, _mm256_loadu_si256(head.w1_glob_q256[0].as_ptr().cast())),
        );
        base = _mm256_add_epi16(
            base,
            _mm256_mulhrs_epi16(g1, _mm256_loadu_si256(head.w1_glob_q256[1].as_ptr().cast())),
        );
        base = _mm256_add_epi16(
            base,
            _mm256_mulhrs_epi16(g2, _mm256_loadu_si256(head.w1_glob_q256[2].as_ptr().cast())),
        );

        let mut a_sum = c0;
        let mut h_sum = c0;
        for r in 0..4 {
            let mut a = c0;
            for pat in 0..14 {
                let idx = usize::from(*indices.get_unchecked(pat * 4 + r));
                let ptr = emb_base.add((bkt_off + NN_OFFSETS[pat] + idx) * OPN4_ORD16_DIM);
                a = _mm256_add_epi16(a, _mm256_cvtepi8_epi16(_mm_loadu_si128(ptr.cast())));
            }
            a_sum = _mm256_add_epi16(a_sum, a);
            let c = _mm256_min_epi16(_mm256_max_epi16(_mm256_add_epi16(a, base), c0), c255);
            let h = _mm256_srli_epi16(_mm256_adds_epu16(_mm256_mullo_epi16(c, c), c128), 8);
            h_sum = _mm256_add_epi16(h_sum, h);
        }
        let ow = _mm256_loadu_si256(head.out_w_q10.as_ptr().cast());
        let sw = _mm256_loadu_si256(head.skip_w_q10.as_ptr().cast());
        let prod = _mm256_add_epi32(_mm256_madd_epi16(h_sum, ow), _mm256_madd_epi16(a_sum, sw));
        let lo = _mm256_castsi256_si128(prod);
        let hi = _mm256_extracti128_si256(prod, 1);
        let s4 = _mm_add_epi32(lo, hi);
        let s2 = _mm_add_epi32(s4, _mm_srli_si128(s4, 8));
        let s1 = _mm_add_epi32(s2, _mm_srli_si128(s2, 4));
        ((_mm_cvtsi128_si32(s1) + 1024) >> 11) + head.bias_128
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn eval_v2_l1_avx2(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> (&PackedOrd16Head, i32, [[u8; 16]; 4]) {
        use std::arch::x86_64::*;
        let head = &self.packed[phase - self.phase_start];
        let bkt_off = self.bucket_of(phase) * OPN4_STATES;
        let emb_base = self.embeddings.as_slice().as_ptr();
        let g0 = _mm256_set1_epi16(gq[0]);
        let g1 = _mm256_set1_epi16(gq[1]);
        let g2 = _mm256_set1_epi16(gq[2]);
        let c0 = _mm256_setzero_si256();
        let c255 = _mm256_set1_epi16(255);

        let mut base = _mm256_loadu_si256(head.b1_q256.as_ptr().cast());
        base = _mm256_add_epi16(
            base,
            _mm256_mulhrs_epi16(g0, _mm256_loadu_si256(head.w1_glob_q256[0].as_ptr().cast())),
        );
        base = _mm256_add_epi16(
            base,
            _mm256_mulhrs_epi16(g1, _mm256_loadu_si256(head.w1_glob_q256[1].as_ptr().cast())),
        );
        base = _mm256_add_epi16(
            base,
            _mm256_mulhrs_epi16(g2, _mm256_loadu_si256(head.w1_glob_q256[2].as_ptr().cast())),
        );

        let mut a_sum = c0;
        let mut c_u8 = [[0u8; 16]; 4];
        for r in 0..4 {
            let mut a = c0;
            for pat in 0..14 {
                let idx = usize::from(*indices.get_unchecked(pat * 4 + r));
                let ptr = emb_base.add((bkt_off + NN_OFFSETS[pat] + idx) * OPN4_ORD16_DIM);
                a = _mm256_add_epi16(a, _mm256_cvtepi8_epi16(_mm_loadu_si128(ptr.cast())));
            }
            a_sum = _mm256_add_epi16(a_sum, a);
            let c16 = _mm256_srli_epi16(
                _mm256_min_epi16(_mm256_max_epi16(_mm256_add_epi16(a, base), c0), c255),
                1,
            );
            let packed = _mm_packus_epi16(
                _mm256_castsi256_si128(c16),
                _mm256_extracti128_si256(c16, 1),
            );
            _mm_storeu_si128(c_u8[r].as_mut_ptr().cast(), packed);
        }
        let sw = _mm256_loadu_si256(head.skip_w_q10.as_ptr().cast());
        let prod = _mm256_madd_epi16(a_sum, sw);
        let s4 = _mm_add_epi32(
            _mm256_castsi256_si128(prod),
            _mm256_extracti128_si256(prod, 1),
        );
        let s2 = _mm_add_epi32(s4, _mm_srli_si128(s4, 8));
        let s1 = _mm_add_epi32(s2, _mm_srli_si128(s2, 4));
        let skip_out_128 = (_mm_cvtsi128_si32(s1) + 1024) >> 11;
        (head, skip_out_128, c_u8)
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn finish_v2_w8(head: &PackedOrd16Head, accs: [std::arch::x86_64::__m256i; 4]) -> i32 {
        use std::arch::x86_64::*;
        let sc = _mm256_set1_epi32(head.w2_scale);
        let b2 = _mm256_loadu_si256(head.b2_q10.as_ptr().cast());
        let z = _mm256_setzero_si256();
        let q10 = _mm256_set1_epi32(1024);
        let half = _mm256_set1_epi32(512);
        let mut h_sum = z;
        for r in 0..4 {
            let p = _mm256_add_epi32(_mm256_srai_epi32(_mm256_mullo_epi32(accs[r], sc), 7), b2);
            let c = _mm256_min_epi32(_mm256_max_epi32(p, z), q10);
            let h = _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(c, c), half), 10);
            h_sum = _mm256_add_epi32(h_sum, h);
        }
        let ow = _mm256_cvtepi16_epi32(_mm_loadu_si128(head.out_i16.as_ptr().cast()));
        let prod = _mm256_mullo_epi32(h_sum, ow);
        let s4 = _mm_add_epi32(
            _mm256_castsi256_si128(prod),
            _mm256_extracti128_si256(prod, 1),
        );
        let s2 = _mm_add_epi32(s4, _mm_srli_si128(s4, 8));
        let s1 = _mm_add_epi32(s2, _mm_srli_si128(s2, 4));
        ((_mm_cvtsi128_si32(s1) + 512) >> 10) + head.bias_128
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn finish_v2_w16(
        head: &PackedOrd16Head,
        accs: [[std::arch::x86_64::__m256i; 2]; 4],
    ) -> i32 {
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
            let p0 = _mm256_add_epi32(
                _mm256_srai_epi32(_mm256_mullo_epi32(accs[r][0], sc), 7),
                b2_0,
            );
            let p1 = _mm256_add_epi32(
                _mm256_srai_epi32(_mm256_mullo_epi32(accs[r][1], sc), 7),
                b2_1,
            );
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
        let s4 = _mm_add_epi32(
            _mm256_castsi256_si128(prod),
            _mm256_extracti128_si256(prod, 1),
        );
        let s2 = _mm_add_epi32(s4, _mm_srli_si128(s4, 8));
        let s1 = _mm_add_epi32(s2, _mm_srli_si128(s2, 4));
        ((_mm_cvtsi128_si32(s1) + 512) >> 10) + head.bias_128
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn evaluate_v2_w8_avx2(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> i32 {
        use std::arch::x86_64::*;
        let (head, skip_out_128, c_u8) = self.eval_v2_l1_avx2(phase, indices, gq);
        let z = _mm256_setzero_si256();
        let ones = _mm256_set1_epi16(1);
        let mut acc = [z; 4];
        let w2 = head.w2_i8.as_ptr();
        for d in 0..4 {
            for q in 0..4 {
                let w = _mm256_load_si256(w2.add((d * 4 + q) * 32).cast());
                for r in 0..4 {
                    let u = _mm256_set1_epi32(std::ptr::read_unaligned(
                        c_u8[(d + r) & 3].as_ptr().cast::<i32>().add(q),
                    ));
                    acc[r] = _mm256_add_epi32(
                        acc[r],
                        _mm256_madd_epi16(_mm256_maddubs_epi16(u, w), ones),
                    );
                }
            }
        }
        Self::finish_v2_w8(head, acc) + skip_out_128
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn evaluate_v2_w8_avxvnni(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> i32 {
        use std::arch::x86_64::*;
        let (head, skip_out_128, c_u8) = self.eval_v2_l1_avx2(phase, indices, gq);
        let mut a0 = _mm256_setzero_si256();
        let mut a1 = _mm256_setzero_si256();
        let mut a2 = _mm256_setzero_si256();
        let mut a3 = _mm256_setzero_si256();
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
        for d in 0..4 {
            let p0 = c_u8[d].as_ptr();
            let p1 = c_u8[(d + 1) & 3].as_ptr();
            let p2 = c_u8[(d + 2) & 3].as_ptr();
            let p3 = c_u8[(d + 3) & 3].as_ptr();
            for q in 0..4 {
                let o = q * 4;
                let w = _mm256_load_si256(wp.cast());
                wp = wp.add(32);
                let u0 = _mm256_set1_epi32(std::ptr::read_unaligned(p0.add(o) as *const i32));
                let u1 = _mm256_set1_epi32(std::ptr::read_unaligned(p1.add(o) as *const i32));
                let u2 = _mm256_set1_epi32(std::ptr::read_unaligned(p2.add(o) as *const i32));
                let u3 = _mm256_set1_epi32(std::ptr::read_unaligned(p3.add(o) as *const i32));
                dpbusd!(a0, u0, w);
                dpbusd!(a1, u1, w);
                dpbusd!(a2, u2, w);
                dpbusd!(a3, u3, w);
            }
        }
        Self::finish_v2_w8(head, [a0, a1, a2, a3]) + skip_out_128
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn evaluate_v2_w16_avx2(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> i32 {
        use std::arch::x86_64::*;
        let (head, skip_out_128, c_u8) = self.eval_v2_l1_avx2(phase, indices, gq);
        let z = _mm256_setzero_si256();
        let ones = _mm256_set1_epi16(1);
        let mut acc = [[z; 2]; 4];
        let w2 = head.w2_i8.as_ptr();
        for d in 0..4 {
            for q in 0..4 {
                let base = (d * 4 + q) * 64;
                let w0 = _mm256_load_si256(w2.add(base).cast());
                let w1 = _mm256_load_si256(w2.add(base + 32).cast());
                for r in 0..4 {
                    let u = _mm256_set1_epi32(std::ptr::read_unaligned(
                        c_u8[(d + r) & 3].as_ptr().add(q * 4) as *const i32,
                    ));
                    acc[r][0] = _mm256_add_epi32(
                        acc[r][0],
                        _mm256_madd_epi16(_mm256_maddubs_epi16(u, w0), ones),
                    );
                    acc[r][1] = _mm256_add_epi32(
                        acc[r][1],
                        _mm256_madd_epi16(_mm256_maddubs_epi16(u, w1), ones),
                    );
                }
            }
        }
        Self::finish_v2_w16(head, acc) + skip_out_128
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn evaluate_v2_w16_avxvnni(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> i32 {
        use std::arch::x86_64::*;
        let (head, skip_out_128, c_u8) = self.eval_v2_l1_avx2(phase, indices, gq);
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
        for d in 0..4 {
            let p0 = c_u8[d].as_ptr();
            let p1 = c_u8[(d + 1) & 3].as_ptr();
            let p2 = c_u8[(d + 2) & 3].as_ptr();
            let p3 = c_u8[(d + 3) & 3].as_ptr();
            for q in 0..4 {
                let o = q * 4;
                let w0 = _mm256_load_si256(wp.cast());
                let w1 = _mm256_load_si256(wp.add(32).cast());
                wp = wp.add(64);
                let u0 = _mm256_set1_epi32(std::ptr::read_unaligned(p0.add(o) as *const i32));
                let u1 = _mm256_set1_epi32(std::ptr::read_unaligned(p1.add(o) as *const i32));
                let u2 = _mm256_set1_epi32(std::ptr::read_unaligned(p2.add(o) as *const i32));
                let u3 = _mm256_set1_epi32(std::ptr::read_unaligned(p3.add(o) as *const i32));
                dpbusd!(a0_0, u0, w0);
                dpbusd!(a0_1, u0, w1);
                dpbusd!(a1_0, u1, w0);
                dpbusd!(a1_1, u1, w1);
                dpbusd!(a2_0, u2, w0);
                dpbusd!(a2_1, u2, w1);
                dpbusd!(a3_0, u3, w0);
                dpbusd!(a3_1, u3, w1);
            }
        }
        Self::finish_v2_w16(
            head,
            [[a0_0, a0_1], [a1_0, a1_1], [a2_0, a2_1], [a3_0, a3_1]],
        ) + skip_out_128
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn eval_pw_l1_avx2(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> (&PackedOrd16Head, i32, [[u8; 8]; 4]) {
        use std::arch::x86_64::*;
        let head = &self.packed[phase - self.phase_start];
        let bkt_off = self.bucket_of(phase) * OPN4_STATES;
        let emb_base = self.embeddings.as_slice().as_ptr();
        let g0 = _mm256_set1_epi16(gq[0]);
        let g1 = _mm256_set1_epi16(gq[1]);
        let g2 = _mm256_set1_epi16(gq[2]);
        let c0 = _mm256_setzero_si256();
        let c255 = _mm256_set1_epi16(255);
        let c256_128 = _mm_set1_epi16(256);
        let z128 = _mm_setzero_si128();

        let mut base = _mm256_loadu_si256(head.b1_q256.as_ptr().cast());
        base = _mm256_add_epi16(
            base,
            _mm256_mulhrs_epi16(g0, _mm256_loadu_si256(head.w1_glob_q256[0].as_ptr().cast())),
        );
        base = _mm256_add_epi16(
            base,
            _mm256_mulhrs_epi16(g1, _mm256_loadu_si256(head.w1_glob_q256[1].as_ptr().cast())),
        );
        base = _mm256_add_epi16(
            base,
            _mm256_mulhrs_epi16(g2, _mm256_loadu_si256(head.w1_glob_q256[2].as_ptr().cast())),
        );

        let mut a_sum = c0;
        let mut pw_u8 = [[0u8; 8]; 4];
        for r in 0..4 {
            let mut a = c0;
            for pat in 0..14 {
                let idx = usize::from(*indices.get_unchecked(pat * 4 + r));
                let ptr = emb_base.add((bkt_off + NN_OFFSETS[pat] + idx) * OPN4_ORD16_DIM);
                a = _mm256_add_epi16(a, _mm256_cvtepi8_epi16(_mm_loadu_si128(ptr.cast())));
            }
            a_sum = _mm256_add_epi16(a_sum, a);
            let c = _mm256_min_epi16(_mm256_max_epi16(_mm256_add_epi16(a, base), c0), c255);
            let c_lo = _mm256_castsi256_si128(c);
            let c_hi = _mm256_extracti128_si256(c, 1);
            let pw16 = _mm_srli_epi16(_mm_adds_epu16(_mm_mullo_epi16(c_lo, c_hi), c256_128), 9);
            let packed = _mm_packus_epi16(pw16, z128);
            _mm_storel_epi64(pw_u8[r].as_mut_ptr().cast(), packed);
        }
        let sw = _mm256_loadu_si256(head.skip_w_q10.as_ptr().cast());
        let prod = _mm256_madd_epi16(a_sum, sw);
        let s4 = _mm_add_epi32(
            _mm256_castsi256_si128(prod),
            _mm256_extracti128_si256(prod, 1),
        );
        let s2 = _mm_add_epi32(s4, _mm_srli_si128(s4, 8));
        let s1 = _mm_add_epi32(s2, _mm_srli_si128(s2, 4));
        let skip_out_128 = (_mm_cvtsi128_si32(s1) + 1024) >> 11;
        (head, skip_out_128, pw_u8)
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn finish_v2_w32_half(
        head: &PackedOrd16Head,
        half_off: usize,
        accs: [[std::arch::x86_64::__m256i; 2]; 4],
    ) -> std::arch::x86_64::__m256i {
        use std::arch::x86_64::*;
        let sc = _mm256_set1_epi32(head.w2_scale);
        let b2_0 = _mm256_loadu_si256(head.b2_q10.as_ptr().add(half_off).cast());
        let b2_1 = _mm256_loadu_si256(head.b2_q10.as_ptr().add(half_off + 8).cast());
        let z = _mm256_setzero_si256();
        let q10 = _mm256_set1_epi32(1024);
        let half = _mm256_set1_epi32(512);
        let mut sum0 = z;
        let mut sum1 = z;
        for r in 0..4 {
            let p0 = _mm256_add_epi32(
                _mm256_srai_epi32(_mm256_mullo_epi32(accs[r][0], sc), 7),
                b2_0,
            );
            let p1 = _mm256_add_epi32(
                _mm256_srai_epi32(_mm256_mullo_epi32(accs[r][1], sc), 7),
                b2_1,
            );
            let c0 = _mm256_min_epi32(_mm256_max_epi32(p0, z), q10);
            let c1 = _mm256_min_epi32(_mm256_max_epi32(p1, z), q10);
            let h0 = _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(c0, c0), half), 10);
            let h1 = _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(c1, c1), half), 10);
            sum0 = _mm256_add_epi32(sum0, h0);
            sum1 = _mm256_add_epi32(sum1, h1);
        }
        let ow0 =
            _mm256_cvtepi16_epi32(_mm_loadu_si128(head.out_i16.as_ptr().add(half_off).cast()));
        let ow1 = _mm256_cvtepi16_epi32(_mm_loadu_si128(
            head.out_i16.as_ptr().add(half_off + 8).cast(),
        ));
        _mm256_add_epi32(_mm256_mullo_epi32(sum0, ow0), _mm256_mullo_epi32(sum1, ow1))
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn evaluate_pw_w8_avx2(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> i32 {
        use std::arch::x86_64::*;
        let (head, skip_out_128, pw_u8) = self.eval_pw_l1_avx2(phase, indices, gq);
        let z = _mm256_setzero_si256();
        let ones = _mm256_set1_epi16(1);
        let mut acc = [z; 4];
        let w2 = head.w2_i8.as_ptr();
        for d in 0..4 {
            for q in 0..2 {
                let w = _mm256_load_si256(w2.add((d * 2 + q) * 32).cast());
                for r in 0..4 {
                    let u = _mm256_set1_epi32(std::ptr::read_unaligned(
                        pw_u8[(d + r) & 3].as_ptr().add(q * 4) as *const i32,
                    ));
                    acc[r] = _mm256_add_epi32(
                        acc[r],
                        _mm256_madd_epi16(_mm256_maddubs_epi16(u, w), ones),
                    );
                }
            }
        }
        Self::finish_v2_w8(head, acc) + skip_out_128
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn evaluate_pw_w8_avxvnni(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> i32 {
        use std::arch::x86_64::*;
        let (head, skip_out_128, pw_u8) = self.eval_pw_l1_avx2(phase, indices, gq);
        let mut a0 = _mm256_setzero_si256();
        let mut a1 = _mm256_setzero_si256();
        let mut a2 = _mm256_setzero_si256();
        let mut a3 = _mm256_setzero_si256();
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
        for d in 0..4 {
            let p0 = pw_u8[d].as_ptr();
            let p1 = pw_u8[(d + 1) & 3].as_ptr();
            let p2 = pw_u8[(d + 2) & 3].as_ptr();
            let p3 = pw_u8[(d + 3) & 3].as_ptr();
            for q in 0..2 {
                let o = q * 4;
                let w = _mm256_load_si256(wp.cast());
                wp = wp.add(32);
                let u0 = _mm256_set1_epi32(std::ptr::read_unaligned(p0.add(o) as *const i32));
                let u1 = _mm256_set1_epi32(std::ptr::read_unaligned(p1.add(o) as *const i32));
                let u2 = _mm256_set1_epi32(std::ptr::read_unaligned(p2.add(o) as *const i32));
                let u3 = _mm256_set1_epi32(std::ptr::read_unaligned(p3.add(o) as *const i32));
                dpbusd!(a0, u0, w);
                dpbusd!(a1, u1, w);
                dpbusd!(a2, u2, w);
                dpbusd!(a3, u3, w);
            }
        }
        Self::finish_v2_w8(head, [a0, a1, a2, a3]) + skip_out_128
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn evaluate_pw_w16_avx2(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> i32 {
        use std::arch::x86_64::*;
        let (head, skip_out_128, pw_u8) = self.eval_pw_l1_avx2(phase, indices, gq);
        let z = _mm256_setzero_si256();
        let ones = _mm256_set1_epi16(1);
        let mut acc = [[z; 2]; 4];
        let w2 = head.w2_i8.as_ptr();
        for d in 0..4 {
            for q in 0..2 {
                let base = (d * 2 + q) * 64;
                let w0 = _mm256_load_si256(w2.add(base).cast());
                let w1 = _mm256_load_si256(w2.add(base + 32).cast());
                for r in 0..4 {
                    let u = _mm256_set1_epi32(std::ptr::read_unaligned(
                        pw_u8[(d + r) & 3].as_ptr().add(q * 4) as *const i32,
                    ));
                    acc[r][0] = _mm256_add_epi32(
                        acc[r][0],
                        _mm256_madd_epi16(_mm256_maddubs_epi16(u, w0), ones),
                    );
                    acc[r][1] = _mm256_add_epi32(
                        acc[r][1],
                        _mm256_madd_epi16(_mm256_maddubs_epi16(u, w1), ones),
                    );
                }
            }
        }
        Self::finish_v2_w16(head, acc) + skip_out_128
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn evaluate_pw_w16_avxvnni(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> i32 {
        use std::arch::x86_64::*;
        let (head, skip_out_128, pw_u8) = self.eval_pw_l1_avx2(phase, indices, gq);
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
        for d in 0..4 {
            let p0 = pw_u8[d].as_ptr();
            let p1 = pw_u8[(d + 1) & 3].as_ptr();
            let p2 = pw_u8[(d + 2) & 3].as_ptr();
            let p3 = pw_u8[(d + 3) & 3].as_ptr();
            for q in 0..2 {
                let o = q * 4;
                let w0 = _mm256_load_si256(wp.cast());
                let w1 = _mm256_load_si256(wp.add(32).cast());
                wp = wp.add(64);
                let u0 = _mm256_set1_epi32(std::ptr::read_unaligned(p0.add(o) as *const i32));
                let u1 = _mm256_set1_epi32(std::ptr::read_unaligned(p1.add(o) as *const i32));
                let u2 = _mm256_set1_epi32(std::ptr::read_unaligned(p2.add(o) as *const i32));
                let u3 = _mm256_set1_epi32(std::ptr::read_unaligned(p3.add(o) as *const i32));
                dpbusd!(a0_0, u0, w0);
                dpbusd!(a0_1, u0, w1);
                dpbusd!(a1_0, u1, w0);
                dpbusd!(a1_1, u1, w1);
                dpbusd!(a2_0, u2, w0);
                dpbusd!(a2_1, u2, w1);
                dpbusd!(a3_0, u3, w0);
                dpbusd!(a3_1, u3, w1);
            }
        }
        Self::finish_v2_w16(
            head,
            [[a0_0, a0_1], [a1_0, a1_1], [a2_0, a2_1], [a3_0, a3_1]],
        ) + skip_out_128
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn evaluate_pw_w32_avx2(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> i32 {
        use std::arch::x86_64::*;
        let (head, skip_out_128, pw_u8) = self.eval_pw_l1_avx2(phase, indices, gq);
        let z = _mm256_setzero_si256();
        let ones = _mm256_set1_epi16(1);
        let w2 = head.w2_i8.as_ptr();
        let mut prod = z;
        for half in 0..2 {
            let mut acc = [[z; 2]; 4];
            let half_bytes = half * 64;
            for d in 0..4 {
                for q in 0..2 {
                    let base = (d * 2 + q) * 128 + half_bytes;
                    let w0 = _mm256_load_si256(w2.add(base).cast());
                    let w1 = _mm256_load_si256(w2.add(base + 32).cast());
                    for r in 0..4 {
                        let u = _mm256_set1_epi32(std::ptr::read_unaligned(
                            pw_u8[(d + r) & 3].as_ptr().add(q * 4) as *const i32,
                        ));
                        acc[r][0] = _mm256_add_epi32(
                            acc[r][0],
                            _mm256_madd_epi16(_mm256_maddubs_epi16(u, w0), ones),
                        );
                        acc[r][1] = _mm256_add_epi32(
                            acc[r][1],
                            _mm256_madd_epi16(_mm256_maddubs_epi16(u, w1), ones),
                        );
                    }
                }
            }
            prod = _mm256_add_epi32(prod, Self::finish_v2_w32_half(head, half * 16, acc));
        }
        let s4 = _mm_add_epi32(
            _mm256_castsi256_si128(prod),
            _mm256_extracti128_si256(prod, 1),
        );
        let s2 = _mm_add_epi32(s4, _mm_srli_si128(s4, 8));
        let s1 = _mm_add_epi32(s2, _mm_srli_si128(s2, 4));
        ((_mm_cvtsi128_si32(s1) + 512) >> 10) + head.bias_128 + skip_out_128
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn evaluate_pw_w32_avxvnni(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> i32 {
        use std::arch::x86_64::*;
        let (head, skip_out_128, pw_u8) = self.eval_pw_l1_avx2(phase, indices, gq);
        let w2 = head.w2_i8.as_ptr();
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
        let mut prod = _mm256_setzero_si256();
        for half in 0..2 {
            let mut a0_0 = _mm256_setzero_si256();
            let mut a0_1 = _mm256_setzero_si256();
            let mut a1_0 = _mm256_setzero_si256();
            let mut a1_1 = _mm256_setzero_si256();
            let mut a2_0 = _mm256_setzero_si256();
            let mut a2_1 = _mm256_setzero_si256();
            let mut a3_0 = _mm256_setzero_si256();
            let mut a3_1 = _mm256_setzero_si256();
            let mut wp = w2.add(half * 64);
            for d in 0..4 {
                let p0 = pw_u8[d].as_ptr();
                let p1 = pw_u8[(d + 1) & 3].as_ptr();
                let p2 = pw_u8[(d + 2) & 3].as_ptr();
                let p3 = pw_u8[(d + 3) & 3].as_ptr();
                for q in 0..2 {
                    let o = q * 4;
                    let w0 = _mm256_load_si256(wp.cast());
                    let w1 = _mm256_load_si256(wp.add(32).cast());
                    wp = wp.add(128);
                    let u0 = _mm256_set1_epi32(std::ptr::read_unaligned(p0.add(o) as *const i32));
                    let u1 = _mm256_set1_epi32(std::ptr::read_unaligned(p1.add(o) as *const i32));
                    let u2 = _mm256_set1_epi32(std::ptr::read_unaligned(p2.add(o) as *const i32));
                    let u3 = _mm256_set1_epi32(std::ptr::read_unaligned(p3.add(o) as *const i32));
                    dpbusd!(a0_0, u0, w0);
                    dpbusd!(a0_1, u0, w1);
                    dpbusd!(a1_0, u1, w0);
                    dpbusd!(a1_1, u1, w1);
                    dpbusd!(a2_0, u2, w0);
                    dpbusd!(a2_1, u2, w1);
                    dpbusd!(a3_0, u3, w0);
                    dpbusd!(a3_1, u3, w1);
                }
            }
            prod = _mm256_add_epi32(
                prod,
                Self::finish_v2_w32_half(
                    head,
                    half * 16,
                    [[a0_0, a0_1], [a1_0, a1_1], [a2_0, a2_1], [a3_0, a3_1]],
                ),
            );
        }
        let s4 = _mm_add_epi32(
            _mm256_castsi256_si128(prod),
            _mm256_extracti128_si256(prod, 1),
        );
        let s2 = _mm_add_epi32(s4, _mm_srli_si128(s4, 8));
        let s1 = _mm_add_epi32(s2, _mm_srli_si128(s2, 4));
        ((_mm_cvtsi128_si32(s1) + 512) >> 10) + head.bias_128 + skip_out_128
    }
}

#[derive(Clone)]
#[repr(align(64))]
struct PackedHeadPure {
    /// Input-quad-major `W2`: `[4 * pw / 4 quads][16 outputs][4]` (2048 bytes, fits in L1 cache).
    w2_i8: [i8; 128 * OPN4_SECOND],
    /// Global weights `[3][64]` (`i16` at Q8 = 256, unused lanes zeroed).
    w1_glob_q256: [[i16; 64]; PEN_GLOBALS],
    /// Layer 1 bias `[64]` (`i16` at Q8 = 256).
    b1_q256: [i16; 64],
    /// Phase FiLM channel scale `[64]` (`i16` at Q13 = 8192).
    gamma_q8192: [i16; 64],
    /// Layer 2 bias (`i32` at Q10 = 1024).
    b2_q10: [i32; OPN4_SECOND],
    /// Output weights (`i16` at Q7 = 128).
    out_i16: [i16; OPN4_SECOND],
    /// Skip weights (`i16` at Q10 = 1024; `0..8` for separate skip, `0..main_dim` for shared skip).
    skip_w_q10: [i16; 64],
    w2_scale: i32,
    bias_128: i32,
    /// Optional extended head (`n_slots == 2` or `w2_dim == 32`); `None` for standard fast `1-Slot, W2=16`.
    ext: Option<Box<PackedHeadExt>>,
}

const _: () = assert!(std::mem::offset_of!(PackedHeadPure, w2_i8) % 32 == 0);

#[derive(Clone)]
struct PackedHeadExt {
    w2_i8: Vec<i8>,
    w1_glob_q256: [[[i16; 64]; PEN_GLOBALS]; 2],
    b1_q256: [[i16; 64]; 2],
    gamma_q8192: [[i16; 64]; 2],
    b2_q10: [i32; OPN4_MAX_SECOND],
    out_i16: [i16; OPN4_MAX_SECOND],
}

#[derive(Clone)]
pub struct PureNnueNetwork {
    cfg: PureNnueConfig,
    /// Flat `[n_buckets * OPN4_STATES * stride]` `i8` embeddings (+ 32B safety tail for SIMD loads).
    embeddings: Arc<HugeSlice<i8>>,
    raw_heads: Vec<Vec<f32>>,
    packed: Vec<PackedHeadPure>,
    ordering_head: EndgameOrderingHead,
    ord16: Option<Arc<EndgameOrd16>>,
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
            ord16: None,
        })
    }

    pub fn set_ord16(&mut self, ord16: Option<EndgameOrd16>) {
        self.ord16 = ord16.map(Arc::new);
    }

    pub fn ord16(&self) -> Option<&EndgameOrd16> {
        self.ord16.as_deref()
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
        let mut w1_ext = [[[0i16; 64]; PEN_GLOBALS]; 2];
        let mut b1_ext = [[0i16; 64]; 2];
        let mut gm_ext = [[8192i16; 64]; 2];
        for slot in 0..cfg.n_slots {
            for g in 0..PEN_GLOBALS {
                let base = cfg.off_w1_glob() + (slot * PEN_GLOBALS + g) * cfg.main_dim;
                for ch in 0..cfg.main_dim {
                    w1_ext[slot][g][ch] =
                        (h[base + ch] * 256.0).round().clamp(-32767.0, 32767.0) as i16;
                }
            }
            for ch in 0..cfg.main_dim {
                b1_ext[slot][ch] = (h[cfg.off_b1() + slot * cfg.main_dim + ch] * 256.0)
                    .round()
                    .clamp(-32767.0, 32767.0) as i16;
                if cfg.use_film {
                    gm_ext[slot][ch] = (h[cfg.off_gamma() + slot * cfg.main_dim + ch] * 8192.0)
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

        let mut b2_ext = [0i32; OPN4_MAX_SECOND];
        let mut out_ext = [0i16; OPN4_MAX_SECOND];
        for j in 0..w2_dim {
            b2_ext[j] = (h[cfg.off_b2() + j] * 1024.0).round() as i32;
            out_ext[j] = (h[cfg.off_out() + j] * 128.0)
                .round()
                .clamp(-32767.0, 32767.0) as i16;
        }
        let mut skip_w_q10 = [0i16; 64];
        for k in 0..cfg.skip_w_len() {
            skip_w_q10[k] = (h[cfg.off_skip_w() + k] * 1024.0)
                .round()
                .clamp(-32767.0, 32767.0) as i16;
        }
        let bias_128 = (h[cfg.off_bias()] * 128.0).round() as i32;

        let mut w2_i8 = [0i8; 128 * OPN4_SECOND];
        let ext = if cfg.n_slots == 1 && cfg.w2_dim == OPN4_SECOND {
            for s in 0..w2_in {
                let quad = s / 4;
                let lane = s % 4;
                for j in 0..OPN4_SECOND {
                    let wf = w2_slice[s * OPN4_SECOND + j];
                    w2_i8[(quad * OPN4_SECOND + j) * 4 + lane] =
                        (wf * inv_scale).round().clamp(-127.0, 127.0) as i8;
                }
            }
            None
        } else {
            let mut w2_vec = vec![0i8; w2_in * w2_dim];
            for s in 0..w2_in {
                let quad = s / 4;
                let lane = s % 4;
                for j in 0..w2_dim {
                    let o_tile = j / 16;
                    let jt = j % 16;
                    let wf = w2_slice[s * w2_dim + j];
                    w2_vec[((o_tile * n_quads + quad) * 16 + jt) * 4 + lane] =
                        (wf * inv_scale).round().clamp(-127.0, 127.0) as i8;
                }
            }
            Some(Box::new(PackedHeadExt {
                w2_i8: w2_vec,
                w1_glob_q256: w1_ext,
                b1_q256: b1_ext,
                gamma_q8192: gm_ext,
                b2_q10: b2_ext,
                out_i16: out_ext,
            }))
        };

        let mut b2_q10 = [0i32; OPN4_SECOND];
        let mut out_i16 = [0i16; OPN4_SECOND];
        b2_q10.copy_from_slice(&b2_ext[..OPN4_SECOND]);
        out_i16.copy_from_slice(&out_ext[..OPN4_SECOND]);
        PackedHeadPure {
            w2_i8,
            w1_glob_q256: w1_ext[0],
            b1_q256: b1_ext[0],
            gamma_q8192: gm_ext[0],
            b2_q10,
            out_i16,
            skip_w_q10,
            w2_scale,
            bias_128,
            ext,
        }
    }

    pub fn write(&self, mut out: impl Write) -> io::Result<()> {
        out.write_all(OPN4_TAG)?;
        let flags = u8::from(self.cfg.use_film)
            | (u8::from(self.cfg.shared_skip) << 1)
            | (u8::from(self.ord16.is_some()) << 2)
            | (u8::from(self.cfg.parity_buckets) << 3);
        let header = [
            self.cfg.main_dim as u8,
            self.cfg.skip_dim as u8,
            self.cfg.n_buckets as u8,
            flags,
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
        self.ordering_head.write(&mut out)?;
        if let Some(o16) = &self.ord16 {
            o16.write(&mut out)?;
        }
        Ok(())
    }

    pub fn read(mut input: impl Read) -> io::Result<Self> {
        let mut header = [0u8; 8];
        input.read_exact(&mut header)?;
        let w2_dim = usize::from(header[4]);
        let n_slots = if header[5] == 0 {
            1
        } else {
            usize::from(header[5])
        };
        let has_ord16 = (header[3] & 4) != 0;
        let cfg = PureNnueConfig {
            main_dim: usize::from(header[0]),
            skip_dim: usize::from(header[1]),
            n_buckets: usize::from(header[2]),
            use_film: (header[3] & 1) != 0,
            w2_dim,
            n_slots,
            shared_skip: (header[3] & 2) != 0,
            parity_buckets: (header[3] & 8) != 0,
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
            if h.iter().any(|v| !v.is_finite()) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "non-finite OPN4 head weight",
                ));
            }
            raw_heads.push(h);
        }
        let ordering_head = EndgameOrderingHead::read(&mut input)?;
        let min_ord_weights = match ordering_head.mode {
            0 => 0,
            1 => 8 + PEN_GLOBALS,
            2 => cfg.stride() + PEN_GLOBALS,
            3 => cfg.skip_dim + cfg.slot_pw() + PEN_GLOBALS,
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "unsupported OPN4 ordering head mode",
                ));
            }
        };
        if ordering_head.weights.len() < min_ord_weights {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated OPN4 ordering head weights",
            ));
        }
        let ord16 = if has_ord16 {
            Some(Arc::new(EndgameOrd16::read(&mut input)?))
        } else {
            None
        };
        let packed = raw_heads.iter().map(|h| Self::pack_head(cfg, h)).collect();
        Ok(Self {
            cfg,
            embeddings: Arc::new(emb),
            raw_heads,
            packed,
            ordering_head,
            ord16,
        })
    }

    #[inline(always)]
    fn globals_q15(board: &Board, my_m: u32, opp_m: u32) -> [i16; PEN_GLOBALS] {
        // 合法手数・石数は 0..=64 の有限域のため、毎回 127 で除算せず定数 LUT を直接参照します。
        const MOB_Q15: [i16; 65] = {
            let mut t = [0i16; 65];
            let mut i = 0usize;
            while i <= 64 {
                let g = if i * 4 > 127 { 127 } else { i * 4 } as i32;
                t[i] = ((g * 32767 + 63) / 127) as i16;
                i += 1;
            }
            t
        };
        const CNT_Q15: [i16; 65] = {
            let mut t = [0i16; 65];
            let mut i = 0usize;
            while i <= 64 {
                let g = if i * 2 > 127 { 127 } else { i * 2 } as i32;
                t[i] = ((g * 32767 + 63) / 127) as i16;
                i += 1;
            }
            t
        };
        let disc_cnt = board.player_bits().count_ones() as usize;
        // SAFETY: 合法手数・石数はいずれも 0..=64 の範囲です。
        unsafe {
            [
                *MOB_Q15.get_unchecked((my_m as usize).min(64)),
                *MOB_Q15.get_unchecked((opp_m as usize).min(64)),
                *CNT_Q15.get_unchecked(disc_cnt),
            ]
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

    /// 終盤軽量オーダリング専用経路（`use_pen == false` 用：`EndgameOrd16` / `Ord-1 / 2 / 3`、未設定時はフル評価）。
    #[inline]
    pub fn evaluate_ordering(
        &self,
        phase: usize,
        board: &Board,
        indices: &[u16; FEATURE_COUNT],
        my_m: u32,
        opp_m: u32,
    ) -> i32 {
        if let Some(ord16) = &self.ord16
            && ord16.covers_phase(phase)
        {
            return ord16.evaluate(phase, indices, Self::globals_q15(board, my_m, opp_m));
        }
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
                let mut b = if let Some(e) = &head.ext {
                    e.b1_q256[slot][ch]
                } else {
                    head.b1_q256[ch]
                };
                for g in 0..PEN_GLOBALS {
                    let wg = if let Some(e) = &head.ext {
                        e.w1_glob_q256[slot][g][ch]
                    } else {
                        head.w1_glob_q256[g][ch]
                    };
                    b = b.wrapping_add(Self::mulhrs_i16(gq[g], wg));
                }
                base[slot][ch] = b;
            }
        }

        let mut pw = [[0u8; 64]; 4];
        let mut skip_sum = [0i16; 8];
        let mut shared_acc_sum = [0i16; 64];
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
            if cfg.shared_skip {
                for slot in 0..n_slots {
                    for k in 0..main_dim {
                        shared_acc_sum[k] = shared_acc_sum[k].wrapping_add(acc[slot][k]);
                    }
                }
            }
            for slot in 0..n_slots {
                let mut pre = [0i16; 64];
                if cfg.use_film {
                    for k in 0..main_dim {
                        let gm = if let Some(e) = &head.ext {
                            e.gamma_q8192[slot][k]
                        } else {
                            head.gamma_q8192[k]
                        };
                        pre[k] = Self::mulhrs_i16(acc[slot][k].wrapping_shl(2), gm)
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

        let skip_out_128 = if cfg.shared_skip {
            let mut sa = 0i32;
            for k in 0..main_dim {
                sa += i32::from(shared_acc_sum[k]) * i32::from(head.skip_w_q10[k]);
            }
            (sa + 1024) >> 11
        } else if skip_dim == 8 {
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
        let w2_src: &[i8] = if let Some(e) = &head.ext {
            &e.w2_i8
        } else {
            &head.w2_i8
        };
        let b2_src: &[i32] = if let Some(e) = &head.ext {
            &e.b2_q10
        } else {
            &head.b2_q10
        };
        let out_src: &[i16] = if let Some(e) = &head.ext {
            &e.out_i16
        } else {
            &head.out_i16
        };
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
                        let w = &w2_src[((o_tile * n_quads + q_idx) * 16 + jt) * 4..][..4];
                        l2[j] += u0 * i32::from(w[0])
                            + u1 * i32::from(w[1])
                            + u2 * i32::from(w[2])
                            + u3 * i32::from(w[3]);
                    }
                    q_idx += 1;
                }
            }
            for j in 0..w2_dim {
                let p2 = ((l2[j] * head.w2_scale) >> 8) + b2_src[j];
                let c = p2.clamp(0, 1024);
                let h2 = (c * c + 512) >> 10;
                out_acc += h2 * i32::from(out_src[j]);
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
        if self.cfg.n_slots == 1 && self.cfg.w2_dim == OPN4_SECOND {
            match (
                self.cfg.main_dim,
                self.cfg.skip_dim,
                self.cfg.use_film,
                self.cfg.shared_skip,
            ) {
                (24, 8, false, false) => {
                    return self.eval_avxvnni_fast::<24, 8, false, false>(phase, indices, gq);
                }
                (24, 8, true, false) => {
                    return self.eval_avxvnni_fast::<24, 8, true, false>(phase, indices, gq);
                }
                (32, 0, false, false) => {
                    return self.eval_avxvnni_fast::<32, 0, false, false>(phase, indices, gq);
                }
                (32, 0, true, false) => {
                    return self.eval_avxvnni_fast::<32, 0, true, false>(phase, indices, gq);
                }
                (32, 0, false, true) => {
                    return self.eval_avxvnni_fast::<32, 0, false, true>(phase, indices, gq);
                }
                (32, 8, false, false) => {
                    return self.eval_avxvnni_fast::<32, 8, false, false>(phase, indices, gq);
                }
                (32, 8, true, false) => {
                    return self.eval_avxvnni_fast::<32, 8, true, false>(phase, indices, gq);
                }
                (48, 8, false, false) => {
                    return self.eval_avxvnni_fast::<48, 8, false, false>(phase, indices, gq);
                }
                (48, 8, true, false) => {
                    return self.eval_avxvnni_fast::<48, 8, true, false>(phase, indices, gq);
                }
                (56, 8, false, false) => {
                    return self.eval_avxvnni_fast::<56, 8, false, false>(phase, indices, gq);
                }
                (56, 8, true, false) => {
                    return self.eval_avxvnni_fast::<56, 8, true, false>(phase, indices, gq);
                }
                (64, 0, false, false) => {
                    return self.eval_avxvnni_fast::<64, 0, false, false>(phase, indices, gq);
                }
                (64, 0, true, false) => {
                    return self.eval_avxvnni_fast::<64, 0, true, false>(phase, indices, gq);
                }
                (64, 0, false, true) => {
                    return self.eval_avxvnni_fast::<64, 0, false, true>(phase, indices, gq);
                }
                _ => {}
            }
        }
        self.evaluate_scalar(phase, indices, gq)
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn dispatch_avx2(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> i32 {
        if self.cfg.n_slots == 1 && self.cfg.w2_dim == OPN4_SECOND {
            match (
                self.cfg.main_dim,
                self.cfg.skip_dim,
                self.cfg.use_film,
                self.cfg.shared_skip,
            ) {
                (24, 8, false, false) => {
                    return self.eval_avx2_fast::<24, 8, false, false>(phase, indices, gq);
                }
                (24, 8, true, false) => {
                    return self.eval_avx2_fast::<24, 8, true, false>(phase, indices, gq);
                }
                (32, 0, false, false) => {
                    return self.eval_avx2_fast::<32, 0, false, false>(phase, indices, gq);
                }
                (32, 0, true, false) => {
                    return self.eval_avx2_fast::<32, 0, true, false>(phase, indices, gq);
                }
                (32, 0, false, true) => {
                    return self.eval_avx2_fast::<32, 0, false, true>(phase, indices, gq);
                }
                (32, 8, false, false) => {
                    return self.eval_avx2_fast::<32, 8, false, false>(phase, indices, gq);
                }
                (32, 8, true, false) => {
                    return self.eval_avx2_fast::<32, 8, true, false>(phase, indices, gq);
                }
                (48, 8, false, false) => {
                    return self.eval_avx2_fast::<48, 8, false, false>(phase, indices, gq);
                }
                (48, 8, true, false) => {
                    return self.eval_avx2_fast::<48, 8, true, false>(phase, indices, gq);
                }
                (56, 8, false, false) => {
                    return self.eval_avx2_fast::<56, 8, false, false>(phase, indices, gq);
                }
                (56, 8, true, false) => {
                    return self.eval_avx2_fast::<56, 8, true, false>(phase, indices, gq);
                }
                (64, 0, false, false) => {
                    return self.eval_avx2_fast::<64, 0, false, false>(phase, indices, gq);
                }
                (64, 0, true, false) => {
                    return self.eval_avx2_fast::<64, 0, true, false>(phase, indices, gq);
                }
                (64, 0, false, true) => {
                    return self.eval_avx2_fast::<64, 0, false, true>(phase, indices, gq);
                }
                _ => {}
            }
        }
        self.evaluate_scalar(phase, indices, gq)
    }

    /// Zero-spill AVX2 L1 gather (1-Slot fast path) + optional FiLM / shared skip + Pairwise CReLU!
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn build_l1_avx2_fast<
        const MAIN: usize,
        const SKIP: usize,
        const FILM: bool,
        const SHARED_SKIP: bool,
    >(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> ([i16; 8], i32, [[u8; 32]; 4]) {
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

        let load_base = |off: usize| -> __m256i {
            let mut b = _mm256_loadu_si256(head.b1_q256.as_ptr().add(off).cast());
            b = _mm256_add_epi16(
                b,
                _mm256_mulhrs_epi16(
                    g0,
                    _mm256_loadu_si256(head.w1_glob_q256[0].as_ptr().add(off).cast()),
                ),
            );
            b = _mm256_add_epi16(
                b,
                _mm256_mulhrs_epi16(
                    g1,
                    _mm256_loadu_si256(head.w1_glob_q256[1].as_ptr().add(off).cast()),
                ),
            );
            b = _mm256_add_epi16(
                b,
                _mm256_mulhrs_epi16(
                    g2,
                    _mm256_loadu_si256(head.w1_glob_q256[2].as_ptr().add(off).cast()),
                ),
            );
            b
        };
        let bk0 = load_base(0);
        let bk1 = load_base(16);
        let bk2 = if MAIN > 32 { load_base(32) } else { c0 };
        let bk3 = if MAIN > 48 { load_base(48) } else { c0 };

        let gm0 = if FILM {
            _mm256_loadu_si256(head.gamma_q8192.as_ptr().cast())
        } else {
            c0
        };
        let gm1 = if FILM {
            _mm256_loadu_si256(head.gamma_q8192.as_ptr().add(16).cast())
        } else {
            c0
        };
        let gm2 = if FILM && MAIN > 32 {
            _mm256_loadu_si256(head.gamma_q8192.as_ptr().add(32).cast())
        } else {
            c0
        };
        let gm3 = if FILM && MAIN > 48 {
            _mm256_loadu_si256(head.gamma_q8192.as_ptr().add(48).cast())
        } else {
            c0
        };

        let act = |x: __m256i, gm: __m256i, bk: __m256i| -> __m256i {
            let p = if FILM {
                _mm256_add_epi16(_mm256_mulhrs_epi16(_mm256_slli_epi16(x, 2), gm), bk)
            } else {
                _mm256_add_epi16(x, bk)
            };
            _mm256_min_epi16(_mm256_max_epi16(p, c0), c255)
        };

        let mut pw = [[0u8; 32]; 4];
        let mut skip_v = _mm_setzero_si128();
        let mut sh0 = c0;
        let mut sh1 = c0;
        let mut sh2 = c0;
        let mut sh3 = c0;

        for r in 0..4 {
            let mut a0 = c0;
            let mut a1 = c0;
            let mut a2 = c0;
            let mut a3 = c0;
            let mut sk_r = _mm_setzero_si128();

            for pat in 0..14 {
                let idx = usize::from(*indices.get_unchecked(pat * 4 + r));
                let ptr = emb_base.add((NN_OFFSETS[pat] + idx) * stride);
                a0 = _mm256_add_epi16(a0, _mm256_cvtepi8_epi16(_mm_loadu_si128(ptr.cast())));
                if (MAIN == 24 && SKIP == 8) || (MAIN == 32 && SKIP == 0) {
                    a1 = _mm256_add_epi16(
                        a1,
                        _mm256_cvtepi8_epi16(_mm_loadu_si128(ptr.add(16).cast())),
                    );
                } else if MAIN == 32 && SKIP == 8 {
                    a1 = _mm256_add_epi16(
                        a1,
                        _mm256_cvtepi8_epi16(_mm_loadu_si128(ptr.add(16).cast())),
                    );
                    sk_r =
                        _mm_add_epi16(sk_r, _mm_cvtepi8_epi16(_mm_loadl_epi64(ptr.add(32).cast())));
                } else if MAIN == 48 && SKIP == 8 {
                    a1 = _mm256_add_epi16(
                        a1,
                        _mm256_cvtepi8_epi16(_mm_loadu_si128(ptr.add(16).cast())),
                    );
                    a2 = _mm256_add_epi16(
                        a2,
                        _mm256_cvtepi8_epi16(_mm_loadu_si128(ptr.add(32).cast())),
                    );
                    sk_r =
                        _mm_add_epi16(sk_r, _mm_cvtepi8_epi16(_mm_loadl_epi64(ptr.add(48).cast())));
                } else if (MAIN == 56 && SKIP == 8) || (MAIN == 64 && SKIP == 0) {
                    a1 = _mm256_add_epi16(
                        a1,
                        _mm256_cvtepi8_epi16(_mm_loadu_si128(ptr.add(16).cast())),
                    );
                    a2 = _mm256_add_epi16(
                        a2,
                        _mm256_cvtepi8_epi16(_mm_loadu_si128(ptr.add(32).cast())),
                    );
                    a3 = _mm256_add_epi16(
                        a3,
                        _mm256_cvtepi8_epi16(_mm_loadu_si128(ptr.add(48).cast())),
                    );
                }
            }

            if SHARED_SKIP {
                sh0 = _mm256_add_epi16(sh0, a0);
                sh1 = _mm256_add_epi16(sh1, a1);
                if MAIN > 32 {
                    sh2 = _mm256_add_epi16(sh2, a2);
                }
                if MAIN > 48 {
                    sh3 = _mm256_add_epi16(sh3, a3);
                }
            }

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
                let m =
                    _mm256_srli_epi16(_mm256_adds_epu16(_mm256_mullo_epi16(lo_v, hi_v), c128), 8);
                let pk = _mm256_packus_epi16(m, c0);
                let bytes16 =
                    _mm_unpacklo_epi64(_mm256_castsi256_si128(pk), _mm256_extracti128_si256(pk, 1));
                _mm_storeu_si128(pw[r].as_mut_ptr().cast(), bytes16);
            } else if MAIN == 32 {
                if SKIP == 8 {
                    skip_v = _mm_add_epi16(skip_v, sk_r);
                }
                let p0 = act(a0, gm0, bk0);
                let p1 = act(a1, gm1, bk1);
                let m = _mm256_srli_epi16(_mm256_adds_epu16(_mm256_mullo_epi16(p0, p1), c128), 8);
                let pk = _mm256_packus_epi16(m, c0);
                let bytes16 =
                    _mm_unpacklo_epi64(_mm256_castsi256_si128(pk), _mm256_extracti128_si256(pk, 1));
                _mm_storeu_si128(pw[r].as_mut_ptr().cast(), bytes16);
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
                        _mm_mullo_epi16(
                            _mm256_castsi256_si128(p1),
                            _mm256_extracti128_si256(p2, 1),
                        ),
                        _mm_set1_epi16(128),
                    ),
                    8,
                );
                let pk0 = _mm256_packus_epi16(m0, c0);
                let bytes16 = _mm_unpacklo_epi64(
                    _mm256_castsi256_si128(pk0),
                    _mm256_extracti128_si256(pk0, 1),
                );
                _mm_storeu_si128(pw[r].as_mut_ptr().cast(), bytes16);
                let pk1 = _mm_packus_epi16(m1, _mm_setzero_si128());
                std::ptr::copy_nonoverlapping(
                    &pk1 as *const __m128i as *const u8,
                    pw[r].as_mut_ptr().add(16),
                    8,
                );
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
                let hi0 = _mm256_set_m128i(
                    _mm_alignr_epi8(p2_hi, p2_lo, 8),
                    _mm_alignr_epi8(p2_lo, p1_hi, 8),
                );
                let hi1 =
                    _mm256_set_m128i(_mm_srli_si128(p3_lo, 8), _mm_alignr_epi8(p3_lo, p2_hi, 8));
                let m0 = _mm256_srli_epi16(_mm256_adds_epu16(_mm256_mullo_epi16(p0, hi0), c128), 8);
                let m1 = _mm256_srli_epi16(_mm256_adds_epu16(_mm256_mullo_epi16(p1, hi1), c128), 8);
                let pk = _mm256_permute4x64_epi64(_mm256_packus_epi16(m0, m1), 0xD8);
                _mm256_storeu_si256(pw[r].as_mut_ptr().cast(), pk);
            } else if MAIN == 64 && SKIP == 0 {
                let p0 = act(a0, gm0, bk0);
                let p1 = act(a1, gm1, bk1);
                let p2 = act(a2, gm2, bk2);
                let p3 = act(a3, gm3, bk3);
                let m0 = _mm256_srli_epi16(_mm256_adds_epu16(_mm256_mullo_epi16(p0, p2), c128), 8);
                let m1 = _mm256_srli_epi16(_mm256_adds_epu16(_mm256_mullo_epi16(p1, p3), c128), 8);
                let pk = _mm256_permute4x64_epi64(_mm256_packus_epi16(m0, m1), 0xD8);
                _mm256_storeu_si256(pw[r].as_mut_ptr().cast(), pk);
            }
        }

        let mut skip_sum = [0i16; 8];
        let skip_out_128 = if SHARED_SKIP {
            let swp = head.skip_w_q10.as_ptr();
            let mut acc = _mm256_add_epi32(
                _mm256_madd_epi16(sh0, _mm256_loadu_si256(swp.cast())),
                _mm256_madd_epi16(sh1, _mm256_loadu_si256(swp.add(16).cast())),
            );
            if MAIN > 32 {
                acc = _mm256_add_epi32(
                    acc,
                    _mm256_madd_epi16(sh2, _mm256_loadu_si256(swp.add(32).cast())),
                );
            }
            if MAIN > 48 {
                acc = _mm256_add_epi32(
                    acc,
                    _mm256_madd_epi16(sh3, _mm256_loadu_si256(swp.add(48).cast())),
                );
            }
            let lo = _mm256_castsi256_si128(acc);
            let hi = _mm256_extracti128_si256(acc, 1);
            let s4 = _mm_add_epi32(lo, hi);
            let s2 = _mm_add_epi32(s4, _mm_srli_si128(s4, 8));
            let s1 = _mm_add_epi32(s2, _mm_srli_si128(s2, 4));
            (_mm_cvtsi128_si32(s1) + 1024) >> 11
        } else if SKIP == 8 {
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
    unsafe fn finish_l2_avx2_fast(
        head: &PackedHeadPure,
        accs: [[std::arch::x86_64::__m256i; 2]; 4],
    ) -> i32 {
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
            let p0 = _mm256_add_epi32(
                _mm256_srai_epi32(_mm256_mullo_epi32(accs[r][0], sc), 8),
                b2_0,
            );
            let p1 = _mm256_add_epi32(
                _mm256_srai_epi32(_mm256_mullo_epi32(accs[r][1], sc), 8),
                b2_1,
            );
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
    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn eval_avxvnni_fast<
        const MAIN: usize,
        const SKIP: usize,
        const FILM: bool,
        const SHARED_SKIP: bool,
    >(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> i32 {
        use std::arch::x86_64::*;
        let (_, skip_out_128, pw) =
            self.build_l1_avx2_fast::<MAIN, SKIP, FILM, SHARED_SKIP>(phase, indices, gq);
        let head = &self.packed[phase];
        let mut a0_0 = _mm256_setzero_si256();
        let mut a0_1 = _mm256_setzero_si256();
        let mut a1_0 = _mm256_setzero_si256();
        let mut a1_1 = _mm256_setzero_si256();
        let mut a2_0 = _mm256_setzero_si256();
        let mut a2_1 = _mm256_setzero_si256();
        let mut a3_0 = _mm256_setzero_si256();
        let mut a3_1 = _mm256_setzero_si256();

        let q_per_dir = MAIN / 8;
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
                dpbusd!(a0_0, u0, w0);
                dpbusd!(a0_1, u0, w1);
                dpbusd!(a1_0, u1, w0);
                dpbusd!(a1_1, u1, w1);
                dpbusd!(a2_0, u2, w0);
                dpbusd!(a2_1, u2, w1);
                dpbusd!(a3_0, u3, w0);
                dpbusd!(a3_1, u3, w1);
            }
        }
        skip_out_128
            + Self::finish_l2_avx2_fast(
                head,
                [[a0_0, a0_1], [a1_0, a1_1], [a2_0, a2_1], [a3_0, a3_1]],
            )
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe fn eval_avx2_fast<
        const MAIN: usize,
        const SKIP: usize,
        const FILM: bool,
        const SHARED_SKIP: bool,
    >(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> i32 {
        use std::arch::x86_64::*;
        let (_, skip_out_128, pw) =
            self.build_l1_avx2_fast::<MAIN, SKIP, FILM, SHARED_SKIP>(phase, indices, gq);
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
        let q_per_dir = MAIN / 8;
        let mut wp = head.w2_i8.as_ptr();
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
                        let u =
                            _mm256_set1_epi32(std::ptr::read_unaligned($p.add(o) as *const i32));
                        let uh = _mm256_and_si256(_mm256_srli_epi16(u, 1), mask7f);
                        let ul = _mm256_and_si256(u, mask1);
                        let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(uh, w0), ones16);
                        let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(uh, w1), ones16);
                        let q0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ul, w0), ones16);
                        let q1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ul, w1), ones16);
                        $acc0 =
                            _mm256_add_epi32($acc0, _mm256_add_epi32(_mm256_slli_epi32(p0, 1), q0));
                        $acc1 =
                            _mm256_add_epi32($acc1, _mm256_add_epi32(_mm256_slli_epi32(p1, 1), q1));
                    };
                }
                one!(p0, a0_0, a0_1);
                one!(p1, a1_0, a1_1);
                one!(p2, a2_0, a2_1);
                one!(p3, a3_0, a3_1);
            }
        }
        skip_out_128
            + Self::finish_l2_avx2_fast(
                head,
                [[a0_0, a0_1], [a1_0, a1_1], [a2_0, a2_1], [a3_0, a3_1]],
            )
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
                let mut b = if let Some(e) = &head.ext {
                    e.b1_q256[slot][ch]
                } else {
                    head.b1_q256[ch]
                };
                for g in 0..PEN_GLOBALS {
                    let wg = if let Some(e) = &head.ext {
                        e.w1_glob_q256[slot][g][ch]
                    } else {
                        head.w1_glob_q256[g][ch]
                    };
                    b = b.wrapping_add(Self::mulhrs_i16(gq[g], wg));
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
                        let gm = if let Some(e) = &head.ext {
                            e.gamma_q8192[slot][k]
                        } else {
                            head.gamma_q8192[k]
                        };
                        pre[k] = Self::mulhrs_i16(acc[slot][k].wrapping_shl(2), gm)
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
                    let s = i32::from(pw[0][j])
                        + i32::from(pw[1][j])
                        + i32::from(pw[2][j])
                        + i32::from(pw[3][j]);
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
            let s = i32::from(pw[0][j])
                + i32::from(pw[1][j])
                + i32::from(pw[2][j])
                + i32::from(pw[3][j]);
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
            PureNnueConfig::new(32, 0, 6, false).with_shared_skip(true),
            PureNnueConfig::new(64, 0, 6, false).with_shared_skip(true),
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
                let idx: &[u16; FEATURE_COUNT] =
                    st.current_indices()[..FEATURE_COUNT].try_into().unwrap();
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

        // Verify EndgameOrd16 (L1 + V2 W2=8/16 + Pairwise W2=8/16/32 + parity 1/2 buckets + custom ply 30..49 range) & OPN4 parity buckets round-trip + SIMD bit-exactness
        for &(w2_dim, pairwise, n_bkt, phase_start, num_phases) in &[
            (
                0usize,
                false,
                1usize,
                OPN4_ORD16_PHASE_START,
                OPN4_ORD16_PHASES,
            ),
            (0, false, 3, 30, 18),
            (0, false, 4, 30, 24),
            (8, false, 1, OPN4_ORD16_PHASE_START, OPN4_ORD16_PHASES),
            (8, false, 2, OPN4_ORD16_PHASE_START, OPN4_ORD16_PHASES),
            (16, false, 2, OPN4_ORD16_PHASE_START, OPN4_ORD16_PHASES),
            (16, false, 1, 30, 20),
            (8, true, 1, 30, 20),
            (16, true, 1, 30, 20),
            (16, true, 4, 30, 24),
            (32, true, 1, 30, 20),
        ] {
            let mut rng = 0x16a0_beef_cafe_5678u64
                ^ ((w2_dim as u64) << 8)
                ^ (n_bkt as u64)
                ^ ((phase_start as u64) << 16)
                ^ (u64::from(pairwise) << 24);
            let mut next_f = || -> f32 {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                ((rng & 0xffff) as f32 / 32768.0 - 1.0) * 0.45
            };
            let mut o_emb = vec![0.0f32; n_bkt * OPN4_STATES * OPN4_ORD16_DIM];
            for b in 0..n_bkt {
                for s in 0..OPN4_STATES {
                    if (s & 31) == 0 || s < 4096 {
                        for k in 0..OPN4_ORD16_DIM {
                            o_emb[(b * OPN4_STATES + s) * OPN4_ORD16_DIM + k] = next_f();
                        }
                    }
                }
            }
            let hlen = opn4_ord16_head_len_ext(w2_dim, pairwise);
            let o_heads: Vec<Vec<f32>> = (0..num_phases)
                .map(|_| (0..hlen).map(|_| next_f() * 2.5).collect())
                .collect();
            let ord16 = EndgameOrd16::from_f32_range_ext(
                w2_dim,
                n_bkt,
                phase_start,
                pairwise,
                &o_emb,
                &o_heads,
            )
            .unwrap();
            let cfg = PureNnueConfig::new(64, 0, 12, false)
                .with_shared_skip(true)
                .with_parity_buckets(true);
            assert_eq!(cfg.bucket_of(0), 0);
            assert_eq!(cfg.bucket_of(1), 1);
            assert_eq!(cfg.bucket_of(10), 2);
            assert_eq!(cfg.bucket_of(11), 3);
            assert_eq!(cfg.bucket_of(58), 10);
            assert_eq!(cfg.bucket_of(59), 11);
            let emb = vec![0.0f32; cfg.n_buckets * OPN4_STATES * cfg.stride()];
            let heads: Vec<Vec<f32>> = (0..PHASE_COUNT)
                .map(|_| vec![0.0f32; cfg.head_len()])
                .collect();
            let mut net =
                PureNnueNetwork::from_f32(cfg, &emb, &heads, EndgameOrderingHead::default())
                    .unwrap();
            net.set_ord16(Some(ord16));
            let mut buf = Vec::new();
            net.write(&mut buf).unwrap();
            let loaded = PureNnueNetwork::read(&buf[4..]).unwrap();
            assert!(loaded.config().parity_buckets);
            let loaded_o16 = loaded.ord16().expect("ord16 round-trip missing");
            assert_eq!(loaded_o16.w2_dim(), w2_dim);
            assert_eq!(loaded_o16.pairwise(), pairwise);
            assert_eq!(loaded_o16.n_buckets(), n_bkt);
            assert_eq!(loaded_o16.phase_start(), phase_start);
            assert_eq!(loaded_o16.num_phases(), num_phases);

            let mut board = Board::new();
            for step in 0..56 {
                let phase = phase_of(&board);
                if loaded_o16.covers_phase(phase) {
                    let st = EvalState::from_board(board);
                    let idx: &[u16; FEATURE_COUNT] =
                        st.current_indices()[..FEATURE_COUNT].try_into().unwrap();
                    let my_m = board.get_moves().count_ones();
                    let opp_m = board.get_opponent_moves().count_ones();
                    let gq = PureNnueNetwork::globals_q15(&board, my_m, opp_m);
                    let s_v = loaded_o16.evaluate_scalar(phase, idx, gq);
                    let f_v = loaded.evaluate_ordering(phase, &board, idx, my_m, opp_m);
                    assert_eq!(
                        s_v, f_v,
                        "ord16(w2={w2_dim},pw={pairwise},bkt={n_bkt},ps={phase_start}) mismatch step={step} phase={phase}"
                    );
                    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
                    if pairwise {
                        let avx2_v = unsafe {
                            match w2_dim {
                                8 => loaded_o16.evaluate_pw_w8_avx2(phase, idx, gq),
                                16 => loaded_o16.evaluate_pw_w16_avx2(phase, idx, gq),
                                32 => loaded_o16.evaluate_pw_w32_avx2(phase, idx, gq),
                                _ => unreachable!(),
                            }
                        };
                        assert_eq!(
                            s_v, avx2_v,
                            "ord16 pw avx2 mismatch w2={w2_dim} step={step}"
                        );
                    }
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
