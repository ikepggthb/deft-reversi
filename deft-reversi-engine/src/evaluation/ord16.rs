//! 終盤軽量オーダリング専用 16ch ニューラルネットワーク（`EndgameOrd16`: `O16A` / `O16B`）。
//!
//! 終盤の残り 13〜30 マス付近（`use_pen == false` のオーダリング経路）で L3 キャッシュへ常駐させ、
//! フル `OPN4` 評価の 1/3〜1/4 程度のコストで高精度な手並び替えスコアを算出します。
//!
//! - `w2_dim == 0`: 1 層 SCReLU + 16ch 共有スキップ（`O16A`）
//! - `!pairwise, w2_dim ∈ {8, 16}`: 方向別 16ch CReLU（`0..=127`）+ C4 回転共有 `W2`（`64 -> w2_dim`）+ SCReLU + 16ch 共有スキップ（`O16B`）
//! - `pairwise, w2_dim ∈ {8, 16, 32}`: 方向別 Pairwise `16 -> 8`（`0..=127`）+ C4 回転共有 `W2`（`32 -> w2_dim`）+ SCReLU + 16ch 共有スキップ
//! - `n_buckets ∈ 1..=16`: `1` = 終盤共通（`8.94 MiB`）、`2` = 手番パリティ偶奇分離（`17.88 MiB`）、
//!   `3..=16` = 対象フェーズ範囲（`phase_start..phase_start + num_phases`）を均等分割

use super::{
    FEATURE_COUNT, HugeSlice, NN_OFFSETS, NN_WEIGHT_COUNT, PHASE_COUNT, pen::PEN_GLOBALS, simd,
};
use std::{
    io::{self, Read, Write},
    sync::Arc,
};

pub const OPN4_ORD16_TAG: &[u8; 4] = b"O16A";
pub const OPN4_ORD16_V2_TAG: &[u8; 4] = b"O16B";
pub const OPN4_ORD16_PHASE_START: usize = 36; // stones 40..=63 (empties 1..=24)
pub const OPN4_ORD16_PHASES: usize = PHASE_COUNT - OPN4_ORD16_PHASE_START; // 24
pub const OPN4_ORD16_DIM: usize = 16;
pub const OPN4_ORD16_HEAD_LEN: usize = PEN_GLOBALS * OPN4_ORD16_DIM + OPN4_ORD16_DIM * 3 + 1; // 97

const ORD16_STATES: usize = NN_WEIGHT_COUNT; // 586,116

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
        let expected = n_buckets * ORD16_STATES * OPN4_ORD16_DIM;
        let hlen = opn4_ord16_head_len_ext(w2_dim, pairwise);
        if embeddings_f32.len() != expected || heads_f32.iter().any(|h| h.len() != hlen) {
            return Err("invalid EndgameOrd16 dimensions");
        }
        let mut emb = HugeSlice::new_filled(expected + 32, 0i8);
        for (dst, &src) in emb.as_mut_slice()[..expected]
            .iter_mut()
            .zip(embeddings_f32.iter())
        {
            *dst = (src.clamp(-0.5, 0.5) * 256.0).round().clamp(-127.0, 127.0) as i8;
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
        for (g, dst_row) in w1_glob_q256.iter_mut().enumerate() {
            for (k, dst) in dst_row.iter_mut().enumerate() {
                *dst = (h[g * OPN4_ORD16_DIM + k] * 256.0)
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
        for (k, dst) in b1_q256.iter_mut().enumerate() {
            *dst = (h[off_b1 + k] * 256.0).round().clamp(-32767.0, 32767.0) as i16;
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
            for (k, dst) in skip_w_q10.iter_mut().enumerate() {
                *dst = (h[off_skip + k] * 1024.0).round().clamp(-32767.0, 32767.0) as i16;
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
        let n_emb = self.n_buckets * ORD16_STATES * OPN4_ORD16_DIM;
        let slice = &self.embeddings.as_slice()[..n_emb];
        // SAFETY: `&[i8]` と `&[u8]` は同一サイズ・アラインメント 1 のバイト列です。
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
        let n_emb = n_buckets * ORD16_STATES * OPN4_ORD16_DIM;
        let mut emb = HugeSlice::new_filled(n_emb + 32, 0i8);
        {
            let slice = &mut emb.as_mut_slice()[..n_emb];
            // SAFETY: `&mut [i8]` と `&mut [u8]` は同一サイズ・アラインメント 1 のバイト列です。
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
            let use_vnni = simd::has_avxvnni();
            // SAFETY: AVX2 はコンパイル時有効。`use_vnni` が真のときのみ AVX-VNNI カーネルを呼ぶ。
            unsafe {
                match (self.pairwise, self.w2_dim) {
                    (false, 0) => self.evaluate_l1_avx2(phase, indices, gq),
                    (false, 8) => {
                        let (head, skip, c_u8) = self.eval_v2_l1_avx2(phase, indices, gq);
                        if use_vnni {
                            Self::w2_w8_avxvnni(head, skip, &c_u8)
                        } else {
                            Self::w2_w8_avx2(head, skip, &c_u8)
                        }
                    }
                    (false, 16) => {
                        let (head, skip, c_u8) = self.eval_v2_l1_avx2(phase, indices, gq);
                        if use_vnni {
                            Self::w2_w16_avxvnni(head, skip, &c_u8)
                        } else {
                            Self::w2_w16_avx2(head, skip, &c_u8)
                        }
                    }
                    (true, 8) => {
                        let (head, skip, pw_u8) = self.eval_pw_l1_avx2(phase, indices, gq);
                        if use_vnni {
                            Self::w2_w8_avxvnni(head, skip, &pw_u8)
                        } else {
                            Self::w2_w8_avx2(head, skip, &pw_u8)
                        }
                    }
                    (true, 16) => {
                        let (head, skip, pw_u8) = self.eval_pw_l1_avx2(phase, indices, gq);
                        if use_vnni {
                            Self::w2_w16_avxvnni(head, skip, &pw_u8)
                        } else {
                            Self::w2_w16_avx2(head, skip, &pw_u8)
                        }
                    }
                    (true, 32) => {
                        let (head, skip, pw_u8) = self.eval_pw_l1_avx2(phase, indices, gq);
                        if use_vnni {
                            Self::w2_w32_avxvnni(head, skip, &pw_u8)
                        } else {
                            Self::w2_w32_avx2(head, skip, &pw_u8)
                        }
                    }
                    _ => self.evaluate_scalar(phase, indices, gq),
                }
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            self.evaluate_scalar(phase, indices, gq)
        }
    }

    /// テスト用: AVX-VNNI を無効化した純 AVX2 経路を直接実行します。
    #[cfg(all(test, target_arch = "x86_64", target_feature = "avx2"))]
    pub(super) fn evaluate_avx2_only(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> i32 {
        // SAFETY: AVX2 はコンパイル時有効。
        unsafe {
            match (self.pairwise, self.w2_dim) {
                (false, 0) => self.evaluate_l1_avx2(phase, indices, gq),
                (false, 8) => {
                    let (head, skip, c_u8) = self.eval_v2_l1_avx2(phase, indices, gq);
                    Self::w2_w8_avx2(head, skip, &c_u8)
                }
                (false, 16) => {
                    let (head, skip, c_u8) = self.eval_v2_l1_avx2(phase, indices, gq);
                    Self::w2_w16_avx2(head, skip, &c_u8)
                }
                (true, 8) => {
                    let (head, skip, pw_u8) = self.eval_pw_l1_avx2(phase, indices, gq);
                    Self::w2_w8_avx2(head, skip, &pw_u8)
                }
                (true, 16) => {
                    let (head, skip, pw_u8) = self.eval_pw_l1_avx2(phase, indices, gq);
                    Self::w2_w16_avx2(head, skip, &pw_u8)
                }
                (true, 32) => {
                    let (head, skip, pw_u8) = self.eval_pw_l1_avx2(phase, indices, gq);
                    Self::w2_w32_avx2(head, skip, &pw_u8)
                }
                _ => self.evaluate_scalar(phase, indices, gq),
            }
        }
    }

    #[inline]
    fn sum_dir_embeddings_scalar(
        emb: &[i8],
        bkt_off: usize,
        indices: &[u16; FEATURE_COUNT],
        r: usize,
    ) -> [i16; OPN4_ORD16_DIM] {
        let mut a = [0i16; OPN4_ORD16_DIM];
        for (pat, &nn_off) in NN_OFFSETS.iter().enumerate() {
            let st = bkt_off + nn_off + usize::from(indices[pat * 4 + r]);
            let row = &emb[st * OPN4_ORD16_DIM..st * OPN4_ORD16_DIM + OPN4_ORD16_DIM];
            for (dst, &v) in a.iter_mut().zip(row.iter()) {
                *dst = dst.wrapping_add(i16::from(v));
            }
        }
        a
    }

    #[inline]
    fn eval_w2_scalar<const N: usize>(
        head: &PackedOrd16Head,
        w2_dim: usize,
        src_u8: &[[u8; N]; 4],
        skip_out_128: i32,
    ) -> i32 {
        let q_per_dir = N / 4;
        let mut out_acc = 0i32;
        for r in 0..4 {
            let mut l2 = [0i32; 32];
            for d in 0..4 {
                let src = &src_u8[(d + r) & 3];
                for q in 0..q_per_dir {
                    let q_idx = d * q_per_dir + q;
                    let u0 = i32::from(src[q * 4]);
                    let u1 = i32::from(src[q * 4 + 1]);
                    let u2 = i32::from(src[q * 4 + 2]);
                    let u3 = i32::from(src[q * 4 + 3]);
                    for (j, l2_j) in l2[..w2_dim].iter_mut().enumerate() {
                        let w = &head.w2_i8[(q_idx * w2_dim + j) * 4..][..4];
                        *l2_j += u0 * i32::from(w[0])
                            + u1 * i32::from(w[1])
                            + u2 * i32::from(w[2])
                            + u3 * i32::from(w[3]);
                    }
                }
            }
            for (j, &l2_j) in l2[..w2_dim].iter().enumerate() {
                let p2 = ((l2_j * head.w2_scale) >> 7) + head.b2_q10[j];
                let c = p2.clamp(0, 1024);
                let h2 = (c * c + 512) >> 10;
                out_acc += h2 * i32::from(head.out_i16[j]);
            }
        }
        ((out_acc + 512) >> 10) + skip_out_128 + head.bias_128
    }

    pub fn evaluate_scalar(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> i32 {
        let head = &self.packed[phase - self.phase_start];
        let bkt_off = self.bucket_of(phase) * ORD16_STATES;
        let emb = self.embeddings.as_slice();
        let mut base = head.b1_q256;
        for (g, &gv) in gq.iter().enumerate() {
            for (dst, &w) in base.iter_mut().zip(head.w1_glob_q256[g].iter()) {
                *dst = dst.wrapping_add(simd::mulhrs_i16(gv, w));
            }
        }
        let mut a_sum = [0i16; OPN4_ORD16_DIM];
        if self.w2_dim == 0 {
            let mut h_sum = [0i16; OPN4_ORD16_DIM];
            for r in 0..4 {
                let a = Self::sum_dir_embeddings_scalar(emb, bkt_off, indices, r);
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
            for (r, pw_r) in pw_u8.iter_mut().enumerate() {
                let a = Self::sum_dir_embeddings_scalar(emb, bkt_off, indices, r);
                for (dst, &v) in a_sum.iter_mut().zip(a.iter()) {
                    *dst = dst.wrapping_add(v);
                }
                for (k, dst) in pw_r.iter_mut().enumerate() {
                    let c_lo = a[k].wrapping_add(base[k]).clamp(0, 255) as u16;
                    let c_hi = a[k + 8].wrapping_add(base[k + 8]).clamp(0, 255) as u16;
                    *dst = ((c_lo.wrapping_mul(c_hi).saturating_add(256)) >> 9) as u8;
                }
            }
            let skip_acc: i32 = a_sum
                .iter()
                .zip(head.skip_w_q10.iter())
                .map(|(&a, &w)| i32::from(a) * i32::from(w))
                .sum();
            let skip_out_128 = (skip_acc + 1024) >> 11;
            return Self::eval_w2_scalar(head, self.w2_dim, &pw_u8, skip_out_128);
        }

        let mut c_u8 = [[0u8; OPN4_ORD16_DIM]; 4];
        for (r, c_r) in c_u8.iter_mut().enumerate() {
            let a = Self::sum_dir_embeddings_scalar(emb, bkt_off, indices, r);
            for k in 0..OPN4_ORD16_DIM {
                a_sum[k] = a_sum[k].wrapping_add(a[k]);
                c_r[k] = (a[k].wrapping_add(base[k]).clamp(0, 255) >> 1) as u8;
            }
        }
        let skip_acc: i32 = a_sum
            .iter()
            .zip(head.skip_w_q10.iter())
            .map(|(&a, &w)| i32::from(a) * i32::from(w))
            .sum();
        let skip_out_128 = (skip_acc + 1024) >> 11;
        Self::eval_w2_scalar(head, self.w2_dim, &c_u8, skip_out_128)
    }

    /// # Safety
    /// 呼び出し側は AVX2 が利用可能な環境であることを保証する必要があります。
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn load_base_avx2(
        head: &PackedOrd16Head,
        gq: [i16; PEN_GLOBALS],
    ) -> std::arch::x86_64::__m256i {
        use std::arch::x86_64::*;
        // SAFETY: AVX2 有効。`b1_q256` と `w1_glob_q256[0..3]` は各 16 × `i16` = 32B。
        unsafe {
            let g0 = _mm256_set1_epi16(gq[0]);
            let g1 = _mm256_set1_epi16(gq[1]);
            let g2 = _mm256_set1_epi16(gq[2]);
            let mut base = _mm256_loadu_si256(head.b1_q256.as_ptr().cast());
            base = _mm256_add_epi16(
                base,
                _mm256_mulhrs_epi16(g0, _mm256_loadu_si256(head.w1_glob_q256[0].as_ptr().cast())),
            );
            base = _mm256_add_epi16(
                base,
                _mm256_mulhrs_epi16(g1, _mm256_loadu_si256(head.w1_glob_q256[1].as_ptr().cast())),
            );
            _mm256_add_epi16(
                base,
                _mm256_mulhrs_epi16(g2, _mm256_loadu_si256(head.w1_glob_q256[2].as_ptr().cast())),
            )
        }
    }

    /// # Safety
    /// 呼び出し側は AVX2 が利用可能であり、`indices` が各パターンの有効範囲内であることを保証する必要があります。
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn sum_dir_embeddings_avx2(
        emb_base: *const i8,
        bkt_off: usize,
        indices: &[u16; FEATURE_COUNT],
        r: usize,
    ) -> std::arch::x86_64::__m256i {
        use std::arch::x86_64::*;
        // SAFETY: `bkt_off + NN_OFFSETS[pat] + idx < n_buckets * ORD16_STATES` かつ末尾 +32B パディング済み。
        unsafe {
            let mut a = _mm256_setzero_si256();
            for (pat, &nn_off) in NN_OFFSETS.iter().enumerate() {
                let idx = usize::from(*indices.get_unchecked(pat * 4 + r));
                let ptr = emb_base.add((bkt_off + nn_off + idx) * OPN4_ORD16_DIM);
                a = _mm256_add_epi16(a, _mm256_cvtepi8_epi16(_mm_loadu_si128(ptr.cast())));
            }
            a
        }
    }

    /// # Safety
    /// 呼び出し側は AVX2 が利用可能であることを保証する必要があります。
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn eval_skip_avx2(head: &PackedOrd16Head, a_sum: std::arch::x86_64::__m256i) -> i32 {
        use std::arch::x86_64::*;
        // SAFETY: AVX2 有効。`skip_w_q10` は 16 × `i16` = 32B。
        unsafe {
            let sw = _mm256_loadu_si256(head.skip_w_q10.as_ptr().cast());
            (simd::hsum_epi32(_mm256_madd_epi16(a_sum, sw)) + 1024) >> 11
        }
    }

    /// # Safety
    /// 呼び出し側は AVX2 が利用可能であり、`phase` が対象範囲内であることを保証する必要があります。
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
        let bkt_off = self.bucket_of(phase) * ORD16_STATES;
        let emb_base = self.embeddings.as_slice().as_ptr();
        // SAFETY: AVX2 有効。`emb_base` / `head` は有効な配列を指す。
        unsafe {
            let c0 = _mm256_setzero_si256();
            let c255 = _mm256_set1_epi16(255);
            let c128 = _mm256_set1_epi16(128);
            let base = Self::load_base_avx2(head, gq);
            let mut a_sum = c0;
            let mut h_sum = c0;
            for r in 0..4 {
                let a = Self::sum_dir_embeddings_avx2(emb_base, bkt_off, indices, r);
                a_sum = _mm256_add_epi16(a_sum, a);
                let c = _mm256_min_epi16(_mm256_max_epi16(_mm256_add_epi16(a, base), c0), c255);
                let h = _mm256_srli_epi16(_mm256_adds_epu16(_mm256_mullo_epi16(c, c), c128), 8);
                h_sum = _mm256_add_epi16(h_sum, h);
            }
            let ow = _mm256_loadu_si256(head.out_w_q10.as_ptr().cast());
            let sw = _mm256_loadu_si256(head.skip_w_q10.as_ptr().cast());
            let prod = _mm256_add_epi32(_mm256_madd_epi16(h_sum, ow), _mm256_madd_epi16(a_sum, sw));
            ((simd::hsum_epi32(prod) + 1024) >> 11) + head.bias_128
        }
    }

    /// # Safety
    /// 呼び出し側は AVX2 が利用可能であり、`phase` が対象範囲内であることを保証する必要があります。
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
        let bkt_off = self.bucket_of(phase) * ORD16_STATES;
        let emb_base = self.embeddings.as_slice().as_ptr();
        // SAFETY: AVX2 有効。出力 `c_u8` の各バイトは `clamp(0, 255) >> 1 <= 127`（`u7`）。
        unsafe {
            let c0 = _mm256_setzero_si256();
            let c255 = _mm256_set1_epi16(255);
            let base = Self::load_base_avx2(head, gq);
            let mut a_sum = c0;
            let mut c_u8 = [[0u8; 16]; 4];
            for (r, dst_r) in c_u8.iter_mut().enumerate() {
                let a = Self::sum_dir_embeddings_avx2(emb_base, bkt_off, indices, r);
                a_sum = _mm256_add_epi16(a_sum, a);
                let c16 = _mm256_srli_epi16(
                    _mm256_min_epi16(_mm256_max_epi16(_mm256_add_epi16(a, base), c0), c255),
                    1,
                );
                let packed = _mm_packus_epi16(
                    _mm256_castsi256_si128(c16),
                    _mm256_extracti128_si256(c16, 1),
                );
                _mm_storeu_si128(dst_r.as_mut_ptr().cast(), packed);
            }
            let skip_out_128 = Self::eval_skip_avx2(head, a_sum);
            (head, skip_out_128, c_u8)
        }
    }

    /// # Safety
    /// 呼び出し側は AVX2 が利用可能であり、`phase` が対象範囲内であることを保証する必要があります。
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
        let bkt_off = self.bucket_of(phase) * ORD16_STATES;
        let emb_base = self.embeddings.as_slice().as_ptr();
        // SAFETY: AVX2 有効。出力 `pw_u8` の各バイトは `(255 * 255 + 256) >> 9 = 127` 以下（`u7`）。
        unsafe {
            let c0 = _mm256_setzero_si256();
            let c255 = _mm256_set1_epi16(255);
            let c256_128 = _mm_set1_epi16(256);
            let z128 = _mm_setzero_si128();
            let base = Self::load_base_avx2(head, gq);
            let mut a_sum = c0;
            let mut pw_u8 = [[0u8; 8]; 4];
            for (r, dst_r) in pw_u8.iter_mut().enumerate() {
                let a = Self::sum_dir_embeddings_avx2(emb_base, bkt_off, indices, r);
                a_sum = _mm256_add_epi16(a_sum, a);
                let c = _mm256_min_epi16(_mm256_max_epi16(_mm256_add_epi16(a, base), c0), c255);
                let c_lo = _mm256_castsi256_si128(c);
                let c_hi = _mm256_extracti128_si256(c, 1);
                let pw16 = _mm_srli_epi16(_mm_adds_epu16(_mm_mullo_epi16(c_lo, c_hi), c256_128), 9);
                let packed = _mm_packus_epi16(pw16, z128);
                _mm_storel_epi64(dst_r.as_mut_ptr().cast(), packed);
            }
            let skip_out_128 = Self::eval_skip_avx2(head, a_sum);
            (head, skip_out_128, pw_u8)
        }
    }

    /// # Safety
    /// 呼び出し側は AVX2 が利用可能であることを保証する必要があります。
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn finish_v2_w8(head: &PackedOrd16Head, accs: [std::arch::x86_64::__m256i; 4]) -> i32 {
        use std::arch::x86_64::*;
        // SAFETY: AVX2 有効。`b2_q10`（32 要素）および `out_i16`（32 要素）の先頭 8 要素を参照。
        unsafe {
            let sc = _mm256_set1_epi32(head.w2_scale);
            let b2 = _mm256_loadu_si256(head.b2_q10.as_ptr().cast());
            let z = _mm256_setzero_si256();
            let q10 = _mm256_set1_epi32(1024);
            let half = _mm256_set1_epi32(512);
            let mut h_sum = z;
            for acc in accs {
                let p = _mm256_add_epi32(_mm256_srai_epi32(_mm256_mullo_epi32(acc, sc), 7), b2);
                let c = _mm256_min_epi32(_mm256_max_epi32(p, z), q10);
                let h = _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(c, c), half), 10);
                h_sum = _mm256_add_epi32(h_sum, h);
            }
            let ow = _mm256_cvtepi16_epi32(_mm_loadu_si128(head.out_i16.as_ptr().cast()));
            let prod = _mm256_mullo_epi32(h_sum, ow);
            ((simd::hsum_epi32(prod) + 512) >> 10) + head.bias_128
        }
    }

    /// 16 出力タイル（`half_off = 0` または `16`）分の SCReLU + 出力重み積を 8 レーン `i32` で返します。
    ///
    /// # Safety
    /// 呼び出し側は AVX2 が利用可能であり、`half_off <= 16` であることを保証する必要があります。
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn finish_v2_w16_tile(
        head: &PackedOrd16Head,
        half_off: usize,
        accs: [[std::arch::x86_64::__m256i; 2]; 4],
    ) -> std::arch::x86_64::__m256i {
        use std::arch::x86_64::*;
        // SAFETY: `half_off <= 16` より `half_off + 16 <= 32 == b2_q10.len() == out_i16.len()`。
        unsafe {
            let sc = _mm256_set1_epi32(head.w2_scale);
            let b2_0 = _mm256_loadu_si256(head.b2_q10.as_ptr().add(half_off).cast());
            let b2_1 = _mm256_loadu_si256(head.b2_q10.as_ptr().add(half_off + 8).cast());
            let z = _mm256_setzero_si256();
            let q10 = _mm256_set1_epi32(1024);
            let half = _mm256_set1_epi32(512);
            let mut sum0 = z;
            let mut sum1 = z;
            for acc in accs {
                let p0 =
                    _mm256_add_epi32(_mm256_srai_epi32(_mm256_mullo_epi32(acc[0], sc), 7), b2_0);
                let p1 =
                    _mm256_add_epi32(_mm256_srai_epi32(_mm256_mullo_epi32(acc[1], sc), 7), b2_1);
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
    }

    /// # Safety
    /// AVX2 有効、`N ∈ {8, 16}` かつ `src` の全バイトが `0..=127` であること。
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn w2_w8_avx2<const N: usize>(
        head: &PackedOrd16Head,
        skip_out_128: i32,
        src: &[[u8; N]; 4],
    ) -> i32 {
        use std::arch::x86_64::*;
        const { assert!(N == 8 || N == 16) };
        let q_per_dir = N / 4;
        // SAFETY: `w2_i8` は 64B アライン済みで長さ 1024B（最大 `16 * 32 = 512B`）。`src` 要素は `0..=127`。
        unsafe {
            let z = _mm256_setzero_si256();
            let ones = _mm256_set1_epi16(1);
            let mut acc = [z; 4];
            let w2 = head.w2_i8.as_ptr();
            for d in 0..4 {
                for q in 0..q_per_dir {
                    let w = _mm256_load_si256(w2.add((d * q_per_dir + q) * 32).cast());
                    for (r, acc_r) in acc.iter_mut().enumerate() {
                        let u = _mm256_set1_epi32(std::ptr::read_unaligned(
                            src[(d + r) & 3].as_ptr().add(q * 4).cast::<i32>(),
                        ));
                        *acc_r = simd::dpbusd_avx2_u7(*acc_r, u, w, ones);
                    }
                }
            }
            Self::finish_v2_w8(head, acc) + skip_out_128
        }
    }

    /// # Safety
    /// AVX2 + AVX-VNNI 有効、`N ∈ {8, 16}` であること。
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn w2_w8_avxvnni<const N: usize>(
        head: &PackedOrd16Head,
        skip_out_128: i32,
        src: &[[u8; N]; 4],
    ) -> i32 {
        use std::arch::x86_64::*;
        const { assert!(N == 8 || N == 16) };
        let q_per_dir = N / 4;
        // SAFETY: `target_feature` により AVX-VNNI 有効。`w2_i8` は 64B アライン済みで長さ 1024B。
        unsafe {
            let mut a0 = _mm256_setzero_si256();
            let mut a1 = _mm256_setzero_si256();
            let mut a2 = _mm256_setzero_si256();
            let mut a3 = _mm256_setzero_si256();
            let mut wp = head.w2_i8.as_ptr();
            for d in 0..4 {
                let p0 = src[d].as_ptr();
                let p1 = src[(d + 1) & 3].as_ptr();
                let p2 = src[(d + 2) & 3].as_ptr();
                let p3 = src[(d + 3) & 3].as_ptr();
                for q in 0..q_per_dir {
                    let o = q * 4;
                    let w = _mm256_load_si256(wp.cast());
                    wp = wp.add(32);
                    let u0 = _mm256_set1_epi32(std::ptr::read_unaligned(p0.add(o).cast::<i32>()));
                    let u1 = _mm256_set1_epi32(std::ptr::read_unaligned(p1.add(o).cast::<i32>()));
                    let u2 = _mm256_set1_epi32(std::ptr::read_unaligned(p2.add(o).cast::<i32>()));
                    let u3 = _mm256_set1_epi32(std::ptr::read_unaligned(p3.add(o).cast::<i32>()));
                    a0 = simd::dpbusd_vnni(a0, u0, w);
                    a1 = simd::dpbusd_vnni(a1, u1, w);
                    a2 = simd::dpbusd_vnni(a2, u2, w);
                    a3 = simd::dpbusd_vnni(a3, u3, w);
                }
            }
            Self::finish_v2_w8(head, [a0, a1, a2, a3]) + skip_out_128
        }
    }

    /// # Safety
    /// AVX2 有効、`N ∈ {8, 16}` かつ `src` の全バイトが `0..=127` であること。
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn w2_w16_avx2<const N: usize>(
        head: &PackedOrd16Head,
        skip_out_128: i32,
        src: &[[u8; N]; 4],
    ) -> i32 {
        use std::arch::x86_64::*;
        const { assert!(N == 8 || N == 16) };
        let q_per_dir = N / 4;
        // SAFETY: `w2_i8` は 64B アライン済みで長さ 1024B（最大 `16 * 64 = 1024B`）。`src` 要素は `0..=127`。
        unsafe {
            let z = _mm256_setzero_si256();
            let ones = _mm256_set1_epi16(1);
            let mut acc = [[z; 2]; 4];
            let w2 = head.w2_i8.as_ptr();
            for d in 0..4 {
                for q in 0..q_per_dir {
                    let base = (d * q_per_dir + q) * 64;
                    let w0 = _mm256_load_si256(w2.add(base).cast());
                    let w1 = _mm256_load_si256(w2.add(base + 32).cast());
                    for (r, acc_r) in acc.iter_mut().enumerate() {
                        let u = _mm256_set1_epi32(std::ptr::read_unaligned(
                            src[(d + r) & 3].as_ptr().add(q * 4).cast::<i32>(),
                        ));
                        acc_r[0] = simd::dpbusd_avx2_u7(acc_r[0], u, w0, ones);
                        acc_r[1] = simd::dpbusd_avx2_u7(acc_r[1], u, w1, ones);
                    }
                }
            }
            let prod = Self::finish_v2_w16_tile(head, 0, acc);
            ((simd::hsum_epi32(prod) + 512) >> 10) + head.bias_128 + skip_out_128
        }
    }

    /// # Safety
    /// AVX2 + AVX-VNNI 有効、`N ∈ {8, 16}` であること。
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn w2_w16_avxvnni<const N: usize>(
        head: &PackedOrd16Head,
        skip_out_128: i32,
        src: &[[u8; N]; 4],
    ) -> i32 {
        use std::arch::x86_64::*;
        const { assert!(N == 8 || N == 16) };
        let q_per_dir = N / 4;
        // SAFETY: `target_feature` により AVX-VNNI 有効。`w2_i8` は 64B アライン済みで長さ 1024B。
        unsafe {
            let mut a0_0 = _mm256_setzero_si256();
            let mut a0_1 = _mm256_setzero_si256();
            let mut a1_0 = _mm256_setzero_si256();
            let mut a1_1 = _mm256_setzero_si256();
            let mut a2_0 = _mm256_setzero_si256();
            let mut a2_1 = _mm256_setzero_si256();
            let mut a3_0 = _mm256_setzero_si256();
            let mut a3_1 = _mm256_setzero_si256();
            let mut wp = head.w2_i8.as_ptr();
            for d in 0..4 {
                let p0 = src[d].as_ptr();
                let p1 = src[(d + 1) & 3].as_ptr();
                let p2 = src[(d + 2) & 3].as_ptr();
                let p3 = src[(d + 3) & 3].as_ptr();
                for q in 0..q_per_dir {
                    let o = q * 4;
                    let w0 = _mm256_load_si256(wp.cast());
                    let w1 = _mm256_load_si256(wp.add(32).cast());
                    wp = wp.add(64);
                    let u0 = _mm256_set1_epi32(std::ptr::read_unaligned(p0.add(o).cast::<i32>()));
                    let u1 = _mm256_set1_epi32(std::ptr::read_unaligned(p1.add(o).cast::<i32>()));
                    let u2 = _mm256_set1_epi32(std::ptr::read_unaligned(p2.add(o).cast::<i32>()));
                    let u3 = _mm256_set1_epi32(std::ptr::read_unaligned(p3.add(o).cast::<i32>()));
                    a0_0 = simd::dpbusd_vnni(a0_0, u0, w0);
                    a0_1 = simd::dpbusd_vnni(a0_1, u0, w1);
                    a1_0 = simd::dpbusd_vnni(a1_0, u1, w0);
                    a1_1 = simd::dpbusd_vnni(a1_1, u1, w1);
                    a2_0 = simd::dpbusd_vnni(a2_0, u2, w0);
                    a2_1 = simd::dpbusd_vnni(a2_1, u2, w1);
                    a3_0 = simd::dpbusd_vnni(a3_0, u3, w0);
                    a3_1 = simd::dpbusd_vnni(a3_1, u3, w1);
                }
            }
            let prod = Self::finish_v2_w16_tile(
                head,
                0,
                [[a0_0, a0_1], [a1_0, a1_1], [a2_0, a2_1], [a3_0, a3_1]],
            );
            ((simd::hsum_epi32(prod) + 512) >> 10) + head.bias_128 + skip_out_128
        }
    }

    /// # Safety
    /// AVX2 有効、かつ `pw_u8` の全バイトが `0..=127` であること。
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn w2_w32_avx2(head: &PackedOrd16Head, skip_out_128: i32, pw_u8: &[[u8; 8]; 4]) -> i32 {
        use std::arch::x86_64::*;
        // SAFETY: `w2_i8` は 64B アライン済みで長さ 1024B（`8 quads * 128B = 1024B`）。`pw_u8` 要素は `0..=127`。
        unsafe {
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
                        for (r, acc_r) in acc.iter_mut().enumerate() {
                            let u = _mm256_set1_epi32(std::ptr::read_unaligned(
                                pw_u8[(d + r) & 3].as_ptr().add(q * 4).cast::<i32>(),
                            ));
                            acc_r[0] = simd::dpbusd_avx2_u7(acc_r[0], u, w0, ones);
                            acc_r[1] = simd::dpbusd_avx2_u7(acc_r[1], u, w1, ones);
                        }
                    }
                }
                prod = _mm256_add_epi32(prod, Self::finish_v2_w16_tile(head, half * 16, acc));
            }
            ((simd::hsum_epi32(prod) + 512) >> 10) + head.bias_128 + skip_out_128
        }
    }

    /// # Safety
    /// AVX2 + AVX-VNNI 有効であること。
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn w2_w32_avxvnni(
        head: &PackedOrd16Head,
        skip_out_128: i32,
        pw_u8: &[[u8; 8]; 4],
    ) -> i32 {
        use std::arch::x86_64::*;
        // SAFETY: `target_feature` により AVX-VNNI 有効。`w2_i8` は 64B アライン済みで長さ 1024B。
        unsafe {
            let w2 = head.w2_i8.as_ptr();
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
                        let u0 =
                            _mm256_set1_epi32(std::ptr::read_unaligned(p0.add(o).cast::<i32>()));
                        let u1 =
                            _mm256_set1_epi32(std::ptr::read_unaligned(p1.add(o).cast::<i32>()));
                        let u2 =
                            _mm256_set1_epi32(std::ptr::read_unaligned(p2.add(o).cast::<i32>()));
                        let u3 =
                            _mm256_set1_epi32(std::ptr::read_unaligned(p3.add(o).cast::<i32>()));
                        a0_0 = simd::dpbusd_vnni(a0_0, u0, w0);
                        a0_1 = simd::dpbusd_vnni(a0_1, u0, w1);
                        a1_0 = simd::dpbusd_vnni(a1_0, u1, w0);
                        a1_1 = simd::dpbusd_vnni(a1_1, u1, w1);
                        a2_0 = simd::dpbusd_vnni(a2_0, u2, w0);
                        a2_1 = simd::dpbusd_vnni(a2_1, u2, w1);
                        a3_0 = simd::dpbusd_vnni(a3_0, u3, w0);
                        a3_1 = simd::dpbusd_vnni(a3_1, u3, w1);
                    }
                }
                prod = _mm256_add_epi32(
                    prod,
                    Self::finish_v2_w16_tile(
                        head,
                        half * 16,
                        [[a0_0, a0_1], [a1_0, a1_1], [a2_0, a2_1], [a3_0, a3_1]],
                    ),
                );
            }
            ((simd::hsum_epi32(prod) + 512) >> 10) + head.bias_128 + skip_out_128
        }
    }
}
