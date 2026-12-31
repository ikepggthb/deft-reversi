//! 終盤軽量オーダリング専用 16ch ニューラルネットワーク（`EndgameOrd16`: `O16B` Pairwise `32 -> 16`）。
//!
//! 終盤の残り 13〜30 マス付近（`use_pen == false` のオーダリング経路）で L3 キャッシュへ常駐させ、
//! フル `OPN4` 評価の 1/3〜1/4 程度のコストで高精度な手並び替えスコアを算出します。
//!
//! - 構造: 方向別 16ch Pairwise（`16 -> 8`, `0..=127`）+ C4 回転共有 `W2`（`32 -> 16`）+ SCReLU + 16ch 共有スキップ
//! - `n_buckets ∈ 1..=16`: `1` = 終盤共通（`8.94 MiB`）、`2` = 手番パリティ偶奇分離（`17.88 MiB`）、
//!   `3..=16` = 対象フェーズ範囲（`phase_start..phase_start + num_phases`）を均等分割

use super::{
    FEATURE_COUNT, HugeSlice, PATTERN_OFFSETS, PATTERN_WEIGHT_COUNT, PEN_GLOBALS, PHASE_COUNT,
    simd, validate_pattern_indices,
};
use std::{
    io::{self, Read, Write},
    sync::Arc,
};

pub const OPN4_ORD16_V2_TAG: &[u8; 4] = b"O16B";
pub const OPN4_ORD16_PHASE_START: usize = 36; // stones 40..=63 (empties 1..=24)
pub const OPN4_ORD16_PHASES: usize = PHASE_COUNT - OPN4_ORD16_PHASE_START; // 24
pub const OPN4_ORD16_DIM: usize = 16;
pub const OPN4_ORD16_W2_DIM: usize = 16;
const ORD16_PW_PER_DIR: usize = OPN4_ORD16_DIM / 2; // 8
const ORD16_W2_IN: usize = 4 * ORD16_PW_PER_DIR; // 32
const ORD16_STATES: usize = PATTERN_WEIGHT_COUNT; // 586,116

/// 1 フェーズあたりのヘッド係数総数（`w1_glob[3*16] + b1[16] + w2[32*16] + b2[16] + out[16] + skip[16] + bias[1] = 625`）。
pub const OPN4_ORD16_HEAD_LEN: usize = PEN_GLOBALS * OPN4_ORD16_DIM
    + OPN4_ORD16_DIM
    + ORD16_W2_IN * OPN4_ORD16_W2_DIM
    + OPN4_ORD16_W2_DIM
    + OPN4_ORD16_W2_DIM
    + OPN4_ORD16_DIM
    + 1;

#[derive(Clone)]
#[repr(align(64))]
struct PackedOrd16Head {
    /// Input-quad-major `W2`: `[8 quads][16 out][4]`（`512 B`, 64B アライン）。
    w2_i8: [i8; ORD16_W2_IN * OPN4_ORD16_W2_DIM],
    w1_glob_q256: [[i16; OPN4_ORD16_DIM]; PEN_GLOBALS],
    b1_q256: [i16; OPN4_ORD16_DIM],
    b2_q10: [i32; OPN4_ORD16_W2_DIM],
    out_i16: [i16; OPN4_ORD16_W2_DIM],
    skip_w_q10: [i16; OPN4_ORD16_DIM],
    w2_scale: i32,
    bias_128: i32,
}

#[derive(Clone)]
pub struct EndgameOrd16 {
    n_buckets: usize,
    phase_start: usize,
    num_phases: usize,
    /// Flat `[n_buckets * ORD16_STATES * 16]` `i8` embeddings (scale 256, + 32B safety tail).
    embeddings: Arc<HugeSlice<i8>>,
    /// Raw `f32` heads `[num_phases][OPN4_ORD16_HEAD_LEN]` for lossless serialization.
    raw_heads: Vec<Vec<f32>>,
    packed: Vec<PackedOrd16Head>,
}

impl EndgameOrd16 {
    pub fn from_f32(
        n_buckets: usize,
        phase_start: usize,
        embeddings_f32: &[f32],
        heads_f32: &[Vec<f32>],
    ) -> Result<Self, &'static str> {
        let num_phases = heads_f32.len();
        if !(1..=16).contains(&n_buckets)
            || num_phases == 0
            || phase_start
                .checked_add(num_phases)
                .is_none_or(|end| end > PHASE_COUNT)
            || (n_buckets > 2 && n_buckets > num_phases)
        {
            return Err("invalid EndgameOrd16 config");
        }
        let expected_emb = n_buckets * ORD16_STATES * OPN4_ORD16_DIM;
        if embeddings_f32.len() != expected_emb
            || heads_f32.iter().any(|h| h.len() != OPN4_ORD16_HEAD_LEN)
        {
            return Err("invalid EndgameOrd16 dimensions");
        }
        if !embeddings_f32.iter().all(|v| v.is_finite())
            || heads_f32.iter().any(|h| h.iter().any(|v| !v.is_finite()))
        {
            return Err("non-finite EndgameOrd16 weight");
        }
        let packed: Vec<PackedOrd16Head> = heads_f32
            .iter()
            .map(|h| Self::pack_head(h))
            .collect::<Result<_, _>>()?;
        // 末尾 +32 バイトのパディングを確保し、終端付近の未整列 SIMD ロードが領域外参照しないようにします。
        let mut emb = HugeSlice::new_filled(expected_emb + 32, 0i8);
        let dst = emb.as_mut_slice();
        for (d, &v) in dst[..expected_emb].iter_mut().zip(embeddings_f32.iter()) {
            *d = (v.clamp(-0.5, 0.5) * 256.0).round().clamp(-127.0, 127.0) as i8;
        }
        Ok(Self {
            n_buckets,
            phase_start,
            num_phases,
            embeddings: Arc::new(emb),
            raw_heads: heads_f32.to_vec(),
            packed,
        })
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

    fn pack_head(h: &[f32]) -> Result<PackedOrd16Head, &'static str> {
        let mut w1_glob_q256 = [[0i16; OPN4_ORD16_DIM]; PEN_GLOBALS];
        for (g, dst_row) in w1_glob_q256.iter_mut().enumerate() {
            for (k, dst) in dst_row.iter_mut().enumerate() {
                *dst = (h[g * OPN4_ORD16_DIM + k] * 256.0)
                    .round()
                    .clamp(-32767.0, 32767.0) as i16;
            }
        }
        let off_b1 = PEN_GLOBALS * OPN4_ORD16_DIM;
        let off_w2 = off_b1 + OPN4_ORD16_DIM;
        let off_b2 = off_w2 + ORD16_W2_IN * OPN4_ORD16_W2_DIM;
        let off_out = off_b2 + OPN4_ORD16_W2_DIM;
        let off_skip = off_out + OPN4_ORD16_W2_DIM;

        let mut b1_q256 = [0i16; OPN4_ORD16_DIM];
        for (k, dst) in b1_q256.iter_mut().enumerate() {
            *dst = (h[off_b1 + k] * 256.0).round().clamp(-32767.0, 32767.0) as i16;
        }
        let w2_slice = &h[off_w2..off_b2];
        let max_abs = w2_slice.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let w2_scale_f64 = (f64::from(max_abs) * 1024.0 / 127.0).ceil();
        if !w2_scale_f64.is_finite() || w2_scale_f64 > f64::from(i32::MAX) {
            return Err("EndgameOrd16 W2 weight magnitude overflows i32");
        }
        let w2_scale = (w2_scale_f64 as i32).max(1);
        let inv_scale = 1024.0 / w2_scale as f32;
        let mut w2_i8 = [0i8; ORD16_W2_IN * OPN4_ORD16_W2_DIM];
        let mut col_abs_sum = [0i64; OPN4_ORD16_W2_DIM];
        for s in 0..ORD16_W2_IN {
            let quad = s / 4;
            let lane = s % 4;
            for j in 0..OPN4_ORD16_W2_DIM {
                let wf = w2_slice[s * OPN4_ORD16_W2_DIM + j];
                let q = (wf * inv_scale).round().clamp(-127.0, 127.0) as i8;
                w2_i8[(quad * OPN4_ORD16_W2_DIM + j) * 4 + lane] = q;
                col_abs_sum[j] += i64::from(q).abs();
            }
        }
        let mut b2_q10 = [0i32; OPN4_ORD16_W2_DIM];
        let mut out_i16 = [0i16; OPN4_ORD16_W2_DIM];
        let mut out_abs_sum = 0i64;
        for j in 0..OPN4_ORD16_W2_DIM {
            let b2_f64 = (f64::from(h[off_b2 + j]) * 1024.0).round();
            if !b2_f64.is_finite()
                || b2_f64 < f64::from(i32::MIN + 1)
                || b2_f64 > f64::from(i32::MAX)
            {
                return Err("EndgameOrd16 b2 weight overflows i32");
            }
            b2_q10[j] = b2_f64 as i32;
            // 各 W2 入力は Pairwise 出力 `0..=127` のため、最悪積和と `w2_scale` 積・`b2` 加算の `i32` 収容を保証します。
            let max_l2 = 127i64 * col_abs_sum[j];
            let max_prod = max_l2
                .checked_mul(i64::from(w2_scale))
                .ok_or("EndgameOrd16 L2 product overflows i32")?;
            if max_prod > i64::from(i32::MAX)
                || (max_prod >> 7) + i64::from(b2_q10[j]).abs() > i64::from(i32::MAX)
            {
                return Err("EndgameOrd16 L2 activation overflows i32");
            }
            out_i16[j] = (h[off_out + j] * 128.0).round().clamp(-32767.0, 32767.0) as i16;
            out_abs_sum += i64::from(out_i16[j]).abs();
        }
        let mut skip_w_q10 = [0i16; OPN4_ORD16_DIM];
        let mut skip_abs_sum = 0i64;
        for (k, dst) in skip_w_q10.iter_mut().enumerate() {
            *dst = (h[off_skip + k] * 1024.0).round().clamp(-32767.0, 32767.0) as i16;
            skip_abs_sum += i64::from(*dst).abs();
        }
        // 4 方向 × 14 パターン × 埋め込み最大 127 = 7,112。全加算経路で `i32` オーバーフローを防ぎます。
        let max_skip_acc = 7_112i64 * skip_abs_sum;
        if max_skip_acc + 1024 > i64::from(i32::MAX) {
            return Err("EndgameOrd16 skip weights overflow i32");
        }
        let max_out_acc = 4_096i64 * out_abs_sum;
        if max_out_acc + 512 > i64::from(i32::MAX) {
            return Err("EndgameOrd16 output weights overflow i32");
        }
        let bias_f64 = (f64::from(h[OPN4_ORD16_HEAD_LEN - 1]) * 128.0).round();
        if !bias_f64.is_finite()
            || bias_f64 < f64::from(i32::MIN + 1)
            || bias_f64 > f64::from(i32::MAX)
        {
            return Err("EndgameOrd16 bias overflows i32");
        }
        let bias_128 = bias_f64 as i32;
        let max_total =
            ((max_skip_acc + 1024) >> 11) + ((max_out_acc + 512) >> 10) + i64::from(bias_128).abs();
        if max_total + 65_536 > i64::from(i32::MAX) {
            return Err("EndgameOrd16 total output overflows i32");
        }
        Ok(PackedOrd16Head {
            w2_i8,
            w1_glob_q256,
            b1_q256,
            b2_q10,
            out_i16,
            skip_w_q10,
            w2_scale,
            bias_128,
        })
    }

    pub fn write(&self, mut out: impl Write) -> io::Result<()> {
        out.write_all(OPN4_ORD16_V2_TAG)?;
        let is_default_range =
            self.phase_start == OPN4_ORD16_PHASE_START && self.num_phases == OPN4_ORD16_PHASES;
        let (ps, np) = if is_default_range {
            (0u8, 0u8)
        } else {
            (self.phase_start as u8, self.num_phases as u8)
        };
        let bkt_flags = (self.n_buckets as u8) | 0x80; // pairwise = true
        out.write_all(&[OPN4_ORD16_W2_DIM as u8, bkt_flags, ps, np])?;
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

    fn parse_header(mut input: impl Read) -> io::Result<(usize, usize, usize)> {
        let mut tag = [0u8; 4];
        input.read_exact(&mut tag)?;
        if &tag != OPN4_ORD16_V2_TAG {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unsupported EndgameOrd16 tag (expected O16B)",
            ));
        }
        let mut hdr = [0u8; 4];
        input.read_exact(&mut hdr)?;
        let w2_dim = usize::from(hdr[0]);
        let pairwise = (hdr[1] & 0x80) != 0;
        let n_buckets = usize::from(hdr[1] & 0x7f);
        let (phase_start, num_phases) = if hdr[2] == 0 && hdr[3] == 0 {
            (OPN4_ORD16_PHASE_START, OPN4_ORD16_PHASES)
        } else {
            (usize::from(hdr[2]), usize::from(hdr[3]))
        };
        if !pairwise
            || w2_dim != OPN4_ORD16_W2_DIM
            || !(1..=16).contains(&n_buckets)
            || num_phases == 0
            || phase_start
                .checked_add(num_phases)
                .is_none_or(|end| end > PHASE_COUNT)
            || (n_buckets > 2 && n_buckets > num_phases)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unsupported EndgameOrd16 config (expected Pairwise W2=16)",
            ));
        }
        Ok((n_buckets, phase_start, num_phases))
    }

    fn read_heads_and_pack(
        mut input: impl Read,
        n_buckets: usize,
        phase_start: usize,
        num_phases: usize,
        emb: HugeSlice<i8>,
    ) -> io::Result<Self> {
        let mut raw_heads = Vec::with_capacity(num_phases);
        let mut hbuf = vec![0u8; OPN4_ORD16_HEAD_LEN * 4];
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
            .map(|h| Self::pack_head(h))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        Ok(Self {
            n_buckets,
            phase_start,
            num_phases,
            embeddings: Arc::new(emb),
            raw_heads,
            packed,
        })
    }

    pub fn read(mut input: impl Read) -> io::Result<Self> {
        let (n_buckets, phase_start, num_phases) = Self::parse_header(&mut input)?;
        let n_emb = n_buckets * ORD16_STATES * OPN4_ORD16_DIM;
        let emb = HugeSlice::read_exact_i8(&mut input, n_emb, 32)?;
        Self::read_heads_and_pack(&mut input, n_buckets, phase_start, num_phases, emb)
    }

    pub(super) fn read_from_slice(input: &mut &[u8]) -> io::Result<Self> {
        let (n_buckets, phase_start, num_phases) = Self::parse_header(&mut *input)?;
        let n_emb = n_buckets * ORD16_STATES * OPN4_ORD16_DIM;
        let heads_bytes = num_phases * OPN4_ORD16_HEAD_LEN * 4;
        if input.len() < n_emb + heads_bytes {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated EndgameOrd16 model",
            ));
        }
        let emb = HugeSlice::from_slice_i8(input, n_emb, 32)?;
        Self::read_heads_and_pack(input, n_buckets, phase_start, num_phases, emb)
    }

    #[inline(always)]
    pub fn evaluate(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> i32 {
        assert!(
            self.covers_phase(phase),
            "EndgameOrd16 phase {phase} out of range {}..{}",
            self.phase_start,
            self.phase_start + self.num_phases
        );
        validate_pattern_indices(indices);
        // SAFETY: 直前で `covers_phase(phase)` と全パターンインデックスの範囲を検証済みです。
        unsafe { self.evaluate_unchecked(phase, indices, gq) }
    }

    /// 検証済みインデックス向けの内部高速評価経路です。
    ///
    /// # Safety
    /// `self.covers_phase(phase)` が真であり、`indices[pat * 4 + r] < PATTERN_TABLE_SIZES[pat]` を満たすこと。
    #[inline(always)]
    pub(super) unsafe fn evaluate_unchecked(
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
            // SAFETY: AVX2 はコンパイル時有効。呼び出し側が `phase` と `indices` の有効範囲を保証。
            unsafe {
                let (head, skip, pw_u8) = self.eval_pw_l1_avx2(phase, indices, gq);
                if simd::has_avxvnni() {
                    Self::w2_w16_avxvnni(head, skip, &pw_u8)
                } else {
                    Self::w2_w16_avx2(head, skip, &pw_u8)
                }
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            self.evaluate_scalar_inner(phase, indices, gq)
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
            let (head, skip, pw_u8) = self.eval_pw_l1_avx2(phase, indices, gq);
            Self::w2_w16_avx2(head, skip, &pw_u8)
        }
    }

    pub fn evaluate_scalar(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> i32 {
        assert!(
            self.covers_phase(phase),
            "EndgameOrd16 phase {phase} out of range {}..{}",
            self.phase_start,
            self.phase_start + self.num_phases
        );
        validate_pattern_indices(indices);
        self.evaluate_scalar_inner(phase, indices, gq)
    }

    fn evaluate_scalar_inner(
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
        let mut pw_u8 = [[0u8; ORD16_PW_PER_DIR]; 4];
        for (r, pw_r) in pw_u8.iter_mut().enumerate() {
            let mut a = [0i16; OPN4_ORD16_DIM];
            for (pat, &pat_off) in PATTERN_OFFSETS.iter().enumerate() {
                let st = bkt_off + pat_off + usize::from(indices[pat * 4 + r]);
                let row = &emb[st * OPN4_ORD16_DIM..st * OPN4_ORD16_DIM + OPN4_ORD16_DIM];
                for (dst, &v) in a.iter_mut().zip(row.iter()) {
                    *dst = dst.wrapping_add(i16::from(v));
                }
            }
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

        let mut out_acc = 0i32;
        for r in 0..4 {
            let mut l2 = [0i32; OPN4_ORD16_W2_DIM];
            for d in 0..4 {
                let src = &pw_u8[(d + r) & 3];
                for q in 0..2 {
                    let q_idx = d * 2 + q;
                    let u0 = i32::from(src[q * 4]);
                    let u1 = i32::from(src[q * 4 + 1]);
                    let u2 = i32::from(src[q * 4 + 2]);
                    let u3 = i32::from(src[q * 4 + 3]);
                    for (j, l2_j) in l2.iter_mut().enumerate() {
                        let w = &head.w2_i8[(q_idx * OPN4_ORD16_W2_DIM + j) * 4..][..4];
                        *l2_j += u0 * i32::from(w[0])
                            + u1 * i32::from(w[1])
                            + u2 * i32::from(w[2])
                            + u3 * i32::from(w[3]);
                    }
                }
            }
            for (j, &l2_j) in l2.iter().enumerate() {
                let p2 = ((l2_j * head.w2_scale) >> 7) + head.b2_q10[j];
                let c = p2.clamp(0, 1024);
                let h2 = (c * c + 512) >> 10;
                out_acc += h2 * i32::from(head.out_i16[j]);
            }
        }
        ((out_acc + 512) >> 10) + skip_out_128 + head.bias_128
    }

    /// # Safety
    /// 呼び出し側は AVX2 が利用可能であり、`phase` が対象範囲内かつ `indices` が有効範囲内であることを保証する必要があります。
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn eval_pw_l1_avx2(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> (&PackedOrd16Head, i32, [[u8; ORD16_PW_PER_DIR]; 4]) {
        use std::arch::x86_64::*;
        let head = &self.packed[phase - self.phase_start];
        let bkt_off = self.bucket_of(phase) * ORD16_STATES;
        let emb_base = self.embeddings.as_slice().as_ptr();
        // SAFETY: AVX2 有効。出力 `pw_u8` の各バイトは `(255 * 255 + 256) >> 9 = 127` 以下（`u7`）。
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
            base = _mm256_add_epi16(
                base,
                _mm256_mulhrs_epi16(g2, _mm256_loadu_si256(head.w1_glob_q256[2].as_ptr().cast())),
            );

            let c0 = _mm256_setzero_si256();
            let c255 = _mm256_set1_epi16(255);
            let c256_128 = _mm_set1_epi16(256);
            let z128 = _mm_setzero_si128();
            let mut a_sum = c0;
            let mut pw_u8 = [[0u8; ORD16_PW_PER_DIR]; 4];
            for (r, dst_r) in pw_u8.iter_mut().enumerate() {
                let mut a = c0;
                for (pat, &pat_off) in PATTERN_OFFSETS.iter().enumerate() {
                    let idx = usize::from(*indices.get_unchecked(pat * 4 + r));
                    let ptr = emb_base.add((bkt_off + pat_off + idx) * OPN4_ORD16_DIM);
                    a = _mm256_add_epi16(a, _mm256_cvtepi8_epi16(_mm_loadu_si128(ptr.cast())));
                }
                a_sum = _mm256_add_epi16(a_sum, a);
                let c = _mm256_min_epi16(_mm256_max_epi16(_mm256_add_epi16(a, base), c0), c255);
                let c_lo = _mm256_castsi256_si128(c);
                let c_hi = _mm256_extracti128_si256(c, 1);
                let pw16 = _mm_srli_epi16(_mm_adds_epu16(_mm_mullo_epi16(c_lo, c_hi), c256_128), 9);
                let packed = _mm_packus_epi16(pw16, z128);
                _mm_storel_epi64(dst_r.as_mut_ptr().cast(), packed);
            }
            let sw = _mm256_loadu_si256(head.skip_w_q10.as_ptr().cast());
            let skip_out_128 = (simd::hsum_epi32(_mm256_madd_epi16(a_sum, sw)) + 1024) >> 11;
            (head, skip_out_128, pw_u8)
        }
    }

    /// # Safety
    /// 呼び出し側は AVX2 が利用可能であることを保証する必要があります。
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn finish_w16(
        head: &PackedOrd16Head,
        skip_out_128: i32,
        accs: [[std::arch::x86_64::__m256i; 2]; 4],
    ) -> i32 {
        use std::arch::x86_64::*;
        // SAFETY: AVX2 有効。`b2_q10`・`out_i16` は各 16 要素。
        unsafe {
            let sc = _mm256_set1_epi32(head.w2_scale);
            let b2_0 = _mm256_loadu_si256(head.b2_q10.as_ptr().cast());
            let b2_1 = _mm256_loadu_si256(head.b2_q10.as_ptr().add(8).cast());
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
            let ow0 = _mm256_cvtepi16_epi32(_mm_loadu_si128(head.out_i16.as_ptr().cast()));
            let ow1 = _mm256_cvtepi16_epi32(_mm_loadu_si128(head.out_i16.as_ptr().add(8).cast()));
            let prod =
                _mm256_add_epi32(_mm256_mullo_epi32(sum0, ow0), _mm256_mullo_epi32(sum1, ow1));
            ((simd::hsum_epi32(prod) + 512) >> 10) + head.bias_128 + skip_out_128
        }
    }

    /// # Safety
    /// AVX2 有効、かつ `pw_u8` の全バイトが `0..=127` であること。
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn w2_w16_avx2(
        head: &PackedOrd16Head,
        skip_out_128: i32,
        pw_u8: &[[u8; ORD16_PW_PER_DIR]; 4],
    ) -> i32 {
        use std::arch::x86_64::*;
        // SAFETY: `w2_i8` は 64B アライン済みで長さ 512B（`8 quads * 64B`）。`pw_u8` 要素は `0..=127`。
        unsafe {
            let z = _mm256_setzero_si256();
            let ones = _mm256_set1_epi16(1);
            let mut acc = [[z; 2]; 4];
            let w2 = head.w2_i8.as_ptr();
            for d in 0..4 {
                for q in 0..2 {
                    let base = (d * 2 + q) * 64;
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
            Self::finish_w16(head, skip_out_128, acc)
        }
    }

    /// # Safety
    /// AVX2 + AVX-VNNI 有効であること。
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn w2_w16_avxvnni(
        head: &PackedOrd16Head,
        skip_out_128: i32,
        pw_u8: &[[u8; ORD16_PW_PER_DIR]; 4],
    ) -> i32 {
        use std::arch::x86_64::*;
        // SAFETY: `target_feature` により AVX-VNNI 有効。`w2_i8` は 64B アライン済みで長さ 512B。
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
                let p0 = pw_u8[d].as_ptr();
                let p1 = pw_u8[(d + 1) & 3].as_ptr();
                let p2 = pw_u8[(d + 2) & 3].as_ptr();
                let p3 = pw_u8[(d + 3) & 3].as_ptr();
                for q in 0..2 {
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
            Self::finish_w16(
                head,
                skip_out_128,
                [[a0_0, a0_1], [a1_0, a1_1], [a2_0, a2_1], [a3_0, a3_1]],
            )
        }
    }
}
