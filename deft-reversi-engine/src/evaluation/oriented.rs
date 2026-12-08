//! M3 (`Direct128PwB6W2_16`) oriented direct-embedding neural network.
//!
//! Architecture:
//! - 14 patterns (`NN_WEIGHT_COUNT = 586,116`), 6 phase buckets (`phase / 10`),
//!   4-way rotation-shared 32-dim `i8` embeddings (`2 × [i8; 16]` per state, 107.3 MiB).
//! - Layer 1: direct sum of 14 pattern embeddings per direction + 3 global inputs + bias
//!   -> `CReLU(16) * CReLU(16)` pairwise activation (`u8` in `0..=127`, 16 per dir, 64 total).
//! - Layer 2: C4 cyclic `64 -> 16` per direction (`i8` weights via `vpdpbusd` / `maddubs`)
//!   + SCReLU -> Output (`16 -> 1` per direction, summed across 4 directions + bias).
//! - Wire format: `OPN3` stores `embeddings_i8` natively (174.6 MiB total with 60-phase linear);
//!   `OPN2` (`i16` embeddings) is still accepted on read and quantized on the fly to `i8`.
#[cfg(target_feature = "avx2")]
use super::NN_FEATURE_COUNT;
use super::{NN_WEIGHT_COUNT, PEN_DIM, PHASE_COUNT, pattern::definition::NN_OFFSETS};
use std::{
    io::{self, Read, Write},
    sync::Arc,
};

/// Fixed-point fractional bits for embeddings, hidden weights, and activations.
pub const ORIENTED_Q_SHIFT: i32 = 10;
/// Fixed-point scale (`1.0 == 1024`) for embeddings, hidden weights, and activations.
pub const ORIENTED_Q_SCALE: i32 = 1 << ORIENTED_Q_SHIFT;
const Q_HALF: i32 = 1 << (ORIENTED_Q_SHIFT - 1);
/// Precomputed quantized global inputs `((g * ORIENTED_Q_SCALE + 63) / 127)` for `g in 0..128`.
const GLOBAL_Q: [i32; 128] = {
    let mut table = [0i32; 128];
    let mut g = 0;
    while g < 128 {
        table[g] = (g as i32 * ORIENTED_Q_SCALE + 63) / 127;
        g += 1;
    }
    table
};
/// Fixed-point scale (`1.0 == 128`, matching 1/128 stone) for output weights and bias.
pub const ORIENTED_OUT_SCALE: f32 = 128.;

const M3_DIRECTIONS: usize = 4;
const M3_BLOCK: usize = 32;
const M3_EMB_CHUNKS: usize = 4; // 32 dims = 4 * PEN_DIM(8) = 2 * 16 bytes
const M3_EMB_BUCKETS: usize = 6;
const M3_SOURCE_BLOCK: usize = 16;
const M3_SECOND: usize = 16;
const M3_EMB_I8_ROWS: usize = NN_WEIGHT_COUNT * (M3_EMB_CHUNKS / 2) * M3_EMB_BUCKETS;
const M3_HEAD_LEN: usize = 3 * M3_BLOCK
    + M3_BLOCK
    + (M3_SOURCE_BLOCK * M3_DIRECTIONS) * M3_SECOND
    + M3_SECOND
    + M3_SECOND
    + 1;

#[inline]
fn quantize_i16(x: f32, scale: f32) -> i16 {
    (x * scale).round().clamp(-32767., 32767.) as i16
}

#[inline]
fn quantize_emb_i16_to_i8(w: i16) -> i8 {
    ((i32::from(w) + 4) >> 3).clamp(-127, 127) as i8
}

#[cfg(any(not(target_feature = "avx2"), test))]
#[inline]
fn screlu_i16(pre: i32) -> i16 {
    let c = pre.clamp(0, ORIENTED_Q_SCALE);
    ((c * c + Q_HALF) >> ORIENTED_Q_SHIFT) as i16
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[repr(u8)]
pub enum OrientedArchitecture {
    /// Direct 32-dim accumulator (no W1 matmul) with 6 phase buckets (107.3 MiB i8 embeddings)
    /// + globals in L1 -> `CReLU(16) * CReLU(16) = 16` pairwise (64 total) -> Layer 2 (`64 -> 16` per direction).
    Direct128PwB6W2_16 = 23,
}

impl OrientedArchitecture {
    pub const fn directions(self) -> usize {
        M3_DIRECTIONS
    }
    pub const fn block(self) -> usize {
        M3_BLOCK
    }
    pub const fn emb_chunks(self) -> usize {
        M3_EMB_CHUNKS
    }
    pub const fn emb_buckets(self) -> usize {
        M3_EMB_BUCKETS
    }
    pub const fn emb_bucket(self, phase: usize) -> usize {
        let b = phase / 10;
        if b < M3_EMB_BUCKETS {
            b
        } else {
            M3_EMB_BUCKETS - 1
        }
    }
    pub const fn source_block(self) -> usize {
        M3_SOURCE_BLOCK
    }
    pub const fn second(self) -> usize {
        M3_SECOND
    }
    pub const fn output_len(self) -> usize {
        M3_SECOND
    }
    /// Flat input-major layout: W1_glob(3*32), b1(32), W2(64*16), b2(16), output(16), bias(1).
    pub const fn layout(self) -> Layout {
        let b1 = 3 * M3_BLOCK;
        let w2 = b1 + M3_BLOCK;
        let b2 = w2 + (M3_SOURCE_BLOCK * M3_DIRECTIONS) * M3_SECOND;
        let output = b2 + M3_SECOND;
        let bias = output + M3_SECOND;
        Layout {
            b1,
            w2,
            b2,
            output,
            bias,
            len: bias + 1,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub b1: usize,
    pub w2: usize,
    pub b2: usize,
    pub output: usize,
    pub bias: usize,
    pub len: usize,
}

#[derive(Clone)]
struct PackedHead {
    /// Global input weights `[3][32]` (`i16` at `ORIENTED_Q_SCALE`).
    w1_glob: [i16; 3 * M3_BLOCK],
    /// Layer 1 bias (`i32` at `ORIENTED_Q_SCALE`).
    b1: [i32; M3_BLOCK],
    /// Input-quad-major `W2` quantized to `i8` (`vpdpbusd`): `[16 quads][16 outputs][4]`.
    w2_i8: [i8; M3_SOURCE_BLOCK * M3_DIRECTIONS * M3_SECOND],
    /// Per-phase `i8` quantization scale for `w2_i8` (`w_i16 ≈ w_i8 * w2_i8_scale`).
    w2_i8_scale: i32,
    /// Layer 2 bias (`i32` at `ORIENTED_Q_SCALE`).
    b2: [i32; M3_SECOND],
    /// Output weights as `i16` for scalar fallback.
    output_i16: [i16; M3_SECOND],
    /// Output weights permuted into `_mm256_packs_epi32(lo, hi)` lane order `[0..4, 8..12, 4..8, 12..16]`.
    output_i16_pack16: [i16; M3_SECOND],
    /// Output bias (`i32` at `ORIENTED_OUT_SCALE`).
    bias: i32,
}

#[derive(Clone)]
pub struct OrientedNetwork {
    pub architecture: OrientedArchitecture,
    /// One base direction's quantized `i16` weights per phase. Other directions are cyclic shifts.
    /// `W1_glob`, `b1`, `W2`, `b2` use scale `ORIENTED_Q_SCALE`; `output` and `bias` use `ORIENTED_OUT_SCALE`.
    pub heads: Vec<Vec<i16>>,
    /// Pre-packed SIMD layout derived from `heads` at load/construction time.
    packed: Vec<PackedHead>,
    /// `i8`-quantized 32-dim direct embeddings (`2 × [i8; 16]` per state, 2 MiB HugePage-backed).
    embeddings_i8: Arc<super::HugeSlice<[i8; 16]>>,
}

impl OrientedNetwork {
    /// Quantizes `f32` training weights into an M3 `i8`-embedding inference network.
    pub fn from_f32(
        architecture: OrientedArchitecture,
        embeddings: &[[f32; PEN_DIM]],
        heads: &[Vec<f32>],
    ) -> Result<Self, &'static str> {
        let l = architecture.layout();
        let emb_len = NN_WEIGHT_COUNT * M3_EMB_CHUNKS * M3_EMB_BUCKETS;
        if embeddings.len() != emb_len
            || heads.len() != PHASE_COUNT
            || heads.iter().any(|h| h.len() != l.len)
            || embeddings.iter().flatten().any(|x| !x.is_finite())
            || heads.iter().flatten().any(|x| !x.is_finite())
        {
            return Err("invalid f32 oriented PEN dimensions or weights");
        }
        let scale = ORIENTED_Q_SCALE as f32;
        let mut emb8 = super::HugeSlice::new_filled(M3_EMB_I8_ROWS, [0i8; 16]);
        let dst = emb8.as_mut_slice();
        for (i, row) in dst.iter_mut().enumerate() {
            let lo = embeddings[i * 2];
            let hi = embeddings[i * 2 + 1];
            for k in 0..PEN_DIM {
                let q_lo = (lo[k].clamp(-1., 1.) * scale).round() as i16;
                let q_hi = (hi[k].clamp(-1., 1.) * scale).round() as i16;
                row[k] = quantize_emb_i16_to_i8(q_lo);
                row[PEN_DIM + k] = quantize_emb_i16_to_i8(q_hi);
            }
        }
        let q_heads: Vec<Vec<i16>> = heads
            .iter()
            .map(|h| {
                let mut out = Vec::with_capacity(l.len);
                for &x in &h[..l.output] {
                    out.push(quantize_i16(x, scale));
                }
                for &x in &h[l.output..l.len] {
                    out.push(quantize_i16(x, ORIENTED_OUT_SCALE));
                }
                out
            })
            .collect();
        let packed = Self::pack_heads(architecture, &q_heads);
        let net = Self {
            architecture,
            heads: q_heads,
            packed,
            embeddings_i8: Arc::new(emb8),
        };
        net.validate()?;
        Ok(net)
    }

    fn pack_heads(a: OrientedArchitecture, heads: &[Vec<i16>]) -> Vec<PackedHead> {
        let l = a.layout();
        let src_inputs = M3_SOURCE_BLOCK * M3_DIRECTIONS;
        heads
            .iter()
            .map(|h| {
                let mut w1_glob = [0i16; 3 * M3_BLOCK];
                w1_glob.copy_from_slice(&h[..l.b1]);
                let mut b1 = [0i32; M3_BLOCK];
                for (dst, &v) in b1.iter_mut().zip(&h[l.b1..l.w2]) {
                    *dst = i32::from(v);
                }
                let w2_slice = &h[l.w2..l.b2];
                let max_abs = w2_slice
                    .iter()
                    .map(|&v| i32::from(v).abs())
                    .max()
                    .unwrap_or(0);
                let w2_i8_scale = ((max_abs + 126) / 127).max(1);
                let half = w2_i8_scale / 2;
                let mut w2_i8 = [0i8; M3_SOURCE_BLOCK * M3_DIRECTIONS * M3_SECOND];
                let mut idx = 0;
                for q in 0..(src_inputs / 4) {
                    let r0 = &h[l.w2 + (4 * q) * M3_SECOND..][..M3_SECOND];
                    let r1 = &h[l.w2 + (4 * q + 1) * M3_SECOND..][..M3_SECOND];
                    let r2 = &h[l.w2 + (4 * q + 2) * M3_SECOND..][..M3_SECOND];
                    let r3 = &h[l.w2 + (4 * q + 3) * M3_SECOND..][..M3_SECOND];
                    let quant = |v: i16| -> i8 {
                        let x = i32::from(v);
                        let qv = if x >= 0 {
                            (x + half) / w2_i8_scale
                        } else {
                            (x - half) / w2_i8_scale
                        };
                        qv.clamp(-127, 127) as i8
                    };
                    for j in 0..M3_SECOND {
                        w2_i8[idx] = quant(r0[j]);
                        w2_i8[idx + 1] = quant(r1[j]);
                        w2_i8[idx + 2] = quant(r2[j]);
                        w2_i8[idx + 3] = quant(r3[j]);
                        idx += 4;
                    }
                }
                let mut b2 = [0i32; M3_SECOND];
                for (dst, &v) in b2.iter_mut().zip(&h[l.b2..l.output]) {
                    *dst = i32::from(v);
                }
                let mut output_i16 = [0i16; M3_SECOND];
                output_i16.copy_from_slice(&h[l.output..l.bias]);
                let mut output_i16_pack16 = [0i16; M3_SECOND];
                output_i16_pack16[0..4].copy_from_slice(&output_i16[0..4]);
                output_i16_pack16[4..8].copy_from_slice(&output_i16[8..12]);
                output_i16_pack16[8..12].copy_from_slice(&output_i16[4..8]);
                output_i16_pack16[12..16].copy_from_slice(&output_i16[12..16]);
                PackedHead {
                    w1_glob,
                    b1,
                    w2_i8,
                    w2_i8_scale,
                    b2,
                    output_i16,
                    output_i16_pack16,
                    bias: i32::from(h[l.bias]),
                }
            })
            .collect()
    }

    pub(super) fn ensure_packed(&mut self) {
        if self.packed.len() != self.heads.len() {
            self.packed = Self::pack_heads(self.architecture, &self.heads);
        }
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        if self.embeddings_i8.len() != M3_EMB_I8_ROWS
            || self.heads.len() != PHASE_COUNT
            || self.heads.iter().any(|h| h.len() != M3_HEAD_LEN)
        {
            return Err("invalid oriented PEN dimensions or weights");
        }
        Ok(())
    }

    /// Single-pass fused Linear + M3 (`Direct128PwB6W2_16`) `both-i8` evaluation:
    /// shares all 56 pattern indices between the linear table and M3 embeddings.
    #[inline]
    pub(super) fn evaluate_m3_fused_linear(
        &self,
        phase: usize,
        linear_table: &[i16],
        current: &[u16],
        globals: [u8; 3],
    ) -> i32 {
        let head = &self.packed[phase];
        let g0 = GLOBAL_Q[usize::from(globals[0].min(127))];
        let g1 = GLOBAL_Q[usize::from(globals[1].min(127))];
        let g2 = GLOBAL_Q[usize::from(globals[2].min(127))];
        let bucket = self.architecture.emb_bucket(phase);
        let stride = NN_WEIGHT_COUNT * 2;
        let emb8 = &self.embeddings_i8[bucket * stride..][..stride];
        let mut src_u8 = [0u8; 16 * 7];
        let lin_sum = direct_l1_u8_32_pw_fused_linear(
            linear_table,
            emb8,
            current,
            &head.b1,
            &head.w1_glob,
            g0,
            g1,
            g2,
            &mut src_u8,
        );
        lin_sum
            + layer2_and_out_16_u8(
                &src_u8,
                &head.w2_i8,
                head.w2_i8_scale,
                &head.b2,
                &head.output_i16_pack16,
                &head.output_i16,
                head.bias,
            )
    }

    /// Standalone M3 evaluation without linear table summation (used when `has_linear == false`).
    #[inline]
    pub(super) fn evaluate_m3(&self, phase: usize, current: &[u16], globals: [u8; 3]) -> i32 {
        let head = &self.packed[phase];
        let g0 = GLOBAL_Q[usize::from(globals[0].min(127))];
        let g1 = GLOBAL_Q[usize::from(globals[1].min(127))];
        let g2 = GLOBAL_Q[usize::from(globals[2].min(127))];
        let bucket = self.architecture.emb_bucket(phase);
        let stride = NN_WEIGHT_COUNT * 2;
        let emb8 = &self.embeddings_i8[bucket * stride..][..stride];
        let mut base = [0i32; M3_BLOCK];
        for (j, dst) in base.iter_mut().enumerate() {
            let gsum = g0 * i32::from(head.w1_glob[j])
                + g1 * i32::from(head.w1_glob[M3_BLOCK + j])
                + g2 * i32::from(head.w1_glob[2 * M3_BLOCK + j]);
            *dst = head.b1[j] + ((gsum + Q_HALF) >> ORIENTED_Q_SHIFT);
        }
        let mut src_u8 = [0u8; 16 * 7];
        direct_l1_u8_32_pw(emb8, current, &base, &mut src_u8);
        layer2_and_out_16_u8(
            &src_u8,
            &head.w2_i8,
            head.w2_i8_scale,
            &head.b2,
            &head.output_i16_pack16,
            &head.output_i16,
            head.bias,
        )
    }

    /// Writes the network in compact native `i8` `OPN3` format.
    pub(crate) fn write(&self, mut out: impl Write) -> io::Result<()> {
        out.write_all(b"OPN3")?;
        out.write_all(&[self.architecture as u8])?;
        let mut buf = Vec::with_capacity(65536);
        for chunk in self.embeddings_i8.as_slice().chunks(4096) {
            buf.clear();
            for row in chunk {
                for &v in row {
                    buf.push(v as u8);
                }
            }
            out.write_all(&buf)?;
        }
        buf.clear();
        for &x in self.heads.iter().flatten() {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        out.write_all(&buf)
    }

    /// Reads either native `i8` `OPN3` or legacy quantized `i16` `OPN2` (M3 only).
    pub(crate) fn read(mut input: impl Read) -> io::Result<Self> {
        let mut tag = [0; 5];
        input.read_exact(&mut tag)?;
        let is_opn3 = match &tag[..4] {
            b"OPN3" => true,
            b"OPN2" => false,
            _ => {
                return Err(io::Error::other(
                    "unsupported oriented network format (expected OPN3 or OPN2)",
                ));
            }
        };
        if tag[4] != OrientedArchitecture::Direct128PwB6W2_16 as u8 {
            return Err(io::Error::other(
                "unsupported oriented architecture (expected M3 Direct128PwB6W2_16)",
            ));
        }
        let architecture = OrientedArchitecture::Direct128PwB6W2_16;
        let mut emb8 = super::HugeSlice::new_filled(M3_EMB_I8_ROWS, [0i8; 16]);
        if is_opn3 {
            let mut buf = vec![0u8; 4096 * 16];
            for chunk in emb8.as_mut_slice().chunks_mut(4096) {
                let bytes = &mut buf[..chunk.len() * 16];
                input.read_exact(bytes)?;
                for (row, src) in chunk.iter_mut().zip(bytes.as_chunks::<16>().0) {
                    for k in 0..16 {
                        row[k] = src[k] as i8;
                    }
                }
            }
        } else {
            // Stream legacy OPN2 i16 embeddings directly into i8 HugeSlice without allocating a 214 MiB i16 buffer.
            let mut buf = vec![0u8; 4096 * 32];
            for chunk in emb8.as_mut_slice().chunks_mut(4096) {
                let bytes = &mut buf[..chunk.len() * 32];
                input.read_exact(bytes)?;
                for (row, src) in chunk.iter_mut().zip(bytes.as_chunks::<32>().0) {
                    for k in 0..16 {
                        let w = i16::from_le_bytes([src[k * 2], src[k * 2 + 1]]);
                        row[k] = quantize_emb_i16_to_i8(w);
                    }
                }
            }
        }
        let mut head_bytes = vec![0u8; PHASE_COUNT * M3_HEAD_LEN * 2];
        input.read_exact(&mut head_bytes)?;
        let mut heads = Vec::with_capacity(PHASE_COUNT);
        for phase_chunk in head_bytes.as_chunks::<{ M3_HEAD_LEN * 2 }>().0 {
            let mut h = Vec::with_capacity(M3_HEAD_LEN);
            for &b in phase_chunk.as_chunks::<2>().0 {
                h.push(i16::from_le_bytes(b));
            }
            heads.push(h);
        }
        let packed = Self::pack_heads(architecture, &heads);
        let network = Self {
            architecture,
            heads,
            packed,
            embeddings_i8: Arc::new(emb8),
        };
        network.validate().map_err(io::Error::other)?;
        Ok(network)
    }
}

/// Computes `acc + dpbusd(u8_vec, i8_vec)` using AVX2 emulation (`vpmaddubsw` + `vpmaddwd` + `vpaddd`).
#[cfg(target_feature = "avx2")]
#[inline(always)]
unsafe fn dpbusd_acc_u8_i8_avx2(
    acc: std::arch::x86_64::__m256i,
    u: std::arch::x86_64::__m256i,
    i: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    unsafe {
        let prod16 = _mm256_maddubs_epi16(u, i);
        let ones = _mm256_set1_epi16(1);
        _mm256_add_epi32(acc, _mm256_madd_epi16(prod16, ones))
    }
}

/// Computes `acc + dpbusd(u8_vec, i8_vec)` using hardware AVX-VNNI `vpdpbusd`.
#[cfg(target_feature = "avx2")]
#[target_feature(enable = "avx2,avxvnni")]
#[inline]
unsafe fn dpbusd_acc_u8_i8_vnni(
    acc: std::arch::x86_64::__m256i,
    u: std::arch::x86_64::__m256i,
    i: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    std::arch::x86_64::_mm256_dpbusd_avx_epi32(acc, u, i)
}

#[cfg(target_feature = "avx2")]
#[inline(always)]
fn has_avxvnni() -> bool {
    static DETECTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DETECTED.get_or_init(|| std::arch::is_x86_feature_detected!("avxvnni"))
}

#[cfg(target_feature = "avx2")]
#[inline]
fn direct_l1_u8_32_pw(
    emb8: &[[i8; 16]],
    current: &[u16],
    base: &[i32; M3_BLOCK],
    src_u8: &mut [u8; 16 * 7],
) {
    use std::arch::x86_64::*;
    assert!(emb8.len() >= NN_WEIGHT_COUNT * 2 && current.len() >= NN_FEATURE_COUNT);
    // SAFETY: AVX2 enabled; `(NN_OFFSETS[p] + current[p * 4 + r]) * 2 + 1 < emb8.len()`.
    unsafe {
        let ptr = emb8.as_ptr();
        let cur = current.as_ptr();
        let (mut a0_lo, mut a0_hi) = (_mm256_setzero_si256(), _mm256_setzero_si256());
        let (mut a1_lo, mut a1_hi) = (_mm256_setzero_si256(), _mm256_setzero_si256());
        let (mut a2_lo, mut a2_hi) = (_mm256_setzero_si256(), _mm256_setzero_si256());
        let (mut a3_lo, mut a3_hi) = (_mm256_setzero_si256(), _mm256_setzero_si256());
        for (p, &off) in NN_OFFSETS.iter().enumerate() {
            let p0 = ptr.add((off + usize::from(*cur.add(p * 4))) * 2);
            let p1 = ptr.add((off + usize::from(*cur.add(p * 4 + 1))) * 2);
            let p2 = ptr.add((off + usize::from(*cur.add(p * 4 + 2))) * 2);
            let p3 = ptr.add((off + usize::from(*cur.add(p * 4 + 3))) * 2);
            a0_lo = _mm256_add_epi16(a0_lo, _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.cast())));
            a0_hi = _mm256_add_epi16(
                a0_hi,
                _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.add(1).cast())),
            );
            a1_lo = _mm256_add_epi16(a1_lo, _mm256_cvtepi8_epi16(_mm_loadu_si128(p1.cast())));
            a1_hi = _mm256_add_epi16(
                a1_hi,
                _mm256_cvtepi8_epi16(_mm_loadu_si128(p1.add(1).cast())),
            );
            a2_lo = _mm256_add_epi16(a2_lo, _mm256_cvtepi8_epi16(_mm_loadu_si128(p2.cast())));
            a2_hi = _mm256_add_epi16(
                a2_hi,
                _mm256_cvtepi8_epi16(_mm_loadu_si128(p2.add(1).cast())),
            );
            a3_lo = _mm256_add_epi16(a3_lo, _mm256_cvtepi8_epi16(_mm_loadu_si128(p3.cast())));
            a3_hi = _mm256_add_epi16(
                a3_hi,
                _mm256_cvtepi8_epi16(_mm_loadu_si128(p3.add(1).cast())),
            );
        }
        let b0 = _mm256_loadu_si256(base.as_ptr().cast());
        let b1 = _mm256_loadu_si256(base.as_ptr().add(8).cast());
        let b2 = _mm256_loadu_si256(base.as_ptr().add(16).cast());
        let b3 = _mm256_loadu_si256(base.as_ptr().add(24).cast());
        let zero = _mm256_setzero_si256();
        let q_scale_16 = _mm256_set1_epi16(ORIENTED_Q_SCALE as i16);
        let four = _mm256_set1_epi16(4);
        let max127 = _mm256_set1_epi16(127);
        let dst = src_u8.as_mut_ptr();
        let crelu = |a_raw: __m256i, bl: __m256i, bh: __m256i| -> __m256i {
            let a = _mm256_slli_epi16(a_raw, 3);
            let pl = _mm256_add_epi32(bl, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a)));
            let ph = _mm256_add_epi32(bh, _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(a)));
            let p = _mm256_permute4x64_epi64(_mm256_packs_epi32(pl, ph), 0b11_01_10_00);
            _mm256_min_epi16(_mm256_max_epi16(p, zero), q_scale_16)
        };
        for (r, (lo, hi)) in [
            (a0_lo, a0_hi),
            (a1_lo, a1_hi),
            (a2_lo, a2_hi),
            (a3_lo, a3_hi),
        ]
        .into_iter()
        .enumerate()
        {
            let c_lo = crelu(lo, b0, b1);
            let c_hi = crelu(hi, b2, b3);
            let prod = _mm256_mulhrs_epi16(_mm256_slli_epi16(c_lo, 3), _mm256_slli_epi16(c_hi, 2));
            let q = _mm256_min_epi16(_mm256_srli_epi16(_mm256_add_epi16(prod, four), 3), max127);
            let pk = _mm256_permute4x64_epi64(_mm256_packus_epi16(q, q), 0b11_01_10_00);
            let v128 = _mm256_castsi256_si128(pk);
            _mm_storeu_si128(dst.add(r * 16).cast(), v128);
            if r < 3 {
                _mm_storeu_si128(dst.add((r + 4) * 16).cast(), v128);
            }
        }
    }
}

#[cfg(not(target_feature = "avx2"))]
#[inline]
fn direct_l1_u8_32_pw(
    emb8: &[[i8; 16]],
    current: &[u16],
    base: &[i32; M3_BLOCK],
    src_u8: &mut [u8; 16 * 7],
) {
    direct_l1_u8_32_pw_scalar(emb8, current, base, src_u8);
}

#[cfg(any(not(target_feature = "avx2"), test))]
#[inline]
fn direct_l1_u8_32_pw_scalar(
    emb8: &[[i8; 16]],
    current: &[u16],
    base: &[i32; M3_BLOCK],
    src_u8: &mut [u8; 16 * 7],
) {
    let mut acc = [[0i16; M3_BLOCK]; 4];
    for (p, &off) in NN_OFFSETS.iter().enumerate() {
        for r in 0..4 {
            let idx = (off + usize::from(current[p * 4 + r])) * 2;
            for k in 0..16 {
                acc[r][k] = acc[r][k].wrapping_add(i16::from(emb8[idx][k]));
                acc[r][16 + k] = acc[r][16 + k].wrapping_add(i16::from(emb8[idx + 1][k]));
            }
        }
    }
    for r in 0..4 {
        for j in 0..16 {
            let c0 = (base[j] + (i32::from(acc[r][j]) << 3)).clamp(0, ORIENTED_Q_SCALE);
            let c1 = (base[16 + j] + (i32::from(acc[r][16 + j]) << 3)).clamp(0, ORIENTED_Q_SCALE);
            let prod = (c0 * c1 + Q_HALF) >> ORIENTED_Q_SHIFT;
            let v = ((prod + 4) >> 3).clamp(0, 127) as u8;
            src_u8[r * 16 + j] = v;
            if r < 3 {
                src_u8[(r + 4) * 16 + j] = v;
            }
        }
    }
}

#[cfg(target_feature = "avx2")]
#[inline]
#[allow(clippy::too_many_arguments)]
fn direct_l1_u8_32_pw_fused_linear(
    linear_table: &[i16],
    emb8: &[[i8; 16]],
    current: &[u16],
    b1: &[i32; M3_BLOCK],
    w1_glob: &[i16; 3 * M3_BLOCK],
    g0: i32,
    g1: i32,
    g2: i32,
    src_u8: &mut [u8; 16 * 7],
) -> i32 {
    use std::arch::x86_64::*;
    assert!(
        linear_table.len() >= NN_WEIGHT_COUNT
            && emb8.len() >= NN_WEIGHT_COUNT * 2
            && current.len() >= NN_FEATURE_COUNT
    );
    // SAFETY: AVX2 enabled; all `NN_OFFSETS[p] + current[p * 4 + r] < NN_WEIGHT_COUNT`.
    unsafe {
        let lin_ptr = linear_table.as_ptr();
        let ptr = emb8.as_ptr();
        let cur = current.as_ptr();
        let (mut a0_lo, mut a0_hi) = (_mm256_setzero_si256(), _mm256_setzero_si256());
        let (mut a1_lo, mut a1_hi) = (_mm256_setzero_si256(), _mm256_setzero_si256());
        let (mut a2_lo, mut a2_hi) = (_mm256_setzero_si256(), _mm256_setzero_si256());
        let (mut a3_lo, mut a3_hi) = (_mm256_setzero_si256(), _mm256_setzero_si256());
        let mut lin_sum = 0i32;
        for (p, &off) in NN_OFFSETS.iter().enumerate() {
            let i0 = off + usize::from(*cur.add(p * 4));
            let i1 = off + usize::from(*cur.add(p * 4 + 1));
            let i2 = off + usize::from(*cur.add(p * 4 + 2));
            let i3 = off + usize::from(*cur.add(p * 4 + 3));
            lin_sum += i32::from(*lin_ptr.add(i0))
                + i32::from(*lin_ptr.add(i1))
                + i32::from(*lin_ptr.add(i2))
                + i32::from(*lin_ptr.add(i3));
            let p0 = ptr.add(i0 * 2);
            let p1 = ptr.add(i1 * 2);
            let p2 = ptr.add(i2 * 2);
            let p3 = ptr.add(i3 * 2);
            a0_lo = _mm256_add_epi16(a0_lo, _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.cast())));
            a0_hi = _mm256_add_epi16(
                a0_hi,
                _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.add(1).cast())),
            );
            a1_lo = _mm256_add_epi16(a1_lo, _mm256_cvtepi8_epi16(_mm_loadu_si128(p1.cast())));
            a1_hi = _mm256_add_epi16(
                a1_hi,
                _mm256_cvtepi8_epi16(_mm_loadu_si128(p1.add(1).cast())),
            );
            a2_lo = _mm256_add_epi16(a2_lo, _mm256_cvtepi8_epi16(_mm_loadu_si128(p2.cast())));
            a2_hi = _mm256_add_epi16(
                a2_hi,
                _mm256_cvtepi8_epi16(_mm_loadu_si128(p2.add(1).cast())),
            );
            a3_lo = _mm256_add_epi16(a3_lo, _mm256_cvtepi8_epi16(_mm_loadu_si128(p3.cast())));
            a3_hi = _mm256_add_epi16(
                a3_hi,
                _mm256_cvtepi8_epi16(_mm_loadu_si128(p3.add(1).cast())),
            );
        }
        // AVX2 global base[0..32] = b1[j] + ((g0*w0 + g1*w1 + g2*w2 + Q_HALF) >> ORIENTED_Q_SHIFT)
        let gv0 = _mm256_set1_epi32(g0);
        let gv1 = _mm256_set1_epi32(g1);
        let gv2 = _mm256_set1_epi32(g2);
        let q_half = _mm256_set1_epi32(Q_HALF);
        let wp = w1_glob.as_ptr();
        let bp = b1.as_ptr();
        let calc_base = |off: usize| -> __m256i {
            let w0 = _mm256_cvtepi16_epi32(_mm_loadu_si128(wp.add(off).cast()));
            let w1 = _mm256_cvtepi16_epi32(_mm_loadu_si128(wp.add(32 + off).cast()));
            let w2 = _mm256_cvtepi16_epi32(_mm_loadu_si128(wp.add(64 + off).cast()));
            let gs = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_mullo_epi32(gv0, w0), _mm256_mullo_epi32(gv1, w1)),
                _mm256_mullo_epi32(gv2, w2),
            );
            let shifted = _mm256_srai_epi32(_mm256_add_epi32(gs, q_half), ORIENTED_Q_SHIFT);
            _mm256_add_epi32(_mm256_loadu_si256(bp.add(off).cast()), shifted)
        };
        let b0 = calc_base(0);
        let b1v = calc_base(8);
        let b2 = calc_base(16);
        let b3 = calc_base(24);
        let zero = _mm256_setzero_si256();
        let q_scale_16 = _mm256_set1_epi16(ORIENTED_Q_SCALE as i16);
        let four = _mm256_set1_epi16(4);
        let max127 = _mm256_set1_epi16(127);
        let dst = src_u8.as_mut_ptr();
        let crelu = |a_raw: __m256i, bl: __m256i, bh: __m256i| -> __m256i {
            let a = _mm256_slli_epi16(a_raw, 3);
            let pl = _mm256_add_epi32(bl, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a)));
            let ph = _mm256_add_epi32(bh, _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(a)));
            let p = _mm256_permute4x64_epi64(_mm256_packs_epi32(pl, ph), 0b11_01_10_00);
            _mm256_min_epi16(_mm256_max_epi16(p, zero), q_scale_16)
        };
        for (r, (lo, hi)) in [
            (a0_lo, a0_hi),
            (a1_lo, a1_hi),
            (a2_lo, a2_hi),
            (a3_lo, a3_hi),
        ]
        .into_iter()
        .enumerate()
        {
            let c_lo = crelu(lo, b0, b1v);
            let c_hi = crelu(hi, b2, b3);
            let prod = _mm256_mulhrs_epi16(_mm256_slli_epi16(c_lo, 3), _mm256_slli_epi16(c_hi, 2));
            let q = _mm256_min_epi16(_mm256_srli_epi16(_mm256_add_epi16(prod, four), 3), max127);
            let pk = _mm256_permute4x64_epi64(_mm256_packus_epi16(q, q), 0b11_01_10_00);
            let v128 = _mm256_castsi256_si128(pk);
            _mm_storeu_si128(dst.add(r * 16).cast(), v128);
            if r < 3 {
                _mm_storeu_si128(dst.add((r + 4) * 16).cast(), v128);
            }
        }
        lin_sum
    }
}

#[cfg(not(target_feature = "avx2"))]
#[inline]
#[allow(clippy::too_many_arguments)]
fn direct_l1_u8_32_pw_fused_linear(
    linear_table: &[i16],
    emb8: &[[i8; 16]],
    current: &[u16],
    b1: &[i32; M3_BLOCK],
    w1_glob: &[i16; 3 * M3_BLOCK],
    g0: i32,
    g1: i32,
    g2: i32,
    src_u8: &mut [u8; 16 * 7],
) -> i32 {
    let mut lin_sum = 0i32;
    for (p, &off) in NN_OFFSETS.iter().enumerate() {
        for r in 0..4 {
            lin_sum += i32::from(linear_table[off + usize::from(current[p * 4 + r])]);
        }
    }
    let mut base = [0i32; M3_BLOCK];
    for (j, dst) in base.iter_mut().enumerate() {
        let gsum = g0 * i32::from(w1_glob[j])
            + g1 * i32::from(w1_glob[32 + j])
            + g2 * i32::from(w1_glob[64 + j]);
        *dst = b1[j] + ((gsum + Q_HALF) >> ORIENTED_Q_SHIFT);
    }
    direct_l1_u8_32_pw_scalar(emb8, current, &base, src_u8);
    lin_sum
}

/// Computes Layer 2 (`64 -> 16` per direction) directly from pre-quantized `src_u8` (`0..=127`)
/// using hardware AVX-VNNI `vpdpbusd` when detected at runtime, or AVX2 fallback + SCReLU + Output layer.
#[cfg(target_feature = "avx2")]
#[inline]
#[allow(clippy::too_many_arguments)]
fn layer2_and_out_16_u8(
    src_u8: &[u8; 16 * 7],
    w2_i8: &[i8; M3_SOURCE_BLOCK * M3_DIRECTIONS * M3_SECOND],
    w2_scale: i32,
    b2_base: &[i32; M3_SECOND],
    output_i16_pack16: &[i16; M3_SECOND],
    _output_i16: &[i16; M3_SECOND],
    bias: i32,
) -> i32 {
    if has_avxvnni() {
        // SAFETY: `has_avxvnni()` confirmed AVX-VNNI support on this CPU.
        unsafe {
            layer2_and_out_16_u8_vnni(src_u8, w2_i8, w2_scale, b2_base, output_i16_pack16, bias)
        }
    } else {
        // SAFETY: AVX2 is enabled at compile time.
        unsafe {
            layer2_and_out_16_u8_avx2(src_u8, w2_i8, w2_scale, b2_base, output_i16_pack16, bias)
        }
    }
}

#[cfg(target_feature = "avx2")]
#[target_feature(enable = "avx2,avxvnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn layer2_and_out_16_u8_vnni(
    src_u8: &[u8; 16 * 7],
    w2_i8: &[i8; M3_SOURCE_BLOCK * M3_DIRECTIONS * M3_SECOND],
    w2_scale: i32,
    b2_base: &[i32; M3_SECOND],
    output_i16_pack16: &[i16; M3_SECOND],
    bias: i32,
) -> i32 {
    use std::arch::x86_64::*;
    unsafe {
        let zero = _mm256_setzero_si256();
        let (mut a0_lo, mut a0_hi) = (zero, zero);
        let (mut a1_lo, mut a1_hi) = (zero, zero);
        let (mut a2_lo, mut a2_hi) = (zero, zero);
        let (mut a3_lo, mut a3_hi) = (zero, zero);
        let s0 = src_u8.as_ptr();
        let s1 = s0.add(M3_SOURCE_BLOCK);
        let s2 = s0.add(M3_SOURCE_BLOCK * 2);
        let s3 = s0.add(M3_SOURCE_BLOCK * 3);
        let mut wp = w2_i8.as_ptr();
        for q in 0..M3_SOURCE_BLOCK {
            let w_lo = _mm256_loadu_si256(wp.cast());
            let w_hi = _mm256_loadu_si256(wp.add(32).cast());
            wp = wp.add(64);
            let p0 = _mm256_set1_epi32(s0.add(4 * q).cast::<i32>().read_unaligned());
            let p1 = _mm256_set1_epi32(s1.add(4 * q).cast::<i32>().read_unaligned());
            let p2 = _mm256_set1_epi32(s2.add(4 * q).cast::<i32>().read_unaligned());
            let p3 = _mm256_set1_epi32(s3.add(4 * q).cast::<i32>().read_unaligned());
            a0_lo = dpbusd_acc_u8_i8_vnni(a0_lo, p0, w_lo);
            a0_hi = dpbusd_acc_u8_i8_vnni(a0_hi, p0, w_hi);
            a1_lo = dpbusd_acc_u8_i8_vnni(a1_lo, p1, w_lo);
            a1_hi = dpbusd_acc_u8_i8_vnni(a1_hi, p1, w_hi);
            a2_lo = dpbusd_acc_u8_i8_vnni(a2_lo, p2, w_lo);
            a2_hi = dpbusd_acc_u8_i8_vnni(a2_hi, p2, w_hi);
            a3_lo = dpbusd_acc_u8_i8_vnni(a3_lo, p3, w_lo);
            a3_hi = dpbusd_acc_u8_i8_vnni(a3_hi, p3, w_hi);
        }
        finish_layer2_out(
            a0_lo,
            a0_hi,
            a1_lo,
            a1_hi,
            a2_lo,
            a2_hi,
            a3_lo,
            a3_hi,
            w2_scale,
            b2_base,
            output_i16_pack16,
            bias,
        )
    }
}

#[cfg(target_feature = "avx2")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn layer2_and_out_16_u8_avx2(
    src_u8: &[u8; 16 * 7],
    w2_i8: &[i8; M3_SOURCE_BLOCK * M3_DIRECTIONS * M3_SECOND],
    w2_scale: i32,
    b2_base: &[i32; M3_SECOND],
    output_i16_pack16: &[i16; M3_SECOND],
    bias: i32,
) -> i32 {
    use std::arch::x86_64::*;
    unsafe {
        let zero = _mm256_setzero_si256();
        let (mut a0_lo, mut a0_hi) = (zero, zero);
        let (mut a1_lo, mut a1_hi) = (zero, zero);
        let (mut a2_lo, mut a2_hi) = (zero, zero);
        let (mut a3_lo, mut a3_hi) = (zero, zero);
        let s0 = src_u8.as_ptr();
        let s1 = s0.add(M3_SOURCE_BLOCK);
        let s2 = s0.add(M3_SOURCE_BLOCK * 2);
        let s3 = s0.add(M3_SOURCE_BLOCK * 3);
        let mut wp = w2_i8.as_ptr();
        for q in 0..M3_SOURCE_BLOCK {
            let w_lo = _mm256_loadu_si256(wp.cast());
            let w_hi = _mm256_loadu_si256(wp.add(32).cast());
            wp = wp.add(64);
            let p0 = _mm256_set1_epi32(s0.add(4 * q).cast::<i32>().read_unaligned());
            let p1 = _mm256_set1_epi32(s1.add(4 * q).cast::<i32>().read_unaligned());
            let p2 = _mm256_set1_epi32(s2.add(4 * q).cast::<i32>().read_unaligned());
            let p3 = _mm256_set1_epi32(s3.add(4 * q).cast::<i32>().read_unaligned());
            a0_lo = dpbusd_acc_u8_i8_avx2(a0_lo, p0, w_lo);
            a0_hi = dpbusd_acc_u8_i8_avx2(a0_hi, p0, w_hi);
            a1_lo = dpbusd_acc_u8_i8_avx2(a1_lo, p1, w_lo);
            a1_hi = dpbusd_acc_u8_i8_avx2(a1_hi, p1, w_hi);
            a2_lo = dpbusd_acc_u8_i8_avx2(a2_lo, p2, w_lo);
            a2_hi = dpbusd_acc_u8_i8_avx2(a2_hi, p2, w_hi);
            a3_lo = dpbusd_acc_u8_i8_avx2(a3_lo, p3, w_lo);
            a3_hi = dpbusd_acc_u8_i8_avx2(a3_hi, p3, w_hi);
        }
        finish_layer2_out(
            a0_lo,
            a0_hi,
            a1_lo,
            a1_hi,
            a2_lo,
            a2_hi,
            a3_lo,
            a3_hi,
            w2_scale,
            b2_base,
            output_i16_pack16,
            bias,
        )
    }
}

#[cfg(target_feature = "avx2")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn finish_layer2_out(
    a0_lo: std::arch::x86_64::__m256i,
    a0_hi: std::arch::x86_64::__m256i,
    a1_lo: std::arch::x86_64::__m256i,
    a1_hi: std::arch::x86_64::__m256i,
    a2_lo: std::arch::x86_64::__m256i,
    a2_hi: std::arch::x86_64::__m256i,
    a3_lo: std::arch::x86_64::__m256i,
    a3_hi: std::arch::x86_64::__m256i,
    w2_scale: i32,
    b2_base: &[i32; M3_SECOND],
    output_i16_pack16: &[i16; M3_SECOND],
    bias: i32,
) -> i32 {
    use std::arch::x86_64::*;
    unsafe {
        let zero = _mm256_setzero_si256();
        let b_lo = _mm256_loadu_si256(b2_base.as_ptr().cast());
        let b_hi = _mm256_loadu_si256(b2_base.as_ptr().add(8).cast());
        let scale_v = _mm256_set1_epi32(w2_scale);
        let half64 = _mm256_set1_epi32(64);
        let q_scale_16 = _mm256_set1_epi16(ORIENTED_Q_SCALE as i16);
        let out_vec = _mm256_loadu_si256(output_i16_pack16.as_ptr().cast());
        let screlu_dot = |lo: __m256i, hi: __m256i| -> __m256i {
            let pre_lo = _mm256_add_epi32(
                b_lo,
                _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(lo, scale_v), half64), 7),
            );
            let pre_hi = _mm256_add_epi32(
                b_hi,
                _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(hi, scale_v), half64), 7),
            );
            let p = _mm256_packs_epi32(pre_lo, pre_hi);
            let c = _mm256_min_epi16(_mm256_max_epi16(p, zero), q_scale_16);
            let h = _mm256_mulhrs_epi16(_mm256_slli_epi16(c, 3), _mm256_slli_epi16(c, 2));
            _mm256_madd_epi16(h, out_vec)
        };
        let prod0 = screlu_dot(a0_lo, a0_hi);
        let prod1 = screlu_dot(a1_lo, a1_hi);
        let prod2 = screlu_dot(a2_lo, a2_hi);
        let prod3 = screlu_dot(a3_lo, a3_hi);
        let t01 = _mm256_hadd_epi32(prod0, prod1);
        let t23 = _mm256_hadd_epi32(prod2, prod3);
        let t = _mm256_hadd_epi32(t01, t23);
        let sums = _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
        let q = _mm_srai_epi32(
            _mm_add_epi32(sums, _mm_set1_epi32(Q_HALF)),
            ORIENTED_Q_SHIFT,
        );
        let q2 = _mm_add_epi32(q, _mm_srli_si128::<8>(q));
        let q1 = _mm_add_epi32(q2, _mm_srli_si128::<4>(q2));
        bias + _mm_cvtsi128_si32(q1)
    }
}

#[cfg(not(target_feature = "avx2"))]
#[inline]
#[allow(clippy::too_many_arguments)]
fn layer2_and_out_16_u8(
    src_u8: &[u8; 16 * 7],
    w2_i8: &[i8; M3_SOURCE_BLOCK * M3_DIRECTIONS * M3_SECOND],
    w2_scale: i32,
    b2_base: &[i32; M3_SECOND],
    _output_i16_pack16: &[i16; M3_SECOND],
    output_i16: &[i16; M3_SECOND],
    bias: i32,
) -> i32 {
    layer2_and_out_16_u8_scalar(src_u8, w2_i8, w2_scale, b2_base, output_i16, bias)
}

#[cfg(any(not(target_feature = "avx2"), test))]
#[inline]
fn layer2_and_out_16_u8_scalar(
    src_u8: &[u8; 16 * 7],
    w2_i8: &[i8; M3_SOURCE_BLOCK * M3_DIRECTIONS * M3_SECOND],
    w2_scale: i32,
    b2_base: &[i32; M3_SECOND],
    output_i16: &[i16; M3_SECOND],
    bias: i32,
) -> i32 {
    let mut acc = [[0i32; M3_SECOND]; 4];
    for q in 0..M3_SOURCE_BLOCK {
        let w = &w2_i8[q * 64..q * 64 + 64];
        for (r, acc_r) in acc.iter_mut().enumerate() {
            let base = r * M3_SOURCE_BLOCK + 4 * q;
            for (j, acc_rj) in acc_r.iter_mut().enumerate() {
                *acc_rj += i32::from(src_u8[base]) * i32::from(w[4 * j])
                    + i32::from(src_u8[base + 1]) * i32::from(w[4 * j + 1])
                    + i32::from(src_u8[base + 2]) * i32::from(w[4 * j + 2])
                    + i32::from(src_u8[base + 3]) * i32::from(w[4 * j + 3]);
            }
        }
    }
    let mut raw = bias;
    for a in acc {
        let mut sum = 0i32;
        for j in 0..M3_SECOND {
            let pre = b2_base[j] + ((a[j] * w2_scale + 64) >> 7);
            sum += i32::from(screlu_i16(pre)) * i32::from(output_i16[j]);
        }
        raw += (sum + Q_HALF) >> ORIENTED_Q_SHIFT;
    }
    raw
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Board,
        evaluation::{EvalState, pen::global_inputs_with_moves, phase_of},
    };
    use std::io::Cursor;

    fn sample_network() -> OrientedNetwork {
        let a = OrientedArchitecture::Direct128PwB6W2_16;
        let l = a.layout();
        let mut emb8 = super::super::HugeSlice::new_filled(M3_EMB_I8_ROWS, [0i8; 16]);
        for (i, row) in emb8.as_mut_slice().iter_mut().enumerate() {
            for (k, v) in row.iter_mut().enumerate() {
                *v = (((i.wrapping_mul(31) ^ k.wrapping_mul(17)) % 127) as i8).wrapping_sub(63);
            }
        }
        let heads: Vec<Vec<i16>> = (0..PHASE_COUNT)
            .map(|p| {
                (0..l.len)
                    .map(|i| (((i * 37 + p * 19) % 513) as i16) - 256)
                    .collect()
            })
            .collect();
        let packed = OrientedNetwork::pack_heads(a, &heads);
        OrientedNetwork {
            architecture: a,
            heads,
            packed,
            embeddings_i8: Arc::new(emb8),
        }
    }

    #[test]
    fn fast_kernel_matches_scalar_reference() {
        let net = sample_network();
        let linear: Vec<i16> = (0..NN_WEIGHT_COUNT)
            .map(|i| ((i * 29) % 257) as i16 - 128)
            .collect();
        let mut board = Board::new();
        for step in 0..24 {
            let state = EvalState::from_board(board);
            let phase = phase_of(&board);
            let my_m = board.get_moves().count_ones();
            let opp_m = board.get_opponent_moves().count_ones();
            let globals = global_inputs_with_moves(&board, my_m, opp_m);
            let fast_fused = net.evaluate_m3_fused_linear(phase, &linear, &state.current, globals);
            let fast_only = net.evaluate_m3(phase, &state.current, globals);

            // Scalar reference
            let head = &net.packed[phase];
            let g0 = GLOBAL_Q[usize::from(globals[0].min(127))];
            let g1 = GLOBAL_Q[usize::from(globals[1].min(127))];
            let g2 = GLOBAL_Q[usize::from(globals[2].min(127))];
            let bucket = net.architecture.emb_bucket(phase);
            let stride = NN_WEIGHT_COUNT * 2;
            let emb8 = &net.embeddings_i8[bucket * stride..][..stride];
            let mut lin_sum = 0i32;
            for (p, &off) in NN_OFFSETS.iter().enumerate() {
                for r in 0..4 {
                    lin_sum += i32::from(linear[off + usize::from(state.current[p * 4 + r])]);
                }
            }
            let mut base = [0i32; M3_BLOCK];
            for (j, dst) in base.iter_mut().enumerate() {
                let gsum = g0 * i32::from(head.w1_glob[j])
                    + g1 * i32::from(head.w1_glob[32 + j])
                    + g2 * i32::from(head.w1_glob[64 + j]);
                *dst = head.b1[j] + ((gsum + Q_HALF) >> ORIENTED_Q_SHIFT);
            }
            let mut src_u8 = [0u8; 16 * 7];
            direct_l1_u8_32_pw_scalar(emb8, &state.current, &base, &mut src_u8);
            let ref_only = layer2_and_out_16_u8_scalar(
                &src_u8,
                &head.w2_i8,
                head.w2_i8_scale,
                &head.b2,
                &head.output_i16,
                head.bias,
            );
            assert_eq!(fast_only, ref_only, "step {step} standalone mismatch");
            assert_eq!(fast_fused, lin_sum + ref_only, "step {step} fused mismatch");

            let moves = board.get_moves();
            if moves == 0 {
                break;
            }
            let sq = moves.trailing_zeros() as u8;
            board = board
                .play(crate::Action::Place(crate::Square::new(sq).unwrap()))
                .unwrap();
        }
    }

    #[test]
    fn opn3_and_opn2_roundtrip_bit_exact() {
        let net = sample_network();
        let mut opn3_bytes = Vec::new();
        net.write(&mut opn3_bytes).unwrap();
        assert_eq!(&opn3_bytes[..4], b"OPN3");
        let loaded_opn3 = OrientedNetwork::read(Cursor::new(&opn3_bytes)).unwrap();
        assert_eq!(
            net.embeddings_i8.as_slice(),
            loaded_opn3.embeddings_i8.as_slice()
        );
        assert_eq!(net.heads, loaded_opn3.heads);

        // Synthesize equivalent OPN2 (i16 = i8 * 8) and verify streaming OPN2 -> i8 load matches bit-for-bit.
        let mut opn2_bytes =
            Vec::with_capacity(5 + M3_EMB_I8_ROWS * 32 + PHASE_COUNT * M3_HEAD_LEN * 2);
        opn2_bytes.extend_from_slice(b"OPN2");
        opn2_bytes.push(OrientedArchitecture::Direct128PwB6W2_16 as u8);
        for row in net.embeddings_i8.as_slice() {
            for &v in row {
                let w = i16::from(v) * 8;
                opn2_bytes.extend_from_slice(&w.to_le_bytes());
            }
        }
        for &x in net.heads.iter().flatten() {
            opn2_bytes.extend_from_slice(&x.to_le_bytes());
        }
        let loaded_opn2 = OrientedNetwork::read(Cursor::new(&opn2_bytes)).unwrap();
        assert_eq!(
            net.embeddings_i8.as_slice(),
            loaded_opn2.embeddings_i8.as_slice()
        );
        assert_eq!(net.heads, loaded_opn2.heads);
    }
}
