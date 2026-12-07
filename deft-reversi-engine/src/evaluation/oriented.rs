//! Research PEN: one learned 8-value state table, with 60 independent C4 heads.
//! `Pooled32` retains the original sum/clip operation. `PooledRaw32` is the
//! control for direction experiments: it and all oriented heads read raw
//! embeddings, so the embedding-to-first-layer map is linear (and fusable).
//! All stored weights, activations, and fused tables use `i16` fixed-point
//! arithmetic with SCReLU (`clip(x, 0, 1)^2`) activations.
//! The original quantized PEN1/PEN2 readers and their arithmetic are unchanged.
use super::{
    Features, NN_FEATURE_COUNT, NN_PATTERN_COUNT, NN_WEIGHT_COUNT, PEN_DIM, PHASE_COUNT,
    pattern::definition::{NN_OFFSETS, NN_PATTERN_MAP},
};
use std::{
    io::{self, Read, Write},
    sync::Arc,
};

const CHANNELS: usize = NN_PATTERN_COUNT * PEN_DIM;
const MAX_INPUTS: usize = CHANNELS * 4 + 3;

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

#[inline]
fn quantize_i16(x: f32, scale: f32) -> i16 {
    (x * scale).round().clamp(-32767., 32767.) as i16
}

#[inline]
fn screlu_i16(pre: i32) -> i16 {
    let c = pre.clamp(0, ORIENTED_Q_SCALE);
    ((c * c + Q_HALF) >> ORIENTED_Q_SHIFT) as i16
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[repr(u8)]
pub enum OrientedArchitecture {
    Pooled32 = 0,
    PooledRaw32 = 1,
    Oriented32 = 2,
    Oriented64 = 3,
    Pairwise64 = 4,
    /// Pairwise64 with CReLU before product (avoiding 4th-degree saturation)
    /// and a direct skip connection from the 8 pairwise products to output.
    Pairwise64Skip = 5,
    /// Phase-shared direct 16-dim accumulator per direction (sum of 11 local patterns,
    /// no phase-specific W1 matmul) + phase-specific Layer 2 (64->16) + skip to output.
    Direct64 = 6,
    /// Standalone NNUE-style direct 32-dim accumulator per direction (128 hidden ->
    /// CReLU -> 16 pairwise products per direction -> Layer 2 + skip), skipping the
    /// 60-phase linear pattern table completely.
    Direct128Pw = 7,
    /// Oriented64 with local 1-direction Layer 1 input (`d = 0` only, 91 -> 16 per
    /// direction, 1/4 W1 compute); Layer 2 mixes all 4 directions (`64 -> 4`).
    LocalOriented64 = 8,
    /// LocalOriented64 with CReLU Layer 1 + pairwise product (`16 -> 8` per direction,
    /// no skip); Layer 2 mixes all 4 directions (`32 -> 4`).
    LocalPairwise64 = 9,
    /// Oriented64 with a direct skip connection from Layer 1 SCReLU (`16` per direction)
    /// to the output layer (1-variable ablation on top of `Oriented64`).
    Oriented64Skip = 10,
    /// Oriented64 with Layer 2 widened from `4 -> 8` per direction (`64 -> 32`).
    Oriented64W2_8 = 11,
    /// Oriented64 with Layer 1 widened from `16 -> 32` per direction (`128 -> 16`).
    Oriented128 = 12,
    /// Oriented64 with both Layer 1 (`16 -> 32`) and Layer 2 (`4 -> 8`) widened (`128 -> 32`).
    Oriented128W2_8 = 13,
    /// LocalOriented64 (1-dir Layer 1, 64) with Layer 2 widened (`4 -> 8`, 32).
    LocalOriented64W2_8 = 14,
    /// LocalOriented64 (1-dir Layer 1, 64) with Layer 2 widened (`4 -> 16`, 64).
    LocalOriented64W2_16 = 15,
    /// Local 1-dir Layer 1 (`32 -> 128`, half of Oriented64 W1 compute) + Layer 2 (`8 -> 32`).
    LocalOriented128W2_8 = 16,
    /// Local 1-dir Layer 1 (`8 -> [SqrCReLU(8) || CReLU(8)] = 16` per direction, 64 total)
    /// + Layer 2 (`64 + 3 globals -> 16` per direction, 64 total); globals connect directly to Layer 2.
    LocalDual32W2_16 = 17,
    /// Direct 16-dim accumulator (no W1 matmul) with 6 phase buckets (10 phases/bucket)
    /// + Layer 2 (`64 -> 16` per direction, 64 total, no skip).
    Direct64B6W2_16 = 18,
    /// Direct 16-dim accumulator (no W1 matmul) with 60 independent phase buckets (1 per phase)
    /// + Layer 2 (`64 -> 16` per direction, 64 total, no skip).
    Direct64B60W2_16 = 19,
    /// Direct 8-dim accumulator (no W1 matmul) with 6 phase buckets (53.7 MiB embeddings)
    /// -> Dual activation `[SqrCReLU(8) || CReLU(8)] = 16` (64 total)
    /// -> Layer 2 (`64 + 3 globals -> 16` per direction, globals direct to L2).
    Direct32DualB6W2_16 = 20,
    /// Direct 16-dim accumulator (no W1 matmul) with 6 phase buckets (107.3 MiB embeddings)
    /// -> Dual activation `[SqrCReLU(16) || CReLU(16)] = 32` (128 total)
    /// -> Layer 2 (`128 + 3 globals -> 16` per direction, globals direct to L2).
    Direct64DualB6W2_16 = 21,
    /// Direct 32-dim accumulator (no W1 matmul) with 6 phase buckets (107.3 MiB i8 embeddings)
    /// + globals in L1 -> `SqrCReLU(32)` (128 total) -> Layer 2 (`128 -> 16` per direction).
    Direct128B6W2_16 = 22,
    /// Direct 32-dim accumulator (no W1 matmul) with 6 phase buckets (107.3 MiB i8 embeddings)
    /// + globals in L1 -> `CReLU(16) * CReLU(16) = 16` pairwise (64 total) -> Layer 2 (`64 -> 16` per direction).
    Direct128PwB6W2_16 = 23,
    /// Direct 16-dim accumulator (no W1 matmul) with 6 phase buckets (53.7 MiB i8 embeddings)
    /// + globals in L1 -> Dual `[SqrCReLU(16) || CReLU(16)] = 32` (128 total) -> Layer 2 (`128 -> 16` per direction).
    Direct64DualG1B6W2_16 = 24,
    /// M3 (`Direct128PwB6W2_16`) + C4 cyclic Layer 3 (`64 -> 16` per direction) + L2->output skip.
    Direct128PwL3_16 = 25,
    /// M3 (`Direct128PwB6W2_16`) + rotation-invariant pool (`[avg(16) || max(16)] = 32 -> 64`) + L2->output skip.
    Direct128PwPool64 = 26,
    /// M3 (`Direct128PwB6W2_16`) with Layer 2 widened (`64 -> 32` per direction, 128 total).
    Direct128PwW2_32 = 27,
    /// 4-way rotation-shared direct 64-dim accumulator (`b6`) -> Pairwise `32` per dir (`128` total) -> L2 (`128 -> 16` per dir).
    Direct256PwB6W2_16 = 28,
    /// 4-way rotation-shared direct 128-dim accumulator (`b6`) -> Pairwise `64` per dir (`256` total) -> L2 (`256 -> 16` per dir).
    Direct512PwB6W2_16 = 29,
    /// Unshared 56-table direct 64-dim unified accumulator (`b6`) -> Pairwise `32` -> L2 (`32 -> 32`) -> Output.
    Unshared64PwB6W2_32 = 30,
    /// Unshared 56-table direct 128-dim unified accumulator (`b6`) -> Pairwise `64` -> L2 (`64 -> 32`) -> Output.
    Unshared128PwB6W2_32 = 31,
    /// Unshared 56-table direct 128-dim unified accumulator (`b3`) -> Pairwise `64` -> Direct Output (no L2).
    Unshared128PwB3Direct = 32,
}
impl OrientedArchitecture {
    pub fn is_unshared(self) -> bool {
        matches!(
            self,
            Self::Unshared64PwB6W2_32 | Self::Unshared128PwB6W2_32 | Self::Unshared128PwB3Direct
        )
    }
    /// Number of independent rotational embedding tables per pattern (1 = 4-way shared, 4 = per-direction unshared).
    pub fn emb_dirs(self) -> usize {
        if self.is_unshared() { 4 } else { 1 }
    }
    pub fn directions(self) -> usize {
        if matches!(self, Self::Pooled32 | Self::PooledRaw32) || self.is_unshared() {
            1
        } else {
            4
        }
    }
    /// Number of relative directions fed into Layer 1 (`W1`).
    pub fn w1_dirs(self) -> usize {
        if self.is_direct() {
            0
        } else if matches!(
            self,
            Self::LocalOriented64
                | Self::LocalPairwise64
                | Self::LocalOriented64W2_8
                | Self::LocalOriented64W2_16
                | Self::LocalOriented128W2_8
                | Self::LocalDual32W2_16
        ) {
            1
        } else {
            self.directions()
        }
    }
    pub fn block(self) -> usize {
        match self {
            Self::Direct512PwB6W2_16 | Self::Unshared128PwB6W2_32 | Self::Unshared128PwB3Direct => {
                128
            }
            Self::Direct256PwB6W2_16 | Self::Unshared64PwB6W2_32 => 64,
            Self::Pooled32
            | Self::PooledRaw32
            | Self::Direct128Pw
            | Self::Oriented128
            | Self::Oriented128W2_8
            | Self::LocalOriented128W2_8
            | Self::Direct128B6W2_16
            | Self::Direct128PwB6W2_16
            | Self::Direct128PwL3_16
            | Self::Direct128PwPool64
            | Self::Direct128PwW2_32 => 32,
            Self::Oriented32 | Self::LocalDual32W2_16 | Self::Direct32DualB6W2_16 => 8,
            _ => 16,
        }
    }
    pub fn second(self) -> usize {
        match self {
            Self::Direct128PwW2_32 | Self::Unshared64PwB6W2_32 | Self::Unshared128PwB6W2_32 => 32,
            Self::LocalOriented64W2_16
            | Self::LocalDual32W2_16
            | Self::Direct64B6W2_16
            | Self::Direct64B60W2_16
            | Self::Direct32DualB6W2_16
            | Self::Direct64DualB6W2_16
            | Self::Direct128B6W2_16
            | Self::Direct128PwB6W2_16
            | Self::Direct64DualG1B6W2_16
            | Self::Direct128PwL3_16
            | Self::Direct128PwPool64
            | Self::Direct256PwB6W2_16
            | Self::Direct512PwB6W2_16 => 16,
            Self::Oriented64W2_8
            | Self::Oriented128W2_8
            | Self::LocalOriented64W2_8
            | Self::LocalOriented128W2_8 => 8,
            Self::Oriented64
            | Self::Pairwise64
            | Self::Pairwise64Skip
            | Self::Direct64
            | Self::Direct128Pw
            | Self::LocalOriented64
            | Self::LocalPairwise64
            | Self::Oriented64Skip
            | Self::Oriented128 => 4,
            _ => 0,
        }
    }
    pub fn source_block(self) -> usize {
        match self {
            Self::Pairwise64 | Self::Pairwise64Skip | Self::LocalPairwise64 => 8,
            Self::Direct128Pw
            | Self::Direct128PwB6W2_16
            | Self::Direct128PwL3_16
            | Self::Direct128PwPool64
            | Self::Direct128PwW2_32
            | Self::LocalDual32W2_16
            | Self::Direct32DualB6W2_16 => 16,
            Self::Direct64DualB6W2_16
            | Self::Direct64DualG1B6W2_16
            | Self::Direct128B6W2_16
            | Self::Direct256PwB6W2_16
            | Self::Unshared64PwB6W2_32 => 32,
            Self::Direct512PwB6W2_16 | Self::Unshared128PwB6W2_32 | Self::Unshared128PwB3Direct => {
                64
            }
            _ => self.block(),
        }
    }
    /// Returns true when Layer 1 emits `[SqrCReLU(block) || CReLU(block)]` (2 * block elements per direction).
    pub fn is_dual_act(self) -> bool {
        matches!(
            self,
            Self::LocalDual32W2_16
                | Self::Direct32DualB6W2_16
                | Self::Direct64DualB6W2_16
                | Self::Direct64DualG1B6W2_16
        )
    }
    /// Returns true when global inputs (`globals[0..3]`) connect directly to Layer 2 instead of Layer 1.
    pub fn globals_to_l2(self) -> bool {
        matches!(
            self,
            Self::LocalDual32W2_16 | Self::Direct32DualB6W2_16 | Self::Direct64DualB6W2_16
        )
    }
    pub fn third(self) -> usize {
        match self {
            Self::Direct128PwL3_16 => 16,
            Self::Direct128PwPool64 => 64,
            _ => 0,
        }
    }
    pub fn is_l3_pool(self) -> bool {
        self == Self::Direct128PwPool64
    }
    pub fn has_l2_skip(self) -> bool {
        matches!(self, Self::Direct128PwL3_16 | Self::Direct128PwPool64)
    }
    pub fn l3_inputs(self) -> usize {
        if self.third() == 0 {
            0
        } else if self.is_l3_pool() {
            self.second() * 2
        } else {
            self.second() * self.directions()
        }
    }
    pub fn is_pairwise(self) -> bool {
        matches!(
            self,
            Self::Pairwise64
                | Self::Pairwise64Skip
                | Self::Direct128Pw
                | Self::Direct128PwB6W2_16
                | Self::Direct128PwL3_16
                | Self::Direct128PwPool64
                | Self::Direct128PwW2_32
                | Self::Direct256PwB6W2_16
                | Self::Direct512PwB6W2_16
                | Self::Unshared64PwB6W2_32
                | Self::Unshared128PwB6W2_32
                | Self::Unshared128PwB3Direct
                | Self::LocalPairwise64
        )
    }
    pub fn is_direct(self) -> bool {
        matches!(
            self,
            Self::Direct64
                | Self::Direct128Pw
                | Self::Direct64B6W2_16
                | Self::Direct64B60W2_16
                | Self::Direct32DualB6W2_16
                | Self::Direct64DualB6W2_16
                | Self::Direct128B6W2_16
                | Self::Direct128PwB6W2_16
                | Self::Direct64DualG1B6W2_16
                | Self::Direct128PwL3_16
                | Self::Direct128PwPool64
                | Self::Direct128PwW2_32
                | Self::Direct256PwB6W2_16
                | Self::Direct512PwB6W2_16
                | Self::Unshared64PwB6W2_32
                | Self::Unshared128PwB6W2_32
                | Self::Unshared128PwB3Direct
        )
    }
    /// Returns true when the network replaces the 60-phase linear pattern table completely.
    pub fn is_standalone(self) -> bool {
        self == Self::Direct128Pw
    }
    /// Number of `PEN_DIM` (8-element) rows stored per pattern state in `embeddings`.
    pub fn emb_chunks(self) -> usize {
        match self {
            Self::Direct64
            | Self::Direct64B6W2_16
            | Self::Direct64B60W2_16
            | Self::Direct64DualB6W2_16
            | Self::Direct64DualG1B6W2_16 => 2,
            Self::Direct128Pw
            | Self::Direct128B6W2_16
            | Self::Direct128PwB6W2_16
            | Self::Direct128PwL3_16
            | Self::Direct128PwPool64
            | Self::Direct128PwW2_32 => 4,
            Self::Direct256PwB6W2_16 | Self::Unshared64PwB6W2_32 => 8,
            Self::Direct512PwB6W2_16 | Self::Unshared128PwB6W2_32 | Self::Unshared128PwB3Direct => {
                16
            }
            _ => 1,
        }
    }
    /// Number of phase buckets in `embeddings` (1 = shared across all 60 phases).
    pub fn emb_buckets(self) -> usize {
        match self {
            Self::Unshared128PwB3Direct => 3,
            Self::Direct64B6W2_16
            | Self::Direct32DualB6W2_16
            | Self::Direct64DualB6W2_16
            | Self::Direct128B6W2_16
            | Self::Direct128PwB6W2_16
            | Self::Direct64DualG1B6W2_16
            | Self::Direct128PwL3_16
            | Self::Direct128PwPool64
            | Self::Direct128PwW2_32
            | Self::Direct256PwB6W2_16
            | Self::Direct512PwB6W2_16
            | Self::Unshared64PwB6W2_32
            | Self::Unshared128PwB6W2_32 => 6,
            Self::Direct64B60W2_16 => PHASE_COUNT,
            _ => 1,
        }
    }
    /// Maps `phase in 0..PHASE_COUNT` to its embedding bucket index `0..emb_buckets()`.
    #[inline]
    pub fn emb_bucket(self, phase: usize) -> usize {
        match self {
            Self::Unshared128PwB3Direct => phase / 20,
            Self::Direct64B6W2_16
            | Self::Direct32DualB6W2_16
            | Self::Direct64DualB6W2_16
            | Self::Direct128B6W2_16
            | Self::Direct128PwB6W2_16
            | Self::Direct64DualG1B6W2_16
            | Self::Direct128PwL3_16
            | Self::Direct128PwPool64
            | Self::Direct128PwW2_32
            | Self::Direct256PwB6W2_16
            | Self::Direct512PwB6W2_16
            | Self::Unshared64PwB6W2_32
            | Self::Unshared128PwB6W2_32 => phase / 10,
            Self::Direct64B60W2_16 => phase,
            _ => 0,
        }
    }
    pub fn has_skip(self) -> bool {
        matches!(
            self,
            Self::Pairwise64Skip | Self::Direct64 | Self::Direct128Pw | Self::Oriented64Skip
        )
    }
    pub fn layer1_is_crelu(self) -> bool {
        matches!(
            self,
            Self::Pairwise64Skip
                | Self::Direct128Pw
                | Self::Direct128PwB6W2_16
                | Self::Direct128PwL3_16
                | Self::Direct128PwPool64
                | Self::Direct128PwW2_32
                | Self::Direct256PwB6W2_16
                | Self::Direct512PwB6W2_16
                | Self::Unshared64PwB6W2_32
                | Self::Unshared128PwB6W2_32
                | Self::Unshared128PwB3Direct
                | Self::LocalPairwise64
        )
    }
    pub fn output_len(self) -> usize {
        if self.third() > 0 {
            self.third() + if self.has_l2_skip() { self.second() } else { 0 }
        } else if self.has_skip() {
            self.second() + self.source_block()
        } else if self.second() > 0 {
            self.second()
        } else if self.is_pairwise() {
            self.source_block()
        } else {
            self.block()
        }
    }
    pub fn inputs(self) -> usize {
        if self.globals_to_l2() {
            CHANNELS * self.w1_dirs()
        } else {
            CHANNELS * self.w1_dirs() + 3
        }
    }
    /// Flat input-major layout: W1, b1, [W2, (W2_glob), b2], [W3, b3], output, output bias.
    pub fn layout(self) -> Layout {
        let b1 = self.inputs() * self.block();
        let w2 = b1 + self.block();
        let w2_inputs = self.source_block() * self.directions()
            + if self.globals_to_l2() { 3 } else { 0 };
        let b2 = w2 + w2_inputs * self.second();
        let w3 = b2 + self.second();
        let b3 = w3 + self.l3_inputs() * self.third();
        let output = b3 + self.third();
        let bias = output + self.output_len();
        Layout {
            b1,
            w2,
            b2,
            w3,
            b3,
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
    pub w3: usize,
    pub b3: usize,
    pub output: usize,
    pub bias: usize,
    pub len: usize,
}

#[derive(Clone)]
struct PackedHead {
    /// Copy-less `i16` `W1` packed for `_mm256_madd_epi16` (`vpdpwssd`): `[PATTERN_COUNT][4 dirs][4 pairs][block/8][8][2]`.
    w1_i16: Vec<i16>,
    /// Global input weights `[3][block]` (`i16` at `ORIENTED_Q_SCALE`), stored inline to avoid pointer chasing.
    w1_glob: [i16; 384],
    /// Layer 1 bias (`i32` at `ORIENTED_Q_SCALE`).
    b1: [i32; 128],
    /// Pre-shifted Layer 1 bias `(b1[j] << ORIENTED_Q_SHIFT) + Q_HALF`.
    b1_init: [i32; 128],
    /// Input-pair-major `W2` for `second > 0`: `[pairs][second][2]`.
    w2: Vec<i16>,
    /// Input-quad-major `W2` quantized to `i8` for `second == 16` (`vpdpbusd`): `[quads][16][4]`.
    #[cfg_attr(not(feature = "direct-l2-i8"), allow(dead_code))]
    w2_i8: Vec<i8>,
    /// Per-phase `i8` quantization scale for `w2_i8` (`w_i16 ≈ w_i8 * w2_i8_scale`).
    #[cfg_attr(not(feature = "direct-l2-i8"), allow(dead_code))]
    w2_i8_scale: i32,
    /// Global input weights `[3][second]` for architectures with `globals_to_l2()`.
    w2_glob: [i16; 48],
    /// Layer 2 bias (`i32` at `ORIENTED_Q_SCALE`).
    b2: [i32; 32],
    /// Pre-shifted Layer 2 bias `(b2[j] << ORIENTED_Q_SHIFT) + Q_HALF`.
    b2_init: [i32; 32],
    /// Input-quad-major `W3` quantized to `i8` (`vpdpbusd`): `[quads][third][4]`.
    #[cfg_attr(not(feature = "direct-l2-i8"), allow(dead_code))]
    w3_i8: Vec<i8>,
    /// Per-phase `i8` quantization scale for `w3_i8`.
    #[cfg_attr(not(feature = "direct-l2-i8"), allow(dead_code))]
    w3_i8_scale: i32,
    /// Layer 3 bias (`i32` at `ORIENTED_Q_SCALE`).
    #[cfg_attr(not(feature = "direct-l2-i8"), allow(dead_code))]
    b3: [i32; 64],
    /// Output weights (`i32` at `ORIENTED_OUT_SCALE`, length `output_len()`).
    output: [i32; 80],
    /// Output weights as `i16` for SIMD dot product (`second <= 16`).
    output_i16: [i16; 16],
    /// Output weights permuted into `_mm256_packs_epi32(lo, hi)` lane order `[0..4, 8..12, 4..8, 12..16]`.
    output_i16_pack16: [i16; 16],
    /// Extended output weights as `i16` (up to 80 elements for `W2_32`, `L3_16`, `Pool64`).
    #[cfg_attr(not(feature = "direct-l2-i8"), allow(dead_code))]
    output_i16_ext: [i16; 80],
    /// Extended output weights permuted per 16-element chunk for `_mm256_packs_epi32`.
    #[cfg_attr(not(feature = "direct-l2-i8"), allow(dead_code))]
    output_i16_pack_ext: [i16; 80],
    /// Output bias (`i32` at `ORIENTED_OUT_SCALE`).
    bias: i32,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct OrientedNetwork {
    pub architecture: OrientedArchitecture,
    /// Same direct state table as the linear patterns; never a generated encoder.
    /// Quantized to `i16` at scale `ORIENTED_Q_SCALE` (`[-1024, 1024]`).
    pub embeddings: Vec<[i16; PEN_DIM]>,
    /// One base direction's quantized `i16` weights per phase. Other directions are cyclic shifts.
    /// `W1`, `b1`, `W2`, `b2` use scale `ORIENTED_Q_SCALE`; `output` and `bias` use `ORIENTED_OUT_SCALE`.
    pub heads: Vec<Vec<i16>>,
    /// Pre-packed SIMD layout derived from `heads` at load/construction time.
    #[serde(skip)]
    packed: Vec<PackedHead>,
    /// Optional `i8`-quantized 16-dim direct embeddings (`direct-emb-i8` feature, 16 bytes/state, 2 MiB HugePage).
    #[serde(skip)]
    embeddings_i8: std::sync::Arc<super::HugeSlice<[i8; 16]>>,
}

pub struct OrientedPass {
    pub inputs: [i16; MAX_INPUTS],
    pub pre: [i32; 512],
    pub hidden: [i16; 512],
    pub source: [i16; 256],
    pub pre2: [i32; 128],
    pub hidden2: [i16; 128],
    pub raw: i32,
}

#[derive(Clone)]
struct DirectAccSlot {
    valid: bool,
    bucket: usize,
    indices: [u16; NN_FEATURE_COUNT],
    acc: [[i16; 32]; 4],
}

impl Default for DirectAccSlot {
    fn default() -> Self {
        Self {
            valid: false,
            bucket: usize::MAX,
            indices: [0; NN_FEATURE_COUNT],
            acc: [[0; 32]; 4],
        }
    }
}

/// Per-worker 2-slot (even/odd ply) incremental accumulator cache for legacy `i16` `Direct64` / `Direct128Pw`.
#[derive(Clone, Default)]
pub(crate) struct DirectAccCache {
    slots: [DirectAccSlot; 2],
}

/// Exact lookup of the eight-term first-layer contribution, before bias/SCReLU.
/// Each row stores the base block (`i16` at `ORIENTED_Q_SCALE`) for each relative direction.
pub(super) struct FusedPhase {
    values: Box<[i16]>,
    row_of_state: Arc<[u32]>,
}
impl FusedPhase {
    #[cfg(feature = "tuning")]
    pub(super) fn bytes(&self) -> usize {
        self.values.len() * size_of::<i16>()
    }
    #[cfg(feature = "tuning")]
    pub(super) fn index_bytes(&self) -> usize {
        self.row_of_state.len() * size_of::<u32>()
    }
}

/// Equal eight-value rows within one pattern have identical contributions.
/// This derived index is shared by all phases; learned state tables stay intact.
#[cfg(feature = "tuning")]
pub(super) struct FusionLayout {
    row_of_state: Arc<[u32]>,
    representatives: Vec<(usize, usize)>,
}
#[cfg(feature = "tuning")]
impl FusionLayout {
    pub(super) fn phase_bytes(&self, block: usize) -> usize {
        self.representatives.len() * block * 4 * size_of::<i16>()
    }
    pub(super) fn index_bytes(&self) -> usize {
        self.row_of_state.len() * size_of::<u32>()
    }
}

impl OrientedNetwork {
    /// Quantizes `f32` training weights into an `i16` inference network.
    pub fn from_f32(
        architecture: OrientedArchitecture,
        embeddings: &[[f32; PEN_DIM]],
        heads: &[Vec<f32>],
    ) -> Result<Self, &'static str> {
        let l = architecture.layout();
        let emb_len = NN_WEIGHT_COUNT
            * architecture.emb_dirs()
            * architecture.emb_chunks()
            * architecture.emb_buckets();
        if embeddings.len() != emb_len
            || heads.len() != PHASE_COUNT
            || heads.iter().any(|h| h.len() != l.len)
            || embeddings.iter().flatten().any(|x| !x.is_finite())
            || heads.iter().flatten().any(|x| !x.is_finite())
        {
            return Err("invalid f32 oriented PEN dimensions or weights");
        }
        let scale = ORIENTED_Q_SCALE as f32;
        let q_embeddings: Vec<[i16; PEN_DIM]> = embeddings
            .iter()
            .map(|row| {
                std::array::from_fn(|k| {
                    (row[k].clamp(-1., 1.) * scale).round() as i16
                })
            })
            .collect();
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
        let embeddings_i8 = Self::pack_embeddings_i8(architecture, &q_embeddings);
        let net = Self {
            architecture,
            embeddings: q_embeddings,
            heads: q_heads,
            packed,
            embeddings_i8,
        };
        net.validate()?;
        Ok(net)
    }

    fn pack_embeddings_i8(
        a: OrientedArchitecture,
        embeddings: &[[i16; PEN_DIM]],
    ) -> std::sync::Arc<super::HugeSlice<[i8; 16]>> {
        #[cfg(feature = "direct-emb-i8")]
        {
            if a.is_direct() && a.emb_chunks() >= 2 && a.emb_chunks().is_multiple_of(2) {
                let n = embeddings.len() / 2;
                let mut out = super::HugeSlice::new_filled(n, [0i8; 16]);
                let dst = out.as_mut_slice();
                for i in 0..n {
                    let lo = embeddings[i * 2];
                    let hi = embeddings[i * 2 + 1];
                    let row = &mut dst[i];
                    for k in 0..8 {
                        row[k] = ((i32::from(lo[k]) + 4) >> 3).clamp(-127, 127) as i8;
                        row[8 + k] = ((i32::from(hi[k]) + 4) >> 3).clamp(-127, 127) as i8;
                    }
                }
                return std::sync::Arc::new(out);
            }
        }
        let _ = (a, embeddings);
        std::sync::Arc::new(super::HugeSlice::empty())
    }

    fn pack_heads(a: OrientedArchitecture, heads: &[Vec<i16>]) -> Vec<PackedHead> {
        let l = a.layout();
        let (dirs, w1_dirs, block, second, src_b) =
            (a.directions(), a.w1_dirs(), a.block(), a.second(), a.source_block());
        let pat_inputs = CHANNELS * w1_dirs;
        let chunks = block / 8;
        heads
            .iter()
            .map(|h| {
                let mut w1_i16 = Vec::with_capacity(pat_inputs * block);
                if dirs == 4 && w1_dirs > 0 {
                    for p in 0..NN_PATTERN_COUNT {
                        for d in 0..w1_dirs {
                            for grp in 0..4 {
                                let k0 = d * CHANNELS + p * PEN_DIM + grp * 2;
                                let row0 = &h[k0 * block..][..block];
                                let row1 = &h[(k0 + 1) * block..][..block];
                                for c in 0..chunks {
                                    for j_local in 0..8 {
                                        w1_i16.push(row0[c * 8 + j_local]);
                                        w1_i16.push(row1[c * 8 + j_local]);
                                    }
                                }
                            }
                        }
                    }
                }
                let mut w1_glob = [0i16; 384];
                let glob_slice = &h[pat_inputs * block..l.b1];
                w1_glob[..glob_slice.len()].copy_from_slice(glob_slice);
                let mut b1 = [0i32; 128];
                let mut b1_init = [0i32; 128];
                for ((dst, dst_init), &v) in b1[..block]
                    .iter_mut()
                    .zip(&mut b1_init[..block])
                    .zip(&h[l.b1..][..block])
                {
                    let b = i32::from(v);
                    *dst = b;
                    *dst_init = (b << ORIENTED_Q_SHIFT) + Q_HALF;
                }
                let mut w2 = Vec::new();
                let mut w2_i8 = Vec::new();
                let mut w2_i8_scale = 1i32;
                let mut w2_glob = [0i16; 48];
                let mut b2 = [0i32; 32];
                let mut b2_init = [0i32; 32];
                let mut w3_i8 = Vec::new();
                let mut w3_i8_scale = 1i32;
                let mut b3 = [0i32; 64];
                if second > 0 {
                    let src_inputs = src_b * dirs;
                    let src_pairs = src_inputs / 2;
                    w2.reserve(src_inputs * second);
                    for g in 0..src_pairs {
                        let row0 = &h[l.w2 + (2 * g) * second..][..second];
                        let row1 = &h[l.w2 + (2 * g + 1) * second..][..second];
                        for j in 0..second {
                            w2.push(row0[j]);
                            w2.push(row1[j]);
                        }
                    }
                    if (second == 16 || second == 32) && src_inputs.is_multiple_of(4) {
                        let w2_slice = &h[l.w2..l.w2 + src_inputs * second];
                        let max_abs = w2_slice
                            .iter()
                            .map(|&v| i32::from(v).abs())
                            .max()
                            .unwrap_or(0);
                        w2_i8_scale = ((max_abs + 126) / 127).max(1);
                        let half = w2_i8_scale / 2;
                        w2_i8.reserve(src_inputs * second);
                        for q in 0..(src_inputs / 4) {
                            let r0 = &h[l.w2 + (4 * q) * second..][..second];
                            let r1 = &h[l.w2 + (4 * q + 1) * second..][..second];
                            let r2 = &h[l.w2 + (4 * q + 2) * second..][..second];
                            let r3 = &h[l.w2 + (4 * q + 3) * second..][..second];
                            let quant = |v: i16| -> i8 {
                                let x = i32::from(v);
                                let qv = if x >= 0 {
                                    (x + half) / w2_i8_scale
                                } else {
                                    (x - half) / w2_i8_scale
                                };
                                qv.clamp(-127, 127) as i8
                            };
                            for j in 0..second {
                                w2_i8.push(quant(r0[j]));
                                w2_i8.push(quant(r1[j]));
                                w2_i8.push(quant(r2[j]));
                                w2_i8.push(quant(r3[j]));
                            }
                        }
                    }
                    if a.globals_to_l2() {
                        let glob_slice = &h[l.w2 + src_inputs * second..l.b2];
                        w2_glob[..glob_slice.len()].copy_from_slice(glob_slice);
                    }
                    for ((dst, dst_init), &v) in b2[..second]
                        .iter_mut()
                        .zip(&mut b2_init[..second])
                        .zip(&h[l.b2..][..second])
                    {
                        let b = i32::from(v);
                        *dst = b;
                        *dst_init = (b << ORIENTED_Q_SHIFT) + Q_HALF;
                    }
                }
                let third = a.third();
                if third > 0 {
                    let l3_in = a.l3_inputs();
                    let w3_slice = &h[l.w3..l.w3 + l3_in * third];
                    let max_abs = w3_slice
                        .iter()
                        .map(|&v| i32::from(v).abs())
                        .max()
                        .unwrap_or(0);
                    w3_i8_scale = ((max_abs + 126) / 127).max(1);
                    let half = w3_i8_scale / 2;
                    w3_i8.reserve(l3_in * third);
                    for q in 0..(l3_in / 4) {
                        let r0 = &h[l.w3 + (4 * q) * third..][..third];
                        let r1 = &h[l.w3 + (4 * q + 1) * third..][..third];
                        let r2 = &h[l.w3 + (4 * q + 2) * third..][..third];
                        let r3 = &h[l.w3 + (4 * q + 3) * third..][..third];
                        let quant = |v: i16| -> i8 {
                            let x = i32::from(v);
                            let qv = if x >= 0 {
                                (x + half) / w3_i8_scale
                            } else {
                                (x - half) / w3_i8_scale
                            };
                            qv.clamp(-127, 127) as i8
                        };
                        for j in 0..third {
                            w3_i8.push(quant(r0[j]));
                            w3_i8.push(quant(r1[j]));
                            w3_i8.push(quant(r2[j]));
                            w3_i8.push(quant(r3[j]));
                        }
                    }
                    for (dst, &v) in b3[..third].iter_mut().zip(&h[l.b3..][..third]) {
                        *dst = i32::from(v);
                    }
                }
                let out_n = a.output_len();
                let mut output = [0i32; 80];
                for (dst, &v) in output[..out_n].iter_mut().zip(&h[l.output..][..out_n]) {
                    *dst = i32::from(v);
                }
                let mut output_i16 = [0i16; 16];
                for (dst, &v) in output_i16.iter_mut().zip(&h[l.output..][..out_n.min(16)]) {
                    *dst = v;
                }
                let mut output_i16_pack16 = [0i16; 16];
                output_i16_pack16[0..4].copy_from_slice(&output_i16[0..4]);
                output_i16_pack16[4..8].copy_from_slice(&output_i16[8..12]);
                output_i16_pack16[8..12].copy_from_slice(&output_i16[4..8]);
                output_i16_pack16[12..16].copy_from_slice(&output_i16[12..16]);
                let mut output_i16_ext = [0i16; 80];
                for (dst, &v) in output_i16_ext[..out_n].iter_mut().zip(&h[l.output..][..out_n]) {
                    *dst = v;
                }
                let mut output_i16_pack_ext = [0i16; 80];
                for grp in 0..5 {
                    let off = grp * 16;
                    output_i16_pack_ext[off..off + 4].copy_from_slice(&output_i16_ext[off..off + 4]);
                    output_i16_pack_ext[off + 4..off + 8]
                        .copy_from_slice(&output_i16_ext[off + 8..off + 12]);
                    output_i16_pack_ext[off + 8..off + 12]
                        .copy_from_slice(&output_i16_ext[off + 4..off + 8]);
                    output_i16_pack_ext[off + 12..off + 16]
                        .copy_from_slice(&output_i16_ext[off + 12..off + 16]);
                }
                PackedHead {
                    w1_i16,
                    w1_glob,
                    b1,
                    b1_init,
                    w2,
                    w2_i8,
                    w2_i8_scale,
                    w2_glob,
                    b2,
                    b2_init,
                    w3_i8,
                    w3_i8_scale,
                    b3,
                    output,
                    output_i16,
                    output_i16_pack16,
                    output_i16_ext,
                    output_i16_pack_ext,
                    bias: i32::from(h[l.bias]),
                }
            })
            .collect()
    }

    /// Ensures derived SIMD `packed` heads are populated (e.g., after Serde deserialization).
    pub(crate) fn ensure_packed(&mut self) {
        if self.packed.len() != self.heads.len() {
            self.packed = Self::pack_heads(self.architecture, &self.heads);
        }
        if cfg!(feature = "direct-emb-i8")
            && self.architecture.is_direct()
            && self.architecture.emb_chunks() >= 2
            && self.architecture.emb_chunks().is_multiple_of(2)
            && self.embeddings_i8.is_empty()
        {
            self.embeddings_i8 = Self::pack_embeddings_i8(self.architecture, &self.embeddings);
        }
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        let l = self.architecture.layout();
        let emb_len = NN_WEIGHT_COUNT
            * self.architecture.emb_dirs()
            * self.architecture.emb_chunks()
            * self.architecture.emb_buckets();
        let w2_in = self.architecture.source_block() * self.architecture.directions();
        let w2_limit = if w2_in <= 64 {
            16000
        } else if w2_in <= 128 {
            8192
        } else {
            4096
        };
        if self.embeddings.len() != emb_len
            || self.heads.len() != PHASE_COUNT
            || self.heads.iter().any(|h| h.len() != l.len)
            || self
                .embeddings
                .iter()
                .flatten()
                .any(|&x| i32::from(x).abs() > ORIENTED_Q_SCALE)
            || self
                .heads
                .iter()
                .any(|h| h[..l.b1].iter().any(|&w| i32::from(w).abs() > 4096))
            || self
                .heads
                .iter()
                .any(|h| h[l.w2..l.b2].iter().any(|&w| i32::from(w).abs() > w2_limit))
            || self
                .heads
                .iter()
                .any(|h| h[l.w3..l.b3].iter().any(|&w| i32::from(w).abs() > 16000))
        {
            return Err("invalid oriented PEN dimensions or weights");
        }
        Ok(())
    }

    pub fn forward(&self, features: &Features, globals: [u8; 3]) -> OrientedPass {
        self.forward_impl(features, globals, None, true)
    }

    fn forward_impl(
        &self,
        features: &Features,
        globals: [u8; 3],
        fused: Option<&FusedPhase>,
        grouped: bool,
    ) -> OrientedPass {
        let a = self.architecture;
        let l = a.layout();
        let (directions, block, second) = (a.directions(), a.block(), a.second());
        let head = &self.heads[features.phase];
        let mut pass = OrientedPass {
            inputs: [0; MAX_INPUTS],
            pre: [0; 512],
            hidden: [0; 512],
            source: [0; 256],
            pre2: [0; 128],
            hidden2: [0; 128],
            raw: i32::from(head[l.bias]),
        };
        let nn = features.nn_patterns();
        if a.is_direct() {
            let chunks = a.emb_chunks();
            let emb_dirs = a.emb_dirs();
            let bucket_states = NN_WEIGHT_COUNT * emb_dirs;
            let bucket_off = a.emb_bucket(features.phase) * bucket_states * chunks;
            let emb = &self.embeddings[bucket_off..bucket_off + bucket_states * chunks];
            let glob_base = if a.globals_to_l2() {
                CHANNELS * directions
            } else {
                0
            };
            for (x, g) in pass.inputs[glob_base..][..3].iter_mut().zip(globals) {
                *x = ((i32::from(g) * ORIENTED_Q_SCALE + 63) / 127) as i16;
            }
            if a.is_unshared() {
                let pre = &mut pass.pre[..block];
                for (j, dst) in pre.iter_mut().enumerate() {
                    let mut gsum = 0i32;
                    for k in 0..3 {
                        gsum += i32::from(pass.inputs[k]) * i32::from(head[k * block + j]);
                    }
                    *dst = i32::from(head[l.b1 + j]) + ((gsum + Q_HALF) >> ORIENTED_Q_SHIFT);
                }
                for p in 0..NN_PATTERN_COUNT {
                    for r in 0..4 {
                        let s = (r * NN_WEIGHT_COUNT + nn[p * 4 + r] as usize) * chunks;
                        for c in 0..chunks {
                            for k in 0..PEN_DIM {
                                pre[c * PEN_DIM + k] += i32::from(emb[s + c][k]);
                            }
                        }
                    }
                }
                for (h, &x) in pass.hidden[..block].iter_mut().zip(pre.iter()) {
                    *h = if a.layer1_is_crelu() {
                        x.clamp(0, ORIENTED_Q_SCALE) as i16
                    } else {
                        screlu_i16(x)
                    };
                }
                let n = a.source_block();
                for j in 0..n {
                    pass.source[j] = if a.is_pairwise() {
                        ((i32::from(pass.hidden[j]) * i32::from(pass.hidden[n + j]) + Q_HALF)
                            >> ORIENTED_Q_SHIFT) as i16
                    } else {
                        pass.hidden[j]
                    };
                }
            } else {
                for r in 0..4 {
                    let pre = &mut pass.pre[r * block..][..block];
                    for (j, dst) in pre.iter_mut().enumerate() {
                        if a.globals_to_l2() {
                            *dst = i32::from(head[l.b1 + j]);
                        } else {
                            let mut gsum = 0i32;
                            for k in 0..3 {
                                gsum += i32::from(pass.inputs[k]) * i32::from(head[k * block + j]);
                            }
                            *dst =
                                i32::from(head[l.b1 + j]) + ((gsum + Q_HALF) >> ORIENTED_Q_SHIFT);
                        }
                    }
                    for p in 0..NN_PATTERN_COUNT {
                        let s = nn[p * 4 + r] as usize * chunks;
                        for c in 0..chunks {
                            for k in 0..PEN_DIM {
                                pre[c * PEN_DIM + k] += i32::from(emb[s + c][k]);
                            }
                        }
                    }
                    for (h, &x) in pass.hidden[r * block..][..block].iter_mut().zip(pre.iter()) {
                        *h = if a.layer1_is_crelu() {
                            x.clamp(0, ORIENTED_Q_SCALE) as i16
                        } else {
                            screlu_i16(x)
                        };
                    }
                    let n = a.source_block();
                    if a.is_dual_act() {
                        for (j, &p) in pre.iter().enumerate().take(block) {
                            pass.source[r * n + j] = pass.hidden[r * block + j];
                            pass.source[r * n + block + j] = p.clamp(0, ORIENTED_Q_SCALE) as i16;
                        }
                    } else {
                        for j in 0..n {
                            pass.source[r * n + j] = if a.is_pairwise() {
                                ((i32::from(pass.hidden[r * block + j])
                                    * i32::from(pass.hidden[r * block + n + j])
                                    + Q_HALF)
                                    >> ORIENTED_Q_SHIFT) as i16
                            } else {
                                pass.hidden[r * block + j]
                            };
                        }
                    }
                }
            }
        } else {
            if fused.is_none() {
                for p in 0..NN_PATTERN_COUNT {
                    for r in 0..4 {
                        let input = if directions == 1 {
                            p * PEN_DIM
                        } else {
                            r * CHANNELS + p * PEN_DIM
                        };
                        for (x, &e) in pass.inputs[input..][..PEN_DIM]
                            .iter_mut()
                            .zip(&self.embeddings[nn[p * 4 + r] as usize])
                        {
                            *x += e;
                        }
                    }
                }
            }
            if a == OrientedArchitecture::Pooled32 {
                for x in &mut pass.inputs[..CHANNELS] {
                    *x = (*x).clamp(0, ORIENTED_Q_SCALE as i16);
                }
            }
            for (x, g) in pass.inputs[CHANNELS * directions..].iter_mut().zip(globals) {
                *x = ((i32::from(g) * ORIENTED_Q_SCALE + 63) / 127) as i16;
            }
            for r in 0..directions {
                let pre = &mut pass.pre[r * block..][..block];
                let w1_dirs = a.w1_dirs();
                let pat_inputs = CHANNELS * w1_dirs;
                if grouped && directions == 4 {
                    // Identical order and per-pattern rounding in the fused and direct paths.
                    for d in 0..w1_dirs {
                        for p in 0..NN_PATTERN_COUNT {
                            let state = nn[p * 4 + (r + d) % 4] as usize;
                            if let Some(table) = fused {
                                let start =
                                    table.row_of_state[state] as usize * block * 4 + d * block;
                                add_block(pre, &table.values[start..][..block]);
                            } else {
                                let mut acc = [0i32; 32];
                                for k in 0..PEN_DIM {
                                    let e = i32::from(
                                        pass.inputs[((r + d) % 4) * CHANNELS + p * PEN_DIM + k],
                                    );
                                    let weights = &head
                                        [((d * CHANNELS + p * PEN_DIM + k) * block)..][..block];
                                    for (s, &w) in acc[..block].iter_mut().zip(weights) {
                                        *s += e * i32::from(w);
                                    }
                                }
                                let mut contribution = [0i16; 32];
                                for (c, &s) in contribution[..block].iter_mut().zip(&acc[..block]) {
                                    *c = ((s + Q_HALF) >> ORIENTED_Q_SHIFT)
                                        .clamp(-32767, 32767) as i16;
                                }
                                add_block(pre, &contribution[..block]);
                            }
                        }
                    }
                    if !a.globals_to_l2() {
                        for g in 0..3 {
                            let k = pat_inputs + g;
                            let x = i32::from(pass.inputs[CHANNELS * directions + g]);
                            for (s, &w) in pre.iter_mut().zip(&head[k * block..][..block]) {
                                *s += (x * i32::from(w) + Q_HALF) >> ORIENTED_Q_SHIFT;
                            }
                        }
                    }
                    add_block(pre, &head[l.b1..][..block]);
                } else {
                    let mut acc = [0i64; 32];
                    for k in 0..a.inputs() {
                        let index = if k < pat_inputs {
                            ((k / CHANNELS + r) % directions) * CHANNELS + k % CHANNELS
                        } else {
                            CHANNELS * directions + (k - pat_inputs)
                        };
                        let x = i64::from(pass.inputs[index]);
                        for (s, &w) in acc[..block].iter_mut().zip(&head[k * block..][..block]) {
                            *s += x * i64::from(w);
                        }
                    }
                    for ((p, &s), &b) in pre
                        .iter_mut()
                        .zip(&acc[..block])
                        .zip(&head[l.b1..][..block])
                    {
                        let shifted = ((s + i64::from(Q_HALF)) >> ORIENTED_Q_SHIFT)
                            .clamp(i64::from(i32::MIN / 2), i64::from(i32::MAX / 2))
                            as i32;
                        *p = i32::from(b) + shifted;
                    }
                }
                for (h, &x) in pass.hidden[r * block..][..block].iter_mut().zip(pre.iter()) {
                    *h = if a.layer1_is_crelu() {
                        x.clamp(0, ORIENTED_Q_SCALE) as i16
                    } else {
                        screlu_i16(x)
                    };
                }
                let n = a.source_block();
                if a.is_dual_act() {
                    for (j, &p) in pre.iter().enumerate().take(block) {
                        pass.source[r * n + j] = pass.hidden[r * block + j];
                        pass.source[r * n + block + j] = p.clamp(0, ORIENTED_Q_SCALE) as i16;
                    }
                } else {
                    for j in 0..n {
                        pass.source[r * n + j] = if a.is_pairwise() {
                            ((i32::from(pass.hidden[r * block + j])
                                * i32::from(pass.hidden[r * block + n + j])
                                + Q_HALF)
                                >> ORIENTED_Q_SHIFT) as i16
                        } else {
                            pass.hidden[r * block + j]
                        };
                    }
                }
            }
        }
        if second > 0 {
            let n = a.source_block();
            for r in 0..directions {
                let pre = &mut pass.pre2[r * second..][..second];
                let mut acc = [0i32; 32];
                for k in 0..n * directions {
                    let x = i32::from(pass.source[((k / n + r) % directions) * n + k % n]);
                    for (s, &w) in acc[..second]
                        .iter_mut()
                        .zip(&head[l.w2 + k * second..][..second])
                    {
                        *s += x * i32::from(w);
                    }
                }
                if a.globals_to_l2() {
                    for g in 0..3 {
                        let x = i32::from(pass.inputs[CHANNELS * directions + g]);
                        let row = &head[l.w2 + (n * directions + g) * second..][..second];
                        for (s, &w) in acc[..second].iter_mut().zip(row) {
                            *s += x * i32::from(w);
                        }
                    }
                }
                for ((p, &s), &b) in pre
                    .iter_mut()
                    .zip(&acc[..second])
                    .zip(&head[l.b2..][..second])
                {
                    *p = i32::from(b) + ((s + Q_HALF) >> ORIENTED_Q_SHIFT);
                }
                for (h, &x) in pass.hidden2[r * second..][..second]
                    .iter_mut()
                    .zip(pre.iter())
                {
                    *h = if a.third() > 0 {
                        x.clamp(0, ORIENTED_Q_SCALE) as i16
                    } else {
                        screlu_i16(x)
                    };
                }
            }
        }
        let third = a.third();
        if third > 0 {
            if a.is_l3_pool() {
                let mut pool = [0i16; 32];
                for j in 0..second {
                    let h0 = i32::from(pass.hidden2[j]);
                    let h1 = i32::from(pass.hidden2[second + j]);
                    let h2 = i32::from(pass.hidden2[2 * second + j]);
                    let h3 = i32::from(pass.hidden2[3 * second + j]);
                    pool[j] = ((h0 + h1 + h2 + h3 + 2) >> 2) as i16;
                    pool[second + j] = h0.max(h1).max(h2).max(h3) as i16;
                }
                let mut acc = [0i32; 64];
                for (k, &pv) in pool.iter().enumerate().take(second * 2) {
                    let x = i32::from(pv);
                    for (s, &w) in acc[..third]
                        .iter_mut()
                        .zip(&head[l.w3 + k * third..][..third])
                    {
                        *s += x * i32::from(w);
                    }
                }
                let mut l3_sum = 0i32;
                for j in 0..third {
                    let pre3 = i32::from(head[l.b3 + j]) + ((acc[j] + Q_HALF) >> ORIENTED_Q_SHIFT);
                    l3_sum += i32::from(screlu_i16(pre3)) * i32::from(head[l.output + j]);
                }
                pass.raw += (l3_sum + Q_HALF) >> ORIENTED_Q_SHIFT;
                if a.has_l2_skip() {
                    let sb = a.source_block();
                    for r in 0..directions {
                        let sum: i32 = pass.source[r * sb..][..sb]
                            .iter()
                            .zip(&head[l.output + third..][..sb])
                            .map(|(&h, &w)| i32::from(h) * i32::from(w))
                            .sum();
                        pass.raw += (sum + Q_HALF) >> ORIENTED_Q_SHIFT;
                    }
                }
            } else {
                let sb = a.source_block();
                for r in 0..directions {
                    let mut acc = [0i32; 16];
                    for k in 0..second * directions {
                        let x =
                            i32::from(pass.hidden2[((k / second + r) % directions) * second + k % second]);
                        for (s, &w) in acc[..third]
                            .iter_mut()
                            .zip(&head[l.w3 + k * third..][..third])
                        {
                            *s += x * i32::from(w);
                        }
                    }
                    let mut sum = 0i32;
                    for j in 0..third {
                        let pre3 =
                            i32::from(head[l.b3 + j]) + ((acc[j] + Q_HALF) >> ORIENTED_Q_SHIFT);
                        sum += i32::from(screlu_i16(pre3)) * i32::from(head[l.output + j]);
                    }
                    if a.has_l2_skip() {
                        sum += pass.source[r * sb..][..sb]
                            .iter()
                            .zip(&head[l.output + third..][..sb])
                            .map(|(&h, &w)| i32::from(h) * i32::from(w))
                            .sum::<i32>();
                    }
                    pass.raw += (sum + Q_HALF) >> ORIENTED_Q_SHIFT;
                }
            }
            return pass;
        }
        let (out, n) = if second > 0 {
            (&pass.hidden2[..], second)
        } else if a.is_pairwise() {
            (&pass.source[..], a.source_block())
        } else {
            (&pass.hidden[..], block)
        };
        let skip_n = if a.has_skip() { a.source_block() } else { 0 };
        for r in 0..directions {
            let mut sum: i32 = out[r * n..][..n]
                .iter()
                .zip(&head[l.output..][..n])
                .map(|(&h, &w)| i32::from(h) * i32::from(w))
                .sum();
            if skip_n > 0 {
                sum += pass.source[r * skip_n..][..skip_n]
                    .iter()
                    .zip(&head[l.output + n..][..skip_n])
                    .map(|(&s, &w)| i32::from(s) * i32::from(w))
                    .sum::<i32>();
            }
            // Round per direction before summation: bit-exact C4 invariance.
            pass.raw += (sum + Q_HALF) >> ORIENTED_Q_SHIFT;
        }
        pass
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn evaluate(&self, features: &Features, globals: [u8; 3]) -> i32 {
        if self.packed.len() == PHASE_COUNT && self.architecture.directions() == 4 {
            let nn = features.nn_patterns();
            return self.evaluate_oriented_fast(&nn, features.phase, globals);
        }
        self.forward_impl(features, globals, None, true).raw
    }

    #[inline]
    pub(crate) fn evaluate_nn(
        &self,
        nn_patterns: &[u32; NN_FEATURE_COUNT],
        phase: usize,
        globals: [u8; 3],
    ) -> i32 {
        if self.packed.len() == PHASE_COUNT && self.architecture.directions() == 4 {
            return self.evaluate_oriented_fast(nn_patterns, phase, globals);
        }
        let a = self.architecture;
        let l = a.layout();
        let block = a.block();
        let head = &self.heads[phase];
        let mut inputs = [0i16; MAX_INPUTS];
        for p in 0..NN_PATTERN_COUNT {
            for r in 0..4 {
                let input = p * PEN_DIM;
                for (x, &e) in inputs[input..][..PEN_DIM]
                    .iter_mut()
                    .zip(&self.embeddings[nn_patterns[p * 4 + r] as usize])
                {
                    *x += e;
                }
            }
        }
        if a == OrientedArchitecture::Pooled32 {
            for x in &mut inputs[..CHANNELS] {
                *x = (*x).clamp(0, ORIENTED_Q_SCALE as i16);
            }
        }
        for (x, g) in inputs[CHANNELS..].iter_mut().zip(globals) {
            *x = ((i32::from(g) * ORIENTED_Q_SCALE + 63) / 127) as i16;
        }
        let mut acc = [0i64; 32];
        for k in 0..a.inputs() {
            let x = i64::from(inputs[k]);
            for (s, &w) in acc[..block].iter_mut().zip(&head[k * block..][..block]) {
                *s += x * i64::from(w);
            }
        }
        let mut sum = 0i32;
        for j in 0..block {
            let shifted = ((acc[j] + i64::from(Q_HALF)) >> ORIENTED_Q_SHIFT)
                .clamp(i64::from(i32::MIN / 2), i64::from(i32::MAX / 2)) as i32;
            let h = i32::from(screlu_i16(i32::from(head[l.b1 + j]) + shifted));
            sum += h * i32::from(head[l.output + j]);
        }
        i32::from(head[l.bias]) + ((sum + Q_HALF) >> ORIENTED_Q_SHIFT)
    }

    /// Evaluates `Direct64` or `Direct128Pw` directly from `EvalState::current` with
    /// optional 2-slot incremental accumulator updates (bit-exact with from-scratch).
    /// Single-pass fused Linear + M3 (`Direct128PwB6W2_16`) `both-i8` evaluation:
    /// shares all 56 pattern indices and overlaps linear-table + `emb8` prefetches.
    #[cfg(all(
        feature = "direct-emb-i8",
        feature = "direct-l2-i8",
        feature = "nn-full-14"
    ))]
    #[inline]
    pub(super) fn evaluate_m3_fused_linear(
        &self,
        phase: usize,
        linear_table: &[i16],
        current: &[u16],
        globals: [u8; 3],
    ) -> i32 {
        debug_assert_eq!(self.architecture, OrientedArchitecture::Direct128PwB6W2_16);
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
                16,
                &head.w2_i8,
                head.w2_i8_scale,
                &head.b2,
                &head.output_i16_pack16,
                &head.output_i16,
                head.bias,
            )
    }

    #[inline]
    pub(super) fn evaluate_direct_state(
        &self,
        phase: usize,
        current: &[u16],
        globals: [u8; 3],
        cache: Option<&mut DirectAccCache>,
    ) -> i32 {
        let a = self.architecture;
        debug_assert!(a.is_direct());
        let head = &self.packed[phase];
        let block = a.block();
        let g0 = GLOBAL_Q[usize::from(globals[0].min(127))];
        let g1 = GLOBAL_Q[usize::from(globals[1].min(127))];
        let g2 = GLOBAL_Q[usize::from(globals[2].min(127))];
        #[cfg(all(
            feature = "direct-emb-i8",
            feature = "direct-l2-i8",
            any(feature = "nn-full-14", feature = "nn-cap8-14")
        ))]
        {
            if matches!(
                a,
                OrientedArchitecture::Direct64B6W2_16
                    | OrientedArchitecture::Direct64B60W2_16
                    | OrientedArchitecture::Direct128B6W2_16
                    | OrientedArchitecture::Direct128PwB6W2_16
                    | OrientedArchitecture::Direct64DualG1B6W2_16
                    | OrientedArchitecture::Direct128PwL3_16
                    | OrientedArchitecture::Direct128PwPool64
                    | OrientedArchitecture::Direct128PwW2_32
                    | OrientedArchitecture::Direct256PwB6W2_16
                    | OrientedArchitecture::Direct512PwB6W2_16
                    | OrientedArchitecture::Unshared64PwB6W2_32
                    | OrientedArchitecture::Unshared128PwB6W2_32
                    | OrientedArchitecture::Unshared128PwB3Direct
            ) {
                let bucket = a.emb_bucket(phase);
                let mut base = [0i32; 128];
                for (j, dst) in base.iter_mut().enumerate().take(block) {
                    let gsum = g0 * i32::from(head.w1_glob[j])
                        + g1 * i32::from(head.w1_glob[block + j])
                        + g2 * i32::from(head.w1_glob[2 * block + j]);
                    *dst = head.b1[j] + ((gsum + Q_HALF) >> ORIENTED_Q_SHIFT);
                }
                #[cfg(feature = "nn-cap8-14")]
                let nn_buf = {
                    let mut buf = [0u16; NN_FEATURE_COUNT];
                    for (k, &(lin_p, div, _)) in NN_PATTERN_MAP.iter().enumerate() {
                        for r in 0..4 {
                            let v = current[lin_p * 4 + r];
                            buf[k * 4 + r] = match div {
                                1 => v,
                                9 => v / 9,
                                27 => v / 27,
                                _ => v / div,
                            };
                        }
                    }
                    buf
                };
                #[cfg(feature = "nn-cap8-14")]
                let nn_idx: &[u16] = &nn_buf;
                #[cfg(feature = "nn-full-14")]
                let nn_idx: &[u16] = current;
                if a == OrientedArchitecture::Unshared128PwB3Direct {
                    let stride = NN_WEIGHT_COUNT * 4 * 8;
                    let emb8 = &self.embeddings_i8[bucket * stride..][..stride];
                    return unshared_l1_direct_out_128_pw(
                        emb8,
                        nn_idx,
                        &base,
                        &head.output_i16_ext,
                        head.bias,
                    );
                }
                if matches!(
                    a,
                    OrientedArchitecture::Unshared64PwB6W2_32
                        | OrientedArchitecture::Unshared128PwB6W2_32
                ) {
                    let mut src_u8 = [0u8; 64];
                    let src_block = if a == OrientedArchitecture::Unshared64PwB6W2_32 {
                        let stride = NN_WEIGHT_COUNT * 4 * 4;
                        let emb8 = &self.embeddings_i8[bucket * stride..][..stride];
                        unshared_l1_u8_64_pw(emb8, nn_idx, &base, &mut src_u8);
                        32
                    } else {
                        let stride = NN_WEIGHT_COUNT * 4 * 8;
                        let emb8 = &self.embeddings_i8[bucket * stride..][..stride];
                        unshared_l1_u8_128_pw(emb8, nn_idx, &base, &mut src_u8);
                        64
                    };
                    return unshared_layer2_32_and_out_u8(
                        &src_u8,
                        src_block,
                        &head.w2_i8,
                        head.w2_i8_scale,
                        &head.b2,
                        &head.output_i16_pack_ext,
                        &head.output_i16_ext,
                        head.bias,
                    );
                }
                let mut src_u8 = [0u8; 64 * 7];
                let src_block = match a {
                    OrientedArchitecture::Direct64B6W2_16
                    | OrientedArchitecture::Direct64B60W2_16 => {
                        let emb8 =
                            &self.embeddings_i8[bucket * NN_WEIGHT_COUNT..][..NN_WEIGHT_COUNT];
                        direct_l1_u8_16(emb8, nn_idx, &base[..32].try_into().unwrap(), &mut src_u8);
                        16
                    }
                    OrientedArchitecture::Direct64DualG1B6W2_16 => {
                        let emb8 =
                            &self.embeddings_i8[bucket * NN_WEIGHT_COUNT..][..NN_WEIGHT_COUNT];
                        direct_l1_u8_16_dual(
                            emb8,
                            nn_idx,
                            &base[..32].try_into().unwrap(),
                            &mut src_u8,
                        );
                        32
                    }
                    OrientedArchitecture::Direct128B6W2_16 => {
                        let stride = NN_WEIGHT_COUNT * 2;
                        let emb8 = &self.embeddings_i8[bucket * stride..][..stride];
                        direct_l1_u8_32(emb8, nn_idx, &base[..32].try_into().unwrap(), &mut src_u8);
                        32
                    }
                    OrientedArchitecture::Direct128PwB6W2_16
                    | OrientedArchitecture::Direct128PwL3_16
                    | OrientedArchitecture::Direct128PwPool64
                    | OrientedArchitecture::Direct128PwW2_32 => {
                        let stride = NN_WEIGHT_COUNT * 2;
                        let emb8 = &self.embeddings_i8[bucket * stride..][..stride];
                        direct_l1_u8_32_pw(
                            emb8,
                            nn_idx,
                            &base[..32].try_into().unwrap(),
                            &mut src_u8,
                        );
                        16
                    }
                    OrientedArchitecture::Direct256PwB6W2_16 => {
                        let stride = NN_WEIGHT_COUNT * 4;
                        let emb8 = &self.embeddings_i8[bucket * stride..][..stride];
                        direct_l1_u8_64_pw(emb8, nn_idx, &base, &mut src_u8);
                        32
                    }
                    OrientedArchitecture::Direct512PwB6W2_16 => {
                        let stride = NN_WEIGHT_COUNT * 8;
                        let emb8 = &self.embeddings_i8[bucket * stride..][..stride];
                        direct_l1_u8_128_pw(emb8, nn_idx, &base, &mut src_u8);
                        64
                    }
                    _ => unreachable!(),
                };
                return match a {
                    OrientedArchitecture::Direct128PwL3_16 => layer2_l3_and_out_16_u8(
                        &src_u8,
                        &head.w2_i8,
                        head.w2_i8_scale,
                        &head.b2,
                        &head.w3_i8,
                        head.w3_i8_scale,
                        &head.b3,
                        &head.output_i16_pack_ext,
                        &head.output_i16_ext,
                        head.bias,
                    ),
                    OrientedArchitecture::Direct128PwPool64 => layer2_pool64_and_out_u8(
                        &src_u8,
                        &head.w2_i8,
                        head.w2_i8_scale,
                        &head.b2,
                        &head.w3_i8,
                        head.w3_i8_scale,
                        &head.b3,
                        &head.output_i16_pack_ext,
                        &head.output_i16_ext,
                        head.bias,
                    ),
                    OrientedArchitecture::Direct128PwW2_32 => layer2_and_out_32_u8(
                        &src_u8,
                        &head.w2_i8,
                        head.w2_i8_scale,
                        &head.b2,
                        &head.output_i16_pack_ext,
                        &head.output_i16_ext,
                        head.bias,
                    ),
                    _ => layer2_and_out_16_u8(
                        &src_u8,
                        src_block,
                        &head.w2_i8,
                        head.w2_i8_scale,
                        &head.b2,
                        &head.output_i16_pack16,
                        &head.output_i16,
                        head.bias,
                    ),
                };
            }
        }
        let mut nn_raw = [0u16; NN_FEATURE_COUNT];
        for (k, &(lin_p, div, _)) in NN_PATTERN_MAP.iter().enumerate() {
            for r in 0..4 {
                let v = current[lin_p * 4 + r];
                nn_raw[k * 4 + r] = match div {
                    1 => v,
                    9 => v / 9,
                    27 => v / 27,
                    729 => v / 729,
                    _ => v / div,
                };
            }
        }
        let chunks = a.emb_chunks();
        let bucket = a.emb_bucket(phase);
        if matches!(
            a,
            OrientedArchitecture::Direct256PwB6W2_16
                | OrientedArchitecture::Direct512PwB6W2_16
                | OrientedArchitecture::Unshared64PwB6W2_32
                | OrientedArchitecture::Unshared128PwB6W2_32
                | OrientedArchitecture::Unshared128PwB3Direct
        ) {
            let bucket_stride = NN_WEIGHT_COUNT * a.emb_dirs() * chunks;
            let emb = &self.embeddings[bucket * bucket_stride..][..bucket_stride];
            let mut base = [0i32; 128];
            for (j, dst) in base.iter_mut().enumerate().take(block) {
                let gsum = g0 * i32::from(head.w1_glob[j])
                    + g1 * i32::from(head.w1_glob[block + j])
                    + g2 * i32::from(head.w1_glob[2 * block + j]);
                *dst = head.b1[j] + ((gsum + Q_HALF) >> ORIENTED_Q_SHIFT);
            }
            return eval_direct_wide_i16(a, emb, &self.heads[phase], &nn_raw, &base);
        }
        let bucket_stride = NN_WEIGHT_COUNT * chunks;
        let emb = &self.embeddings[bucket * bucket_stride..][..bucket_stride];
        if a == OrientedArchitecture::Direct32DualB6W2_16 {
            let mut src = [0i16; 16 * 7];
            direct_l1_fused_8_dual(emb, &nn_raw, &head.b1, &mut src);
            let mut l2_init = [0i32; 16];
            for (j, dst) in l2_init.iter_mut().enumerate() {
                *dst = head.b2_init[j]
                    + g0 * i32::from(head.w2_glob[j])
                    + g1 * i32::from(head.w2_glob[16 + j])
                    + g2 * i32::from(head.w2_glob[32 + j]);
            }
            return layer2_and_out_16(
                &src,
                16,
                &head.w2,
                &l2_init,
                &head.output_i16_pack16,
                &head.output_i16,
                head.bias,
            );
        }
        if a == OrientedArchitecture::Direct64DualB6W2_16 {
            let mut src = [0i16; 32 * 7];
            #[cfg(feature = "direct-emb-i8")]
            {
                let emb8 = &self.embeddings_i8[bucket * NN_WEIGHT_COUNT..][..NN_WEIGHT_COUNT];
                direct_l1_fused_16_dual_i8(emb8, &nn_raw, &head.b1, &mut src);
            }
            #[cfg(not(feature = "direct-emb-i8"))]
            {
                direct_l1_fused_16_dual(emb, &nn_raw, &head.b1, &mut src);
            }
            #[cfg(feature = "direct-l2-i8")]
            {
                let mut l2_base = [0i32; 16];
                for (j, dst) in l2_base.iter_mut().enumerate() {
                    let gsum = g0 * i32::from(head.w2_glob[j])
                        + g1 * i32::from(head.w2_glob[16 + j])
                        + g2 * i32::from(head.w2_glob[32 + j]);
                    *dst = head.b2[j] + ((gsum + Q_HALF) >> ORIENTED_Q_SHIFT);
                }
                return layer2_and_out_16_i8(
                    &src,
                    32,
                    &head.w2_i8,
                    head.w2_i8_scale,
                    &l2_base,
                    &head.output_i16_pack16,
                    &head.output_i16,
                    head.bias,
                );
            }
            #[cfg(not(feature = "direct-l2-i8"))]
            {
                let mut l2_init = [0i32; 16];
                for (j, dst) in l2_init.iter_mut().enumerate() {
                    *dst = head.b2_init[j]
                        + g0 * i32::from(head.w2_glob[j])
                        + g1 * i32::from(head.w2_glob[16 + j])
                        + g2 * i32::from(head.w2_glob[32 + j]);
                }
                return layer2_and_out_16(
                    &src,
                    32,
                    &head.w2,
                    &l2_init,
                    &head.output_i16_pack16,
                    &head.output_i16,
                    head.bias,
                );
            }
        }
        let mut base = [0i32; 32];
        for (j, dst) in base.iter_mut().enumerate().take(block) {
            let gsum = g0 * i32::from(head.w1_glob[j])
                + g1 * i32::from(head.w1_glob[block + j])
                + g2 * i32::from(head.w1_glob[2 * block + j]);
            *dst = head.b1[j] + ((gsum + Q_HALF) >> ORIENTED_Q_SHIFT);
        }
        if a == OrientedArchitecture::Direct64B6W2_16
            || a == OrientedArchitecture::Direct64B60W2_16
        {
            let mut src = [0i16; 16 * 7];
            #[cfg(feature = "direct-emb-i8")]
            {
                let emb8 = &self.embeddings_i8[bucket * NN_WEIGHT_COUNT..][..NN_WEIGHT_COUNT];
                direct_l1_fused_16_i8(emb8, &nn_raw, &base, &mut src);
            }
            #[cfg(not(feature = "direct-emb-i8"))]
            {
                direct_l1_fused_16(emb, &nn_raw, &base, &mut src);
            }
            #[cfg(feature = "direct-l2-i8")]
            {
                return layer2_and_out_16_i8(
                    &src,
                    16,
                    &head.w2_i8,
                    head.w2_i8_scale,
                    &head.b2,
                    &head.output_i16_pack16,
                    &head.output_i16,
                    head.bias,
                );
            }
            #[cfg(not(feature = "direct-l2-i8"))]
            {
                return layer2_and_out_16(
                    &src,
                    16,
                    &head.w2,
                    &head.b2_init,
                    &head.output_i16_pack16,
                    &head.output_i16,
                    head.bias,
                );
            }
        }
        if a == OrientedArchitecture::Direct64DualG1B6W2_16 {
            let mut src = [0i16; 32 * 7];
            #[cfg(feature = "direct-emb-i8")]
            {
                let emb8 = &self.embeddings_i8[bucket * NN_WEIGHT_COUNT..][..NN_WEIGHT_COUNT];
                direct_l1_fused_16_dual_i8(emb8, &nn_raw, &base, &mut src);
            }
            #[cfg(not(feature = "direct-emb-i8"))]
            {
                direct_l1_fused_16_dual(emb, &nn_raw, &base, &mut src);
            }
            #[cfg(feature = "direct-l2-i8")]
            {
                return layer2_and_out_16_i8(
                    &src,
                    32,
                    &head.w2_i8,
                    head.w2_i8_scale,
                    &head.b2,
                    &head.output_i16_pack16,
                    &head.output_i16,
                    head.bias,
                );
            }
            #[cfg(not(feature = "direct-l2-i8"))]
            {
                return layer2_and_out_16(
                    &src,
                    32,
                    &head.w2,
                    &head.b2_init,
                    &head.output_i16_pack16,
                    &head.output_i16,
                    head.bias,
                );
            }
        }
        let mut local_acc = [[0i16; 32]; 4];
        let acc: &[[i16; 32]; 4] = if let Some(cache) = cache
            && a.emb_chunks() == 4
            && !matches!(
                a,
                OrientedArchitecture::Direct128B6W2_16
                    | OrientedArchitecture::Direct128PwB6W2_16
                    | OrientedArchitecture::Direct128PwL3_16
                    | OrientedArchitecture::Direct128PwPool64
                    | OrientedArchitecture::Direct128PwW2_32
            )
        {
            let slot = &mut cache.slots[phase & 1];
            let changed = if slot.valid && slot.bucket == bucket {
                (0..NN_FEATURE_COUNT)
                    .filter(|&i| nn_raw[i] != slot.indices[i])
                    .count()
            } else {
                NN_FEATURE_COUNT
            };
            if changed <= 20 {
                update_direct_acc(emb, chunks, &mut slot.indices, &nn_raw, &mut slot.acc);
            } else {
                refresh_direct_acc(emb, chunks, &nn_raw, &mut slot.acc);
                slot.indices.copy_from_slice(&nn_raw);
                slot.bucket = bucket;
                slot.valid = true;
            }
            &slot.acc
        } else {
            refresh_direct_acc(emb, chunks, &nn_raw, &mut local_acc);
            &local_acc
        };
        let mut src = [0i16; 32 * 7];
        finish_direct_layer1(acc, &base, block, a.is_pairwise(), a.layer1_is_crelu(), &mut src);
        let src_b = a.source_block();
        if a.third() > 0 || a.second() == 32 {
            eval_l2_l3_i16(a, &self.heads[phase], &src, src_b)
        } else if a.second() == 16 {
            layer2_and_out_16(
                &src,
                src_b,
                &head.w2,
                &head.b2_init,
                &head.output_i16_pack16,
                &head.output_i16,
                head.bias,
            )
        } else {
            layer2_and_out(&src, src_b, &head.w2, &head.b2, &head.output, head.bias, a.has_skip())
        }
    }

    #[inline]
    fn evaluate_oriented_fast(
        &self,
        patterns: &[u32; NN_FEATURE_COUNT],
        phase: usize,
        globals: [u8; 3],
    ) -> i32 {
        let a = self.architecture;
        let head = &self.packed[phase];
        let block = a.block();
        let g0 = GLOBAL_Q[usize::from(globals[0].min(127))];
        let g1 = GLOBAL_Q[usize::from(globals[1].min(127))];
        let g2 = GLOBAL_Q[usize::from(globals[2].min(127))];
        if a == OrientedArchitecture::LocalDual32W2_16 {
            let mut src = [0i16; 16 * 7];
            layer1_i16_8_dual::<DUAL32_PREFETCH_DIST>(
                &self.embeddings,
                patterns,
                &head.w1_i16,
                &head.b1_init,
                &mut src,
            );
            let mut l2_init = [0i32; 16];
            for (j, dst) in l2_init.iter_mut().enumerate() {
                *dst = head.b2_init[j]
                    + g0 * i32::from(head.w2_glob[j])
                    + g1 * i32::from(head.w2_glob[16 + j])
                    + g2 * i32::from(head.w2_glob[32 + j]);
            }
            return layer2_and_out_16(
                &src,
                16,
                &head.w2,
                &l2_init,
                &head.output_i16_pack16,
                &head.output_i16,
                head.bias,
            );
        }
        let mut init = [0i32; 128];
        for (j, dst) in init.iter_mut().enumerate().take(block) {
            let gsum = g0 * i32::from(head.w1_glob[j])
                + g1 * i32::from(head.w1_glob[block + j])
                + g2 * i32::from(head.w1_glob[2 * block + j]);
            *dst = head.b1_init[j] + gsum;
        }
        match a {
            OrientedArchitecture::Oriented32 => {
                let mut init16 = [0i32; 16];
                init16.copy_from_slice(&init[..16]);
                let hidden = layer1_i16_8(&self.embeddings, patterns, &head.w1_i16, &init16);
                let mut raw = head.bias;
                for r in 0..4 {
                    let mut sum = 0i32;
                    for j in 0..8 {
                        sum += i32::from(hidden[r * 8 + j]) * head.output[j];
                    }
                    raw += (sum + Q_HALF) >> ORIENTED_Q_SHIFT;
                }
                raw
            }
            OrientedArchitecture::Oriented64 | OrientedArchitecture::Oriented64Skip => {
                let mut init16 = [0i32; 16];
                init16.copy_from_slice(&init[..16]);
                let mut src = [0i16; 16 * 7];
                layer1_i16_16::<4>(
                    &self.embeddings,
                    patterns,
                    &head.w1_i16,
                    &init16,
                    &mut src,
                    false,
                    false,
                );
                layer2_and_out(
                    &src,
                    16,
                    &head.w2,
                    &head.b2,
                    &head.output,
                    head.bias,
                    a.has_skip(),
                )
            }
            OrientedArchitecture::Oriented64W2_8 => {
                let mut init16 = [0i32; 16];
                init16.copy_from_slice(&init[..16]);
                let mut src = [0i16; 16 * 7];
                layer1_i16_16::<4>(
                    &self.embeddings,
                    patterns,
                    &head.w1_i16,
                    &init16,
                    &mut src,
                    false,
                    false,
                );
                layer2_and_out_8(
                    &src,
                    16,
                    &head.w2,
                    &head.b2_init,
                    &head.output_i16,
                    head.bias,
                )
            }
            OrientedArchitecture::Oriented128 => {
                let mut src = [0i16; 32 * 7];
                layer1_i16_32::<4>(
                    &self.embeddings,
                    patterns,
                    &head.w1_i16,
                    &init,
                    &mut src,
                );
                layer2_and_out(&src, 32, &head.w2, &head.b2, &head.output, head.bias, false)
            }
            OrientedArchitecture::Oriented128W2_8 => {
                let mut src = [0i16; 32 * 7];
                layer1_i16_32::<4>(
                    &self.embeddings,
                    patterns,
                    &head.w1_i16,
                    &init,
                    &mut src,
                );
                layer2_and_out_8(
                    &src,
                    32,
                    &head.w2,
                    &head.b2_init,
                    &head.output_i16,
                    head.bias,
                )
            }
            OrientedArchitecture::LocalOriented64W2_8 => {
                let mut init16 = [0i32; 16];
                init16.copy_from_slice(&init[..16]);
                let mut src = [0i16; 16 * 7];
                layer1_i16_16::<1>(
                    &self.embeddings,
                    patterns,
                    &head.w1_i16,
                    &init16,
                    &mut src,
                    false,
                    false,
                );
                layer2_and_out_8(
                    &src,
                    16,
                    &head.w2,
                    &head.b2_init,
                    &head.output_i16,
                    head.bias,
                )
            }
            OrientedArchitecture::LocalOriented64W2_16 => {
                let mut init16 = [0i32; 16];
                init16.copy_from_slice(&init[..16]);
                let mut src = [0i16; 16 * 7];
                layer1_i16_16::<1>(
                    &self.embeddings,
                    patterns,
                    &head.w1_i16,
                    &init16,
                    &mut src,
                    false,
                    false,
                );
                layer2_and_out_16(
                    &src,
                    16,
                    &head.w2,
                    &head.b2_init,
                    &head.output_i16_pack16,
                    &head.output_i16,
                    head.bias,
                )
            }
            OrientedArchitecture::LocalOriented128W2_8 => {
                let mut src = [0i16; 32 * 7];
                layer1_i16_32::<1>(
                    &self.embeddings,
                    patterns,
                    &head.w1_i16,
                    &init,
                    &mut src,
                );
                layer2_and_out_8(
                    &src,
                    32,
                    &head.w2,
                    &head.b2_init,
                    &head.output_i16,
                    head.bias,
                )
            }
            OrientedArchitecture::LocalOriented64 => {
                let mut init16 = [0i32; 16];
                init16.copy_from_slice(&init[..16]);
                let mut src = [0i16; 16 * 7];
                layer1_i16_16::<1>(
                    &self.embeddings,
                    patterns,
                    &head.w1_i16,
                    &init16,
                    &mut src,
                    false,
                    false,
                );
                layer2_and_out(&src, 16, &head.w2, &head.b2, &head.output, head.bias, false)
            }
            OrientedArchitecture::LocalPairwise64 => {
                let mut init16 = [0i32; 16];
                init16.copy_from_slice(&init[..16]);
                let mut src = [0i16; 8 * 7];
                layer1_i16_16::<1>(
                    &self.embeddings,
                    patterns,
                    &head.w1_i16,
                    &init16,
                    &mut src,
                    true,
                    true,
                );
                layer2_and_out(&src, 8, &head.w2, &head.b2, &head.output, head.bias, false)
            }
            OrientedArchitecture::Pairwise64 | OrientedArchitecture::Pairwise64Skip => {
                let mut init16 = [0i32; 16];
                init16.copy_from_slice(&init[..16]);
                let mut src = [0i16; 8 * 7];
                layer1_i16_16::<4>(
                    &self.embeddings,
                    patterns,
                    &head.w1_i16,
                    &init16,
                    &mut src,
                    true,
                    a.layer1_is_crelu(),
                );
                layer2_and_out(
                    &src,
                    8,
                    &head.w2,
                    &head.b2,
                    &head.output,
                    head.bias,
                    a.has_skip(),
                )
            }
            OrientedArchitecture::Direct64
            | OrientedArchitecture::Direct128Pw
            | OrientedArchitecture::Direct64B6W2_16
            | OrientedArchitecture::Direct64B60W2_16
            | OrientedArchitecture::Direct32DualB6W2_16
            | OrientedArchitecture::Direct64DualB6W2_16
            | OrientedArchitecture::Direct128B6W2_16
            | OrientedArchitecture::Direct128PwB6W2_16
            | OrientedArchitecture::Direct64DualG1B6W2_16
            | OrientedArchitecture::Direct128PwL3_16
            | OrientedArchitecture::Direct128PwPool64
            | OrientedArchitecture::Direct128PwW2_32 => {
                if a == OrientedArchitecture::Direct32DualB6W2_16
                    || a == OrientedArchitecture::Direct64DualB6W2_16
                {
                    let mut nn_raw = [0u16; NN_FEATURE_COUNT];
                    for p in 0..NN_PATTERN_COUNT {
                        let off = NN_OFFSETS[p] as u32;
                        for r in 0..4 {
                            nn_raw[p * 4 + r] = (patterns[p * 4 + r] - off) as u16;
                        }
                    }
                    let chunks = a.emb_chunks();
                    let bucket_stride = NN_WEIGHT_COUNT * chunks;
                    let emb =
                        &self.embeddings[a.emb_bucket(phase) * bucket_stride..][..bucket_stride];
                    let mut l2_init = [0i32; 16];
                    for (j, dst) in l2_init.iter_mut().enumerate() {
                        *dst = head.b2_init[j]
                            + g0 * i32::from(head.w2_glob[j])
                            + g1 * i32::from(head.w2_glob[16 + j])
                            + g2 * i32::from(head.w2_glob[32 + j]);
                    }
                    if a == OrientedArchitecture::Direct32DualB6W2_16 {
                        let mut src = [0i16; 16 * 7];
                        direct_l1_fused_8_dual(emb, &nn_raw, &head.b1, &mut src);
                        return layer2_and_out_16(
                            &src,
                            16,
                            &head.w2,
                            &l2_init,
                            &head.output_i16_pack16,
                            &head.output_i16,
                            head.bias,
                        );
                    } else {
                        let mut src = [0i16; 32 * 7];
                        direct_l1_fused_16_dual(emb, &nn_raw, &head.b1, &mut src);
                        return layer2_and_out_16(
                            &src,
                            32,
                            &head.w2,
                            &l2_init,
                            &head.output_i16_pack16,
                            &head.output_i16,
                            head.bias,
                        );
                    }
                }
                let mut base = [0i32; 32];
                for (j, dst) in base.iter_mut().enumerate().take(block) {
                    *dst = init[j] >> ORIENTED_Q_SHIFT;
                }
                let chunks = a.emb_chunks();
                let bucket_stride = NN_WEIGHT_COUNT * chunks;
                let emb = &self.embeddings[a.emb_bucket(phase) * bucket_stride..][..bucket_stride];
                if a == OrientedArchitecture::Direct64DualG1B6W2_16 {
                    let mut nn_raw = [0u16; NN_FEATURE_COUNT];
                    for p in 0..NN_PATTERN_COUNT {
                        let off = NN_OFFSETS[p] as u32;
                        for r in 0..4 {
                            nn_raw[p * 4 + r] = (patterns[p * 4 + r] - off) as u16;
                        }
                    }
                    let mut src = [0i16; 32 * 7];
                    direct_l1_fused_16_dual(emb, &nn_raw, &base, &mut src);
                    return layer2_and_out_16(
                        &src,
                        32,
                        &head.w2,
                        &head.b2_init,
                        &head.output_i16_pack16,
                        &head.output_i16,
                        head.bias,
                    );
                }
                let mut acc = [[0i16; 32]; 4];
                refresh_direct_patterns(emb, chunks, patterns, &mut acc);
                let mut src = [0i16; 32 * 7];
                finish_direct_layer1(&acc, &base, block, a.is_pairwise(), a.layer1_is_crelu(), &mut src);
                let src_b = a.source_block();
                if a.third() > 0 || a.second() == 32 {
                    eval_l2_l3_i16(a, &self.heads[phase], &src, src_b)
                } else if a.second() == 16 {
                    layer2_and_out_16(
                        &src,
                        src_b,
                        &head.w2,
                        &head.b2_init,
                        &head.output_i16_pack16,
                        &head.output_i16,
                        head.bias,
                    )
                } else {
                    layer2_and_out(&src, src_b, &head.w2, &head.b2, &head.output, head.bias, a.has_skip())
                }
            }
            OrientedArchitecture::Direct256PwB6W2_16
            | OrientedArchitecture::Direct512PwB6W2_16
            | OrientedArchitecture::Unshared64PwB6W2_32
            | OrientedArchitecture::Unshared128PwB6W2_32
            | OrientedArchitecture::Unshared128PwB3Direct => {
                let mut base = [0i32; 128];
                for (j, dst) in base.iter_mut().enumerate().take(block) {
                    *dst = init[j] >> ORIENTED_Q_SHIFT;
                }
                let mut nn_raw = [0u16; NN_FEATURE_COUNT];
                for p in 0..NN_PATTERN_COUNT {
                    let off = NN_OFFSETS[p] as u32;
                    for r in 0..4 {
                        nn_raw[p * 4 + r] = (patterns[p * 4 + r] - off) as u16;
                    }
                }
                let bucket_stride = NN_WEIGHT_COUNT * a.emb_dirs() * a.emb_chunks();
                let emb = &self.embeddings[a.emb_bucket(phase) * bucket_stride..][..bucket_stride];
                eval_direct_wide_i16(a, emb, &self.heads[phase], &nn_raw, &base)
            }
            _ => unreachable!(),
        }
    }
    pub(super) fn evaluate_fused(
        &self,
        features: &Features,
        globals: [u8; 3],
        table: &FusedPhase,
    ) -> i32 {
        self.forward_impl(features, globals, Some(table), true).raw
    }

    #[cfg(feature = "tuning")]
    pub(super) fn fusion_layout(&self) -> FusionLayout {
        use std::collections::HashMap;
        let mut row_of_state = vec![0; NN_WEIGHT_COUNT];
        let mut representatives = Vec::new();
        let mut offset = 0;
        for (p, size) in super::nn_table_sizes().into_iter().enumerate() {
            // Identical embeddings in different patterns can have different W1.
            let mut rows = HashMap::new();
            for (state, row) in row_of_state.iter_mut().enumerate().skip(offset).take(size) {
                let key = self.embeddings[state];
                *row = *rows.entry(key).or_insert_with(|| {
                    let index = representatives.len() as u32;
                    representatives.push((p, state));
                    index
                });
            }
            offset += size;
        }
        FusionLayout {
            row_of_state: row_of_state.into(),
            representatives,
        }
    }

    #[cfg(feature = "tuning")]
    pub(super) fn fuse_phase(&self, phase: usize, layout: &FusionLayout) -> FusedPhase {
        assert_eq!(self.architecture.w1_dirs(), 4);
        let block = self.architecture.block();
        let head = &self.heads[phase];
        let mut values = vec![0i16; layout.representatives.len() * block * 4];
        for (index, &(p, state)) in layout.representatives.iter().enumerate() {
            for d in 0..4 {
                let start = index * block * 4 + d * block;
                let row = &mut values[start..][..block];
                let mut acc = [0i32; 16];
                for k in 0..PEN_DIM {
                    let e = i32::from(self.embeddings[state][k]);
                    let weights = &head[((d * CHANNELS + p * PEN_DIM + k) * block)..][..block];
                    for (s, &w) in acc[..block].iter_mut().zip(weights) {
                        *s += e * i32::from(w);
                    }
                }
                for (c, &s) in row.iter_mut().zip(&acc[..block]) {
                    *c = ((s + Q_HALF) >> ORIENTED_Q_SHIFT).clamp(-32767, 32767) as i16;
                }
            }
        }
        FusedPhase {
            values: values.into_boxed_slice(),
            row_of_state: layout.row_of_state.clone(),
        }
    }
    pub(crate) fn write(&self, mut out: impl Write) -> io::Result<()> {
        self.validate().map_err(io::Error::other)?;
        out.write_all(b"OPN2")?;
        out.write_all(&[self.architecture as u8])?;
        for &x in self
            .embeddings
            .iter()
            .flatten()
            .chain(self.heads.iter().flatten())
        {
            out.write_all(&x.to_le_bytes())?;
        }
        Ok(())
    }
    pub(crate) fn read(mut input: impl Read) -> io::Result<Self> {
        let mut tag = [0; 5];
        input.read_exact(&mut tag)?;
        if &tag[..4] == b"OPN1" {
            return Err(io::Error::other(
                "unsupported legacy f32 OPN1 network; re-export as quantized i16 OPN2",
            ));
        }
        if &tag[..4] != b"OPN2" {
            return Err(io::Error::other("missing OPN2 network"));
        }
        let architecture = match tag[4] {
            0 => OrientedArchitecture::Pooled32,
            1 => OrientedArchitecture::PooledRaw32,
            2 => OrientedArchitecture::Oriented32,
            3 => OrientedArchitecture::Oriented64,
            4 => OrientedArchitecture::Pairwise64,
            5 => OrientedArchitecture::Pairwise64Skip,
            6 => OrientedArchitecture::Direct64,
            7 => OrientedArchitecture::Direct128Pw,
            8 => OrientedArchitecture::LocalOriented64,
            9 => OrientedArchitecture::LocalPairwise64,
            10 => OrientedArchitecture::Oriented64Skip,
            11 => OrientedArchitecture::Oriented64W2_8,
            12 => OrientedArchitecture::Oriented128,
            13 => OrientedArchitecture::Oriented128W2_8,
            14 => OrientedArchitecture::LocalOriented64W2_8,
            15 => OrientedArchitecture::LocalOriented64W2_16,
            16 => OrientedArchitecture::LocalOriented128W2_8,
            17 => OrientedArchitecture::LocalDual32W2_16,
            18 => OrientedArchitecture::Direct64B6W2_16,
            19 => OrientedArchitecture::Direct64B60W2_16,
            20 => OrientedArchitecture::Direct32DualB6W2_16,
            21 => OrientedArchitecture::Direct64DualB6W2_16,
            22 => OrientedArchitecture::Direct128B6W2_16,
            23 => OrientedArchitecture::Direct128PwB6W2_16,
            24 => OrientedArchitecture::Direct64DualG1B6W2_16,
            25 => OrientedArchitecture::Direct128PwL3_16,
            26 => OrientedArchitecture::Direct128PwPool64,
            27 => OrientedArchitecture::Direct128PwW2_32,
            28 => OrientedArchitecture::Direct256PwB6W2_16,
            29 => OrientedArchitecture::Direct512PwB6W2_16,
            30 => OrientedArchitecture::Unshared64PwB6W2_32,
            31 => OrientedArchitecture::Unshared128PwB6W2_32,
            32 => OrientedArchitecture::Unshared128PwB3Direct,
            _ => return Err(io::Error::other("unknown OPN2 architecture")),
        };
        let mut read = || {
            let mut b = [0; 2];
            input.read_exact(&mut b)?;
            Ok::<_, io::Error>(i16::from_le_bytes(b))
        };
        let mut embeddings = vec![
            [0i16; PEN_DIM];
            NN_WEIGHT_COUNT
                * architecture.emb_dirs()
                * architecture.emb_chunks()
                * architecture.emb_buckets()
        ];
        for x in embeddings.iter_mut().flatten() {
            *x = read()?;
        }
        let mut heads = vec![vec![0i16; architecture.layout().len]; PHASE_COUNT];
        for x in heads.iter_mut().flatten() {
            *x = read()?;
        }
        let packed = Self::pack_heads(architecture, &heads);
        let embeddings_i8 = Self::pack_embeddings_i8(architecture, &embeddings);
        let network = Self {
            architecture,
            embeddings,
            heads,
            packed,
            embeddings_i8,
        };
        network.validate().map_err(io::Error::other)?;
        Ok(network)
    }
}

/// Computes `acc + dpbusd(u8_vec, i8_vec)`, using explicit `vpdpbusd` when AVX-VNNI is available.
#[cfg(all(target_feature = "avx2", feature = "direct-l2-i8"))]
#[inline(always)]
unsafe fn dpbusd_acc_u8_i8(
    acc: std::arch::x86_64::__m256i,
    u: std::arch::x86_64::__m256i,
    i: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    #[cfg(target_feature = "avxvnni")]
    {
        unsafe { _mm256_dpbusd_avx_epi32(acc, u, i) }
    }
    #[cfg(not(target_feature = "avxvnni"))]
    {
        unsafe {
            let prod16 = _mm256_maddubs_epi16(u, i);
            let ones = _mm256_set1_epi16(1);
            _mm256_add_epi32(acc, _mm256_madd_epi16(prod16, ones))
        }
    }
}

/// Computes `acc + madd_epi16(x, w)`, using explicit `vpdpwssd` when AVX-VNNI is available.
#[cfg(target_feature = "avx2")]
#[inline(always)]
unsafe fn madd_acc_i16(
    acc: std::arch::x86_64::__m256i,
    x: std::arch::x86_64::__m256i,
    w: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    #[cfg(target_feature = "avxvnni")]
    {
        unsafe { _mm256_dpwssd_avx_epi32(acc, x, w) }
    }
    #[cfg(not(target_feature = "avxvnni"))]
    {
        unsafe { _mm256_add_epi32(acc, _mm256_madd_epi16(x, w)) }
    }
}

/// Prefetch lookahead distance (in patterns) for `layer1_i16_8_dual`.
const DUAL32_PREFETCH_DIST: usize = 2;

/// Copy-less 1-dir Layer 1 (`block == 8`) emitting `[SqrCReLU(8) || CReLU(8)] = 16`
/// per direction (`LocalDual32W2_16`), using 4 AVX2 accumulators and a single 256-bit store per direction.
#[cfg(target_feature = "avx2")]
#[inline]
fn layer1_i16_8_dual<const PREFETCH_DIST: usize>(
    embeddings: &[[i16; PEN_DIM]],
    patterns: &[u32; NN_FEATURE_COUNT],
    w1: &[i16],
    b1_init: &[i32],
    src_out: &mut [i16],
) {
    use std::arch::x86_64::*;
    assert!(embeddings.len() >= NN_WEIGHT_COUNT);
    // SAFETY: AVX2 is enabled at compile time; `patterns` indices are `< NN_WEIGHT_COUNT <= embeddings.len()`,
    // `w1` has `NN_PATTERN_COUNT * 4 * 16` elements, and `src_out` has `16 * 7` elements.
    unsafe {
        let base = _mm256_loadu_si256(b1_init.as_ptr().cast());
        let (mut a0, mut a1, mut a2, mut a3) = (base, base, base, base);
        let mut wp = w1.as_ptr();
        let emb_ptr = embeddings.as_ptr();
        for pf in 0..NN_PATTERN_COUNT.min(PREFETCH_DIST) {
            for r in 0..4 {
                _mm_prefetch::<_MM_HINT_T0>(emb_ptr.add(patterns[pf * 4 + r] as usize).cast());
            }
        }
        for p in 0..NN_PATTERN_COUNT {
            if p + PREFETCH_DIST < NN_PATTERN_COUNT {
                let pf = p + PREFETCH_DIST;
                for r in 0..4 {
                    _mm_prefetch::<_MM_HINT_T0>(emb_ptr.add(patterns[pf * 4 + r] as usize).cast());
                }
            }
            let p0 = emb_ptr.add(patterns[p * 4] as usize).cast::<i32>();
            let p1 = emb_ptr.add(patterns[p * 4 + 1] as usize).cast::<i32>();
            let p2 = emb_ptr.add(patterns[p * 4 + 2] as usize).cast::<i32>();
            let p3 = emb_ptr.add(patterns[p * 4 + 3] as usize).cast::<i32>();
            for g in 0..4 {
                let wv = _mm256_loadu_si256(wp.cast());
                wp = wp.add(16);
                let x0 = _mm256_set1_epi32(p0.add(g).read_unaligned());
                let x1 = _mm256_set1_epi32(p1.add(g).read_unaligned());
                let x2 = _mm256_set1_epi32(p2.add(g).read_unaligned());
                let x3 = _mm256_set1_epi32(p3.add(g).read_unaligned());
                a0 = madd_acc_i16(a0, x0, wv);
                a1 = madd_acc_i16(a1, x1, wv);
                a2 = madd_acc_i16(a2, x2, wv);
                a3 = madd_acc_i16(a3, x3, wv);
            }
        }
        let zero = _mm256_setzero_si256();
        let q_scale_16 = _mm256_set1_epi16(ORIENTED_Q_SCALE as i16);
        let dst = src_out.as_mut_ptr();
        for (r, a) in [a0, a1, a2, a3].into_iter().enumerate() {
            let pre = _mm256_srai_epi32(a, ORIENTED_Q_SHIFT);
            let dup = _mm256_permute4x64_epi64(_mm256_packs_epi32(pre, pre), 0b11_01_10_00);
            let c_both = _mm256_min_epi16(_mm256_max_epi16(dup, zero), q_scale_16);
            let c128 = _mm256_castsi256_si128(c_both);
            let sq128 = _mm_mulhrs_epi16(_mm_slli_epi16(c128, 3), _mm_slli_epi16(c128, 2));
            let out256 = _mm256_inserti128_si256::<0>(c_both, sq128);
            _mm256_storeu_si256(dst.add(r * 16).cast(), out256);
            if r < 3 {
                _mm256_storeu_si256(dst.add((r + 4) * 16).cast(), out256);
            }
        }
    }
}

#[cfg(not(target_feature = "avx2"))]
#[inline]
fn layer1_i16_8_dual<const PREFETCH_DIST: usize>(
    embeddings: &[[i16; PEN_DIM]],
    patterns: &[u32; NN_FEATURE_COUNT],
    w1: &[i16],
    b1_init: &[i32],
    src_out: &mut [i16],
) {
    let init: [i32; 8] = std::array::from_fn(|j| b1_init[j]);
    let mut acc = [init; 4];
    let mut wp = 0;
    for p in 0..NN_PATTERN_COUNT {
        let e: [[i16; PEN_DIM]; 4] =
            std::array::from_fn(|r| embeddings[patterns[p * 4 + r] as usize]);
        for grp in 0..4 {
            let w = &w1[wp..wp + 16];
            wp += 16;
            for r in 0..4 {
                let x0 = i32::from(e[r][grp * 2]);
                let x1 = i32::from(e[r][grp * 2 + 1]);
                for j in 0..8 {
                    acc[r][j] += x0 * i32::from(w[2 * j]) + x1 * i32::from(w[2 * j + 1]);
                }
            }
        }
    }
    for r in 0..4 {
        for j in 0..8 {
            let pre = acc[r][j] >> ORIENTED_Q_SHIFT;
            let sq = screlu_i16(pre);
            let cr = pre.clamp(0, ORIENTED_Q_SCALE) as i16;
            src_out[r * 16 + j] = sq;
            src_out[r * 16 + 8 + j] = cr;
            if r < 3 {
                src_out[(r + 4) * 16 + j] = sq;
                src_out[(r + 4) * 16 + 8 + j] = cr;
            }
        }
    }
}

/// Copy-less Layer 1 + SCReLU for all 4 directions (`block == 8`, `Oriented32`)
/// using full `i16 × i16` (`_mm256_madd_epi16`, auto-fused to `vpdpwssd` on AVX-VNNI).
#[cfg(target_feature = "avx2")]
#[inline]
fn layer1_i16_8(
    embeddings: &[[i16; PEN_DIM]],
    patterns: &[u32; NN_FEATURE_COUNT],
    w1: &[i16],
    init: &[i32; 16],
) -> [i16; 32] {
    use std::arch::x86_64::*;
    // SAFETY: AVX2 is enabled at compile time; all indices stay within fixed bounds.
    unsafe {
        let base = _mm256_loadu_si256(init.as_ptr().cast());
        let (mut a0, mut a1, mut a2, mut a3) = (base, base, base, base);
        let mut wp = w1.as_ptr();
        for p in 0..NN_PATTERN_COUNT {
            let e: [&[i16; PEN_DIM]; 4] = [
                &embeddings[patterns[p * 4] as usize],
                &embeddings[patterns[p * 4 + 1] as usize],
                &embeddings[patterns[p * 4 + 2] as usize],
                &embeddings[patterns[p * 4 + 3] as usize],
            ];
            for d in 0..4 {
                let p0 = e[d].as_ptr().cast::<i32>();
                let p1 = e[(1 + d) & 3].as_ptr().cast::<i32>();
                let p2 = e[(2 + d) & 3].as_ptr().cast::<i32>();
                let p3 = e[(3 + d) & 3].as_ptr().cast::<i32>();
                for g in 0..4 {
                    let wv = _mm256_loadu_si256(wp.cast());
                    wp = wp.add(16);
                    let x0 = _mm256_set1_epi32(p0.add(g).read_unaligned());
                    let x1 = _mm256_set1_epi32(p1.add(g).read_unaligned());
                    let x2 = _mm256_set1_epi32(p2.add(g).read_unaligned());
                    let x3 = _mm256_set1_epi32(p3.add(g).read_unaligned());
                    a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(x0, wv));
                    a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(x1, wv));
                    a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(x2, wv));
                    a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(x3, wv));
                }
            }
        }
        let zero = _mm256_setzero_si256();
        let q_scale = _mm256_set1_epi32(ORIENTED_Q_SCALE);
        let q_half = _mm256_set1_epi32(Q_HALF);
        let mut out = [0i16; 32];
        for (r, a) in [a0, a1, a2, a3].into_iter().enumerate() {
            let pre = _mm256_srai_epi32(a, ORIENTED_Q_SHIFT);
            let c = _mm256_min_epi32(_mm256_max_epi32(pre, zero), q_scale);
            let h = _mm256_srai_epi32(
                _mm256_add_epi32(_mm256_mullo_epi32(c, c), q_half),
                ORIENTED_Q_SHIFT,
            );
            let mut tmp = [0i32; 8];
            _mm256_storeu_si256(tmp.as_mut_ptr().cast(), h);
            for j in 0..8 {
                out[r * 8 + j] = tmp[j] as i16;
            }
        }
        out
    }
}

#[cfg(not(target_feature = "avx2"))]
#[inline]
fn layer1_i16_8(
    embeddings: &[[i16; PEN_DIM]],
    patterns: &[u32; NN_FEATURE_COUNT],
    w1: &[i16],
    init: &[i32; 16],
) -> [i16; 32] {
    let mut acc = [[0i32; 8]; 4];
    for row in &mut acc {
        row.copy_from_slice(&init[..8]);
    }
    let mut wp = 0;
    for p in 0..NN_PATTERN_COUNT {
        let e: [[i16; PEN_DIM]; 4] =
            std::array::from_fn(|r| embeddings[patterns[p * 4 + r] as usize]);
        for d in 0..4 {
            for grp in 0..4 {
                let w = &w1[wp..wp + 16];
                wp += 16;
                for r in 0..4 {
                    let x0 = i32::from(e[(r + d) & 3][grp * 2]);
                    let x1 = i32::from(e[(r + d) & 3][grp * 2 + 1]);
                    for j in 0..8 {
                        acc[r][j] += x0 * i32::from(w[2 * j]) + x1 * i32::from(w[2 * j + 1]);
                    }
                }
            }
        }
    }
    let mut out = [0i16; 32];
    for r in 0..4 {
        for j in 0..8 {
            out[r * 8 + j] = screlu_i16(acc[r][j] >> ORIENTED_Q_SHIFT);
        }
    }
    out
}

/// Copy-less Layer 1 + activation (+ optional Pairwise64 product) for all 4 directions (`block == 16`),
/// using full `i16 × i16` (`_mm256_madd_epi16`, auto-fused to `vpdpwssd` on AVX-VNNI).
#[cfg(target_feature = "avx2")]
#[inline]
fn layer1_i16_16<const W1_DIRS: usize>(
    embeddings: &[[i16; PEN_DIM]],
    patterns: &[u32; NN_FEATURE_COUNT],
    w1: &[i16],
    init: &[i32; 16],
    src_out: &mut [i16],
    pairwise: bool,
    crelu: bool,
) {
    use std::arch::x86_64::*;
    // SAFETY: AVX2 is enabled at compile time; all indices stay within fixed bounds.
    unsafe {
        let b_lo = _mm256_loadu_si256(init.as_ptr().cast());
        let b_hi = _mm256_loadu_si256(init.as_ptr().add(8).cast());
        let (mut a0_lo, mut a0_hi) = (b_lo, b_hi);
        let (mut a1_lo, mut a1_hi) = (b_lo, b_hi);
        let (mut a2_lo, mut a2_hi) = (b_lo, b_hi);
        let (mut a3_lo, mut a3_hi) = (b_lo, b_hi);
        let mut wp = w1.as_ptr();
        assert!(embeddings.len() >= NN_WEIGHT_COUNT);
        let emb_ptr = embeddings.as_ptr();
        // Prefetch the first 2 patterns (8 cache lines) while setting up accumulators.
        for pf in 0..NN_PATTERN_COUNT.min(2) {
            for r in 0..4 {
                _mm_prefetch::<_MM_HINT_T0>(emb_ptr.add(patterns[pf * 4 + r] as usize).cast());
            }
        }
        for p in 0..NN_PATTERN_COUNT {
            if p + 2 < NN_PATTERN_COUNT {
                let pf = p + 2;
                for r in 0..4 {
                    _mm_prefetch::<_MM_HINT_T0>(emb_ptr.add(patterns[pf * 4 + r] as usize).cast());
                }
            }
            let i0 = patterns[p * 4] as usize;
            let i1 = patterns[p * 4 + 1] as usize;
            let i2 = patterns[p * 4 + 2] as usize;
            let i3 = patterns[p * 4 + 3] as usize;
            debug_assert!(i0 < embeddings.len() && i1 < embeddings.len() && i2 < embeddings.len() && i3 < embeddings.len());
            let e: [*const [i16; PEN_DIM]; 4] = [
                emb_ptr.add(i0),
                emb_ptr.add(i1),
                emb_ptr.add(i2),
                emb_ptr.add(i3),
            ];
            for d in 0..W1_DIRS {
                let p0 = e[d].cast::<i32>();
                let p1 = e[(1 + d) & 3].cast::<i32>();
                let p2 = e[(2 + d) & 3].cast::<i32>();
                let p3 = e[(3 + d) & 3].cast::<i32>();
                for g in 0..4 {
                    let w_lo = _mm256_loadu_si256(wp.cast());
                    let w_hi = _mm256_loadu_si256(wp.add(16).cast());
                    wp = wp.add(32);
                    let x0 = _mm256_set1_epi32(p0.add(g).read_unaligned());
                    let x1 = _mm256_set1_epi32(p1.add(g).read_unaligned());
                    let x2 = _mm256_set1_epi32(p2.add(g).read_unaligned());
                    let x3 = _mm256_set1_epi32(p3.add(g).read_unaligned());
                    a0_lo = madd_acc_i16(a0_lo, x0, w_lo);
                    a0_hi = madd_acc_i16(a0_hi, x0, w_hi);
                    a1_lo = madd_acc_i16(a1_lo, x1, w_lo);
                    a1_hi = madd_acc_i16(a1_hi, x1, w_hi);
                    a2_lo = madd_acc_i16(a2_lo, x2, w_lo);
                    a2_hi = madd_acc_i16(a2_hi, x2, w_hi);
                    a3_lo = madd_acc_i16(a3_lo, x3, w_lo);
                    a3_hi = madd_acc_i16(a3_hi, x3, w_hi);
                }
            }
        }
        let zero = _mm256_setzero_si256();
        let q_scale_16 = _mm256_set1_epi16(ORIENTED_Q_SCALE as i16);
        let dst = src_out.as_mut_ptr();
        let dirs = [(a0_lo, a0_hi), (a1_lo, a1_hi), (a2_lo, a2_hi), (a3_lo, a3_hi)];
        for (r, (lo, hi)) in dirs.into_iter().enumerate() {
            let pre_lo = _mm256_srai_epi32(lo, ORIENTED_Q_SHIFT);
            let pre_hi = _mm256_srai_epi32(hi, ORIENTED_Q_SHIFT);
            let p = _mm256_permute4x64_epi64(_mm256_packs_epi32(pre_lo, pre_hi), 0b11_01_10_00);
            let c = _mm256_min_epi16(_mm256_max_epi16(p, zero), q_scale_16);
            let h = if crelu {
                c
            } else {
                _mm256_mulhrs_epi16(_mm256_slli_epi16(c, 3), _mm256_slli_epi16(c, 2))
            };
            if pairwise {
                let h_lo = _mm256_castsi256_si128(h);
                let h_hi = _mm256_extracti128_si256(h, 1);
                let prod = _mm_mulhrs_epi16(_mm_slli_epi16(h_lo, 3), _mm_slli_epi16(h_hi, 2));
                _mm_storeu_si128(dst.add(r * 8).cast(), prod);
                if r < 3 {
                    _mm_storeu_si128(dst.add((r + 4) * 8).cast(), prod);
                }
            } else {
                _mm256_storeu_si256(dst.add(r * 16).cast(), h);
                if r < 3 {
                    _mm256_storeu_si256(dst.add((r + 4) * 16).cast(), h);
                }
            }
        }
    }
}

#[cfg(not(target_feature = "avx2"))]
#[inline]
fn layer1_i16_16<const W1_DIRS: usize>(
    embeddings: &[[i16; PEN_DIM]],
    patterns: &[u32; NN_FEATURE_COUNT],
    w1: &[i16],
    init: &[i32; 16],
    src_out: &mut [i16],
    pairwise: bool,
    crelu: bool,
) {
    let mut acc = [*init; 4];
    let mut wp = 0;
    for p in 0..NN_PATTERN_COUNT {
        let e: [[i16; PEN_DIM]; 4] =
            std::array::from_fn(|r| embeddings[patterns[p * 4 + r] as usize]);
        for d in 0..W1_DIRS {
            for grp in 0..4 {
                let w_lo = &w1[wp..wp + 16];
                let w_hi = &w1[wp + 16..wp + 32];
                wp += 32;
                for r in 0..4 {
                    let x0 = i32::from(e[(r + d) & 3][grp * 2]);
                    let x1 = i32::from(e[(r + d) & 3][grp * 2 + 1]);
                    for j in 0..8 {
                        acc[r][j] += x0 * i32::from(w_lo[2 * j]) + x1 * i32::from(w_lo[2 * j + 1]);
                        acc[r][8 + j] +=
                            x0 * i32::from(w_hi[2 * j]) + x1 * i32::from(w_hi[2 * j + 1]);
                    }
                }
            }
        }
    }
    for r in 0..4 {
        let mut h = [0i16; 16];
        for j in 0..16 {
            let pre = acc[r][j] >> ORIENTED_Q_SHIFT;
            h[j] = if crelu {
                pre.clamp(0, ORIENTED_Q_SCALE) as i16
            } else {
                screlu_i16(pre)
            };
        }
        if pairwise {
            for j in 0..8 {
                let v = ((i32::from(h[j]) * i32::from(h[8 + j]) + Q_HALF) >> ORIENTED_Q_SHIFT)
                    as i16;
                src_out[r * 8 + j] = v;
                if r < 3 {
                    src_out[(r + 4) * 8 + j] = v;
                }
            }
        } else {
            for j in 0..16 {
                src_out[r * 16 + j] = h[j];
                if r < 3 {
                    src_out[(r + 4) * 16 + j] = h[j];
                }
            }
        }
    }
}

/// Fused direct 16-dim L1 accumulator + SqrCReLU (`Direct64B6W2_16` / `Direct64B60W2_16`),
/// with `p + 2` prefetching and zero intermediate stack arrays.
#[cfg(all(target_feature = "avx2", not(feature = "direct-emb-i8")))]
#[inline]
fn direct_l1_fused_16(
    emb: &[[i16; PEN_DIM]],
    nn_raw: &[u16; NN_FEATURE_COUNT],
    base: &[i32; 32],
    src_out: &mut [i16],
) {
    use std::arch::x86_64::*;
    assert!(emb.len() >= NN_WEIGHT_COUNT * 2);
    // SAFETY: AVX2 enabled; `(NN_OFFSETS[p] + nn_raw[p * 4 + r]) * 2 + 1 < emb.len()`.
    unsafe {
        let ptr = emb.as_ptr();
        let mut a0 = _mm256_setzero_si256();
        let mut a1 = _mm256_setzero_si256();
        let mut a2 = _mm256_setzero_si256();
        let mut a3 = _mm256_setzero_si256();
        for pf in 0..NN_PATTERN_COUNT.min(2) {
            let off = NN_OFFSETS[pf];
            for r in 0..4 {
                _mm_prefetch::<_MM_HINT_T0>(
                    ptr.add((off + usize::from(nn_raw[pf * 4 + r])) * 2).cast(),
                );
            }
        }
        for p in 0..NN_PATTERN_COUNT {
            if p + 2 < NN_PATTERN_COUNT {
                let pf = p + 2;
                let off_pf = NN_OFFSETS[pf];
                for r in 0..4 {
                    _mm_prefetch::<_MM_HINT_T0>(
                        ptr.add((off_pf + usize::from(nn_raw[pf * 4 + r])) * 2)
                            .cast(),
                    );
                }
            }
            let off = NN_OFFSETS[p];
            let p0 = ptr.add((off + usize::from(nn_raw[p * 4])) * 2);
            let p1 = ptr.add((off + usize::from(nn_raw[p * 4 + 1])) * 2);
            let p2 = ptr.add((off + usize::from(nn_raw[p * 4 + 2])) * 2);
            let p3 = ptr.add((off + usize::from(nn_raw[p * 4 + 3])) * 2);
            a0 = _mm256_add_epi16(a0, _mm256_loadu_si256(p0.cast()));
            a1 = _mm256_add_epi16(a1, _mm256_loadu_si256(p1.cast()));
            a2 = _mm256_add_epi16(a2, _mm256_loadu_si256(p2.cast()));
            a3 = _mm256_add_epi16(a3, _mm256_loadu_si256(p3.cast()));
        }
        let b_lo = _mm256_loadu_si256(base.as_ptr().cast());
        let b_hi = _mm256_loadu_si256(base.as_ptr().add(8).cast());
        let zero = _mm256_setzero_si256();
        let q_scale_16 = _mm256_set1_epi16(ORIENTED_Q_SCALE as i16);
        let dst = src_out.as_mut_ptr();
        for (r, a) in [a0, a1, a2, a3].into_iter().enumerate() {
            let pre_lo = _mm256_add_epi32(b_lo, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a)));
            let pre_hi =
                _mm256_add_epi32(b_hi, _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(a)));
            let p = _mm256_permute4x64_epi64(_mm256_packs_epi32(pre_lo, pre_hi), 0b11_01_10_00);
            let c = _mm256_min_epi16(_mm256_max_epi16(p, zero), q_scale_16);
            let sq = _mm256_mulhrs_epi16(_mm256_slli_epi16(c, 3), _mm256_slli_epi16(c, 2));
            _mm256_storeu_si256(dst.add(r * 16).cast(), sq);
            if r < 3 {
                _mm256_storeu_si256(dst.add((r + 4) * 16).cast(), sq);
            }
        }
    }
}

#[cfg(all(not(target_feature = "avx2"), not(feature = "direct-emb-i8")))]
#[inline]
fn direct_l1_fused_16(
    emb: &[[i16; PEN_DIM]],
    nn_raw: &[u16; NN_FEATURE_COUNT],
    base: &[i32; 32],
    src_out: &mut [i16],
) {
    let mut acc = [[0i16; 16]; 4];
    for p in 0..NN_PATTERN_COUNT {
        let off = NN_OFFSETS[p];
        for r in 0..4 {
            let s = (off + usize::from(nn_raw[p * 4 + r])) * 2;
            for c in 0..2 {
                for k in 0..8 {
                    acc[r][c * 8 + k] = acc[r][c * 8 + k].wrapping_add(emb[s + c][k]);
                }
            }
        }
    }
    for r in 0..4 {
        for j in 0..16 {
            let v = screlu_i16(base[j] + i32::from(acc[r][j]));
            src_out[r * 16 + j] = v;
            if r < 3 {
                src_out[(r + 4) * 16 + j] = v;
            }
        }
    }
}

/// Fused direct 16-dim `i8` embedding accumulator + SqrCReLU (`direct-emb-i8`).
#[cfg(all(target_feature = "avx2", feature = "direct-emb-i8"))]
#[cfg_attr(
    all(
        feature = "direct-l2-i8",
        any(feature = "nn-full-14", feature = "nn-cap8-14")
    ),
    allow(dead_code)
)]
#[inline]
fn direct_l1_fused_16_i8(
    emb8: &[[i8; 16]],
    nn_raw: &[u16; NN_FEATURE_COUNT],
    base: &[i32; 32],
    src_out: &mut [i16],
) {
    use std::arch::x86_64::*;
    assert!(emb8.len() >= NN_WEIGHT_COUNT);
    unsafe {
        let ptr = emb8.as_ptr();
        let mut a0 = _mm256_setzero_si256();
        let mut a1 = _mm256_setzero_si256();
        let mut a2 = _mm256_setzero_si256();
        let mut a3 = _mm256_setzero_si256();
        for pf in 0..NN_PATTERN_COUNT.min(2) {
            let off = NN_OFFSETS[pf];
            for r in 0..4 {
                _mm_prefetch::<_MM_HINT_T0>(ptr.add(off + usize::from(nn_raw[pf * 4 + r])).cast());
            }
        }
        for p in 0..NN_PATTERN_COUNT {
            if p + 2 < NN_PATTERN_COUNT {
                let pf = p + 2;
                let off_pf = NN_OFFSETS[pf];
                for r in 0..4 {
                    _mm_prefetch::<_MM_HINT_T0>(
                        ptr.add(off_pf + usize::from(nn_raw[pf * 4 + r])).cast(),
                    );
                }
            }
            let off = NN_OFFSETS[p];
            let p0 = ptr.add(off + usize::from(nn_raw[p * 4]));
            let p1 = ptr.add(off + usize::from(nn_raw[p * 4 + 1]));
            let p2 = ptr.add(off + usize::from(nn_raw[p * 4 + 2]));
            let p3 = ptr.add(off + usize::from(nn_raw[p * 4 + 3]));
            a0 = _mm256_add_epi16(a0, _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.cast())));
            a1 = _mm256_add_epi16(a1, _mm256_cvtepi8_epi16(_mm_loadu_si128(p1.cast())));
            a2 = _mm256_add_epi16(a2, _mm256_cvtepi8_epi16(_mm_loadu_si128(p2.cast())));
            a3 = _mm256_add_epi16(a3, _mm256_cvtepi8_epi16(_mm_loadu_si128(p3.cast())));
        }
        let b_lo = _mm256_loadu_si256(base.as_ptr().cast());
        let b_hi = _mm256_loadu_si256(base.as_ptr().add(8).cast());
        let zero = _mm256_setzero_si256();
        let q_scale_16 = _mm256_set1_epi16(ORIENTED_Q_SCALE as i16);
        let dst = src_out.as_mut_ptr();
        for (r, a_raw) in [a0, a1, a2, a3].into_iter().enumerate() {
            let a = _mm256_slli_epi16(a_raw, 3);
            let pre_lo = _mm256_add_epi32(b_lo, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a)));
            let pre_hi =
                _mm256_add_epi32(b_hi, _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(a)));
            let p = _mm256_permute4x64_epi64(_mm256_packs_epi32(pre_lo, pre_hi), 0b11_01_10_00);
            let c = _mm256_min_epi16(_mm256_max_epi16(p, zero), q_scale_16);
            let sq = _mm256_mulhrs_epi16(_mm256_slli_epi16(c, 3), _mm256_slli_epi16(c, 2));
            _mm256_storeu_si256(dst.add(r * 16).cast(), sq);
            if r < 3 {
                _mm256_storeu_si256(dst.add((r + 4) * 16).cast(), sq);
            }
        }
    }
}

#[cfg(all(not(target_feature = "avx2"), feature = "direct-emb-i8"))]
#[cfg_attr(
    all(
        feature = "direct-l2-i8",
        any(feature = "nn-full-14", feature = "nn-cap8-14")
    ),
    allow(dead_code)
)]
#[inline]
fn direct_l1_fused_16_i8(
    emb8: &[[i8; 16]],
    nn_raw: &[u16; NN_FEATURE_COUNT],
    base: &[i32; 32],
    src_out: &mut [i16],
) {
    let mut acc = [[0i16; 16]; 4];
    for p in 0..NN_PATTERN_COUNT {
        let off = NN_OFFSETS[p];
        for r in 0..4 {
            let row = &emb8[off + usize::from(nn_raw[p * 4 + r])];
            for k in 0..16 {
                acc[r][k] = acc[r][k].wrapping_add(i16::from(row[k]));
            }
        }
    }
    for r in 0..4 {
        for j in 0..16 {
            let v = screlu_i16(base[j] + (i32::from(acc[r][j]) << 3));
            src_out[r * 16 + j] = v;
            if r < 3 {
                src_out[(r + 4) * 16 + j] = v;
            }
        }
    }
}

/// Fused direct 16-dim `i8` embedding accumulator + Dual `[SqrCReLU(16) || CReLU(16)]` (`direct-emb-i8`).
#[cfg(all(target_feature = "avx2", feature = "direct-emb-i8"))]
#[inline]
fn direct_l1_fused_16_dual_i8(
    emb8: &[[i8; 16]],
    nn_raw: &[u16; NN_FEATURE_COUNT],
    b1: &[i32],
    src_out: &mut [i16],
) {
    use std::arch::x86_64::*;
    assert!(emb8.len() >= NN_WEIGHT_COUNT);
    unsafe {
        let ptr = emb8.as_ptr();
        let mut a0 = _mm256_setzero_si256();
        let mut a1 = _mm256_setzero_si256();
        let mut a2 = _mm256_setzero_si256();
        let mut a3 = _mm256_setzero_si256();
        for pf in 0..NN_PATTERN_COUNT.min(2) {
            let off = NN_OFFSETS[pf];
            for r in 0..4 {
                _mm_prefetch::<_MM_HINT_T0>(ptr.add(off + usize::from(nn_raw[pf * 4 + r])).cast());
            }
        }
        for p in 0..NN_PATTERN_COUNT {
            if p + 2 < NN_PATTERN_COUNT {
                let pf = p + 2;
                let off_pf = NN_OFFSETS[pf];
                for r in 0..4 {
                    _mm_prefetch::<_MM_HINT_T0>(
                        ptr.add(off_pf + usize::from(nn_raw[pf * 4 + r])).cast(),
                    );
                }
            }
            let off = NN_OFFSETS[p];
            let p0 = ptr.add(off + usize::from(nn_raw[p * 4]));
            let p1 = ptr.add(off + usize::from(nn_raw[p * 4 + 1]));
            let p2 = ptr.add(off + usize::from(nn_raw[p * 4 + 2]));
            let p3 = ptr.add(off + usize::from(nn_raw[p * 4 + 3]));
            a0 = _mm256_add_epi16(a0, _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.cast())));
            a1 = _mm256_add_epi16(a1, _mm256_cvtepi8_epi16(_mm_loadu_si128(p1.cast())));
            a2 = _mm256_add_epi16(a2, _mm256_cvtepi8_epi16(_mm_loadu_si128(p2.cast())));
            a3 = _mm256_add_epi16(a3, _mm256_cvtepi8_epi16(_mm_loadu_si128(p3.cast())));
        }
        let b_lo = _mm256_loadu_si256(b1.as_ptr().cast());
        let b_hi = _mm256_loadu_si256(b1.as_ptr().add(8).cast());
        let zero = _mm256_setzero_si256();
        let q_scale_16 = _mm256_set1_epi16(ORIENTED_Q_SCALE as i16);
        let dst = src_out.as_mut_ptr();
        for (r, a_raw) in [a0, a1, a2, a3].into_iter().enumerate() {
            let a = _mm256_slli_epi16(a_raw, 3);
            let pre_lo = _mm256_add_epi32(b_lo, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a)));
            let pre_hi =
                _mm256_add_epi32(b_hi, _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(a)));
            let p = _mm256_permute4x64_epi64(_mm256_packs_epi32(pre_lo, pre_hi), 0b11_01_10_00);
            let c = _mm256_min_epi16(_mm256_max_epi16(p, zero), q_scale_16);
            let sq = _mm256_mulhrs_epi16(_mm256_slli_epi16(c, 3), _mm256_slli_epi16(c, 2));
            _mm256_storeu_si256(dst.add(r * 32).cast(), sq);
            _mm256_storeu_si256(dst.add(r * 32 + 16).cast(), c);
            if r < 3 {
                _mm256_storeu_si256(dst.add((r + 4) * 32).cast(), sq);
                _mm256_storeu_si256(dst.add((r + 4) * 32 + 16).cast(), c);
            }
        }
    }
}

#[cfg(all(not(target_feature = "avx2"), feature = "direct-emb-i8"))]
#[inline]
fn direct_l1_fused_16_dual_i8(
    emb8: &[[i8; 16]],
    nn_raw: &[u16; NN_FEATURE_COUNT],
    b1: &[i32],
    src_out: &mut [i16],
) {
    let mut acc = [[0i16; 16]; 4];
    for p in 0..NN_PATTERN_COUNT {
        let off = NN_OFFSETS[p];
        for r in 0..4 {
            let row = &emb8[off + usize::from(nn_raw[p * 4 + r])];
            for k in 0..16 {
                acc[r][k] = acc[r][k].wrapping_add(i16::from(row[k]));
            }
        }
    }
    for r in 0..4 {
        for j in 0..16 {
            let pre = b1[j] + (i32::from(acc[r][j]) << 3);
            let sq = screlu_i16(pre);
            let cr = pre.clamp(0, ORIENTED_Q_SCALE) as i16;
            src_out[r * 32 + j] = sq;
            src_out[r * 32 + 16 + j] = cr;
            if r < 3 {
                src_out[(r + 4) * 32 + j] = sq;
                src_out[(r + 4) * 32 + 16 + j] = cr;
            }
        }
    }
}

/// Computes Layer 2 (`second == 16`) using `u8 (src: 0..=127) × i8 (w2)` (`vpdpbusd`, 4 inputs/inst)
/// + SCReLU + Output layer for all 4 directions.
#[cfg(all(target_feature = "avx2", feature = "direct-l2-i8"))]
#[inline]
#[allow(clippy::too_many_arguments)]
fn layer2_and_out_16_i8(
    src: &[i16],
    src_block: usize,
    w2_i8: &[i8],
    w2_scale: i32,
    b2_base: &[i32],
    output_i16_pack16: &[i16; 16],
    _output_i16: &[i16; 16],
    bias: i32,
) -> i32 {
    use std::arch::x86_64::*;
    unsafe {
        let mut src_u8 = [0u8; 32 * 7];
        let four = _mm256_set1_epi16(4);
        let max127 = _mm256_set1_epi16(127);
        let total = src_block * 7;
        let mut off = 0;
        while off < total {
            let v = _mm256_loadu_si256(src.as_ptr().add(off).cast());
            let q = _mm256_min_epi16(_mm256_srli_epi16(_mm256_add_epi16(v, four), 3), max127);
            let p = _mm256_permute4x64_epi64(_mm256_packus_epi16(q, q), 0b11_01_10_00);
            _mm_storeu_si128(
                src_u8.as_mut_ptr().add(off).cast(),
                _mm256_castsi256_si128(p),
            );
            off += 16;
        }
        let zero = _mm256_setzero_si256();
        let (mut a0_lo, mut a0_hi) = (zero, zero);
        let (mut a1_lo, mut a1_hi) = (zero, zero);
        let (mut a2_lo, mut a2_hi) = (zero, zero);
        let (mut a3_lo, mut a3_hi) = (zero, zero);
        let s0 = src_u8.as_ptr();
        let s1 = s0.add(src_block);
        let s2 = s0.add(src_block * 2);
        let s3 = s0.add(src_block * 3);
        let mut wp = w2_i8.as_ptr();
        for q in 0..(src_block * 4 / 4) {
            let w_lo = _mm256_loadu_si256(wp.cast());
            let w_hi = _mm256_loadu_si256(wp.add(32).cast());
            wp = wp.add(64);
            let p0 = _mm256_set1_epi32(s0.add(4 * q).cast::<i32>().read_unaligned());
            let p1 = _mm256_set1_epi32(s1.add(4 * q).cast::<i32>().read_unaligned());
            let p2 = _mm256_set1_epi32(s2.add(4 * q).cast::<i32>().read_unaligned());
            let p3 = _mm256_set1_epi32(s3.add(4 * q).cast::<i32>().read_unaligned());
            a0_lo = dpbusd_acc_u8_i8(a0_lo, p0, w_lo);
            a0_hi = dpbusd_acc_u8_i8(a0_hi, p0, w_hi);
            a1_lo = dpbusd_acc_u8_i8(a1_lo, p1, w_lo);
            a1_hi = dpbusd_acc_u8_i8(a1_hi, p1, w_hi);
            a2_lo = dpbusd_acc_u8_i8(a2_lo, p2, w_lo);
            a2_hi = dpbusd_acc_u8_i8(a2_hi, p2, w_hi);
            a3_lo = dpbusd_acc_u8_i8(a3_lo, p3, w_lo);
            a3_hi = dpbusd_acc_u8_i8(a3_hi, p3, w_hi);
        }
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
        let sums = _mm_add_epi32(
            _mm256_castsi256_si128(t),
            _mm256_extracti128_si256(t, 1),
        );
        let q = _mm_srai_epi32(_mm_add_epi32(sums, _mm_set1_epi32(Q_HALF)), ORIENTED_Q_SHIFT);
        let q2 = _mm_add_epi32(q, _mm_srli_si128::<8>(q));
        let q1 = _mm_add_epi32(q2, _mm_srli_si128::<4>(q2));
        bias + _mm_cvtsi128_si32(q1)
    }
}

#[cfg(all(not(target_feature = "avx2"), feature = "direct-l2-i8"))]
#[inline]
#[allow(clippy::too_many_arguments)]
fn layer2_and_out_16_i8(
    src: &[i16],
    src_block: usize,
    w2_i8: &[i8],
    w2_scale: i32,
    b2_base: &[i32],
    _output_i16_pack16: &[i16; 16],
    output_i16: &[i16; 16],
    bias: i32,
) -> i32 {
    let mut src_u8 = [0u8; 32 * 7];
    for (dst, &v) in src_u8.iter_mut().zip(src.iter().take(src_block * 7)) {
        *dst = ((v + 4) >> 3).clamp(0, 127) as u8;
    }
    let mut acc = [[0i32; 16]; 4];
    for q in 0..(src_block * 4 / 4) {
        let w = &w2_i8[q * 64..q * 64 + 64];
        for r in 0..4 {
            let base = r * src_block + 4 * q;
            for j in 0..16 {
                acc[r][j] += i32::from(src_u8[base]) * i32::from(w[4 * j])
                    + i32::from(src_u8[base + 1]) * i32::from(w[4 * j + 1])
                    + i32::from(src_u8[base + 2]) * i32::from(w[4 * j + 2])
                    + i32::from(src_u8[base + 3]) * i32::from(w[4 * j + 3]);
            }
        }
    }
    let mut raw = bias;
    for a in acc {
        let mut sum = 0i32;
        for j in 0..16 {
            let pre = b2_base[j] + ((a[j] * w2_scale + 64) >> 7);
            sum += i32::from(screlu_i16(pre)) * i32::from(output_i16[j]);
        }
        raw += (sum + Q_HALF) >> ORIENTED_Q_SHIFT;
    }
    raw
}

/// Zero-copy direct 16-dim `i8` embedding accumulator + SqrCReLU directly to `u8` (`0..=127`),
/// reading directly from `EvalState::current` without `nn_raw` or `src: [i16]` buffers.
#[cfg(all(
    target_feature = "avx2",
    feature = "direct-emb-i8",
    feature = "direct-l2-i8",
    any(feature = "nn-full-14", feature = "nn-cap8-14")
))]
#[inline]
fn direct_l1_u8_16(
    emb8: &[[i8; 16]],
    current: &[u16],
    base: &[i32; 32],
    src_u8: &mut [u8],
) {
    use std::arch::x86_64::*;
    assert!(
        emb8.len() >= NN_WEIGHT_COUNT
            && current.len() >= NN_FEATURE_COUNT
            && src_u8.len() >= 16 * 7
    );
    // SAFETY: AVX2 enabled; `NN_OFFSETS[p] + current[p * 4 + r] < NN_WEIGHT_COUNT <= emb8.len()`.
    unsafe {
        let ptr = emb8.as_ptr();
        let cur = current.as_ptr();
        let mut a0 = _mm256_setzero_si256();
        let mut a1 = _mm256_setzero_si256();
        let mut a2 = _mm256_setzero_si256();
        let mut a3 = _mm256_setzero_si256();
        for (pf, &off) in NN_OFFSETS.iter().enumerate().take(NN_PATTERN_COUNT.min(2)) {
            for r in 0..4 {
                _mm_prefetch::<_MM_HINT_T0>(
                    ptr.add(off + usize::from(*cur.add(pf * 4 + r))).cast(),
                );
            }
        }
        for (p, &off) in NN_OFFSETS.iter().enumerate() {
            if p + 2 < NN_PATTERN_COUNT {
                let pf = p + 2;
                let off_pf = NN_OFFSETS[pf];
                for r in 0..4 {
                    _mm_prefetch::<_MM_HINT_T0>(
                        ptr.add(off_pf + usize::from(*cur.add(pf * 4 + r))).cast(),
                    );
                }
            }
            let p0 = ptr.add(off + usize::from(*cur.add(p * 4)));
            let p1 = ptr.add(off + usize::from(*cur.add(p * 4 + 1)));
            let p2 = ptr.add(off + usize::from(*cur.add(p * 4 + 2)));
            let p3 = ptr.add(off + usize::from(*cur.add(p * 4 + 3)));
            a0 = _mm256_add_epi16(a0, _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.cast())));
            a1 = _mm256_add_epi16(a1, _mm256_cvtepi8_epi16(_mm_loadu_si128(p1.cast())));
            a2 = _mm256_add_epi16(a2, _mm256_cvtepi8_epi16(_mm_loadu_si128(p2.cast())));
            a3 = _mm256_add_epi16(a3, _mm256_cvtepi8_epi16(_mm_loadu_si128(p3.cast())));
        }
        let b_lo = _mm256_loadu_si256(base.as_ptr().cast());
        let b_hi = _mm256_loadu_si256(base.as_ptr().add(8).cast());
        let zero = _mm256_setzero_si256();
        let q_scale_16 = _mm256_set1_epi16(ORIENTED_Q_SCALE as i16);
        let four = _mm256_set1_epi16(4);
        let max127 = _mm256_set1_epi16(127);
        let dst = src_u8.as_mut_ptr();
        for (r, a_raw) in [a0, a1, a2, a3].into_iter().enumerate() {
            let a = _mm256_slli_epi16(a_raw, 3);
            let pre_lo = _mm256_add_epi32(b_lo, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a)));
            let pre_hi =
                _mm256_add_epi32(b_hi, _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(a)));
            let p = _mm256_permute4x64_epi64(_mm256_packs_epi32(pre_lo, pre_hi), 0b11_01_10_00);
            let c = _mm256_min_epi16(_mm256_max_epi16(p, zero), q_scale_16);
            let sq = _mm256_mulhrs_epi16(_mm256_slli_epi16(c, 3), _mm256_slli_epi16(c, 2));
            let q = _mm256_min_epi16(_mm256_srli_epi16(_mm256_add_epi16(sq, four), 3), max127);
            let pk = _mm256_permute4x64_epi64(_mm256_packus_epi16(q, q), 0b11_01_10_00);
            let v128 = _mm256_castsi256_si128(pk);
            _mm_storeu_si128(dst.add(r * 16).cast(), v128);
            if r < 3 {
                _mm_storeu_si128(dst.add((r + 4) * 16).cast(), v128);
            }
        }
    }
}

#[cfg(all(
    not(target_feature = "avx2"),
    feature = "direct-emb-i8",
    feature = "direct-l2-i8",
    any(feature = "nn-full-14", feature = "nn-cap8-14")
))]
#[inline]
fn direct_l1_u8_16(
    emb8: &[[i8; 16]],
    current: &[u16],
    base: &[i32; 32],
    src_u8: &mut [u8],
) {
    let mut acc = [[0i16; 16]; 4];
    for p in 0..NN_PATTERN_COUNT {
        let off = NN_OFFSETS[p];
        for r in 0..4 {
            let row = &emb8[off + usize::from(current[p * 4 + r])];
            for k in 0..16 {
                acc[r][k] = acc[r][k].wrapping_add(i16::from(row[k]));
            }
        }
    }
    for r in 0..4 {
        for j in 0..16 {
            let sq = screlu_i16(base[j] + (i32::from(acc[r][j]) << 3));
            let v = ((sq + 4) >> 3).clamp(0, 127) as u8;
            src_u8[r * 16 + j] = v;
            if r < 3 {
                src_u8[(r + 4) * 16 + j] = v;
            }
        }
    }
}

/// Zero-copy direct 16-dim `i8` embedding accumulator + Dual `[SqrCReLU(16) || CReLU(16)]`
/// directly to `u8` (`0..=127`).
#[cfg(all(
    target_feature = "avx2",
    feature = "direct-emb-i8",
    feature = "direct-l2-i8",
    any(feature = "nn-full-14", feature = "nn-cap8-14")
))]
#[inline]
fn direct_l1_u8_16_dual(
    emb8: &[[i8; 16]],
    current: &[u16],
    base: &[i32; 32],
    src_u8: &mut [u8],
) {
    use std::arch::x86_64::*;
    assert!(
        emb8.len() >= NN_WEIGHT_COUNT
            && current.len() >= NN_FEATURE_COUNT
            && src_u8.len() >= 32 * 7
    );
    // SAFETY: AVX2 enabled; `NN_OFFSETS[p] + current[p * 4 + r] < NN_WEIGHT_COUNT <= emb8.len()`.
    unsafe {
        let ptr = emb8.as_ptr();
        let cur = current.as_ptr();
        let mut a0 = _mm256_setzero_si256();
        let mut a1 = _mm256_setzero_si256();
        let mut a2 = _mm256_setzero_si256();
        let mut a3 = _mm256_setzero_si256();
        for (pf, &off) in NN_OFFSETS.iter().enumerate().take(NN_PATTERN_COUNT.min(2)) {
            for r in 0..4 {
                _mm_prefetch::<_MM_HINT_T0>(
                    ptr.add(off + usize::from(*cur.add(pf * 4 + r))).cast(),
                );
            }
        }
        for (p, &off) in NN_OFFSETS.iter().enumerate() {
            if p + 2 < NN_PATTERN_COUNT {
                let pf = p + 2;
                let off_pf = NN_OFFSETS[pf];
                for r in 0..4 {
                    _mm_prefetch::<_MM_HINT_T0>(
                        ptr.add(off_pf + usize::from(*cur.add(pf * 4 + r))).cast(),
                    );
                }
            }
            let p0 = ptr.add(off + usize::from(*cur.add(p * 4)));
            let p1 = ptr.add(off + usize::from(*cur.add(p * 4 + 1)));
            let p2 = ptr.add(off + usize::from(*cur.add(p * 4 + 2)));
            let p3 = ptr.add(off + usize::from(*cur.add(p * 4 + 3)));
            a0 = _mm256_add_epi16(a0, _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.cast())));
            a1 = _mm256_add_epi16(a1, _mm256_cvtepi8_epi16(_mm_loadu_si128(p1.cast())));
            a2 = _mm256_add_epi16(a2, _mm256_cvtepi8_epi16(_mm_loadu_si128(p2.cast())));
            a3 = _mm256_add_epi16(a3, _mm256_cvtepi8_epi16(_mm_loadu_si128(p3.cast())));
        }
        let b_lo = _mm256_loadu_si256(base.as_ptr().cast());
        let b_hi = _mm256_loadu_si256(base.as_ptr().add(8).cast());
        let zero = _mm256_setzero_si256();
        let q_scale_16 = _mm256_set1_epi16(ORIENTED_Q_SCALE as i16);
        let four = _mm256_set1_epi16(4);
        let max127 = _mm256_set1_epi16(127);
        let dst = src_u8.as_mut_ptr();
        for (r, a_raw) in [a0, a1, a2, a3].into_iter().enumerate() {
            let a = _mm256_slli_epi16(a_raw, 3);
            let pre_lo = _mm256_add_epi32(b_lo, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a)));
            let pre_hi =
                _mm256_add_epi32(b_hi, _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(a)));
            let p = _mm256_permute4x64_epi64(_mm256_packs_epi32(pre_lo, pre_hi), 0b11_01_10_00);
            let c = _mm256_min_epi16(_mm256_max_epi16(p, zero), q_scale_16);
            let sq = _mm256_mulhrs_epi16(_mm256_slli_epi16(c, 3), _mm256_slli_epi16(c, 2));
            let q_sq = _mm256_min_epi16(_mm256_srli_epi16(_mm256_add_epi16(sq, four), 3), max127);
            let q_c = _mm256_min_epi16(_mm256_srli_epi16(_mm256_add_epi16(c, four), 3), max127);
            let pk = _mm256_permute4x64_epi64(_mm256_packus_epi16(q_sq, q_c), 0b11_01_10_00);
            _mm256_storeu_si256(dst.add(r * 32).cast(), pk);
            if r < 3 {
                _mm256_storeu_si256(dst.add((r + 4) * 32).cast(), pk);
            }
        }
    }
}

#[cfg(all(
    not(target_feature = "avx2"),
    feature = "direct-emb-i8",
    feature = "direct-l2-i8",
    any(feature = "nn-full-14", feature = "nn-cap8-14")
))]
#[inline]
fn direct_l1_u8_16_dual(
    emb8: &[[i8; 16]],
    current: &[u16],
    base: &[i32; 32],
    src_u8: &mut [u8],
) {
    let mut acc = [[0i16; 16]; 4];
    for p in 0..NN_PATTERN_COUNT {
        let off = NN_OFFSETS[p];
        for r in 0..4 {
            let row = &emb8[off + usize::from(current[p * 4 + r])];
            for k in 0..16 {
                acc[r][k] = acc[r][k].wrapping_add(i16::from(row[k]));
            }
        }
    }
    for r in 0..4 {
        for j in 0..16 {
            let pre = base[j] + (i32::from(acc[r][j]) << 3);
            let sq = ((screlu_i16(pre) + 4) >> 3).clamp(0, 127) as u8;
            let cr = ((pre.clamp(0, ORIENTED_Q_SCALE) + 4) >> 3).clamp(0, 127) as u8;
            src_u8[r * 32 + j] = sq;
            src_u8[r * 32 + 16 + j] = cr;
            if r < 3 {
                src_u8[(r + 4) * 32 + j] = sq;
                src_u8[(r + 4) * 32 + 16 + j] = cr;
            }
        }
    }
}

/// Zero-copy direct 32-dim `i8` embedding accumulator + SqrCReLU directly to `u8` (`0..=127`).
#[cfg(all(
    target_feature = "avx2",
    feature = "direct-emb-i8",
    feature = "direct-l2-i8",
    any(feature = "nn-full-14", feature = "nn-cap8-14")
))]
#[inline]
fn direct_l1_u8_32(
    emb8: &[[i8; 16]],
    current: &[u16],
    base: &[i32; 32],
    src_u8: &mut [u8],
) {
    use std::arch::x86_64::*;
    assert!(
        emb8.len() >= NN_WEIGHT_COUNT * 2
            && current.len() >= NN_FEATURE_COUNT
            && src_u8.len() >= 32 * 7
    );
    // SAFETY: AVX2 enabled; `(NN_OFFSETS[p] + current[p * 4 + r]) * 2 + 1 < emb8.len()`.
    unsafe {
        let ptr = emb8.as_ptr();
        let cur = current.as_ptr();
        let (mut a0_lo, mut a0_hi) = (_mm256_setzero_si256(), _mm256_setzero_si256());
        let (mut a1_lo, mut a1_hi) = (_mm256_setzero_si256(), _mm256_setzero_si256());
        let (mut a2_lo, mut a2_hi) = (_mm256_setzero_si256(), _mm256_setzero_si256());
        let (mut a3_lo, mut a3_hi) = (_mm256_setzero_si256(), _mm256_setzero_si256());
        for (pf, &off) in NN_OFFSETS.iter().enumerate().take(NN_PATTERN_COUNT.min(2)) {
            for r in 0..4 {
                _mm_prefetch::<_MM_HINT_T0>(
                    ptr.add((off + usize::from(*cur.add(pf * 4 + r))) * 2).cast(),
                );
            }
        }
        for (p, &off) in NN_OFFSETS.iter().enumerate() {
            if p + 2 < NN_PATTERN_COUNT {
                let pf = p + 2;
                let off_pf = NN_OFFSETS[pf];
                for r in 0..4 {
                    _mm_prefetch::<_MM_HINT_T0>(
                        ptr.add((off_pf + usize::from(*cur.add(pf * 4 + r))) * 2).cast(),
                    );
                }
            }
            let p0 = ptr.add((off + usize::from(*cur.add(p * 4))) * 2);
            let p1 = ptr.add((off + usize::from(*cur.add(p * 4 + 1))) * 2);
            let p2 = ptr.add((off + usize::from(*cur.add(p * 4 + 2))) * 2);
            let p3 = ptr.add((off + usize::from(*cur.add(p * 4 + 3))) * 2);
            a0_lo = _mm256_add_epi16(a0_lo, _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.cast())));
            a0_hi = _mm256_add_epi16(a0_hi, _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.add(1).cast())));
            a1_lo = _mm256_add_epi16(a1_lo, _mm256_cvtepi8_epi16(_mm_loadu_si128(p1.cast())));
            a1_hi = _mm256_add_epi16(a1_hi, _mm256_cvtepi8_epi16(_mm_loadu_si128(p1.add(1).cast())));
            a2_lo = _mm256_add_epi16(a2_lo, _mm256_cvtepi8_epi16(_mm_loadu_si128(p2.cast())));
            a2_hi = _mm256_add_epi16(a2_hi, _mm256_cvtepi8_epi16(_mm_loadu_si128(p2.add(1).cast())));
            a3_lo = _mm256_add_epi16(a3_lo, _mm256_cvtepi8_epi16(_mm_loadu_si128(p3.cast())));
            a3_hi = _mm256_add_epi16(a3_hi, _mm256_cvtepi8_epi16(_mm_loadu_si128(p3.add(1).cast())));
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
        let screlu_q = |a_raw: __m256i, bl: __m256i, bh: __m256i| -> __m256i {
            let a = _mm256_slli_epi16(a_raw, 3);
            let pl = _mm256_add_epi32(bl, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a)));
            let ph = _mm256_add_epi32(bh, _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(a)));
            let p = _mm256_permute4x64_epi64(_mm256_packs_epi32(pl, ph), 0b11_01_10_00);
            let c = _mm256_min_epi16(_mm256_max_epi16(p, zero), q_scale_16);
            let sq = _mm256_mulhrs_epi16(_mm256_slli_epi16(c, 3), _mm256_slli_epi16(c, 2));
            _mm256_min_epi16(_mm256_srli_epi16(_mm256_add_epi16(sq, four), 3), max127)
        };
        for (r, (lo, hi)) in [(a0_lo, a0_hi), (a1_lo, a1_hi), (a2_lo, a2_hi), (a3_lo, a3_hi)]
            .into_iter()
            .enumerate()
        {
            let q_lo = screlu_q(lo, b0, b1);
            let q_hi = screlu_q(hi, b2, b3);
            let pk = _mm256_permute4x64_epi64(_mm256_packus_epi16(q_lo, q_hi), 0b11_01_10_00);
            _mm256_storeu_si256(dst.add(r * 32).cast(), pk);
            if r < 3 {
                _mm256_storeu_si256(dst.add((r + 4) * 32).cast(), pk);
            }
        }
    }
}

#[cfg(all(
    not(target_feature = "avx2"),
    feature = "direct-emb-i8",
    feature = "direct-l2-i8",
    any(feature = "nn-full-14", feature = "nn-cap8-14")
))]
#[inline]
fn direct_l1_u8_32(
    emb8: &[[i8; 16]],
    current: &[u16],
    base: &[i32; 32],
    src_u8: &mut [u8],
) {
    let mut acc = [[0i16; 32]; 4];
    for p in 0..NN_PATTERN_COUNT {
        let off = NN_OFFSETS[p];
        for r in 0..4 {
            let idx = (off + usize::from(current[p * 4 + r])) * 2;
            for k in 0..16 {
                acc[r][k] = acc[r][k].wrapping_add(i16::from(emb8[idx][k]));
                acc[r][16 + k] = acc[r][16 + k].wrapping_add(i16::from(emb8[idx + 1][k]));
            }
        }
    }
    for r in 0..4 {
        for j in 0..32 {
            let sq = screlu_i16(base[j] + (i32::from(acc[r][j]) << 3));
            let v = ((sq + 4) >> 3).clamp(0, 127) as u8;
            src_u8[r * 32 + j] = v;
            if r < 3 {
                src_u8[(r + 4) * 32 + j] = v;
            }
        }
    }
}

/// Zero-copy direct 32-dim `i8` embedding accumulator + Pairwise `CReLU(16) × CReLU(16)`
/// directly to `u8` (`0..=127`).
#[cfg(all(
    target_feature = "avx2",
    feature = "direct-emb-i8",
    feature = "direct-l2-i8",
    any(feature = "nn-full-14", feature = "nn-cap8-14")
))]
#[inline]
fn direct_l1_u8_32_pw(
    emb8: &[[i8; 16]],
    current: &[u16],
    base: &[i32; 32],
    src_u8: &mut [u8],
) {
    use std::arch::x86_64::*;
    assert!(
        emb8.len() >= NN_WEIGHT_COUNT * 2
            && current.len() >= NN_FEATURE_COUNT
            && src_u8.len() >= 16 * 7
    );
    // SAFETY: AVX2 enabled; `(NN_OFFSETS[p] + current[p * 4 + r]) * 2 + 1 < emb8.len()`.
    unsafe {
        let ptr = emb8.as_ptr();
        let cur = current.as_ptr();
        let (mut a0_lo, mut a0_hi) = (_mm256_setzero_si256(), _mm256_setzero_si256());
        let (mut a1_lo, mut a1_hi) = (_mm256_setzero_si256(), _mm256_setzero_si256());
        let (mut a2_lo, mut a2_hi) = (_mm256_setzero_si256(), _mm256_setzero_si256());
        let (mut a3_lo, mut a3_hi) = (_mm256_setzero_si256(), _mm256_setzero_si256());
        for (pf, &off) in NN_OFFSETS.iter().enumerate().take(NN_PATTERN_COUNT.min(2)) {
            for r in 0..4 {
                _mm_prefetch::<_MM_HINT_T0>(
                    ptr.add((off + usize::from(*cur.add(pf * 4 + r))) * 2).cast(),
                );
            }
        }
        for (p, &off) in NN_OFFSETS.iter().enumerate() {
            if p + 2 < NN_PATTERN_COUNT {
                let pf = p + 2;
                let off_pf = NN_OFFSETS[pf];
                for r in 0..4 {
                    _mm_prefetch::<_MM_HINT_T0>(
                        ptr.add((off_pf + usize::from(*cur.add(pf * 4 + r))) * 2).cast(),
                    );
                }
            }
            let p0 = ptr.add((off + usize::from(*cur.add(p * 4))) * 2);
            let p1 = ptr.add((off + usize::from(*cur.add(p * 4 + 1))) * 2);
            let p2 = ptr.add((off + usize::from(*cur.add(p * 4 + 2))) * 2);
            let p3 = ptr.add((off + usize::from(*cur.add(p * 4 + 3))) * 2);
            a0_lo = _mm256_add_epi16(a0_lo, _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.cast())));
            a0_hi = _mm256_add_epi16(a0_hi, _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.add(1).cast())));
            a1_lo = _mm256_add_epi16(a1_lo, _mm256_cvtepi8_epi16(_mm_loadu_si128(p1.cast())));
            a1_hi = _mm256_add_epi16(a1_hi, _mm256_cvtepi8_epi16(_mm_loadu_si128(p1.add(1).cast())));
            a2_lo = _mm256_add_epi16(a2_lo, _mm256_cvtepi8_epi16(_mm_loadu_si128(p2.cast())));
            a2_hi = _mm256_add_epi16(a2_hi, _mm256_cvtepi8_epi16(_mm_loadu_si128(p2.add(1).cast())));
            a3_lo = _mm256_add_epi16(a3_lo, _mm256_cvtepi8_epi16(_mm_loadu_si128(p3.cast())));
            a3_hi = _mm256_add_epi16(a3_hi, _mm256_cvtepi8_epi16(_mm_loadu_si128(p3.add(1).cast())));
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
        for (r, (lo, hi)) in [(a0_lo, a0_hi), (a1_lo, a1_hi), (a2_lo, a2_hi), (a3_lo, a3_hi)]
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

#[cfg(all(
    not(target_feature = "avx2"),
    feature = "direct-emb-i8",
    feature = "direct-l2-i8",
    any(feature = "nn-full-14", feature = "nn-cap8-14")
))]
#[inline]
fn direct_l1_u8_32_pw(
    emb8: &[[i8; 16]],
    current: &[u16],
    base: &[i32; 32],
    src_u8: &mut [u8],
) {
    let mut acc = [[0i16; 32]; 4];
    for p in 0..NN_PATTERN_COUNT {
        let off = NN_OFFSETS[p];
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

/// Computes Layer 2 (`second == 16`) directly from pre-quantized `src_u8` (`0..=127`) using `vpdpbusd`
/// + SCReLU + Output layer for all 4 directions.
#[cfg(all(
    target_feature = "avx2",
    feature = "direct-emb-i8",
    feature = "direct-l2-i8",
    any(feature = "nn-full-14", feature = "nn-cap8-14")
))]
#[inline]
#[allow(clippy::too_many_arguments)]
fn layer2_and_out_16_u8(
    src_u8: &[u8],
    src_block: usize,
    w2_i8: &[i8],
    w2_scale: i32,
    b2_base: &[i32],
    output_i16_pack16: &[i16; 16],
    _output_i16: &[i16; 16],
    bias: i32,
) -> i32 {
    use std::arch::x86_64::*;
    // SAFETY: AVX2 enabled; `src_u8` has `src_block * 7` bytes, `w2_i8` has `src_block * 4 * 16` bytes.
    unsafe {
        let zero = _mm256_setzero_si256();
        let (mut a0_lo, mut a0_hi) = (zero, zero);
        let (mut a1_lo, mut a1_hi) = (zero, zero);
        let (mut a2_lo, mut a2_hi) = (zero, zero);
        let (mut a3_lo, mut a3_hi) = (zero, zero);
        let s0 = src_u8.as_ptr();
        let s1 = s0.add(src_block);
        let s2 = s0.add(src_block * 2);
        let s3 = s0.add(src_block * 3);
        let mut wp = w2_i8.as_ptr();
        for q in 0..(src_block * 4 / 4) {
            let w_lo = _mm256_loadu_si256(wp.cast());
            let w_hi = _mm256_loadu_si256(wp.add(32).cast());
            wp = wp.add(64);
            let p0 = _mm256_set1_epi32(s0.add(4 * q).cast::<i32>().read_unaligned());
            let p1 = _mm256_set1_epi32(s1.add(4 * q).cast::<i32>().read_unaligned());
            let p2 = _mm256_set1_epi32(s2.add(4 * q).cast::<i32>().read_unaligned());
            let p3 = _mm256_set1_epi32(s3.add(4 * q).cast::<i32>().read_unaligned());
            a0_lo = dpbusd_acc_u8_i8(a0_lo, p0, w_lo);
            a0_hi = dpbusd_acc_u8_i8(a0_hi, p0, w_hi);
            a1_lo = dpbusd_acc_u8_i8(a1_lo, p1, w_lo);
            a1_hi = dpbusd_acc_u8_i8(a1_hi, p1, w_hi);
            a2_lo = dpbusd_acc_u8_i8(a2_lo, p2, w_lo);
            a2_hi = dpbusd_acc_u8_i8(a2_hi, p2, w_hi);
            a3_lo = dpbusd_acc_u8_i8(a3_lo, p3, w_lo);
            a3_hi = dpbusd_acc_u8_i8(a3_hi, p3, w_hi);
        }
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
        let sums = _mm_add_epi32(
            _mm256_castsi256_si128(t),
            _mm256_extracti128_si256(t, 1),
        );
        let q = _mm_srai_epi32(_mm_add_epi32(sums, _mm_set1_epi32(Q_HALF)), ORIENTED_Q_SHIFT);
        let q2 = _mm_add_epi32(q, _mm_srli_si128::<8>(q));
        let q1 = _mm_add_epi32(q2, _mm_srli_si128::<4>(q2));
        bias + _mm_cvtsi128_si32(q1)
    }
}

#[cfg(all(
    not(target_feature = "avx2"),
    feature = "direct-emb-i8",
    feature = "direct-l2-i8",
    any(feature = "nn-full-14", feature = "nn-cap8-14")
))]
#[inline]
#[allow(clippy::too_many_arguments)]
fn layer2_and_out_16_u8(
    src_u8: &[u8],
    src_block: usize,
    w2_i8: &[i8],
    w2_scale: i32,
    b2_base: &[i32],
    _output_i16_pack16: &[i16; 16],
    output_i16: &[i16; 16],
    bias: i32,
) -> i32 {
    let mut acc = [[0i32; 16]; 4];
    for q in 0..(src_block * 4 / 4) {
        let w = &w2_i8[q * 64..q * 64 + 64];
        for r in 0..4 {
            let base = r * src_block + 4 * q;
            for j in 0..16 {
                acc[r][j] += i32::from(src_u8[base]) * i32::from(w[4 * j])
                    + i32::from(src_u8[base + 1]) * i32::from(w[4 * j + 1])
                    + i32::from(src_u8[base + 2]) * i32::from(w[4 * j + 2])
                    + i32::from(src_u8[base + 3]) * i32::from(w[4 * j + 3]);
            }
        }
    }
    let mut raw = bias;
    for a in acc {
        let mut sum = 0i32;
        for j in 0..16 {
            let pre = b2_base[j] + ((a[j] * w2_scale + 64) >> 7);
            sum += i32::from(screlu_i16(pre)) * i32::from(output_i16[j]);
        }
        raw += (sum + Q_HALF) >> ORIENTED_Q_SHIFT;
    }
    raw
}

/// Exact `i16` evaluator for wide (`block == 64` or `128`) and unshared direct architectures,
/// matching `forward_impl` bit-for-bit.
#[inline]
fn eval_direct_wide_i16(
    a: OrientedArchitecture,
    emb: &[[i16; PEN_DIM]],
    head: &[i16],
    nn_raw: &[u16; NN_FEATURE_COUNT],
    base: &[i32; 128],
) -> i32 {
    let l = a.layout();
    let chunks = a.emb_chunks();
    let block = a.block();
    let src_b = a.source_block();
    let dirs = a.directions();
    let second = a.second();
    let mut src = [0i16; 256];
    if a.is_unshared() {
        let mut pre = [0i32; 128];
        pre[..block].copy_from_slice(&base[..block]);
        for p in 0..NN_PATTERN_COUNT {
            let off = NN_OFFSETS[p];
            for r in 0..4 {
                let s = (r * NN_WEIGHT_COUNT + off + usize::from(nn_raw[p * 4 + r])) * chunks;
                for c in 0..chunks {
                    for k in 0..PEN_DIM {
                        pre[c * PEN_DIM + k] += i32::from(emb[s + c][k]);
                    }
                }
            }
        }
        for j in 0..src_b {
            let c0 = pre[j].clamp(0, ORIENTED_Q_SCALE);
            let c1 = pre[src_b + j].clamp(0, ORIENTED_Q_SCALE);
            src[j] = ((c0 * c1 + Q_HALF) >> ORIENTED_Q_SHIFT) as i16;
        }
    } else {
        for r in 0..4 {
            let mut pre = [0i32; 128];
            pre[..block].copy_from_slice(&base[..block]);
            for p in 0..NN_PATTERN_COUNT {
                let s = (NN_OFFSETS[p] + usize::from(nn_raw[p * 4 + r])) * chunks;
                for c in 0..chunks {
                    for k in 0..PEN_DIM {
                        pre[c * PEN_DIM + k] += i32::from(emb[s + c][k]);
                    }
                }
            }
            for j in 0..src_b {
                let c0 = pre[j].clamp(0, ORIENTED_Q_SCALE);
                let c1 = pre[src_b + j].clamp(0, ORIENTED_Q_SCALE);
                src[r * src_b + j] = ((c0 * c1 + Q_HALF) >> ORIENTED_Q_SHIFT) as i16;
            }
        }
    }
    let mut raw = i32::from(head[l.bias]);
    if second == 0 {
        let sum: i32 = src[..src_b]
            .iter()
            .zip(&head[l.output..][..src_b])
            .map(|(&h, &w)| i32::from(h) * i32::from(w))
            .sum();
        return raw + ((sum + Q_HALF) >> ORIENTED_Q_SHIFT);
    }
    for r in 0..dirs {
        let mut acc = [0i32; 32];
        for k in 0..src_b * dirs {
            let idx = ((k / src_b + r) % dirs) * src_b + k % src_b;
            let x = i32::from(src[idx]);
            for (s, &w) in acc[..second]
                .iter_mut()
                .zip(&head[l.w2 + k * second..][..second])
            {
                *s += x * i32::from(w);
            }
        }
        let mut sum = 0i32;
        for j in 0..second {
            let pre2 = i32::from(head[l.b2 + j]) + ((acc[j] + Q_HALF) >> ORIENTED_Q_SHIFT);
            sum += i32::from(screlu_i16(pre2)) * i32::from(head[l.output + j]);
        }
        raw += (sum + Q_HALF) >> ORIENTED_Q_SHIFT;
    }
    raw
}

#[cfg(all(
    target_feature = "avx2",
    feature = "direct-emb-i8",
    feature = "direct-l2-i8",
    feature = "nn-full-14"
))]
#[inline]
#[allow(clippy::too_many_arguments)]
fn direct_l1_u8_32_pw_fused_linear(
    linear_table: &[i16],
    emb8: &[[i8; 16]],
    current: &[u16],
    b1: &[i32; 128],
    w1_glob: &[i16; 384],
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
            a0_hi = _mm256_add_epi16(a0_hi, _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.add(1).cast())));
            a1_lo = _mm256_add_epi16(a1_lo, _mm256_cvtepi8_epi16(_mm_loadu_si128(p1.cast())));
            a1_hi = _mm256_add_epi16(a1_hi, _mm256_cvtepi8_epi16(_mm_loadu_si128(p1.add(1).cast())));
            a2_lo = _mm256_add_epi16(a2_lo, _mm256_cvtepi8_epi16(_mm_loadu_si128(p2.cast())));
            a2_hi = _mm256_add_epi16(a2_hi, _mm256_cvtepi8_epi16(_mm_loadu_si128(p2.add(1).cast())));
            a3_lo = _mm256_add_epi16(a3_lo, _mm256_cvtepi8_epi16(_mm_loadu_si128(p3.cast())));
            a3_hi = _mm256_add_epi16(a3_hi, _mm256_cvtepi8_epi16(_mm_loadu_si128(p3.add(1).cast())));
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
        for (r, (lo, hi)) in [(a0_lo, a0_hi), (a1_lo, a1_hi), (a2_lo, a2_hi), (a3_lo, a3_hi)]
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

#[cfg(all(
    not(target_feature = "avx2"),
    feature = "direct-emb-i8",
    feature = "direct-l2-i8",
    feature = "nn-full-14"
))]
#[inline]
#[allow(clippy::too_many_arguments)]
fn direct_l1_u8_32_pw_fused_linear(
    linear_table: &[i16],
    emb8: &[[i8; 16]],
    current: &[u16],
    b1: &[i32; 128],
    w1_glob: &[i16; 384],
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
    let mut base = [0i32; 32];
    for (j, dst) in base.iter_mut().enumerate() {
        let gsum = g0 * i32::from(w1_glob[j])
            + g1 * i32::from(w1_glob[32 + j])
            + g2 * i32::from(w1_glob[64 + j]);
        *dst = b1[j] + ((gsum + Q_HALF) >> ORIENTED_Q_SHIFT);
    }
    direct_l1_u8_32_pw(emb8, current, &base, src_u8);
    lin_sum
}

#[cfg(all(
    target_feature = "avx2",
    feature = "direct-emb-i8",
    feature = "direct-l2-i8",
    any(feature = "nn-full-14", feature = "nn-cap8-14")
))]
#[inline]
fn direct_l1_u8_64_pw(
    emb8: &[[i8; 16]],
    current: &[u16],
    base: &[i32; 128],
    src_u8: &mut [u8],
) {
    use std::arch::x86_64::*;
    assert!(
        emb8.len() >= NN_WEIGHT_COUNT * 4
            && current.len() >= NN_FEATURE_COUNT
            && src_u8.len() >= 32 * 7
    );
    // SAFETY: AVX2 enabled; `(NN_OFFSETS[p] + current[p * 4 + r]) * 4 + 3 < emb8.len()`.
    unsafe {
        let ptr = emb8.as_ptr();
        let cur = current.as_ptr();
        let b0 = _mm256_loadu_si256(base.as_ptr().cast());
        let b1 = _mm256_loadu_si256(base.as_ptr().add(8).cast());
        let b2 = _mm256_loadu_si256(base.as_ptr().add(16).cast());
        let b3 = _mm256_loadu_si256(base.as_ptr().add(24).cast());
        let b4 = _mm256_loadu_si256(base.as_ptr().add(32).cast());
        let b5 = _mm256_loadu_si256(base.as_ptr().add(40).cast());
        let b6 = _mm256_loadu_si256(base.as_ptr().add(48).cast());
        let b7 = _mm256_loadu_si256(base.as_ptr().add(56).cast());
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
        for r in 0..4 {
            let (mut a0, mut a1, mut a2, mut a3) = (zero, zero, zero, zero);
            for (p, &off) in NN_OFFSETS.iter().enumerate() {
                if p + 2 < NN_PATTERN_COUNT {
                    let pf = p + 2;
                    _mm_prefetch::<_MM_HINT_T0>(
                        ptr.add((NN_OFFSETS[pf] + usize::from(*cur.add(pf * 4 + r))) * 4)
                            .cast(),
                    );
                }
                let q = ptr.add((off + usize::from(*cur.add(p * 4 + r))) * 4);
                a0 = _mm256_add_epi16(a0, _mm256_cvtepi8_epi16(_mm_loadu_si128(q.cast())));
                a1 = _mm256_add_epi16(a1, _mm256_cvtepi8_epi16(_mm_loadu_si128(q.add(1).cast())));
                a2 = _mm256_add_epi16(a2, _mm256_cvtepi8_epi16(_mm_loadu_si128(q.add(2).cast())));
                a3 = _mm256_add_epi16(a3, _mm256_cvtepi8_epi16(_mm_loadu_si128(q.add(3).cast())));
            }
            let c0 = crelu(a0, b0, b1);
            let c1 = crelu(a1, b2, b3);
            let c2 = crelu(a2, b4, b5);
            let c3 = crelu(a3, b6, b7);
            let p0 = _mm256_mulhrs_epi16(_mm256_slli_epi16(c0, 3), _mm256_slli_epi16(c2, 2));
            let p1 = _mm256_mulhrs_epi16(_mm256_slli_epi16(c1, 3), _mm256_slli_epi16(c3, 2));
            let q0 = _mm256_min_epi16(_mm256_srli_epi16(_mm256_add_epi16(p0, four), 3), max127);
            let q1 = _mm256_min_epi16(_mm256_srli_epi16(_mm256_add_epi16(p1, four), 3), max127);
            let pk = _mm256_permute4x64_epi64(_mm256_packus_epi16(q0, q1), 0b11_01_10_00);
            _mm256_storeu_si256(dst.add(r * 32).cast(), pk);
            if r < 3 {
                _mm256_storeu_si256(dst.add((r + 4) * 32).cast(), pk);
            }
        }
    }
}

#[cfg(all(
    not(target_feature = "avx2"),
    feature = "direct-emb-i8",
    feature = "direct-l2-i8",
    any(feature = "nn-full-14", feature = "nn-cap8-14")
))]
#[inline]
fn direct_l1_u8_64_pw(
    emb8: &[[i8; 16]],
    current: &[u16],
    base: &[i32; 128],
    src_u8: &mut [u8],
) {
    for r in 0..4 {
        let mut acc = [0i16; 64];
        for (p, &off) in NN_OFFSETS.iter().enumerate() {
            let idx = (off + usize::from(current[p * 4 + r])) * 4;
            for c in 0..4 {
                for k in 0..16 {
                    acc[c * 16 + k] = acc[c * 16 + k].wrapping_add(i16::from(emb8[idx + c][k]));
                }
            }
        }
        for j in 0..32 {
            let c0 = (base[j] + (i32::from(acc[j]) << 3)).clamp(0, ORIENTED_Q_SCALE);
            let c1 = (base[32 + j] + (i32::from(acc[32 + j]) << 3)).clamp(0, ORIENTED_Q_SCALE);
            let prod = (c0 * c1 + Q_HALF) >> ORIENTED_Q_SHIFT;
            let v = ((prod + 4) >> 3).clamp(0, 127) as u8;
            src_u8[r * 32 + j] = v;
            if r < 3 {
                src_u8[(r + 4) * 32 + j] = v;
            }
        }
    }
}

#[cfg(all(
    target_feature = "avx2",
    feature = "direct-emb-i8",
    feature = "direct-l2-i8",
    any(feature = "nn-full-14", feature = "nn-cap8-14")
))]
#[inline]
fn direct_l1_u8_128_pw(
    emb8: &[[i8; 16]],
    current: &[u16],
    base: &[i32; 128],
    src_u8: &mut [u8],
) {
    use std::arch::x86_64::*;
    assert!(
        emb8.len() >= NN_WEIGHT_COUNT * 8
            && current.len() >= NN_FEATURE_COUNT
            && src_u8.len() >= 64 * 7
    );
    // SAFETY: AVX2 enabled; `(NN_OFFSETS[p] + current[p * 4 + r]) * 8 + 7 < emb8.len()`.
    unsafe {
        let ptr = emb8.as_ptr();
        let cur = current.as_ptr();
        let bp = base.as_ptr();
        let zero = _mm256_setzero_si256();
        let q_scale_16 = _mm256_set1_epi16(ORIENTED_Q_SCALE as i16);
        let four = _mm256_set1_epi16(4);
        let max127 = _mm256_set1_epi16(127);
        let dst = src_u8.as_mut_ptr();
        let crelu = |a_raw: __m256i, off: usize| -> __m256i {
            let bl = _mm256_loadu_si256(bp.add(off).cast());
            let bh = _mm256_loadu_si256(bp.add(off + 8).cast());
            let a = _mm256_slli_epi16(a_raw, 3);
            let pl = _mm256_add_epi32(bl, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a)));
            let ph = _mm256_add_epi32(bh, _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(a)));
            let p = _mm256_permute4x64_epi64(_mm256_packs_epi32(pl, ph), 0b11_01_10_00);
            _mm256_min_epi16(_mm256_max_epi16(p, zero), q_scale_16)
        };
        for r in 0..4 {
            let (mut a0, mut a1, mut a2, mut a3) = (zero, zero, zero, zero);
            let (mut a4, mut a5, mut a6, mut a7) = (zero, zero, zero, zero);
            for (p, &off) in NN_OFFSETS.iter().enumerate() {
                if p + 2 < NN_PATTERN_COUNT {
                    let pf = p + 2;
                    let qp = ptr.add((NN_OFFSETS[pf] + usize::from(*cur.add(pf * 4 + r))) * 8);
                    _mm_prefetch::<_MM_HINT_T0>(qp.cast());
                    _mm_prefetch::<_MM_HINT_T0>(qp.add(4).cast());
                }
                let q = ptr.add((off + usize::from(*cur.add(p * 4 + r))) * 8);
                a0 = _mm256_add_epi16(a0, _mm256_cvtepi8_epi16(_mm_loadu_si128(q.cast())));
                a1 = _mm256_add_epi16(a1, _mm256_cvtepi8_epi16(_mm_loadu_si128(q.add(1).cast())));
                a2 = _mm256_add_epi16(a2, _mm256_cvtepi8_epi16(_mm_loadu_si128(q.add(2).cast())));
                a3 = _mm256_add_epi16(a3, _mm256_cvtepi8_epi16(_mm_loadu_si128(q.add(3).cast())));
                a4 = _mm256_add_epi16(a4, _mm256_cvtepi8_epi16(_mm_loadu_si128(q.add(4).cast())));
                a5 = _mm256_add_epi16(a5, _mm256_cvtepi8_epi16(_mm_loadu_si128(q.add(5).cast())));
                a6 = _mm256_add_epi16(a6, _mm256_cvtepi8_epi16(_mm_loadu_si128(q.add(6).cast())));
                a7 = _mm256_add_epi16(a7, _mm256_cvtepi8_epi16(_mm_loadu_si128(q.add(7).cast())));
            }
            let c0 = crelu(a0, 0);
            let c1 = crelu(a1, 16);
            let c2 = crelu(a2, 32);
            let c3 = crelu(a3, 48);
            let c4 = crelu(a4, 64);
            let c5 = crelu(a5, 80);
            let c6 = crelu(a6, 96);
            let c7 = crelu(a7, 112);
            let p0 = _mm256_mulhrs_epi16(_mm256_slli_epi16(c0, 3), _mm256_slli_epi16(c4, 2));
            let p1 = _mm256_mulhrs_epi16(_mm256_slli_epi16(c1, 3), _mm256_slli_epi16(c5, 2));
            let p2 = _mm256_mulhrs_epi16(_mm256_slli_epi16(c2, 3), _mm256_slli_epi16(c6, 2));
            let p3 = _mm256_mulhrs_epi16(_mm256_slli_epi16(c3, 3), _mm256_slli_epi16(c7, 2));
            let q0 = _mm256_min_epi16(_mm256_srli_epi16(_mm256_add_epi16(p0, four), 3), max127);
            let q1 = _mm256_min_epi16(_mm256_srli_epi16(_mm256_add_epi16(p1, four), 3), max127);
            let q2 = _mm256_min_epi16(_mm256_srli_epi16(_mm256_add_epi16(p2, four), 3), max127);
            let q3 = _mm256_min_epi16(_mm256_srli_epi16(_mm256_add_epi16(p3, four), 3), max127);
            let pk0 = _mm256_permute4x64_epi64(_mm256_packus_epi16(q0, q1), 0b11_01_10_00);
            let pk1 = _mm256_permute4x64_epi64(_mm256_packus_epi16(q2, q3), 0b11_01_10_00);
            _mm256_storeu_si256(dst.add(r * 64).cast(), pk0);
            _mm256_storeu_si256(dst.add(r * 64 + 32).cast(), pk1);
            if r < 3 {
                _mm256_storeu_si256(dst.add((r + 4) * 64).cast(), pk0);
                _mm256_storeu_si256(dst.add((r + 4) * 64 + 32).cast(), pk1);
            }
        }
    }
}

#[cfg(all(
    not(target_feature = "avx2"),
    feature = "direct-emb-i8",
    feature = "direct-l2-i8",
    any(feature = "nn-full-14", feature = "nn-cap8-14")
))]
#[inline]
fn direct_l1_u8_128_pw(
    emb8: &[[i8; 16]],
    current: &[u16],
    base: &[i32; 128],
    src_u8: &mut [u8],
) {
    for r in 0..4 {
        let mut acc = [0i16; 128];
        for (p, &off) in NN_OFFSETS.iter().enumerate() {
            let idx = (off + usize::from(current[p * 4 + r])) * 8;
            for c in 0..8 {
                for k in 0..16 {
                    acc[c * 16 + k] = acc[c * 16 + k].wrapping_add(i16::from(emb8[idx + c][k]));
                }
            }
        }
        for j in 0..64 {
            let c0 = (base[j] + (i32::from(acc[j]) << 3)).clamp(0, ORIENTED_Q_SCALE);
            let c1 = (base[64 + j] + (i32::from(acc[64 + j]) << 3)).clamp(0, ORIENTED_Q_SCALE);
            let prod = (c0 * c1 + Q_HALF) >> ORIENTED_Q_SHIFT;
            let v = ((prod + 4) >> 3).clamp(0, 127) as u8;
            src_u8[r * 64 + j] = v;
            if r < 3 {
                src_u8[(r + 4) * 64 + j] = v;
            }
        }
    }
}

#[cfg(all(
    target_feature = "avx2",
    feature = "direct-emb-i8",
    feature = "direct-l2-i8",
    any(feature = "nn-full-14", feature = "nn-cap8-14")
))]
#[inline]
fn unshared_l1_u8_64_pw(
    emb8: &[[i8; 16]],
    current: &[u16],
    base: &[i32; 128],
    src_u8: &mut [u8; 64],
) {
    use std::arch::x86_64::*;
    assert!(emb8.len() >= NN_WEIGHT_COUNT * 4 * 4 && current.len() >= NN_FEATURE_COUNT);
    // SAFETY: AVX2 enabled; `((r * NN_WEIGHT_COUNT + NN_OFFSETS[p] + current[p * 4 + r]) * 4 + 3) < emb8.len()`.
    unsafe {
        let ptr = emb8.as_ptr();
        let cur = current.as_ptr();
        let zero = _mm256_setzero_si256();
        let (mut a0, mut a1, mut a2, mut a3) = (zero, zero, zero, zero);
        for (p, &off) in NN_OFFSETS.iter().enumerate() {
            if p + 2 < NN_PATTERN_COUNT {
                let pf = p + 2;
                let off_pf = NN_OFFSETS[pf];
                for r in 0..4 {
                    _mm_prefetch::<_MM_HINT_T0>(
                        ptr.add((r * NN_WEIGHT_COUNT + off_pf + usize::from(*cur.add(pf * 4 + r))) * 4)
                            .cast(),
                    );
                }
            }
            for r in 0..4 {
                let q = ptr.add((r * NN_WEIGHT_COUNT + off + usize::from(*cur.add(p * 4 + r))) * 4);
                a0 = _mm256_add_epi16(a0, _mm256_cvtepi8_epi16(_mm_loadu_si128(q.cast())));
                a1 = _mm256_add_epi16(a1, _mm256_cvtepi8_epi16(_mm_loadu_si128(q.add(1).cast())));
                a2 = _mm256_add_epi16(a2, _mm256_cvtepi8_epi16(_mm_loadu_si128(q.add(2).cast())));
                a3 = _mm256_add_epi16(a3, _mm256_cvtepi8_epi16(_mm_loadu_si128(q.add(3).cast())));
            }
        }
        let bp = base.as_ptr();
        let q_scale_16 = _mm256_set1_epi16(ORIENTED_Q_SCALE as i16);
        let four = _mm256_set1_epi16(4);
        let max127 = _mm256_set1_epi16(127);
        let crelu = |a_raw: __m256i, off: usize| -> __m256i {
            let bl = _mm256_loadu_si256(bp.add(off).cast());
            let bh = _mm256_loadu_si256(bp.add(off + 8).cast());
            let a = _mm256_slli_epi16(a_raw, 3);
            let pl = _mm256_add_epi32(bl, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a)));
            let ph = _mm256_add_epi32(bh, _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(a)));
            let p = _mm256_permute4x64_epi64(_mm256_packs_epi32(pl, ph), 0b11_01_10_00);
            _mm256_min_epi16(_mm256_max_epi16(p, zero), q_scale_16)
        };
        let c0 = crelu(a0, 0);
        let c1 = crelu(a1, 16);
        let c2 = crelu(a2, 32);
        let c3 = crelu(a3, 48);
        let p0 = _mm256_mulhrs_epi16(_mm256_slli_epi16(c0, 3), _mm256_slli_epi16(c2, 2));
        let p1 = _mm256_mulhrs_epi16(_mm256_slli_epi16(c1, 3), _mm256_slli_epi16(c3, 2));
        let q0 = _mm256_min_epi16(_mm256_srli_epi16(_mm256_add_epi16(p0, four), 3), max127);
        let q1 = _mm256_min_epi16(_mm256_srli_epi16(_mm256_add_epi16(p1, four), 3), max127);
        let pk = _mm256_permute4x64_epi64(_mm256_packus_epi16(q0, q1), 0b11_01_10_00);
        _mm256_storeu_si256(src_u8.as_mut_ptr().cast(), pk);
    }
}

#[cfg(all(
    not(target_feature = "avx2"),
    feature = "direct-emb-i8",
    feature = "direct-l2-i8",
    any(feature = "nn-full-14", feature = "nn-cap8-14")
))]
#[inline]
fn unshared_l1_u8_64_pw(
    emb8: &[[i8; 16]],
    current: &[u16],
    base: &[i32; 128],
    src_u8: &mut [u8; 64],
) {
    let mut acc = [0i16; 64];
    for (p, &off) in NN_OFFSETS.iter().enumerate() {
        for r in 0..4 {
            let idx = (r * NN_WEIGHT_COUNT + off + usize::from(current[p * 4 + r])) * 4;
            for c in 0..4 {
                for k in 0..16 {
                    acc[c * 16 + k] = acc[c * 16 + k].wrapping_add(i16::from(emb8[idx + c][k]));
                }
            }
        }
    }
    for j in 0..32 {
        let c0 = (base[j] + (i32::from(acc[j]) << 3)).clamp(0, ORIENTED_Q_SCALE);
        let c1 = (base[32 + j] + (i32::from(acc[32 + j]) << 3)).clamp(0, ORIENTED_Q_SCALE);
        let prod = (c0 * c1 + Q_HALF) >> ORIENTED_Q_SHIFT;
        src_u8[j] = ((prod + 4) >> 3).clamp(0, 127) as u8;
    }
}

#[cfg(all(
    target_feature = "avx2",
    feature = "direct-emb-i8",
    feature = "direct-l2-i8",
    any(feature = "nn-full-14", feature = "nn-cap8-14")
))]
#[inline]
fn unshared_l1_u8_128_pw(
    emb8: &[[i8; 16]],
    current: &[u16],
    base: &[i32; 128],
    src_u8: &mut [u8; 64],
) {
    use std::arch::x86_64::*;
    assert!(emb8.len() >= NN_WEIGHT_COUNT * 4 * 8 && current.len() >= NN_FEATURE_COUNT);
    // SAFETY: AVX2 enabled; `((r * NN_WEIGHT_COUNT + NN_OFFSETS[p] + current[p * 4 + r]) * 8 + 7) < emb8.len()`.
    unsafe {
        let ptr = emb8.as_ptr();
        let cur = current.as_ptr();
        let zero = _mm256_setzero_si256();
        let (mut a0, mut a1, mut a2, mut a3) = (zero, zero, zero, zero);
        let (mut a4, mut a5, mut a6, mut a7) = (zero, zero, zero, zero);
        for (p, &off) in NN_OFFSETS.iter().enumerate() {
            if p + 2 < NN_PATTERN_COUNT {
                let pf = p + 2;
                let off_pf = NN_OFFSETS[pf];
                for r in 0..4 {
                    let qp =
                        ptr.add((r * NN_WEIGHT_COUNT + off_pf + usize::from(*cur.add(pf * 4 + r))) * 8);
                    _mm_prefetch::<_MM_HINT_T0>(qp.cast());
                    _mm_prefetch::<_MM_HINT_T0>(qp.add(4).cast());
                }
            }
            for r in 0..4 {
                let q = ptr.add((r * NN_WEIGHT_COUNT + off + usize::from(*cur.add(p * 4 + r))) * 8);
                a0 = _mm256_add_epi16(a0, _mm256_cvtepi8_epi16(_mm_loadu_si128(q.cast())));
                a1 = _mm256_add_epi16(a1, _mm256_cvtepi8_epi16(_mm_loadu_si128(q.add(1).cast())));
                a2 = _mm256_add_epi16(a2, _mm256_cvtepi8_epi16(_mm_loadu_si128(q.add(2).cast())));
                a3 = _mm256_add_epi16(a3, _mm256_cvtepi8_epi16(_mm_loadu_si128(q.add(3).cast())));
                a4 = _mm256_add_epi16(a4, _mm256_cvtepi8_epi16(_mm_loadu_si128(q.add(4).cast())));
                a5 = _mm256_add_epi16(a5, _mm256_cvtepi8_epi16(_mm_loadu_si128(q.add(5).cast())));
                a6 = _mm256_add_epi16(a6, _mm256_cvtepi8_epi16(_mm_loadu_si128(q.add(6).cast())));
                a7 = _mm256_add_epi16(a7, _mm256_cvtepi8_epi16(_mm_loadu_si128(q.add(7).cast())));
            }
        }
        let bp = base.as_ptr();
        let q_scale_16 = _mm256_set1_epi16(ORIENTED_Q_SCALE as i16);
        let four = _mm256_set1_epi16(4);
        let max127 = _mm256_set1_epi16(127);
        let crelu = |a_raw: __m256i, off: usize| -> __m256i {
            let bl = _mm256_loadu_si256(bp.add(off).cast());
            let bh = _mm256_loadu_si256(bp.add(off + 8).cast());
            let a = _mm256_slli_epi16(a_raw, 3);
            let pl = _mm256_add_epi32(bl, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a)));
            let ph = _mm256_add_epi32(bh, _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(a)));
            let p = _mm256_permute4x64_epi64(_mm256_packs_epi32(pl, ph), 0b11_01_10_00);
            _mm256_min_epi16(_mm256_max_epi16(p, zero), q_scale_16)
        };
        let c0 = crelu(a0, 0);
        let c1 = crelu(a1, 16);
        let c2 = crelu(a2, 32);
        let c3 = crelu(a3, 48);
        let c4 = crelu(a4, 64);
        let c5 = crelu(a5, 80);
        let c6 = crelu(a6, 96);
        let c7 = crelu(a7, 112);
        let p0 = _mm256_mulhrs_epi16(_mm256_slli_epi16(c0, 3), _mm256_slli_epi16(c4, 2));
        let p1 = _mm256_mulhrs_epi16(_mm256_slli_epi16(c1, 3), _mm256_slli_epi16(c5, 2));
        let p2 = _mm256_mulhrs_epi16(_mm256_slli_epi16(c2, 3), _mm256_slli_epi16(c6, 2));
        let p3 = _mm256_mulhrs_epi16(_mm256_slli_epi16(c3, 3), _mm256_slli_epi16(c7, 2));
        let q0 = _mm256_min_epi16(_mm256_srli_epi16(_mm256_add_epi16(p0, four), 3), max127);
        let q1 = _mm256_min_epi16(_mm256_srli_epi16(_mm256_add_epi16(p1, four), 3), max127);
        let q2 = _mm256_min_epi16(_mm256_srli_epi16(_mm256_add_epi16(p2, four), 3), max127);
        let q3 = _mm256_min_epi16(_mm256_srli_epi16(_mm256_add_epi16(p3, four), 3), max127);
        let pk0 = _mm256_permute4x64_epi64(_mm256_packus_epi16(q0, q1), 0b11_01_10_00);
        let pk1 = _mm256_permute4x64_epi64(_mm256_packus_epi16(q2, q3), 0b11_01_10_00);
        _mm256_storeu_si256(src_u8.as_mut_ptr().cast(), pk0);
        _mm256_storeu_si256(src_u8.as_mut_ptr().add(32).cast(), pk1);
    }
}

#[cfg(all(
    not(target_feature = "avx2"),
    feature = "direct-emb-i8",
    feature = "direct-l2-i8",
    any(feature = "nn-full-14", feature = "nn-cap8-14")
))]
#[inline]
fn unshared_l1_u8_128_pw(
    emb8: &[[i8; 16]],
    current: &[u16],
    base: &[i32; 128],
    src_u8: &mut [u8; 64],
) {
    let mut acc = [0i16; 128];
    for (p, &off) in NN_OFFSETS.iter().enumerate() {
        for r in 0..4 {
            let idx = (r * NN_WEIGHT_COUNT + off + usize::from(current[p * 4 + r])) * 8;
            for c in 0..8 {
                for k in 0..16 {
                    acc[c * 16 + k] = acc[c * 16 + k].wrapping_add(i16::from(emb8[idx + c][k]));
                }
            }
        }
    }
    for j in 0..64 {
        let c0 = (base[j] + (i32::from(acc[j]) << 3)).clamp(0, ORIENTED_Q_SCALE);
        let c1 = (base[64 + j] + (i32::from(acc[64 + j]) << 3)).clamp(0, ORIENTED_Q_SCALE);
        let prod = (c0 * c1 + Q_HALF) >> ORIENTED_Q_SHIFT;
        src_u8[j] = ((prod + 4) >> 3).clamp(0, 127) as u8;
    }
}

/// Single-direction Layer 2 (`src_block -> 32`, SCReLU) + Output for unshared architectures.
#[cfg(all(
    target_feature = "avx2",
    feature = "direct-emb-i8",
    feature = "direct-l2-i8",
    any(feature = "nn-full-14", feature = "nn-cap8-14")
))]
#[inline]
#[allow(clippy::too_many_arguments)]
fn unshared_layer2_32_and_out_u8(
    src_u8: &[u8; 64],
    src_block: usize,
    w2_i8: &[i8],
    w2_scale: i32,
    b2_base: &[i32; 32],
    output_i16_pack_ext: &[i16; 80],
    _output_i16_ext: &[i16; 80],
    bias: i32,
) -> i32 {
    use std::arch::x86_64::*;
    // SAFETY: AVX2 enabled; `w2_i8` has `src_block * 32` bytes (`src_block / 4` quads of 128 bytes).
    unsafe {
        let zero = _mm256_setzero_si256();
        let (mut a0, mut a1, mut a2, mut a3) = (zero, zero, zero, zero);
        let sp = src_u8.as_ptr();
        let mut wp = w2_i8.as_ptr();
        for q in 0..(src_block / 4) {
            let pv = _mm256_set1_epi32(sp.add(4 * q).cast::<i32>().read_unaligned());
            let w0 = _mm256_loadu_si256(wp.cast());
            let w1 = _mm256_loadu_si256(wp.add(32).cast());
            let w2 = _mm256_loadu_si256(wp.add(64).cast());
            let w3 = _mm256_loadu_si256(wp.add(96).cast());
            wp = wp.add(128);
            a0 = dpbusd_acc_u8_i8(a0, pv, w0);
            a1 = dpbusd_acc_u8_i8(a1, pv, w1);
            a2 = dpbusd_acc_u8_i8(a2, pv, w2);
            a3 = dpbusd_acc_u8_i8(a3, pv, w3);
        }
        let scale_v = _mm256_set1_epi32(w2_scale);
        let half64 = _mm256_set1_epi32(64);
        let q_scale_16 = _mm256_set1_epi16(ORIENTED_Q_SCALE as i16);
        let bp = b2_base.as_ptr();
        let screlu_dot = |lo: __m256i, hi: __m256i, b_off: usize, out_off: usize| -> __m256i {
            let b_lo = _mm256_loadu_si256(bp.add(b_off).cast());
            let b_hi = _mm256_loadu_si256(bp.add(b_off + 8).cast());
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
            let ov = _mm256_loadu_si256(output_i16_pack_ext.as_ptr().add(out_off).cast());
            _mm256_madd_epi16(h, ov)
        };
        let prod = _mm256_add_epi32(screlu_dot(a0, a1, 0, 0), screlu_dot(a2, a3, 16, 16));
        let lo128 = _mm256_castsi256_si128(prod);
        let hi128 = _mm256_extracti128_si256::<1>(prod);
        let s4 = _mm_add_epi32(lo128, hi128);
        let s2 = _mm_add_epi32(s4, _mm_srli_si128::<8>(s4));
        let s1 = _mm_add_epi32(s2, _mm_srli_si128::<4>(s2));
        bias + ((_mm_cvtsi128_si32(s1) + Q_HALF) >> ORIENTED_Q_SHIFT)
    }
}

#[cfg(all(
    not(target_feature = "avx2"),
    feature = "direct-emb-i8",
    feature = "direct-l2-i8",
    any(feature = "nn-full-14", feature = "nn-cap8-14")
))]
#[inline]
#[allow(clippy::too_many_arguments)]
fn unshared_layer2_32_and_out_u8(
    src_u8: &[u8; 64],
    src_block: usize,
    w2_i8: &[i8],
    w2_scale: i32,
    b2_base: &[i32; 32],
    _output_i16_pack_ext: &[i16; 80],
    output_i16_ext: &[i16; 80],
    bias: i32,
) -> i32 {
    let mut acc = [0i32; 32];
    for q in 0..(src_block / 4) {
        let w = &w2_i8[q * 128..q * 128 + 128];
        for j in 0..32 {
            acc[j] += i32::from(src_u8[4 * q]) * i32::from(w[4 * j])
                + i32::from(src_u8[4 * q + 1]) * i32::from(w[4 * j + 1])
                + i32::from(src_u8[4 * q + 2]) * i32::from(w[4 * j + 2])
                + i32::from(src_u8[4 * q + 3]) * i32::from(w[4 * j + 3]);
        }
    }
    let mut sum = 0i32;
    for j in 0..32 {
        let pre = b2_base[j] + ((acc[j] * w2_scale + 64) >> 7);
        sum += i32::from(screlu_i16(pre)) * i32::from(output_i16_ext[j]);
    }
    bias + ((sum + Q_HALF) >> ORIENTED_Q_SHIFT)
}

/// Unshared 128-dim L1 -> Pairwise(64) -> Direct Output (no L2) using `i8` embeddings.
#[cfg(all(
    target_feature = "avx2",
    feature = "direct-emb-i8",
    feature = "direct-l2-i8",
    any(feature = "nn-full-14", feature = "nn-cap8-14")
))]
#[inline]
fn unshared_l1_direct_out_128_pw(
    emb8: &[[i8; 16]],
    current: &[u16],
    base: &[i32; 128],
    output_i16_ext: &[i16; 80],
    bias: i32,
) -> i32 {
    use std::arch::x86_64::*;
    assert!(emb8.len() >= NN_WEIGHT_COUNT * 4 * 8 && current.len() >= NN_FEATURE_COUNT);
    // SAFETY: AVX2 enabled; `((r * NN_WEIGHT_COUNT + NN_OFFSETS[p] + current[p * 4 + r]) * 8 + 7) < emb8.len()`.
    unsafe {
        let ptr = emb8.as_ptr();
        let cur = current.as_ptr();
        let zero = _mm256_setzero_si256();
        let (mut a0, mut a1, mut a2, mut a3) = (zero, zero, zero, zero);
        let (mut a4, mut a5, mut a6, mut a7) = (zero, zero, zero, zero);
        for (p, &off) in NN_OFFSETS.iter().enumerate() {
            if p + 2 < NN_PATTERN_COUNT {
                let pf = p + 2;
                let off_pf = NN_OFFSETS[pf];
                for r in 0..4 {
                    let qp =
                        ptr.add((r * NN_WEIGHT_COUNT + off_pf + usize::from(*cur.add(pf * 4 + r))) * 8);
                    _mm_prefetch::<_MM_HINT_T0>(qp.cast());
                    _mm_prefetch::<_MM_HINT_T0>(qp.add(4).cast());
                }
            }
            for r in 0..4 {
                let q = ptr.add((r * NN_WEIGHT_COUNT + off + usize::from(*cur.add(p * 4 + r))) * 8);
                a0 = _mm256_add_epi16(a0, _mm256_cvtepi8_epi16(_mm_loadu_si128(q.cast())));
                a1 = _mm256_add_epi16(a1, _mm256_cvtepi8_epi16(_mm_loadu_si128(q.add(1).cast())));
                a2 = _mm256_add_epi16(a2, _mm256_cvtepi8_epi16(_mm_loadu_si128(q.add(2).cast())));
                a3 = _mm256_add_epi16(a3, _mm256_cvtepi8_epi16(_mm_loadu_si128(q.add(3).cast())));
                a4 = _mm256_add_epi16(a4, _mm256_cvtepi8_epi16(_mm_loadu_si128(q.add(4).cast())));
                a5 = _mm256_add_epi16(a5, _mm256_cvtepi8_epi16(_mm_loadu_si128(q.add(5).cast())));
                a6 = _mm256_add_epi16(a6, _mm256_cvtepi8_epi16(_mm_loadu_si128(q.add(6).cast())));
                a7 = _mm256_add_epi16(a7, _mm256_cvtepi8_epi16(_mm_loadu_si128(q.add(7).cast())));
            }
        }
        let bp = base.as_ptr();
        let q_scale_16 = _mm256_set1_epi16(ORIENTED_Q_SCALE as i16);
        let crelu = |a_raw: __m256i, off: usize| -> __m256i {
            let bl = _mm256_loadu_si256(bp.add(off).cast());
            let bh = _mm256_loadu_si256(bp.add(off + 8).cast());
            let a = _mm256_slli_epi16(a_raw, 3);
            let pl = _mm256_add_epi32(bl, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a)));
            let ph = _mm256_add_epi32(bh, _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(a)));
            let p = _mm256_permute4x64_epi64(_mm256_packs_epi32(pl, ph), 0b11_01_10_00);
            _mm256_min_epi16(_mm256_max_epi16(p, zero), q_scale_16)
        };
        let p0 = _mm256_mulhrs_epi16(
            _mm256_slli_epi16(crelu(a0, 0), 3),
            _mm256_slli_epi16(crelu(a4, 64), 2),
        );
        let p1 = _mm256_mulhrs_epi16(
            _mm256_slli_epi16(crelu(a1, 16), 3),
            _mm256_slli_epi16(crelu(a5, 80), 2),
        );
        let p2 = _mm256_mulhrs_epi16(
            _mm256_slli_epi16(crelu(a2, 32), 3),
            _mm256_slli_epi16(crelu(a6, 96), 2),
        );
        let p3 = _mm256_mulhrs_epi16(
            _mm256_slli_epi16(crelu(a3, 48), 3),
            _mm256_slli_epi16(crelu(a7, 112), 2),
        );
        let op = output_i16_ext.as_ptr();
        let d0 = _mm256_madd_epi16(p0, _mm256_loadu_si256(op.cast()));
        let d1 = _mm256_madd_epi16(p1, _mm256_loadu_si256(op.add(16).cast()));
        let d2 = _mm256_madd_epi16(p2, _mm256_loadu_si256(op.add(32).cast()));
        let d3 = _mm256_madd_epi16(p3, _mm256_loadu_si256(op.add(48).cast()));
        let prod = _mm256_add_epi32(_mm256_add_epi32(d0, d1), _mm256_add_epi32(d2, d3));
        let lo128 = _mm256_castsi256_si128(prod);
        let hi128 = _mm256_extracti128_si256::<1>(prod);
        let s4 = _mm_add_epi32(lo128, hi128);
        let s2 = _mm_add_epi32(s4, _mm_srli_si128::<8>(s4));
        let s1 = _mm_add_epi32(s2, _mm_srli_si128::<4>(s2));
        bias + ((_mm_cvtsi128_si32(s1) + Q_HALF) >> ORIENTED_Q_SHIFT)
    }
}

#[cfg(all(
    not(target_feature = "avx2"),
    feature = "direct-emb-i8",
    feature = "direct-l2-i8",
    any(feature = "nn-full-14", feature = "nn-cap8-14")
))]
#[inline]
fn unshared_l1_direct_out_128_pw(
    emb8: &[[i8; 16]],
    current: &[u16],
    base: &[i32; 128],
    output_i16_ext: &[i16; 80],
    bias: i32,
) -> i32 {
    let mut acc = [0i16; 128];
    for (p, &off) in NN_OFFSETS.iter().enumerate() {
        for r in 0..4 {
            let idx = (r * NN_WEIGHT_COUNT + off + usize::from(current[p * 4 + r])) * 8;
            for c in 0..8 {
                for k in 0..16 {
                    acc[c * 16 + k] = acc[c * 16 + k].wrapping_add(i16::from(emb8[idx + c][k]));
                }
            }
        }
    }
    let mut sum = 0i32;
    for j in 0..64 {
        let c0 = (base[j] + (i32::from(acc[j]) << 3)).clamp(0, ORIENTED_Q_SCALE);
        let c1 = (base[64 + j] + (i32::from(acc[64 + j]) << 3)).clamp(0, ORIENTED_Q_SCALE);
        let prod = (c0 * c1 + Q_HALF) >> ORIENTED_Q_SHIFT;
        sum += prod * i32::from(output_i16_ext[j]);
    }
    bias + ((sum + Q_HALF) >> ORIENTED_Q_SHIFT)
}

/// Exact `i16` fallback for Layer 2 (`second == 32`) and Layer 3 (`third > 0`) architectures,
/// matching `forward_impl` bit-for-bit.
#[inline]
fn eval_l2_l3_i16(a: OrientedArchitecture, head: &[i16], src: &[i16], src_b: usize) -> i32 {
    let l = a.layout();
    let second = a.second();
    let mut hidden2 = [0i16; 128];
    for r in 0..4 {
        let mut acc = [0i32; 32];
        for k in 0..src_b * 4 {
            let x = i32::from(src[r * src_b + k]);
            for (s, &w) in acc[..second]
                .iter_mut()
                .zip(&head[l.w2 + k * second..][..second])
            {
                *s += x * i32::from(w);
            }
        }
        for j in 0..second {
            let pre = i32::from(head[l.b2 + j]) + ((acc[j] + Q_HALF) >> ORIENTED_Q_SHIFT);
            hidden2[r * second + j] = if a.third() > 0 {
                pre.clamp(0, ORIENTED_Q_SCALE) as i16
            } else {
                screlu_i16(pre)
            };
        }
    }
    let mut raw = i32::from(head[l.bias]);
    let third = a.third();
    if third == 0 {
        for r in 0..4 {
            let sum: i32 = hidden2[r * second..][..second]
                .iter()
                .zip(&head[l.output..][..second])
                .map(|(&h, &w)| i32::from(h) * i32::from(w))
                .sum();
            raw += (sum + Q_HALF) >> ORIENTED_Q_SHIFT;
        }
        return raw;
    }
    if a.is_l3_pool() {
        let mut pool = [0i16; 32];
        for j in 0..second {
            let h0 = i32::from(hidden2[j]);
            let h1 = i32::from(hidden2[second + j]);
            let h2 = i32::from(hidden2[2 * second + j]);
            let h3 = i32::from(hidden2[3 * second + j]);
            pool[j] = ((h0 + h1 + h2 + h3 + 2) >> 2) as i16;
            pool[second + j] = h0.max(h1).max(h2).max(h3) as i16;
        }
        let mut acc = [0i32; 64];
        for (k, &pv) in pool.iter().enumerate().take(second * 2) {
            let x = i32::from(pv);
            for (s, &w) in acc[..third]
                .iter_mut()
                .zip(&head[l.w3 + k * third..][..third])
            {
                *s += x * i32::from(w);
            }
        }
        let mut l3_sum = 0i32;
        for j in 0..third {
            let pre3 = i32::from(head[l.b3 + j]) + ((acc[j] + Q_HALF) >> ORIENTED_Q_SHIFT);
            l3_sum += i32::from(screlu_i16(pre3)) * i32::from(head[l.output + j]);
        }
        raw += (l3_sum + Q_HALF) >> ORIENTED_Q_SHIFT;
        if a.has_l2_skip() {
            for r in 0..4 {
                let sum: i32 = src[r * src_b..][..src_b]
                    .iter()
                    .zip(&head[l.output + third..][..src_b])
                    .map(|(&h, &w)| i32::from(h) * i32::from(w))
                    .sum();
                raw += (sum + Q_HALF) >> ORIENTED_Q_SHIFT;
            }
        }
    } else {
        for r in 0..4 {
            let mut acc = [0i32; 16];
            for k in 0..second * 4 {
                let x = i32::from(hidden2[((k / second + r) % 4) * second + k % second]);
                for (s, &w) in acc[..third]
                    .iter_mut()
                    .zip(&head[l.w3 + k * third..][..third])
                {
                    *s += x * i32::from(w);
                }
            }
            let mut sum = 0i32;
            for j in 0..third {
                let pre3 = i32::from(head[l.b3 + j]) + ((acc[j] + Q_HALF) >> ORIENTED_Q_SHIFT);
                sum += i32::from(screlu_i16(pre3)) * i32::from(head[l.output + j]);
            }
            if a.has_l2_skip() {
                sum += src[r * src_b..][..src_b]
                    .iter()
                    .zip(&head[l.output + third..][..src_b])
                    .map(|(&h, &w)| i32::from(h) * i32::from(w))
                    .sum::<i32>();
            }
            raw += (sum + Q_HALF) >> ORIENTED_Q_SHIFT;
        }
    }
    raw
}

/// Fast `u8 × i8` (`vpdpbusd`) Layer 2 (`64 -> 16×4`) + C4 cyclic Layer 3 (`64 -> 16×4`)
/// + L2 skip -> Output (`Direct128PwL3_16`).
#[cfg(all(
    target_feature = "avx2",
    feature = "direct-emb-i8",
    feature = "direct-l2-i8",
    any(feature = "nn-full-14", feature = "nn-cap8-14")
))]
#[inline]
#[allow(clippy::too_many_arguments)]
fn layer2_l3_and_out_16_u8(
    src_u8: &[u8],
    w2_i8: &[i8],
    w2_scale: i32,
    b2_base: &[i32],
    w3_i8: &[i8],
    w3_scale: i32,
    b3_base: &[i32],
    out_pack_ext: &[i16; 80],
    out_ext: &[i16; 80],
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
        let s1 = s0.add(16);
        let s2 = s0.add(32);
        let s3 = s0.add(48);
        let mut wp = w2_i8.as_ptr();
        for q in 0..16 {
            let w_lo = _mm256_loadu_si256(wp.cast());
            let w_hi = _mm256_loadu_si256(wp.add(32).cast());
            wp = wp.add(64);
            let p0 = _mm256_set1_epi32(s0.add(4 * q).cast::<i32>().read_unaligned());
            let p1 = _mm256_set1_epi32(s1.add(4 * q).cast::<i32>().read_unaligned());
            let p2 = _mm256_set1_epi32(s2.add(4 * q).cast::<i32>().read_unaligned());
            let p3 = _mm256_set1_epi32(s3.add(4 * q).cast::<i32>().read_unaligned());
            a0_lo = dpbusd_acc_u8_i8(a0_lo, p0, w_lo);
            a0_hi = dpbusd_acc_u8_i8(a0_hi, p0, w_hi);
            a1_lo = dpbusd_acc_u8_i8(a1_lo, p1, w_lo);
            a1_hi = dpbusd_acc_u8_i8(a1_hi, p1, w_hi);
            a2_lo = dpbusd_acc_u8_i8(a2_lo, p2, w_lo);
            a2_hi = dpbusd_acc_u8_i8(a2_hi, p2, w_hi);
            a3_lo = dpbusd_acc_u8_i8(a3_lo, p3, w_lo);
            a3_hi = dpbusd_acc_u8_i8(a3_hi, p3, w_hi);
        }
        let b2_lo = _mm256_loadu_si256(b2_base.as_ptr().cast());
        let b2_hi = _mm256_loadu_si256(b2_base.as_ptr().add(8).cast());
        let scale2 = _mm256_set1_epi32(w2_scale);
        let half64 = _mm256_set1_epi32(64);
        let q_scale_16 = _mm256_set1_epi16(ORIENTED_Q_SCALE as i16);
        let four = _mm256_set1_epi16(4);
        let max127 = _mm256_set1_epi16(127);
        let out_skip_vec = _mm256_loadu_si256(out_ext.as_ptr().add(16).cast());
        let mut h2_u8 = [0u8; 16 * 7];
        let mut skip_prods = [zero; 4];
        let dirs = [(a0_lo, a0_hi), (a1_lo, a1_hi), (a2_lo, a2_hi), (a3_lo, a3_hi)];
        for (r, (lo, hi)) in dirs.into_iter().enumerate() {
            let pre_lo = _mm256_add_epi32(
                b2_lo,
                _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(lo, scale2), half64), 7),
            );
            let pre_hi = _mm256_add_epi32(
                b2_hi,
                _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(hi, scale2), half64), 7),
            );
            // L2 uses CReLU (not SqrCReLU) so signals don't collapse before L3.
            let p_nat = _mm256_permute4x64_epi64(_mm256_packs_epi32(pre_lo, pre_hi), 0b11_01_10_00);
            let c_nat = _mm256_min_epi16(_mm256_max_epi16(p_nat, zero), q_scale_16);
            let q = _mm256_min_epi16(_mm256_srli_epi16(_mm256_add_epi16(c_nat, four), 3), max127);
            let pk = _mm256_permute4x64_epi64(_mm256_packus_epi16(q, q), 0b11_01_10_00);
            let v128 = _mm256_castsi256_si128(pk);
            _mm_storeu_si128(h2_u8.as_mut_ptr().add(r * 16).cast(), v128);
            if r < 3 {
                _mm_storeu_si128(h2_u8.as_mut_ptr().add((r + 4) * 16).cast(), v128);
            }
            // L1 -> output skip directly from src_u8[r * 16..].
            let src16 = _mm256_slli_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128(s0.add(r * 16).cast())), 3);
            skip_prods[r] = _mm256_madd_epi16(src16, out_skip_vec);
        }
        // Layer 3 (64 -> 16×4)
        let (mut c0_lo, mut c0_hi) = (zero, zero);
        let (mut c1_lo, mut c1_hi) = (zero, zero);
        let (mut c2_lo, mut c2_hi) = (zero, zero);
        let (mut c3_lo, mut c3_hi) = (zero, zero);
        let h0 = h2_u8.as_ptr();
        let h1 = h0.add(16);
        let h2 = h0.add(32);
        let h3 = h0.add(48);
        let mut wp3 = w3_i8.as_ptr();
        for q in 0..16 {
            let w_lo = _mm256_loadu_si256(wp3.cast());
            let w_hi = _mm256_loadu_si256(wp3.add(32).cast());
            wp3 = wp3.add(64);
            let p0 = _mm256_set1_epi32(h0.add(4 * q).cast::<i32>().read_unaligned());
            let p1 = _mm256_set1_epi32(h1.add(4 * q).cast::<i32>().read_unaligned());
            let p2 = _mm256_set1_epi32(h2.add(4 * q).cast::<i32>().read_unaligned());
            let p3 = _mm256_set1_epi32(h3.add(4 * q).cast::<i32>().read_unaligned());
            c0_lo = dpbusd_acc_u8_i8(c0_lo, p0, w_lo);
            c0_hi = dpbusd_acc_u8_i8(c0_hi, p0, w_hi);
            c1_lo = dpbusd_acc_u8_i8(c1_lo, p1, w_lo);
            c1_hi = dpbusd_acc_u8_i8(c1_hi, p1, w_hi);
            c2_lo = dpbusd_acc_u8_i8(c2_lo, p2, w_lo);
            c2_hi = dpbusd_acc_u8_i8(c2_hi, p2, w_hi);
            c3_lo = dpbusd_acc_u8_i8(c3_lo, p3, w_lo);
            c3_hi = dpbusd_acc_u8_i8(c3_hi, p3, w_hi);
        }
        let b3_lo = _mm256_loadu_si256(b3_base.as_ptr().cast());
        let b3_hi = _mm256_loadu_si256(b3_base.as_ptr().add(8).cast());
        let scale3 = _mm256_set1_epi32(w3_scale);
        let out_l3_vec = _mm256_loadu_si256(out_pack_ext.as_ptr().cast());
        let screlu_dot3 = |lo: __m256i, hi: __m256i, skip: __m256i| -> __m256i {
            let pre_lo = _mm256_add_epi32(
                b3_lo,
                _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(lo, scale3), half64), 7),
            );
            let pre_hi = _mm256_add_epi32(
                b3_hi,
                _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(hi, scale3), half64), 7),
            );
            let p = _mm256_packs_epi32(pre_lo, pre_hi);
            let c = _mm256_min_epi16(_mm256_max_epi16(p, zero), q_scale_16);
            let h = _mm256_mulhrs_epi16(_mm256_slli_epi16(c, 3), _mm256_slli_epi16(c, 2));
            _mm256_add_epi32(_mm256_madd_epi16(h, out_l3_vec), skip)
        };
        let prod0 = screlu_dot3(c0_lo, c0_hi, skip_prods[0]);
        let prod1 = screlu_dot3(c1_lo, c1_hi, skip_prods[1]);
        let prod2 = screlu_dot3(c2_lo, c2_hi, skip_prods[2]);
        let prod3 = screlu_dot3(c3_lo, c3_hi, skip_prods[3]);
        let t01 = _mm256_hadd_epi32(prod0, prod1);
        let t23 = _mm256_hadd_epi32(prod2, prod3);
        let t = _mm256_hadd_epi32(t01, t23);
        let sums = _mm_add_epi32(
            _mm256_castsi256_si128(t),
            _mm256_extracti128_si256(t, 1),
        );
        let q = _mm_srai_epi32(_mm_add_epi32(sums, _mm_set1_epi32(Q_HALF)), ORIENTED_Q_SHIFT);
        let q2 = _mm_add_epi32(q, _mm_srli_si128::<8>(q));
        let q1 = _mm_add_epi32(q2, _mm_srli_si128::<4>(q2));
        bias + _mm_cvtsi128_si32(q1)
    }
}

#[cfg(all(
    not(target_feature = "avx2"),
    feature = "direct-emb-i8",
    feature = "direct-l2-i8",
    any(feature = "nn-full-14", feature = "nn-cap8-14")
))]
#[inline]
#[allow(clippy::too_many_arguments)]
fn layer2_l3_and_out_16_u8(
    src_u8: &[u8],
    w2_i8: &[i8],
    w2_scale: i32,
    b2_base: &[i32],
    w3_i8: &[i8],
    w3_scale: i32,
    b3_base: &[i32],
    _out_pack_ext: &[i16; 80],
    out_ext: &[i16; 80],
    bias: i32,
) -> i32 {
    let mut acc = [[0i32; 16]; 4];
    for q in 0..16 {
        let w = &w2_i8[q * 64..q * 64 + 64];
        for r in 0..4 {
            let base = r * 16 + 4 * q;
            for j in 0..16 {
                acc[r][j] += i32::from(src_u8[base]) * i32::from(w[4 * j])
                    + i32::from(src_u8[base + 1]) * i32::from(w[4 * j + 1])
                    + i32::from(src_u8[base + 2]) * i32::from(w[4 * j + 2])
                    + i32::from(src_u8[base + 3]) * i32::from(w[4 * j + 3]);
            }
        }
    }
    let mut h2_u8 = [0u8; 16 * 7];
    for r in 0..4 {
        for j in 0..16 {
            let pre = b2_base[j] + ((acc[r][j] * w2_scale + 64) >> 7);
            let h = pre.clamp(0, ORIENTED_Q_SCALE) as i16;
            let u = ((h + 4) >> 3).clamp(0, 127) as u8;
            h2_u8[r * 16 + j] = u;
            if r < 3 {
                h2_u8[(r + 4) * 16 + j] = u;
            }
        }
    }
    let mut acc3 = [[0i32; 16]; 4];
    for q in 0..16 {
        let w = &w3_i8[q * 64..q * 64 + 64];
        for r in 0..4 {
            let base = r * 16 + 4 * q;
            for j in 0..16 {
                acc3[r][j] += i32::from(h2_u8[base]) * i32::from(w[4 * j])
                    + i32::from(h2_u8[base + 1]) * i32::from(w[4 * j + 1])
                    + i32::from(h2_u8[base + 2]) * i32::from(w[4 * j + 2])
                    + i32::from(h2_u8[base + 3]) * i32::from(w[4 * j + 3]);
            }
        }
    }
    let mut raw = bias;
    for r in 0..4 {
        let mut sum = 0i32;
        for j in 0..16 {
            let pre3 = b3_base[j] + ((acc3[r][j] * w3_scale + 64) >> 7);
            sum += i32::from(screlu_i16(pre3)) * i32::from(out_ext[j]);
            sum += (i32::from(src_u8[r * 16 + j]) << 3) * i32::from(out_ext[16 + j]);
        }
        raw += (sum + Q_HALF) >> ORIENTED_Q_SHIFT;
    }
    raw
}

/// Fast `u8 × i8` (`vpdpbusd`) Layer 2 (`64 -> 16×4`) + rotation-invariant pool `[avg(16) || max(16)]`
/// + single-direction Layer 3 (`32 -> 64`) + L2 skip -> Output (`Direct128PwPool64`).
#[cfg(all(
    target_feature = "avx2",
    feature = "direct-emb-i8",
    feature = "direct-l2-i8",
    any(feature = "nn-full-14", feature = "nn-cap8-14")
))]
#[inline]
#[allow(clippy::too_many_arguments)]
fn layer2_pool64_and_out_u8(
    src_u8: &[u8],
    w2_i8: &[i8],
    w2_scale: i32,
    b2_base: &[i32],
    w3_i8: &[i8],
    w3_scale: i32,
    b3_base: &[i32],
    out_pack_ext: &[i16; 80],
    out_ext: &[i16; 80],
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
        let s1 = s0.add(16);
        let s2 = s0.add(32);
        let s3 = s0.add(48);
        let mut wp = w2_i8.as_ptr();
        for q in 0..16 {
            let w_lo = _mm256_loadu_si256(wp.cast());
            let w_hi = _mm256_loadu_si256(wp.add(32).cast());
            wp = wp.add(64);
            let p0 = _mm256_set1_epi32(s0.add(4 * q).cast::<i32>().read_unaligned());
            let p1 = _mm256_set1_epi32(s1.add(4 * q).cast::<i32>().read_unaligned());
            let p2 = _mm256_set1_epi32(s2.add(4 * q).cast::<i32>().read_unaligned());
            let p3 = _mm256_set1_epi32(s3.add(4 * q).cast::<i32>().read_unaligned());
            a0_lo = dpbusd_acc_u8_i8(a0_lo, p0, w_lo);
            a0_hi = dpbusd_acc_u8_i8(a0_hi, p0, w_hi);
            a1_lo = dpbusd_acc_u8_i8(a1_lo, p1, w_lo);
            a1_hi = dpbusd_acc_u8_i8(a1_hi, p1, w_hi);
            a2_lo = dpbusd_acc_u8_i8(a2_lo, p2, w_lo);
            a2_hi = dpbusd_acc_u8_i8(a2_hi, p2, w_hi);
            a3_lo = dpbusd_acc_u8_i8(a3_lo, p3, w_lo);
            a3_hi = dpbusd_acc_u8_i8(a3_hi, p3, w_hi);
        }
        let b2_lo = _mm256_loadu_si256(b2_base.as_ptr().cast());
        let b2_hi = _mm256_loadu_si256(b2_base.as_ptr().add(8).cast());
        let scale2 = _mm256_set1_epi32(w2_scale);
        let half64 = _mm256_set1_epi32(64);
        let q_scale_16 = _mm256_set1_epi16(ORIENTED_Q_SCALE as i16);
        let out_skip_vec = _mm256_loadu_si256(out_ext.as_ptr().add(64).cast());
        let mut h2_nat = [zero; 4];
        let mut skip_prods = [zero; 4];
        for (r, (lo, hi)) in [(a0_lo, a0_hi), (a1_lo, a1_hi), (a2_lo, a2_hi), (a3_lo, a3_hi)]
            .into_iter()
            .enumerate()
        {
            let pre_lo = _mm256_add_epi32(
                b2_lo,
                _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(lo, scale2), half64), 7),
            );
            let pre_hi = _mm256_add_epi32(
                b2_hi,
                _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(hi, scale2), half64), 7),
            );
            // L2 uses CReLU (not SqrCReLU) so pooled features don't collapse before L3.
            let p_nat = _mm256_permute4x64_epi64(_mm256_packs_epi32(pre_lo, pre_hi), 0b11_01_10_00);
            h2_nat[r] = _mm256_min_epi16(_mm256_max_epi16(p_nat, zero), q_scale_16);
            // L1 -> output skip directly from src_u8[r * 16..].
            let src16 = _mm256_slli_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128(s0.add(r * 16).cast())), 3);
            skip_prods[r] = _mm256_madd_epi16(src16, out_skip_vec);
        }
        // Horizontal sum of L2 skip per direction (bit-exact C4 rounding).
        let t01 = _mm256_hadd_epi32(skip_prods[0], skip_prods[1]);
        let t23 = _mm256_hadd_epi32(skip_prods[2], skip_prods[3]);
        let t = _mm256_hadd_epi32(t01, t23);
        let skip_sums = _mm_add_epi32(
            _mm256_castsi256_si128(t),
            _mm256_extracti128_si256(t, 1),
        );
        let sq = _mm_srai_epi32(_mm_add_epi32(skip_sums, _mm_set1_epi32(Q_HALF)), ORIENTED_Q_SHIFT);
        let sq2 = _mm_add_epi32(sq, _mm_srli_si128::<8>(sq));
        let sq1 = _mm_add_epi32(sq2, _mm_srli_si128::<4>(sq2));
        let skip_total = _mm_cvtsi128_si32(sq1);

        // Rotation-invariant pool: [avg(16) || max(16)] -> 32 u8 bytes.
        let sum01 = _mm256_add_epi16(h2_nat[0], h2_nat[1]);
        let sum23 = _mm256_add_epi16(h2_nat[2], h2_nat[3]);
        let avg = _mm256_srli_epi16(
            _mm256_add_epi16(_mm256_add_epi16(sum01, sum23), _mm256_set1_epi16(2)),
            2,
        );
        let mx = _mm256_max_epi16(
            _mm256_max_epi16(h2_nat[0], h2_nat[1]),
            _mm256_max_epi16(h2_nat[2], h2_nat[3]),
        );
        let four = _mm256_set1_epi16(4);
        let max127 = _mm256_set1_epi16(127);
        let q_avg = _mm256_min_epi16(_mm256_srli_epi16(_mm256_add_epi16(avg, four), 3), max127);
        let q_mx = _mm256_min_epi16(_mm256_srli_epi16(_mm256_add_epi16(mx, four), 3), max127);
        let pool_pk = _mm256_permute4x64_epi64(_mm256_packus_epi16(q_avg, q_mx), 0b11_01_10_00);
        let mut pool_u8 = [0u8; 32];
        _mm256_storeu_si256(pool_u8.as_mut_ptr().cast(), pool_pk);

        // Single-direction Layer 3: 32 -> 64 (8 quads × 8 ymm accumulators = 64 vpdpbusd!).
        let mut acc = [zero; 8];
        let mut wp3 = w3_i8.as_ptr();
        for q in 0..8 {
            let pv = _mm256_set1_epi32(pool_u8.as_ptr().add(4 * q).cast::<i32>().read_unaligned());
            for (k, a) in acc.iter_mut().enumerate() {
                let wv = _mm256_loadu_si256(wp3.add(k * 32).cast());
                *a = dpbusd_acc_u8_i8(*a, pv, wv);
            }
            wp3 = wp3.add(256);
        }
        let scale3 = _mm256_set1_epi32(w3_scale);
        let mut dot_sum = zero;
        for g in 0..4 {
            let b_lo = _mm256_loadu_si256(b3_base.as_ptr().add(g * 16).cast());
            let b_hi = _mm256_loadu_si256(b3_base.as_ptr().add(g * 16 + 8).cast());
            let pre_lo = _mm256_add_epi32(
                b_lo,
                _mm256_srai_epi32(
                    _mm256_add_epi32(_mm256_mullo_epi32(acc[g * 2], scale3), half64),
                    7,
                ),
            );
            let pre_hi = _mm256_add_epi32(
                b_hi,
                _mm256_srai_epi32(
                    _mm256_add_epi32(_mm256_mullo_epi32(acc[g * 2 + 1], scale3), half64),
                    7,
                ),
            );
            let p = _mm256_packs_epi32(pre_lo, pre_hi);
            let c = _mm256_min_epi16(_mm256_max_epi16(p, zero), q_scale_16);
            let h = _mm256_mulhrs_epi16(_mm256_slli_epi16(c, 3), _mm256_slli_epi16(c, 2));
            let ow = _mm256_loadu_si256(out_pack_ext.as_ptr().add(g * 16).cast());
            dot_sum = _mm256_add_epi32(dot_sum, _mm256_madd_epi16(h, ow));
        }
        let sum128 = _mm_add_epi32(
            _mm256_castsi256_si128(dot_sum),
            _mm256_extracti128_si256(dot_sum, 1),
        );
        let sum2 = _mm_add_epi32(sum128, _mm_srli_si128::<8>(sum128));
        let sum1 = _mm_add_epi32(sum2, _mm_srli_si128::<4>(sum2));
        let l3_total = (_mm_cvtsi128_si32(sum1) + Q_HALF) >> ORIENTED_Q_SHIFT;
        bias + skip_total + l3_total
    }
}

#[cfg(all(
    not(target_feature = "avx2"),
    feature = "direct-emb-i8",
    feature = "direct-l2-i8",
    any(feature = "nn-full-14", feature = "nn-cap8-14")
))]
#[inline]
#[allow(clippy::too_many_arguments)]
fn layer2_pool64_and_out_u8(
    src_u8: &[u8],
    w2_i8: &[i8],
    w2_scale: i32,
    b2_base: &[i32],
    w3_i8: &[i8],
    w3_scale: i32,
    b3_base: &[i32],
    _out_pack_ext: &[i16; 80],
    out_ext: &[i16; 80],
    bias: i32,
) -> i32 {
    let mut acc = [[0i32; 16]; 4];
    for q in 0..16 {
        let w = &w2_i8[q * 64..q * 64 + 64];
        for r in 0..4 {
            let base = r * 16 + 4 * q;
            for j in 0..16 {
                acc[r][j] += i32::from(src_u8[base]) * i32::from(w[4 * j])
                    + i32::from(src_u8[base + 1]) * i32::from(w[4 * j + 1])
                    + i32::from(src_u8[base + 2]) * i32::from(w[4 * j + 2])
                    + i32::from(src_u8[base + 3]) * i32::from(w[4 * j + 3]);
            }
        }
    }
    let mut h2 = [[0i16; 16]; 4];
    let mut raw = bias;
    for r in 0..4 {
        let mut skip = 0i32;
        for j in 0..16 {
            let pre = b2_base[j] + ((acc[r][j] * w2_scale + 64) >> 7);
            h2[r][j] = pre.clamp(0, ORIENTED_Q_SCALE) as i16;
            skip += (i32::from(src_u8[r * 16 + j]) << 3) * i32::from(out_ext[64 + j]);
        }
        raw += (skip + Q_HALF) >> ORIENTED_Q_SHIFT;
    }
    let mut pool_u8 = [0u8; 32];
    for j in 0..16 {
        let h0 = i32::from(h2[0][j]);
        let h1 = i32::from(h2[1][j]);
        let h2v = i32::from(h2[2][j]);
        let h3 = i32::from(h2[3][j]);
        let avg = (h0 + h1 + h2v + h3 + 2) >> 2;
        let mx = h0.max(h1).max(h2v).max(h3);
        pool_u8[j] = ((avg + 4) >> 3).clamp(0, 127) as u8;
        pool_u8[16 + j] = ((mx + 4) >> 3).clamp(0, 127) as u8;
    }
    let mut acc3 = [0i32; 64];
    for q in 0..8 {
        let w = &w3_i8[q * 256..q * 256 + 256];
        for j in 0..64 {
            acc3[j] += i32::from(pool_u8[4 * q]) * i32::from(w[4 * j])
                + i32::from(pool_u8[4 * q + 1]) * i32::from(w[4 * j + 1])
                + i32::from(pool_u8[4 * q + 2]) * i32::from(w[4 * j + 2])
                + i32::from(pool_u8[4 * q + 3]) * i32::from(w[4 * j + 3]);
        }
    }
    let mut l3_sum = 0i32;
    for j in 0..64 {
        let pre3 = b3_base[j] + ((acc3[j] * w3_scale + 64) >> 7);
        l3_sum += i32::from(screlu_i16(pre3)) * i32::from(out_ext[j]);
    }
    raw + ((l3_sum + Q_HALF) >> ORIENTED_Q_SHIFT)
}

/// Fast `u8 × i8` (`vpdpbusd`) Layer 2 (`64 -> 32×4`) + Output (`Direct128PwW2_32`).
#[cfg(all(
    target_feature = "avx2",
    feature = "direct-emb-i8",
    feature = "direct-l2-i8",
    any(feature = "nn-full-14", feature = "nn-cap8-14")
))]
#[inline]
#[allow(clippy::too_many_arguments)]
fn layer2_and_out_32_u8(
    src_u8: &[u8],
    w2_i8: &[i8],
    w2_scale: i32,
    b2_base: &[i32],
    out_pack_ext: &[i16; 80],
    _out_ext: &[i16; 80],
    bias: i32,
) -> i32 {
    use std::arch::x86_64::*;
    unsafe {
        let zero = _mm256_setzero_si256();
        let s0 = src_u8.as_ptr();
        let s1 = s0.add(16);
        let s2 = s0.add(32);
        let s3 = s0.add(48);
        let scale_v = _mm256_set1_epi32(w2_scale);
        let half64 = _mm256_set1_epi32(64);
        let q_scale_16 = _mm256_set1_epi16(ORIENTED_Q_SCALE as i16);
        let mut prods = [zero; 4];
        // Split 32 outputs into two 16-wide halves so all 8 accumulators stay in registers.
        for half in 0..2 {
            let (mut a0_lo, mut a0_hi) = (zero, zero);
            let (mut a1_lo, mut a1_hi) = (zero, zero);
            let (mut a2_lo, mut a2_hi) = (zero, zero);
            let (mut a3_lo, mut a3_hi) = (zero, zero);
            let mut wp = w2_i8.as_ptr().add(half * 64);
            for q in 0..16 {
                let w_lo = _mm256_loadu_si256(wp.cast());
                let w_hi = _mm256_loadu_si256(wp.add(32).cast());
                wp = wp.add(128);
                let p0 = _mm256_set1_epi32(s0.add(4 * q).cast::<i32>().read_unaligned());
                let p1 = _mm256_set1_epi32(s1.add(4 * q).cast::<i32>().read_unaligned());
                let p2 = _mm256_set1_epi32(s2.add(4 * q).cast::<i32>().read_unaligned());
                let p3 = _mm256_set1_epi32(s3.add(4 * q).cast::<i32>().read_unaligned());
                a0_lo = dpbusd_acc_u8_i8(a0_lo, p0, w_lo);
                a0_hi = dpbusd_acc_u8_i8(a0_hi, p0, w_hi);
                a1_lo = dpbusd_acc_u8_i8(a1_lo, p1, w_lo);
                a1_hi = dpbusd_acc_u8_i8(a1_hi, p1, w_hi);
                a2_lo = dpbusd_acc_u8_i8(a2_lo, p2, w_lo);
                a2_hi = dpbusd_acc_u8_i8(a2_hi, p2, w_hi);
                a3_lo = dpbusd_acc_u8_i8(a3_lo, p3, w_lo);
                a3_hi = dpbusd_acc_u8_i8(a3_hi, p3, w_hi);
            }
            let b_lo = _mm256_loadu_si256(b2_base.as_ptr().add(half * 16).cast());
            let b_hi = _mm256_loadu_si256(b2_base.as_ptr().add(half * 16 + 8).cast());
            let out_vec = _mm256_loadu_si256(out_pack_ext.as_ptr().add(half * 16).cast());
            for (r, (lo, hi)) in [(a0_lo, a0_hi), (a1_lo, a1_hi), (a2_lo, a2_hi), (a3_lo, a3_hi)]
                .into_iter()
                .enumerate()
            {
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
                prods[r] = _mm256_add_epi32(prods[r], _mm256_madd_epi16(h, out_vec));
            }
        }
        let t01 = _mm256_hadd_epi32(prods[0], prods[1]);
        let t23 = _mm256_hadd_epi32(prods[2], prods[3]);
        let t = _mm256_hadd_epi32(t01, t23);
        let sums = _mm_add_epi32(
            _mm256_castsi256_si128(t),
            _mm256_extracti128_si256(t, 1),
        );
        let q = _mm_srai_epi32(_mm_add_epi32(sums, _mm_set1_epi32(Q_HALF)), ORIENTED_Q_SHIFT);
        let q2 = _mm_add_epi32(q, _mm_srli_si128::<8>(q));
        let q1 = _mm_add_epi32(q2, _mm_srli_si128::<4>(q2));
        bias + _mm_cvtsi128_si32(q1)
    }
}

#[cfg(all(
    not(target_feature = "avx2"),
    feature = "direct-emb-i8",
    feature = "direct-l2-i8",
    any(feature = "nn-full-14", feature = "nn-cap8-14")
))]
#[inline]
#[allow(clippy::too_many_arguments)]
fn layer2_and_out_32_u8(
    src_u8: &[u8],
    w2_i8: &[i8],
    w2_scale: i32,
    b2_base: &[i32],
    _out_pack_ext: &[i16; 80],
    out_ext: &[i16; 80],
    bias: i32,
) -> i32 {
    let mut acc = [[0i32; 32]; 4];
    for q in 0..16 {
        let w = &w2_i8[q * 128..q * 128 + 128];
        for r in 0..4 {
            let base = r * 16 + 4 * q;
            for j in 0..32 {
                acc[r][j] += i32::from(src_u8[base]) * i32::from(w[4 * j])
                    + i32::from(src_u8[base + 1]) * i32::from(w[4 * j + 1])
                    + i32::from(src_u8[base + 2]) * i32::from(w[4 * j + 2])
                    + i32::from(src_u8[base + 3]) * i32::from(w[4 * j + 3]);
            }
        }
    }
    let mut raw = bias;
    for a in acc {
        let mut sum = 0i32;
        for j in 0..32 {
            let pre = b2_base[j] + ((a[j] * w2_scale + 64) >> 7);
            sum += i32::from(screlu_i16(pre)) * i32::from(out_ext[j]);
        }
        raw += (sum + Q_HALF) >> ORIENTED_Q_SHIFT;
    }
    raw
}

/// Fused direct 8-dim L1 accumulator + `[SqrCReLU(8) || CReLU(8)] = 16` dual activation
/// (`Direct32DualB6W2_16`), with `p + 2` prefetching and a single 256-bit store per direction.
#[cfg(target_feature = "avx2")]
#[inline]
fn direct_l1_fused_8_dual(
    emb: &[[i16; PEN_DIM]],
    nn_raw: &[u16; NN_FEATURE_COUNT],
    b1: &[i32],
    src_out: &mut [i16],
) {
    use std::arch::x86_64::*;
    assert!(emb.len() >= NN_WEIGHT_COUNT);
    // SAFETY: AVX2 enabled; `NN_OFFSETS[p] + nn_raw[p * 4 + r] < NN_WEIGHT_COUNT <= emb.len()`,
    // `src_out` has `16 * 7` elements.
    unsafe {
        let ptr = emb.as_ptr();
        let mut a0 = _mm_setzero_si128();
        let mut a1 = _mm_setzero_si128();
        let mut a2 = _mm_setzero_si128();
        let mut a3 = _mm_setzero_si128();
        for pf in 0..NN_PATTERN_COUNT.min(2) {
            let off = NN_OFFSETS[pf];
            for r in 0..4 {
                _mm_prefetch::<_MM_HINT_T0>(ptr.add(off + usize::from(nn_raw[pf * 4 + r])).cast());
            }
        }
        for p in 0..NN_PATTERN_COUNT {
            if p + 2 < NN_PATTERN_COUNT {
                let pf = p + 2;
                let off_pf = NN_OFFSETS[pf];
                for r in 0..4 {
                    _mm_prefetch::<_MM_HINT_T0>(
                        ptr.add(off_pf + usize::from(nn_raw[pf * 4 + r])).cast(),
                    );
                }
            }
            let off = NN_OFFSETS[p];
            let p0 = ptr.add(off + usize::from(nn_raw[p * 4]));
            let p1 = ptr.add(off + usize::from(nn_raw[p * 4 + 1]));
            let p2 = ptr.add(off + usize::from(nn_raw[p * 4 + 2]));
            let p3 = ptr.add(off + usize::from(nn_raw[p * 4 + 3]));
            a0 = _mm_add_epi16(a0, _mm_loadu_si128(p0.cast()));
            a1 = _mm_add_epi16(a1, _mm_loadu_si128(p1.cast()));
            a2 = _mm_add_epi16(a2, _mm_loadu_si128(p2.cast()));
            a3 = _mm_add_epi16(a3, _mm_loadu_si128(p3.cast()));
        }
        let b1_vec = _mm256_loadu_si256(b1.as_ptr().cast());
        let zero = _mm256_setzero_si256();
        let q_scale_16 = _mm256_set1_epi16(ORIENTED_Q_SCALE as i16);
        let dst = src_out.as_mut_ptr();
        for (r, a) in [a0, a1, a2, a3].into_iter().enumerate() {
            let pre = _mm256_add_epi32(b1_vec, _mm256_cvtepi16_epi32(a));
            let dup = _mm256_permute4x64_epi64(_mm256_packs_epi32(pre, pre), 0b11_01_10_00);
            let c_both = _mm256_min_epi16(_mm256_max_epi16(dup, zero), q_scale_16);
            let c128 = _mm256_castsi256_si128(c_both);
            let sq128 = _mm_mulhrs_epi16(_mm_slli_epi16(c128, 3), _mm_slli_epi16(c128, 2));
            let out256 = _mm256_inserti128_si256::<0>(c_both, sq128);
            _mm256_storeu_si256(dst.add(r * 16).cast(), out256);
            if r < 3 {
                _mm256_storeu_si256(dst.add((r + 4) * 16).cast(), out256);
            }
        }
    }
}

#[cfg(not(target_feature = "avx2"))]
#[inline]
fn direct_l1_fused_8_dual(
    emb: &[[i16; PEN_DIM]],
    nn_raw: &[u16; NN_FEATURE_COUNT],
    b1: &[i32],
    src_out: &mut [i16],
) {
    let mut acc = [[0i16; 8]; 4];
    for p in 0..NN_PATTERN_COUNT {
        let off = NN_OFFSETS[p];
        for r in 0..4 {
            let row = &emb[off + usize::from(nn_raw[p * 4 + r])];
            for k in 0..8 {
                acc[r][k] = acc[r][k].wrapping_add(row[k]);
            }
        }
    }
    for r in 0..4 {
        for j in 0..8 {
            let pre = b1[j] + i32::from(acc[r][j]);
            let sq = screlu_i16(pre);
            let cr = pre.clamp(0, ORIENTED_Q_SCALE) as i16;
            src_out[r * 16 + j] = sq;
            src_out[r * 16 + 8 + j] = cr;
            if r < 3 {
                src_out[(r + 4) * 16 + j] = sq;
                src_out[(r + 4) * 16 + 8 + j] = cr;
            }
        }
    }
}

/// Fused direct 16-dim L1 accumulator + `[SqrCReLU(16) || CReLU(16)] = 32` dual activation
/// (`Direct64DualB6W2_16`), with `p + 2` prefetching.
#[cfg(target_feature = "avx2")]
#[inline]
fn direct_l1_fused_16_dual(
    emb: &[[i16; PEN_DIM]],
    nn_raw: &[u16; NN_FEATURE_COUNT],
    b1: &[i32],
    src_out: &mut [i16],
) {
    use std::arch::x86_64::*;
    assert!(emb.len() >= NN_WEIGHT_COUNT * 2);
    // SAFETY: AVX2 enabled; `(NN_OFFSETS[p] + nn_raw[p * 4 + r]) * 2 + 1 < emb.len()`,
    // `src_out` has `32 * 7` elements.
    unsafe {
        let ptr = emb.as_ptr();
        let mut a0 = _mm256_setzero_si256();
        let mut a1 = _mm256_setzero_si256();
        let mut a2 = _mm256_setzero_si256();
        let mut a3 = _mm256_setzero_si256();
        for pf in 0..NN_PATTERN_COUNT.min(2) {
            let off = NN_OFFSETS[pf];
            for r in 0..4 {
                _mm_prefetch::<_MM_HINT_T0>(
                    ptr.add((off + usize::from(nn_raw[pf * 4 + r])) * 2).cast(),
                );
            }
        }
        for p in 0..NN_PATTERN_COUNT {
            if p + 2 < NN_PATTERN_COUNT {
                let pf = p + 2;
                let off_pf = NN_OFFSETS[pf];
                for r in 0..4 {
                    _mm_prefetch::<_MM_HINT_T0>(
                        ptr.add((off_pf + usize::from(nn_raw[pf * 4 + r])) * 2)
                            .cast(),
                    );
                }
            }
            let off = NN_OFFSETS[p];
            let p0 = ptr.add((off + usize::from(nn_raw[p * 4])) * 2);
            let p1 = ptr.add((off + usize::from(nn_raw[p * 4 + 1])) * 2);
            let p2 = ptr.add((off + usize::from(nn_raw[p * 4 + 2])) * 2);
            let p3 = ptr.add((off + usize::from(nn_raw[p * 4 + 3])) * 2);
            a0 = _mm256_add_epi16(a0, _mm256_loadu_si256(p0.cast()));
            a1 = _mm256_add_epi16(a1, _mm256_loadu_si256(p1.cast()));
            a2 = _mm256_add_epi16(a2, _mm256_loadu_si256(p2.cast()));
            a3 = _mm256_add_epi16(a3, _mm256_loadu_si256(p3.cast()));
        }
        let b_lo = _mm256_loadu_si256(b1.as_ptr().cast());
        let b_hi = _mm256_loadu_si256(b1.as_ptr().add(8).cast());
        let zero = _mm256_setzero_si256();
        let q_scale_16 = _mm256_set1_epi16(ORIENTED_Q_SCALE as i16);
        let dst = src_out.as_mut_ptr();
        for (r, a) in [a0, a1, a2, a3].into_iter().enumerate() {
            let pre_lo = _mm256_add_epi32(b_lo, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a)));
            let pre_hi =
                _mm256_add_epi32(b_hi, _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(a)));
            let p = _mm256_permute4x64_epi64(_mm256_packs_epi32(pre_lo, pre_hi), 0b11_01_10_00);
            let c = _mm256_min_epi16(_mm256_max_epi16(p, zero), q_scale_16);
            let sq = _mm256_mulhrs_epi16(_mm256_slli_epi16(c, 3), _mm256_slli_epi16(c, 2));
            _mm256_storeu_si256(dst.add(r * 32).cast(), sq);
            _mm256_storeu_si256(dst.add(r * 32 + 16).cast(), c);
            if r < 3 {
                _mm256_storeu_si256(dst.add((r + 4) * 32).cast(), sq);
                _mm256_storeu_si256(dst.add((r + 4) * 32 + 16).cast(), c);
            }
        }
    }
}

#[cfg(not(target_feature = "avx2"))]
#[inline]
fn direct_l1_fused_16_dual(
    emb: &[[i16; PEN_DIM]],
    nn_raw: &[u16; NN_FEATURE_COUNT],
    b1: &[i32],
    src_out: &mut [i16],
) {
    let mut acc = [[0i16; 16]; 4];
    for p in 0..NN_PATTERN_COUNT {
        let off = NN_OFFSETS[p];
        for r in 0..4 {
            let s = (off + usize::from(nn_raw[p * 4 + r])) * 2;
            for c in 0..2 {
                for k in 0..8 {
                    acc[r][c * 8 + k] = acc[r][c * 8 + k].wrapping_add(emb[s + c][k]);
                }
            }
        }
    }
    for r in 0..4 {
        for j in 0..16 {
            let pre = b1[j] + i32::from(acc[r][j]);
            let sq = screlu_i16(pre);
            let cr = pre.clamp(0, ORIENTED_Q_SCALE) as i16;
            src_out[r * 32 + j] = sq;
            src_out[r * 32 + 16 + j] = cr;
            if r < 3 {
                src_out[(r + 4) * 32 + j] = sq;
                src_out[(r + 4) * 32 + 16 + j] = cr;
            }
        }
    }
}

/// Full refresh of direct 16-dim or 32-dim accumulators from `EvalState::current`.
#[inline]
fn refresh_direct_acc(
    embeddings: &[[i16; PEN_DIM]],
    chunks: usize,
    current: &[u16; NN_FEATURE_COUNT],
    acc: &mut [[i16; 32]; 4],
) {
    let mut patterns = [0u32; NN_FEATURE_COUNT];
    for p in 0..NN_PATTERN_COUNT {
        let off = NN_OFFSETS[p] as u32;
        for r in 0..4 {
            patterns[p * 4 + r] = off + u32::from(current[p * 4 + r]);
        }
    }
    refresh_direct_patterns(embeddings, chunks, &patterns, acc);
}

/// Full refresh of direct 16-dim or 32-dim accumulators from global pattern indices.
#[cfg(target_feature = "avx2")]
#[inline]
fn refresh_direct_patterns(
    embeddings: &[[i16; PEN_DIM]],
    chunks: usize,
    patterns: &[u32; NN_FEATURE_COUNT],
    acc: &mut [[i16; 32]; 4],
) {
    use std::arch::x86_64::*;
    // SAFETY: AVX2 enabled; `embeddings` has `chunks * 8` (`16` or `32`) contiguous `i16` per state.
    unsafe {
        let ptr = embeddings.as_ptr();
        if chunks == 2 {
            let mut a0 = _mm256_setzero_si256();
            let mut a1 = _mm256_setzero_si256();
            let mut a2 = _mm256_setzero_si256();
            let mut a3 = _mm256_setzero_si256();
            for p in 0..NN_PATTERN_COUNT {
                a0 = _mm256_add_epi16(a0, _mm256_loadu_si256(ptr.add(patterns[p * 4] as usize * 2).cast()));
                a1 = _mm256_add_epi16(a1, _mm256_loadu_si256(ptr.add(patterns[p * 4 + 1] as usize * 2).cast()));
                a2 = _mm256_add_epi16(a2, _mm256_loadu_si256(ptr.add(patterns[p * 4 + 2] as usize * 2).cast()));
                a3 = _mm256_add_epi16(a3, _mm256_loadu_si256(ptr.add(patterns[p * 4 + 3] as usize * 2).cast()));
            }
            for (r, a) in [a0, a1, a2, a3].into_iter().enumerate() {
                _mm256_storeu_si256(acc[r].as_mut_ptr().cast(), a);
            }
        } else {
            let (mut a0_lo, mut a0_hi) = (_mm256_setzero_si256(), _mm256_setzero_si256());
            let (mut a1_lo, mut a1_hi) = (_mm256_setzero_si256(), _mm256_setzero_si256());
            let (mut a2_lo, mut a2_hi) = (_mm256_setzero_si256(), _mm256_setzero_si256());
            let (mut a3_lo, mut a3_hi) = (_mm256_setzero_si256(), _mm256_setzero_si256());
            for p in 0..NN_PATTERN_COUNT {
                let s0 = ptr.add(patterns[p * 4] as usize * 4);
                let s1 = ptr.add(patterns[p * 4 + 1] as usize * 4);
                let s2 = ptr.add(patterns[p * 4 + 2] as usize * 4);
                let s3 = ptr.add(patterns[p * 4 + 3] as usize * 4);
                a0_lo = _mm256_add_epi16(a0_lo, _mm256_loadu_si256(s0.cast()));
                a0_hi = _mm256_add_epi16(a0_hi, _mm256_loadu_si256(s0.add(2).cast()));
                a1_lo = _mm256_add_epi16(a1_lo, _mm256_loadu_si256(s1.cast()));
                a1_hi = _mm256_add_epi16(a1_hi, _mm256_loadu_si256(s1.add(2).cast()));
                a2_lo = _mm256_add_epi16(a2_lo, _mm256_loadu_si256(s2.cast()));
                a2_hi = _mm256_add_epi16(a2_hi, _mm256_loadu_si256(s2.add(2).cast()));
                a3_lo = _mm256_add_epi16(a3_lo, _mm256_loadu_si256(s3.cast()));
                a3_hi = _mm256_add_epi16(a3_hi, _mm256_loadu_si256(s3.add(2).cast()));
            }
            for (r, (lo, hi)) in [(a0_lo, a0_hi), (a1_lo, a1_hi), (a2_lo, a2_hi), (a3_lo, a3_hi)]
                .into_iter()
                .enumerate()
            {
                _mm256_storeu_si256(acc[r].as_mut_ptr().cast(), lo);
                _mm256_storeu_si256(acc[r].as_mut_ptr().add(16).cast(), hi);
            }
        }
    }
}

#[cfg(not(target_feature = "avx2"))]
#[inline]
fn refresh_direct_patterns(
    embeddings: &[[i16; PEN_DIM]],
    chunks: usize,
    patterns: &[u32; NN_FEATURE_COUNT],
    acc: &mut [[i16; 32]; 4],
) {
    *acc = [[0; 32]; 4];
    for p in 0..NN_PATTERN_COUNT {
        for r in 0..4 {
            let s = patterns[p * 4 + r] as usize * chunks;
            for c in 0..chunks {
                for k in 0..PEN_DIM {
                    acc[r][c * PEN_DIM + k] =
                        acc[r][c * PEN_DIM + k].wrapping_add(embeddings[s + c][k]);
                }
            }
        }
    }
}

/// Incrementally updates only changed patterns (`acc[r] += T[new] - T[old]`).
#[cfg(target_feature = "avx2")]
#[inline]
fn update_direct_acc(
    embeddings: &[[i16; PEN_DIM]],
    chunks: usize,
    cached: &mut [u16; NN_FEATURE_COUNT],
    current: &[u16; NN_FEATURE_COUNT],
    acc: &mut [[i16; 32]; 4],
) {
    use std::arch::x86_64::*;
    // SAFETY: AVX2 enabled; indices stay within `NN_WEIGHT_COUNT * chunks`.
    unsafe {
        let ptr = embeddings.as_ptr();
        for i in 0..NN_FEATURE_COUNT {
            let new_idx = current[i];
            let old_idx = cached[i];
            if new_idx != old_idx {
                let off = NN_OFFSETS[i >> 2];
                let r = i & 3;
                let p_new = ptr.add((off + usize::from(new_idx)) * chunks);
                let p_old = ptr.add((off + usize::from(old_idx)) * chunks);
                let dst = acc[r].as_mut_ptr();
                let lo = _mm256_loadu_si256(dst.cast());
                let lo = _mm256_add_epi16(
                    lo,
                    _mm256_sub_epi16(
                        _mm256_loadu_si256(p_new.cast()),
                        _mm256_loadu_si256(p_old.cast()),
                    ),
                );
                _mm256_storeu_si256(dst.cast(), lo);
                if chunks == 4 {
                    let hi = _mm256_loadu_si256(dst.add(16).cast());
                    let hi = _mm256_add_epi16(
                        hi,
                        _mm256_sub_epi16(
                            _mm256_loadu_si256(p_new.add(2).cast()),
                            _mm256_loadu_si256(p_old.add(2).cast()),
                        ),
                    );
                    _mm256_storeu_si256(dst.add(16).cast(), hi);
                }
                cached[i] = new_idx;
            }
        }
    }
}

#[cfg(not(target_feature = "avx2"))]
#[inline]
fn update_direct_acc(
    embeddings: &[[i16; PEN_DIM]],
    chunks: usize,
    cached: &mut [u16; NN_FEATURE_COUNT],
    current: &[u16; NN_FEATURE_COUNT],
    acc: &mut [[i16; 32]; 4],
) {
    for i in 0..NN_FEATURE_COUNT {
        let new_idx = current[i];
        let old_idx = cached[i];
        if new_idx != old_idx {
            let off = NN_OFFSETS[i >> 2];
            let r = i & 3;
            let s_new = (off + usize::from(new_idx)) * chunks;
            let s_old = (off + usize::from(old_idx)) * chunks;
            for c in 0..chunks {
                for k in 0..PEN_DIM {
                    acc[r][c * PEN_DIM + k] = acc[r][c * PEN_DIM + k]
                        .wrapping_add(embeddings[s_new + c][k])
                        .wrapping_sub(embeddings[s_old + c][k]);
                }
            }
            cached[i] = new_idx;
        }
    }
}

/// Applies bias+globals, activation (SCReLU or CReLU), and optional pairwise product
/// to direct accumulators, writing duplicated directions (`0..4` and `0..3`) into `src_out`.
#[inline]
fn finish_direct_layer1(
    acc: &[[i16; 32]; 4],
    base: &[i32; 32],
    block: usize,
    pairwise: bool,
    crelu: bool,
    src_out: &mut [i16],
) {
    if pairwise {
        debug_assert_eq!(block, 32);
        for (r, a) in acc.iter().enumerate() {
            for j in 0..16 {
                let p0 = base[j] + i32::from(a[j]);
                let p1 = base[16 + j] + i32::from(a[16 + j]);
                let h0 = if crelu {
                    p0.clamp(0, ORIENTED_Q_SCALE)
                } else {
                    i32::from(screlu_i16(p0))
                };
                let h1 = if crelu {
                    p1.clamp(0, ORIENTED_Q_SCALE)
                } else {
                    i32::from(screlu_i16(p1))
                };
                let v = ((h0 * h1 + Q_HALF) >> ORIENTED_Q_SHIFT) as i16;
                src_out[r * 16 + j] = v;
                if r < 3 {
                    src_out[(r + 4) * 16 + j] = v;
                }
            }
        }
    } else if block == 32 {
        for (r, a) in acc.iter().enumerate() {
            for j in 0..32 {
                let v = screlu_i16(base[j] + i32::from(a[j]));
                src_out[r * 32 + j] = v;
                if r < 3 {
                    src_out[(r + 4) * 32 + j] = v;
                }
            }
        }
    } else {
        debug_assert_eq!(block, 16);
        #[cfg(target_feature = "avx2")]
        {
            use std::arch::x86_64::*;
            // SAFETY: AVX2 enabled; `acc[r]` has 32 `i16`, `base` has 32 `i32`, `src_out` has `16 * 7` `i16`.
            unsafe {
                let b_lo = _mm256_loadu_si256(base.as_ptr().cast());
                let b_hi = _mm256_loadu_si256(base.as_ptr().add(8).cast());
                let zero = _mm256_setzero_si256();
                let q_scale_16 = _mm256_set1_epi16(ORIENTED_Q_SCALE as i16);
                let dst = src_out.as_mut_ptr();
                for (r, a) in acc.iter().enumerate() {
                    let a_lo = _mm256_cvtepi16_epi32(_mm_loadu_si128(a.as_ptr().cast()));
                    let a_hi = _mm256_cvtepi16_epi32(_mm_loadu_si128(a.as_ptr().add(8).cast()));
                    let pre_lo = _mm256_add_epi32(b_lo, a_lo);
                    let pre_hi = _mm256_add_epi32(b_hi, a_hi);
                    let p = _mm256_permute4x64_epi64(
                        _mm256_packs_epi32(pre_lo, pre_hi),
                        0b11_01_10_00,
                    );
                    let c = _mm256_min_epi16(_mm256_max_epi16(p, zero), q_scale_16);
                    let h = _mm256_mulhrs_epi16(_mm256_slli_epi16(c, 3), _mm256_slli_epi16(c, 2));
                    _mm256_storeu_si256(dst.add(r * 16).cast(), h);
                    if r < 3 {
                        _mm256_storeu_si256(dst.add((r + 4) * 16).cast(), h);
                    }
                }
            }
        }
        #[cfg(not(target_feature = "avx2"))]
        for (r, a) in acc.iter().enumerate() {
            for j in 0..16 {
                let v = screlu_i16(base[j] + i32::from(a[j]));
                src_out[r * 16 + j] = v;
                if r < 3 {
                    src_out[(r + 4) * 16 + j] = v;
                }
            }
        }
    }
}

/// Computes Layer 2 (`second == 4`) + SCReLU + Output layer (with optional skip from `src`) for all 4 directions.
#[cfg(target_feature = "avx2")]
#[inline]
fn layer2_and_out(
    src: &[i16],
    src_block: usize,
    w2: &[i16],
    b2: &[i32],
    output: &[i32],
    bias: i32,
    skip: bool,
) -> i32 {
    use std::arch::x86_64::*;
    // SAFETY: AVX2/SSE2 is enabled at compile time; `src` has length `src_block * 7`.
    unsafe {
        let init_arr = [
            (b2[0] << ORIENTED_Q_SHIFT) + Q_HALF,
            (b2[1] << ORIENTED_Q_SHIFT) + Q_HALF,
            (b2[2] << ORIENTED_Q_SHIFT) + Q_HALF,
            (b2[3] << ORIENTED_Q_SHIFT) + Q_HALF,
        ];
        let base = _mm_loadu_si128(init_arr.as_ptr().cast());
        let mut a0 = base;
        let mut a1 = base;
        let mut a2 = base;
        let mut a3 = base;
        let s0 = src.as_ptr();
        let s1 = s0.add(src_block);
        let s2 = s0.add(src_block * 2);
        let s3 = s0.add(src_block * 3);
        let mut wp = w2.as_ptr();
        for g in 0..(src_block * 4 / 2) {
            let wv = _mm_loadu_si128(wp.cast());
            wp = wp.add(8);
            let p0 = _mm_set1_epi32(s0.add(2 * g).cast::<i32>().read_unaligned());
            let p1 = _mm_set1_epi32(s1.add(2 * g).cast::<i32>().read_unaligned());
            let p2 = _mm_set1_epi32(s2.add(2 * g).cast::<i32>().read_unaligned());
            let p3 = _mm_set1_epi32(s3.add(2 * g).cast::<i32>().read_unaligned());
            a0 = _mm_add_epi32(a0, _mm_madd_epi16(p0, wv));
            a1 = _mm_add_epi32(a1, _mm_madd_epi16(p1, wv));
            a2 = _mm_add_epi32(a2, _mm_madd_epi16(p2, wv));
            a3 = _mm_add_epi32(a3, _mm_madd_epi16(p3, wv));
        }
        let mut raw = bias;
        for (r, a) in [a0, a1, a2, a3].into_iter().enumerate() {
            let mut tmp = [0i32; 4];
            _mm_storeu_si128(tmp.as_mut_ptr().cast(), a);
            let mut sum = 0i32;
            for j in 0..4 {
                let h = i32::from(screlu_i16(tmp[j] >> ORIENTED_Q_SHIFT));
                sum += h * output[j];
            }
            if skip {
                let s = &src[r * src_block..][..src_block];
                for j in 0..src_block {
                    sum += i32::from(s[j]) * output[4 + j];
                }
            }
            raw += (sum + Q_HALF) >> ORIENTED_Q_SHIFT;
        }
        raw
    }
}

#[cfg(not(target_feature = "avx2"))]
#[inline]
fn layer2_and_out(
    src: &[i16],
    src_block: usize,
    w2: &[i16],
    b2: &[i32],
    output: &[i32],
    bias: i32,
    skip: bool,
) -> i32 {
    let init = [
        (b2[0] << ORIENTED_Q_SHIFT) + Q_HALF,
        (b2[1] << ORIENTED_Q_SHIFT) + Q_HALF,
        (b2[2] << ORIENTED_Q_SHIFT) + Q_HALF,
        (b2[3] << ORIENTED_Q_SHIFT) + Q_HALF,
    ];
    let mut acc = [init; 4];
    for g in 0..(src_block * 4 / 2) {
        let w = &w2[g * 8..][..8];
        for r in 0..4 {
            let x0 = i32::from(src[r * src_block + 2 * g]);
            let x1 = i32::from(src[r * src_block + 2 * g + 1]);
            for j in 0..4 {
                acc[r][j] += x0 * i32::from(w[2 * j]) + x1 * i32::from(w[2 * j + 1]);
            }
        }
    }
    let mut raw = bias;
    for (r, a) in acc.into_iter().enumerate() {
        let mut sum = 0i32;
        for j in 0..4 {
            let h = i32::from(screlu_i16(a[j] >> ORIENTED_Q_SHIFT));
            sum += h * output[j];
        }
        if skip {
            let s = &src[r * src_block..][..src_block];
            for j in 0..src_block {
                sum += i32::from(s[j]) * output[4 + j];
            }
        }
        raw += (sum + Q_HALF) >> ORIENTED_Q_SHIFT;
    }
    raw
}

/// Copy-less Layer 1 + SCReLU for all 4 directions (`block == 32`, `Oriented128` / `Oriented128W2_8`),
/// computed in 2-direction pairs to avoid AVX2 register spills.
#[cfg(target_feature = "avx2")]
#[inline]
fn layer1_i16_32<const W1_DIRS: usize>(
    embeddings: &[[i16; PEN_DIM]],
    patterns: &[u32; NN_FEATURE_COUNT],
    w1: &[i16],
    init: &[i32],
    src_out: &mut [i16],
) {
    use std::arch::x86_64::*;
    // SAFETY: AVX2 is enabled at compile time; all indices stay within fixed bounds.
    unsafe {
        let b0 = _mm256_loadu_si256(init.as_ptr().cast());
        let b1 = _mm256_loadu_si256(init.as_ptr().add(8).cast());
        let b2 = _mm256_loadu_si256(init.as_ptr().add(16).cast());
        let b3 = _mm256_loadu_si256(init.as_ptr().add(24).cast());
        let zero = _mm256_setzero_si256();
        let q_scale_16 = _mm256_set1_epi16(ORIENTED_Q_SCALE as i16);
        let dst = src_out.as_mut_ptr();
        let pack_screlu = |lo: __m256i, hi: __m256i| -> __m256i {
            let pre_lo = _mm256_srai_epi32(lo, ORIENTED_Q_SHIFT);
            let pre_hi = _mm256_srai_epi32(hi, ORIENTED_Q_SHIFT);
            let p = _mm256_permute4x64_epi64(_mm256_packs_epi32(pre_lo, pre_hi), 0b11_01_10_00);
            let c = _mm256_min_epi16(_mm256_max_epi16(p, zero), q_scale_16);
            _mm256_mulhrs_epi16(_mm256_slli_epi16(c, 3), _mm256_slli_epi16(c, 2))
        };
        assert!(embeddings.len() >= NN_WEIGHT_COUNT);
        let emb_ptr = embeddings.as_ptr();
        for pair in 0..2 {
            let r0 = pair * 2;
            let r1 = r0 + 1;
            let (mut a0_0, mut a0_1, mut a0_2, mut a0_3) = (b0, b1, b2, b3);
            let (mut a1_0, mut a1_1, mut a1_2, mut a1_3) = (b0, b1, b2, b3);
            let mut wp = w1.as_ptr();
            for p in 0..NN_PATTERN_COUNT {
                if p + 2 < NN_PATTERN_COUNT {
                    let pf = p + 2;
                    for r in 0..4 {
                        _mm_prefetch::<_MM_HINT_T0>(
                            emb_ptr.add(patterns[pf * 4 + r] as usize).cast(),
                        );
                    }
                }
                let e: [*const [i16; PEN_DIM]; 4] = [
                    emb_ptr.add(patterns[p * 4] as usize),
                    emb_ptr.add(patterns[p * 4 + 1] as usize),
                    emb_ptr.add(patterns[p * 4 + 2] as usize),
                    emb_ptr.add(patterns[p * 4 + 3] as usize),
                ];
                for d in 0..W1_DIRS {
                    let p0 = e[(r0 + d) & 3].cast::<i32>();
                    let p1 = e[(r1 + d) & 3].cast::<i32>();
                    for g in 0..4 {
                        let w0 = _mm256_loadu_si256(wp.cast());
                        let w1v = _mm256_loadu_si256(wp.add(16).cast());
                        let w2 = _mm256_loadu_si256(wp.add(32).cast());
                        let w3 = _mm256_loadu_si256(wp.add(48).cast());
                        wp = wp.add(64);
                        let x0 = _mm256_set1_epi32(p0.add(g).read_unaligned());
                        let x1 = _mm256_set1_epi32(p1.add(g).read_unaligned());
                        a0_0 = madd_acc_i16(a0_0, x0, w0);
                        a0_1 = madd_acc_i16(a0_1, x0, w1v);
                        a0_2 = madd_acc_i16(a0_2, x0, w2);
                        a0_3 = madd_acc_i16(a0_3, x0, w3);
                        a1_0 = madd_acc_i16(a1_0, x1, w0);
                        a1_1 = madd_acc_i16(a1_1, x1, w1v);
                        a1_2 = madd_acc_i16(a1_2, x1, w2);
                        a1_3 = madd_acc_i16(a1_3, x1, w3);
                    }
                }
            }
            for (r, (v0, v1, v2, v3)) in [(r0, (a0_0, a0_1, a0_2, a0_3)), (r1, (a1_0, a1_1, a1_2, a1_3))] {
                let h01 = pack_screlu(v0, v1);
                let h23 = pack_screlu(v2, v3);
                _mm256_storeu_si256(dst.add(r * 32).cast(), h01);
                _mm256_storeu_si256(dst.add(r * 32 + 16).cast(), h23);
                if r < 3 {
                    _mm256_storeu_si256(dst.add((r + 4) * 32).cast(), h01);
                    _mm256_storeu_si256(dst.add((r + 4) * 32 + 16).cast(), h23);
                }
            }
        }
    }
}

#[cfg(not(target_feature = "avx2"))]
#[inline]
fn layer1_i16_32<const W1_DIRS: usize>(
    embeddings: &[[i16; PEN_DIM]],
    patterns: &[u32; NN_FEATURE_COUNT],
    w1: &[i16],
    init: &[i32],
    src_out: &mut [i16],
) {
    let mut acc = [*init; 4];
    let mut wp = 0;
    for p in 0..NN_PATTERN_COUNT {
        let e: [[i16; PEN_DIM]; 4] =
            std::array::from_fn(|r| embeddings[patterns[p * 4 + r] as usize]);
        for d in 0..W1_DIRS {
            for grp in 0..4 {
                for c in 0..4 {
                    let w = &w1[wp..wp + 16];
                    wp += 16;
                    for r in 0..4 {
                        let x0 = i32::from(e[(r + d) & 3][grp * 2]);
                        let x1 = i32::from(e[(r + d) & 3][grp * 2 + 1]);
                        for j in 0..8 {
                            acc[r][c * 8 + j] += x0 * i32::from(w[2 * j]) + x1 * i32::from(w[2 * j + 1]);
                        }
                    }
                }
            }
        }
    }
    for r in 0..4 {
        for j in 0..32 {
            let v = screlu_i16(acc[r][j] >> ORIENTED_Q_SHIFT);
            src_out[r * 32 + j] = v;
            if r < 3 {
                src_out[(r + 4) * 32 + j] = v;
            }
        }
    }
}

/// Computes Layer 2 (`second == 8`) + SCReLU + Output layer for all 4 directions using AVX2 256-bit lanes.
#[cfg(target_feature = "avx2")]
#[inline]
fn layer2_and_out_8(
    src: &[i16],
    src_block: usize,
    w2: &[i16],
    b2_init: &[i32],
    output_i16: &[i16; 16],
    bias: i32,
) -> i32 {
    use std::arch::x86_64::*;
    // SAFETY: AVX2 is enabled at compile time; `src` has length `src_block * 7`.
    unsafe {
        let base = _mm256_loadu_si256(b2_init.as_ptr().cast());
        let (mut a0, mut a1, mut a2, mut a3) = (base, base, base, base);
        let s0 = src.as_ptr();
        let s1 = s0.add(src_block);
        let s2 = s0.add(src_block * 2);
        let s3 = s0.add(src_block * 3);
        let mut wp = w2.as_ptr();
        for g in 0..(src_block * 4 / 2) {
            let wv = _mm256_loadu_si256(wp.cast());
            wp = wp.add(16);
            let p0 = _mm256_set1_epi32(s0.add(2 * g).cast::<i32>().read_unaligned());
            let p1 = _mm256_set1_epi32(s1.add(2 * g).cast::<i32>().read_unaligned());
            let p2 = _mm256_set1_epi32(s2.add(2 * g).cast::<i32>().read_unaligned());
            let p3 = _mm256_set1_epi32(s3.add(2 * g).cast::<i32>().read_unaligned());
            a0 = madd_acc_i16(a0, p0, wv);
            a1 = madd_acc_i16(a1, p1, wv);
            a2 = madd_acc_i16(a2, p2, wv);
            a3 = madd_acc_i16(a3, p3, wv);
        }
        let zero = _mm256_setzero_si256();
        let q_scale_16 = _mm256_set1_epi16(ORIENTED_Q_SCALE as i16);
        let out_dup = _mm256_broadcastsi128_si256(_mm_loadu_si128(output_i16.as_ptr().cast()));
        let screlu_dot = |lo: __m256i, hi: __m256i| -> __m256i {
            let p = _mm256_permute4x64_epi64(
                _mm256_packs_epi32(
                    _mm256_srai_epi32(lo, ORIENTED_Q_SHIFT),
                    _mm256_srai_epi32(hi, ORIENTED_Q_SHIFT),
                ),
                0b11_01_10_00,
            );
            let c = _mm256_min_epi16(_mm256_max_epi16(p, zero), q_scale_16);
            let h = _mm256_mulhrs_epi16(_mm256_slli_epi16(c, 3), _mm256_slli_epi16(c, 2));
            _mm256_madd_epi16(h, out_dup)
        };
        let prod01 = screlu_dot(a0, a1);
        let prod23 = screlu_dot(a2, a3);
        let t0 = _mm256_hadd_epi32(prod01, prod23);
        let t1 = _mm256_hadd_epi32(t0, t0);
        let sums = _mm_unpacklo_epi64(
            _mm256_castsi256_si128(t1),
            _mm256_extracti128_si256(t1, 1),
        );
        let q = _mm_srai_epi32(_mm_add_epi32(sums, _mm_set1_epi32(Q_HALF)), ORIENTED_Q_SHIFT);
        let q2 = _mm_add_epi32(q, _mm_srli_si128::<8>(q));
        let q1 = _mm_add_epi32(q2, _mm_srli_si128::<4>(q2));
        bias + _mm_cvtsi128_si32(q1)
    }
}

#[cfg(not(target_feature = "avx2"))]
#[inline]
fn layer2_and_out_8(
    src: &[i16],
    src_block: usize,
    w2: &[i16],
    b2_init: &[i32],
    output_i16: &[i16; 16],
    bias: i32,
) -> i32 {
    let init: [i32; 8] = std::array::from_fn(|j| b2_init[j]);
    let mut acc = [init; 4];
    for g in 0..(src_block * 4 / 2) {
        let w = &w2[g * 16..g * 16 + 16];
        for r in 0..4 {
            let x0 = i32::from(src[r * src_block + 2 * g]);
            let x1 = i32::from(src[r * src_block + 2 * g + 1]);
            for j in 0..8 {
                acc[r][j] += x0 * i32::from(w[2 * j]) + x1 * i32::from(w[2 * j + 1]);
            }
        }
    }
    let mut raw = bias;
    for a in acc {
        let mut sum = 0i32;
        for j in 0..8 {
            let h = i32::from(screlu_i16(a[j] >> ORIENTED_Q_SHIFT));
            sum += h * i32::from(output_i16[j]);
        }
        raw += (sum + Q_HALF) >> ORIENTED_Q_SHIFT;
    }
    raw
}

/// Computes Layer 2 (`second == 16`) + SCReLU + Output layer for all 4 directions using AVX2.
#[cfg(target_feature = "avx2")]
#[inline]
fn layer2_and_out_16(
    src: &[i16],
    src_block: usize,
    w2: &[i16],
    b2_init: &[i32],
    output_i16_pack16: &[i16; 16],
    _output_i16: &[i16; 16],
    bias: i32,
) -> i32 {
    use std::arch::x86_64::*;
    // SAFETY: AVX2 is enabled at compile time; `src` has length `src_block * 7`.
    unsafe {
        let b_lo = _mm256_loadu_si256(b2_init.as_ptr().cast());
        let b_hi = _mm256_loadu_si256(b2_init.as_ptr().add(8).cast());
        let (mut a0_lo, mut a0_hi) = (b_lo, b_hi);
        let (mut a1_lo, mut a1_hi) = (b_lo, b_hi);
        let (mut a2_lo, mut a2_hi) = (b_lo, b_hi);
        let (mut a3_lo, mut a3_hi) = (b_lo, b_hi);
        let s0 = src.as_ptr();
        let s1 = s0.add(src_block);
        let s2 = s0.add(src_block * 2);
        let s3 = s0.add(src_block * 3);
        let mut wp = w2.as_ptr();
        for g in 0..(src_block * 4 / 2) {
            let w_lo = _mm256_loadu_si256(wp.cast());
            let w_hi = _mm256_loadu_si256(wp.add(16).cast());
            wp = wp.add(32);
            let p0 = _mm256_set1_epi32(s0.add(2 * g).cast::<i32>().read_unaligned());
            let p1 = _mm256_set1_epi32(s1.add(2 * g).cast::<i32>().read_unaligned());
            let p2 = _mm256_set1_epi32(s2.add(2 * g).cast::<i32>().read_unaligned());
            let p3 = _mm256_set1_epi32(s3.add(2 * g).cast::<i32>().read_unaligned());
            a0_lo = madd_acc_i16(a0_lo, p0, w_lo);
            a0_hi = madd_acc_i16(a0_hi, p0, w_hi);
            a1_lo = madd_acc_i16(a1_lo, p1, w_lo);
            a1_hi = madd_acc_i16(a1_hi, p1, w_hi);
            a2_lo = madd_acc_i16(a2_lo, p2, w_lo);
            a2_hi = madd_acc_i16(a2_hi, p2, w_hi);
            a3_lo = madd_acc_i16(a3_lo, p3, w_lo);
            a3_hi = madd_acc_i16(a3_hi, p3, w_hi);
        }
        let zero = _mm256_setzero_si256();
        let q_scale_16 = _mm256_set1_epi16(ORIENTED_Q_SCALE as i16);
        let out_vec = _mm256_loadu_si256(output_i16_pack16.as_ptr().cast());
        let screlu_dot = |lo: __m256i, hi: __m256i| -> __m256i {
            let p = _mm256_packs_epi32(
                _mm256_srai_epi32(lo, ORIENTED_Q_SHIFT),
                _mm256_srai_epi32(hi, ORIENTED_Q_SHIFT),
            );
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
        let sums = _mm_add_epi32(
            _mm256_castsi256_si128(t),
            _mm256_extracti128_si256(t, 1),
        );
        let q = _mm_srai_epi32(_mm_add_epi32(sums, _mm_set1_epi32(Q_HALF)), ORIENTED_Q_SHIFT);
        let q2 = _mm_add_epi32(q, _mm_srli_si128::<8>(q));
        let q1 = _mm_add_epi32(q2, _mm_srli_si128::<4>(q2));
        bias + _mm_cvtsi128_si32(q1)
    }
}

#[cfg(not(target_feature = "avx2"))]
#[inline]
fn layer2_and_out_16(
    src: &[i16],
    src_block: usize,
    w2: &[i16],
    b2_init: &[i32],
    _output_i16_pack16: &[i16; 16],
    output_i16: &[i16; 16],
    bias: i32,
) -> i32 {
    let mut acc = [*b2_init; 4];
    for g in 0..(src_block * 4 / 2) {
        let w = &w2[g * 32..g * 32 + 32];
        for r in 0..4 {
            let x0 = i32::from(src[r * src_block + 2 * g]);
            let x1 = i32::from(src[r * src_block + 2 * g + 1]);
            for j in 0..16 {
                acc[r][j] += x0 * i32::from(w[2 * j]) + x1 * i32::from(w[2 * j + 1]);
            }
        }
    }
    let mut raw = bias;
    for a in acc {
        let mut sum = 0i32;
        for j in 0..16 {
            let h = i32::from(screlu_i16(a[j] >> ORIENTED_Q_SHIFT));
            sum += h * i32::from(output_i16[j]);
        }
        raw += (sum + Q_HALF) >> ORIENTED_Q_SHIFT;
    }
    raw
}

// Independent lanes allow LLVM to use packed SIMD additions on native builds;
// scalar builds perform exactly the same i32 additions in each lane.
#[inline]
fn add_block(sum: &mut [i32], values: &[i16]) {
    for (s, &value) in sum.iter_mut().zip(values) {
        *s += i32::from(value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Board, Model, PatternModel};
    fn rotation(bits: u64) -> u64 {
        (0..64)
            .filter(|i| bits >> i & 1 != 0)
            .fold(0, |out, i| out | 1 << ((7 - i % 8) * 8 + i / 8))
    }
    pub(super) fn network(a: OrientedArchitecture) -> OrientedNetwork {
        let embeddings: Vec<[f32; PEN_DIM]> =
            (0..NN_WEIGHT_COUNT * a.emb_dirs() * a.emb_chunks() * a.emb_buckets())
                .map(|i| std::array::from_fn(|j| ((i * 13 + j * 41) % 193) as f32 / 193. - 0.5))
                .collect();
        let mut heads = vec![vec![0.; a.layout().len]; PHASE_COUNT];
        for (p, h) in heads.iter_mut().enumerate() {
            for (i, x) in h.iter_mut().enumerate() {
                *x = ((i * 47 + p * 11) % 211) as f32 / 211. - 0.5;
            }
        }
        OrientedNetwork::from_f32(a, &embeddings, &heads).unwrap()
    }
    #[test]
    fn fast_path_matches_reference_forward_bit_exact() {
        for a in [
            OrientedArchitecture::Oriented32,
            OrientedArchitecture::Oriented64,
            OrientedArchitecture::Oriented64Skip,
            OrientedArchitecture::Oriented64W2_8,
            OrientedArchitecture::Oriented128,
            OrientedArchitecture::Oriented128W2_8,
            OrientedArchitecture::LocalOriented64,
            OrientedArchitecture::LocalPairwise64,
            OrientedArchitecture::LocalOriented64W2_8,
            OrientedArchitecture::LocalOriented64W2_16,
            OrientedArchitecture::LocalOriented128W2_8,
            OrientedArchitecture::LocalDual32W2_16,
            OrientedArchitecture::Direct64B6W2_16,
            OrientedArchitecture::Direct32DualB6W2_16,
            OrientedArchitecture::Direct64DualB6W2_16,
            OrientedArchitecture::Direct128B6W2_16,
            OrientedArchitecture::Direct128PwB6W2_16,
            OrientedArchitecture::Direct64DualG1B6W2_16,
            OrientedArchitecture::Direct128PwL3_16,
            OrientedArchitecture::Direct128PwPool64,
            OrientedArchitecture::Direct128PwW2_32,
            OrientedArchitecture::Direct256PwB6W2_16,
            OrientedArchitecture::Direct512PwB6W2_16,
            OrientedArchitecture::Unshared64PwB6W2_32,
            OrientedArchitecture::Unshared128PwB6W2_32,
            OrientedArchitecture::Unshared128PwB3Direct,
            OrientedArchitecture::Pairwise64,
            OrientedArchitecture::Pairwise64Skip,
        ] {
            let net = network(a);
            let mut board = Board::new();
            let mut seed = 12345;
            while !board.is_terminal() {
                let f = Features::of(&board);
                let g = super::super::global_inputs(&board);
                let fast = net.evaluate(&f, g);
                let reference = net.forward_impl(&f, g, None, false).raw;
                assert_eq!(fast, reference, "{a:?} at {} empties", board.empty_count());
                board = if board.get_moves() == 0 {
                    board.board_after_pass()
                } else {
                    board.board_after_move(crate::test_util::random_move(
                        board.get_moves(),
                        &mut seed,
                    ))
                };
            }
        }
    }
    #[test]
    fn cyclic_heads_are_rotation_invariant_through_games() {
        for a in [
            OrientedArchitecture::Pooled32,
            OrientedArchitecture::PooledRaw32,
            OrientedArchitecture::Oriented32,
            OrientedArchitecture::Oriented64,
            OrientedArchitecture::Pairwise64,
            OrientedArchitecture::Pairwise64Skip,
            OrientedArchitecture::Direct64,
            OrientedArchitecture::Direct128Pw,
            OrientedArchitecture::LocalOriented64,
            OrientedArchitecture::LocalPairwise64,
            OrientedArchitecture::Oriented64Skip,
            OrientedArchitecture::Oriented64W2_8,
            OrientedArchitecture::Oriented128,
            OrientedArchitecture::Oriented128W2_8,
            OrientedArchitecture::LocalOriented64W2_8,
            OrientedArchitecture::LocalOriented64W2_16,
            OrientedArchitecture::LocalOriented128W2_8,
            OrientedArchitecture::LocalDual32W2_16,
            OrientedArchitecture::Direct64B6W2_16,
            OrientedArchitecture::Direct32DualB6W2_16,
            OrientedArchitecture::Direct64DualB6W2_16,
            OrientedArchitecture::Direct128B6W2_16,
            OrientedArchitecture::Direct128PwB6W2_16,
            OrientedArchitecture::Direct64DualG1B6W2_16,
            OrientedArchitecture::Direct128PwL3_16,
            OrientedArchitecture::Direct128PwPool64,
            OrientedArchitecture::Direct128PwW2_32,
            OrientedArchitecture::Direct256PwB6W2_16,
            OrientedArchitecture::Direct512PwB6W2_16,
        ] {
            let net = network(a);
            let mut board = Board::new();
            let mut seed = 573;
            while !board.is_terminal() {
                let reference =
                    net.evaluate(&Features::of(&board), super::super::global_inputs(&board));
                let mut rotated = board;
                for _ in 0..4 {
                    rotated = Board::from_bits(
                        rotation(rotated.player_bits()),
                        rotation(rotated.opponent_bits()),
                    )
                    .unwrap();
                    assert_eq!(
                        reference,
                        net.evaluate(
                            &Features::of(&rotated),
                            super::super::global_inputs(&rotated)
                        ),
                        "{a:?}"
                    );
                }
                board = if board.get_moves() == 0 {
                    board.board_after_pass()
                } else {
                    board.board_after_move(crate::test_util::random_move(
                        board.get_moves(),
                        &mut seed,
                    ))
                };
            }
        }
    }
    #[test]
    fn direct_incremental_cache_matches_refresh_through_games() {
        for a in [
            OrientedArchitecture::Direct64,
            OrientedArchitecture::Direct128Pw,
            OrientedArchitecture::LocalOriented64,
            OrientedArchitecture::LocalPairwise64,
            OrientedArchitecture::Oriented64Skip,
            OrientedArchitecture::Oriented64W2_8,
            OrientedArchitecture::Oriented128,
            OrientedArchitecture::Oriented128W2_8,
            OrientedArchitecture::LocalOriented64W2_8,
            OrientedArchitecture::LocalOriented64W2_16,
            OrientedArchitecture::LocalOriented128W2_8,
            OrientedArchitecture::LocalDual32W2_16,
            OrientedArchitecture::Direct64B6W2_16,
            OrientedArchitecture::Direct32DualB6W2_16,
            OrientedArchitecture::Direct64DualB6W2_16,
            OrientedArchitecture::Direct128B6W2_16,
            OrientedArchitecture::Direct128PwB6W2_16,
            OrientedArchitecture::Direct64DualG1B6W2_16,
            OrientedArchitecture::Direct128PwL3_16,
            OrientedArchitecture::Direct128PwPool64,
            OrientedArchitecture::Direct128PwW2_32,
            OrientedArchitecture::Direct256PwB6W2_16,
            OrientedArchitecture::Direct512PwB6W2_16,
            OrientedArchitecture::Unshared64PwB6W2_32,
            OrientedArchitecture::Unshared128PwB6W2_32,
            OrientedArchitecture::Unshared128PwB3Direct,
        ] {
            if !a.is_direct() {
                continue;
            }
            let model = PatternModel::zero().with_oriented(network(a)).unwrap();
            let mut cache = DirectAccCache::default();
            let mut board = Board::new();
            let mut state = super::super::EvalState::from_board(board);
            let mut seed = 911;
            while !board.is_terminal() {
                let expected = model.evaluate_state_and_moves(&board, &state);
                let moves = board.get_moves();
                let globals = super::super::pen::global_inputs_with_moves(
                    &board,
                    moves.count_ones(),
                    board.get_opponent_moves().count_ones(),
                );
                let raw = model.oriented().unwrap().evaluate_direct_state(
                    super::super::phase_of(&board),
                    &state.current_indices()[..crate::FEATURE_COUNT],
                    globals,
                    Some(&mut cache),
                );
                let cached = (((raw + raw.signum() * 64) / 128).clamp(-64, 64), moves);
                assert_eq!(cached, expected, "{a:?} at {} empties", board.empty_count());
                if board.get_moves() == 0 {
                    board = board.board_after_pass();
                    state = state.passed();
                } else {
                    let bit = crate::test_util::random_move(board.get_moves(), &mut seed);
                    let flips = board.flip_mask(bit);
                    state = state.played(bit, flips);
                    board = board.after_known_move(bit, flips);
                }
            }
        }
    }
    #[test]
    fn shared_table_schema_round_trips_and_rejects_bad_weights() {
        let a = OrientedArchitecture::Pairwise64;
        let net = network(a);
        let expected = net.evaluate(
            &Features::of(&Board::new()),
            super::super::global_inputs(&Board::new()),
        );
        let pattern = PatternModel::zero().with_oriented(net).unwrap();
        let mut bytes = Vec::new();
        Model::from_pattern(pattern).write_to(&mut bytes).unwrap();
        assert_eq!(&bytes[..8], b"DPR2\x05\x00\x00\x00");
        let decoded = Model::from_bytes(&bytes).unwrap();
        assert_eq!(
            decoded.pattern.oriented.as_ref().unwrap().evaluate(
                &Features::of(&Board::new()),
                super::super::global_inputs(&Board::new())
            ),
            expected
        );
        let max_bytes = if cfg!(feature = "nn-full-14") {
            90_000_000
        } else {
            74_000_000
        };
        assert!(
            bytes.len() < max_bytes,
            "i16 embedding table must be compact ({} >= {max_bytes})",
            bytes.len()
        );
        let mut again = Vec::new();
        decoded.write_to(&mut again).unwrap();
        assert_eq!(bytes, again);
        bytes.pop();
        assert!(Model::from_bytes(&bytes).is_err());
        let mut bad = network(a);
        bad.embeddings[0][0] = ORIENTED_Q_SCALE as i16 + 1;
        assert!(bad.validate().is_err());
        bad = network(a);
        bad.heads[0].pop();
        assert!(bad.validate().is_err());
    }

    #[test]
    fn fusion_preserves_every_activation_and_score_including_rotations() {
        for a in [
            OrientedArchitecture::Oriented32,
            OrientedArchitecture::Oriented64,
            OrientedArchitecture::Pairwise64,
            OrientedArchitecture::Pairwise64Skip,
        ] {
            let net = network(a);
            let layout = net.fusion_layout();
            let fused = net.fuse_phase(0, &layout);
            assert_eq!(fused.bytes(), layout.phase_bytes(a.block()));
            assert!(layout.representatives.len() < NN_WEIGHT_COUNT / 10);
            assert_eq!(layout.row_of_state[0], layout.row_of_state[193]);
            let other_pattern = super::super::nn_table_sizes()[0];
            let matching = other_pattern + (193 - other_pattern % 193) % 193;
            assert_eq!(net.embeddings[0], net.embeddings[matching]);
            assert_ne!(layout.row_of_state[0], layout.row_of_state[matching]);
            let other_phase = net.fuse_phase(1, &layout);
            assert!(Arc::ptr_eq(&fused.row_of_state, &other_phase.row_of_state));
            let mut board = Board::new();
            let mut seed = 812;
            for _ in 0..160 {
                let mut rotated = board;
                for _ in 0..4 {
                    let mut f = Features::of(&rotated);
                    f.phase = seed as usize % 2;
                    let globals = super::super::global_inputs(&rotated);
                    let direct = net.forward_impl(&f, globals, None, true);
                    let table = if f.phase == 0 { &fused } else { &other_phase };
                    let fast = net.forward_impl(&f, globals, Some(table), true);
                    assert_eq!(direct.pre, fast.pre, "{a:?}");
                    assert_eq!(direct.hidden, fast.hidden);
                    assert_eq!(direct.pre2, fast.pre2);
                    assert_eq!(direct.hidden2, fast.hidden2);
                    assert_eq!(direct.raw, fast.raw);
                    rotated = Board::from_bits(
                        rotation(rotated.player_bits()),
                        rotation(rotated.opponent_bits()),
                    )
                    .unwrap();
                }
                board = if board.is_terminal() {
                    Board::new()
                } else if board.get_moves() == 0 {
                    board.board_after_pass()
                } else {
                    board.board_after_move(crate::test_util::random_move(
                        board.get_moves(),
                        &mut seed,
                    ))
                };
            }
        }
        let model = PatternModel::zero()
            .with_oriented(network(OrientedArchitecture::Oriented32))
            .unwrap();
        assert!(model.clone().with_fused_pen(&[0], 0).is_err());
        assert!(model.clone().with_fused_pen(&[60], 128).is_err());
        let fast = model.clone().with_fused_pen(&[0, 0], 64).unwrap();
        let network = model.oriented.as_ref().unwrap();
        let layout = network.fusion_layout();
        assert_eq!(
            fast.fused_pen_bytes(),
            layout.phase_bytes(8) + layout.index_bytes()
        );
        let two = model.clone().with_fused_pen(&[0, 1], 64).unwrap();
        assert_eq!(
            two.fused_pen_bytes(),
            2 * layout.phase_bytes(8) + layout.index_bytes()
        );
        assert!((fast.evaluate(&Board::new()) - model.evaluate(&Board::new())).abs() <= 8);
        let rule = crate::ProbCutRule {
            exact: false,
            depth: 6,
            empties: 40,
            shallow_depth: 2,
            slope: 1.,
            intercept: 0.,
            deviation: 2.,
        };
        let plain = Model::from_pattern(model.clone())
            .with_calibration(vec![rule], crate::ProbCutSigmas::NORMAL)
            .unwrap();
        let fast = Model::from_pattern(fast)
            .with_calibration(vec![rule], crate::ProbCutSigmas::NORMAL)
            .unwrap();
        let mut plain_bytes = Vec::new();
        plain.write_to(&mut plain_bytes).unwrap();
        let mut fast_bytes = Vec::new();
        fast.write_to(&mut fast_bytes).unwrap();
        assert_eq!(
            plain_bytes, fast_bytes,
            "fusion must not change serialized weights or MPC"
        );
        let decoded = Model::from_bytes(&fast_bytes).unwrap();
        assert!(decoded.has_calibration());
        assert!((decoded.pattern.evaluate(&Board::new()) - model.evaluate(&Board::new())).abs() <= 8);
        assert_eq!(model.with_fused_pen(&[], 0).unwrap().fused_pen_bytes(), 0);
    }
}
