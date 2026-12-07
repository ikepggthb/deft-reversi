//! Joint state-table/C4-head training with SCReLU, board-reflection data
//! augmentation (keeping un-mirrored pattern embeddings), Cosine LR decay,
//! and quantized `i16` export. A block from each phase is visited in random
//! order before the next block; the shared table never becomes 60 independently
//! trained tables or an average of separately trained models.
use crate::{
    Result, StoneRange,
    pen::Adam,
    phase::{Accumulator, PhaseWeights, Settings, Slot},
    rd,
};
use clap::{Args, ValueEnum};
use deft_reversi_engine::{
    Board, FEATURE_COUNT, Features, Model, NN_FEATURE_COUNT, NN_PATTERN_COUNT, NN_WEIGHT_COUNT,
    OrientedArchitecture as Architecture, OrientedNetwork, PEN_DIM, PHASE_COUNT, PatternModel,
    global_inputs, nn_table_sizes,
};
use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde::{Deserialize, Serialize};
use std::{
    f64::consts::PI,
    fs,
    path::{Path, PathBuf},
    sync::{
        Arc, Barrier,
        atomic::{AtomicBool, AtomicPtr, Ordering},
    },
    thread,
};

const CHANNELS: usize = NN_PATTERN_COUNT * PEN_DIM;
const MAX_INPUTS: usize = if CHANNELS * 4 + 3 > 512 {
    CHANNELS * 4 + 3
} else {
    512
};
const MAX_HEAD_LEN: usize = MAX_INPUTS * 32 + 32 + 128 * 16 + 16 + 32 + 1;

#[derive(Clone, Copy, Debug, ValueEnum, Serialize, Deserialize)]
enum Kind {
    Pooled32,
    PooledRaw32,
    Oriented32,
    Oriented64,
    Pairwise64,
    Pairwise64Skip,
    Direct64,
    Direct128Pw,
    LocalOriented64,
    LocalPairwise64,
    Oriented64Skip,
    #[value(name = "oriented64-w2-8")]
    Oriented64W28,
    Oriented128,
    #[value(name = "oriented128-w2-8")]
    Oriented128W28,
    #[value(name = "local-oriented64-w2-8")]
    LocalOriented64W28,
    #[value(name = "local-oriented64-w2-16")]
    LocalOriented64W216,
    #[value(name = "local-oriented128-w2-8")]
    LocalOriented128W28,
    #[value(name = "local-dual32-w2-16")]
    LocalDual32W216,
    #[value(name = "direct64-b6-w2-16")]
    Direct64B6W216,
    #[value(name = "direct64-b60-w2-16")]
    Direct64B60W216,
    #[value(name = "direct32-dual-b6-w2-16")]
    Direct32DualB6W216,
    #[value(name = "direct64-dual-b6-w2-16")]
    Direct64DualB6W216,
    #[value(name = "direct128-b6-w2-16")]
    Direct128B6W216,
    #[value(name = "direct128-pw-b6-w2-16")]
    Direct128PwB6W216,
    #[value(name = "direct64-dual-g1-b6-w2-16")]
    Direct64DualG1B6W216,
    #[value(name = "direct128-pw-l3-16")]
    Direct128PwL316,
    #[value(name = "direct128-pw-pool64")]
    Direct128PwPool64,
    #[value(name = "direct128-pw-w2-32")]
    Direct128PwW232,
    #[value(name = "direct256-pw-b6-w2-16")]
    Direct256PwB6W216,
    #[value(name = "direct512-pw-b6-w2-16")]
    Direct512PwB6W216,
    #[value(name = "unshared64-pw-b6-w2-32")]
    Unshared64PwB6W232,
    #[value(name = "unshared128-pw-b6-w2-32")]
    Unshared128PwB6W232,
    #[value(name = "unshared128-pw-b3-direct")]
    Unshared128PwB3Direct,
}
impl Kind {
    fn architecture(self) -> Architecture {
        match self {
            Self::Pooled32 => Architecture::Pooled32,
            Self::PooledRaw32 => Architecture::PooledRaw32,
            Self::Oriented32 => Architecture::Oriented32,
            Self::Oriented64 => Architecture::Oriented64,
            Self::Pairwise64 => Architecture::Pairwise64,
            Self::Pairwise64Skip => Architecture::Pairwise64Skip,
            Self::Direct64 => Architecture::Direct64,
            Self::Direct128Pw => Architecture::Direct128Pw,
            Self::LocalOriented64 => Architecture::LocalOriented64,
            Self::LocalPairwise64 => Architecture::LocalPairwise64,
            Self::Oriented64Skip => Architecture::Oriented64Skip,
            Self::Oriented64W28 => Architecture::Oriented64W2_8,
            Self::Oriented128 => Architecture::Oriented128,
            Self::Oriented128W28 => Architecture::Oriented128W2_8,
            Self::LocalOriented64W28 => Architecture::LocalOriented64W2_8,
            Self::LocalOriented64W216 => Architecture::LocalOriented64W2_16,
            Self::LocalOriented128W28 => Architecture::LocalOriented128W2_8,
            Self::LocalDual32W216 => Architecture::LocalDual32W2_16,
            Self::Direct64B6W216 => Architecture::Direct64B6W2_16,
            Self::Direct64B60W216 => Architecture::Direct64B60W2_16,
            Self::Direct32DualB6W216 => Architecture::Direct32DualB6W2_16,
            Self::Direct64DualB6W216 => Architecture::Direct64DualB6W2_16,
            Self::Direct128B6W216 => Architecture::Direct128B6W2_16,
            Self::Direct128PwB6W216 => Architecture::Direct128PwB6W2_16,
            Self::Direct64DualG1B6W216 => Architecture::Direct64DualG1B6W2_16,
            Self::Direct128PwL316 => Architecture::Direct128PwL3_16,
            Self::Direct128PwPool64 => Architecture::Direct128PwPool64,
            Self::Direct128PwW232 => Architecture::Direct128PwW2_32,
            Self::Direct256PwB6W216 => Architecture::Direct256PwB6W2_16,
            Self::Direct512PwB6W216 => Architecture::Direct512PwB6W2_16,
            Self::Unshared64PwB6W232 => Architecture::Unshared64PwB6W2_32,
            Self::Unshared128PwB6W232 => Architecture::Unshared128PwB6W2_32,
            Self::Unshared128PwB3Direct => Architecture::Unshared128PwB3Direct,
        }
    }
}

#[derive(Args, Debug)]
pub struct TrainArgs {
    #[arg(long)]
    data: PathBuf,
    #[arg(long)]
    work: PathBuf,
    #[arg(long)]
    out: PathBuf,
    #[arg(long, value_enum)]
    architecture: Kind,
    #[arg(long, default_value = "12..=63")]
    stones: StoneRange,
    #[arg(long, default_value_t = 4)]
    epochs: u32,
    /// Total epochs over which cosine LR decays (defaults to --epochs).
    /// Set explicitly when resuming epoch-by-epoch so the LR curve is identical.
    #[arg(long)]
    schedule_epochs: Option<u32>,
    /// Minimum LR ratio at the end of cosine decay (e.g. 0.05 = 5% of initial LR).
    #[arg(long, default_value_t = 0.05)]
    min_lr_ratio: f32,
    /// Maximum records per phase per epoch; omitted means the entire corpus.
    #[arg(long)]
    limit: Option<u64>,
    #[arg(long, default_value_t = 8192)]
    block_records: usize,
    #[arg(long, default_value_t = 256)]
    batch: usize,
    #[arg(long, default_value_t = 0.01)]
    embedding_lr: f32,
    #[arg(long, default_value_t = 0.001)]
    dense_lr: f32,
    #[arg(long, default_value_t = 0.05)]
    linear_lr: f32,
    #[arg(long, default_value_t = 0.0001)]
    l2: f32,
    #[arg(long, default_value_t = 4.)]
    huber_delta: f32,
    #[arg(long, default_value_t = 0.)]
    decay: f32,
    #[arg(long, default_value_t = 32.)]
    shrink: f32,
    #[arg(long, default_value_t = 1)]
    seed: u64,
    #[arg(long)]
    no_linear: bool,
    /// Disables mirror weight sharing in the linear pattern table.
    /// PEN embeddings are never mirror-shared; use board reflection augmentation instead.
    #[arg(long)]
    no_mirror: bool,
    /// Disables 50% random board-reflection data augmentation during training.
    #[arg(long)]
    no_mirror_aug: bool,
    /// Number of worker threads for parallel mini-batch forward/backward.
    #[arg(short = 't', long, default_value_t = 1)]
    threads: usize,
}

#[derive(Clone, Serialize, Deserialize)]
struct FloatNetwork {
    architecture: Architecture,
    embeddings: Vec<[f32; PEN_DIM]>,
    heads: Vec<Vec<f32>>,
}

struct FloatPass {
    inputs: [f32; MAX_INPUTS],
    pre: [f32; 512],
    hidden: [f32; 512],
    source: [f32; 256],
    pre2: [f32; 128],
    hidden2: [f32; 128],
    pool: [f32; 32],
    pool_argmax: [u8; 16],
    pre3: [f32; 64],
    hidden3: [f32; 64],
    output: f32,
}

#[inline]
fn screlu(x: f32) -> f32 {
    let c = x.clamp(0., 1.);
    c * c
}

#[inline]
fn screlu_slope(x: f32) -> f32 {
    if x > 0. && x < 1. { 2. * x } else { 0.01 }
}

#[inline]
fn clip_slope(x: f32) -> f32 {
    if x > 0. && x < 1. { 1. } else { 0.01 }
}

#[inline]
fn mirror_board(board: Board) -> Board {
    Board::from_bits(
        board.player_bits().swap_bytes(),
        board.opponent_bits().swap_bytes(),
    )
    .expect("vertical reflection preserves disjointness")
}

#[inline]
fn cosine_scale(progress: f64, min_ratio: f32) -> f32 {
    let t = progress.clamp(0., 1.);
    let min_r = f64::from(min_ratio);
    (min_r + (1. - min_r) * 0.5 * (1. + (PI * t).cos())) as f32
}

impl FloatNetwork {
    fn validate(&self) -> Result<()> {
        let emb_len = NN_WEIGHT_COUNT
            * self.architecture.emb_dirs()
            * self.architecture.emb_chunks()
            * self.architecture.emb_buckets();
        if self.embeddings.len() != emb_len
            || self.heads.len() != PHASE_COUNT
            || self
                .heads
                .iter()
                .any(|h| h.len() != self.architecture.layout().len)
            || self
                .embeddings
                .iter()
                .flatten()
                .any(|x| !x.is_finite() || x.abs() > 1.)
            || self
                .heads
                .iter()
                .flatten()
                .any(|x| !x.is_finite() || x.abs() > 65536.)
        {
            return Err("invalid float oriented PEN dimensions or weights".into());
        }
        Ok(())
    }

    fn forward(&self, features: &Features, globals: [u8; 3]) -> FloatPass {
        let a = self.architecture;
        let l = a.layout();
        let (directions, block, second) = (a.directions(), a.block(), a.second());
        let head = &self.heads[features.phase];
        let mut pass = FloatPass {
            inputs: [0.; MAX_INPUTS],
            pre: [0.; 512],
            hidden: [0.; 512],
            source: [0.; 256],
            pre2: [0.; 128],
            hidden2: [0.; 128],
            pool: [0.; 32],
            pool_argmax: [0; 16],
            pre3: [0.; 64],
            hidden3: [0.; 64],
            output: head[l.bias],
        };
        let nn = features.nn_patterns();
        if a.is_direct() {
            let chunks = a.emb_chunks();
            let emb_dirs = a.emb_dirs();
            let bucket_state_off = a.emb_bucket(features.phase) * NN_WEIGHT_COUNT * emb_dirs;
            let glob_base = if a.globals_to_l2() {
                CHANNELS * directions
            } else {
                0
            };
            for (x, g) in pass.inputs[glob_base..][..3].iter_mut().zip(globals) {
                *x = f32::from(g) / 127.;
            }
            if a.is_unshared() {
                let pre = &mut pass.pre[..block];
                pre.copy_from_slice(&head[l.b1..][..block]);
                for k in 0..3 {
                    let x = pass.inputs[k];
                    for (s, &w) in pre.iter_mut().zip(&head[k * block..][..block]) {
                        *s += x * w;
                    }
                }
                for p in 0..NN_PATTERN_COUNT {
                    for r in 0..4 {
                        let s = (bucket_state_off + r * NN_WEIGHT_COUNT + nn[p * 4 + r] as usize)
                            * chunks;
                        for c in 0..chunks {
                            for k in 0..PEN_DIM {
                                pre[c * PEN_DIM + k] += self.embeddings[s + c][k];
                            }
                        }
                    }
                }
                for (h, &x) in pass.hidden[..block].iter_mut().zip(pre.iter()) {
                    *h = if a.layer1_is_crelu() {
                        x.clamp(0., 1.)
                    } else {
                        screlu(x)
                    };
                }
                let n = a.source_block();
                for j in 0..n {
                    pass.source[j] = if a.is_pairwise() {
                        pass.hidden[j] * pass.hidden[n + j]
                    } else {
                        pass.hidden[j]
                    };
                }
            } else {
                for r in 0..4 {
                    let pre = &mut pass.pre[r * block..][..block];
                    pre.copy_from_slice(&head[l.b1..][..block]);
                    if !a.globals_to_l2() {
                        for k in 0..3 {
                            let x = pass.inputs[k];
                            for (s, &w) in pre.iter_mut().zip(&head[k * block..][..block]) {
                                *s += x * w;
                            }
                        }
                    }
                    for p in 0..NN_PATTERN_COUNT {
                        let s = (bucket_state_off + nn[p * 4 + r] as usize) * chunks;
                        for c in 0..chunks {
                            for k in 0..PEN_DIM {
                                pre[c * PEN_DIM + k] += self.embeddings[s + c][k];
                            }
                        }
                    }
                    for (h, &x) in pass.hidden[r * block..][..block].iter_mut().zip(pre.iter()) {
                        *h = if a.layer1_is_crelu() {
                            x.clamp(0., 1.)
                        } else {
                            screlu(x)
                        };
                    }
                    let n = a.source_block();
                    if a.is_dual_act() {
                        for (j, &p) in pre.iter().enumerate().take(block) {
                            pass.source[r * n + j] = pass.hidden[r * block + j];
                            pass.source[r * n + block + j] = p.clamp(0., 1.);
                        }
                    } else {
                        for j in 0..n {
                            pass.source[r * n + j] = if a.is_pairwise() {
                                pass.hidden[r * block + j] * pass.hidden[r * block + n + j]
                            } else {
                                pass.hidden[r * block + j]
                            };
                        }
                    }
                }
            }
        } else {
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
            if a == Architecture::Pooled32 {
                for x in &mut pass.inputs[..CHANNELS] {
                    *x = x.clamp(0., 1.);
                }
            }
            for (x, g) in pass.inputs[CHANNELS * directions..].iter_mut().zip(globals) {
                *x = f32::from(g) / 127.;
            }
            let pat_inputs = CHANNELS * a.w1_dirs();
            for r in 0..directions {
                let pre = &mut pass.pre[r * block..][..block];
                pre.copy_from_slice(&head[l.b1..][..block]);
                for k in 0..a.inputs() {
                    let index = if k < pat_inputs {
                        ((k / CHANNELS + r) % directions) * CHANNELS + k % CHANNELS
                    } else {
                        CHANNELS * directions + (k - pat_inputs)
                    };
                    let x = pass.inputs[index];
                    for (s, &w) in pre.iter_mut().zip(&head[k * block..][..block]) {
                        *s += x * w;
                    }
                }
                for (h, &x) in pass.hidden[r * block..][..block].iter_mut().zip(pre.iter()) {
                    *h = if a.layer1_is_crelu() {
                        x.clamp(0., 1.)
                    } else {
                        screlu(x)
                    };
                }
                let n = a.source_block();
                if a.is_dual_act() {
                    for (j, &p) in pre.iter().enumerate().take(block) {
                        pass.source[r * n + j] = pass.hidden[r * block + j];
                        pass.source[r * n + block + j] = p.clamp(0., 1.);
                    }
                } else {
                    for j in 0..n {
                        pass.source[r * n + j] = if a.is_pairwise() {
                            pass.hidden[r * block + j] * pass.hidden[r * block + n + j]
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
                pre.copy_from_slice(&head[l.b2..][..second]);
                for k in 0..n * directions {
                    let x = pass.source[((k / n + r) % directions) * n + k % n];
                    for (s, &w) in pre.iter_mut().zip(&head[l.w2 + k * second..][..second]) {
                        *s += x * w;
                    }
                }
                if a.globals_to_l2() {
                    for gk in 0..3 {
                        let x = pass.inputs[CHANNELS * directions + gk];
                        for (s, &w) in pre
                            .iter_mut()
                            .zip(&head[l.w2 + (n * directions + gk) * second..][..second])
                        {
                            *s += x * w;
                        }
                    }
                }
                for (h, &x) in pass.hidden2[r * second..][..second]
                    .iter_mut()
                    .zip(pre.iter())
                {
                    *h = if a.third() > 0 {
                        x.clamp(0., 1.)
                    } else {
                        screlu(x)
                    };
                }
            }
        }
        let third = a.third();
        if third > 0 {
            if a.is_l3_pool() {
                for j in 0..second {
                    let h0 = pass.hidden2[j];
                    let h1 = pass.hidden2[second + j];
                    let h2 = pass.hidden2[2 * second + j];
                    let h3 = pass.hidden2[3 * second + j];
                    pass.pool[j] = 0.25 * (h0 + h1 + h2 + h3);
                    let mut best = h0;
                    let mut arg = 0u8;
                    for (r, &v) in [h1, h2, h3].iter().enumerate() {
                        if v > best {
                            best = v;
                            arg = (r + 1) as u8;
                        }
                    }
                    pass.pool[second + j] = best;
                    pass.pool_argmax[j] = arg;
                }
                let pre = &mut pass.pre3[..third];
                pre.copy_from_slice(&head[l.b3..][..third]);
                for k in 0..second * 2 {
                    let x = pass.pool[k];
                    for (s, &w) in pre.iter_mut().zip(&head[l.w3 + k * third..][..third]) {
                        *s += x * w;
                    }
                }
                for (h, &x) in pass.hidden3[..third].iter_mut().zip(pre.iter()) {
                    *h = screlu(x);
                }
                pass.output += pass.hidden3[..third]
                    .iter()
                    .zip(&head[l.output..][..third])
                    .map(|(&h, &w)| h * w)
                    .sum::<f32>();
                if a.has_l2_skip() {
                    let sb = a.source_block();
                    for r in 0..directions {
                        pass.output += pass.source[r * sb..][..sb]
                            .iter()
                            .zip(&head[l.output + third..][..sb])
                            .map(|(&h, &w)| h * w)
                            .sum::<f32>();
                    }
                }
            } else {
                let sb = a.source_block();
                for r in 0..directions {
                    let pre = &mut pass.pre3[r * third..][..third];
                    pre.copy_from_slice(&head[l.b3..][..third]);
                    for k in 0..second * directions {
                        let x =
                            pass.hidden2[((k / second + r) % directions) * second + k % second];
                        for (s, &w) in pre.iter_mut().zip(&head[l.w3 + k * third..][..third]) {
                            *s += x * w;
                        }
                    }
                    for (h, &x) in pass.hidden3[r * third..][..third]
                        .iter_mut()
                        .zip(pre.iter())
                    {
                        *h = screlu(x);
                    }
                    let mut value: f32 = pass.hidden3[r * third..][..third]
                        .iter()
                        .zip(&head[l.output..][..third])
                        .map(|(&h, &w)| h * w)
                        .sum();
                    if a.has_l2_skip() {
                        value += pass.source[r * sb..][..sb]
                            .iter()
                            .zip(&head[l.output + third..][..sb])
                            .map(|(&h, &w)| h * w)
                            .sum::<f32>();
                    }
                    pass.output += value;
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
            let mut value: f32 = out[r * n..][..n]
                .iter()
                .zip(&head[l.output..][..n])
                .map(|(h, w)| h * w)
                .sum();
            if skip_n > 0 {
                value += pass.source[r * skip_n..][..skip_n]
                    .iter()
                    .zip(&head[l.output + n..][..skip_n])
                    .map(|(s, w)| s * w)
                    .sum::<f32>();
            }
            pass.output += value;
        }
        pass
    }
}

#[derive(Serialize, Deserialize)]
struct State {
    version: u32,
    identity: String,
    epochs: u32,
    network: FloatNetwork,
    squares: Vec<[f32; 8]>,
    seen: Vec<u32>,
    linear: Vec<Option<PhaseWeights>>,
    adam: Vec<Adam>,
    steps: Vec<u64>,
    trained: Vec<usize>,
}

impl State {
    fn new(
        a: Architecture,
        records: &[(u8, Vec<rd::Record>)],
        seed: u64,
        mirror_linear: bool,
        identity: String,
    ) -> Self {
        let mut random = StdRng::seed_from_u64(seed);
        let l = a.layout();
        let mut base = vec![0.; l.len];
        let bound = 0.5 * (6. / (a.inputs() + a.block()) as f32).sqrt();
        for x in &mut base[..l.b1] {
            *x = random.gen_range(-bound..bound);
        }
        if a.layer1_is_crelu() {
            // Positive initial bias keeps pairwise units active from step 0.
            base[l.b1..l.w2].fill(0.25);
        }
        if a.second() > 0 {
            let w2_in = a.source_block() * a.directions() + if a.globals_to_l2() { 3 } else { 0 };
            let b = (6. / (w2_in + a.second()) as f32).sqrt();
            for x in &mut base[l.w2..l.b2] {
                *x = random.gen_range(-b..b);
            }
            if a.is_unshared() {
                // Positive initial bias keeps single-direction SqrCReLU L2 units active from step 0.
                base[l.b2..l.w3].fill(0.25);
            }
        }
        if a.third() > 0 {
            // Positive initial bias keeps CReLU L2 and SqrCReLU L3 units active from step 0.
            base[l.b2..l.w3].fill(0.25);
            let b = (6. / (a.l3_inputs() + a.third()) as f32).sqrt();
            for x in &mut base[l.w3..l.b3] {
                *x = random.gen_range(-b..b);
            }
            base[l.b3..l.output].fill(0.25);
        }
        for x in &mut base[l.output..l.bias] {
            *x = random.gen_range(-0.25..0.25);
        }
        let linear = (0..PHASE_COUNT)
            .map(|p| {
                records
                    .iter()
                    .find(|(s, _)| *s as usize - 4 == p)
                    .map(|(_, r)| PhaseWeights::new(r, mirror_linear))
            })
            .collect();
        let init_emb = if a.is_unshared() {
            0.02
        } else if a.is_direct() {
            0.05
        } else {
            0.125
        };
        let emb_states = NN_WEIGHT_COUNT * a.emb_dirs() * a.emb_buckets();
        let emb_len = emb_states * a.emb_chunks();
        Self {
            version: 4,
            identity,
            epochs: 0,
            network: FloatNetwork {
                architecture: a,
                embeddings: vec![[init_emb; 8]; emb_len],
                heads: vec![base; PHASE_COUNT],
            },
            squares: vec![[0.; 8]; emb_len],
            seen: vec![0; emb_states],
            linear,
            adam: (0..PHASE_COUNT).map(|_| Adam::new(l.len)).collect(),
            steps: vec![0; PHASE_COUNT],
            trained: records.iter().map(|(s, _)| *s as usize - 4).collect(),
        }
    }

    /// All four uses of a tied head and repeated table reads contribute to a
    /// single gradient before the optimizer update.
    fn transposed_first(&self, phase: usize) -> Vec<f32> {
        let a = self.network.architecture;
        if a.inputs() == 0 {
            return Vec::new();
        }
        let mut transposed = vec![0.; a.layout().b1];
        for (j, row) in transposed.chunks_exact_mut(a.inputs()).enumerate() {
            for (k, x) in row.iter_mut().enumerate() {
                *x = self.network.heads[phase][k * a.block() + j];
            }
        }
        transposed
    }

    fn gradients(
        &self,
        f: &Features,
        pass: &FloatPass,
        grad: f32,
        transposed: Option<&[f32]>,
    ) -> ([f32; MAX_HEAD_LEN], [f32; MAX_INPUTS]) {
        let net = &self.network;
        let a = net.architecture;
        let l = a.layout();
        let (dirs, b, n, second) = (a.directions(), a.block(), a.source_block(), a.second());
        let h = &net.heads[f.phase];
        let mut g = [0.; MAX_HEAD_LEN];
        let mut input_g = [0.; MAX_INPUTS];
        let mut source_g = [0.; 256];
        let mut hidden_g = [0.; 512];
        g[l.bias] = grad;
        if second > 0 {
            let third = a.third();
            let mut h2_g = [0.0f32; 128];
            if third > 0 {
                if a.is_l3_pool() {
                    let mut pool_g = [0.0f32; 32];
                    for j in 0..third {
                        g[l.output + j] += grad * pass.hidden3[j];
                        let d3 = grad * h[l.output + j] * screlu_slope(pass.pre3[j]);
                        g[l.b3 + j] += d3;
                        for k in 0..second * 2 {
                            g[l.w3 + k * third + j] += d3 * pass.pool[k];
                            pool_g[k] += d3 * h[l.w3 + k * third + j];
                        }
                    }
                    for j in 0..second {
                        let avg_g = 0.25 * pool_g[j];
                        for r in 0..dirs {
                            h2_g[r * second + j] += avg_g;
                        }
                        let r_max = usize::from(pass.pool_argmax[j]);
                        h2_g[r_max * second + j] += pool_g[second + j];
                    }
                    if a.has_l2_skip() {
                        for r in 0..dirs {
                            for j in 0..n {
                                g[l.output + third + j] += grad * pass.source[r * n + j];
                                source_g[r * n + j] += grad * h[l.output + third + j];
                            }
                        }
                    }
                } else {
                    for r in 0..dirs {
                        for j in 0..third {
                            g[l.output + j] += grad * pass.hidden3[r * third + j];
                            let d3 = grad * h[l.output + j] * screlu_slope(pass.pre3[r * third + j]);
                            g[l.b3 + j] += d3;
                            for k in 0..second * dirs {
                                let idx = ((k / second + r) % dirs) * second + k % second;
                                g[l.w3 + k * third + j] += d3 * pass.hidden2[idx];
                                h2_g[idx] += d3 * h[l.w3 + k * third + j];
                            }
                        }
                    }
                    if a.has_l2_skip() {
                        for r in 0..dirs {
                            for j in 0..n {
                                g[l.output + third + j] += grad * pass.source[r * n + j];
                                source_g[r * n + j] += grad * h[l.output + third + j];
                            }
                        }
                    }
                }
            } else {
                for r in 0..dirs {
                    for j in 0..second {
                        g[l.output + j] += grad * pass.hidden2[r * second + j];
                        h2_g[r * second + j] = grad * h[l.output + j];
                    }
                }
            }
            for r in 0..dirs {
                for j in 0..second {
                    let slope2 = if third > 0 {
                        clip_slope(pass.pre2[r * second + j])
                    } else {
                        screlu_slope(pass.pre2[r * second + j])
                    };
                    let d = h2_g[r * second + j] * slope2;
                    g[l.b2 + j] += d;
                    for k in 0..n * dirs {
                        let index = ((k / n + r) % dirs) * n + k % n;
                        g[l.w2 + k * second + j] += d * pass.source[index];
                        source_g[index] += d * h[l.w2 + k * second + j];
                    }
                    if a.globals_to_l2() {
                        for gk in 0..3 {
                            g[l.w2 + (n * dirs + gk) * second + j] +=
                                d * pass.inputs[CHANNELS * dirs + gk];
                        }
                    }
                }
            }
            if a.has_skip() {
                for r in 0..dirs {
                    for j in 0..n {
                        g[l.output + second + j] += grad * pass.source[r * n + j];
                        source_g[r * n + j] += grad * h[l.output + second + j];
                    }
                }
            }
            if !a.is_dual_act() {
                for r in 0..dirs {
                    for j in 0..n {
                        if a.is_pairwise() {
                            hidden_g[r * b + j] =
                                source_g[r * n + j] * pass.hidden[r * b + n + j];
                            hidden_g[r * b + n + j] = source_g[r * n + j] * pass.hidden[r * b + j];
                        } else {
                            hidden_g[r * b + j] = source_g[r * n + j];
                        }
                    }
                }
            }
        } else if a.is_pairwise() {
            for r in 0..dirs {
                for j in 0..n {
                    g[l.output + j] += grad * pass.source[r * n + j];
                    let sg = grad * h[l.output + j];
                    hidden_g[r * b + j] = sg * pass.hidden[r * b + n + j];
                    hidden_g[r * b + n + j] = sg * pass.hidden[r * b + j];
                }
            }
        } else {
            for r in 0..dirs {
                for j in 0..b {
                    g[l.output + j] += grad * pass.hidden[r * b + j];
                    hidden_g[r * b + j] = grad * h[l.output + j];
                }
            }
        }
        for r in 0..dirs {
            let d: [f32; 128] = std::array::from_fn(|j| {
                if j < b {
                    if a.is_dual_act() {
                        let pre = pass.pre[r * b + j];
                        source_g[r * n + j] * screlu_slope(pre)
                            + source_g[r * n + b + j] * clip_slope(pre)
                    } else {
                        let s = if a.layer1_is_crelu() {
                            clip_slope(pass.pre[r * b + j])
                        } else {
                            screlu_slope(pass.pre[r * b + j])
                        };
                        hidden_g[r * b + j] * s
                    }
                } else {
                    0.
                }
            });
            if a.is_direct() {
                for j in 0..b {
                    g[l.b1 + j] += d[j];
                    input_g[r * b + j] = d[j];
                }
                if !a.globals_to_l2() {
                    for k in 0..3 {
                        let x = pass.inputs[k];
                        for j in 0..b {
                            g[k * b + j] += d[j] * x;
                        }
                    }
                }
                continue;
            }
            for j in 0..b {
                g[l.b1 + j] += d[j];
            }
            let w1_dirs = a.w1_dirs();
            let pat_inputs = CHANNELS * w1_dirs;
            for k in 0..a.inputs() {
                let index = if k < pat_inputs {
                    ((k / CHANNELS + r) % dirs) * CHANNELS + k % CHANNELS
                } else {
                    CHANNELS * dirs + (k - pat_inputs)
                };
                for j in 0..b {
                    g[k * b + j] += d[j] * pass.inputs[index];
                }
            }
            if let Some(weights) = transposed {
                // SIMD across independent inputs, retaining exactly the same
                // j-then-r accumulation order for every input as the scalar dot.
                for (j, &dj) in d[..b].iter().enumerate() {
                    let row = &weights[j * a.inputs()..][..a.inputs()];
                    for relative in 0..w1_dirs {
                        let to = ((relative + r) % dirs) * CHANNELS;
                        for (sum, &w) in input_g[to..][..CHANNELS]
                            .iter_mut()
                            .zip(&row[relative * CHANNELS..][..CHANNELS])
                        {
                            *sum += dj * w;
                        }
                    }
                    for (sum, &w) in input_g[CHANNELS * dirs..CHANNELS * dirs + 3]
                        .iter_mut()
                        .zip(&row[pat_inputs..])
                    {
                        *sum += dj * w;
                    }
                }
            } else {
                for k in 0..a.inputs() {
                    let index = if k < pat_inputs {
                        ((k / CHANNELS + r) % dirs) * CHANNELS + k % CHANNELS
                    } else {
                        CHANNELS * dirs + (k - pat_inputs)
                    };
                    for j in 0..b {
                        input_g[index] += d[j] * h[k * b + j];
                    }
                }
            }
        }
        if a == Architecture::Pooled32 {
            let nn = f.nn_patterns();
            let mut sums = [0.; CHANNELS];
            for p in 0..NN_PATTERN_COUNT {
                for r in 0..4 {
                    for k in 0..8 {
                        sums[p * 8 + k] += net.embeddings[nn[p * 4 + r] as usize][k];
                    }
                }
            }
            for k in 0..CHANNELS {
                input_g[k] *= clip_slope(sums[k]);
            }
        }
        (g, input_g)
    }

    #[cfg(test)]
    fn update_embeddings(&mut self, f: &Features, d: &[f32; MAX_INPUTS], lr: f32) {
        let a = self.network.architecture;
        let nn = f.nn_patterns();
        if a.is_direct() {
            let chunks = a.emb_chunks();
            let b = a.block();
            let emb_dirs = a.emb_dirs();
            let bucket_state_off = a.emb_bucket(f.phase) * NN_WEIGHT_COUNT * emb_dirs;
            if a.is_unshared() {
                for (i, &idx) in nn.iter().enumerate() {
                    let r = i % 4;
                    let state = bucket_state_off + r * NN_WEIGHT_COUNT + idx as usize;
                    self.seen[state] += 1;
                    for c in 0..chunks {
                        let row = state * chunks + c;
                        for j in 0..8 {
                            let gj = d[c * 8 + j];
                            self.squares[row][j] += gj * gj;
                            self.network.embeddings[row][j] = (self.network.embeddings[row][j]
                                - lr * gj / (self.squares[row][j].sqrt() + 1e-8))
                                .clamp(-1., 1.);
                        }
                    }
                }
                return;
            }
            for i in 0..NN_FEATURE_COUNT {
                if nn[..i].contains(&nn[i]) {
                    continue;
                }
                let state = bucket_state_off + nn[i] as usize;
                let mut grads = [[0.; 8]; 16];
                for k in i..NN_FEATURE_COUNT {
                    if nn[k] == nn[i] {
                        let base = (k % 4) * b;
                        for (c, g) in grads.iter_mut().enumerate().take(chunks) {
                            for j in 0..8 {
                                g[j] += d[base + c * 8 + j];
                            }
                        }
                        self.seen[state] += 1;
                    }
                }
                for (c, g) in grads.iter().enumerate().take(chunks) {
                    let row = state * chunks + c;
                    for (j, &gj) in g.iter().enumerate() {
                        self.squares[row][j] += gj * gj;
                        self.network.embeddings[row][j] = (self.network.embeddings[row][j]
                            - lr * gj / (self.squares[row][j].sqrt() + 1e-8))
                            .clamp(-1., 1.);
                    }
                }
            }
            return;
        }
        let dirs = a.directions();
        for i in 0..NN_FEATURE_COUNT {
            if nn[..i].contains(&nn[i]) {
                continue;
            }
            let state = nn[i] as usize;
            let mut grad = [0.; 8];
            for k in i..NN_FEATURE_COUNT {
                if nn[k] == nn[i] {
                    let input = if dirs == 1 {
                        k / 4 * 8
                    } else {
                        k % 4 * CHANNELS + k / 4 * 8
                    };
                    for j in 0..8 {
                        grad[j] += d[input + j];
                    }
                    self.seen[state] += 1;
                }
            }
            for (j, g) in grad.into_iter().enumerate() {
                self.squares[state][j] += g * g;
                self.network.embeddings[state][j] = (self.network.embeddings[state][j]
                    - lr * g / (self.squares[state][j].sqrt() + 1e-8))
                    .clamp(-1., 1.);
            }
        }
    }

    fn export(&self, shrink: f32) -> Result<Vec<u8>> {
        let a = self.network.architecture;
        let chunks = a.emb_chunks();
        let default_emb = if a.is_direct() { 0.05 } else { 0.125 };
        let mut embeddings = self.network.embeddings.clone();
        for bucket in 0..a.emb_buckets() {
            let mut offset = bucket * NN_WEIGHT_COUNT;
            for size in nn_table_sizes() {
            let mut mean = [[0f64; PEN_DIM]; 4];
            let mut count = 0f64;
            for i in offset..offset + size {
                let n = f64::from(self.seen[i]);
                count += n;
                for (c, mean_c) in mean.iter_mut().enumerate().take(chunks) {
                    for (sum, &x) in mean_c
                        .iter_mut()
                        .zip(&self.network.embeddings[i * chunks + c])
                    {
                        *sum += n * f64::from(x);
                    }
                }
            }
            for i in offset..offset + size {
                let seen = self.seen[i] as f32;
                let keep = if seen + shrink > 0. {
                    seen / (seen + shrink)
                } else {
                    0.
                };
                for (c, mean_c) in mean.iter().enumerate().take(chunks) {
                    let row = i * chunks + c;
                    for (j, &sum) in mean_c.iter().enumerate() {
                        let avg = if count > 0. {
                            (sum / count) as f32
                        } else {
                            default_emb
                        };
                        embeddings[row][j] =
                            avg + keep * (self.network.embeddings[row][j] - avg);
                    }
                }
            }
            offset += size;
            }
        }
        let nearest = |p: usize| {
            *self
                .trained
                .iter()
                .min_by_key(|&&q| (p.abs_diff(q), q))
                .unwrap()
        };
        let phases = (0..PHASE_COUNT)
            .map(|p| self.linear[nearest(p)].as_ref().unwrap().export(shrink))
            .collect();
        let heads: Vec<Vec<f32>> = (0..PHASE_COUNT)
            .map(|p| self.network.heads[nearest(p)].clone())
            .collect();
        let net = OrientedNetwork::from_f32(self.network.architecture, &embeddings, &heads)?;
        let model = PatternModel::new(phases)?.with_oriented(net)?;
        let mut bytes = Vec::new();
        Model::from_pattern(model).write_to(&mut bytes)?;
        Ok(bytes)
    }
}

fn atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let temporary = path.with_extension("tmp");
    fs::write(&temporary, bytes)?;
    fs::rename(temporary, path)?;
    Ok(())
}

#[derive(Clone)]
struct SampleOut {
    f_linear: Features,
    nn: [u32; NN_FEATURE_COUNT],
    output: f32,
    error: f32,
    grad: f32,
    d: [f32; MAX_INPUTS],
}

impl Default for SampleOut {
    fn default() -> Self {
        let empty = Features::of(&Board::new());
        Self {
            f_linear: empty,
            nn: [0; NN_FEATURE_COUNT],
            output: 0.,
            error: 0.,
            grad: 0.,
            d: [0.; MAX_INPUTS],
        }
    }
}

struct BatchJob {
    state: *const State,
    boards: *const Board,
    values: *const i8,
    transposed: *const f32,
    transposed_len: usize,
    results: *mut SampleOut,
    thread_grads: *mut Vec<f32>,
    len: usize,
    phase: usize,
    huber_delta: f32,
}

struct UpdateJob {
    arch: Architecture,
    phase: usize,
    results: *const SampleOut,
    len: usize,
    emb_ptr: *mut [f32; PEN_DIM],
    sq_ptr: *mut [f32; PEN_DIM],
    seen_ptr: *mut u32,
    emb_lr: f32,
    lin_pat_ptr: *mut Slot,
    linear_settings: Settings,
}

enum PoolJob {
    Forward(BatchJob),
    Update(UpdateJob),
}

const LIN_PATTERN_COUNT: usize = FEATURE_COUNT / 4;

/// SAFETY: `BatchPool` synchronizes worker access strictly between `start` and `end`
/// barriers. Each worker `tid` updates strictly disjoint pattern ranges `nn_start..nn_end`
/// (within `embeddings`, `squares`, `seen`) and `lin_start..lin_end` (within `linear.patterns`).
/// Because every pattern's indices (even under mirror weight sharing) stay strictly within
/// its own table slice, concurrent workers never alias the same element.
unsafe fn run_update_chunk(job: &UpdateJob, tid: usize, threads: usize) {
    let results = unsafe { std::slice::from_raw_parts(job.results, job.len) };
    let a = job.arch;
    let nn_start = NN_PATTERN_COUNT * tid / threads;
    let nn_end = NN_PATTERN_COUNT * (tid + 1) / threads;
    if nn_start < nn_end {
        if a.is_direct() {
            let chunks = a.emb_chunks();
            let b = a.block();
            let emb_dirs = a.emb_dirs();
            let bucket_state_off = a.emb_bucket(job.phase) * NN_WEIGHT_COUNT * emb_dirs;
            if a.is_unshared() {
                for out in results {
                    let nn = &out.nn;
                    for pat in nn_start..nn_end {
                        let base_i = pat * 4;
                        for r in 0..4 {
                            let state = bucket_state_off
                                + r * NN_WEIGHT_COUNT
                                + nn[base_i + r] as usize;
                            unsafe {
                                *job.seen_ptr.add(state) += 1;
                                for c in 0..chunks {
                                    let row = state * chunks + c;
                                    let sq = &mut *job.sq_ptr.add(row);
                                    let emb = &mut *job.emb_ptr.add(row);
                                    for j in 0..8 {
                                        let gj = out.d[c * 8 + j];
                                        sq[j] += gj * gj;
                                        emb[j] = (emb[j]
                                            - job.emb_lr * gj / (sq[j].sqrt() + 1e-8))
                                            .clamp(-1., 1.);
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                for out in results {
                    let nn = &out.nn;
                    for pat in nn_start..nn_end {
                        let base_i = pat * 4;
                        for r in 0..4 {
                            let idx = nn[base_i + r];
                            if nn[base_i..base_i + r].contains(&idx) {
                                continue;
                            }
                            let state = bucket_state_off + idx as usize;
                            let mut grads = [[0.0f32; 8]; 16];
                            let mut count = 0u32;
                            for k in r..4 {
                                if nn[base_i + k] == idx {
                                    let base = k * b;
                                    for (c, g) in grads.iter_mut().enumerate().take(chunks) {
                                        for (j, gj) in g.iter_mut().enumerate() {
                                            *gj += out.d[base + c * 8 + j];
                                        }
                                    }
                                    count += 1;
                                }
                            }
                            unsafe {
                                *job.seen_ptr.add(state) += count;
                                for (c, g) in grads.iter_mut().enumerate().take(chunks) {
                                    let row = state * chunks + c;
                                    let sq = &mut *job.sq_ptr.add(row);
                                    let emb = &mut *job.emb_ptr.add(row);
                                    for (j, &gj) in g.iter().enumerate() {
                                        sq[j] += gj * gj;
                                        emb[j] = (emb[j]
                                            - job.emb_lr * gj / (sq[j].sqrt() + 1e-8))
                                            .clamp(-1., 1.);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else {
            let dirs = a.directions();
            for out in results {
                let nn = &out.nn;
                for pat in nn_start..nn_end {
                    let base_i = pat * 4;
                    for r in 0..4 {
                        let idx = nn[base_i + r];
                        if nn[base_i..base_i + r].contains(&idx) {
                            continue;
                        }
                        let state = idx as usize;
                        let mut grad = [0.0f32; 8];
                        let mut count = 0u32;
                        for k in r..4 {
                            if nn[base_i + k] == idx {
                                let input = if dirs == 1 {
                                    pat * 8
                                } else {
                                    k * CHANNELS + pat * 8
                                };
                                for (j, gj) in grad.iter_mut().enumerate() {
                                    *gj += out.d[input + j];
                                }
                                count += 1;
                            }
                        }
                        unsafe {
                            *job.seen_ptr.add(state) += count;
                            let sq = &mut *job.sq_ptr.add(state);
                            let emb = &mut *job.emb_ptr.add(state);
                            for (j, &gj) in grad.iter().enumerate() {
                                sq[j] += gj * gj;
                                emb[j] = (emb[j] - job.emb_lr * gj / (sq[j].sqrt() + 1e-8))
                                    .clamp(-1., 1.);
                            }
                        }
                    }
                }
            }
        }
    }
    if !job.lin_pat_ptr.is_null() {
        let lin_start = LIN_PATTERN_COUNT * tid / threads;
        let lin_end = LIN_PATTERN_COUNT * (tid + 1) / threads;
        if lin_start < lin_end {
            for out in results {
                let pats = &out.f_linear.patterns;
                for pat in lin_start..lin_end {
                    let base_i = pat * 4;
                    for r in 0..4 {
                        let idx = pats[base_i + r];
                        if pats[base_i..base_i + r].contains(&idx) {
                            continue;
                        }
                        let mut times = 1u32;
                        for k in (r + 1)..4 {
                            if pats[base_i + k] == idx {
                                times += 1;
                            }
                        }
                        unsafe {
                            (*job.lin_pat_ptr.add(idx as usize))
                                .update(out.grad * times as f32, &job.linear_settings);
                        }
                    }
                }
            }
        }
    }
}

/// SAFETY: `BatchPool` synchronizes worker access strictly between `start` and `end`
/// barriers while `state`, `boards`, `values`, `transposed` are read-only and each
/// worker writes only to its disjoint slice of `results` and its own `thread_grads[tid]`.
unsafe fn run_chunk(job: &BatchJob, tid: usize, threads: usize) {
    let start = job.len * tid / threads;
    let end = job.len * (tid + 1) / threads;
    let state = unsafe { &*job.state };
    let boards = unsafe { std::slice::from_raw_parts(job.boards, job.len) };
    let values = unsafe { std::slice::from_raw_parts(job.values, job.len) };
    let transposed = unsafe { std::slice::from_raw_parts(job.transposed, job.transposed_len) };
    let grads = unsafe { &mut *job.thread_grads.add(tid) };
    grads.fill(0.);
    let p = job.phase;
    let linear = state.linear[p].as_ref().unwrap();
    let standalone = state.network.architecture.is_standalone();
    for i in start..end {
        let board = boards[i];
        let f_linear = if standalone {
            Features::of(&board)
        } else {
            linear.features(&board)
        };
        let f_pen = Features::of(&board);
        let globals = global_inputs(&board);
        let pass = state.network.forward(&f_pen, globals);
        let pred = if standalone {
            pass.output
        } else {
            linear.predict(&f_linear) + pass.output
        };
        let error = pred - f32::from(values[i]);
        let grad = error.clamp(-job.huber_delta, job.huber_delta);
        let (g, d) = state.gradients(&f_pen, &pass, grad, Some(transposed));
        for (sum, x) in grads.iter_mut().zip(g) {
            *sum += x;
        }
        let nn = f_pen.nn_patterns();
        unsafe {
            *job.results.add(i) = SampleOut {
                f_linear,
                nn,
                output: pass.output,
                error,
                grad,
                d,
            };
        }
    }
}

struct BatchPool {
    threads: usize,
    start: Arc<Barrier>,
    end: Arc<Barrier>,
    job: Arc<AtomicPtr<PoolJob>>,
    stop: Arc<AtomicBool>,
    workers: Vec<thread::JoinHandle<()>>,
}

impl BatchPool {
    fn new(threads: usize) -> Self {
        let start = Arc::new(Barrier::new(threads));
        let end = Arc::new(Barrier::new(threads));
        let job = Arc::new(AtomicPtr::new(std::ptr::null_mut()));
        let stop = Arc::new(AtomicBool::new(false));
        let mut workers = Vec::with_capacity(threads.saturating_sub(1));
        for tid in 1..threads {
            let start = Arc::clone(&start);
            let end = Arc::clone(&end);
            let job = Arc::clone(&job);
            let stop = Arc::clone(&stop);
            workers.push(thread::spawn(move || {
                loop {
                    start.wait();
                    if stop.load(Ordering::Acquire) {
                        break;
                    }
                    let ptr = job.load(Ordering::Acquire);
                    // SAFETY: valid for the duration between `start` and `end` barriers.
                    unsafe {
                        match &*ptr {
                            PoolJob::Forward(j) => run_chunk(j, tid, threads),
                            PoolJob::Update(j) => run_update_chunk(j, tid, threads),
                        }
                    }
                    end.wait();
                }
            }));
        }
        Self {
            threads,
            start,
            end,
            job,
            stop,
            workers,
        }
    }

    fn dispatch(&self, job: &PoolJob) {
        if self.threads == 1 {
            // SAFETY: single-threaded direct call; `job` pointers are valid.
            unsafe {
                match job {
                    PoolJob::Forward(j) => run_chunk(j, 0, 1),
                    PoolJob::Update(j) => run_update_chunk(j, 0, 1),
                }
            }
            return;
        }
        self.job
            .store(job as *const PoolJob as *mut PoolJob, Ordering::Release);
        self.start.wait();
        // SAFETY: valid for the duration between `start` and `end` barriers.
        unsafe {
            match job {
                PoolJob::Forward(j) => run_chunk(j, 0, self.threads),
                PoolJob::Update(j) => run_update_chunk(j, 0, self.threads),
            }
        }
        self.end.wait();
    }
}

impl Drop for BatchPool {
    fn drop(&mut self) {
        if self.threads > 1 {
            self.stop.store(true, Ordering::Release);
            self.start.wait();
            for worker in self.workers.drain(..) {
                let _ = worker.join();
            }
        }
    }
}

pub fn run(args: TrainArgs) -> Result<()> {
    let base_settings = Settings {
        lr: args.linear_lr,
        l2: args.l2,
        huber_delta: args.huber_delta,
        mirror: !args.no_mirror,
    };
    base_settings.validate()?;
    let schedule_epochs = args.schedule_epochs.unwrap_or(args.epochs);
    let threads = args.threads.max(1);
    if args.block_records == 0
        || args.batch == 0
        || args.threads == 0
        || args.limit == Some(0)
        || args.epochs == 0
        || schedule_epochs == 0
        || !args.min_lr_ratio.is_finite()
        || !(0. ..=1.).contains(&args.min_lr_ratio)
        || !args.embedding_lr.is_finite()
        || args.embedding_lr <= 0.
        || !args.dense_lr.is_finite()
        || args.dense_lr <= 0.
        || !args.shrink.is_finite()
        || args.shrink < 0.
        || !args.decay.is_finite()
        || args.decay < 0.
        || args.decay * args.dense_lr >= 1.
    {
        return Err("invalid training settings".into());
    }
    let mut records = Vec::new();
    let mut files = Vec::new();
    for s in args.stones.iter() {
        let path = rd::path(&args.data, s, "train");
        if !path.exists() {
            continue;
        }
        let n = rd::count(&path)?.min(args.limit.unwrap_or(u64::MAX));
        if n == 0 {
            continue;
        }
        files.push((s, path.clone(), n, rd::fingerprint(&path)?));
        records.push((
            s,
            rd::read_slice(&path, s, 0, args.block_records.min(n as usize))?,
        ));
    }
    if files.is_empty() {
        return Err("no training records".into());
    }
    let identity = serde_json::to_string(&(
        args.architecture,
        &files,
        &base_settings,
        args.embedding_lr,
        args.dense_lr,
        args.decay,
        args.seed,
        args.batch,
        args.block_records,
        args.no_linear,
        args.no_mirror_aug,
        schedule_epochs,
        args.min_lr_ratio,
    ))?;
    let checkpoint = args.work.join("checkpoint.bin");
    let mut state: State = if checkpoint.exists() {
        let state: State = bincode::deserialize(&fs::read(&checkpoint)?)?;
        if state.version != 4 || state.identity != identity {
            return Err("checkpoint settings/data differ; use a new --work directory".into());
        }
        state.network.validate()?;
        state
    } else {
        State::new(
            args.architecture.architecture(),
            &records,
            args.seed,
            base_settings.mirror,
            identity,
        )
    };
    drop(records);
    if args.epochs < state.epochs {
        return Err("--epochs is less than completed checkpoint epochs".into());
    }
    let blocks_per_epoch: usize = files
        .iter()
        .map(|(_, _, n, _)| (*n as usize).div_ceil(args.block_records))
        .sum();
    let total_schedule_blocks = (blocks_per_epoch as f64) * f64::from(schedule_epochs);
    let pool = BatchPool::new(threads);
    let layout_len = state.network.architecture.layout().len;
    let mut boards = vec![Board::new(); args.batch];
    let mut values = vec![0i8; args.batch];
    let mut results = vec![SampleOut::default(); args.batch];
    let mut thread_grads: Vec<Vec<f32>> = (0..threads).map(|_| vec![0.; layout_len]).collect();
    let mut grads = vec![0.; layout_len];
    while state.epochs < args.epochs {
        let mut random = StdRng::seed_from_u64(args.seed.wrapping_add(u64::from(state.epochs)));
        // Interleave phases globally; independently permute block order for each phase.
        let mut blocks: Vec<Vec<u64>> = files
            .iter()
            .map(|(_, _, n, _)| {
                let mut b: Vec<_> = (0..*n).step_by(args.block_records).collect();
                b.shuffle(&mut random);
                b
            })
            .collect();
        let mut metrics = Accumulator::default();
        let mut output_sums = [0f64; PHASE_COUNT];
        let mut output_counts = [0u64; PHASE_COUNT];
        let mut block_done = 0usize;
        while blocks.iter().any(|b| !b.is_empty()) {
            let mut order: Vec<_> = (0..files.len()).collect();
            order.shuffle(&mut random);
            for index in order {
                let Some(start) = blocks[index].pop() else {
                    continue;
                };
                let progress = (f64::from(state.epochs) * (blocks_per_epoch as f64)
                    + (block_done as f64))
                    / total_schedule_blocks.max(1.);
                let lr_scale = cosine_scale(progress, args.min_lr_ratio);
                block_done += 1;
                let block_settings = Settings {
                    lr: base_settings.lr * lr_scale,
                    ..base_settings
                };
                let emb_lr = args.embedding_lr * lr_scale;
                let dense_lr = args.dense_lr * lr_scale;
                let (s, path, count, _) = &files[index];
                let p = *s as usize - 4;
                let mut batch = rd::read_slice(
                    path,
                    *s,
                    start,
                    args.block_records.min((count - start) as usize),
                )?;
                batch.shuffle(&mut random);
                for samples in batch.chunks(args.batch) {
                    let len = samples.len();
                    for (i, r) in samples.iter().enumerate() {
                        boards[i] = if state.network.architecture.is_unshared() {
                            r.board.symmetries()[random.gen_range(0..8)]
                        } else if !args.no_mirror_aug && random.r#gen::<bool>() {
                            mirror_board(r.board)
                        } else {
                            r.board
                        };
                        values[i] = r.value;
                    }
                    // All weights stay fixed during the mini-batch forward/backward,
                    // enabling lock-free parallel evaluation across `threads`.
                    let transposed = state.transposed_first(p);
                    let job = PoolJob::Forward(BatchJob {
                        state: &state,
                        boards: boards.as_ptr(),
                        values: values.as_ptr(),
                        transposed: transposed.as_ptr(),
                        transposed_len: transposed.len(),
                        results: results.as_mut_ptr(),
                        thread_grads: thread_grads.as_mut_ptr(),
                        len,
                        phase: p,
                        huber_delta: args.huber_delta,
                    });
                    pool.dispatch(&job);
                    grads.fill(0.);
                    for tg in &thread_grads {
                        for (sum, &x) in grads.iter_mut().zip(tg) {
                            *sum += x;
                        }
                    }
                    for g in &mut grads {
                        *g /= len as f32;
                    }
                    let update_linear =
                        !args.no_linear && !state.network.architecture.is_standalone();
                    let lin_pat_ptr = if update_linear {
                        state.linear[p].as_mut().unwrap().patterns_mut_ptr()
                    } else {
                        std::ptr::null_mut()
                    };
                    let ujob = PoolJob::Update(UpdateJob {
                        arch: state.network.architecture,
                        phase: p,
                        results: results.as_ptr(),
                        len,
                        emb_ptr: state.network.embeddings.as_mut_ptr(),
                        sq_ptr: state.squares.as_mut_ptr(),
                        seen_ptr: state.seen.as_mut_ptr(),
                        emb_lr,
                        lin_pat_ptr,
                        linear_settings: block_settings,
                    });
                    pool.dispatch(&ujob);
                    for out in &results[..len] {
                        output_sums[p] += f64::from(out.output);
                        output_counts[p] += 1;
                        metrics.add(out.error, args.huber_delta);
                        if update_linear {
                            state.linear[p]
                                .as_mut()
                                .unwrap()
                                .update_mobility_and_bias(&out.f_linear, out.grad, &block_settings);
                        }
                    }
                    state.steps[p] += 1;
                    let l = state.network.architecture.layout();
                    for i in (0..l.b1)
                        .chain(l.w2..l.b2)
                        .chain(l.w3..l.b3)
                        .chain(l.output..l.bias)
                    {
                        state.network.heads[p][i] *= 1. - dense_lr * args.decay;
                    }
                    state.adam[p].step(
                        &mut state.network.heads[p],
                        &grads,
                        dense_lr,
                        state.steps[p],
                    );
                    // Preserve the first-, second-, and third-layer quantized weight ranges.
                    for w in &mut state.network.heads[p][..l.b1] {
                        *w = w.clamp(-127. / 64., 127. / 64.);
                    }
                    let w2_in = state.network.architecture.source_block()
                        * state.network.architecture.directions();
                    let w2_max = if w2_in <= 64 {
                        15.0
                    } else if w2_in <= 128 {
                        7.5
                    } else {
                        3.75
                    };
                    for w in &mut state.network.heads[p][l.w2..l.b2] {
                        *w = w.clamp(-w2_max, w2_max);
                    }
                    for w in &mut state.network.heads[p][l.w3..l.b3] {
                        *w = w.clamp(-15.0, 15.0);
                    }
                }
            }
        }
        if !args.no_linear && !state.network.architecture.is_standalone() {
            for &p in &state.trained {
                // Same centering as the original PEN: transfer each phase's mean
                // network output to its linear bias before shrinking rare tables.
                let mean = (output_sums[p] / output_counts[p].max(1) as f64) as f32;
                let bias = state.network.architecture.layout().bias;
                state.network.heads[p][bias] -= mean;
                state.linear[p].as_mut().unwrap().add_to_bias(mean);
                state.linear[p].as_mut().unwrap().recenter();
            }
        }
        state.epochs += 1;
        let m = metrics.finish();
        eprintln!(
            "epoch {} samples {} train_MAE {:.6} loss {:.6}",
            state.epochs, m.samples, m.mae, m.loss
        );
        atomic(&checkpoint, &bincode::serialize(&state)?)?;
        atomic(&args.out, &state.export(args.shrink)?)?;
    }
    atomic(&args.out, &state.export(args.shrink)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn joint_training_resume_is_identical_and_rejects_changed_settings() {
        use clap::Parser;
        let dir = crate::test_dir("oriented-resume");
        let data = dir.join("data");
        let mut rng = StdRng::seed_from_u64(19);
        for stones in [12, 28, 50] {
            rd::write(
                &rd::path(&data, stones, "train"),
                &crate::test_records(&mut rng, stones, 40),
            );
        }
        let args = |work: &str, epochs: &str, lr: &str, threads: &str| {
            let work = dir.join(work);
            let out = work.join("model.dpr2");
            let cli = crate::Cli::try_parse_from([
                "train",
                "train-oriented",
                "--data",
                data.to_str().unwrap(),
                "--work",
                work.to_str().unwrap(),
                "--out",
                out.to_str().unwrap(),
                "--architecture",
                "oriented32",
                "--epochs",
                epochs,
                "--schedule-epochs",
                "2",
                "--threads",
                threads,
                "--block-records",
                "16",
                "--batch",
                "8",
                "--embedding-lr",
                lr,
            ])
            .unwrap();
            let crate::Command::TrainOriented(args) = cli.command else {
                unreachable!()
            };
            args
        };
        run(args("resumed", "1", "0.01", "4")).unwrap();
        run(args("resumed", "2", "0.01", "4")).unwrap();
        run(args("fresh", "2", "0.01", "4")).unwrap();
        run(args("single", "2", "0.01", "1")).unwrap();
        let a = fs::read(dir.join("resumed/model.dpr2")).unwrap();
        assert_eq!(a, fs::read(dir.join("fresh/model.dpr2")).unwrap());
        let m4 = Model::from_bytes(&a).unwrap();
        let m1 = Model::from_bytes(&fs::read(dir.join("single/model.dpr2")).unwrap()).unwrap();
        assert!(m4.pattern().has_pen());
        assert!(
            (m4.pattern().evaluate(&Board::new()) - m1.pattern().evaluate(&Board::new())).abs()
                <= 2
        );
        assert!(run(args("resumed", "3", "0.02", "4")).is_err());
        assert_eq!(a, fs::read(dir.join("resumed/model.dpr2")).unwrap());
        let state: State =
            bincode::deserialize(&fs::read(dir.join("resumed/checkpoint.bin")).unwrap()).unwrap();
        assert_eq!(state.trained, [8, 24, 46]);
        assert!(state.network.embeddings.iter().any(|e| e != &[0.125; 8]));
        for p in state.trained {
            assert!(state.steps[p] > 0);
        }
        fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn tied_and_pairwise_gradients_match_finite_differences() {
        let mut board_rng = StdRng::seed_from_u64(501);
        let asymmetric = crate::test_records(&mut board_rng, 28, 1)[0].board;
        for a in [
            Architecture::Pooled32,
            Architecture::PooledRaw32,
            Architecture::Oriented32,
            Architecture::Oriented64,
            Architecture::Pairwise64,
            Architecture::Pairwise64Skip,
            Architecture::Direct64,
            Architecture::Direct128Pw,
            Architecture::LocalOriented64,
            Architecture::LocalPairwise64,
            Architecture::Oriented64Skip,
            Architecture::Oriented64W2_8,
            Architecture::Oriented128,
            Architecture::Oriented128W2_8,
            Architecture::LocalOriented64W2_8,
            Architecture::LocalOriented64W2_16,
            Architecture::LocalOriented128W2_8,
            Architecture::LocalDual32W2_16,
            Architecture::Direct64B6W2_16,
            Architecture::Direct32DualB6W2_16,
            Architecture::Direct64DualB6W2_16,
            Architecture::Direct128B6W2_16,
            Architecture::Direct128PwB6W2_16,
            Architecture::Direct64DualG1B6W2_16,
            Architecture::Direct128PwL3_16,
            Architecture::Direct128PwPool64,
            Architecture::Direct128PwW2_32,
            Architecture::Direct256PwB6W2_16,
            Architecture::Direct512PwB6W2_16,
            Architecture::Unshared64PwB6W2_32,
            Architecture::Unshared128PwB6W2_32,
            Architecture::Unshared128PwB3Direct,
        ] {
            for board in [Board::new(), asymmetric] {
                let mut state = State::new(
                    a,
                    &[(
                        4,
                        vec![rd::Record {
                            board: Board::new(),
                            value: 4,
                        }],
                    )],
                    3,
                    false,
                    String::new(),
                );
                let mut f = Features::of(&board);
                f.phase = 0;
                let globals = global_inputs(&board);
                let l = a.layout();
                let mut rng = StdRng::seed_from_u64(19 + a as u64);
                // Distinct states and relative directions are essential: uniform
                // embeddings/weights can conceal a reversed cyclic gradient.
                let chunks = a.emb_chunks();
                let emb_range = if a.is_unshared() {
                    0.002..0.008
                } else if a.is_direct() {
                    0.01..0.04
                } else {
                    0.05..0.2
                };
                let nn = f.nn_patterns();
                for (i, &index) in nn.iter().enumerate() {
                    let state_idx = if a.is_unshared() {
                        (i % 4) * NN_WEIGHT_COUNT + index as usize
                    } else {
                        index as usize
                    };
                    for c in 0..chunks {
                        for x in &mut state.network.embeddings[state_idx * chunks + c] {
                            *x = rng.gen_range(emb_range.clone());
                        }
                    }
                }
                let h = &mut state.network.heads[0];
                for x in &mut h[..l.b1] {
                    *x = rng.gen_range(-0.015..0.015);
                }
                h[l.b1..l.w2].fill(0.4);
                for x in &mut h[l.w2..l.b2] {
                    *x = rng.gen_range(-0.04..0.04);
                }
                h[l.b2..l.w3].fill(0.5);
                for x in &mut h[l.w3..l.b3] {
                    *x = rng.gen_range(-0.04..0.04);
                }
                h[l.b3..l.output].fill(0.5);
                for x in &mut h[l.output..l.bias] {
                    *x = rng.gen_range(0.2..0.4);
                }
                let pass = state.network.forward(&f, globals);
                assert!(
                    pass.pre[..a.block() * a.directions()]
                        .iter()
                        .all(|&x| x > 0. && x < 1.)
                );
                assert!(
                    pass.pre2[..a.second() * a.directions()]
                        .iter()
                        .all(|&x| x > 0. && x < 1.)
                );
                // Verify quantized i16 export matches f32 forward closely.
                let qnet = OrientedNetwork::from_f32(
                    a,
                    &state.network.embeddings,
                    &state.network.heads,
                )
                .unwrap();
                let q_stones = qnet.forward(&f, globals).raw as f32 / 128.;
                assert!(
                    (q_stones - pass.output).abs() < 0.05,
                    "{a:?} quantized {q_stones} != float {}",
                    pass.output
                );
                let (reference_g, reference_d) = state.gradients(&f, &pass, 1., None);
                let transposed = state.transposed_first(0);
                let (g, d) = state.gradients(&f, &pass, 1., Some(&transposed));
                assert_eq!(g, reference_g, "parameter gradients must be bit-exact");
                assert_eq!(d, reference_d, "embedding gradients must be bit-exact");
                let mut probes = vec![l.b1, l.output, l.bias];
                if a.second() > 0 {
                    probes.push(l.w2);
                }
                if l.b1 > 0 {
                    probes.push(0);
                }
                if l.b1 > 8 {
                    probes.push(8);
                }
                if a.inputs() > 0 {
                    probes.push((a.inputs() - 1) * a.block());
                }
                if a.w1_dirs() == 4 {
                    for relative in 1..4 {
                        probes.push(relative * CHANNELS * a.block() + 3);
                    }
                }
                if a.second() > 0 {
                    probes.push(l.w2 + a.source_block() * a.second() + 2);
                }
                if a.third() > 0 {
                    probes.push(l.w3 + 5);
                    probes.push(l.b3 + 1);
                }
                if a.globals_to_l2() {
                    probes.push(l.w2 + a.source_block() * a.directions() * a.second());
                    probes.push(l.b2 - 1);
                }
                if a.has_skip() {
                    probes.push(l.output + a.second() + 1);
                }
                for index in probes {
                    let old = state.network.heads[0][index];
                    let epsilon = 0.005;
                    state.network.heads[0][index] = old + epsilon;
                    let plus = state.network.forward(&f, globals).output;
                    state.network.heads[0][index] = old - epsilon;
                    let minus = state.network.forward(&f, globals).output;
                    state.network.heads[0][index] = old;
                    let numeric = (plus - minus) / (2. * epsilon);
                    assert!(
                        (numeric - g[index]).abs() < 0.0002 + g[index].abs() * 0.02,
                        "{a:?} weight {index}: {numeric} != {}",
                        g[index]
                    );
                }
                let embedding_gradient = |slot: usize, chunk: usize, dim: usize| -> f32 {
                    let index = nn[slot] as usize;
                    if a.is_unshared() {
                        d[chunk * 8 + dim]
                    } else {
                        (0..NN_FEATURE_COUNT)
                            .filter(|&i| nn[i] as usize == index)
                            .map(|i| {
                                d[if a.is_direct() {
                                    i % 4 * a.block() + chunk * 8 + dim
                                } else if a.directions() == 1 {
                                    i / 4 * 8 + dim
                                } else {
                                    i % 4 * CHANNELS + i / 4 * 8 + dim
                                }]
                            })
                            .sum()
                    }
                };
                for slot in [0, 7, 29] {
                    for chunk in 0..chunks {
                        for dim in [0, 3, 7] {
                            let state_idx = if a.is_unshared() {
                                (slot % 4) * NN_WEIGHT_COUNT + nn[slot] as usize
                            } else {
                                nn[slot] as usize
                            };
                            let row = state_idx * chunks + chunk;
                            let old = state.network.embeddings[row][dim];
                            state.network.embeddings[row][dim] = old + 0.01;
                            let plus = state.network.forward(&f, globals).output;
                            state.network.embeddings[row][dim] = old - 0.01;
                            let minus = state.network.forward(&f, globals).output;
                            state.network.embeddings[row][dim] = old;
                            let analytical = embedding_gradient(slot, chunk, dim);
                            let numeric = (plus - minus) / 0.02;
                            assert!(
                                (numeric - analytical).abs() < 0.0002 + analytical.abs() * 0.02,
                                "{a:?} embedding {slot}/{chunk}/{dim}: {numeric} != {analytical}"
                            );
                        }
                    }
                }
                let index = nn[0] as usize;
                let row = index * chunks;
                let old = state.network.embeddings[row][0];
                let grad = embedding_gradient(0, 0, 0);
                state.update_embeddings(&f, &d, 0.01);
                let expected_seen = if a.is_unshared() {
                    1
                } else {
                    nn.iter().filter(|&&x| x as usize == index).count() as u32
                };
                assert_eq!(state.seen[index], expected_seen);
                assert!(grad * (state.network.embeddings[row][0] - old) <= 0.);
            }
        }
    }
}
