//! Joint M3 (`Direct128PwB6W2_16`) state-table / C4-head training with
//! board-reflection data augmentation, Cosine LR decay, and native `i8` (`OPN3`) export.
//!
//! A block from each phase is visited in random order before the next block; the
//! shared bucketed embedding table never becomes 60 independently trained tables.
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

const M3_DIRS: usize = 4;
const M3_BLOCK: usize = 32;
const M3_CHUNKS: usize = 4;
const M3_BUCKETS: usize = 6;
const M3_SOURCE: usize = 16;
const M3_SECOND: usize = 16;
const M3_HEAD_LEN: usize = Architecture::Direct128PwB6W2_16.layout().len;

#[derive(Clone, Copy, Debug, Default, ValueEnum, Serialize, Deserialize)]
enum Kind {
    #[default]
    #[value(name = "direct128-pw-b6-w2-16")]
    Direct128PwB6W216,
}

impl Kind {
    fn architecture(self) -> Architecture {
        match self {
            Self::Direct128PwB6W216 => Architecture::Direct128PwB6W2_16,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
enum EmbOpt {
    #[default]
    Adagrad,
    Adamw,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
enum MirrorMode {
    /// 50% random reflection per sample (legacy default).
    #[default]
    Random,
    /// Deterministic epoch-alternating reflection (even epochs original, odd epochs mirrored).
    Alternate,
    /// On-the-fly 2x mirror data expansion per block, shuffled independently (exact 2x D4 coverage).
    Expand2x,
}

#[derive(Args, Debug)]
pub struct TrainArgs {
    #[arg(long)]
    data: PathBuf,
    #[arg(long)]
    work: PathBuf,
    #[arg(long)]
    out: PathBuf,
    #[arg(long, value_enum, default_value_t = Kind::Direct128PwB6W216)]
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
    /// Embedding optimizer: `adagrad` (legacy per-sample) or `adamw` (mini-batch sparse AdamW).
    #[arg(long, value_enum, default_value_t = EmbOpt::Adagrad)]
    emb_opt: EmbOpt,
    /// Decoupled weight decay for `adamw` embeddings.
    #[arg(long, default_value_t = 0.)]
    emb_decay: f32,
    /// Initialize embeddings with small zero-mean uniform noise `[-0.02, 0.02]` instead of constant `0.05`.
    #[arg(long)]
    zero_init_emb: bool,
    #[arg(long, default_value_t = 0.001)]
    dense_lr: f32,
    #[arg(long, default_value_t = 0.05)]
    linear_lr: f32,
    /// Initialize linear weights from an existing `.dpr2` model file (for 2-stage residual NN training).
    #[arg(long)]
    init_linear: Option<PathBuf>,
    /// Keep linear weights completely frozen and train only the residual NN.
    #[arg(long)]
    freeze_linear: bool,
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
    /// Board-reflection augmentation strategy: `random` (50% coin-flip), `alternate` (orig/mirror per epoch), or `expand2x` (in-RAM 2x mirror expansion + shuffle).
    #[arg(long, value_enum, default_value_t = MirrorMode::Random)]
    mirror_mode: MirrorMode,
    /// Train every sample as a `(board, mirror(board))` pair within the same mini-batch (exact 2x D4 coverage).
    #[arg(long)]
    paired_mirror: bool,
    /// Schedule progress `[0.0..=1.0]` at which `--paired-mirror` activates (default `0.0` = from step 0).
    #[arg(long, default_value_t = 0.)]
    paired_mirror_start: f64,
    /// Mirror-consistency penalty weight `lambda` on `0.5 * (pred(b) - pred(mirror(b)))^2` (requires `--paired-mirror`).
    #[arg(long, default_value_t = 0.)]
    mirror_loss: f32,
    /// Schedule progress `[0.0..=1.0]` at which Fake-Quant STE (`i8` embeddings / `u8` source / `i8` W2) activates (`> 1.0` disables).
    #[arg(long, default_value_t = 1.1)]
    qat_start: f64,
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
    globals: [f32; 3],
    pre: [f32; M3_DIRS * M3_BLOCK],
    hidden: [f32; M3_DIRS * M3_BLOCK],
    source: [f32; M3_DIRS * M3_SOURCE],
    pre2: [f32; M3_DIRS * M3_SECOND],
    hidden2: [f32; M3_DIRS * M3_SECOND],
    output: f32,
}

#[inline]
fn screlu(x: f32) -> f32 {
    let c = x.clamp(0., 1.);
    c * c
}

#[inline]
fn screlu_grad(x: f32, u: f32) -> f32 {
    if x > 0. && x < 1. {
        u * (2. * x)
    } else if (x <= 0. && u < 0.) || (x >= 1. && u > 0.) {
        u * 0.01
    } else {
        0.
    }
}

#[inline]
fn clip_grad(x: f32, u: f32) -> f32 {
    if x > 0. && x < 1. {
        u
    } else if (x <= 0. && u < 0.) || (x >= 1. && u > 0.) {
        u * 0.01
    } else {
        0.
    }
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
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn cosine_scale(progress: f64, min_ratio: f32) -> f32 {
    let t = progress.clamp(0., 1.);
    let min_r = f64::from(min_ratio);
    (min_r + (1. - min_r) * 0.5 * (1. + (PI * t).cos())) as f32
}

impl FloatNetwork {
    fn validate(&self) -> Result<()> {
        let emb_len = NN_WEIGHT_COUNT * M3_CHUNKS * M3_BUCKETS;
        if self.embeddings.len() != emb_len
            || self.heads.len() != PHASE_COUNT
            || self.heads.iter().any(|h| h.len() != M3_HEAD_LEN)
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

    fn forward(&self, features: &Features, globals: [u8; 3], qat: bool) -> FloatPass {
        let a = self.architecture;
        let l = a.layout();
        let head = &self.heads[features.phase];
        let mut pass = FloatPass {
            globals: [
                f32::from(globals[0]) / 127.,
                f32::from(globals[1]) / 127.,
                f32::from(globals[2]) / 127.,
            ],
            pre: [0.; M3_DIRS * M3_BLOCK],
            hidden: [0.; M3_DIRS * M3_BLOCK],
            source: [0.; M3_DIRS * M3_SOURCE],
            pre2: [0.; M3_DIRS * M3_SECOND],
            hidden2: [0.; M3_DIRS * M3_SECOND],
            output: head[l.bias],
        };
        let nn = features.nn_patterns();
        let bucket_state_off = a.emb_bucket(features.phase) * NN_WEIGHT_COUNT;
        for r in 0..M3_DIRS {
            let pre = &mut pass.pre[r * M3_BLOCK..][..M3_BLOCK];
            pre.copy_from_slice(&head[l.b1..l.w2]);
            for k in 0..3 {
                let x = pass.globals[k];
                for (s, &w) in pre.iter_mut().zip(&head[k * M3_BLOCK..][..M3_BLOCK]) {
                    *s += x * w;
                }
            }
            for p in 0..NN_PATTERN_COUNT {
                let s = (bucket_state_off + nn[p * 4 + r] as usize) * M3_CHUNKS;
                for c in 0..M3_CHUNKS {
                    for k in 0..PEN_DIM {
                        let e = self.embeddings[s + c][k];
                        let eq = if qat {
                            (e * 128.).round().clamp(-127., 127.) / 128.
                        } else {
                            e
                        };
                        pre[c * PEN_DIM + k] += eq;
                    }
                }
            }
            for (h, &x) in pass.hidden[r * M3_BLOCK..][..M3_BLOCK]
                .iter_mut()
                .zip(pre.iter())
            {
                *h = x.clamp(0., 1.);
            }
            for j in 0..M3_SOURCE {
                let prod =
                    pass.hidden[r * M3_BLOCK + j] * pass.hidden[r * M3_BLOCK + M3_SOURCE + j];
                pass.source[r * M3_SOURCE + j] = if qat {
                    (prod * 127.).round() / 127.
                } else {
                    prod
                };
            }
        }
        let w2_step = if qat {
            let max_abs = head[l.w2..l.b2]
                .iter()
                .fold(0f32, |acc, &w| acc.max(w.abs()));
            (max_abs / 127.).max(1. / 1024.)
        } else {
            0.
        };
        for r in 0..M3_DIRS {
            let pre = &mut pass.pre2[r * M3_SECOND..][..M3_SECOND];
            pre.copy_from_slice(&head[l.b2..l.output]);
            for k in 0..M3_SOURCE * M3_DIRS {
                let x = pass.source[((k / M3_SOURCE + r) % M3_DIRS) * M3_SOURCE + k % M3_SOURCE];
                for (s, &w) in pre
                    .iter_mut()
                    .zip(&head[l.w2 + k * M3_SECOND..][..M3_SECOND])
                {
                    let wq = if qat {
                        (w / w2_step).round().clamp(-127., 127.) * w2_step
                    } else {
                        w
                    };
                    *s += x * wq;
                }
            }
            for (h, &x) in pass.hidden2[r * M3_SECOND..][..M3_SECOND]
                .iter_mut()
                .zip(pre.iter())
            {
                *h = screlu(x);
            }
            pass.output += pass.hidden2[r * M3_SECOND..][..M3_SECOND]
                .iter()
                .zip(&head[l.output..l.bias])
                .map(|(h, w)| h * w)
                .sum::<f32>();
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
    moments: Vec<[f32; 8]>,
    emb_steps: Vec<u32>,
    seen: Vec<u32>,
    linear: Vec<Option<PhaseWeights>>,
    adam: Vec<Adam>,
    steps: Vec<u64>,
    trained: Vec<usize>,
}

impl State {
    #[allow(clippy::too_many_arguments)]
    fn new(
        a: Architecture,
        records: &[(u8, Vec<rd::Record>)],
        seed: u64,
        mirror_linear: bool,
        emb_opt: EmbOpt,
        zero_init_emb: bool,
        init_linear: Option<&PatternModel>,
        identity: String,
    ) -> Self {
        let mut random = StdRng::seed_from_u64(seed);
        let l = a.layout();
        let mut base = vec![0.; l.len];
        let bound = 0.5 * (6. / (3 + M3_BLOCK) as f32).sqrt();
        for x in &mut base[..l.b1] {
            *x = random.gen_range(-bound..bound);
        }
        // Positive initial bias keeps pairwise units active from step 0.
        base[l.b1..l.w2].fill(if zero_init_emb { 0.35 } else { 0.25 });
        let b2 = (6. / (M3_SOURCE * M3_DIRS + M3_SECOND) as f32).sqrt();
        for x in &mut base[l.w2..l.b2] {
            *x = random.gen_range(-b2..b2);
        }
        for x in &mut base[l.output..l.bias] {
            *x = random.gen_range(-0.25..0.25);
        }
        let linear = (0..PHASE_COUNT)
            .map(|p| {
                if let Some(model) = init_linear {
                    let (pats, mob, bias) = model.linear_phase_weights(p);
                    Some(PhaseWeights::from_quantized(pats, mob, bias, mirror_linear))
                } else {
                    records
                        .iter()
                        .find(|(s, _)| *s as usize - 4 == p)
                        .map(|(_, r)| PhaseWeights::new(r, mirror_linear))
                }
            })
            .collect();
        let state_count = NN_WEIGHT_COUNT * M3_BUCKETS;
        let emb_len = state_count * M3_CHUNKS;
        let embeddings = if zero_init_emb {
            let mut emb = vec![[0.; PEN_DIM]; emb_len];
            for row in &mut emb {
                for x in row {
                    *x = random.gen_range(-0.02..0.02);
                }
            }
            emb
        } else {
            vec![[0.05; PEN_DIM]; emb_len]
        };
        let (moments, emb_steps) = if emb_opt == EmbOpt::Adamw {
            (vec![[0.; PEN_DIM]; emb_len], vec![0u32; state_count])
        } else {
            (Vec::new(), Vec::new())
        };
        let trained = records.iter().map(|(s, _)| *s as usize - 4).collect();
        Self {
            version: 6,
            identity,
            epochs: 0,
            network: FloatNetwork {
                architecture: a,
                embeddings,
                heads: vec![base; PHASE_COUNT],
            },
            squares: vec![[0.; PEN_DIM]; emb_len],
            moments,
            emb_steps,
            seen: vec![0; state_count],
            linear,
            adam: (0..PHASE_COUNT).map(|_| Adam::new(l.len)).collect(),
            steps: vec![0; PHASE_COUNT],
            trained,
        }
    }

    fn gradients(
        &self,
        f: &Features,
        pass: &FloatPass,
        grad: f32,
    ) -> (Vec<f32>, [f32; M3_DIRS * M3_BLOCK]) {
        let l = self.network.architecture.layout();
        let h = &self.network.heads[f.phase];
        let mut g = vec![0.; l.len];
        g[l.bias] = grad;
        let mut source_g = [0.; M3_DIRS * M3_SOURCE];
        for r in 0..M3_DIRS {
            for j in 0..M3_SECOND {
                g[l.output + j] += grad * pass.hidden2[r * M3_SECOND + j];
                let d = screlu_grad(pass.pre2[r * M3_SECOND + j], grad * h[l.output + j]);
                g[l.b2 + j] += d;
                for k in 0..M3_SOURCE * M3_DIRS {
                    let index = ((k / M3_SOURCE + r) % M3_DIRS) * M3_SOURCE + k % M3_SOURCE;
                    g[l.w2 + k * M3_SECOND + j] += d * pass.source[index];
                    source_g[index] += d * h[l.w2 + k * M3_SECOND + j];
                }
            }
        }
        let mut hidden_g = [0.; M3_DIRS * M3_BLOCK];
        for r in 0..M3_DIRS {
            for j in 0..M3_SOURCE {
                hidden_g[r * M3_BLOCK + j] =
                    source_g[r * M3_SOURCE + j] * pass.hidden[r * M3_BLOCK + M3_SOURCE + j];
                hidden_g[r * M3_BLOCK + M3_SOURCE + j] =
                    source_g[r * M3_SOURCE + j] * pass.hidden[r * M3_BLOCK + j];
            }
        }
        let mut input_g = [0.; M3_DIRS * M3_BLOCK];
        for r in 0..M3_DIRS {
            for j in 0..M3_BLOCK {
                let dj = clip_grad(pass.pre[r * M3_BLOCK + j], hidden_g[r * M3_BLOCK + j]);
                g[l.b1 + j] += dj;
                input_g[r * M3_BLOCK + j] = dj;
                for k in 0..3 {
                    g[k * M3_BLOCK + j] += dj * pass.globals[k];
                }
            }
        }
        (g, input_g)
    }

    #[cfg(test)]
    fn update_embeddings(&mut self, f: &Features, d: &[f32; M3_DIRS * M3_BLOCK], lr: f32) {
        let a = self.network.architecture;
        let nn = f.nn_patterns();
        let bucket_state_off = a.emb_bucket(f.phase) * NN_WEIGHT_COUNT;
        for i in 0..NN_FEATURE_COUNT {
            if nn[..i].contains(&nn[i]) {
                continue;
            }
            let state = bucket_state_off + nn[i] as usize;
            let mut grads = [[0.; PEN_DIM]; M3_CHUNKS];
            for k in i..NN_FEATURE_COUNT {
                if nn[k] == nn[i] {
                    let base = (k % 4) * M3_BLOCK;
                    for (c, g) in grads.iter_mut().enumerate() {
                        for j in 0..PEN_DIM {
                            g[j] += d[base + c * PEN_DIM + j];
                        }
                    }
                    self.seen[state] += 1;
                }
            }
            for (c, g) in grads.iter().enumerate() {
                let row = state * M3_CHUNKS + c;
                for (j, &gj) in g.iter().enumerate() {
                    self.squares[row][j] += gj * gj;
                    self.network.embeddings[row][j] = (self.network.embeddings[row][j]
                        - lr * gj / (self.squares[row][j].sqrt() + 1e-8))
                        .clamp(-1., 1.);
                }
            }
        }
    }

    fn export(&self, shrink: f32) -> Result<Vec<u8>> {
        let mut embeddings = self.network.embeddings.clone();
        for bucket in 0..M3_BUCKETS {
            let mut offset = bucket * NN_WEIGHT_COUNT;
            for size in nn_table_sizes() {
                let mut mean = [[0f64; PEN_DIM]; M3_CHUNKS];
                let mut count = 0f64;
                for i in offset..offset + size {
                    let n = f64::from(self.seen[i]);
                    count += n;
                    for (c, mean_c) in mean.iter_mut().enumerate() {
                        for (sum, &x) in mean_c
                            .iter_mut()
                            .zip(&self.network.embeddings[i * M3_CHUNKS + c])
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
                    for (c, mean_c) in mean.iter().enumerate() {
                        let row = i * M3_CHUNKS + c;
                        for (j, &sum) in mean_c.iter().enumerate() {
                            let avg = if count > 0. {
                                (sum / count) as f32
                            } else {
                                0.05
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
    d: [f32; M3_DIRS * M3_BLOCK],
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
            d: [0.; M3_DIRS * M3_BLOCK],
        }
    }
}

struct BatchJob {
    state: *const State,
    boards: *const Board,
    values: *const i8,
    results: *mut SampleOut,
    thread_grads: *mut Vec<f32>,
    len: usize,
    phase: usize,
    huber_delta: f32,
    paired_mirror: bool,
    mirror_loss: f32,
    qat: bool,
}

struct UpdateJob {
    arch: Architecture,
    phase: usize,
    results: *const SampleOut,
    len: usize,
    emb_ptr: *mut [f32; PEN_DIM],
    sq_ptr: *mut [f32; PEN_DIM],
    mom_ptr: *mut [f32; PEN_DIM],
    step_ptr: *mut u32,
    seen_ptr: *mut u32,
    emb_opt: EmbOpt,
    emb_lr: f32,
    emb_decay: f32,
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
unsafe fn run_update_chunk(job: &UpdateJob, tid: usize, threads: usize) {
    let results = unsafe { std::slice::from_raw_parts(job.results, job.len) };
    let nn_start = NN_PATTERN_COUNT * tid / threads;
    let nn_end = NN_PATTERN_COUNT * (tid + 1) / threads;
    if nn_start < nn_end {
        let bucket_state_off = job.arch.emb_bucket(job.phase) * NN_WEIGHT_COUNT;
        if job.emb_opt == EmbOpt::Adamw {
            let mut touches: Vec<(usize, [[f32; PEN_DIM]; M3_CHUNKS], u32)> =
                Vec::with_capacity(results.len() * (nn_end - nn_start) * 4);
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
                        let mut grads = [[0.0f32; PEN_DIM]; M3_CHUNKS];
                        let mut count = 0u32;
                        for k in r..4 {
                            if nn[base_i + k] == idx {
                                let base = k * M3_BLOCK;
                                for (c, g) in grads.iter_mut().enumerate() {
                                    for (j, gj) in g.iter_mut().enumerate() {
                                        *gj += out.d[base + c * PEN_DIM + j];
                                    }
                                }
                                count += 1;
                            }
                        }
                        touches.push((state, grads, count));
                    }
                }
            }
            touches.sort_unstable_by_key(|t| t.0);
            const B1: f32 = 0.9;
            const B2: f32 = 0.999;
            let decay_mul = 1.0 - job.emb_lr * job.emb_decay;
            let mut i = 0;
            while i < touches.len() {
                let state = touches[i].0;
                let mut sum_g = touches[i].1;
                let mut total_count = touches[i].2;
                let mut batch_hits = 1u32;
                i += 1;
                while i < touches.len() && touches[i].0 == state {
                    for (dst_c, src_c) in sum_g.iter_mut().zip(&touches[i].1) {
                        for (dst, &src) in dst_c.iter_mut().zip(src_c) {
                            *dst += src;
                        }
                    }
                    total_count += touches[i].2;
                    batch_hits += 1;
                    i += 1;
                }
                let inv = 1.0 / (batch_hits as f32);
                unsafe {
                    *job.seen_ptr.add(state) += total_count;
                    let step_slot = &mut *job.step_ptr.add(state);
                    *step_slot = step_slot.saturating_add(1);
                    let t = (*step_slot).min(1 << 20) as i32;
                    let c1 = 1.0 - B1.powi(t);
                    let c2 = 1.0 - B2.powi(t);
                    for (c, g) in sum_g.iter().enumerate() {
                        let row = state * M3_CHUNKS + c;
                        let mom = &mut *job.mom_ptr.add(row);
                        let sq = &mut *job.sq_ptr.add(row);
                        let emb = &mut *job.emb_ptr.add(row);
                        for (j, &gsum) in g.iter().enumerate() {
                            let gj = gsum * inv;
                            mom[j] = B1 * mom[j] + (1.0 - B1) * gj;
                            sq[j] = B2 * sq[j] + (1.0 - B2) * gj * gj;
                            let step = (mom[j] / c1) / ((sq[j] / c2).sqrt() + 1e-8);
                            emb[j] = (emb[j] * decay_mul - job.emb_lr * step).clamp(-1., 1.);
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
                        let mut grads = [[0.0f32; PEN_DIM]; M3_CHUNKS];
                        let mut count = 0u32;
                        for k in r..4 {
                            if nn[base_i + k] == idx {
                                let base = k * M3_BLOCK;
                                for (c, g) in grads.iter_mut().enumerate() {
                                    for (j, gj) in g.iter_mut().enumerate() {
                                        *gj += out.d[base + c * PEN_DIM + j];
                                    }
                                }
                                count += 1;
                            }
                        }
                        unsafe {
                            *job.seen_ptr.add(state) += count;
                            for (c, g) in grads.iter().enumerate() {
                                let row = state * M3_CHUNKS + c;
                                let sq = &mut *job.sq_ptr.add(row);
                                let emb = &mut *job.emb_ptr.add(row);
                                for (j, &gj) in g.iter().enumerate() {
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
/// barriers while `state`, `boards`, `values` are read-only and each worker writes
/// only to its disjoint slice of `results` and its own `thread_grads[tid]`.
unsafe fn run_chunk(job: &BatchJob, tid: usize, threads: usize) {
    let state = unsafe { &*job.state };
    let boards = unsafe { std::slice::from_raw_parts(job.boards, job.len) };
    let values = unsafe { std::slice::from_raw_parts(job.values, job.len) };
    let grads = unsafe { &mut *job.thread_grads.add(tid) };
    grads.fill(0.);
    let p = job.phase;
    let linear = state.linear[p].as_ref().unwrap();
    if job.paired_mirror {
        debug_assert_eq!(job.len % 2, 0);
        let pairs = job.len / 2;
        let p_start = pairs * tid / threads;
        let p_end = pairs * (tid + 1) / threads;
        for pair in p_start..p_end {
            let ia = pair * 2;
            let ib = ia + 1;
            let ba = boards[ia];
            let bb = boards[ib];
            let target = f32::from(values[ia]);
            let fl_a = linear.features(&ba);
            let fp_a = Features::of(&ba);
            let pass_a = state.network.forward(&fp_a, global_inputs(&ba), job.qat);
            let pred_a = linear.predict(&fl_a) + pass_a.output;
            let err_a = pred_a - target;

            let fl_b = linear.features(&bb);
            let fp_b = Features::of(&bb);
            let pass_b = state.network.forward(&fp_b, global_inputs(&bb), job.qat);
            let pred_b = linear.predict(&fl_b) + pass_b.output;
            let err_b = pred_b - target;

            let sym_g = if job.mirror_loss > 0. {
                (job.mirror_loss * (pred_a - pred_b)).clamp(-job.huber_delta, job.huber_delta)
            } else {
                0.
            };
            let lin_grad_a = err_a.clamp(-job.huber_delta, job.huber_delta);
            let lin_grad_b = err_b.clamp(-job.huber_delta, job.huber_delta);
            let nn_grad_a = lin_grad_a + sym_g;
            let nn_grad_b = lin_grad_b - sym_g;

            let (ga, da) = state.gradients(&fp_a, &pass_a, nn_grad_a);
            let (gb, db) = state.gradients(&fp_b, &pass_b, nn_grad_b);
            for ((sum, xa), xb) in grads.iter_mut().zip(ga).zip(gb) {
                *sum += xa + xb;
            }
            unsafe {
                *job.results.add(ia) = SampleOut {
                    f_linear: fl_a,
                    nn: fp_a.nn_patterns(),
                    output: pass_a.output,
                    error: err_a,
                    grad: lin_grad_a,
                    d: da,
                };
                *job.results.add(ib) = SampleOut {
                    f_linear: fl_b,
                    nn: fp_b.nn_patterns(),
                    output: pass_b.output,
                    error: err_b,
                    grad: lin_grad_b,
                    d: db,
                };
            }
        }
        return;
    }
    let start = job.len * tid / threads;
    let end = job.len * (tid + 1) / threads;
    for i in start..end {
        let board = boards[i];
        let f_linear = linear.features(&board);
        let f_pen = Features::of(&board);
        let globals = global_inputs(&board);
        let pass = state.network.forward(&f_pen, globals, job.qat);
        let pred = linear.predict(&f_linear) + pass.output;
        let error = pred - f32::from(values[i]);
        let grad = error.clamp(-job.huber_delta, job.huber_delta);
        let (g, d) = state.gradients(&f_pen, &pass, grad);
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
        || !args.emb_decay.is_finite()
        || args.emb_decay < 0.
        || args.emb_decay * args.embedding_lr >= 1.
        || !args.mirror_loss.is_finite()
        || args.mirror_loss < 0.
        || (args.mirror_loss > 0. && !args.paired_mirror)
        || (args.paired_mirror && args.batch < 2)
    {
        return Err("invalid training settings".into());
    }
    let init_linear_model = match &args.init_linear {
        Some(path) => Some(Model::weights_from_file(path)?),
        None => None,
    };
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
        (
            args.architecture,
            &files,
            &base_settings,
            args.embedding_lr,
            args.emb_opt,
            args.emb_decay,
            args.zero_init_emb,
            args.dense_lr,
            args.decay,
            args.seed,
            args.batch,
            args.block_records,
        ),
        (
            args.no_linear,
            args.freeze_linear,
            args.init_linear.as_ref().map(|p| p.display().to_string()),
            args.no_mirror_aug,
            args.mirror_mode,
            args.paired_mirror,
            args.paired_mirror_start,
            args.mirror_loss,
            args.qat_start,
            schedule_epochs,
            args.min_lr_ratio,
        ),
    ))?;
    let checkpoint = args.work.join("checkpoint.bin");
    let mut state: State = if checkpoint.exists() {
        let state: State = bincode::deserialize(&fs::read(&checkpoint)?)?;
        if state.version != 6 || state.identity != identity {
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
            args.emb_opt,
            args.zero_init_emb,
            init_linear_model.as_ref().map(Model::pattern),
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
    let mut boards = vec![Board::new(); args.batch];
    let mut values = vec![0i8; args.batch];
    let mut results = vec![SampleOut::default(); args.batch];
    let mut thread_grads: Vec<Vec<f32>> = (0..threads).map(|_| vec![0.; M3_HEAD_LEN]).collect();
    let mut grads = vec![0.; M3_HEAD_LEN];
    let l = state.network.architecture.layout();
    while state.epochs < args.epochs {
        let mut random = StdRng::seed_from_u64(args.seed.wrapping_add(u64::from(state.epochs)));
        // Schedule every phase's blocks proportionally across [0.0, 1.0) so all phases in
        // every shared embedding bucket start and finish together throughout the LR schedule.
        let mut schedule: Vec<(f64, usize, u64)> = Vec::with_capacity(blocks_per_epoch);
        for (index, (_, _, n, _)) in files.iter().enumerate() {
            let mut b: Vec<u64> = (0..*n).step_by(args.block_records).collect();
            b.shuffle(&mut random);
            let k = b.len() as f64;
            for (j, start) in b.into_iter().enumerate() {
                let pos = (j as f64 + random.r#gen::<f64>()) / k;
                schedule.push((pos, index, start));
            }
        }
        schedule.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut metrics = Accumulator::default();
        let mut output_sums = [0f64; PHASE_COUNT];
        let mut output_counts = [0u64; PHASE_COUNT];
        for (block_done, (_, index, start)) in schedule.into_iter().enumerate() {
            let progress = (f64::from(state.epochs) * (blocks_per_epoch as f64)
                + (block_done as f64))
                / total_schedule_blocks.max(1.);
            let lr_scale = cosine_scale(progress, args.min_lr_ratio);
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
            let qat = progress >= args.qat_start;
            let use_paired = args.paired_mirror && progress >= args.paired_mirror_start;
            if !use_paired {
                match args.mirror_mode {
                    MirrorMode::Expand2x => {
                        let orig_len = batch.len();
                        batch.reserve(orig_len);
                        for i in 0..orig_len {
                            let mut mir = batch[i];
                            mir.board = mirror_board(mir.board);
                            batch.push(mir);
                        }
                    }
                    MirrorMode::Alternate => {
                        let odd_epoch = (state.epochs & 1) == 1;
                        let phase_salt =
                            u64::from(*s).wrapping_mul(0x517c_c1b7_2722_0a95) ^ args.seed;
                        for (i, r) in batch.iter_mut().enumerate() {
                            let base_flip = (splitmix64((start + i as u64) ^ phase_salt) & 1) != 0;
                            if base_flip ^ odd_epoch {
                                r.board = mirror_board(r.board);
                            }
                        }
                    }
                    MirrorMode::Random => {}
                }
            }
            batch.shuffle(&mut random);
            let raw_chunk = if use_paired {
                (args.batch / 2).max(1)
            } else {
                args.batch
            };
            for samples in batch.chunks(raw_chunk) {
                let len = if use_paired {
                    for (i, r) in samples.iter().enumerate() {
                        boards[i * 2] = r.board;
                        boards[i * 2 + 1] = mirror_board(r.board);
                        values[i * 2] = r.value;
                        values[i * 2 + 1] = r.value;
                    }
                    samples.len() * 2
                } else {
                    match args.mirror_mode {
                        MirrorMode::Expand2x | MirrorMode::Alternate => {
                            for (i, r) in samples.iter().enumerate() {
                                boards[i] = r.board;
                                values[i] = r.value;
                            }
                        }
                        MirrorMode::Random => {
                            for (i, r) in samples.iter().enumerate() {
                                boards[i] = if !args.no_mirror_aug && random.r#gen::<bool>() {
                                    mirror_board(r.board)
                                } else {
                                    r.board
                                };
                                values[i] = r.value;
                            }
                        }
                    }
                    samples.len()
                };
                let job = PoolJob::Forward(BatchJob {
                    state: &state,
                    boards: boards.as_ptr(),
                    values: values.as_ptr(),
                    results: results.as_mut_ptr(),
                    thread_grads: thread_grads.as_mut_ptr(),
                    len,
                    phase: p,
                    huber_delta: args.huber_delta,
                    paired_mirror: use_paired,
                    mirror_loss: if use_paired { args.mirror_loss } else { 0. },
                    qat,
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
                let update_linear = !args.no_linear && !args.freeze_linear;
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
                    mom_ptr: state.moments.as_mut_ptr(),
                    step_ptr: state.emb_steps.as_mut_ptr(),
                    seen_ptr: state.seen.as_mut_ptr(),
                    emb_opt: args.emb_opt,
                    emb_lr,
                    emb_decay: args.emb_decay,
                    lin_pat_ptr,
                    linear_settings: block_settings,
                });
                pool.dispatch(&ujob);
                for out in &results[..len] {
                    output_sums[p] += f64::from(out.output);
                    output_counts[p] += 1;
                    metrics.add(out.error, args.huber_delta);
                    if update_linear {
                        state.linear[p].as_mut().unwrap().update_mobility_and_bias(
                            &out.f_linear,
                            out.grad,
                            &block_settings,
                        );
                    }
                }
                state.steps[p] += 1;
                for i in (0..l.b1).chain(l.w2..l.b2).chain(l.output..l.bias) {
                    state.network.heads[p][i] *= 1. - dense_lr * args.decay;
                }
                state.adam[p].step(
                    &mut state.network.heads[p],
                    &grads,
                    dense_lr,
                    state.steps[p],
                );
                // Preserve quantized weight ranges.
                for w in &mut state.network.heads[p][..l.b1] {
                    *w = w.clamp(-127. / 64., 127. / 64.);
                }
                for w in &mut state.network.heads[p][l.w2..l.output] {
                    *w = w.clamp(-15.0, 15.0);
                }
            }
        }
        if !args.no_linear && !args.freeze_linear {
            for &p in &state.trained {
                // Transfer each phase's mean network output to its linear bias before shrinking rare tables.
                let mean = (output_sums[p] / output_counts[p].max(1) as f64) as f32;
                state.network.heads[p][l.bias] -= mean;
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
                "direct128-pw-b6-w2-16",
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
        assert!(state.network.embeddings.iter().any(|e| e != &[0.05; 8]));
        for p in state.trained {
            assert!(state.steps[p] > 0);
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn m3_gradients_match_finite_differences() {
        let mut board_rng = StdRng::seed_from_u64(501);
        let asymmetric = crate::test_records(&mut board_rng, 28, 1)[0].board;
        let a = Architecture::Direct128PwB6W2_16;
        let l = a.layout();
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
                EmbOpt::Adagrad,
                false,
                None,
                String::new(),
            );
            let mut f = Features::of(&board);
            f.phase = 0;
            let globals = global_inputs(&board);
            let mut rng = StdRng::seed_from_u64(42);
            let nn = f.nn_patterns();
            for &index in &nn {
                for c in 0..M3_CHUNKS {
                    for x in &mut state.network.embeddings[index as usize * M3_CHUNKS + c] {
                        *x = rng.gen_range(0.01..0.04);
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
            h[l.b2..l.output].fill(0.5);
            for x in &mut h[l.output..l.bias] {
                *x = rng.gen_range(0.2..0.4);
            }
            let pass = state.network.forward(&f, globals, false);
            assert!(pass.pre.iter().all(|&x| x > 0. && x < 1.));
            assert!(pass.pre2.iter().all(|&x| x > 0. && x < 1.));

            // Verify quantized OPN3 export matches f32 forward closely.
            let qnet =
                OrientedNetwork::from_f32(a, &state.network.embeddings, &state.network.heads)
                    .unwrap();
            let qmodel = PatternModel::zero().with_oriented(qnet).unwrap();
            if f.phase == (60u8.saturating_sub(board.empty_count()) as usize).min(59) {
                let q_stones = qmodel.evaluate(&board) as f32;
                assert!(
                    (q_stones - pass.output).abs() <= 1.0,
                    "quantized {q_stones} != float {}",
                    pass.output
                );
            }

            let (g, d) = state.gradients(&f, &pass, 1.);
            let probes = [
                0,
                8,
                2 * M3_BLOCK,
                l.b1,
                l.w2,
                l.w2 + M3_SOURCE * M3_SECOND + 2,
                l.b2,
                l.output,
                l.bias,
            ];
            for index in probes {
                let old = state.network.heads[0][index];
                let epsilon = 0.005;
                state.network.heads[0][index] = old + epsilon;
                let plus = state.network.forward(&f, globals, false).output;
                state.network.heads[0][index] = old - epsilon;
                let minus = state.network.forward(&f, globals, false).output;
                state.network.heads[0][index] = old;
                let numeric = (plus - minus) / (2. * epsilon);
                assert!(
                    (numeric - g[index]).abs() < 0.0002 + g[index].abs() * 0.02,
                    "weight {index}: {numeric} != {}",
                    g[index]
                );
            }
            let embedding_gradient = |slot: usize, chunk: usize, dim: usize| -> f32 {
                let index = nn[slot] as usize;
                (0..NN_FEATURE_COUNT)
                    .filter(|&i| nn[i] as usize == index)
                    .map(|i| d[(i % 4) * M3_BLOCK + chunk * PEN_DIM + dim])
                    .sum()
            };
            for slot in [0, 7, 29] {
                for chunk in 0..M3_CHUNKS {
                    for dim in [0, 3, 7] {
                        let row = nn[slot] as usize * M3_CHUNKS + chunk;
                        let old = state.network.embeddings[row][dim];
                        state.network.embeddings[row][dim] = old + 0.01;
                        let plus = state.network.forward(&f, globals, false).output;
                        state.network.embeddings[row][dim] = old - 0.01;
                        let minus = state.network.forward(&f, globals, false).output;
                        state.network.embeddings[row][dim] = old;
                        let analytical = embedding_gradient(slot, chunk, dim);
                        let numeric = (plus - minus) / 0.02;
                        assert!(
                            (numeric - analytical).abs() < 0.0002 + analytical.abs() * 0.02,
                            "embedding {slot}/{chunk}/{dim}: {numeric} != {analytical}"
                        );
                    }
                }
            }
            let index = nn[0] as usize;
            let row = index * M3_CHUNKS;
            let old = state.network.embeddings[row][0];
            let grad = embedding_gradient(0, 0, 0);
            state.update_embeddings(&f, &d, 0.01);
            let expected_seen = nn.iter().filter(|&&x| x as usize == index).count() as u32;
            assert_eq!(state.seen[index], expected_seen);
            assert!(grad * (state.network.embeddings[row][0] - old) <= 0.);
        }
    }

    #[test]
    fn sparse_adamw_paired_mirror_and_freeze_linear() {
        // Verify one-sided leaky gradient never pushes saturated units further outward.
        assert_eq!(screlu_grad(1.5, -1.0), 0.0);
        assert!(screlu_grad(1.5, 1.0) > 0.0);
        assert_eq!(screlu_grad(-0.5, 1.0), 0.0);
        assert!(screlu_grad(-0.5, -1.0) < 0.0);
        assert_eq!(clip_grad(1.5, -1.0), 0.0);
        assert!(clip_grad(1.5, 1.0) > 0.0);
        assert_eq!(clip_grad(-0.5, 1.0), 0.0);
        assert!(clip_grad(-0.5, -1.0) < 0.0);

        let mut board_rng = StdRng::seed_from_u64(502);
        let asymmetric = crate::test_records(&mut board_rng, 28, 1)[0].board;
        assert_eq!(mirror_board(mirror_board(asymmetric)), asymmetric);
        assert_ne!(mirror_board(asymmetric), asymmetric);

        let a = Architecture::Direct128PwB6W2_16;
        let phase = (60u8.saturating_sub(asymmetric.empty_count()) as usize).min(59);
        let stones = (phase + 4) as u8;
        let base_model = PatternModel::zero();
        let mut state = State::new(
            a,
            &[(
                stones,
                vec![rd::Record {
                    board: asymmetric,
                    value: 6,
                }],
            )],
            7,
            true,
            EmbOpt::Adamw,
            true,
            Some(&base_model),
            String::new(),
        );
        // Zero-init embeddings are bounded in [-0.02, 0.02].
        assert!(
            state
                .network
                .embeddings
                .iter()
                .flatten()
                .all(|&x| x.abs() <= 0.02)
        );
        assert_eq!(state.emb_steps.len(), NN_WEIGHT_COUNT * M3_BUCKETS);

        let boards = [asymmetric, mirror_board(asymmetric)];
        let values = [6i8, 6i8];
        let mut results = vec![SampleOut::default(); 2];
        let mut thread_grads = vec![vec![0f32; M3_HEAD_LEN]; 2];
        let pool = BatchPool::new(2);
        let fjob = PoolJob::Forward(BatchJob {
            state: &state,
            boards: boards.as_ptr(),
            values: values.as_ptr(),
            results: results.as_mut_ptr(),
            thread_grads: thread_grads.as_mut_ptr(),
            len: 2,
            phase,
            huber_delta: 8.0,
            paired_mirror: true,
            mirror_loss: 0.25,
            qat: true,
        });
        pool.dispatch(&fjob);
        let ujob = PoolJob::Update(UpdateJob {
            arch: a,
            phase,
            results: results.as_ptr(),
            len: 2,
            emb_ptr: state.network.embeddings.as_mut_ptr(),
            sq_ptr: state.squares.as_mut_ptr(),
            mom_ptr: state.moments.as_mut_ptr(),
            step_ptr: state.emb_steps.as_mut_ptr(),
            seen_ptr: state.seen.as_mut_ptr(),
            emb_opt: EmbOpt::Adamw,
            emb_lr: 0.0015,
            emb_decay: 0.08,
            // Freeze linear by passing null pattern pointer.
            lin_pat_ptr: std::ptr::null_mut(),
            linear_settings: Settings {
                lr: 0.3,
                l2: 0.0001,
                huber_delta: 8.0,
                mirror: true,
            },
        });
        pool.dispatch(&ujob);

        assert!(state.emb_steps.iter().any(|&t| t > 0));
        assert!(state.seen.iter().any(|&c| c > 0));
        // Frozen linear must keep zero prediction on PatternModel::zero().
        let fl = state.linear[phase].as_ref().unwrap().features(&asymmetric);
        assert_eq!(state.linear[phase].as_ref().unwrap().predict(&fl), 0.0);
        assert!(state.network.validate().is_ok());
    }
}
