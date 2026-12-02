//! Joint state-table/C4-head training. A block from each phase is visited in
//! random order before the next block; the shared table never becomes 60
//! independently trained tables or an average of separately trained models.
use crate::{
    Result, StoneRange,
    pen::Adam,
    phase::{Accumulator, PhaseWeights, Settings, shared_weights},
    rd,
};
use clap::{Args, ValueEnum};
use deft_reversi_engine::{
    Features, Model, OrientedArchitecture as Architecture, OrientedNetwork, OrientedPass,
    PATTERN_WEIGHT_COUNT, PEN_DIM, PHASE_COUNT, PatternModel, global_inputs, pattern_table_sizes,
};
use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
};

#[derive(Clone, Copy, Debug, ValueEnum, Serialize, Deserialize)]
enum Kind {
    Pooled32,
    PooledRaw32,
    Oriented32,
    Oriented64,
    Pairwise64,
}
impl Kind {
    fn architecture(self) -> Architecture {
        match self {
            Self::Pooled32 => Architecture::Pooled32,
            Self::PooledRaw32 => Architecture::PooledRaw32,
            Self::Oriented32 => Architecture::Oriented32,
            Self::Oriented64 => Architecture::Oriented64,
            Self::Pairwise64 => Architecture::Pairwise64,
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
    #[arg(long)]
    no_mirror: bool,
}

#[derive(Serialize, Deserialize)]
struct State {
    version: u32,
    identity: String,
    epochs: u32,
    network: OrientedNetwork,
    squares: Vec<[f32; 8]>,
    seen: Vec<u32>,
    linear: Vec<Option<PhaseWeights>>,
    adam: Vec<Adam>,
    steps: Vec<u64>,
    trained: Vec<usize>,
}

fn slope(x: f32) -> f32 {
    if x > 0. && x < 1. { 1. } else { 0.01 }
}

impl State {
    fn new(
        a: Architecture,
        records: &[(u8, Vec<rd::Record>)],
        seed: u64,
        mirror: bool,
        identity: String,
    ) -> Self {
        let mut random = StdRng::seed_from_u64(seed);
        let l = a.layout();
        let mut base = vec![0.; l.len];
        let bound = 0.5 * (6. / (a.inputs() + a.block()) as f32).sqrt();
        for x in &mut base[..l.b1] {
            *x = random.gen_range(-bound..bound);
        }
        if a.second() > 0 {
            let b = (6. / (a.source_block() * a.directions() + a.second()) as f32).sqrt();
            for x in &mut base[l.w2..l.b2] {
                *x = random.gen_range(-b..b);
            }
        }
        for x in &mut base[l.output..l.bias] {
            *x = random.gen_range(-0.25..0.25);
        }
        let linear = (0..PHASE_COUNT)
            .map(|p| {
                records
                    .iter()
                    .find(|(s, _)| *s as usize - 4 == p)
                    .map(|(_, r)| PhaseWeights::new(r, mirror))
            })
            .collect();
        Self {
            version: 3,
            identity,
            epochs: 0,
            network: OrientedNetwork {
                architecture: a,
                embeddings: vec![[0.125; 8]; PATTERN_WEIGHT_COUNT],
                heads: vec![base; PHASE_COUNT],
            },
            squares: vec![[0.; 8]; PATTERN_WEIGHT_COUNT],
            seen: vec![0; PATTERN_WEIGHT_COUNT],
            linear,
            adam: (0..PHASE_COUNT).map(|_| Adam::new(l.len)).collect(),
            steps: vec![0; PHASE_COUNT],
            trained: records.iter().map(|(s, _)| *s as usize - 4).collect(),
        }
    }

    /// All four uses of a tied head and repeated table reads contribute to a
    /// single gradient before the optimizer update (including mirror aliases).
    fn transposed_first(&self, phase: usize) -> Vec<f32> {
        let a = self.network.architecture;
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
        pass: &OrientedPass,
        grad: f32,
        transposed: Option<&[f32]>,
    ) -> ([f32; 6000], [f32; 355]) {
        let net = &self.network;
        let a = net.architecture;
        let l = a.layout();
        let (dirs, b, n, second) = (a.directions(), a.block(), a.source_block(), a.second());
        let h = &net.heads[f.phase];
        let mut g = [0.; 6000];
        let mut input_g = [0.; 355];
        let mut source_g = [0.; 64];
        let mut hidden_g = [0.; 64];
        g[l.bias] = grad;
        if second > 0 {
            for r in 0..dirs {
                for j in 0..second {
                    g[l.output + j] += grad * pass.hidden2[r * second + j];
                    let d = grad * h[l.output + j] * slope(pass.pre2[r * second + j]);
                    g[l.b2 + j] += d;
                    for k in 0..n * dirs {
                        let index = ((k / n + r) % dirs) * n + k % n;
                        g[l.w2 + k * second + j] += d * pass.source[index];
                        source_g[index] += d * h[l.w2 + k * second + j];
                    }
                }
            }
            for r in 0..dirs {
                for j in 0..n {
                    if a == Architecture::Pairwise64 {
                        hidden_g[r * b + j] = source_g[r * n + j] * pass.hidden[r * b + n + j];
                        hidden_g[r * b + n + j] = source_g[r * n + j] * pass.hidden[r * b + j];
                    } else {
                        hidden_g[r * b + j] = source_g[r * n + j];
                    }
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
            let d: [f32; 32] = std::array::from_fn(|j| {
                if j < b {
                    hidden_g[r * b + j] * slope(pass.pre[r * b + j])
                } else {
                    0.
                }
            });
            for j in 0..b {
                g[l.b1 + j] += d[j];
            }
            for k in 0..a.inputs() {
                let index = if k < 88 * dirs {
                    ((k / 88 + r) % dirs) * 88 + k % 88
                } else {
                    k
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
                    for relative in 0..dirs {
                        let to = ((relative + r) % dirs) * 88;
                        for (sum, &w) in input_g[to..][..88]
                            .iter_mut()
                            .zip(&row[relative * 88..][..88])
                        {
                            *sum += dj * w;
                        }
                    }
                    for (sum, &w) in input_g[88 * dirs..a.inputs()]
                        .iter_mut()
                        .zip(&row[88 * dirs..])
                    {
                        *sum += dj * w;
                    }
                }
            } else {
                for k in 0..a.inputs() {
                    let index = if k < 88 * dirs {
                        ((k / 88 + r) % dirs) * 88 + k % 88
                    } else {
                        k
                    };
                    for j in 0..b {
                        input_g[index] += d[j] * h[k * b + j];
                    }
                }
            }
        }
        if a == Architecture::Pooled32 {
            let mut sums = [0.; 88];
            for p in 0..11 {
                for r in 0..4 {
                    for k in 0..8 {
                        sums[p * 8 + k] += net.embeddings[f.patterns[p * 4 + r] as usize][k];
                    }
                }
            }
            for k in 0..88 {
                input_g[k] *= slope(sums[k]);
            }
        }
        (g, input_g)
    }

    fn update_embeddings(&mut self, f: &Features, d: &[f32; 355], lr: f32) {
        let dirs = self.network.architecture.directions();
        for i in 0..44 {
            if f.patterns[..i].contains(&f.patterns[i]) {
                continue;
            }
            let state = f.patterns[i] as usize;
            let mut grad = [0.; 8];
            for k in i..44 {
                if f.patterns[k] == f.patterns[i] {
                    let input = if dirs == 1 {
                        k / 4 * 8
                    } else {
                        k % 4 * 88 + k / 4 * 8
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

    fn export(&self, shrink: f32, mirror: bool) -> Result<Vec<u8>> {
        let mut net = self.network.clone();
        let mut offset = 0;
        for size in pattern_table_sizes() {
            let mut mean = [0f64; PEN_DIM];
            let mut count = 0f64;
            for i in offset..offset + size {
                let n = f64::from(self.seen[i]);
                count += n;
                for (sum, &x) in mean.iter_mut().zip(&self.network.embeddings[i]) {
                    *sum += n * f64::from(x);
                }
            }
            for i in offset..offset + size {
                let state = if mirror {
                    shared_weights()[i] as usize
                } else {
                    i
                };
                let seen = self.seen[state] as f32;
                let keep = if seen + shrink > 0. {
                    seen / (seen + shrink)
                } else {
                    0.
                };
                for (j, &sum) in mean.iter().enumerate() {
                    let avg = if count > 0. {
                        (sum / count) as f32
                    } else {
                        0.125
                    };
                    net.embeddings[i][j] = avg + keep * (self.network.embeddings[state][j] - avg);
                }
            }
            offset += size;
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
        net.heads = (0..PHASE_COUNT)
            .map(|p| net.heads[nearest(p)].clone())
            .collect();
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

pub fn run(args: TrainArgs) -> Result<()> {
    let settings = Settings {
        lr: args.linear_lr,
        l2: args.l2,
        huber_delta: args.huber_delta,
        mirror: !args.no_mirror,
    };
    settings.validate()?;
    if args.block_records == 0
        || args.batch == 0
        || args.limit == Some(0)
        || args.epochs == 0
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
        &settings,
        args.embedding_lr,
        args.dense_lr,
        args.decay,
        args.seed,
        args.batch,
        args.block_records,
        args.no_linear,
    ))?;
    let checkpoint = args.work.join("checkpoint.bin");
    let mut state: State = if checkpoint.exists() {
        let state: State = bincode::deserialize(&fs::read(&checkpoint)?)?;
        if state.version != 3 || state.identity != identity {
            return Err("checkpoint settings/data differ; use a new --work directory".into());
        }
        state.network.validate()?;
        state
    } else {
        State::new(
            args.architecture.architecture(),
            &records,
            args.seed,
            settings.mirror,
            identity,
        )
    };
    drop(records);
    if args.epochs < state.epochs {
        return Err("--epochs is less than completed checkpoint epochs".into());
    }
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
        while blocks.iter().any(|b| !b.is_empty()) {
            let mut order: Vec<_> = (0..files.len()).collect();
            order.shuffle(&mut random);
            for index in order {
                let Some(start) = blocks[index].pop() else {
                    continue;
                };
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
                    let mut grads = vec![0.; state.network.architecture.layout().len];
                    // Dense weights stay fixed inside the batch; embeddings do
                    // not. Refresh this derived view immediately after each step.
                    let transposed = state.transposed_first(p);
                    for r in samples {
                        let f = state.linear[p].as_ref().unwrap().features(&r.board);
                        let globals = global_inputs(&r.board);
                        let pass = state.network.forward(&f, globals);
                        output_sums[p] += f64::from(pass.output);
                        output_counts[p] += 1;
                        let error = state.linear[p].as_ref().unwrap().predict(&f) + pass.output
                            - f32::from(r.value);
                        metrics.add(error, args.huber_delta);
                        let grad = error.clamp(-args.huber_delta, args.huber_delta);
                        let (g, d) = state.gradients(&f, &pass, grad, Some(&transposed));
                        if !args.no_linear {
                            state.linear[p]
                                .as_mut()
                                .unwrap()
                                .update(&f, grad, &settings);
                        }
                        state.update_embeddings(&f, &d, args.embedding_lr);
                        for (sum, x) in grads.iter_mut().zip(g) {
                            *sum += x;
                        }
                    }
                    for g in &mut grads {
                        *g /= samples.len() as f32;
                    }
                    state.steps[p] += 1;
                    let l = state.network.architecture.layout();
                    for i in (0..l.b1).chain(l.w2..l.b2).chain(l.output..l.bias) {
                        state.network.heads[p][i] *= 1. - args.dense_lr * args.decay;
                    }
                    state.adam[p].step(
                        &mut state.network.heads[p],
                        &grads,
                        args.dense_lr,
                        state.steps[p],
                    );
                    // Preserve the original first-layer weight range.
                    for w in &mut state.network.heads[p][..l.b1] {
                        *w = w.clamp(-127. / 64., 127. / 64.);
                    }
                }
            }
        }
        for &p in &state.trained {
            // Same centering as the original PEN: transfer each phase's mean
            // network output to its linear bias before shrinking rare tables.
            let mean = (output_sums[p] / output_counts[p].max(1) as f64) as f32;
            let bias = state.network.architecture.layout().bias;
            state.network.heads[p][bias] -= mean;
            state.linear[p].as_mut().unwrap().add_to_bias(mean);
            state.linear[p].as_mut().unwrap().recenter();
        }
        state.epochs += 1;
        let m = metrics.finish();
        eprintln!(
            "epoch {} samples {} train_MAE {:.6} loss {:.6}",
            state.epochs, m.samples, m.mae, m.loss
        );
        atomic(&checkpoint, &bincode::serialize(&state)?)?;
        atomic(&args.out, &state.export(args.shrink, settings.mirror)?)?;
    }
    atomic(&args.out, &state.export(args.shrink, settings.mirror)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use deft_reversi_engine::Board;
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
        let args = |work: &str, epochs: &str, lr: &str| {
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
        run(args("resumed", "1", "0.01")).unwrap();
        run(args("resumed", "2", "0.01")).unwrap();
        run(args("fresh", "2", "0.01")).unwrap();
        let a = fs::read(dir.join("resumed/model.dpr2")).unwrap();
        assert_eq!(a, fs::read(dir.join("fresh/model.dpr2")).unwrap());
        assert!(Model::from_bytes(&a).unwrap().pattern().has_pen());
        assert!(run(args("resumed", "3", "0.02")).is_err());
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
                for &index in &f.patterns {
                    for x in &mut state.network.embeddings[index as usize] {
                        *x = rng.gen_range(0.05..0.2);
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
                let (reference_g, reference_d) = state.gradients(&f, &pass, 1., None);
                let transposed = state.transposed_first(0);
                let (g, d) = state.gradients(&f, &pass, 1., Some(&transposed));
                assert_eq!(g, reference_g, "parameter gradients must be bit-exact");
                assert_eq!(d, reference_d, "embedding gradients must be bit-exact");
                let mut probes = vec![
                    0,
                    8,
                    l.b1,
                    l.w2,
                    l.output,
                    l.bias,
                    (a.inputs() - 1) * a.block(),
                ];
                if a.directions() == 4 {
                    for relative in 1..4 {
                        probes.push(relative * 88 * a.block() + 3);
                    }
                }
                if a.second() > 0 {
                    probes.push(l.w2 + a.source_block() * a.second() + 2);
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
                let embedding_gradient = |index: usize, dim: usize| -> f32 {
                    (0..44)
                        .filter(|&i| f.patterns[i] as usize == index)
                        .map(|i| {
                            d[if a.directions() == 1 {
                                i / 4 * 8 + dim
                            } else {
                                i % 4 * 88 + i / 4 * 8 + dim
                            }]
                        })
                        .sum()
                };
                for slot in [0, 7, 29] {
                    for dim in [0, 3, 7] {
                        let index = f.patterns[slot] as usize;
                        let old = state.network.embeddings[index][dim];
                        state.network.embeddings[index][dim] = old + 0.01;
                        let plus = state.network.forward(&f, globals).output;
                        state.network.embeddings[index][dim] = old - 0.01;
                        let minus = state.network.forward(&f, globals).output;
                        state.network.embeddings[index][dim] = old;
                        let analytical = embedding_gradient(index, dim);
                        let numeric = (plus - minus) / 0.02;
                        assert!(
                            (numeric - analytical).abs() < 0.0002 + analytical.abs() * 0.02,
                            "{a:?} embedding {slot}/{dim}: {numeric} != {analytical}"
                        );
                    }
                }
                let index = f.patterns[0] as usize;
                let old = state.network.embeddings[index][0];
                let grad = embedding_gradient(index, 0);
                state.update_embeddings(&f, &d, 0.01);
                assert_eq!(
                    state.seen[index],
                    f.patterns.iter().filter(|&&x| x as usize == index).count() as u32
                );
                assert!(grad * (state.network.embeddings[index][0] - old) <= 0.);
            }
        }
    }
}
