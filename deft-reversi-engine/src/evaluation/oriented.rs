//! Research PEN: one learned 8-value state table, with 60 independent C4 heads.
//! `Pooled32` retains the original sum/clip operation. `PooledRaw32` is the
//! control for direction experiments: it and all oriented heads read raw
//! embeddings, so the embedding-to-first-layer map is linear (and fusable).
//! The original quantized PEN1/PEN2 readers and their arithmetic are unchanged.
use super::{Features, PATTERN_COUNT, PATTERN_WEIGHT_COUNT, PEN_DIM, PHASE_COUNT};
use std::{
    io::{self, Read, Write},
    sync::Arc,
};

const CHANNELS: usize = PATTERN_COUNT * PEN_DIM;
const MAX_INPUTS: usize = CHANNELS * 4 + 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[repr(u8)]
pub enum OrientedArchitecture {
    Pooled32 = 0,
    PooledRaw32 = 1,
    Oriented32 = 2,
    Oriented64 = 3,
    Pairwise64 = 4,
}
impl OrientedArchitecture {
    pub fn directions(self) -> usize {
        if matches!(self, Self::Pooled32 | Self::PooledRaw32) {
            1
        } else {
            4
        }
    }
    pub fn block(self) -> usize {
        match self {
            Self::Pooled32 | Self::PooledRaw32 => 32,
            Self::Oriented32 => 8,
            _ => 16,
        }
    }
    pub fn second(self) -> usize {
        if matches!(self, Self::Oriented64 | Self::Pairwise64) {
            4
        } else {
            0
        }
    }
    pub fn source_block(self) -> usize {
        if self == Self::Pairwise64 {
            8
        } else {
            self.block()
        }
    }
    pub fn inputs(self) -> usize {
        CHANNELS * self.directions() + 3
    }
    /// Flat input-major layout: W1, b1, [W2, b2], output, output bias.
    pub fn layout(self) -> Layout {
        let b1 = self.inputs() * self.block();
        let w2 = b1 + self.block();
        let b2 = w2 + self.source_block() * self.directions() * self.second();
        let output = b2 + self.second();
        let bias = output
            + if self.second() > 0 {
                self.second()
            } else {
                self.block()
            };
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

#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct OrientedNetwork {
    pub architecture: OrientedArchitecture,
    /// Same direct state table as the linear patterns; never a generated encoder.
    pub embeddings: Vec<[f32; PEN_DIM]>,
    /// One base direction's weights per phase. Other directions are cyclic shifts.
    pub heads: Vec<Vec<f32>>,
}

pub struct OrientedPass {
    pub inputs: [f32; MAX_INPUTS],
    pub pre: [f32; 64],
    pub hidden: [f32; 64],
    pub source: [f32; 64],
    pub pre2: [f32; 16],
    pub hidden2: [f32; 16],
    pub output: f32,
    pub(crate) raw: i32,
}

/// Exact lookup of the eight-term first-layer contribution, before bias/clip.
/// Each row stores the base block for each relative direction in order.
pub(super) struct FusedPhase {
    values: Box<[f32]>,
    row_of_state: Arc<[u32]>,
}
impl FusedPhase {
    #[cfg(feature = "tuning")]
    pub(super) fn bytes(&self) -> usize {
        self.values.len() * size_of::<f32>()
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
        self.representatives.len() * block * 4 * size_of::<f32>()
    }
    pub(super) fn index_bytes(&self) -> usize {
        self.row_of_state.len() * size_of::<u32>()
    }
}

impl OrientedNetwork {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.embeddings.len() != PATTERN_WEIGHT_COUNT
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
            return Err("invalid oriented PEN dimensions or weights");
        }
        Ok(())
    }

    pub fn forward(&self, features: &Features, globals: [u8; 3]) -> OrientedPass {
        self.forward_impl(features, globals, None, false)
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
            inputs: [0.; MAX_INPUTS],
            pre: [0.; 64],
            hidden: [0.; 64],
            source: [0.; 64],
            pre2: [0.; 16],
            hidden2: [0.; 16],
            output: head[l.bias],
            raw: (head[l.bias] * 128.).round() as i32,
        };
        if fused.is_none() {
            for p in 0..PATTERN_COUNT {
                for r in 0..4 {
                    let input = if directions == 1 {
                        p * PEN_DIM
                    } else {
                        r * CHANNELS + p * PEN_DIM
                    };
                    for (x, &e) in pass.inputs[input..][..PEN_DIM]
                        .iter_mut()
                        .zip(&self.embeddings[features.patterns[p * 4 + r] as usize])
                    {
                        *x += e;
                    }
                }
            }
        }
        if a == OrientedArchitecture::Pooled32 {
            for x in &mut pass.inputs[..CHANNELS] {
                *x = x.clamp(0., 1.);
            }
        }
        for (x, g) in pass.inputs[CHANNELS * directions..].iter_mut().zip(globals) {
            *x = f32::from(g) / 127.;
        }
        for r in 0..directions {
            let pre = &mut pass.pre[r * block..][..block];
            if grouped && directions == 4 {
                // Identical order in the fused and direct inference paths.
                // Training keeps its original input-major order; both compute
                // the same linear map (with only normal f32 roundoff differences).
                for d in 0..4 {
                    for p in 0..PATTERN_COUNT {
                        let state = features.patterns[p * 4 + (r + d) % 4] as usize;
                        if let Some(table) = fused {
                            let start = table.row_of_state[state] as usize * block * 4 + d * block;
                            add_block(pre, &table.values[start..][..block]);
                        } else {
                            let mut contribution = [0.; 16];
                            for k in 0..PEN_DIM {
                                let e = pass.inputs[((r + d) % 4) * CHANNELS + p * PEN_DIM + k];
                                let weights =
                                    &head[((d * CHANNELS + p * PEN_DIM + k) * block)..][..block];
                                for (s, &w) in contribution[..block].iter_mut().zip(weights) {
                                    *s += e * w;
                                }
                            }
                            add_block(pre, &contribution[..block]);
                        }
                    }
                }
                for k in CHANNELS * 4..a.inputs() {
                    for (s, &w) in pre.iter_mut().zip(&head[k * block..][..block]) {
                        *s += pass.inputs[k] * w;
                    }
                }
                add_block(pre, &head[l.b1..][..block]);
            } else {
                pre.copy_from_slice(&head[l.b1..][..block]);
                for k in 0..a.inputs() {
                    let index = if k < CHANNELS * directions {
                        ((k / CHANNELS + r) % directions) * CHANNELS + k % CHANNELS
                    } else {
                        k
                    };
                    let x = pass.inputs[index];
                    for (s, &w) in pre.iter_mut().zip(&head[k * block..][..block]) {
                        *s += x * w;
                    }
                }
            }
            for (h, &x) in pass.hidden[r * block..][..block].iter_mut().zip(pre.iter()) {
                *h = x.clamp(0., 1.);
            }
            let n = a.source_block();
            for j in 0..n {
                pass.source[r * n + j] = if a == OrientedArchitecture::Pairwise64 {
                    pass.hidden[r * block + j] * pass.hidden[r * block + n + j]
                } else {
                    pass.hidden[r * block + j]
                };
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
                for (h, &x) in pass.hidden2[r * second..][..second]
                    .iter_mut()
                    .zip(pre.iter())
                {
                    *h = x.clamp(0., 1.);
                }
            }
        }
        let (out, n) = if second > 0 {
            (&pass.hidden2[..], second)
        } else {
            (&pass.hidden[..], block)
        };
        for r in 0..directions {
            let value: f32 = out[r * n..][..n]
                .iter()
                .zip(&head[l.output..][..n])
                .map(|(h, w)| h * w)
                .sum();
            pass.output += value;
            // Round per direction before summation: bit-exact C4 invariance,
            // including when floating point addition order would straddle a tie.
            pass.raw += (value * 128.).round() as i32;
        }
        pass
    }

    pub(crate) fn evaluate(&self, features: &Features, globals: [u8; 3]) -> i32 {
        self.forward_impl(features, globals, None, true).raw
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
        let mut row_of_state = vec![0; PATTERN_WEIGHT_COUNT];
        let mut representatives = Vec::new();
        let mut offset = 0;
        for (p, size) in super::pattern_table_sizes().into_iter().enumerate() {
            // Identical embeddings in different patterns can have different W1.
            let mut rows = HashMap::new();
            for (state, row) in row_of_state.iter_mut().enumerate().skip(offset).take(size) {
                // Compare bits, including the sign of zero; never quantize.
                let key = self.embeddings[state].map(f32::to_bits);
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
        assert_eq!(self.architecture.directions(), 4);
        let block = self.architecture.block();
        let head = &self.heads[phase];
        let mut values = vec![0.; layout.representatives.len() * block * 4];
        for (index, &(p, state)) in layout.representatives.iter().enumerate() {
            for d in 0..4 {
                let start = index * block * 4 + d * block;
                let row = &mut values[start..][..block];
                for k in 0..PEN_DIM {
                    let e = self.embeddings[state][k];
                    let weights = &head[((d * CHANNELS + p * PEN_DIM + k) * block)..][..block];
                    for (s, &w) in row.iter_mut().zip(weights) {
                        *s += e * w;
                    }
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
        out.write_all(b"OPN1")?;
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
        if &tag[..4] != b"OPN1" {
            return Err(io::Error::other("missing OPN1 network"));
        }
        let architecture = match tag[4] {
            0 => OrientedArchitecture::Pooled32,
            1 => OrientedArchitecture::PooledRaw32,
            2 => OrientedArchitecture::Oriented32,
            3 => OrientedArchitecture::Oriented64,
            4 => OrientedArchitecture::Pairwise64,
            _ => return Err(io::Error::other("unknown OPN1 architecture")),
        };
        let mut read = || {
            let mut b = [0; 4];
            input.read_exact(&mut b)?;
            Ok::<_, io::Error>(f32::from_le_bytes(b))
        };
        let mut embeddings = vec![[0.; PEN_DIM]; PATTERN_WEIGHT_COUNT];
        for x in embeddings.iter_mut().flatten() {
            *x = read()?;
        }
        let mut heads = vec![vec![0.; architecture.layout().len]; PHASE_COUNT];
        for x in heads.iter_mut().flatten() {
            *x = read()?;
        }
        let network = Self {
            architecture,
            embeddings,
            heads,
        };
        network.validate().map_err(io::Error::other)?;
        Ok(network)
    }
}

// Independent lanes allow LLVM to use packed SIMD additions on native builds;
// scalar builds perform exactly the same f32 additions in each lane.
#[inline]
fn add_block(sum: &mut [f32], values: &[f32]) {
    for (s, &value) in sum.iter_mut().zip(values) {
        *s += value;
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
        let mut net = OrientedNetwork {
            architecture: a,
            embeddings: (0..PATTERN_WEIGHT_COUNT)
                .map(|i| std::array::from_fn(|j| ((i * 13 + j * 41) % 193) as f32 / 193. - 0.5))
                .collect(),
            heads: vec![vec![0.; a.layout().len]; PHASE_COUNT],
        };
        for (p, h) in net.heads.iter_mut().enumerate() {
            for (i, x) in h.iter_mut().enumerate() {
                *x = ((i * 47 + p * 11) % 211) as f32 / 211. - 0.5;
            }
        }
        net
    }
    #[test]
    fn cyclic_heads_are_rotation_invariant_through_games() {
        for a in [
            OrientedArchitecture::Pooled32,
            OrientedArchitecture::PooledRaw32,
            OrientedArchitecture::Oriented32,
            OrientedArchitecture::Oriented64,
            OrientedArchitecture::Pairwise64,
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
        assert!(
            bytes.len() < 47_000_000,
            "embedding table must be stored once"
        );
        let mut again = Vec::new();
        decoded.write_to(&mut again).unwrap();
        assert_eq!(bytes, again);
        bytes.pop();
        assert!(Model::from_bytes(&bytes).is_err());
        let mut bad = network(a);
        bad.embeddings[0][0] = f32::NAN;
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
        ] {
            let net = network(a);
            let layout = net.fusion_layout();
            let fused = net.fuse_phase(0, &layout);
            assert_eq!(fused.bytes(), layout.phase_bytes(a.block()));
            assert!(layout.representatives.len() < PATTERN_WEIGHT_COUNT / 10);
            assert_eq!(layout.row_of_state[0], layout.row_of_state[193]);
            let other_pattern = super::super::pattern_table_sizes()[0];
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
                    assert_eq!(direct.output, fast.output);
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
        assert_eq!(fast.evaluate(&Board::new()), model.evaluate(&Board::new()));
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
        assert_eq!(
            decoded.pattern.evaluate(&Board::new()),
            model.evaluate(&Board::new())
        );
        assert_eq!(model.with_fused_pen(&[], 0).unwrap().fused_pen_bytes(), 0);
    }
}
