//! 局面の静的評価（パターン特徴量・差分特徴更新 [`EvalState`]・純 NNUE `OPN4` / 終盤軽量 `Ord16`）を統合するモジュールです。
//!
//! 盤面を辺や角・斜めなどの 14 種（4 回転で 56 個）のパターンに分解し、各マスを
//! 空き(0)・相手石(1)・自分石(2) の 3 値で表した 3 進数インデックスで埋め込み表を引きます。
//! 60 フェーズごとのモビリティ重み・バイアスと、純 NNUE（`OPN4`、終盤オーダリング時は `EndgameOrd16`）の出力を加算し、
//! 手番側から見た予想石差を算出します。

mod eval_state;
mod features;
mod huge_slice;
pub mod ord16;
mod pattern;
pub mod pure_nnue;
mod simd;
use crate::Board;
use pattern::definition::{
    N_PATTERNS, PATTERN_OFFSETS, PATTERN_TABLE_SIZES, TOTAL_PATTERN_WEIGHTS,
};
use std::{
    io::{self, Read, Write},
    sync::Arc,
};

/// 評価に使うパターンの種類数（14 種類）です。
pub const PATTERN_COUNT: usize = N_PATTERNS;
/// ゲーム進行度を表すフェーズ数（60：空きマス 60..=1 に対応し、空き 0 マスもフェーズ 59 に丸めます）です。
pub const PHASE_COUNT: usize = 60;
/// 1 フェーズあたりのパターン状態総数（14 パターン連結 = 586,116）です。
pub const PATTERN_WEIGHT_COUNT: usize = TOTAL_PATTERN_WEIGHTS;
/// 1 フェーズあたりの着手可能数（モビリティ）重み数です（`64 + 自分の合法手数 - 相手の合法手数` で索引付けします）。
pub const MOBILITY_WEIGHT_COUNT: usize = 128;
/// 1 回の評価で参照するパターン特徴量の総数（14 パターン × 4 回転方向 = 56 個）です。
pub const FEATURE_COUNT: usize = PATTERN_COUNT * 4;

/// DPR2 v6 形式でニューラルネットを持たないテスト用ゼロ／メタのみモデルを示す 4 バイトタグです。
pub(crate) const ZERO_TAG: &[u8; 4] = b"ZERO";

pub(crate) use eval_state::EvalState;
use eval_state::LANES;
use features::phase_of;
pub use features::{Features, PEN_GLOBALS, global_inputs, mirror_weights, pattern_table_sizes};
use huge_slice::HugeSlice;
pub(crate) use pure_nnue::Opn4L1Features;

/// 公開評価 API 向けに 56 個のパターンインデックスが各テーブルの上限未満であることを検証します。
pub(super) fn validate_pattern_indices(indices: &[u16; FEATURE_COUNT]) {
    for (pat, &limit) in PATTERN_TABLE_SIZES.iter().enumerate() {
        for r in 0..4 {
            let idx = usize::from(indices[pat * 4 + r]);
            assert!(
                idx < limit,
                "pattern index out of bounds: pattern {pat} rotation {r} index {idx} >= {limit}"
            );
        }
    }
}

struct PhaseMeta {
    mobility: [i16; 128],
    bias: i16,
}

/// 実行時に使う評価モデルです（60 フェーズのモビリティ・バイアスと、純 NNUE `OPN4` ネットワークを保持します）。
#[derive(Clone)]
pub struct PatternModel {
    phase_meta: Arc<[PhaseMeta]>,
    network: Option<Arc<pure_nnue::PureNnueNetwork>>,
}

impl PatternModel {
    /// 60 フェーズ分のモビリティ重みとバイアスのみを持つ軽量モデルを構築します（主にテスト用）。
    pub fn from_phase_meta(mobility: &[[i16; 128]], bias: &[i16]) -> Result<Self, &'static str> {
        if mobility.len() != PHASE_COUNT || bias.len() != PHASE_COUNT {
            return Err("model requires 60 phases");
        }
        let meta: Vec<PhaseMeta> = (0..PHASE_COUNT)
            .map(|p| PhaseMeta {
                mobility: mobility[p],
                bias: bias[p],
            })
            .collect();
        Ok(Self {
            phase_meta: meta.into(),
            network: None,
        })
    }

    /// 純 NNUE（`OPN4`）モデルを構築します（DPR2 v6）。
    pub fn from_pure_nnue(
        mobility: &[[i16; 128]],
        bias: &[i16],
        network: pure_nnue::PureNnueNetwork,
    ) -> Result<Self, &'static str> {
        let mut model = Self::from_phase_meta(mobility, bias)?;
        model.network = Some(Arc::new(network));
        Ok(model)
    }

    /// 保持している純 NNUE（`OPN4`）ネットワークへの参照を返します。
    pub fn pure_nnue(&self) -> Option<&pure_nnue::PureNnueNetwork> {
        self.network.as_deref()
    }

    /// 終盤軽量オーダリング専用 16ch ネット（`EndgameOrd16`）を差し替えます。
    pub fn with_ord16(mut self, ord16: Option<pure_nnue::EndgameOrd16>) -> Self {
        if let Some(pn) = &mut self.network {
            Arc::make_mut(pn).set_ord16(ord16);
        }
        self
    }

    /// 60 フェーズ分のモビリティ重み・バイアスを学習用 `f32`（石差単位）へ復元します。
    #[cfg(feature = "tuning")]
    pub fn export_phase_meta_f32(&self) -> (Vec<f32>, [f32; PHASE_COUNT]) {
        let inv = 1.0 / 128.0f32;
        let mut mob_w = Vec::with_capacity(PHASE_COUNT * MOBILITY_WEIGHT_COUNT);
        let mut bias_w = [0.0f32; PHASE_COUNT];
        for (p, meta) in self.phase_meta.iter().enumerate() {
            for &v in &meta.mobility {
                mob_w.push(f32::from(v) * inv);
            }
            bias_w[p] = f32::from(meta.bias) * inv;
        }
        (mob_w, bias_w)
    }

    /// 全重みが 0 のダミーモデルを返します（ルール検証や探索テスト用であり、学習済み AI ではありません）。
    pub fn zero() -> Self {
        let meta: Vec<PhaseMeta> = (0..PHASE_COUNT)
            .map(|_| PhaseMeta {
                mobility: [0; 128],
                bias: 0,
            })
            .collect();
        Self {
            phase_meta: meta.into(),
            network: None,
        }
    }

    /// 手番側から見た `board` の静的評価値（石差単位、-64..=64）を返します。
    /// 終局局面でも通常と同じ評価式を適用します（探索の末端では終局スコアを別途使います）。
    pub fn evaluate(&self, board: &Board) -> i32 {
        self.evaluate_state(board, &EvalState::from_board(*board))
    }

    /// 丸め前の静的評価値（1/128 石精度の `f32`、`-64.0..=64.0`）を返します（蒸留・解析用）。
    pub fn evaluate_f32(&self, board: &Board) -> f32 {
        let (raw, _) = self.evaluate_raw(board, &EvalState::from_board(*board), true);
        (raw.clamp(-64 * 128, 64 * 128) as f32) / 128.0
    }

    /// 親の `swapped` 配列から着手後の子局面の手番側視点インデックスを計算して評価します。
    #[inline(always)]
    pub(crate) fn evaluate_raw_from_swapped(
        &self,
        parent_swapped: &[u16; LANES],
        child: &Board,
        bit: u64,
        flips: u64,
        use_pen: bool,
    ) -> (i32, u64) {
        let indices = EvalState::played_current_from_swapped(parent_swapped, bit, flips);
        self.evaluate_raw_indices_and_moves(child, &indices, use_pen)
    }

    /// 親の `EvalState` から着手後の子局面を 1/128 石単位で評価します。
    #[inline(always)]
    pub(crate) fn evaluate_raw_child(
        &self,
        parent: &EvalState,
        child: &Board,
        bit: u64,
        flips: u64,
        use_pen: bool,
    ) -> (i32, u64) {
        let indices = parent.played_current(bit, flips);
        self.evaluate_raw_indices_and_moves(child, &indices, use_pen)
    }

    #[cfg(test)]
    pub(crate) fn nonzero_for_tests() -> Self {
        let cfg = pure_nnue::PureNnueConfig::new(1);
        let mut emb =
            vec![0.0f32; cfg.n_buckets * pure_nnue::OPN4_STATES * pure_nnue::OPN4_MAIN_DIM];
        for s in (0..pure_nnue::OPN4_STATES).step_by(31) {
            for k in 0..pure_nnue::OPN4_MAIN_DIM {
                emb[s * pure_nnue::OPN4_MAIN_DIM + k] =
                    (((s * 17 + k * 29) % 101) as f32 - 50.0) * 0.004;
            }
        }
        let hlen = cfg.head_len();
        let heads: Vec<Vec<f32>> = (0..PHASE_COUNT)
            .map(|p| {
                (0..hlen)
                    .map(|i| (((p * 13 + i * 7) % 97) as f32 - 48.0) * 0.01)
                    .collect()
            })
            .collect();
        let net = pure_nnue::PureNnueNetwork::from_f32(cfg, &emb, &heads).unwrap();
        let mut mobility = [[0i16; 128]; PHASE_COUNT];
        let mut bias = [0i16; PHASE_COUNT];
        for p in 0..PHASE_COUNT {
            for (i, weight) in mobility[p].iter_mut().enumerate() {
                *weight = (i as i16 - 64) * 3;
            }
            bias[p] = p as i16 - 30;
        }
        Self::from_pure_nnue(&mobility, &bias, net).unwrap()
    }

    pub(crate) fn evaluate_state(&self, board: &Board, state: &EvalState) -> i32 {
        let (raw, _) = self.evaluate_raw(board, state, true);
        ((raw + raw.signum() * 64) / 128).clamp(-64, 64)
    }

    /// 片側視点インデックスのみを用いて丸める前の評価値（1/128 石単位）と合法手マスクを返します。
    #[inline(always)]
    pub(crate) fn evaluate_raw_indices_and_moves(
        &self,
        board: &Board,
        indices: &[u16; LANES],
        use_pen: bool,
    ) -> (i32, u64) {
        let moves = board.get_moves();
        let raw = self.evaluate_raw_indices_with_moves(board, indices, moves, use_pen);
        (raw, moves)
    }

    /// 計算済みの合法手マスク `moves` を再利用して丸める前の評価値（1/128 石単位）と
    /// `OPN4` 1 層目中間特徴量（存在する場合）を同時に返します。
    #[inline(always)]
    pub(crate) fn evaluate_raw_indices_with_moves_and_l1(
        &self,
        board: &Board,
        indices: &[u16; LANES],
        moves: u64,
    ) -> (i32, Option<Opn4L1Features>) {
        let phase = phase_of(board);
        let opponent_moves = board.get_opponent_moves();
        let my_m = moves.count_ones();
        let opp_m = opponent_moves.count_ones();
        let meta = &self.phase_meta[phase];
        let mob_idx = (64 + my_m as usize - opp_m as usize).min(127);
        // SAFETY: 直前で `min(127)` しているため `mob_idx < 128` が保証されます。
        let mob_and_bias =
            i32::from(meta.bias) + i32::from(unsafe { *meta.mobility.get_unchecked(mob_idx) });
        match &self.network {
            Some(net) => {
                let idx: &[u16; FEATURE_COUNT] = indices[..FEATURE_COUNT].try_into().unwrap();
                debug_assert!((0..PATTERN_COUNT).all(|p| {
                    (0..4).all(|r| usize::from(idx[p * 4 + r]) < PATTERN_TABLE_SIZES[p])
                }));
                // SAFETY: `phase < PHASE_COUNT` かつ `EvalState` 由来のため各 `idx[p*4+r] < PATTERN_TABLE_SIZES[p]` です。
                let (score, l1) =
                    unsafe { net.evaluate_with_l1_unchecked(phase, board, idx, my_m, opp_m) };
                ((mob_and_bias + score).clamp(-64 * 128, 64 * 128), Some(l1))
            }
            None => (mob_and_bias.clamp(-64 * 128, 64 * 128), None),
        }
    }

    /// `EvalCache` ヒット時の ProbCut 向けに `OPN4` 1 層目中間特徴量だけを抽出します。
    #[inline(always)]
    pub(crate) fn extract_l1_with_moves(
        &self,
        board: &Board,
        indices: &[u16; LANES],
        moves: u64,
    ) -> Option<Opn4L1Features> {
        let net = self.network.as_deref()?;
        let phase = phase_of(board);
        let my_m = moves.count_ones();
        let opp_m = board.get_opponent_moves().count_ones();
        let idx: &[u16; FEATURE_COUNT] = indices[..FEATURE_COUNT].try_into().unwrap();
        debug_assert!(
            (0..PATTERN_COUNT)
                .all(|p| { (0..4).all(|r| usize::from(idx[p * 4 + r]) < PATTERN_TABLE_SIZES[p]) })
        );
        // SAFETY: `phase < PHASE_COUNT` かつ `EvalState` 由来のため各 `idx[p*4+r] < PATTERN_TABLE_SIZES[p]` です。
        Some(unsafe { net.extract_l1_unchecked(phase, board, idx, my_m, opp_m) })
    }

    /// 計算済みの合法手マスク `moves` を再利用して丸める前の評価値（1/128 石単位）を返します。
    #[inline(always)]
    pub(crate) fn evaluate_raw_indices_with_moves(
        &self,
        board: &Board,
        indices: &[u16; LANES],
        moves: u64,
        use_pen: bool,
    ) -> i32 {
        self.evaluate_raw_indices_inner(board, indices, moves, use_pen)
            .clamp(-64 * 128, 64 * 128)
    }

    #[inline(always)]
    fn evaluate_raw(&self, board: &Board, state: &EvalState, use_pen: bool) -> (i32, u64) {
        let moves = board.get_moves();
        (
            self.evaluate_raw_indices_inner(board, &state.current, moves, use_pen),
            moves,
        )
    }

    #[inline(always)]
    pub(crate) fn has_ord16(&self) -> bool {
        self.pure_nnue().is_some_and(|n| n.ord16().is_some())
    }

    #[inline(always)]
    fn evaluate_raw_indices_inner(
        &self,
        board: &Board,
        indices: &[u16; LANES],
        moves: u64,
        use_pen: bool,
    ) -> i32 {
        let phase = phase_of(board);
        let opponent_moves = board.get_opponent_moves();
        let my_m = moves.count_ones();
        let opp_m = opponent_moves.count_ones();
        let meta = &self.phase_meta[phase];
        let mob_idx = (64 + my_m as usize - opp_m as usize).min(127);
        // SAFETY: 直前で `min(127)` しているため `mob_idx < 128` が保証されます。
        let mob_and_bias =
            i32::from(meta.bias) + i32::from(unsafe { *meta.mobility.get_unchecked(mob_idx) });
        match &self.network {
            Some(net) => {
                let idx: &[u16; FEATURE_COUNT] = indices[..FEATURE_COUNT].try_into().unwrap();
                debug_assert!((0..PATTERN_COUNT).all(|p| {
                    (0..4).all(|r| usize::from(idx[p * 4 + r]) < PATTERN_TABLE_SIZES[p])
                }));
                // SAFETY: `phase < PHASE_COUNT` かつ `EvalState` 由来のため各 `idx[p*4+r] < PATTERN_TABLE_SIZES[p]` です。
                mob_and_bias
                    + unsafe {
                        if use_pen {
                            net.evaluate_unchecked(phase, board, idx, my_m, opp_m)
                        } else {
                            net.evaluate_ordering_unchecked(phase, board, idx, my_m, opp_m)
                        }
                    }
            }
            None => mob_and_bias,
        }
    }

    /// 較正データを除いた評価モデル全体を DPR2 v6 形式で書き出します。
    /// 較正データも含めた書き出しは [`Model::write_to`](crate::Model::write_to) を使用してください。
    pub fn write_to(&self, mut out: impl Write) -> io::Result<()> {
        out.write_all(b"DPR2\x06\x00\x00\x00")?;
        self.write_phase_meta(&mut out)?;
        self.write_network(&mut out)
    }

    /// 較正データを含まない DPR2 v6 モデルを読み込みます。較正付きモデルの読み込みには [`Model::from_file`](crate::Model::from_file) を使ってください。
    pub fn read_from(mut input: impl Read) -> io::Result<Self> {
        let mut magic = [0; 8];
        input.read_exact(&mut magic)?;
        if &magic != b"DPR2\x06\x00\x00\x00" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unsupported pattern model/schema (expected DPR2 v6)",
            ));
        }
        let model = Self::read_phase_meta(&mut input)?.read_network(&mut input)?;
        let mut extra = [0];
        if input.read(&mut extra)? != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "trailing model data",
            ));
        }
        Ok(model)
    }

    /// 60 フェーズ分のモビリティ（128）とバイアス（1）を書き出します（15.5 KiB）。
    pub(crate) fn write_phase_meta(&self, mut out: impl Write) -> io::Result<()> {
        let mut bytes = Vec::with_capacity(129 * 2);
        for meta in self.phase_meta.iter() {
            bytes.clear();
            for &value in meta.mobility.iter().chain(std::iter::once(&meta.bias)) {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            out.write_all(&bytes)?;
        }
        Ok(())
    }

    /// 60 フェーズ分のモビリティ（128）とバイアス（1）を読み込みます。
    pub(crate) fn read_phase_meta(mut input: impl Read) -> io::Result<Self> {
        let mut meta = Vec::with_capacity(PHASE_COUNT);
        let mut bytes = [0u8; 129 * 2];
        for _ in 0..PHASE_COUNT {
            input.read_exact(&mut bytes)?;
            let mut values = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| i16::from_le_bytes([b[0], b[1]]));
            let mobility = std::array::from_fn(|_| values.next().unwrap());
            let bias = values.next().unwrap();
            meta.push(PhaseMeta { mobility, bias });
        }
        Ok(Self {
            phase_meta: meta.into(),
            network: None,
        })
    }

    /// ネットワーク部（`OPN4` またはテスト用 `ZERO`）を書き出します。
    pub(crate) fn write_network(&self, mut out: impl Write) -> io::Result<()> {
        match &self.network {
            Some(net) => net.write(&mut out),
            None => out.write_all(ZERO_TAG),
        }
    }

    /// ネットワーク部（`OPN4` またはテスト用 `ZERO`）をスライスから事前長検査付きで読み込みます。
    pub(crate) fn read_network_slice(mut self, input: &mut &[u8]) -> io::Result<Self> {
        let mut tag = [0u8; 4];
        input.read_exact(&mut tag)?;
        if &tag == pure_nnue::OPN4_TAG {
            self.network = Some(Arc::new(pure_nnue::PureNnueNetwork::read_from_slice(
                input,
            )?));
            return Ok(self);
        }
        if &tag == ZERO_TAG {
            self.network = None;
            return Ok(self);
        }
        Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unsupported DPR2 v6 neural network tag (expected OPN4 or ZERO)",
        ))
    }

    /// ネットワーク部（`OPN4` またはテスト用 `ZERO`）を読み込みます。
    pub(crate) fn read_network(mut self, mut input: impl Read) -> io::Result<Self> {
        let mut tag = [0u8; 4];
        input.read_exact(&mut tag)?;
        if &tag == pure_nnue::OPN4_TAG {
            self.network = Some(Arc::new(pure_nnue::PureNnueNetwork::read(&mut input)?));
            return Ok(self);
        }
        if &tag == ZERO_TAG {
            self.network = None;
            return Ok(self);
        }
        Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unsupported DPR2 v6 neural network tag (expected OPN4 or ZERO)",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn differential_matches_refresh_through_games() {
        let mut random = 73u64;
        for _ in 0..64 {
            let mut board = Board::new();
            let mut state = EvalState::from_board(board);
            loop {
                assert_eq!(state, EvalState::from_board(board));
                let moves = board.get_moves();
                if moves == 0 {
                    if board.is_terminal() {
                        break;
                    }
                    board = board.board_after_pass();
                    state = state.passed();
                    continue;
                }
                let bit = crate::test_util::random_move(moves, &mut random);
                let flips = board.flip_mask(bit);
                state = state.played(bit, flips);
                board = board.after_known_move(bit, flips);
            }
        }
    }
    #[test]
    fn mirror_weights_read_the_mirror_image() {
        let mirror = mirror_weights();
        let moved = (0..mirror.len())
            .filter(|&i| mirror[i] as usize != i)
            .count();
        assert!(moved > mirror.len() / 2, "{moved}");
        for (i, &m) in mirror.iter().enumerate() {
            assert_eq!(mirror[m as usize] as usize, i);
        }
        // 14 パターンすべて鏡像が自身の回転のどれかに一致するため、各テーブルで状態同士が鏡像のペアを作ります。
        let mut offset = 0;
        for (p, size) in PATTERN_TABLE_SIZES.into_iter().enumerate() {
            let moved = (offset..offset + size).any(|i| mirror[i] as usize != i);
            assert!(moved, "pattern {p}");
            offset += size;
        }
        let flip = |bits: u64| {
            (0..64)
                .filter(|sq| bits >> sq & 1 != 0)
                .fold(0u64, |acc, sq| acc | 1 << (sq / 8 * 8 + 7 - sq % 8))
        };
        let mut random = 5u64;
        let mut board = Board::new();
        while !board.is_terminal() {
            let image =
                Board::from_bits(flip(board.player_bits()), flip(board.opponent_bits())).unwrap();
            let mut a: Vec<u32> = Features::of(&board).patterns.to_vec();
            let mut b: Vec<u32> = Features::of(&image)
                .patterns
                .iter()
                .map(|&i| mirror[i as usize])
                .collect();
            a.sort_unstable();
            b.sort_unstable();
            assert_eq!(a, b);
            let moves = board.get_moves();
            board = if moves == 0 {
                board.board_after_pass()
            } else {
                board.board_after_move(crate::test_util::random_move(moves, &mut random))
            };
        }
    }
    #[test]
    fn schema_tables_fit_u16() {
        for size in PATTERN_TABLE_SIZES {
            assert!(size <= u16::MAX as usize);
        }
        assert_eq!(pattern::definition::POW3[10], 59049);
    }
}

#[cfg(test)]
mod score_tests {
    use super::*;
    #[test]
    fn features_match_eval_state_and_phase_meta() {
        let mut mobility = [[0i16; 128]; PHASE_COUNT];
        let mut bias = [0i16; PHASE_COUNT];
        for p in 0..PHASE_COUNT {
            for (i, w) in mobility[p].iter_mut().enumerate() {
                *w = (i as i16 - 64) * 3;
            }
            bias[p] = p as i16 - 30;
        }
        let model = PatternModel::from_phase_meta(&mobility, &bias).unwrap();
        let mut random = 11u64;
        let mut board = Board::new();
        while !board.is_terminal() {
            let f = Features::of(&board);
            let st = EvalState::from_board(board);
            for (p, &off) in PATTERN_OFFSETS.iter().enumerate() {
                for r in 0..4 {
                    assert_eq!(
                        f.patterns[p * 4 + r] as usize,
                        off + usize::from(st.current_indices()[p * 4 + r])
                    );
                }
            }
            let raw = i32::from(bias[f.phase]) + i32::from(mobility[f.phase][f.mobility]);
            assert_eq!(
                model.evaluate(&board),
                ((raw + raw.signum() * 64) / 128).clamp(-64, 64)
            );
            let moves = board.get_moves();
            board = if moves == 0 {
                board.board_after_pass()
            } else {
                board.board_after_move(crate::test_util::random_move(moves, &mut random))
            };
        }
    }
    #[test]
    fn phase_mobility_and_signed_rounding() {
        let mut mobility = [[0i16; 128]; PHASE_COUNT];
        let mut bias = [0i16; PHASE_COUNT];
        for p in 0..PHASE_COUNT {
            mobility[p][64] = 64;
            bias[p] = p as i16 * 128;
        }
        let model = PatternModel::from_phase_meta(&mobility, &bias).unwrap();
        assert_eq!(model.evaluate(&Board::new()), 1);
        let board = Board::new();
        let bit = board.get_moves() & board.get_moves().wrapping_neg();
        let child = board.after_known_move(bit, board.flip_mask(bit));
        assert_eq!(
            model.evaluate(&child),
            if child.get_moves().count_ones() == child.get_opponent_moves().count_ones() {
                2
            } else {
                1
            }
        );
        let negative =
            PatternModel::from_phase_meta(&[[0; 128]; PHASE_COUNT], &[-64; PHASE_COUNT]).unwrap();
        assert_eq!(negative.evaluate(&Board::new()), -1);
    }
}
