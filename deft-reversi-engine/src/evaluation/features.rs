//! 盤面から線形・NN パターン特徴量および鏡像対応表を抽出するモジュールです。

use super::pattern::definition::{FEATURE_COORD, NN_PATTERN_MAP, POW3};
use super::{
    FEATURE_COUNT, NN_FEATURE_COUNT, NN_OFFSETS, NN_PATTERN_COUNT, NN_TABLE_SIZES, PATTERN_COUNT,
    PATTERN_OFFSETS, PATTERN_TABLE_SIZES, PATTERN_WEIGHT_COUNT,
};
use crate::Board;

/// 1 回の評価で参照する線形特徴量（学習・チューニング用）です。
///
/// 補助ニューラルネットを持たないモデルでは、フェーズ `phase` の `bias + Σ patterns[i] + mobility[mobility]` を
/// 128 で割って四捨五入した値が [`PatternModel::evaluate`] の評価値になります（重みが 1/128 石単位で学習されているためです）。
/// 補助ニューラルネットを持つモデルでは、128 で割る前にその出力を加算します。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Features {
    /// 0..60 のフェーズ番号（`60 - 空きマス数`、満盤時は 59）です。
    pub phase: usize,
    /// このフェーズにおける `PATTERN_WEIGHT_COUNT` 個のパターン重み配列へのインデックス列です。
    pub patterns: [u32; FEATURE_COUNT],
    /// このフェーズにおける `MOBILITY_WEIGHT_COUNT` 個のモビリティ重み配列へのインデックスです。
    pub mobility: usize,
}
impl Features {
    /// 指定盤面から線形特徴量インデックスを抽出します。
    pub fn of(board: &Board) -> Self {
        // 学習トレーナーが全学習サンプルに対して高速に呼び出せるよう、
        // `EvalState::from_board` の `current` 側と同じ計算を相手視点なし・分岐なしで行います。
        let (player, opponent) = (board.player_bits(), board.opponent_bits());
        let mut patterns = [0; FEATURE_COUNT];
        let mut offset = 0;
        for (p, (pattern, size)) in FEATURE_COORD.iter().zip(PATTERN_TABLE_SIZES).enumerate() {
            for r in 0..4 {
                let mut index = 0u32;
                for &sq in &pattern.feature_coord[r][..pattern.n_squares as usize] {
                    let digit = 2 * (player >> sq & 1) + (opponent >> sq & 1);
                    index = index * 3 + digit as u32;
                }
                patterns[p * 4 + r] = offset as u32 + index;
            }
            offset += size;
        }
        Self {
            phase: phase_of(board),
            patterns,
            mobility: mobility_index(board.get_moves(), board),
        }
    }

    /// 14 種の線形パターン特徴量から 14 種（56 特徴量）の NN 埋め込みインデックスを切り出します。
    #[inline]
    pub fn nn_patterns(&self) -> [u32; NN_FEATURE_COUNT] {
        let mut out = [0u32; NN_FEATURE_COUNT];
        for (k, &(lin_p, div, _)) in NN_PATTERN_MAP.iter().enumerate() {
            let lin_off = PATTERN_OFFSETS[lin_p] as u32;
            let nn_off = NN_OFFSETS[k] as u32;
            let div = u32::from(div);
            for r in 0..4 {
                let raw = self.patterns[lin_p * 4 + r] - lin_off;
                out[k * 4 + r] = nn_off + raw / div;
            }
        }
        out
    }
}

/// 空きマス数から 0..60 のフェーズインデックスを返します。
pub(super) fn phase_of(board: &Board) -> usize {
    usize::from(60u8.saturating_sub(board.empty_count())).min(59)
}
/// 合法手数差から 0..128 のモビリティ重みインデックスを返します。
pub(super) fn mobility_index(moves: u64, board: &Board) -> usize {
    64 + moves.count_ones() as usize - board.get_opponent_moves().count_ones() as usize
}

/// 盤面全体入力の個数（自合法手数・相手合法手数・手番側石数の 3 つ）です。
pub const PEN_GLOBALS: usize = 3;

/// `board` に対する盤面全体入力（0..=127）を `[自合法手数, 相手合法手数, 手番側石数]` 順で返します。
pub fn global_inputs(board: &Board) -> [u8; PEN_GLOBALS] {
    let my_moves = board.get_moves().count_ones();
    let opp_moves = board.get_opponent_moves().count_ones();
    [
        (my_moves * 4).min(127) as u8,
        (opp_moves * 4).min(127) as u8,
        (board.player_bits().count_ones() * 2).min(127) as u8,
    ]
}

/// [`Features`] が索引付けする順で各パターンテーブルのサイズを返します。
pub fn pattern_table_sizes() -> [usize; PATTERN_COUNT] {
    PATTERN_TABLE_SIZES
}

/// NN 埋め込み表（14 パターン）の各テーブルサイズを返します。
pub fn nn_table_sizes() -> [usize; NN_PATTERN_COUNT] {
    NN_TABLE_SIZES
}

/// 各パターン重みインデックスに対して、左右反転（鏡像）盤面に対応する重みインデックスを返します。
///
/// 1 つのパターンの 4 回転は同じテーブルを共有するため、回転に対する対称性は構造上保証されます。
/// さらにすべての重みが自身の鏡像先重みと等しければ、左右反転に対する対称性も成り立ちます。
/// どの鏡像変換も自身の回転に一致しないパターン（長対角線など）は自分自身に写像されます。
pub fn mirror_weights() -> Vec<u32> {
    let mut mirror: Vec<u32> = (0..PATTERN_WEIGHT_COUNT as u32).collect();
    let flip = |c: u8| c / 8 * 8 + (7 - c % 8);
    let mut offset = 0;
    for (pattern, size) in FEATURE_COORD.iter().zip(PATTERN_TABLE_SIZES) {
        let n = usize::from(pattern.n_squares);
        let coords = |r: usize| &pattern.feature_coord[r][..n];
        // `to[i]` は、向き `k` のマス `i` が左右反転後に向き `r` のどの位置へ移るかを表します。
        // すなわち、向き `r` は向き `k` が読むマスの鏡像を読みます。
        let to = (0..4)
            .flat_map(|k| (0..4).map(move |r| (k, r)))
            .find_map(|(k, r)| {
                coords(k)
                    .iter()
                    .map(|&c| coords(r).iter().position(|&d| d == flip(c)))
                    .collect::<Option<Vec<usize>>>()
            });
        if let Some(to) = to {
            for state in 0..size {
                let mut image = 0;
                let mut rest = state;
                for i in (0..n).rev() {
                    image += rest % 3 * POW3[n - 1 - to[i]];
                    rest /= 3;
                }
                mirror[offset + state] = (offset + image) as u32;
            }
        }
        offset += size;
    }
    mirror
}
