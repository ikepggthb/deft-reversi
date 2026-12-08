//! 14 種類の線形評価パターン（各 4 回転 = 計 56 特徴量）をコンパイル時に定義します。
//! M3（`Direct128PwB6W2_16`）では線形テーブルと同一の 14 パターン（586,116 状態/方向）を NN 入力にも直接使用します。

use crate::board::pos::*;

/// 14 種類の評価パターンの座標並び（回転 0 の向き、先頭が 3 進数の最上位桁）。
pub const PATTERN_COORDS: [&[u8]; N_PATTERNS] = [
    // 0: edge+2X (10)
    &[A1, B1, C1, D1, E1, F1, G1, H1, B2, G2],
    // 1: 2行目＋両角 (10)
    &[A2, B2, C2, D2, E2, F2, G2, H2, A1, H1],
    // 2: 3行目 (8)
    &[A3, B3, C3, D3, E3, F3, G3, H3],
    // 3: 4行目 (8)
    &[A4, B4, C4, D4, E4, F4, G4, H4],
    // 4: 対角8＋2C (10)
    &[H1, G2, F3, E4, D5, C6, B7, A8, G1, H2],
    // 5: 対角7＋2隅 (9)
    &[G1, F2, E3, D4, C5, B6, A7, H1, A8],
    // 6: 対角6＋2C＋X (9)
    &[F1, E2, D3, C4, B5, A6, G1, A7, B2],
    // 7: 対角5＋2X (7)
    &[E1, D2, C3, B4, A5, G2, B7],
    // 8: 角三角 (10)
    &[D1, C2, B3, A4, A1, B1, C1, A2, B2, A3],
    // 9: 辺＋内側4 (10)
    &[A1, C1, D1, E1, F1, H1, C2, D2, E2, F2],
    // 10: 中央の斜めのブロック (10)
    &[A1, B2, F4, E5, F5, D6, E6, F6, G6, F7],
    // 11: 4隅と隣のC・X (10)
    &[A1, H1, A2, H2, B3, G3, B7, G7, A8, H8],
    // 12: cross (10)
    &[A1, B1, A2, B2, C2, B3, C3, D3, C4, D4],
    // 13: anvil (10)
    &[C1, D1, E1, F1, D2, E2, C3, D3, E3, F3],
];

/// 3 のべき乗テーブル（`3^0` .. `3^10`）です。
pub const POW3: [usize; 11] = [1, 3, 9, 27, 81, 243, 729, 2187, 6561, 19683, 59049];

/// 1 パターンあたりの最大マス数です。
pub const MAX_PATTERN_SQUARE: usize = 10;
/// 盤面 90 度回転の数（4 方向）です。
pub const N_ROTATIONS: usize = 4;
/// 評価パターンの種類数（14 種類）です。
pub const N_PATTERNS: usize = 14;

/// NN 入力に使うパターンの種類数です（線形と同じ 14 種類）。
pub const NN_PATTERN_COUNT: usize = 14;
/// NN 入力の特徴量総数です（14 × 4 回転 = 56）。
pub const NN_FEATURE_COUNT: usize = NN_PATTERN_COUNT * N_ROTATIONS;

/// `(線形パターン番号, 3進インデックスの除数, NNテーブルサイズ)` の対応表です。
pub const NN_PATTERN_MAP: [(usize, u16, usize); NN_PATTERN_COUNT] = [
    (0, 1, POW3[10]),
    (1, 1, POW3[10]),
    (2, 1, POW3[8]),
    (3, 1, POW3[8]),
    (4, 1, POW3[10]),
    (5, 1, POW3[9]),
    (6, 1, POW3[9]),
    (7, 1, POW3[7]),
    (8, 1, POW3[10]),
    (9, 1, POW3[10]),
    (10, 1, POW3[10]),
    (11, 1, POW3[10]),
    (12, 1, POW3[10]),
    (13, 1, POW3[10]),
];

/// NN パターンごとのテーブルサイズです。
pub const NN_TABLE_SIZES: [usize; NN_PATTERN_COUNT] = {
    let mut out = [0; NN_PATTERN_COUNT];
    let mut i = 0;
    while i < NN_PATTERN_COUNT {
        out[i] = NN_PATTERN_MAP[i].2;
        i += 1;
    }
    out
};

/// NN パターンごとのフラット埋め込み表オフセットです。
pub const NN_OFFSETS: [usize; NN_PATTERN_COUNT] = {
    let mut out = [0; NN_PATTERN_COUNT];
    let mut off = 0;
    let mut i = 0;
    while i < NN_PATTERN_COUNT {
        out[i] = off;
        off += NN_TABLE_SIZES[i];
        i += 1;
    }
    out
};

/// NN 埋め込み表の総状態数（147,582）です。
pub const TOTAL_NN_WEIGHTS: usize = {
    let mut total = 0;
    let mut i = 0;
    while i < NN_PATTERN_COUNT {
        total += NN_TABLE_SIZES[i];
        i += 1;
    }
    total
};

/// 1 つのパターン種別における 4 回転分のマス座標リストです。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoordToFeature {
    pub n_squares: u8,
    pub feature_coord: [[u8; MAX_PATTERN_SQUARE]; N_ROTATIONS],
}

/// 全 14 パターンの座標定義テーブル（コンパイル時生成）です。
pub const FEATURE_COORD: [CoordToFeature; N_PATTERNS] = build_coord_to_features();

/// 座標リスト定義から全パターンの 4 回転座標テーブルを生成します。
pub const fn build_coord_to_features() -> [CoordToFeature; N_PATTERNS] {
    let mut result = [CoordToFeature::EMPTY; N_PATTERNS];
    let mut pattern_idx = 0;

    while pattern_idx < N_PATTERNS {
        result[pattern_idx] = build_coord_to_feature_coords(PATTERN_COORDS[pattern_idx]);
        pattern_idx += 1;
    }

    result
}

/// 1 つのパターンの座標並びから 4 回転分の座標リストを生成します。
pub const fn build_coord_to_feature_coords(coords: &[u8]) -> CoordToFeature {
    if coords.len() > MAX_PATTERN_SQUARE {
        panic!("pattern contains too many feature squares");
    }
    let mut result = CoordToFeature::EMPTY;
    let mut i = 0;
    while i < coords.len() {
        let coord = coords[i];
        if coord as usize >= N_BOARD_SQUARES {
            panic!("pattern coordinate out of range");
        }
        let mut prev = 0;
        while prev < i {
            if coords[prev] == coord {
                panic!("pattern contains duplicate square");
            }
            prev += 1;
        }
        let mut rotation = 0;
        while rotation < N_ROTATIONS {
            result.feature_coord[rotation][i] = rotate_coord(coord, rotation);
            rotation += 1;
        }
        i += 1;
    }
    result.n_squares = coords.len() as u8;
    result
}

const fn rotate_coord(coord: u8, rotation: usize) -> u8 {
    let file = coord % 8;
    let rank = coord / 8;

    match rotation {
        0 => rank * 8 + file,
        1 => (7 - file) * 8 + rank,
        2 => (7 - rank) * 8 + (7 - file),
        3 => file * 8 + (7 - rank),
        _ => panic!("rotation must be between 0 and 3"),
    }
}

impl CoordToFeature {
    const EMPTY: Self = Self {
        n_squares: 0,
        feature_coord: [[NO_COORD; MAX_PATTERN_SQUARE]; N_ROTATIONS],
    };
}

// -----------------------------------------------------------
pub const MAX_SQUARE_FEATURES: usize = 17;
pub const N_BOARD_SQUARES: usize = 64;

/// 1 つのマスが影響を与える特徴量と、その 3 進重み（`3^k`）の組です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SquareFeature {
    pub feature_idx: u8,
    pub base3_weight: u16,
}

/// 1 つのマスが属するすべての特徴量リスト（差分パターン更新用）です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SquareFeatures {
    pub len: u8,
    pub features: [SquareFeature; MAX_SQUARE_FEATURES],
}

impl SquareFeatures {
    /// コンパイル時テーブル構築用の空の初期値です。
    pub const EMPTY: Self = Self {
        len: 0,
        features: [SquareFeature::EMPTY; MAX_SQUARE_FEATURES],
    };

    /// 特徴量エントリを 1 つ追加するコンパイル時（const）ビルダーです。
    pub const fn push(mut self, feature: SquareFeature) -> Self {
        self.features[self.len as usize] = feature;
        self.len += 1;
        self
    }
}

impl SquareFeature {
    /// コンパイル時テーブル構築用の空の初期値です。
    pub const EMPTY: Self = Self {
        feature_idx: 0,
        base3_weight: 0,
    };
}

/// `pattern_idx` ごとの 3 進テーブルサイズ（`3^{n_squares}`）です。
pub const PATTERN_TABLE_SIZES: [usize; N_PATTERNS] = build_pattern_table_sizes();
/// `pattern_idx` ごとのフラット重み配列オフセットです。
pub const PATTERN_OFFSETS: [usize; N_PATTERNS] = {
    let mut out = [0; N_PATTERNS];
    let mut off = 0;
    let mut i = 0;
    while i < N_PATTERNS {
        out[i] = off;
        off += PATTERN_TABLE_SIZES[i];
        i += 1;
    }
    out
};
/// 1 フェーズあたりの全パターン重みの総数です。
pub const TOTAL_PATTERN_WEIGHTS: usize = build_total_pattern_weights();

/// 各マス（0..64）がどの特徴量・3 進桁に対応するかをコンパイル時に展開した表です。
pub const SQUARE_TO_FEATURES: [SquareFeatures; N_BOARD_SQUARES] = build_square_to_features();

const fn build_pattern_table_sizes() -> [usize; N_PATTERNS] {
    let mut table = [0usize; N_PATTERNS];
    let mut i = 0;

    while i < N_PATTERNS {
        table[i] = POW3[FEATURE_COORD[i].n_squares as usize];
        i += 1;
    }

    table
}

const fn build_total_pattern_weights() -> usize {
    let mut total = 0;
    let mut i = 0;

    while i < N_PATTERNS {
        total += PATTERN_TABLE_SIZES[i];
        i += 1;
    }

    total
}

// 差分更新用に `SQUARE_TO_FEATURES` をコンパイル時に構築します。
const fn build_square_to_features() -> [SquareFeatures; N_BOARD_SQUARES] {
    let mut table = [SquareFeatures::EMPTY; N_BOARD_SQUARES];
    let mut pattern_idx = 0;

    while pattern_idx < N_PATTERNS {
        let pattern = &FEATURE_COORD[pattern_idx];
        let mut rotation = 0;

        while rotation < N_ROTATIONS {
            let feature_idx = (pattern_idx * N_ROTATIONS + rotation) as u8;
            let mut pattern_square_idx = 0;

            while pattern_square_idx < pattern.n_squares {
                let square = pattern.feature_coord[rotation][pattern_square_idx as usize] as usize;
                let base3_weight =
                    POW3[pattern.n_squares as usize - 1 - pattern_square_idx as usize] as u16;
                table[square] = table[square].push(SquareFeature {
                    feature_idx,
                    base3_weight,
                });
                pattern_square_idx += 1;
            }

            rotation += 1;
        }

        pattern_idx += 1;
    }

    table
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_all_patterns_with_the_expected_number_of_squares() {
        let expected = [10, 10, 8, 8, 10, 9, 9, 7, 10, 10, 10, 10, 10, 10];
        for (pattern, expected) in FEATURE_COORD.iter().zip(expected) {
            assert_eq!(pattern.n_squares, expected);
        }
        assert_eq!(TOTAL_PATTERN_WEIGHTS, 586_116);
        assert_eq!(TOTAL_NN_WEIGHTS, 586_116);
    }

    #[test]
    fn nn_division_mapping_matches_linear_table_sizes() {
        for &(lin_p, div, nn_size) in &NN_PATTERN_MAP {
            assert_eq!(PATTERN_TABLE_SIZES[lin_p], nn_size * usize::from(div));
        }
    }

    #[test]
    fn unused_coordinate_slots_contain_the_sentinel() {
        for pattern in FEATURE_COORD {
            for rotation in pattern.feature_coord {
                for &coord in &rotation[..pattern.n_squares as usize] {
                    assert!(coord < N_BOARD_SQUARES as u8);
                }
                for &coord in &rotation[pattern.n_squares as usize..] {
                    assert_eq!(coord, NO_COORD);
                }
            }
        }
    }
}
