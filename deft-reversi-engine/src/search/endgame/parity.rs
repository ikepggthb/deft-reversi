//! 盤面を 4 象限（4×4 の 4 領域）に分割したパリティ計算と、
//! 終盤用の事前ソート済み空きマス集合（[`Empties`]）を提供するモジュールです。
//!
//! 終盤では、空きマスが奇数個残っている領域に先に打つと、自分がその領域の最後の手（手止まり）を取りやすくなります。
//! また空きマスを戦略的に有力な順（隅→辺→中央→X/B）のビット位置で保持しておくことで、
//! 空き 4 マス以下でも追加のマス価値ソートなしに良い順序で探索できます。
use crate::Board;

/// 盤面の 4 象限（ビットボード上の 4×4 領域）を表すマスク配列です。
pub(in crate::search) const QUADRANT_MASKS: [u64; 4] = [
    0x000000000f0f0f0f,
    0x00000000f0f0f0f0,
    0x0f0f0f0f00000000,
    0xf0f0f0f000000000,
];

/// 終盤探索で有望な順（隅 → C/辺 → 中央 → X/B）に並べた全 64 マスのインデックス列です。
#[rustfmt::skip]
const PRESORTED: [u8; 64] = [
     0,  7, 56, 63,
     2,  5, 16, 23,
    40, 47, 58, 61,
    18, 21, 42, 45,
     3,  4, 24, 31,
    32, 39, 59, 60,
    19, 20, 26, 29,
    34, 37, 43, 44,
    11, 12,
    25, 30, 33, 38,
    51, 52, 10, 13,
    17, 22, 41, 46,
    50, 53,
     1,  6,  8, 15,
    48, 55, 57, 62,
     9, 14, 49, 54,
    27, 28, 35, 36,
];

/// 各マス（0..64）が [`PRESORTED`] の何番目に現れるかを引くテーブルです。
const PRESORTED_INDEX: [u8; 64] = {
    let mut index = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        index[PRESORTED[i] as usize] = i as u8;
        i += 1;
    }
    index
};

/// 戦略順（[`PRESORTED`]）のビット位置で空きマス集合を保持する軽量な値型です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::search) struct Empties {
    presorted: u64,
    count: u8,
}

impl Empties {
    /// 空きマスビットマスクから [`Empties`] を構築します。
    #[inline(always)]
    pub(in crate::search) fn from_mask(mut empty: u64) -> Self {
        let count = empty.count_ones() as u8;
        let mut presorted = 0u64;
        while empty != 0 {
            let sq = empty.trailing_zeros() as usize;
            empty &= empty - 1;
            // SAFETY: `sq < 64` が常に成り立ちます。
            let idx = unsafe { *PRESORTED_INDEX.get_unchecked(sq) };
            presorted |= 1u64 << idx;
        }
        Self { presorted, count }
    }

    #[inline(always)]
    pub(in crate::search) fn count(self) -> u8 {
        self.count
    }

    #[cfg(not(feature = "endgame-pattern-ordering"))]
    #[inline(always)]
    pub(super) fn presorted(self) -> u64 {
        self.presorted
    }

    /// マス `sq`（0..63）を空きマス集合から取り除いた新しい [`Empties`] を返します。
    #[inline(always)]
    pub(in crate::search) fn without(self, sq: usize) -> Self {
        debug_assert!(sq < 64);
        // SAFETY: `sq < 64` です。
        let idx = unsafe { *PRESORTED_INDEX.get_unchecked(sq) };
        let bit = 1u64 << idx;
        debug_assert!(self.presorted & bit != 0);
        Self {
            presorted: self.presorted ^ bit,
            count: self.count - 1,
        }
    }
}

/// 事前ソート済み空きマスビット集合からマス `sq`（0..63）を取り除きます。
#[inline(always)]
pub(super) fn without_presorted(presorted: u64, sq: usize) -> u64 {
    debug_assert!(sq < 64);
    // SAFETY: `sq < 64` です。
    let idx = unsafe { *PRESORTED_INDEX.get_unchecked(sq) };
    let bit = 1u64 << idx;
    debug_assert!(presorted & bit != 0);
    presorted ^ bit
}

/// 事前ソート済み空きマスビット集合から先頭 4 マスをパリティ整列して取り出します（空き 4 マス用）。
#[inline(always)]
pub(super) fn sort_last4_presorted(presorted: u64, odd: u64) -> (usize, usize, usize, usize) {
    debug_assert!(presorted.count_ones() >= 4);
    let mut p = presorted;
    // SAFETY: `p` の立っているビット位置は 0..64 の範囲内です。
    let (sq1, sq2, sq3, sq4) = unsafe {
        let sq1 = *PRESORTED.get_unchecked(p.trailing_zeros() as usize) as usize;
        p &= p - 1;
        let sq2 = *PRESORTED.get_unchecked(p.trailing_zeros() as usize) as usize;
        p &= p - 1;
        let sq3 = *PRESORTED.get_unchecked(p.trailing_zeros() as usize) as usize;
        p &= p - 1;
        let sq4 = *PRESORTED.get_unchecked(p.trailing_zeros() as usize) as usize;
        (sq1, sq2, sq3, sq4)
    };
    if odd == 0 {
        return (sq1, sq2, sq3, sq4);
    }
    let has = |sq: usize| odd & (1u64 << sq) != 0;
    if !has(sq1) {
        if has(sq2) {
            if has(sq3) {
                (sq2, sq3, sq1, sq4)
            } else {
                (sq2, sq4, sq1, sq3)
            }
        } else if has(sq3) {
            (sq3, sq4, sq1, sq2)
        } else {
            (sq1, sq2, sq3, sq4)
        }
    } else if !has(sq2) {
        if has(sq3) {
            (sq1, sq3, sq2, sq4)
        } else {
            (sq1, sq4, sq2, sq3)
        }
    } else {
        (sq1, sq2, sq3, sq4)
    }
}

/// 残り 4 空きマスを、奇数空き象限のマスが先頭に来るように（かつ象限内では事前ソート順を保って）並べ替えます。
#[inline(always)]
pub(super) fn sort_last4(empties: Empties, odd: u64) -> (usize, usize, usize, usize) {
    debug_assert!(empties.count >= 4);
    sort_last4_presorted(empties.presorted, odd)
}

/// 空きマスビットマスク `empty` から、奇数個の空きマスを含む象限すべてのビットを立てたマスクを高速に計算します。
#[inline(always)]
pub(in crate::search) fn odd_quadrants(empty: u64) -> u64 {
    const QUADRANT_ORIGINS: u64 = 0x0000_0011_0000_0011;
    const QUADRANT_A1_D4: u64 = 0x0000_0000_0f0f_0f0f;
    let rank_pair = empty ^ (empty >> 8);
    let file_parity = rank_pair ^ (rank_pair >> 16);
    let file_pair = file_parity ^ (file_parity >> 2);
    let quad_parity = file_pair ^ (file_pair >> 1);
    (quad_parity & QUADRANT_ORIGINS).wrapping_mul(QUADRANT_A1_D4)
}

/// マス `sq`（0..63）が属する 4×4 象限のビットマスクを返します。
#[inline(always)]
pub(super) fn quadrant_mask(sq: usize) -> u64 {
    0x0000_0000_0f0f_0f0f_u64 << (sq & 0x24)
}

/// 奇数個の空きマスを含む象限のマスだけが立ったビットマスクを返します。
#[inline(always)]
pub(in crate::search) fn odd_regions(board: Board) -> u64 {
    odd_quadrants(!(board.player_bits() | board.opponent_bits()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn odd_quadrants_matches_popcount_per_quadrant() {
        let mut random = 0x1234_5678_9abc_def0u64;
        for _ in 0..512 {
            crate::test_util::xorshift(&mut random);
            let expected = QUADRANT_MASKS
                .into_iter()
                .filter(|&m| (random & m).count_ones() & 1 == 1)
                .fold(0, |acc, m| acc | m);
            assert_eq!(odd_quadrants(random), expected);
        }
        for sq in 0..64 {
            assert_eq!(odd_quadrants(1u64 << sq), quadrant_mask(sq));
        }
    }

    #[test]
    fn presorted_contains_every_square_once() {
        let mut seen = [false; 64];
        for &sq in &PRESORTED {
            assert!(!seen[sq as usize]);
            seen[sq as usize] = true;
        }
    }
}
