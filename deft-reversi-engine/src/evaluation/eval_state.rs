//! 探索中に 1 手ごとに 3 進パターン特徴量を差分更新する [`EvalState`] です。

use super::pattern::definition::{FEATURE_COORD, SQUARE_TO_FEATURES};
use crate::Board;

/// ベクトル加算で一括差分更新できるよう、56 レーンを 64 に切り上げたレーン数です。
pub(super) const LANES: usize = 64;

#[repr(align(32))]
struct Align32<T>(T);

/// `SQUARE_DELTA.0[sq][f]` はマス `sq` が特徴量 `f` に持つ 3 進重みです（無関係な場合は 0）。
static SQUARE_DELTA: Align32<[[u16; LANES]; 64]> = Align32({
    let mut table = [[0u16; LANES]; 64];
    let mut sq = 0;
    while sq < 64 {
        let features = &SQUARE_TO_FEATURES[sq];
        let mut i = 0;
        while i < features.len as usize {
            let feature = features.features[i];
            table[sq][feature.feature_idx as usize] = feature.base3_weight;
            i += 1;
        }
        sq += 1;
    }
    table
});

/// 差分評価用の 3 進パターンインデックスを保持する状態です。
///
/// 1 手進めるたびに 56 個の特徴量を盤面全体から計算し直すと重いため、変化したマス分だけ加減算します。
/// さらに手番側視点（`current`）と相手側視点（`swapped`）の両方をあらかじめ保持しておくことで、
/// 手番交代時に 3 進数の各桁（1 ↔ 2）を反転させる手間をなくしています。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(align(32))]
pub(crate) struct EvalState {
    pub(super) current: [u16; LANES],
    pub(super) swapped: [u16; LANES],
}
impl EvalState {
    /// 盤面全体から 56 特徴量（両視点分）の 3 進インデックスを初期化します。
    pub(crate) fn from_board(board: Board) -> Self {
        let mut state = Self {
            current: [0; LANES],
            swapped: [0; LANES],
        };
        for (p, pattern) in FEATURE_COORD.iter().enumerate() {
            for r in 0..4 {
                for &sq in &pattern.feature_coord[r][..pattern.n_squares as usize] {
                    let bit = 1u64 << sq;
                    let digit = if board.player_bits() & bit != 0 {
                        2
                    } else if board.opponent_bits() & bit != 0 {
                        1
                    } else {
                        0
                    };
                    state.current[p * 4 + r] = state.current[p * 4 + r] * 3 + digit;
                    state.swapped[p * 4 + r] =
                        state.swapped[p * 4 + r] * 3 + if digit == 0 { 0 } else { 3 - digit };
                }
            }
        }
        state
    }
    /// パス時に手番側と相手側の視点を入れ替えます。
    pub(crate) fn passed(&self) -> Self {
        Self {
            current: self.swapped,
            swapped: self.current,
        }
    }
    /// 現在の手番側視点のパターンインデックス配列を返します。
    #[inline(always)]
    pub(crate) fn current_indices(&self) -> &[u16; LANES] {
        &self.current
    }
    /// 着手（`bit` に石を置き、`flips` を裏返す）後の子局面について、手番側視点（`current`）のみを計算します。
    /// 1 手先の静的評価だけを行うムーブオーダリングで、相手視点（`swapped`）の更新とコピーを省きます。
    #[inline]
    pub(crate) fn played_current(&self, bit: u64, flips: u64) -> [u16; LANES] {
        Self::played_current_from_swapped(&self.swapped, bit, flips)
    }

    /// 相手視点インデックス配列 `swapped` から着手後の子局面の手番側視点（`current`）を計算します。
    #[inline]
    pub(crate) fn played_current_from_swapped(
        swapped: &[u16; LANES],
        bit: u64,
        mut flips: u64,
    ) -> [u16; LANES] {
        debug_assert!(
            bit != 0,
            "played_current_from_swapped requires non-zero bit"
        );
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            use std::arch::x86_64::*;
            const {
                assert!(LANES == 64);
            }
            // SAFETY: `swapped` と `SQUARE_DELTA` は 64 × u16 = 128 バイト = 4 × 32 バイトです。
            unsafe {
                let sw = swapped.as_ptr() as *const __m256i;
                let pl = SQUARE_DELTA
                    .0
                    .get_unchecked(bit.trailing_zeros() as usize)
                    .as_ptr() as *const __m256i;
                let mut c0 = _mm256_add_epi16(_mm256_loadu_si256(sw), _mm256_load_si256(pl));
                let mut c1 =
                    _mm256_add_epi16(_mm256_loadu_si256(sw.add(1)), _mm256_load_si256(pl.add(1)));
                let mut c2 =
                    _mm256_add_epi16(_mm256_loadu_si256(sw.add(2)), _mm256_load_si256(pl.add(2)));
                let mut c3 =
                    _mm256_add_epi16(_mm256_loadu_si256(sw.add(3)), _mm256_load_si256(pl.add(3)));
                while flips != 0 {
                    let sq = flips.trailing_zeros() as usize;
                    flips &= flips - 1;
                    let d = SQUARE_DELTA.0.get_unchecked(sq).as_ptr() as *const __m256i;
                    c0 = _mm256_sub_epi16(c0, _mm256_load_si256(d));
                    c1 = _mm256_sub_epi16(c1, _mm256_load_si256(d.add(1)));
                    c2 = _mm256_sub_epi16(c2, _mm256_load_si256(d.add(2)));
                    c3 = _mm256_sub_epi16(c3, _mm256_load_si256(d.add(3)));
                }
                let mut out = std::mem::MaybeUninit::<[u16; LANES]>::uninit();
                let dst = out.as_mut_ptr() as *mut __m256i;
                _mm256_storeu_si256(dst, c0);
                _mm256_storeu_si256(dst.add(1), c1);
                _mm256_storeu_si256(dst.add(2), c2);
                _mm256_storeu_si256(dst.add(3), c3);
                out.assume_init()
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            let mut indices = *swapped;
            for (index, d) in indices
                .iter_mut()
                .zip(&SQUARE_DELTA.0[bit.trailing_zeros() as usize])
            {
                *index = index.wrapping_add(*d);
            }
            while flips != 0 {
                let delta = &SQUARE_DELTA.0[flips.trailing_zeros() as usize];
                flips &= flips - 1;
                for (index, d) in indices.iter_mut().zip(delta) {
                    *index = index.wrapping_sub(*d);
                }
            }
            indices
        }
    }

    /// 着手（`bit` に石を置き、`flips` を裏返す）後の子局面について、相手視点（`swapped`）のみを計算します。
    /// 1 手先オーダリング（`evaluate_depth1_raw`）が孫局面を `played_current_from_swapped` で評価する際、
    /// 不要な `current` 側の計算と 128 バイト書き込みを省きます。
    #[inline]
    pub(crate) fn played_swapped(&self, bit: u64, mut flips: u64) -> [u16; LANES] {
        debug_assert!(bit != 0, "played_swapped requires non-zero bit");
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            use std::arch::x86_64::*;
            const {
                assert!(LANES == 64);
            }
            // SAFETY: `EvalState` と `SQUARE_DELTA` は 32 バイト境界へアラインされており、64 × u16 = 4 × __m256i です。
            unsafe {
                let pl = SQUARE_DELTA
                    .0
                    .get_unchecked(bit.trailing_zeros() as usize)
                    .as_ptr() as *const __m256i;
                let cur = self.current.as_ptr() as *const __m256i;
                let p0 = _mm256_load_si256(pl);
                let p1 = _mm256_load_si256(pl.add(1));
                let p2 = _mm256_load_si256(pl.add(2));
                let p3 = _mm256_load_si256(pl.add(3));
                let mut s0 = _mm256_add_epi16(_mm256_load_si256(cur), _mm256_add_epi16(p0, p0));
                let mut s1 =
                    _mm256_add_epi16(_mm256_load_si256(cur.add(1)), _mm256_add_epi16(p1, p1));
                let mut s2 =
                    _mm256_add_epi16(_mm256_load_si256(cur.add(2)), _mm256_add_epi16(p2, p2));
                let mut s3 =
                    _mm256_add_epi16(_mm256_load_si256(cur.add(3)), _mm256_add_epi16(p3, p3));
                while flips != 0 {
                    let sq = flips.trailing_zeros() as usize;
                    flips &= flips - 1;
                    let d = SQUARE_DELTA.0.get_unchecked(sq).as_ptr() as *const __m256i;
                    s0 = _mm256_add_epi16(s0, _mm256_load_si256(d));
                    s1 = _mm256_add_epi16(s1, _mm256_load_si256(d.add(1)));
                    s2 = _mm256_add_epi16(s2, _mm256_load_si256(d.add(2)));
                    s3 = _mm256_add_epi16(s3, _mm256_load_si256(d.add(3)));
                }
                let mut out = std::mem::MaybeUninit::<[u16; LANES]>::uninit();
                let dst = out.as_mut_ptr() as *mut __m256i;
                _mm256_storeu_si256(dst, s0);
                _mm256_storeu_si256(dst.add(1), s1);
                _mm256_storeu_si256(dst.add(2), s2);
                _mm256_storeu_si256(dst.add(3), s3);
                out.assume_init()
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            let mut indices = self.current;
            for (index, d) in indices
                .iter_mut()
                .zip(&SQUARE_DELTA.0[bit.trailing_zeros() as usize])
            {
                *index = index.wrapping_add(d.wrapping_mul(2));
            }
            while flips != 0 {
                let delta = &SQUARE_DELTA.0[flips.trailing_zeros() as usize];
                flips &= flips - 1;
                for (index, d) in indices.iter_mut().zip(delta) {
                    *index = index.wrapping_add(*d);
                }
            }
            indices
        }
    }
    /// 着手（`bit` に石を置き、`flips` を裏返す）後の差分インデックスを計算します。
    ///
    /// 着手マスは手番側で 0→2（相手視点で 0→1）、裏返ったマスは手番側で 1→2（相手視点で 2→1）へ
    /// 変化するため、それに対応する 3 進重みを加減算したうえで両視点を入れ替えます。
    #[inline]
    pub(crate) fn played(&self, bit: u64, mut flips: u64) -> Self {
        debug_assert!(bit != 0, "played requires non-zero bit");
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            use std::arch::x86_64::*;
            const {
                assert!(LANES == 64);
            }
            // SAFETY: `EvalState` と `SQUARE_DELTA` は 32 バイト境界へアラインされており、64 × u16 = 4 × __m256i です。
            unsafe {
                let mut f0 = _mm256_setzero_si256();
                let mut f1 = _mm256_setzero_si256();
                let mut f2 = _mm256_setzero_si256();
                let mut f3 = _mm256_setzero_si256();
                while flips != 0 {
                    let sq = flips.trailing_zeros() as usize;
                    flips &= flips - 1;
                    let d = SQUARE_DELTA.0.get_unchecked(sq).as_ptr() as *const __m256i;
                    f0 = _mm256_add_epi16(f0, _mm256_load_si256(d));
                    f1 = _mm256_add_epi16(f1, _mm256_load_si256(d.add(1)));
                    f2 = _mm256_add_epi16(f2, _mm256_load_si256(d.add(2)));
                    f3 = _mm256_add_epi16(f3, _mm256_load_si256(d.add(3)));
                }
                let pl = SQUARE_DELTA
                    .0
                    .get_unchecked(bit.trailing_zeros() as usize)
                    .as_ptr() as *const __m256i;
                let p0 = _mm256_load_si256(pl);
                let p1 = _mm256_load_si256(pl.add(1));
                let p2 = _mm256_load_si256(pl.add(2));
                let p3 = _mm256_load_si256(pl.add(3));

                let cur = self.current.as_ptr() as *const __m256i;
                let sw = self.swapped.as_ptr() as *const __m256i;

                let nc0 = _mm256_sub_epi16(_mm256_add_epi16(_mm256_load_si256(sw), p0), f0);
                let nc1 = _mm256_sub_epi16(_mm256_add_epi16(_mm256_load_si256(sw.add(1)), p1), f1);
                let nc2 = _mm256_sub_epi16(_mm256_add_epi16(_mm256_load_si256(sw.add(2)), p2), f2);
                let nc3 = _mm256_sub_epi16(_mm256_add_epi16(_mm256_load_si256(sw.add(3)), p3), f3);

                let ns0 = _mm256_add_epi16(
                    _mm256_add_epi16(_mm256_load_si256(cur), _mm256_add_epi16(p0, p0)),
                    f0,
                );
                let ns1 = _mm256_add_epi16(
                    _mm256_add_epi16(_mm256_load_si256(cur.add(1)), _mm256_add_epi16(p1, p1)),
                    f1,
                );
                let ns2 = _mm256_add_epi16(
                    _mm256_add_epi16(_mm256_load_si256(cur.add(2)), _mm256_add_epi16(p2, p2)),
                    f2,
                );
                let ns3 = _mm256_add_epi16(
                    _mm256_add_epi16(_mm256_load_si256(cur.add(3)), _mm256_add_epi16(p3, p3)),
                    f3,
                );

                let mut out = std::mem::MaybeUninit::<Self>::uninit();
                let ptr = out.as_mut_ptr();
                let dst_c = std::ptr::addr_of_mut!((*ptr).current) as *mut __m256i;
                let dst_s = std::ptr::addr_of_mut!((*ptr).swapped) as *mut __m256i;
                _mm256_store_si256(dst_c, nc0);
                _mm256_store_si256(dst_c.add(1), nc1);
                _mm256_store_si256(dst_c.add(2), nc2);
                _mm256_store_si256(dst_c.add(3), nc3);
                _mm256_store_si256(dst_s, ns0);
                _mm256_store_si256(dst_s.add(1), ns1);
                _mm256_store_si256(dst_s.add(2), ns2);
                _mm256_store_si256(dst_s.add(3), ns3);
                out.assume_init()
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            let mut flipped = [0u16; LANES];
            while flips != 0 {
                let delta = &SQUARE_DELTA.0[flips.trailing_zeros() as usize];
                flips &= flips - 1;
                for (sum, d) in flipped.iter_mut().zip(delta) {
                    *sum = sum.wrapping_add(*d);
                }
            }
            let placed = &SQUARE_DELTA.0[bit.trailing_zeros() as usize];
            let mut next = *self;
            for i in 0..LANES {
                next.current[i] = self.swapped[i]
                    .wrapping_add(placed[i])
                    .wrapping_sub(flipped[i]);
                next.swapped[i] = self.current[i]
                    .wrapping_add(placed[i].wrapping_mul(2))
                    .wrapping_add(flipped[i]);
            }
            next
        }
    }
}
