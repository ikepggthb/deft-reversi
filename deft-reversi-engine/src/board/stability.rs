//! 安定石（確定石：今後ゲーム終了まで絶対に裏返らない石）を判定するモジュールです。
//!
//! 辺テーブルから得られる辺上の確定石と、4 軸（横・縦・斜め 2 方向）がすべて埋まったライン上の石を起点として、
//! 隣接する確定石から内側へ確定石を広げていく（不動点伝播）ことで、確定石の個数を求めます。
//! さらに通常判定でカットオフにわずかに届かない局面では、空きが 1 マスだけのライン解析（AVX2 / スカラー）で
//! 追加の確定石を検出して上界枝刈りの精度を高めます。
//!
//! ## 出典
//!
//! - 確定石の基本伝播と `THRESHOLD` 表は、[Edax](https://github.com/abulmo/edax-reversi)（Richard Delorme・奥原俊彦、GPL-3.0）の `board.c`・`search.c` に基づきます。
//! - 相手石余裕マージン（`STABILITY_CUTOFF_DISC_MARGIN`）と、空き 1 マスラインの確定石精査（AVX2 / スカラー）は、
//!   [Neural Reversi](https://github.com/natsutteatsuiyone/neural-reversi)（GPL-3.0-or-later）の `stability.rs` に基づいています。
use crate::Board;
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
use std::arch::x86_64::__m256i;

const CENTRAL_MASK: u64 = 0x007e_7e7e_7e7e_7e00;
const FILE_A: u64 = 0x0101_0101_0101_0101;
const FILE_H: u64 = 0x8080_8080_8080_8080;
const FILES_AB: u64 = 0x0303_0303_0303_0303;
const FILES_GH: u64 = 0xc0c0_c0c0_c0c0_c0c0;
const FILES_AD: u64 = 0x0f0f_0f0f_0f0f_0f0f;
const FILES_EH: u64 = 0xf0f0_f0f0_f0f0_f0f0;

/// 相手石数が厳密な理論下限を少なくともこの石数分上回っているときだけ確定石計算を行います。
/// 確定石は相手石全体の部分集合であり、余裕が薄い局面では枝刈りできる確率が低いため事前除外します。
const STABILITY_CUTOFF_DISC_MARGIN: i32 = 8;

/// 通常の確定石判定でカットに届かなかったとき、空き 1 マスライン精査を追加実行する最大不足石数です。
const SINGLE_EMPTY_MAX_SHORTFALL: i32 = 4;

/// Null-Window Search 向けの高速な確定石上界枝刈り判定です。
#[inline(always)]
pub(crate) fn null_window_upper(board: Board, alpha: i32) -> Option<i32> {
    null_window_upper_with_empties(board, board.empty_count(), alpha)
}

/// 空きマス数 `empties` が既知（または定数）な場合の高速な確定石上界枝刈り判定です。
///
/// 空き 4〜7 マスは呼出回数が非常に多く 1 回のカットで省ける部分木も小さいため、
/// `alpha` 閾値（6〜12）で低確率な確定石計算を抑えて NPS を維持します。
/// 一方、空き 8〜47 マスでは 1 回のカットで省ける部分木が大きいため閾値を下限の `6` まで下げ、
/// `alpha >= 6` かつ相手石数マージン（`2 * opponent_count >= 64 - alpha + 2 * margin`）を満たす局面で判定します
/// （空き 48 マス以上は確定石が成立しにくいため `99` で事実上無効化します）。
#[inline(always)]
pub(crate) fn null_window_upper_with_empties(board: Board, empties: u8, alpha: i32) -> Option<i32> {
    // 値域は 6..=99 のため `i8`（64 バイト＝1 キャッシュライン）に収め、L1 データキャッシュ専有を抑えます。
    #[rustfmt::skip]
    const THRESHOLD: [i8; 64] = [
        99, 99, 99, 99,  6,  8, 10, 12,
         6,  6,  6,  6,  6,  6,  6,  6,
         6,  6,  6,  6,  6,  6,  6,  6,
         6,  6,  6,  6,  6,  6,  6,  6,
         6,  6,  6,  6,  6,  6,  6,  6,
         6,  6,  6,  6,  6,  6,  6,  6,
        99, 99, 99, 99, 99, 99, 99, 99,
        99, 99, 99, 99, 99, 99, 99, 99,
    ];
    if empties >= 64 {
        return None;
    }
    // SAFETY: 上のチェックにより `empties < 64` が保証されます。
    let threshold = i32::from(unsafe { *THRESHOLD.get_unchecked(usize::from(empties)) });
    if alpha < threshold {
        return None;
    }
    let opponent_count = board.opponent_bits().count_ones() as i32;
    if 2 * opponent_count < 64 - alpha + 2 * STABILITY_CUTOFF_DISC_MARGIN {
        return None;
    }
    stability_upper(board, alpha)
}

/// 相手の確定石数が「スコアの上界が `alpha` 以下である（fail-low）」と証明するのに足りるかを計算します。
#[inline(never)]
fn stability_upper(board: Board, alpha: i32) -> Option<i32> {
    let opp = board.opponent_bits();
    let pla = board.player_bits();
    let occ = pla | opp;
    let full = full_axes(occ);
    let edge = super::edge_stability::get_stable_edge(opp, occ);
    let stable = propagate_contact(opp & CENTRAL_MASK, edge, full);
    let score = 64 - 2 * stable.count_ones() as i32;
    if score <= alpha {
        return Some(score);
    }
    if score - alpha <= 2 * SINGLE_EMPTY_MAX_SHORTFALL {
        return stability_cutoff_single_empty(opp, pla, stable, alpha);
    }
    None
}

/// テスト用：手番側・相手側双方の確定石数から導かれるスコアの下界と上界のペアを返します。
#[cfg(test)]
pub(crate) fn score_bounds(board: Board) -> (i32, i32) {
    let pla = board.player_bits();
    let opp = board.opponent_bits();
    let occ = pla | opp;
    let full = full_axes(occ);
    let p_edge = super::edge_stability::get_stable_edge(pla, occ);
    let o_edge = super::edge_stability::get_stable_edge(opp, occ);
    let player = propagate_contact(pla & CENTRAL_MASK, p_edge, full).count_ones() as i32;
    let opponent = propagate_contact(opp & CENTRAL_MASK, o_edge, full).count_ones() as i32;
    (2 * player - 64, 64 - 2 * opponent)
}

#[derive(Clone, Copy)]
struct LineMasks {
    horizontal: u64,
    vertical: u64,
    diag_7: u64,
    diag_9: u64,
}

impl LineMasks {
    #[inline(always)]
    fn all_directions(self) -> u64 {
        self.horizontal & self.vertical & self.diag_7 & self.diag_9
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
impl LineMasks {
    #[inline(always)]
    fn to_lanes(self) -> __m256i {
        // SAFETY: AVX2 有効時のみコンパイルされます。
        unsafe {
            std::arch::x86_64::_mm256_set_epi64x(
                self.diag_9 as i64,
                self.diag_7 as i64,
                self.vertical as i64,
                self.horizontal as i64,
            )
        }
    }

    #[inline(always)]
    fn from_lanes(lanes: __m256i) -> Self {
        use std::arch::x86_64::*;
        // SAFETY: AVX2 有効時のみコンパイルされます。
        unsafe {
            let lo = _mm256_castsi256_si128(lanes);
            let hi = _mm256_extracti128_si256(lanes, 1);
            Self {
                horizontal: _mm_cvtsi128_si64(lo) as u64,
                vertical: _mm_extract_epi64(lo, 1) as u64,
                diag_7: _mm_cvtsi128_si64(hi) as u64,
                diag_9: _mm_extract_epi64(hi, 1) as u64,
            }
        }
    }
}

/// 全石配置 `disc` から、4 軸（横・縦・斜め 7・斜め 9）ごとに「その軸のラインがすべて埋まっている」マスを表すビットマスクを返します。
#[inline(always)]
fn full_axes(disc: u64) -> LineMasks {
    let mut horizontal = disc;
    horizontal &= horizontal >> 1;
    horizontal &= horizontal >> 2;
    horizontal &= horizontal >> 4;
    let mut vertical = disc;
    vertical &= vertical.rotate_right(8);
    vertical &= vertical.rotate_right(16);
    vertical &= vertical.rotate_left(32);
    let (mut left7, mut right7, mut left9, mut right9) = (disc, disc, disc, disc);
    left7 &= 0xff01010101010101 | (left7 >> 7);
    right7 &= 0x80808080808080ff | (right7 << 7);
    left7 &= 0xffff030303030303 | (left7 >> 14);
    right7 &= 0xc0c0c0c0c0c0ffff | (right7 << 14);
    left7 &= 0xffffffff0f0f0f0f | (left7 >> 28);
    right7 &= 0xf0f0f0f0ffffffff | (right7 << 28);
    left9 &= 0xff80808080808080 | (left9 >> 9);
    right9 &= 0x01010101010101ff | (right9 << 9);
    left9 &= 0xffffc0c0c0c0c0c0 | (left9 >> 18);
    right9 &= 0x030303030303ffff | (right9 << 18);
    LineMasks {
        horizontal: (horizontal & 0x0101010101010101).wrapping_mul(0xff),
        vertical,
        diag_7: left7 & right7,
        diag_9: left9 & right9 & (0x0f0f0f0ff0f0f0f0 | (left9 >> 36) | (right9 << 36)),
    }
}

/// 隣接確定石と安全ラインから不動点伝播で確定石集合を広げます。
#[inline(always)]
fn propagate_contact(central: u64, previous_stable: u64, safe_lines: LineMasks) -> u64 {
    let mut old = 0u64;
    let mut stable = previous_stable | (safe_lines.all_directions() & central);
    while stable != old {
        old = stable;
        let horizontal = (stable >> 1) | (stable << 1) | safe_lines.horizontal;
        let vertical = (stable >> 8) | (stable << 8) | safe_lines.vertical;
        let diag_7 = (stable >> 7) | (stable << 7) | safe_lines.diag_7;
        let diag_9 = (stable >> 9) | (stable << 9) | safe_lines.diag_9;
        stable |= horizontal & vertical & diag_7 & diag_9 & central;
    }
    stable
}

struct AxisSpec {
    step_1: u32,
    no_wrap_l1: u64,
    no_wrap_l2: u64,
    no_wrap_l4: u64,
    no_wrap_r1: u64,
    no_wrap_r2: u64,
    no_wrap_r4: u64,
}

impl AxisSpec {
    #[inline(always)]
    const fn step_2(&self) -> u32 {
        self.step_1 * 2
    }
    #[inline(always)]
    const fn step_4(&self) -> u32 {
        self.step_1 * 4
    }
}

const AXIS_H: AxisSpec = AxisSpec {
    step_1: 1,
    no_wrap_l1: !FILE_A,
    no_wrap_l2: !FILES_AB,
    no_wrap_l4: !FILES_AD,
    no_wrap_r1: !FILE_H,
    no_wrap_r2: !FILES_GH,
    no_wrap_r4: !FILES_EH,
};
const AXIS_V: AxisSpec = AxisSpec {
    step_1: 8,
    no_wrap_l1: !0,
    no_wrap_l2: !0,
    no_wrap_l4: !0,
    no_wrap_r1: !0,
    no_wrap_r2: !0,
    no_wrap_r4: !0,
};
const AXIS_D7: AxisSpec = AxisSpec {
    step_1: 7,
    no_wrap_l1: !FILE_H,
    no_wrap_l2: !FILES_GH,
    no_wrap_l4: !FILES_EH,
    no_wrap_r1: !FILE_A,
    no_wrap_r2: !FILES_AB,
    no_wrap_r4: !FILES_AD,
};
const AXIS_D9: AxisSpec = AxisSpec {
    step_1: 9,
    no_wrap_l1: !FILE_A,
    no_wrap_l2: !FILES_AB,
    no_wrap_l4: !FILES_AD,
    no_wrap_r1: !FILE_H,
    no_wrap_r2: !FILES_GH,
    no_wrap_r4: !FILES_EH,
};

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
fn axis_lanes(value: impl Fn(&AxisSpec) -> u64) -> __m256i {
    LineMasks {
        horizontal: value(&AXIS_H),
        vertical: value(&AXIS_V),
        diag_7: value(&AXIS_D7),
        diag_9: value(&AXIS_D9),
    }
    .to_lanes()
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
fn scan_step_avx2(
    c1: __m256i,
    c2: __m256i,
    sh1: __m256i,
    sh2: __m256i,
    no_wrap: __m256i,
) -> (__m256i, __m256i) {
    use std::arch::x86_64::*;
    // SAFETY: AVX2 有効時のみコンパイルされます。
    unsafe {
        let next_c2 = _mm256_or_si256(
            _mm256_or_si256(c2, _mm256_and_si256(_mm256_and_si256(c1, sh1), no_wrap)),
            _mm256_and_si256(sh2, no_wrap),
        );
        let next_c1 = _mm256_or_si256(c1, _mm256_and_si256(sh1, no_wrap));
        (next_c1, next_c2)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
fn scan_empties_avx2(empties: __m256i) -> (__m256i, __m256i, __m256i) {
    use std::arch::x86_64::*;
    // SAFETY: AVX2 有効時のみコンパイルされます。
    unsafe {
        let s1 = axis_lanes(|axis| u64::from(axis.step_1));
        let s2 = axis_lanes(|axis| u64::from(axis.step_2()));
        let s4 = axis_lanes(|axis| u64::from(axis.step_4()));
        let nl1 = axis_lanes(|axis| axis.no_wrap_l1);
        let nl2 = axis_lanes(|axis| axis.no_wrap_l2);
        let nl4 = axis_lanes(|axis| axis.no_wrap_l4);
        let nr1 = axis_lanes(|axis| axis.no_wrap_r1);
        let nr2 = axis_lanes(|axis| axis.no_wrap_r2);
        let nr4 = axis_lanes(|axis| axis.no_wrap_r4);

        let sh_l1 = _mm256_sllv_epi64(empties, s1);
        let l1 = _mm256_or_si256(empties, _mm256_and_si256(sh_l1, nl1));
        let l2 = _mm256_and_si256(_mm256_and_si256(empties, sh_l1), nl1);
        let (l1, l2) = scan_step_avx2(
            l1,
            l2,
            _mm256_sllv_epi64(l1, s2),
            _mm256_sllv_epi64(l2, s2),
            nl2,
        );
        let (l1, l2) = scan_step_avx2(
            l1,
            l2,
            _mm256_sllv_epi64(l1, s4),
            _mm256_sllv_epi64(l2, s4),
            nl4,
        );

        let sh_r1 = _mm256_srlv_epi64(empties, s1);
        let r1 = _mm256_or_si256(empties, _mm256_and_si256(sh_r1, nr1));
        let r2 = _mm256_and_si256(_mm256_and_si256(empties, sh_r1), nr1);
        let (r1, r2) = scan_step_avx2(
            r1,
            r2,
            _mm256_srlv_epi64(r1, s2),
            _mm256_srlv_epi64(r2, s2),
            nr2,
        );
        let (r1, r2) = scan_step_avx2(
            r1,
            r2,
            _mm256_srlv_epi64(r1, s4),
            _mm256_srlv_epi64(r2, s4),
            nr4,
        );

        (
            _mm256_or_si256(l1, r1),
            _mm256_andnot_si256(_mm256_or_si256(l2, r1), l1),
            _mm256_andnot_si256(_mm256_or_si256(r2, l1), r1),
        )
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
fn adjacent_lanes_avx2(bits: __m256i) -> __m256i {
    use std::arch::x86_64::*;
    // SAFETY: AVX2 有効時のみコンパイルされます。
    unsafe {
        let s1 = axis_lanes(|axis| u64::from(axis.step_1));
        let l = _mm256_and_si256(
            _mm256_sllv_epi64(bits, s1),
            axis_lanes(|axis| axis.no_wrap_l1),
        );
        let r = _mm256_and_si256(
            _mm256_srlv_epi64(bits, s1),
            axis_lanes(|axis| axis.no_wrap_r1),
        );
        _mm256_or_si256(l, r)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
fn lock_other_axes_avx2(discs: u64, unsafe_lanes: __m256i) -> __m256i {
    use std::arch::x86_64::*;
    // SAFETY: AVX2 有効時のみコンパイルされます。
    unsafe {
        let discs = _mm256_set1_epi64x(discs as i64);
        let swap_pair = _mm256_shuffle_epi32(unsafe_lanes, 0x4e);
        let swap_halves = _mm256_permute4x64_epi64(unsafe_lanes, 0x4e);
        let reverse = _mm256_permute4x64_epi64(unsafe_lanes, 0x1b);
        let safe_pair = _mm256_andnot_si256(swap_pair, discs);
        _mm256_andnot_si256(_mm256_or_si256(swap_halves, reverse), safe_pair)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
fn propagate_avx2(locked: __m256i, one_l: __m256i, one_r: __m256i) -> (__m256i, __m256i) {
    use std::arch::x86_64::*;
    // SAFETY: AVX2 有効時のみコンパイルされます。
    unsafe {
        let s1 = axis_lanes(|axis| u64::from(axis.step_1));
        let s2 = axis_lanes(|axis| u64::from(axis.step_2()));
        let s4 = axis_lanes(|axis| u64::from(axis.step_4()));

        let mut l = _mm256_and_si256(locked, one_l);
        l = _mm256_or_si256(
            l,
            _mm256_and_si256(_mm256_sllv_epi64(l, s1), axis_lanes(|axis| axis.no_wrap_l1)),
        );
        l = _mm256_or_si256(
            l,
            _mm256_and_si256(_mm256_sllv_epi64(l, s2), axis_lanes(|axis| axis.no_wrap_l2)),
        );
        l = _mm256_or_si256(
            l,
            _mm256_and_si256(_mm256_sllv_epi64(l, s4), axis_lanes(|axis| axis.no_wrap_l4)),
        );

        let mut r = _mm256_and_si256(locked, one_r);
        r = _mm256_or_si256(
            r,
            _mm256_and_si256(_mm256_srlv_epi64(r, s1), axis_lanes(|axis| axis.no_wrap_r1)),
        );
        r = _mm256_or_si256(
            r,
            _mm256_and_si256(_mm256_srlv_epi64(r, s2), axis_lanes(|axis| axis.no_wrap_r2)),
        );
        r = _mm256_or_si256(
            r,
            _mm256_and_si256(_mm256_srlv_epi64(r, s4), axis_lanes(|axis| axis.no_wrap_r4)),
        );

        (l, r)
    }
}

/// 空きがちょうど 1 マスのライン上で相手側に挟まれ得ない石を AVX2 で 4 軸並列に検出し、確定石集合を拡張します。
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
fn single_empty_line_stable_avx2(player: u64, opponent: u64, stable: u64) -> u64 {
    use std::arch::x86_64::*;
    let occ = player | opponent;
    let opp_edge = super::edge_stability::get_stable_edge(opponent, occ);
    // SAFETY: AVX2 有効時のみコンパイルされます。
    let safe_lines = unsafe {
        let empties = _mm256_set1_epi64x(!occ as i64);
        let (has_empty, one_l, one_r) = scan_empties_avx2(empties);

        let prev_touch = adjacent_lanes_avx2(_mm256_set1_epi64x(stable as i64));
        let p_unsafe = _mm256_andnot_si256(prev_touch, has_empty);
        let p_locked = lock_other_axes_avx2(player, p_unsafe);
        let (pl, pr) = propagate_avx2(p_locked, one_l, one_r);

        let opp_edge_touch = adjacent_lanes_avx2(_mm256_set1_epi64x(opp_edge as i64));
        let opp_unsafe = _mm256_andnot_si256(
            _mm256_or_si256(pl, pr),
            _mm256_andnot_si256(opp_edge_touch, has_empty),
        );
        let opp_locked = lock_other_axes_avx2(opponent, opp_unsafe);
        let (bl, br) = propagate_avx2(opp_locked, one_l, one_r);

        let base_safe = _mm256_xor_si256(p_unsafe, _mm256_set1_epi64x(-1));
        LineMasks::from_lanes(_mm256_or_si256(base_safe, _mm256_or_si256(bl, br)))
    };

    propagate_contact(player & CENTRAL_MASK, stable, safe_lines)
}

#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
#[inline(always)]
fn scan_axis_scalar(e: u64, axis: &AxisSpec) -> (u64, u64, u64) {
    let ml = (e << axis.step_1) & axis.no_wrap_l1;
    let mut l1 = e | ml;
    let mut l2 = e & ml;
    let ml = (l1 << axis.step_2()) & axis.no_wrap_l2;
    l2 = l2 | (l1 & ml) | ((l2 << axis.step_2()) & axis.no_wrap_l2);
    l1 |= ml;
    let ml = (l1 << axis.step_4()) & axis.no_wrap_l4;
    l2 = l2 | (l1 & ml) | ((l2 << axis.step_4()) & axis.no_wrap_l4);
    l1 |= ml;

    let mr = (e >> axis.step_1) & axis.no_wrap_r1;
    let mut r1 = e | mr;
    let mut r2 = e & mr;
    let mr = (r1 >> axis.step_2()) & axis.no_wrap_r2;
    r2 = r2 | (r1 & mr) | ((r2 >> axis.step_2()) & axis.no_wrap_r2);
    r1 |= mr;
    let mr = (r1 >> axis.step_4()) & axis.no_wrap_r4;
    r2 = r2 | (r1 & mr) | ((r2 >> axis.step_4()) & axis.no_wrap_r4);
    r1 |= mr;

    (l1 | r1, l1 & !(l2 | r1), r1 & !(r2 | l1))
}

#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
#[inline(always)]
fn adjacent_axis(bits: u64, axis: &AxisSpec) -> u64 {
    ((bits << axis.step_1) & axis.no_wrap_l1) | ((bits >> axis.step_1) & axis.no_wrap_r1)
}

#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
#[inline(always)]
fn lock_other_axes_scalar(discs: u64, unsafe_lines: LineMasks) -> LineMasks {
    let no_hv = discs & !(unsafe_lines.horizontal | unsafe_lines.vertical);
    let no_diag = discs & !(unsafe_lines.diag_7 | unsafe_lines.diag_9);
    LineMasks {
        horizontal: no_diag & !unsafe_lines.vertical,
        vertical: no_diag & !unsafe_lines.horizontal,
        diag_7: no_hv & !unsafe_lines.diag_9,
        diag_9: no_hv & !unsafe_lines.diag_7,
    }
}

#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
#[inline(always)]
fn propagate_axis(locked: u64, one_l: u64, one_r: u64, axis: &AxisSpec) -> u64 {
    let mut l = locked & one_l;
    l |= (l << axis.step_1) & axis.no_wrap_l1;
    l |= (l << axis.step_2()) & axis.no_wrap_l2;
    l |= (l << axis.step_4()) & axis.no_wrap_l4;

    let mut r = locked & one_r;
    r |= (r >> axis.step_1) & axis.no_wrap_r1;
    r |= (r >> axis.step_2()) & axis.no_wrap_r2;
    r |= (r >> axis.step_4()) & axis.no_wrap_r4;

    l | r
}

#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
fn single_empty_line_stable_scalar(player: u64, opponent: u64, stable: u64) -> u64 {
    let occ = player | opponent;
    let empties = !occ;
    let opp_edge = super::edge_stability::get_stable_edge(opponent, occ);
    let (has_h, one_hl, one_hr) = scan_axis_scalar(empties, &AXIS_H);
    let (has_v, one_vl, one_vr) = scan_axis_scalar(empties, &AXIS_V);
    let (has_d7, one_7l, one_7r) = scan_axis_scalar(empties, &AXIS_D7);
    let (has_d9, one_9l, one_9r) = scan_axis_scalar(empties, &AXIS_D9);

    let p_unsafe = LineMasks {
        horizontal: has_h & !adjacent_axis(stable, &AXIS_H),
        vertical: has_v & !adjacent_axis(stable, &AXIS_V),
        diag_7: has_d7 & !adjacent_axis(stable, &AXIS_D7),
        diag_9: has_d9 & !adjacent_axis(stable, &AXIS_D9),
    };
    let p_locked = lock_other_axes_scalar(player, p_unsafe);

    let opp_unsafe = LineMasks {
        horizontal: has_h
            & !(adjacent_axis(opp_edge, &AXIS_H)
                | propagate_axis(p_locked.horizontal, one_hl, one_hr, &AXIS_H)),
        vertical: has_v
            & !(adjacent_axis(opp_edge, &AXIS_V)
                | propagate_axis(p_locked.vertical, one_vl, one_vr, &AXIS_V)),
        diag_7: has_d7
            & !(adjacent_axis(opp_edge, &AXIS_D7)
                | propagate_axis(p_locked.diag_7, one_7l, one_7r, &AXIS_D7)),
        diag_9: has_d9
            & !(adjacent_axis(opp_edge, &AXIS_D9)
                | propagate_axis(p_locked.diag_9, one_9l, one_9r, &AXIS_D9)),
    };
    let opp_locked = lock_other_axes_scalar(opponent, opp_unsafe);

    let safe_lines = LineMasks {
        horizontal: !p_unsafe.horizontal
            | propagate_axis(opp_locked.horizontal, one_hl, one_hr, &AXIS_H),
        vertical: !p_unsafe.vertical | propagate_axis(opp_locked.vertical, one_vl, one_vr, &AXIS_V),
        diag_7: !p_unsafe.diag_7 | propagate_axis(opp_locked.diag_7, one_7l, one_7r, &AXIS_D7),
        diag_9: !p_unsafe.diag_9 | propagate_axis(opp_locked.diag_9, one_9l, one_9r, &AXIS_D9),
    };

    propagate_contact(player & CENTRAL_MASK, stable, safe_lines)
}

#[inline(always)]
fn single_empty_line_stable(player: u64, opponent: u64, stable: u64) -> u64 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        single_empty_line_stable_avx2(player, opponent, stable)
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        single_empty_line_stable_scalar(player, opponent, stable)
    }
}

#[cold]
#[inline(never)]
fn stability_cutoff_single_empty(
    player: u64,
    opponent: u64,
    stable: u64,
    alpha: i32,
) -> Option<i32> {
    let stable = single_empty_line_stable(player, opponent, stable);
    let score = 64 - 2 * stable.count_ones() as i32;
    (score <= alpha).then_some(score)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brute(board: Board) -> i32 {
        let mut moves = board.get_moves();
        if moves == 0 {
            return if board.is_terminal() {
                board.final_score()
            } else {
                -brute(board.board_after_pass())
            };
        }
        let mut best = -65;
        while moves != 0 {
            let bit = moves.isolate_lowest_one();
            moves &= moves - 1;
            best = best.max(-brute(board.board_after_move(bit)));
        }
        best
    }

    #[test]
    fn null_window_upper_is_a_sound_fail_low_bound() {
        let mut random = 0x0fedcba987654321u64;
        let mut cuts = 0;
        for _ in 0..512 {
            let mut empty = 0u64;
            while empty.count_ones() < 5 {
                crate::test_util::xorshift(&mut random);
                empty |= 1u64 << (random % 64);
            }
            crate::test_util::xorshift(&mut random);
            let player = random & random.rotate_left(17) & !empty;
            let board = Board::from_bits(player, !player & !empty).unwrap();
            let expected = brute(board);
            for alpha in -64..64 {
                if let Some(upper) = null_window_upper(board, alpha) {
                    cuts += 1;
                    assert!(
                        expected <= upper && upper <= alpha,
                        "expected={expected} upper={upper} alpha={alpha} board={board:?}"
                    );
                }
            }
        }
        assert!(cuts > 0);
    }

    #[test]
    fn single_empty_line_matches_scalar_and_is_sound() {
        let mut random = 0x9876543210fedcbau64;
        for _ in 0..256 {
            let mut empty = 0u64;
            while empty.count_ones() < 5 {
                crate::test_util::xorshift(&mut random);
                empty |= 1u64 << (random % 64);
            }
            crate::test_util::xorshift(&mut random);
            let player = random & !empty;
            let opponent = !player & !empty;
            let occ = player | opponent;
            let full = full_axes(occ);
            let base = propagate_contact(
                opponent & CENTRAL_MASK,
                super::super::edge_stability::get_stable_edge(opponent, occ),
                full,
            );
            let refined = single_empty_line_stable(opponent, player, base);
            let scalar = single_empty_line_stable_scalar(opponent, player, base);
            assert_eq!(refined, scalar);
            assert_eq!(refined & base, base);
            let board = Board::from_bits(player, opponent).unwrap();
            let expected = brute(board);
            assert!(expected <= 64 - 2 * refined.count_ones() as i32);
        }
    }

    #[test]
    fn stability_bounds_contain_exhaustive_result() {
        let mut random = 0x12345678abcdef00u64;
        for _ in 0..128 {
            let mut empty = 0u64;
            while empty.count_ones() < 4 {
                crate::test_util::xorshift(&mut random);
                empty |= 1u64 << (random % 64);
            }
            crate::test_util::xorshift(&mut random);
            let player = random & !empty;
            let board = Board::from_bits(player, !player & !empty).unwrap();
            let (lower, upper) = score_bounds(board);
            let expected = brute(board);
            assert!(
                lower <= expected && expected <= upper,
                "lower={lower} score={expected} upper={upper} board={board:?}"
            );
        }
    }
}
