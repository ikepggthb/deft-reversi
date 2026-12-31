//! 評価ネットワーク（`OPN4` / `Ord16` / `OPN2-3`）で共通利用する SIMD・量子化ヘルパーです。
//!
//! 複数ファイルに重複していた AVX-VNNI 判定・`vpdpbusd` 呼び出し（生インラインアセンブリ撤去）・
//! オーバーフロー安全 AVX2 代替 `dpbusd`・32bit 水平加算・丸めヘルパーを 1 箇所へ集約します。

/// 実行環境が AVX-VNNI 命令（`vpdpbusd`）をサポートしているかを返します。
/// コンパイル時に `avxvnni` が有効な場合は定数 `true` に畳み込まれ、そうでなければ初回のみ
/// CPUID をキャッシュして返します。
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
pub(super) fn has_avxvnni() -> bool {
    #[cfg(target_feature = "avxvnni")]
    {
        true
    }
    #[cfg(not(target_feature = "avxvnni"))]
    {
        static DETECTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *DETECTED.get_or_init(|| std::arch::is_x86_feature_detected!("avxvnni"))
    }
}

/// ハードウェア AVX-VNNI 命令（`_mm256_dpbusd_avx_epi32`）で `acc + dot(u8, i8)` を計算します。
///
/// # Safety
/// 呼び出し側は `avx2` および `avxvnni` が利用可能な環境でのみ呼び出す必要があります。
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2,avxvnni")]
#[inline]
pub(super) unsafe fn dpbusd_vnni(
    acc: std::arch::x86_64::__m256i,
    u: std::arch::x86_64::__m256i,
    w: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    std::arch::x86_64::_mm256_dpbusd_avx_epi32(acc, u, w)
}

/// `u8` 値域全体（`0..=255`）で `vpmaddubsw` の `i16` 飽和を起こさない AVX2 代替 `dpbusd` です。
/// `u = 2 * (u >> 1) + (u & 1)` と分解することで各積和を `2 * 127 * 127 = 32,258 < 32,767` に収めます。
///
/// # Safety
/// 呼び出し側は `avx2` が利用可能な環境でのみ呼び出す必要があります。
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
pub(super) unsafe fn dpbusd_avx2_safe(
    acc: std::arch::x86_64::__m256i,
    u: std::arch::x86_64::__m256i,
    w: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    // SAFETY: 呼び出し側の不変条件により AVX2 有効。
    unsafe {
        let ones = _mm256_set1_epi16(1);
        let u_hi = _mm256_and_si256(_mm256_srli_epi16(u, 1), _mm256_set1_epi8(0x7F));
        let u_lo = _mm256_and_si256(u, _mm256_set1_epi8(1));
        let p_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(u_hi, w), ones);
        let p_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(u_lo, w), ones);
        _mm256_add_epi32(acc, _mm256_add_epi32(_mm256_slli_epi32(p_hi, 1), p_lo))
    }
}

/// `u8` 値域が `0..=127` に収まる場合の高速 AVX2 代替 `dpbusd` です（飽和しないため 1 パス）。
///
/// # Safety
/// 呼び出し側は `avx2` が利用可能な環境であり、かつ `u` の各バイトが `0..=127` であることを保証する必要があります。
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
pub(super) unsafe fn dpbusd_avx2_u7(
    acc: std::arch::x86_64::__m256i,
    u: std::arch::x86_64::__m256i,
    w: std::arch::x86_64::__m256i,
    ones: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    // SAFETY: 呼び出し側の不変条件により AVX2 有効かつ `u <= 127`。
    unsafe { _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(u, w), ones)) }
}

/// 8 レーン `i32` ベクトル（`__m256i`）の水平総和を返します。
///
/// # Safety
/// 呼び出し側は `avx2` が利用可能な環境でのみ呼び出す必要があります。
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
pub(super) unsafe fn hsum_epi32(v: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    // SAFETY: 呼び出し側の不変条件により AVX2 有効。
    unsafe {
        let s4 = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        let s2 = _mm_add_epi32(s4, _mm_srli_si128(s4, 8));
        let s1 = _mm_add_epi32(s2, _mm_srli_si128(s2, 4));
        _mm_cvtsi128_si32(s1)
    }
}

/// `vpmulhrsw`（符号付き 16bit 固定小数点丸め乗算）と完全一致するスカラー実装です。
#[inline(always)]
pub(super) fn mulhrs_i16(a: i16, b: i16) -> i16 {
    (((i32::from(a) * i32::from(b)) + 16384) >> 15) as i16
}

/// ClippedReLU `[0, 255]` 後のペアワイズ積 `(c0 * c1 + 128) >> 8`（Q8）を計算します。
#[inline(always)]
pub(super) fn pw_q8(a: i16, b: i16) -> u8 {
    let c0 = i32::from(a).clamp(0, 255);
    let c1 = i32::from(b).clamp(0, 255);
    ((c0 * c1 + 128) >> 8).min(255) as u8
}
