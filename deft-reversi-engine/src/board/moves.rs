//! ビット並列演算を使って 8 方向の合法手を一括生成するモジュールです（AVX2 版および汎用版）。
//!
//! ## 出典
//!
//! AVX2 版は、[Edax](https://github.com/abulmo/edax-reversi)（Richard Delorme・奥原俊彦、GPL-3.0）の合法手生成（奥原俊彦氏の手法）を参考にして書いたものです。
//! 手法の解説は奥原氏の <http://www.amy.hi-ho.ne.jp/okuhara/bitboard.htm#mobility> にあります。

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
pub use avx2::get_moves;
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
pub use generic::get_moves;

// AVX2（256 ビット幅の SIMD 命令）を用いた高速な合法手生成です。
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
mod avx2 {
    use std::arch::x86_64::*;

    /// 手番石 `p` と相手石 `o` から合法手のビットマスクを生成します（AVX2 版）。
    ///
    /// 4 つの軸（シフト幅 1, 8, 9, 7 の横・縦・両斜め）の正・逆方向を 256 ビットベクトルで並列に処理し、
    /// Kogge-Stone 法（倍々シフトで連続する相手石を一気に伝播させる手法）で合法手を求めます。
    #[inline(always)]
    pub fn get_moves(p: u64, o: u64) -> u64 {
        // SAFETY: `cfg(all(target_arch = "x86_64", target_feature = "avx2"))` により AVX2 はコンパイル時有効。
        unsafe {
            let shift1897 = _mm256_set_epi64x(7, 9, 8, 1);
            let mfliph = _mm256_set_epi64x(
                0x7e7e7e7e7e7e7e7e,
                0x7e7e7e7e7e7e7e7e,
                -1,
                0x7e7e7e7e7e7e7e7e,
            );

            let pp = _mm256_broadcastq_epi64(_mm_cvtsi64_si128(p as i64));
            let moo =
                _mm256_and_si256(_mm256_broadcastq_epi64(_mm_cvtsi64_si128(o as i64)), mfliph);

            let mut flip_l = _mm256_and_si256(moo, _mm256_sllv_epi64(pp, shift1897));
            let mut flip_r = _mm256_and_si256(moo, _mm256_srlv_epi64(pp, shift1897));

            flip_l = _mm256_or_si256(
                flip_l,
                _mm256_and_si256(moo, _mm256_sllv_epi64(flip_l, shift1897)),
            );
            flip_r = _mm256_or_si256(
                flip_r,
                _mm256_and_si256(moo, _mm256_srlv_epi64(flip_r, shift1897)),
            );

            let pre_l = _mm256_and_si256(moo, _mm256_sllv_epi64(moo, shift1897));
            let pre_r = _mm256_srlv_epi64(pre_l, shift1897);

            let shift2 = _mm256_add_epi64(shift1897, shift1897);

            // `flip` を逐次更新せず 2 段目・4 段目を独立に求めてから OR で合流させることで、
            // 直列のデータ依存鎖を短くし CPU の命令レベル並列性を高めます。
            let t2_l = _mm256_and_si256(pre_l, _mm256_sllv_epi64(flip_l, shift2));
            let t2_r = _mm256_and_si256(pre_r, _mm256_srlv_epi64(flip_r, shift2));
            let t4_l = _mm256_and_si256(pre_l, _mm256_sllv_epi64(t2_l, shift2));
            let t4_r = _mm256_and_si256(pre_r, _mm256_srlv_epi64(t2_r, shift2));

            flip_l = _mm256_or_si256(_mm256_or_si256(flip_l, t2_l), t4_l);
            flip_r = _mm256_or_si256(_mm256_or_si256(flip_r, t2_r), t4_r);

            let mut mm = _mm256_sllv_epi64(flip_l, shift1897);
            mm = _mm256_or_si256(mm, _mm256_srlv_epi64(flip_r, shift1897));

            let m = _mm_or_si128(_mm256_castsi256_si128(mm), _mm256_extracti128_si256(mm, 1));

            let m = _mm_or_si128(m, _mm_unpackhi_epi64(m, m));

            (_mm_cvtsi128_si64(m) as u64) & !(p | o)
        }
    }
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
mod generic {
    /// 手番石 `p` と相手石 `o` から合法手のビットマスクを生成します（汎用スカラー版）。
    #[inline(always)]
    pub fn get_moves(p: u64, o: u64) -> u64 {
        let mut moves: u64;

        let mut flip1: u64;
        let mut flip7: u64;
        let mut flip9: u64;
        let mut flip8: u64;

        let mut pre7: u64;
        let mut pre9: u64;
        let mut pre8: u64;

        // 盤面の左右の端（A 列と H 列）をまたいで隣の行にビットが回り込まないよう、
        // 横・斜め方向（7, 9, 1）の計算では端の列を除いたマスク `0x7e7e...` を使います。
        let m_o: u64 = o & 0x7e7e7e7e7e7e7e7e_u64;

        // 正方向（左上 7、左下 9、下 8、右 1）への伝播です。
        flip7 = m_o & (p << 7);
        flip9 = m_o & (p << 9);
        flip8 = o & (p << 8);
        flip1 = m_o & (p << 1);

        flip7 |= m_o & (flip7 << 7);
        flip9 |= m_o & (flip9 << 9);
        flip8 |= o & (flip8 << 8);
        moves = m_o + flip1;

        pre7 = m_o & (m_o << 7);
        pre9 = m_o & (m_o << 9);
        pre8 = o & (o << 8);

        flip7 |= pre7 & (flip7 << 14);
        flip9 |= pre9 & (flip9 << 18);
        flip8 |= pre8 & (flip8 << 16);

        flip7 |= pre7 & (flip7 << 14);
        flip9 |= pre9 & (flip9 << 18);
        flip8 |= pre8 & (flip8 << 16);

        moves |= flip7 << 7;
        moves |= flip9 << 9;
        moves |= flip8 << 8;

        // 逆方向（右下 7、右上 9、上 8、左 1）への伝播です。
        flip7 = m_o & (p >> 7);
        flip9 = m_o & (p >> 9);
        flip8 = o & (p >> 8);
        flip1 = m_o & (p >> 1);

        flip7 |= m_o & (flip7 >> 7);
        flip9 |= m_o & (flip9 >> 9);
        flip8 |= o & (flip8 >> 8);
        flip1 |= m_o & (flip1 >> 1);

        pre7 >>= 7;
        pre9 >>= 9;
        pre8 >>= 8;
        let pre1: u64 = m_o & (m_o >> 1);

        flip7 |= pre7 & (flip7 >> 14);
        flip9 |= pre9 & (flip9 >> 18);
        flip8 |= pre8 & (flip8 >> 16);
        flip1 |= pre1 & (flip1 >> 2);

        flip7 |= pre7 & (flip7 >> 14);
        flip9 |= pre9 & (flip9 >> 18);
        flip8 |= pre8 & (flip8 >> 16);
        flip1 |= pre1 & (flip1 >> 2);

        moves |= flip7 >> 7;
        moves |= flip9 >> 9;
        moves |= flip8 >> 8;
        moves |= flip1 >> 1;

        // 相手石を挟める位置のうち、まだ石が置かれていない空きマスだけを残します。
        moves & !(p | o)
    }
}
