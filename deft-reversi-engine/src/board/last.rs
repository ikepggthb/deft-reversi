//! 残り 1 マス（最終手）で返る石数の 2 倍値と最終スコアを高速に計算するモジュールです。
//!
//! 4 軸（横・縦・斜め 2 方向）のうち、斜め 2 方向を 1 つの和集合マスク（最大 13 ビット：DU13）へ
//! まとめることで、BMI2（`_pext_u64`）を 3 回から 2 回・テーブル参照を 4 回から 3 回へ削減します。
//! さらに手番側が打てずに相手番を確認するときも、すでに抽出した 3 つのインデックスを XOR 反転するだけで
//! 再度の PEXT を省略できます。
//!
//! ## 出典
//!
//! - 基本の PEXT + 8 ビットライン表の手法は [Edax](https://github.com/abulmo/edax-reversi)（Richard Delorme・奥原俊彦、GPL-3.0）の `count_last_flip_bmi2.c` に基づきます。
//! - 斜め 2 方向を 1 つの 13 ビット表へ統合し、相手番確認を XOR 反転で済ませる構成は [Neural Reversi](https://github.com/natsutteatsuiyone/neural-reversi)（GPL-3.0-or-later）の `solve1_bmi2.rs` に基づきます。
#[cfg(any(test, not(target_feature = "bmi2")))]
use crate::Board;

/// 空きマス `square` に手番側が打ったときに返る相手石数の 2 倍（`2 * flips`）を返します。
///
/// リバーシでは石を 1 個裏返すと「自分の石が +1、相手の石が -1」になるため、
/// 返した石数の 2 倍だけ手番側の石差が増えます。終盤の最終手計算でそのまま加算できるよう 2 倍値を直接返します。
#[cfg(any(test, not(target_feature = "bmi2")))]
#[inline(always)]
pub(crate) fn doubled_flips(square: usize, player: u64) -> i32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    {
        bmi2::doubled_flips(square, player)
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
    {
        let empty = 1u64 << square;
        2 * Board {
            player,
            opponent: !player & !empty,
        }
        .flip_mask(empty)
        .count_ones() as i32
    }
}

/// 空き 1 マス（`square`）の最終局面を Null-Window（`[alpha, alpha + 1]`）で解きます。
#[inline(always)]
pub(crate) fn solve_last_one(player: u64, alpha: i32, square: usize) -> i32 {
    debug_assert!(square < 64);
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    {
        bmi2::solve_last_one(player, alpha, square)
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
    {
        let n_flips = doubled_flips(square, player);
        let score_base = 2 * player.count_ones() as i32 - 62;
        if n_flips != 0 {
            return score_base + n_flips;
        }
        let score_if_opp_passes = if score_base > 0 {
            score_base
        } else {
            score_base - 2
        };
        if score_if_opp_passes <= alpha {
            return score_if_opp_passes;
        }
        let opp_flips = doubled_flips(square, !player);
        if opp_flips != 0 {
            score_base - 2 - opp_flips
        } else {
            score_if_opp_passes
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
mod bmi2 {
    use std::arch::x86_64::_pext_u64;

    const FILE_A: u64 = 0x0101_0101_0101_0101;
    const DIAG_UNION_MAX_BITS: usize = 13;

    #[repr(align(64))]
    struct Align64<T>(T);

    /// 8 マスのライン上の位置 `pos` と石パターン `bits` に対する「両側の反転数 × 2」を収めたテーブルです。
    const COUNTS_RAW: [[u8; 256]; 8] = counts();
    static COUNTS: Align64<[[u8; 256]; 8]> = Align64(COUNTS_RAW);

    /// コンパイル時に `COUNTS[pos][bits]` テーブルを構築します（`pos` 自身のビットは参照しません）。
    const fn counts() -> [[u8; 256]; 8] {
        let mut out = [[0; 256]; 8];
        let mut pos = 0;
        while pos < 8 {
            let mut bits = 0;
            while bits < 256 {
                let mut total = 0;
                let mut direction = -1i32;
                while direction <= 1 {
                    let mut index = pos as i32 + direction;
                    let mut ray = 0;
                    while index >= 0 && index < 8 {
                        if bits & (1 << index) != 0 {
                            total += ray;
                            break;
                        }
                        ray += 1;
                        index += direction;
                    }
                    direction += 2;
                }
                out[pos][bits] = total * 2;
                bits += 1;
            }
            pos += 1;
        }
        out
    }

    const fn diag0_mask(sq: usize) -> u64 {
        let mut x = sq & 7;
        let mut y = sq >> 3;
        while x < 7 && y > 0 {
            x += 1;
            y -= 1;
        }
        let mut mask = 0u64;
        loop {
            mask |= 1u64 << ((y << 3) | x);
            if x == 0 || y == 7 {
                break;
            }
            x -= 1;
            y += 1;
        }
        mask
    }

    const fn diag1_mask(sq: usize) -> u64 {
        let mut x = sq & 7;
        let mut y = sq >> 3;
        while x > 0 && y > 0 {
            x -= 1;
            y -= 1;
        }
        let mut mask = 0u64;
        loop {
            mask |= 1u64 << ((y << 3) | x);
            if x == 7 || y == 7 {
                break;
            }
            x += 1;
            y += 1;
        }
        mask
    }

    const fn diag_union_index_mask(sq: usize) -> u64 {
        (diag0_mask(sq) | diag1_mask(sq)) & !(1u64 << sq)
    }

    const fn diag_union_entry_count(sq: usize) -> usize {
        1usize << diag_union_index_mask(sq).count_ones() as usize
    }

    const fn diag_union_offset(sq: usize) -> usize {
        let mut offset = 0usize;
        let mut prev_sq = 0usize;
        while prev_sq < sq {
            offset += diag_union_entry_count(prev_sq);
            prev_sq += 1;
        }
        offset
    }

    /// 各マス 32 バイトに詰めた最終手メタデータです（1 キャッシュラインに 2 マス分が収まります）。
    #[repr(C, align(32))]
    #[derive(Copy, Clone)]
    struct Solve1Entry {
        mask_file: u64,
        diag_mask: u64,
        diag_offset: u32,
        diag_flip_mask: u16,
        count_file_offset: u16,
        count_rank_offset: u16,
        rank_shift: u8,
        _pad: [u8; 5],
    }

    const _: () = assert!(core::mem::size_of::<Solve1Entry>() == 32);

    const fn build_entries() -> [Solve1Entry; 64] {
        let zero = Solve1Entry {
            mask_file: 0,
            diag_mask: 0,
            diag_offset: 0,
            diag_flip_mask: 0,
            count_file_offset: 0,
            count_rank_offset: 0,
            rank_shift: 0,
            _pad: [0; 5],
        };
        let mut out = [zero; 64];
        let mut sq = 0usize;
        while sq < 64 {
            let rank_shift = sq & 0x38;
            out[sq] = Solve1Entry {
                mask_file: FILE_A << (sq & 7),
                diag_mask: diag_union_index_mask(sq),
                diag_offset: diag_union_offset(sq) as u32,
                diag_flip_mask: (diag_union_entry_count(sq) - 1) as u16,
                count_file_offset: ((sq & 7) << 8) as u16,
                count_rank_offset: (rank_shift << 5) as u16,
                rank_shift: rank_shift as u8,
                _pad: [0; 5],
            };
            sq += 1;
        }
        out
    }

    const fn diag_union_index_masks(
        index_mask: u64,
        diag0: u64,
        diag1: u64,
    ) -> (
        [usize; DIAG_UNION_MAX_BITS],
        [usize; DIAG_UNION_MAX_BITS],
        usize,
    ) {
        let mut diag0_masks = [0usize; DIAG_UNION_MAX_BITS];
        let mut diag1_masks = [0usize; DIAG_UNION_MAX_BITS];
        let mut union_bits = diag0 | diag1;
        let mut index_pos = 0usize;
        let mut diag0_pos = 0usize;
        let mut diag1_pos = 0usize;
        while union_bits != 0 {
            let bit = 1u64 << union_bits.trailing_zeros();
            let mut d0 = 0usize;
            let mut d1 = 0usize;
            if diag0 & bit != 0 {
                d0 = 1usize << diag0_pos;
                diag0_pos += 1;
            }
            if diag1 & bit != 0 {
                d1 = 1usize << diag1_pos;
                diag1_pos += 1;
            }
            if index_mask & bit != 0 {
                diag0_masks[index_pos] = d0;
                diag1_masks[index_pos] = d1;
                index_pos += 1;
            }
            union_bits &= union_bits - 1;
        }
        (diag0_masks, diag1_masks, index_pos)
    }

    const DIAG_UNION_LEN: usize = {
        let mut total = 0usize;
        let mut sq = 0usize;
        while sq < 64 {
            total += diag_union_entry_count(sq);
            sq += 1;
        }
        total
    };

    const fn build_diag_union_count() -> [u8; DIAG_UNION_LEN] {
        let mut out = [0u8; DIAG_UNION_LEN];
        let mut sq = 0usize;
        while sq < 64 {
            let x = sq & 7;
            let y = sq >> 3;
            let diag0_pos = if 7 - x < y { 7 - x } else { y };
            let diag1_pos = if x < y { x } else { y };
            let diag0 = diag0_mask(sq);
            let diag1 = diag1_mask(sq);
            let mask = diag_union_index_mask(sq);
            let offset = diag_union_offset(sq);
            let (d0_masks, d1_masks, len) = diag_union_index_masks(mask, diag0, diag1);
            let end = 1usize << len;
            let mut idx = 0usize;
            let mut d0_idx = 0usize;
            let mut d1_idx = 0usize;
            while idx < end {
                out[offset + idx] = COUNTS_RAW[diag0_pos][d0_idx] + COUNTS_RAW[diag1_pos][d1_idx];
                let next = idx + 1;
                if next < end {
                    let mut changed = idx ^ next;
                    while changed != 0 {
                        let bit_pos = changed.trailing_zeros() as usize;
                        d0_idx ^= d0_masks[bit_pos];
                        d1_idx ^= d1_masks[bit_pos];
                        changed &= changed - 1;
                    }
                }
                idx = next;
            }
            sq += 1;
        }
        out
    }

    static ENTRIES: Align64<[Solve1Entry; 64]> = Align64(build_entries());
    static DIAG_UNION_COUNT: Align64<[u8; DIAG_UNION_LEN]> = Align64(build_diag_union_count());

    /// BMI2 の `_pext_u64` を 2 回用いて 4 軸の反転数 × 2 を合計します。
    #[cfg(test)]
    #[inline(always)]
    pub(super) fn doubled_flips(square: usize, player: u64) -> i32 {
        debug_assert!(square < 64);
        // SAFETY: `square < 64` かつ BMI2 が有効であり、すべてのオフセットとマスクはコンパイル時定数で境界内です。
        unsafe {
            let entry = &*ENTRIES.0.as_ptr().add(square);
            let row_idx = ((player >> (entry.rank_shift as usize)) & 0xff) as usize;
            let count_base = COUNTS.0.as_flattened().as_ptr();
            let row_count = *count_base.add(entry.count_file_offset as usize + row_idx) as u32;
            let file_idx = _pext_u64(player, entry.mask_file) as usize;
            let diag_idx = _pext_u64(player, entry.diag_mask) as usize;
            let file_count = *count_base.add(entry.count_rank_offset as usize + file_idx) as u32;
            let diag_count = *DIAG_UNION_COUNT
                .0
                .as_ptr()
                .add(entry.diag_offset as usize + diag_idx) as u32;
            (row_count + file_count + diag_count) as i32
        }
    }

    /// 空き 1 マス局面の Null-Window スコアを 2 回の PEXT（パス時は追加 PEXT なし）で求めます。
    #[inline(always)]
    pub(super) fn solve_last_one(player: u64, alpha: i32, square: usize) -> i32 {
        debug_assert!(square < 64);
        let score_base = 2 * player.count_ones() as i32 - 62;
        // SAFETY: `square < 64` かつ BMI2 が有効であり、すべてのオフセットとマスクはコンパイル時定数で境界内です。
        unsafe {
            let entry = &*ENTRIES.0.as_ptr().add(square);
            let row_idx = ((player >> (entry.rank_shift as usize)) & 0xff) as usize;
            let count_base = COUNTS.0.as_flattened().as_ptr();
            let count_file_row = count_base.add(entry.count_file_offset as usize);
            let row_count = *count_file_row.add(row_idx) as u32;

            let file_idx = _pext_u64(player, entry.mask_file) as usize;
            let diag_idx = _pext_u64(player, entry.diag_mask) as usize;
            let count_rank_row = count_base.add(entry.count_rank_offset as usize);
            let diag_count_row = DIAG_UNION_COUNT.0.as_ptr().add(entry.diag_offset as usize);

            let n_flipped = (row_count
                + *count_rank_row.add(file_idx) as u32
                + *diag_count_row.add(diag_idx) as u32) as i32;
            if n_flipped != 0 {
                return score_base + n_flipped;
            }

            let score_if_opp_passes = if score_base > 0 {
                score_base
            } else {
                score_base - 2
            };
            if score_if_opp_passes <= alpha {
                return score_if_opp_passes;
            }

            let opp_row_idx = row_idx ^ 0xff;
            let opp_file_idx = file_idx ^ 0xff;
            let opp_diag_idx = diag_idx ^ entry.diag_flip_mask as usize;
            let opp_n_flipped = (*count_file_row.add(opp_row_idx) as u32
                + *count_rank_row.add(opp_file_idx) as u32
                + *diag_count_row.add(opp_diag_idx) as u32) as i32;

            if opp_n_flipped > 0 {
                score_base - 2 - opp_n_flipped
            } else {
                score_if_opp_passes
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn matches_full_flip_for_each_last_square() {
        let mut random = 0x89abcdef01234567u64;
        for square in 0..64 {
            for _ in 0..128 {
                crate::test_util::xorshift(&mut random);
                let empty = 1u64 << square;
                let player = random & !empty;
                let board = Board::from_bits(player, !player & !empty).unwrap();
                assert_eq!(
                    doubled_flips(square, player),
                    2 * board.flip_mask(empty).count_ones() as i32
                );
                // 相手石の個数を求める側では `!player` を渡すため、最後の空きマスのビットも 1 になります。
                // そのビットがどちらのラインテーブルの計算にも影響しないことを確認します。
                assert_eq!(
                    doubled_flips(square, player | empty),
                    doubled_flips(square, player)
                );
            }
        }
    }
}
