//! 盤面の辺（エッジ）にある確定石（今後ゲーム終了まで裏返ることのない石）を高速に引くための
//! テーブルと、そのコンパイル時構築処理を提供します。
//!
//! ## 出典
//!
//! - 辺の確定石の表とその作り方は、[Edax](https://github.com/abulmo/edax-reversi)（Richard Delorme・奥原俊彦、GPL-3.0）の `board.c`（`edge_stability_init`・`get_stable_edge`）を Rust に移植したものです。
//! - 占有マスク `occ = p | o` による索引付けおよび BMI2（`_pext_u64` / `_pdep_u64`）による縦辺のパック／展開は、
//!   [Neural Reversi](https://github.com/natsutteatsuiyone/neural-reversi)（GPL-3.0-or-later）の `stability.rs` に基づいています。

#[repr(align(64))]
struct Align64<T>(T);

const FILE_A: u64 = 0x0101_0101_0101_0101;
const FILE_H: u64 = 0x8080_8080_8080_8080;
#[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
const FILE_A_INNER: u64 = 0x0001_0101_0101_0100;
#[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
const FILE_H_INNER: u64 = 0x0080_8080_8080_8000;

/// 探索実行時の初期化コストをなくすため、コンパイル時に事前計算しておく 65,536 エントリの辺確定石テーブルです。
/// 辺の占有マスク（`p | o`、8 ビット）と自分の石配置（`p`、8 ビット）の組 `(occ << 8) | p` を
/// インデックスとして、確定石のビットマスクを返します。
static EDGE_STABILITY: Align64<[u8; 256 * 256]> = Align64(edge_stability_table());

#[inline(always)]
const fn edge_index(player_edge: u32, opponent_edge: u32) -> usize {
    (((player_edge | opponent_edge) as usize) << 8) | (player_edge as usize)
}

/// 1 次元の辺（8 マス）において、自分（`by_player == true`）または相手が座標 `x` に打った後の石配置を返します。
const fn edge_move(mut p: u32, mut o: u32, x: u32, by_player: bool) -> (u32, u32) {
    let (mover, other) = if by_player {
        (&mut p, &mut o)
    } else {
        (&mut o, &mut p)
    };
    *mover |= 1 << x;
    if x > 1 {
        let mut y = x - 1;
        while y > 0 && *other & (1 << y) != 0 {
            y -= 1;
        }
        if *mover & (1 << y) != 0 {
            let mut y = x - 1;
            while y > 0 && *other & (1 << y) != 0 {
                *other ^= 1 << y;
                *mover ^= 1 << y;
                y -= 1;
            }
        }
    }
    if x < 6 {
        let mut y = x + 1;
        while y < 8 && *other & (1 << y) != 0 {
            y += 1;
        }
        if y < 8 && *mover & (1 << y) != 0 {
            let mut y = x + 1;
            while y < 8 && *other & (1 << y) != 0 {
                *other ^= 1 << y;
                *mover ^= 1 << y;
                y += 1;
            }
        }
    }
    (p, o)
}

/// 辺上の空きマスを自分・相手問わずどのような順番で埋めていっても最後まで自分の石のまま残る石を「確定石」とし、
/// 空きマス数が 0 から 8 の順に動的計画法でテーブルを構築します。
/// （辺の石が裏返るのは同じ辺上の空きマスに打たれたときだけなので、辺単体で確定石を正確に判定できます。）
const fn edge_stability_table() -> [u8; 256 * 256] {
    let mut table = [0u8; 256 * 256];
    let mut empties = 0;
    while empties <= 8 {
        let mut p = 0u32;
        while p < 256 {
            let mut o = 0u32;
            while o < 256 {
                let empty = !(p | o) & 0xff;
                if p & o == 0 && empty.count_ones() == empties {
                    let mut stable = p;
                    let mut x = 0;
                    while x < 8 {
                        if empty & (1 << x) != 0 {
                            let (cp, co) = edge_move(p, o, x, true);
                            stable &= table[edge_index(cp, co)] as u32;
                            let (cp, co) = edge_move(p, o, x, false);
                            stable &= table[edge_index(cp, co)] as u32;
                        }
                        x += 1;
                    }
                    table[edge_index(p, o)] = stable as u8;
                }
                o += 1;
            }
            p += 1;
        }
        empties += 1;
    }
    table
}

/// A 列の確定石（`x` の 8 ビット）を A 列のビットボード位置へ展開します。
/// BMI2 有効時は `pack_a1a8` と同じ `FILE_A` を再利用してシフトとマスクを省きます（隅のビットは上下辺と一致）。
#[inline(always)]
fn unpack_a(x: u8) -> u64 {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    {
        // SAFETY: BMI2 有効時のみコンパイルされます。
        unsafe { std::arch::x86_64::_pdep_u64(u64::from(x), FILE_A) }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
    {
        ((x as u64) & 0x7e).wrapping_mul(0x0000_0408_1020_4080) & FILE_A_INNER
    }
}

/// H 列の確定石（`x` の 8 ビット）を H 列のビットボード位置へ展開します。
#[inline(always)]
fn unpack_h(x: u8) -> u64 {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    {
        // SAFETY: BMI2 有効時のみコンパイルされます。
        unsafe { std::arch::x86_64::_pdep_u64(u64::from(x), FILE_H) }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
    {
        ((x as u64) & 0x7e).wrapping_mul(0x0002_0408_1020_4000) & FILE_H_INNER
    }
}

/// A1..A8 列の 8 ビットを 1 バイトのインデックス（0..256）へ詰めます。
#[inline(always)]
fn pack_a1a8(x: u64) -> u8 {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    {
        // SAFETY: BMI2 有効時のみコンパイルされます。
        unsafe { std::arch::x86_64::_pext_u64(x, FILE_A) as u8 }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
    {
        ((x & FILE_A).wrapping_mul(0x0102_0408_1020_4080) >> 56) as u8
    }
}

/// H1..H8 列の 8 ビットを 1 バイトのインデックス（0..256）へ詰めます。
#[inline(always)]
fn pack_h1h8(x: u64) -> u8 {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    {
        // SAFETY: BMI2 有効時のみコンパイルされます。
        unsafe { std::arch::x86_64::_pext_u64(x, FILE_H) as u8 }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
    {
        ((x & FILE_H).wrapping_mul(0x0002_0408_1020_4081) >> 56) as u8
    }
}

#[inline(always)]
fn lookup_edge(player_edge: u8, occ_edge: u8) -> u8 {
    let idx = (usize::from(occ_edge) << 8) | usize::from(player_edge);
    // SAFETY: `idx < 65536 == EDGE_STABILITY.0.len()` が常に成り立ちます。
    unsafe { *EDGE_STABILITY.0.get_unchecked(idx) }
}

/// 上下左右 4 辺の確定石を `EDGE_STABILITY` テーブルから引き、1 つのビットボードに合成して返します。
/// `occ` は両者の石の論理和（`player | opponent`）を渡します。
#[inline(always)]
pub(crate) fn get_stable_edge(player: u64, occ: u64) -> u64 {
    u64::from(lookup_edge(player as u8, occ as u8))
        | (u64::from(lookup_edge((player >> 56) as u8, (occ >> 56) as u8)) << 56)
        | unpack_a(lookup_edge(pack_a1a8(player), pack_a1a8(occ)))
        | unpack_h(lookup_edge(pack_h1h8(player), pack_h1h8(occ)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[inline(always)]
    fn x_to_bit(x: i32) -> i32 {
        1 << x
    }

    fn find_edge_stable(old_p: i32, old_o: i32, mut stable: i32) -> i32 {
        let empties = !(old_p | old_o) & 0xff;
        stable &= old_p;
        if stable == 0 || empties == 0 {
            return stable;
        }
        for x in 0..8 {
            if empties & x_to_bit(x) != 0 {
                let mut o = old_o;
                let mut p = old_p | x_to_bit(x);
                if x > 1 {
                    let mut y = x - 1;
                    while y > 0 && (o & x_to_bit(y)) != 0 {
                        y -= 1;
                    }
                    if p & x_to_bit(y) != 0 {
                        y = x - 1;
                        while y > 0 && (o & x_to_bit(y)) != 0 {
                            o ^= x_to_bit(y);
                            p ^= x_to_bit(y);
                            y -= 1;
                        }
                    }
                }
                if x < 6 {
                    let mut y = x + 1;
                    while y < 8 && (o & x_to_bit(y)) != 0 {
                        y += 1;
                    }
                    if y < 8 && p & x_to_bit(y) != 0 {
                        y = x + 1;
                        while y < 8 && (o & x_to_bit(y)) != 0 {
                            o ^= x_to_bit(y);
                            p ^= x_to_bit(y);
                            y += 1;
                        }
                    }
                }
                stable = find_edge_stable(p, o, stable);
                if stable == 0 {
                    return stable;
                }

                p = old_p;
                o = old_o | x_to_bit(x);
                if x > 1 {
                    let mut y = x - 1;
                    while y > 0 && (p & x_to_bit(y)) != 0 {
                        y -= 1;
                    }
                    if o & x_to_bit(y) != 0 {
                        y = x - 1;
                        while y > 0 && (p & x_to_bit(y)) != 0 {
                            o ^= x_to_bit(y);
                            p ^= x_to_bit(y);
                            y -= 1;
                        }
                    }
                }
                if x < 6 {
                    let mut y = x + 1;
                    while y < 8 && (p & x_to_bit(y)) != 0 {
                        y += 1;
                    }
                    if y < 8 && o & x_to_bit(y) != 0 {
                        y = x + 1;
                        while y < 8 && (p & x_to_bit(y)) != 0 {
                            o ^= x_to_bit(y);
                            p ^= x_to_bit(y);
                            y += 1;
                        }
                    }
                }
                stable = find_edge_stable(p, o, stable);
                if stable == 0 {
                    return stable;
                }
            }
        }
        stable
    }

    #[test]
    fn compile_time_table_matches_reference_recursion() {
        for p in 0..256 {
            for o in 0..256 {
                if p & o != 0 {
                    continue;
                }
                let expected = find_edge_stable(p, o, p) as u8;
                assert_eq!(
                    lookup_edge(p as u8, (p | o) as u8),
                    expected,
                    "p={p:#x} o={o:#x}"
                );
            }
        }
    }
}
