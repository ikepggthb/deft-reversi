//! 空き 1〜4 マス専用の Null-Window（幅 1 の探索窓）終盤ソルバカーネルです。
//!
//! `node_limit` 未設定時はレジスタ上のカウンタ（[`FastCounter`]）で分岐なしにノード数を計上し、
//! `node_limit` 設定時のみ [`LimitedCounter`] 経由でノード予算・中断フラグを厳密に検査します。
//! AVX2 環境では `BoardFlipCtx` で盤面ブロードキャストを共有した `flip4` / `flip3` を用います。
//!
//! ## 出典
//!
//! - 空き 1〜4 マスの探索構造と `NEIGHBOUR` 表は [Edax](https://github.com/abulmo/edax-reversi)（Richard Delorme・奥原俊彦、GPL-3.0）の `endgame.c` に基づきます。
//! - AVX2 での `flip4` / `flip3` 一括評価とパス経路の `#[cold]` 分離は [Neural Reversi](https://github.com/natsutteatsuiyone/neural-reversi)（GPL-3.0-or-later）の `search/endgame/solve.rs` に基づきます。
use super::*;
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
use crate::board::flip::BoardFlipCtx;
use crate::board::flip::flip_square;
use crate::board::last::solve_last_one;

const SCORE_MAX: i32 = 64;

/// 空き 1〜4 マスカーネル内のノード計上を単相化するためのトレイトです。
pub(super) trait NodeCounter {
    const FAST: bool = false;
    fn visit(&mut self);
    #[inline(always)]
    fn add(&mut self, delta: u64) {
        for _ in 0..delta {
            self.visit();
        }
    }
}

/// ノード上限なし時の高速カウンタ（分岐ゼロでレジスタまたはローカル変数に直接加算します）。
impl NodeCounter for u64 {
    const FAST: bool = true;
    #[inline(always)]
    fn visit(&mut self) {
        *self += 1;
    }
    #[inline(always)]
    fn add(&mut self, delta: u64) {
        *self += delta;
    }
}

/// ノード上限あり時の厳密カウンタ（`Context::enter` 経由で予算・中断を確認します）。
struct LimitedCounter<'a> {
    context: &'a mut Context,
    failed: bool,
}

impl NodeCounter for LimitedCounter<'_> {
    #[inline(always)]
    fn visit(&mut self) {
        if !self.failed && self.context.enter().is_err() {
            self.failed = true;
        }
    }
}

/// 4 マス番号（各 0..64）を 1 本の `u32` レジスタへ詰めます。
/// `solve4` / `solve3` の引数数を 5 個に収め、System V ABI のスタック退避をなくします。
#[inline(always)]
fn pack4(x1: usize, x2: usize, x3: usize, x4: usize) -> u32 {
    (x1 as u32) | ((x2 as u32) << 8) | ((x3 as u32) << 16) | ((x4 as u32) << 24)
}

#[cfg(not(target_feature = "avx2"))]
#[inline(always)]
fn pack3(x1: usize, x2: usize, x3: usize) -> u32 {
    (x1 as u32) | ((x2 as u32) << 8) | ((x3 as u32) << 16)
}

/// ノード上限なし時の空き 4 マス高速エントリポイントです（`Result` や `Context` 参照を省きます）。
#[inline(always)]
pub(super) fn solve_four_fast(
    board: Board,
    alpha: i32,
    sq1: usize,
    sq2: usize,
    sq3: usize,
    sq4: usize,
    nodes: &mut u64,
) -> i32 {
    solve4(
        board.player_bits(),
        board.opponent_bits(),
        alpha,
        pack4(sq1, sq2, sq3, sq4),
        nodes,
    )
}

impl Context {
    /// 事前ソート・パリティ整列済みの 4 マス `(sq1, sq2, sq3, sq4)` で空き 4 マスカーネルを実行します。
    #[inline(always)]
    pub(super) fn solve_four_sorted(
        &mut self,
        board: Board,
        alpha: i32,
        sq1: usize,
        sq2: usize,
        sq3: usize,
        sq4: usize,
    ) -> Result<i32, Aborted> {
        if !self.node_limited {
            let mut nodes = 0u64;
            let score = solve_four_fast(board, alpha, sq1, sq2, sq3, sq4, &mut nodes);
            self.stats.nodes += nodes;
            Ok(score)
        } else {
            self.solve_four_limited(board, alpha, sq1, sq2, sq3, sq4)
        }
    }

    #[cold]
    #[inline(never)]
    fn solve_four_limited(
        &mut self,
        board: Board,
        alpha: i32,
        sq1: usize,
        sq2: usize,
        sq3: usize,
        sq4: usize,
    ) -> Result<i32, Aborted> {
        let mut counter = LimitedCounter {
            context: self,
            failed: false,
        };
        let score = solve4(
            board.player_bits(),
            board.opponent_bits(),
            alpha,
            pack4(sq1, sq2, sq3, sq4),
            &mut counter,
        );
        if counter.failed {
            Err(Aborted)
        } else {
            Ok(score)
        }
    }
}

/// `pos` の周囲 1 マス（挟み得る 8 近傍）を立てたビットマスクです。
///
/// 参考: <https://eukaryote.hateblo.jp/entry/2020/04/26/031246>
#[rustfmt::skip]
const NEIGHBOUR: [u64; 64] = [
    0x0000000000000302, 0x0000000000000604, 0x0000000000000e0a, 0x0000000000001c14, 0x0000000000003828, 0x0000000000007050, 0x0000000000006020, 0x000000000000c040,
    0x0000000000030200, 0x0000000000060400, 0x00000000000e0a00, 0x00000000001c1400, 0x0000000000382800, 0x0000000000705000, 0x0000000000602000, 0x0000000000c04000,
    0x0000000003020300, 0x0000000006040600, 0x000000000e0a0e00, 0x000000001c141c00, 0x0000000038283800, 0x0000000070507000, 0x0000000060206000, 0x00000000c040c000,
    0x0000000302030000, 0x0000000604060000, 0x0000000e0a0e0000, 0x0000001c141c0000, 0x0000003828380000, 0x0000007050700000, 0x0000006020600000, 0x000000c040c00000,
    0x0000030203000000, 0x0000060406000000, 0x00000e0a0e000000, 0x00001c141c000000, 0x0000382838000000, 0x0000705070000000, 0x0000602060000000, 0x0000c040c0000000,
    0x0003020300000000, 0x0006040600000000, 0x000e0a0e00000000, 0x001c141c00000000, 0x0038283800000000, 0x0070507000000000, 0x0060206000000000, 0x00c040c000000000,
    0x0002030000000000, 0x0004060000000000, 0x000a0e0000000000, 0x00141c0000000000, 0x0028380000000000, 0x0050700000000000, 0x0020600000000000, 0x0040c00000000000,
    0x0203000000000000, 0x0406000000000000, 0x0a0e000000000000, 0x141c000000000000, 0x2838000000000000, 0x5070000000000000, 0x2060000000000000, 0x40c0000000000000,
];

#[inline(always)]
fn has_neighbour(bits: u64, sq: usize) -> bool {
    debug_assert!(sq < 64);
    // SAFETY: `sq < 64` が常に成り立ちます。
    (bits & unsafe { *NEIGHBOUR.get_unchecked(sq) }) != 0
}

/// 与えられた手番石数と残り空きマス数 `n_empties` から、両者パス終局時の石差スコアを計算します。
#[inline(always)]
fn solve_score_bits(player: u64, n_empties: i32) -> i32 {
    let diff = 2 * player.count_ones() as i32 - 64 + n_empties;
    if diff > 0 {
        diff + n_empties
    } else if diff < 0 {
        diff - n_empties
    } else {
        0
    }
}

/// 空き 1 マスの最終局面を Null-Window（`[alpha, alpha + 1]`）で解きます。
#[inline(always)]
fn solve1<C: NodeCounter>(player: u64, alpha: i32, pos: usize, counter: &mut C) -> i32 {
    counter.visit();
    solve_last_one(player, alpha, pos)
}

/// 空き 2 マスの盤面を NegaAlpha 1 段で解きます。
#[inline(always)]
fn solve2<C: NodeCounter>(
    player: u64,
    opponent: u64,
    alpha: i32,
    x1: usize,
    x2: usize,
    counter: &mut C,
) -> i32 {
    debug_assert_eq!((player | opponent).count_zeros(), 2);
    counter.visit();

    let beta = alpha + 1;

    if has_neighbour(opponent, x1) {
        let flip = flip_square(x1, player, opponent);
        if flip != 0 {
            let best = -solve1(opponent ^ flip, -beta, x2, counter);
            if best >= beta {
                return best;
            }
            if has_neighbour(opponent, x2) {
                let flip2 = flip_square(x2, player, opponent);
                if flip2 != 0 {
                    let score = -solve1(opponent ^ flip2, -beta, x1, counter);
                    return score.max(best);
                }
            }
            return best;
        }
    }

    if has_neighbour(opponent, x2) {
        let flip = flip_square(x2, player, opponent);
        if flip != 0 {
            return -solve1(opponent ^ flip, -beta, x1, counter);
        }
    }

    solve2_pass(player, opponent, alpha, x1, x2, counter)
}

/// 空き 2 マスで手番側に合法手がなかった場合のパス経路です。
/// `solve2` は `solve3` 内へ 3 回インライン展開されるため、パス経路を分離して `solve3` のコードサイズを半減させます。
#[cold]
#[inline(never)]
fn solve2_pass<C: NodeCounter>(
    player: u64,
    opponent: u64,
    alpha: i32,
    x1: usize,
    x2: usize,
    counter: &mut C,
) -> i32 {
    counter.visit();

    if has_neighbour(player, x1) {
        let flip = flip_square(x1, opponent, player);
        if flip != 0 {
            let best = solve1(player ^ flip, alpha, x2, counter);
            if best <= alpha {
                return best;
            }
            if has_neighbour(player, x2) {
                let flip2 = flip_square(x2, opponent, player);
                if flip2 != 0 {
                    let score = solve1(player ^ flip2, alpha, x1, counter);
                    return score.min(best);
                }
            }
            return best;
        }
    }

    if has_neighbour(player, x2) {
        let flip = flip_square(x2, opponent, player);
        if flip != 0 {
            return solve1(player ^ flip, alpha, x1, counter);
        }
    }

    solve_score_bits(player, 2)
}

/// 空き 3 マスの盤面を解きます（AVX2 では `flip3` で一括評価します）。
fn solve3<C: NodeCounter>(
    player: u64,
    opponent: u64,
    alpha: i32,
    sqs: u32,
    counter: &mut C,
) -> i32 {
    if C::FAST {
        // インライン展開された `solve2` / `solve1` のノード加算をローカルレジスタに集約し、
        // `solve3` 終了時に 1 回だけ書き戻すことでメモリ RMW（`incq (%reg)`）を大幅に削減します。
        let mut local_nodes = 0u64;
        let score = solve3_body(player, opponent, alpha, sqs, &mut local_nodes);
        counter.add(local_nodes);
        return score;
    }
    solve3_body(player, opponent, alpha, sqs, counter)
}

#[inline(always)]
fn solve3_body<C: NodeCounter>(
    player: u64,
    opponent: u64,
    alpha: i32,
    sqs: u32,
    counter: &mut C,
) -> i32 {
    counter.visit();
    let x1 = (sqs & 0xff) as usize;
    let x2 = ((sqs >> 8) & 0xff) as usize;
    let x3 = ((sqs >> 16) & 0xff) as usize;
    let beta = alpha + 1;
    let mut best = -SCORE_MAX - 1;

    #[cfg(target_feature = "avx2")]
    {
        let (f1, f2, f3) = BoardFlipCtx::new(player, opponent).flip3(x1, x2, x3);
        if f1 != 0 {
            best = -solve2(
                opponent ^ f1,
                player ^ (f1 | (1u64 << x1)),
                -beta,
                x2,
                x3,
                counter,
            );
            if best >= beta {
                return best;
            }
        }
        if f2 != 0 {
            let score = -solve2(
                opponent ^ f2,
                player ^ (f2 | (1u64 << x2)),
                -beta,
                x1,
                x3,
                counter,
            );
            if score >= beta {
                return score;
            }
            best = best.max(score);
        }
        if f3 != 0 {
            let score = -solve2(
                opponent ^ f3,
                player ^ (f3 | (1u64 << x3)),
                -beta,
                x1,
                x2,
                counter,
            );
            return best.max(score);
        }
        if best != -SCORE_MAX - 1 {
            return best;
        }

        solve3_pass(player, opponent, alpha, sqs, counter)
    }

    #[cfg(not(target_feature = "avx2"))]
    {
        for (x, y, z) in [(x1, x2, x3), (x2, x1, x3), (x3, x1, x2)] {
            if !has_neighbour(opponent, x) {
                continue;
            }
            let f = flip_square(x, player, opponent);
            if f == 0 {
                continue;
            }
            let score = -solve2(
                opponent ^ f,
                player ^ (f | (1u64 << x)),
                -beta,
                y,
                z,
                counter,
            );
            if score >= beta {
                return score;
            }
            best = best.max(score);
        }
        if best != -SCORE_MAX - 1 {
            return best;
        }
        solve3_pass(player, opponent, alpha, sqs, counter)
    }
}

/// 空き 3 マスで手番側に合法手がなかった場合のパス経路です。
/// ホットパスのコードサイズ肥大とレジスタスピルを防ぐため `#[cold] #[inline(never)]` で分離しています。
#[cold]
#[inline(never)]
fn solve3_pass<C: NodeCounter>(
    player: u64,
    opponent: u64,
    alpha: i32,
    sqs: u32,
    counter: &mut C,
) -> i32 {
    counter.visit();
    let x1 = (sqs & 0xff) as usize;
    let x2 = ((sqs >> 8) & 0xff) as usize;
    let x3 = ((sqs >> 16) & 0xff) as usize;
    let mut passed_best = SCORE_MAX + 1;

    #[cfg(target_feature = "avx2")]
    {
        let (o1, o2, o3) = BoardFlipCtx::new(opponent, player).flip3(x1, x2, x3);
        if o1 != 0 {
            passed_best = solve2(
                player ^ o1,
                opponent ^ (o1 | (1u64 << x1)),
                alpha,
                x2,
                x3,
                counter,
            );
            if passed_best <= alpha {
                return passed_best;
            }
        }
        if o2 != 0 {
            let score = solve2(
                player ^ o2,
                opponent ^ (o2 | (1u64 << x2)),
                alpha,
                x1,
                x3,
                counter,
            );
            if score <= alpha {
                return score;
            }
            passed_best = passed_best.min(score);
        }
        if o3 != 0 {
            let score = solve2(
                player ^ o3,
                opponent ^ (o3 | (1u64 << x3)),
                alpha,
                x1,
                x2,
                counter,
            );
            return passed_best.min(score);
        }
    }

    #[cfg(not(target_feature = "avx2"))]
    {
        for (x, y, z) in [(x1, x2, x3), (x2, x1, x3), (x3, x1, x2)] {
            if !has_neighbour(player, x) {
                continue;
            }
            let f = flip_square(x, opponent, player);
            if f == 0 {
                continue;
            }
            let score = solve2(
                player ^ f,
                opponent ^ (f | (1u64 << x)),
                alpha,
                y,
                z,
                counter,
            );
            if score <= alpha {
                return score;
            }
            passed_best = passed_best.min(score);
        }
    }

    if passed_best != SCORE_MAX + 1 {
        passed_best
    } else {
        solve_score_bits(player, 3)
    }
}

/// 空き 4 マスの盤面を解きます（呼び出し元の `enter` でノード計上済み、確定石カットは呼び出し元で実施）。
fn solve4<C: NodeCounter>(
    player: u64,
    opponent: u64,
    alpha: i32,
    sqs: u32,
    counter: &mut C,
) -> i32 {
    let x1 = (sqs & 0xff) as usize;
    let x2 = ((sqs >> 8) & 0xff) as usize;
    let x3 = ((sqs >> 16) & 0xff) as usize;
    let x4 = (sqs >> 24) as usize;
    let beta = alpha + 1;
    let mut best = -SCORE_MAX - 1;

    #[cfg(target_feature = "avx2")]
    {
        let (f1, f2, f3, f4) = BoardFlipCtx::new(player, opponent).flip4(x1, x2, x3, x4);
        if f1 != 0 {
            best = -solve3(
                opponent ^ f1,
                player ^ (f1 | (1u64 << x1)),
                -beta,
                sqs >> 8,
                counter,
            );
            if best >= beta {
                return best;
            }
        }
        if f2 != 0 {
            let score = -solve3(
                opponent ^ f2,
                player ^ (f2 | (1u64 << x2)),
                -beta,
                (sqs & 0xff) | ((sqs >> 8) & 0x00ff_ff00),
                counter,
            );
            if score >= beta {
                return score;
            }
            best = best.max(score);
        }
        if f3 != 0 {
            let score = -solve3(
                opponent ^ f3,
                player ^ (f3 | (1u64 << x3)),
                -beta,
                (sqs & 0xffff) | ((sqs >> 8) & 0x00ff_0000),
                counter,
            );
            if score >= beta {
                return score;
            }
            best = best.max(score);
        }
        if f4 != 0 {
            let score = -solve3(
                opponent ^ f4,
                player ^ (f4 | (1u64 << x4)),
                -beta,
                sqs,
                counter,
            );
            return best.max(score);
        }
        if best != -SCORE_MAX - 1 {
            return best;
        }
        solve4_pass(player, opponent, alpha, sqs, counter)
    }

    #[cfg(not(target_feature = "avx2"))]
    {
        for (x, y, z, w) in [
            (x1, x2, x3, x4),
            (x2, x1, x3, x4),
            (x3, x1, x2, x4),
            (x4, x1, x2, x3),
        ] {
            if !has_neighbour(opponent, x) {
                continue;
            }
            let f = flip_square(x, player, opponent);
            if f == 0 {
                continue;
            }
            let score = -solve3(
                opponent ^ f,
                player ^ (f | (1u64 << x)),
                -beta,
                pack3(y, z, w),
                counter,
            );
            if score >= beta {
                return score;
            }
            best = best.max(score);
        }
        if best != -SCORE_MAX - 1 {
            return best;
        }
        solve4_pass(player, opponent, alpha, sqs, counter)
    }
}

/// 空き 4 マスで手番側に合法手がなかった場合のパス経路です。
/// ホットパスでのレジスタスピルを防ぐため `#[cold] #[inline(never)]` で分離しています。
#[cold]
#[inline(never)]
fn solve4_pass<C: NodeCounter>(
    player: u64,
    opponent: u64,
    alpha: i32,
    sqs: u32,
    counter: &mut C,
) -> i32 {
    counter.visit();
    let x1 = (sqs & 0xff) as usize;
    let x2 = ((sqs >> 8) & 0xff) as usize;
    let x3 = ((sqs >> 16) & 0xff) as usize;
    let x4 = (sqs >> 24) as usize;
    let mut passed_best = SCORE_MAX + 1;

    #[cfg(target_feature = "avx2")]
    {
        let (o1, o2, o3, o4) = BoardFlipCtx::new(opponent, player).flip4(x1, x2, x3, x4);
        if o1 != 0 {
            passed_best = solve3(
                player ^ o1,
                opponent ^ (o1 | (1u64 << x1)),
                alpha,
                sqs >> 8,
                counter,
            );
            if passed_best <= alpha {
                return passed_best;
            }
        }
        if o2 != 0 {
            let score = solve3(
                player ^ o2,
                opponent ^ (o2 | (1u64 << x2)),
                alpha,
                (sqs & 0xff) | ((sqs >> 8) & 0x00ff_ff00),
                counter,
            );
            if score <= alpha {
                return score;
            }
            passed_best = passed_best.min(score);
        }
        if o3 != 0 {
            let score = solve3(
                player ^ o3,
                opponent ^ (o3 | (1u64 << x3)),
                alpha,
                (sqs & 0xffff) | ((sqs >> 8) & 0x00ff_0000),
                counter,
            );
            if score <= alpha {
                return score;
            }
            passed_best = passed_best.min(score);
        }
        if o4 != 0 {
            let score = solve3(
                player ^ o4,
                opponent ^ (o4 | (1u64 << x4)),
                alpha,
                sqs,
                counter,
            );
            return passed_best.min(score);
        }
    }

    #[cfg(not(target_feature = "avx2"))]
    {
        for (x, y, z, w) in [
            (x1, x2, x3, x4),
            (x2, x1, x3, x4),
            (x3, x1, x2, x4),
            (x4, x1, x2, x3),
        ] {
            if !has_neighbour(player, x) {
                continue;
            }
            let f = flip_square(x, opponent, player);
            if f == 0 {
                continue;
            }
            let score = solve3(
                player ^ f,
                opponent ^ (f | (1u64 << x)),
                alpha,
                pack3(y, z, w),
                counter,
            );
            if score <= alpha {
                return score;
            }
            passed_best = passed_best.min(score);
        }
    }

    if passed_best != SCORE_MAX + 1 {
        passed_best
    } else {
        solve_score_bits(player, 4)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn last_one_bounds_match_full_board_rules() {
        let mut random = 0x0123456789abcdefu64;
        for square in 0..64 {
            let empty = 1u64 << square;
            for _ in 0..128 {
                crate::test_util::xorshift(&mut random);
                let player = random & !empty;
                let board = Board::from_bits(player, !player & !empty).unwrap();
                let expected = if board.get_moves() != 0 {
                    -board.board_after_move(empty).final_score()
                } else if board.get_opponent_moves() != 0 {
                    board
                        .board_after_pass()
                        .board_after_move(empty)
                        .final_score()
                } else {
                    board.final_score()
                };
                let base = 2 * player.count_ones() as i32 - 62;
                for alpha in [
                    -65,
                    -31,
                    -1,
                    0,
                    31,
                    63,
                    64,
                    base - 1,
                    base,
                    expected - 1,
                    expected,
                ] {
                    let actual = solve_last_one(player, alpha, square);
                    if expected <= alpha {
                        assert!(
                            expected <= actual && actual <= alpha,
                            "upper: board={board:?} alpha={alpha} actual={actual} expected={expected}"
                        );
                    } else {
                        assert!(
                            alpha < actual && actual <= expected,
                            "lower: board={board:?} alpha={alpha} actual={actual} expected={expected}"
                        );
                    }
                }
            }
        }
    }
}
