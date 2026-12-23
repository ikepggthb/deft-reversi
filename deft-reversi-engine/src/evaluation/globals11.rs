//! 11 種の O(1) 大域特徴（合法手数×2・石数・境界石×2・潜在着手数×2・隅×2・辺確定石×2）を
//! 固定小数点（`1.0 == 1024`, Q10）で高速計算する共通ヘルパーです。
use crate::{Board, board::edge_stability::get_stable_edge};

pub const GLOBALS11_COUNT: usize = 11;
pub const GLOBALS11_Q_SHIFT: i32 = 10;
pub const GLOBALS11_Q_SCALE: i32 = 1 << GLOBALS11_Q_SHIFT;

const GLOBAL_Q127: [i16; 128] = {
    let mut t = [0i16; 128];
    let mut g = 0;
    while g < 128 {
        t[g] = ((g as i32 * GLOBALS11_Q_SCALE + 63) / 127) as i16;
        g += 1;
    }
    t
};

const GLOBAL_Q28: [i16; 29] = {
    let mut t = [0i16; 29];
    let mut se = 0;
    while se <= 28 {
        t[se] = ((se as i32 * GLOBALS11_Q_SCALE + 14) / 28) as i16;
        se += 1;
    }
    t
};

#[inline(always)]
fn adj8(b: u64) -> u64 {
    const NOT_A: u64 = 0xfefe_fefe_fefe_fefe;
    const NOT_H: u64 = 0x7f7f_7f7f_7f7f_7f7f;
    let lr = ((b & NOT_H) << 1) | ((b & NOT_A) >> 1);
    let h = b | lr;
    lr | (h << 8) | (h >> 8)
}

/// 盤面と計算済み合法手数（`my_m`, `opp_m`）から 11 種の大域特徴を Q10（`0..=1024`）で返します。
#[inline(always)]
pub(crate) fn compute_globals11_q10(board: &Board, my_m: u32, opp_m: u32) -> [i16; GLOBALS11_COUNT] {
    let p = board.player_bits();
    let o = board.opponent_bits();
    let occ = p | o;
    let empty = !occ;
    let adj_e = adj8(empty);
    let own_d = p.count_ones();
    let my_f = (p & adj_e).count_ones();
    let op_f = (o & adj_e).count_ones();
    let my_pm = (empty & adj8(o)).count_ones();
    let op_pm = (empty & adj8(p)).count_ones();
    const CORNERS: u64 = 0x8100_0000_0000_0081;
    let my_c = (p & CORNERS).count_ones();
    let op_c = (o & CORNERS).count_ones();
    let my_se = get_stable_edge(p, occ).count_ones();
    let op_se = get_stable_edge(o, occ).count_ones();

    let i0 = (my_m * 4).min(127) as usize;
    let i1 = (opp_m * 4).min(127) as usize;
    let i2 = (own_d * 2).min(127) as usize;
    let i3 = (my_f * 4).min(127) as usize;
    let i4 = (op_f * 4).min(127) as usize;
    let i5 = (my_pm * 4).min(127) as usize;
    let i6 = (op_pm * 4).min(127) as usize;
    let i9 = my_se.min(28) as usize;
    let i10 = op_se.min(28) as usize;

    [
        GLOBAL_Q127[i0],
        GLOBAL_Q127[i1],
        GLOBAL_Q127[i2],
        GLOBAL_Q127[i3],
        GLOBAL_Q127[i4],
        GLOBAL_Q127[i5],
        GLOBAL_Q127[i6],
        (my_c as i16) << 8,
        (op_c as i16) << 8,
        GLOBAL_Q28[i9],
        GLOBAL_Q28[i10],
    ]
}

/// `Ord-1 / Ord-2 / Ord-3` 終盤軽量オーダリング専用ヘッド（`use_pen == false` 用）。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EndgameOrderingHead {
    /// `0` = 無効（フル評価へフォールバック）, `1` = Ord-1 (8d skip + 11 globals),
    /// `2` = Ord-2 (全埋め込み次元 + 11 globals), `3` = Ord-3 (Pairwise 和 + 8d skip + 11 globals, W2 省略)
    pub mode: u8,
    /// 各特徴量の重み（Q10: `1.0 == 1024`）。
    pub weights: Vec<i16>,
    /// バイアス（1/128 石単位）。
    pub bias: i32,
}

impl EndgameOrderingHead {
    pub fn from_f32(mode: u8, weights: &[f32], bias: f32) -> Self {
        let q_w: Vec<i16> = weights
            .iter()
            .map(|&x| (x * 1024.0).round().clamp(-32767.0, 32767.0) as i16)
            .collect();
        let q_b = (bias * 128.0).round().clamp(-1_000_000.0, 1_000_000.0) as i32;
        Self {
            mode,
            weights: q_w,
            bias: q_b,
        }
    }

    pub fn write(&self, mut out: impl std::io::Write) -> std::io::Result<()> {
        out.write_all(&[self.mode])?;
        out.write_all(&(self.weights.len() as u16).to_le_bytes())?;
        out.write_all(&self.bias.to_le_bytes())?;
        for &w in &self.weights {
            out.write_all(&w.to_le_bytes())?;
        }
        Ok(())
    }

    pub fn read(mut input: impl std::io::Read) -> std::io::Result<Self> {
        let mut hdr = [0u8; 7];
        input.read_exact(&mut hdr)?;
        let mode = hdr[0];
        let len = u16::from_le_bytes([hdr[1], hdr[2]]) as usize;
        let bias = i32::from_le_bytes([hdr[3], hdr[4], hdr[5], hdr[6]]);
        let mut raw = vec![0u8; len * 2];
        input.read_exact(&mut raw)?;
        let weights = raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| i16::from_le_bytes(*c))
            .collect();
        Ok(Self {
            mode,
            weights,
            bias,
        })
    }
}
