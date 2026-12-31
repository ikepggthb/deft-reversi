//! 終盤軽量オーダリング専用ヘッド（[`EndgameOrderingHead`]：`Ord-1 / Ord-2 / Ord-3`）の定義と直列化です。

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
