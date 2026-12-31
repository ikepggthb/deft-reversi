//! Ymatioun (2025) 式の局面依存 MPC 偏差倍率ネットワーク（`sigma_mult`）。
//!
//! `EvalState` が探索中に差分維持している 3 進パターンインデックスと双方の合法手数・空きマス数・静的評価から、
//! 16 次元 `i16` 埋め込みの加算＋ReLU＋16 要素内積（AVX2 1 レジスタ）で
//! 局面ごとの標準偏差倍率 `mult ∈ [0.15, 5.0]` を高速に推定します。

use crate::{evaluation::pattern_table_sizes, search::ProbCutSigmas};
use std::{
    fs,
    io::{self, Read, Write},
    path::Path,
};

const HIDDEN: usize = 16;
const MIN_MULT: f32 = 0.15;
const MAX_MULT: f32 = 5.0;
/// `16 * i16::MAX * MAX_HEAD_WEIGHT << f32::MAX` を満たし、`f32` 内積の `±inf`/`NaN` 発生を防ぐ上限です。
const MAX_HEAD_WEIGHT: f32 = 1.0e24;

const OFF_EMPTIES: usize = 0; // 61 entries (0..=60)
const OFF_MOB1: usize = 61; // 22 entries (0..=21)
const OFF_MOB2: usize = 83; // 22 entries (0..=21)
const OFF_EVAL: usize = 105; // 32 entries (0..=31)
const GLOBALS_ROWS: usize = 137;

#[repr(C, align(32))]
#[derive(Clone, Copy, Debug)]
struct Row16([i16; HIDDEN]);

#[repr(C, align(32))]
#[derive(Clone, Copy, Debug)]
struct Head16([f32; HIDDEN]);

type PatternSpec = (usize, u16, usize);

/// 実験用の 2 層目（`SL2\0` 拡張ブロック）を示すタグです。`.sm1` の末尾に置きます。
const LAYER2_TAG: &[u8; 4] = b"SL2\0";

/// 実験用: ReLU 後の隠れ層（`acc / 512`）に掛ける 16 → 16 の全結合層（ReLU 付き）です。
#[derive(Clone, Debug)]
struct Layer2 {
    v: [[f32; HIDDEN]; HIDDEN],
    c: [f32; HIDDEN],
}

impl Layer2 {
    fn is_valid(&self) -> bool {
        self.v
            .iter()
            .flatten()
            .chain(&self.c)
            .all(|&w| w.is_finite() && w.abs() <= MAX_HEAD_WEIGHT)
    }
}

/// 局面依存 MPC 倍率モデル。
#[derive(Clone, Debug)]
pub struct SigmaMultModel {
    feature_set: u8,
    head_mode: u8,
    use_eval: bool,
    /// `(pattern_idx, divisor, table_offset)` の組。
    patterns: Vec<PatternSpec>,
    emb: Vec<Row16>,
    head_w: Vec<Head16>,
    /// 実験用の 2 層目（なければ従来の 1 層）。
    layer2: Option<Box<Layer2>>,
    /// 局面倍率適用後に再校正された各選択率ステージの σ 倍率。
    pub sigmas: ProbCutSigmas,
    /// 中盤 ProbCut に適用するか。
    pub apply_midgame: bool,
    /// 終盤完全読み ProbCut に適用するか。
    pub apply_exact: bool,
    /// 再校正済みの `sigmas` を使うか（false ならモデル側の既存 `sigmas` を維持）。
    pub use_recal_sigmas: bool,
    /// 全体の追加スケーリング係数（既定 1.0）。
    pub scale: f64,
}

fn patterns_for_set(feature_set: u8) -> io::Result<(Vec<PatternSpec>, usize)> {
    let sizes = pattern_table_sizes();
    let specs: Vec<PatternSpec> = match feature_set {
        0 => vec![],
        1 => vec![(0, 9, 6561), (1, 9, 6561), (2, 1, 6561), (3, 1, 6561)],
        2 => vec![
            (0, 9, 6561),
            (1, 9, 6561),
            (2, 1, 6561),
            (3, 1, 6561),
            (8, 3, 19683),
            (5, 1, 19683),
        ],
        3 => vec![
            (0, 9, 6561),
            (1, 9, 6561),
            (2, 1, 6561),
            (3, 1, 6561),
            (8, 1, 59049),
            (11, 1, 59049),
        ],
        4 => vec![
            (0, 1, 59049),
            (1, 1, 59049),
            (2, 1, 6561),
            (3, 1, 6561),
            (8, 1, 59049),
            (11, 1, 59049),
        ],
        5 => (0..14).map(|p| (p, 1, sizes[p])).collect(),
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unknown sigma_mult feature_set {feature_set}"),
            ));
        }
    };
    let mut out = Vec::with_capacity(specs.len());
    let mut off = GLOBALS_ROWS;
    for (p, div, sz) in specs {
        out.push((p, div, off));
        off += sz;
    }
    Ok((out, off))
}

/// `head_mode` ID ごとのヘッド数を返します（未知の ID は `None`）。
///
/// - `0`: 中盤 1 ＋ 終盤 1、`1`: 中盤偶奇 2 ＋ 終盤偶奇 2、`2`: 中盤 `d=4..=10` の 7 ＋ 終盤偶奇 2、
///   `3`: 共有 1、`4`: 浅探索偶奇 2、`5`: `2` の各ヘッドを空きマス数 3 段階に分けた 27。
pub fn head_count(head_mode: u8) -> Option<usize> {
    match head_mode {
        0 => Some(2),
        1 => Some(4),
        2 => Some(9),
        3 => Some(1),
        4 => Some(2),
        5 => Some(PHASE_BUCKETS * 9),
        _ => None,
    }
}

/// `head_mode = 5` の空きマス数の段階数です。
const PHASE_BUCKETS: usize = 3;

/// `head_mode = 5` で使う空きマス数の段階（`0..PHASE_BUCKETS`）です。
///
/// 中盤は `e <= 25` / `26..=38` / `e >= 39`、終盤完全読みは `e <= 14` / `15..=17` / `e >= 18` で分けます
/// （学習データの空きマス数がほぼ均等に分かれる境目です）。
#[inline(always)]
fn phase_bucket(exact: bool, empties: u8) -> usize {
    let (lo, hi) = if exact { (14, 17) } else { (25, 38) };
    usize::from(empties > lo) + usize::from(empties > hi)
}

/// 学習器とエンジンで共有するヘッド番号の計算です。
///
/// `depth` は中盤なら深い探索の深さ、終盤完全読みなら空きマス数、`shallow` は浅い探索の深さです。
#[inline(always)]
pub fn head_index(head_mode: u8, exact: bool, depth: u8, shallow: u8, empties: u8) -> usize {
    let per_depth = || {
        if exact {
            7 + usize::from(shallow & 1)
        } else if depth <= 10 {
            usize::from(depth.saturating_sub(4))
        } else {
            // d=9 (odd) is head 5, d=10 (even) is head 6.
            6 - usize::from(depth & 1)
        }
    };
    match head_mode {
        0 => usize::from(exact),
        1 => {
            if exact {
                2 + usize::from(shallow & 1)
            } else {
                usize::from(depth & 1)
            }
        }
        2 => per_depth(),
        3 => 0,
        4 => usize::from(shallow & 1),
        5 => {
            // 中盤 7 ヘッド × 3 段階（0..21）、終盤偶奇 2 ヘッド × 3 段階（21..27）。
            let bucket = phase_bucket(exact, empties);
            if exact {
                7 * PHASE_BUCKETS + bucket * 2 + usize::from(shallow & 1)
            } else {
                bucket * 7 + per_depth()
            }
        }
        _ => 0,
    }
}

impl SigmaMultModel {
    /// `.sm1` バイナリファイルから局面依存 MPC 倍率モデルを読み込みます。
    pub fn from_file(path: impl AsRef<Path>) -> io::Result<Self> {
        let data = fs::read(path)?;
        Self::from_bytes(&data)
    }

    /// バイト列から `.sm1` モデルを復元します。
    pub fn from_bytes(mut bytes: &[u8]) -> io::Result<Self> {
        let mut magic = [0u8; 4];
        bytes.read_exact(&mut magic)?;
        if &magic != b"SM1\0" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid SM1 magic header",
            ));
        }
        let mut meta = [0u8; 4];
        bytes.read_exact(&mut meta)?;
        let [feature_set, head_mode, use_eval, hidden] = meta;
        let Some(expected_heads) = head_count(head_mode) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unknown sigma_mult head_mode {head_mode}"),
            ));
        };
        if use_eval > 1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid use_eval flag {use_eval}"),
            ));
        }
        if usize::from(hidden) != HIDDEN {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported hidden dim {hidden}, expected {HIDDEN}"),
            ));
        }
        let mut u32_buf = [0u8; 4];
        bytes.read_exact(&mut u32_buf)?;
        let n_heads = u32::from_le_bytes(u32_buf) as usize;
        bytes.read_exact(&mut u32_buf)?;
        let total_rows = u32::from_le_bytes(u32_buf) as usize;

        let (patterns, expected_rows) = patterns_for_set(feature_set)?;
        if total_rows != expected_rows {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("row count mismatch: got {total_rows}, expected {expected_rows}"),
            ));
        }
        if n_heads != expected_heads {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("head count mismatch: got {n_heads}, expected {expected_heads}"),
            ));
        }

        let mut sigmas_mid = [0.0f64; 5];
        let mut sigmas_ex = [0.0f64; 5];
        let mut f64_buf = [0u8; 8];
        for s in &mut sigmas_mid {
            bytes.read_exact(&mut f64_buf)?;
            *s = f64::from_le_bytes(f64_buf);
        }
        for s in &mut sigmas_ex {
            bytes.read_exact(&mut f64_buf)?;
            *s = f64::from_le_bytes(f64_buf);
        }
        let sigmas = ProbCutSigmas {
            midgame: sigmas_mid,
            exact: sigmas_ex,
        };
        if !sigmas.is_valid() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid recalibrated probcut sigmas in SM1",
            ));
        }

        let mut emb = Vec::with_capacity(total_rows);
        let mut i16_buf = [0u8; 2];
        for _ in 0..total_rows {
            let mut row = [0i16; HIDDEN];
            for v in &mut row {
                bytes.read_exact(&mut i16_buf)?;
                *v = i16::from_le_bytes(i16_buf);
            }
            emb.push(Row16(row));
        }

        let mut head_w = Vec::with_capacity(n_heads);
        let mut f32_buf = [0u8; 4];
        for _ in 0..n_heads {
            let mut row = [0.0f32; HIDDEN];
            for v in &mut row {
                bytes.read_exact(&mut f32_buf)?;
                let val = f32::from_le_bytes(f32_buf);
                if !val.is_finite() || val.abs() > MAX_HEAD_WEIGHT {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "invalid head weight in SM1 (non-finite or exceeds safe bound)",
                    ));
                }
                *v = val;
            }
            head_w.push(Head16(row));
        }
        let layer2 = if bytes.starts_with(LAYER2_TAG) {
            bytes = &bytes[4..];
            let mut read_f32 = |bytes: &mut &[u8]| -> io::Result<f32> {
                bytes.read_exact(&mut f32_buf)?;
                Ok(f32::from_le_bytes(f32_buf))
            };
            let mut l2 = Layer2 {
                v: [[0.0; HIDDEN]; HIDDEN],
                c: [0.0; HIDDEN],
            };
            for row in &mut l2.v {
                for v in row.iter_mut() {
                    *v = read_f32(&mut bytes)?;
                }
            }
            for v in &mut l2.c {
                *v = read_f32(&mut bytes)?;
            }
            if !l2.is_valid() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid layer2 weight in SM1 (non-finite or exceeds safe bound)",
                ));
            }
            Some(Box::new(l2))
        } else {
            None
        };
        if !bytes.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("trailing {} bytes in SM1 file", bytes.len()),
            ));
        }

        Ok(Self {
            feature_set,
            head_mode,
            use_eval: use_eval != 0,
            patterns,
            emb,
            head_w,
            layer2,
            sigmas,
            apply_midgame: true,
            apply_exact: true,
            use_recal_sigmas: true,
            scale: 1.0,
        })
    }

    /// モデル設定（スケール係数・再校正 σ・ヘッド重み）が探索に使える妥当な値かを検証します。
    pub fn is_valid(&self) -> bool {
        self.scale.is_finite()
            && self.scale > 0.0
            && self.sigmas.is_valid()
            && self.head_w.iter().all(|h| {
                h.0.iter()
                    .all(|&w| w.is_finite() && w.abs() <= MAX_HEAD_WEIGHT)
            })
            && self.layer2.as_ref().is_none_or(|l2| l2.is_valid())
    }

    /// 実行時オーバーライド（適用対象・再校正 σ 利用・追加スケール）が `.sm1` 既定値のままかを返します。
    pub fn has_default_runtime_config(&self) -> bool {
        self.apply_midgame
            && self.apply_exact
            && self.use_recal_sigmas
            && self.scale.to_bits() == 1.0f64.to_bits()
    }

    /// `.sm1` ペイロード本体（ヘッダ＋`sigmas`＋埋め込み＋ヘッド重み）を書き出します。
    fn write_sm1_payload(&self, mut out: impl Write) -> io::Result<()> {
        let n_heads = u32::try_from(self.head_w.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "too many SM1 heads"))?;
        let total_rows = u32::try_from(self.emb.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "too many SM1 rows"))?;
        out.write_all(b"SM1\0")?;
        out.write_all(&[
            self.feature_set,
            self.head_mode,
            u8::from(self.use_eval),
            HIDDEN as u8,
        ])?;
        out.write_all(&n_heads.to_le_bytes())?;
        out.write_all(&total_rows.to_le_bytes())?;
        for s in self
            .sigmas
            .midgame
            .iter()
            .chain(self.sigmas.exact.iter())
        {
            out.write_all(&s.to_le_bytes())?;
        }
        for row in &self.emb {
            for v in row.0 {
                out.write_all(&v.to_le_bytes())?;
            }
        }
        for head in &self.head_w {
            for v in head.0 {
                out.write_all(&v.to_le_bytes())?;
            }
        }
        if let Some(l2) = &self.layer2 {
            out.write_all(LAYER2_TAG)?;
            for v in l2.v.iter().flatten().chain(&l2.c) {
                out.write_all(&v.to_le_bytes())?;
            }
        }
        Ok(())
    }

    /// モデルを `.sm1` バイナリ形式で書き出します（DPR2 への同梱にも使用します）。
    pub fn write_to(&self, out: impl Write) -> io::Result<()> {
        if !self.is_valid() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "sigma_mult model is invalid",
            ));
        }
        if !self.has_default_runtime_config() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "SM1 serialization requires default runtime config (both, recal sigmas, scale=1.0)",
            ));
        }
        self.write_sm1_payload(out)
    }

    /// 現在のモデル内容から `.sm1` 全体の FNV-1a 64bit ダイジェストを算出します。
    fn serialized_hash(&self) -> io::Result<u64> {
        struct FnvWriter(u64);
        impl Write for FnvWriter {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                for &b in buf {
                    self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
                }
                Ok(buf.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let mut hasher = FnvWriter(0xcbf2_9ce4_8422_2325);
        self.write_sm1_payload(&mut hasher)?;
        Ok(hasher.0)
    }

    /// 解析設定の識別子向けに、`sigma_mult` の構成と `.sm1` ダイジェストを安定した順序で書き出します。
    pub(crate) fn write_settings(&self, out: &mut impl std::io::Write) -> io::Result<()> {
        out.write_all(&[
            self.feature_set,
            self.head_mode,
            u8::from(self.use_eval),
            u8::from(self.apply_midgame),
            u8::from(self.apply_exact),
            u8::from(self.use_recal_sigmas),
        ])?;
        out.write_all(&self.scale.to_bits().to_le_bytes())?;
        out.write_all(&self.serialized_hash()?.to_le_bytes())?;
        for value in self.sigmas.midgame.iter().chain(&self.sigmas.exact) {
            out.write_all(&value.to_bits().to_le_bytes())?;
        }
        Ok(())
    }

    #[inline(always)]
    fn head_index(&self, exact: bool, depth: u8, shallow: u8, empties: u8) -> usize {
        head_index(self.head_mode, exact, depth, shallow, empties).min(self.head_w.len() - 1)
    }

    /// 指定局面の標準偏差倍率（`0.15..=5.0`）を返します。
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn multiplier(
        &self,
        empties: u8,
        mob1: usize,
        mob2: usize,
        eval: i32,
        indices: &[u16; 64],
        exact: bool,
        depth: u8,
        shallow: u8,
    ) -> f64 {
        let hd = self.head_index(exact, depth, shallow, empties);
        if let Some(l2) = &self.layer2 {
            return f64::from(self.eval_layer2(l2, empties, mob1, mob2, eval, indices, hd));
        }
        #[cfg(target_feature = "avx2")]
        let m = unsafe { self.eval_avx2(empties, mob1, mob2, eval, indices, hd) };
        #[cfg(not(target_feature = "avx2"))]
        let m = self.eval_scalar(empties, mob1, mob2, eval, indices, hd);
        f64::from(m)
    }

    /// 実験用の 2 層目つきの倍率を求めます（埋め込みの和は [`Self::eval_scalar`] と同じ飽和加算）。
    #[allow(clippy::too_many_arguments)]
    fn eval_layer2(
        &self,
        l2: &Layer2,
        empties: u8,
        mob1: usize,
        mob2: usize,
        eval: i32,
        indices: &[u16; 64],
        hd: usize,
    ) -> f32 {
        let mut acc = [0i16; HIDDEN];
        let mut add = |row: &[i16; HIDDEN]| {
            for k in 0..HIDDEN {
                acc[k] = acc[k].saturating_add(row[k]);
            }
        };
        add(&self.emb[OFF_EMPTIES + usize::from(empties).min(60)].0);
        add(&self.emb[OFF_MOB1 + mob1.min(21)].0);
        add(&self.emb[OFF_MOB2 + mob2.min(21)].0);
        if self.use_eval {
            let eb = (eval.unsigned_abs() as usize).min(63) / 2;
            add(&self.emb[OFF_EVAL + eb].0);
        }
        for &(p, div, off) in &self.patterns {
            for r in 0..4 {
                let idx = off + usize::from(indices[p * 4 + r] / div);
                add(&self.emb[idx].0);
            }
        }
        let mut h = [0.0f32; HIDDEN];
        for k in 0..HIDDEN {
            h[k] = f32::from(acc[k].max(0)) / 512.0;
        }
        // ヘッド重みは 1 層の形式に合わせて `w / 512` で保存しているので、512 を掛け戻す。
        let hw = &self.head_w[hd].0;
        let mut s = 0.0f32;
        for (j, row) in l2.v.iter().enumerate() {
            let mut z = l2.c[j];
            for k in 0..HIDDEN {
                z += row[k] * h[k];
            }
            s += z.max(0.0) * hw[j] * 512.0;
        }
        (1.0 + s).clamp(MIN_MULT, MAX_MULT)
    }

    #[cfg(any(not(target_feature = "avx2"), test))]
    fn eval_scalar(
        &self,
        empties: u8,
        mob1: usize,
        mob2: usize,
        eval: i32,
        indices: &[u16; 64],
        hd: usize,
    ) -> f32 {
        let mut acc = [0i16; HIDDEN];
        let add = |acc: &mut [i16; HIDDEN], row: &[i16; HIDDEN]| {
            for k in 0..HIDDEN {
                acc[k] = acc[k].saturating_add(row[k]);
            }
        };
        add(
            &mut acc,
            &self.emb[OFF_EMPTIES + usize::from(empties).min(60)].0,
        );
        add(&mut acc, &self.emb[OFF_MOB1 + mob1.min(21)].0);
        add(&mut acc, &self.emb[OFF_MOB2 + mob2.min(21)].0);
        if self.use_eval {
            let eb = (eval.unsigned_abs() as usize).min(63) / 2;
            add(&mut acc, &self.emb[OFF_EVAL + eb].0);
        }
        for &(p, div, off) in &self.patterns {
            let base = p * 4;
            if div == 1 {
                for r in 0..4 {
                    let idx = off + usize::from(indices[base + r]);
                    add(&mut acc, &self.emb[idx].0);
                }
            } else {
                for r in 0..4 {
                    let idx = off + usize::from(indices[base + r] / div);
                    add(&mut acc, &self.emb[idx].0);
                }
            }
        }
        // AVX2 経路とビット完全一致するよう、ペア加算ツリー（lane i+8 → +4 → +1 → +2）で畳み込みます。
        let hw = &self.head_w[hd].0;
        let mut prod = [0.0f32; 8];
        for i in 0..8 {
            let lo = (acc[i].max(0) as f32) * hw[i];
            let hi = (acc[i + 8].max(0) as f32) * hw[i + 8];
            prod[i] = lo + hi;
        }
        let s0 = prod[0] + prod[4];
        let s1 = prod[1] + prod[5];
        let s2 = prod[2] + prod[6];
        let s3 = prod[3] + prod[7];
        let s = (s0 + s1) + (s2 + s3);
        (1.0 + s).clamp(MIN_MULT, MAX_MULT)
    }

    #[cfg(target_feature = "avx2")]
    #[inline]
    unsafe fn eval_avx2(
        &self,
        empties: u8,
        mob1: usize,
        mob2: usize,
        eval: i32,
        indices: &[u16; 64],
        hd: usize,
    ) -> f32 {
        use std::arch::x86_64::*;
        unsafe {
            let emb_ptr = self.emb.as_ptr();
            let mut acc = _mm256_load_si256(
                emb_ptr.add(OFF_EMPTIES + usize::from(empties).min(60)) as *const __m256i,
            );
            acc = _mm256_adds_epi16(
                acc,
                _mm256_load_si256(emb_ptr.add(OFF_MOB1 + mob1.min(21)) as *const __m256i),
            );
            acc = _mm256_adds_epi16(
                acc,
                _mm256_load_si256(emb_ptr.add(OFF_MOB2 + mob2.min(21)) as *const __m256i),
            );
            if self.use_eval {
                let eb = (eval.unsigned_abs() as usize).min(63) / 2;
                acc = _mm256_adds_epi16(
                    acc,
                    _mm256_load_si256(emb_ptr.add(OFF_EVAL + eb) as *const __m256i),
                );
            }
            for &(p, div, off) in &self.patterns {
                let base = p * 4;
                if div == 1 {
                    let i0 = off + usize::from(*indices.get_unchecked(base));
                    let i1 = off + usize::from(*indices.get_unchecked(base + 1));
                    let i2 = off + usize::from(*indices.get_unchecked(base + 2));
                    let i3 = off + usize::from(*indices.get_unchecked(base + 3));
                    acc = _mm256_adds_epi16(
                        acc,
                        _mm256_load_si256(emb_ptr.add(i0) as *const __m256i),
                    );
                    acc = _mm256_adds_epi16(
                        acc,
                        _mm256_load_si256(emb_ptr.add(i1) as *const __m256i),
                    );
                    acc = _mm256_adds_epi16(
                        acc,
                        _mm256_load_si256(emb_ptr.add(i2) as *const __m256i),
                    );
                    acc = _mm256_adds_epi16(
                        acc,
                        _mm256_load_si256(emb_ptr.add(i3) as *const __m256i),
                    );
                } else {
                    let i0 = off + usize::from(*indices.get_unchecked(base) / div);
                    let i1 = off + usize::from(*indices.get_unchecked(base + 1) / div);
                    let i2 = off + usize::from(*indices.get_unchecked(base + 2) / div);
                    let i3 = off + usize::from(*indices.get_unchecked(base + 3) / div);
                    acc = _mm256_adds_epi16(
                        acc,
                        _mm256_load_si256(emb_ptr.add(i0) as *const __m256i),
                    );
                    acc = _mm256_adds_epi16(
                        acc,
                        _mm256_load_si256(emb_ptr.add(i1) as *const __m256i),
                    );
                    acc = _mm256_adds_epi16(
                        acc,
                        _mm256_load_si256(emb_ptr.add(i2) as *const __m256i),
                    );
                    acc = _mm256_adds_epi16(
                        acc,
                        _mm256_load_si256(emb_ptr.add(i3) as *const __m256i),
                    );
                }
            }

            // ReLU on 16x i16
            let zero = _mm256_setzero_si256();
            let relu = _mm256_max_epi16(acc, zero);

            // Convert 16x i16 -> 2 x 8x f32
            let lo128 = _mm256_castsi256_si128(relu);
            let hi128 = _mm256_extracti128_si256::<1>(relu);
            let f_lo = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(lo128));
            let f_hi = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(hi128));

            let hw_ptr = self.head_w.get_unchecked(hd).0.as_ptr();
            let w_lo = _mm256_load_ps(hw_ptr);
            let w_hi = _mm256_load_ps(hw_ptr.add(8));
            let prod = _mm256_add_ps(_mm256_mul_ps(f_lo, w_lo), _mm256_mul_ps(f_hi, w_hi));

            // Horizontal sum of 8 floats
            let hi4 = _mm256_extractf128_ps::<1>(prod);
            let lo4 = _mm256_castps256_ps128(prod);
            let sum4 = _mm_add_ps(lo4, hi4);
            let shuf = _mm_movehdup_ps(sum4);
            let sum2 = _mm_add_ps(sum4, shuf);
            let shuf2 = _mm_movehl_ps(sum2, sum2);
            let sum1 = _mm_add_ss(sum2, shuf2);
            let s = _mm_cvtss_f32(sum1);

            (1.0 + s).clamp(MIN_MULT, MAX_MULT)
        }
    }

    pub fn feature_set(&self) -> u8 {
        self.feature_set
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn avx2_matches_scalar_exactly() {
        let (patterns, total_rows) = patterns_for_set(4).unwrap();
        let mut emb = Vec::with_capacity(total_rows);
        for i in 0..total_rows {
            let mut row = [0i16; HIDDEN];
            for (k, v) in row.iter_mut().enumerate() {
                *v = (((i * 17 + k * 31) % 401) as i16) - 200;
            }
            emb.push(Row16(row));
        }
        let mut mixed_head = [0.0f32; HIDDEN];
        mixed_head[0] = 1.0e8;
        mixed_head[1] = 4.0;
        mixed_head[8] = -1.0e8;
        let head_w = vec![
            Head16([0.0005; HIDDEN]),
            Head16([-0.0003; HIDDEN]),
            Head16(mixed_head),
            Head16([0.0004; HIDDEN]),
        ];
        let model = SigmaMultModel {
            feature_set: 4,
            head_mode: 1,
            use_eval: true,
            patterns,
            emb,
            head_w,
            layer2: None,
            sigmas: ProbCutSigmas::NORMAL,
            apply_midgame: true,
            apply_exact: true,
            use_recal_sigmas: true,
            scale: 1.0,
        };
        let mut indices = [0u16; 64];
        for (i, v) in indices.iter_mut().enumerate() {
            *v = ((i * 733) % 6000) as u16;
        }
        for exact in [false, true] {
            for depth in [4u8, 5, 12, 20] {
                let hd = model.head_index(exact, depth, depth / 3, 28);
                let sc = model.eval_scalar(28, 9, 11, -14, &indices, hd);
                let fast =
                    model.multiplier(28, 9, 11, -14, &indices, exact, depth, depth / 3) as f32;
                assert_eq!(sc.to_bits(), fast.to_bits(), "sc={sc} fast={fast}");
            }
        }
    }

    #[test]
    fn identity_layer2_matches_one_layer_and_round_trips() {
        let (patterns, total_rows) = patterns_for_set(4).unwrap();
        let emb: Vec<Row16> = (0..total_rows)
            .map(|i| {
                let mut row = [0i16; HIDDEN];
                for (k, v) in row.iter_mut().enumerate() {
                    *v = (((i * 17 + k * 31) % 401) as i16) - 200;
                }
                Row16(row)
            })
            .collect();
        let head_w = vec![Head16([0.0005; HIDDEN]); 4];
        let mut v = [[0.0f32; HIDDEN]; HIDDEN];
        for (j, row) in v.iter_mut().enumerate() {
            row[j] = 1.0;
        }
        let mut model = SigmaMultModel {
            feature_set: 4,
            head_mode: 1,
            use_eval: true,
            patterns,
            emb,
            head_w,
            layer2: None,
            sigmas: ProbCutSigmas::NORMAL,
            apply_midgame: true,
            apply_exact: true,
            use_recal_sigmas: true,
            scale: 1.0,
        };
        let mut indices = [0u16; 64];
        for (i, x) in indices.iter_mut().enumerate() {
            *x = ((i * 733) % 6000) as u16;
        }
        let one = model.multiplier(28, 9, 11, -14, &indices, false, 6, 2);
        model.layer2 = Some(Box::new(Layer2 {
            v,
            c: [0.0; HIDDEN],
        }));
        let two = model.multiplier(28, 9, 11, -14, &indices, false, 6, 2);
        assert!((one - two).abs() < 1e-5, "one={one} two={two}");

        let mut bytes = Vec::new();
        model.write_to(&mut bytes).unwrap();
        let loaded = SigmaMultModel::from_bytes(&bytes).unwrap();
        assert!(loaded.layer2.is_some());
        let mut again = Vec::new();
        loaded.write_to(&mut again).unwrap();
        assert_eq!(bytes, again);
    }

    #[test]
    fn per_depth_preserves_parity_for_deep_depths() {
        let model = SigmaMultModel {
            feature_set: 0,
            head_mode: 2,
            use_eval: false,
            patterns: Vec::new(),
            emb: vec![Row16([0; HIDDEN]); GLOBALS_ROWS],
            head_w: vec![Head16([0.0; HIDDEN]); 9],
            layer2: None,
            sigmas: ProbCutSigmas::NORMAL,
            apply_midgame: true,
            apply_exact: true,
            use_recal_sigmas: true,
            scale: 1.0,
        };
        assert_eq!(model.head_index(false, 4, 0, 30), 0);
        assert_eq!(model.head_index(false, 9, 3, 30), 5);
        assert_eq!(model.head_index(false, 10, 2, 30), 6);
        assert_eq!(model.head_index(false, 11, 3, 30), 5);
        assert_eq!(model.head_index(false, 12, 4, 30), 6);
        assert_eq!(model.head_index(false, 15, 5, 30), 5);
        assert_eq!(model.head_index(false, 16, 4, 30), 6);
        assert_eq!(model.head_index(true, 18, 4, 30), 7);
        assert_eq!(model.head_index(true, 19, 5, 30), 8);
    }

    #[test]
    fn per_depth_phase_splits_each_per_depth_head_into_three_buckets() {
        assert_eq!(head_count(5), Some(27));
        for (exact, depth, shallow) in [
            (false, 4, 0),
            (false, 9, 3),
            (false, 12, 4),
            (true, 18, 4),
            (true, 19, 5),
        ] {
            let base = head_index(2, exact, depth, shallow, 30);
            let mut seen = Vec::new();
            for empties in [12u8, 14, 15, 17, 18, 25, 26, 38, 39, 52] {
                let hd = head_index(5, exact, depth, shallow, empties);
                assert!(hd < 27);
                if exact {
                    assert_eq!(hd, 21 + phase_bucket(true, empties) * 2 + (base - 7));
                } else {
                    assert_eq!(hd, phase_bucket(false, empties) * 7 + base);
                }
                seen.push(hd);
            }
            seen.sort_unstable();
            seen.dedup();
            assert_eq!(seen.len(), 3);
        }
        assert_eq!(phase_bucket(false, 25), 0);
        assert_eq!(phase_bucket(false, 26), 1);
        assert_eq!(phase_bucket(false, 38), 1);
        assert_eq!(phase_bucket(false, 39), 2);
        assert_eq!(phase_bucket(true, 14), 0);
        assert_eq!(phase_bucket(true, 15), 1);
        assert_eq!(phase_bucket(true, 18), 2);
    }

    #[test]
    fn from_bytes_rejects_overflowing_head_weights() {
        let build = |w0: f32, w1: f32| {
            let mut raw = Vec::new();
            raw.extend_from_slice(b"SM1\0");
            raw.push(0); // feature_set = Globals only (137 rows)
            raw.push(3); // head_mode = Single (1 head)
            raw.push(0); // use_eval = 0
            raw.push(HIDDEN as u8);
            raw.extend_from_slice(&1u32.to_le_bytes()); // n_heads
            raw.extend_from_slice(&(GLOBALS_ROWS as u32).to_le_bytes());
            for s in ProbCutSigmas::NORMAL
                .midgame
                .iter()
                .chain(ProbCutSigmas::NORMAL.exact.iter())
            {
                raw.extend_from_slice(&s.to_le_bytes());
            }
            raw.resize(raw.len() + GLOBALS_ROWS * HIDDEN * 2, 0);
            raw.extend_from_slice(&w0.to_le_bytes());
            raw.extend_from_slice(&w1.to_le_bytes());
            for _ in 2..HIDDEN {
                raw.extend_from_slice(&0.0f32.to_le_bytes());
            }
            raw
        };
        let valid_bytes = build(0.0, 0.0);
        let parsed = SigmaMultModel::from_bytes(&valid_bytes).unwrap();
        let mut roundtrip = Vec::new();
        parsed.write_to(&mut roundtrip).unwrap();
        assert_eq!(roundtrip, valid_bytes);
        // 実行時オーバーライド変更済みのモデルは黙って切り捨てず書き出しを拒否する。
        let mut scaled = parsed.clone();
        scaled.scale = 1.05;
        assert!(scaled.write_to(&mut Vec::new()).is_err());
        // +1e36 and -1e36 would overflow i16::MAX * w into (+inf) + (-inf) = NaN.
        assert!(SigmaMultModel::from_bytes(&build(1.0e36, -1.0e36)).is_err());
    }
}
