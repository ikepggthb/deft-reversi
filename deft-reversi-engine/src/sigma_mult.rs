//! 局面依存 MPC 偏差倍率ネットワーク（`SM1` / `SM2`：`sigma_mult`）。
//!
//! - **`SM1`**: `EvalState` が差分維持する 3 進パターンインデックスと大域特徴から、
//!   16 次元 `i16` 埋め込み加算＋ReLU＋16 要素内積で倍率を推定します（従来形式・互換維持）。
//! - **`SM2`**: `OPN4` 評価ネットワークの 1 層目中間特徴（`shared_acc_sum[64]` + `pw_sum[32]` + `pw_max[32]`）を
//!   6 バケット別射影で再利用し、任意の L2 常駐パターン埋め込み（`Lines8` 等）・符号付き `eval`・
//!   2 段目隠れ層・`exp` 出力でより省メモリかつ高精度に標準偏差倍率 `mult ∈ [0.15, 5.0]` を推定します。

use crate::{
    evaluation::{Opn4L1Features, PatternModel, pattern_table_sizes, pure_nnue::OPN4_L1_FEAT_DIM},
    search::ProbCutSigmas,
};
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
/// `SM2` の密結合重み上限（オーバーフロー / `NaN` 防止）。
const MAX_DENSE_WEIGHT: f32 = 1.0e6;
const SM2_EMB_SCALE_INV: f32 = 1.0 / 512.0;

const OFF_EMPTIES: usize = 0; // 61 entries (0..=60)
const OFF_MOB1: usize = 61; // 22 entries (0..=21)
const OFF_MOB2: usize = 83; // 22 entries (0..=21)
const OFF_EVAL: usize = 105; // 32 entries (|eval|/2) or 64 entries (signed eval)
const GLOBALS_ROWS_V1: usize = 137;
const GLOBALS_ROWS_SIGNED: usize = 169;

const SM2_FLAG_SIGNED_EVAL: u8 = 1;
const SM2_FLAG_SKIP_TO_HEAD: u8 = 2;
const SM2_FLAG_EXP_OUT: u8 = 4;

const MAX_SM2_PROJ: usize = 64;
const MAX_SM2_H2: usize = 64;
const MAX_SM2_L1: usize = HIDDEN + MAX_SM2_PROJ;
const MAX_SM2_HEAD_IN: usize = MAX_SM2_H2 + MAX_SM2_L1;

#[repr(C, align(32))]
#[derive(Clone, Copy, Debug)]
struct Row16([i16; HIDDEN]);

#[repr(C, align(32))]
#[derive(Clone, Copy, Debug)]
struct Head16([f32; HIDDEN]);

type PatternSpec = (usize, u16, usize);

#[derive(Clone, Debug)]
struct SigmaMultV1 {
    feature_set: u8,
    head_mode: u8,
    use_eval: bool,
    patterns: Vec<PatternSpec>,
    emb: Vec<Row16>,
    head_w: Vec<Head16>,
}

#[derive(Clone, Debug)]
struct SigmaMultV2 {
    feature_set: u8,
    head_mode: u8,
    opn4_mode: u8, // 0 = None, 1 = SkipPw (128d)
    n_buckets: u8,
    opn4_proj: usize, // 0 or multiple of 8 in 8..=64
    hidden2: usize,   // 0 or multiple of 8 in 8..=64
    flags: u8,
    signed_eval: bool,
    skip_to_head: bool,
    exp_out: bool,
    n_heads: usize,
    l1_dim: usize,
    head_in: usize,
    patterns: Vec<PatternSpec>,
    emb: Vec<Row16>,
    /// 未スケール重み（シリアライズ・ハッシュ用、`[n_buckets * 128 * opn4_proj]`）。
    w_opn4_raw: Vec<f32>,
    /// 入力スケーリング（`1/512`, `1/510`, `1/255`）を事前畳み込み済みのスカラー参照用重み。
    #[cfg(any(not(target_feature = "avx2"), test))]
    w_opn4_scaled: Vec<f32>,
    /// AVX2 `vpmaddwd` 向けの転置・`i16` 量子化済み重み（`[n_buckets * opn4_proj * 128]`、各値 `|q| <= 2047`）。
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    w_opn4_q11_t: Vec<i16>,
    /// バケットごとの逆量子化スケール（`w_opn4_q11_t` × `w_opn4_q11_scale[b]` ≈ `w_opn4_scaled`）。
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    w_opn4_q11_scale: Vec<f32>,
    b_opn4: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
    head_w: Vec<f32>,
    head_b: Vec<f32>,
}

#[derive(Clone, Debug)]
enum SigmaMultInner {
    V1(SigmaMultV1),
    V2(Box<SigmaMultV2>),
}

/// 局面依存 MPC 倍率モデル（`SM1` / `SM2`）。
#[derive(Clone, Debug)]
pub struct SigmaMultModel {
    inner: SigmaMultInner,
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

fn patterns_for_set(feature_set: u8, globals_rows: usize) -> io::Result<(Vec<PatternSpec>, usize)> {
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
    let mut off = globals_rows;
    for (p, div, sz) in specs {
        out.push((p, div, off));
        off += sz;
    }
    Ok((out, off))
}

fn expected_heads_for_mode(head_mode: u8) -> io::Result<usize> {
    match head_mode {
        0 => Ok(2),
        1 => Ok(4),
        2 => Ok(9),
        3 => Ok(1),
        4 => Ok(2),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unknown sigma_mult head_mode {head_mode}"),
        )),
    }
}

#[inline(always)]
fn head_index_for_mode(
    head_mode: u8,
    n_heads: usize,
    exact: bool,
    depth: u8,
    shallow: u8,
) -> usize {
    let idx = match head_mode {
        0 => usize::from(exact),
        1 => {
            if exact {
                2 + usize::from(shallow & 1)
            } else {
                usize::from(depth & 1)
            }
        }
        2 => {
            if exact {
                7 + usize::from(shallow & 1)
            } else if depth <= 10 {
                usize::from(depth.saturating_sub(4))
            } else {
                // d=9 (odd) is head 5, d=10 (even) is head 6.
                6 - usize::from(depth & 1)
            }
        }
        3 => 0,
        4 => usize::from(shallow & 1),
        _ => 0,
    };
    idx.min(n_heads - 1)
}

fn read_sigmas(bytes: &mut &[u8]) -> io::Result<ProbCutSigmas> {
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
            "invalid recalibrated probcut sigmas in sigma_mult",
        ));
    }
    Ok(sigmas)
}

fn read_f32_vec(bytes: &mut &[u8], len: usize, max_abs: f32, label: &str) -> io::Result<Vec<f32>> {
    let needed = len.checked_mul(4).ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, format!("{label} size overflow"))
    })?;
    if bytes.len() < needed {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            format!("truncated {label} in SM2"),
        ));
    }
    let mut out = Vec::with_capacity(len);
    let mut buf = [0u8; 4];
    for _ in 0..len {
        bytes.read_exact(&mut buf)?;
        let val = f32::from_le_bytes(buf);
        if !val.is_finite() || val.abs() > max_abs {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid {label} weight in SM2"),
            ));
        }
        out.push(val);
    }
    Ok(out)
}

#[inline(always)]
fn opn4_l1_scale(i: usize) -> f32 {
    if i < 64 {
        1.0 / 512.0
    } else if i < 96 {
        1.0 / 510.0
    } else {
        1.0 / 255.0
    }
}

fn build_scaled_opn4_weights(raw: &[f32], n_buckets: usize, opn4_proj: usize) -> Vec<f32> {
    let mut scaled = vec![0.0f32; raw.len()];
    for b in 0..n_buckets {
        for i in 0..OPN4_L1_FEAT_DIM {
            let s = opn4_l1_scale(i);
            let off = (b * OPN4_L1_FEAT_DIM + i) * opn4_proj;
            for j in 0..opn4_proj {
                scaled[off + j] = raw[off + j] * s;
            }
        }
    }
    scaled
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
fn build_quantized_opn4_weights_t(
    scaled: &[f32],
    n_buckets: usize,
    opn4_proj: usize,
) -> (Vec<i16>, Vec<f32>) {
    // 各要素を `|q| <= 2047` に収めることで、`128 * |x_i16| * 2047` が `i32` に確実に収容されます。
    const Q_MAX: f32 = 2047.0;
    let mut wt = vec![0i16; scaled.len()];
    let mut scales = vec![0.0f32; n_buckets];
    for (b, scale_slot) in scales.iter_mut().enumerate().take(n_buckets) {
        let b_off = b * OPN4_L1_FEAT_DIM * opn4_proj;
        let b_slice = &scaled[b_off..b_off + OPN4_L1_FEAT_DIM * opn4_proj];
        let max_abs = b_slice.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        if max_abs <= 0.0 {
            continue;
        }
        let sc = max_abs / Q_MAX;
        let inv = Q_MAX / max_abs;
        *scale_slot = sc;
        for j in 0..opn4_proj {
            let dst_base = b_off + j * OPN4_L1_FEAT_DIM;
            for i in 0..OPN4_L1_FEAT_DIM {
                let w = scaled[b_off + i * opn4_proj + j];
                wt[dst_base + i] = (w * inv).round().clamp(-Q_MAX, Q_MAX) as i16;
            }
        }
    }
    (wt, scales)
}

impl SigmaMultModel {
    /// `.sm1` / `.sm2` バイナリファイルから局面依存 MPC 倍率モデルを読み込みます。
    pub fn from_file(path: impl AsRef<Path>) -> io::Result<Self> {
        let data = fs::read(path)?;
        Self::from_bytes(&data)
    }

    /// バイト列から `.sm1` / `.sm2` モデルを復元します。
    pub fn from_bytes(mut bytes: &[u8]) -> io::Result<Self> {
        let mut magic = [0u8; 4];
        bytes.read_exact(&mut magic)?;
        match &magic {
            b"SM1\0" => Self::from_bytes_v1(bytes),
            b"SM2\0" => Self::from_bytes_v2(bytes),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid sigma_mult magic header (expected SM1\\0 or SM2\\0)",
            )),
        }
    }

    fn from_bytes_v1(mut bytes: &[u8]) -> io::Result<Self> {
        let mut meta = [0u8; 4];
        bytes.read_exact(&mut meta)?;
        let [feature_set, head_mode, use_eval, hidden] = meta;
        let expected_heads = expected_heads_for_mode(head_mode)?;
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

        let (patterns, expected_rows) = patterns_for_set(feature_set, GLOBALS_ROWS_V1)?;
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

        let sigmas = read_sigmas(&mut bytes)?;

        let emb_bytes = total_rows
            .checked_mul(HIDDEN * 2)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "SM1 emb size overflow"))?;
        let head_bytes = n_heads
            .checked_mul(HIDDEN * 4)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "SM1 head size overflow"))?;
        if bytes.len() < emb_bytes.saturating_add(head_bytes) {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated SM1 payload",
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
        if !bytes.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("trailing {} bytes in SM1 file", bytes.len()),
            ));
        }

        Ok(Self {
            inner: SigmaMultInner::V1(SigmaMultV1 {
                feature_set,
                head_mode,
                use_eval: use_eval != 0,
                patterns,
                emb,
                head_w,
            }),
            sigmas,
            apply_midgame: true,
            apply_exact: true,
            use_recal_sigmas: true,
            scale: 1.0,
        })
    }

    fn from_bytes_v2(mut bytes: &[u8]) -> io::Result<Self> {
        let mut meta = [0u8; 8];
        bytes.read_exact(&mut meta)?;
        let [
            feature_set,
            head_mode,
            opn4_mode,
            n_buckets,
            emb_dim,
            opn4_proj_u8,
            hidden2_u8,
            flags,
        ] = meta;
        let expected_heads = expected_heads_for_mode(head_mode)?;
        if opn4_mode > 1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unknown SM2 opn4_mode {opn4_mode}"),
            ));
        }
        if usize::from(emb_dim) != HIDDEN {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported SM2 emb_dim {emb_dim}, expected {HIDDEN}"),
            ));
        }
        let opn4_proj = usize::from(opn4_proj_u8);
        let hidden2 = usize::from(hidden2_u8);
        if opn4_mode == 0 {
            if n_buckets != 0 || opn4_proj != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "SM2 opn4_mode=0 requires n_buckets=0 and opn4_proj=0",
                ));
            }
        } else if n_buckets == 0
            || n_buckets > 60
            || opn4_proj == 0
            || opn4_proj > MAX_SM2_PROJ
            || !opn4_proj.is_multiple_of(8)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid SM2 OPN4 shape: n_buckets={n_buckets}, opn4_proj={opn4_proj}"),
            ));
        }
        if hidden2 > MAX_SM2_H2 || !hidden2.is_multiple_of(8) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid SM2 hidden2={hidden2} (must be multiple of 8 <= {MAX_SM2_H2})"),
            ));
        }
        if flags & !(SM2_FLAG_SIGNED_EVAL | SM2_FLAG_SKIP_TO_HEAD | SM2_FLAG_EXP_OUT) != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unknown SM2 flags {flags:#x}"),
            ));
        }
        let signed_eval = (flags & SM2_FLAG_SIGNED_EVAL) != 0;
        let skip_to_head = (flags & SM2_FLAG_SKIP_TO_HEAD) != 0;
        let exp_out = (flags & SM2_FLAG_EXP_OUT) != 0;

        let mut u32_buf = [0u8; 4];
        bytes.read_exact(&mut u32_buf)?;
        let n_heads = u32::from_le_bytes(u32_buf) as usize;
        bytes.read_exact(&mut u32_buf)?;
        let total_rows = u32::from_le_bytes(u32_buf) as usize;

        let globals_rows = if signed_eval {
            GLOBALS_ROWS_SIGNED
        } else {
            GLOBALS_ROWS_V1
        };
        let (patterns, expected_rows) = patterns_for_set(feature_set, globals_rows)?;
        if total_rows != expected_rows {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("SM2 row count mismatch: got {total_rows}, expected {expected_rows}"),
            ));
        }
        if n_heads != expected_heads {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("SM2 head count mismatch: got {n_heads}, expected {expected_heads}"),
            ));
        }

        let sigmas = read_sigmas(&mut bytes)?;

        let l1_dim = HIDDEN + opn4_proj;
        let head_in = if hidden2 == 0 {
            l1_dim
        } else if skip_to_head {
            hidden2 + l1_dim
        } else {
            hidden2
        };

        let emb_bytes = total_rows
            .checked_mul(HIDDEN * 2)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "SM2 emb size overflow"))?;
        if bytes.len() < emb_bytes {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated SM2 embeddings",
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

        let w_opn4_len = usize::from(n_buckets) * OPN4_L1_FEAT_DIM * opn4_proj;
        let b_opn4_len = usize::from(n_buckets) * opn4_proj;
        let w_opn4_raw = read_f32_vec(&mut bytes, w_opn4_len, MAX_DENSE_WEIGHT, "w_opn4")?;
        let b_opn4 = read_f32_vec(&mut bytes, b_opn4_len, MAX_DENSE_WEIGHT, "b_opn4")?;
        let w2 = read_f32_vec(&mut bytes, l1_dim * hidden2, MAX_DENSE_WEIGHT, "w2")?;
        let b2 = read_f32_vec(&mut bytes, hidden2, MAX_DENSE_WEIGHT, "b2")?;
        let head_w = read_f32_vec(&mut bytes, n_heads * head_in, MAX_DENSE_WEIGHT, "head_w")?;
        let head_b = read_f32_vec(&mut bytes, n_heads, MAX_DENSE_WEIGHT, "head_b")?;
        if !bytes.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("trailing {} bytes in SM2 file", bytes.len()),
            ));
        }
        let w_opn4_scaled =
            build_scaled_opn4_weights(&w_opn4_raw, usize::from(n_buckets), opn4_proj);
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        let (w_opn4_q11_t, w_opn4_q11_scale) =
            build_quantized_opn4_weights_t(&w_opn4_scaled, usize::from(n_buckets), opn4_proj);

        Ok(Self {
            inner: SigmaMultInner::V2(Box::new(SigmaMultV2 {
                feature_set,
                head_mode,
                opn4_mode,
                n_buckets,
                opn4_proj,
                hidden2,
                flags,
                signed_eval,
                skip_to_head,
                exp_out,
                n_heads,
                l1_dim,
                head_in,
                patterns,
                emb,
                w_opn4_raw,
                #[cfg(any(not(target_feature = "avx2"), test))]
                w_opn4_scaled,
                #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
                w_opn4_q11_t,
                #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
                w_opn4_q11_scale,
                b_opn4,
                w2,
                b2,
                head_w,
                head_b,
            })),
            sigmas,
            apply_midgame: true,
            apply_exact: true,
            use_recal_sigmas: true,
            scale: 1.0,
        })
    }

    /// モデルが `OPN4` 1 層目中間特徴量を必要とするか（`SM2` の `opn4_mode != 0`）を返します。
    #[inline(always)]
    pub(crate) fn requires_opn4_l1(&self) -> bool {
        matches!(&self.inner, SigmaMultInner::V2(v2) if v2.opn4_mode != 0)
    }

    /// 評価モデル（[`PatternModel`]）との構造整合性を検証します。
    /// `SM2` が `OPN4` 中間特徴を使う場合、対応する `OPN4` ネットワークとバケット数一致を要求します。
    pub(crate) fn is_compatible_with(&self, pattern: &PatternModel) -> bool {
        match &self.inner {
            SigmaMultInner::V1(_) => true,
            SigmaMultInner::V2(v2) => {
                if v2.opn4_mode == 0 {
                    true
                } else {
                    pattern
                        .pure_nnue()
                        .is_some_and(|net| net.config().n_buckets == usize::from(v2.n_buckets))
                }
            }
        }
    }

    /// モデル設定（スケール係数・再校正 σ・ヘッド重み）が探索に使える妥当な値かを検証します。
    pub fn is_valid(&self) -> bool {
        if !(self.scale.is_finite() && self.scale > 0.0 && self.sigmas.is_valid()) {
            return false;
        }
        match &self.inner {
            SigmaMultInner::V1(v1) => v1.head_w.iter().all(|h| {
                h.0.iter()
                    .all(|&w| w.is_finite() && w.abs() <= MAX_HEAD_WEIGHT)
            }),
            SigmaMultInner::V2(v2) => {
                let ok = |slice: &[f32]| {
                    slice
                        .iter()
                        .all(|&w| w.is_finite() && w.abs() <= MAX_DENSE_WEIGHT)
                };
                ok(&v2.w_opn4_raw)
                    && ok(&v2.b_opn4)
                    && ok(&v2.w2)
                    && ok(&v2.b2)
                    && ok(&v2.head_w)
                    && ok(&v2.head_b)
            }
        }
    }

    /// 実行時オーバーライド（適用対象・再校正 σ 利用・追加スケール）が既定値のままかを返します。
    pub fn has_default_runtime_config(&self) -> bool {
        self.apply_midgame
            && self.apply_exact
            && self.use_recal_sigmas
            && self.scale.to_bits() == 1.0f64.to_bits()
    }

    fn write_payload(&self, mut out: impl Write) -> io::Result<()> {
        match &self.inner {
            SigmaMultInner::V1(v1) => {
                let n_heads = u32::try_from(v1.head_w.len()).map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidInput, "too many SM1 heads")
                })?;
                let total_rows = u32::try_from(v1.emb.len()).map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidInput, "too many SM1 rows")
                })?;
                out.write_all(b"SM1\0")?;
                out.write_all(&[
                    v1.feature_set,
                    v1.head_mode,
                    u8::from(v1.use_eval),
                    HIDDEN as u8,
                ])?;
                out.write_all(&n_heads.to_le_bytes())?;
                out.write_all(&total_rows.to_le_bytes())?;
                for s in self.sigmas.midgame.iter().chain(self.sigmas.exact.iter()) {
                    out.write_all(&s.to_le_bytes())?;
                }
                for row in &v1.emb {
                    for v in row.0 {
                        out.write_all(&v.to_le_bytes())?;
                    }
                }
                for head in &v1.head_w {
                    for v in head.0 {
                        out.write_all(&v.to_le_bytes())?;
                    }
                }
                Ok(())
            }
            SigmaMultInner::V2(v2) => {
                let n_heads = u32::try_from(v2.n_heads).map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidInput, "too many SM2 heads")
                })?;
                let total_rows = u32::try_from(v2.emb.len()).map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidInput, "too many SM2 rows")
                })?;
                out.write_all(b"SM2\0")?;
                out.write_all(&[
                    v2.feature_set,
                    v2.head_mode,
                    v2.opn4_mode,
                    v2.n_buckets,
                    HIDDEN as u8,
                    v2.opn4_proj as u8,
                    v2.hidden2 as u8,
                    v2.flags,
                ])?;
                out.write_all(&n_heads.to_le_bytes())?;
                out.write_all(&total_rows.to_le_bytes())?;
                for s in self.sigmas.midgame.iter().chain(self.sigmas.exact.iter()) {
                    out.write_all(&s.to_le_bytes())?;
                }
                for row in &v2.emb {
                    for v in row.0 {
                        out.write_all(&v.to_le_bytes())?;
                    }
                }
                for slice in [
                    &v2.w_opn4_raw,
                    &v2.b_opn4,
                    &v2.w2,
                    &v2.b2,
                    &v2.head_w,
                    &v2.head_b,
                ] {
                    for &v in slice {
                        out.write_all(&v.to_le_bytes())?;
                    }
                }
                Ok(())
            }
        }
    }

    /// モデルを `.sm1` / `.sm2` バイナリ形式で書き出します（DPR2 への同梱にも使用します）。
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
                "sigma_mult serialization requires default runtime config (both, recal sigmas, scale=1.0)",
            ));
        }
        self.write_payload(out)
    }

    /// 現在のモデル内容から全体の FNV-1a 64bit ダイジェストを算出します。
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
        self.write_payload(&mut hasher)?;
        Ok(hasher.0)
    }

    /// 解析設定の識別子向けに、`sigma_mult` の構成とダイジェストを安定した順序で書き出します。
    pub(crate) fn write_settings(&self, out: &mut impl std::io::Write) -> io::Result<()> {
        let (feature_set, head_mode, extra) = match &self.inner {
            SigmaMultInner::V1(v1) => (v1.feature_set, v1.head_mode, u8::from(v1.use_eval)),
            SigmaMultInner::V2(v2) => (v2.feature_set, v2.head_mode, v2.flags | 0x80),
        };
        out.write_all(&[
            feature_set,
            head_mode,
            extra,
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
        opn4_l1: Option<&Opn4L1Features>,
        exact: bool,
        depth: u8,
        shallow: u8,
    ) -> f64 {
        let m = match &self.inner {
            SigmaMultInner::V1(v1) => {
                let hd = head_index_for_mode(v1.head_mode, v1.head_w.len(), exact, depth, shallow);
                #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
                // SAFETY: AVX2 はコンパイル時有効。`hd < v1.head_w.len()` かつ `indices` は有効範囲内。
                unsafe {
                    v1.eval_avx2(empties, mob1, mob2, eval, indices, hd)
                }
                #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
                {
                    v1.eval_scalar(empties, mob1, mob2, eval, indices, hd)
                }
            }
            SigmaMultInner::V2(v2) => {
                let hd = head_index_for_mode(v2.head_mode, v2.n_heads, exact, depth, shallow);
                #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
                // SAFETY: AVX2 はコンパイル時有効。`hd < v2.n_heads` かつ `indices` は有効範囲内。
                unsafe {
                    v2.eval_avx2(empties, mob1, mob2, eval, indices, opn4_l1, hd)
                }
                #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
                {
                    v2.eval_scalar(empties, mob1, mob2, eval, indices, opn4_l1, hd)
                }
            }
        };
        f64::from(m)
    }

    pub fn feature_set(&self) -> u8 {
        match &self.inner {
            SigmaMultInner::V1(v1) => v1.feature_set,
            SigmaMultInner::V2(v2) => v2.feature_set,
        }
    }
}

impl SigmaMultV1 {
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

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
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

            let zero = _mm256_setzero_si256();
            let relu = _mm256_max_epi16(acc, zero);

            let lo128 = _mm256_castsi256_si128(relu);
            let hi128 = _mm256_extracti128_si256::<1>(relu);
            let f_lo = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(lo128));
            let f_hi = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(hi128));

            let hw_ptr = self.head_w.get_unchecked(hd).0.as_ptr();
            let w_lo = _mm256_load_ps(hw_ptr);
            let w_hi = _mm256_load_ps(hw_ptr.add(8));
            let prod = _mm256_add_ps(_mm256_mul_ps(f_lo, w_lo), _mm256_mul_ps(f_hi, w_hi));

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
}

impl SigmaMultV2 {
    #[inline(always)]
    fn eval_bucket(&self, eval: i32) -> usize {
        if self.signed_eval {
            ((eval.clamp(-64, 63) + 64) as usize) / 2
        } else {
            (eval.unsigned_abs() as usize).min(63) / 2
        }
    }

    #[inline(always)]
    fn finalize_mult(&self, z: f32) -> f32 {
        if self.exp_out {
            z.clamp(-2.5, 2.5).exp().clamp(MIN_MULT, MAX_MULT)
        } else {
            (1.0 + z).clamp(MIN_MULT, MAX_MULT)
        }
    }

    #[cfg(any(not(target_feature = "avx2"), test))]
    #[allow(clippy::too_many_arguments)]
    fn eval_scalar(
        &self,
        empties: u8,
        mob1: usize,
        mob2: usize,
        eval: i32,
        indices: &[u16; 64],
        opn4_l1: Option<&Opn4L1Features>,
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
        add(&mut acc, &self.emb[OFF_EVAL + self.eval_bucket(eval)].0);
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

        let mut l1 = [0.0f32; MAX_SM2_L1];
        for k in 0..HIDDEN {
            l1[k] = f32::from(acc[k].max(0)) * SM2_EMB_SCALE_INV;
        }
        let op = self.opn4_proj;
        if op > 0
            && let Some(feat) = opn4_l1
        {
            let bkt = usize::from(feat.bucket).min(usize::from(self.n_buckets) - 1);
            let b_base = bkt * op;
            let w_base = bkt * OPN4_L1_FEAT_DIM * op;
            l1[HIDDEN..HIDDEN + op].copy_from_slice(&self.b_opn4[b_base..b_base + op]);
            for i in 0..OPN4_L1_FEAT_DIM {
                let xi = f32::from(feat.x[i]);
                if xi == 0.0 {
                    continue;
                }
                let wrow = &self.w_opn4_scaled[w_base + i * op..w_base + (i + 1) * op];
                for (dst, &w) in l1[HIDDEN..HIDDEN + op].iter_mut().zip(wrow.iter()) {
                    *dst += xi * w;
                }
            }
            for dst in &mut l1[HIDDEN..HIDDEN + op] {
                if *dst < 0.0 {
                    *dst = 0.0;
                }
            }
        }

        let mut head_inp = [0.0f32; MAX_SM2_HEAD_IN];
        let h2 = self.hidden2;
        if h2 == 0 {
            head_inp[..self.l1_dim].copy_from_slice(&l1[..self.l1_dim]);
        } else {
            head_inp[..h2].copy_from_slice(&self.b2[..h2]);
            for (i, &v) in l1.iter().enumerate().take(self.l1_dim) {
                if v == 0.0 {
                    continue;
                }
                let wrow = &self.w2[i * h2..(i + 1) * h2];
                for (dst, &w) in head_inp[..h2].iter_mut().zip(wrow.iter()) {
                    *dst += v * w;
                }
            }
            for dst in &mut head_inp[..h2] {
                if *dst < 0.0 {
                    *dst = 0.0;
                }
            }
            if self.skip_to_head {
                head_inp[h2..h2 + self.l1_dim].copy_from_slice(&l1[..self.l1_dim]);
            }
        }

        let hw = &self.head_w[hd * self.head_in..(hd + 1) * self.head_in];
        let mut z = self.head_b[hd];
        for k in 0..self.head_in {
            z += head_inp[k] * hw[k];
        }
        self.finalize_mult(z)
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn eval_avx2(
        &self,
        empties: u8,
        mob1: usize,
        mob2: usize,
        eval: i32,
        indices: &[u16; 64],
        opn4_l1: Option<&Opn4L1Features>,
        hd: usize,
    ) -> f32 {
        use std::arch::x86_64::*;

        #[inline(always)]
        unsafe fn fmadd_ps(a: __m256, b: __m256, c: __m256) -> __m256 {
            #[cfg(target_feature = "fma")]
            {
                unsafe { _mm256_fmadd_ps(a, b, c) }
            }
            #[cfg(not(target_feature = "fma"))]
            {
                unsafe { _mm256_add_ps(_mm256_mul_ps(a, b), c) }
            }
        }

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
            acc = _mm256_adds_epi16(
                acc,
                _mm256_load_si256(emb_ptr.add(OFF_EVAL + self.eval_bucket(eval)) as *const __m256i),
            );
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

            let z_i = _mm256_setzero_si256();
            let z_f = _mm256_setzero_ps();
            let relu = _mm256_max_epi16(acc, z_i);
            let scale_v = _mm256_set1_ps(SM2_EMB_SCALE_INV);
            let f_lo = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(relu))),
                scale_v,
            );
            let f_hi = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(relu))),
                scale_v,
            );

            let mut l1 = [0.0f32; MAX_SM2_L1];
            _mm256_storeu_ps(l1.as_mut_ptr(), f_lo);
            _mm256_storeu_ps(l1.as_mut_ptr().add(8), f_hi);

            let op = self.opn4_proj;
            if op > 0
                && let Some(feat) = opn4_l1
            {
                let bkt = usize::from(feat.bucket).min(usize::from(self.n_buckets) - 1);
                let b_ptr = self.b_opn4.as_ptr().add(bkt * op);
                let w_base = self.w_opn4_q11_t.as_ptr().add(bkt * OPN4_L1_FEAT_DIM * op);
                let sc_v = _mm_set1_ps(*self.w_opn4_q11_scale.get_unchecked(bkt));
                let z_f4 = _mm_setzero_ps();
                let xp = feat.x.as_ptr();
                let x0 = _mm256_load_si256(xp.cast());
                let x1 = _mm256_load_si256(xp.add(16).cast());
                let x2 = _mm256_load_si256(xp.add(32).cast());
                let x3 = _mm256_load_si256(xp.add(48).cast());
                let x4 = _mm256_load_si256(xp.add(64).cast());
                let x5 = _mm256_load_si256(xp.add(80).cast());
                let x6 = _mm256_load_si256(xp.add(96).cast());
                let x7 = _mm256_load_si256(xp.add(112).cast());

                let dot128 = |wp: *const i16| -> __m256i {
                    let s0 = _mm256_add_epi32(
                        _mm256_madd_epi16(x0, _mm256_loadu_si256(wp.cast())),
                        _mm256_madd_epi16(x1, _mm256_loadu_si256(wp.add(16).cast())),
                    );
                    let s1 = _mm256_add_epi32(
                        _mm256_madd_epi16(x2, _mm256_loadu_si256(wp.add(32).cast())),
                        _mm256_madd_epi16(x3, _mm256_loadu_si256(wp.add(48).cast())),
                    );
                    let s2 = _mm256_add_epi32(
                        _mm256_madd_epi16(x4, _mm256_loadu_si256(wp.add(64).cast())),
                        _mm256_madd_epi16(x5, _mm256_loadu_si256(wp.add(80).cast())),
                    );
                    let s3 = _mm256_add_epi32(
                        _mm256_madd_epi16(x6, _mm256_loadu_si256(wp.add(96).cast())),
                        _mm256_madd_epi16(x7, _mm256_loadu_si256(wp.add(112).cast())),
                    );
                    _mm256_add_epi32(_mm256_add_epi32(s0, s1), _mm256_add_epi32(s2, s3))
                };

                let dst = l1.as_mut_ptr().add(HIDDEN);
                let mut j = 0usize;
                while j < op {
                    let a0 = dot128(w_base.add(j * OPN4_L1_FEAT_DIM));
                    let a1 = dot128(w_base.add((j + 1) * OPN4_L1_FEAT_DIM));
                    let a2 = dot128(w_base.add((j + 2) * OPN4_L1_FEAT_DIM));
                    let a3 = dot128(w_base.add((j + 3) * OPN4_L1_FEAT_DIM));
                    // 4 本の 8-lane i32 ベクトルを一括水平加算して 4 要素の i32 ベクトルへ畳み込みます。
                    let h01 = _mm256_hadd_epi32(a0, a1);
                    let h23 = _mm256_hadd_epi32(a2, a3);
                    let h0123 = _mm256_hadd_epi32(h01, h23);
                    let sum4 = _mm_add_epi32(
                        _mm256_castsi256_si128(h0123),
                        _mm256_extracti128_si256::<1>(h0123),
                    );
                    let f4 = _mm_add_ps(
                        _mm_mul_ps(_mm_cvtepi32_ps(sum4), sc_v),
                        _mm_loadu_ps(b_ptr.add(j)),
                    );
                    _mm_storeu_ps(dst.add(j), _mm_max_ps(f4, z_f4));
                    j += 4;
                }
            }

            let mut head_inp = [0.0f32; MAX_SM2_HEAD_IN];
            let h2 = self.hidden2;
            if h2 == 0 {
                head_inp[..self.l1_dim].copy_from_slice(&l1[..self.l1_dim]);
            } else {
                let chunks = h2 / 8;
                let mut y = [z_f; MAX_SM2_H2 / 8];
                let b_ptr = self.b2.as_ptr();
                for (c, yc) in y.iter_mut().enumerate().take(chunks) {
                    *yc = _mm256_loadu_ps(b_ptr.add(c * 8));
                }
                let w_base = self.w2.as_ptr();
                for (i, &lv) in l1.iter().enumerate().take(self.l1_dim) {
                    let vi = _mm256_set1_ps(lv);
                    let wp = w_base.add(i * h2);
                    for (c, yc) in y.iter_mut().enumerate().take(chunks) {
                        *yc = fmadd_ps(vi, _mm256_loadu_ps(wp.add(c * 8)), *yc);
                    }
                }
                let dst = head_inp.as_mut_ptr();
                for (c, &yc) in y.iter().enumerate().take(chunks) {
                    _mm256_storeu_ps(dst.add(c * 8), _mm256_max_ps(yc, z_f));
                }
                if self.skip_to_head {
                    head_inp[h2..h2 + self.l1_dim].copy_from_slice(&l1[..self.l1_dim]);
                }
            }

            let hw_ptr = self.head_w.as_ptr().add(hd * self.head_in);
            let hi_ptr = head_inp.as_ptr();
            let mut sum_v = z_f;
            let mut k = 0usize;
            while k + 8 <= self.head_in {
                sum_v = fmadd_ps(
                    _mm256_loadu_ps(hi_ptr.add(k)),
                    _mm256_loadu_ps(hw_ptr.add(k)),
                    sum_v,
                );
                k += 8;
            }
            let hi4 = _mm256_extractf128_ps::<1>(sum_v);
            let lo4 = _mm256_castps256_ps128(sum_v);
            let sum4 = _mm_add_ps(lo4, hi4);
            let shuf = _mm_movehdup_ps(sum4);
            let sum2 = _mm_add_ps(sum4, shuf);
            let shuf2 = _mm_movehl_ps(sum2, sum2);
            let sum1 = _mm_add_ss(sum2, shuf2);
            let mut z = *self.head_b.get_unchecked(hd) + _mm_cvtss_f32(sum1);
            while k < self.head_in {
                z += *hi_ptr.add(k) * *hw_ptr.add(k);
                k += 1;
            }
            self.finalize_mult(z)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn avx2_matches_scalar_exactly() {
        let (patterns, total_rows) = patterns_for_set(4, GLOBALS_ROWS_V1).unwrap();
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
        let v1 = SigmaMultV1 {
            feature_set: 4,
            head_mode: 1,
            use_eval: true,
            patterns,
            emb,
            head_w,
        };
        let model = SigmaMultModel {
            inner: SigmaMultInner::V1(v1.clone()),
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
                let hd =
                    head_index_for_mode(v1.head_mode, v1.head_w.len(), exact, depth, depth / 3);
                let sc = v1.eval_scalar(28, 9, 11, -14, &indices, hd);
                let fast = model.multiplier(28, 9, 11, -14, &indices, None, exact, depth, depth / 3)
                    as f32;
                assert_eq!(sc.to_bits(), fast.to_bits(), "sc={sc} fast={fast}");
            }
        }
    }

    #[test]
    fn sm2_roundtrip_and_avx2_matches_scalar() {
        let feature_set = 1u8; // Lines8
        let head_mode = 2u8; // PerDepth (9 heads)
        let opn4_mode = 1u8;
        let n_buckets = 6u8;
        let opn4_proj = 32usize;
        let hidden2 = 24usize;
        let flags = SM2_FLAG_SIGNED_EVAL | SM2_FLAG_SKIP_TO_HEAD | SM2_FLAG_EXP_OUT;
        let (_, total_rows) = patterns_for_set(feature_set, GLOBALS_ROWS_SIGNED).unwrap();
        let l1_dim = HIDDEN + opn4_proj;
        let head_in = hidden2 + l1_dim;
        let n_heads = 9usize;

        let mut raw = Vec::new();
        raw.extend_from_slice(b"SM2\0");
        raw.extend_from_slice(&[
            feature_set,
            head_mode,
            opn4_mode,
            n_buckets,
            HIDDEN as u8,
            opn4_proj as u8,
            hidden2 as u8,
            flags,
        ]);
        raw.extend_from_slice(&(n_heads as u32).to_le_bytes());
        raw.extend_from_slice(&(total_rows as u32).to_le_bytes());
        for s in ProbCutSigmas::NORMAL
            .midgame
            .iter()
            .chain(ProbCutSigmas::NORMAL.exact.iter())
        {
            raw.extend_from_slice(&s.to_le_bytes());
        }
        let mut rng = 0x1234_5678_9abc_def0u64;
        let mut next_u = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for _ in 0..(total_rows * HIDDEN) {
            let v = ((next_u() % 401) as i16) - 200;
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let push_f = |buf: &mut Vec<u8>, n: usize, next_u: &mut dyn FnMut() -> u64| {
            for _ in 0..n {
                let v = (((next_u() & 0xffff) as f32 / 32768.0) - 1.0) * 0.15;
                buf.extend_from_slice(&v.to_le_bytes());
            }
        };
        push_f(
            &mut raw,
            usize::from(n_buckets) * OPN4_L1_FEAT_DIM * opn4_proj,
            &mut next_u,
        );
        push_f(&mut raw, usize::from(n_buckets) * opn4_proj, &mut next_u);
        push_f(&mut raw, l1_dim * hidden2, &mut next_u);
        push_f(&mut raw, hidden2, &mut next_u);
        push_f(&mut raw, n_heads * head_in, &mut next_u);
        push_f(&mut raw, n_heads, &mut next_u);

        let parsed = SigmaMultModel::from_bytes(&raw).unwrap();
        let mut rt = Vec::new();
        parsed.write_to(&mut rt).unwrap();
        assert_eq!(rt, raw);

        let SigmaMultInner::V2(v2) = &parsed.inner else {
            unreachable!();
        };
        let mut indices = [0u16; 64];
        for (i, v) in indices.iter_mut().enumerate() {
            *v = ((i * 733) % 6000) as u16;
        }
        let mut l1 = Opn4L1Features {
            x: [0; OPN4_L1_FEAT_DIM],
            bucket: 3,
        };
        for (i, slot) in l1.x.iter_mut().enumerate() {
            *slot = if i < 64 {
                ((i as i16 * 37) % 900) - 450
            } else if i < 96 {
                (i as i16 * 13) % 900
            } else {
                (i as i16 * 7) % 250
            };
        }
        for exact in [false, true] {
            for depth in [4u8, 7, 12, 20] {
                let hd = head_index_for_mode(v2.head_mode, v2.n_heads, exact, depth, depth / 3);
                let sc = v2.eval_scalar(28, 9, 11, -14, &indices, Some(&l1), hd);
                let fast =
                    parsed.multiplier(28, 9, 11, -14, &indices, Some(&l1), exact, depth, depth / 3)
                        as f32;
                assert!(
                    (sc - fast).abs() < 2e-3,
                    "SM2 mismatch: sc={sc} fast={fast}"
                );
            }
        }
    }

    #[test]
    fn per_depth_preserves_parity_for_deep_depths() {
        assert_eq!(head_index_for_mode(2, 9, false, 4, 0), 0);
        assert_eq!(head_index_for_mode(2, 9, false, 9, 3), 5);
        assert_eq!(head_index_for_mode(2, 9, false, 10, 2), 6);
        assert_eq!(head_index_for_mode(2, 9, false, 11, 3), 5);
        assert_eq!(head_index_for_mode(2, 9, false, 12, 4), 6);
        assert_eq!(head_index_for_mode(2, 9, false, 15, 5), 5);
        assert_eq!(head_index_for_mode(2, 9, false, 16, 4), 6);
        assert_eq!(head_index_for_mode(2, 9, true, 18, 4), 7);
        assert_eq!(head_index_for_mode(2, 9, true, 19, 5), 8);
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
            raw.extend_from_slice(&(GLOBALS_ROWS_V1 as u32).to_le_bytes());
            for s in ProbCutSigmas::NORMAL
                .midgame
                .iter()
                .chain(ProbCutSigmas::NORMAL.exact.iter())
            {
                raw.extend_from_slice(&s.to_le_bytes());
            }
            raw.resize(raw.len() + GLOBALS_ROWS_V1 * HIDDEN * 2, 0);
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
