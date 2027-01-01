//! `SM2`（`OPN4` 1 層目中間特徴＋軽量パターン埋め込み＋2 層 MLP＋`exp` 出力）学習・書き出しモジュール。

use crate::{
    Result,
    sigma_mult::{
        EXACT_NONE, FastRules, FeatureSet, FeatureSpec, HIDDEN, HeadMode, KIND_EXACT_ONLY,
        KIND_MID_FULL, MAX_MULT, MAX_TRAIN_VALS, MIN_EXPORT_SIGMA, MIN_MULT, MIN_TAIL_SAMPLES,
        SCALE_I16, SamplePos, SmdRecord, Target, feature_set_id, head_count, head_index,
        head_mode_id, quantile,
    },
};
use deft_reversi_engine::{Board, Model, ProbCutSigmas, SigmaMultModel};
use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
    time::Instant,
};

const OPN4_L1_DIM: usize = 128;
const SM2_FLAG_SIGNED_EVAL: u8 = 1;
const SM2_FLAG_SKIP_TO_HEAD: u8 = 2;
const SM2_FLAG_EXP_OUT: u8 = 4;

#[inline]
pub(crate) fn enable_ftz_daz() {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: MXCSR の FTZ (bit 15) / DAZ (bit 6) を有効化し、学習中の非正規化数による極端な減速を防ぎます。
    unsafe {
        let mut mxcsr = 0u32;
        std::arch::asm!("stmxcsr [{}]", in(reg) &mut mxcsr, options(nostack, preserves_flags));
        mxcsr |= 0x8040;
        std::arch::asm!("ldmxcsr [{}]", in(reg) &mxcsr, options(nostack, preserves_flags));
    }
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

pub(crate) struct Sm2TrainConfig {
    pub features: FeatureSet,
    pub head_mode: HeadMode,
    pub signed_eval: bool,
    pub opn4_proj: usize,
    pub hidden2: usize,
    pub skip_to_head: bool,
    pub epochs: usize,
    pub batch_size: usize,
    pub lr: f32,
    pub l2_emb: f32,
    pub l2_dense: f32,
    pub exact_weight: f32,
    pub threads: usize,
    pub seed: u64,
}

struct Sm2Net {
    n_buckets: usize,
    opn4_proj: usize,
    hidden2: usize,
    skip_to_head: bool,
    n_heads: usize,
    l1_dim: usize,
    head_in: usize,
    emb: Vec<f32>,
    active_mask: Vec<bool>,
    w_opn4: Vec<f32>,
    b_opn4: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
    head_w: Vec<f32>,
    head_b: Vec<f32>,
}

impl Sm2Net {
    fn new(
        total_rows: usize,
        n_buckets: usize,
        opn4_proj: usize,
        hidden2: usize,
        skip_to_head: bool,
        n_heads: usize,
        seed: u64,
    ) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut emb = vec![0.0f32; total_rows * HIDDEN];
        for v in &mut emb {
            *v = rng.gen_range(-0.02f32..0.02f32);
        }
        let mut w_opn4 = vec![0.0f32; n_buckets * OPN4_L1_DIM * opn4_proj];
        let b_opn4 = vec![0.0f32; n_buckets * opn4_proj];
        if !w_opn4.is_empty() {
            let s = (2.0 / OPN4_L1_DIM as f32).sqrt() * 0.5;
            for v in &mut w_opn4 {
                *v = rng.gen_range(-s..s);
            }
        }
        let l1_dim = HIDDEN + opn4_proj;
        let mut w2 = vec![0.0f32; l1_dim * hidden2];
        let b2 = vec![0.0f32; hidden2];
        if !w2.is_empty() {
            let s = (2.0 / l1_dim as f32).sqrt() * 0.5;
            for v in &mut w2 {
                *v = rng.gen_range(-s..s);
            }
        }
        let head_in = if hidden2 == 0 {
            l1_dim
        } else if skip_to_head {
            hidden2 + l1_dim
        } else {
            hidden2
        };
        let mut head_w = vec![0.0f32; n_heads * head_in];
        for v in &mut head_w {
            *v = rng.gen_range(-0.02f32..0.02f32);
        }
        let head_b = vec![0.0f32; n_heads];
        Self {
            n_buckets,
            opn4_proj,
            hidden2,
            skip_to_head,
            n_heads,
            l1_dim,
            head_in,
            emb,
            active_mask: vec![true; total_rows],
            w_opn4,
            b_opn4,
            w2,
            b2,
            head_w,
            head_b,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        feats: &[u32],
        opn4: Option<(u8, &[i16; OPN4_L1_DIM])>,
        emb_pre: &mut [f32; HIDDEN],
        l1_out: &mut [f32],
        h2_out: &mut [f32],
        head_inp: &mut [f32],
    ) {
        emb_pre.fill(0.0);
        for &idx in feats {
            let i = idx as usize;
            if self.active_mask[i] {
                let row = &self.emb[i * HIDDEN..(i + 1) * HIDDEN];
                for k in 0..HIDDEN {
                    emb_pre[k] += row[k];
                }
            }
        }
        for k in 0..HIDDEN {
            l1_out[k] = emb_pre[k].max(0.0);
        }
        let op = self.opn4_proj;
        if op > 0
            && let Some((bkt_u8, x)) = opn4
        {
            let bkt = usize::from(bkt_u8).min(self.n_buckets - 1);
            let w_base = bkt * OPN4_L1_DIM * op;
            let b_base = bkt * op;
            l1_out[HIDDEN..HIDDEN + op].copy_from_slice(&self.b_opn4[b_base..b_base + op]);
            for (i, &xv) in x.iter().enumerate() {
                if xv == 0 {
                    continue;
                }
                let xi = f32::from(xv) * opn4_l1_scale(i);
                let wrow = &self.w_opn4[w_base + i * op..w_base + (i + 1) * op];
                for (dst, &w) in l1_out[HIDDEN..HIDDEN + op].iter_mut().zip(wrow) {
                    *dst += xi * w;
                }
            }
            for dst in &mut l1_out[HIDDEN..HIDDEN + op] {
                if *dst < 0.0 {
                    *dst = 0.0;
                }
            }
        }
        let h2 = self.hidden2;
        if h2 == 0 {
            head_inp[..self.l1_dim].copy_from_slice(&l1_out[..self.l1_dim]);
        } else {
            h2_out[..h2].copy_from_slice(&self.b2[..h2]);
            for (i, &lv) in l1_out.iter().enumerate().take(self.l1_dim) {
                if lv == 0.0 {
                    continue;
                }
                let wrow = &self.w2[i * h2..(i + 1) * h2];
                for (dst, &w) in h2_out[..h2].iter_mut().zip(wrow) {
                    *dst += lv * w;
                }
            }
            for dst in &mut h2_out[..h2] {
                if *dst < 0.0 {
                    *dst = 0.0;
                }
            }
            head_inp[..h2].copy_from_slice(&h2_out[..h2]);
            if self.skip_to_head {
                head_inp[h2..h2 + self.l1_dim].copy_from_slice(&l1_out[..self.l1_dim]);
            }
        }
    }

    #[inline]
    fn predict_z_and_m(&self, head_inp: &[f32], head: usize) -> (f32, f32) {
        let hi = self.head_in;
        let w = &self.head_w[head * hi..(head + 1) * hi];
        let mut z = self.head_b[head];
        for k in 0..hi {
            z += head_inp[k] * w[k];
        }
        let m = z.clamp(-2.5, 2.5).exp().clamp(MIN_MULT, MAX_MULT);
        (z, m)
    }

    fn predict_quantized_m(
        &self,
        feats: &[u32],
        opn4: Option<(u8, &[i16; OPN4_L1_DIM])>,
        head: usize,
    ) -> f32 {
        let mut acc = [0i16; HIDDEN];
        for &idx in feats {
            let i = idx as usize;
            if self.active_mask[i] {
                let row = &self.emb[i * HIDDEN..(i + 1) * HIDDEN];
                for k in 0..HIDDEN {
                    let q = (row[k] * SCALE_I16).round().clamp(-32767.0, 32767.0) as i16;
                    acc[k] = acc[k].saturating_add(q);
                }
            }
        }
        let mut l1 = vec![0.0f32; self.l1_dim];
        for k in 0..HIDDEN {
            l1[k] = f32::from(acc[k].max(0)) / SCALE_I16;
        }
        let op = self.opn4_proj;
        if op > 0
            && let Some((bkt_u8, x)) = opn4
        {
            let bkt = usize::from(bkt_u8).min(self.n_buckets - 1);
            let w_base = bkt * OPN4_L1_DIM * op;
            let b_base = bkt * op;
            l1[HIDDEN..HIDDEN + op].copy_from_slice(&self.b_opn4[b_base..b_base + op]);
            for (i, &xv) in x.iter().enumerate() {
                if xv == 0 {
                    continue;
                }
                let xi = f32::from(xv) * opn4_l1_scale(i);
                let wrow = &self.w_opn4[w_base + i * op..w_base + (i + 1) * op];
                for (dst, &w) in l1[HIDDEN..HIDDEN + op].iter_mut().zip(wrow) {
                    *dst += xi * w;
                }
            }
            for dst in &mut l1[HIDDEN..HIDDEN + op] {
                if *dst < 0.0 {
                    *dst = 0.0;
                }
            }
        }
        let mut head_inp = vec![0.0f32; self.head_in];
        let h2 = self.hidden2;
        if h2 == 0 {
            head_inp[..self.l1_dim].copy_from_slice(&l1);
        } else {
            head_inp[..h2].copy_from_slice(&self.b2[..h2]);
            for (i, &lv) in l1.iter().enumerate().take(self.l1_dim) {
                if lv == 0.0 {
                    continue;
                }
                let wrow = &self.w2[i * h2..(i + 1) * h2];
                for (dst, &w) in head_inp[..h2].iter_mut().zip(wrow) {
                    *dst += lv * w;
                }
            }
            for dst in &mut head_inp[..h2] {
                if *dst < 0.0 {
                    *dst = 0.0;
                }
            }
            if self.skip_to_head {
                head_inp[h2..h2 + self.l1_dim].copy_from_slice(&l1);
            }
        }
        self.predict_z_and_m(&head_inp, head).1
    }
}

struct GradBuf {
    g_emb: Vec<f32>,
    touched: Vec<u32>,
    touched_flag: Vec<bool>,
    g_w_opn4: Vec<f32>,
    g_b_opn4: Vec<f32>,
    g_w2: Vec<f32>,
    g_b2: Vec<f32>,
    g_head_w: Vec<f32>,
    g_head_b: Vec<f32>,
    feats: Vec<u32>,
    loss: f64,
    w_sum: f64,
}

impl GradBuf {
    fn new(net: &Sm2Net, total_rows: usize) -> Self {
        Self {
            g_emb: vec![0.0; total_rows * HIDDEN],
            touched: Vec::with_capacity(32_768),
            touched_flag: vec![false; total_rows],
            g_w_opn4: vec![0.0; net.w_opn4.len()],
            g_b_opn4: vec![0.0; net.b_opn4.len()],
            g_w2: vec![0.0; net.w2.len()],
            g_b2: vec![0.0; net.b2.len()],
            g_head_w: vec![0.0; net.head_w.len()],
            g_head_b: vec![0.0; net.head_b.len()],
            feats: Vec::with_capacity(64),
            loss: 0.0,
            w_sum: 0.0,
        }
    }

    fn reset(&mut self) {
        for &idx in &self.touched {
            let i = idx as usize;
            self.g_emb[i * HIDDEN..(i + 1) * HIDDEN].fill(0.0);
            self.touched_flag[i] = false;
        }
        self.touched.clear();
        self.g_w_opn4.fill(0.0);
        self.g_b_opn4.fill(0.0);
        self.g_w2.fill(0.0);
        self.g_b2.fill(0.0);
        self.g_head_w.fill(0.0);
        self.g_head_b.fill(0.0);
        self.loss = 0.0;
        self.w_sum = 0.0;
    }
}

struct AdamState {
    m: Vec<f32>,
    v: Vec<f32>,
}

impl AdamState {
    fn new(len: usize) -> Self {
        Self {
            m: vec![0.0; len],
            v: vec![0.0; len],
        }
    }

    fn step_dense(&mut self, p: &mut [f32], g: &[f32], lr: f32, l2: f32, bc1: f32, bc2: f32) {
        for i in 0..p.len() {
            let gi = g[i] + l2 * p[i];
            self.m[i] = 0.9 * self.m[i] + 0.1 * gi;
            self.v[i] = 0.999 * self.v[i] + 0.001 * gi * gi;
            let mh = self.m[i] / bc1;
            let vh = self.v[i] / bc2;
            p[i] -= lr * mh / (vh.sqrt() + 1e-8);
        }
    }
}

struct EvalSummary {
    n: usize,
    base_nll: f64,
    model_nll: f64,
    p10: f64,
    p50: f64,
    p90: f64,
    width_ratio: [f64; 5],
}

fn eval_sm2_slice(
    val_data: &[SamplePos],
    val_opn4: Option<&[(u8, [i16; OPN4_L1_DIM])]>,
    net: &Sm2Net,
    filter: impl Fn(&SamplePos, &Target) -> bool,
) -> EvalSummary {
    let mut base_nll = 0.0f64;
    let mut model_nll = 0.0f64;
    let mut base_abs = Vec::new();
    let mut model_abs = Vec::new();
    let mut mults = Vec::new();
    let mut emb_pre = [0.0f32; HIDDEN];
    let mut l1_out = vec![0.0f32; net.l1_dim];
    let mut h2_out = vec![0.0f32; net.hidden2];
    let mut head_inp = vec![0.0f32; net.head_in];

    for (pi, pos) in val_data.iter().enumerate() {
        let op = val_opn4.map(|arr| (arr[pi].0, &arr[pi].1));
        net.forward(
            &pos.feats,
            op,
            &mut emb_pre,
            &mut l1_out,
            &mut h2_out,
            &mut head_inp,
        );
        for t in &pos.targets {
            if !filter(pos, t) {
                continue;
            }
            let u = f64::from(t.u);
            let u2 = u * u;
            let (_, m32) = net.predict_z_and_m(&head_inp, usize::from(t.head));
            let m = f64::from(m32);
            base_nll += 0.5 * u2;
            model_nll += m.ln() + 0.5 * u2 / (m * m);
            base_abs.push(u.abs());
            model_abs.push(u.abs() / m);
            mults.push(m);
        }
    }
    let n = mults.len().max(1);
    base_abs.sort_by(f64::total_cmp);
    model_abs.sort_by(f64::total_cmp);
    mults.sort_by(f64::total_cmp);
    let mean_mult = mults.iter().sum::<f64>() / n as f64;
    let probs = ProbCutSigmas::STAGES.map(|s| f64::from(s.percent()) / 100.0);
    let mut width_ratio = [1.0; 5];
    for i in 0..5 {
        let bq = quantile(&base_abs, probs[i]);
        let mq = quantile(&model_abs, probs[i]);
        if bq > 1e-9 {
            width_ratio[i] = mean_mult * mq / bq;
        }
    }
    EvalSummary {
        n: mults.len(),
        base_nll: base_nll / n as f64,
        model_nll: model_nll / n as f64,
        p10: quantile(&mults, 0.10),
        p50: quantile(&mults, 0.50),
        p90: quantile(&mults, 0.90),
        width_ratio,
    }
}

fn print_sm2_eval(label: &str, s: &EvalSummary) {
    println!(
        "  {label:<18} N={:<7} NLL: {:.4} -> {:.4} (d={:+.4}) | mult: med={:.2} [p10={:.2}, p90={:.2}] | w95={:.3} w99={:.3}",
        s.n,
        s.base_nll,
        s.model_nll,
        s.model_nll - s.base_nll,
        s.p50,
        s.p10,
        s.p90,
        s.width_ratio[2],
        s.width_ratio[4],
    );
}

fn recalibrate_quantized(
    val_data: &[SamplePos],
    val_opn4: Option<&[(u8, [i16; OPN4_L1_DIM])]>,
    net: &Sm2Net,
) -> (usize, usize, [f64; 5], [f64; 5], f64) {
    let mut mid_abs = Vec::new();
    let mut ex_abs = Vec::new();
    let mut q_nll = 0.0f64;
    let mut total_n = 0usize;
    for (pi, pos) in val_data.iter().enumerate() {
        let op = val_opn4.map(|arr| (arr[pi].0, &arr[pi].1));
        for t in &pos.targets {
            let u = f64::from(t.u);
            let mq = f64::from(net.predict_quantized_m(&pos.feats, op, usize::from(t.head)));
            q_nll += mq.ln() + 0.5 * u * u / (mq * mq);
            total_n += 1;
            if t.exact {
                ex_abs.push(u.abs() / mq);
            } else {
                mid_abs.push(u.abs() / mq);
            }
        }
    }
    mid_abs.sort_by(f64::total_cmp);
    ex_abs.sort_by(f64::total_cmp);
    let probs = ProbCutSigmas::STAGES.map(|s| f64::from(s.percent()) / 100.0);
    let mut sm = [1.0; 5];
    let mut se = [1.0; 5];
    for i in 0..5 {
        sm[i] = quantile(&mid_abs, probs[i]).max(MIN_EXPORT_SIGMA);
        se[i] = quantile(&ex_abs, probs[i]).max(MIN_EXPORT_SIGMA);
    }
    for i in 1..5 {
        sm[i] = sm[i].max(sm[i - 1]);
        se[i] = se[i].max(se[i - 1]);
    }
    (
        mid_abs.len(),
        ex_abs.len(),
        sm,
        se,
        q_nll / total_n.max(1) as f64,
    )
}

#[allow(clippy::too_many_arguments)]
fn save_sm2_binary(
    path: &Path,
    cfg: &Sm2TrainConfig,
    spec: &FeatureSpec,
    net: &Sm2Net,
    sigmas_mid: [f64; 5],
    sigmas_ex: [f64; 5],
) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let tmp_path = path.with_extension("sm2.tmp");
    let opn4_mode = u8::from(net.opn4_proj > 0);
    let n_buckets = if opn4_mode == 0 {
        0u8
    } else {
        net.n_buckets as u8
    };
    let flags = (u8::from(cfg.signed_eval) * SM2_FLAG_SIGNED_EVAL)
        | (u8::from(cfg.skip_to_head) * SM2_FLAG_SKIP_TO_HEAD)
        | SM2_FLAG_EXP_OUT;
    let max_abs = {
        let mut w = BufWriter::new(File::create(&tmp_path)?);
        w.write_all(b"SM2\0")?;
        w.write_all(&[
            feature_set_id(cfg.features),
            head_mode_id(cfg.head_mode),
            opn4_mode,
            n_buckets,
            HIDDEN as u8,
            net.opn4_proj as u8,
            net.hidden2 as u8,
            flags,
        ])?;
        w.write_all(&(net.n_heads as u32).to_le_bytes())?;
        w.write_all(&(spec.total_rows as u32).to_le_bytes())?;
        for &s in &sigmas_mid {
            w.write_all(&s.to_le_bytes())?;
        }
        for &s in &sigmas_ex {
            w.write_all(&s.to_le_bytes())?;
        }
        let mut max_abs = 0i32;
        for row_idx in 0..spec.total_rows {
            let src = spec.mirror_map[row_idx];
            for k in 0..HIDDEN {
                let v = if net.active_mask[src] {
                    net.emb[src * HIDDEN + k]
                } else {
                    0.0
                };
                let q = (v * SCALE_I16).round().clamp(-32767.0, 32767.0) as i16;
                max_abs = max_abs.max(i32::from(q).abs());
                w.write_all(&q.to_le_bytes())?;
            }
        }
        for slice in [
            &net.w_opn4,
            &net.b_opn4,
            &net.w2,
            &net.b2,
            &net.head_w,
            &net.head_b,
        ] {
            for &v in slice {
                w.write_all(&v.to_le_bytes())?;
            }
        }
        w.flush()?;
        max_abs
    };

    match SigmaMultModel::from_file(&tmp_path) {
        Ok(m) if m.is_valid() && m.has_default_runtime_config() => {}
        Ok(_) => {
            let _ = fs::remove_file(&tmp_path);
            return Err(format!("saved SM2 failed engine validation: {}", path.display()).into());
        }
        Err(e) => {
            let _ = fs::remove_file(&tmp_path);
            return Err(e.into());
        }
    }
    fs::rename(&tmp_path, path)?;
    println!(
        "saved {} ({} rows, {} heads, opn4_proj={}, hidden2={}, max_abs_i16={}, headroom={:.1}x)",
        path.display(),
        spec.total_rows,
        net.n_heads,
        net.opn4_proj,
        net.hidden2,
        max_abs,
        32767.0 / max_abs.max(1) as f32
    );
    Ok(())
}

/// `SM2` モデルの学習・検証・再較正・保存を実行します。
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_train_sm2(
    cfg: &Sm2TrainConfig,
    model: Option<&Model>,
    spec: &FeatureSpec,
    fast_rules: &FastRules,
    train_recs: &[SmdRecord],
    counts: &[u32],
    min_count: u32,
    val_data: &[SamplePos],
    out: Option<&Path>,
) -> Result<()> {
    enable_ftz_daz();
    let t0 = Instant::now();
    let n_heads = head_count(cfg.head_mode);
    let threads = cfg.threads.max(1);
    let batch_size = cfg.batch_size.max(1);

    let (n_buckets, opn4_proj) = if cfg.opn4_proj > 0 {
        let m = model.ok_or("--format sm2 with --opn4-proj > 0 requires --model <DPR2>")?;
        let nb = m
            .opn4_buckets()
            .ok_or("--model does not contain an OPN4 network required for SM2")?;
        if cfg.opn4_proj > 64 || !cfg.opn4_proj.is_multiple_of(8) {
            return Err(format!(
                "--opn4-proj must be 0 or a multiple of 8 in 8..=64 (got {})",
                cfg.opn4_proj
            )
            .into());
        }
        (nb, cfg.opn4_proj)
    } else {
        (0, 0)
    };
    if cfg.hidden2 > 64 || !cfg.hidden2.is_multiple_of(8) {
        return Err(format!(
            "--hidden2 must be 0 or a multiple of 8 in 8..=64 (got {})",
            cfg.hidden2
        )
        .into());
    }

    // OPN4 1 層目中間特徴量を並列事前抽出する。
    let (val_opn4, train_opn4) = if let Some(m) = model.filter(|_| opn4_proj > 0) {
        let t_ext = Instant::now();
        let mut vo = Vec::with_capacity(val_data.len());
        for pos in val_data {
            vo.push(
                m.extract_opn4_l1(&pos.board)
                    .ok_or("failed to extract OPN4 L1 features for validation board")?,
            );
        }
        let n = train_recs.len();
        let mut to = vec![(0u8, [0i16; OPN4_L1_DIM]); n];
        let chunk = n.div_ceil(threads);
        std::thread::scope(|s| {
            let mut rem = to.as_mut_slice();
            for tid in 0..threads {
                let lo = tid * chunk;
                let hi = ((tid + 1) * chunk).min(n);
                let len = hi.saturating_sub(lo);
                let (slice, rest) = rem.split_at_mut(len);
                rem = rest;
                let recs = &train_recs[lo..hi];
                s.spawn(move || {
                    for (dst, rec) in slice.iter_mut().zip(recs.iter()) {
                        if let Some(board) = Board::from_bits(rec.player, rec.opponent)
                            && let Some(feat) = m.extract_opn4_l1(&board)
                        {
                            *dst = feat;
                        }
                    }
                });
            }
        });
        println!(
            "extracted OPN4 L1 features ({n_buckets} buckets) for {} pos in {:.2}s",
            n,
            t_ext.elapsed().as_secs_f64()
        );
        (Some(vo), Some(to))
    } else {
        (None, None)
    };

    let mut net = Sm2Net::new(
        spec.total_rows,
        n_buckets,
        opn4_proj,
        cfg.hidden2,
        cfg.skip_to_head,
        n_heads,
        cfg.seed,
    );
    let mut active_pat = 0usize;
    let total_pat = spec.total_rows.saturating_sub(spec.globals_rows);
    for (i, &c) in counts.iter().enumerate().skip(spec.globals_rows) {
        if c < min_count {
            net.active_mask[i] = false;
            net.emb[i * HIDDEN..(i + 1) * HIDDEN].fill(0.0);
        } else {
            active_pat += 1;
        }
    }
    if total_pat > 0 {
        println!(
            "active pattern states: {active_pat} / {total_pat} ({:.1}%, min_count={min_count})",
            100.0 * active_pat as f64 / total_pat as f64
        );
    }

    let mut adam_emb = AdamState::new(net.emb.len());
    let mut adam_w_opn4 = AdamState::new(net.w_opn4.len());
    let mut adam_b_opn4 = AdamState::new(net.b_opn4.len());
    let mut adam_w2 = AdamState::new(net.w2.len());
    let mut adam_b2 = AdamState::new(net.b2.len());
    let mut adam_hw = AdamState::new(net.head_w.len());
    let mut adam_hb = AdamState::new(net.head_b.len());

    let mut workers: Vec<GradBuf> = (0..threads)
        .map(|_| GradBuf::new(&net, spec.total_rows))
        .collect();
    let mut order: Vec<u32> = (0..train_recs.len() as u32).collect();
    let mut rng = StdRng::seed_from_u64(cfg.seed.wrapping_add(101));
    let mut step = 0u64;

    let mut best_nll = f64::INFINITY;
    let mut best_emb = net.emb.clone();
    let mut best_w_opn4 = net.w_opn4.clone();
    let mut best_b_opn4 = net.b_opn4.clone();
    let mut best_w2 = net.w2.clone();
    let mut best_b2 = net.b2.clone();
    let mut best_hw = net.head_w.clone();
    let mut best_hb = net.head_b.clone();

    let l1 = net.l1_dim;
    let h2 = net.hidden2;
    let hi = net.head_in;

    for ep in 1..=cfg.epochs {
        order.shuffle(&mut rng);
        let lr_t = cfg.lr
            * (0.1
                + 0.9
                    * 0.5
                    * (1.0 + (std::f32::consts::PI * (ep - 1) as f32 / cfg.epochs as f32).cos()));
        let mut ep_loss = 0.0f64;
        let mut ep_w = 0.0f64;

        let mut pos = 0usize;
        while pos < order.len() {
            let end = (pos + batch_size).min(order.len());
            let batch_ids = &order[pos..end];
            pos = end;

            let n_sub = batch_ids.len().div_ceil(threads);
            let net_ref = &net;
            let op_arr = train_opn4.as_deref();

            std::thread::scope(|s| {
                for (tid, wb) in workers.iter_mut().enumerate() {
                    let lo = tid * n_sub;
                    let hi_b = ((tid + 1) * n_sub).min(batch_ids.len());
                    let ids = if lo < hi_b { &batch_ids[lo..hi_b] } else { &[] };
                    s.spawn(move || {
                        enable_ftz_daz();
                        wb.reset();
                        let mut emb_pre = [0.0f32; HIDDEN];
                        let mut l1_out = vec![0.0f32; l1];
                        let mut h2_out = vec![0.0f32; h2];
                        let mut head_inp = vec![0.0f32; hi];
                        let mut g_head_inp = vec![0.0f32; hi];
                        let mut g_l1 = vec![0.0f32; l1];

                        for &rid_u32 in ids {
                            let rid = rid_u32 as usize;
                            let rec = &train_recs[rid];
                            let Some(board) = Board::from_bits(rec.player, rec.opponent) else {
                                continue;
                            };
                            let emp = board.empty_count();
                            spec.extract(&board, i32::from(rec.eval_d0), true, &mut wb.feats);
                            let op = op_arr.map(|a| (a[rid].0, &a[rid].1));
                            net_ref.forward(
                                &wb.feats,
                                op,
                                &mut emb_pre,
                                &mut l1_out,
                                &mut h2_out,
                                &mut head_inp,
                            );

                            g_head_inp.fill(0.0);
                            let mut any_grad = false;

                            let mut process_target = |head: usize, u: f32, wt: f32| {
                                let (z, m) = net_ref.predict_z_and_m(&head_inp, head);
                                let u2 = u * u;
                                wb.loss += f64::from(wt)
                                    * (f64::from(m).ln() + 0.5 * f64::from(u2) / f64::from(m * m));
                                wb.w_sum += f64::from(wt);

                                let d = 1.0 - u2 / (m * m);
                                let raw_m = z.clamp(-2.5, 2.5).exp();
                                let dz = if (raw_m <= MIN_MULT && d > 0.0)
                                    || (raw_m >= MAX_MULT && d < 0.0)
                                {
                                    0.0
                                } else {
                                    d.clamp(-50.0, 50.0) * wt
                                };
                                if dz != 0.0 {
                                    any_grad = true;
                                    let h_off = head * hi;
                                    for k in 0..hi {
                                        wb.g_head_w[h_off + k] += dz * head_inp[k];
                                        g_head_inp[k] += dz * net_ref.head_w[h_off + k];
                                    }
                                    wb.g_head_b[head] += dz;
                                }
                            };

                            if rec.kind == KIND_EXACT_ONLY {
                                if rec.exact != EXACT_NONE
                                    && let Some(rule) = fast_rules.exact[usize::from(emp)]
                                    && rule.shallow_depth == rec.depth_arg
                                {
                                    let pred =
                                        rule.slope * f64::from(rec.values[0]) + rule.intercept;
                                    let u = ((f64::from(rec.exact) - pred) / rule.deviation) as f32;
                                    let hd =
                                        head_index(cfg.head_mode, true, emp, rule.shallow_depth)
                                            as usize;
                                    process_target(hd, u, cfg.exact_weight);
                                }
                            } else if rec.kind == KIND_MID_FULL {
                                let max_d = usize::from(rec.depth_arg).min(MAX_TRAIN_VALS - 1);
                                for d in 4..=max_d {
                                    if let Some(rule) = fast_rules.mid[d][usize::from(emp)] {
                                        let s = usize::from(rule.shallow_depth);
                                        if s <= max_d {
                                            let pred = rule.slope * f64::from(rec.values[s])
                                                + rule.intercept;
                                            let u = ((f64::from(rec.values[d]) - pred)
                                                / rule.deviation)
                                                as f32;
                                            let hd = head_index(
                                                cfg.head_mode,
                                                false,
                                                d as u8,
                                                rule.shallow_depth,
                                            )
                                                as usize;
                                            process_target(hd, u, 1.0);
                                        }
                                    }
                                }
                                if rec.exact != EXACT_NONE
                                    && let Some(rule) = fast_rules.exact[usize::from(emp)]
                                {
                                    let s = usize::from(rule.shallow_depth);
                                    if s <= max_d {
                                        let pred =
                                            rule.slope * f64::from(rec.values[s]) + rule.intercept;
                                        let u =
                                            ((f64::from(rec.exact) - pred) / rule.deviation) as f32;
                                        let hd = head_index(
                                            cfg.head_mode,
                                            true,
                                            emp,
                                            rule.shallow_depth,
                                        ) as usize;
                                        process_target(hd, u, cfg.exact_weight);
                                    }
                                }
                            }

                            if !any_grad {
                                continue;
                            }

                            g_l1.fill(0.0);
                            if h2 == 0 {
                                g_l1[..l1].copy_from_slice(&g_head_inp[..l1]);
                            } else {
                                if cfg.skip_to_head {
                                    for i in 0..l1 {
                                        g_l1[i] += g_head_inp[h2 + i];
                                    }
                                }
                                for j in 0..h2 {
                                    if h2_out[j] > 0.0 {
                                        wb.g_b2[j] += g_head_inp[j];
                                    }
                                }
                                for i in 0..l1 {
                                    let li = l1_out[i];
                                    let wrow = &net_ref.w2[i * h2..(i + 1) * h2];
                                    let grow = &mut wb.g_w2[i * h2..(i + 1) * h2];
                                    let mut acc = 0.0f32;
                                    for j in 0..h2 {
                                        if h2_out[j] > 0.0 {
                                            let gj = g_head_inp[j];
                                            grow[j] += li * gj;
                                            acc += gj * wrow[j];
                                        }
                                    }
                                    g_l1[i] += acc;
                                }
                            }

                            if opn4_proj > 0
                                && let Some((bkt_u8, x)) = op
                            {
                                let bkt = usize::from(bkt_u8).min(n_buckets - 1);
                                let w_base = bkt * OPN4_L1_DIM * opn4_proj;
                                let b_base = bkt * opn4_proj;
                                let mut any_op = false;
                                let mut g_op = [0.0f32; 64];
                                for j in 0..opn4_proj {
                                    if l1_out[HIDDEN + j] > 0.0 {
                                        g_op[j] = g_l1[HIDDEN + j];
                                        wb.g_b_opn4[b_base + j] += g_op[j];
                                        if g_op[j] != 0.0 {
                                            any_op = true;
                                        }
                                    }
                                }
                                if any_op {
                                    for (i, &xv) in x.iter().enumerate() {
                                        if xv == 0 {
                                            continue;
                                        }
                                        let xi = f32::from(xv) * opn4_l1_scale(i);
                                        let grow = &mut wb.g_w_opn4
                                            [w_base + i * opn4_proj..w_base + (i + 1) * opn4_proj];
                                        for (dst, &go) in grow.iter_mut().zip(&g_op[..opn4_proj]) {
                                            *dst += xi * go;
                                        }
                                    }
                                }
                            }

                            let mut g_emb_pre = [0.0f32; HIDDEN];
                            for k in 0..HIDDEN {
                                g_emb_pre[k] = if emb_pre[k] > 0.0 { g_l1[k] } else { 0.0 };
                            }
                            for &idx in &wb.feats {
                                let i = idx as usize;
                                if !net_ref.active_mask[i] {
                                    continue;
                                }
                                if !wb.touched_flag[i] {
                                    wb.touched_flag[i] = true;
                                    wb.touched.push(idx);
                                }
                                let grow = &mut wb.g_emb[i * HIDDEN..(i + 1) * HIDDEN];
                                for k in 0..HIDDEN {
                                    grow[k] += g_emb_pre[k];
                                }
                            }
                        }
                    });
                }
            });

            let mut b_wsum = 0.0f64;
            for wb in &workers {
                ep_loss += wb.loss;
                ep_w += wb.w_sum;
                b_wsum += wb.w_sum;
            }
            if b_wsum <= 0.0 {
                continue;
            }
            let inv_w = (1.0 / b_wsum) as f32;
            step += 1;
            let bc1 = 1.0 - 0.9f32.powi(step as i32);
            let bc2 = 1.0 - 0.999f32.powi(step as i32);

            let (w0, rest) = workers.split_first_mut().unwrap();
            for wb in rest.iter() {
                for (d, &s) in w0.g_head_w.iter_mut().zip(&wb.g_head_w) {
                    *d += s;
                }
                for (d, &s) in w0.g_head_b.iter_mut().zip(&wb.g_head_b) {
                    *d += s;
                }
                for (d, &s) in w0.g_w2.iter_mut().zip(&wb.g_w2) {
                    *d += s;
                }
                for (d, &s) in w0.g_b2.iter_mut().zip(&wb.g_b2) {
                    *d += s;
                }
                for (d, &s) in w0.g_w_opn4.iter_mut().zip(&wb.g_w_opn4) {
                    *d += s;
                }
                for (d, &s) in w0.g_b_opn4.iter_mut().zip(&wb.g_b_opn4) {
                    *d += s;
                }
            }
            for v in &mut w0.g_head_w {
                *v *= inv_w;
            }
            for v in &mut w0.g_head_b {
                *v *= inv_w;
            }
            for v in &mut w0.g_w2 {
                *v *= inv_w;
            }
            for v in &mut w0.g_b2 {
                *v *= inv_w;
            }
            for v in &mut w0.g_w_opn4 {
                *v *= inv_w;
            }
            for v in &mut w0.g_b_opn4 {
                *v *= inv_w;
            }

            adam_hw.step_dense(&mut net.head_w, &w0.g_head_w, lr_t, cfg.l2_dense, bc1, bc2);
            adam_hb.step_dense(&mut net.head_b, &w0.g_head_b, lr_t, 0.0, bc1, bc2);
            if !net.w2.is_empty() {
                adam_w2.step_dense(&mut net.w2, &w0.g_w2, lr_t, cfg.l2_dense, bc1, bc2);
                adam_b2.step_dense(&mut net.b2, &w0.g_b2, lr_t, 0.0, bc1, bc2);
            }
            if !net.w_opn4.is_empty() {
                adam_w_opn4.step_dense(&mut net.w_opn4, &w0.g_w_opn4, lr_t, cfg.l2_dense, bc1, bc2);
                adam_b_opn4.step_dense(&mut net.b_opn4, &w0.g_b_opn4, lr_t, 0.0, bc1, bc2);
            }

            for wb in rest.iter() {
                for &idx in &wb.touched {
                    let i = idx as usize;
                    if !w0.touched_flag[i] {
                        w0.touched_flag[i] = true;
                        w0.touched.push(idx);
                    }
                    let dst = &mut w0.g_emb[i * HIDDEN..(i + 1) * HIDDEN];
                    let src = &wb.g_emb[i * HIDDEN..(i + 1) * HIDDEN];
                    for k in 0..HIDDEN {
                        dst[k] += src[k];
                    }
                }
            }
            for &idx in &w0.touched {
                let i = idx as usize;
                let l2 = if i < spec.globals_rows {
                    0.0
                } else {
                    cfg.l2_emb
                };
                let off = i * HIDDEN;
                for k in 0..HIDDEN {
                    let p = net.emb[off + k];
                    let gi = w0.g_emb[off + k] * inv_w + l2 * p;
                    adam_emb.m[off + k] = 0.9 * adam_emb.m[off + k] + 0.1 * gi;
                    adam_emb.v[off + k] = 0.999 * adam_emb.v[off + k] + 0.001 * gi * gi;
                    let mh = adam_emb.m[off + k] / bc1;
                    let vh = adam_emb.v[off + k] / bc2;
                    net.emb[off + k] = p - lr_t * mh / (vh.sqrt() + 1e-8);
                }
            }
        }

        let va_all = eval_sm2_slice(val_data, val_opn4.as_deref(), &net, |_, _| true);
        let mark = if va_all.model_nll < best_nll {
            best_nll = va_all.model_nll;
            best_emb = net.emb.clone();
            best_w_opn4 = net.w_opn4.clone();
            best_b_opn4 = net.b_opn4.clone();
            best_w2 = net.w2.clone();
            best_b2 = net.b2.clone();
            best_hw = net.head_w.clone();
            best_hb = net.head_b.clone();
            "*"
        } else {
            ""
        };
        if ep == 1 || ep == cfg.epochs || ep % 2 == 0 || !mark.is_empty() {
            println!(
                "ep {:2}/{} lr={:.4} | train_nll={:.4} | val_nll={:.4} (base={:.4}, d={:+.4}) {} [{:.1}s]",
                ep,
                cfg.epochs,
                lr_t,
                ep_loss / ep_w.max(1.0),
                va_all.model_nll,
                va_all.base_nll,
                va_all.model_nll - va_all.base_nll,
                mark,
                t0.elapsed().as_secs_f64()
            );
        }
    }

    net.emb = best_emb;
    net.w_opn4 = best_w_opn4;
    net.b_opn4 = best_b_opn4;
    net.w2 = best_w2;
    net.b2 = best_b2;
    net.head_w = best_hw;
    net.head_b = best_hb;

    println!("\n=== BEST VALIDATION BREAKDOWN (SM2) ===");
    let vo = val_opn4.as_deref();
    print_sm2_eval("ALL", &eval_sm2_slice(val_data, vo, &net, |_, _| true));
    print_sm2_eval(
        "ALL close(|e|<=16)",
        &eval_sm2_slice(val_data, vo, &net, |p, _| p.eval_d0.abs() <= 16),
    );
    print_sm2_eval(
        "mid d=4..10",
        &eval_sm2_slice(val_data, vo, &net, |_, t| !t.exact && t.depth <= 10),
    );
    print_sm2_eval(
        "mid d=11..12(OOD)",
        &eval_sm2_slice(val_data, vo, &net, |_, t| !t.exact && t.depth >= 11),
    );
    print_sm2_eval(
        "mid close(|e|<=16)",
        &eval_sm2_slice(val_data, vo, &net, |p, t| !t.exact && p.eval_d0.abs() <= 16),
    );
    print_sm2_eval(
        "exact e=12..15",
        &eval_sm2_slice(val_data, vo, &net, |_, t| t.exact && t.empties <= 15),
    );
    print_sm2_eval(
        "exact e=16..19",
        &eval_sm2_slice(val_data, vo, &net, |_, t| {
            t.exact && (16..=19).contains(&t.empties)
        }),
    );
    print_sm2_eval(
        "exact e=20..23",
        &eval_sm2_slice(val_data, vo, &net, |_, t| {
            t.exact && (20..=23).contains(&t.empties)
        }),
    );
    print_sm2_eval(
        "exact e=24..28",
        &eval_sm2_slice(val_data, vo, &net, |_, t| t.exact && t.empties >= 24),
    );
    print_sm2_eval(
        "ex close(|e|<=16)",
        &eval_sm2_slice(val_data, vo, &net, |p, t| t.exact && p.eval_d0.abs() <= 16),
    );

    if let Some(out_path) = out {
        let (n_mid, n_ex, sm, se, q_nll) = recalibrate_quantized(val_data, vo, &net);
        if n_mid < MIN_TAIL_SAMPLES || n_ex < MIN_TAIL_SAMPLES {
            return Err(format!(
                "validation set needs at least {MIN_TAIL_SAMPLES} midgame and {MIN_TAIL_SAMPLES} exact targets \
                 to export recalibrated sigmas (mid={n_mid}, exact={n_ex})"
            )
            .into());
        }
        println!("quantized val_nll={q_nll:.4} (float={best_nll:.4})");
        save_sm2_binary(out_path, cfg, spec, &net, sm, se)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sm2_save_loads_in_engine_and_round_trips_bytes() {
        let dir = crate::test_dir("sm2");
        for (fset, opn4_proj, hidden2) in [
            (FeatureSet::Lines8, 32usize, 24usize),
            (FeatureSet::Globals, 48, 24),
            (FeatureSet::Core6, 0, 16),
        ] {
            let spec = FeatureSpec::new_with_signed(fset, true, true);
            let cfg = Sm2TrainConfig {
                features: fset,
                head_mode: HeadMode::PerDepth,
                signed_eval: true,
                opn4_proj,
                hidden2,
                skip_to_head: true,
                epochs: 1,
                batch_size: 64,
                lr: 0.005,
                l2_emb: 1e-4,
                l2_dense: 2e-4,
                exact_weight: 2.0,
                threads: 1,
                seed: 7,
            };
            let n_buckets = if opn4_proj > 0 { 6 } else { 0 };
            let net = Sm2Net::new(
                spec.total_rows,
                n_buckets,
                opn4_proj,
                hidden2,
                true,
                head_count(HeadMode::PerDepth),
                42,
            );
            let sm = [1.356, 1.430, 2.034, 2.511, 2.882];
            let se = [1.359, 1.433, 2.048, 2.522, 2.864];
            let path = dir.join(format!("{fset:?}_{opn4_proj}_{hidden2}.sm2"));
            save_sm2_binary(&path, &cfg, &spec, &net, sm, se).unwrap();

            let engine_sm = SigmaMultModel::from_file(&path).unwrap();
            assert!(engine_sm.is_valid());
            assert!(engine_sm.has_default_runtime_config());
            assert_eq!(engine_sm.sigmas.midgame, sm);
            assert_eq!(engine_sm.sigmas.exact, se);
            let mut rt = Vec::new();
            engine_sm.write_to(&mut rt).unwrap();
            assert_eq!(rt, fs::read(&path).unwrap());
        }
        fs::remove_dir_all(dir).unwrap();
    }
}
