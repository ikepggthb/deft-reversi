#![allow(unsafe_op_in_unsafe_fn, clippy::needless_range_loop)]
//! Plan A Final (`OPA4` = `A8_W16_3BFiLM`): 現行 14 パターン基盤・3 バケット＋Phase FiLM・
//! 64B/状態（48d main + 8d 4空間群 + 8d 加算スキップ）・横×縦軸交差・11 大域特徴・W2 (`160 -> 16`)。
//!
//! - メモリ使用量: 3 バケット × 586,116 状態 × 64B = **107.3 MiB**（現行 `v6` の半分）。
//! - 推論カーネル: 4 方向重み共有 `AVX-VNNI` (`vpdpbusd`) / 飽和回避 `AVX2` / スカラー完全一致。
//! - 終盤軽量オーダリング（`use_pen == false`）専用ヘッド（`Ord-1 / Ord-2 / Ord-3`）を内蔵。

use super::{
    FEATURE_COUNT, HugeSlice, NN_WEIGHT_COUNT, PHASE_COUNT,
    globals11::{EndgameOrderingHead, GLOBALS11_COUNT, compute_globals11_q10},
    pattern::definition::NN_OFFSETS,
};
use crate::Board;
use std::{
    io::{self, Read, Write},
    sync::Arc,
};

pub const PA_TAG: &[u8; 4] = b"OPA4";
pub const PA_BUCKETS: usize = 3;
pub const PA_STATES: usize = NN_WEIGHT_COUNT; // 586,116
pub const PA_EMB_DIM: usize = 64;
pub const PA_MAIN_DIM: usize = 48;
pub const PA_LOCAL_DIM: usize = 8;
pub const PA_SKIP_DIM: usize = 8;
pub const PA_PW: usize = 24;
pub const PA_LOCAL_IN: usize = 64; // 24 (D) + 16 (4-group) + 24 (Horz x Vert)
pub const PA_W2_IN: usize = 4 * PA_PW + PA_LOCAL_IN; // 160
pub const PA_SECOND: usize = 16;
pub const PA_B1_TOTAL: usize = 80; // 48 main + 32 (4 groups * 8)

pub const PA_OFF_W1_GLOB: usize = 0;
pub const PA_OFF_B1: usize = GLOBALS11_COUNT * PA_B1_TOTAL; // 880
pub const PA_OFF_GAMMA: usize = PA_OFF_B1 + PA_B1_TOTAL; // 960
pub const PA_OFF_W2_C4: usize = PA_OFF_GAMMA + PA_B1_TOTAL; // 1040
pub const PA_OFF_W2_LOC: usize = PA_OFF_W2_C4 + 4 * PA_PW * PA_SECOND; // 2576
pub const PA_OFF_B2: usize = PA_OFF_W2_LOC + PA_LOCAL_IN * PA_SECOND; // 3600
pub const PA_OFF_OUT: usize = PA_OFF_B2 + PA_SECOND; // 3616
pub const PA_OFF_SKIP_W: usize = PA_OFF_OUT + PA_SECOND; // 3632
pub const PA_OFF_BIAS: usize = PA_OFF_SKIP_W + PA_SKIP_DIM; // 3640
pub const PA_HEAD_LEN: usize = PA_OFF_BIAS + 1; // 3641

const PA_SLOT: [u8; 14] = [0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 1, 0, 0, 1];
const PA_GRP4: [u8; 14] = [0, 0, 2, 2, 3, 3, 3, 3, 1, 0, 2, 1, 1, 2];

#[inline(always)]
pub const fn pa_bucket(phase: usize) -> usize {
    let b = phase / 20;
    if b < PA_BUCKETS { b } else { PA_BUCKETS - 1 }
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct PlanAState {
    pub emb: [i8; PA_EMB_DIM],
}

#[derive(Clone)]
#[repr(align(64))]
struct PackedHeadA {
    /// Input-quad-major `W2`: `[PA_W2_IN / 4 = 40 quads][16 outputs][4]` = 2,560 bytes (L1 resident!).
    /// Order matches `src[r][0..160]` = `[C4 d=0..3 (96), D (24), 4Grp (16), Axis (24)]`.
    w2_i8: [i8; PA_W2_IN * PA_SECOND],
    /// Global input weights `[11][80]` (`i16` at Q10 = 1024, scalar reference).
    w1_glob: [[i16; PA_B1_TOTAL]; GLOBALS11_COUNT],
    /// Global weights packed for AVX2 `vpmaddwd`: `[10 ch-groups of 8][6 global pairs][16 i16]`.
    w1_glob_pairs: [[[i16; 16]; 6]; PA_B1_TOTAL / 8],
    /// Layer 1 bias (`i16` at Q8 = 256).
    b1_q256: [i16; PA_B1_TOTAL],
    /// Phase FiLM channel scale (`i16` at Q13 = 8192 for `mulhrs(acc << 2, gamma)`).
    gamma_q8192: [i16; PA_B1_TOTAL],
    /// Layer 2 bias (`i32` at Q10 = 1024).
    b2_q10: [i32; PA_SECOND],
    /// Output weights (`i16` at Q7 = 128).
    out_i16: [i16; PA_SECOND],
    /// Skip weights (`i16` at Q10 = 1024).
    skip_w_q10: [i16; PA_SKIP_DIM],
    /// Per-phase `w2_i8` dequant scale (`w_q10 ≈ w_i8 * w2_scale`).
    w2_scale: i32,
    /// Output bias (`i32` at Q7 = 128).
    bias_128: i32,
}

#[derive(Clone)]
pub struct PlanANetwork {
    embeddings: Arc<HugeSlice<PlanAState>>,
    raw_heads: Vec<Vec<f32>>,
    packed: Vec<PackedHeadA>,
    ordering_head: EndgameOrderingHead,
}

impl PlanANetwork {
    pub fn from_f32(
        embeddings_f32: &[f32],
        heads_f32: &[Vec<f32>],
        ordering_head: EndgameOrderingHead,
    ) -> Result<Self, &'static str> {
        let total_states = PA_BUCKETS * PA_STATES;
        if embeddings_f32.len() != total_states * PA_EMB_DIM
            || heads_f32.len() != PHASE_COUNT
            || heads_f32.iter().any(|h| h.len() != PA_HEAD_LEN)
        {
            return Err("invalid PlanA (OPA4) dimensions");
        }
        let mut emb = HugeSlice::new_filled(total_states, PlanAState { emb: [0; PA_EMB_DIM] });
        let dst = emb.as_mut_slice();
        for (st, row) in dst.iter_mut().enumerate() {
            let src = &embeddings_f32[st * PA_EMB_DIM..(st + 1) * PA_EMB_DIM];
            for k in 0..(PA_MAIN_DIM + PA_LOCAL_DIM) {
                row.emb[k] = (src[k].clamp(-0.5, 0.5) * 256.0)
                    .round()
                    .clamp(-127.0, 127.0) as i8;
            }
            for k in (PA_MAIN_DIM + PA_LOCAL_DIM)..PA_EMB_DIM {
                row.emb[k] = (src[k].clamp(-1.0, 1.0) * 128.0)
                    .round()
                    .clamp(-127.0, 127.0) as i8;
            }
        }
        let packed = heads_f32.iter().map(|h| Self::pack_head(h)).collect();
        Ok(Self {
            embeddings: Arc::new(emb),
            raw_heads: heads_f32.to_vec(),
            packed,
            ordering_head,
        })
    }

    pub fn set_ordering_head(&mut self, head: EndgameOrderingHead) {
        self.ordering_head = head;
    }

    pub fn ordering_head(&self) -> &EndgameOrderingHead {
        &self.ordering_head
    }

    fn pack_head(h: &[f32]) -> PackedHeadA {
        let mut w1_glob = [[0i16; PA_B1_TOTAL]; GLOBALS11_COUNT];
        for g in 0..GLOBALS11_COUNT {
            for ch in 0..PA_B1_TOTAL {
                w1_glob[g][ch] = (h[PA_OFF_W1_GLOB + g * PA_B1_TOTAL + ch] * 1024.0)
                    .round()
                    .clamp(-32767.0, 32767.0) as i16;
            }
        }
        let mut w1_glob_pairs = [[[0i16; 16]; 6]; PA_B1_TOTAL / 8];
        for cg in 0..(PA_B1_TOTAL / 8) {
            for gp in 0..6 {
                let g0 = gp * 2;
                let g1 = g0 + 1;
                for lane in 0..8 {
                    let ch = cg * 8 + lane;
                    w1_glob_pairs[cg][gp][lane * 2] = w1_glob[g0][ch];
                    w1_glob_pairs[cg][gp][lane * 2 + 1] =
                        if g1 < GLOBALS11_COUNT { w1_glob[g1][ch] } else { 0 };
                }
            }
        }
        let mut b1_q256 = [0i16; PA_B1_TOTAL];
        let mut gamma_q8192 = [0i16; PA_B1_TOTAL];
        for ch in 0..PA_B1_TOTAL {
            b1_q256[ch] = (h[PA_OFF_B1 + ch] * 256.0)
                .round()
                .clamp(-32767.0, 32767.0) as i16;
            gamma_q8192[ch] = (h[PA_OFF_GAMMA + ch] * 8192.0)
                .round()
                .clamp(-32767.0, 32767.0) as i16;
        }
        // Pack W2 (160 x 16) into quad-major i8: [40 quads][16 outputs][4]
        let w2_slice = &h[PA_OFF_W2_C4..PA_OFF_B2];
        let max_abs = w2_slice.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let w2_scale = ((max_abs * 1024.0 / 127.0).ceil() as i32).max(1);
        let inv_scale = 1024.0 / w2_scale as f32;
        let mut w2_i8 = [0i8; PA_W2_IN * PA_SECOND];
        for s in 0..PA_W2_IN {
            let quad = s / 4;
            let lane = s % 4;
            for j in 0..PA_SECOND {
                let wf = w2_slice[s * PA_SECOND + j];
                w2_i8[(quad * PA_SECOND + j) * 4 + lane] =
                    (wf * inv_scale).round().clamp(-127.0, 127.0) as i8;
            }
        }
        let mut b2_q10 = [0i32; PA_SECOND];
        let mut out_i16 = [0i16; PA_SECOND];
        for j in 0..PA_SECOND {
            b2_q10[j] = (h[PA_OFF_B2 + j] * 1024.0).round() as i32;
            out_i16[j] = (h[PA_OFF_OUT + j] * 128.0)
                .round()
                .clamp(-32767.0, 32767.0) as i16;
        }
        let mut skip_w_q10 = [0i16; PA_SKIP_DIM];
        for k in 0..PA_SKIP_DIM {
            skip_w_q10[k] = (h[PA_OFF_SKIP_W + k] * 1024.0)
                .round()
                .clamp(-32767.0, 32767.0) as i16;
        }
        let bias_128 = (h[PA_OFF_BIAS] * 128.0).round() as i32;
        PackedHeadA {
            w2_i8,
            w1_glob,
            w1_glob_pairs,
            b1_q256,
            gamma_q8192,
            b2_q10,
            out_i16,
            skip_w_q10,
            w2_scale,
            bias_128,
        }
    }

    pub fn write(&self, mut out: impl Write) -> io::Result<()> {
        out.write_all(PA_TAG)?;
        let slice = self.embeddings.as_slice();
        // SAFETY: `PlanAState` is `#[repr(C, align(64))]` with `[i8; 64]`, no padding.
        let emb_bytes = unsafe {
            std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), slice.len() * PA_EMB_DIM)
        };
        out.write_all(emb_bytes)?;
        for h in &self.raw_heads {
            for &v in h {
                out.write_all(&v.to_le_bytes())?;
            }
        }
        self.ordering_head.write(&mut out)
    }

    pub fn read(mut input: impl Read) -> io::Result<Self> {
        let total_states = PA_BUCKETS * PA_STATES;
        let mut emb = HugeSlice::new_filled(total_states, PlanAState { emb: [0; PA_EMB_DIM] });
        {
            let slice = emb.as_mut_slice();
            let emb_bytes = unsafe {
                std::slice::from_raw_parts_mut(
                    slice.as_mut_ptr().cast::<u8>(),
                    slice.len() * PA_EMB_DIM,
                )
            };
            input.read_exact(emb_bytes)?;
        }
        let mut raw_heads = Vec::with_capacity(PHASE_COUNT);
        let mut hbuf = vec![0u8; PA_HEAD_LEN * 4];
        for _ in 0..PHASE_COUNT {
            input.read_exact(&mut hbuf)?;
            let h: Vec<f32> = hbuf
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            raw_heads.push(h);
        }
        let ordering_head = EndgameOrderingHead::read(&mut input)?;
        let packed = raw_heads.iter().map(|h| Self::pack_head(h)).collect();
        Ok(Self {
            embeddings: Arc::new(emb),
            raw_heads,
            packed,
            ordering_head,
        })
    }

    /// フル推論（1/128 石単位の NN + 8d スキップ出力）。
    #[inline]
    pub fn evaluate(
        &self,
        phase: usize,
        board: &Board,
        indices: &[u16; FEATURE_COUNT],
        my_m: u32,
        opp_m: u32,
    ) -> i32 {
        let globals = compute_globals11_q10(board, my_m, opp_m);
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            if std::arch::is_x86_feature_detected!("avxvnni") {
                unsafe { self.evaluate_avxvnni(phase, indices, globals) }
            } else {
                unsafe { self.evaluate_avx2(phase, indices, globals) }
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            self.evaluate_scalar(phase, indices, globals)
        }
    }

    /// 終盤軽量オーダリング専用経路（`use_pen == false` 用：`Ord-1 / Ord-2 / Ord-3`、未設定時はフル評価）。
    #[inline]
    pub fn evaluate_ordering(
        &self,
        phase: usize,
        board: &Board,
        indices: &[u16; FEATURE_COUNT],
        my_m: u32,
        opp_m: u32,
    ) -> i32 {
        match self.ordering_head.mode {
            1 => self.eval_ord1(phase, board, indices, my_m, opp_m),
            2 => self.eval_ord2(phase, board, indices, my_m, opp_m),
            3 => self.eval_ord3(phase, board, indices, my_m, opp_m),
            _ => self.evaluate(phase, board, indices, my_m, opp_m),
        }
    }

    #[inline(always)]
    fn mulhrs_i16(a: i16, b: i16) -> i16 {
        (((i32::from(a) * i32::from(b)) + 16384) >> 15) as i16
    }

    #[inline(always)]
    fn pw_q8(a: i16, b: i16) -> u8 {
        let h0 = a.clamp(0, 255) as u16;
        let h1 = b.clamp(0, 255) as u16;
        ((h0.wrapping_mul(h1).saturating_add(128)) >> 8) as u8
    }

    #[inline]
    fn compute_base_q256(head: &PackedHeadA, globals: [i16; GLOBALS11_COUNT]) -> [i16; PA_B1_TOTAL] {
        let mut base = head.b1_q256;
        for ch in 0..PA_B1_TOTAL {
            let mut acc = 0i32;
            for g in 0..GLOBALS11_COUNT {
                acc += i32::from(globals[g]) * i32::from(head.w1_glob[g][ch]);
            }
            base[ch] = base[ch].wrapping_add((acc >> 12) as i16);
        }
        base
    }

    /// スカラー参照実装（全 SIMD カーネルとのビット完全一致テスト基準）。
    pub fn evaluate_scalar(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        globals: [i16; GLOBALS11_COUNT],
    ) -> i32 {
        let head = &self.packed[phase];
        let bkt_off = pa_bucket(phase) * PA_STATES;
        let table = &self.embeddings.as_slice()[bkt_off..bkt_off + PA_STATES];

        let mut a = [[0i16; PA_MAIN_DIM]; 4];
        let mut b = [[0i16; PA_MAIN_DIM]; 4];
        let mut rows = [[0i16; PA_MAIN_DIM]; 4];
        let mut grp = [[[0i16; PA_LOCAL_DIM]; 4]; 4]; // [dir][g4][8]
        let mut skip_sum = [0i16; PA_SKIP_DIM];

        for pat in 0..14 {
            let off = NN_OFFSETS[pat];
            let sl = PA_SLOT[pat];
            let g4 = PA_GRP4[pat] as usize;
            for r in 0..4 {
                let st = &table[off + usize::from(indices[pat * 4 + r])].emb;
                if sl == 0 {
                    for k in 0..PA_MAIN_DIM {
                        a[r][k] = a[r][k].wrapping_add(i16::from(st[k]));
                    }
                } else {
                    for k in 0..PA_MAIN_DIM {
                        b[r][k] = b[r][k].wrapping_add(i16::from(st[k]));
                    }
                }
                if pat < 4 {
                    for k in 0..PA_MAIN_DIM {
                        rows[r][k] = rows[r][k].wrapping_add(i16::from(st[k]));
                    }
                }
                for k in 0..PA_LOCAL_DIM {
                    grp[r][g4][k] = grp[r][g4][k].wrapping_add(i16::from(st[PA_MAIN_DIM + k]));
                }
                for k in 0..PA_SKIP_DIM {
                    skip_sum[k] = skip_sum[k].wrapping_add(i16::from(st[PA_MAIN_DIM + PA_LOCAL_DIM + k]));
                }
            }
        }

        let mut skip_acc = 0i32;
        for k in 0..PA_SKIP_DIM {
            skip_acc += i32::from(skip_sum[k]) * i32::from(head.skip_w_q10[k]);
        }
        let skip_out_128 = (skip_acc + 512) >> 10;

        let base = Self::compute_base_q256(head, globals);
        let mut s_pw = [[0u8; PA_PW]; 4];
        let mut d_pw = [[0u8; PA_PW]; 4];
        let mut g_pw = [[0u8; 16]; 4];
        let mut hv_pw = [[0u8; PA_PW]; 2]; // [0] = c02, [1] = c13

        for r in 0..4 {
            let mut pre_s = [0i16; PA_MAIN_DIM];
            let mut pre_d = [0i16; PA_MAIN_DIM];
            for k in 0..PA_MAIN_DIM {
                let gm = head.gamma_q8192[k];
                let bk = base[k];
                let sv = a[r][k].wrapping_add(b[r][k]);
                let dv = a[r][k].wrapping_sub(b[r][k]);
                pre_s[k] = Self::mulhrs_i16(sv.wrapping_shl(2), gm).wrapping_add(bk);
                pre_d[k] = Self::mulhrs_i16(dv.wrapping_shl(2), gm).wrapping_add(bk);
            }
            for j in 0..PA_PW {
                s_pw[r][j] = Self::pw_q8(pre_s[j], pre_s[j + PA_PW]);
                d_pw[r][j] = Self::pw_q8(pre_d[j], pre_d[j + PA_PW]);
            }
            for g4 in 0..4 {
                let mut pl = [0i16; 8];
                for k in 0..8 {
                    let idx = PA_MAIN_DIM + g4 * 8 + k;
                    pl[k] = Self::mulhrs_i16(grp[r][g4][k].wrapping_shl(2), head.gamma_q8192[idx])
                        .wrapping_add(base[idx]);
                }
                for j in 0..4 {
                    g_pw[r][g4 * 4 + j] = Self::pw_q8(pl[j], pl[j + 4]);
                }
            }
        }
        let mut pre_h = [0i16; PA_MAIN_DIM];
        let mut pre_v = [0i16; PA_MAIN_DIM];
        for k in 0..PA_MAIN_DIM {
            let gm = head.gamma_q8192[k];
            let bk = base[k];
            let h_raw = rows[0][k].wrapping_add(rows[2][k]) >> 1;
            let v_raw = rows[1][k].wrapping_add(rows[3][k]) >> 1;
            pre_h[k] = Self::mulhrs_i16(h_raw.wrapping_shl(2), gm).wrapping_add(bk);
            pre_v[k] = Self::mulhrs_i16(v_raw.wrapping_shl(2), gm).wrapping_add(bk);
        }
        for j in 0..PA_PW {
            hv_pw[0][j] = Self::pw_q8(pre_h[j], pre_v[j + PA_PW]);
            hv_pw[1][j] = Self::pw_q8(pre_v[j], pre_h[j + PA_PW]);
        }

        // Pack per-direction W2 input [4][160]
        let mut src = [[0u8; PA_W2_IN]; 4];
        for r in 0..4 {
            for d in 0..4 {
                src[r][d * PA_PW..(d + 1) * PA_PW].copy_from_slice(&s_pw[(d + r) & 3]);
            }
            src[r][96..120].copy_from_slice(&d_pw[r]);
            src[r][120..136].copy_from_slice(&g_pw[r]);
            src[r][136..160].copy_from_slice(&hv_pw[r & 1]);
        }

        // Layer 2 (160 -> 16) + SCReLU + Output
        let mut out_acc = 0i32;
        for r in 0..4 {
            let mut acc = [0i32; PA_SECOND];
            for q in 0..(PA_W2_IN / 4) {
                let u0 = i32::from(src[r][q * 4]);
                let u1 = i32::from(src[r][q * 4 + 1]);
                let u2 = i32::from(src[r][q * 4 + 2]);
                let u3 = i32::from(src[r][q * 4 + 3]);
                for j in 0..PA_SECOND {
                    let w = &head.w2_i8[(q * PA_SECOND + j) * 4..][..4];
                    acc[j] += u0 * i32::from(w[0])
                        + u1 * i32::from(w[1])
                        + u2 * i32::from(w[2])
                        + u3 * i32::from(w[3]);
                }
            }
            for j in 0..PA_SECOND {
                let p2 = ((acc[j] * head.w2_scale) >> 8) + head.b2_q10[j];
                let c = p2.clamp(0, 1024);
                let h2 = (c * c + 512) >> 10;
                out_acc += h2 * i32::from(head.out_i16[j]);
            }
        }
        skip_out_128 + ((out_acc + 512) >> 10) + head.bias_128
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn compute_base_avx2(head: &PackedHeadA, globals: [i16; GLOBALS11_COUNT]) -> [i16; PA_B1_TOTAL] {
        use std::arch::x86_64::*;
        let mut gp_v = [_mm256_setzero_si256(); 6];
        for p in 0..5 {
            let pair = (globals[p * 2] as u16 as u32) | ((globals[p * 2 + 1] as u16 as u32) << 16);
            gp_v[p] = _mm256_set1_epi32(pair as i32);
        }
        gp_v[5] = _mm256_set1_epi32(globals[10] as u16 as i32);

        let mut base = [0i16; PA_B1_TOTAL];
        for v in 0..(PA_B1_TOTAL / 16) {
            let cg0 = v * 2;
            let cg1 = cg0 + 1;
            let mut acc0 = _mm256_setzero_si256();
            let mut acc1 = _mm256_setzero_si256();
            for p in 0..6 {
                let w0 = _mm256_loadu_si256(head.w1_glob_pairs[cg0][p].as_ptr().cast());
                let w1 = _mm256_loadu_si256(head.w1_glob_pairs[cg1][p].as_ptr().cast());
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(gp_v[p], w0));
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(gp_v[p], w1));
            }
            let s0 = _mm256_srai_epi32(acc0, 12);
            let s1 = _mm256_srai_epi32(acc1, 12);
            let packed = _mm256_permute4x64_epi64(_mm256_packs_epi32(s0, s1), 0xD8);
            let b1 = _mm256_loadu_si256(head.b1_q256.as_ptr().add(v * 16).cast());
            _mm256_storeu_si256(base.as_mut_ptr().add(v * 16).cast(), _mm256_add_epi16(b1, packed));
        }
        base
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    #[allow(clippy::type_complexity)]
    unsafe fn build_l1_avx2(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        globals: [i16; GLOBALS11_COUNT],
    ) -> ([i16; PA_SKIP_DIM], i32, [[u8; PA_PW]; 4], [[u8; PA_PW]; 4], [[u8; 16]; 4], [[u8; PA_PW]; 2]) {
        use std::arch::x86_64::*;
        let head = &self.packed[phase];
        let bkt_off = pa_bucket(phase) * PA_STATES;
        let table = self.embeddings.as_slice().as_ptr().add(bkt_off);

        let base = Self::compute_base_avx2(head, globals);
        let gm0 = _mm256_loadu_si256(head.gamma_q8192.as_ptr().cast());
        let gm1 = _mm256_loadu_si256(head.gamma_q8192.as_ptr().add(16).cast());
        let gm2 = _mm256_loadu_si256(head.gamma_q8192.as_ptr().add(32).cast());
        let bk0 = _mm256_loadu_si256(base.as_ptr().cast());
        let bk1 = _mm256_loadu_si256(base.as_ptr().add(16).cast());
        let bk2 = _mm256_loadu_si256(base.as_ptr().add(32).cast());
        let c0 = _mm256_setzero_si256();
        let c255 = _mm256_set1_epi16(255);
        let c128 = _mm256_set1_epi16(128);

        let film_clamp = |x: __m256i, gm: __m256i, bk: __m256i| -> __m256i {
            let f = _mm256_add_epi16(_mm256_mulhrs_epi16(_mm256_slli_epi16(x, 2), gm), bk);
            _mm256_min_epi16(_mm256_max_epi16(f, c0), c255)
        };
        let pw24_store = |p0: __m256i, p1: __m256i, p2: __m256i, dst: &mut [u8; 24]| {
            let hi0 = _mm256_permute2x128_si256(p1, p2, 0x21);
            let m0 = _mm256_srli_epi16(_mm256_adds_epu16(_mm256_mullo_epi16(p0, hi0), c128), 8);
            let p1_lo = _mm256_castsi256_si128(p1);
            let p2_hi = _mm256_extracti128_si256(p2, 1);
            let m1 = _mm_srli_epi16(_mm_adds_epu16(_mm_mullo_epi16(p1_lo, p2_hi), _mm_set1_epi16(128)), 8);
            let pk0 = _mm256_packus_epi16(m0, c0);
            let bytes16 = _mm_unpacklo_epi64(_mm256_castsi256_si128(pk0), _mm256_extracti128_si256(pk0, 1));
            _mm_storeu_si128(dst.as_mut_ptr().cast(), bytes16);
            let pk1 = _mm_packus_epi16(m1, _mm_setzero_si128());
            std::ptr::copy_nonoverlapping(&pk1 as *const __m128i as *const u8, dst.as_mut_ptr().add(16), 8);
        };

        let mut s_pw = [[0u8; PA_PW]; 4];
        let mut d_pw = [[0u8; PA_PW]; 4];
        let mut g_pw = [[0u8; 16]; 4];
        let mut rows_saved = [[0i16; PA_MAIN_DIM]; 4];
        let mut skip_v = _mm_setzero_si128();

        // Outer loop over direction r=0..4 keeps live SIMD regs <= 11 (ZERO stack spills!).
        for r in 0..4 {
            let mut a0 = c0;
            let mut a1 = c0;
            let mut a2 = c0;
            let mut b0 = c0;
            let mut b1 = c0;
            let mut b2 = c0;
            let mut g0 = _mm_setzero_si128();
            let mut g1 = _mm_setzero_si128();
            let mut g2 = _mm_setzero_si128();
            let mut g3 = _mm_setzero_si128();

            macro_rules! acc_pat {
                ($pat:expr, $s0:ident, $s1:ident, $s2:ident, $gv:ident) => {{
                    let idx = usize::from(*indices.get_unchecked($pat * 4 + r));
                    let ptr = (*table.add(NN_OFFSETS[$pat] + idx)).emb.as_ptr();
                    let v0 = _mm256_cvtepi8_epi16(_mm_load_si128(ptr.cast()));
                    let v1 = _mm256_cvtepi8_epi16(_mm_load_si128(ptr.add(16).cast()));
                    let v2 = _mm256_cvtepi8_epi16(_mm_load_si128(ptr.add(32).cast()));
                    let v3 = _mm256_cvtepi8_epi16(_mm_load_si128(ptr.add(48).cast()));
                    $s0 = _mm256_add_epi16($s0, v0);
                    $s1 = _mm256_add_epi16($s1, v1);
                    $s2 = _mm256_add_epi16($s2, v2);
                    $gv = _mm_add_epi16($gv, _mm256_castsi256_si128(v3));
                    skip_v = _mm_add_epi16(skip_v, _mm256_extracti128_si256(v3, 1));
                }};
            }

            acc_pat!(0, a0, a1, a2, g0);
            acc_pat!(1, a0, a1, a2, g0);
            acc_pat!(2, b0, b1, b2, g2);
            acc_pat!(3, b0, b1, b2, g2);
            _mm256_storeu_si256(rows_saved[r].as_mut_ptr().cast(), _mm256_add_epi16(a0, b0));
            _mm256_storeu_si256(rows_saved[r].as_mut_ptr().add(16).cast(), _mm256_add_epi16(a1, b1));
            _mm256_storeu_si256(rows_saved[r].as_mut_ptr().add(32).cast(), _mm256_add_epi16(a2, b2));

            acc_pat!(4, b0, b1, b2, g3);
            acc_pat!(5, b0, b1, b2, g3);
            acc_pat!(6, b0, b1, b2, g3);
            acc_pat!(7, b0, b1, b2, g3);
            acc_pat!(8, a0, a1, a2, g1);
            acc_pat!(9, a0, a1, a2, g0);
            acc_pat!(10, b0, b1, b2, g2);
            acc_pat!(11, a0, a1, a2, g1);
            acc_pat!(12, a0, a1, a2, g1);
            acc_pat!(13, b0, b1, b2, g2);

            let s0 = film_clamp(_mm256_add_epi16(a0, b0), gm0, bk0);
            let s1 = film_clamp(_mm256_add_epi16(a1, b1), gm1, bk1);
            let s2 = film_clamp(_mm256_add_epi16(a2, b2), gm2, bk2);
            pw24_store(s0, s1, s2, &mut s_pw[r]);

            let d0 = film_clamp(_mm256_sub_epi16(a0, b0), gm0, bk0);
            let d1 = film_clamp(_mm256_sub_epi16(a1, b1), gm1, bk1);
            let d2 = film_clamp(_mm256_sub_epi16(a2, b2), gm2, bk2);
            pw24_store(d0, d1, d2, &mut d_pw[r]);

            let grps = [g0, g1, g2, g3];
            for (g4, &gv) in grps.iter().enumerate() {
                let off = PA_MAIN_DIM + g4 * 8;
                let gm_l = _mm_loadu_si128(head.gamma_q8192.as_ptr().add(off).cast());
                let bk_l = _mm_loadu_si128(base.as_ptr().add(off).cast());
                let f = _mm_add_epi16(_mm_mulhrs_epi16(_mm_slli_epi16(gv, 2), gm_l), bk_l);
                let fc = _mm_min_epi16(_mm_max_epi16(f, _mm_setzero_si128()), _mm_set1_epi16(255));
                let hi = _mm_srli_si128(fc, 8);
                let prod = _mm_srli_epi16(_mm_adds_epu16(_mm_mullo_epi16(fc, hi), _mm_set1_epi16(128)), 8);
                let pk = _mm_packus_epi16(prod, _mm_setzero_si128());
                let v4 = _mm_cvtsi128_si32(pk).to_le_bytes();
                g_pw[r][g4 * 4..g4 * 4 + 4].copy_from_slice(&v4);
            }
        }

        let mut skip_sum = [0i16; PA_SKIP_DIM];
        _mm_storeu_si128(skip_sum.as_mut_ptr().cast(), skip_v);
        let sw = _mm_loadu_si128(head.skip_w_q10.as_ptr().cast());
        let sp = _mm_madd_epi16(skip_v, sw);
        let sp2 = _mm_add_epi32(sp, _mm_srli_si128(sp, 8));
        let sp1 = _mm_add_epi32(sp2, _mm_srli_si128(sp2, 4));
        let skip_out_128 = (_mm_cvtsi128_si32(sp1) + 512) >> 10;

        let r0_0 = _mm256_loadu_si256(rows_saved[0].as_ptr().cast());
        let r0_1 = _mm256_loadu_si256(rows_saved[0].as_ptr().add(16).cast());
        let r0_2 = _mm256_loadu_si256(rows_saved[0].as_ptr().add(32).cast());
        let r2_0 = _mm256_loadu_si256(rows_saved[2].as_ptr().cast());
        let r2_1 = _mm256_loadu_si256(rows_saved[2].as_ptr().add(16).cast());
        let r2_2 = _mm256_loadu_si256(rows_saved[2].as_ptr().add(32).cast());
        let r1_0 = _mm256_loadu_si256(rows_saved[1].as_ptr().cast());
        let r1_1 = _mm256_loadu_si256(rows_saved[1].as_ptr().add(16).cast());
        let r1_2 = _mm256_loadu_si256(rows_saved[1].as_ptr().add(32).cast());
        let r3_0 = _mm256_loadu_si256(rows_saved[3].as_ptr().cast());
        let r3_1 = _mm256_loadu_si256(rows_saved[3].as_ptr().add(16).cast());
        let r3_2 = _mm256_loadu_si256(rows_saved[3].as_ptr().add(32).cast());

        let h0 = film_clamp(_mm256_srai_epi16(_mm256_add_epi16(r0_0, r2_0), 1), gm0, bk0);
        let h1 = film_clamp(_mm256_srai_epi16(_mm256_add_epi16(r0_1, r2_1), 1), gm1, bk1);
        let h2 = film_clamp(_mm256_srai_epi16(_mm256_add_epi16(r0_2, r2_2), 1), gm2, bk2);
        let v0 = film_clamp(_mm256_srai_epi16(_mm256_add_epi16(r1_0, r3_0), 1), gm0, bk0);
        let v1 = film_clamp(_mm256_srai_epi16(_mm256_add_epi16(r1_1, r3_1), 1), gm1, bk1);
        let v2 = film_clamp(_mm256_srai_epi16(_mm256_add_epi16(r1_2, r3_2), 1), gm2, bk2);
        let mut hv_pw = [[0u8; PA_PW]; 2];
        {
            let v_hi0 = _mm256_permute2x128_si256(v1, v2, 0x21);
            let m0 = _mm256_srli_epi16(_mm256_adds_epu16(_mm256_mullo_epi16(h0, v_hi0), c128), 8);
            let h1_lo = _mm256_castsi256_si128(h1);
            let v2_hi = _mm256_extracti128_si256(v2, 1);
            let m1 = _mm_srli_epi16(_mm_adds_epu16(_mm_mullo_epi16(h1_lo, v2_hi), _mm_set1_epi16(128)), 8);
            let pk0 = _mm256_packus_epi16(m0, c0);
            let bytes16 = _mm_unpacklo_epi64(_mm256_castsi256_si128(pk0), _mm256_extracti128_si256(pk0, 1));
            _mm_storeu_si128(hv_pw[0].as_mut_ptr().cast(), bytes16);
            let pk1 = _mm_packus_epi16(m1, _mm_setzero_si128());
            std::ptr::copy_nonoverlapping(&pk1 as *const __m128i as *const u8, hv_pw[0].as_mut_ptr().add(16), 8);
        }
        {
            let h_hi0 = _mm256_permute2x128_si256(h1, h2, 0x21);
            let m0 = _mm256_srli_epi16(_mm256_adds_epu16(_mm256_mullo_epi16(v0, h_hi0), c128), 8);
            let v1_lo = _mm256_castsi256_si128(v1);
            let h2_hi = _mm256_extracti128_si256(h2, 1);
            let m1 = _mm_srli_epi16(_mm_adds_epu16(_mm_mullo_epi16(v1_lo, h2_hi), _mm_set1_epi16(128)), 8);
            let pk0 = _mm256_packus_epi16(m0, c0);
            let bytes16 = _mm_unpacklo_epi64(_mm256_castsi256_si128(pk0), _mm256_extracti128_si256(pk0, 1));
            _mm_storeu_si128(hv_pw[1].as_mut_ptr().cast(), bytes16);
            let pk1 = _mm_packus_epi16(m1, _mm_setzero_si128());
            std::ptr::copy_nonoverlapping(&pk1 as *const __m128i as *const u8, hv_pw[1].as_mut_ptr().add(16), 8);
        }
        (skip_sum, skip_out_128, s_pw, d_pw, g_pw, hv_pw)
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn finish_l2_avx2(head: &PackedHeadA, accs: [[std::arch::x86_64::__m256i; 2]; 4]) -> i32 {
        use std::arch::x86_64::*;
        let sc = _mm256_set1_epi32(head.w2_scale);
        let b2_0 = _mm256_loadu_si256(head.b2_q10.as_ptr().cast());
        let b2_1 = _mm256_loadu_si256(head.b2_q10.as_ptr().add(8).cast());
        let z = _mm256_setzero_si256();
        let q10 = _mm256_set1_epi32(1024);
        let half = _mm256_set1_epi32(512);
        let mut sum0 = z;
        let mut sum1 = z;
        for r in 0..4 {
            let p0 = _mm256_add_epi32(_mm256_srai_epi32(_mm256_mullo_epi32(accs[r][0], sc), 8), b2_0);
            let p1 = _mm256_add_epi32(_mm256_srai_epi32(_mm256_mullo_epi32(accs[r][1], sc), 8), b2_1);
            let c0 = _mm256_min_epi32(_mm256_max_epi32(p0, z), q10);
            let c1 = _mm256_min_epi32(_mm256_max_epi32(p1, z), q10);
            let h0 = _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(c0, c0), half), 10);
            let h1 = _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(c1, c1), half), 10);
            sum0 = _mm256_add_epi32(sum0, h0);
            sum1 = _mm256_add_epi32(sum1, h1);
        }
        let ow0 = _mm256_cvtepi16_epi32(_mm_loadu_si128(head.out_i16.as_ptr().cast()));
        let ow1 = _mm256_cvtepi16_epi32(_mm_loadu_si128(head.out_i16.as_ptr().add(8).cast()));
        let prod = _mm256_add_epi32(_mm256_mullo_epi32(sum0, ow0), _mm256_mullo_epi32(sum1, ow1));
        let lo = _mm256_castsi256_si128(prod);
        let hi = _mm256_extracti128_si256(prod, 1);
        let s4 = _mm_add_epi32(lo, hi);
        let s2 = _mm_add_epi32(s4, _mm_srli_si128(s4, 8));
        let s1 = _mm_add_epi32(s2, _mm_srli_si128(s2, 4));
        ((_mm_cvtsi128_si32(s1) + 512) >> 10) + head.bias_128
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn evaluate_avxvnni(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        globals: [i16; GLOBALS11_COUNT],
    ) -> i32 {
        use std::arch::x86_64::*;
        let (_, skip_out_128, s_pw, d_pw, g_pw, hv_pw) = self.build_l1_avx2(phase, indices, globals);
        let head = &self.packed[phase];
        let mut a0_0 = _mm256_setzero_si256();
        let mut a0_1 = _mm256_setzero_si256();
        let mut a1_0 = _mm256_setzero_si256();
        let mut a1_1 = _mm256_setzero_si256();
        let mut a2_0 = _mm256_setzero_si256();
        let mut a2_1 = _mm256_setzero_si256();
        let mut a3_0 = _mm256_setzero_si256();
        let mut a3_1 = _mm256_setzero_si256();

        let mut wp = head.w2_i8.as_ptr();
        macro_rules! dpbusd {
            ($acc:ident, $u:ident, $w:ident) => {
                core::arch::asm!(
                    "{{vex}} vpdpbusd {acc}, {u}, {w}",
                    acc = inout(ymm_reg) $acc,
                    u = in(ymm_reg) $u,
                    w = in(ymm_reg) $w,
                    options(pure, nomem, nostack)
                );
            };
        }
        macro_rules! quad_step {
            ($p0:expr, $p1:expr, $p2:expr, $p3:expr) => {{
                let w0 = _mm256_load_si256(wp.cast());
                let w1 = _mm256_load_si256(wp.add(32).cast());
                wp = wp.add(64);
                let u0 = _mm256_set1_epi32(std::ptr::read_unaligned($p0 as *const i32));
                let u1 = _mm256_set1_epi32(std::ptr::read_unaligned($p1 as *const i32));
                let u2 = _mm256_set1_epi32(std::ptr::read_unaligned($p2 as *const i32));
                let u3 = _mm256_set1_epi32(std::ptr::read_unaligned($p3 as *const i32));
                dpbusd!(a0_0, u0, w0); dpbusd!(a0_1, u0, w1);
                dpbusd!(a1_0, u1, w0); dpbusd!(a1_1, u1, w1);
                dpbusd!(a2_0, u2, w0); dpbusd!(a2_1, u2, w1);
                dpbusd!(a3_0, u3, w0); dpbusd!(a3_1, u3, w1);
            }};
        }
        for d in 0..4 {
            let p0 = s_pw[d].as_ptr();
            let p1 = s_pw[(d + 1) & 3].as_ptr();
            let p2 = s_pw[(d + 2) & 3].as_ptr();
            let p3 = s_pw[(d + 3) & 3].as_ptr();
            for q in 0..6 {
                let o = q * 4;
                quad_step!(p0.add(o), p1.add(o), p2.add(o), p3.add(o));
            }
        }
        for q in 0..6 {
            let o = q * 4;
            quad_step!(d_pw[0].as_ptr().add(o), d_pw[1].as_ptr().add(o), d_pw[2].as_ptr().add(o), d_pw[3].as_ptr().add(o));
        }
        for q in 0..4 {
            let o = q * 4;
            quad_step!(g_pw[0].as_ptr().add(o), g_pw[1].as_ptr().add(o), g_pw[2].as_ptr().add(o), g_pw[3].as_ptr().add(o));
        }
        for q in 0..6 {
            let o = q * 4;
            let p0 = hv_pw[0].as_ptr().add(o);
            let p1 = hv_pw[1].as_ptr().add(o);
            quad_step!(p0, p1, p0, p1);
        }
        skip_out_128 + Self::finish_l2_avx2(head, [[a0_0, a0_1], [a1_0, a1_1], [a2_0, a2_1], [a3_0, a3_1]])
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe fn evaluate_avx2(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        globals: [i16; GLOBALS11_COUNT],
    ) -> i32 {
        use std::arch::x86_64::*;
        let (_, skip_out_128, s_pw, d_pw, g_pw, hv_pw) = self.build_l1_avx2(phase, indices, globals);
        let head = &self.packed[phase];
        let mut a0_0 = _mm256_setzero_si256();
        let mut a0_1 = _mm256_setzero_si256();
        let mut a1_0 = _mm256_setzero_si256();
        let mut a1_1 = _mm256_setzero_si256();
        let mut a2_0 = _mm256_setzero_si256();
        let mut a2_1 = _mm256_setzero_si256();
        let mut a3_0 = _mm256_setzero_si256();
        let mut a3_1 = _mm256_setzero_si256();

        let mask7f = _mm256_set1_epi8(0x7f);
        let mask1 = _mm256_set1_epi8(1);
        let ones16 = _mm256_set1_epi16(1);
        let mut wp = head.w2_i8.as_ptr();
        macro_rules! quad_step_avx2 {
            ($p0:expr, $p1:expr, $p2:expr, $p3:expr) => {{
                let w0 = _mm256_load_si256(wp.cast());
                let w1 = _mm256_load_si256(wp.add(32).cast());
                wp = wp.add(64);
                macro_rules! one {
                    ($p:expr, $acc0:ident, $acc1:ident) => {
                        let u = _mm256_set1_epi32(std::ptr::read_unaligned($p as *const i32));
                        let uh = _mm256_and_si256(_mm256_srli_epi16(u, 1), mask7f);
                        let ul = _mm256_and_si256(u, mask1);
                        let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(uh, w0), ones16);
                        let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(uh, w1), ones16);
                        let q0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ul, w0), ones16);
                        let q1 = _mm256_madd_epi16(_mm256_maddubs_epi16(ul, w1), ones16);
                        $acc0 = _mm256_add_epi32($acc0, _mm256_add_epi32(_mm256_slli_epi32(p0, 1), q0));
                        $acc1 = _mm256_add_epi32($acc1, _mm256_add_epi32(_mm256_slli_epi32(p1, 1), q1));
                    };
                }
                one!($p0, a0_0, a0_1);
                one!($p1, a1_0, a1_1);
                one!($p2, a2_0, a2_1);
                one!($p3, a3_0, a3_1);
            }};
        }
        for d in 0..4 {
            let p0 = s_pw[d].as_ptr();
            let p1 = s_pw[(d + 1) & 3].as_ptr();
            let p2 = s_pw[(d + 2) & 3].as_ptr();
            let p3 = s_pw[(d + 3) & 3].as_ptr();
            for q in 0..6 {
                let o = q * 4;
                quad_step_avx2!(p0.add(o), p1.add(o), p2.add(o), p3.add(o));
            }
        }
        for q in 0..6 {
            let o = q * 4;
            quad_step_avx2!(d_pw[0].as_ptr().add(o), d_pw[1].as_ptr().add(o), d_pw[2].as_ptr().add(o), d_pw[3].as_ptr().add(o));
        }
        for q in 0..4 {
            let o = q * 4;
            quad_step_avx2!(g_pw[0].as_ptr().add(o), g_pw[1].as_ptr().add(o), g_pw[2].as_ptr().add(o), g_pw[3].as_ptr().add(o));
        }
        for q in 0..6 {
            let o = q * 4;
            let p0 = hv_pw[0].as_ptr().add(o);
            let p1 = hv_pw[1].as_ptr().add(o);
            quad_step_avx2!(p0, p1, p0, p1);
        }
        skip_out_128 + Self::finish_l2_avx2(head, [[a0_0, a0_1], [a1_0, a1_1], [a2_0, a2_1], [a3_0, a3_1]])
    }

    /// スカラー版の L1 Pairwise 出力（`skip_sum`, `s_pw`, `d_pw`, `g_pw`, `hv_pw`）を構築します。
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    #[allow(clippy::type_complexity)]
    fn build_l1_scalar(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        globals: [i16; GLOBALS11_COUNT],
    ) -> ([i16; PA_SKIP_DIM], [[u8; PA_PW]; 4], [[u8; PA_PW]; 4], [[u8; 16]; 4], [[u8; PA_PW]; 2]) {
        let head = &self.packed[phase];
        let bkt_off = pa_bucket(phase) * PA_STATES;
        let table = &self.embeddings.as_slice()[bkt_off..bkt_off + PA_STATES];
        let mut a = [[0i16; PA_MAIN_DIM]; 4];
        let mut b = [[0i16; PA_MAIN_DIM]; 4];
        let mut rows = [[0i16; PA_MAIN_DIM]; 4];
        let mut grp = [[[0i16; PA_LOCAL_DIM]; 4]; 4];
        let mut skip_sum = [0i16; PA_SKIP_DIM];
        for pat in 0..14 {
            let off = NN_OFFSETS[pat];
            let sl = PA_SLOT[pat];
            let g4 = PA_GRP4[pat] as usize;
            for r in 0..4 {
                let st = &table[off + usize::from(indices[pat * 4 + r])].emb;
                if sl == 0 {
                    for k in 0..PA_MAIN_DIM { a[r][k] = a[r][k].wrapping_add(i16::from(st[k])); }
                } else {
                    for k in 0..PA_MAIN_DIM { b[r][k] = b[r][k].wrapping_add(i16::from(st[k])); }
                }
                if pat < 4 {
                    for k in 0..PA_MAIN_DIM { rows[r][k] = rows[r][k].wrapping_add(i16::from(st[k])); }
                }
                for k in 0..PA_LOCAL_DIM { grp[r][g4][k] = grp[r][g4][k].wrapping_add(i16::from(st[48 + k])); }
                for k in 0..PA_SKIP_DIM { skip_sum[k] = skip_sum[k].wrapping_add(i16::from(st[56 + k])); }
            }
        }
        let base = Self::compute_base_q256(head, globals);
        let mut s_pw = [[0u8; PA_PW]; 4];
        let mut d_pw = [[0u8; PA_PW]; 4];
        let mut g_pw = [[0u8; 16]; 4];
        for r in 0..4 {
            let mut ps = [0i16; PA_MAIN_DIM];
            let mut pd = [0i16; PA_MAIN_DIM];
            for k in 0..PA_MAIN_DIM {
                ps[k] = Self::mulhrs_i16(a[r][k].wrapping_add(b[r][k]).wrapping_shl(2), head.gamma_q8192[k]).wrapping_add(base[k]);
                pd[k] = Self::mulhrs_i16(a[r][k].wrapping_sub(b[r][k]).wrapping_shl(2), head.gamma_q8192[k]).wrapping_add(base[k]);
            }
            for j in 0..PA_PW {
                s_pw[r][j] = Self::pw_q8(ps[j], ps[j + PA_PW]);
                d_pw[r][j] = Self::pw_q8(pd[j], pd[j + PA_PW]);
            }
            for g4 in 0..4 {
                let mut pl = [0i16; 8];
                for k in 0..8 {
                    let idx = 48 + g4 * 8 + k;
                    pl[k] = Self::mulhrs_i16(grp[r][g4][k].wrapping_shl(2), head.gamma_q8192[idx]).wrapping_add(base[idx]);
                }
                for j in 0..4 { g_pw[r][g4 * 4 + j] = Self::pw_q8(pl[j], pl[j + 4]); }
            }
        }
        let mut ph = [0i16; PA_MAIN_DIM];
        let mut pv = [0i16; PA_MAIN_DIM];
        for k in 0..PA_MAIN_DIM {
            ph[k] = Self::mulhrs_i16((rows[0][k].wrapping_add(rows[2][k]) >> 1).wrapping_shl(2), head.gamma_q8192[k]).wrapping_add(base[k]);
            pv[k] = Self::mulhrs_i16((rows[1][k].wrapping_add(rows[3][k]) >> 1).wrapping_shl(2), head.gamma_q8192[k]).wrapping_add(base[k]);
        }
        let mut hv = [[0u8; PA_PW]; 2];
        for j in 0..PA_PW {
            hv[0][j] = Self::pw_q8(ph[j], pv[j + PA_PW]);
            hv[1][j] = Self::pw_q8(pv[j], ph[j + PA_PW]);
        }
        (skip_sum, s_pw, d_pw, g_pw, hv)
    }

    /// 終盤軽量オーダリング専用ヘッド学習用: 指定 `mode` (`1`, `2`, `3`) の実数特徴量ベクトルを抽出します。
    #[cfg(feature = "tuning")]
    pub fn extract_ord_features(&self, phase: usize, board: &Board, mode: u8) -> Vec<f64> {
        let st = super::EvalState::from_board(*board);
        let idx: &[u16; FEATURE_COUNT] = st.current_indices()[..FEATURE_COUNT].try_into().unwrap();
        let my_m = board.get_moves().count_ones();
        let opp_m = board.get_opponent_moves().count_ones();
        let globals = compute_globals11_q10(board, my_m, opp_m);
        let bkt_off = pa_bucket(phase) * PA_STATES;
        let table = &self.embeddings.as_slice()[bkt_off..bkt_off + PA_STATES];

        let mut emb_sum = [0i32; PA_EMB_DIM];
        for pat in 0..14 {
            let off = NN_OFFSETS[pat];
            for r in 0..4 {
                let row = &table[off + usize::from(idx[pat * 4 + r])].emb;
                for k in 0..PA_EMB_DIM {
                    emb_sum[k] += i32::from(row[k]);
                }
            }
        }
        let mut out = Vec::new();
        match mode {
            1 => {
                for k in 56..64 {
                    out.push(emb_sum[k] as f64 / 128.0);
                }
            }
            2 => {
                for k in 0..56 {
                    out.push(emb_sum[k] as f64 / 256.0);
                }
                for k in 56..64 {
                    out.push(emb_sum[k] as f64 / 128.0);
                }
            }
            3 => {
                for k in 56..64 {
                    out.push(emb_sum[k] as f64 / 128.0);
                }
                #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
                let (_, _, s_pw, d_pw, g_pw, hv_pw) = unsafe { self.build_l1_avx2(phase, idx, globals) };
                #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
                let (_, s_pw, d_pw, g_pw, hv_pw) = self.build_l1_scalar(phase, idx, globals);
                for j in 0..24 {
                    let s = i32::from(s_pw[0][j]) + i32::from(s_pw[1][j]) + i32::from(s_pw[2][j]) + i32::from(s_pw[3][j]);
                    out.push(s as f64 / 256.0);
                }
                for j in 0..24 {
                    let s = i32::from(d_pw[0][j]) + i32::from(d_pw[1][j]) + i32::from(d_pw[2][j]) + i32::from(d_pw[3][j]);
                    out.push(s as f64 / 256.0);
                }
                for j in 0..16 {
                    let s = i32::from(g_pw[0][j]) + i32::from(g_pw[1][j]) + i32::from(g_pw[2][j]) + i32::from(g_pw[3][j]);
                    out.push(s as f64 / 256.0);
                }
                for j in 0..24 {
                    let s = 2 * (i32::from(hv_pw[0][j]) + i32::from(hv_pw[1][j]));
                    out.push(s as f64 / 256.0);
                }
            }
            _ => {}
        }
        for g in 0..GLOBALS11_COUNT {
            out.push(f64::from(globals[g]) / 1024.0);
        }
        out
    }

    /// Ord-1: 8d skip + 11 globals linear ordering head (ultra-fast, 0 W2, 0 Pairwise).
    fn eval_ord1(
        &self,
        phase: usize,
        board: &Board,
        indices: &[u16; FEATURE_COUNT],
        my_m: u32,
        opp_m: u32,
    ) -> i32 {
        let oh = &self.ordering_head;
        let bkt_off = pa_bucket(phase) * PA_STATES;
        let table = &self.embeddings.as_slice()[bkt_off..bkt_off + PA_STATES];
        let mut skip_sum = [0i16; PA_SKIP_DIM];
        for pat in 0..14 {
            let off = NN_OFFSETS[pat];
            for r in 0..4 {
                let st = &table[off + usize::from(indices[pat * 4 + r])].emb;
                for k in 0..PA_SKIP_DIM {
                    skip_sum[k] = skip_sum[k].wrapping_add(i16::from(st[56 + k]));
                }
            }
        }
        let globals = compute_globals11_q10(board, my_m, opp_m);
        let mut acc = 0i32;
        for k in 0..PA_SKIP_DIM {
            acc += i32::from(skip_sum[k]) * i32::from(oh.weights[k]);
        }
        let mut gacc = 0i32;
        for g in 0..GLOBALS11_COUNT {
            gacc += i32::from(globals[g]) * i32::from(oh.weights[PA_SKIP_DIM + g]);
        }
        // skip_sum is Q7(128)*Q10(1024) >> 10 -> Q7(128); globals is Q10*Q10 >> 13 -> Q7(128)
        ((acc + 512) >> 10) + ((gacc + 4096) >> 13) + oh.bias
    }

    /// Ord-2: Full 64d embedding sum + 11 globals linear ordering head (0 Pairwise, 0 W2).
    fn eval_ord2(
        &self,
        phase: usize,
        board: &Board,
        indices: &[u16; FEATURE_COUNT],
        my_m: u32,
        opp_m: u32,
    ) -> i32 {
        let oh = &self.ordering_head;
        let bkt_off = pa_bucket(phase) * PA_STATES;
        let table = &self.embeddings.as_slice()[bkt_off..bkt_off + PA_STATES];
        let mut emb_sum = [0i16; PA_EMB_DIM];
        for pat in 0..14 {
            let off = NN_OFFSETS[pat];
            for r in 0..4 {
                let st = &table[off + usize::from(indices[pat * 4 + r])].emb;
                for k in 0..PA_EMB_DIM {
                    emb_sum[k] = emb_sum[k].wrapping_add(i16::from(st[k]));
                }
            }
        }
        let globals = compute_globals11_q10(board, my_m, opp_m);
        let mut main_acc = 0i32;
        for k in 0..56 {
            main_acc += i32::from(emb_sum[k]) * i32::from(oh.weights[k]);
        }
        let mut skip_acc = 0i32;
        for k in 0..8 {
            skip_acc += i32::from(emb_sum[56 + k]) * i32::from(oh.weights[56 + k]);
        }
        let mut gacc = 0i32;
        for g in 0..GLOBALS11_COUNT {
            gacc += i32::from(globals[g]) * i32::from(oh.weights[64 + g]);
        }
        // main_sum is Q8(256)*Q10 >> 11 -> Q7(128)
        ((main_acc + 1024) >> 11) + ((skip_acc + 512) >> 10) + ((gacc + 4096) >> 13) + oh.bias
    }

    /// Ord-3: Pairwise Q8 sums (across 4 dirs) + 8d skip + 11 globals (SKIPS W2 completely!).
    fn eval_ord3(
        &self,
        phase: usize,
        board: &Board,
        indices: &[u16; FEATURE_COUNT],
        my_m: u32,
        opp_m: u32,
    ) -> i32 {
        let oh = &self.ordering_head;
        let globals = compute_globals11_q10(board, my_m, opp_m);
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        let (skip_sum, _, s_pw, d_pw, g_pw, hv_pw) = unsafe { self.build_l1_avx2(phase, indices, globals) };
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        let (skip_sum, s_pw, d_pw, g_pw, hv_pw) = self.build_l1_scalar(phase, indices, globals);

        // Ord-3 feature vector: [skip(8), sum_r S_pw(24), sum_r D_pw(24), sum_r G_pw(16), sum_r HV_pw(24), globals(11)] = 107 features
        let mut skip_acc = 0i32;
        for k in 0..PA_SKIP_DIM {
            skip_acc += i32::from(skip_sum[k]) * i32::from(oh.weights[k]);
        }
        let mut pw_acc = 0i32;
        for j in 0..24 {
            let s = i32::from(s_pw[0][j]) + i32::from(s_pw[1][j]) + i32::from(s_pw[2][j]) + i32::from(s_pw[3][j]);
            pw_acc += s * i32::from(oh.weights[8 + j]);
        }
        for j in 0..24 {
            let s = i32::from(d_pw[0][j]) + i32::from(d_pw[1][j]) + i32::from(d_pw[2][j]) + i32::from(d_pw[3][j]);
            pw_acc += s * i32::from(oh.weights[32 + j]);
        }
        for j in 0..16 {
            let s = i32::from(g_pw[0][j]) + i32::from(g_pw[1][j]) + i32::from(g_pw[2][j]) + i32::from(g_pw[3][j]);
            pw_acc += s * i32::from(oh.weights[56 + j]);
        }
        for j in 0..24 {
            let s = 2 * (i32::from(hv_pw[0][j]) + i32::from(hv_pw[1][j]));
            pw_acc += s * i32::from(oh.weights[72 + j]);
        }
        let mut gacc = 0i32;
        for g in 0..GLOBALS11_COUNT {
            gacc += i32::from(globals[g]) * i32::from(oh.weights[96 + g]);
        }
        // skip: Q7*Q10 >> 10; pw: Q8*Q10 >> 11; globals: Q10*Q10 >> 13
        ((skip_acc + 512) >> 10) + ((pw_acc + 1024) >> 11) + ((gacc + 4096) >> 13) + oh.bias
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::evaluation::EvalState;

    #[test]
    fn plan_a_simd_matches_scalar_bit_exactly() {
        let mut emb = vec![0.0f32; PA_BUCKETS * PA_STATES * PA_EMB_DIM];
        // Populate deterministic pseudo-random weights across a representative subset + full range
        let mut rng = 0x1234_5678_9abc_def0u64;
        let mut next_f = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((rng >> 32) as i32) as f32 / i32::MAX as f32) * 0.4
        };
        for st in 0..2048 {
            for k in 0..PA_EMB_DIM {
                emb[st * PA_EMB_DIM + k] = next_f();
            }
        }
        let mut heads = vec![vec![0.0f32; PA_HEAD_LEN]; PHASE_COUNT];
        for h in &mut heads {
            for x in h.iter_mut() {
                *x = next_f();
            }
            for k in PA_OFF_GAMMA..PA_OFF_W2_C4 {
                h[k] = 1.0 + next_f();
            }
        }
        let net = PlanANetwork::from_f32(&emb, &heads, EndgameOrderingHead::default()).unwrap();

        let mut board = Board::new();
        for step in 0..20 {
            let st = EvalState::from_board(board);
            let mut idx = [0u16; FEATURE_COUNT];
            idx.copy_from_slice(&st.current_indices()[..FEATURE_COUNT]);
            let my_m = board.get_moves().count_ones();
            let opp_m = board.get_opponent_moves().count_ones();
            let globals = compute_globals11_q10(&board, my_m, opp_m);
            let phase = (step + 4).min(59);
            let sc = net.evaluate_scalar(phase, &idx, globals);
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
            unsafe {
                let a2 = net.evaluate_avx2(phase, &idx, globals);
                assert_eq!(sc, a2, "AVX2 mismatch at step {step}");
                if std::arch::is_x86_feature_detected!("avxvnni") {
                    let av = net.evaluate_avxvnni(phase, &idx, globals);
                    assert_eq!(sc, av, "AVX-VNNI mismatch at step {step}");
                }
            }
            let moves = board.get_moves();
            if moves == 0 {
                break;
            }
            let sq = crate::Square::new(moves.trailing_zeros() as u8).unwrap();
            board = board.play(crate::Action::Place(sq)).unwrap();
        }
    }
}
