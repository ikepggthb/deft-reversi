//! 純 NNUE 評価ネットワーク（`OPN4` — 64ch 共有スキップ・方向共有 Pairwise CReLU・C4 共有 `W2` 128→16）。
//!
//! 14 パターン基盤（586,116 状態/方向）の各状態に 64 次元 `i8`（scale 256）埋め込みを保持し、
//! 方向共有 Pairwise CReLU（`64 -> 32`）＋ 4 方向重み共有 `W2`（`128 -> 16`、`AVX-VNNI` `vpdpbusd` /
//! 飽和回避 `AVX2` / スカラー完全一致）＋ 64ch 共有スキップで高速推論します。
//! 進行度バケット数（`1..=60`）および手番パリティ分離（`parity_buckets`）に対応します。

pub use super::ord16::{
    EndgameOrd16, OPN4_ORD16_DIM, OPN4_ORD16_HEAD_LEN, OPN4_ORD16_PHASE_START, OPN4_ORD16_PHASES,
    OPN4_ORD16_W2_DIM,
};
use super::{
    FEATURE_COUNT, HugeSlice, PATTERN_OFFSETS, PATTERN_WEIGHT_COUNT, PEN_GLOBALS, PHASE_COUNT,
    simd, validate_pattern_indices,
};
use crate::Board;
use std::{
    io::{self, Read, Write},
    sync::Arc,
};

pub const OPN4_TAG: &[u8; 4] = b"OPN4";
pub const OPN4_STATES: usize = PATTERN_WEIGHT_COUNT; // 586,116
pub const OPN4_MAIN_DIM: usize = 64;
const OPN4_PW_DIM: usize = OPN4_MAIN_DIM / 2; // 32
const OPN4_W2_IN: usize = 4 * OPN4_PW_DIM; // 128
pub const OPN4_SECOND: usize = 16;
/// `SM2`（局面依存 MPC 倍率モデル）へ受け渡す `OPN4` 1 層目中間特徴の次元数（`skip_sum[64] + pw_sum[32] + pw_max[32]`）。
pub(crate) const OPN4_L1_FEAT_DIM: usize = OPN4_MAIN_DIM + OPN4_PW_DIM * 2; // 128

/// `OPN4` 1 層目（`build_l1`）の副産物として得られる中間特徴量です。
/// `x[0..64]` = `shared_acc_sum[0..64]`、`x[64..96]` = 4 方向 `pw` の和、`x[96..128]` = 4 方向 `pw` の最大値。
#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Opn4L1Features {
    pub x: [i16; OPN4_L1_FEAT_DIM],
    pub bucket: u8,
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
impl Opn4L1Features {
    const ZERO: Self = Self {
        x: [0; OPN4_L1_FEAT_DIM],
        bucket: 0,
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PureNnueConfig {
    /// 進行度バケット数（`1..=60`、`parity_buckets == true` のときは偶数）。
    pub n_buckets: usize,
    /// 手番パリティ偶奇でバケットを分離するか。
    pub parity_buckets: bool,
}

impl PureNnueConfig {
    pub const fn new(n_buckets: usize) -> Self {
        Self {
            n_buckets,
            parity_buckets: false,
        }
    }

    pub const fn with_parity_buckets(mut self, parity_buckets: bool) -> Self {
        self.parity_buckets = parity_buckets;
        self
    }

    pub const fn off_w1_glob(&self) -> usize {
        0
    }

    pub const fn off_b1(&self) -> usize {
        PEN_GLOBALS * OPN4_MAIN_DIM
    }

    pub const fn off_w2(&self) -> usize {
        self.off_b1() + OPN4_MAIN_DIM
    }

    pub const fn off_b2(&self) -> usize {
        self.off_w2() + OPN4_W2_IN * OPN4_SECOND
    }

    pub const fn off_out(&self) -> usize {
        self.off_b2() + OPN4_SECOND
    }

    pub const fn off_skip_w(&self) -> usize {
        self.off_out() + OPN4_SECOND
    }

    pub const fn off_bias(&self) -> usize {
        self.off_skip_w() + OPN4_MAIN_DIM
    }

    pub const fn head_len(&self) -> usize {
        self.off_bias() + 1
    }

    #[inline(always)]
    pub const fn bucket_of(&self, phase: usize) -> usize {
        if self.parity_buckets {
            let groups = self.n_buckets / 2;
            let g = (phase * groups) / PHASE_COUNT;
            let g = if g < groups { g } else { groups - 1 };
            g * 2 + (phase & 1)
        } else {
            let b = (phase * self.n_buckets) / PHASE_COUNT;
            if b < self.n_buckets {
                b
            } else {
                self.n_buckets - 1
            }
        }
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        if self.n_buckets == 0 || self.n_buckets > PHASE_COUNT {
            return Err("OPN4 n_buckets must be in 1..=60");
        }
        if self.parity_buckets && !self.n_buckets.is_multiple_of(2) {
            return Err("OPN4 parity_buckets requires even n_buckets");
        }
        Ok(())
    }
}

#[derive(Clone)]
#[repr(align(64))]
struct PackedHeadPure {
    /// Input-quad-major `W2`: `[32 quads][16 out][4]`（`2048 B`, 64B アライン）。
    w2_i8: [i8; OPN4_W2_IN * OPN4_SECOND],
    w1_glob_q256: [[i16; OPN4_MAIN_DIM]; PEN_GLOBALS],
    b1_q256: [i16; OPN4_MAIN_DIM],
    b2_q10: [i32; OPN4_SECOND],
    out_i16: [i16; OPN4_SECOND],
    skip_w_q10: [i16; OPN4_MAIN_DIM],
    w2_scale: i32,
    bias_128: i32,
}

#[derive(Clone)]
pub struct PureNnueNetwork {
    cfg: PureNnueConfig,
    /// Flat `[n_buckets * OPN4_STATES * 64]` `i8` embeddings (+ 32B safety tail for SIMD loads).
    embeddings: Arc<HugeSlice<i8>>,
    raw_heads: Vec<Vec<f32>>,
    packed: Vec<PackedHeadPure>,
    ord16: Option<Arc<EndgameOrd16>>,
}

impl PureNnueNetwork {
    pub fn from_f32(
        cfg: PureNnueConfig,
        embeddings_f32: &[f32],
        heads_f32: &[Vec<f32>],
    ) -> Result<Self, &'static str> {
        cfg.validate()?;
        let total_states = cfg.n_buckets * OPN4_STATES;
        let expected_emb = total_states * OPN4_MAIN_DIM;
        let expected_head = cfg.head_len();
        if embeddings_f32.len() != expected_emb
            || heads_f32.len() != PHASE_COUNT
            || heads_f32.iter().any(|h| h.len() != expected_head)
        {
            return Err("invalid OPN4 dimensions");
        }
        if !embeddings_f32.iter().all(|v| v.is_finite())
            || heads_f32.iter().any(|h| h.iter().any(|v| !v.is_finite()))
        {
            return Err("non-finite OPN4 weight");
        }
        let packed: Vec<PackedHeadPure> = heads_f32
            .iter()
            .map(|h| Self::pack_head(cfg, h))
            .collect::<Result<_, _>>()?;
        // 末尾 +32 バイトのパディングを確保し、終端付近の未整列 128/256bit SIMD ロードが領域外参照しないようにします。
        let mut emb = HugeSlice::new_filled(expected_emb + 32, 0i8);
        let dst = emb.as_mut_slice();
        for (d, &v) in dst[..expected_emb].iter_mut().zip(embeddings_f32.iter()) {
            *d = (v.clamp(-0.5, 0.5) * 256.0).round().clamp(-127.0, 127.0) as i8;
        }
        Ok(Self {
            cfg,
            embeddings: Arc::new(emb),
            raw_heads: heads_f32.to_vec(),
            packed,
            ord16: None,
        })
    }

    pub fn set_ord16(&mut self, ord16: Option<EndgameOrd16>) {
        self.ord16 = ord16.map(Arc::new);
    }

    pub fn ord16(&self) -> Option<&EndgameOrd16> {
        self.ord16.as_deref()
    }

    pub fn config(&self) -> PureNnueConfig {
        self.cfg
    }

    pub fn raw_heads(&self) -> &[Vec<f32>] {
        &self.raw_heads
    }

    pub fn embeddings_f32(&self) -> Vec<f32> {
        let total = self.cfg.n_buckets * OPN4_STATES * OPN4_MAIN_DIM;
        self.embeddings.as_slice()[..total]
            .iter()
            .map(|&v| f32::from(v) / 256.0)
            .collect()
    }

    fn pack_head(cfg: PureNnueConfig, h: &[f32]) -> Result<PackedHeadPure, &'static str> {
        let mut w1_glob_q256 = [[0i16; OPN4_MAIN_DIM]; PEN_GLOBALS];
        for (g, dst_row) in w1_glob_q256.iter_mut().enumerate() {
            let base = cfg.off_w1_glob() + g * OPN4_MAIN_DIM;
            for (ch, dst) in dst_row.iter_mut().enumerate() {
                *dst = (h[base + ch] * 256.0).round().clamp(-32767.0, 32767.0) as i16;
            }
        }
        let mut b1_q256 = [0i16; OPN4_MAIN_DIM];
        for (ch, dst) in b1_q256.iter_mut().enumerate() {
            *dst = (h[cfg.off_b1() + ch] * 256.0)
                .round()
                .clamp(-32767.0, 32767.0) as i16;
        }

        let w2_slice = &h[cfg.off_w2()..cfg.off_b2()];
        let max_abs = w2_slice.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let w2_scale_f64 = (f64::from(max_abs) * 1024.0 / 127.0).ceil();
        if !w2_scale_f64.is_finite() || w2_scale_f64 > f64::from(i32::MAX) {
            return Err("OPN4 W2 weight magnitude overflows i32");
        }
        let w2_scale = (w2_scale_f64 as i32).max(1);
        let inv_scale = 1024.0 / w2_scale as f32;

        let mut w2_i8 = [0i8; OPN4_W2_IN * OPN4_SECOND];
        let mut col_abs_sum = [0i64; OPN4_SECOND];
        for s in 0..OPN4_W2_IN {
            let quad = s / 4;
            let lane = s % 4;
            for j in 0..OPN4_SECOND {
                let wf = w2_slice[s * OPN4_SECOND + j];
                let q = (wf * inv_scale).round().clamp(-127.0, 127.0) as i8;
                w2_i8[(quad * OPN4_SECOND + j) * 4 + lane] = q;
                col_abs_sum[j] += i64::from(q).abs();
            }
        }
        let mut b2_q10 = [0i32; OPN4_SECOND];
        let mut out_i16 = [0i16; OPN4_SECOND];
        let mut out_abs_sum = 0i64;
        for j in 0..OPN4_SECOND {
            let b2_f64 = (f64::from(h[cfg.off_b2() + j]) * 1024.0).round();
            if !b2_f64.is_finite()
                || b2_f64 < f64::from(i32::MIN + 1)
                || b2_f64 > f64::from(i32::MAX)
            {
                return Err("OPN4 b2 weight overflows i32");
            }
            b2_q10[j] = b2_f64 as i32;
            // 各 W2 入力は Pairwise 出力 `0..=255` のため、最悪積和と `w2_scale` 積・`b2` 加算の `i32` 収容を保証します。
            let max_l2 = 255i64 * col_abs_sum[j];
            let max_prod = max_l2
                .checked_mul(i64::from(w2_scale))
                .ok_or("OPN4 L2 product overflows i32")?;
            if max_prod > i64::from(i32::MAX)
                || (max_prod >> 8) + i64::from(b2_q10[j]).abs() > i64::from(i32::MAX)
            {
                return Err("OPN4 L2 activation overflows i32");
            }
            out_i16[j] = (h[cfg.off_out() + j] * 128.0)
                .round()
                .clamp(-32767.0, 32767.0) as i16;
            out_abs_sum += i64::from(out_i16[j]).abs();
        }
        let mut skip_w_q10 = [0i16; OPN4_MAIN_DIM];
        let mut skip_abs_sum = 0i64;
        for (ch, dst) in skip_w_q10.iter_mut().enumerate() {
            *dst = (h[cfg.off_skip_w() + ch] * 1024.0)
                .round()
                .clamp(-32767.0, 32767.0) as i16;
            skip_abs_sum += i64::from(*dst).abs();
        }
        // 4 方向 × 14 パターン × 埋め込み最大 127 = 7,112。全加算経路で `i32` オーバーフローを防ぎます。
        let max_skip_acc = 7_112i64 * skip_abs_sum;
        if max_skip_acc + 1024 > i64::from(i32::MAX) {
            return Err("OPN4 skip weights overflow i32");
        }
        let max_out_acc = 4_096i64 * out_abs_sum;
        if max_out_acc + 512 > i64::from(i32::MAX) {
            return Err("OPN4 output weights overflow i32");
        }
        let bias_f64 = (f64::from(h[cfg.off_bias()]) * 128.0).round();
        if !bias_f64.is_finite()
            || bias_f64 < f64::from(i32::MIN + 1)
            || bias_f64 > f64::from(i32::MAX)
        {
            return Err("OPN4 bias overflows i32");
        }
        let bias_128 = bias_f64 as i32;
        let max_total =
            ((max_skip_acc + 1024) >> 11) + ((max_out_acc + 512) >> 10) + i64::from(bias_128).abs();
        if max_total + 65_536 > i64::from(i32::MAX) {
            return Err("OPN4 total output overflows i32");
        }

        Ok(PackedHeadPure {
            w2_i8,
            w1_glob_q256,
            b1_q256,
            b2_q10,
            out_i16,
            skip_w_q10,
            w2_scale,
            bias_128,
        })
    }

    pub fn write(&self, mut out: impl Write) -> io::Result<()> {
        out.write_all(OPN4_TAG)?;
        // bit 1 = shared_skip (常に 1), bit 2 = has_ord16, bit 3 = parity_buckets
        let flags =
            2u8 | (u8::from(self.ord16.is_some()) << 2) | (u8::from(self.cfg.parity_buckets) << 3);
        let header = [
            OPN4_MAIN_DIM as u8,
            0u8, // skip_dim = 0
            self.cfg.n_buckets as u8,
            flags,
            OPN4_SECOND as u8,
            1u8, // n_slots = 1
            0u8,
            0u8,
        ];
        out.write_all(&header)?;
        let n_emb = self.cfg.n_buckets * OPN4_STATES * OPN4_MAIN_DIM;
        let slice = &self.embeddings.as_slice()[..n_emb];
        // SAFETY: `&[i8]` と `&[u8]` は同一サイズ・アラインメント 1 のバイト列です。
        let bytes = unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), n_emb) };
        out.write_all(bytes)?;
        for h in &self.raw_heads {
            for &v in h {
                out.write_all(&v.to_le_bytes())?;
            }
        }
        // 旧 Ord-1/2/3 ヘッダ領域とのバイナリ互換のため、無効ヘッダ（mode=0, len=0, bias=0 の 7 バイト）を書き出します。
        out.write_all(&[0u8; 7])?;
        if let Some(o16) = &self.ord16 {
            o16.write(&mut out)?;
        }
        Ok(())
    }

    fn parse_header(mut input: impl Read) -> io::Result<(PureNnueConfig, bool)> {
        let mut header = [0u8; 8];
        input.read_exact(&mut header)?;
        let main_dim = usize::from(header[0]);
        let skip_dim = usize::from(header[1]);
        let n_buckets = usize::from(header[2]);
        let use_film = (header[3] & 1) != 0;
        let shared_skip = (header[3] & 2) != 0;
        let has_ord16 = (header[3] & 4) != 0;
        let parity_buckets = (header[3] & 8) != 0;
        let w2_dim = usize::from(header[4]);
        let n_slots = if header[5] == 0 {
            1
        } else {
            usize::from(header[5])
        };
        if main_dim != OPN4_MAIN_DIM
            || skip_dim != 0
            || use_film
            || !shared_skip
            || w2_dim != OPN4_SECOND
            || n_slots != 1
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unsupported OPN4 architecture (expected 64ch shared_skip, W2=16, 1-slot)",
            ));
        }
        let cfg = PureNnueConfig {
            n_buckets,
            parity_buckets,
        };
        cfg.validate()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        Ok((cfg, has_ord16))
    }

    fn read_heads_and_ord_hdr(
        mut input: impl Read,
        cfg: PureNnueConfig,
    ) -> io::Result<(Vec<Vec<f32>>, Vec<PackedHeadPure>)> {
        let hlen = cfg.head_len();
        let mut raw_heads = Vec::with_capacity(PHASE_COUNT);
        let mut hbuf = vec![0u8; hlen * 4];
        for _ in 0..PHASE_COUNT {
            input.read_exact(&mut hbuf)?;
            let h: Vec<f32> = hbuf
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            if h.iter().any(|v| !v.is_finite()) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "non-finite OPN4 head weight",
                ));
            }
            raw_heads.push(h);
        }
        // 既存の v6 OPN4 ファイルに含まれる旧 Ord-1/2/3 ヘッダ 7 バイトを読み飛ばし、無効（mode=0, len=0）のみ受け入れます。
        let mut ord_hdr = [0u8; 7];
        input.read_exact(&mut ord_hdr)?;
        let ord_mode = ord_hdr[0];
        let ord_len = u16::from_le_bytes([ord_hdr[1], ord_hdr[2]]);
        if ord_mode != 0 || ord_len != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "legacy Ord-1/2/3 ordering head in OPN4 model is no longer supported",
            ));
        }
        let packed = raw_heads
            .iter()
            .map(|h| Self::pack_head(cfg, h))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        Ok((raw_heads, packed))
    }

    pub fn read(mut input: impl Read) -> io::Result<Self> {
        let (cfg, has_ord16) = Self::parse_header(&mut input)?;
        let n_emb = cfg.n_buckets * OPN4_STATES * OPN4_MAIN_DIM;
        let emb = HugeSlice::read_exact_i8(&mut input, n_emb, 32)?;
        let (raw_heads, packed) = Self::read_heads_and_ord_hdr(&mut input, cfg)?;
        let ord16 = if has_ord16 {
            Some(Arc::new(EndgameOrd16::read(&mut input)?))
        } else {
            None
        };
        Ok(Self {
            cfg,
            embeddings: Arc::new(emb),
            raw_heads,
            packed,
            ord16,
        })
    }

    pub(super) fn read_from_slice(input: &mut &[u8]) -> io::Result<Self> {
        let (cfg, has_ord16) = Self::parse_header(&mut *input)?;
        let n_emb = cfg.n_buckets * OPN4_STATES * OPN4_MAIN_DIM;
        let heads_bytes = PHASE_COUNT * cfg.head_len() * 4;
        let min_required = n_emb + heads_bytes + 7;
        if input.len() < min_required {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated OPN4 model",
            ));
        }
        let emb = HugeSlice::from_slice_i8(input, n_emb, 32)?;
        let (raw_heads, packed) = Self::read_heads_and_ord_hdr(&mut *input, cfg)?;
        let ord16 = if has_ord16 {
            Some(Arc::new(EndgameOrd16::read_from_slice(input)?))
        } else {
            None
        };
        Ok(Self {
            cfg,
            embeddings: Arc::new(emb),
            raw_heads,
            packed,
            ord16,
        })
    }

    #[inline(always)]
    fn globals_q15(board: &Board, my_m: u32, opp_m: u32) -> [i16; PEN_GLOBALS] {
        // 合法手数・石数は 0..=64 の有限域のため、毎回 127 で除算せず定数 LUT を直接参照します。
        const MOB_Q15: [i16; 65] = {
            let mut t = [0i16; 65];
            let mut i = 0usize;
            while i <= 64 {
                let g = if i * 4 > 127 { 127 } else { i * 4 } as i32;
                t[i] = ((g * 32767 + 63) / 127) as i16;
                i += 1;
            }
            t
        };
        const CNT_Q15: [i16; 65] = {
            let mut t = [0i16; 65];
            let mut i = 0usize;
            while i <= 64 {
                let g = if i * 2 > 127 { 127 } else { i * 2 } as i32;
                t[i] = ((g * 32767 + 63) / 127) as i16;
                i += 1;
            }
            t
        };
        let disc_cnt = board.player_bits().count_ones() as usize;
        // SAFETY: 合法手数・石数はいずれも 0..=64 の範囲です。
        unsafe {
            [
                *MOB_Q15.get_unchecked((my_m as usize).min(64)),
                *MOB_Q15.get_unchecked((opp_m as usize).min(64)),
                *CNT_Q15.get_unchecked(disc_cnt),
            ]
        }
    }

    #[inline]
    pub fn evaluate(
        &self,
        phase: usize,
        board: &Board,
        indices: &[u16; FEATURE_COUNT],
        my_m: u32,
        opp_m: u32,
    ) -> i32 {
        assert!(phase < PHASE_COUNT, "phase {phase} out of range");
        validate_pattern_indices(indices);
        // SAFETY: 直前で `phase` と全パターンインデックスの範囲を検証済みです。
        unsafe { self.evaluate_unchecked(phase, board, indices, my_m, opp_m) }
    }

    /// 検証済みインデックス向けの内部高速評価経路です。
    ///
    /// # Safety
    /// `phase < PHASE_COUNT` かつ `indices[pat * 4 + r] < PATTERN_TABLE_SIZES[pat]` を満たすこと。
    #[inline(always)]
    pub(super) unsafe fn evaluate_unchecked(
        &self,
        phase: usize,
        board: &Board,
        indices: &[u16; FEATURE_COUNT],
        my_m: u32,
        opp_m: u32,
    ) -> i32 {
        debug_assert!(phase < PHASE_COUNT);
        let gq = Self::globals_q15(board, my_m, opp_m);
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            if simd::has_avxvnni() {
                // SAFETY: `simd::has_avxvnni()` が AVX-VNNI 対応を確認済み。呼び出し側が `indices` の有効範囲を保証。
                return unsafe { self.eval_avxvnni(phase, indices, gq) };
            }
            // SAFETY: AVX2 はコンパイル時有効。呼び出し側が `indices` の有効範囲を保証。
            unsafe { self.eval_avx2(phase, indices, gq) }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            self.evaluate_scalar_inner(phase, indices, gq)
        }
    }

    /// 検証済みインデックス向けの内部高速評価経路（`OPN4` 1 層目中間特徴を同時返却）です。
    ///
    /// # Safety
    /// `phase < PHASE_COUNT` かつ `indices[pat * 4 + r] < PATTERN_TABLE_SIZES[pat]` を満たすこと。
    #[inline(always)]
    pub(super) unsafe fn evaluate_with_l1_unchecked(
        &self,
        phase: usize,
        board: &Board,
        indices: &[u16; FEATURE_COUNT],
        my_m: u32,
        opp_m: u32,
    ) -> (i32, Opn4L1Features) {
        debug_assert!(phase < PHASE_COUNT);
        let gq = Self::globals_q15(board, my_m, opp_m);
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            if simd::has_avxvnni() {
                // SAFETY: `simd::has_avxvnni()` が AVX-VNNI 対応を確認済み。呼び出し側が `indices` の有効範囲を保証。
                return unsafe { self.eval_avxvnni_with_l1(phase, indices, gq) };
            }
            // SAFETY: AVX2 はコンパイル時有効。呼び出し側が `indices` の有効範囲を保証。
            unsafe { self.eval_avx2_with_l1(phase, indices, gq) }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            self.evaluate_scalar_inner_with_l1(phase, indices, gq)
        }
    }

    /// 検証済みインデックス向けに `OPN4` 1 層目中間特徴だけを抽出します（`EvalCache` ヒット時の ProbCut 用）。
    ///
    /// # Safety
    /// `phase < PHASE_COUNT` かつ `indices[pat * 4 + r] < PATTERN_TABLE_SIZES[pat]` を満たすこと。
    #[inline(always)]
    pub(super) unsafe fn extract_l1_unchecked(
        &self,
        phase: usize,
        board: &Board,
        indices: &[u16; FEATURE_COUNT],
        my_m: u32,
        opp_m: u32,
    ) -> Opn4L1Features {
        debug_assert!(phase < PHASE_COUNT);
        let gq = Self::globals_q15(board, my_m, opp_m);
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            // SAFETY: AVX2 はコンパイル時有効。呼び出し側が `indices` の有効範囲を保証。
            let (_, _, l1) = unsafe { self.build_l1_avx2_inner::<true>(phase, indices, gq) };
            l1
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            self.extract_l1_scalar_inner(phase, indices, gq)
        }
    }

    /// 終盤軽量オーダリング専用経路（`use_pen == false` 用：`EndgameOrd16`、未設定時はフル評価）。
    #[inline]
    pub fn evaluate_ordering(
        &self,
        phase: usize,
        board: &Board,
        indices: &[u16; FEATURE_COUNT],
        my_m: u32,
        opp_m: u32,
    ) -> i32 {
        assert!(phase < PHASE_COUNT, "phase {phase} out of range");
        validate_pattern_indices(indices);
        // SAFETY: 直前で `phase` と全パターンインデックスの範囲を検証済みです。
        unsafe { self.evaluate_ordering_unchecked(phase, board, indices, my_m, opp_m) }
    }

    /// 検証済みインデックス向けの内部高速オーダリング評価経路です。
    ///
    /// # Safety
    /// `phase < PHASE_COUNT` かつ `indices[pat * 4 + r] < PATTERN_TABLE_SIZES[pat]` を満たすこと。
    #[inline(always)]
    pub(super) unsafe fn evaluate_ordering_unchecked(
        &self,
        phase: usize,
        board: &Board,
        indices: &[u16; FEATURE_COUNT],
        my_m: u32,
        opp_m: u32,
    ) -> i32 {
        debug_assert!(phase < PHASE_COUNT);
        if let Some(ord16) = &self.ord16
            && ord16.covers_phase(phase)
        {
            // SAFETY: `ord16.covers_phase(phase)` を直前で確認済み。呼び出し側が `indices` の有効範囲を保証。
            return unsafe {
                ord16.evaluate_unchecked(phase, indices, Self::globals_q15(board, my_m, opp_m))
            };
        }
        // SAFETY: 呼び出し側が `phase` と `indices` の有効範囲を保証。
        unsafe { self.evaluate_unchecked(phase, board, indices, my_m, opp_m) }
    }

    /// スカラー参照実装（全 SIMD カーネルとのビット完全一致テスト基準）。
    pub fn evaluate_scalar(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> i32 {
        assert!(phase < PHASE_COUNT, "phase {phase} out of range");
        validate_pattern_indices(indices);
        self.evaluate_scalar_inner(phase, indices, gq)
    }

    fn evaluate_scalar_inner(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> i32 {
        self.evaluate_scalar_inner_with_l1(phase, indices, gq).0
    }

    fn build_l1_scalar_inner(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> (i32, [[u8; OPN4_PW_DIM]; 4], Opn4L1Features) {
        let head = &self.packed[phase];
        let bucket = self.cfg.bucket_of(phase);
        let bkt_off = bucket * OPN4_STATES;
        let emb = self.embeddings.as_slice();

        let mut base = head.b1_q256;
        for (g, &gv) in gq.iter().enumerate() {
            for (dst, &wg) in base.iter_mut().zip(head.w1_glob_q256[g].iter()) {
                *dst = dst.wrapping_add(simd::mulhrs_i16(gv, wg));
            }
        }

        let mut pw = [[0u8; OPN4_PW_DIM]; 4];
        let mut shared_acc_sum = [0i16; OPN4_MAIN_DIM];
        for (r, pw_r) in pw.iter_mut().enumerate() {
            let mut acc = [0i16; OPN4_MAIN_DIM];
            for (pat, &pat_off) in PATTERN_OFFSETS.iter().enumerate() {
                let st = bkt_off + pat_off + usize::from(indices[pat * 4 + r]);
                let row = &emb[st * OPN4_MAIN_DIM..st * OPN4_MAIN_DIM + OPN4_MAIN_DIM];
                for (dst, &v) in acc.iter_mut().zip(row.iter()) {
                    *dst = dst.wrapping_add(i16::from(v));
                }
            }
            for (dst, &v) in shared_acc_sum.iter_mut().zip(acc.iter()) {
                *dst = dst.wrapping_add(v);
            }
            for (j, dst) in pw_r.iter_mut().enumerate() {
                let lo = acc[j].wrapping_add(base[j]);
                let hi = acc[j + OPN4_PW_DIM].wrapping_add(base[j + OPN4_PW_DIM]);
                *dst = simd::pw_q8(lo, hi);
            }
        }

        let skip_acc: i32 = shared_acc_sum
            .iter()
            .zip(head.skip_w_q10.iter())
            .map(|(&a, &w)| i32::from(a) * i32::from(w))
            .sum();
        let skip_out_128 = (skip_acc + 1024) >> 11;

        let mut l1 = Opn4L1Features {
            x: [0; OPN4_L1_FEAT_DIM],
            bucket: bucket as u8,
        };
        l1.x[..OPN4_MAIN_DIM].copy_from_slice(&shared_acc_sum);
        let (pw_sum_dst, pw_max_dst) = l1.x[OPN4_MAIN_DIM..].split_at_mut(OPN4_PW_DIM);
        for (j, (sum_d, max_d)) in pw_sum_dst.iter_mut().zip(pw_max_dst.iter_mut()).enumerate() {
            let a = pw[0][j];
            let b = pw[1][j];
            let c = pw[2][j];
            let d = pw[3][j];
            *sum_d = i16::from(a) + i16::from(b) + i16::from(c) + i16::from(d);
            *max_d = i16::from(a.max(b).max(c).max(d));
        }
        (skip_out_128, pw, l1)
    }

    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    fn extract_l1_scalar_inner(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> Opn4L1Features {
        self.build_l1_scalar_inner(phase, indices, gq).2
    }

    fn evaluate_scalar_inner_with_l1(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> (i32, Opn4L1Features) {
        let head = &self.packed[phase];
        let (skip_out_128, pw, l1) = self.build_l1_scalar_inner(phase, indices, gq);

        let mut out_acc = 0i32;
        for r in 0..4 {
            let mut l2 = [0i32; OPN4_SECOND];
            let mut q_idx = 0usize;
            for d in 0..4 {
                let src = &pw[(d + r) & 3];
                for q in 0..(OPN4_PW_DIM / 4) {
                    let u0 = i32::from(src[q * 4]);
                    let u1 = i32::from(src[q * 4 + 1]);
                    let u2 = i32::from(src[q * 4 + 2]);
                    let u3 = i32::from(src[q * 4 + 3]);
                    for (j, l2_j) in l2.iter_mut().enumerate() {
                        let w = &head.w2_i8[(q_idx * OPN4_SECOND + j) * 4..][..4];
                        *l2_j += u0 * i32::from(w[0])
                            + u1 * i32::from(w[1])
                            + u2 * i32::from(w[2])
                            + u3 * i32::from(w[3]);
                    }
                    q_idx += 1;
                }
            }
            for (j, &l2_j) in l2.iter().enumerate() {
                let p2 = ((l2_j * head.w2_scale) >> 8) + head.b2_q10[j];
                let c = p2.clamp(0, 1024);
                let h2 = (c * c + 512) >> 10;
                out_acc += h2 * i32::from(head.out_i16[j]);
            }
        }
        (skip_out_128 + ((out_acc + 512) >> 10) + head.bias_128, l1)
    }

    /// AVX2 L1 ギャザー + 64ch 共有スキップ + Pairwise CReLU です。
    ///
    /// # Safety
    /// 呼び出し側は AVX2 有効、かつ `indices` が各パターンの有効範囲内であることを保証する必要があります。
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn build_l1_avx2(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> (i32, [[u8; OPN4_PW_DIM]; 4]) {
        // SAFETY: 呼び出し側の不変条件により AVX2 有効かつ `indices` は有効範囲内。
        let (skip_out, pw, _) = unsafe { self.build_l1_avx2_inner::<false>(phase, indices, gq) };
        (skip_out, pw)
    }

    /// AVX2 L1 ギャザー + 64ch 共有スキップ + Pairwise CReLU（`EXTRACT_L1=true` で `Opn4L1Features` も同時出力）です。
    ///
    /// # Safety
    /// 呼び出し側は AVX2 有効、かつ `indices` が各パターンの有効範囲内であることを保証する必要があります。
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn build_l1_avx2_inner<const EXTRACT_L1: bool>(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> (i32, [[u8; OPN4_PW_DIM]; 4], Opn4L1Features) {
        use std::arch::x86_64::*;
        let head = &self.packed[phase];
        let bucket = self.cfg.bucket_of(phase);
        let bkt_off = bucket * OPN4_STATES;
        // SAFETY: `self.embeddings` は `n_buckets * OPN4_STATES * 64 + 32` 要素を確保済み。
        unsafe {
            let emb_base = self
                .embeddings
                .as_slice()
                .as_ptr()
                .add(bkt_off * OPN4_MAIN_DIM);
            let g0 = _mm256_set1_epi16(gq[0]);
            let g1 = _mm256_set1_epi16(gq[1]);
            let g2 = _mm256_set1_epi16(gq[2]);
            let c0 = _mm256_setzero_si256();
            let c255 = _mm256_set1_epi16(255);
            let c128 = _mm256_set1_epi16(128);

            let load_base = |off: usize| -> __m256i {
                let mut b = _mm256_loadu_si256(head.b1_q256.as_ptr().add(off).cast());
                b = _mm256_add_epi16(
                    b,
                    _mm256_mulhrs_epi16(
                        g0,
                        _mm256_loadu_si256(head.w1_glob_q256[0].as_ptr().add(off).cast()),
                    ),
                );
                b = _mm256_add_epi16(
                    b,
                    _mm256_mulhrs_epi16(
                        g1,
                        _mm256_loadu_si256(head.w1_glob_q256[1].as_ptr().add(off).cast()),
                    ),
                );
                _mm256_add_epi16(
                    b,
                    _mm256_mulhrs_epi16(
                        g2,
                        _mm256_loadu_si256(head.w1_glob_q256[2].as_ptr().add(off).cast()),
                    ),
                )
            };
            let bk0 = load_base(0);
            let bk1 = load_base(16);
            let bk2 = load_base(32);
            let bk3 = load_base(48);

            let act = |x: __m256i, bk: __m256i| -> __m256i {
                _mm256_min_epi16(_mm256_max_epi16(_mm256_add_epi16(x, bk), c0), c255)
            };

            let mut pw = [[0u8; OPN4_PW_DIM]; 4];
            let mut sh0 = c0;
            let mut sh1 = c0;
            let mut sh2 = c0;
            let mut sh3 = c0;

            for (r, pw_r) in pw.iter_mut().enumerate() {
                let mut a0 = c0;
                let mut a1 = c0;
                let mut a2 = c0;
                let mut a3 = c0;

                for (pat, &pat_off) in PATTERN_OFFSETS.iter().enumerate() {
                    let idx = usize::from(*indices.get_unchecked(pat * 4 + r));
                    let ptr = emb_base.add((pat_off + idx) * OPN4_MAIN_DIM);
                    a0 = _mm256_add_epi16(a0, _mm256_cvtepi8_epi16(_mm_loadu_si128(ptr.cast())));
                    a1 = _mm256_add_epi16(
                        a1,
                        _mm256_cvtepi8_epi16(_mm_loadu_si128(ptr.add(16).cast())),
                    );
                    a2 = _mm256_add_epi16(
                        a2,
                        _mm256_cvtepi8_epi16(_mm_loadu_si128(ptr.add(32).cast())),
                    );
                    a3 = _mm256_add_epi16(
                        a3,
                        _mm256_cvtepi8_epi16(_mm_loadu_si128(ptr.add(48).cast())),
                    );
                }

                sh0 = _mm256_add_epi16(sh0, a0);
                sh1 = _mm256_add_epi16(sh1, a1);
                sh2 = _mm256_add_epi16(sh2, a2);
                sh3 = _mm256_add_epi16(sh3, a3);

                let p0 = act(a0, bk0);
                let p1 = act(a1, bk1);
                let p2 = act(a2, bk2);
                let p3 = act(a3, bk3);
                let m0 = _mm256_srli_epi16(_mm256_adds_epu16(_mm256_mullo_epi16(p0, p2), c128), 8);
                let m1 = _mm256_srli_epi16(_mm256_adds_epu16(_mm256_mullo_epi16(p1, p3), c128), 8);
                let pk = _mm256_permute4x64_epi64(_mm256_packus_epi16(m0, m1), 0xD8);
                _mm256_storeu_si256(pw_r.as_mut_ptr().cast(), pk);
            }

            let swp = head.skip_w_q10.as_ptr();
            let acc01 = _mm256_add_epi32(
                _mm256_madd_epi16(sh0, _mm256_loadu_si256(swp.cast())),
                _mm256_madd_epi16(sh1, _mm256_loadu_si256(swp.add(16).cast())),
            );
            let acc23 = _mm256_add_epi32(
                _mm256_madd_epi16(sh2, _mm256_loadu_si256(swp.add(32).cast())),
                _mm256_madd_epi16(sh3, _mm256_loadu_si256(swp.add(48).cast())),
            );
            let skip_out_128 = (simd::hsum_epi32(_mm256_add_epi32(acc01, acc23)) + 1024) >> 11;
            let mut l1 = Opn4L1Features::ZERO;
            if EXTRACT_L1 {
                l1.bucket = bucket as u8;
                let dst = l1.x.as_mut_ptr();
                _mm256_store_si256(dst.cast(), sh0);
                _mm256_store_si256(dst.add(16).cast(), sh1);
                _mm256_store_si256(dst.add(32).cast(), sh2);
                _mm256_store_si256(dst.add(48).cast(), sh3);

                let v0 = _mm256_loadu_si256(pw[0].as_ptr().cast());
                let v1 = _mm256_loadu_si256(pw[1].as_ptr().cast());
                let v2 = _mm256_loadu_si256(pw[2].as_ptr().cast());
                let v3 = _mm256_loadu_si256(pw[3].as_ptr().cast());

                // 4 方向 `pw` の要素別和（u8 × 4 -> i16 × 32）
                let s_lo01 = _mm256_add_epi16(
                    _mm256_cvtepu8_epi16(_mm256_castsi256_si128(v0)),
                    _mm256_cvtepu8_epi16(_mm256_castsi256_si128(v1)),
                );
                let s_lo23 = _mm256_add_epi16(
                    _mm256_cvtepu8_epi16(_mm256_castsi256_si128(v2)),
                    _mm256_cvtepu8_epi16(_mm256_castsi256_si128(v3)),
                );
                let s_hi01 = _mm256_add_epi16(
                    _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(v0)),
                    _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(v1)),
                );
                let s_hi23 = _mm256_add_epi16(
                    _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(v2)),
                    _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(v3)),
                );
                _mm256_store_si256(dst.add(64).cast(), _mm256_add_epi16(s_lo01, s_lo23));
                _mm256_store_si256(dst.add(80).cast(), _mm256_add_epi16(s_hi01, s_hi23));

                // 4 方向 `pw` の要素別最大値（u8 -> i16 × 32）
                let mx = _mm256_max_epu8(_mm256_max_epu8(v0, v1), _mm256_max_epu8(v2, v3));
                _mm256_store_si256(
                    dst.add(96).cast(),
                    _mm256_cvtepu8_epi16(_mm256_castsi256_si128(mx)),
                );
                _mm256_store_si256(
                    dst.add(112).cast(),
                    _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(mx)),
                );
            }
            (skip_out_128, pw, l1)
        }
    }

    /// # Safety
    /// 呼び出し側は AVX2 が利用可能な環境であることを保証する必要があります。
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn finish_l2_avx2(
        head: &PackedHeadPure,
        accs: [[std::arch::x86_64::__m256i; 2]; 4],
    ) -> i32 {
        use std::arch::x86_64::*;
        // SAFETY: AVX2 有効。`b2_q10`・`out_i16` は各 16 要素。
        unsafe {
            let sc = _mm256_set1_epi32(head.w2_scale);
            let b2_0 = _mm256_loadu_si256(head.b2_q10.as_ptr().cast());
            let b2_1 = _mm256_loadu_si256(head.b2_q10.as_ptr().add(8).cast());
            let z = _mm256_setzero_si256();
            let q10 = _mm256_set1_epi32(1024);
            let half = _mm256_set1_epi32(512);
            let mut sum0 = z;
            let mut sum1 = z;
            for acc in accs {
                let p0 =
                    _mm256_add_epi32(_mm256_srai_epi32(_mm256_mullo_epi32(acc[0], sc), 8), b2_0);
                let p1 =
                    _mm256_add_epi32(_mm256_srai_epi32(_mm256_mullo_epi32(acc[1], sc), 8), b2_1);
                let c0 = _mm256_min_epi32(_mm256_max_epi32(p0, z), q10);
                let c1 = _mm256_min_epi32(_mm256_max_epi32(p1, z), q10);
                let h0 = _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(c0, c0), half), 10);
                let h1 = _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(c1, c1), half), 10);
                sum0 = _mm256_add_epi32(sum0, h0);
                sum1 = _mm256_add_epi32(sum1, h1);
            }
            let ow0 = _mm256_cvtepi16_epi32(_mm_loadu_si128(head.out_i16.as_ptr().cast()));
            let ow1 = _mm256_cvtepi16_epi32(_mm_loadu_si128(head.out_i16.as_ptr().add(8).cast()));
            let prod =
                _mm256_add_epi32(_mm256_mullo_epi32(sum0, ow0), _mm256_mullo_epi32(sum1, ow1));
            ((simd::hsum_epi32(prod) + 512) >> 10) + head.bias_128
        }
    }

    /// # Safety
    /// 呼び出し側は AVX2 + AVX-VNNI 有効であることを保証する必要があります。
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn eval_l2_avxvnni(
        head: &PackedHeadPure,
        skip_out_128: i32,
        pw: &[[u8; OPN4_PW_DIM]; 4],
    ) -> i32 {
        use std::arch::x86_64::*;
        // SAFETY: `target_feature` により AVX-VNNI 有効。`w2_i8` は 64B アライン済みで長さ `2048B`。
        unsafe {
            let mut a0_0 = _mm256_setzero_si256();
            let mut a0_1 = _mm256_setzero_si256();
            let mut a1_0 = _mm256_setzero_si256();
            let mut a1_1 = _mm256_setzero_si256();
            let mut a2_0 = _mm256_setzero_si256();
            let mut a2_1 = _mm256_setzero_si256();
            let mut a3_0 = _mm256_setzero_si256();
            let mut a3_1 = _mm256_setzero_si256();

            let mut wp = head.w2_i8.as_ptr();
            for d in 0..4 {
                let p0 = pw[d].as_ptr();
                let p1 = pw[(d + 1) & 3].as_ptr();
                let p2 = pw[(d + 2) & 3].as_ptr();
                let p3 = pw[(d + 3) & 3].as_ptr();
                for q in 0..(OPN4_PW_DIM / 4) {
                    let o = q * 4;
                    let w0 = _mm256_load_si256(wp.cast());
                    let w1 = _mm256_load_si256(wp.add(32).cast());
                    wp = wp.add(64);
                    let u0 = _mm256_set1_epi32(std::ptr::read_unaligned(p0.add(o).cast::<i32>()));
                    let u1 = _mm256_set1_epi32(std::ptr::read_unaligned(p1.add(o).cast::<i32>()));
                    let u2 = _mm256_set1_epi32(std::ptr::read_unaligned(p2.add(o).cast::<i32>()));
                    let u3 = _mm256_set1_epi32(std::ptr::read_unaligned(p3.add(o).cast::<i32>()));
                    a0_0 = simd::dpbusd_vnni(a0_0, u0, w0);
                    a0_1 = simd::dpbusd_vnni(a0_1, u0, w1);
                    a1_0 = simd::dpbusd_vnni(a1_0, u1, w0);
                    a1_1 = simd::dpbusd_vnni(a1_1, u1, w1);
                    a2_0 = simd::dpbusd_vnni(a2_0, u2, w0);
                    a2_1 = simd::dpbusd_vnni(a2_1, u2, w1);
                    a3_0 = simd::dpbusd_vnni(a3_0, u3, w0);
                    a3_1 = simd::dpbusd_vnni(a3_1, u3, w1);
                }
            }
            skip_out_128
                + Self::finish_l2_avx2(
                    head,
                    [[a0_0, a0_1], [a1_0, a1_1], [a2_0, a2_1], [a3_0, a3_1]],
                )
        }
    }

    /// # Safety
    /// 呼び出し側は AVX2 + AVX-VNNI 有効であることを保証する必要があります。
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn eval_avxvnni(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> i32 {
        // SAFETY: `target_feature` により AVX-VNNI 有効。呼び出し側が `indices` の有効範囲を保証。
        unsafe {
            let (skip_out_128, pw) = self.build_l1_avx2(phase, indices, gq);
            Self::eval_l2_avxvnni(&self.packed[phase], skip_out_128, &pw)
        }
    }

    /// # Safety
    /// 呼び出し側は AVX2 + AVX-VNNI 有効であることを保証する必要があります。
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn eval_avxvnni_with_l1(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> (i32, Opn4L1Features) {
        // SAFETY: `target_feature` により AVX-VNNI 有効。呼び出し側が `indices` の有効範囲を保証。
        unsafe {
            let (skip_out_128, pw, l1) = self.build_l1_avx2_inner::<true>(phase, indices, gq);
            let score = Self::eval_l2_avxvnni(&self.packed[phase], skip_out_128, &pw);
            (score, l1)
        }
    }

    /// # Safety
    /// 呼び出し側は AVX2 有効であることを保証する必要があります。
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe fn eval_l2_avx2(
        head: &PackedHeadPure,
        skip_out_128: i32,
        pw: &[[u8; OPN4_PW_DIM]; 4],
    ) -> i32 {
        use std::arch::x86_64::*;
        // SAFETY: AVX2 有効。`w2_i8` は 64B アライン済みで長さ `2048B`。
        unsafe {
            let mut a0_0 = _mm256_setzero_si256();
            let mut a0_1 = _mm256_setzero_si256();
            let mut a1_0 = _mm256_setzero_si256();
            let mut a1_1 = _mm256_setzero_si256();
            let mut a2_0 = _mm256_setzero_si256();
            let mut a2_1 = _mm256_setzero_si256();
            let mut a3_0 = _mm256_setzero_si256();
            let mut a3_1 = _mm256_setzero_si256();

            let mut wp = head.w2_i8.as_ptr();
            for d in 0..4 {
                let p0 = pw[d].as_ptr();
                let p1 = pw[(d + 1) & 3].as_ptr();
                let p2 = pw[(d + 2) & 3].as_ptr();
                let p3 = pw[(d + 3) & 3].as_ptr();
                for q in 0..(OPN4_PW_DIM / 4) {
                    let o = q * 4;
                    let w0 = _mm256_load_si256(wp.cast());
                    let w1 = _mm256_load_si256(wp.add(32).cast());
                    wp = wp.add(64);
                    let u0 = _mm256_set1_epi32(std::ptr::read_unaligned(p0.add(o).cast::<i32>()));
                    let u1 = _mm256_set1_epi32(std::ptr::read_unaligned(p1.add(o).cast::<i32>()));
                    let u2 = _mm256_set1_epi32(std::ptr::read_unaligned(p2.add(o).cast::<i32>()));
                    let u3 = _mm256_set1_epi32(std::ptr::read_unaligned(p3.add(o).cast::<i32>()));
                    a0_0 = simd::dpbusd_avx2_safe(a0_0, u0, w0);
                    a0_1 = simd::dpbusd_avx2_safe(a0_1, u0, w1);
                    a1_0 = simd::dpbusd_avx2_safe(a1_0, u1, w0);
                    a1_1 = simd::dpbusd_avx2_safe(a1_1, u1, w1);
                    a2_0 = simd::dpbusd_avx2_safe(a2_0, u2, w0);
                    a2_1 = simd::dpbusd_avx2_safe(a2_1, u2, w1);
                    a3_0 = simd::dpbusd_avx2_safe(a3_0, u3, w0);
                    a3_1 = simd::dpbusd_avx2_safe(a3_1, u3, w1);
                }
            }
            skip_out_128
                + Self::finish_l2_avx2(
                    head,
                    [[a0_0, a0_1], [a1_0, a1_1], [a2_0, a2_1], [a3_0, a3_1]],
                )
        }
    }

    /// # Safety
    /// 呼び出し側は AVX2 有効であることを保証する必要があります。
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe fn eval_avx2(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> i32 {
        // SAFETY: AVX2 有効。呼び出し側が `indices` の有効範囲を保証。
        unsafe {
            let (skip_out_128, pw) = self.build_l1_avx2(phase, indices, gq);
            Self::eval_l2_avx2(&self.packed[phase], skip_out_128, &pw)
        }
    }

    /// # Safety
    /// 呼び出し側は AVX2 有効であることを保証する必要があります。
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe fn eval_avx2_with_l1(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> (i32, Opn4L1Features) {
        // SAFETY: AVX2 有効。呼び出し側が `indices` の有効範囲を保証。
        unsafe {
            let (skip_out_128, pw, l1) = self.build_l1_avx2_inner::<true>(phase, indices, gq);
            let score = Self::eval_l2_avx2(&self.packed[phase], skip_out_128, &pw);
            (score, l1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::evaluation::{EvalState, phase_of};

    #[test]
    fn opn4_and_ord16_simd_matches_scalar_bit_exactly() {
        for cfg in [
            PureNnueConfig::new(6),
            PureNnueConfig::new(12).with_parity_buckets(true),
        ] {
            let mut emb = vec![0.0f32; cfg.n_buckets * OPN4_STATES * OPN4_MAIN_DIM];
            let mut rng = 0x517cc1b727220a95u64 ^ (cfg.n_buckets as u64);
            let mut next_f = || -> f32 {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                ((rng & 0xffff) as f32 / 32768.0 - 1.0) * 0.45
            };
            for s in 0..(cfg.n_buckets * OPN4_STATES) {
                if (s & 63) == 0 || s < 4096 {
                    for k in 0..OPN4_MAIN_DIM {
                        emb[s * OPN4_MAIN_DIM + k] = next_f();
                    }
                }
            }
            let hlen = cfg.head_len();
            let heads: Vec<Vec<f32>> = (0..PHASE_COUNT)
                .map(|_| (0..hlen).map(|_| next_f() * 2.0).collect())
                .collect();
            let net = PureNnueNetwork::from_f32(cfg, &emb, &heads).unwrap();

            let mut buf = Vec::new();
            net.write(&mut buf).unwrap();
            assert_eq!(&buf[..4], OPN4_TAG);
            let loaded = PureNnueNetwork::read(&buf[4..]).unwrap();
            assert_eq!(loaded.config(), cfg);

            let mut board = Board::new();
            for step in 0..48 {
                let st = EvalState::from_board(board);
                let idx: &[u16; FEATURE_COUNT] =
                    st.current_indices()[..FEATURE_COUNT].try_into().unwrap();
                let my_m = board.get_moves().count_ones();
                let opp_m = board.get_opponent_moves().count_ones();
                let gq = PureNnueNetwork::globals_q15(&board, my_m, opp_m);
                let phase = phase_of(&board);
                let ref_v = loaded.evaluate_scalar(phase, idx, gq);
                let fast_v = loaded.evaluate(phase, &board, idx, my_m, opp_m);
                assert_eq!(ref_v, fast_v, "cfg={cfg:?} step={step}");
                #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
                // SAFETY: AVX2 はコンパイル時有効。
                unsafe {
                    let avx2_v = loaded.eval_avx2(phase, idx, gq);
                    assert_eq!(ref_v, avx2_v, "avx2 mismatch cfg={cfg:?} step={step}");
                    let (ref_v_l1, ref_l1) = net.evaluate_scalar_inner_with_l1(phase, idx, gq);
                    let (fast_v_l1, fast_l1) =
                        net.evaluate_with_l1_unchecked(phase, &board, idx, my_m, opp_m);
                    let only_l1 = net.extract_l1_unchecked(phase, &board, idx, my_m, opp_m);
                    assert_eq!(ref_v, ref_v_l1);
                    assert_eq!(ref_v, fast_v_l1);
                    assert_eq!(ref_l1, fast_l1, "l1 mismatch cfg={cfg:?} step={step}");
                    assert_eq!(
                        ref_l1, only_l1,
                        "extract_l1 mismatch cfg={cfg:?} step={step}"
                    );
                }
                let moves = board.get_moves();
                if moves == 0 {
                    if board.get_opponent_moves() == 0 {
                        break;
                    }
                    board = board.board_after_pass();
                } else {
                    let sq = moves.trailing_zeros() as usize;
                    let bit = 1u64 << sq;
                    board = board.after_known_move(bit, board.flip_mask(bit));
                }
            }
        }

        // EndgameOrd16 (Pairwise W2=16, 1/2/4 buckets + custom ply ranges)
        for &(n_bkt, phase_start, num_phases) in &[
            (1usize, OPN4_ORD16_PHASE_START, OPN4_ORD16_PHASES),
            (2, 30, 20),
            (4, 30, 24),
        ] {
            let mut rng = 0x16a0_beef_cafe_5678u64 ^ (n_bkt as u64) ^ ((phase_start as u64) << 16);
            let mut next_f = || -> f32 {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                ((rng & 0xffff) as f32 / 32768.0 - 1.0) * 0.45
            };
            let mut o_emb = vec![0.0f32; n_bkt * OPN4_STATES * OPN4_ORD16_DIM];
            for b in 0..n_bkt {
                for s in 0..OPN4_STATES {
                    if (s & 31) == 0 || s < 4096 {
                        for k in 0..OPN4_ORD16_DIM {
                            o_emb[(b * OPN4_STATES + s) * OPN4_ORD16_DIM + k] = next_f();
                        }
                    }
                }
            }
            let o_heads: Vec<Vec<f32>> = (0..num_phases)
                .map(|_| (0..OPN4_ORD16_HEAD_LEN).map(|_| next_f() * 2.5).collect())
                .collect();
            let ord16 = EndgameOrd16::from_f32(n_bkt, phase_start, &o_emb, &o_heads).unwrap();
            let cfg = PureNnueConfig::new(2).with_parity_buckets(true);
            assert_eq!(cfg.bucket_of(0), 0);
            assert_eq!(cfg.bucket_of(1), 1);
            let emb = vec![0.0f32; cfg.n_buckets * OPN4_STATES * OPN4_MAIN_DIM];
            let heads: Vec<Vec<f32>> = (0..PHASE_COUNT)
                .map(|_| vec![0.0f32; cfg.head_len()])
                .collect();
            let mut net = PureNnueNetwork::from_f32(cfg, &emb, &heads).unwrap();
            net.set_ord16(Some(ord16));
            let mut buf = Vec::new();
            net.write(&mut buf).unwrap();
            let loaded = PureNnueNetwork::read(&buf[4..]).unwrap();
            let loaded_o16 = loaded.ord16().expect("ord16 round-trip missing");
            assert_eq!(loaded_o16.n_buckets(), n_bkt);
            assert_eq!(loaded_o16.phase_start(), phase_start);
            assert_eq!(loaded_o16.num_phases(), num_phases);

            let mut board = Board::new();
            for step in 0..56 {
                let phase = phase_of(&board);
                if loaded_o16.covers_phase(phase) {
                    let st = EvalState::from_board(board);
                    let idx: &[u16; FEATURE_COUNT] =
                        st.current_indices()[..FEATURE_COUNT].try_into().unwrap();
                    let my_m = board.get_moves().count_ones();
                    let opp_m = board.get_opponent_moves().count_ones();
                    let gq = PureNnueNetwork::globals_q15(&board, my_m, opp_m);
                    let s_v = loaded_o16.evaluate_scalar(phase, idx, gq);
                    let f_v = loaded.evaluate_ordering(phase, &board, idx, my_m, opp_m);
                    assert_eq!(
                        s_v, f_v,
                        "ord16(bkt={n_bkt},ps={phase_start}) mismatch step={step} phase={phase}"
                    );
                    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
                    {
                        let a_v = loaded_o16.evaluate_avx2_only(phase, idx, gq);
                        assert_eq!(
                            s_v, a_v,
                            "ord16 avx2 mismatch bkt={n_bkt} step={step} phase={phase}"
                        );
                    }
                }
                let moves = board.get_moves();
                if moves == 0 {
                    if board.get_opponent_moves() == 0 {
                        break;
                    }
                    board = board.board_after_pass();
                } else {
                    let sq = moves.trailing_zeros() as usize;
                    let bit = 1u64 << sq;
                    board = board.after_known_move(bit, board.flip_mask(bit));
                }
            }
        }
    }
}
