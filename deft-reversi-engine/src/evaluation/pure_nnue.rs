//! 純 NNUE 評価ネットワーク（`OPN4` — 6 バケット以上・線形パターン表なし・軽量 3 補助特徴）。
//!
//! 現行 14 パターン基盤のまま 60 フェーズ線形表を廃止し、1 状態 = 1 回の埋め込み参照（`i8` scale 256）
//! ＋方向共有 Pairwise CReLU ＋ 4 方向重み共有 `W2`（`AVX-VNNI` `vpdpbusd` / 飽和回避 `AVX2` / スカラー完全一致）
//! で高速推論します。
//!
//! - 対応幅: `main_dim ∈ {24, 32, 48, 56, 64}` × `skip_dim ∈ {0, 8}`
//!   - `P1`: `24 + 8 = 32B/状態`（W2 `48 -> 16`、6 バケット `107.3 MiB`）
//!   - `P2a`: `32 + 0 = 32B/状態`（W2 `64 -> 16`、6 バケット `107.3 MiB`）
//!   - `P2b`: `32 + 8 = 40B/状態`（W2 `64 -> 16`、6 バケット `134.2 MiB`）
//!   - `P3`: `56 + 8 = 64B/状態`（W2 `112 -> 16`、6 バケット `214.6 MiB`）
//! - 拡張対応: 任意バケット数（6 / 10 / 12 等・手番パリティ分離可）およびオプションの Phase FiLM（`use_film`）を同一形式でサポート。

pub use super::ord16::{
    EndgameOrd16, OPN4_ORD16_DIM, OPN4_ORD16_HEAD_LEN, OPN4_ORD16_PHASE_START, OPN4_ORD16_PHASES,
    opn4_ord16_head_len, opn4_ord16_head_len_ext,
};
use super::{
    FEATURE_COUNT, HugeSlice, NN_OFFSETS, NN_WEIGHT_COUNT, PHASE_COUNT,
    globals11::EndgameOrderingHead,
    pen::{PEN_GLOBALS, global_inputs_with_moves},
    simd,
};
use crate::Board;
use std::{
    io::{self, Read, Write},
    sync::Arc,
};

pub const OPN4_TAG: &[u8; 4] = b"OPN4";
pub const OPN4_STATES: usize = NN_WEIGHT_COUNT; // 586,116
pub const OPN4_SECOND: usize = 16;
pub const OPN4_MAX_SECOND: usize = 32;
pub const OPN4_PAT_SLOT: [usize; 14] = [0, 0, 1, 1, 0, 1, 1, 1, 0, 0, 1, 0, 0, 1];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PureNnueConfig {
    pub main_dim: usize,
    pub skip_dim: usize,
    pub n_buckets: usize,
    pub use_film: bool,
    pub w2_dim: usize,
    pub n_slots: usize,
    pub shared_skip: bool,
    pub parity_buckets: bool,
}

impl PureNnueConfig {
    pub const fn new(main_dim: usize, skip_dim: usize, n_buckets: usize, use_film: bool) -> Self {
        Self {
            main_dim,
            skip_dim,
            n_buckets,
            use_film,
            w2_dim: OPN4_SECOND,
            n_slots: 1,
            shared_skip: false,
            parity_buckets: false,
        }
    }

    pub const fn with_extensions(mut self, w2_dim: usize, n_slots: usize) -> Self {
        self.w2_dim = w2_dim;
        self.n_slots = n_slots;
        self
    }

    pub const fn with_shared_skip(mut self, shared_skip: bool) -> Self {
        self.shared_skip = shared_skip;
        self
    }

    pub const fn with_parity_buckets(mut self, parity_buckets: bool) -> Self {
        self.parity_buckets = parity_buckets;
        self
    }

    pub const fn stride(&self) -> usize {
        self.main_dim + self.skip_dim
    }

    pub const fn skip_w_len(&self) -> usize {
        if self.shared_skip {
            self.main_dim
        } else {
            self.skip_dim
        }
    }

    pub const fn pw_dim(&self) -> usize {
        self.main_dim / 2
    }

    pub const fn slot_pw(&self) -> usize {
        self.n_slots * self.pw_dim()
    }

    pub const fn w2_in(&self) -> usize {
        4 * self.slot_pw()
    }

    pub const fn off_w1_glob(&self) -> usize {
        0
    }

    pub const fn off_b1(&self) -> usize {
        self.n_slots * PEN_GLOBALS * self.main_dim
    }

    pub const fn off_gamma(&self) -> usize {
        self.off_b1() + self.n_slots * self.main_dim
    }

    pub const fn off_w2(&self) -> usize {
        self.off_gamma()
            + if self.use_film {
                self.n_slots * self.main_dim
            } else {
                0
            }
    }

    pub const fn off_b2(&self) -> usize {
        self.off_w2() + self.w2_in() * self.w2_dim
    }

    pub const fn off_out(&self) -> usize {
        self.off_b2() + self.w2_dim
    }

    pub const fn off_skip_w(&self) -> usize {
        self.off_out() + self.w2_dim
    }

    pub const fn off_bias(&self) -> usize {
        self.off_skip_w() + self.skip_w_len()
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
        if !matches!(self.main_dim, 24 | 32 | 48 | 56 | 64) {
            return Err("OPN4 main_dim must be one of 24, 32, 48, 56, 64");
        }
        if !matches!(self.skip_dim, 0 | 8) {
            return Err("OPN4 skip_dim must be 0 or 8");
        }
        if self.shared_skip && self.skip_dim != 0 {
            return Err("OPN4 shared_skip requires skip_dim == 0");
        }
        if self.n_buckets == 0 || self.n_buckets > PHASE_COUNT {
            return Err("OPN4 n_buckets must be in 1..=60");
        }
        if self.parity_buckets && !self.n_buckets.is_multiple_of(2) {
            return Err("OPN4 parity_buckets requires even n_buckets");
        }
        if !matches!(self.w2_dim, 16 | 32) {
            return Err("OPN4 w2_dim must be 16 or 32");
        }
        if !matches!(self.n_slots, 1 | 2) {
            return Err("OPN4 n_slots must be 1 or 2");
        }
        Ok(())
    }
}

#[derive(Clone)]
#[repr(align(64))]
struct PackedHeadPure {
    /// Input-quad-major `W2`: `[4 * pw / 4 quads][16 outputs][4]` (2048 bytes, fits in L1 cache).
    w2_i8: [i8; 128 * OPN4_SECOND],
    /// Global weights `[3][64]` (`i16` at Q8 = 256, unused lanes zeroed).
    w1_glob_q256: [[i16; 64]; PEN_GLOBALS],
    /// Layer 1 bias `[64]` (`i16` at Q8 = 256).
    b1_q256: [i16; 64],
    /// Phase FiLM channel scale `[64]` (`i16` at Q13 = 8192).
    gamma_q8192: [i16; 64],
    /// Layer 2 bias (`i32` at Q10 = 1024).
    b2_q10: [i32; OPN4_SECOND],
    /// Output weights (`i16` at Q7 = 128).
    out_i16: [i16; OPN4_SECOND],
    /// Skip weights (`i16` at Q10 = 1024; `0..8` for separate skip, `0..main_dim` for shared skip).
    skip_w_q10: [i16; 64],
    w2_scale: i32,
    bias_128: i32,
    /// Optional extended head (`n_slots == 2` or `w2_dim == 32`); `None` for standard fast `1-Slot, W2=16`.
    ext: Option<Box<PackedHeadExt>>,
}

const _: () = assert!(std::mem::offset_of!(PackedHeadPure, w2_i8) % 32 == 0);

#[derive(Clone)]
struct PackedHeadExt {
    w2_i8: Vec<i8>,
    w1_glob_q256: [[[i16; 64]; PEN_GLOBALS]; 2],
    b1_q256: [[i16; 64]; 2],
    gamma_q8192: [[i16; 64]; 2],
    b2_q10: [i32; OPN4_MAX_SECOND],
    out_i16: [i16; OPN4_MAX_SECOND],
}

#[derive(Clone)]
pub struct PureNnueNetwork {
    cfg: PureNnueConfig,
    /// Flat `[n_buckets * OPN4_STATES * stride]` `i8` embeddings (+ 32B safety tail for SIMD loads).
    embeddings: Arc<HugeSlice<i8>>,
    raw_heads: Vec<Vec<f32>>,
    packed: Vec<PackedHeadPure>,
    ordering_head: EndgameOrderingHead,
    ord16: Option<Arc<EndgameOrd16>>,
}

impl PureNnueNetwork {
    pub fn from_f32(
        cfg: PureNnueConfig,
        embeddings_f32: &[f32],
        heads_f32: &[Vec<f32>],
        ordering_head: EndgameOrderingHead,
    ) -> Result<Self, &'static str> {
        cfg.validate()?;
        let stride = cfg.stride();
        let total_states = cfg.n_buckets * OPN4_STATES;
        let expected_emb = total_states * stride;
        let expected_head = cfg.head_len();
        if embeddings_f32.len() != expected_emb
            || heads_f32.len() != PHASE_COUNT
            || heads_f32.iter().any(|h| h.len() != expected_head)
        {
            return Err("invalid OPN4 dimensions");
        }
        // 末尾 +32 バイトのパディングを確保し、終端付近の未整列 128/256bit SIMD ロードが領域外参照しないようにします。
        let mut emb = HugeSlice::new_filled(expected_emb + 32, 0i8);
        let dst = emb.as_mut_slice();
        for st in 0..total_states {
            let off = st * stride;
            for k in 0..cfg.main_dim {
                dst[off + k] = (embeddings_f32[off + k].clamp(-0.5, 0.5) * 256.0)
                    .round()
                    .clamp(-127.0, 127.0) as i8;
            }
            for k in cfg.main_dim..stride {
                dst[off + k] = (embeddings_f32[off + k].clamp(-1.0, 1.0) * 128.0)
                    .round()
                    .clamp(-127.0, 127.0) as i8;
            }
        }
        let packed = heads_f32.iter().map(|h| Self::pack_head(cfg, h)).collect();
        Ok(Self {
            cfg,
            embeddings: Arc::new(emb),
            raw_heads: heads_f32.to_vec(),
            packed,
            ordering_head,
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
        let cfg = self.cfg;
        let stride = cfg.stride();
        let total_states = cfg.n_buckets * OPN4_STATES;
        let src = self.embeddings.as_slice();
        let mut out = vec![0.0f32; total_states * stride];
        for st in 0..total_states {
            let off = st * stride;
            for k in 0..cfg.main_dim {
                out[off + k] = f32::from(src[off + k]) / 256.0;
            }
            for k in cfg.main_dim..stride {
                out[off + k] = f32::from(src[off + k]) / 128.0;
            }
        }
        out
    }

    pub fn set_ordering_head(&mut self, head: EndgameOrderingHead) {
        self.ordering_head = head;
    }

    pub fn ordering_head(&self) -> &EndgameOrderingHead {
        &self.ordering_head
    }

    fn pack_head(cfg: PureNnueConfig, h: &[f32]) -> PackedHeadPure {
        let mut w1_ext = [[[0i16; 64]; PEN_GLOBALS]; 2];
        let mut b1_ext = [[0i16; 64]; 2];
        let mut gm_ext = [[8192i16; 64]; 2];
        for slot in 0..cfg.n_slots {
            for (g, dst_row) in w1_ext[slot].iter_mut().enumerate() {
                let base = cfg.off_w1_glob() + (slot * PEN_GLOBALS + g) * cfg.main_dim;
                for (ch, dst) in dst_row[..cfg.main_dim].iter_mut().enumerate() {
                    *dst = (h[base + ch] * 256.0).round().clamp(-32767.0, 32767.0) as i16;
                }
            }
            for ch in 0..cfg.main_dim {
                b1_ext[slot][ch] = (h[cfg.off_b1() + slot * cfg.main_dim + ch] * 256.0)
                    .round()
                    .clamp(-32767.0, 32767.0) as i16;
                if cfg.use_film {
                    gm_ext[slot][ch] = (h[cfg.off_gamma() + slot * cfg.main_dim + ch] * 8192.0)
                        .round()
                        .clamp(-32767.0, 32767.0) as i16;
                }
            }
        }
        let w2_in = cfg.w2_in();
        let w2_dim = cfg.w2_dim;
        let n_quads = w2_in / 4;
        let w2_slice = &h[cfg.off_w2()..cfg.off_b2()];
        let max_abs = w2_slice.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let w2_scale = ((max_abs * 1024.0 / 127.0).ceil() as i32).max(1);
        let inv_scale = 1024.0 / w2_scale as f32;

        let mut b2_ext = [0i32; OPN4_MAX_SECOND];
        let mut out_ext = [0i16; OPN4_MAX_SECOND];
        for j in 0..w2_dim {
            b2_ext[j] = (h[cfg.off_b2() + j] * 1024.0).round() as i32;
            out_ext[j] = (h[cfg.off_out() + j] * 128.0)
                .round()
                .clamp(-32767.0, 32767.0) as i16;
        }
        let mut skip_w_q10 = [0i16; 64];
        for (k, dst) in skip_w_q10[..cfg.skip_w_len()].iter_mut().enumerate() {
            *dst = (h[cfg.off_skip_w() + k] * 1024.0)
                .round()
                .clamp(-32767.0, 32767.0) as i16;
        }
        let bias_128 = (h[cfg.off_bias()] * 128.0).round() as i32;

        let mut w2_i8 = [0i8; 128 * OPN4_SECOND];
        let ext = if cfg.n_slots == 1 && cfg.w2_dim == OPN4_SECOND {
            for s in 0..w2_in {
                let quad = s / 4;
                let lane = s % 4;
                for j in 0..OPN4_SECOND {
                    let wf = w2_slice[s * OPN4_SECOND + j];
                    w2_i8[(quad * OPN4_SECOND + j) * 4 + lane] =
                        (wf * inv_scale).round().clamp(-127.0, 127.0) as i8;
                }
            }
            None
        } else {
            let mut w2_vec = vec![0i8; w2_in * w2_dim];
            for s in 0..w2_in {
                let quad = s / 4;
                let lane = s % 4;
                for j in 0..w2_dim {
                    let o_tile = j / 16;
                    let jt = j % 16;
                    let wf = w2_slice[s * w2_dim + j];
                    w2_vec[((o_tile * n_quads + quad) * 16 + jt) * 4 + lane] =
                        (wf * inv_scale).round().clamp(-127.0, 127.0) as i8;
                }
            }
            Some(Box::new(PackedHeadExt {
                w2_i8: w2_vec,
                w1_glob_q256: w1_ext,
                b1_q256: b1_ext,
                gamma_q8192: gm_ext,
                b2_q10: b2_ext,
                out_i16: out_ext,
            }))
        };

        let mut b2_q10 = [0i32; OPN4_SECOND];
        let mut out_i16 = [0i16; OPN4_SECOND];
        b2_q10.copy_from_slice(&b2_ext[..OPN4_SECOND]);
        out_i16.copy_from_slice(&out_ext[..OPN4_SECOND]);
        PackedHeadPure {
            w2_i8,
            w1_glob_q256: w1_ext[0],
            b1_q256: b1_ext[0],
            gamma_q8192: gm_ext[0],
            b2_q10,
            out_i16,
            skip_w_q10,
            w2_scale,
            bias_128,
            ext,
        }
    }

    pub fn write(&self, mut out: impl Write) -> io::Result<()> {
        out.write_all(OPN4_TAG)?;
        let flags = u8::from(self.cfg.use_film)
            | (u8::from(self.cfg.shared_skip) << 1)
            | (u8::from(self.ord16.is_some()) << 2)
            | (u8::from(self.cfg.parity_buckets) << 3);
        let header = [
            self.cfg.main_dim as u8,
            self.cfg.skip_dim as u8,
            self.cfg.n_buckets as u8,
            flags,
            self.cfg.w2_dim as u8,
            self.cfg.n_slots as u8,
            0,
            0,
        ];
        out.write_all(&header)?;
        let n_emb = self.cfg.n_buckets * OPN4_STATES * self.cfg.stride();
        let slice = &self.embeddings.as_slice()[..n_emb];
        // SAFETY: `&[i8]` と `&[u8]` は同一サイズ・アラインメント 1 のバイト列です。
        let bytes = unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), n_emb) };
        out.write_all(bytes)?;
        for h in &self.raw_heads {
            for &v in h {
                out.write_all(&v.to_le_bytes())?;
            }
        }
        self.ordering_head.write(&mut out)?;
        if let Some(o16) = &self.ord16 {
            o16.write(&mut out)?;
        }
        Ok(())
    }

    pub fn read(mut input: impl Read) -> io::Result<Self> {
        let mut header = [0u8; 8];
        input.read_exact(&mut header)?;
        let w2_dim = usize::from(header[4]);
        let n_slots = if header[5] == 0 {
            1
        } else {
            usize::from(header[5])
        };
        let has_ord16 = (header[3] & 4) != 0;
        let cfg = PureNnueConfig {
            main_dim: usize::from(header[0]),
            skip_dim: usize::from(header[1]),
            n_buckets: usize::from(header[2]),
            use_film: (header[3] & 1) != 0,
            w2_dim,
            n_slots,
            shared_skip: (header[3] & 2) != 0,
            parity_buckets: (header[3] & 8) != 0,
        };
        cfg.validate()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let n_emb = cfg.n_buckets * OPN4_STATES * cfg.stride();
        let mut emb = HugeSlice::new_filled(n_emb + 32, 0i8);
        {
            let slice = &mut emb.as_mut_slice()[..n_emb];
            // SAFETY: `&mut [i8]` と `&mut [u8]` は同一サイズ・アラインメント 1 のバイト列です。
            let bytes =
                unsafe { std::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<u8>(), n_emb) };
            input.read_exact(bytes)?;
        }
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
        let ordering_head = EndgameOrderingHead::read(&mut input)?;
        let min_ord_weights = match ordering_head.mode {
            0 => 0,
            1 => 8 + PEN_GLOBALS,
            2 => cfg.stride() + PEN_GLOBALS,
            3 => cfg.skip_dim + cfg.slot_pw() + PEN_GLOBALS,
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "unsupported OPN4 ordering head mode",
                ));
            }
        };
        if ordering_head.weights.len() < min_ord_weights {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated OPN4 ordering head weights",
            ));
        }
        let ord16 = if has_ord16 {
            Some(Arc::new(EndgameOrd16::read(&mut input)?))
        } else {
            None
        };
        let packed = raw_heads.iter().map(|h| Self::pack_head(cfg, h)).collect();
        Ok(Self {
            cfg,
            embeddings: Arc::new(emb),
            raw_heads,
            packed,
            ordering_head,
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
        let gq = Self::globals_q15(board, my_m, opp_m);
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            if simd::has_avxvnni() {
                // SAFETY: `simd::has_avxvnni()` が AVX-VNNI 対応を確認済み。
                return unsafe { self.dispatch_avxvnni(phase, indices, gq) };
            }
            // SAFETY: AVX2 はコンパイル時有効。
            unsafe { self.dispatch_avx2(phase, indices, gq) }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            self.evaluate_scalar(phase, indices, gq)
        }
    }

    /// 終盤軽量オーダリング専用経路（`use_pen == false` 用：`EndgameOrd16` / `Ord-1 / 2 / 3`、未設定時はフル評価）。
    #[inline]
    pub fn evaluate_ordering(
        &self,
        phase: usize,
        board: &Board,
        indices: &[u16; FEATURE_COUNT],
        my_m: u32,
        opp_m: u32,
    ) -> i32 {
        if let Some(ord16) = &self.ord16
            && ord16.covers_phase(phase)
        {
            return ord16.evaluate(phase, indices, Self::globals_q15(board, my_m, opp_m));
        }
        match self.ordering_head.mode {
            1 if self.cfg.skip_dim == 8 => self.eval_ord1(phase, board, indices, my_m, opp_m),
            2 => self.eval_ord2(phase, board, indices, my_m, opp_m),
            3 => self.eval_ord3(phase, board, indices, my_m, opp_m),
            _ => self.evaluate(phase, board, indices, my_m, opp_m),
        }
    }

    /// スカラー参照実装（全幅・全 SIMD カーネルとのビット完全一致テスト基準）。
    pub fn evaluate_scalar(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> i32 {
        let cfg = self.cfg;
        let main_dim = cfg.main_dim;
        let skip_dim = cfg.skip_dim;
        let stride = cfg.stride();
        let pw_dim = cfg.pw_dim();
        let n_slots = cfg.n_slots;
        let slot_pw = cfg.slot_pw();
        let w2_dim = cfg.w2_dim;
        let head = &self.packed[phase];
        let bkt_off = cfg.bucket_of(phase) * OPN4_STATES;
        let emb = self.embeddings.as_slice();

        let mut base = [[0i16; 64]; 2];
        for (slot, base_slot) in base[..n_slots].iter_mut().enumerate() {
            for (ch, dst) in base_slot[..main_dim].iter_mut().enumerate() {
                let mut b = if let Some(e) = &head.ext {
                    e.b1_q256[slot][ch]
                } else {
                    head.b1_q256[ch]
                };
                for (g, &gv) in gq.iter().enumerate() {
                    let wg = if let Some(e) = &head.ext {
                        e.w1_glob_q256[slot][g][ch]
                    } else {
                        head.w1_glob_q256[g][ch]
                    };
                    b = b.wrapping_add(simd::mulhrs_i16(gv, wg));
                }
                *dst = b;
            }
        }

        let mut pw = [[0u8; 64]; 4];
        let mut skip_sum = [0i16; 8];
        let mut shared_acc_sum = [0i16; 64];
        for (r, pw_r) in pw.iter_mut().enumerate() {
            let mut acc = [[0i16; 64]; 2];
            for (pat, &nn_off) in NN_OFFSETS.iter().enumerate() {
                let slot = if n_slots == 1 { 0 } else { OPN4_PAT_SLOT[pat] };
                let st = bkt_off + nn_off + usize::from(indices[pat * 4 + r]);
                let row = &emb[st * stride..st * stride + stride];
                for (dst, &v) in acc[slot][..main_dim].iter_mut().zip(&row[..main_dim]) {
                    *dst = dst.wrapping_add(i16::from(v));
                }
                for (dst, &v) in skip_sum[..skip_dim].iter_mut().zip(&row[main_dim..stride]) {
                    *dst = dst.wrapping_add(i16::from(v));
                }
            }
            if cfg.shared_skip {
                for acc_slot in &acc[..n_slots] {
                    for (dst, &v) in shared_acc_sum[..main_dim]
                        .iter_mut()
                        .zip(&acc_slot[..main_dim])
                    {
                        *dst = dst.wrapping_add(v);
                    }
                }
            }
            for slot in 0..n_slots {
                let mut pre = [0i16; 64];
                if cfg.use_film {
                    for k in 0..main_dim {
                        let gm = if let Some(e) = &head.ext {
                            e.gamma_q8192[slot][k]
                        } else {
                            head.gamma_q8192[k]
                        };
                        pre[k] = simd::mulhrs_i16(acc[slot][k].wrapping_shl(2), gm)
                            .wrapping_add(base[slot][k]);
                    }
                } else {
                    for k in 0..main_dim {
                        pre[k] = acc[slot][k].wrapping_add(base[slot][k]);
                    }
                }
                for j in 0..pw_dim {
                    pw_r[slot * pw_dim + j] = simd::pw_q8(pre[j], pre[j + pw_dim]);
                }
            }
        }

        let skip_out_128 = if cfg.shared_skip {
            let sa: i32 = shared_acc_sum[..main_dim]
                .iter()
                .zip(&head.skip_w_q10[..main_dim])
                .map(|(&a, &w)| i32::from(a) * i32::from(w))
                .sum();
            (sa + 1024) >> 11
        } else if skip_dim == 8 {
            let sa: i32 = skip_sum
                .iter()
                .zip(&head.skip_w_q10[..8])
                .map(|(&a, &w)| i32::from(a) * i32::from(w))
                .sum();
            (sa + 512) >> 10
        } else {
            0
        };

        let q_per_dir = slot_pw / 4;
        let n_quads = 4 * q_per_dir;
        let w2_src: &[i8] = if let Some(e) = &head.ext {
            &e.w2_i8
        } else {
            &head.w2_i8
        };
        let b2_src: &[i32] = if let Some(e) = &head.ext {
            &e.b2_q10
        } else {
            &head.b2_q10
        };
        let out_src: &[i16] = if let Some(e) = &head.ext {
            &e.out_i16
        } else {
            &head.out_i16
        };
        let mut out_acc = 0i32;
        for r in 0..4 {
            let mut l2 = [0i32; OPN4_MAX_SECOND];
            let mut q_idx = 0usize;
            for d in 0..4 {
                let src = &pw[(d + r) & 3];
                for q in 0..q_per_dir {
                    let u0 = i32::from(src[q * 4]);
                    let u1 = i32::from(src[q * 4 + 1]);
                    let u2 = i32::from(src[q * 4 + 2]);
                    let u3 = i32::from(src[q * 4 + 3]);
                    for (j, l2_j) in l2[..w2_dim].iter_mut().enumerate() {
                        let o_tile = j / 16;
                        let jt = j % 16;
                        let w = &w2_src[((o_tile * n_quads + q_idx) * 16 + jt) * 4..][..4];
                        *l2_j += u0 * i32::from(w[0])
                            + u1 * i32::from(w[1])
                            + u2 * i32::from(w[2])
                            + u3 * i32::from(w[3]);
                    }
                    q_idx += 1;
                }
            }
            for j in 0..w2_dim {
                let p2 = ((l2[j] * head.w2_scale) >> 8) + b2_src[j];
                let c = p2.clamp(0, 1024);
                let h2 = (c * c + 512) >> 10;
                out_acc += h2 * i32::from(out_src[j]);
            }
        }
        skip_out_128 + ((out_acc + 512) >> 10) + head.bias_128
    }

    /// # Safety
    /// 呼び出し側は AVX2 および AVX-VNNI が利用可能な環境であることを保証する必要があります。
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn dispatch_avxvnni(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> i32 {
        if self.cfg.n_slots == 1 && self.cfg.w2_dim == OPN4_SECOND {
            // SAFETY: 呼び出し側の不変条件（AVX2 + AVX-VNNI 有効）を引き継ぐ。
            unsafe {
                match (
                    self.cfg.main_dim,
                    self.cfg.skip_dim,
                    self.cfg.use_film,
                    self.cfg.shared_skip,
                ) {
                    (24, 8, false, false) => {
                        return self.eval_avxvnni_fast::<24, 8, false, false>(phase, indices, gq);
                    }
                    (24, 8, true, false) => {
                        return self.eval_avxvnni_fast::<24, 8, true, false>(phase, indices, gq);
                    }
                    (32, 0, false, false) => {
                        return self.eval_avxvnni_fast::<32, 0, false, false>(phase, indices, gq);
                    }
                    (32, 0, true, false) => {
                        return self.eval_avxvnni_fast::<32, 0, true, false>(phase, indices, gq);
                    }
                    (32, 0, false, true) => {
                        return self.eval_avxvnni_fast::<32, 0, false, true>(phase, indices, gq);
                    }
                    (32, 8, false, false) => {
                        return self.eval_avxvnni_fast::<32, 8, false, false>(phase, indices, gq);
                    }
                    (32, 8, true, false) => {
                        return self.eval_avxvnni_fast::<32, 8, true, false>(phase, indices, gq);
                    }
                    (48, 8, false, false) => {
                        return self.eval_avxvnni_fast::<48, 8, false, false>(phase, indices, gq);
                    }
                    (48, 8, true, false) => {
                        return self.eval_avxvnni_fast::<48, 8, true, false>(phase, indices, gq);
                    }
                    (56, 8, false, false) => {
                        return self.eval_avxvnni_fast::<56, 8, false, false>(phase, indices, gq);
                    }
                    (56, 8, true, false) => {
                        return self.eval_avxvnni_fast::<56, 8, true, false>(phase, indices, gq);
                    }
                    (64, 0, false, false) => {
                        return self.eval_avxvnni_fast::<64, 0, false, false>(phase, indices, gq);
                    }
                    (64, 0, true, false) => {
                        return self.eval_avxvnni_fast::<64, 0, true, false>(phase, indices, gq);
                    }
                    (64, 0, false, true) => {
                        return self.eval_avxvnni_fast::<64, 0, false, true>(phase, indices, gq);
                    }
                    _ => {}
                }
            }
        }
        self.evaluate_scalar(phase, indices, gq)
    }

    /// # Safety
    /// 呼び出し側は AVX2 が利用可能な環境であることを保証する必要があります。
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn dispatch_avx2(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> i32 {
        if self.cfg.n_slots == 1 && self.cfg.w2_dim == OPN4_SECOND {
            // SAFETY: 呼び出し側の不変条件（AVX2 有効）を引き継ぐ。
            unsafe {
                match (
                    self.cfg.main_dim,
                    self.cfg.skip_dim,
                    self.cfg.use_film,
                    self.cfg.shared_skip,
                ) {
                    (24, 8, false, false) => {
                        return self.eval_avx2_fast::<24, 8, false, false>(phase, indices, gq);
                    }
                    (24, 8, true, false) => {
                        return self.eval_avx2_fast::<24, 8, true, false>(phase, indices, gq);
                    }
                    (32, 0, false, false) => {
                        return self.eval_avx2_fast::<32, 0, false, false>(phase, indices, gq);
                    }
                    (32, 0, true, false) => {
                        return self.eval_avx2_fast::<32, 0, true, false>(phase, indices, gq);
                    }
                    (32, 0, false, true) => {
                        return self.eval_avx2_fast::<32, 0, false, true>(phase, indices, gq);
                    }
                    (32, 8, false, false) => {
                        return self.eval_avx2_fast::<32, 8, false, false>(phase, indices, gq);
                    }
                    (32, 8, true, false) => {
                        return self.eval_avx2_fast::<32, 8, true, false>(phase, indices, gq);
                    }
                    (48, 8, false, false) => {
                        return self.eval_avx2_fast::<48, 8, false, false>(phase, indices, gq);
                    }
                    (48, 8, true, false) => {
                        return self.eval_avx2_fast::<48, 8, true, false>(phase, indices, gq);
                    }
                    (56, 8, false, false) => {
                        return self.eval_avx2_fast::<56, 8, false, false>(phase, indices, gq);
                    }
                    (56, 8, true, false) => {
                        return self.eval_avx2_fast::<56, 8, true, false>(phase, indices, gq);
                    }
                    (64, 0, false, false) => {
                        return self.eval_avx2_fast::<64, 0, false, false>(phase, indices, gq);
                    }
                    (64, 0, true, false) => {
                        return self.eval_avx2_fast::<64, 0, true, false>(phase, indices, gq);
                    }
                    (64, 0, false, true) => {
                        return self.eval_avx2_fast::<64, 0, false, true>(phase, indices, gq);
                    }
                    _ => {}
                }
            }
        }
        self.evaluate_scalar(phase, indices, gq)
    }

    /// 1-Slot 高速経路の AVX2 L1 ギャザー + FiLM / 共有スキップ + Pairwise CReLU です。
    ///
    /// # Safety
    /// AVX2 有効、および `self.cfg` が `(MAIN, SKIP, FILM, SHARED_SKIP)` と一致していること。
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn build_l1_avx2_fast<
        const MAIN: usize,
        const SKIP: usize,
        const FILM: bool,
        const SHARED_SKIP: bool,
    >(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> ([i16; 8], i32, [[u8; 32]; 4]) {
        use std::arch::x86_64::*;
        let head = &self.packed[phase];
        let bkt_off = self.cfg.bucket_of(phase) * OPN4_STATES;
        let stride = MAIN + SKIP;
        // SAFETY: `self.embeddings` は `n_buckets * OPN4_STATES * stride + 32` 要素を確保済み。
        unsafe {
            let emb_base = self.embeddings.as_slice().as_ptr().add(bkt_off * stride);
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
            let bk2 = if MAIN > 32 { load_base(32) } else { c0 };
            let bk3 = if MAIN > 48 { load_base(48) } else { c0 };

            let gm0 = if FILM {
                _mm256_loadu_si256(head.gamma_q8192.as_ptr().cast())
            } else {
                c0
            };
            let gm1 = if FILM {
                _mm256_loadu_si256(head.gamma_q8192.as_ptr().add(16).cast())
            } else {
                c0
            };
            let gm2 = if FILM && MAIN > 32 {
                _mm256_loadu_si256(head.gamma_q8192.as_ptr().add(32).cast())
            } else {
                c0
            };
            let gm3 = if FILM && MAIN > 48 {
                _mm256_loadu_si256(head.gamma_q8192.as_ptr().add(48).cast())
            } else {
                c0
            };

            let act = |x: __m256i, gm: __m256i, bk: __m256i| -> __m256i {
                let p = if FILM {
                    _mm256_add_epi16(_mm256_mulhrs_epi16(_mm256_slli_epi16(x, 2), gm), bk)
                } else {
                    _mm256_add_epi16(x, bk)
                };
                _mm256_min_epi16(_mm256_max_epi16(p, c0), c255)
            };

            let mut pw = [[0u8; 32]; 4];
            let mut skip_v = _mm_setzero_si128();
            let mut sh0 = c0;
            let mut sh1 = c0;
            let mut sh2 = c0;
            let mut sh3 = c0;

            for (r, pw_r) in pw.iter_mut().enumerate() {
                let mut a0 = c0;
                let mut a1 = c0;
                let mut a2 = c0;
                let mut a3 = c0;
                let mut sk_r = _mm_setzero_si128();

                for (pat, &nn_off) in NN_OFFSETS.iter().enumerate() {
                    let idx = usize::from(*indices.get_unchecked(pat * 4 + r));
                    let ptr = emb_base.add((nn_off + idx) * stride);
                    a0 = _mm256_add_epi16(a0, _mm256_cvtepi8_epi16(_mm_loadu_si128(ptr.cast())));
                    if (MAIN == 24 && SKIP == 8) || (MAIN == 32 && SKIP == 0) {
                        a1 = _mm256_add_epi16(
                            a1,
                            _mm256_cvtepi8_epi16(_mm_loadu_si128(ptr.add(16).cast())),
                        );
                    } else if MAIN == 32 && SKIP == 8 {
                        a1 = _mm256_add_epi16(
                            a1,
                            _mm256_cvtepi8_epi16(_mm_loadu_si128(ptr.add(16).cast())),
                        );
                        sk_r = _mm_add_epi16(
                            sk_r,
                            _mm_cvtepi8_epi16(_mm_loadl_epi64(ptr.add(32).cast())),
                        );
                    } else if MAIN == 48 && SKIP == 8 {
                        a1 = _mm256_add_epi16(
                            a1,
                            _mm256_cvtepi8_epi16(_mm_loadu_si128(ptr.add(16).cast())),
                        );
                        a2 = _mm256_add_epi16(
                            a2,
                            _mm256_cvtepi8_epi16(_mm_loadu_si128(ptr.add(32).cast())),
                        );
                        sk_r = _mm_add_epi16(
                            sk_r,
                            _mm_cvtepi8_epi16(_mm_loadl_epi64(ptr.add(48).cast())),
                        );
                    } else if (MAIN == 56 && SKIP == 8) || (MAIN == 64 && SKIP == 0) {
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
                }

                if SHARED_SKIP {
                    sh0 = _mm256_add_epi16(sh0, a0);
                    sh1 = _mm256_add_epi16(sh1, a1);
                    if MAIN > 32 {
                        sh2 = _mm256_add_epi16(sh2, a2);
                    }
                    if MAIN > 48 {
                        sh3 = _mm256_add_epi16(sh3, a3);
                    }
                }

                if MAIN == 24 && SKIP == 8 {
                    skip_v = _mm_add_epi16(skip_v, _mm256_extracti128_si256(a1, 1));
                    let p0 = act(a0, gm0, bk0);
                    let p1 = act(a1, gm1, bk1);
                    let p0_lo = _mm256_castsi256_si128(p0);
                    let p0_hi = _mm256_extracti128_si256(p0, 1);
                    let p1_lo = _mm256_castsi256_si128(p1);
                    let hi0 = _mm_alignr_epi8(p1_lo, p0_hi, 8);
                    let hi1 = _mm_srli_si128(p1_lo, 8);
                    let lo_v = _mm256_set_m128i(p0_hi, p0_lo);
                    let hi_v = _mm256_set_m128i(hi1, hi0);
                    let m = _mm256_srli_epi16(
                        _mm256_adds_epu16(_mm256_mullo_epi16(lo_v, hi_v), c128),
                        8,
                    );
                    let pk = _mm256_packus_epi16(m, c0);
                    let bytes16 = _mm_unpacklo_epi64(
                        _mm256_castsi256_si128(pk),
                        _mm256_extracti128_si256(pk, 1),
                    );
                    _mm_storeu_si128(pw_r.as_mut_ptr().cast(), bytes16);
                } else if MAIN == 32 {
                    if SKIP == 8 {
                        skip_v = _mm_add_epi16(skip_v, sk_r);
                    }
                    let p0 = act(a0, gm0, bk0);
                    let p1 = act(a1, gm1, bk1);
                    let m =
                        _mm256_srli_epi16(_mm256_adds_epu16(_mm256_mullo_epi16(p0, p1), c128), 8);
                    let pk = _mm256_packus_epi16(m, c0);
                    let bytes16 = _mm_unpacklo_epi64(
                        _mm256_castsi256_si128(pk),
                        _mm256_extracti128_si256(pk, 1),
                    );
                    _mm_storeu_si128(pw_r.as_mut_ptr().cast(), bytes16);
                } else if MAIN == 48 {
                    if SKIP == 8 {
                        skip_v = _mm_add_epi16(skip_v, sk_r);
                    }
                    let p0 = act(a0, gm0, bk0);
                    let p1 = act(a1, gm1, bk1);
                    let p2 = act(a2, gm2, bk2);
                    let hi0 = _mm256_permute2x128_si256(p1, p2, 0x21);
                    let m0 =
                        _mm256_srli_epi16(_mm256_adds_epu16(_mm256_mullo_epi16(p0, hi0), c128), 8);
                    let m1 = _mm_srli_epi16(
                        _mm_adds_epu16(
                            _mm_mullo_epi16(
                                _mm256_castsi256_si128(p1),
                                _mm256_extracti128_si256(p2, 1),
                            ),
                            _mm_set1_epi16(128),
                        ),
                        8,
                    );
                    let pk0 = _mm256_packus_epi16(m0, c0);
                    let bytes16 = _mm_unpacklo_epi64(
                        _mm256_castsi256_si128(pk0),
                        _mm256_extracti128_si256(pk0, 1),
                    );
                    _mm_storeu_si128(pw_r.as_mut_ptr().cast(), bytes16);
                    let pk1 = _mm_packus_epi16(m1, _mm_setzero_si128());
                    _mm_storel_epi64(pw_r.as_mut_ptr().add(16).cast(), pk1);
                } else if MAIN == 56 && SKIP == 8 {
                    skip_v = _mm_add_epi16(skip_v, _mm256_extracti128_si256(a3, 1));
                    let p0 = act(a0, gm0, bk0);
                    let p1 = act(a1, gm1, bk1);
                    let p2 = act(a2, gm2, bk2);
                    let p3 = act(a3, gm3, bk3);
                    let p1_hi = _mm256_extracti128_si256(p1, 1);
                    let p2_lo = _mm256_castsi256_si128(p2);
                    let p2_hi = _mm256_extracti128_si256(p2, 1);
                    let p3_lo = _mm256_castsi256_si128(p3);
                    let hi0 = _mm256_set_m128i(
                        _mm_alignr_epi8(p2_hi, p2_lo, 8),
                        _mm_alignr_epi8(p2_lo, p1_hi, 8),
                    );
                    let hi1 = _mm256_set_m128i(
                        _mm_srli_si128(p3_lo, 8),
                        _mm_alignr_epi8(p3_lo, p2_hi, 8),
                    );
                    let m0 =
                        _mm256_srli_epi16(_mm256_adds_epu16(_mm256_mullo_epi16(p0, hi0), c128), 8);
                    let m1 =
                        _mm256_srli_epi16(_mm256_adds_epu16(_mm256_mullo_epi16(p1, hi1), c128), 8);
                    let pk = _mm256_permute4x64_epi64(_mm256_packus_epi16(m0, m1), 0xD8);
                    _mm256_storeu_si256(pw_r.as_mut_ptr().cast(), pk);
                } else if MAIN == 64 && SKIP == 0 {
                    let p0 = act(a0, gm0, bk0);
                    let p1 = act(a1, gm1, bk1);
                    let p2 = act(a2, gm2, bk2);
                    let p3 = act(a3, gm3, bk3);
                    let m0 =
                        _mm256_srli_epi16(_mm256_adds_epu16(_mm256_mullo_epi16(p0, p2), c128), 8);
                    let m1 =
                        _mm256_srli_epi16(_mm256_adds_epu16(_mm256_mullo_epi16(p1, p3), c128), 8);
                    let pk = _mm256_permute4x64_epi64(_mm256_packus_epi16(m0, m1), 0xD8);
                    _mm256_storeu_si256(pw_r.as_mut_ptr().cast(), pk);
                }
            }

            let mut skip_sum = [0i16; 8];
            let skip_out_128 = if SHARED_SKIP {
                let swp = head.skip_w_q10.as_ptr();
                let mut acc = _mm256_add_epi32(
                    _mm256_madd_epi16(sh0, _mm256_loadu_si256(swp.cast())),
                    _mm256_madd_epi16(sh1, _mm256_loadu_si256(swp.add(16).cast())),
                );
                if MAIN > 32 {
                    acc = _mm256_add_epi32(
                        acc,
                        _mm256_madd_epi16(sh2, _mm256_loadu_si256(swp.add(32).cast())),
                    );
                }
                if MAIN > 48 {
                    acc = _mm256_add_epi32(
                        acc,
                        _mm256_madd_epi16(sh3, _mm256_loadu_si256(swp.add(48).cast())),
                    );
                }
                (simd::hsum_epi32(acc) + 1024) >> 11
            } else if SKIP == 8 {
                _mm_storeu_si128(skip_sum.as_mut_ptr().cast(), skip_v);
                let sw = _mm_loadu_si128(head.skip_w_q10.as_ptr().cast());
                let sp = _mm_madd_epi16(skip_v, sw);
                let sp2 = _mm_add_epi32(sp, _mm_srli_si128(sp, 8));
                let sp1 = _mm_add_epi32(sp2, _mm_srli_si128(sp2, 4));
                (_mm_cvtsi128_si32(sp1) + 512) >> 10
            } else {
                0
            };
            (skip_sum, skip_out_128, pw)
        }
    }

    /// # Safety
    /// 呼び出し側は AVX2 が利用可能な環境であることを保証する必要があります。
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn finish_l2_avx2_fast(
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
    /// 呼び出し側は AVX2 + AVX-VNNI 有効、かつ `self.cfg` が型パラメータと一致することを保証する必要があります。
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn eval_avxvnni_fast<
        const MAIN: usize,
        const SKIP: usize,
        const FILM: bool,
        const SHARED_SKIP: bool,
    >(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> i32 {
        use std::arch::x86_64::*;
        // SAFETY: `target_feature` により AVX-VNNI 有効。`w2_i8` は 64B アライン済みで長さ `2048B`。
        unsafe {
            let (_, skip_out_128, pw) =
                self.build_l1_avx2_fast::<MAIN, SKIP, FILM, SHARED_SKIP>(phase, indices, gq);
            let head = &self.packed[phase];
            let mut a0_0 = _mm256_setzero_si256();
            let mut a0_1 = _mm256_setzero_si256();
            let mut a1_0 = _mm256_setzero_si256();
            let mut a1_1 = _mm256_setzero_si256();
            let mut a2_0 = _mm256_setzero_si256();
            let mut a2_1 = _mm256_setzero_si256();
            let mut a3_0 = _mm256_setzero_si256();
            let mut a3_1 = _mm256_setzero_si256();

            let q_per_dir = MAIN / 8;
            let mut wp = head.w2_i8.as_ptr();
            for d in 0..4 {
                let p0 = pw[d].as_ptr();
                let p1 = pw[(d + 1) & 3].as_ptr();
                let p2 = pw[(d + 2) & 3].as_ptr();
                let p3 = pw[(d + 3) & 3].as_ptr();
                for q in 0..q_per_dir {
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
                + Self::finish_l2_avx2_fast(
                    head,
                    [[a0_0, a0_1], [a1_0, a1_1], [a2_0, a2_1], [a3_0, a3_1]],
                )
        }
    }

    /// # Safety
    /// 呼び出し側は AVX2 有効、かつ `self.cfg` が型パラメータと一致することを保証する必要があります。
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe fn eval_avx2_fast<
        const MAIN: usize,
        const SKIP: usize,
        const FILM: bool,
        const SHARED_SKIP: bool,
    >(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> i32 {
        use std::arch::x86_64::*;
        // SAFETY: AVX2 有効。`w2_i8` は 64B アライン済みで長さ `2048B`。
        unsafe {
            let (_, skip_out_128, pw) =
                self.build_l1_avx2_fast::<MAIN, SKIP, FILM, SHARED_SKIP>(phase, indices, gq);
            let head = &self.packed[phase];
            let mut a0_0 = _mm256_setzero_si256();
            let mut a0_1 = _mm256_setzero_si256();
            let mut a1_0 = _mm256_setzero_si256();
            let mut a1_1 = _mm256_setzero_si256();
            let mut a2_0 = _mm256_setzero_si256();
            let mut a2_1 = _mm256_setzero_si256();
            let mut a3_0 = _mm256_setzero_si256();
            let mut a3_1 = _mm256_setzero_si256();

            let q_per_dir = MAIN / 8;
            let mut wp = head.w2_i8.as_ptr();
            for d in 0..4 {
                let p0 = pw[d].as_ptr();
                let p1 = pw[(d + 1) & 3].as_ptr();
                let p2 = pw[(d + 2) & 3].as_ptr();
                let p3 = pw[(d + 3) & 3].as_ptr();
                for q in 0..q_per_dir {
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
                + Self::finish_l2_avx2_fast(
                    head,
                    [[a0_0, a0_1], [a1_0, a1_1], [a2_0, a2_1], [a3_0, a3_1]],
                )
        }
    }

    fn build_l1_scalar_ord(
        &self,
        phase: usize,
        indices: &[u16; FEATURE_COUNT],
        gq: [i16; PEN_GLOBALS],
    ) -> ([i16; 8], [[u8; 64]; 4]) {
        let cfg = self.cfg;
        let main_dim = cfg.main_dim;
        let skip_dim = cfg.skip_dim;
        let stride = cfg.stride();
        let pw_dim = cfg.pw_dim();
        let n_slots = cfg.n_slots;
        let head = &self.packed[phase];
        let bkt_off = cfg.bucket_of(phase) * OPN4_STATES;
        let emb = self.embeddings.as_slice();
        let mut base = [[0i16; 64]; 2];
        for (slot, base_slot) in base[..n_slots].iter_mut().enumerate() {
            for (ch, dst) in base_slot[..main_dim].iter_mut().enumerate() {
                let mut b = if let Some(e) = &head.ext {
                    e.b1_q256[slot][ch]
                } else {
                    head.b1_q256[ch]
                };
                for (g, &gv) in gq.iter().enumerate() {
                    let wg = if let Some(e) = &head.ext {
                        e.w1_glob_q256[slot][g][ch]
                    } else {
                        head.w1_glob_q256[g][ch]
                    };
                    b = b.wrapping_add(simd::mulhrs_i16(gv, wg));
                }
                *dst = b;
            }
        }
        let mut pw = [[0u8; 64]; 4];
        let mut skip_sum = [0i16; 8];
        for (r, pw_r) in pw.iter_mut().enumerate() {
            let mut acc = [[0i16; 64]; 2];
            for (pat, &nn_off) in NN_OFFSETS.iter().enumerate() {
                let slot = if n_slots == 1 { 0 } else { OPN4_PAT_SLOT[pat] };
                let st = bkt_off + nn_off + usize::from(indices[pat * 4 + r]);
                let row = &emb[st * stride..st * stride + stride];
                for (dst, &v) in acc[slot][..main_dim].iter_mut().zip(&row[..main_dim]) {
                    *dst = dst.wrapping_add(i16::from(v));
                }
                for (dst, &v) in skip_sum[..skip_dim].iter_mut().zip(&row[main_dim..stride]) {
                    *dst = dst.wrapping_add(i16::from(v));
                }
            }
            for slot in 0..n_slots {
                let mut pre = [0i16; 64];
                if cfg.use_film {
                    for k in 0..main_dim {
                        let gm = if let Some(e) = &head.ext {
                            e.gamma_q8192[slot][k]
                        } else {
                            head.gamma_q8192[k]
                        };
                        pre[k] = simd::mulhrs_i16(acc[slot][k].wrapping_shl(2), gm)
                            .wrapping_add(base[slot][k]);
                    }
                } else {
                    for k in 0..main_dim {
                        pre[k] = acc[slot][k].wrapping_add(base[slot][k]);
                    }
                }
                for j in 0..pw_dim {
                    pw_r[slot * pw_dim + j] = simd::pw_q8(pre[j], pre[j + pw_dim]);
                }
            }
        }
        (skip_sum, pw)
    }

    /// 終盤軽量オーダリング専用ヘッド学習用: 指定 `mode` (`1`, `2`, `3`) の実数特徴量ベクトルを抽出します。
    #[cfg(feature = "tuning")]
    pub fn extract_ord_features(&self, phase: usize, board: &Board, mode: u8) -> Vec<f64> {
        let st = super::EvalState::from_board(*board);
        let idx: &[u16; FEATURE_COUNT] = st.current_indices()[..FEATURE_COUNT].try_into().unwrap();
        let my_m = board.get_moves().count_ones();
        let opp_m = board.get_opponent_moves().count_ones();
        let g = global_inputs_with_moves(board, my_m, opp_m);
        let gq = Self::globals_q15(board, my_m, opp_m);
        let cfg = self.cfg;
        let stride = cfg.stride();
        let bkt_off = cfg.bucket_of(phase) * OPN4_STATES;
        let emb = self.embeddings.as_slice();

        let mut emb_sum = [0i32; 72];
        for (pat, &off) in NN_OFFSETS.iter().enumerate() {
            for r in 0..4 {
                let s = bkt_off + off + usize::from(idx[pat * 4 + r]);
                let row = &emb[s * stride..s * stride + stride];
                for (dst, &v) in emb_sum[..stride].iter_mut().zip(row.iter()) {
                    *dst += i32::from(v);
                }
            }
        }
        let mut out = Vec::new();
        match mode {
            1 => {
                for &v in &emb_sum[cfg.main_dim..cfg.main_dim + cfg.skip_dim] {
                    out.push(v as f64 / 128.0);
                }
            }
            2 => {
                for &v in &emb_sum[..cfg.main_dim] {
                    out.push(v as f64 / 256.0);
                }
                for &v in &emb_sum[cfg.main_dim..cfg.main_dim + cfg.skip_dim] {
                    out.push(v as f64 / 128.0);
                }
            }
            3 => {
                let (skip_sum, pw) = self.build_l1_scalar_ord(phase, idx, gq);
                for &v in &skip_sum[..cfg.skip_dim] {
                    out.push(f64::from(v) / 128.0);
                }
                for j in 0..cfg.slot_pw() {
                    let s: i32 = pw.iter().map(|dir| i32::from(dir[j])).sum();
                    out.push(s as f64 / 256.0);
                }
            }
            _ => {}
        }
        for &gv in &g {
            out.push(f64::from(gv) / 127.0);
        }
        out
    }

    fn eval_ord1(
        &self,
        phase: usize,
        board: &Board,
        indices: &[u16; FEATURE_COUNT],
        my_m: u32,
        opp_m: u32,
    ) -> i32 {
        let oh = &self.ordering_head;
        let cfg = self.cfg;
        let stride = cfg.stride();
        let bkt_off = cfg.bucket_of(phase) * OPN4_STATES;
        let emb = self.embeddings.as_slice();
        let mut skip_sum = [0i16; 8];
        for (pat, &off) in NN_OFFSETS.iter().enumerate() {
            for r in 0..4 {
                let s = bkt_off + off + usize::from(indices[pat * 4 + r]);
                let base = s * stride + cfg.main_dim;
                for (dst, &v) in skip_sum.iter_mut().zip(&emb[base..base + 8]) {
                    *dst = dst.wrapping_add(i16::from(v));
                }
            }
        }
        let g = global_inputs_with_moves(board, my_m, opp_m);
        let sacc: i32 = skip_sum
            .iter()
            .zip(&oh.weights[..8])
            .map(|(&a, &w)| i32::from(a) * i32::from(w))
            .sum();
        let gacc: i32 = g
            .iter()
            .zip(&oh.weights[8..8 + PEN_GLOBALS])
            .map(|(&gv, &w)| ((i32::from(gv) * 1024 + 63) / 127) * i32::from(w))
            .sum();
        ((sacc + 512) >> 10) + ((gacc + 4096) >> 13) + oh.bias
    }

    fn eval_ord2(
        &self,
        phase: usize,
        board: &Board,
        indices: &[u16; FEATURE_COUNT],
        my_m: u32,
        opp_m: u32,
    ) -> i32 {
        let oh = &self.ordering_head;
        let cfg = self.cfg;
        let stride = cfg.stride();
        let bkt_off = cfg.bucket_of(phase) * OPN4_STATES;
        let emb = self.embeddings.as_slice();
        let mut sum = [0i16; 72];
        for (pat, &off) in NN_OFFSETS.iter().enumerate() {
            for r in 0..4 {
                let s = bkt_off + off + usize::from(indices[pat * 4 + r]);
                let row = &emb[s * stride..s * stride + stride];
                for (dst, &v) in sum[..stride].iter_mut().zip(row.iter()) {
                    *dst = dst.wrapping_add(i16::from(v));
                }
            }
        }
        let g = global_inputs_with_moves(board, my_m, opp_m);
        let macc: i32 = sum[..cfg.main_dim]
            .iter()
            .zip(&oh.weights[..cfg.main_dim])
            .map(|(&a, &w)| i32::from(a) * i32::from(w))
            .sum();
        let sacc: i32 = sum[cfg.main_dim..stride]
            .iter()
            .zip(&oh.weights[cfg.main_dim..stride])
            .map(|(&a, &w)| i32::from(a) * i32::from(w))
            .sum();
        let gacc: i32 = g
            .iter()
            .zip(&oh.weights[stride..stride + PEN_GLOBALS])
            .map(|(&gv, &w)| ((i32::from(gv) * 1024 + 63) / 127) * i32::from(w))
            .sum();
        ((macc + 1024) >> 11) + ((sacc + 512) >> 10) + ((gacc + 4096) >> 13) + oh.bias
    }

    fn eval_ord3(
        &self,
        phase: usize,
        board: &Board,
        indices: &[u16; FEATURE_COUNT],
        my_m: u32,
        opp_m: u32,
    ) -> i32 {
        let oh = &self.ordering_head;
        let cfg = self.cfg;
        let g = global_inputs_with_moves(board, my_m, opp_m);
        let gq = Self::globals_q15(board, my_m, opp_m);
        let (skip_sum, pw) = self.build_l1_scalar_ord(phase, indices, gq);
        let sacc: i32 = skip_sum[..cfg.skip_dim]
            .iter()
            .zip(&oh.weights[..cfg.skip_dim])
            .map(|(&a, &w)| i32::from(a) * i32::from(w))
            .sum();
        let mut pacc = 0i32;
        let slot_pw = cfg.slot_pw();
        for (j, &w) in oh.weights[cfg.skip_dim..cfg.skip_dim + slot_pw]
            .iter()
            .enumerate()
        {
            let s: i32 = pw.iter().map(|dir| i32::from(dir[j])).sum();
            pacc += s * i32::from(w);
        }
        let gacc: i32 = g
            .iter()
            .zip(&oh.weights[cfg.skip_dim + slot_pw..cfg.skip_dim + slot_pw + PEN_GLOBALS])
            .map(|(&gv, &w)| ((i32::from(gv) * 1024 + 63) / 127) * i32::from(w))
            .sum();
        ((sacc + 512) >> 10) + ((pacc + 1024) >> 11) + ((gacc + 4096) >> 13) + oh.bias
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::evaluation::{EvalState, phase_of};

    #[test]
    fn opn4_all_widths_simd_matches_scalar_bit_exactly() {
        let configs = [
            PureNnueConfig::new(24, 8, 6, false),
            PureNnueConfig::new(32, 0, 6, false),
            PureNnueConfig::new(32, 8, 6, false),
            PureNnueConfig::new(56, 8, 6, false),
            PureNnueConfig::new(32, 0, 6, true),
            PureNnueConfig::new(56, 8, 10, true),
            PureNnueConfig::new(32, 8, 6, false).with_extensions(16, 2),
            PureNnueConfig::new(56, 8, 6, false).with_extensions(16, 2),
            PureNnueConfig::new(56, 8, 6, false).with_extensions(32, 1),
            PureNnueConfig::new(56, 8, 6, false).with_extensions(32, 2),
            PureNnueConfig::new(32, 0, 6, false).with_shared_skip(true),
            PureNnueConfig::new(64, 0, 6, false).with_shared_skip(true),
        ];
        for cfg in configs {
            let stride = cfg.stride();
            let mut emb = vec![0.0f32; cfg.n_buckets * OPN4_STATES * stride];
            let mut rng = 0x517cc1b727220a95u64 ^ (cfg.main_dim as u64);
            let mut next_f = || -> f32 {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                ((rng & 0xffff) as f32 / 32768.0 - 1.0) * 0.45
            };
            for s in 0..(cfg.n_buckets * OPN4_STATES) {
                if (s & 63) == 0 || s < 4096 {
                    for k in 0..stride {
                        emb[s * stride + k] = next_f();
                    }
                }
            }
            let hlen = cfg.head_len();
            let heads: Vec<Vec<f32>> = (0..PHASE_COUNT)
                .map(|_| (0..hlen).map(|_| next_f() * 2.0).collect())
                .collect();
            let net = PureNnueNetwork::from_f32(cfg, &emb, &heads, EndgameOrderingHead::default())
                .unwrap();

            let mut buf = Vec::new();
            net.write(&mut buf).unwrap();
            assert_eq!(&buf[..4], OPN4_TAG);
            let loaded = PureNnueNetwork::read(&buf[4..]).unwrap();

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
                    let avx2_v = loaded.dispatch_avx2(phase, idx, gq);
                    assert_eq!(ref_v, avx2_v, "avx2 mismatch cfg={cfg:?} step={step}");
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

        // Verify EndgameOrd16 (L1 + V2 W2=8/16 + Pairwise W2=8/16/32 + parity 1/2/3/4 buckets + custom ply ranges)
        for &(w2_dim, pairwise, n_bkt, phase_start, num_phases) in &[
            (
                0usize,
                false,
                1usize,
                OPN4_ORD16_PHASE_START,
                OPN4_ORD16_PHASES,
            ),
            (0, false, 3, 30, 18),
            (0, false, 4, 30, 24),
            (8, false, 1, OPN4_ORD16_PHASE_START, OPN4_ORD16_PHASES),
            (8, false, 2, OPN4_ORD16_PHASE_START, OPN4_ORD16_PHASES),
            (16, false, 2, OPN4_ORD16_PHASE_START, OPN4_ORD16_PHASES),
            (16, false, 1, 30, 20),
            (8, true, 1, 30, 20),
            (16, true, 1, 30, 20),
            (16, true, 4, 30, 24),
            (32, true, 1, 30, 20),
        ] {
            let mut rng = 0x16a0_beef_cafe_5678u64
                ^ ((w2_dim as u64) << 8)
                ^ (n_bkt as u64)
                ^ ((phase_start as u64) << 16)
                ^ (u64::from(pairwise) << 24);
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
            let hlen = opn4_ord16_head_len_ext(w2_dim, pairwise);
            let o_heads: Vec<Vec<f32>> = (0..num_phases)
                .map(|_| (0..hlen).map(|_| next_f() * 2.5).collect())
                .collect();
            let ord16 = EndgameOrd16::from_f32_range_ext(
                w2_dim,
                n_bkt,
                phase_start,
                pairwise,
                &o_emb,
                &o_heads,
            )
            .unwrap();
            let cfg = PureNnueConfig::new(64, 0, 12, false)
                .with_shared_skip(true)
                .with_parity_buckets(true);
            assert_eq!(cfg.bucket_of(0), 0);
            assert_eq!(cfg.bucket_of(1), 1);
            assert_eq!(cfg.bucket_of(10), 2);
            assert_eq!(cfg.bucket_of(11), 3);
            assert_eq!(cfg.bucket_of(58), 10);
            assert_eq!(cfg.bucket_of(59), 11);
            let emb = vec![0.0f32; cfg.n_buckets * OPN4_STATES * cfg.stride()];
            let heads: Vec<Vec<f32>> = (0..PHASE_COUNT)
                .map(|_| vec![0.0f32; cfg.head_len()])
                .collect();
            let mut net =
                PureNnueNetwork::from_f32(cfg, &emb, &heads, EndgameOrderingHead::default())
                    .unwrap();
            net.set_ord16(Some(ord16));
            let mut buf = Vec::new();
            net.write(&mut buf).unwrap();
            let loaded = PureNnueNetwork::read(&buf[4..]).unwrap();
            assert!(loaded.config().parity_buckets);
            let loaded_o16 = loaded.ord16().expect("ord16 round-trip missing");
            assert_eq!(loaded_o16.w2_dim(), w2_dim);
            assert_eq!(loaded_o16.pairwise(), pairwise);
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
                        "ord16(w2={w2_dim},pw={pairwise},bkt={n_bkt},ps={phase_start}) mismatch step={step} phase={phase}"
                    );
                    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
                    {
                        let avx2_v = loaded_o16.evaluate_avx2_only(phase, idx, gq);
                        assert_eq!(
                            s_v, avx2_v,
                            "ord16 avx2 mismatch w2={w2_dim} pw={pairwise} step={step}"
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
