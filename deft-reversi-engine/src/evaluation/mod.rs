//! 局面の静的評価（パターン評価関数・差分特徴更新 [`EvalState`]・補助ニューラルネット）を統合するモジュールです。
//!
//! 盤面を辺や角・斜めなどの「パターン（決まった位置のマス群）」に分解し、各マスを
//! 空き(0)・相手石(1)・自分石(2) の 3 値で表した 3 進数インデックスで重みテーブルを引きます。
//! さらに合法手数の差（モビリティ）と、必要に応じて小型ニューラルネットワークの出力を加算して、
//! 手番側から見た予想石差を算出します。

#[cfg(feature = "endgame-pattern-ordering")]
mod end_ordering;
pub mod globals11;
pub mod oriented;
mod pattern;
mod pen;
pub mod plan_a;
pub mod plan_b;
pub mod pure_nnue;
use crate::Board;
use pattern::definition::{
    FEATURE_COORD, N_PATTERNS, NN_OFFSETS, NN_PATTERN_MAP, NN_TABLE_SIZES, PATTERN_OFFSETS,
    PATTERN_TABLE_SIZES, SQUARE_TO_FEATURES, TOTAL_NN_WEIGHTS, TOTAL_PATTERN_WEIGHTS,
};
pub use pattern::definition::{NN_FEATURE_COUNT, NN_PATTERN_COUNT};
#[allow(unused_imports)]
pub use pen::{PEN_DIM, PEN_GLOBALS, PEN_HIDDEN, PEN_INPUTS, PenPhase, global_inputs};
use std::{
    io::{self, Read, Write},
    sync::Arc,
};

/// 評価に使う線形パターンの種類数（14 種類）です。
pub const PATTERN_COUNT: usize = N_PATTERNS;
/// ゲーム進行度を表すフェーズ数（60：空きマス 60..=1 に対応し、空き 0 マスもフェーズ 59 に丸めます）です。
pub const PHASE_COUNT: usize = 60;
/// 1 フェーズあたりのパターン重み数（全パターンテーブルを連結した合計要素数）です。
pub const PATTERN_WEIGHT_COUNT: usize = TOTAL_PATTERN_WEIGHTS;
/// NN 埋め込み表の総状態数（10 パターン連結）です。
pub const NN_WEIGHT_COUNT: usize = TOTAL_NN_WEIGHTS;
/// 1 フェーズあたりの着手可能数（モビリティ）重み数です（`64 + 自分の合法手数 - 相手の合法手数` で索引付けします）。
pub const MOBILITY_WEIGHT_COUNT: usize = 128;
/// 1 回の評価で参照する線形パターン特徴量の総数（14 パターン × 4 回転方向 = 56 個）です。
pub const FEATURE_COUNT: usize = PATTERN_COUNT * 4;

/// 1 回の評価で参照する線形特徴量（学習・チューニング用）です。
///
/// 補助ニューラルネットを持たないモデルでは、フェーズ `phase` の `bias + Σ patterns[i] + mobility[mobility]` を
/// 128 で割って四捨五入した値が [`PatternModel::evaluate`] の評価値になります（重みが 1/128 石単位で学習されているためです）。
/// 補助ニューラルネットを持つモデルでは、128 で割る前にその出力を加算します。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Features {
    /// 0..60 のフェーズ番号（`60 - 空きマス数`、満盤時は 59）です。
    pub phase: usize,
    /// このフェーズにおける `PATTERN_WEIGHT_COUNT` 個のパターン重み配列へのインデックス列です。
    pub patterns: [u32; FEATURE_COUNT],
    /// このフェーズにおける `MOBILITY_WEIGHT_COUNT` 個のモビリティ重み配列へのインデックスです。
    pub mobility: usize,
}
impl Features {
    /// 指定盤面から線形特徴量インデックスを抽出します。
    pub fn of(board: &Board) -> Self {
        // 学習トレーナーが全学習サンプルに対して高速に呼び出せるよう、
        // `EvalState::from_board` の `current` 側と同じ計算を相手視点なし・分岐なしで行います。
        let (player, opponent) = (board.player_bits(), board.opponent_bits());
        let mut patterns = [0; FEATURE_COUNT];
        let mut offset = 0;
        for (p, (pattern, size)) in FEATURE_COORD.iter().zip(PATTERN_TABLE_SIZES).enumerate() {
            for r in 0..4 {
                let mut index = 0u32;
                for &sq in &pattern.feature_coord[r][..pattern.n_squares as usize] {
                    let digit = 2 * (player >> sq & 1) + (opponent >> sq & 1);
                    index = index * 3 + digit as u32;
                }
                patterns[p * 4 + r] = offset as u32 + index;
            }
            offset += size;
        }
        Self {
            phase: phase_of(board),
            patterns,
            mobility: mobility_index(board.get_moves(), board),
        }
    }

    /// 14 種の線形パターン特徴量から、上位桁の除算により 10 種（40 特徴量）の NN 埋め込みインデックスを切り出します。
    #[inline]
    pub fn nn_patterns(&self) -> [u32; NN_FEATURE_COUNT] {
        let mut out = [0u32; NN_FEATURE_COUNT];
        for (k, &(lin_p, div, _)) in NN_PATTERN_MAP.iter().enumerate() {
            let lin_off = PATTERN_OFFSETS[lin_p] as u32;
            let nn_off = NN_OFFSETS[k] as u32;
            let div = u32::from(div);
            for r in 0..4 {
                let raw = self.patterns[lin_p * 4 + r] - lin_off;
                out[k * 4 + r] = nn_off + raw / div;
            }
        }
        out
    }
}

/// 空きマス数から 0..60 のフェーズインデックスを返します。
fn phase_of(board: &Board) -> usize {
    usize::from(60u8.saturating_sub(board.empty_count())).min(59)
}
/// 合法手数差から 0..128 のモビリティ重みインデックスを返します。
fn mobility_index(moves: u64, board: &Board) -> usize {
    64 + moves.count_ones() as usize - board.get_opponent_moves().count_ones() as usize
}

/// [`Features`] が索引付けする順で各パターンテーブルのサイズを返します。
#[cfg_attr(not(feature = "tuning"), allow(dead_code))]
pub fn pattern_table_sizes() -> [usize; PATTERN_COUNT] {
    PATTERN_TABLE_SIZES
}

/// NN 埋め込み表（10 パターン）の各テーブルサイズを返します。
#[cfg_attr(not(feature = "tuning"), allow(dead_code))]
pub fn nn_table_sizes() -> [usize; NN_PATTERN_COUNT] {
    NN_TABLE_SIZES
}

/// 各パターン重みインデックスに対して、左右反転（鏡像）盤面に対応する重みインデックスを返します。
///
/// 1 つのパターンの 4 回転は同じテーブルを共有するため、回転に対する対称性は構造上保証されます。
/// さらにすべての重みが自身の鏡像先重みと等しければ、左右反転に対する対称性も成り立ちます。
/// どの鏡像変換も自身の回転に一致しないパターン（長対角線など）は自分自身に写像されます。
#[cfg_attr(not(feature = "tuning"), allow(dead_code))]
pub fn mirror_weights() -> Vec<u32> {
    let mut mirror: Vec<u32> = (0..TOTAL_PATTERN_WEIGHTS as u32).collect();
    let flip = |c: u8| c / 8 * 8 + (7 - c % 8);
    let mut offset = 0;
    for (pattern, size) in FEATURE_COORD.iter().zip(PATTERN_TABLE_SIZES) {
        let n = usize::from(pattern.n_squares);
        let coords = |r: usize| &pattern.feature_coord[r][..n];
        // `to[i]` は、向き `k` のマス `i` が左右反転後に向き `r` のどの位置へ移るかを表します。
        // すなわち、向き `r` は向き `k` が読むマスの鏡像を読みます。
        let to = (0..4)
            .flat_map(|k| (0..4).map(move |r| (k, r)))
            .find_map(|(k, r)| {
                coords(k)
                    .iter()
                    .map(|&c| coords(r).iter().position(|&d| d == flip(c)))
                    .collect::<Option<Vec<usize>>>()
            });
        if let Some(to) = to {
            for state in 0..size {
                let mut image = 0;
                let mut rest = state;
                for i in (0..n).rev() {
                    image += rest % 3 * pattern::definition::POW3[n - 1 - to[i]];
                    rest /= 3;
                }
                mirror[offset + state] = (offset + image) as u32;
            }
        }
        offset += size;
    }
    mirror
}

/// 2 MiB 境界アラインメント＋Linux `MADV_HUGEPAGE` で確保した読み取り中心の連続配列です。
pub(super) struct HugeSlice<T: Copy> {
    ptr: std::ptr::NonNull<T>,
    len: usize,
    layout: std::alloc::Layout,
}

// SAFETY: `HugeSlice<T>` は不変参照共有のみ行い、`T: Copy + Send + Sync` の値を格納します。
unsafe impl<T: Copy + Send> Send for HugeSlice<T> {}
unsafe impl<T: Copy + Sync> Sync for HugeSlice<T> {}

impl<T: Copy> Default for HugeSlice<T> {
    fn default() -> Self {
        Self::empty()
    }
}

impl<T: Copy> std::ops::Deref for HugeSlice<T> {
    type Target = [T];
    #[inline(always)]
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: Copy> HugeSlice<T> {
    pub(super) fn empty() -> Self {
        Self {
            ptr: std::ptr::NonNull::dangling(),
            len: 0,
            layout: std::alloc::Layout::from_size_align(0, 1).unwrap(),
        }
    }

    pub(super) fn new_filled(len: usize, fill: T) -> Self {
        if len == 0 {
            return Self::empty();
        }
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .expect("HugeSlice size overflow")
            .max(1);
        const HUGE_PAGE: usize = 2 * 1024 * 1024;
        let use_huge =
            cfg!(target_arch = "x86_64") && cfg!(target_os = "linux") && bytes >= HUGE_PAGE;
        let alloc_bytes = if use_huge {
            (bytes + HUGE_PAGE - 1) & !(HUGE_PAGE - 1)
        } else {
            bytes
        };
        let align = if use_huge {
            HUGE_PAGE.max(std::mem::align_of::<T>())
        } else {
            64.max(std::mem::align_of::<T>())
        };
        let layout = std::alloc::Layout::from_size_align(alloc_bytes, align)
            .expect("valid HugeSlice layout");
        // SAFETY: `alloc_bytes > 0` です。直後に `0..len` を `fill` で初期化します。
        let raw = unsafe { std::alloc::alloc(layout) };
        let Some(ptr) = std::ptr::NonNull::new(raw.cast::<T>()) else {
            std::alloc::handle_alloc_error(layout);
        };
        #[cfg(target_os = "linux")]
        if use_huge {
            const MADV_HUGEPAGE: i32 = 14;
            unsafe extern "C" {
                fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: i32) -> i32;
            }
            // SAFETY: `ptr` は `alloc_bytes` バイトの有効な領域を指します。
            unsafe {
                let _ = madvise(ptr.as_ptr().cast(), alloc_bytes, MADV_HUGEPAGE);
            }
        }
        // SAFETY: `ptr` は `len` 個以上の `T` を格納できる有効な領域です。`MaybeUninit<T>` スライス経由で初期化します。
        unsafe {
            std::slice::from_raw_parts_mut(ptr.as_ptr().cast::<std::mem::MaybeUninit<T>>(), len)
                .fill(std::mem::MaybeUninit::new(fill));
        }
        Self { ptr, len, layout }
    }

    #[inline(always)]
    pub(super) fn as_slice(&self) -> &[T] {
        // SAFETY: `0..self.len` は初期化済みです（`len == 0` のときは `dangling` ポインタで長さ 0）。
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[inline(always)]
    pub(super) fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: `0..self.len` は初期化済みです（`len == 0` のときは `dangling` ポインタで長さ 0）。
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl<T: Copy> Drop for HugeSlice<T> {
    fn drop(&mut self) {
        if self.layout.size() > 0 {
            // SAFETY: `self.ptr` は `alloc(self.layout)` で確保された領域です。
            unsafe {
                std::alloc::dealloc(self.ptr.as_ptr().cast(), self.layout);
            }
        }
    }
}

struct PhaseMeta {
    mobility: [i16; 128],
    bias: i16,
}

struct FusedPen {
    tables: HugeSlice<pen::FusedWeight>,
    phases: Box<[pen::PenMeta]>,
}

/// 実行時に使う評価モデルです（パターン順の重みテーブルを持ち、4 回転方向で重みを共有します）。
#[derive(Clone)]
pub struct PatternModel {
    flat_weights: Arc<HugeSlice<i16>>,
    phase_meta: Arc<[PhaseMeta]>,
    /// True when any phase has a non-zero linear pattern/mobility weight or bias.
    has_linear: bool,
    /// 各フェーズの補助ニューラルネット（線形重みと埋め込みを同一キャッシュラインへ統合したスラブ）。
    pen: Option<Arc<FusedPen>>,
    oriented: Option<Arc<oriented::OrientedNetwork>>,
    plan_a: Option<Arc<plan_a::PlanANetwork>>,
    plan_b: Option<Arc<plan_b::PlanBNetwork>>,
    pure_nnue: Option<Arc<pure_nnue::PureNnueNetwork>>,
}
/// 1 フェーズ分の線形評価パラメータ（パターン重み・モビリティ重み・バイアス）です。
#[derive(Clone)]
pub struct PatternPhase {
    weights: Box<[i16]>,
    mobility: [i16; 128],
    bias: i16,
}
impl PatternPhase {
    /// パターン種別ごとの重み配列・モビリティ重み・バイアスから [`PatternPhase`] を構築します。
    pub fn new(
        patterns: Vec<Vec<i16>>,
        mobility: [i16; 128],
        bias: i16,
    ) -> Result<Self, &'static str> {
        if patterns.len() != PATTERN_COUNT
            || patterns
                .iter()
                .zip(PATTERN_TABLE_SIZES)
                .any(|(p, n)| p.len() != n)
        {
            return Err("invalid pattern table dimensions");
        }
        Ok(Self {
            weights: patterns.into_iter().flatten().collect(),
            mobility,
            bias,
        })
    }
    /// [`Features`] が索引付けするのと同じ連結済みフラット配列から [`PatternPhase`] を構築します。
    pub fn from_flat(
        patterns: Vec<i16>,
        mobility: [i16; 128],
        bias: i16,
    ) -> Result<Self, &'static str> {
        if patterns.len() != TOTAL_PATTERN_WEIGHTS {
            return Err("invalid pattern table dimensions");
        }
        Ok(Self {
            weights: patterns.into_boxed_slice(),
            mobility,
            bias,
        })
    }
}
impl PatternModel {
    #[inline(always)]
    pub(super) fn phase_weights(&self, phase: usize) -> &[i16] {
        let start = phase * TOTAL_PATTERN_WEIGHTS;
        &self.flat_weights.as_slice()[start..start + TOTAL_PATTERN_WEIGHTS]
    }

    #[cfg(feature = "endgame-pattern-ordering")]
    #[inline(always)]
    pub(super) fn phase_bias(&self, phase: usize) -> i16 {
        self.phase_meta[phase].bias
    }

    #[inline(always)]
    fn fused_slab(&self) -> Option<&[oriented::FusedM3State]> {
        if self.has_linear && self.flat_weights.is_empty() {
            self.oriented
                .as_deref()
                .and_then(oriented::OrientedNetwork::fused_slab)
        } else {
            None
        }
    }

    /// 60 フェーズ分の [`PatternPhase`] から [`PatternModel`] を構築します。
    pub fn new(phases: Vec<PatternPhase>) -> Result<Self, &'static str> {
        if phases.len() != PHASE_COUNT {
            return Err("model requires 60 phases");
        }
        let has_linear = phases.iter().any(|p| {
            p.bias != 0 || p.mobility.iter().any(|&x| x != 0) || p.weights.iter().any(|&x| x != 0)
        });
        let flat = if has_linear {
            let mut flat = HugeSlice::new_filled(PHASE_COUNT * TOTAL_PATTERN_WEIGHTS, 0i16);
            for (p, phase) in phases.iter().enumerate() {
                let start = p * TOTAL_PATTERN_WEIGHTS;
                flat.as_mut_slice()[start..start + TOTAL_PATTERN_WEIGHTS]
                    .copy_from_slice(&phase.weights);
            }
            flat
        } else {
            HugeSlice::empty()
        };
        let meta: Vec<PhaseMeta> = phases
            .into_iter()
            .map(|phase| PhaseMeta {
                mobility: phase.mobility,
                bias: phase.bias,
            })
            .collect();
        let flat = if has_linear {
            flat
        } else {
            HugeSlice::empty()
        };
        Ok(Self {
            flat_weights: Arc::new(flat),
            phase_meta: meta.into(),
            has_linear,
            pen: None,
            oriented: None,
            plan_a: None,
            plan_b: None,
            pure_nnue: None,
        })
    }
    /// 60 フェーズ分の補助ニューラルネットをモデルに付加します。
    pub fn with_pen(mut self, pen: Vec<PenPhase>) -> Result<Self, &'static str> {
        if pen.len() != PHASE_COUNT {
            return Err("PEN requires 60 phases");
        }
        if self.has_linear && self.flat_weights.is_empty() {
            let restored = self
                .oriented
                .as_deref()
                .and_then(oriented::OrientedNetwork::extract_linear_weights)
                .ok_or("missing linear weights for PEN")?;
            self.flat_weights = Arc::new(restored);
        }
        let mut tables = HugeSlice::new_filled(
            PHASE_COUNT * TOTAL_PATTERN_WEIGHTS,
            pen::FusedWeight {
                weight: 0,
                emb: [0; PEN_DIM],
            },
        );
        let mut metas = Vec::with_capacity(PHASE_COUNT);
        for (p, phase) in pen.into_iter().enumerate() {
            let (embeddings, meta) = phase.into_parts();
            let start = p * TOTAL_PATTERN_WEIGHTS;
            let dst = &mut tables.as_mut_slice()[start..start + TOTAL_PATTERN_WEIGHTS];
            if self.flat_weights.is_empty() {
                for (slot, &emb) in dst.iter_mut().zip(embeddings.iter()) {
                    *slot = pen::FusedWeight { weight: 0, emb };
                }
            } else {
                let linear = self.phase_weights(p);
                for ((slot, &w), &emb) in dst.iter_mut().zip(linear.iter()).zip(embeddings.iter()) {
                    *slot = pen::FusedWeight { weight: w, emb };
                }
            }
            metas.push(meta);
        }
        self.pen = Some(Arc::new(FusedPen {
            tables,
            phases: metas.into_boxed_slice(),
        }));
        self.oriented = None;
        Ok(self)
    }
    /// 全フェーズ共有の状態埋め込みと、60 個の方向共有ヘッドを付加します。
    pub fn with_oriented(
        mut self,
        mut network: oriented::OrientedNetwork,
    ) -> Result<Self, &'static str> {
        network.validate()?;
        network.ensure_packed();
        self.install_oriented(network);
        self.pen = None;
        Ok(self)
    }
    /// 線形重みありモデルでは 64B 融合スラブを構築し、元の重複テーブル（`flat_weights`・単独 `embeddings_i8`）を
    /// 即座に解放して常駐メモリ増大を防ぎます。既存の融合済みモデルへ別のネットワークを差し替える場合も
    /// 元の線形重みを引き継ぎます。
    fn install_oriented(&mut self, mut network: oriented::OrientedNetwork) {
        if self.has_linear {
            if !self.flat_weights.is_empty() {
                network.fuse_with_linear(oriented::LinearWeightSource::Flat(
                    self.flat_weights.as_slice(),
                ));
                self.flat_weights = Arc::new(HugeSlice::empty());
            } else if let Some(prev_slab) = self.fused_slab() {
                network.fuse_with_linear(oriented::LinearWeightSource::Slab(prev_slab));
            }
        }
        self.oriented = Some(Arc::new(network));
    }
    /// 補助ニューラルネットを保持しているかを返します。
    pub fn has_pen(&self) -> bool {
        self.pen.is_some()
            || self.oriented.is_some()
            || self.plan_a.is_some()
            || self.plan_b.is_some()
            || self.pure_nnue.is_some()
    }
    pub fn oriented(&self) -> Option<&oriented::OrientedNetwork> {
        self.oriented.as_deref()
    }
    pub fn plan_a(&self) -> Option<&plan_a::PlanANetwork> {
        self.plan_a.as_deref()
    }
    pub fn plan_b(&self) -> Option<&plan_b::PlanBNetwork> {
        self.plan_b.as_deref()
    }
    pub fn pure_nnue(&self) -> Option<&pure_nnue::PureNnueNetwork> {
        self.pure_nnue.as_deref()
    }
    /// Plan A Final (`OPA4`) 純 NNUE モデルを構築します（60 フェーズ線形表なし・コンパクト v6）。
    pub fn from_plan_a(
        mobility: &[[i16; 128]],
        bias: &[i16],
        network: plan_a::PlanANetwork,
    ) -> Result<Self, &'static str> {
        if mobility.len() != PHASE_COUNT || bias.len() != PHASE_COUNT {
            return Err("PlanA requires 60 phases");
        }
        let meta: Vec<PhaseMeta> = (0..PHASE_COUNT)
            .map(|p| PhaseMeta {
                mobility: mobility[p],
                bias: bias[p],
            })
            .collect();
        Ok(Self {
            flat_weights: Arc::new(HugeSlice::empty()),
            phase_meta: meta.into(),
            has_linear: false,
            pen: None,
            oriented: None,
            plan_a: Some(Arc::new(network)),
            plan_b: None,
            pure_nnue: None,
        })
    }
    /// Plan B Final (`OPB5`) 純 NNUE モデルを構築します（60 フェーズ線形表なし・コンパクト v6）。
    pub fn from_plan_b(
        mobility: &[[i16; 128]],
        bias: &[i16],
        network: plan_b::PlanBNetwork,
    ) -> Result<Self, &'static str> {
        if mobility.len() != PHASE_COUNT || bias.len() != PHASE_COUNT {
            return Err("PlanB requires 60 phases");
        }
        let meta: Vec<PhaseMeta> = (0..PHASE_COUNT)
            .map(|p| PhaseMeta {
                mobility: mobility[p],
                bias: bias[p],
            })
            .collect();
        Ok(Self {
            flat_weights: Arc::new(HugeSlice::empty()),
            phase_meta: meta.into(),
            has_linear: false,
            pen: None,
            oriented: None,
            plan_a: None,
            plan_b: Some(Arc::new(network)),
            pure_nnue: None,
        })
    }
    /// 基礎の純 NNUE (`OPN4`) モデルを構築します（60 フェーズ線形表なし・コンパクト v6）。
    pub fn from_pure_nnue(
        mobility: &[[i16; 128]],
        bias: &[i16],
        network: pure_nnue::PureNnueNetwork,
    ) -> Result<Self, &'static str> {
        if mobility.len() != PHASE_COUNT || bias.len() != PHASE_COUNT {
            return Err("PureNNUE requires 60 phases");
        }
        let meta: Vec<PhaseMeta> = (0..PHASE_COUNT)
            .map(|p| PhaseMeta {
                mobility: mobility[p],
                bias: bias[p],
            })
            .collect();
        Ok(Self {
            flat_weights: Arc::new(HugeSlice::empty()),
            phase_meta: meta.into(),
            has_linear: false,
            pen: None,
            oriented: None,
            plan_a: None,
            plan_b: None,
            pure_nnue: Some(Arc::new(network)),
        })
    }
    pub fn with_ordering_head(mut self, head: globals11::EndgameOrderingHead) -> Self {
        if let Some(pa) = &mut self.plan_a {
            Arc::make_mut(pa).set_ordering_head(head);
        } else if let Some(pb) = &mut self.plan_b {
            Arc::make_mut(pb).set_ordering_head(head);
        } else if let Some(pn) = &mut self.pure_nnue {
            Arc::make_mut(pn).set_ordering_head(head);
        }
        self
    }

    pub fn with_ord16(mut self, ord16: Option<pure_nnue::EndgameOrd16>) -> Self {
        if let Some(pn) = &mut self.pure_nnue {
            Arc::make_mut(pn).set_ord16(ord16);
        }
        self
    }
    /// 線形テーブル（パターン重み・モビリティ重み・バイアス）を学習用 `f32`（石差単位）へ復元します。
    #[cfg(feature = "tuning")]
    pub fn export_linear_f32(&self) -> (Vec<f32>, Vec<f32>, [f32; PHASE_COUNT]) {
        let inv = 1.0 / 128.0f32;
        let restored;
        let flat_slice: &[i16] = if self.flat_weights.is_empty() {
            restored = self
                .oriented
                .as_deref()
                .and_then(oriented::OrientedNetwork::extract_linear_weights);
            restored.as_ref().map_or(&[], HugeSlice::as_slice)
        } else {
            self.flat_weights.as_slice()
        };
        let lin_w: Vec<f32> = if flat_slice.is_empty() {
            vec![0.0f32; PHASE_COUNT * TOTAL_PATTERN_WEIGHTS]
        } else {
            flat_slice.iter().map(|&v| f32::from(v) * inv).collect()
        };
        let mut mob_w = Vec::with_capacity(PHASE_COUNT * MOBILITY_WEIGHT_COUNT);
        let mut bias_w = [0.0f32; PHASE_COUNT];
        for (p, meta) in self.phase_meta.iter().enumerate() {
            for &v in &meta.mobility {
                mob_w.push(f32::from(v) * inv);
            }
            bias_w[p] = f32::from(meta.bias) * inv;
        }
        (lin_w, mob_w, bias_w)
    }
    /// 全重みが 0 のダミーモデルを返します（ルール検証や探索テスト用であり、学習済み AI ではありません）。
    pub fn zero() -> Self {
        let meta: Vec<PhaseMeta> = (0..PHASE_COUNT)
            .map(|_| PhaseMeta {
                mobility: [0; 128],
                bias: 0,
            })
            .collect();
        Self {
            flat_weights: Arc::new(HugeSlice::empty()),
            phase_meta: meta.into(),
            has_linear: false,
            pen: None,
            oriented: None,
            plan_a: None,
            plan_b: None,
            pure_nnue: None,
        }
    }
    /// 手番側から見た `board` の静的評価値（石差単位、-64..=64）を返します。
    /// 終局局面でも通常と同じ評価式を適用します（探索の末端では終局スコアを別途使います）。
    pub fn evaluate(&self, board: &Board) -> i32 {
        if self.plan_b.is_some() {
            let (raw, _) = self.evaluate_raw_indices_and_moves(board, &[0u16; LANES], true);
            return ((raw + raw.signum() * 64) / 128).clamp(-64, 64);
        }
        self.evaluate_state(board, &EvalState::from_board(*board))
    }
    /// 丸め前の静的評価値（1/128 石精度の `f32`、`-64.0..=64.0`）を返します（蒸留・解析用）。
    pub fn evaluate_f32(&self, board: &Board) -> f32 {
        let (raw, _) = if self.plan_b.is_some() {
            self.evaluate_raw_indices_and_moves(board, &[0u16; LANES], true)
        } else {
            self.evaluate_raw(board, &EvalState::from_board(*board), true)
        };
        (raw.clamp(-64 * 128, 64 * 128) as f32) / 128.0
    }
    /// 親の `swapped` 配列から着手後の子局面の手番側視点インデックスを計算します。
    #[inline(always)]
    pub(crate) fn evaluate_raw_from_swapped(
        &self,
        parent_swapped: &[u16; LANES],
        child: &Board,
        bit: u64,
        flips: u64,
        use_pen: bool,
    ) -> (i32, u64) {
        if self.plan_b.is_some() {
            self.evaluate_raw_indices_and_moves(child, &[0u16; LANES], use_pen)
        } else {
            let indices = EvalState::played_current_from_swapped(parent_swapped, bit, flips);
            self.evaluate_raw_indices_and_moves(child, &indices, use_pen)
        }
    }
    /// 親の `EvalState` から着手後の子局面を 1/128 石単位で評価します（Plan B では `played_current` を省略します）。
    #[inline(always)]
    pub(crate) fn evaluate_raw_child(
        &self,
        parent: &EvalState,
        child: &Board,
        bit: u64,
        flips: u64,
        use_pen: bool,
    ) -> (i32, u64) {
        if self.plan_b.is_some() {
            self.evaluate_raw_indices_and_moves(child, &[0u16; LANES], use_pen)
        } else {
            let indices = parent.played_current(bit, flips);
            self.evaluate_raw_indices_and_moves(child, &indices, use_pen)
        }
    }
    #[cfg(test)]
    pub(crate) fn nonzero_for_tests() -> Self {
        let phases = (0..PHASE_COUNT)
            .map(|phase| {
                let mut weights = vec![0i16; TOTAL_PATTERN_WEIGHTS].into_boxed_slice();
                for (i, weight) in weights.iter_mut().enumerate() {
                    *weight = ((i * 37 + phase * 19) % 257) as i16 - 128;
                }
                let mut mobility = [0i16; 128];
                for (i, weight) in mobility.iter_mut().enumerate() {
                    *weight = (i as i16 - 64) * 3;
                }
                PatternPhase {
                    weights,
                    mobility,
                    bias: phase as i16 - 30,
                }
            })
            .collect();
        Self::new(phases).unwrap()
    }
    pub(crate) fn evaluate_state(&self, board: &Board, state: &EvalState) -> i32 {
        let (raw, _) = self.evaluate_raw(board, state, true);
        ((raw + raw.signum() * 64) / 128).clamp(-64, 64)
    }
    /// 片側視点インデックスのみを用いて丸める前の評価値（1/128 石単位）と合法手マスクを返します。
    #[inline(always)]
    pub(crate) fn evaluate_raw_indices_and_moves(
        &self,
        board: &Board,
        indices: &[u16; LANES],
        use_pen: bool,
    ) -> (i32, u64) {
        let moves = board.get_moves();
        let raw = self.evaluate_raw_indices_with_moves(board, indices, moves, use_pen);
        (raw, moves)
    }
    /// 計算済みの合法手マスク `moves` を再利用して丸める前の評価値（1/128 石単位）を返します。
    #[inline(always)]
    pub(crate) fn evaluate_raw_indices_with_moves(
        &self,
        board: &Board,
        indices: &[u16; LANES],
        moves: u64,
        use_pen: bool,
    ) -> i32 {
        self.evaluate_raw_indices_inner(board, indices, moves, use_pen)
            .clamp(-64 * 128, 64 * 128)
    }
    #[inline(always)]
    fn evaluate_raw(&self, board: &Board, state: &EvalState, use_pen: bool) -> (i32, u64) {
        let moves = board.get_moves();
        (
            self.evaluate_raw_indices_inner(board, &state.current, moves, use_pen),
            moves,
        )
    }
    #[inline(always)]
    pub(crate) fn has_ord16(&self) -> bool {
        self.pure_nnue
            .as_deref()
            .is_some_and(|n| n.ord16().is_some())
    }

    #[inline(always)]
    fn evaluate_raw_indices_inner(
        &self,
        board: &Board,
        indices: &[u16; LANES],
        moves: u64,
        use_pen: bool,
    ) -> i32 {
        let phase = phase_of(board);
        let opponent_moves = board.get_opponent_moves();
        let my_m = moves.count_ones();
        let opp_m = opponent_moves.count_ones();
        let meta = &self.phase_meta[phase];
        let mob_idx = 64 + my_m as usize - opp_m as usize;
        if let Some(net) = &self.pure_nnue {
            // SAFETY: 合法手数は最大 33 のため `mob_idx` は常に `0..128` に収まります。
            let base =
                i32::from(meta.bias) + i32::from(unsafe { *meta.mobility.get_unchecked(mob_idx) });
            let idx: &[u16; FEATURE_COUNT] = indices[..FEATURE_COUNT].try_into().unwrap();
            return base
                + if use_pen {
                    net.evaluate(phase, board, idx, my_m, opp_m)
                } else {
                    net.evaluate_ordering(phase, board, idx, my_m, opp_m)
                };
        }
        if let Some(net) = &self.plan_a {
            // SAFETY: 合法手数は最大 33 のため `mob_idx` は常に `0..128` に収まります。
            let base =
                i32::from(meta.bias) + i32::from(unsafe { *meta.mobility.get_unchecked(mob_idx) });
            let idx: &[u16; FEATURE_COUNT] = indices[..FEATURE_COUNT].try_into().unwrap();
            return base
                + if use_pen {
                    net.evaluate(phase, board, idx, my_m, opp_m)
                } else {
                    net.evaluate_ordering(phase, board, idx, my_m, opp_m)
                };
        }
        if let Some(net) = &self.plan_b {
            // SAFETY: 合法手数は最大 33 のため `mob_idx` は常に `0..128` に収まります。
            let base =
                i32::from(meta.bias) + i32::from(unsafe { *meta.mobility.get_unchecked(mob_idx) });
            return base
                + if use_pen {
                    net.evaluate(phase, board, my_m, opp_m)
                } else {
                    net.evaluate_ordering(phase, board, my_m, opp_m)
                };
        }
        // SAFETY: 合法手数は最大 33 のため `mob_idx` は常に `0..128` に収まります。
        let mut raw = if self.has_linear {
            i32::from(meta.bias) + i32::from(unsafe { *meta.mobility.get_unchecked(mob_idx) })
        } else {
            0
        };
        if use_pen
            && self.has_linear
            && self.pen.is_none()
            && let Some(network) = &self.oriented
        {
            let globals = pen::global_inputs_with_moves(board, my_m, opp_m);
            if let Some(slab) = self.fused_slab() {
                raw +=
                    network.evaluate_m3_fused_slab(phase, slab, &indices[..FEATURE_COUNT], globals);
            } else {
                raw += network.evaluate_m3_fused_linear(
                    phase,
                    self.phase_weights(phase),
                    &indices[..FEATURE_COUNT],
                    globals,
                );
            }
            return raw;
        }
        if use_pen && let Some(pen) = &self.pen {
            let start = phase * TOTAL_PATTERN_WEIGHTS;
            let table = &pen.tables.as_slice()[start..start + TOTAL_PATTERN_WEIGHTS];
            let (linear, pen_out) =
                pen.phases[phase].evaluate_fused(table, board, indices, my_m, opp_m);
            raw += linear + pen_out;
            return raw;
        }
        if self.has_linear {
            if let (Some(slab), Some(network)) = (self.fused_slab(), &self.oriented) {
                raw += network.sum_linear_from_slab(phase, slab, &indices[..FEATURE_COUNT]);
            } else {
                let weights = self.phase_weights(phase);
                for (p, &offset) in PATTERN_OFFSETS.iter().enumerate() {
                    let base = p * 4;
                    debug_assert!(
                        (0..4).all(|r| usize::from(indices[base + r]) < PATTERN_TABLE_SIZES[p]),
                        "EvalState pattern index out of bounds at pattern {p}"
                    );
                    // SAFETY: `indices[p * 4 + r] < PATTERN_TABLE_SIZES[p]` かつ `weights.len() == TOTAL_PATTERN_WEIGHTS` です。
                    unsafe {
                        let i0 = offset + usize::from(*indices.get_unchecked(base));
                        let i1 = offset + usize::from(*indices.get_unchecked(base + 1));
                        let i2 = offset + usize::from(*indices.get_unchecked(base + 2));
                        let i3 = offset + usize::from(*indices.get_unchecked(base + 3));
                        raw += i32::from(*weights.get_unchecked(i0))
                            + i32::from(*weights.get_unchecked(i1))
                            + i32::from(*weights.get_unchecked(i2))
                            + i32::from(*weights.get_unchecked(i3));
                    }
                }
            }
        }
        if use_pen && let Some(network) = &self.oriented {
            let globals = pen::global_inputs_with_moves(board, my_m, opp_m);
            raw += network.evaluate_m3(phase, &indices[..FEATURE_COUNT], globals);
        }
        raw
    }
    /// この評価重みが対応する DPR2 バージョンを返します。
    /// 方向共有ネットワーク（`OPN1`）を持つ場合は 5、石数入力を読むネットワーク（`PEN2`）を持つ場合は 4、それ以外のネットワーク（`PEN1`）を持つ場合は 3、
    /// ネットワークを持たない場合は 1 です。[`Model::write_to`](crate::Model::write_to) で較正データを末尾に書くと
    /// バージョン 1 はバージョン 2 になります。
    pub(crate) fn version(&self) -> u32 {
        if self.pure_nnue.is_some() || self.plan_a.is_some() || self.plan_b.is_some() {
            return 6;
        }
        if self.oriented.is_some() {
            return 5;
        }
        match &self.pen {
            Some(pen) if pen.phases.iter().any(pen::PenMeta::needs_pen2) => 4,
            Some(_) => 3,
            None => 1,
        }
    }
    /// 較正データを除いた評価モデル全体を書き出します（補助ニューラルネットを持つ場合は DPR2 バージョン 6・5・4・3、なければバージョン 1）。
    /// 較正データも含めた書き出しは [`Model::write_to`](crate::Model::write_to) を使用してください（レイアウトは `model.rs` 参照）。
    pub fn write_to(&self, mut out: impl Write) -> io::Result<()> {
        let version = self.version();
        if version == 6 {
            out.write_all(b"DPR2")?;
            out.write_all(&version.to_le_bytes())?;
            self.write_phase_meta_only(&mut out)?;
            self.write_pen(&mut out)
        } else if version >= 3 {
            out.write_all(b"DPR2")?;
            out.write_all(&version.to_le_bytes())?;
            self.write_phases(&mut out)?;
            self.write_pen(&mut out)
        } else {
            out.write_all(b"DPR2\x01\x00\x00\x00")?;
            self.write_phases(&mut out)
        }
    }
    /// DPR2 バージョン 1 を読み込みます。全バージョンを読み込むには [`Model::from_file`](crate::Model::from_file) を使ってください。
    pub fn read_from(mut input: impl Read) -> io::Result<Self> {
        let mut magic = [0; 8];
        input.read_exact(&mut magic)?;
        if &magic != b"DPR2\x01\x00\x00\x00" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unsupported pattern model/schema",
            ));
        }
        let model = Self::read_phases(&mut input)?;
        let mut extra = [0];
        if input.read(&mut extra)? != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "trailing model data",
            ));
        }
        Ok(model)
    }
    /// 60 フェーズ分の重み（リトルエンディアン `i16` のパターンテーブル、モビリティ、バイアス）を書き出します。
    pub(crate) fn write_phases(&self, mut out: impl Write) -> io::Result<()> {
        let mut bytes = Vec::with_capacity((TOTAL_PATTERN_WEIGHTS + 129) * 2);
        for p in 0..PHASE_COUNT {
            bytes.clear();
            let meta = &self.phase_meta[p];
            if let Some(slab) = self.fused_slab() {
                let bucket = p / 10;
                let sub = p - bucket * 10;
                let bucket_slab = &slab[bucket * NN_WEIGHT_COUNT..][..NN_WEIGHT_COUNT];
                for s in bucket_slab {
                    bytes.extend_from_slice(&s.linear[sub].to_le_bytes());
                }
            } else if self.flat_weights.is_empty() {
                bytes.resize(TOTAL_PATTERN_WEIGHTS * 2, 0);
            } else {
                for &value in self.phase_weights(p) {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
            }
            for &value in meta.mobility.iter().chain(std::iter::once(&meta.bias)) {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            out.write_all(&bytes)?;
        }
        Ok(())
    }
    /// DPR2 v6 用: 60 フェーズ分のモビリティ（128）とバイアス（1）だけを書き出します（15.5 KiB）。
    pub(crate) fn write_phase_meta_only(&self, mut out: impl Write) -> io::Result<()> {
        let mut bytes = Vec::with_capacity(129 * 2);
        for p in 0..PHASE_COUNT {
            bytes.clear();
            let meta = &self.phase_meta[p];
            for &value in meta.mobility.iter().chain(std::iter::once(&meta.bias)) {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            out.write_all(&bytes)?;
        }
        Ok(())
    }
    /// DPR2 v6 用: 60 フェーズ分のモビリティ（128）とバイアス（1）だけを読み込みます。
    pub(crate) fn read_phase_meta_only(mut input: impl Read) -> io::Result<Self> {
        let mut meta = Vec::with_capacity(PHASE_COUNT);
        let mut bytes = [0u8; 129 * 2];
        for _ in 0..PHASE_COUNT {
            input.read_exact(&mut bytes)?;
            let mut values = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| i16::from_le_bytes([b[0], b[1]]));
            let mobility = std::array::from_fn(|_| values.next().unwrap());
            let bias = values.next().unwrap();
            meta.push(PhaseMeta { mobility, bias });
        }
        Ok(Self {
            flat_weights: Arc::new(HugeSlice::empty()),
            phase_meta: meta.into(),
            has_linear: false,
            pen: None,
            oriented: None,
            plan_a: None,
            plan_b: None,
            pure_nnue: None,
        })
    }
    /// ネットワーク形式のタグ（バージョン 3 では `PEN1`、バージョン 4 では `PEN2`、5 では `OPN1`、6 では `OPN4`/`OPA4`/`OPB5`）とネットワークを書き出します。
    pub(crate) fn write_pen(&self, mut out: impl Write) -> io::Result<()> {
        if let Some(net) = &self.pure_nnue {
            return net.write(&mut out);
        }
        if let Some(net) = &self.plan_a {
            return net.write(&mut out);
        }
        if let Some(net) = &self.plan_b {
            return net.write(&mut out);
        }
        if let Some(network) = &self.oriented {
            return network.write(&mut out);
        }
        let (tag, inputs) = if self.version() == 4 {
            (b"PEN2", PEN_INPUTS)
        } else {
            (b"PEN1", pen::PEN1_INPUTS)
        };
        out.write_all(tag)?;
        if let Some(pen) = &self.pen {
            for (p, phase) in pen.phases.iter().enumerate() {
                let start = p * TOTAL_PATTERN_WEIGHTS;
                let table = &pen.tables.as_slice()[start..start + TOTAL_PATTERN_WEIGHTS];
                phase.write(table, &mut out, inputs)?;
            }
        }
        Ok(())
    }
    /// タグに続く 60 フェーズ分のネットワークを読み込みます（DPR2 v3: `PEN1`, v4: `PEN2`, v5: `OPN2/OPN3`, v6: `OPA4/OPB5`）。
    pub(crate) fn read_pen(mut self, mut input: impl Read, version: u32) -> io::Result<Self> {
        if version == 6 {
            let mut tag = [0u8; 4];
            input.read_exact(&mut tag)?;
            if &tag == pure_nnue::OPN4_TAG {
                self.pure_nnue = Some(Arc::new(pure_nnue::PureNnueNetwork::read(&mut input)?));
                return Ok(self);
            }
            if &tag == plan_a::PA_TAG {
                self.plan_a = Some(Arc::new(plan_a::PlanANetwork::read(&mut input)?));
                return Ok(self);
            }
            if &tag == plan_b::PB_TAG {
                self.plan_b = Some(Arc::new(plan_b::PlanBNetwork::read(&mut input)?));
                return Ok(self);
            }
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unsupported DPR2 v6 neural network tag (expected OPN4, OPA4, or OPB5)",
            ));
        }
        if version == 5 {
            let network = oriented::OrientedNetwork::read(&mut input)?;
            self.install_oriented(network);
            return Ok(self);
        }
        let (expected, inputs) = if version == 4 {
            (b"PEN2", PEN_INPUTS)
        } else {
            (b"PEN1", pen::PEN1_INPUTS)
        };
        let mut tag = [0; 4];
        input.read_exact(&mut tag)?;
        if &tag != expected {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "missing pattern embedding network",
            ));
        }
        let mut tables = HugeSlice::new_filled(
            PHASE_COUNT * TOTAL_PATTERN_WEIGHTS,
            pen::FusedWeight {
                weight: 0,
                emb: [0; PEN_DIM],
            },
        );
        let mut metas = Vec::with_capacity(PHASE_COUNT);
        let zero_linear = if self.flat_weights.is_empty() {
            vec![0i16; TOTAL_PATTERN_WEIGHTS]
        } else {
            Vec::new()
        };
        for p in 0..PHASE_COUNT {
            let start = p * TOTAL_PATTERN_WEIGHTS;
            let linear = if self.flat_weights.is_empty() {
                &zero_linear[..]
            } else {
                self.phase_weights(p)
            };
            let dst = &mut tables.as_mut_slice()[start..start + TOTAL_PATTERN_WEIGHTS];
            metas.push(pen::PenMeta::read_into(&mut input, inputs, linear, dst)?);
        }
        self.pen = Some(Arc::new(FusedPen {
            tables,
            phases: metas.into_boxed_slice(),
        }));
        Ok(self)
    }
    pub(crate) fn read_phases(mut input: impl Read) -> io::Result<Self> {
        let mut flat = HugeSlice::new_filled(PHASE_COUNT * TOTAL_PATTERN_WEIGHTS, 0i16);
        let mut meta = Vec::with_capacity(PHASE_COUNT);
        let mut bytes = vec![0; (TOTAL_PATTERN_WEIGHTS + 129) * 2];
        let mut has_linear = false;
        for p in 0..PHASE_COUNT {
            input.read_exact(&mut bytes)?;
            let mut values = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| i16::from_le_bytes([b[0], b[1]]));
            let start = p * TOTAL_PATTERN_WEIGHTS;
            for dst in &mut flat.as_mut_slice()[start..start + TOTAL_PATTERN_WEIGHTS] {
                let v = values.next().unwrap();
                if v != 0 {
                    has_linear = true;
                }
                *dst = v;
            }
            let mobility = std::array::from_fn(|_| values.next().unwrap());
            let bias = values.next().unwrap();
            if bias != 0 || mobility.iter().any(|&x| x != 0) {
                has_linear = true;
            }
            meta.push(PhaseMeta { mobility, bias });
        }
        let flat = if has_linear {
            flat
        } else {
            HugeSlice::empty()
        };
        Ok(Self {
            flat_weights: Arc::new(flat),
            phase_meta: meta.into(),
            has_linear,
            pen: None,
            oriented: None,
            plan_a: None,
            plan_b: None,
            pure_nnue: None,
        })
    }
}

/// ベクトル加算で一括差分更新できるよう、56 レーンを 64 に切り上げたレーン数です。
const LANES: usize = 64;

#[repr(align(32))]
struct Align32<T>(T);

/// `SQUARE_DELTA.0[sq][f]` はマス `sq` が特徴量 `f` に持つ 3 進重みです（無関係な場合は 0）。
static SQUARE_DELTA: Align32<[[u16; LANES]; 64]> = Align32({
    let mut table = [[0u16; LANES]; 64];
    let mut sq = 0;
    while sq < 64 {
        let features = &SQUARE_TO_FEATURES[sq];
        let mut i = 0;
        while i < features.len as usize {
            let feature = features.features[i];
            table[sq][feature.feature_idx as usize] = feature.base3_weight;
            i += 1;
        }
        sq += 1;
    }
    table
});

/// 差分評価用の 3 進パターンインデックスを保持する状態です。
///
/// 1 手進めるたびに 56 個の特徴量を盤面全体から計算し直すと重いため、変化したマス分だけ加減算します。
/// さらに手番側視点（`current`）と相手側視点（`swapped`）の両方をあらかじめ保持しておくことで、
/// 手番交代時に 3 進数の各桁（1 ↔ 2）を反転させる手間をなくしています。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(align(32))]
pub(crate) struct EvalState {
    current: [u16; LANES],
    swapped: [u16; LANES],
}
impl EvalState {
    /// 盤面全体から 44 特徴量（両視点分）の 3 進インデックスを初期化します。
    pub(crate) fn from_board(board: Board) -> Self {
        let mut state = Self {
            current: [0; LANES],
            swapped: [0; LANES],
        };
        for (p, pattern) in FEATURE_COORD.iter().enumerate() {
            for r in 0..4 {
                for &sq in &pattern.feature_coord[r][..pattern.n_squares as usize] {
                    let bit = 1u64 << sq;
                    let digit = if board.player_bits() & bit != 0 {
                        2
                    } else if board.opponent_bits() & bit != 0 {
                        1
                    } else {
                        0
                    };
                    state.current[p * 4 + r] = state.current[p * 4 + r] * 3 + digit;
                    state.swapped[p * 4 + r] =
                        state.swapped[p * 4 + r] * 3 + if digit == 0 { 0 } else { 3 - digit };
                }
            }
        }
        state
    }
    /// パス時に手番側と相手側の視点を入れ替えます。
    pub(crate) fn passed(&self) -> Self {
        Self {
            current: self.swapped,
            swapped: self.current,
        }
    }
    /// 現在の手番側視点のパターンインデックス配列を返します。
    #[inline(always)]
    pub(crate) fn current_indices(&self) -> &[u16; LANES] {
        &self.current
    }
    /// 着手（`bit` に石を置き、`flips` を裏返す）後の子局面について、手番側視点（`current`）のみを計算します。
    /// 1 手先の静的評価だけを行うムーブオーダリングで、相手視点（`swapped`）の更新とコピーを省きます。
    #[inline]
    pub(crate) fn played_current(&self, bit: u64, flips: u64) -> [u16; LANES] {
        Self::played_current_from_swapped(&self.swapped, bit, flips)
    }

    /// 相手視点インデックス配列 `swapped` から着手後の子局面の手番側視点（`current`）を計算します。
    #[inline]
    pub(crate) fn played_current_from_swapped(
        swapped: &[u16; LANES],
        bit: u64,
        mut flips: u64,
    ) -> [u16; LANES] {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            use std::arch::x86_64::*;
            const {
                assert!(LANES == 64);
            }
            // SAFETY: `swapped` と `SQUARE_DELTA` は 64 × u16 = 128 バイト = 4 × 32 バイトです。
            unsafe {
                let sw = swapped.as_ptr() as *const __m256i;
                let pl = SQUARE_DELTA
                    .0
                    .get_unchecked(bit.trailing_zeros() as usize)
                    .as_ptr() as *const __m256i;
                let mut c0 = _mm256_add_epi16(_mm256_loadu_si256(sw), _mm256_load_si256(pl));
                let mut c1 =
                    _mm256_add_epi16(_mm256_loadu_si256(sw.add(1)), _mm256_load_si256(pl.add(1)));
                let mut c2 =
                    _mm256_add_epi16(_mm256_loadu_si256(sw.add(2)), _mm256_load_si256(pl.add(2)));
                let mut c3 =
                    _mm256_add_epi16(_mm256_loadu_si256(sw.add(3)), _mm256_load_si256(pl.add(3)));
                while flips != 0 {
                    let sq = flips.trailing_zeros() as usize;
                    flips &= flips - 1;
                    let d = SQUARE_DELTA.0.get_unchecked(sq).as_ptr() as *const __m256i;
                    c0 = _mm256_sub_epi16(c0, _mm256_load_si256(d));
                    c1 = _mm256_sub_epi16(c1, _mm256_load_si256(d.add(1)));
                    c2 = _mm256_sub_epi16(c2, _mm256_load_si256(d.add(2)));
                    c3 = _mm256_sub_epi16(c3, _mm256_load_si256(d.add(3)));
                }
                let mut out = std::mem::MaybeUninit::<[u16; LANES]>::uninit();
                let dst = out.as_mut_ptr() as *mut __m256i;
                _mm256_storeu_si256(dst, c0);
                _mm256_storeu_si256(dst.add(1), c1);
                _mm256_storeu_si256(dst.add(2), c2);
                _mm256_storeu_si256(dst.add(3), c3);
                out.assume_init()
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            let mut indices = *swapped;
            for (index, d) in indices
                .iter_mut()
                .zip(&SQUARE_DELTA.0[bit.trailing_zeros() as usize])
            {
                *index = index.wrapping_add(*d);
            }
            while flips != 0 {
                let delta = &SQUARE_DELTA.0[flips.trailing_zeros() as usize];
                flips &= flips - 1;
                for (index, d) in indices.iter_mut().zip(delta) {
                    *index = index.wrapping_sub(*d);
                }
            }
            indices
        }
    }

    /// 着手（`bit` に石を置き、`flips` を裏返す）後の子局面について、相手視点（`swapped`）のみを計算します。
    /// 1 手先オーダリング（`evaluate_depth1_raw`）が孫局面を `played_current_from_swapped` で評価する際、
    /// 不要な `current` 側の計算と 128 バイト書き込みを省きます。
    #[inline]
    pub(crate) fn played_swapped(&self, bit: u64, mut flips: u64) -> [u16; LANES] {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            use std::arch::x86_64::*;
            const {
                assert!(LANES == 64);
            }
            // SAFETY: `EvalState` と `SQUARE_DELTA` は 32 バイト境界へアラインされており、64 × u16 = 4 × __m256i です。
            unsafe {
                let pl = SQUARE_DELTA
                    .0
                    .get_unchecked(bit.trailing_zeros() as usize)
                    .as_ptr() as *const __m256i;
                let cur = self.current.as_ptr() as *const __m256i;
                let p0 = _mm256_load_si256(pl);
                let p1 = _mm256_load_si256(pl.add(1));
                let p2 = _mm256_load_si256(pl.add(2));
                let p3 = _mm256_load_si256(pl.add(3));
                let mut s0 = _mm256_add_epi16(_mm256_load_si256(cur), _mm256_add_epi16(p0, p0));
                let mut s1 =
                    _mm256_add_epi16(_mm256_load_si256(cur.add(1)), _mm256_add_epi16(p1, p1));
                let mut s2 =
                    _mm256_add_epi16(_mm256_load_si256(cur.add(2)), _mm256_add_epi16(p2, p2));
                let mut s3 =
                    _mm256_add_epi16(_mm256_load_si256(cur.add(3)), _mm256_add_epi16(p3, p3));
                while flips != 0 {
                    let sq = flips.trailing_zeros() as usize;
                    flips &= flips - 1;
                    let d = SQUARE_DELTA.0.get_unchecked(sq).as_ptr() as *const __m256i;
                    s0 = _mm256_add_epi16(s0, _mm256_load_si256(d));
                    s1 = _mm256_add_epi16(s1, _mm256_load_si256(d.add(1)));
                    s2 = _mm256_add_epi16(s2, _mm256_load_si256(d.add(2)));
                    s3 = _mm256_add_epi16(s3, _mm256_load_si256(d.add(3)));
                }
                let mut out = std::mem::MaybeUninit::<[u16; LANES]>::uninit();
                let dst = out.as_mut_ptr() as *mut __m256i;
                _mm256_storeu_si256(dst, s0);
                _mm256_storeu_si256(dst.add(1), s1);
                _mm256_storeu_si256(dst.add(2), s2);
                _mm256_storeu_si256(dst.add(3), s3);
                out.assume_init()
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            let mut indices = self.current;
            for (index, d) in indices
                .iter_mut()
                .zip(&SQUARE_DELTA.0[bit.trailing_zeros() as usize])
            {
                *index = index.wrapping_add(d.wrapping_mul(2));
            }
            while flips != 0 {
                let delta = &SQUARE_DELTA.0[flips.trailing_zeros() as usize];
                flips &= flips - 1;
                for (index, d) in indices.iter_mut().zip(delta) {
                    *index = index.wrapping_add(*d);
                }
            }
            indices
        }
    }
    /// 着手（`bit` に石を置き、`flips` を裏返す）後の差分インデックスを計算します。
    ///
    /// 着手マスは手番側で 0→2（相手視点で 0→1）、裏返ったマスは手番側で 1→2（相手視点で 2→1）へ
    /// 変化するため、それに対応する 3 進重みを加減算したうえで両視点を入れ替えます。
    #[inline]
    pub(crate) fn played(&self, bit: u64, mut flips: u64) -> Self {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            use std::arch::x86_64::*;
            const {
                assert!(LANES == 64);
            }
            // SAFETY: `EvalState` と `SQUARE_DELTA` は 32 バイト境界へアラインされており、64 × u16 = 4 × __m256i です。
            unsafe {
                let mut f0 = _mm256_setzero_si256();
                let mut f1 = _mm256_setzero_si256();
                let mut f2 = _mm256_setzero_si256();
                let mut f3 = _mm256_setzero_si256();
                while flips != 0 {
                    let sq = flips.trailing_zeros() as usize;
                    flips &= flips - 1;
                    let d = SQUARE_DELTA.0.get_unchecked(sq).as_ptr() as *const __m256i;
                    f0 = _mm256_add_epi16(f0, _mm256_load_si256(d));
                    f1 = _mm256_add_epi16(f1, _mm256_load_si256(d.add(1)));
                    f2 = _mm256_add_epi16(f2, _mm256_load_si256(d.add(2)));
                    f3 = _mm256_add_epi16(f3, _mm256_load_si256(d.add(3)));
                }
                let pl = SQUARE_DELTA
                    .0
                    .get_unchecked(bit.trailing_zeros() as usize)
                    .as_ptr() as *const __m256i;
                let p0 = _mm256_load_si256(pl);
                let p1 = _mm256_load_si256(pl.add(1));
                let p2 = _mm256_load_si256(pl.add(2));
                let p3 = _mm256_load_si256(pl.add(3));

                let cur = self.current.as_ptr() as *const __m256i;
                let sw = self.swapped.as_ptr() as *const __m256i;

                let nc0 = _mm256_sub_epi16(_mm256_add_epi16(_mm256_load_si256(sw), p0), f0);
                let nc1 = _mm256_sub_epi16(_mm256_add_epi16(_mm256_load_si256(sw.add(1)), p1), f1);
                let nc2 = _mm256_sub_epi16(_mm256_add_epi16(_mm256_load_si256(sw.add(2)), p2), f2);
                let nc3 = _mm256_sub_epi16(_mm256_add_epi16(_mm256_load_si256(sw.add(3)), p3), f3);

                let ns0 = _mm256_add_epi16(
                    _mm256_add_epi16(_mm256_load_si256(cur), _mm256_add_epi16(p0, p0)),
                    f0,
                );
                let ns1 = _mm256_add_epi16(
                    _mm256_add_epi16(_mm256_load_si256(cur.add(1)), _mm256_add_epi16(p1, p1)),
                    f1,
                );
                let ns2 = _mm256_add_epi16(
                    _mm256_add_epi16(_mm256_load_si256(cur.add(2)), _mm256_add_epi16(p2, p2)),
                    f2,
                );
                let ns3 = _mm256_add_epi16(
                    _mm256_add_epi16(_mm256_load_si256(cur.add(3)), _mm256_add_epi16(p3, p3)),
                    f3,
                );

                let mut out = std::mem::MaybeUninit::<Self>::uninit();
                let ptr = out.as_mut_ptr();
                let dst_c = std::ptr::addr_of_mut!((*ptr).current) as *mut __m256i;
                let dst_s = std::ptr::addr_of_mut!((*ptr).swapped) as *mut __m256i;
                _mm256_store_si256(dst_c, nc0);
                _mm256_store_si256(dst_c.add(1), nc1);
                _mm256_store_si256(dst_c.add(2), nc2);
                _mm256_store_si256(dst_c.add(3), nc3);
                _mm256_store_si256(dst_s, ns0);
                _mm256_store_si256(dst_s.add(1), ns1);
                _mm256_store_si256(dst_s.add(2), ns2);
                _mm256_store_si256(dst_s.add(3), ns3);
                out.assume_init()
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            let mut flipped = [0u16; LANES];
            while flips != 0 {
                let delta = &SQUARE_DELTA.0[flips.trailing_zeros() as usize];
                flips &= flips - 1;
                for (sum, d) in flipped.iter_mut().zip(delta) {
                    *sum = sum.wrapping_add(*d);
                }
            }
            let placed = &SQUARE_DELTA.0[bit.trailing_zeros() as usize];
            let mut next = *self;
            for i in 0..LANES {
                next.current[i] = self.swapped[i]
                    .wrapping_add(placed[i])
                    .wrapping_sub(flipped[i]);
                next.swapped[i] = self.current[i]
                    .wrapping_add(placed[i].wrapping_mul(2))
                    .wrapping_add(flipped[i]);
            }
            next
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn differential_matches_refresh_through_games() {
        let mut random = 73u64;
        for _ in 0..64 {
            let mut board = Board::new();
            let mut state = EvalState::from_board(board);
            loop {
                assert_eq!(state, EvalState::from_board(board));
                let moves = board.get_moves();
                if moves == 0 {
                    if board.is_terminal() {
                        break;
                    }
                    board = board.board_after_pass();
                    state = state.passed();
                    continue;
                }
                let bit = crate::test_util::random_move(moves, &mut random);
                let flips = board.flip_mask(bit);
                #[cfg(feature = "endgame-pattern-ordering")]
                assert_eq!(
                    state.ordering_child_indices(bit, flips),
                    EvalState::from_board(board.after_known_move(bit, flips)).current,
                );
                state = state.played(bit, flips);
                board = board.after_known_move(bit, flips);
            }
        }
    }
    #[test]
    fn mirror_weights_read_the_mirror_image() {
        let mirror = mirror_weights();
        let moved = (0..mirror.len())
            .filter(|&i| mirror[i] as usize != i)
            .count();
        assert!(moved > mirror.len() / 2, "{moved}");
        for (i, &m) in mirror.iter().enumerate() {
            assert_eq!(mirror[m as usize] as usize, i);
        }
        // 14 パターンすべて鏡像が自身の回転のどれかに一致するため、各テーブルで状態同士が鏡像のペアを作ります。
        let mut offset = 0;
        for (p, size) in PATTERN_TABLE_SIZES.into_iter().enumerate() {
            let moved = (offset..offset + size).any(|i| mirror[i] as usize != i);
            assert!(moved, "pattern {p}");
            offset += size;
        }
        let flip = |bits: u64| {
            (0..64)
                .filter(|sq| bits >> sq & 1 != 0)
                .fold(0u64, |acc, sq| acc | 1 << (sq / 8 * 8 + 7 - sq % 8))
        };
        let mut random = 5u64;
        let mut board = Board::new();
        while !board.is_terminal() {
            let image =
                Board::from_bits(flip(board.player_bits()), flip(board.opponent_bits())).unwrap();
            let mut a: Vec<u32> = Features::of(&board).patterns.to_vec();
            let mut b: Vec<u32> = Features::of(&image)
                .patterns
                .iter()
                .map(|&i| mirror[i as usize])
                .collect();
            a.sort_unstable();
            b.sort_unstable();
            assert_eq!(a, b);
            let moves = board.get_moves();
            board = if moves == 0 {
                board.board_after_pass()
            } else {
                board.board_after_move(crate::test_util::random_move(moves, &mut random))
            };
        }
    }
    #[test]
    fn schema_tables_fit_u16() {
        for size in PATTERN_TABLE_SIZES {
            assert!(size <= u16::MAX as usize);
        }
        assert_eq!(pattern::definition::POW3[10], 59049);
    }
}

#[cfg(test)]
mod score_tests {
    use super::*;
    #[test]
    fn features_read_the_weights_evaluate_reads() {
        let model = PatternModel::nonzero_for_tests();
        let mut random = 11u64;
        let mut board = Board::new();
        while !board.is_terminal() {
            let f = Features::of(&board);
            let weights = model.phase_weights(f.phase);
            let meta = &model.phase_meta[f.phase];
            let raw = i32::from(meta.bias)
                + f.patterns
                    .iter()
                    .map(|&i| i32::from(weights[i as usize]))
                    .sum::<i32>()
                + i32::from(meta.mobility[f.mobility]);
            assert_eq!(
                model.evaluate(&board),
                ((raw + raw.signum() * 64) / 128).clamp(-64, 64)
            );
            let moves = board.get_moves();
            board = if moves == 0 {
                board.board_after_pass()
            } else {
                board.board_after_move(crate::test_util::random_move(moves, &mut random))
            };
        }
        let flat = PatternPhase::from_flat(vec![1; TOTAL_PATTERN_WEIGHTS], [0; 128], 0).unwrap();
        assert_eq!(flat.weights.len(), TOTAL_PATTERN_WEIGHTS);
        assert!(PatternPhase::from_flat(vec![], [0; 128], 0).is_err());
    }
    #[test]
    fn phase_mobility_and_signed_rounding() {
        let phases = (0..60)
            .map(|phase| {
                let mut mobility = [0; 128];
                mobility[64] = 64;
                PatternPhase {
                    weights: vec![0; TOTAL_PATTERN_WEIGHTS].into_boxed_slice(),
                    mobility,
                    bias: phase as i16 * 128,
                }
            })
            .collect();
        let model = PatternModel::new(phases).unwrap();
        assert_eq!(model.evaluate(&Board::new()), 1);
        let board = Board::new();
        let bit = board.get_moves() & board.get_moves().wrapping_neg();
        let child = board.after_known_move(bit, board.flip_mask(bit));
        assert_eq!(
            model.evaluate(&child),
            if child.get_moves().count_ones() == child.get_opponent_moves().count_ones() {
                2
            } else {
                1
            }
        );
        let negative = PatternModel::new(
            (0..60)
                .map(|_| PatternPhase {
                    weights: vec![0; TOTAL_PATTERN_WEIGHTS].into_boxed_slice(),
                    mobility: [0; 128],
                    bias: -64,
                })
                .collect(),
        )
        .unwrap();
        assert_eq!(negative.evaluate(&Board::new()), -1);
    }
}
