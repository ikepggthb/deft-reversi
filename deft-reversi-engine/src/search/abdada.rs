//! 中盤および終盤探索向けの LazySMP + Simplified ABDADA 並列探索モジュールです。
//!
//! 全スレッドが同一ルート・同一探索窓で同時に探索を開始し、共有置換表（TT）と
//! 探索中テーブル（[`InFlightTable`]）を通じて重複探索を避けながら合流バリアなしで並列化します。
//! 最初にルート探索を完了したスレッドがエポックを終了し、残りのスレッドを即座に巻き戻します。
//!
//! ## 出典
//!
//! - 4-way 探索中テーブル、エポック同期、PV 長男スレッド上限＋兄弟投機探索、
//!   祖先 TT の定期巻き戻し、競合 All-node 逆順分割の構成は
//!   [Neural Reversi](https://github.com/natsutteatsuiyone/neural-reversi)（GPL-3.0-or-later）の
//!   `search/threading/in_flight.rs`・`search/endgame/workers.rs`・`search/endgame/pvs/abdada.rs`・`ancestors.rs` に基づいています。
use super::*;
use crate::search::endgame::{LOCAL_END_MAX, MAX_LOCAL_END};
use std::num::NonZeroU8;

/// 探索中テーブルのバケット数（2 のべき乗・各バケット 64B アラインで隣接偽共有を排除、計 512 KiB）です。
const IN_FLIGHT_BUCKETS: usize = 1 << 13;
/// 探索中テーブルの各バケットの連想度です（4 × 8B = 32B、64B 境界へ整列）。
const IN_FLIGHT_WAYS: usize = 4;
const IN_FLIGHT_EMPTY: u64 = 0;
const IN_FLIGHT_COUNT_MASK: u64 = 0xFF;
const IN_FLIGHT_TAG_MASK: u64 = !IN_FLIGHT_COUNT_MASK;

/// 終盤 ABDADA で子が探索中テーブルへ登録・遅延される最小空きマス数です。
pub(super) const MIN_DEFER_DEPTH: u8 = LOCAL_END_MAX + 1;
/// 中盤 ABDADA を起動する最小ルート探索深さです（これ未満の浅い反復は単一スレッドで即完了させる）。
pub(super) const MIN_MIDGAME_ROOT_DEPTH: u8 = 7;
/// 中盤 ABDADA で子が探索中テーブルへ登録・遅延される最小残り深さです。
/// `SIMPLE_SEARCH_DEPTH`（4）未満は共有 TT を持たないため、子が TT へ書く深さ 5 以上を対象にします。
/// `mid150` Level 21（20T）の計測で `5` が `6 / 7 / 8` より単調に高速・省ノードだったため固定しています。
pub(super) const MIN_MIDGAME_DEFER_DEPTH: u8 = tree::SIMPLE_SEARCH_DEPTH + 1;
/// 中盤 ABDADA で祖先 TT 巻き戻しとオーダリング後親 TT カットを有効にする最小残り深さです。
/// `mid150` Level 21（20T）計測で `5` が `7` より高速・省ノード（`-14M`）だったため `5` を採用しています。
const MIDGAME_ANCESTOR_MIN_DEPTH: u8 = MIN_MIDGAME_DEFER_DEPTH;
/// 中盤 ABDADA で遅延しない長男でも探索中テーブルへ登録する最小残り深さです。
/// `depth == 5`（子 `depth == 4` がシリアル TT 葉）も登録＋葉待機することで重複探索を抑えます。
pub(super) const MIDGAME_DEEP_ELDEST_CLAIM_DEPTH: u8 = MIN_MIDGAME_DEFER_DEPTH;
/// ルートから何手下まで探索中テーブルの登録を行うかのウィンドウ幅です。
const DEFER_WINDOW_PLIES: u8 = 13;
/// ルート深さにかかわらず探索中テーブルへ登録する下限空きマス数です。
const MAX_DEFER_DEPTH: u8 = 18;
/// All-node で先頭手（TT 手）を投機遅延できる最大空きマス数です。
pub(super) const SPECULATIVE_DEFER_MAX_DEPTH: u8 = 24;
/// 遅延しない長男でも探索中テーブルへ登録して他スレッドへ可視化する最小空きマス数です。
pub(super) const DEEP_ELDEST_CLAIM_DEPTH: u8 = 19;
/// 選択的終盤の Cut-node で TT 手なし時に先頭手を遅延できる最大空きマス数です。
pub(super) const SELECTIVE_CUT_DEFER_MAX_DEPTH: u8 = 20;
/// 探索オーダリング後に親 TT を再照会して早期カットする最小空きマス数です。
pub(super) const POST_ORDER_PARENT_CUTOFF_DEPTH: u8 = 20;

/// PV 長男に 1 スレッドだけ入れる最大空きマス数です。
const PV_SINGLE_ELDEST_MAX_DEPTH: u8 = 26;
/// PV 長男にプールの 1/4 を入れる最大空きマス数です（それ以上は 3/4）。
/// 20T FFO 40–59 の計測で 1/4（5 スレッド）が 1/2（10 スレッド）より #55〜#57 のノード数を -180M 削減し 3/3 勝したため採用。
const PV_QUARTER_ELDEST_MAX_DEPTH: u8 = 30;

/// 葉待機ループのポーリング間隔（スピン回数）と最大待機時間です。
/// 中盤の `depth == 4` 葉は終盤 12 空き葉（数 µs）より重く 15〜25 µs 程度かかるため、中盤のみ 30 µs とします。
const LEAF_WAIT_CHECK_INTERVAL: u32 = 64;
const LEAF_WAIT_LIMIT: Duration = Duration::from_micros(10);
const MIDGAME_LEAF_WAIT_LIMIT: Duration = Duration::from_micros(30);

/// ヘルパーのエポック待機スピン回数です（超過後は `yield_now` します）。
const WAIT_SPINS: u32 = 64;

/// 祖先 TT 巻き戻しスタックの最大段数・最小深さ・定期チェック間隔です。
/// 終盤は 2048 ノード（約 18 µs）、中盤は 1 ノードあたり約 8 倍重いため 256 ノード（約 18 µs）とし、
/// どちらも実時間約 18 µs 間隔で解決済み部分木の無駄な探索を早期に打ち切ります。
const MAX_ANCESTORS: usize = 32;
pub(super) const ANCESTOR_MIN_DEPTH: u8 = 16;
const ANCESTOR_CHECK_INTERVAL: u64 = 2048;
const MIDGAME_ANCESTOR_CHECK_INTERVAL: u64 = 256;
const DEEP_STACK_THRESHOLD: usize = 8;

#[inline(always)]
fn tag_of(hash: u64) -> u64 {
    let t = hash & IN_FLIGHT_TAG_MASK;
    if t == 0 { 1 << 8 } else { t }
}

/// 探索中テーブル（[`InFlightTable`]）用のハッシュ値を計算します。
///
/// 終盤完全読みでは盤面から残り空きマス数が一意に決まるため `board_hash` をそのまま使い、
/// 中盤探索では同じ盤面でも残り深さや ProbCut 条件が異なる探索同士が衝突しないよう混合します。
#[inline(always)]
pub(super) fn in_flight_hash(board: Board, spec: SearchSpec) -> u64 {
    let h = endgame::board_hash(board);
    if spec.exact {
        h
    } else {
        h ^ (u64::from(spec.depth).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            ^ (u64::from(spec.probcut) << 63)
    }
}

#[inline]
fn decrement_slot(slot: &AtomicU64, tag: u64) {
    loop {
        let val = slot.load(Ordering::Relaxed);
        let count = val & IN_FLIGHT_COUNT_MASK;
        if (val & IN_FLIGHT_TAG_MASK) != tag || count == 0 {
            break;
        }
        let next = if count == 1 { IN_FLIGHT_EMPTY } else { val - 1 };
        if slot
            .compare_exchange_weak(val, next, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            break;
        }
    }
}

enum SlotLookup<'a> {
    Hit(&'a AtomicU64, u64),
    Empty(&'a AtomicU64),
    Full,
}

#[repr(align(64))]
struct InFlightBucket([AtomicU64; IN_FLIGHT_WAYS]);

/// 複数スレッドが現在探索中の子局面を追跡するロックフリー 4-way ハッシュテーブルです。
pub(super) struct InFlightTable {
    buckets: Box<[InFlightBucket; IN_FLIGHT_BUCKETS]>,
}

impl InFlightTable {
    pub(super) fn new() -> Self {
        let buckets: Box<[InFlightBucket]> = (0..IN_FLIGHT_BUCKETS)
            .map(|_| InFlightBucket(std::array::from_fn(|_| AtomicU64::new(IN_FLIGHT_EMPTY))))
            .collect();
        let buckets: Box<[InFlightBucket; IN_FLIGHT_BUCKETS]> = buckets
            .try_into()
            .unwrap_or_else(|_| unreachable!("allocated exact bucket count"));
        Self { buckets }
    }

    #[inline(always)]
    fn bucket(&self, hash: u64) -> &[AtomicU64; IN_FLIGHT_WAYS] {
        &self.buckets[(hash as usize) & (IN_FLIGHT_BUCKETS - 1)].0
    }

    #[inline(always)]
    fn lookup_slot(&self, hash: u64, tag: u64) -> SlotLookup<'_> {
        let mut empty_slot: Option<&AtomicU64> = None;
        for slot in self.bucket(hash) {
            let val = slot.load(Ordering::Relaxed);
            if (val & IN_FLIGHT_TAG_MASK) == tag {
                return SlotLookup::Hit(slot, val);
            }
            if val == IN_FLIGHT_EMPTY && empty_slot.is_none() {
                empty_slot = Some(slot);
            }
        }
        empty_slot.map_or(SlotLookup::Full, SlotLookup::Empty)
    }

    #[inline(always)]
    pub(super) fn active_count(&self, hash: u64) -> u8 {
        let tag = tag_of(hash);
        for slot in self.bucket(hash) {
            let val = slot.load(Ordering::Relaxed);
            if (val & IN_FLIGHT_TAG_MASK) == tag {
                return (val & IN_FLIGHT_COUNT_MASK) as u8;
            }
        }
        0
    }

    /// 誰も探索していない場合のみ獲得します。既に探索中なら読み取りのみで `Busy` を返します。
    #[inline(always)]
    pub(super) fn claim_fresh(&self, hash: u64) -> FreshClaim<'_> {
        let tag = tag_of(hash);
        match self.lookup_slot(hash, tag) {
            SlotLookup::Hit(_, _) => FreshClaim::Busy,
            SlotLookup::Full => FreshClaim::Acquired(Claim::untracked()),
            SlotLookup::Empty(slot) => match slot.compare_exchange(
                IN_FLIGHT_EMPTY,
                tag | 1,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => FreshClaim::Acquired(Claim::owned(slot, tag)),
                Err(cur) if (cur & IN_FLIGHT_TAG_MASK) == tag => FreshClaim::Busy,
                Err(_) => FreshClaim::Acquired(Claim::untracked()),
            },
        }
    }

    /// 他スレッドの探索有無にかかわらず、探索者カウントを 1 増やして参加します。
    #[inline(always)]
    pub(super) fn enter(&self, hash: u64) -> Claim<'_> {
        let tag = tag_of(hash);
        match self.lookup_slot(hash, tag) {
            SlotLookup::Hit(slot, val) => {
                let count = val & IN_FLIGHT_COUNT_MASK;
                if count == 0 || count == IN_FLIGHT_COUNT_MASK {
                    return Claim::untracked();
                }
                if slot
                    .compare_exchange(val, val + 1, Ordering::Relaxed, Ordering::Relaxed)
                    .is_ok()
                {
                    Claim::owned(slot, tag)
                } else {
                    Claim::untracked()
                }
            }
            SlotLookup::Full => Claim::untracked(),
            SlotLookup::Empty(slot) => match slot.compare_exchange(
                IN_FLIGHT_EMPTY,
                tag | 1,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => Claim::owned(slot, tag),
                Err(_) => Claim::untracked(),
            },
        }
    }
}

/// 探索中テーブル上の 1 スレッド分の所有権ハンドルです（Drop 時に自動解除されます）。
#[must_use]
pub(super) struct Claim<'a> {
    slot: Option<(&'a AtomicU64, u64)>,
}

impl<'a> Claim<'a> {
    #[inline(always)]
    pub(super) const fn untracked() -> Self {
        Self { slot: None }
    }

    #[inline(always)]
    fn owned(slot: &'a AtomicU64, tag: u64) -> Self {
        Self {
            slot: Some((slot, tag)),
        }
    }

    #[inline(always)]
    pub(super) fn release(&mut self) {
        if let Some((slot, tag)) = self.slot.take() {
            decrement_slot(slot, tag);
        }
    }
}

impl Drop for Claim<'_> {
    #[inline(always)]
    fn drop(&mut self) {
        self.release();
    }
}

#[must_use]
pub(super) enum FreshClaim<'a> {
    Acquired(Claim<'a>),
    Busy,
}

#[inline(always)]
pub(super) fn leaf_depth_for(
    root_empties: u8,
    threads: usize,
    selective: bool,
    quality: u8,
    exact_preparation: bool,
) -> u8 {
    if !selective {
        match root_empties {
            31.. => MAX_LOCAL_END,
            // 空き 25〜30 マスの 20T 完全読みでは `leaf_depth = 14` が 13 より高 NPS かつ 3/3 ラウンド高速だったため統一。
            25..=30 => LOCAL_END_MAX + 2,
            _ => {
                let reduction = match (threads, root_empties) {
                    (24.., ..=21) => 2,
                    (24.., ..=23) | (8.., ..=21) => 1,
                    _ => 0,
                };
                LOCAL_END_MAX - reduction
            }
        }
    } else if exact_preparation && quality >= Selectivity::Percent99.quality() && root_empties >= 25
    {
        // 完全読み準備の 99% ステージでは `probcut_min = 14` で空き 13 マスに ProbCut が発生しないため、
        // 空き 13 マスを直接ローカル終盤ソルバ（`DeepCache`）へ委譲し、100% ステージへキャッシュを引き継ぎます。
        LOCAL_END_MAX + 1
    } else {
        LOCAL_END_MAX
    }
}

/// 単独選択終盤（85%〜99%）の広い Aspiration 窓（`beta - alpha > 2`）で兄弟投機に用いる
/// 偶数スコア予測中心を返します（完全読み終盤の偶数スコア整合性を保ちつつ並列投機を有効化します）。
#[inline(always)]
pub(super) fn selective_even_guess(alpha: i32, beta: i32) -> Option<i32> {
    if alpha <= -64 || beta >= 64 || beta - alpha <= 2 {
        return None;
    }
    let mid = (alpha + beta).div_euclid(2);
    let even = (mid & !1).clamp(alpha + 1, beta - 1);
    let even = if (even & 1) != 0 {
        (even - 1).max(alpha)
    } else {
        even
    };
    Some(even.clamp(alpha, beta - 1))
}

#[inline(always)]
pub(super) fn defer_depth_for(root_empties: u8, leaf_depth: u8, standalone_selective: bool) -> u8 {
    // 単独選択終盤（85%〜99%、30〜40 空き）は ProbCut で深い部分木が大幅に刈られるため、
    // `root_empties - 13` で遅延を止めずローカル終盤直上（`LOCAL_END_MAX + 1 = 13`）まで並列化する。
    if standalone_selective {
        return (LOCAL_END_MAX + 1).max(leaf_depth + 1);
    }
    let base = root_empties
        .saturating_sub(DEFER_WINDOW_PLIES)
        .clamp(LOCAL_END_MAX + 1, MAX_DEFER_DEPTH);
    base.max(leaf_depth + 1)
}

/// 中盤 ABDADA の遅延下限深さを返します（子が共有 TT へ書く最小深さ 5）。
#[inline(always)]
pub(super) const fn midgame_defer_depth() -> u8 {
    MIN_MIDGAME_DEFER_DEPTH
}

#[inline(always)]
pub(super) fn pv_eldest_cap(
    spec: SearchSpec,
    empties: u8,
    threads: usize,
    standalone_selective: bool,
) -> u8 {
    if !spec.exact {
        // 中盤では PV 長男の上限を `depth <= 18` で 1 スレッド、`depth >= 19` で 1/4 に抑え、
        // 余剰スレッドを予測中心 `(alpha + beta).div_euclid(2)` の兄弟投機探索へ即座に振り分ける。
        // 兄弟を先に終えたスレッドは自動的に長男へ合流するため、スレッド遊休は起きない。
        return if spec.depth <= 18 {
            1
        } else {
            (threads / 4).clamp(2, u8::MAX as usize) as u8
        };
    }
    if standalone_selective {
        // 単独選択終盤（85%〜99%）では ProbCut により PV 長男が完全読みより大幅に細く、
        // 長男上限を 1 スレッドに絞って残りを兄弟投機へ回す方が 32〜40 空き全般で大幅に省ノード・高速。
        return 1;
    }
    if empties <= PV_SINGLE_ELDEST_MAX_DEPTH {
        1
    } else if empties <= PV_QUARTER_ELDEST_MAX_DEPTH {
        (threads / 4).clamp(2, u8::MAX as usize) as u8
    } else {
        (threads * 3 / 4).clamp(2, u8::MAX as usize) as u8
    }
}

/// 窓 `(alpha, beta)` 内に厳密な偶数スコアが 1 つだけ存在する場合にその値を返します。
#[inline(always)]
pub(super) fn unique_even_score(alpha: i32, beta: i32) -> Option<i32> {
    if beta - alpha > 2 {
        return None;
    }
    let guess = (beta - 1).div_euclid(2) * 2;
    (guess > alpha).then_some(guess)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct AncestorMark(NonZeroU8);

impl AncestorMark {
    #[inline(always)]
    fn from_index(idx: usize) -> Self {
        debug_assert!(idx < MAX_ANCESTORS);
        Self(NonZeroU8::new((idx + 1) as u8).expect("nonzero ancestor index"))
    }

    #[inline(always)]
    fn index(self) -> usize {
        usize::from(self.0.get() - 1)
    }
}

#[derive(Clone, Copy)]
struct AncestorEntry {
    tt_idx: usize,
    tt_sig: u64,
    depth: u8,
    exact_mode: bool,
    alpha: i32,
    beta: i32,
}

impl Default for AncestorEntry {
    fn default() -> Self {
        Self {
            tt_idx: 0,
            tt_sig: 0,
            depth: 0,
            exact_mode: true,
            alpha: -64,
            beta: 64,
        }
    }
}

#[derive(Clone, Copy)]
enum UnwindReason {
    Ancestor { mark: AncestorMark, score: i32 },
    Speculation,
}

/// 現在の探索枝の祖先 NonPV ノードを記録し、他スレッドの TT 書き込みによる早期巻き戻しを行います。
pub(super) struct AncestorStack {
    entries: [AncestorEntry; MAX_ANCESTORS],
    len: usize,
    next_check_nodes: u64,
    unwind: Option<UnwindReason>,
}

impl Default for AncestorStack {
    fn default() -> Self {
        Self {
            entries: [AncestorEntry::default(); MAX_ANCESTORS],
            len: 0,
            next_check_nodes: ANCESTOR_CHECK_INTERVAL,
            unwind: None,
        }
    }
}

impl AncestorStack {
    #[inline(always)]
    pub(super) fn is_unwinding(&self) -> bool {
        self.unwind.is_some()
    }

    #[inline(always)]
    pub(super) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub(super) fn push(
        &mut self,
        tt_idx: usize,
        tt_sig: u64,
        depth: u8,
        exact_mode: bool,
        alpha: i32,
        beta: i32,
    ) -> Option<AncestorMark> {
        let idx = self.len;
        if idx < MAX_ANCESTORS {
            self.entries[idx] = AncestorEntry {
                tt_idx,
                tt_sig,
                depth,
                exact_mode,
                alpha,
                beta,
            };
            self.len = idx + 1;
            Some(AncestorMark::from_index(idx))
        } else {
            None
        }
    }

    #[inline(always)]
    pub(super) fn pop(&mut self, mark: Option<AncestorMark>) -> Option<i32> {
        let mark = mark?;
        debug_assert_eq!(self.len, mark.index() + 1);
        self.len = mark.index();
        if let Some(UnwindReason::Ancestor {
            mark: target,
            score,
        }) = self.unwind
            && target == mark
        {
            self.unwind = None;
            return Some(score);
        }
        None
    }

    #[inline(always)]
    pub(super) fn clear(&mut self, n_nodes: u64, exact: bool) {
        self.len = 0;
        self.unwind = None;
        let base_iv = if exact {
            ANCESTOR_CHECK_INTERVAL
        } else {
            MIDGAME_ANCESTOR_CHECK_INTERVAL
        };
        self.next_check_nodes = n_nodes + base_iv;
    }

    #[inline(always)]
    pub(super) fn is_check_due(&self, n_nodes: u64) -> bool {
        n_nodes >= self.next_check_nodes
    }

    #[inline(always)]
    pub(super) fn trigger_speculation_unwind(&mut self) {
        if self.unwind.is_none() {
            self.unwind = Some(UnwindReason::Speculation);
        }
    }

    #[inline(always)]
    pub(super) fn clear_speculation_unwind(&mut self) {
        if matches!(self.unwind, Some(UnwindReason::Speculation)) {
            self.unwind = None;
        }
    }

    #[cold]
    #[inline(never)]
    pub(super) fn check_tt_due(
        &mut self,
        n_nodes: u64,
        table: &Table,
        quality: u8,
        exact: bool,
    ) -> bool {
        let base_iv = if exact {
            ANCESTOR_CHECK_INTERVAL
        } else {
            MIDGAME_ANCESTOR_CHECK_INTERVAL
        };
        let interval = if self.len >= DEEP_STACK_THRESHOLD {
            base_iv * 2
        } else {
            base_iv
        };
        self.next_check_nodes = n_nodes + interval;

        for entry in &self.entries[..self.len] {
            table.prefetch_index(entry.tt_idx);
        }
        for (i, entry) in self.entries[..self.len].iter().enumerate() {
            if let Some(tt) = table.get_slot(entry.tt_idx, entry.tt_sig)
                && tt.exact_mode == entry.exact_mode
                && tt.depth == entry.depth
                && (tt.quality == quality
                    || tt.quality == 0
                    || (quality != 0 && tt.quality > quality))
            {
                let lower = i32::from(tt.lower);
                let upper = i32::from(tt.upper);
                let score = if upper <= entry.alpha {
                    upper
                } else if lower >= entry.beta || lower == upper {
                    lower
                } else {
                    continue;
                };
                self.unwind = Some(UnwindReason::Ancestor {
                    mark: AncestorMark::from_index(i),
                    score,
                });
                return true;
            }
        }
        false
    }
}

#[test]
fn ancestor_cutoff_respects_quality_filter() {
    for (entry_q, req_q, lower, upper, expected) in [
        (1, 1, -64, -2, Some(-2)),
        (1, 1, 2, 64, Some(2)),
        (0, 1, 2, 64, Some(2)),
        (1, 0, 2, 64, None),
        (0, 0, 2, 64, Some(2)),
        (1, 1, -2, 2, None),
    ] {
        let table = Table::new(1).unwrap();
        let (idx, sig) = table.slot(Board::new());
        table.store_slot(
            idx,
            sig,
            Entry {
                lower,
                upper,
                depth: 18,
                quality: entry_q,
                best: 64,
                second: 64,
                generation: 1,
                exact_mode: true,
            },
        );
        let mut stack = AncestorStack::default();
        let mark = stack.push(idx, sig, 18, true, 0, 1);
        assert_eq!(
            stack.check_tt_due(ANCESTOR_CHECK_INTERVAL, &table, req_q, true),
            expected.is_some()
        );
        assert_eq!(stack.pop(mark), expected);
    }
}

/// PV 兄弟投機探索中に監視する長男ノードの情報です。
#[derive(Clone, Copy)]
pub(super) struct SpeculationTarget {
    pub(super) eldest_idx: usize,
    pub(super) eldest_sig: u64,
    pub(super) eldest_hash: u64,
    pub(super) eldest_depth: u8,
    pub(super) eldest_exact: bool,
    pub(super) eldest_alpha: i32,
    pub(super) eldest_beta: i32,
}

/// 各スレッドの `Context` 内に保持する ABDADA 探索状態です（中盤・終盤共通）。
pub(super) struct AbdadaState {
    pub(super) active: bool,
    pub(super) in_shallow: bool,
    pub(super) thread_id: u8,
    pub(super) epoch_quality: u8,
    pub(super) leaf_depth: u8,
    pub(super) defer_depth: u8,
    pub(super) defer_first_once: bool,
    pub(super) bound_epoch: u64,
    epoch_atomic: Option<Arc<Padded<AtomicU64>>>,
    /// `in_flight_ptr` の参照先寿命を `AbdadaState` 自身で保証するための所有ハンドルです。
    in_flight_arc: Option<Arc<InFlightTable>>,
    epoch_ptr: *const AtomicU64,
    in_flight_ptr: *const InFlightTable,
    pub(super) ancestors: AncestorStack,
    pub(super) speculation: Option<SpeculationTarget>,
}

impl Default for AbdadaState {
    fn default() -> Self {
        Self {
            active: false,
            in_shallow: false,
            thread_id: 0,
            epoch_quality: 0,
            leaf_depth: LOCAL_END_MAX,
            defer_depth: MIN_DEFER_DEPTH,
            defer_first_once: false,
            bound_epoch: 0,
            epoch_atomic: None,
            in_flight_arc: None,
            epoch_ptr: std::ptr::null(),
            in_flight_ptr: std::ptr::null(),
            ancestors: AncestorStack::default(),
            speculation: None,
        }
    }
}

impl AbdadaState {
    #[cfg(not(feature = "endgame-pattern-ordering"))]
    #[inline(always)]
    pub(super) fn epoch_ref(&self) -> &AtomicU64 {
        debug_assert!(self.active && !self.epoch_ptr.is_null());
        // SAFETY: `active == true` の間は `self.epoch_atomic` が同じ `Padded<AtomicU64>` を所有しています。
        unsafe { &*self.epoch_ptr }
    }

    #[inline(always)]
    pub(super) fn in_flight_raw(&self) -> *const InFlightTable {
        debug_assert!(self.active && !self.in_flight_ptr.is_null());
        self.in_flight_ptr
    }

    #[inline(always)]
    pub(super) fn epoch_ended(&self) -> bool {
        if !self.active {
            return false;
        }
        // SAFETY: `active == true` の間は `epoch_ptr` が有効な `AtomicU64` を指します。
        unsafe { (*self.epoch_ptr).load(Ordering::Relaxed) != self.bound_epoch }
    }

    #[inline(always)]
    pub(super) fn take_defer_first_once(&mut self) -> bool {
        std::mem::replace(&mut self.defer_first_once, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn bind_epoch(
        &mut self,
        epoch_atomic: Arc<Padded<AtomicU64>>,
        in_flight: Arc<InFlightTable>,
        thread_id: u8,
        bound_epoch: u64,
        epoch_quality: u8,
        leaf_depth: u8,
        defer_depth: u8,
        n_nodes: u64,
    ) {
        self.epoch_ptr = &epoch_atomic.0 as *const AtomicU64;
        self.in_flight_ptr = Arc::as_ptr(&in_flight);
        self.epoch_atomic = Some(epoch_atomic);
        self.in_flight_arc = Some(in_flight);
        self.active = true;
        self.in_shallow = false;
        self.thread_id = thread_id;
        self.epoch_quality = epoch_quality;
        self.bound_epoch = bound_epoch;
        self.leaf_depth = leaf_depth;
        self.defer_depth = defer_depth;
        self.defer_first_once = false;
        self.speculation = None;
        self.ancestors.clear(n_nodes, leaf_depth != 0);
    }

    pub(super) fn unbind(&mut self) {
        self.active = false;
        self.in_shallow = false;
        self.epoch_quality = 0;
        self.bound_epoch = 0;
        self.epoch_ptr = std::ptr::null();
        self.in_flight_ptr = std::ptr::null();
        self.epoch_atomic = None;
        self.in_flight_arc = None;
        self.defer_first_once = false;
        self.speculation = None;
        self.ancestors.clear(0, true);
    }
}

/// パニック時を含めて必ず `context.abdada.unbind()` を実行する RAII ガードです。
struct EpochBindGuard<'a>(&'a mut Context);
impl Drop for EpochBindGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.abdada.unbind();
    }
}

/// 盤面の合法手数上限（合成盤面でも安全に収まる 64 手）。
const MAX_DEFERRED_MOVES: usize = 64;

/// 探索中だったため後回しにした兄弟候補のリストです。
pub(super) struct DeferredMoves {
    indices: [u8; MAX_DEFERRED_MOVES],
    hashes: [u64; MAX_DEFERRED_MOVES],
    len: u8,
}

impl DeferredMoves {
    #[inline(always)]
    pub(super) fn new() -> Self {
        Self {
            indices: [0; MAX_DEFERRED_MOVES],
            hashes: [0; MAX_DEFERRED_MOVES],
            len: 0,
        }
    }

    #[inline(always)]
    pub(super) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub(super) fn push(&mut self, move_idx: usize, hash: u64) {
        let len = usize::from(self.len);
        debug_assert!(len < MAX_DEFERRED_MOVES);
        self.indices[len] = move_idx as u8;
        self.hashes[len] = hash;
        self.len += 1;
    }

    /// 探索者数が最も少ない遅延手を選び `(slot, active_count)` を返します。
    /// 同数タイ時はスレッド ID に応じて走査開始位置をずらし、複数スレッドの同一手集中を防ぎます。
    #[inline(always)]
    pub(super) fn select_least_loaded(&self, table: &InFlightTable, thread_id: u8) -> (usize, u8) {
        let len = usize::from(self.len);
        let start = if len <= 1 {
            0
        } else {
            usize::from(thread_id) % len
        };
        let mut best_slot = start;
        let mut min_cnt = u8::MAX;
        for offset in 0..len {
            let k = {
                let idx = start + offset;
                if idx < len { idx } else { idx - len }
            };
            let cnt = table.active_count(self.hashes[k]);
            if cnt < min_cnt {
                min_cnt = cnt;
                best_slot = k;
                if cnt == 0 {
                    break;
                }
            }
        }
        (best_slot, min_cnt)
    }

    #[inline(always)]
    pub(super) fn take(&mut self, slot: usize) -> (usize, u64) {
        let move_idx = usize::from(self.indices[slot]);
        let hash = self.hashes[slot];
        self.len -= 1;
        let new_len = usize::from(self.len);
        self.indices.copy_within((slot + 1)..=new_len, slot);
        self.hashes.copy_within((slot + 1)..=new_len, slot);
        (move_idx, hash)
    }
}

/// 葉の完了を上限時間（10 µs）つきで待機するためのカウンタです。
pub(super) struct LeafWaiter {
    spins: u32,
    start: Option<Instant>,
}

impl LeafWaiter {
    #[inline(always)]
    pub(super) fn new() -> Self {
        Self {
            spins: 0,
            start: None,
        }
    }

    #[inline(always)]
    pub(super) fn should_poll(&mut self) -> bool {
        self.spins += 1;
        self.spins.is_multiple_of(LEAF_WAIT_CHECK_INTERVAL)
    }

    #[inline(always)]
    pub(super) fn is_expired_limit(&mut self, limit: Duration) -> bool {
        self.start.get_or_insert_with(Instant::now).elapsed() > limit
    }
}

#[inline(always)]
pub(super) fn eldest_tt_resolved(table: &Table, target: &SpeculationTarget, quality: u8) -> bool {
    let Some(tt) = table.get_slot(target.eldest_idx, target.eldest_sig) else {
        return false;
    };
    if tt.exact_mode != target.eldest_exact
        || tt.depth < target.eldest_depth
        || !(tt.quality == quality || tt.quality == 0 || (quality != 0 && tt.quality > quality))
    {
        return false;
    }
    let lower = i32::from(tt.lower);
    let upper = i32::from(tt.upper);
    lower == upper || lower >= target.eldest_beta || upper <= target.eldest_alpha
}

#[inline(always)]
fn spin_or_yield(spins: &mut u32) {
    if *spins < WAIT_SPINS {
        std::hint::spin_loop();
        *spins += 1;
    } else {
        std::thread::yield_now();
    }
}

/// 1 エポック分のルート窓探索仕様です。
struct EpochSpec {
    position: Position,
    candidates: Vec<Candidate>,
    alpha: i32,
    beta: i32,
    spec: SearchSpec,
    quality: u8,
    leaf_depth: u8,
    defer_depth: u8,
}

#[derive(Default)]
enum EpochJob {
    #[default]
    Idle,
    Running {
        epoch: u64,
        spec: Arc<EpochSpec>,
    },
    HelperWon {
        epoch: u64,
        line: Box<Line>,
    },
}

/// 1 回の探索全体を通じてヘルパースレッド群を維持し、各 Aspiration 窓をバリアなしで配布します（中盤・終盤共通）。
pub(super) struct AbdadaSession {
    runtime: Arc<Runtime>,
    epoch: Arc<Padded<AtomicU64>>,
    job: Mutex<EpochJob>,
    finished: Padded<AtomicBool>,
    live_helpers: Padded<AtomicUsize>,
    /// セッション稼働中のヘルパー累計訪問ノード数（反復完了時の `Progress::nodes` 報告用）。
    helper_nodes: Padded<AtomicU64>,
}

struct LiveHelperGuard<'a>(&'a Padded<AtomicUsize>);
impl Drop for LiveHelperGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.0.fetch_sub(1, Ordering::Release);
    }
}

impl AbdadaSession {
    /// `runtime.threads - 1` 本の常駐 ABDADA ヘルパーをプールへ一括投入してセッションを開始します。
    pub(super) fn start(runtime: Arc<Runtime>) -> Arc<Self> {
        let session = Arc::new(Self {
            runtime: runtime.clone(),
            epoch: Arc::new(Padded(AtomicU64::new(0))),
            job: Mutex::new(EpochJob::Idle),
            finished: Padded(AtomicBool::new(false)),
            live_helpers: Padded(AtomicUsize::new(0)),
            helper_nodes: Padded(AtomicU64::new(0)),
        });
        let helper_count = runtime.threads.saturating_sub(1);
        if helper_count > 0 {
            session
                .live_helpers
                .0
                .store(helper_count, Ordering::Release);
            let mut jobs = Vec::with_capacity(helper_count);
            for helper_idx in 0..helper_count {
                let s = session.clone();
                let tid = (helper_idx + 1).min(u8::MAX as usize) as u8;
                jobs.push(Box::new(move || {
                    s.run_helper(tid);
                }) as parallel::Job);
            }
            let leftover = runtime.pool.dispatch_batch(jobs);
            if !leftover.is_empty() {
                session
                    .live_helpers
                    .0
                    .fetch_sub(leftover.len(), Ordering::AcqRel);
            }
        }
        session
    }

    /// セッション稼働中にヘルパーが報告した累計訪問ノード数を返します。
    #[inline]
    pub(super) fn helper_nodes(&self) -> u64 {
        self.helper_nodes.0.load(Ordering::Relaxed)
    }

    /// セッションを終了し、全ヘルパーが完全に抜けるまで待機します。
    pub(super) fn shutdown(&self) {
        self.finished.0.store(true, Ordering::Release);
        {
            let mut job = parallel::lock(&self.job);
            if let EpochJob::Running { epoch, .. } = std::mem::take(&mut *job) {
                let _ = self.epoch.0.compare_exchange(
                    epoch,
                    epoch + 1,
                    Ordering::Release,
                    Ordering::Relaxed,
                );
            }
        }
        let mut spins = 0u32;
        while self.live_helpers.0.load(Ordering::Acquire) != 0 {
            spin_or_yield(&mut spins);
        }
    }

    fn wait_for_next_epoch(&self, last_epoch: u64) -> Option<u64> {
        let mut spins = 0u32;
        loop {
            if self.finished.0.load(Ordering::Acquire)
                || self.runtime.control.reason.load(Ordering::Relaxed) != 0
            {
                return None;
            }
            let cur = self.epoch.0.load(Ordering::Acquire);
            if (cur & 1) == 1 && cur != last_epoch {
                return Some(cur);
            }
            spin_or_yield(&mut spins);
        }
    }

    fn try_join_epoch(&self, epoch: u64) -> Option<Arc<EpochSpec>> {
        let job = parallel::lock(&self.job);
        match &*job {
            EpochJob::Running {
                epoch: running,
                spec,
            } if *running == epoch => Some(spec.clone()),
            _ => None,
        }
    }

    fn run_helper(&self, thread_id: u8) {
        let _live = LiveHelperGuard(&self.live_helpers);
        let outer = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut context = Context::new(self.runtime.clone());
            let cache_epoch = self.runtime.cache_epoch;
            context.end_cache = EndgameCache::take_thread(cache_epoch);
            context
                .end_cache
                .sync_history_epoch(self.runtime.history_epoch);
            context.end_cache.prepare_eval(self.runtime.cache_threads);
            let in_flight = self
                .runtime
                .in_flight
                .clone()
                .expect("ABDADA requires in_flight table");

            let mut last_epoch = 0u64;
            let mut reported_nodes = 0u64;
            while let Some(epoch) = self.wait_for_next_epoch(last_epoch) {
                last_epoch = epoch;
                let Some(spec) = self.try_join_epoch(epoch) else {
                    continue;
                };
                context.stats.helper_jobs += 1;
                context.abdada.bind_epoch(
                    self.epoch.clone(),
                    in_flight.clone(),
                    thread_id,
                    epoch,
                    spec.quality,
                    spec.leaf_depth,
                    spec.defer_depth,
                    context.stats.nodes,
                );
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    root::search_root_window_abdada(
                        &mut context,
                        spec.position,
                        &spec.candidates,
                        spec.spec,
                        spec.alpha,
                        spec.beta,
                    )
                }));
                context.abdada.unbind();
                let delta_nodes = context.stats.nodes.saturating_sub(reported_nodes);
                if delta_nodes != 0 {
                    self.helper_nodes
                        .0
                        .fetch_add(delta_nodes, Ordering::Relaxed);
                    reported_nodes = context.stats.nodes;
                }
                match outcome {
                    Ok(Ok(line))
                        if !context.aborted() && self.epoch.0.load(Ordering::Acquire) == epoch =>
                    {
                        let mut job = parallel::lock(&self.job);
                        if matches!(*job, EpochJob::Running { epoch: running, .. } if running == epoch)
                        {
                            *job = EpochJob::HelperWon {
                                epoch,
                                line: Box::new(line),
                            };
                            let _ = self.epoch.0.compare_exchange(
                                epoch,
                                epoch + 1,
                                Ordering::Release,
                                Ordering::Relaxed,
                            );
                        }
                    }
                    Ok(_) => {}
                    Err(_) => {
                        self.runtime.control.fail();
                    }
                }
            }

            std::mem::take(&mut context.end_cache).put_thread(cache_epoch);
        }));
        if outer.is_err() {
            self.runtime.control.fail();
        }
    }

    /// 全スレッドでルート窓 `[alpha, beta]` を並列探索し、最初に完了したスレッドの結果を返します。
    pub(super) fn run_window(
        &self,
        context: &mut Context,
        position: Position,
        candidates: &[Candidate],
        spec: SearchSpec,
        alpha: i32,
        beta: i32,
    ) -> Result<Line, Aborted> {
        let root_empties = position.board.empty_count();
        let quality = self.runtime.quality.load(Ordering::Relaxed);
        let selective = quality != 0;
        let leaf_depth = if spec.exact {
            leaf_depth_for(
                root_empties,
                self.runtime.threads,
                selective,
                quality,
                self.runtime.exact_preparation,
            )
        } else {
            0
        };
        let defer_depth = if spec.exact {
            defer_depth_for(
                root_empties,
                leaf_depth,
                selective && !self.runtime.exact_preparation,
            )
        } else {
            midgame_defer_depth()
        };
        let in_flight = self
            .runtime
            .in_flight
            .clone()
            .expect("ABDADA requires in_flight table");

        let epoch_spec = Arc::new(EpochSpec {
            position,
            candidates: candidates.to_vec(),
            alpha,
            beta,
            spec,
            quality,
            leaf_depth,
            defer_depth,
        });

        let epoch = {
            let mut job = parallel::lock(&self.job);
            let cur = self.epoch.0.load(Ordering::Relaxed);
            // 実行中エポックは常に奇数、アイドル（終了済み）は偶数とします。
            let next = (cur + 1) | 1;
            *job = EpochJob::Running {
                epoch: next,
                spec: epoch_spec.clone(),
            };
            self.epoch.0.store(next, Ordering::Release);
            next
        };
        context.stats.splits += 1;

        context.abdada.bind_epoch(
            self.epoch.clone(),
            in_flight,
            0,
            epoch,
            quality,
            leaf_depth,
            defer_depth,
            context.stats.nodes,
        );
        let main_result = {
            let guard = EpochBindGuard(context);
            root::search_root_window_abdada(
                guard.0,
                position,
                &epoch_spec.candidates,
                spec,
                alpha,
                beta,
            )
        };

        let helper_win = {
            let mut job = parallel::lock(&self.job);
            match std::mem::take(&mut *job) {
                EpochJob::Running { epoch: running, .. } => {
                    debug_assert_eq!(running, epoch);
                    let _ = self.epoch.0.compare_exchange(
                        running,
                        running + 1,
                        Ordering::Release,
                        Ordering::Relaxed,
                    );
                    None
                }
                EpochJob::HelperWon {
                    epoch: won_epoch,
                    line,
                } if won_epoch == epoch => Some(*line),
                _ => None,
            }
        };

        if self.runtime.control.check() {
            return Err(Aborted);
        }
        if let Some(line) = helper_win {
            Ok(line)
        } else {
            main_result
        }
    }
}

/// 探索終了やパニック時に必ず [`AbdadaSession::shutdown`] を呼ぶ RAII ガードです。
pub(super) struct AbdadaSessionGuard {
    session: Arc<AbdadaSession>,
}

impl AbdadaSessionGuard {
    pub(super) fn new(session: Arc<AbdadaSession>) -> Self {
        Self { session }
    }
}

impl Drop for AbdadaSessionGuard {
    fn drop(&mut self) {
        self.session.shutdown();
    }
}

/// 競合した子ノードに入るとき一時的に `defer_depth` と `defer_first_once` を設定します。
#[inline(always)]
fn with_contended_split<R>(
    ctx: &mut Context,
    split: bool,
    child_empties: u8,
    f: impl FnOnce(&mut Context) -> R,
) -> R {
    let saved_defer = ctx.abdada.defer_depth;
    let saved_first = ctx.abdada.defer_first_once;
    if split {
        ctx.abdada.defer_depth = child_empties;
        ctx.abdada.defer_first_once = true;
    }
    let result = f(ctx);
    if split {
        ctx.abdada.defer_depth = saved_defer;
        ctx.abdada.defer_first_once = saved_first;
    }
    result
}

/// 親ノードの共有置換表（TT）照会に必要な情報を束ねた構造体です。
#[derive(Clone, Copy)]
pub(super) struct ParentTt {
    pub idx: usize,
    pub sig: u64,
    pub alpha: i32,
    pub beta: i32,
    pub spec: SearchSpec,
    pub store_quality: u8,
}

/// NWS ABDADA 探索ループ（[`Context::nws_search_moves_abdada`]）の入力パラメータです。
pub(super) struct NwsAbdadaArgs<'a> {
    pub board: Board,
    pub state: Option<&'a EvalState>,
    pub owned_state: &'a mut Option<EvalState>,
    pub candidates: &'a mut [Candidate],
    pub raw_count: usize,
    pub alpha: i32,
    pub beta: i32,
    pub spec: SearchSpec,
    pub child_spec: SearchSpec,
    pub cut_node: bool,
    pub empties: u8,
    pub mid_slot: Option<usize>,
    pub tt_idx: usize,
    pub tt_sig: u64,
    pub tt_move: u8,
    pub second: u8,
    pub tt_move_etc_failed_low: bool,
    pub skipped_upper: i32,
    pub known_lower: i32,
    pub store_quality: u8,
    pub update_child_eval: bool,
    pub selective: bool,
}

/// ABDADA NWS の第 1・第 2 パスで共有する子ノード探索パラメータです。
struct NwsChildSearch<'a> {
    board: Board,
    state: Option<&'a EvalState>,
    beta: i32,
    spec: SearchSpec,
    cut_node: bool,
    lmr_r: u8,
    do_split: bool,
    child_key: u8,
}

/// PV（広域窓）ノードでの TT 書き戻し情報です（ルート探索では `None`）。
#[derive(Clone, Copy)]
pub(super) struct PvTtStore {
    pub window: (i32, i32),
    pub search_alpha: i32,
    pub known_lower: i32,
    pub skipped_upper: i32,
}

/// 統一 PV（広域窓）ABDADA 探索ループの入力パラメータです。
pub(super) struct PvAbdadaArgs<'a> {
    pub position: Position,
    pub candidates: &'a [Candidate],
    pub alpha: i32,
    pub beta: i32,
    pub spec: SearchSpec,
    pub child_spec: SearchSpec,
    pub quality: u8,
    pub tt_store: Option<PvTtStore>,
}

/// 内部 PV ノード向け ABDADA 探索の入力パラメータです。
pub(super) struct NodePvAbdadaArgs<'a> {
    pub position: Position,
    pub candidates: &'a mut [Candidate],
    pub window: (i32, i32),
    pub alpha: i32,
    pub beta: i32,
    pub search_alpha: i32,
    pub known_lower: i32,
    pub skipped_upper: i32,
    pub spec: SearchSpec,
    pub child_spec: SearchSpec,
    pub quality: u8,
    pub tt_move: u8,
    pub second: u8,
}

#[inline(always)]
fn single_move_line(action: Action, score: i32) -> Line {
    let mut line = Line::leaf(score);
    line.actions[0] = Some(action);
    line.len = 1;
    line
}

impl Context {
    /// 親ノード自身に対する TT カットが他スレッドによって書き込まれていないか再確認します。
    #[inline(always)]
    fn parent_tt_cutoff(&mut self, parent: ParentTt) -> Option<i32> {
        let entry = self.runtime.table.get_slot(parent.idx, parent.sig)?;
        if !tree::entry_fits(entry, parent.spec, parent.store_quality) {
            return None;
        }
        let lower = i32::from(entry.lower);
        let upper = i32::from(entry.upper);
        if upper <= parent.alpha {
            self.stats.tt_cuts += 1;
            return Some(upper);
        }
        if lower >= parent.beta || lower == upper {
            self.stats.tt_cuts += 1;
            return Some(lower);
        }
        None
    }

    /// 葉ノードを他スレッドが探索中の場合に待機（終盤 10 µs・中盤 30 µs）し、完了していれば TT カットを返します。
    #[cold]
    #[inline(never)]
    pub(super) fn wait_busy_leaf_nws(
        &mut self,
        in_flight: &InFlightTable,
        parent: ParentTt,
        child_board: Board,
        child_hash: u64,
        child_spec: SearchSpec,
    ) -> Result<Option<i32>, Aborted> {
        let mut waiter = LeafWaiter::new();
        let wait_limit = if parent.spec.exact {
            LEAF_WAIT_LIMIT
        } else {
            MIDGAME_LEAF_WAIT_LIMIT
        };
        while in_flight.active_count(child_hash) != 0 {
            if waiter.should_poll() {
                if self.abdada_aborted() {
                    return Err(Aborted);
                }
                if let Some(score) = self.parent_tt_cutoff(parent) {
                    return Ok(Some(score));
                }
                if waiter.is_expired_limit(wait_limit) {
                    break;
                }
            }
            std::hint::spin_loop();
        }
        if let Some(score) = self.parent_tt_cutoff(parent) {
            return Ok(Some(score));
        }
        if let Some(entry) = self.runtime.table.get(child_board)
            && tree::entry_fits(entry, child_spec, parent.store_quality)
        {
            let score_lo = -i32::from(entry.upper);
            if score_lo >= parent.beta {
                self.stats.tt_cuts += 1;
                return Ok(Some(score_lo));
            }
        }
        Ok(None)
    }

    /// ABDADA NWS の第 1・第 2 パス共通の子手探索（LMR 縮小探索＋必要時の全深さ再探索＋競合分割）です。
    #[inline(always)]
    fn search_nws_child_abdada(&mut self, args: NwsChildSearch<'_>) -> Result<i32, Aborted> {
        let mut score = if args.lmr_r > 0 {
            let reduced_spec = SearchSpec {
                depth: args.spec.depth.saturating_sub(args.lmr_r),
                ..args.spec
            };
            self.nws_node(
                args.board,
                args.state,
                -args.beta,
                reduced_spec,
                !args.cut_node,
            )?
            .wrapping_neg()
        } else {
            with_contended_split(self, args.do_split, args.child_key, |ctx| {
                ctx.nws_node(
                    args.board,
                    args.state,
                    -args.beta,
                    args.spec,
                    !args.cut_node,
                )
            })?
            .wrapping_neg()
        };
        if args.lmr_r > 0 && score >= args.beta && !self.abdada.ancestors.is_unwinding() {
            score = self
                .nws_node(
                    args.board,
                    args.state,
                    -args.beta,
                    args.spec,
                    !args.cut_node,
                )?
                .wrapping_neg();
        }
        Ok(score)
    }

    /// 中盤・終盤 Null-Window ノードの Simplified ABDADA 候補手探索ループです。
    pub(super) fn nws_search_moves_abdada(
        &mut self,
        args: NwsAbdadaArgs<'_>,
    ) -> Result<i32, Aborted> {
        let NwsAbdadaArgs {
            board,
            state,
            owned_state,
            candidates,
            raw_count,
            alpha,
            beta,
            spec,
            child_spec,
            cut_node,
            empties,
            mid_slot,
            tt_idx,
            tt_sig,
            tt_move,
            second,
            tt_move_etc_failed_low,
            skipped_upper,
            known_lower,
            store_quality,
            update_child_eval,
            selective,
        } = args;

        macro_rules! ensure_st {
            () => {{
                match state {
                    Some(s) => s,
                    None => owned_state.get_or_insert_with(|| EvalState::from_board(board)),
                }
            }};
        }

        let parent_tt = ParentTt {
            idx: tt_idx,
            sig: tt_sig,
            alpha,
            beta,
            spec,
            store_quality,
        };

        // SAFETY: `self.abdada.active` の間は `self.runtime.in_flight` が不変に生存し続けるため、
        // `Arc::clone` による共有参照カウントのキャッシュライン競合を完全に回避して直接借用できる。
        let in_flight: &InFlightTable = unsafe { &*self.abdada.in_flight_raw() };
        let exact = spec.exact;
        let depth_key = if exact { empties } else { spec.depth };
        let all_node = !cut_node;
        let joined_contended = self.abdada.take_defer_first_once() && all_node;
        let standalone_selective = exact && selective && !self.runtime.exact_preparation;
        // 単独選択終盤では空き 25〜40 マス帯でも All-node 先頭手（TT 手）を投機遅延し、
        // 32〜40 空きの上位階層での複数スレッド重複衝突を抑える。
        let spec_defer_max = if standalone_selective {
            60
        } else {
            SPECULATIVE_DEFER_MAX_DEPTH
        };
        let defer_all_tt_move = all_node
            && if exact {
                (LOCAL_END_MAX + 2..=spec_defer_max).contains(&empties)
            } else {
                spec.depth >= self.abdada.defer_depth
            };
        let anc_min = if exact {
            ANCESTOR_MIN_DEPTH.max(self.abdada.defer_depth)
        } else {
            MIDGAME_ANCESTOR_MIN_DEPTH.max(self.abdada.defer_depth)
        };
        let saved_anc = if depth_key >= anc_min && candidates.len() > 1 {
            self.abdada
                .ancestors
                .push(tt_idx, tt_sig, spec.depth, exact, alpha, beta)
        } else {
            None
        };

        macro_rules! check_unwind {
            () => {
                if self.abdada.ancestors.is_unwinding() {
                    let anc_score = self.abdada.ancestors.pop(saved_anc);
                    return Ok(anc_score.unwrap_or(0));
                }
            };
        }

        let mut remaining_count = candidates.len();
        let mut best_score = -65;
        let mut best_sq = 64u8;
        let mut tt_move_tried = tt_move_etc_failed_low;
        let mut tt_move_deferred = false;

        // 1. TT 手の先行探索（All-node では他スレッド探索中なら後回し）
        if tt_move < 64
            && !joined_contended
            && let Some(index) = candidates[..remaining_count]
                .iter()
                .position(|c| c.square.index() == tt_move)
        {
            let cand = candidates[index];
            let child_board = board.after_known_move(cand.square.bit(), cand.flips);
            let child_hash = in_flight_hash(child_board, child_spec);
            let mut claimed: Option<(Claim<'_>, bool)> = None;

            if remaining_count > 1 && defer_all_tt_move {
                match in_flight.claim_fresh(child_hash) {
                    FreshClaim::Acquired(c) => claimed = Some((c, false)),
                    FreshClaim::Busy => tt_move_deferred = true,
                }
            } else if (exact && empties <= self.abdada.leaf_depth + 1)
                || (!exact && spec.depth == self.abdada.defer_depth)
            {
                if in_flight.active_count(child_hash) != 0
                    && let Some(cut_score) = self.wait_busy_leaf_nws(
                        in_flight,
                        parent_tt,
                        child_board,
                        child_hash,
                        child_spec,
                    )?
                {
                    self.abdada.ancestors.pop(saved_anc);
                    return Ok(cut_score);
                }
                let c = match in_flight.claim_fresh(child_hash) {
                    FreshClaim::Acquired(c) => c,
                    FreshClaim::Busy => in_flight.enter(child_hash),
                };
                claimed = Some((c, false));
            } else if exact && empties <= self.abdada.defer_depth {
                let contended = in_flight.active_count(child_hash) != 0;
                claimed = Some((in_flight.enter(child_hash), contended));
            } else if (exact && empties >= DEEP_ELDEST_CLAIM_DEPTH)
                || (!exact && spec.depth >= MIDGAME_DEEP_ELDEST_CLAIM_DEPTH)
            {
                claimed = Some((in_flight.enter(child_hash), false));
            } else {
                claimed = Some((Claim::untracked(), false));
            }

            if let Some((_claim, contended)) = claimed {
                remaining_count -= 1;
                candidates[index] = candidates[remaining_count];
                let child_state = if update_child_eval {
                    Some(ensure_st!().played(cand.square.bit(), cand.flips))
                } else {
                    None
                };
                // 中盤は `defer_depth = 5` で共有 TT 帯の下端まで既に ABDADA が届くため、
                // 競合時の逆順分割は終盤のみに限定する（中盤では `defer_first_once` のみでもノード増となった）。
                let do_split = exact && cut_node && contended;
                let score = with_contended_split(self, do_split, depth_key - 1, |ctx| {
                    ctx.nws_node(
                        child_board,
                        child_state.as_ref(),
                        -beta,
                        child_spec,
                        !cut_node,
                    )
                })?
                .wrapping_neg();
                drop(_claim);
                check_unwind!();
                if score >= beta {
                    self.stats.beta_cuts += 1;
                    let final_score = score.max(known_lower);
                    self.abdada.ancestors.pop(saved_anc);
                    if !self.abdada_aborted() {
                        self.store_nws_caches(
                            mid_slot,
                            tt_idx,
                            tt_sig,
                            board,
                            final_score,
                            alpha,
                            beta,
                            cand.square.index(),
                            spec,
                            store_quality,
                        );
                    }
                    return Ok(final_score);
                }
                best_score = score;
                tt_move_tried = true;
            }
        }

        // 2. 残り候補手のオーダリング
        let mut deferred = DeferredMoves::new();
        let rem = &mut candidates[..remaining_count];
        // 中盤単体探索（`!endgame_job`）の競合ノード（`active_count >= 2`）では先着スレッドが通常の評価
        // オーダリングを実行しているため、後続スレッドは All-node（TT 最善手を書かない）で軽量オーダリングへ
        // 切り替えて重複する NNUE 評価を省く。Cut-node では TT 最善手品質を保つため `d=1` 評価を維持し、
        // `depth >= 15` の `d=2` 昇格のみ抑止する（終盤準備探索では TT 品質保護のため無効）。
        let node_contended = !exact
            && !self.runtime.endgame_job
            && in_flight.active_count(in_flight_hash(board, spec)) >= 2;
        if remaining_count > 1 {
            let hist_side = usize::from(empties & 1);
            if !exact {
                if !cut_node && (spec.depth <= 5 || node_contended) {
                    self.score_fast_ordering(
                        board,
                        rem,
                        second,
                        tree::MIDGAME_TT_PRIORITY,
                        hist_side,
                    )?;
                } else {
                    let st: &EvalState = ensure_st!();
                    let ord_depth = if node_contended {
                        spec.depth.min(14)
                    } else {
                        spec.depth
                    };
                    for cand in rem.iter_mut() {
                        let bit = cand.square.bit();
                        let child = board.after_known_move(bit, cand.flips);
                        let mut ord = self
                            .midgame_ordering(st, child, bit, cand.flips, alpha, ord_depth)?
                            + (self.end_cache.history_score(hist_side, cand.square.index()) >> 4);
                        if cand.square.index() == second {
                            ord += tree::MIDGAME_TT_PRIORITY / 2;
                        }
                        cand.ordering = ord;
                    }
                }
            } else if empties <= LOCAL_END_MAX + 1
                && (!selective || (self.runtime.exact_preparation && !cut_node))
            {
                self.score_fast_ordering(board, rem, second, tree::ORDERING_TT, hist_side)?;
            } else {
                let skip_eval_ordering = !(selective && !self.runtime.exact_preparation)
                    && !cut_node
                    && (tt_move_tried || tt_move_deferred || {
                        let st: &EvalState = ensure_st!();
                        let use_pen = selective
                            || !self.runtime.model.has_ord16()
                            || empties >= super::ordering::ORD16_EXACT_EMPTIES_THRESHOLD;
                        let eval = self.evaluate_mode(board, st, use_pen);
                        eval + 10 < alpha
                    });
                if skip_eval_ordering {
                    self.score_mobility_only(board, rem, second)?;
                } else {
                    let st: &EvalState = ensure_st!();
                    // 単独選択終盤の競合 All-node（`active_count >= 2`）では先着スレッドが通常の
                    // 深いオーダリングを実行しているため、後続スレッドは 1 段階浅いオーダリング深さ
                    // （`d6→d4, d4→d2, d3/d2→d1`）へ抑えて重複コストを削る。
                    // Cut-node は TT 最善手品質（特に `e40 85%`）を保つため通常深さを維持する。
                    let sel_contended_all = standalone_selective
                        && !cut_node
                        && in_flight.active_count(in_flight_hash(board, spec)) >= 2;
                    // `empties >= 20` の単独選択終盤は 1 手あたり `d=2〜6` のオーダリング探索が重いため、
                    // 候補手間で親 TT カット・エポック終了・祖先 TT 巻き戻しを確認して無駄な継続を防ぐ。
                    let check_mid_order = standalone_selective && empties >= 20;
                    let ord_empties = if sel_contended_all {
                        match empties {
                            36.. => 30,
                            30..=35 => 24,
                            20..=29 => 19,
                            _ => empties,
                        }
                    } else {
                        empties
                    };
                    for (ci, cand) in rem.iter_mut().enumerate() {
                        if check_mid_order && ci > 0 {
                            if self.abdada_aborted() {
                                self.abdada.ancestors.pop(saved_anc);
                                return Err(Aborted);
                            }
                            if let Some(score) = self.parent_tt_cutoff(parent_tt) {
                                self.abdada.ancestors.pop(saved_anc);
                                return Ok(score);
                            }
                            if empties >= 25
                                && (!self.abdada.ancestors.is_empty()
                                    || self.abdada.speculation.is_some())
                                && self.abdada.ancestors.is_check_due(self.stats.nodes)
                                && self.check_abdada_unwind(store_quality, true)
                            {
                                let anc_score = self.abdada.ancestors.pop(saved_anc);
                                return Ok(anc_score.unwrap_or(0));
                            }
                        }
                        let bit = cand.square.bit();
                        let child = board.after_known_move(bit, cand.flips);
                        let mut ord = self.narrow_endgame_ordering(
                            st,
                            child,
                            bit,
                            cand.flips,
                            ord_empties,
                            alpha,
                        )?;
                        if selective {
                            ord +=
                                self.end_cache.history_score(hist_side, cand.square.index()) >> 4;
                        }
                        if cand.square.index() == second {
                            ord += if selective {
                                tree::ORDERING_TT / 2
                            } else {
                                256
                            };
                        }
                        cand.ordering = ord;
                    }
                }
            }
            // All-node や逆順競合分割では全候補を降順ソートして添字アクセスできるようにします。
            if !cut_node {
                for i in 1..remaining_count {
                    let key = rem[i];
                    let mut j = i;
                    while j > 0 && rem[j - 1].ordering < key.ordering {
                        rem[j] = rem[j - 1];
                        j -= 1;
                    }
                    rem[j] = key;
                }
            }
        }

        // オーダリング後に親 TT が他スレッドで解決していれば即カット
        let post_order_min = if exact {
            POST_ORDER_PARENT_CUTOFF_DEPTH
        } else {
            MIDGAME_ANCESTOR_MIN_DEPTH
        };
        if depth_key >= post_order_min
            && let Some(score) = self.parent_tt_cutoff(parent_tt)
        {
            self.abdada.ancestors.pop(saved_anc);
            return Ok(score);
        }

        let can_lmr = !exact
            && spec.probcut
            && !spec.strict_probcut
            && selective
            && self.quality_override == 0
            && !self.abdada.in_shallow;
        // 3. 第 1 パス：未使用の候補手を優先探索し、他スレッド探索中は `deferred` へ退避
        let cut_speculation =
            cut_node && selective && exact && empties <= SELECTIVE_CUT_DEFER_MAX_DEPTH;
        let reverse_contended = joined_contended && remaining_count > 1;
        let base_move_index = raw_count - remaining_count;
        let child_key = depth_key - 1;
        let mut cut_found = false;

        for step in 0..remaining_count {
            let idx = if reverse_contended {
                remaining_count - 1 - step
            } else {
                if cut_node && remaining_count - step > 1 {
                    tree::pick_best(rem, step);
                }
                step
            };
            let cand = rem[idx];
            let child_board = board.after_known_move(cand.square.bit(), cand.flips);
            let child_hash = in_flight_hash(child_board, child_spec);

            let can_defer = tt_move_tried
                || tt_move_deferred
                || step > 0
                || (all_node && (!exact || empties <= spec_defer_max))
                || cut_speculation;

            let (_claim, contended) = if can_defer {
                match in_flight.claim_fresh(child_hash) {
                    FreshClaim::Acquired(c) => (c, false),
                    FreshClaim::Busy => {
                        deferred.push(idx, child_hash);
                        continue;
                    }
                }
            } else if (exact && empties <= self.abdada.leaf_depth + 1)
                || (!exact && spec.depth == self.abdada.defer_depth)
            {
                if in_flight.active_count(child_hash) != 0
                    && let Some(cut_score) = self.wait_busy_leaf_nws(
                        in_flight,
                        parent_tt,
                        child_board,
                        child_hash,
                        child_spec,
                    )?
                {
                    self.abdada.ancestors.pop(saved_anc);
                    return Ok(cut_score);
                }
                let c = match in_flight.claim_fresh(child_hash) {
                    FreshClaim::Acquired(c) => c,
                    FreshClaim::Busy => in_flight.enter(child_hash),
                };
                (c, false)
            } else if exact && empties <= self.abdada.defer_depth {
                let contended = in_flight.active_count(child_hash) != 0;
                (in_flight.enter(child_hash), contended)
            } else if (exact && empties >= DEEP_ELDEST_CLAIM_DEPTH)
                || (!exact && spec.depth >= MIDGAME_DEEP_ELDEST_CLAIM_DEPTH)
            {
                (in_flight.enter(child_hash), false)
            } else {
                (Claim::untracked(), false)
            };

            let child_state = if update_child_eval {
                Some(ensure_st!().played(cand.square.bit(), cand.flips))
            } else {
                None
            };
            let move_index = base_move_index + idx;
            let lmr_r = if can_lmr {
                tree::midgame_lmr_reduction(
                    spec.depth,
                    move_index,
                    raw_count,
                    !self.runtime.endgame_job,
                )
            } else {
                0
            };
            let score = self.search_nws_child_abdada(NwsChildSearch {
                board: child_board,
                state: child_state.as_ref(),
                beta,
                spec: child_spec,
                cut_node,
                lmr_r,
                do_split: exact && cut_node && contended,
                child_key,
            })?;
            drop(_claim);
            check_unwind!();
            if score > best_score {
                best_score = score;
                if score >= beta {
                    self.stats.beta_cuts += 1;
                    best_sq = cand.square.index();
                    if !exact || selective {
                        let failed = if reverse_contended {
                            &rem[idx + 1..remaining_count]
                        } else {
                            &rem[..step]
                        };
                        self.end_cache.record_cutoff(
                            usize::from(empties & 1),
                            best_sq,
                            i32::from(spec.depth.min(20)) * 24,
                            failed.iter().map(|c| c.square.index()),
                        );
                    }
                    cut_found = true;
                    break;
                }
            }
        }

        // 4. 第 2 パス：後回しにした候補手を探索者数が少ない順に探索（TT 再照会つき）
        if !cut_found && !deferred.is_empty() {
            if let Some(score) = self.parent_tt_cutoff(parent_tt) {
                self.abdada.ancestors.pop(saved_anc);
                return Ok(score);
            }
            let wait_limit = if exact {
                LEAF_WAIT_LIMIT
            } else {
                MIDGAME_LEAF_WAIT_LIMIT
            };
            while !deferred.is_empty() {
                let (idx, child_hash) = {
                    let mut waiter = LeafWaiter::new();
                    loop {
                        let (slot, active) =
                            deferred.select_least_loaded(in_flight, self.abdada.thread_id);
                        let no_wait = if exact {
                            active == 0
                                || child_key >= self.abdada.defer_depth
                                || (cut_node && child_key > self.abdada.leaf_depth)
                        } else {
                            // 中盤の `child_depth == 4`（`defer_depth - 1`）はシリアル実行の TT 書き込み葉のため、
                            // 最大 30 µs 待機して他スレッドの TT 結果を回収し重複探索を抑える。
                            active == 0 || child_key >= self.abdada.defer_depth
                        };
                        if no_wait {
                            break deferred.take(slot);
                        }
                        if waiter.should_poll() {
                            if self.abdada_aborted() {
                                self.abdada.ancestors.pop(saved_anc);
                                return Err(Aborted);
                            }
                            if let Some(score) = self.parent_tt_cutoff(parent_tt) {
                                self.abdada.ancestors.pop(saved_anc);
                                return Ok(score);
                            }
                            if waiter.is_expired_limit(wait_limit) {
                                break deferred.take(slot);
                            }
                        }
                        std::hint::spin_loop();
                    }
                };
                let cand = rem[idx];
                let child_board = board.after_known_move(cand.square.bit(), cand.flips);
                let move_index = base_move_index + idx;
                let lmr_r = if can_lmr {
                    tree::midgame_lmr_reduction(
                        spec.depth,
                        move_index,
                        raw_count,
                        !self.runtime.endgame_job,
                    )
                } else {
                    0
                };

                // 他スレッドが既に子 TT を書き込んでいれば即回収する。
                // 中盤 LMR 対象手（`lmr_r > 0`）は縮小深さで fail-low した TT エントリも有効なため、
                // `reduced_spec` で上界 `upper <= alpha` を満たしていれば再探索と EvalState 更新を省く。
                if let Some(entry) = self.runtime.table.get(child_board) {
                    if tree::entry_fits(entry, child_spec, store_quality) {
                        let lower = -i32::from(entry.upper);
                        let upper = -i32::from(entry.lower);
                        if lower >= beta {
                            self.stats.tt_cuts += 1;
                            best_score = lower;
                            best_sq = cand.square.index();
                            break;
                        }
                        if upper <= alpha {
                            self.stats.tt_cuts += 1;
                            if upper > best_score {
                                best_score = upper;
                            }
                            continue;
                        }
                    } else if lmr_r > 0 {
                        let reduced_spec = SearchSpec {
                            depth: child_spec.depth.saturating_sub(lmr_r),
                            ..child_spec
                        };
                        if tree::entry_fits(entry, reduced_spec, store_quality) {
                            let upper = -i32::from(entry.lower);
                            if upper <= alpha {
                                self.stats.tt_cuts += 1;
                                if upper > best_score {
                                    best_score = upper;
                                }
                                continue;
                            }
                        }
                    }
                }

                let contended = exact
                    && child_key < self.abdada.defer_depth
                    && child_key > self.abdada.leaf_depth
                    && in_flight.active_count(child_hash) != 0;
                let _claim = in_flight.enter(child_hash);
                let child_state = if update_child_eval {
                    Some(ensure_st!().played(cand.square.bit(), cand.flips))
                } else {
                    None
                };
                let score = self.search_nws_child_abdada(NwsChildSearch {
                    board: child_board,
                    state: child_state.as_ref(),
                    beta,
                    spec: child_spec,
                    cut_node,
                    lmr_r,
                    do_split: exact && cut_node && contended,
                    child_key,
                })?;
                drop(_claim);
                check_unwind!();
                if score > best_score {
                    best_score = score;
                    if score >= beta {
                        self.stats.beta_cuts += 1;
                        best_sq = cand.square.index();
                        if !exact || selective {
                            self.end_cache.record_cutoff(
                                usize::from(empties & 1),
                                best_sq,
                                i32::from(spec.depth.min(20)) * 24,
                                std::iter::empty(),
                            );
                        }
                        break;
                    }
                }
            }
        }

        self.abdada.ancestors.pop(saved_anc);
        if self.abdada_aborted() {
            return Err(Aborted);
        }
        let final_score = best_score.max(skipped_upper).max(known_lower);
        let store_sq = if final_score >= beta { best_sq } else { 64 };
        self.store_nws_caches(
            mid_slot,
            tt_idx,
            tt_sig,
            board,
            final_score,
            alpha,
            beta,
            store_sq,
            spec,
            store_quality,
        );
        Ok(final_score)
    }

    /// 内部 PV（広域窓）ノードの候補手を整列して共通 PV ABDADA ループへ委譲します。
    pub(super) fn node_search_moves_abdada(
        &mut self,
        args: NodePvAbdadaArgs<'_>,
    ) -> Result<Line, Aborted> {
        let NodePvAbdadaArgs {
            position,
            candidates,
            window,
            alpha,
            beta,
            search_alpha,
            known_lower,
            skipped_upper,
            spec,
            child_spec,
            quality,
            tt_move,
            second,
        } = args;

        // TT 手があれば先頭へ移動し、残り候補をオーダリングして降順ソートします。
        let has_tt = if let Some(idx) = candidates.iter().position(|c| c.square.index() == tt_move)
        {
            candidates.swap(0, idx);
            true
        } else {
            false
        };
        let order_start = usize::from(has_tt);
        if candidates.len() - order_start > 1 {
            self.score_moves(
                position,
                &mut candidates[order_start..],
                alpha,
                beta,
                spec,
                second,
            )?;
            for i in (order_start + 1)..candidates.len() {
                let key = candidates[i];
                let mut j = i;
                while j > order_start && candidates[j - 1].ordering < key.ordering {
                    candidates[j] = candidates[j - 1];
                    j -= 1;
                }
                candidates[j] = key;
            }
        }

        self.pv_search_moves_abdada(PvAbdadaArgs {
            position,
            candidates,
            alpha,
            beta,
            spec,
            child_spec,
            quality,
            tt_store: Some(PvTtStore {
                window,
                search_alpha,
                known_lower,
                skipped_upper,
            }),
        })
    }

    /// ルートおよび内部 PV（広域窓）ノードで共有する Simplified ABDADA 探索ループです。
    pub(super) fn pv_search_moves_abdada(
        &mut self,
        args: PvAbdadaArgs<'_>,
    ) -> Result<Line, Aborted> {
        let PvAbdadaArgs {
            position,
            candidates,
            mut alpha,
            beta,
            spec,
            child_spec,
            quality,
            tt_store,
        } = args;
        let board = position.board;
        let empties = board.empty_count();
        // SAFETY: `self.abdada.active` の間は `self.runtime.in_flight` が不変に生存し続ける。
        let in_flight: &InFlightTable = unsafe { &*self.abdada.in_flight_raw() };

        let standalone_selective = spec.exact && quality != 0 && !self.runtime.exact_preparation;
        let cap = pv_eldest_cap(spec, empties, self.runtime.threads, standalone_selective);
        // 中盤の Aspiration 窓（`alpha > -64 && beta < 64`）では、長男上限を超えたスレッドが
        // 窓中央 `(alpha + beta).div_euclid(2)`（前回予測値）で兄弟を投機探索する。
        // 単独選択終盤でも同様に、`beta - alpha > 2` の広い窓で偶数予測中心の兄弟投機を有効化する。
        let pv_guess = if spec.exact {
            if standalone_selective {
                unique_even_score(alpha, beta).or_else(|| selective_even_guess(alpha, beta))
            } else {
                unique_even_score(alpha, beta)
            }
        } else {
            (alpha > -64 && beta < 64).then_some((alpha + beta).div_euclid(2))
        };
        let is_null_window = beta - alpha == 1;

        let finish_beta_cut = |ctx: &mut Context, mut line: Line| -> Result<Line, Aborted> {
            ctx.stats.beta_cuts += 1;
            if let Some(tt) = tt_store {
                line.score = line.score.max(tt.known_lower);
                ctx.store_node_line(board, &line, tt.window, tt.search_alpha, spec, quality);
            }
            Ok(line)
        };

        let eldest_cand = candidates[0];
        let eldest_board = board.after_known_move(eldest_cand.square.bit(), eldest_cand.flips);
        let eldest_hash = in_flight_hash(eldest_board, child_spec);
        let (eldest_idx, eldest_sig) = self.runtime.table.slot(eldest_board);

        let mut best = Line::leaf(-65);
        let mut deferred = DeferredMoves::new();
        let mut eldest_deferred = false;

        if !is_null_window && pv_guess.is_some() && in_flight.active_count(eldest_hash) >= cap {
            eldest_deferred = true;
        } else {
            let _claim = if pv_guess.is_some() || is_null_window {
                in_flight.enter(eldest_hash)
            } else {
                Claim::untracked()
            };
            let line = if is_null_window {
                let child_state = if self.child_needs_eval_nws(board, spec.exact) {
                    Some(
                        position
                            .state
                            .played(eldest_cand.square.bit(), eldest_cand.flips),
                    )
                } else {
                    None
                };
                let score =
                    -self.nws_node(eldest_board, child_state.as_ref(), -beta, child_spec, true)?;
                single_move_line(eldest_cand.action(), score)
            } else {
                let child = self.node(eldest_cand.child(position), -beta, -alpha, child_spec)?;
                Line::prepend(eldest_cand.action(), &child)
            };
            drop(_claim);
            if self.abdada_aborted() {
                return Err(Aborted);
            }
            best = line;
            alpha = alpha.max(best.score);
            if alpha >= beta {
                return finish_beta_cut(self, best);
            }
        }

        let eldest_target = SpeculationTarget {
            eldest_idx,
            eldest_sig,
            eldest_hash,
            eldest_depth: child_spec.depth,
            eldest_exact: child_spec.exact,
            eldest_alpha: -beta,
            eldest_beta: -alpha,
        };

        for (idx, &cand) in candidates.iter().enumerate().skip(1) {
            if self.abdada_aborted() {
                return Err(Aborted);
            }
            let child_board = board.after_known_move(cand.square.bit(), cand.flips);
            let child_hash = in_flight_hash(child_board, child_spec);

            if eldest_deferred {
                deferred.push(idx, child_hash);
                if let Some(guess) = pv_guess
                    && in_flight.active_count(eldest_hash) != 0
                    && !eldest_tt_resolved(&self.runtime.table, &eldest_target, quality)
                    && let FreshClaim::Acquired(_claim) = in_flight.claim_fresh(child_hash)
                {
                    let saved = self.abdada.speculation.replace(eldest_target);
                    let child_state = if self.child_needs_eval_nws(board, spec.exact) {
                        Some(position.state.played(cand.square.bit(), cand.flips))
                    } else {
                        None
                    };
                    let res = self.nws_node(
                        child_board,
                        child_state.as_ref(),
                        -guess - 1,
                        child_spec,
                        true,
                    );
                    let unwound = self.abdada.ancestors.is_unwinding();
                    self.abdada.ancestors.clear_speculation_unwind();
                    self.abdada.speculation = saved;
                    let child_score = res?;
                    if self.abdada_aborted() {
                        return Err(Aborted);
                    }
                    // 巻き戻しなしで `-child_score >= beta` が成立したら
                    // 長男の完了を待たずに PV ベータカットを即確定できる。
                    if !unwound && -child_score >= beta {
                        return finish_beta_cut(
                            self,
                            single_move_line(cand.action(), -child_score),
                        );
                    }
                }
                continue;
            }

            match in_flight.claim_fresh(child_hash) {
                FreshClaim::Busy => {
                    deferred.push(idx, child_hash);
                }
                FreshClaim::Acquired(claim) => {
                    let line =
                        self.sibling(position, cand, (alpha, beta), child_spec, true, Some(claim))?;
                    if self.abdada_aborted() {
                        return Err(Aborted);
                    }
                    if line.score > best.score {
                        best = line;
                    }
                    alpha = alpha.max(best.score);
                    if alpha >= beta {
                        return finish_beta_cut(self, best);
                    }
                }
            }
        }

        if eldest_deferred {
            let tt_hit = self
                .runtime
                .table
                .get_slot(eldest_idx, eldest_sig)
                .filter(|&e| tree::entry_fits(e, child_spec, quality));
            let mut resolved = None;
            if let Some(e) = tt_hit {
                let score_lo = -i32::from(e.upper);
                let score_hi = -i32::from(e.lower);
                if score_lo >= beta || e.lower == e.upper {
                    resolved = Some(score_lo);
                } else if score_hi <= alpha {
                    resolved = Some(score_hi);
                }
            }
            best = if let Some(score) = resolved {
                single_move_line(eldest_cand.action(), score)
            } else {
                let _claim = in_flight.enter(eldest_hash);
                let child = self.node(eldest_cand.child(position), -beta, -alpha, child_spec)?;
                Line::prepend(eldest_cand.action(), &child)
            };
            if self.abdada_aborted() {
                return Err(Aborted);
            }
            alpha = alpha.max(best.score);
            if alpha >= beta {
                return finish_beta_cut(self, best);
            }
        }

        while !deferred.is_empty() {
            if self.abdada_aborted() {
                return Err(Aborted);
            }
            let (slot, _) = deferred.select_least_loaded(in_flight, self.abdada.thread_id);
            let (idx, child_hash) = deferred.take(slot);
            let cand = candidates[idx];
            let child_board = board.after_known_move(cand.square.bit(), cand.flips);

            if let Some(entry) = self.runtime.table.get(child_board)
                && tree::entry_fits(entry, child_spec, quality)
            {
                let score_lo = -i32::from(entry.upper);
                let score_hi = -i32::from(entry.lower);
                if score_lo >= beta {
                    self.stats.tt_cuts += 1;
                    let mut line = single_move_line(cand.action(), score_lo);
                    if let Some(tt) = tt_store {
                        line.score = line.score.max(tt.known_lower);
                        self.store_node_line(
                            board,
                            &line,
                            tt.window,
                            tt.search_alpha,
                            spec,
                            quality,
                        );
                    }
                    return Ok(line);
                }
                if score_hi <= alpha {
                    if score_hi > best.score {
                        best = single_move_line(cand.action(), score_hi);
                    }
                    continue;
                }
                if entry.lower == entry.upper {
                    let line = single_move_line(cand.action(), score_lo);
                    if line.score > best.score {
                        best = line;
                    }
                    alpha = alpha.max(best.score);
                    if alpha >= beta {
                        return finish_beta_cut(self, best);
                    }
                    continue;
                }
            }

            let claim = in_flight.enter(child_hash);
            let line =
                self.sibling(position, cand, (alpha, beta), child_spec, true, Some(claim))?;
            if self.abdada_aborted() {
                return Err(Aborted);
            }
            if line.score > best.score {
                best = line;
            }
            alpha = alpha.max(best.score);
            if alpha >= beta {
                return finish_beta_cut(self, best);
            }
        }

        if self.abdada_aborted() {
            return Err(Aborted);
        }
        if let Some(tt) = tt_store {
            if tt.skipped_upper > best.score {
                best = Line::leaf(tt.skipped_upper);
            }
            best.score = best.score.max(tt.known_lower);
            self.store_node_line(board, &best, tt.window, tt.search_alpha, spec, quality);
        }
        Ok(best)
    }
}
