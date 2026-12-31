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

mod nws;
mod pv;
mod session;
mod table;

pub(super) use nws::{NwsAbdadaArgs, ParentTt};
pub(super) use pv::{NodePvAbdadaArgs, PvAbdadaArgs};
pub(super) use session::{
    ANCESTOR_MIN_DEPTH, AbdadaSession, AbdadaSessionGuard, AbdadaState, SpeculationTarget,
    eldest_tt_resolved,
};
pub(super) use table::{
    Claim, DeferredMoves, FreshClaim, InFlightTable, LeafWaiter, in_flight_hash,
};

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
