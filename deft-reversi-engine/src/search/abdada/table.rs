//! 4-way 探索中テーブル（[`InFlightTable`]）・後回し候補キュー（[`DeferredMoves`]）・葉待機（[`LeafWaiter`]）です。

use super::*;

/// 探索中テーブルのバケット数（2 のべき乗・各バケット 64B アラインで隣接偽共有を排除、計 512 KiB）です。
const IN_FLIGHT_BUCKETS: usize = 1 << 13;
/// 探索中テーブルの各バケットの連想度です（4 × 8B = 32B、64B 境界へ整列）。
const IN_FLIGHT_WAYS: usize = 4;
const IN_FLIGHT_EMPTY: u64 = 0;
const IN_FLIGHT_COUNT_MASK: u64 = 0xFF;
const IN_FLIGHT_TAG_MASK: u64 = !IN_FLIGHT_COUNT_MASK;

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
pub(in crate::search) fn in_flight_hash(board: Board, spec: SearchSpec) -> u64 {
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
pub(in crate::search) struct InFlightTable {
    buckets: Box<[InFlightBucket; IN_FLIGHT_BUCKETS]>,
}

impl InFlightTable {
    pub(in crate::search) fn new() -> Self {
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
    pub(in crate::search) fn active_count(&self, hash: u64) -> u8 {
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
    pub(in crate::search) fn claim_fresh(&self, hash: u64) -> FreshClaim<'_> {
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
    pub(in crate::search) fn enter(&self, hash: u64) -> Claim<'_> {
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
pub(in crate::search) struct Claim<'a> {
    slot: Option<(&'a AtomicU64, u64)>,
}

impl<'a> Claim<'a> {
    #[inline(always)]
    pub(in crate::search) const fn untracked() -> Self {
        Self { slot: None }
    }

    #[inline(always)]
    fn owned(slot: &'a AtomicU64, tag: u64) -> Self {
        Self {
            slot: Some((slot, tag)),
        }
    }

    #[inline(always)]
    pub(in crate::search) fn release(&mut self) {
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
pub(in crate::search) enum FreshClaim<'a> {
    Acquired(Claim<'a>),
    Busy,
}

/// 盤面の合法手数上限（合成盤面でも安全に収まる 64 手）。
const MAX_DEFERRED_MOVES: usize = 64;

/// 探索中だったため後回しにした兄弟候補のリストです。
pub(in crate::search) struct DeferredMoves {
    indices: [u8; MAX_DEFERRED_MOVES],
    hashes: [u64; MAX_DEFERRED_MOVES],
    len: u8,
}

impl DeferredMoves {
    #[inline(always)]
    pub(in crate::search) fn new() -> Self {
        Self {
            indices: [0; MAX_DEFERRED_MOVES],
            hashes: [0; MAX_DEFERRED_MOVES],
            len: 0,
        }
    }

    #[inline(always)]
    pub(in crate::search) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub(in crate::search) fn push(&mut self, move_idx: usize, hash: u64) {
        let len = usize::from(self.len);
        debug_assert!(len < MAX_DEFERRED_MOVES);
        self.indices[len] = move_idx as u8;
        self.hashes[len] = hash;
        self.len += 1;
    }

    /// 探索者数が最も少ない遅延手を選び `(slot, active_count)` を返します。
    /// 同数タイ時はスレッド ID に応じて走査開始位置をずらし、複数スレッドの同一手集中を防ぎます。
    #[inline(always)]
    pub(in crate::search) fn select_least_loaded(
        &self,
        table: &InFlightTable,
        thread_id: u8,
    ) -> (usize, u8) {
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
    pub(in crate::search) fn take(&mut self, slot: usize) -> (usize, u64) {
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
pub(in crate::search) struct LeafWaiter {
    spins: u32,
    start: Option<Instant>,
}

impl LeafWaiter {
    #[inline(always)]
    pub(in crate::search) fn new() -> Self {
        Self {
            spins: 0,
            start: None,
        }
    }

    #[inline(always)]
    pub(in crate::search) fn should_poll(&mut self) -> bool {
        self.spins += 1;
        self.spins.is_multiple_of(LEAF_WAIT_CHECK_INTERVAL)
    }

    #[inline(always)]
    pub(in crate::search) fn is_expired_limit(&mut self, limit: Duration) -> bool {
        self.start.get_or_insert_with(Instant::now).elapsed() > limit
    }
}
