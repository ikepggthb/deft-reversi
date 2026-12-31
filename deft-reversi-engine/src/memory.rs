//! Linux 2 MiB Transparent Huge Pages（THP）アラインメントおよび `madvise` ヘルパーです。
//!
//! 共有置換表（[`crate::transposition`]）・評価テーブル（`HugeSlice`）・ローカル Deep キャッシュが
//! 同一の 2 MiB アラインメントおよび `MADV_HUGEPAGE` 発行ロジックを共有することで、
//! 生の `extern "C" { fn madvise(...) }` 宣言を 1 箇所へ集約します。

use std::alloc::Layout;

/// x86_64 Linux の 2 MiB ヒュージページサイズ（バイト）です。
pub(crate) const HUGE_PAGE_BYTES: usize = 2 * 1024 * 1024;

/// 必要サイズ `bytes` に対するメモリレイアウトと、THP ヒントを付与すべきかを返します。
///
/// - `bytes >= min_huge_bytes` かつ x86_64 Linux の場合に 2 MiB 境界へ整列します。
/// - `round_up` が `true` のときは割当サイズも 2 MiB 単位へ切り上げます。
pub(crate) fn hugepage_layout(
    bytes: usize,
    min_align: usize,
    min_huge_bytes: usize,
    round_up: bool,
) -> Result<(Layout, bool), &'static str> {
    let use_huge =
        cfg!(target_arch = "x86_64") && cfg!(target_os = "linux") && bytes >= min_huge_bytes;
    let alloc_bytes = if use_huge && round_up {
        bytes
            .checked_add(HUGE_PAGE_BYTES - 1)
            .ok_or("hugepage size overflow")?
            & !(HUGE_PAGE_BYTES - 1)
    } else {
        bytes
    };
    let align = if use_huge {
        HUGE_PAGE_BYTES.max(min_align)
    } else {
        min_align
    };
    let layout = Layout::from_size_align(alloc_bytes, align).map_err(|_| "invalid layout")?;
    Ok((layout, use_huge))
}

/// 確保済み領域 `[ptr, ptr + bytes)` に Linux `MADV_HUGEPAGE` ヒントを付与します。
///
/// Linux 以外では何もしません。`madvise` の失敗は無視して安全です。
///
/// # Safety
/// `ptr` は `bytes` バイト以上の有効な確保済みメモリ領域の先頭を指している必要があります。
#[inline]
pub(crate) unsafe fn advise_hugepage(ptr: *mut u8, bytes: usize) {
    #[cfg(target_os = "linux")]
    {
        const MADV_HUGEPAGE: i32 = 14;
        unsafe extern "C" {
            fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: i32) -> i32;
        }
        // SAFETY: 呼び出し側が `[ptr, ptr + bytes)` の有効性を保証しており、失敗時は無害です。
        unsafe {
            let _ = madvise(ptr.cast(), bytes, MADV_HUGEPAGE);
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptr, bytes);
    }
}
