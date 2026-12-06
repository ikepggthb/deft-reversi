//! 探索を外から止めるための問い合わせ先です（Web 版用）。
//!
//! ブラウザの Web Worker は探索中にメッセージを受け取れないため、メインスレッドは
//! SharedArrayBuffer に停止要求を書き込み、探索側はノード訪問の合間にそれを読みに行きます。
//! 読み方はバインディング側が [`set_hook`] で登録し、エンジンは中身を知りません。
use std::sync::atomic::{AtomicUsize, Ordering};

/// 登録された問い合わせ関数のアドレスです（0 なら未登録）。
static HOOK: AtomicUsize = AtomicUsize::new(0);

/// 停止要求の有無を返す関数を登録します。`None` で解除します。
pub fn set_hook(hook: Option<fn() -> bool>) {
    HOOK.store(hook.map_or(0, |f| f as usize), Ordering::Release);
}

/// 停止要求が出ているかを返します。
#[inline]
pub(crate) fn requested() -> bool {
    match HOOK.load(Ordering::Acquire) {
        0 => false,
        // SAFETY: 0 以外の値は `set_hook` が `fn() -> bool` から作ったものだけです。
        address => unsafe { std::mem::transmute::<usize, fn() -> bool>(address)() },
    }
}
