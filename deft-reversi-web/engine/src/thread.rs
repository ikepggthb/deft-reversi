//! 探索スレッドの起動です（Web 版用）。
//!
//! 共有メモリ（`atomics`）を有効にした wasm32 のビルドでは `std::thread::spawn` が使えません。
//! そこで起動するクロージャをメモリに置き、そのアドレスをバインディングが [`set_spawn_hook`] で登録した関数へ渡します。
//! バインディングは同じモジュールと同じメモリで Web Worker を立ち上げ、その中で [`run`] を呼びます。
//! それ以外のビルドでは `std::thread` をそのまま使います。

/// 起動したスレッドの終了を待つためのハンドルです。
pub(crate) struct JoinHandle(imp::Handle);

impl JoinHandle {
    /// スレッドの終了を待ちます。
    pub(crate) fn join(self) {
        imp::join(self.0);
    }
}

/// `name` という名前で、`stack_size` バイトのスタックを持つスレッドを起動します。
pub(crate) fn spawn(
    name: String,
    stack_size: usize,
    f: impl FnOnce() + Send + 'static,
) -> std::io::Result<JoinHandle> {
    imp::spawn(name, stack_size, Box::new(f)).map(JoinHandle)
}

#[cfg(not(all(target_family = "wasm", target_feature = "atomics")))]
mod imp {
    pub(super) type Handle = std::thread::JoinHandle<()>;

    pub(super) fn spawn(
        name: String,
        stack_size: usize,
        f: Box<dyn FnOnce() + Send>,
    ) -> std::io::Result<Handle> {
        std::thread::Builder::new()
            .name(name)
            .stack_size(stack_size)
            .spawn(f)
    }

    pub(super) fn join(handle: Handle) {
        let _ = handle.join();
    }
}

#[cfg(all(target_family = "wasm", target_feature = "atomics"))]
mod imp {
    use crate::parallel::lock;
    use std::sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicUsize, Ordering},
    };

    /// スレッドの終わりを知らせる旗です。
    #[derive(Default)]
    pub(super) struct Done {
        finished: Mutex<bool>,
        ready: Condvar,
    }

    pub(super) type Handle = Arc<Done>;

    /// Worker に渡す起動内容です。アドレスにして渡し、[`super::run`] で取り戻します。
    pub(super) struct Start {
        pub(super) f: Box<dyn FnOnce() + Send>,
        pub(super) done: Arc<Done>,
    }

    /// 登録された起動関数のアドレスです（0 なら未登録）。
    pub(super) static HOOK: AtomicUsize = AtomicUsize::new(0);

    pub(super) fn spawn(
        _name: String,
        // スタックは Worker を立ち上げるときにバインディングが確保します。
        _stack_size: usize,
        f: Box<dyn FnOnce() + Send>,
    ) -> std::io::Result<Handle> {
        let hook = HOOK.load(Ordering::Acquire);
        if hook == 0 {
            return Err(std::io::Error::other("no thread spawner is registered"));
        }
        // SAFETY: 0 以外の値は `set_spawn_hook` が `fn(usize) -> bool` から作ったものだけです。
        let hook = unsafe { std::mem::transmute::<usize, fn(usize) -> bool>(hook) };
        let done = Arc::new(Done::default());
        let start = Box::into_raw(Box::new(Start {
            f,
            done: done.clone(),
        }));
        if hook(start as usize) {
            Ok(done)
        } else {
            // SAFETY: 起動できなかったので、`start` はどこにも渡っていません。
            drop(unsafe { Box::from_raw(start) });
            Err(std::io::Error::other("could not start a worker thread"))
        }
    }

    pub(super) fn join(handle: Handle) {
        let mut finished = lock(&handle.finished);
        while !*finished {
            finished = handle
                .ready
                .wait(finished)
                .unwrap_or_else(|p| p.into_inner());
        }
    }

    pub(super) fn finish(done: &Done) {
        *lock(&done.finished) = true;
        done.ready.notify_all();
    }
}

/// スレッドを起動する関数を登録します。関数は [`run`] に渡すアドレスを受け取り、起動できたかを返します。
/// `None` で解除します。共有メモリを使う wasm32 のビルドでだけ意味を持ちます。
pub fn set_spawn_hook(hook: Option<fn(usize) -> bool>) {
    #[cfg(all(target_family = "wasm", target_feature = "atomics"))]
    imp::HOOK.store(
        hook.map_or(0, |f| f as usize),
        std::sync::atomic::Ordering::Release,
    );
    #[cfg(not(all(target_family = "wasm", target_feature = "atomics")))]
    let _ = hook;
}

/// 起動関数が受け取ったアドレスのスレッドを、呼んだスレッドの上で最後まで実行します。
///
/// # Safety
///
/// `start` は [`set_spawn_hook`] で登録した関数が受け取ったアドレスで、一度だけ渡すこと。
pub unsafe fn run(start: usize) {
    #[cfg(all(target_family = "wasm", target_feature = "atomics"))]
    {
        // SAFETY: 呼び出し側の約束により、`start` は `imp::spawn` が作った `Start` です。
        let start = unsafe { Box::from_raw(start as *mut imp::Start) };
        let imp::Start { f, done } = *start;
        f();
        imp::finish(&done);
    }
    #[cfg(not(all(target_family = "wasm", target_feature = "atomics")))]
    let _ = start;
}
