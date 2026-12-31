//! Linux 2 MiB THP アラインメント対応の読み取り中心連続配列（[`HugeSlice`]）です。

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
        let (layout, use_huge) = crate::memory::hugepage_layout(
            bytes,
            64.max(std::mem::align_of::<T>()),
            crate::memory::HUGE_PAGE_BYTES,
            true,
        )
        .expect("valid HugeSlice layout");
        // SAFETY: `layout.size() > 0` です。直後に `0..len` を `fill` で初期化します。
        let raw = unsafe { std::alloc::alloc(layout) };
        let Some(ptr) = std::ptr::NonNull::new(raw.cast::<T>()) else {
            std::alloc::handle_alloc_error(layout);
        };
        if use_huge {
            // SAFETY: `ptr` は `layout.size()` バイトの有効な領域を指します。
            unsafe {
                crate::memory::advise_hugepage(ptr.as_ptr().cast(), layout.size());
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

impl HugeSlice<i8> {
    /// 切り詰めた不正入力による大容量事前確保を防ぐため、先頭チャンク（最大 1 MiB）の読み込みで
    /// ストリームの実データ存在を確認してから `HugeSlice<i8>` を確保し、残りを読み込みます。
    pub(super) fn read_exact_i8(
        mut input: impl std::io::Read,
        n_emb: usize,
        tail_pad: usize,
    ) -> std::io::Result<Self> {
        const PROBE_BYTES: usize = 1024 * 1024;
        let probe_len = n_emb.min(PROBE_BYTES);
        let mut probe = vec![0u8; probe_len];
        input.read_exact(&mut probe)?;
        let total = n_emb
            .checked_add(tail_pad)
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "size overflow"))?;
        let mut emb = Self::new_filled(total, 0i8);
        {
            let slice = &mut emb.as_mut_slice()[..n_emb];
            // SAFETY: `&mut [i8]` と `&mut [u8]` は同一サイズ・アラインメント 1 のバイト列です。
            let bytes =
                unsafe { std::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<u8>(), n_emb) };
            bytes[..probe_len].copy_from_slice(&probe);
            if n_emb > probe_len {
                input.read_exact(&mut bytes[probe_len..])?;
            }
        }
        Ok(emb)
    }

    /// スライス入力から残りバイト数を事前検証したうえで `HugeSlice<i8>` へコピーします。
    pub(super) fn from_slice_i8(
        input: &mut &[u8],
        n_emb: usize,
        tail_pad: usize,
    ) -> std::io::Result<Self> {
        if input.len() < n_emb {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "truncated embedding table",
            ));
        }
        let total = n_emb
            .checked_add(tail_pad)
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "size overflow"))?;
        let mut emb = Self::new_filled(total, 0i8);
        {
            let slice = &mut emb.as_mut_slice()[..n_emb];
            // SAFETY: `&mut [i8]` と `&mut [u8]` は同一サイズ・アラインメント 1 のバイト列です。
            let bytes =
                unsafe { std::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<u8>(), n_emb) };
            bytes.copy_from_slice(&input[..n_emb]);
        }
        *input = &input[n_emb..];
        Ok(emb)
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
