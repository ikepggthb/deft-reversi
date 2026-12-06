//! 探索の経過時間と制限時間の計測に使う時刻型です。
//!
//! ブラウザ向けの `wasm32-unknown-unknown` では `std::time::Instant::now()` がパニックするため、
//! `performance.now()` に基づく `web-time` の実装に切り替えます。
#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
pub(crate) use std::time::Instant;
#[cfg(all(target_family = "wasm", target_os = "unknown"))]
pub(crate) use web_time::Instant;
