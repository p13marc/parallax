//! Timing and rate control elements.
//!
//! - [`Delay`]: holds each buffer for a fixed time
//! - [`Throttle`]: drops buffers that arrive too soon
//! - [`RateLimiter`]: holds buffers back to a rate
//!
//! `Delay` and `RateLimiter` are [`AsyncTransform`](crate::element::AsyncTransform)s:
//! they wait on the tokio timer, never on the thread (#573).

mod delay;
mod rate_limiter;
mod throttle;

pub use delay::{Delay, DelayStats};
pub use rate_limiter::{RateLimitMode, RateLimiter};
pub use throttle::{Throttle, ThrottleControl, ThrottleStats};
