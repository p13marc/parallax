//! Retry delays, shared by every element that reconnects.

use std::time::Duration;

/// The delay before retry `attempt` (0-based): exponential, capped, with
/// **full jitter**.
///
/// The base doubles per attempt from `initial` up to `max`, and the delay is
/// a uniform draw from `[0, base)` rather than the base itself. A rack of
/// cameras behind one switch — or every viewer of one stream behind one CDN
/// edge — lose their connection at the same instant; exponential backoff
/// alone keeps them synchronised and they retry in a thundering herd,
/// forever. Jitter is what spreads them out.
///
/// The randomness comes from the clock's nanosecond field rather than a
/// `rand` dependency: this picks a sleep duration, not a key.
///
/// Written for `RtspSrc`'s reconnect (#206) and lifted here when `HlsSrc`
/// needed the same ladder for a playlist that stops answering (#345).
pub(crate) fn full_jitter(initial: Duration, max: Duration, attempt: u32) -> Duration {
    let capped = initial
        .saturating_mul(1u32.checked_shl(attempt.min(31)).unwrap_or(u32::MAX))
        .min(max);
    let nanos = capped.as_nanos() as u64;
    if nanos == 0 {
        return Duration::ZERO;
    }
    let entropy = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos() as u64)
        .unwrap_or(0);
    Duration::from_nanos(entropy % nanos)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ladder_doubles_to_its_ceiling_and_stays_under_it() {
        let (initial, max) = (Duration::from_millis(500), Duration::from_secs(30));
        for attempt in 0..40 {
            let ceiling = initial
                .saturating_mul(1u32.checked_shl(attempt.min(31)).unwrap_or(u32::MAX))
                .min(max);
            for _ in 0..20 {
                assert!(full_jitter(initial, max, attempt) < ceiling);
            }
        }
        assert_eq!(full_jitter(Duration::ZERO, max, 3), Duration::ZERO);
    }
}
