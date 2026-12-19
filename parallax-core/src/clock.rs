//! [`ClockTime`]: the nanosecond timestamp every buffer, event and wire
//! schema carries. The clocks themselves live in the engine crate.

use std::time::Duration;

// ============================================================================
// ClockTime
// ============================================================================

/// Time in nanoseconds (8 bytes, Copy).
///
/// This is the fundamental time type in Parallax. It represents time as
/// nanoseconds since an arbitrary epoch (usually pipeline start).
///
/// # Special Values
///
/// - `ClockTime::ZERO`: Zero time
/// - `ClockTime::NONE`: Invalid/unset time (sentinel value)
/// - `ClockTime::MAX`: Maximum representable time
///
/// # Examples
///
/// ```rust
/// use parallax_core::clock::ClockTime;
///
/// let t1 = ClockTime::from_secs(1);
/// let t2 = ClockTime::from_millis(500);
/// let t3 = t1 + t2;
///
/// assert_eq!(t3.millis(), 1500);
/// assert_eq!(format!("{}", t3), "1.500s");
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct ClockTime(u64);

impl ClockTime {
    /// Zero time.
    pub const ZERO: Self = Self(0);

    /// Maximum representable time (one less than NONE sentinel).
    pub const MAX: Self = Self(u64::MAX - 1);

    /// Invalid/unset time (sentinel value).
    pub const NONE: Self = Self(u64::MAX);

    /// Create from nanoseconds.
    #[inline]
    pub const fn from_nanos(ns: u64) -> Self {
        Self(ns)
    }

    /// Nanoseconds past the representable range stop at [`MAX`](Self::MAX),
    /// as `saturating_add` does: `u64::MAX` is [`NONE`](Self::NONE), "unset",
    /// and a time too large to hold is still a time (#586).
    #[inline]
    const fn clamped(ns: u64) -> Self {
        if ns == u64::MAX { Self::MAX } else { Self(ns) }
    }

    /// Create from microseconds. Past the range, [`MAX`](Self::MAX).
    #[inline]
    pub const fn from_micros(us: u64) -> Self {
        Self::clamped(us.saturating_mul(1_000))
    }

    /// Create from milliseconds. Past the range, [`MAX`](Self::MAX).
    #[inline]
    pub const fn from_millis(ms: u64) -> Self {
        Self::clamped(ms.saturating_mul(1_000_000))
    }

    /// Create from seconds. Past the range, [`MAX`](Self::MAX).
    #[inline]
    pub const fn from_secs(s: u64) -> Self {
        Self::clamped(s.saturating_mul(1_000_000_000))
    }

    /// Create from seconds and nanoseconds. Past the range,
    /// [`MAX`](Self::MAX).
    #[inline]
    pub const fn from_secs_nanos(secs: u64, nanos: u32) -> Self {
        Self::clamped(
            secs.saturating_mul(1_000_000_000)
                .saturating_add(nanos as u64),
        )
    }

    /// Get as nanoseconds.
    #[inline]
    pub const fn nanos(self) -> u64 {
        self.0
    }

    /// Get as microseconds (truncated).
    #[inline]
    pub const fn micros(self) -> u64 {
        self.0 / 1_000
    }

    /// Get as milliseconds (truncated).
    #[inline]
    pub const fn millis(self) -> u64 {
        self.0 / 1_000_000
    }

    /// Get as seconds (truncated).
    #[inline]
    pub const fn secs(self) -> u64 {
        self.0 / 1_000_000_000
    }

    /// Get the nanoseconds part (0..999_999_999).
    #[inline]
    pub const fn subsec_nanos(self) -> u32 {
        (self.0 % 1_000_000_000) as u32
    }

    /// Check if this is the NONE sentinel value.
    #[inline]
    pub const fn is_none(self) -> bool {
        self.0 == u64::MAX
    }

    /// Check if this is a valid time (not NONE).
    #[inline]
    pub const fn is_some(self) -> bool {
        self.0 != u64::MAX
    }

    /// Convert to Option, returning None for the NONE sentinel.
    #[inline]
    pub const fn to_option(self) -> Option<Self> {
        if self.is_none() { None } else { Some(self) }
    }

    /// Saturating addition. Returns NONE if either operand is NONE.
    #[inline]
    pub const fn saturating_add(self, rhs: Self) -> Self {
        if self.is_none() || rhs.is_none() {
            return Self::NONE;
        }
        let result = self.0.saturating_add(rhs.0);
        // Don't overflow into NONE
        if result == u64::MAX {
            Self::MAX
        } else {
            Self(result)
        }
    }

    /// Saturating subtraction. Returns NONE if either operand is NONE.
    #[inline]
    pub const fn saturating_sub(self, rhs: Self) -> Self {
        if self.is_none() || rhs.is_none() {
            return Self::NONE;
        }
        Self(self.0.saturating_sub(rhs.0))
    }

    /// Checked subtraction. Returns None if either operand is NONE or underflow.
    #[inline]
    pub const fn checked_sub(self, rhs: Self) -> Option<Self> {
        if self.is_none() || rhs.is_none() {
            return None;
        }
        match self.0.checked_sub(rhs.0) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    /// Checked addition. Returns None if either operand is NONE or overflow.
    #[inline]
    pub const fn checked_add(self, rhs: Self) -> Option<Self> {
        if self.is_none() || rhs.is_none() {
            return None;
        }
        match self.0.checked_add(rhs.0) {
            Some(v) if v != u64::MAX => Some(Self(v)),
            _ => None,
        }
    }

    /// Calculate absolute difference between two times.
    #[inline]
    pub const fn abs_diff(self, other: Self) -> Self {
        if self.is_none() || other.is_none() {
            return Self::NONE;
        }
        Self(self.0.abs_diff(other.0))
    }

    /// Multiply by a scalar.
    #[inline]
    pub const fn saturating_mul(self, rhs: u64) -> Self {
        if self.is_none() {
            return Self::NONE;
        }
        let result = self.0.saturating_mul(rhs);
        if result == u64::MAX {
            Self::MAX
        } else {
            Self(result)
        }
    }

    /// Divide by a scalar.
    #[inline]
    pub const fn checked_div(self, rhs: u64) -> Option<Self> {
        if self.is_none() || rhs == 0 {
            return None;
        }
        Some(Self(self.0 / rhs))
    }
}

impl std::ops::Add for ClockTime {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        self.saturating_add(rhs)
    }
}

impl std::ops::AddAssign for ClockTime {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = self.saturating_add(rhs);
    }
}

impl std::ops::Sub for ClockTime {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self.saturating_sub(rhs)
    }
}

impl std::ops::SubAssign for ClockTime {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = self.saturating_sub(rhs);
    }
}

/// A `Duration` past what a `ClockTime` holds (some 584 years, and
/// `Duration::MAX` as "forever") is [`ClockTime::MAX`], not its nanoseconds
/// cut to 64 bits (#586).
impl From<Duration> for ClockTime {
    #[inline]
    fn from(d: Duration) -> Self {
        u64::try_from(d.as_nanos()).map_or(Self::MAX, Self::clamped)
    }
}

impl From<ClockTime> for Duration {
    #[inline]
    fn from(t: ClockTime) -> Self {
        if t.is_none() {
            Duration::ZERO
        } else {
            Duration::from_nanos(t.0)
        }
    }
}

impl std::fmt::Display for ClockTime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.is_none() {
            write!(f, "NONE")
        } else {
            let secs = self.secs();
            let ms = (self.0 / 1_000_000) % 1000;
            write!(f, "{}.{:03}s", secs, ms)
        }
    }
}

#[cfg(test)]
mod range_tests {
    use super::*;

    /// Past the range is `MAX`, never `NONE` (#586): the constructors
    /// saturated to `u64::MAX`, which is "unset", and `From<Duration>` cut
    /// the nanoseconds to 64 bits.
    #[test]
    fn a_time_past_the_range_is_max_not_none() {
        assert_eq!(ClockTime::from_secs(u64::MAX), ClockTime::MAX);
        assert_eq!(ClockTime::from_millis(u64::MAX), ClockTime::MAX);
        assert_eq!(ClockTime::from_micros(u64::MAX), ClockTime::MAX);
        assert_eq!(ClockTime::from_secs_nanos(u64::MAX, 0), ClockTime::MAX);
        // Exactly u64::MAX nanoseconds, without overflowing on the way.
        assert_eq!(
            ClockTime::from_secs_nanos(18_446_744_073, 709_551_615),
            ClockTime::MAX
        );
        assert_eq!(ClockTime::from(Duration::MAX), ClockTime::MAX);
        assert_eq!(
            ClockTime::from(Duration::from_secs(1 << 40)),
            ClockTime::MAX,
            "34,000 years"
        );
        assert_eq!(
            ClockTime::from(Duration::from_secs(2)),
            ClockTime::from_secs(2)
        );
    }
}
