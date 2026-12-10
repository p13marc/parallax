//! Seeking vocabulary shared by the engine's events and the container
//! readers, which resolve a seek without knowing what an event is.

/// Direction a keyframe-snapping (`KEY_UNIT`) seek may
/// move the landing point, resolved from the engine's `SeekFlags::snap` (#166).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SeekSnap {
    /// Land on the last keyframe at or before the target.
    Before,
    /// Land on the first keyframe at or after the target.
    After,
    /// Land on whichever keyframe is closest to the target.
    Nearest,
}
