//! The transport's icons: Material Symbols, embedded (`assets/icons/`).
//!
//! One `Handle` per icon for the life of the process. `Handle::from_memory`
//! hashes the bytes to derive the id Iced caches the rasterised texture
//! under, and `view()` runs at the frame rate while the chrome is up — so the
//! handles are built once here and cloned (an `Arc` bump) everywhere else.

use std::sync::LazyLock;

use iced::widget::svg::Handle;

macro_rules! icons {
    ($($(#[$doc:meta])* $name:ident => $file:literal,)*) => {
        $(
            $(#[$doc])*
            pub static $name: LazyLock<Handle> = LazyLock::new(|| {
                Handle::from_memory(&include_bytes!(concat!("../../assets/icons/", $file))[..])
            });
        )*
    };
}

icons! {
    /// Start playback.
    PLAY => "play.svg",
    /// Pause playback.
    PAUSE => "pause.svg",
    /// Ten seconds back.
    REPLAY_10 => "replay_10.svg",
    /// Ten seconds forward.
    FORWARD_10 => "forward_10.svg",
    /// Volume, loud.
    VOLUME_UP => "volume_up.svg",
    /// Volume, quiet.
    VOLUME_DOWN => "volume_down.svg",
    /// Muted.
    VOLUME_OFF => "volume_off.svg",
    /// Playback options.
    SETTINGS => "settings.svg",
    /// The main menu.
    MENU => "menu.svg",
    /// Close the window.
    CLOSE => "close.svg",
    /// Enter fullscreen.
    FULLSCREEN => "fullscreen.svg",
    /// Leave fullscreen.
    FULLSCREEN_EXIT => "fullscreen_exit.svg",
    /// Repeat off / all.
    REPEAT => "repeat.svg",
    /// Repeat one.
    REPEAT_ONE => "repeat_one.svg",
    /// The selected entry in a list.
    CHECK => "check.svg",
    /// The empty window.
    VIDEOCAM => "videocam.svg",
    /// A file being dragged over the window.
    DOWNLOAD => "download.svg",
    /// Start a file over instead of resuming it.
    RESTART => "restart_alt.svg",
    /// The next file in the queue.
    SKIP_NEXT => "skip_next.svg",
    /// The previous file in the queue.
    SKIP_PREVIOUS => "skip_previous.svg",
    /// About the player.
    INFO => "info.svg",
    /// Subtitles, on or off.
    SUBTITLES => "closed_caption.svg",
    /// Back to the page before.
    CHEVRON_LEFT => "chevron_left.svg",
    /// There is a page behind this row.
    CHEVRON_RIGHT => "chevron_right.svg",
    /// The accounts the services see (#506).
    ACCOUNT => "account_circle.svg",
}
