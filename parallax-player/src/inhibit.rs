//! Keep the screen awake while a film plays (#312).
//!
//! Nothing inhibited idle, so anything longer than the session's blank
//! timeout went dark mid-scene. The XDG `Inhibit` portal is the one call that
//! works on the host and in a Flatpak alike; it is held while playing and
//! released on pause, at the end and on close.
//!
//! The player decides *whether* once per update ([`want`]); a worker owns the
//! portal request and does the (async, fallible) work of following that.
//! Closing the process drops the bus connection, which releases an
//! inhibition the worker did not get to close.

use std::sync::OnceLock;

use ashpd::desktop::Request;
use ashpd::desktop::inhibit::{InhibitFlags, InhibitOptions, InhibitProxy};
use tokio::runtime::Runtime;
use tokio::sync::watch;

static WANTED: OnceLock<watch::Sender<bool>> = OnceLock::new();

/// Start the worker on `runtime`, which must outlive the window.
pub fn start(runtime: &Runtime) {
    let (tx, rx) = watch::channel(false);
    if WANTED.set(tx).is_ok() {
        runtime.spawn(worker(rx));
    }
}

/// Whether the screen should stay awake now. Cheap to call on every update:
/// only a change reaches the worker.
pub fn want(awake: bool) {
    if let Some(tx) = WANTED.get() {
        tx.send_if_modified(|current| std::mem::replace(current, awake) != awake);
    }
}

async fn worker(mut wanted: watch::Receiver<bool>) {
    let mut held: Option<Request<()>> = None;
    let mut warned = false;
    loop {
        let awake = *wanted.borrow_and_update();
        if awake && held.is_none() {
            match acquire().await {
                Ok(request) => {
                    tracing::debug!("idle inhibited while playing");
                    held = Some(request);
                }
                // No portal (a bare window manager, no xdg-desktop-portal):
                // say so once, keep playing.
                Err(e) if !warned => {
                    warned = true;
                    tracing::warn!("could not keep the screen awake: {e}");
                }
                Err(e) => tracing::debug!("could not keep the screen awake: {e}"),
            }
        } else if !awake && let Some(request) = held.take() {
            if let Err(e) = request.close().await {
                tracing::debug!("releasing the idle inhibition: {e}");
            }
            tracing::debug!("idle inhibition released");
        }
        if wanted.changed().await.is_err() {
            break;
        }
    }
    if let Some(request) = held {
        let _ = request.close().await;
    }
}

async fn acquire() -> ashpd::Result<Request<()>> {
    // No window identifier: the portal then cannot tie the inhibition to a
    // window, which GNOME does not need for idle — it is the session that
    // must not blank, not one window that must not be hidden.
    InhibitProxy::new()
        .await?
        .inhibit(
            None,
            InhibitFlags::IDLE,
            InhibitOptions::default().set_reason("Playing a video"),
        )
        .await
}
