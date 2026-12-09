//! Files dropped on the window, on Wayland.
//!
//! winit implements drag-and-drop on X11 only — `window::Event::FileDropped`
//! says "**Wayland:** Not implemented" in its own documentation — so on GNOME
//! a file dropped on the player went nowhere. This is the missing half: a
//! `wl_data_device` of our own, on a second event queue over the *window's*
//! Wayland connection. It has to be that connection: a compositor offers a
//! drag to the client that owns the surface under the pointer, and a second
//! connection would be a different client. Iced's own clipboard
//! (smithay-clipboard) attaches to the same connection the same way.
//!
//! Everything runs on one thread of its own, which dispatches its queue and
//! hands the interface three things: a drag carrying files entered the
//! window, it left, and these files were dropped.
//!
//! # Which data device gets the drag
//!
//! A compositor need not tell every data device a client owns about a drag,
//! and GNOME's does not: mutter sends `enter`/`drop` to the *first* of the
//! client's devices in its list (`meta_wayland_drag_grab_set_focus`, a single
//! `wl_resource_find_for_client`). A new device goes to the front of that
//! list — but every keyboard focus change moves the focused client's devices
//! between two lists *in bulk*, inserting them at the front, and that can put
//! Iced's clipboard device (which never accepts a drag) back ahead of ours.
//! Clicking the file manager to start a drag is exactly such a change.
//!
//! So the device is renewed after every keyboard focus change: this thread
//! holds a `wl_keyboard` of its own purely to hear `enter`/`leave`, and each
//! one makes a fresh device, which is then the newest — the one a drag finds.

use crate::location::Location;
use std::io::Read;
use std::time::Duration;

use iced::futures::Stream;
use iced::futures::channel::mpsc;
use sctk::data_device_manager::data_device::{DataDevice, DataDeviceData, DataDeviceHandler};
use sctk::data_device_manager::data_offer::{DataOfferHandler, DragOffer};
use sctk::data_device_manager::data_source::DataSourceHandler;
use sctk::data_device_manager::{DataDeviceManagerState, WritePipe};
use sctk::reexports::client::backend::Backend;
use sctk::reexports::client::globals::registry_queue_init;
use sctk::reexports::client::protocol::wl_data_device::WlDataDevice;
use sctk::reexports::client::protocol::wl_data_device_manager::DndAction;
use sctk::reexports::client::protocol::wl_data_source::WlDataSource;
use sctk::reexports::client::protocol::wl_keyboard::{self, WlKeyboard};
use sctk::reexports::client::protocol::wl_seat::WlSeat;
use sctk::reexports::client::protocol::wl_surface::WlSurface;
use sctk::reexports::client::{Connection, Dispatch, Proxy, QueueHandle};
use sctk::registry::{ProvidesRegistryState, RegistryState};
use sctk::seat::{Capability, SeatHandler, SeatState};
use sctk::{delegate_data_device, delegate_registry, delegate_seat, registry_handlers};

/// The one format asked for: a file manager offers a drag of files as a list
/// of URIs, one per line.
const URI_LIST: &str = "text/uri-list";

/// How long to wait before creating the first data device.
///
/// Iced's clipboard creates its own device when the window opens; ours must
/// come after it (see the module docs). This thread starts after the window
/// is open, and waiting a beat more makes the order certain rather than a race
/// between two threads starting together. Focus changes renew it from then on.
const AFTER_CLIPBOARD: Duration = Duration::from_millis(300);

/// The window's `wl_display`, as an address — hashable, so it can key the
/// subscription, and `Send`, so it can cross to the worker thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Display(pub usize);

/// What a drag did.
#[derive(Debug, Clone)]
pub enum DragEvent {
    /// A drag carrying files entered the window (`true`) or left it.
    Hover(bool),
    /// Files were dropped.
    Dropped(Vec<Location>),
}

/// How the worker is told to stop, and how it says it has.
///
/// The worker reads the **window's** `wl_display`, and winit disconnects
/// that when its event loop ends — while the process still has an engine to
/// tear down. A worker still dispatching then polls a closed descriptor and
/// goes on to touch a display that has been freed (#417: `Io error: Bad file
/// descriptor`, then a segmentation fault, once in a few hundred exits).
struct Worker {
    /// Dropped to stop the worker: the other end of the pipe hangs up.
    stop: std::io::PipeWriter,
    /// Closed by the worker once it has let go of the display.
    done: std::sync::mpsc::Receiver<()>,
}

static WORKER: std::sync::Mutex<Option<Worker>> = std::sync::Mutex::new(None);

/// How long [`shutdown`] waits for the worker. It answers in microseconds
/// unless it is still starting up ([`AFTER_CLIPBOARD`]).
const SHUTDOWN_WAIT: Duration = Duration::from_millis(500);

/// Stop the worker and wait until it no longer touches the display.
///
/// Call it before the event loop is asked to end — the display is still
/// alive then. Without a worker it does nothing.
pub fn shutdown() {
    let worker = WORKER.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some(Worker { stop, done }) = worker {
        drop(stop);
        // `Err(Disconnected)` is the answer. A timeout means the worker is
        // somewhere it does not look at the pipe, and the display is about
        // to go from under it: nothing more can be done here but say so.
        if let Err(std::sync::mpsc::RecvTimeoutError::Timeout) = done.recv_timeout(SHUTDOWN_WAIT) {
            tracing::warn!(
                "drag-and-drop: the worker did not stop within {SHUTDOWN_WAIT:?}; \
                 closing anyway"
            );
        }
    }
}

/// The drags over the window, for as long as the subscription lives.
///
/// The worker thread is started here and runs until [`shutdown`]: the
/// subscription is keyed on the display, which never changes, so it is never
/// torn down and restarted.
pub fn events(display: &Display) -> impl Stream<Item = DragEvent> + use<> {
    let (tx, rx) = mpsc::unbounded();
    let address = display.0;
    let Ok((stopped, stop)) = std::io::pipe() else {
        tracing::warn!("drag-and-drop is unavailable: no pipe to stop it with");
        return rx;
    };
    let (finished, done) = std::sync::mpsc::channel::<()>();
    // Registered before the thread exists, so there is no moment at which
    // it runs and `shutdown` cannot reach it.
    *WORKER.lock().unwrap_or_else(|e| e.into_inner()) = Some(Worker { stop, done });
    let spawned = std::thread::Builder::new()
        .name("parallax-dnd".into())
        .spawn(move || {
            // Asked to stop before it began: the display may be gone already.
            if stop_asked(&stopped, Duration::ZERO) {
                return;
            }
            // SAFETY: `address` is winit's own `wl_display`, read from the
            // window's display handle. winit keeps that connection open for
            // as long as its event loop runs, and `shutdown` stops this
            // thread before the loop is asked to end — it was not asked a
            // line ago, and from here every step that blocks is followed by
            // a look at the pipe while `shutdown` is still waiting.
            let backend = unsafe { Backend::from_foreign_display(address as *mut _) };
            run(Connection::from_backend(backend), tx, stopped);
            // Everything `run` owned is dropped: the display is let go of.
            drop(finished);
        });
    if let Err(e) = spawned {
        WORKER.lock().unwrap_or_else(|e| e.into_inner()).take();
        tracing::warn!("drag-and-drop is unavailable: {e}");
    }
    rx
}

/// The worker: bind the data-device manager, make a device per seat, and
/// dispatch until told to stop.
///
/// It owns everything that holds the display — the connection, the queue,
/// the devices — so when it returns, all of it has been let go of. That is
/// the moment the caller tells [`shutdown`], and why the caller, not this
/// function, holds the means to.
fn run(connection: Connection, tx: mpsc::UnboundedSender<DragEvent>, stopped: std::io::PipeReader) {
    let Ok((globals, mut queue)) = registry_queue_init::<State>(&connection) else {
        tracing::warn!("drag-and-drop: could not read the Wayland registry");
        return;
    };
    if stop_asked(&stopped, Duration::ZERO) {
        return;
    }
    let qh = queue.handle();
    let Ok(manager) = DataDeviceManagerState::bind(&globals, &qh) else {
        tracing::warn!("drag-and-drop: the compositor offers no data-device manager");
        return;
    };
    let mut state = State {
        registry: RegistryState::new(&globals),
        seats: SeatState::new(&globals, &qh),
        manager,
        devices: Vec::new(),
        keyboards: Vec::new(),
        ready: false,
        accepting: false,
        tx,
    };
    // Let the seats announce themselves before devices are made for them.
    if let Err(e) = queue.roundtrip(&mut state) {
        tracing::warn!("drag-and-drop: {e}");
        return;
    }
    // The wait for the clipboard is also the longest this thread spends not
    // looking at the display, so it is spent looking at the pipe.
    if stop_asked(&stopped, AFTER_CLIPBOARD) {
        return;
    }
    let seats: Vec<WlSeat> = state.seats.seats().collect();
    for seat in seats {
        state.add_device(&qh, seat);
    }
    state.ready = true;
    tracing::debug!(
        "drag-and-drop: listening, {} data device(s)",
        state.devices.len()
    );

    match dispatch_until_stopped(&mut queue, &mut state, &stopped) {
        // Told to stop while the display is alive: the devices are released
        // on it as everything here drops.
        Ok(()) => {}
        Err(e) => {
            // The display went away under us. Everything here holds objects
            // of a connection that may already be freed, and dropping them
            // would send requests on it — so nothing is dropped. Returning
            // then tells `shutdown`, truthfully, that the display is not
            // touched again.
            tracing::debug!("drag-and-drop: the display is gone ({e})");
            std::mem::forget((queue, state, connection, globals, qh));
        }
    }
}

/// Whether the stop pipe has hung up, waiting up to `wait` for it to.
fn stop_asked(stopped: &std::io::PipeReader, wait: Duration) -> bool {
    use std::os::fd::AsRawFd;
    let mut fd = libc::pollfd {
        fd: stopped.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    let deadline = std::time::Instant::now() + wait;
    loop {
        let left = deadline.saturating_duration_since(std::time::Instant::now());
        // SAFETY: one initialised `pollfd`, alive for the call.
        let ready = unsafe { libc::poll(&mut fd, 1, left.as_millis() as libc::c_int) };
        if ready < 0 && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
            continue;
        }
        // Nothing is ever written to it: anything at all is the hang-up.
        return ready != 0;
    }
}

/// `EventQueue::blocking_dispatch`, with a second descriptor to wake on.
///
/// `Ok` when `stopped` hung up; `Err` when the connection failed.
fn dispatch_until_stopped(
    queue: &mut sctk::reexports::client::EventQueue<State>,
    state: &mut State,
    stopped: &std::io::PipeReader,
) -> Result<(), Box<dyn std::error::Error>> {
    use std::os::fd::AsRawFd;
    loop {
        queue.dispatch_pending(state)?;
        queue.flush()?;
        let Some(guard) = queue.prepare_read() else {
            // Events were queued in the meantime: dispatch them first.
            continue;
        };
        let mut fds = [
            libc::pollfd {
                fd: guard.connection_fd().as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            },
            libc::pollfd {
                fd: stopped.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            },
        ];
        // SAFETY: `fds` is two initialised `pollfd`s, alive for the call.
        let ready = unsafe { libc::poll(fds.as_mut_ptr(), 2, -1) };
        if ready < 0 {
            let error = std::io::Error::last_os_error();
            if error.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(error.into());
        }
        if fds[1].revents != 0 {
            return Ok(());
        }
        // This sees a connection the compositor closed. It does not make a
        // late `shutdown` safe: closing a descriptor does not wake a `poll`
        // already waiting on it, so a worker that outlived the wait above
        // learns nothing here until something else wakes it.
        if fds[0].revents & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL) != 0 {
            return Err("the connection closed".into());
        }
        match guard.read() {
            Ok(_) => {}
            Err(sctk::reexports::client::backend::WaylandError::Io(e))
                if e.kind() == std::io::ErrorKind::WouldBlock => {}
            Err(e) => return Err(e.into()),
        }
    }
}

struct State {
    registry: RegistryState,
    seats: SeatState,
    manager: DataDeviceManagerState,
    /// One device per seat; dropping one releases it.
    devices: Vec<(WlSeat, DataDevice)>,
    /// A keyboard per seat, only to hear focus change (see the module docs).
    keyboards: Vec<(WlSeat, WlKeyboard)>,
    /// Whether the initial devices exist, so a seat that arrives later gets
    /// its own straight away.
    ready: bool,
    /// Whether the drag over the window carries files.
    accepting: bool,
    tx: mpsc::UnboundedSender<DragEvent>,
}

impl State {
    fn add_device(&mut self, qh: &QueueHandle<Self>, seat: WlSeat) {
        let device = self.manager.get_data_device(qh, &seat);
        self.devices.push((seat, device));
    }

    /// Replace every device with a fresh one, so ours is the newest again.
    ///
    /// The new one is made *before* the old one is released: mutter unlinks
    /// one existing device of the client when a new one arrives, and while
    /// ours is still there it may be the one taken. Not during a drag — a
    /// device swapped under a drag in progress would lose it.
    fn renew_devices(&mut self, qh: &QueueHandle<Self>) {
        if !self.ready || self.accepting {
            return;
        }
        let old = std::mem::take(&mut self.devices);
        for (seat, _) in &old {
            let device = self.manager.get_data_device(qh, seat);
            self.devices.push((seat.clone(), device));
        }
        drop(old);
        tracing::debug!("drag-and-drop: focus changed, data device renewed");
    }

    fn send(&self, event: DragEvent) {
        // The interface going away is the only way this fails, and then
        // there is no one left to tell.
        let _ = self.tx.unbounded_send(event);
    }
}

/// The offer a drag device is currently carrying.
fn drag_offer(device: &WlDataDevice) -> Option<DragOffer> {
    device.data::<DataDeviceData>()?.drag_offer()
}

/// What a `text/uri-list` names, in order: local files, and — since the
/// player opens them (#350) — `http(s)` addresses, which is what a browser
/// hands over when a link or its address bar is dragged out of it.
///
/// Comment lines (`#`) and what is not a location are skipped. A network
/// share (`smb://…`) is the file it is mounted as, where it is mounted.
pub fn parse_uri_list(text: &str) -> Vec<Location> {
    text.lines()
        .map(|line| line.trim_end_matches('\r').trim())
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .filter_map(Location::of_uri)
        .collect()
}

impl DataDeviceHandler for State {
    fn enter(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        device: &WlDataDevice,
        _: f64,
        _: f64,
        _: &WlSurface,
    ) {
        let Some(offer) = drag_offer(device) else {
            return;
        };
        self.accepting = offer.with_mime_types(|types| {
            tracing::debug!("drag-and-drop: a drag entered, offering {types:?}");
            types.iter().any(|t| t == URI_LIST)
        });
        if self.accepting {
            offer.accept_mime_type(offer.serial, Some(URI_LIST.into()));
            // Copy: the file stays where it is; the player only reads it.
            offer.set_actions(DndAction::Copy, DndAction::Copy);
            self.send(DragEvent::Hover(true));
        } else {
            offer.accept_mime_type(offer.serial, None);
        }
    }

    fn leave(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &WlDataDevice) {
        if std::mem::take(&mut self.accepting) {
            self.send(DragEvent::Hover(false));
        }
    }

    fn motion(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &WlDataDevice, _: f64, _: f64) {}

    fn selection(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &WlDataDevice) {}

    fn drop_performed(
        &mut self,
        connection: &Connection,
        _: &QueueHandle<Self>,
        device: &WlDataDevice,
    ) {
        let accepting = std::mem::take(&mut self.accepting);
        self.send(DragEvent::Hover(false));
        let Some(offer) = drag_offer(device) else {
            return;
        };
        if !accepting {
            offer.destroy();
            return;
        }
        let pipe = match offer.receive(URI_LIST.into()) {
            Ok(pipe) => pipe,
            Err(e) => {
                tracing::warn!("drag-and-drop: could not receive the dropped files: {e}");
                offer.destroy();
                return;
            }
        };
        // The request has to reach the compositor before the source can
        // write anything into the pipe.
        let _ = connection.flush();

        // Read on a thread of its own: the source writes at its own pace, and
        // this thread must keep dispatching meanwhile. `finish` only after
        // the data is in — that is what tells the source the drop is done.
        let tx = self.tx.clone();
        let connection = connection.clone();
        let reader = std::thread::Builder::new()
            .name("parallax-dnd-read".into())
            .spawn(move || {
                let mut pipe = pipe;
                let mut text = String::new();
                let read = pipe.read_to_string(&mut text);
                offer.finish();
                offer.destroy();
                let _ = connection.flush();
                match read {
                    Ok(_) => {
                        let files = parse_uri_list(&text);
                        tracing::debug!("drag-and-drop: dropped {files:?}");
                        if !files.is_empty() {
                            let _ = tx.unbounded_send(DragEvent::Dropped(files));
                        }
                    }
                    Err(e) => tracing::warn!("drag-and-drop: reading the dropped files: {e}"),
                }
            });
        if let Err(e) = reader {
            tracing::warn!("drag-and-drop: {e}");
        }
    }
}

impl DataOfferHandler for State {
    fn source_actions(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        offer: &mut DragOffer,
        _: DndAction,
    ) {
        if self.accepting {
            offer.set_actions(DndAction::Copy, DndAction::Copy);
        }
    }

    fn selected_action(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &mut DragOffer,
        _: DndAction,
    ) {
    }
}

/// Required by the data-device delegate; this client never offers data.
impl DataSourceHandler for State {
    fn accept_mime(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &WlDataSource,
        _: Option<String>,
    ) {
    }

    fn send_request(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &WlDataSource,
        _: String,
        _: WritePipe,
    ) {
    }

    fn cancelled(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &WlDataSource) {}

    fn dnd_dropped(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &WlDataSource) {}

    fn dnd_finished(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &WlDataSource) {}

    fn action(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &WlDataSource, _: DndAction) {}
}

impl SeatHandler for State {
    fn seat_state(&mut self) -> &mut SeatState {
        &mut self.seats
    }

    fn new_seat(&mut self, _: &Connection, qh: &QueueHandle<Self>, seat: WlSeat) {
        if self.ready {
            self.add_device(qh, seat);
        }
    }

    fn new_capability(
        &mut self,
        _: &Connection,
        qh: &QueueHandle<Self>,
        seat: WlSeat,
        capability: Capability,
    ) {
        if capability == Capability::Keyboard
            && !self
                .keyboards
                .iter()
                .any(|(owner, _)| owner.id() == seat.id())
        {
            let keyboard = seat.get_keyboard(qh, ());
            self.keyboards.push((seat, keyboard));
        }
    }

    fn remove_capability(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        seat: WlSeat,
        capability: Capability,
    ) {
        if capability == Capability::Keyboard {
            self.release_keyboard(&seat);
        }
    }

    fn remove_seat(&mut self, _: &Connection, _: &QueueHandle<Self>, seat: WlSeat) {
        self.devices.retain(|(owner, _)| owner.id() != seat.id());
        self.release_keyboard(&seat);
    }
}

impl State {
    fn release_keyboard(&mut self, seat: &WlSeat) {
        self.keyboards.retain(|(owner, keyboard)| {
            let keep = owner.id() != seat.id();
            if !keep && keyboard.version() >= 3 {
                keyboard.release();
            }
            keep
        });
    }
}

/// Our own keyboard, heard only for focus: every `enter` and `leave` renews
/// the data device. Keys and the keymap are winit's business; the keymap's
/// descriptor is closed when its event drops.
impl Dispatch<WlKeyboard, ()> for State {
    fn event(
        state: &mut Self,
        _: &WlKeyboard,
        event: wl_keyboard::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        if matches!(
            event,
            wl_keyboard::Event::Enter { .. } | wl_keyboard::Event::Leave { .. }
        ) {
            state.renew_devices(qh);
        }
    }
}

impl ProvidesRegistryState for State {
    registry_handlers![SeatState];

    fn registry(&mut self) -> &mut RegistryState {
        &mut self.registry
    }
}

delegate_registry!(State);
delegate_seat!(State);
delegate_data_device!(State);

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn a_uri_list_becomes_the_files_it_names() {
        let list = "# dragged from Files\r\n\
                    file:///home/someone/Videos/a%20film.mkv\r\n\
                    https://www.twitch.tv/somebody\r\n\
                    mailto:someone@example.com\r\n\
                    \r\n\
                    file:///tmp/clip.webm\r\n";
        assert_eq!(
            parse_uri_list(list),
            vec![
                Location::File(PathBuf::from("/home/someone/Videos/a film.mkv")),
                // A link dragged out of a browser is an address to play.
                Location::Url("https://www.twitch.tv/somebody".into()),
                Location::File(PathBuf::from("/tmp/clip.webm")),
            ]
        );
        assert!(parse_uri_list("").is_empty());
    }
}
