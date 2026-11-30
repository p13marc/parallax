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

/// The drags over the window, for as long as the subscription lives.
///
/// The worker thread is started here and runs until the process ends: the
/// subscription is keyed on the display, which never changes, so it is never
/// torn down and restarted.
pub fn events(display: &Display) -> impl Stream<Item = DragEvent> + use<> {
    let (tx, rx) = mpsc::unbounded();
    let address = display.0;
    let spawned = std::thread::Builder::new()
        .name("parallax-dnd".into())
        .spawn(move || {
            // SAFETY: `address` is winit's own `wl_display`, read from the
            // window's display handle. winit keeps that connection open for
            // as long as its event loop runs, and the event loop is the
            // process: when it returns, `main` returns.
            let backend = unsafe { Backend::from_foreign_display(address as *mut _) };
            run(Connection::from_backend(backend), tx);
        });
    if let Err(e) = spawned {
        tracing::warn!("drag-and-drop is unavailable: {e}");
    }
    rx
}

/// The worker: bind the data-device manager, make a device per seat, and
/// dispatch until the connection goes away.
fn run(connection: Connection, tx: mpsc::UnboundedSender<DragEvent>) {
    let Ok((globals, mut queue)) = registry_queue_init::<State>(&connection) else {
        tracing::warn!("drag-and-drop: could not read the Wayland registry");
        return;
    };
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
    std::thread::sleep(AFTER_CLIPBOARD);
    let seats: Vec<WlSeat> = state.seats.seats().collect();
    for seat in seats {
        state.add_device(&qh, seat);
    }
    state.ready = true;
    tracing::debug!(
        "drag-and-drop: listening, {} data device(s)",
        state.devices.len()
    );

    while queue.blocking_dispatch(&mut state).is_ok() {}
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
