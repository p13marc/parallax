//! Plugin and element descriptors for the C-compatible ABI.
//!
//! These types define the minimal ABI surface that plugins must implement.
//! The design prioritizes safety and simplicity over flexibility.

use crate::element::DynAsyncElement;
use std::ffi::{CStr, c_char, c_int, c_void};

/// Current ABI version. Plugins must match this version to be loaded.
///
/// Bump this whenever the shape of what crosses the boundary changes. Element
/// instances cross as `Box<DynAsyncElement<'static>>`, so **adding a method to
/// `AsyncElementDyn` counts**: it changes the generated vtable layout, and a
/// plugin built against the old one would have its methods dispatched through
/// the wrong slots. The check in [`PluginDescriptor::validate`] is the only
/// thing standing between a stale `.so` and a memory-safety bug, so a missed
/// bump is not a compatibility inconvenience — it is undefined behaviour.
///
/// History:
/// - **25**: `SyncBase` grew the epoch of the newest flush on its way and a
///   count of them (#956) — a plugin sink reads both inline through the
///   `Arc<SyncBase>` `set_clock` hands it (`AnchorGate::superseded`), the 23
///   reason.
/// - **24**: `SharedArena` holds one per-process `Arc<ArenaMapping>` (#540,
///   #917) — it replaced the `fd` and `doorbell` fields, and the unmap moved
///   from `SharedArena`'s `Drop` (which counted in the arena's shared header)
///   to the mapping's. `SharedArena` sits by value in `SharedSlotRef`, so in
///   every `Buffer`, which crosses by value both ways: an old plugin would
///   read the fields after it at the wrong offsets and, dropping a clone,
///   run the old count and unmap an arena the engine still maps.
/// - **23**: `SyncBase` grew a playout delay (#347) — a plugin element
///   holds the `Arc<SyncBase>` `set_clock` hands it and reads it inline
///   (`AnchorGate::settle` among others), so a field added to it moved the
///   offsets an old plugin reads.
/// - **22**: `MessageKind` grew `Chapters` (#327) — a plugin element posts
///   bus messages by value through its context's `BusHandle`, and the new
///   variant moved the discriminant of every one after it.
/// - **21**: `AsyncElementDyn::input_caps`/`output_caps` are gone (#474) —
///   two vtable slots removed. `input_media_caps`/`output_media_caps` are
///   the one caps declaration.
/// - **20**: `SampleFormat` grew the byte-order and 64-bit variants (#462)
///   — by value inside `MediaFormat` and caps, the #279 reason.
/// - **19**: `AsyncElementDyn::as_sync_element` is gone (#452) — a vtable
///   slot removed, with `SyncElement` and the `Element` trait it served. The
///   RT thread calls `process_inline`.
/// - **18**: `AsyncElementDyn::take_pending` (#463) — a new vtable slot. A
///   transform that makes several buffers from one input hands the rest over
///   through it; before this the caller could not ask, and the inputs that
///   followed were lost.
/// - **17**: `AudioCodec` grew `Flac` (#323) — caps and `Metadata::format`
///   cross the boundary by value, so an old plugin could be handed a
///   discriminant it has no arm for (the #279 reason).
/// - **16**: `AsyncElementDyn::{mux_pads, process_mux, process_mux_inline,
///   mux_pad_ended}` (#351) — four new vtable slots. A muxer is told which
///   pad a buffer arrived on and when a pad ends; before this the adapter
///   numbered buffers, not pads.
/// - **15**: `ExecutionHints` lost `trust_level`/`crash_safe`/
///   `uses_native_code` (#322) — `execution_hints()` returns it by value, so
///   its layout is part of the vtable contract. Nothing ever read them:
///   process isolation was removed long before.
/// - **14**: `MediaFormat` and `FormatCaps` grew a `Text` variant (#279).
///   Caps cross the boundary by value, so a plugin compiled against the old
///   enum could be handed a discriminant it has no arm for — the same reason
///   `MemoryType::External` minted 11.
/// - **13**: `AsyncElementDyn::set_clock` takes an `Arc<SyncBase>` instead of
///   a by-value `ClockTime` base (#265) — the slot's signature changed, and
///   with it what running time *means*: the origin is now shared and
///   re-anchored on a flushing seek instead of frozen at `start()`.
///   `FlushStopEvent` also grew the seek epoch that names the generation
///   being anchored.
/// - **12**: `AsyncElementDyn::finish` (#221) — a new vtable slot. The
///   terminal hook a sink needs when its goodbye is I/O: publishing an
///   end-of-stream sample, finalizing a container, closing a socket.
/// - **11**: `MemoryType::External` (#194) — a by-value enum crossing the
///   `set_negotiated_memory` slot grew a variant (strided producer-owned
///   buffers). No vtable change.
/// - **10**: `AsyncElementDyn::retained_buffers` + `passthrough` (consumer
///   retention and zero-copy forwarding feed the producer's arena budget,
///   #189) — two new vtable slots.
/// - **9**: `AsyncElementDyn::set_negotiated_memory` (dmabuf flow-through
///   gating, #145) — a new vtable slot.
/// - **8**: `AsyncElementDyn::latency` (declared-latency aggregation, #184)
///   — a new vtable slot.
/// - **7**: `AsyncElementDyn::take_upstream_event` (demuxer-originated
///   upstream events, #173) plus `SeekEvent` gaining a private refinement
///   round — a new vtable slot and an event layout change.
/// - **6**: inline fast-path slots (`dispatches_inline` + `process_inline`/
///   `process_source_inline`/`process_demux_inline`), the dead `process_all`
///   slot removed, and `SourceResult::Buffer` holding its `Buffer` inline —
///   vtable layout and a return layout changed (#175).
/// - **5**: `EventResult::Forward` (push-mode seek translation) plus
///   `AsyncElementDyn::seek_translations` — both the return layout and the
///   vtable changed.
/// - **4**: `EventResult::Handled` became a struct variant carrying the
///   landing position (`handle_upstream_event` return layout changed).
/// - **3**: `AsyncElementDyn::process_demux` (demuxer routing).
/// - **2**: `AsyncElementDyn::set_output_budget` (executor-sized output arenas).
/// - **1**: initial hand-rolled `#[repr(C)]` descriptor ABI.
pub const PARALLAX_ABI_VERSION: u32 = 25;

/// Function pointer type for creating element instances.
///
/// # Safety
///
/// The returned pointer must be a valid `Box<DynAsyncElement<'static>>` that was
/// created using `Box::into_raw(Box::new(...))` via `element_to_raw`.
pub type CreateElementFn = unsafe extern "C" fn() -> *mut c_void;

/// Function pointer type for destroying element instances.
///
/// # Safety
///
/// The pointer must have been created by the corresponding `CreateElementFn`.
pub type DestroyElementFn = unsafe extern "C" fn(*mut c_void);

/// The C string a descriptor field points to, or `default` when the pointer
/// is null or the bytes are not UTF-8. `validate` refuses a null name or
/// version, but the author and the descriptions are optional, and reading a
/// null one used to dereference it (#542).
///
/// The field is taken by reference so that the string borrows from the
/// descriptor holding it: `CStr::from_ptr` alone would hand library memory
/// back with whatever lifetime the caller asked for, `'static` included
/// (#627).
///
/// # Safety
///
/// `*field` must be null or point to a null-terminated string that stays
/// valid while `field` is borrowed.
unsafe fn c_str<'a>(field: &'a *const c_char, default: &'static str) -> &'a str {
    let ptr = *field;
    if ptr.is_null() {
        return default;
    }
    // SAFETY: not null, and the caller guarantees the rest.
    unsafe { CStr::from_ptr(ptr).to_str().unwrap_or(default) }
}

/// Describes a single element type provided by a plugin.
///
/// This struct is `#[repr(C)]` for C ABI compatibility.
#[repr(C)]
pub struct ElementDescriptor {
    /// Null-terminated element name (e.g., "myfilter").
    pub name: *const c_char,
    /// Null-terminated description.
    pub description: *const c_char,
    /// Element type: 0 = Source, 1 = Transform, 2 = Sink.
    pub element_type: c_int,
    /// Function to create an instance of this element.
    pub create: CreateElementFn,
    /// Function to destroy an instance (or null to use default).
    pub destroy: Option<DestroyElementFn>,
}

// SAFETY: ElementDescriptor contains only raw pointers to static data
// and function pointers, which are inherently Send + Sync.
unsafe impl Send for ElementDescriptor {}
unsafe impl Sync for ElementDescriptor {}

impl ElementDescriptor {
    /// Get the element name as a Rust string.
    ///
    /// # Safety
    ///
    /// The `name` pointer must be null or valid and null-terminated. Null
    /// reads as `"unknown"`; `PluginDescriptor::validate` refuses a plugin
    /// with a null element name, so a loaded plugin never shows it.
    pub unsafe fn name_str(&self) -> &str {
        // SAFETY: Caller guarantees `name` is null or valid and null-terminated.
        unsafe { c_str(&self.name, "unknown") }
    }

    /// Get the description as a Rust string.
    ///
    /// # Safety
    ///
    /// The `description` pointer must be null or valid and null-terminated.
    /// Null reads as empty: the field is optional.
    pub unsafe fn description_str(&self) -> &str {
        // SAFETY: Caller guarantees `description` is null or valid and null-terminated.
        unsafe { c_str(&self.description, "") }
    }

    /// Create an element instance.
    ///
    /// # Safety
    ///
    /// The `create` function must return a valid pointer that was created
    /// using the `element_to_raw` helper function or equivalent.
    pub unsafe fn create_element(&self) -> Option<Box<DynAsyncElement<'static>>> {
        // SAFETY: Caller guarantees the create function returns a valid pointer.
        let ptr = unsafe { (self.create)() };
        if ptr.is_null() {
            None
        } else {
            // SAFETY: The pointer was created by element_to_raw or equivalent,
            // which uses Box::into_raw on a fat pointer.
            unsafe { Some(element_from_raw(ptr)) }
        }
    }
}

/// Convert a DynAsyncElement box to a raw pointer for C ABI.
///
/// This is used by plugins to return elements from their create functions.
pub fn element_to_raw(element: Box<DynAsyncElement<'static>>) -> *mut c_void {
    // Convert the fat pointer to a raw pointer
    // We store both the data pointer and vtable by boxing the trait object
    let boxed: Box<Box<DynAsyncElement<'static>>> = Box::new(element);
    Box::into_raw(boxed) as *mut c_void
}

/// Convert a raw pointer back to a DynAsyncElement box.
///
/// # Safety
///
/// The pointer must have been created by `element_to_raw`.
pub unsafe fn element_from_raw(ptr: *mut c_void) -> Box<DynAsyncElement<'static>> {
    // SAFETY: Caller guarantees ptr was created by element_to_raw.
    let boxed: Box<Box<DynAsyncElement<'static>>> =
        unsafe { Box::from_raw(ptr as *mut Box<DynAsyncElement<'static>>) };
    *boxed
}

/// Plugin descriptor returned by `parallax_plugin_descriptor()`.
///
/// This struct is `#[repr(C)]` for C ABI compatibility.
#[repr(C)]
pub struct PluginDescriptor {
    /// ABI version - must match `PARALLAX_ABI_VERSION`.
    pub abi_version: u32,
    /// Null-terminated plugin name.
    pub name: *const c_char,
    /// Null-terminated plugin version string.
    pub version: *const c_char,
    /// Null-terminated author/maintainer.
    pub author: *const c_char,
    /// Null-terminated description.
    pub description: *const c_char,
    /// Number of elements in the `elements` array.
    pub num_elements: u32,
    /// Array of element descriptors.
    pub elements: *const ElementDescriptor,
}

// SAFETY: PluginDescriptor contains only raw pointers to static data,
// which are inherently Send + Sync.
unsafe impl Send for PluginDescriptor {}
unsafe impl Sync for PluginDescriptor {}

impl PluginDescriptor {
    /// Get plugin name as a Rust string.
    ///
    /// # Safety
    ///
    /// The `name` pointer must be null or valid and null-terminated. Null
    /// reads as `"unknown"`; `validate` refuses a null name, so a loaded
    /// plugin never shows it.
    pub unsafe fn name_str(&self) -> &str {
        // SAFETY: Caller guarantees `name` is null or valid and null-terminated.
        unsafe { c_str(&self.name, "unknown") }
    }

    /// Get version as a Rust string.
    ///
    /// # Safety
    ///
    /// The `version` pointer must be null or valid and null-terminated. Null
    /// reads as `"0.0.0"`; `validate` refuses a null version, so a loaded
    /// plugin never shows it.
    pub unsafe fn version_str(&self) -> &str {
        // SAFETY: Caller guarantees `version` is null or valid and null-terminated.
        unsafe { c_str(&self.version, "0.0.0") }
    }

    /// Get author as a Rust string.
    ///
    /// # Safety
    ///
    /// The `author` pointer must be null or valid and null-terminated. Null
    /// reads as empty: the field is optional.
    pub unsafe fn author_str(&self) -> &str {
        // SAFETY: Caller guarantees `author` is null or valid and null-terminated.
        unsafe { c_str(&self.author, "") }
    }

    /// Get description as a Rust string.
    ///
    /// # Safety
    ///
    /// The `description` pointer must be null or valid and null-terminated.
    /// Null reads as empty: the field is optional.
    pub unsafe fn description_str(&self) -> &str {
        // SAFETY: Caller guarantees `description` is null or valid and null-terminated.
        unsafe { c_str(&self.description, "") }
    }

    /// Get the slice of element descriptors.
    ///
    /// # Safety
    ///
    /// The `elements` pointer must be null or point to `num_elements` valid
    /// descriptors. Null, or a count of zero, reads as no elements.
    pub unsafe fn elements(&self) -> &[ElementDescriptor] {
        if self.elements.is_null() || self.num_elements == 0 {
            &[]
        } else {
            // SAFETY: not null here, and the caller guarantees it points to
            // `num_elements` valid descriptors.
            unsafe { std::slice::from_raw_parts(self.elements, self.num_elements as usize) }
        }
    }

    /// Validate that this descriptor is safe to use.
    ///
    /// # Safety
    ///
    /// The `elements` pointer must be null or point to `num_elements`
    /// descriptors. The string pointers are only checked for null, not read.
    pub unsafe fn validate(&self) -> Result<(), &'static str> {
        if self.abi_version != PARALLAX_ABI_VERSION {
            return Err("ABI version mismatch");
        }
        if self.name.is_null() {
            return Err("Plugin name is null");
        }
        if self.version.is_null() {
            return Err("Plugin version is null");
        }
        // Validate each element descriptor
        // SAFETY: We're in an unsafe fn, caller guarantees validity.
        for elem in unsafe { self.elements() } {
            if elem.name.is_null() {
                return Err("Element name is null");
            }
        }
        Ok(())
    }
}

/// Safe Rust representation of plugin information.
#[derive(Debug, Clone)]
pub struct PluginInfo {
    /// Plugin name.
    pub name: String,
    /// Plugin version.
    pub version: String,
    /// Plugin author.
    pub author: String,
    /// Plugin description.
    pub description: String,
    /// Elements provided by this plugin.
    pub elements: Vec<ElementInfo>,
}

/// Safe Rust representation of element information.
#[derive(Debug, Clone)]
pub struct ElementInfo {
    /// Element name.
    pub name: String,
    /// Element description.
    pub description: String,
    /// Element type (Source, Transform, Sink).
    pub element_type: crate::element::ElementType,
}

impl PluginInfo {
    /// Create PluginInfo from a raw descriptor.
    ///
    /// # Safety
    ///
    /// Every string pointer of the descriptor and of its elements must be
    /// null or valid and null-terminated, and `elements` must be null or
    /// point to `num_elements` descriptors. A null string reads as the
    /// accessor's default (`name_str`, `version_str`, …).
    pub unsafe fn from_descriptor(desc: &PluginDescriptor) -> Self {
        // SAFETY: Caller guarantees descriptor is valid.
        let elements = unsafe {
            desc.elements()
                .iter()
                .map(|e| ElementInfo {
                    name: e.name_str().to_string(),
                    description: e.description_str().to_string(),
                    element_type: match e.element_type {
                        0 => crate::element::ElementType::Source,
                        2 => crate::element::ElementType::Sink,
                        _ => crate::element::ElementType::Transform,
                    },
                })
                .collect()
        };

        // SAFETY: Caller guarantees descriptor is valid.
        unsafe {
            Self {
                name: desc.name_str().to_string(),
                version: desc.version_str().to_string(),
                author: desc.author_str().to_string(),
                description: desc.description_str().to_string(),
                elements,
            }
        }
    }
}

/// Helper macro for defining plugin descriptors in Rust.
///
/// # Example
///
/// ```ignore
/// use parallax::define_plugin;
///
/// define_plugin! {
///     name: "my_plugin",
///     version: "1.0.0",
///     author: "Me",
///     description: "My awesome plugin",
///     elements: [
///         {
///             name: "myfilter",
///             description: "A filter element",
///             element_type: 1, // 0=Source, 1=Transform, 2=Sink
///             create: || DynAsyncElement::new_box(TransformAdapter::new(MyFilter::new())),
///         }
///     ]
/// }
/// ```
#[macro_export]
macro_rules! define_plugin {
    (
        name: $name:literal,
        version: $version:literal,
        author: $author:literal,
        description: $desc:literal,
        elements: [
            $(
                {
                    name: $elem_name:literal,
                    description: $elem_desc:literal,
                    element_type: $elem_type:expr,
                    create: $create:expr $(,)?
                }
            ),* $(,)?
        ]
    ) => {
        // Element name constants
        $(
            $crate::plugin::paste::paste! {
                static [<ELEM_NAME_ $elem_name:upper>]: &[u8] = concat!($elem_name, "\0").as_bytes();
                static [<ELEM_DESC_ $elem_name:upper>]: &[u8] = concat!($elem_desc, "\0").as_bytes();

                #[unsafe(no_mangle)]
                extern "C" fn [<create_ $elem_name>]() -> *mut std::ffi::c_void {
                    let creator: fn() -> Box<$crate::element::DynAsyncElement<'static>> = $create;
                    let element = creator();
                    $crate::plugin::element_to_raw(element)
                }
            }
        )*

        // Plugin metadata
        static PLUGIN_NAME: &[u8] = concat!($name, "\0").as_bytes();
        static PLUGIN_VERSION: &[u8] = concat!($version, "\0").as_bytes();
        static PLUGIN_AUTHOR: &[u8] = concat!($author, "\0").as_bytes();
        static PLUGIN_DESC: &[u8] = concat!($desc, "\0").as_bytes();

        // Element descriptors array
        $crate::plugin::paste::paste! {
            static ELEMENT_DESCRIPTORS: &[$crate::plugin::ElementDescriptor] = &[
                $(
                    $crate::plugin::ElementDescriptor {
                        name: [<ELEM_NAME_ $elem_name:upper>].as_ptr() as *const std::ffi::c_char,
                        description: [<ELEM_DESC_ $elem_name:upper>].as_ptr() as *const std::ffi::c_char,
                        element_type: $elem_type,
                        create: [<create_ $elem_name>],
                        destroy: None,
                    },
                )*
            ];
        }

        // Plugin descriptor
        static PLUGIN_DESCRIPTOR: $crate::plugin::PluginDescriptor = $crate::plugin::PluginDescriptor {
            abi_version: $crate::plugin::PARALLAX_ABI_VERSION,
            name: PLUGIN_NAME.as_ptr() as *const std::ffi::c_char,
            version: PLUGIN_VERSION.as_ptr() as *const std::ffi::c_char,
            author: PLUGIN_AUTHOR.as_ptr() as *const std::ffi::c_char,
            description: PLUGIN_DESC.as_ptr() as *const std::ffi::c_char,
            num_elements: ELEMENT_DESCRIPTORS.len() as u32,
            elements: ELEMENT_DESCRIPTORS.as_ptr(),
        };

        /// Plugin entry point.
        #[unsafe(no_mangle)]
        pub extern "C" fn parallax_plugin_descriptor() -> *const $crate::plugin::PluginDescriptor {
            &PLUGIN_DESCRIPTOR
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    /// #542: the author and the descriptions are optional, and a plugin may
    /// leave them null. `validate` accepted that, and `from_descriptor`
    /// then dereferenced the null pointers.
    #[test]
    fn a_descriptor_without_author_or_descriptions_reads_as_empty() {
        unsafe extern "C" fn create() -> *mut std::ffi::c_void {
            std::ptr::null_mut()
        }
        let elements = [ElementDescriptor {
            name: c"quiet".as_ptr(),
            description: std::ptr::null(),
            element_type: 1,
            create,
            destroy: None,
        }];
        let desc = PluginDescriptor {
            abi_version: PARALLAX_ABI_VERSION,
            name: c"terse".as_ptr(),
            version: c"1.0.0".as_ptr(),
            author: std::ptr::null(),
            description: std::ptr::null(),
            num_elements: 1,
            elements: elements.as_ptr(),
        };
        // SAFETY: every pointer is null or a static C string.
        let info = unsafe {
            desc.validate().unwrap();
            PluginInfo::from_descriptor(&desc)
        };
        assert_eq!(info.name, "terse");
        assert_eq!(info.author, "");
        assert_eq!(info.description, "");
        assert_eq!(info.elements[0].name, "quiet");
        assert_eq!(info.elements[0].description, "");
    }

    /// #627: the name and version accessors read a null pointer as their
    /// default, as their `# Safety` sections now say; `validate` is what
    /// keeps a plugin with a null name or version from loading.
    #[test]
    fn a_null_name_or_version_reads_as_the_default_and_does_not_validate() {
        unsafe extern "C" fn create() -> *mut std::ffi::c_void {
            std::ptr::null_mut()
        }
        let mut elements = [ElementDescriptor {
            name: std::ptr::null(),
            description: std::ptr::null(),
            element_type: 1,
            create,
            destroy: None,
        }];
        let mut desc = PluginDescriptor {
            abi_version: PARALLAX_ABI_VERSION,
            name: std::ptr::null(),
            version: std::ptr::null(),
            author: std::ptr::null(),
            description: std::ptr::null(),
            num_elements: 1,
            elements: elements.as_ptr(),
        };
        // SAFETY: every pointer is null or a static C string, and `elements`
        // outlives each use of `desc`.
        unsafe {
            assert_eq!(desc.name_str(), "unknown");
            assert_eq!(desc.version_str(), "0.0.0");
            assert_eq!(desc.elements()[0].name_str(), "unknown");
            let info = PluginInfo::from_descriptor(&desc);
            assert_eq!(info.name, "unknown");
            assert_eq!(info.version, "0.0.0");
            assert_eq!(info.elements[0].name, "unknown");
            assert_eq!(desc.validate(), Err("Plugin name is null"));

            desc.name = c"terse".as_ptr();
            assert_eq!(desc.validate(), Err("Plugin version is null"));

            desc.version = c"1.0.0".as_ptr();
            assert_eq!(desc.validate(), Err("Element name is null"));

            elements[0].name = c"quiet".as_ptr();
            desc.elements = elements.as_ptr();
            assert_eq!(desc.validate(), Ok(()));
        }
    }

    #[test]
    fn test_abi_version() {
        // Pinned so a vtable change to AsyncElementDyn has to be a decision.
        // 2: set_output_budget. 10: retained_buffers (#189). 12: finish
        // (#221). 13: set_clock takes a shared SyncBase (#265). 14: a Text
        // arm on MediaFormat/FormatCaps (#279). 15: ExecutionHints lost its
        // isolation fields (#322). 16: the muxer pad slots (#351). 17:
        // AudioCodec::Flac (#323). 18: take_pending (#463). 19: as_sync_element
        // is gone (#452). 20: SampleFormat's byte-order variants (#462). 21:
        // input_caps/output_caps are gone (#474). 22: MessageKind::Chapters
        // (#327) — bus messages cross by value. 23: SyncBase's playout delay
        // (#347). 24: SharedArena holds one per-process mapping (#540, #917)
        // — inside every Buffer. 25: SyncBase's newest flush under way (#956).
        assert_eq!(PARALLAX_ABI_VERSION, 25);
    }

    /// The size and alignment of what crosses the boundary besides the
    /// vtable (#918): `SharedArena` lost two fields (#540) and nothing here
    /// noticed until a release audit did (#917).
    ///
    /// When this fails, a plugin built before the change reads the type at
    /// the wrong offsets: bump [`PARALLAX_ABI_VERSION`] with a line of
    /// history, then write the new numbers here. A new compiler can move
    /// them too, and a plugin is built with the host's, so those need no
    /// bump. A change that keeps a type's size — two fields swapped, a
    /// variant added — passes, and is still the reviewer's to see.
    #[test]
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    fn the_types_that_cross_keep_their_layout() {
        // `smallvec`'s `union` feature, which `rtsp` turns on through a
        // dependency, takes a word off every type with a `SmallVec` in it:
        // the case of a plugin not built with the host's features (#858).
        let union = 4 * size_of::<u64>() - size_of::<smallvec::SmallVec<[u64; 2]>>();
        macro_rules! layouts {
            ($(($t:ty, $size:expr, $align:literal),)*) => {
                [$((stringify!($t), [size_of::<$t>(), align_of::<$t>()], [$size, $align])),*]
            };
        }
        let moved: Vec<_> = layouts![
            (crate::buffer::Buffer, 504 - union, 8),
            (crate::buffer::MemoryHandle, 160, 8),
            (crate::memory::SharedSlotRef, 144, 8),
            (crate::memory::SharedArena, 96, 8),
            (crate::memory::OutputBudget, 16, 8),
            (crate::memory::MemoryType, 1, 1),
            (crate::metadata::Metadata, 336 - union, 8),
            (crate::format::MediaFormat, 20, 4),
            (crate::format::FormatCaps, 112, 8),
            (crate::format::ElementMediaCaps, 384 - union, 8),
            (crate::element::ExecutionHints, 4, 1),
            (crate::element::Output, 504 - union, 8),
            (crate::element::SourceResult, 504 - union, 8),
            (crate::element::DemuxResult, 24, 8),
            (crate::event::Event, 184, 8),
            (crate::event::EventResult, 16, 8),
            (crate::event::PipelineItem, 504 - union, 8),
            (crate::error::Error, 48, 8),
            (crate::pipeline::bus::Message, 120, 8),
            (crate::pipeline::bus::MessageKind, 80, 8),
            (crate::pipeline::bus::BusHandle, 32, 8),
            (crate::pipeline::EndReason, 48, 8),
            (crate::pipeline::SyncBase, 96, 8),
            (crate::pipeline::seek::SeekTranslation, 32, 8),
            (crate::pipeline::seek::PositionQuery, 24, 8),
            (crate::pipeline::seek::DurationQuery, 24, 8),
            (crate::pipeline::seek::LatencyRange, 16, 8),
        ]
        .into_iter()
        .filter(|(_, is, was)| is != was)
        .collect();
        assert!(moved.is_empty(), "(type, [size, align], was): {moved:#?}");
    }

    #[test]
    fn test_element_descriptor_size() {
        // Ensure the struct has a predictable size for C ABI
        let size = std::mem::size_of::<ElementDescriptor>();
        assert!(size > 0);
    }

    #[test]
    fn test_plugin_descriptor_size() {
        let size = std::mem::size_of::<PluginDescriptor>();
        assert!(size > 0);
    }
}
