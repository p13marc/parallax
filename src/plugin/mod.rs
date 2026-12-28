//! Plugin system for dynamically loading elements.
//!
//! This module provides a plugin architecture that allows elements to be
//! loaded at runtime from shared libraries. The descriptor a plugin exports
//! is C-compatible, but its elements are Rust objects: build a plugin with
//! the host's toolchain, parallax version, cargo features and resolved
//! dependencies. The loader checks only [`PARALLAX_ABI_VERSION`] and cannot
//! detect another mismatch (`docs/plugins.md`, "Build discipline").
//!
//! # Plugin Structure
//!
//! A plugin is a shared library (.so on Linux) that exports a single symbol:
//!
//! ```c
//! const PluginDescriptor* parallax_plugin_descriptor();
//! ```
//!
//! The descriptor contains metadata about the plugin and a function to
//! create element instances.
//!
//! # Example Plugin (Rust)
//!
//! ```ignore
//! use parallax::plugin::{PluginDescriptor, ElementDescriptor};
//! use parallax::element::{Output, Transform};
//!
//! struct MyFilter;
//!
//! impl Transform for MyFilter {
//!     fn transform(&mut self, buffer: Buffer) -> Result<Output> {
//!         Ok(Output::single(buffer))
//!     }
//! }
//!
//! #[no_mangle]
//! pub extern "C" fn parallax_plugin_descriptor() -> *const PluginDescriptor {
//!     // Return static descriptor
//! }
//! ```

mod descriptor;
mod loader;
mod registry;

pub use descriptor::{
    ElementDescriptor, ElementInfo, PARALLAX_ABI_VERSION, PluginDescriptor, PluginInfo,
    element_from_raw, element_to_raw,
};
pub use loader::{Plugin, PluginError, PluginLoader};
pub use registry::PluginRegistry;

/// Re-exported for `define_plugin!`: a `macro_rules!` macro expands in the
/// *caller's* crate, so a bare `paste::paste!` in it would make every plugin
/// author add `paste` to their own manifest just to build.
#[doc(hidden)]
pub use paste;
