//! The plugin-authoring proc-macros, expanded and called (#322).
//!
//! `parallax-macros` generated code that named `parallax::element::ElementDyn`
//! — a trait that no longer existed — and `#[no_mangle]`, which edition 2024
//! rejects; and the `macros` feature re-exported nothing, so nobody could reach
//! the macros to find out. Nothing compiled their output. This does: an element
//! of each kind, a plugin collecting them, and the descriptor read back the way
//! the loader reads it.

#![cfg(feature = "macros")]

use std::ffi::CStr;

use parallax::buffer::Buffer;
use parallax::element::{
    ConsumeContext, Output, ProduceContext, ProduceResult, Sink, Source, Transform,
};
use parallax::error::Result;
use parallax::macros::{pipeline_element, plugin};

#[pipeline_element(name = "macro-passthrough", description = "Passes buffers through")]
#[derive(Default)]
pub struct Passthrough;

impl Transform for Passthrough {
    fn transform(&mut self, buffer: Buffer) -> Result<Output> {
        Ok(Output::single(buffer))
    }
}

#[pipeline_element(name = "macro-source", element_type = "Source")]
#[derive(Default)]
pub struct EmptySource;

impl Source for EmptySource {
    fn produce(&mut self, _ctx: &mut ProduceContext) -> Result<ProduceResult> {
        Ok(ProduceResult::Eos)
    }
}

#[pipeline_element(name = "macro-sink", element_type = "Sink")]
#[derive(Default)]
pub struct DiscardSink;

impl Sink for DiscardSink {
    fn consume(&mut self, _ctx: &ConsumeContext) -> Result<()> {
        Ok(())
    }
}

plugin! {
    name: "macro-plugin",
    version: "0.1.0",
    author: "parallax tests",
    description: "Built with parallax::macros",
    elements: [Passthrough, EmptySource, DiscardSink],
}

fn text(ptr: *const std::ffi::c_char) -> &'static str {
    // SAFETY: every string the macros emit is a NUL-terminated static.
    unsafe { CStr::from_ptr(ptr) }.to_str().unwrap()
}

#[test]
fn the_macros_build_a_descriptor_the_loader_can_read() {
    // SAFETY: the entry point returns a pointer to a static descriptor.
    let descriptor = unsafe { &*parallax_plugin_descriptor() };
    assert_eq!(
        descriptor.abi_version,
        parallax::plugin::PARALLAX_ABI_VERSION
    );
    assert_eq!(text(descriptor.name), "macro-plugin");
    assert_eq!(text(descriptor.version), "0.1.0");
    assert_eq!(descriptor.num_elements, 3);

    // SAFETY: `elements` points at `num_elements` static descriptors.
    let elements = unsafe {
        std::slice::from_raw_parts(descriptor.elements, descriptor.num_elements as usize)
    };
    let found: Vec<(&str, i32)> = elements
        .iter()
        .map(|e| (text(e.name), e.element_type))
        .collect();
    assert_eq!(
        found,
        [
            ("macro-passthrough", 1),
            ("macro-source", 0),
            ("macro-sink", 2)
        ]
    );
}

#[test]
fn each_create_function_builds_a_live_element() {
    // SAFETY: as above.
    let descriptor = unsafe { &*parallax_plugin_descriptor() };
    let elements = unsafe {
        std::slice::from_raw_parts(descriptor.elements, descriptor.num_elements as usize)
    };
    for element in elements {
        // SAFETY: `create` is the macro-generated constructor; its pointer is
        // what `element_from_raw` takes back.
        let raw = unsafe { (element.create)() };
        assert!(!raw.is_null(), "{} created nothing", text(element.name));
        let boxed = unsafe { parallax::plugin::element_from_raw(raw) };
        drop(boxed);
    }
}
