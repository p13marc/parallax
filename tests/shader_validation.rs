//! The core's shaders are WGSL a browser or wgpu compiles at run time; here
//! they are parsed and validated at test time, by the compiler wgpu uses.
//!
//! The core cannot do this itself — it names no GPU library — so its own
//! tests pin the text (bindings, the uniform block) and this pins that the
//! text is a shader. A slip in `tile.wgsl` would otherwise first show as a
//! browser's validation error, which retires WebGPU for the whole wall
//! (#450).
#![cfg(feature = "display-gpu")]

use wgpu::naga::{
    front::wgsl,
    valid::{Capabilities, ValidationFlags, Validator},
};

fn validate(name: &str, source: &str, entries: [&str; 2]) {
    let module = wgsl::parse_str(source)
        .unwrap_or_else(|e| panic!("{name} does not parse:\n{}", e.emit_to_string(source)));
    Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&module)
        .unwrap_or_else(|e| panic!("{name} is not valid: {e:?}"));
    for entry in entries {
        assert!(
            module.entry_points.iter().any(|p| p.name == entry),
            "{name} has no `{entry}` entry point"
        );
    }
}

#[test]
fn the_presentation_shader_is_valid_wgsl() {
    validate(
        "present.wgsl",
        parallax_core::video::PRESENT_WGSL,
        ["vs_main", "fs_main"],
    );
}

#[test]
fn the_tile_shader_is_valid_wgsl_for_a_copied_picture() {
    validate(
        "tile.wgsl (texture_2d)",
        &parallax_core::video::tile_shader(false),
        ["vs", "fs"],
    );
}

#[test]
fn the_tile_shader_is_valid_wgsl_for_an_imported_picture() {
    validate(
        "tile.wgsl (texture_external)",
        &parallax_core::video::tile_shader(true),
        ["vs", "fs"],
    );
}
