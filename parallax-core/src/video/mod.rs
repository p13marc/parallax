//! Presentation maths, with no graphics dependency and no buffer type.
//!
//! Plane geometry, the letterbox rect, the YUV matrices and the shader
//! itself — what a renderer on any graphics stack, native or in a browser,
//! needs to agree with every other renderer about what a frame looks like.

pub mod color;
pub mod fit;
pub mod layout;

pub use layout::TexelFormat;

use crate::error::{Error, Result};
use crate::format::PixelFormat;

/// The presentation shader, shared verbatim by every backend.
///
/// Plain WGSL: no extensions, no `f16`, one bind group of five entries. That
/// is what lets one string compile under two different `naga` majors — the
/// engine's own wgpu and a GUI host's, which need not be the same — and it
/// is worth keeping true.
///
/// Bindings are [`BINDING_SAMPLER`], [`BINDING_PLANES`] — luma (or the
/// packed RGB plane), Cb (or NV12's interleaved chroma), Cr — and
/// [`BINDING_PARAMS`], the [`shader_params`] uniform.
pub const PRESENT_WGSL: &str = include_str!("present.wgsl");

/// The shader a browser's WebGPU draws a decoded picture with (#450): the
/// geometry of [`fit`], and no colour maths — the browser hands over RGB.
///
/// Without the picture's own binding, which [`tile_shader`] appends: the
/// two kinds of picture need two types, and a browser refuses a module that
/// names one it does not have.
pub const TILE_WGSL: &str = include_str!("tile.wgsl");

/// Size of the uniform block [`TILE_WGSL`] declares, in bytes.
pub const TILE_PARAMS_SIZE: usize = 32;

/// [`TILE_WGSL`] with the picture bound at `@binding(2)` and the fragment
/// stage that samples it: an external texture (a frame imported from the
/// decoder, no copy) or an ordinary one (a picture copied in).
pub fn tile_shader(external: bool) -> String {
    let (kind, sample) = if external {
        ("texture_external", "textureSampleBaseClampToEdge")
    } else {
        ("texture_2d<f32>", "textureSample")
    };
    format!(
        "{TILE_WGSL}\n@group(0) @binding(2) var picture: {kind};\n\n@fragment\n\
         fn fs(corner: Corner) -> @location(0) vec4f {{\n    \
         return marked({sample}(picture, picture_sampler, corner.uv), corner.uv);\n}}\n"
    )
}

/// The uniform block [`TILE_WGSL`] reads, as the eight floats it is.
///
/// `rect` is the picture's `(x, y, width, height)` in the target, in pixels
/// — [`fit::letterbox_rect`]'s answer; `target` the target's size; `mark`
/// where the reticle goes in the picture's 0..1 space, if it is drawn.
pub fn tile_params(rect: [f32; 4], target: (f32, f32), mark: Option<(f32, f32)>) -> [f32; 8] {
    // Off the picture and negative: the shader reads the sign.
    let (mark_x, mark_y) = mark.unwrap_or((-1.0, -1.0));
    [
        rect[0], rect[1], rect[2], rect[3], target.0, target.1, mark_x, mark_y,
    ]
}

/// The binding [`PRESENT_WGSL`] declares its sampler at.
pub const BINDING_SAMPLER: u32 = 0;

/// The bindings [`PRESENT_WGSL`] declares its plane textures at, in the
/// order [`layout::plane_textures`] returns them.
pub const BINDING_PLANES: [u32; layout::TEXTURE_BINDINGS] = [1, 2, 3];

/// The binding [`PRESENT_WGSL`] declares its [`shader_params`] uniform at.
pub const BINDING_PARAMS: u32 = 4;

/// Which plane arrangement [`PRESENT_WGSL`] should sample.
///
/// Planar (three single-channel planes), semi-planar (luma plus interleaved
/// chroma) or packed RGB — and *nothing else*. Colour is not encoded here:
/// it rides [`shader_params`] as numbers. That separation is the point. The
/// old `mode` enum multiplied layout by matrix into one five-value table, and
/// the shader discriminated planes with `mode >= 2u`, so adding a range axis
/// would have silently changed which texture the chroma came from.
pub const LAYOUT_PLANAR: u32 = 0;
/// See [`LAYOUT_PLANAR`]: luma plane plus an interleaved chroma plane (NV12).
pub const LAYOUT_SEMIPLANAR: u32 = 1;
/// See [`LAYOUT_PLANAR`]: one packed RGBA/BGRA texture, no conversion.
pub const LAYOUT_RGB: u32 = 2;

/// The `params.layout` value [`PRESENT_WGSL`] expects for a pixel format.
///
/// One function owns this mapping: it used to be written out three times —
/// in the wgpu backend's mode lookup, again inline where it built its
/// textures, and a third time in the dma-buf import's plane table — which is
/// three chances for a picture to come out green.
pub fn shader_layout(format: PixelFormat) -> Result<u32> {
    Ok(match format {
        PixelFormat::I420 => LAYOUT_PLANAR,
        PixelFormat::Nv12 => LAYOUT_SEMIPLANAR,
        PixelFormat::Rgba | PixelFormat::Bgra => LAYOUT_RGB,
        other => {
            return Err(Error::Element(format!(
                "video: unsupported display format {other:?}"
            )));
        }
    })
}

/// Size of the uniform block [`PRESENT_WGSL`] declares, in bytes.
pub const PARAMS_SIZE: u64 = 64;

/// Build the uniform block for one frame.
///
/// One function owns the layout because two backends write it, on two
/// different graphics stacks, and a struct they cannot share is a struct that
/// will drift. `fit` is `(x0, y0, width, height)` of the picture inside the
/// viewport in 0..1 space — `(0, 0, 1, 1)` for a backend that letterboxes
/// with its own viewport and a black clear.
///
/// `color` should already be resolved (#265): an `Unspecified` matrix falls
/// back to BT.601 here, which is the historical assumption but a worse answer
/// than the caller's own — `VideoFrame::resolved_color` is what the
/// backends in this tree pass. `rotation` (#266) is the turn `fit` was
/// already computed for: the shader inverts it when sampling, so the two must
/// come from the same [`DisplayGeometry`](crate::format::DisplayGeometry).
pub fn shader_params(
    layout: u32,
    srgb_target: bool,
    fit: [f32; 4],
    color: crate::format::ColorInfo,
    rotation: crate::format::Rotation,
) -> [u8; PARAMS_SIZE as usize] {
    let mut out = [0u8; PARAMS_SIZE as usize];
    out[0..4].copy_from_slice(&layout.to_le_bytes());
    out[4..8].copy_from_slice(&u32::from(srgb_target).to_le_bytes());
    // Quarter-turns (#266). This lives in one of the two words WGSL needed
    // as padding to put `fit` on a 16-byte boundary, so it cost nothing.
    out[8..12].copy_from_slice(&u32::from(rotation as u8).to_le_bytes());
    let mut put = |at: usize, v: [f32; 4]| {
        for (i, x) in v.iter().enumerate() {
            out[at + i * 4..at + i * 4 + 4].copy_from_slice(&x.to_le_bytes());
        }
    };
    put(16, fit);
    put(32, color::coefficients(color.matrix));
    // The shader works in 0..1, so the luma offset is normalised here rather
    // than there — one fewer constant for the WGSL to get wrong.
    let (y_offset, y_scale, c_scale) = color::expansion(color.range);
    put(48, [y_offset / 255.0, y_scale, c_scale, 0.0]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The block the tile shader declares is the block `tile_params` writes:
    /// a `vec4f` and two `vec2f`, in that order, 32 bytes.
    #[test]
    fn the_tile_shaders_block_is_the_one_written() {
        let fields: Vec<&str> = TILE_WGSL
            .split("struct Params {")
            .nth(1)
            .and_then(|rest| rest.split("};").next())
            .expect("the block is declared")
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty() && !line.starts_with("//"))
            .collect();
        assert_eq!(
            fields,
            ["rect: vec4f,", "target_size: vec2f,", "mark: vec2f,"]
        );
        assert_eq!(TILE_PARAMS_SIZE, 8 * std::mem::size_of::<f32>());

        let block = tile_params([0.0, 16.0, 64.0, 32.0], (64.0, 64.0), Some((0.5, 0.5)));
        assert_eq!(block, [0.0, 16.0, 64.0, 32.0, 64.0, 64.0, 0.5, 0.5]);
        // No reticle is a negative x, which is what the shader tests.
        let plain = tile_params([0.0, 0.0, 1.0, 1.0], (1.0, 1.0), None);
        assert!(plain[6] < 0.0);
    }

    /// Each kind of picture gets its own type and its own sampling call,
    /// and neither module names the other's.
    #[test]
    fn the_tile_shader_names_only_the_picture_it_was_asked_for() {
        let copied = tile_shader(false);
        assert!(copied.contains("@binding(2) var picture: texture_2d<f32>;"));
        assert!(copied.contains("textureSample(picture, picture_sampler, corner.uv)"));
        assert!(!copied.contains("var picture: texture_external"));

        let imported = tile_shader(true);
        assert!(imported.contains("@binding(2) var picture: texture_external;"));
        assert!(imported.contains("textureSampleBaseClampToEdge(picture"));
        assert!(!imported.contains("var picture: texture_2d"));

        for module in [copied, imported] {
            assert_eq!(module.matches("@vertex").count(), 1);
            assert_eq!(module.matches("@fragment").count(), 1);
            assert_eq!(module.matches("@binding(").count(), 3);
        }
    }

    /// The binding numbers are written twice — in the shader and here, for
    /// the presenters — and a presenter built on a number the shader does
    /// not declare fails at pipeline creation, on a machine with a GPU.
    #[test]
    fn the_binding_constants_are_what_the_shader_declares() {
        let declares = |binding: u32, what: &str| {
            PRESENT_WGSL
                .lines()
                .any(|line| line.contains(&format!("@binding({binding}) {what}")))
        };
        assert!(declares(BINDING_SAMPLER, "var samp: sampler"));
        for binding in BINDING_PLANES {
            assert!(declares(binding, "var tex_"), "plane binding {binding}");
        }
        assert!(declares(BINDING_PARAMS, "var<uniform> params"));
        assert_eq!(
            PRESENT_WGSL.matches("@binding(").count(),
            2 + BINDING_PLANES.len(),
            "a binding the constants do not name"
        );
    }

    #[test]
    fn the_shader_is_the_one_the_backends_compile() {
        // Cheap canary: the bindings, the uniform the Rust side writes and
        // the module that owns its constants are actually in the file.
        assert!(PRESENT_WGSL.contains("@group(0) @binding(4) var<uniform> params: Params;"));
        assert!(PRESENT_WGSL.contains("fn vs_main"));
        assert!(PRESENT_WGSL.contains("fn fs_main"));
        // `layout` is a WGSL reserved keyword and `planes` is what the field
        // had to be called; a rename back would compile in Rust and fail only
        // on a machine with a GPU.
        assert!(PRESENT_WGSL.contains("    planes: u32,"));
        assert!(PRESENT_WGSL.contains("    coeffs: vec4<f32>,"));
        assert!(PRESENT_WGSL.contains("    expansion: vec4<f32>,"));
        assert!(PRESENT_WGSL.contains("    rotation: u32,"));
        assert!(
            PRESENT_WGSL.contains("src/video/color.rs"),
            "the shader must point at the module that owns its constants"
        );
    }

    #[test]
    fn layouts_match_the_shaders_table() {
        assert_eq!(shader_layout(PixelFormat::I420).unwrap(), LAYOUT_PLANAR);
        assert_eq!(shader_layout(PixelFormat::Nv12).unwrap(), LAYOUT_SEMIPLANAR);
        assert_eq!(shader_layout(PixelFormat::Rgba).unwrap(), LAYOUT_RGB);
        assert_eq!(shader_layout(PixelFormat::Bgra).unwrap(), LAYOUT_RGB);
        assert!(shader_layout(PixelFormat::Yuyv).is_err());
    }

    #[test]
    fn the_uniform_block_carries_the_colour_the_caller_asked_for() {
        use crate::format::{ColorInfo, ColorMatrix, ColorRange};

        let read =
            |bytes: &[u8], at: usize| f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());

        let hd = ColorInfo {
            matrix: ColorMatrix::Bt709,
            range: ColorRange::Limited,
            ..ColorInfo::default()
        };
        let p = shader_params(
            LAYOUT_PLANAR,
            false,
            [0.0, 0.0, 1.0, 1.0],
            hd,
            crate::format::Rotation::None,
        );
        assert_eq!(p.len(), PARAMS_SIZE as usize);
        for (i, c) in color::coefficients(ColorMatrix::Bt709).iter().enumerate() {
            assert_eq!(read(&p, 32 + i * 4), *c);
        }
        assert_eq!(read(&p, 48), 16.0 / 255.0);
        assert_eq!(read(&p, 52), color::Y_SCALE);
        assert_eq!(read(&p, 56), color::C_SCALE);

        // Full range: no offset, no expansion. The bytes are the whole
        // difference between the two pictures, which is what makes this
        // testable at all without a GPU.
        let full = ColorInfo {
            range: ColorRange::Full,
            ..hd
        };
        let p = shader_params(
            LAYOUT_PLANAR,
            true,
            [0.0, 0.0, 1.0, 1.0],
            full,
            crate::format::Rotation::Cw270,
        );
        assert_eq!(u32::from_le_bytes(p[4..8].try_into().unwrap()), 1);
        // Quarter-turns, in the word that used to be padding.
        assert_eq!(u32::from_le_bytes(p[8..12].try_into().unwrap()), 3);
        assert_eq!(read(&p, 48), 0.0);
        assert_eq!(read(&p, 52), 1.0);
        assert_eq!(read(&p, 56), 1.0);
    }
}
