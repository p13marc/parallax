//! Presentation maths, with no graphics dependency.
//!
//! Everything a renderer needs to turn a decoded [`Buffer`](crate::buffer::Buffer)
//! into a picture — plane strides, the letterbox rect, the YUV matrices, the
//! shader itself — and nothing that names a graphics type.
//!
//! That constraint is the whole point. Parallax's own `AutoVideoSink` renders
//! through one `wgpu` major; a host application embedding parallax in a GUI
//! toolkit renders through whichever major that toolkit pins, and the two
//! cannot exchange types. What they *can* share is arithmetic, a `&'static str`
//! of WGSL, and the golden tests that pin them together — so that lives here,
//! unfeatured, and both sides map [`TexelFormat`] to their own enum.
//!
//! ```no_run
//! use parallax::video::{VideoFrame, fit, layout};
//! # fn demo(buffer: &parallax::buffer::Buffer) -> parallax::error::Result<()> {
//! let frame = VideoFrame::from_buffer(buffer)?;
//! let planes = layout::plane_uploads(
//!     frame.format,
//!     frame.width,
//!     frame.height,
//!     frame.layout.as_ref(),
//!     frame.data.len(),
//! )?;
//! let (x0, y0, w, h) =
//!     fit::letterbox_rect(frame.width as usize, frame.height as usize, 1280, 720);
//! # let _ = (planes, x0, y0, w, h);
//! # Ok(())
//! # }
//! ```
mod frame;
mod mailbox;

pub use frame::{FrameView, VideoFrame};
pub use mailbox::{
    DEFAULT_QUEUE_DEPTH, FrameAcceptance, FrameMailbox, FrameStats, PacedFrame, PresentationClock,
};
// The arithmetic and the shader are in `parallax-core`, which builds for
// `wasm32` too: a browser presenter shares them and their golden tests.
pub use parallax_core::video::{
    BINDING_PARAMS, BINDING_PLANES, BINDING_SAMPLER, LAYOUT_PLANAR, LAYOUT_RGB, LAYOUT_SEMIPLANAR,
    PARAMS_SIZE, PRESENT_WGSL, TexelFormat, color, fit, layout, shader_layout, shader_params,
};
