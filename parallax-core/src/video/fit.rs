//! Where the picture goes in the window, and how big a frame should be.
//!
//! Both are pure integer arithmetic with no rendering dependency, which is
//! the point: the CPU blit, the wgpu viewport and a host toolkit's shader
//! all call the same function, so they put the picture in exactly the same
//! place.

/// Expected byte length of a 4:2:0 planar/semi-planar frame.
///
/// I420 and NV12 pack the same total: `w*h` luma plus two half-resolution
/// chroma planes (interleaved into one for NV12).
pub fn yuv420_len(width: u32, height: u32) -> usize {
    let (w, h) = (width as usize, height as usize);
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    w * h + 2 * (cw * ch)
}

/// Where a frame's *picture* goes in the window (#266).
///
/// [`letterbox_rect`] with the display geometry applied first: non-square
/// pixels are stretched and a rotation swaps the axes, so an anamorphic DVD
/// fills the window at 16:9 rather than 3:2 and a portrait phone video gets
/// pillarboxed rather than letterboxed.
///
/// This is the function presenters call. `letterbox_rect` is the square-pixel
/// core underneath it, kept public because the arithmetic is worth testing on
/// its own.
pub fn display_rect(
    src_width: usize,
    src_height: usize,
    display: crate::format::DisplayGeometry,
    dst_width: usize,
    dst_height: usize,
) -> (usize, usize, usize, usize) {
    let (w, h) = display.display_size(src_width as u32, src_height as u32);
    letterbox_rect(w as usize, h as usize, dst_width, dst_height)
}

/// Aspect-preserving letterbox: `(x0, y0, out_width, out_height)` of the
/// image rect inside a `dst_width`×`dst_height` window; black bars fill
/// the rest.
///
/// Square pixels, upright — see [`display_rect`] for the one that honours
/// what the container said.
///
/// Callers must reject zero dimensions before calling — this divides by
/// `src_width`/`src_height`.
pub fn letterbox_rect(
    src_width: usize,
    src_height: usize,
    dst_width: usize,
    dst_height: usize,
) -> (usize, usize, usize, usize) {
    let (out_width, out_height) = if src_width * dst_height >= src_height * dst_width {
        // Width-bound: pillar-free, bars top/bottom.
        (dst_width, (src_height * dst_width / src_width).max(1))
    } else {
        // Height-bound: bars left/right.
        ((src_width * dst_height / src_height).max(1), dst_height)
    };
    (
        (dst_width - out_width) / 2,
        (dst_height - out_height) / 2,
        out_width,
        out_height,
    )
}

/// Whether the picture is shown whole or fills the window.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Zoom {
    /// The whole picture, with bars where the window is another shape.
    #[default]
    Fit,
    /// No bars: the picture covers the window and what does not fit is cut
    /// off equally on both sides.
    Fill,
}

/// What a viewer changed about how a picture is shown, on top of what the
/// stream declared.
///
/// The default changes nothing: [`view_rect`] is then [`display_rect`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct ViewAdjust {
    /// A turn added to the stream's own rotation.
    pub turn: crate::format::Rotation,
    /// The shape to show the upright picture at, `(width, height)`, instead
    /// of the one its pixels and their aspect ratio give — for a file whose
    /// container has it wrong.
    pub aspect: Option<(u32, u32)>,
    /// Whole, or filling the window.
    pub zoom: Zoom,
}

impl ViewAdjust {
    /// The rotation to draw with: the stream's, then the viewer's turn.
    pub const fn rotation(
        self,
        display: crate::format::DisplayGeometry,
    ) -> crate::format::Rotation {
        display.rotation.then(self.turn)
    }
}

/// Where the picture goes in the window with a viewer's adjustment applied,
/// as fractions of the window: `[x0, y0, width, height]`.
///
/// With [`Zoom::Fit`] this is [`display_rect`] divided by the window, to the
/// pixel. With [`Zoom::Fill`] the rect is larger than the window on one axis
/// — a negative origin and an extent past 1 — and the presenter cuts what
/// falls outside. Zero dimensions answer the whole window.
pub fn view_rect(
    src_width: usize,
    src_height: usize,
    display: crate::format::DisplayGeometry,
    adjust: ViewAdjust,
    dst_width: usize,
    dst_height: usize,
) -> [f32; 4] {
    if src_width == 0 || src_height == 0 || dst_width == 0 || dst_height == 0 {
        return [0.0, 0.0, 1.0, 1.0];
    }
    let turned = crate::format::DisplayGeometry {
        par: display.par,
        rotation: adjust.rotation(display),
    };
    let (mut w, h) = turned.display_size(src_width as u32, src_height as u32);
    if let Some((num, den)) = adjust.aspect
        && num > 0
        && den > 0
    {
        // The shape is the upright picture's: the height stands and the
        // width follows it.
        w = ((u64::from(h) * u64::from(num) + u64::from(den) / 2) / u64::from(den)).max(1) as u32;
    }
    let (w, h) = (w.max(1) as usize, h.max(1) as usize);
    let (dw, dh) = (dst_width as f32, dst_height as f32);
    match adjust.zoom {
        Zoom::Fit => {
            let (x0, y0, ow, oh) = letterbox_rect(w, h, dst_width, dst_height);
            [
                x0 as f32 / dw,
                y0 as f32 / dh,
                ow as f32 / dw,
                oh as f32 / dh,
            ]
        }
        Zoom::Fill => {
            let scale = (dw / w as f32).max(dh / h as f32);
            let (ow, oh) = (w as f32 * scale / dw, h as f32 * scale / dh);
            [(1.0 - ow) / 2.0, (1.0 - oh) / 2.0, ow, oh]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yuv420_len_matches_the_plane_math() {
        assert_eq!(yuv420_len(1920, 1080), 1920 * 1080 * 3 / 2);
        // Odd dimensions round chroma up.
        assert_eq!(yuv420_len(3, 3), 9 + 2 * 4);
    }

    #[test]
    fn letterbox_rect_is_shared_truth() {
        // 16:9 into 16:10: width-bound, bars top and bottom.
        let (x0, y0, w, h) = letterbox_rect(1920, 1080, 1920, 1200);
        assert_eq!((x0, w), (0, 1920));
        assert_eq!(h, 1080);
        assert_eq!(y0, 60);
        // Matching aspect fills.
        assert_eq!(letterbox_rect(2, 2, 8, 8), (0, 0, 8, 8));
    }

    #[test]
    fn display_geometry_reshapes_the_picture_before_it_is_fitted() {
        use crate::format::{DisplayGeometry, Rotation};

        // Anamorphic NTSC DVD: 720x480 stored, 32:27 pixels, shown at 16:9.
        // In a 16:9 window it fills to the pixel — 853 is what 720x32/27
        // rounds to, so 1599 rather than 1600 is the honest answer, and the
        // bar is half a pixel wide.
        let par = DisplayGeometry {
            par: (32, 27),
            rotation: Rotation::None,
        };
        let (_, y0, w, h) = display_rect(720, 480, par, 1600, 900);
        assert_eq!((y0, h), (0, 900));
        assert!(w >= 1599, "essentially full width, got {w}");
        // Ignoring the PAR, the same frame is 3:2 and loses 250 px a side.
        assert_eq!(letterbox_rect(720, 480, 1600, 900), (125, 0, 1350, 900));

        // Portrait phone video: 1920x1080 stored, rotated a quarter turn. In
        // a landscape window it is pillarboxed, not letterboxed.
        let turned = DisplayGeometry {
            par: (1, 1),
            rotation: Rotation::Cw90,
        };
        let (x0, _, w, h) = display_rect(1920, 1080, turned, 1600, 900);
        assert_eq!((w, h), (506, 900), "tall picture, height-bound");
        assert_eq!(x0, (1600 - 506) / 2);

        // The identity changes nothing, which is what lets a consumer apply it
        // unconditionally.
        let same = DisplayGeometry::default();
        assert_eq!(
            display_rect(1920, 1080, same, 1280, 720),
            letterbox_rect(1920, 1080, 1280, 720)
        );
    }

    #[test]
    fn a_rotated_anamorphic_frame_stretches_along_the_right_axis() {
        use crate::format::{DisplayGeometry, Rotation};

        // The order matters: stretch, then swap. 720x480 at 32:27 displays as
        // 853x480 upright, so a quarter turn makes it 480 wide and 853 tall —
        // not 853 wide and 480 tall with the stretch on the other axis.
        let g = DisplayGeometry {
            par: (32, 27),
            rotation: Rotation::Cw90,
        };
        assert_eq!(g.display_size(720, 480), (480, 853));
    }

    fn close(a: [f32; 4], b: [f32; 4]) {
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < 1e-3, "{a:?} != {b:?}");
        }
    }

    #[test]
    fn an_unadjusted_view_is_the_display_rect() {
        use crate::format::{DisplayGeometry, Rotation};
        for (sw, sh, display, dw, dh) in [
            (1920, 1080, DisplayGeometry::default(), 1280, 800),
            (
                720,
                480,
                DisplayGeometry {
                    par: (32, 27),
                    rotation: Rotation::None,
                },
                1920,
                1080,
            ),
            (
                1920,
                1080,
                DisplayGeometry {
                    par: (1, 1),
                    rotation: Rotation::Cw90,
                },
                1920,
                1080,
            ),
        ] {
            let (x0, y0, w, h) = display_rect(sw, sh, display, dw, dh);
            let expected = [
                x0 as f32 / dw as f32,
                y0 as f32 / dh as f32,
                w as f32 / dw as f32,
                h as f32 / dh as f32,
            ];
            assert_eq!(
                view_rect(sw, sh, display, ViewAdjust::default(), dw, dh),
                expected
            );
        }
    }

    #[test]
    fn a_turn_adds_to_the_streams_rotation() {
        use crate::format::{DisplayGeometry, Rotation};
        let sideways = DisplayGeometry {
            par: (1, 1),
            rotation: Rotation::Cw90,
        };
        let turn = |turn| ViewAdjust {
            turn,
            ..ViewAdjust::default()
        };
        assert_eq!(turn(Rotation::Cw90).rotation(sideways), Rotation::Cw180);
        assert_eq!(turn(Rotation::Cw270).rotation(sideways), Rotation::None);
        assert_eq!(Rotation::Cw270.then(Rotation::Cw180), Rotation::Cw90);

        // 16:9 turned a quarter in a 16:9 window: pillarboxed, 9:16.
        let rect = view_rect(
            1920,
            1080,
            DisplayGeometry::default(),
            turn(Rotation::Cw90),
            1920,
            1080,
        );
        close(rect, [0.342, 0.0, 0.316, 1.0]);
    }

    #[test]
    fn filling_covers_the_window_and_centres_the_overflow() {
        use crate::format::DisplayGeometry;
        let fill = ViewAdjust {
            zoom: Zoom::Fill,
            ..ViewAdjust::default()
        };
        // 4:3 in a 16:9 window: full width, a third taller than the window.
        let rect = view_rect(640, 480, DisplayGeometry::default(), fill, 1600, 900);
        close(rect, [0.0, -1.0 / 6.0, 1.0, 4.0 / 3.0]);
        // The same shape as the window: filling is fitting.
        let rect = view_rect(1920, 1080, DisplayGeometry::default(), fill, 1280, 720);
        close(rect, [0.0, 0.0, 1.0, 1.0]);
    }

    #[test]
    fn a_forced_shape_replaces_the_one_the_pixels_give() {
        use crate::format::{DisplayGeometry, Rotation};
        // 4:3 pixels shown as 16:9 in a 16:9 window: no bars.
        let wide = ViewAdjust {
            aspect: Some((16, 9)),
            ..ViewAdjust::default()
        };
        let rect = view_rect(640, 480, DisplayGeometry::default(), wide, 1600, 900);
        close(rect, [0.0, 0.0, 1.0, 1.0]);
        // It is the upright picture's shape: a turned frame is still 16:9.
        let turned = DisplayGeometry {
            par: (1, 1),
            rotation: Rotation::Cw90,
        };
        let rect = view_rect(480, 640, turned, wide, 1600, 900);
        close(rect, [0.0, 0.0, 1.0, 1.0]);
        // A nonsense shape is ignored.
        let none = ViewAdjust {
            aspect: Some((0, 9)),
            ..ViewAdjust::default()
        };
        assert_eq!(
            view_rect(640, 480, DisplayGeometry::default(), none, 1600, 900),
            view_rect(
                640,
                480,
                DisplayGeometry::default(),
                ViewAdjust::default(),
                1600,
                900
            )
        );
    }

    #[test]
    fn nothing_to_show_or_nowhere_to_show_it_is_the_whole_window() {
        use crate::format::DisplayGeometry;
        let whole = [0.0, 0.0, 1.0, 1.0];
        assert_eq!(
            view_rect(
                0,
                480,
                DisplayGeometry::default(),
                ViewAdjust::default(),
                10,
                10
            ),
            whole
        );
        assert_eq!(
            view_rect(
                640,
                480,
                DisplayGeometry::default(),
                ViewAdjust::default(),
                0,
                10
            ),
            whole
        );
    }
}
