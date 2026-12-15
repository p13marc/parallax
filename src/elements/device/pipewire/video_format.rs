//! Raw video over PipeWire, for the capture sources (#394, #444): the
//! formats a stream offers, what it was granted, and a granted frame copied
//! packed into a slot — the one copy PipeWire's buffer needs before it goes
//! back.

use pipewire as pw;
use pw::spa;
use spa::param::video::{VideoFormat, VideoInfoRaw};

use crate::clock::ClockTime;
use crate::format::{Framerate, PixelFormat};

/// The packed RGB formats a capture stream offers, best first. Each has a
/// [`PixelFormat`] that holds its bytes as they are, so the copy out of
/// PipeWire's buffer is the only one.
pub(in crate::elements::device) const RGB_FORMATS: [VideoFormat; 6] = [
    VideoFormat::BGRx,
    VideoFormat::BGRA,
    VideoFormat::RGBx,
    VideoFormat::RGBA,
    VideoFormat::RGB,
    VideoFormat::BGR,
];

/// What a camera stream offers (#444): the packed 4:2:2 formats a UVC
/// camera sends raw — YUY2 is what the usual laptop webcam has — then the
/// RGB ones, for a virtual camera. MJPG is compressed, and not offered.
pub(in crate::elements::device) const CAMERA_FORMATS: [VideoFormat; 8] = [
    VideoFormat::YUY2,
    VideoFormat::UYVY,
    VideoFormat::BGRx,
    VideoFormat::BGRA,
    VideoFormat::RGBx,
    VideoFormat::RGBA,
    VideoFormat::RGB,
    VideoFormat::BGR,
];

/// The [`PixelFormat`] that holds a PipeWire format's bytes as they are.
///
/// The fourth byte of an `x` format is padding. Read as alpha it is whatever
/// the compositor left there: the colour converters do not read it, but a
/// consumer that blends would.
pub(in crate::elements::device) fn pixel_format(format: VideoFormat) -> Option<PixelFormat> {
    match format {
        VideoFormat::BGRx | VideoFormat::BGRA => Some(PixelFormat::Bgra),
        VideoFormat::RGBx | VideoFormat::RGBA => Some(PixelFormat::Rgba),
        VideoFormat::RGB => Some(PixelFormat::Rgb24),
        VideoFormat::BGR => Some(PixelFormat::Bgr24),
        VideoFormat::YUY2 => Some(PixelFormat::Yuyv),
        VideoFormat::UYVY => Some(PixelFormat::Uyvy),
        _ => None,
    }
}

/// The bytes of one packed row of `width` pixels, for the formats that are
/// one plane: the core's packed layout (`PlaneLayout`) says the same.
fn packed_row_bytes(format: PixelFormat, width: u32) -> Option<usize> {
    let width = width as usize;
    match format {
        // Two pixels in four bytes.
        PixelFormat::Yuyv | PixelFormat::Uyvy => Some(width * 2),
        other => Some(width * other.bytes_per_pixel()?),
    }
}

/// What a video stream was granted: the format, the picture's size, and its
/// rate when it has a fixed one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::elements::device) struct Granted {
    pub(in crate::elements::device) format: PixelFormat,
    pub(in crate::elements::device) width: u32,
    pub(in crate::elements::device) height: u32,
    /// `None` for a variable rate: PipeWire's `0/1`, which a compositor
    /// grants when it sends a frame only when the screen changes.
    pub(in crate::elements::device) framerate: Option<Framerate>,
}

impl Granted {
    /// Read a `Format` param. `None` for one that is not raw video in a
    /// format this module maps, or that names no size.
    pub(in crate::elements::device) fn from_param(param: &spa::pod::Pod) -> Option<Self> {
        let mut info = VideoInfoRaw::default();
        info.parse(param).ok()?;
        let format = pixel_format(info.format())?;
        let size = info.size();
        let rate = info.framerate();
        Self::new(
            format,
            size.width,
            size.height,
            Framerate::new(rate.num, rate.denom),
        )
    }

    /// `None` for a zero size, a format that is not one packed plane, or
    /// packed 4:2:2 at an odd width. Its rows hold pixel pairs, so such a
    /// row is a pair wider than the width, which the core's packed layout
    /// (two bytes a pixel) does not describe.
    pub(in crate::elements::device) fn new(
        format: PixelFormat,
        width: u32,
        height: u32,
        framerate: Framerate,
    ) -> Option<Self> {
        packed_row_bytes(format, 1)?;
        let pairs = matches!(format, PixelFormat::Yuyv | PixelFormat::Uyvy);
        if pairs && width % 2 == 1 {
            return None;
        }
        (width > 0 && height > 0).then_some(Self {
            format,
            width,
            height,
            framerate: (framerate.num > 0 && framerate.den > 0).then_some(framerate),
        })
    }

    /// The bytes of one packed row.
    pub(in crate::elements::device) fn row_bytes(&self) -> usize {
        // `new` admits only the formats that have one.
        packed_row_bytes(self.format, self.width).unwrap_or(0)
    }

    /// The bytes of one packed frame.
    pub(in crate::elements::device) fn frame_len(&self) -> usize {
        self.row_bytes() * self.height as usize
    }

    /// How long a frame lasts at the granted rate; `None` at a variable one.
    pub(in crate::elements::device) fn frame_duration(&self) -> Option<ClockTime> {
        self.framerate
            .map(|rate| ClockTime::from_nanos(rate.frame_duration_ns()))
    }

    /// Copy a frame out of PipeWire's mapping into `dst`, packed: `height`
    /// rows of [`row_bytes`](Self::row_bytes), `stride` bytes apart, from the
    /// start of `src` (the chunk's offset already applied). `None`, and
    /// nothing written, when `src` is too short for that, the stride is
    /// shorter than a row, or `dst` is smaller than a frame.
    pub(in crate::elements::device) fn copy_packed(
        &self,
        src: &[u8],
        stride: usize,
        dst: &mut [u8],
    ) -> Option<()> {
        let (row, rows) = (self.row_bytes(), self.height as usize);
        let needed = stride.checked_mul(rows - 1)?.checked_add(row)?;
        if stride < row || src.len() < needed || dst.len() < self.frame_len() {
            return None;
        }
        if stride == row {
            dst[..self.frame_len()].copy_from_slice(&src[..self.frame_len()]);
        } else {
            for (out, line) in dst.chunks_exact_mut(row).zip(src.chunks(stride)).take(rows) {
                out.copy_from_slice(&line[..row]);
            }
        }
        Some(())
    }
}

/// The `EnumFormat` param a capture stream offers: raw video in `formats`,
/// any size up to 4096², any rate up to 120 fps.
pub(in crate::elements::device) fn enum_format_pod(
    formats: &[VideoFormat],
) -> Result<Vec<u8>, String> {
    use spa::param::format::{FormatProperties, MediaSubtype, MediaType};
    use spa::pod::{ChoiceValue, Property, PropertyFlags, Value};
    use spa::utils::{Choice, ChoiceEnum, ChoiceFlags, Fraction, Id, Rectangle};

    let first = *formats.first().ok_or("no format to offer")?;
    let property = |key: FormatProperties, value: Value| Property {
        key: key.as_raw(),
        flags: PropertyFlags::empty(),
        value,
    };
    let object = spa::pod::Object {
        type_: spa::utils::SpaTypes::ObjectParamFormat.as_raw(),
        id: spa::param::ParamType::EnumFormat.as_raw(),
        properties: vec![
            property(
                FormatProperties::MediaType,
                Value::Id(Id(MediaType::Video.as_raw())),
            ),
            property(
                FormatProperties::MediaSubtype,
                Value::Id(Id(MediaSubtype::Raw.as_raw())),
            ),
            property(
                FormatProperties::VideoFormat,
                Value::Choice(ChoiceValue::Id(Choice(
                    ChoiceFlags::empty(),
                    ChoiceEnum::Enum {
                        default: Id(first.as_raw()),
                        alternatives: formats.iter().map(|f| Id(f.as_raw())).collect(),
                    },
                ))),
            ),
            property(
                FormatProperties::VideoSize,
                Value::Choice(ChoiceValue::Rectangle(Choice(
                    ChoiceFlags::empty(),
                    ChoiceEnum::Range {
                        default: Rectangle {
                            width: 1920,
                            height: 1080,
                        },
                        min: Rectangle {
                            width: 1,
                            height: 1,
                        },
                        max: Rectangle {
                            width: 4096,
                            height: 4096,
                        },
                    },
                ))),
            ),
            property(
                FormatProperties::VideoFramerate,
                Value::Choice(ChoiceValue::Fraction(Choice(
                    ChoiceFlags::empty(),
                    ChoiceEnum::Range {
                        default: Fraction { num: 30, denom: 1 },
                        min: Fraction { num: 0, denom: 1 },
                        max: Fraction { num: 120, denom: 1 },
                    },
                ))),
            ),
        ],
    };
    let (cursor, _) = spa::pod::serialize::PodSerializer::serialize(
        std::io::Cursor::new(Vec::new()),
        &Value::Object(object),
    )
    .map_err(|e| format!("serializing the video format: {e:?}"))?;
    Ok(cursor.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bgra(width: u32, height: u32) -> Granted {
        Granted::new(PixelFormat::Bgra, width, height, Framerate::new(0, 1)).unwrap()
    }

    #[test]
    fn every_offered_format_has_a_pixel_format_that_holds_it() {
        for format in RGB_FORMATS {
            assert!(pixel_format(format).is_some(), "{format:?}");
        }
        assert_eq!(pixel_format(VideoFormat::RGB), Some(PixelFormat::Rgb24));
        assert_eq!(pixel_format(VideoFormat::BGRx), Some(PixelFormat::Bgra));
        assert_eq!(pixel_format(VideoFormat::NV12), None, "not offered here");
        for format in CAMERA_FORMATS {
            assert!(pixel_format(format).is_some(), "{format:?}");
        }
        assert_eq!(pixel_format(VideoFormat::YUY2), Some(PixelFormat::Yuyv));
    }

    #[test]
    fn a_yuyv_row_is_two_bytes_a_pixel_as_the_core_lays_it_out() {
        let granted = Granted::new(PixelFormat::Yuyv, 640, 480, Framerate::FPS_30).unwrap();
        assert_eq!(granted.row_bytes(), 1280);
        assert_eq!(granted.frame_len(), PixelFormat::Yuyv.buffer_size(640, 480));
    }

    #[test]
    fn a_padded_frame_is_copied_packed() {
        // Two rows of two BGRA pixels, each row padded to 12 bytes.
        let granted = bgra(2, 2);
        let mut src = vec![0xEE; 24];
        src[..8].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        src[12..20].copy_from_slice(&[9, 10, 11, 12, 13, 14, 15, 16]);
        let mut dst = vec![0; granted.frame_len()];
        granted.copy_packed(&src, 12, &mut dst).unwrap();
        assert_eq!(dst, (1..=16).collect::<Vec<u8>>());
    }

    #[test]
    fn the_last_row_needs_no_padding_after_it() {
        // A mapping that ends at the last row's last pixel is enough.
        let granted = bgra(2, 2);
        let src = vec![7; 12 + 8];
        let mut dst = vec![0; 16];
        assert!(granted.copy_packed(&src, 12, &mut dst).is_some());
        assert!(dst.iter().all(|&b| b == 7));
    }

    #[test]
    fn a_mapping_too_short_or_a_stride_too_narrow_is_refused() {
        let granted = bgra(2, 2);
        let mut dst = vec![0; 16];
        assert!(
            granted.copy_packed(&[0; 19], 12, &mut dst).is_none(),
            "short"
        );
        assert!(
            granted.copy_packed(&[0; 64], 4, &mut dst).is_none(),
            "stride < row"
        );
        assert!(
            granted.copy_packed(&[0; 16], 8, &mut [0; 15]).is_none(),
            "dst short"
        );
        assert!(dst.iter().all(|&b| b == 0), "nothing written");
    }

    #[test]
    fn a_variable_rate_has_no_frame_duration() {
        assert_eq!(bgra(2, 2).frame_duration(), None);
        let fixed = Granted::new(PixelFormat::Rgb24, 2, 2, Framerate::FPS_30).unwrap();
        assert_eq!(
            fixed.frame_duration(),
            Some(ClockTime::from_nanos(33_333_333))
        );
        assert_eq!(fixed.row_bytes(), 6);
    }

    /// #444 review: a 4:2:2 row holds pixel pairs, so an odd width is not
    /// granted; an odd width of a format with whole pixels is.
    #[test]
    fn packed_4_2_2_at_an_odd_width_is_no_grant() {
        for format in [PixelFormat::Yuyv, PixelFormat::Uyvy] {
            assert!(Granted::new(format, 641, 480, Framerate::FPS_30).is_none());
            assert!(Granted::new(format, 640, 481, Framerate::FPS_30).is_some());
        }
        assert!(Granted::new(PixelFormat::Rgb24, 641, 480, Framerate::FPS_30).is_some());
    }

    #[test]
    fn no_size_or_no_fixed_pixel_size_is_no_grant() {
        assert!(Granted::new(PixelFormat::Bgra, 0, 2, Framerate::FPS_30).is_none());
        assert!(Granted::new(PixelFormat::I420, 2, 2, Framerate::FPS_30).is_none());
    }

    #[test]
    fn the_offer_is_a_pod_pipewire_can_read() {
        let bytes = enum_format_pod(&RGB_FORMATS).unwrap();
        assert!(spa::pod::Pod::from_bytes(&bytes).is_some());
        let bytes = enum_format_pod(&CAMERA_FORMATS).unwrap();
        assert!(spa::pod::Pod::from_bytes(&bytes).is_some());
        assert!(enum_format_pod(&[]).is_err());
    }
}
