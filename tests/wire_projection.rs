//! #219: the IPC descriptor is a *projection* of `WireMetadata`, not a second
//! schema — and this is what makes that a fact rather than an intention.
//!
//! parallax has two ways out of a process, and until #219 they had two
//! independent metadata schemas that had already drifted apart:
//!
//! | | IPC descriptor | zenoh attachment |
//! |---|---|---|
//! | Format codes | enum **discriminants** | hand-written tables |
//! | `Metadata.rtp` | carried | **dropped** |
//! | `Metadata.planes` | dropped | **dropped** |
//! | `MediaFormat::Rtp` | `FMT_RTP` | **no mapping — silently lost** |
//!
//! Two vocabularies that happen to agree is the defect. So: one schema, two
//! encodings, and a corpus round-tripped through **both**, asserting they
//! restore an identical `Metadata`.
//!
//! It runs under **default features** on purpose. A test that only ran with
//! `zenoh` enabled would not be guarding the build that ships the IPC ring.
//!
//! ## The documented losses
//!
//! The projection is fixed-size POD, so exactly one thing cannot ride it: the
//! **custom map**, which is type-erased and unbounded. Its known byte-valued
//! entries overflow through the control socket instead
//! (`ControlMessage::MetaOverflow`). The attachment carries them inline,
//! because it can. Every other field must match, and the corpus below is
//! built to make a difference fail rather than pass by omission.

use parallax::clock::ClockTime;
use parallax::format::{
    AudioCodec, AudioFormat, ColorInfo, ColorMatrix, ColorPrimaries, ColorRange, DisplayGeometry,
    Framerate, MediaFormat, PixelFormat, PlaneDesc, PlaneLayout, Rotation, RtpEncoding, RtpFormat,
    SampleFormat, TextCodec, TransferFunction, VideoCodec, VideoFormat,
};
use parallax::memory::SharedIpcSlotRef;
use parallax::metadata::{BufferFlags, Metadata, RtpMeta};
use parallax::wire::WireMetadata;
use parallax::wire::descriptor::IpcDescriptor;

fn slot() -> SharedIpcSlotRef {
    SharedIpcSlotRef {
        arena_id: 0xABCD,
        slot_index: 7,
        data_offset: 4096,
        len: 1234,
    }
}

/// Everything the descriptor cannot carry, listed once so a reader can check
/// the list against the module docs rather than against the code.
fn strip_projection_losses(meta: &Metadata) -> Metadata {
    let mut stripped = meta.clone();
    // The custom map: type-erased and unbounded. `Metadata` has no "clear
    // custom", so rebuild the fixed part.
    let mut clean = Metadata::new();
    clean.pts = stripped.pts;
    clean.dts = stripped.dts;
    clean.duration = stripped.duration;
    clean.sequence = stripped.sequence;
    clean.stream_id = stripped.stream_id;
    clean.flags = stripped.flags;
    clean.offset = stripped.offset;
    clean.format = stripped.format.take();
    clean.coded = stripped.coded;
    clean.rtp = stripped.rtp;
    clean.planes = stripped.planes;
    clean.color = stripped.color;
    clean.display = stripped.display;
    clean
}

/// Compare the two encodings' output against the input and against each other.
fn assert_projections_agree(original: &Metadata, what: &str) {
    let expected = strip_projection_losses(original);

    // Encoding 1: the fixed-size POD projection.
    let via_descriptor = IpcDescriptor::encode(0, &slot(), original)
        .decode()
        .unwrap_or_else(|e| panic!("{what}: descriptor decode failed: {e}"))
        .1;

    // Encoding 2: the rkyv attachment, through its real byte form.
    let wire = WireMetadata::from_metadata(original, &[]);
    let via_attachment = WireMetadata::decode(&wire.encode())
        .unwrap_or_else(|| panic!("{what}: attachment decode failed"))
        .to_metadata();

    for (label, got) in [
        ("descriptor", &via_descriptor),
        ("attachment", &via_attachment),
    ] {
        assert_eq!(got.pts, expected.pts, "{what}/{label}: pts");
        assert_eq!(got.dts, expected.dts, "{what}/{label}: dts");
        assert_eq!(got.duration, expected.duration, "{what}/{label}: duration");
        assert_eq!(got.sequence, expected.sequence, "{what}/{label}: sequence");
        assert_eq!(
            got.stream_id, expected.stream_id,
            "{what}/{label}: stream_id"
        );
        assert_eq!(got.flags, expected.flags, "{what}/{label}: flags");
        assert_eq!(got.offset, expected.offset, "{what}/{label}: offset");
        assert_eq!(got.format, expected.format, "{what}/{label}: format");
        assert_eq!(got.coded, expected.coded, "{what}/{label}: coded");
        assert_eq!(got.rtp, expected.rtp, "{what}/{label}: rtp");
        assert_eq!(got.planes, expected.planes, "{what}/{label}: planes");
        assert_eq!(got.color, expected.color, "{what}/{label}: color");
        assert_eq!(got.display, expected.display, "{what}/{label}: display");
    }
}

fn base() -> Metadata {
    let mut meta = Metadata::new();
    meta.pts = ClockTime::from_nanos(1_000_000_007);
    meta.dts = ClockTime::from_nanos(999_999_999);
    meta.duration = ClockTime::from_nanos(33_333_333);
    meta.sequence = 42;
    meta.stream_id = 7;
    meta.flags = BufferFlags::SYNC_POINT | BufferFlags::DISCONT;
    meta.offset = Some(123_456);
    meta
}

/// Every `MediaFormat` variant, including the two the corpus exists to catch:
/// `Rtp`, which the attachment used to lose entirely, and `Video` with coded
/// geometry, which shares its payload words with `VideoRaw`.
fn every_format() -> Vec<(&'static str, Metadata)> {
    let mut out = Vec::new();

    let mut m = base();
    m.format = None;
    out.push(("no format", m));

    for pixel_format in [
        PixelFormat::I420,
        PixelFormat::Nv12,
        PixelFormat::P010,
        PixelFormat::Bgra,
        PixelFormat::Gray16Le,
    ] {
        let mut m = base();
        m.format = Some(MediaFormat::VideoRaw(VideoFormat {
            width: 1920,
            height: 1080,
            pixel_format,
            framerate: Framerate::new(30000, 1001),
        }));
        out.push(("video raw", m));
    }

    // Colour, signalled and not (#265). The unsignalled case is the one that
    // matters most: `None` must stay `None` across both encodings rather than
    // collapsing into a default, because "nothing said" and "BT.601" are
    // different answers and a consumer picks its own fallback for the first.
    for color in [
        None,
        Some(ColorInfo::default()),
        Some(ColorInfo {
            matrix: ColorMatrix::Bt709,
            range: ColorRange::Limited,
            primaries: ColorPrimaries::Bt709,
            transfer: TransferFunction::Bt709,
        }),
        Some(ColorInfo {
            matrix: ColorMatrix::Bt601,
            range: ColorRange::Full,
            primaries: ColorPrimaries::Bt470bg,
            transfer: TransferFunction::Srgb,
        }),
        Some(ColorInfo {
            matrix: ColorMatrix::Bt2020Ncl,
            range: ColorRange::Limited,
            primaries: ColorPrimaries::Bt2020,
            transfer: TransferFunction::Pq,
        }),
    ] {
        let mut m = base();
        m.format = Some(MediaFormat::VideoRaw(VideoFormat {
            width: 1280,
            height: 720,
            pixel_format: PixelFormat::I420,
            framerate: Framerate::new(25, 1),
        }));
        m.color = color;
        out.push(("video raw + colour", m));

        // And on an *encoded* buffer, which is where a demuxer stamps it —
        // the decoder is what carries it onto the raw frame.
        let mut m = base();
        m.set_coded_video_dims(VideoCodec::H264, 1280, 720);
        m.color = color;
        out.push(("coded + colour", m));
    }

    // Display geometry (#266). Absent, identity-but-declared, anamorphic,
    // rotated, and both at once — the identity case matters because `None`
    // and `Some(default)` are different claims and both must survive.
    for display in [
        None,
        Some(DisplayGeometry::default()),
        Some(DisplayGeometry {
            par: (32, 27),
            rotation: Rotation::None,
        }),
        Some(DisplayGeometry {
            par: (1, 1),
            rotation: Rotation::Cw90,
        }),
        Some(DisplayGeometry {
            par: (59, 54),
            rotation: Rotation::Cw270,
        }),
    ] {
        let mut m = base();
        m.format = Some(MediaFormat::VideoRaw(VideoFormat {
            width: 720,
            height: 480,
            pixel_format: PixelFormat::I420,
            framerate: Framerate::new(30000, 1001),
        }));
        m.display = display;
        out.push(("video raw + display geometry", m));

        let mut m = base();
        m.set_coded_video_dims(VideoCodec::H264, 720, 480);
        m.display = display;
        out.push(("coded + display geometry", m));
    }

    for codec in [
        VideoCodec::H264,
        VideoCodec::H265,
        VideoCodec::Vp8,
        VideoCodec::Vp9,
        VideoCodec::Av1,
        VideoCodec::Mjpeg,
    ] {
        let mut m = base();
        m.format = Some(MediaFormat::Video(codec));
        out.push(("encoded video, no geometry", m));

        let mut m = base();
        m.set_coded_video_dims(codec, 1280, 720);
        out.push(("encoded video, with geometry", m));
    }

    for sample_format in SampleFormat::ALL {
        let mut m = base();
        m.format = Some(MediaFormat::AudioRaw(AudioFormat {
            sample_rate: 48000,
            channels: 2,
            sample_format,
        }));
        out.push(("audio raw", m));
    }

    for codec in [
        AudioCodec::Opus,
        AudioCodec::Aac,
        AudioCodec::Mp3,
        AudioCodec::Pcmu,
        AudioCodec::Pcma,
        AudioCodec::Vorbis,
        AudioCodec::Eac3,
    ] {
        let mut m = base();
        m.format = Some(MediaFormat::Audio(codec));
        out.push(("encoded audio", m));
    }

    // The variant the attachment used to drop on the floor.
    for encoding in [
        RtpEncoding::H264,
        RtpEncoding::H265,
        RtpEncoding::Vp8,
        RtpEncoding::Vp9,
        RtpEncoding::Opus,
        RtpEncoding::Pcmu,
        RtpEncoding::Pcma,
        RtpEncoding::Av1,
        RtpEncoding::Dynamic(97),
    ] {
        let mut m = base();
        m.format = Some(MediaFormat::Rtp(RtpFormat {
            payload_type: 96,
            clock_rate: 90000,
            encoding,
        }));
        out.push(("rtp", m));
    }

    let mut m = base();
    m.format = Some(MediaFormat::MpegTs);
    out.push(("mpeg-ts", m));

    let mut m = base();
    m.format = Some(MediaFormat::Bytes);
    out.push(("bytes", m));

    // Timed text (#279). Every codec, because a cue that crossed a boundary
    // as anonymous bytes is the drift #219 and #238 exist to prevent.
    for codec in [TextCodec::Utf8, TextCodec::Ass, TextCodec::WebVtt] {
        let mut m = base();
        m.format = Some(MediaFormat::Text(codec));
        // A cue is an interval: the duration is as load-bearing as the PTS,
        // and a projection that dropped it would show every subtitle forever.
        m.duration = ClockTime::from_millis(2_500);
        out.push(("text", m));
    }

    out
}

#[test]
fn every_media_format_projects_identically() {
    let corpus = every_format();
    assert!(corpus.len() >= 30, "corpus is {} cases", corpus.len());
    for (what, meta) in corpus {
        assert_projections_agree(&meta, what);
    }
}

/// The field the attachment used to drop while the descriptor carried it, so
/// `rtpsrc ! ipcsink` preserved the sequence number and `rtpsrc ! zenohsink`
/// did not.
#[test]
fn rtp_header_fields_survive_both_encodings() {
    let mut meta = base();
    meta.format = Some(MediaFormat::Video(VideoCodec::H264));
    meta.rtp = Some(RtpMeta {
        seq: 0xBEEF,
        ts: 0xDEADBEEF,
        ssrc: 0x12345678,
        pt: 96,
        marker: true,
    });
    assert_projections_agree(&meta, "rtp meta, marker set");

    meta.rtp = Some(RtpMeta {
        seq: 0,
        ts: 0,
        ssrc: 0,
        pt: 0,
        marker: false,
    });
    assert_projections_agree(&meta, "rtp meta, all zero");
}

/// The field **both** encodings dropped, which meant a strided producer's
/// frame arrived describing itself as packed. Geometry travels in-band; a
/// plane layout is part of the geometry.
#[test]
fn a_strided_plane_layout_survives_both_encodings() {
    // A dav1d-shaped I420 frame: plane heights aligned, so the strides are
    // wider than the visible width and the offsets are not derivable from it.
    let layout = PlaneLayout::from_planes(&[
        PlaneDesc {
            offset: 0,
            stride: 2048,
        },
        PlaneDesc {
            offset: 2048 * 1088,
            stride: 1024,
        },
        PlaneDesc {
            offset: 2048 * 1088 + 1024 * 544,
            stride: 1024,
        },
    ]);

    let mut meta = base();
    meta.set_video_planes(1920, 1080, PixelFormat::I420, layout);
    assert_projections_agree(&meta, "strided i420");

    // …and a packed frame declares no layout at all, which must also survive:
    // `plane_layout()` synthesises one from the geometry, and travelling that
    // would turn "packed" into "strided by coincidence".
    let mut packed = base();
    packed.set_video_dims(1920, 1080, PixelFormat::I420);
    assert_eq!(packed.planes, None);
    assert_projections_agree(&packed, "packed i420");
}

/// A layout is the peer's to write. One that cannot describe its frame —
/// no planes, more than the descriptor holds, the wrong number for the
/// format, a stride narrower than a row — panicked the receiver
/// (`PlaneLayout::from_planes` asserts the count) or sent the converters
/// past a row (#539). The descriptor refuses it like any field it cannot
/// read; the attachment drops it, as it drops a colour it cannot read.
#[test]
fn a_plane_layout_that_cannot_describe_its_frame_is_refused() {
    let layout = PlaneLayout::from_planes(&[
        PlaneDesc {
            offset: 0,
            stride: 2048,
        },
        PlaneDesc {
            offset: 2048 * 1088,
            stride: 1024,
        },
        PlaneDesc {
            offset: 2048 * 1088 + 1024 * 544,
            stride: 1024,
        },
    ]);
    let mut meta = base();
    meta.set_video_planes(1920, 1080, PixelFormat::I420, layout);

    type Corrupt = fn(&mut IpcDescriptor);
    let corrupt: [(&str, Corrupt); 4] = [
        ("no planes", |d| d.plane_count = 0),
        ("five planes", |d| d.plane_count = 5),
        ("two planes of I420", |d| d.plane_count = 2),
        ("a narrow stride", |d| d.plane_stride[0] = 1919),
    ];
    for (what, corrupt) in corrupt {
        let mut descriptor = IpcDescriptor::encode(0, &slot(), &meta);
        corrupt(&mut descriptor);
        let error = descriptor.decode().expect_err(what).to_string();
        assert!(error.contains("plane"), "{what}: {error}");
    }

    let wire = WireMetadata::from_metadata(&meta, &[]);
    for planes in [
        vec![],
        vec![(0, 2048); 5],
        vec![(0, 1919), (0, 1024), (0, 1024)],
    ] {
        let mut wire = wire.clone();
        wire.planes.as_mut().expect("the layout travels").planes = planes.clone();
        let back = WireMetadata::decode(&wire.encode())
            .expect("decodes")
            .to_metadata();
        assert_eq!(back.planes, None, "{planes:?}");
        assert_eq!(back.video_dims(), Some((1920, 1080)), "the rest survives");
    }
}

/// The sentinels have to survive as sentinels, not as very large numbers.
#[test]
fn absent_timestamps_survive_both_encodings() {
    let mut meta = Metadata::new();
    meta.pts = ClockTime::NONE;
    meta.dts = ClockTime::NONE;
    meta.duration = ClockTime::NONE;
    meta.offset = None;
    assert_projections_agree(&meta, "all absent");

    // Zero is a real timestamp, not an absent one.
    let zeroed = Metadata::new();
    assert_eq!(zeroed.pts, ClockTime::ZERO);
    assert_projections_agree(&zeroed, "zero timestamps");
}

/// The one documented loss, asserted rather than assumed: the descriptor drops
/// the custom map and the attachment carries it.
#[test]
fn the_custom_map_is_the_only_thing_the_projection_loses() {
    let mut meta = base();
    meta.format = Some(MediaFormat::Video(VideoCodec::H264));
    meta.set_bytes("stanag/klv", vec![0x06, 0x0E, 0x2B, 0x34]);

    let via_descriptor = IpcDescriptor::encode(0, &slot(), &meta).decode().unwrap().1;
    assert_eq!(
        via_descriptor.get_bytes("stanag/klv"),
        None,
        "the POD projection cannot carry the custom map — it overflows through \
         the control socket instead"
    );

    let wire = WireMetadata::from_metadata(&meta, &["stanag/klv"]);
    let via_attachment = WireMetadata::decode(&wire.encode()).unwrap().to_metadata();
    assert_eq!(
        via_attachment.get_bytes("stanag/klv"),
        meta.get_bytes("stanag/klv"),
        "the attachment carries it, because it can"
    );

    // Everything else still has to agree.
    assert_projections_agree(&meta, "with a custom entry");
}
