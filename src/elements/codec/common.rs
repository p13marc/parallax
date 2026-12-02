//! Common types for video codec elements.

use crate::format::PlaneLayout;

/// Decode-but-drop threshold for video decoders (#165 ACCURATE clipping).
///
/// Tracks the Time segment the decoder is playing under: a decoded frame
/// whose PTS falls below `segment.start` (forward rate only) is dropped
/// *after* decoding — the demuxer legitimately starts data at the snapped
/// keyframe, but an ACCURATE seek's segment starts at the requested time,
/// and the executor makes that gap out-of-segment precisely so decoders
/// drop it here and the first shown frame is the request itself.
#[cfg(any(
    feature = "h264",
    feature = "av1-decode",
    feature = "vpx",
    feature = "vaapi"
))]
#[derive(Default)]
pub(crate) struct SegmentClip {
    below: Option<crate::clock::ClockTime>,
}

#[cfg(any(
    feature = "h264",
    feature = "av1-decode",
    feature = "vpx",
    feature = "vaapi"
))]
impl SegmentClip {
    /// Track a downstream event; Time segments update the threshold.
    pub(crate) fn observe(&mut self, event: &crate::event::Event) {
        if let crate::event::Event::Segment(seg) = event {
            self.below = (seg.format == crate::event::SegmentFormat::Time
                && seg.rate > 0.0
                && seg.start > 0)
                .then(|| crate::clock::ClockTime::from_nanos(seg.start as u64));
        }
    }

    /// Whether a decoded frame with this PTS is out-of-segment (drop it).
    pub(crate) fn clips(&self, pts: crate::clock::ClockTime) -> bool {
        match self.below {
            Some(start) => pts != crate::clock::ClockTime::NONE && pts < start,
            None => false,
        }
    }
}

/// A decoded or to-be-encoded frame's pixel format is the caps-level
/// [`format::PixelFormat`](crate::format::PixelFormat) itself — there used to
/// be a five-variant codec copy beside it, exported as `elements::CodecPixelFormat`,
/// with a `From` bridge and its own `frame_size`. One type now: a codec that
/// cannot handle a format says so where it maps the format (#322).
pub(crate) use crate::format::PixelFormat;

/// A decoded video frame.
#[derive(Clone, Debug)]
pub struct VideoFrame {
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Pixel format.
    pub format: PixelFormat,
    /// Presentation timestamp (in timebase units).
    pub pts: i64,
    /// Frame data.
    pub data: Vec<u8>,
    /// Where each plane starts and how far apart its rows sit. Always the
    /// packed layout for an owned frame — it allocates its own buffer.
    pub layout: PlaneLayout,
}

impl VideoFrame {
    /// Create a new video frame with allocated buffer.
    pub fn new(width: u32, height: u32, format: PixelFormat) -> Self {
        let layout = PlaneLayout::packed(format, width, height);
        let size = layout.required_len(format, width, height);

        Self {
            width,
            height,
            format,
            pts: 0,
            data: vec![0u8; size],
            layout,
        }
    }

    /// Borrow this frame as the view type the encoder traits take.
    pub fn as_view(&self) -> VideoFrameRef<'_> {
        VideoFrameRef {
            width: self.width,
            height: self.height,
            format: self.format,
            pts: self.pts,
            data: &self.data,
            layout: self.layout,
        }
    }

    /// Get Y plane data.
    pub fn y_plane(&self) -> &[u8] {
        let p = self
            .as_view()
            .plane(0)
            .expect("every format has a luma plane");
        &self.data[p.offset..p.offset + p.stride * p.rows]
    }

    /// Get U plane data.
    pub fn u_plane(&self) -> &[u8] {
        let p = self.as_view().plane(1).expect("no chroma plane");
        &self.data[p.offset..p.offset + p.stride * p.rows]
    }

    /// Get V plane data.
    pub fn v_plane(&self) -> &[u8] {
        let p = self.as_view().plane(2).expect("no second chroma plane");
        &self.data[p.offset..p.offset + p.stride * p.rows]
    }
}

/// A borrowed view of a raw video frame (see [`VideoFrame`] for the owned form).
///
/// This is what [`VideoEncoder::encode`](super::VideoEncoder::encode) takes:
/// `EncoderElement` builds one directly over the input buffer's bytes, so
/// encoding a frame copies nothing.
#[derive(Clone, Copy, Debug)]
pub struct VideoFrameRef<'a> {
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Pixel format.
    pub format: PixelFormat,
    /// Presentation timestamp (in timebase units).
    pub pts: i64,
    /// Frame data, borrowed from the producer.
    pub data: &'a [u8],
    /// Where each plane starts and how far apart its rows sit (#196).
    ///
    /// Packed for an arena-backed frame, the producer's real strides for a
    /// codec-owned one. Read planes through [`plane`](Self::plane) — never
    /// by deriving an offset from width, which is what the three `stride_*`
    /// fields this replaced invited.
    pub layout: PlaneLayout,
}

/// One plane of a frame: its rows, and how to walk them.
#[derive(Clone, Copy, Debug)]
pub struct FramePlane<'a> {
    /// The plane's `stride * rows` bytes.
    pub data: &'a [u8],
    /// Byte offset of the plane's first row within the whole frame.
    pub offset: usize,
    /// Byte distance between consecutive rows.
    pub stride: usize,
    /// Number of rows.
    pub rows: usize,
    /// Used bytes per row (<= stride).
    pub row_bytes: usize,
}

impl<'a> FramePlane<'a> {
    /// Row `y`'s used bytes.
    pub fn row(&self, y: usize) -> &'a [u8] {
        let start = y * self.stride;
        &self.data[start..start + self.row_bytes]
    }
}

impl<'a> VideoFrameRef<'a> {
    /// Plane `index`, or `None` when the format has fewer planes.
    pub fn plane(&self, index: usize) -> Option<FramePlane<'a>> {
        let p = self
            .layout
            .resolved(self.format, self.width, self.height)
            .nth(index)?;
        let end = p.offset + p.stride * p.rows;
        Some(FramePlane {
            data: self.data.get(p.offset..end)?,
            offset: p.offset,
            stride: p.stride,
            rows: p.rows,
            row_bytes: p.row_bytes,
        })
    }

    /// The luma plane. Every format this type describes has one.
    pub fn y_plane(&self) -> FramePlane<'a> {
        self.plane(0).expect("every format has a luma plane")
    }
}

// ============================================================================
// What comes out of an encoder
// ============================================================================

/// The number an element gives a frame when it hands it to an encoder, and
/// the encoder says back with each packet it makes of it.
///
/// Not the timestamp: frames that are not stamped all carry the same one,
/// and a number the element chose is the one thing an encoder can always
/// hand back — rav1e as its `Opaque`, V4L2 in the buffer's timestamp field,
/// which a driver copies from the frame to the packet untouched.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FrameId(pub u64);

/// Which frame a packet is the encoding of, and what kind of packet it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PacketOf {
    /// The frame it encodes.
    pub frame: FrameId,
    /// Whether a decoder can start here. `None` when the encoder does not
    /// know: the bitstream is then read to find out.
    pub keyframe: Option<bool>,
}

/// Where an encoder puts what it produces: straight into pipeline memory.
///
/// An encoder used to *return* its packets — `Vec<Vec<u8>>` — and the
/// element copied each into another `Vec` and then into an arena slot: three
/// homes for every packet, two of them on the heap, and nothing but bytes to
/// say which frame it was (#376). Here the encoder is handed the slot.
///
/// - [`write`](Self::write) for an encoder that produces into memory it is
///   given (Opus, FDK, anything with a `&mut [u8]` output): the packet is
///   encoded in place and never copied.
/// - [`copy`](Self::copy) for one whose output lives in memory of its own
///   for the moment (openh264's bitstream, a V4L2 capture buffer, rav1e's
///   packet): one copy, into the slot, which is what makes the packet a
///   pipeline buffer — memfd-backed, and able to cross a process boundary.
///
/// Neither allocates. What the packet is told about itself — timestamps,
/// sequence, everything the frame's buffer carried — is the element's to
/// add, from the [`FrameId`]: the encoder never sees a `Metadata` and never
/// has to invent one.
pub trait PacketSink {
    /// Produce a packet of at most `capacity` bytes in place. `fill` is
    /// given that much pipeline memory and returns how much of it it used.
    fn write(
        &mut self,
        capacity: usize,
        of: PacketOf,
        fill: &mut dyn FnMut(&mut [u8]) -> crate::error::Result<usize>,
    ) -> crate::error::Result<()>;

    /// Take a packet the encoder holds: copied once, here.
    fn copy(&mut self, data: &[u8], of: PacketOf) -> crate::error::Result<()> {
        self.write(data.len(), of, &mut |slot| {
            slot[..data.len()].copy_from_slice(data);
            Ok(data.len())
        })
    }
}

/// A [`PacketSink`] that keeps packets as vectors: for an encoder driven by
/// hand, outside a pipeline — a test, a tool that writes a file.
///
/// It is the allocation per packet a pipeline does not make, so it is not
/// what an element uses.
#[derive(Debug, Default)]
pub struct OwnedPackets {
    /// What was produced, in order, with what each said it was.
    pub packets: Vec<(PacketOf, Vec<u8>)>,
}

impl OwnedPackets {
    /// The packets' bytes, in order.
    pub fn into_bytes(self) -> Vec<Vec<u8>> {
        self.packets.into_iter().map(|(_, data)| data).collect()
    }
}

impl PacketSink for OwnedPackets {
    fn write(
        &mut self,
        capacity: usize,
        of: PacketOf,
        fill: &mut dyn FnMut(&mut [u8]) -> crate::error::Result<usize>,
    ) -> crate::error::Result<()> {
        let mut data = vec![0u8; capacity];
        let len = fill(&mut data)?;
        data.truncate(len);
        self.packets.push((of, data));
        Ok(())
    }
}

/// What the frames inside a codec said about themselves, until what the
/// codec makes of them comes out.
///
/// A codec that looks ahead, reorders or simply takes its time emits its
/// output some calls after the input it belongs to. The input's `Metadata`
/// waits here under the frame's number and is claimed with it. Bounded: a
/// frame the codec swallowed (rate control dropped it) never comes out, and
/// its entry must not stay for ever.
///
/// One queue for every codec in the tree, encoders and decoders alike — it
/// was written three times by hand before (#376). They differ only in how a
/// codec says which frame came out, and each way is a method here:
///
/// - by number ([`claim`](Self::claim)) — rav1e's frame number, the
///   timestamp VA-API hands back, the [`FrameId`] an encoder behind
///   `EncoderElement` was given;
/// - not at all, in the order they went in
///   ([`claim_oldest`](Self::claim_oldest));
/// - not at all, in *display* order
///   ([`claim_earliest`](Self::claim_earliest)) — a decoder that reorders,
///   such as openh264.
#[derive(Debug)]
pub struct InFlight {
    entries: std::collections::VecDeque<(FrameId, crate::metadata::Metadata)>,
    limit: usize,
}

impl InFlight {
    /// How many frames a codec may hold before the oldest is taken for
    /// swallowed. No lookahead in the tree is a tenth of this.
    pub const DEFAULT_LIMIT: usize = 512;

    /// How many older frames a claimed one may leave waiting behind it.
    ///
    /// A codec that reorders emits a frame ahead of some that went in
    /// before it — as many as its reorder depth, which for H.264 is at most
    /// sixteen. A frame passed over by more than this is not late, it is
    /// gone: rate control dropped it, and nothing will ever claim it.
    pub const REORDER_LIMIT: usize = 64;

    /// A queue for up to `limit` frames.
    pub fn new(limit: usize) -> Self {
        Self {
            // All of it up front: nothing here is to touch the heap per frame.
            entries: std::collections::VecDeque::with_capacity(limit.max(1)),
            limit: limit.max(1),
        }
    }

    /// A frame went in.
    pub fn push(&mut self, id: FrameId, metadata: crate::metadata::Metadata) {
        if self.entries.len() >= self.limit {
            self.entries.pop_front();
        }
        self.entries.push_back((id, metadata));
    }

    /// Its output came out: what the frame said about itself.
    pub fn claim(&mut self, id: FrameId) -> Option<crate::metadata::Metadata> {
        // Front first: in order is the ordinary case, and then this is the
        // first entry.
        let at = self.entries.iter().position(|(have, _)| *have == id)?;
        let claimed = self.entries.remove(at).map(|(_, metadata)| metadata);
        // What this one overtook by more than any codec reorders was
        // swallowed. Left here, each such frame would be walked past on
        // every claim until the limit pushed it out — and handed, as the
        // oldest, to a packet that names no frame.
        if at > Self::REORDER_LIMIT {
            self.entries.drain(..at - Self::REORDER_LIMIT);
        }
        claimed
    }

    /// The frame that has been inside longest — for a codec that does not
    /// say which frame its output is, and emits them in the order they came.
    pub fn claim_oldest(&mut self) -> Option<crate::metadata::Metadata> {
        self.entries.pop_front().map(|(_, metadata)| metadata)
    }

    /// The frame with the smallest presentation time still inside — for a
    /// decoder, which emits in display order whatever order it was fed in.
    ///
    /// `ClockTime::NONE` is the largest value there is, so frames with no
    /// timestamp sort last, and among equals the one that went in first
    /// wins: a stream without reordering, or without timestamps, is served
    /// in order.
    pub fn claim_earliest(&mut self) -> Option<crate::metadata::Metadata> {
        let at = self
            .entries
            .iter()
            .enumerate()
            .min_by_key(|(_, (_, metadata))| metadata.pts)
            .map(|(at, _)| at)?;
        self.entries.remove(at).map(|(_, metadata)| metadata)
    }

    /// Take back the frame that went in last: the codec refused it, and
    /// nothing will come out to claim it.
    pub fn withdraw_newest(&mut self) -> Option<crate::metadata::Metadata> {
        self.entries.pop_back().map(|(_, metadata)| metadata)
    }

    /// Forget everything: a flush, a restart.
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// How many frames are inside.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether none is.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

impl Default for InFlight {
    fn default() -> Self {
        Self::new(Self::DEFAULT_LIMIT)
    }
}

/// Whether `data` — a packet of `codec` — is somewhere a decoder can start,
/// read from the bitstream. For an encoder that does not say
/// ([`PacketOf::keyframe`] is `None`).
///
/// Where there is no parser for the codec the answer is `false`: unknown is
/// not a claim, and a consumer that waits for a keyframe it never sees fails
/// visibly, where one that trusts a false flag fails as a corrupt picture.
pub fn is_entry_point(codec: crate::format::VideoCodec, data: &[u8]) -> bool {
    use crate::codec::annexb::{self, NalCodec};
    use crate::format::VideoCodec;
    match codec {
        VideoCodec::H264 => annexb::is_entry_point(data, NalCodec::H264),
        VideoCodec::H265 => annexb::is_entry_point(data, NalCodec::H265),
        VideoCodec::Vp8 => crate::codec::vpx::vp8_is_keyframe(data).unwrap_or(false),
        VideoCodec::Vp9 => crate::codec::vpx::vp9_is_keyframe(data).unwrap_or(false),
        // Every JPEG decodes on its own.
        VideoCodec::Mjpeg => true,
        // No OBU parser here; an AV1 encoder says.
        VideoCodec::Av1 => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_frame_is_sized_by_its_packed_layout() {
        assert_eq!(
            VideoFrame::new(1920, 1080, PixelFormat::I420).data.len(),
            1920 * 1080 * 3 / 2
        );
        assert_eq!(
            VideoFrame::new(1920, 1080, PixelFormat::I444).data.len(),
            1920 * 1080 * 3
        );
        // 10-bit: two bytes a sample.
        assert_eq!(
            VideoFrame::new(64, 64, PixelFormat::I420_10Le).data.len(),
            64 * 64 * 3
        );
    }

    #[test]
    fn test_video_frame_planes() {
        let frame = VideoFrame::new(16, 16, PixelFormat::I420);
        assert_eq!(frame.y_plane().len(), 16 * 16);
        assert_eq!(frame.u_plane().len(), 8 * 8);
        assert_eq!(frame.v_plane().len(), 8 * 8);
    }

    #[test]
    fn view_planes_match_owned() {
        let mut frame = VideoFrame::new(16, 16, PixelFormat::I422);
        for (i, b) in frame.data.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        let view = frame.as_view();
        assert_eq!(view.plane(0).unwrap().data, frame.y_plane());
        assert_eq!(view.plane(1).unwrap().data, frame.u_plane());
        assert_eq!(view.plane(2).unwrap().data, frame.v_plane());
    }

    /// The NV12 chroma plane is one interleaved plane at full row width,
    /// and there is no third plane.
    ///
    /// Two producers used to disagree about this: `VideoFrame::new` set
    /// `stride_u = stride_y / 2` while `EncoderElement` set
    /// `stride_u = stride_y, stride_v = 0`, and `v4l2_m2m` carried a comment
    /// and a test about reconciling them. `PlaneLayout` is now the single
    /// source, so the disagreement cannot be expressed.
    #[test]
    fn nv12_has_one_full_width_chroma_plane() {
        let frame = VideoFrame::new(16, 16, PixelFormat::Nv12);
        let view = frame.as_view();
        assert_eq!(view.y_plane().stride, 16);
        let uv = view.plane(1).expect("interleaved chroma plane");
        assert_eq!((uv.stride, uv.rows, uv.row_bytes), (16, 8, 16));
        assert!(view.plane(2).is_none(), "NV12 has exactly two planes");
    }

    /// A strided frame's planes are found by offset, not by summing the
    /// preceding planes' sizes.
    #[test]
    fn plane_views_follow_a_strided_layout() {
        use crate::format::{PixelFormat as Caps, PlaneDesc, PlaneLayout};
        // Y 16x16 at stride 24, then U and V 8x8 at stride 12.
        let layout = PlaneLayout::from_planes(&[
            PlaneDesc {
                offset: 0,
                stride: 24,
            },
            PlaneDesc {
                offset: 24 * 16,
                stride: 12,
            },
            PlaneDesc {
                offset: 24 * 16 + 12 * 8,
                stride: 12,
            },
        ]);
        let len = layout.full_span_len(Caps::I420, 16, 16);
        let data: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
        let view = VideoFrameRef {
            width: 16,
            height: 16,
            format: PixelFormat::I420,
            pts: 0,
            data: &data,
            layout,
        };
        let v = view.plane(2).unwrap();
        assert_eq!(v.offset, 24 * 16 + 12 * 8);
        assert_eq!((v.stride, v.rows, v.row_bytes), (12, 8, 8));
        // Row 3 of V starts at its own offset plus three strides — nowhere
        // near `stride * height` arithmetic over the whole buffer.
        assert_eq!(v.row(3), &data[v.offset + 3 * 12..v.offset + 3 * 12 + 8]);
    }

    /// A decoder says nothing about which picture it hands back, only
    /// that it is the next one to show: the claim is by presentation time.
    /// And an access unit the decoder refused is taken back — no picture
    /// will come for it.
    #[test]
    fn in_flight_metadata_is_claimed_in_display_order() {
        use crate::clock::ClockTime;
        use crate::metadata::Metadata;

        let stamped = |ms: u64| Metadata::from_pts(ClockTime::from_millis(ms));
        let mut frames = InFlight::new(8);
        // Decode order of I P B B: the P is fed before the Bs it follows.
        for (n, ms) in [0u64, 120, 40, 80].into_iter().enumerate() {
            frames.push(FrameId(n as u64), stamped(ms));
        }
        // One with no timestamp at all, and one the decoder refuses.
        frames.push(FrameId(4), Metadata::from_pts(ClockTime::NONE));
        frames.push(FrameId(5), stamped(20));
        assert_eq!(frames.withdraw_newest().unwrap().pts.millis(), 20);

        let shown: Vec<_> = std::iter::from_fn(|| frames.claim_earliest())
            .map(|metadata| metadata.pts)
            .collect();
        assert_eq!(
            shown,
            [0, 40, 80, 120]
                .map(ClockTime::from_millis)
                .into_iter()
                .chain([ClockTime::NONE])
                .collect::<Vec<_>>(),
            "display order, the unstamped one last"
        );

        // Equal timestamps — a stream with none — come out as they went in.
        for n in 0..3 {
            let mut metadata = Metadata::from_pts(ClockTime::NONE);
            metadata.sequence = n;
            frames.push(FrameId(n), metadata);
        }
        let order: Vec<_> = std::iter::from_fn(|| frames.claim_earliest())
            .map(|metadata| metadata.sequence)
            .collect();
        assert_eq!(order, [0, 1, 2]);
    }

    /// What a frame said about itself is claimed by the frame's number, in
    /// whatever order the codec lets go of them — and a frame the codec
    /// swallowed does not keep its entry for ever.
    #[test]
    fn in_flight_metadata_is_claimed_by_frame() {
        use crate::clock::ClockTime;
        use crate::metadata::Metadata;

        let stamped = |ms: u64| Metadata::from_pts(ClockTime::from_millis(ms));
        let mut frames = InFlight::new(4);
        for n in 0..3 {
            frames.push(FrameId(n), stamped(n * 40));
        }
        // Out of order, as a codec that reorders emits them.
        assert_eq!(frames.claim(FrameId(1)).unwrap().pts.millis(), 40);
        assert_eq!(frames.claim(FrameId(0)).unwrap().pts.millis(), 0);
        // Once.
        assert!(frames.claim(FrameId(1)).is_none());
        // A number that never went in.
        assert!(frames.claim(FrameId(9)).is_none());
        assert_eq!(frames.len(), 1);

        // Past the limit the oldest goes: frame 2 was never claimed — the
        // codec dropped it — and it does not sit there for the stream's life.
        for n in 3..7 {
            frames.push(FrameId(n), stamped(n * 40));
        }
        assert_eq!(frames.len(), 4);
        assert!(frames.claim(FrameId(2)).is_none());
        assert_eq!(frames.claim(FrameId(6)).unwrap().pts.millis(), 240);
        // With no number to go by, the one that has waited longest.
        assert_eq!(frames.claim_oldest().unwrap().pts.millis(), 120);

        // Frames the codec swallowed do not wait out the limit: once a
        // claim has passed them by more than any codec reorders, they go.
        let mut frames = InFlight::new(512);
        for n in 0..200 {
            frames.push(FrameId(n), stamped(n));
        }
        // 0..100 were dropped by rate control; 100 comes out.
        assert!(frames.claim(FrameId(100)).is_some());
        assert_eq!(frames.len(), InFlight::REORDER_LIMIT + 99);
        assert!(frames.claim(FrameId(10)).is_none(), "long gone");
        // What might still be reordered is kept.
        assert!(frames.claim(FrameId(99)).is_some());
        frames.clear();
        assert!(frames.claim_oldest().is_none());
        assert!(frames.is_empty());
    }

    /// The default `copy` is `write` with the bytes put in: one path into
    /// pipeline memory, whichever way the encoder holds its packet.
    #[test]
    fn a_copied_packet_and_a_written_one_arrive_the_same() {
        let of = PacketOf {
            frame: FrameId(7),
            keyframe: Some(true),
        };
        let mut out = OwnedPackets::default();
        out.copy(&[1, 2, 3], of).unwrap();
        out.write(8, of, &mut |slot| {
            slot[..2].copy_from_slice(&[4, 5]);
            Ok(2)
        })
        .unwrap();
        assert_eq!(out.packets[0], (of, vec![1, 2, 3]));
        assert_eq!(out.packets[1], (of, vec![4, 5]), "cut to what was written");
    }
}
