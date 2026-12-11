//! #481: what a demuxer or a muxer says of each pad reaches negotiation.
//!
//! Every pad of a node used to negotiate with the node's one declaration, so
//! a demuxer's `"video"` pad linked to an audio decoder was accepted at
//! `prepare()` and failed at the first packet. A pad now negotiates with the
//! formats it was declared with; a pad declared `Caps::any()` — the element
//! found a stream and does not say what it is — keeps the element's caps.

use parallax::buffer::Buffer;
use parallax::element::{
    ConsumeContext, Demuxer, DemuxerProduce, Muxer, MuxerInput, PadAddedCallback, PadId,
    ProduceContext, ProduceResult, RoutedOutput, Sink, Source,
};
use parallax::error::{Error, Result};
use parallax::format::{
    AudioCodec, Caps, ElementMediaCaps, FormatCaps, FormatMemoryCap, MediaFormat, MemoryCaps,
    VideoCodec,
};
use parallax::pipeline::Pipeline;

fn takes(format: FormatCaps) -> ElementMediaCaps {
    ElementMediaCaps::single(FormatMemoryCap::new(format, MemoryCaps::any()))
}

/// A demuxer that found H.264 on `"video"`, AAC on `"audio"` and something it
/// does not name on `"data"`.
struct TwoTracks(Vec<(PadId, Caps)>);

impl TwoTracks {
    fn new() -> Self {
        Self(vec![
            (PadId(0), Caps::new(MediaFormat::Video(VideoCodec::H264))),
            (PadId(1), Caps::new(MediaFormat::Audio(AudioCodec::Aac))),
            (PadId(2), Caps::any()),
        ])
    }
}

impl Demuxer for TwoTracks {
    fn demux(&mut self, _buffer: Buffer) -> Result<RoutedOutput> {
        unreachable!("never run: these tests stop at prepare()")
    }

    fn produce(&mut self) -> Result<DemuxerProduce> {
        Ok(DemuxerProduce::Eos)
    }

    fn pad_name(&self, pad: PadId) -> String {
        match pad.0 {
            0 => "video".into(),
            1 => "audio".into(),
            _ => "data".into(),
        }
    }

    fn outputs(&self) -> &[(PadId, Caps)] {
        &self.0
    }

    fn on_pad_added(&mut self, _callback: PadAddedCallback) {}

    fn name(&self) -> &str {
        "twotracks"
    }
}

/// A sink that takes one format.
struct Takes(FormatCaps);

impl Sink for Takes {
    fn consume(&mut self, _ctx: &ConsumeContext) -> Result<()> {
        Ok(())
    }

    fn input_media_caps(&self) -> ElementMediaCaps {
        takes(self.0.clone())
    }
}

/// A source that makes one format.
struct Makes(FormatCaps);

impl Source for Makes {
    fn produce(&mut self, _ctx: &mut ProduceContext) -> Result<ProduceResult> {
        Ok(ProduceResult::Eos)
    }

    fn output_media_caps(&self) -> ElementMediaCaps {
        takes(self.0.clone())
    }
}

/// A muxer whose `"video"` input is H.264 and whose `"audio"` input is AAC.
struct TwoInputs(Vec<(PadId, Caps)>);

impl Muxer for TwoInputs {
    fn mux(&mut self, input: MuxerInput) -> Result<Option<Buffer>> {
        Ok(Some(input.buffer))
    }

    fn name(&self) -> &str {
        "twoinputs"
    }

    fn inputs(&self) -> &[(PadId, Caps)] {
        &self.0
    }

    fn on_pad_added(&mut self, _callback: PadAddedCallback) {}

    fn pad_name(&self, pad: PadId) -> String {
        match pad.0 {
            0 => "video".into(),
            _ => "audio".into(),
        }
    }
}

fn demuxed(video: FormatCaps, audio: FormatCaps) -> Result<()> {
    let mut pipeline = Pipeline::new();
    let demux = pipeline.add_demuxer("demux", TwoTracks::new());
    let v = pipeline.add_sink("v", Takes(video));
    let a = pipeline.add_sink("a", Takes(audio));
    pipeline.link_pads(demux, "video", v, "sink")?;
    pipeline.link_pads(demux, "audio", a, "sink")?;
    pipeline.negotiate()
}

#[test]
fn each_pad_negotiates_with_its_own_formats() {
    demuxed(
        FormatCaps::Video(VideoCodec::H264),
        FormatCaps::Audio(AudioCodec::Aac),
    )
    .expect("each consumer takes what its pad carries");
}

#[test]
fn a_pad_linked_to_a_consumer_of_another_codec_is_refused() {
    // The video pad into something that takes AAC: with one declaration per
    // node this negotiated, because the node declared nothing.
    let swapped = demuxed(
        FormatCaps::Audio(AudioCodec::Aac),
        FormatCaps::Audio(AudioCodec::Aac),
    );
    assert!(
        matches!(swapped, Err(Error::Negotiation(_))),
        "H.264 does not go into an AAC consumer: {swapped:?}"
    );

    let wrong_codec = demuxed(
        FormatCaps::Video(VideoCodec::Av1),
        FormatCaps::Audio(AudioCodec::Aac),
    );
    assert!(
        matches!(wrong_codec, Err(Error::Negotiation(_))),
        "H.264 does not go into an AV1 decoder: {wrong_codec:?}"
    );
}

#[test]
fn a_pad_the_demuxer_does_not_name_takes_the_elements_caps() {
    let mut pipeline = Pipeline::new();
    let demux = pipeline.add_demuxer("demux", TwoTracks::new());
    let sink = pipeline.add_sink("sink", Takes(FormatCaps::Video(VideoCodec::Av1)));
    pipeline.link_pads(demux, "data", sink, "sink").unwrap();
    pipeline
        .negotiate()
        .expect("an undeclared pad negotiates like the element: anything");
}

#[test]
fn a_muxers_input_negotiates_with_its_own_formats() {
    let link = |made: FormatCaps, pad: &str| -> Result<()> {
        let mut pipeline = Pipeline::new();
        let src = pipeline.add_source("src", Makes(made));
        let mux = pipeline.add_muxer(
            "mux",
            TwoInputs(vec![
                (PadId(0), Caps::new(MediaFormat::Video(VideoCodec::H264))),
                (PadId(1), Caps::new(MediaFormat::Audio(AudioCodec::Aac))),
            ]),
        );
        pipeline.link_pads(src, "src", mux, pad)?;
        pipeline.negotiate()
    };
    link(FormatCaps::Video(VideoCodec::H264), "video").expect("H.264 into the video input");
    link(FormatCaps::Audio(AudioCodec::Aac), "audio").expect("AAC into the audio input");
    let refused = link(FormatCaps::Audio(AudioCodec::Aac), "video");
    assert!(
        matches!(refused, Err(Error::Negotiation(_))),
        "AAC does not go into the video input: {refused:?}"
    );
}

/// The decoders declare their bitstream now, and what feeds one outside a
/// demuxer says nothing of its bytes — a file, an application, a socket —
/// so those chains negotiate as they did.
#[cfg(feature = "h264")]
#[test]
fn a_file_into_a_decoder_still_negotiates() {
    let mut pipeline =
        Pipeline::parse("filesrc location=tests/fixtures/tiny_64x64.h264 ! h264dec ! nullsink")
            .expect("the chain parses");
    pipeline
        .negotiate()
        .expect("bytes from a file go into the decoder");
}

/// The other producers of a decoder's input. A depayloader says nothing of
/// what it puts back together, so it links; a *payloader* declares RTP, and
/// RTP packets into a decoder are refused where they used to be decoded as
/// garbage.
#[cfg(all(feature = "h264", feature = "rtp"))]
#[test]
fn a_depayloader_into_a_decoder_negotiates_and_a_payloader_does_not() {
    use parallax::elements::codec::H264Decoder;
    use parallax::elements::rtp::{RtpH264Depay, RtpH264Pay};

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", Makes(FormatCaps::Any));
    let depay = pipeline.add_transform("depay", RtpH264Depay::default());
    let dec = pipeline.add_transform("dec", H264Decoder::new().unwrap());
    let sink = pipeline.add_sink("sink", Takes(FormatCaps::Any));
    pipeline.link(src, depay).unwrap();
    pipeline.link(depay, dec).unwrap();
    pipeline.link(dec, sink).unwrap();
    pipeline
        .negotiate()
        .expect("access units out of a depayloader go into the decoder");

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", Makes(FormatCaps::Any));
    let pay = pipeline.add_transform("pay", RtpH264Pay::default());
    let dec = pipeline.add_transform("dec", H264Decoder::new().unwrap());
    let sink = pipeline.add_sink("sink", Takes(FormatCaps::Any));
    pipeline.link(src, pay).unwrap();
    pipeline.link(pay, dec).unwrap();
    pipeline.link(dec, sink).unwrap();
    let refused = pipeline.negotiate();
    assert!(
        matches!(refused, Err(Error::Negotiation(_))),
        "RTP packets are not an H.264 bitstream: {refused:?}"
    );
}

/// A real encoder into the transport-stream muxer's own pads: the H.264
/// encoder's declaration and the pad's meet on the video input and do not
/// on the AAC one. (`tests/fmp4_mux_tests.rs` runs the same encoder into the
/// fragmented-MP4 muxer's `video_0`.)
#[cfg(all(feature = "h264", feature = "mpeg-ts"))]
#[test]
fn an_encoder_negotiates_with_the_ts_muxers_pads() {
    use parallax::elements::codec::{H264Encoder, H264EncoderConfig};
    use parallax::elements::mux::{TsMuxConfig, TsMuxElement, TsMuxStreamType, TsMuxTrack};

    let link = |track: usize| -> Result<()> {
        let mux = TsMuxElement::new(
            TsMuxConfig::new()
                .add_track(TsMuxTrack::new(0x100, TsMuxStreamType::H264).video())
                .add_track(TsMuxTrack::new(0x101, TsMuxStreamType::AacAdts)),
        )?;
        let pad = Muxer::pad_name(&mux, mux.inputs()[track].0);
        let mut pipeline = Pipeline::new();
        let enc = pipeline.add_transform("enc", H264Encoder::new(H264EncoderConfig::new())?);
        let mux = pipeline.add_muxer("mux", mux);
        pipeline.link_pads(enc, "src", mux, &pad)?;
        pipeline.negotiate()
    };
    link(0).expect("H.264 into the H.264 track's pad");
    let refused = link(1).expect_err("H.264 into the AAC track's pad");
    assert!(matches!(refused, Error::Negotiation(_)), "{refused}");
}

/// A pad's formats say nothing of memory: a producer that hands over
/// dma-bufs only still links to a muxer's declared input.
#[test]
fn a_declared_pad_leaves_memory_open() {
    struct DmaBufOnly;
    impl Source for DmaBufOnly {
        fn produce(&mut self, _ctx: &mut ProduceContext) -> Result<ProduceResult> {
            Ok(ProduceResult::Eos)
        }
        fn output_media_caps(&self) -> ElementMediaCaps {
            ElementMediaCaps::single(FormatMemoryCap::new(
                FormatCaps::Video(VideoCodec::H264),
                MemoryCaps::dmabuf_only(),
            ))
        }
    }

    let mut pipeline = Pipeline::new();
    let src = pipeline.add_source("src", DmaBufOnly);
    let mux = pipeline.add_muxer(
        "mux",
        TwoInputs(vec![(
            PadId(0),
            Caps::new(MediaFormat::Video(VideoCodec::H264)),
        )]),
    );
    pipeline.link_pads(src, "src", mux, "video").unwrap();
    pipeline
        .negotiate()
        .expect("the pad holds the format, not the memory");
}

/// What puts a bitstream back together says nothing of it, so every
/// depayloader links to a decoder that declares its codec — the audio ones
/// as the H.264 one above. Should a depayloader start to declare, this is
/// where it shows before a graph stops preparing.
#[cfg(feature = "rtp")]
#[test]
fn no_depayloader_declares_its_output() {
    use parallax::element::Transform;
    use parallax::elements::rtp::{
        RtpH264Depay, RtpH265Depay, RtpOpusDepay, RtpVp8Depay, RtpVp9Depay,
    };
    assert!(RtpH264Depay::default().output_media_caps().is_any());
    assert!(RtpH265Depay::default().output_media_caps().is_any());
    assert!(RtpVp8Depay::default().output_media_caps().is_any());
    assert!(RtpVp9Depay::default().output_media_caps().is_any());
    assert!(RtpOpusDepay::default().output_media_caps().is_any());
}
