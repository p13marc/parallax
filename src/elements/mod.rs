//! Built-in pipeline elements.
//!
//! Elements are organized into categories:
//!
//! ## [`network`] - Network Transport
//! TCP, UDP, Unix sockets, multicast, HTTP, WebSocket, Zenoh
//!
//! ## [`rtp`] - RTP/RTCP/RTSP Protocol
//! RTP packet handling, RTCP reports, codec payloaders/depayloaders, jitter buffer, RTSP client
//!
//! ## [`io`] - File and Descriptor I/O
//! File sources/sinks, raw file descriptors, console output
//!
//! ## [`testing`] - Test Sources and Sinks
//! Test pattern generators, video test sources, null elements
//!
//! ## [`flow`] - Flow Control and Routing
//! Queue2, inspect, funnel, selectors, concat, valve
//!
//! ## [`transform`] - Data Transformation
//! Map, filter, batch, chunk, buffer operations, metadata operations
//!
//! ## [`app`] - Application Integration
//! AppSrc, AppSink, Iced video sink
//!
//! ## [`ipc`] - Inter-Process Communication
//! IPC sources/sinks, shared memory elements
//!
//! ## [`timing`] - Timing and Rate Control
//! Delay, timeout, debounce, throttle, rate limiter
//!
//! ## [`demux`] - Demultiplexing
//! Stream ID demux, MPEG-TS demux, MP4 demux
//!
//! ## [`mux`] - Multiplexing
//! MP4 muxer
//!
//! ## [`util`] - Utility Elements
//! PassThrough, Identity
//!
//! ## `codec` - Software Codecs (feature-gated)
//! AV1 decoder (dav1d), AV1 encoder (rav1e) - requires codec feature flags
//!
//! ## `device` - Device Capture (feature-gated)
//! PipeWire, libcamera, V4L2, ALSA - hardware device capture and playback
//!
//! ## `streaming` - Streaming Protocols (feature-gated)
//! HLS, DASH - adaptive bitrate streaming output

pub mod app;

#[cfg(any(
    feature = "h264",
    feature = "v4l2-m2m",
    feature = "av1-encode",
    feature = "av1-decode",
    feature = "vpx",
    feature = "audio-flac",
    feature = "audio-mp3",
    feature = "audio-aac",
    feature = "audio-vorbis",
    feature = "opus",
    feature = "eac3",
    feature = "aac-encode",
    feature = "image-jpeg",
    feature = "image-png",
    feature = "vaapi"
))]
pub mod codec;
pub mod demux;

// Also compiled for `v4l2-m2m`: the hardware encoder reports `DeviceError`
// for a busy/missing/forbidden node, and that enum lives here.
#[cfg(any(
    feature = "pipewire",
    feature = "libcamera",
    feature = "screen-capture",
    feature = "v4l2",
    feature = "v4l2-m2m",
    feature = "alsa"
))]
pub mod device;
pub mod flow;
pub mod io;
pub mod ipc;
pub mod metadata;
pub mod mux;
pub mod network;
pub mod rtp;
pub mod streaming;
pub mod testing;
pub mod timing;
pub mod transform;
pub mod util;

// Re-export every public type: `parallax::elements::X` is the path

// Network
pub use network::{AsyncTcpSink, AsyncTcpSrc, TcpMode, TcpSink, TcpSrc};
pub use network::{AsyncUdpSink, AsyncUdpSrc, UdpSink, UdpSrc};
pub use network::{UdpMulticastSink, UdpMulticastSrc, UdpMulticastStats};
pub use network::{UnixMode, UnixSink, UnixSrc};

#[cfg(feature = "http")]
pub use network::{
    BodyChunk, HttpCacheSrc, HttpCacheSrcBuilder, HttpClient, HttpClientBuilder, HttpMethod,
    HttpReader, HttpReaderBuilder, HttpRequest, HttpResponse, HttpSink, HttpSinkStats, HttpSrc,
    HttpSrcBuilder, redact_url,
};

#[cfg(feature = "websocket")]
pub use network::{WebSocketSink, WebSocketSrc, WebSocketStats, WsMessageType};

#[cfg(feature = "zenoh")]
pub use network::{
    PublisherLoss, WireProfile, ZenohCongestionControl, ZenohDemandEvent, ZenohPriority,
    ZenohQuerier, ZenohQuery, ZenohQueryable, ZenohSink, ZenohSinkHandle, ZenohSrc, ZenohSrcHandle,
    ZenohStats,
};

// RTP/RTCP/RTSP
#[cfg(feature = "rtp")]
pub use rtp::{AsyncRtpSink, AsyncRtpSrc, RtpSink, RtpSinkStats, RtpSrc, RtpSrcStats};

#[cfg(feature = "rtp")]
pub use rtp::{
    ReceiverReportInfo, ReceptionStats, RtcpHandler, RtcpPacketInfo, RtcpStats, SenderStats,
};

#[cfg(feature = "rtp")]
pub use rtp::{
    DepayStats, PayStats, RtpAv1Pay, RtpH264Depay, RtpH264Pay, RtpH265Depay, RtpH265Pay,
    RtpOpusDepay, RtpOpusPay, RtpVp8Depay, RtpVp8Pay, RtpVp9Depay, RtpVp9Pay,
};

#[cfg(feature = "rtp")]
pub use rtp::{
    AsyncJitterBuffer, JitterBufferConfig, JitterBufferStats, LossInfo, RtpJitterBuffer,
};

#[cfg(feature = "rtsp")]
pub use rtp::{
    MediaType, RtspConfig, RtspCredentials, RtspFrame, RtspFrameFormat, RtspReconnect,
    RtspSenderReport, RtspSession, RtspSrc, RtspStats, RtspStreamInfoHandle, RtspTeardown,
    RtspTransport, RtspUnknownRtcpSsrc, StreamInfo, StreamSelection,
};

// Runtime control.
//
// These are defined in [`crate::control`], the one module that documents the
// clone-before-`start()` invariant, and re-exported here so that every runtime
// handle is reachable from a single `use parallax::elements::*`. They are
// deliberately re-exported from `crate::control` rather than from
// [`codec`], because `codec` is only compiled when a codec feature is enabled
// while the handles themselves always are.
pub use crate::control::{
    Controllable, EncodeLatency, EncoderControl, EncoderParams, EncoderStats, EncoderStatsHandle,
    KEYFRAME_REQUEST, KeyframeHandle, RateControlMode,
};

// I/O
pub use io::{ConsoleFormat, ConsoleSink, FdSink, FdSrc, FileSink, FileSrc};

// Testing
pub use testing::{
    AsyncVideoTestSrc, DataSrc, NullSink, NullSource, TestPattern, TestSrc, VideoPattern,
    VideoTestSrc,
};

// Flow control
pub use flow::{
    Concat, ConcatStats, ConcatStream, Funnel, FunnelInput, FunnelStats, InputSelector,
    InputSelectorStats, Inspect, OutputSelector, OutputSelectorStats, Queue2, Queue2Stats,
    SelectorInput, SelectorOutput, Valve, ValveControl, ValveStats,
};

// Transform
pub use transform::{
    Batch, BatchStats, BufferConcat, BufferConcatStats, BufferJoin, BufferJoinStats, BufferPad,
    BufferPadStats, BufferSlice, BufferSplit, BufferSplitStats, BufferTrim, BufferTrimStats, Chunk,
    DuplicateFilter, DuplicateFilterStats, ExtractedMetadata, Filter, FilterMap, FilterStats,
    FlatMap, Gain, GainControl, Map, MetadataExtract, MetadataFilter, MetadataInject, RangeFilter,
    RangeFilterStats, RegexFilter, RegexFilterStats, SampleFilter, SampleMode, ScaleControl,
    ScaleMode, SequenceNumber, TimestampDebug, TimestampDebugLevel, TimestampDebugStats,
    TimestampFormat, TimestampMode, Timestamper, Unbatch, UnbatchStats, VideoScale,
};

// App integration
pub use app::{
    AppSink, AppSinkHandle, AppSinkStats, AppSrc, AppSrcHandle, AppSrcStats, AppSubtitleSink,
    AppVideoSink, EndReason, Pulled,
};

#[cfg(feature = "display")]
pub use app::{AutoVideoSink, AutoVideoSinkHandle, VideoKey, VideoWindowEvent};
#[cfg(feature = "display")]
pub use app::{gpu_dmabuf_import_available, gpu_present_available};

// IPC
pub use ipc::{IpcSink, IpcSrc};

// Timing
pub use timing::{
    AsyncDelay, Debounce, DebounceStats, Delay, DelayStats, RateLimitMode, RateLimiter, Throttle,
    ThrottleControl, ThrottleStats, Timeout, TimeoutStats,
};

// Demux
pub use demux::{StreamIdDemux, StreamIdDemuxStats, StreamOutput, TrackLabel, track_tags};

#[cfg(feature = "mpeg-ts")]
pub use demux::PackedAudio;
#[cfg(feature = "mpeg-ts")]
pub use demux::{
    TS_PACKET_SIZE, TsByteIndex, TsDemux, TsDemuxElement, TsDemuxStats, TsElementaryStream,
    TsFrame, TsProgram, TsStreamType,
};

#[cfg(feature = "mp4-demux")]
pub use demux::{
    FMp4Demux, FMp4DemuxStats, Mp4AudioInfo, Mp4Codec, Mp4Demux, Mp4DemuxSource, Mp4DemuxStats,
    Mp4Sample, Mp4SeekPoint, Mp4Track, Mp4TrackType, Mp4VideoInfo,
};

#[cfg(feature = "mkv-demux")]
pub use demux::{MkvAudioInfo, MkvCodec, MkvDemux, MkvTrack, MkvTrackType, MkvVideoInfo};

// Mux
#[cfg(feature = "mp4-demux")]
pub use mux::{
    AudioCodecConfig, FMp4Mux, FMp4MuxStats, Mp4AudioTrackConfig, Mp4Mux, Mp4MuxConfig,
    Mp4MuxStats, Mp4VideoTrackConfig, VideoCodecConfig,
};

#[cfg(feature = "mpeg-ts")]
pub use mux::{TsMux, TsMuxConfig, TsMuxStats, TsMuxStreamType, TsMuxTrack};

// Metadata
pub use metadata::{
    KlvEncoder, KlvPacket, KlvTag, StanagMetadataBuilder, Uas0601, Uls, decode_ber_length,
};

// Utility
pub use util::{Identity, IdentityStats, PassThrough};

// Video codecs - common types
#[cfg(any(feature = "av1-encode", feature = "av1-decode"))]
pub use codec::{VideoFrame, VideoFrameRef};

// Video codecs - H.264
#[cfg(feature = "h264")]
pub use codec::{
    Complexity, H264Decoder, H264Encoder, H264EncoderConfig, Profile, SpsPpsStrategy, UsageType,
};

// Video codecs - V4L2 M2M hardware H.264
#[cfg(feature = "v4l2-m2m")]
pub use codec::{
    V4l2CodedFormat, V4l2H264Profile, V4l2M2mEncoderConfig, V4l2M2mH264Encoder, find_m2m_encoder,
};

// Video codecs - AV1
#[cfg(feature = "av1-decode")]
pub use codec::Dav1dDecoder;

// Video codecs - VP8/VP9
#[cfg(feature = "vpx")]
pub use codec::{VpxCodec, VpxDecoder};

// Video codecs - VA-API hardware decode (#193)
#[cfg(feature = "vaapi")]
pub use codec::VaapiDecoder;

#[cfg(feature = "av1-encode")]
pub use codec::{Rav1eConfig, Rav1eEncoder};

// Audio codecs (Symphonia - FLAC, MP3, AAC, Vorbis)
#[cfg(any(
    feature = "audio-flac",
    feature = "audio-mp3",
    feature = "audio-aac",
    feature = "audio-vorbis"
))]
pub use codec::{AudioFrameInfo, SymphoniaDecoder, SymphoniaFormat};

// Audio codecs - Opus
#[cfg(feature = "opus")]
pub use codec::{OpusApplication, OpusDecoder, OpusEncoder};

// Audio codecs - AAC encoder
#[cfg(feature = "aac-encode")]
pub use codec::AacEncoder;

// Audio codecs - streaming AAC decoder (symphonia)
#[cfg(feature = "audio-aac")]
pub use codec::AacDecoder;

// Audio codecs - streaming Vorbis decoder (symphonia)
#[cfg(feature = "audio-vorbis")]
pub use codec::VorbisDecoder;

// Audio codecs - streaming MPEG audio and FLAC decoders (symphonia, #323)
#[cfg(feature = "audio-flac")]
pub use codec::FlacDecoder;
#[cfg(feature = "audio-mp3")]
pub use codec::Mp3Decoder;

// Audio codecs - AC-3 / E-AC-3 decoder (oxideav-ac3)
#[cfg(feature = "eac3")]
pub use codec::Eac3Decoder;

// Audio codec traits and wrappers (always available when any audio codec is
// enabled — `eac3` was missing, so an `eac3`-only build had `Eac3Decoder` but
// not the trait its `decode` lives on)
#[cfg(any(
    feature = "audio-flac",
    feature = "audio-mp3",
    feature = "audio-aac",
    feature = "audio-vorbis",
    feature = "opus",
    feature = "aac-encode",
    feature = "eac3"
))]
pub use codec::{
    AudioDecoder, AudioDecoderElement, AudioEncoder, AudioEncoderElement, AudioSamples,
    AudioSamplesRef,
};

// Image codecs - common types
#[cfg(any(feature = "image-jpeg", feature = "image-png"))]
pub use codec::{ColorType, ImageFrame};

// Image codecs - JPEG
#[cfg(feature = "image-jpeg")]
pub use codec::{JpegDecoder, JpegEncoder, JpegQualityControl};

// Image codecs - PNG
#[cfg(feature = "image-png")]
pub use codec::{PngDecoder, PngEncoder};

// Device capture - common types
#[cfg(any(
    feature = "pipewire",
    feature = "libcamera",
    feature = "v4l2",
    feature = "alsa"
))]
pub use device::{
    AudioCaptureDevice, CameraLocation, CaptureBackend, DeviceError, VideoCaptureDevice,
    detect_audio_backend, detect_video_backend, enumerate_audio_devices, enumerate_video_devices,
};

// Device capture - PipeWire
#[cfg(feature = "pipewire")]
pub use device::{PipeWireSink, PipeWireSrc, PipeWireTarget};

// Device capture - libcamera
#[cfg(feature = "libcamera")]
pub use device::{LibCameraConfig, LibCameraInfo, LibCameraSrc};

// Device capture - V4L2
#[cfg(feature = "v4l2")]
pub use device::{V4l2DeviceInfo, V4l2Src};

// Device capture - ALSA
#[cfg(feature = "alsa")]
pub use device::{AlsaDeviceInfo, AlsaFormat, AlsaSink, AlsaSrc};

// Streaming protocols
#[cfg(feature = "hls")]
pub use streaming::{
    AudioSelect, HlsBuffer, HlsMaster, HlsRejoin, HlsRenditionInfo, HlsSrc, HlsSrcConfig,
    HlsSrcHandle, HlsStart, HlsVariantInfo, UrlRefresher, VariantSelect,
};
pub use streaming::{
    DashAdaptationSet, DashConfig, DashRepresentation, DashSink, DashStats, HlsConfig, HlsSink,
    HlsStats, HlsVariant, SegmentBoundaryDetector, SegmentInfo, SegmentWriter,
};
