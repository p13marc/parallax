//! Factory registrations: network elements (TCP/UDP/Unix/multicast, plus
//! HTTP and WebSocket under their features).
//!
//! Constructors here do real I/O (connect/bind) at creation time, exactly
//! like the programmatic API they wrap — a bad address fails the parse, not
//! the run.

use super::{ElementFactory, Props};
use crate::element::{AsyncSinkAdapter, DynAsyncElement, SinkAdapter, SourceAdapter};
use crate::error::Result;

pub(super) fn register(f: &mut ElementFactory) {
    f.register("tcpsrc", create_tcpsrc);
    f.register("tcpsink", create_tcpsink);
    f.register("udpsrc", create_udpsrc);
    f.register("udpsink", create_udpsink);
    #[cfg(feature = "zenoh")]
    {
        f.register_async("zenohsrc", |p| Box::pin(create_zenohsrc(p)));
        f.register_async("zenohsink", |p| Box::pin(create_zenohsink(p)));
    }
    f.register("unixsrc", create_unixsrc);
    f.register("unixsink", create_unixsink);
    f.register("multicastsrc", create_multicastsrc);
    f.register("multicastsink", create_multicastsink);
    #[cfg(feature = "http")]
    {
        // Async constructors (#341): opening an HTTP source *is* its first
        // request, so these need `Pipeline::parse_async`, like `rtspsrc`.
        f.register_async("httpsrc", |p| Box::pin(create_httpsrc(p)));
        f.register_async("httpcachesrc", |p| Box::pin(create_httpcachesrc(p)));
        f.register("httpsink", create_httpsink);
    }
    #[cfg(feature = "websocket")]
    {
        f.register("wssrc", create_wssrc);
        f.register("wssink", create_wssink);
    }
}

// `TcpSrc`, not `AsyncTcpSrc`: `stop()` does not reach that one while its
// peer is silent (#830).
fn create_tcpsrc(props: &Props) -> Result<Box<DynAsyncElement<'static>>> {
    use crate::elements::TcpSrc;
    let address = props.req_str("address")?;
    let listen = props.get_bool("listen")?.unwrap_or(false);
    let mut src = if listen {
        TcpSrc::listen(address.as_str())?
    } else {
        TcpSrc::connect(address.as_str())?
    };
    if let Some(size) = props.get_usize("buffer-size")? {
        src = src.with_buffer_size(size);
    }
    if let Some(t) = props.get_ms("timeout-ms")? {
        src = src.with_read_timeout(t);
    }
    Ok(DynAsyncElement::new_box(SourceAdapter::new(src)))
}

fn create_tcpsink(props: &Props) -> Result<Box<DynAsyncElement<'static>>> {
    use crate::elements::AsyncTcpSink;
    let address = props.req_str("address")?;
    let listen = props.get_bool("listen")?.unwrap_or(false);
    let mut sink = if listen {
        AsyncTcpSink::listen(address.as_str())?
    } else {
        AsyncTcpSink::connect(address.as_str())?
    };
    if let Some(t) = props.get_ms("timeout-ms")? {
        sink = sink.with_write_timeout(t);
    }
    Ok(DynAsyncElement::new_box(AsyncSinkAdapter::new(sink)))
}

// The async UDP pair's constructors are `async fn`s, which a sync factory
// cannot call — the sync elements are the registrable ones.
fn create_udpsrc(props: &Props) -> Result<Box<DynAsyncElement<'static>>> {
    use crate::elements::UdpSrc;
    let address = props.req_str("address")?;
    let mut src = UdpSrc::bind(address.as_str())?;
    if let Some(size) = props.get_usize("buffer-size")? {
        src = src.with_buffer_size(size);
    }
    Ok(DynAsyncElement::new_box(SourceAdapter::new(src)))
}

fn create_udpsink(props: &Props) -> Result<Box<DynAsyncElement<'static>>> {
    use crate::elements::UdpSink;
    let address = props.req_str("address")?;
    let mut sink = UdpSink::connect(address.as_str())?;
    if let Some(t) = props.get_ms("timeout-ms")? {
        sink = sink.with_write_timeout(t)?;
    }
    Ok(DynAsyncElement::new_box(SinkAdapter::new(sink)))
}

fn create_unixsrc(props: &Props) -> Result<Box<DynAsyncElement<'static>>> {
    use crate::elements::UnixSrc;
    let path = props.req_str("path")?;
    let listen = props.get_bool("listen")?.unwrap_or(false);
    let mut src = if listen {
        UnixSrc::listen(&path)?
    } else {
        UnixSrc::connect(&path)?
    };
    if let Some(size) = props.get_usize("buffer-size")? {
        src = src.with_buffer_size(size);
    }
    if let Some(t) = props.get_ms("timeout-ms")? {
        src = src.with_read_timeout(t);
    }
    Ok(DynAsyncElement::new_box(SourceAdapter::new(src)))
}

fn create_unixsink(props: &Props) -> Result<Box<DynAsyncElement<'static>>> {
    use crate::elements::UnixSink;
    let path = props.req_str("path")?;
    let listen = props.get_bool("listen")?.unwrap_or(false);
    let mut sink = if listen {
        UnixSink::listen(&path)?
    } else {
        UnixSink::connect(&path)?
    };
    if let Some(t) = props.get_ms("timeout-ms")? {
        sink = sink.with_write_timeout(t);
    }
    Ok(DynAsyncElement::new_box(AsyncSinkAdapter::new(sink)))
}

fn create_multicastsrc(props: &Props) -> Result<Box<DynAsyncElement<'static>>> {
    use crate::elements::UdpMulticastSrc;
    let group = props.req_str("group")?;
    let port = props.req_u16("port")?;
    let mut src = UdpMulticastSrc::new(&group, port)?;
    if let Some(size) = props.get_usize("buffer-size")? {
        src = src.with_buffer_size(size);
    }
    Ok(DynAsyncElement::new_box(SourceAdapter::new(src)))
}

fn create_multicastsink(props: &Props) -> Result<Box<DynAsyncElement<'static>>> {
    use crate::elements::UdpMulticastSink;
    let group = props.req_str("group")?;
    let port = props.req_u16("port")?;
    let mut sink = UdpMulticastSink::new(&group, port)?;
    if let Some(ttl) = props.get_u32("ttl")? {
        sink = sink.with_ttl(ttl)?;
    }
    if let Some(loopback) = props.get_bool("loopback")? {
        sink = sink.with_loopback(loopback)?;
    }
    Ok(DynAsyncElement::new_box(SinkAdapter::new(sink)))
}

#[cfg(feature = "http")]
async fn create_httpsrc(props: Props) -> Result<Box<DynAsyncElement<'static>>> {
    use crate::element::AsyncSourceAdapter;
    use crate::elements::HttpSrc;
    let location = props.req_str("location")?;
    let mut src = HttpSrc::builder(location);
    if let Some(size) = props.get_usize("chunk-size")? {
        src = src.with_chunk_size(size);
    }
    if let Some(t) = props.get_ms("timeout-ms")? {
        src = src.with_timeout(t);
    }
    Ok(DynAsyncElement::new_box(AsyncSourceAdapter::new(
        src.open().await?,
    )))
}

#[cfg(feature = "http")]
async fn create_httpcachesrc(props: Props) -> Result<Box<DynAsyncElement<'static>>> {
    use crate::element::AsyncSourceAdapter;
    use crate::elements::HttpCacheSrc;
    let location = props.req_str("location")?;
    let mut src = HttpCacheSrc::builder(location);
    if let Some(path) = props.get_str("cache-file") {
        src = src.with_cache_file(path);
    }
    if let Some(size) = props.get_usize("chunk-size")? {
        src = src.with_chunk_size(size);
    }
    if let Some(t) = props.get_ms("timeout-ms")? {
        src = src.with_timeout(t);
    }
    Ok(DynAsyncElement::new_box(AsyncSourceAdapter::new(
        src.open().await?,
    )))
}

#[cfg(feature = "http")]
fn create_httpsink(props: &Props) -> Result<Box<DynAsyncElement<'static>>> {
    use crate::elements::{HttpMethod, HttpSink};
    let location = props.req_str("location")?;
    let method = props
        .get_enum(
            "method",
            &[
                ("post", HttpMethod::Post),
                ("put", HttpMethod::Put),
                ("patch", HttpMethod::Patch),
            ],
        )?
        .unwrap_or(HttpMethod::Post);
    let mut sink = HttpSink::new(location, method)?;
    if let Some(ct) = props.get_str("content-type") {
        sink = sink.with_content_type(ct);
    }
    if let Some(t) = props.get_ms("timeout-ms")? {
        sink = sink.with_timeout(t);
    }
    Ok(DynAsyncElement::new_box(AsyncSinkAdapter::new(sink)))
}

#[cfg(feature = "websocket")]
fn create_wssrc(props: &Props) -> Result<Box<DynAsyncElement<'static>>> {
    use crate::elements::WebSocketSrc;
    let url = props.req_str("url")?;
    let src = WebSocketSrc::new(url)?;
    Ok(DynAsyncElement::new_box(SourceAdapter::new(src)))
}

#[cfg(feature = "websocket")]
fn create_wssink(props: &Props) -> Result<Box<DynAsyncElement<'static>>> {
    use crate::elements::{WebSocketSink, WsMessageType};
    let url = props.req_str("url")?;
    let mut sink = WebSocketSink::new(url)?;
    if let Some(mt) = props.get_enum(
        "mode",
        &[
            ("binary", WsMessageType::Binary),
            ("text", WsMessageType::Text),
        ],
    )? {
        sink = sink.with_message_type(mt);
    }
    Ok(DynAsyncElement::new_box(AsyncSinkAdapter::new(sink)))
}

// ============================================================================
// Zenoh (async constructors — see `ElementConstructor::Async`)
// ============================================================================

/// `zenohsrc key=<key-expr> [profile=media] [resync-on-discont=<bool>]
///          [timeout-ms=<n>] [stream-timeout-ms=<n>]
///          [on-publisher-loss=wait|eos]`
///
/// `profile=media` subscribes to the `@media` plane: the codec comes from the
/// key expression (so caps are known before the first sample), the attachment
/// is a CBOR `FrameMeta`, and samples are dropped until the first keyframe.
///
/// The two timeouts mean different things (#224): `timeout-ms` is a heartbeat
/// that keeps the stream open, `stream-timeout-ms` ends it.
#[cfg(feature = "zenoh")]
async fn create_zenohsrc(props: Props) -> Result<Box<DynAsyncElement<'static>>> {
    use crate::element::AsyncSourceAdapter;
    use crate::elements::network::shared_session;
    use crate::elements::{PublisherLoss, ZenohSrc, network::WireProfile};

    let key = props.req_str("key")?;
    let profile = props
        .get_enum(
            "profile",
            &[
                ("parallax", WireProfile::Parallax),
                ("media", WireProfile::Media),
            ],
        )?
        .unwrap_or(WireProfile::Parallax);

    let session = shared_session().await?;
    let mut src = match profile {
        WireProfile::Media => ZenohSrc::media_with_session(session, key).await?,
        WireProfile::Parallax => ZenohSrc::with_session(session, key).await?,
    };
    if let Some(resync) = props.get_bool("resync-on-discont")? {
        src = src.with_resync_on_discont(resync);
    }
    if let Some(timeout) = props.get_ms("timeout-ms")? {
        src = src.with_timeout(timeout);
    }
    if let Some(timeout) = props.get_ms("stream-timeout-ms")? {
        src = src.with_stream_timeout(timeout);
    }
    if let Some(policy) = props.get_enum(
        "on-publisher-loss",
        &[("wait", PublisherLoss::Wait), ("eos", PublisherLoss::Eos)],
    )? {
        src = src.on_publisher_loss(policy);
    }
    Ok(DynAsyncElement::new_box(AsyncSourceAdapter::new(src)))
}

/// `zenohsink key=<key-expr> [profile=media] [congestion=block|drop]
///           [priority=<name>] [express=<bool>]
///           [fatal-publish-errors=<bool>]`
///
/// `profile=media` publishes on the `@media` plane, which sets the QoS
/// profile (best-effort, drop, interactive-high — **not** express, #262) —
/// the individual knobs are for the parallax plane, though they are applied
/// after the profile, so `profile=media express=true` does turn it back on.
///
/// `fatal-publish-errors=true` restores the pre-#258 behaviour, where a failed
/// publish ends the run instead of being dropped and counted — what batch work
/// wants, and what a live publisher does not.
#[cfg(feature = "zenoh")]
async fn create_zenohsink(props: Props) -> Result<Box<DynAsyncElement<'static>>> {
    use crate::elements::network::shared_session;
    use crate::elements::{ZenohCongestionControl, ZenohPriority, ZenohSink, network::WireProfile};

    let key = props.req_str("key")?;
    let profile = props
        .get_enum(
            "profile",
            &[
                ("parallax", WireProfile::Parallax),
                ("media", WireProfile::Media),
            ],
        )?
        .unwrap_or(WireProfile::Parallax);

    let session = shared_session().await?;
    let mut sink = match profile {
        WireProfile::Media => ZenohSink::media_with_session(session, key).await?,
        WireProfile::Parallax => ZenohSink::with_session(session, key).await?,
    };
    if let Some(cc) = props.get_enum(
        "congestion",
        &[
            ("block", ZenohCongestionControl::Block),
            ("drop", ZenohCongestionControl::Drop),
        ],
    )? {
        sink = sink.with_congestion_control(cc);
    }
    if let Some(priority) = props.get_enum(
        "priority",
        &[
            ("realtime", ZenohPriority::RealTime),
            ("interactive-high", ZenohPriority::InteractiveHigh),
            ("interactive-low", ZenohPriority::InteractiveLow),
            ("data-high", ZenohPriority::DataHigh),
            ("data", ZenohPriority::Data),
            ("data-low", ZenohPriority::DataLow),
            ("background", ZenohPriority::Background),
        ],
    )? {
        sink = sink.with_priority(priority);
    }
    if let Some(express) = props.get_bool("express")? {
        sink = sink.with_express(express);
    }
    if let Some(fatal) = props.get_bool("fatal-publish-errors")? {
        sink = sink.with_fatal_publish_errors(fatal);
    }
    Ok(DynAsyncElement::new_box(AsyncSinkAdapter::new(sink)))
}

#[cfg(test)]
mod tests {
    use super::super::ElementFactory;
    use crate::error::Result;
    use crate::pipeline::parser::{ParsedElement, PropertyValue};

    fn create(name: &str, properties: &[(&str, PropertyValue)]) -> Result<()> {
        let parsed = ParsedElement {
            name: name.to_string(),
            properties: properties
                .iter()
                .map(|(k, v)| (k.to_string(), v.clone()))
                .collect(),
        };
        ElementFactory::new().create(&parsed).map(drop)
    }

    fn text(value: &str) -> PropertyValue {
        PropertyValue::String(value.to_string())
    }

    /// Build `name` with `properties`, then again with `timeout-ms` added,
    /// which must fail as a property the element does not have.
    fn refuses_timeout_ms(name: &str, mut properties: Vec<(&str, PropertyValue)>) {
        create(name, &properties).unwrap_or_else(|e| panic!("{name}: {e}"));

        properties.push(("timeout-ms", PropertyValue::Integer(500)));
        let error = match create(name, &properties) {
            Ok(()) => panic!("{name} accepted timeout-ms"),
            Err(e) => e.to_string(),
        };
        assert!(
            error.contains("unknown property 'timeout-ms'") && error.contains(name),
            "{name}: {error}"
        );
    }

    /// `tcpsink` has what `unixsink` has: `listen` binds the address, at
    /// parse time, and `timeout-ms` is the write timeout (#829).
    #[test]
    fn tcpsink_listens_and_has_a_write_timeout() {
        create(
            "tcpsink",
            &[
                ("address", text("127.0.0.1:0")),
                ("listen", PropertyValue::Bool(true)),
                ("timeout-ms", PropertyValue::Integer(500)),
            ],
        )
        .unwrap();
        the_port_is_taken_when_listening("tcpsink");
    }

    /// `tcpsrc` has what `unixsrc` has (#830).
    #[test]
    fn tcpsrc_listens_and_has_a_read_timeout() {
        create(
            "tcpsrc",
            &[
                ("address", text("127.0.0.1:0")),
                ("listen", PropertyValue::Bool(true)),
                ("buffer-size", PropertyValue::Integer(4096)),
                ("timeout-ms", PropertyValue::Integer(500)),
            ],
        )
        .unwrap();
        the_port_is_taken_when_listening("tcpsrc");
    }

    /// `listen=true` on a port somebody holds fails, and `listen=false`,
    /// which only connects, and later, does not.
    fn the_port_is_taken_when_listening(name: &str) {
        let held = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = text(&held.local_addr().unwrap().to_string());
        let with_listen = |listen| {
            create(
                name,
                &[
                    ("address", address.clone()),
                    ("listen", PropertyValue::Bool(listen)),
                ],
            )
        };
        with_listen(false).unwrap();
        match with_listen(true) {
            Err(crate::error::Error::Io(e)) => {
                assert_eq!(e.kind(), std::io::ErrorKind::AddrInUse)
            }
            other => panic!("{name}: expected the port to be taken, got {other:?}"),
        }
    }

    /// `timeout-ms` reaches the element: a parsed `tcpsrc` whose peer sends
    /// nothing, and a parsed `tcpsink` whose peer takes nothing, end the run
    /// with the timeout (#830, #829).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_parsed_tcp_element_times_out() {
        // Connections are queued by the kernel, and never accepted or read.
        let peer = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = peer.local_addr().unwrap();
        for (description, expected) in [
            (
                format!("tcpsrc address={address} timeout-ms=200 ! nullsink"),
                "nothing received for 200ms",
            ),
            (
                format!("videotestsrc ! tcpsink address={address} timeout-ms=200"),
                "the peer took nothing for 200ms",
            ),
        ] {
            let mut pipeline = crate::pipeline::Pipeline::parse(&description).unwrap();
            let error = tokio::time::timeout(std::time::Duration::from_secs(20), pipeline.run())
                .await
                .unwrap_or_else(|_| panic!("{description}: still running"))
                .expect_err(&description)
                .to_string();
            assert!(error.contains(expected), "{description}: {error}");
        }
    }

    /// A UDP or multicast source has no read timeout (#762): a wait that
    /// hears nothing answers `WouldBlock` after the 100 ms poll, and a
    /// `timeout-ms` could only have shortened that poll. A pipeline string
    /// that sets one is told so, as for any property the element lacks.
    #[test]
    fn udpsrc_has_no_timeout_property() {
        refuses_timeout_ms("udpsrc", vec![("address", text("127.0.0.1:0"))]);
    }

    /// The same for `multicastsrc` (#762).
    #[test]
    fn multicastsrc_has_no_timeout_property() {
        refuses_timeout_ms(
            "multicastsrc",
            vec![
                ("group", text("239.255.0.1")),
                ("port", PropertyValue::Integer(0)),
            ],
        );
    }

    /// `udpsink`'s `timeout-ms` is its write timeout, which means something:
    /// it stays.
    #[test]
    fn udpsink_keeps_its_write_timeout() {
        create(
            "udpsink",
            &[
                ("address", text("127.0.0.1:9")),
                ("timeout-ms", PropertyValue::Integer(500)),
            ],
        )
        .unwrap();
    }
}
