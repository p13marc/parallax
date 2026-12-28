//! Element factory for creating elements from parsed descriptions.
//!
//! Registration is split per domain (private submodules): `basics`
//! (io/testing/util/flow), `transform` (transforms + timing), `network`,
//! `ipc`, `streaming`, `codec`, `device`, `rtp`. Feature-gated elements register under
//! their `cfg`; names whose feature is off get a "requires cargo feature"
//! error via [`GATED_ELEMENTS`] instead of "unknown element".
//!
//! Constructors receive a [`Props`] view; after a constructor succeeds the
//! factory calls [`Props::finish`], so a property no constructor consumed is
//! a hard error rather than a silent no-op.

mod basics;
#[cfg(any(
    feature = "h264",
    feature = "av1-encode",
    feature = "av1-decode",
    feature = "vpx",
    feature = "opus",
    feature = "audio-mp3",
    feature = "image-jpeg",
    feature = "image-png",
    feature = "vaapi"
))]
mod codec;
mod device;
mod ipc;
mod network;
mod props;
mod rtp;
mod streaming;
mod transform;

pub use props::Props;

use crate::element::DynAsyncElement;
use crate::error::{Error, Result};
use crate::pipeline::parser::{ParsedElement, PropertyValue};
use crate::plugin::PluginRegistry;
use std::collections::HashMap;
use std::sync::Arc;

/// The names a `format=` property takes for a sample format, for every
/// element that has one. The short names mean little-endian.
#[allow(dead_code)] // each user is behind its own feature
pub(crate) const SAMPLE_FORMATS: &[(&str, crate::format::SampleFormat)] = {
    use crate::format::SampleFormat as F;
    &[
        ("u8", F::U8),
        ("s16", F::S16Le),
        ("s16le", F::S16Le),
        ("s16be", F::S16Be),
        ("s32", F::S32Le),
        ("s32le", F::S32Le),
        ("s32be", F::S32Be),
        ("f32", F::F32Le),
        ("f32le", F::F32Le),
        ("f32be", F::F32Be),
        ("f64", F::F64Le),
        ("f64le", F::F64Le),
        ("f64be", F::F64Be),
    ]
};

/// A synchronous element constructor.
pub type SyncConstructor = fn(&Props) -> Result<Box<DynAsyncElement<'static>>>;

/// An asynchronous element constructor.
///
/// Takes `Props` by value because the returned future is `'static`. The
/// factory keeps its own clone to run [`Props::finish`] on afterwards — the
/// consumption set is shared, so unknown-property rejection works exactly as
/// it does on the sync path.
pub type AsyncConstructor =
    fn(Props) -> futures::future::BoxFuture<'static, Result<Box<DynAsyncElement<'static>>>>;

/// How a registered name builds its element (#222).
///
/// Elements whose construction performs real I/O — an RTSP DESCRIBE/SETUP/PLAY,
/// opening a zenoh session, an HTTP source's first GET (#341) — cannot be built
/// from a synchronous function, which is why `rtspsrc`, `zenohsrc` and
/// `zenohsink` were unreachable from a pipeline string until this existed. `Pipeline::parse_async` is the entry point that
/// can drive them; `Pipeline::parse` stays, and says so when it meets one.
#[derive(Clone, Copy)]
pub enum ElementConstructor {
    /// Built synchronously.
    Sync(SyncConstructor),
    /// Built by awaiting a future.
    Async(AsyncConstructor),
}

impl From<SyncConstructor> for ElementConstructor {
    fn from(f: SyncConstructor) -> Self {
        Self::Sync(f)
    }
}

/// Names that are known, unavailable, and that **no** feature will provide.
///
/// Distinct from [`GATED_ELEMENTS`] on purpose: telling someone to rebuild with
/// a feature they already have is worse than saying nothing. `vaapih265dec` is
/// the case — the VA-API driver may well expose HEVC, but `cros-codecs`' `h265`
/// feature does not compile against its published release, so the element is
/// not built at any feature combination (#200).
pub const UNAVAILABLE_ELEMENTS: &[(&str, &str)] = &[(
    "vaapih265dec",
    "HEVC is not built: cros-codecs' h265 feature does not compile against its \
     published release, and no cargo feature enables it (see #200). There is no \
     software HEVC decoder in this tree either",
)];

/// Factory names that exist but are compiled out without their cargo feature.
///
/// Kept unconditional so a build without the feature can say *why* a name is
/// unavailable. `--list-elements` in parallax-launch prints these too.
pub const GATED_ELEMENTS: &[(&str, &str)] = &[
    ("vaapih264dec", "vaapi"),
    ("vaapivp8dec", "vaapi"),
    ("vaapivp9dec", "vaapi"),
    ("autovideosink", "display"),
    ("v4l2src", "v4l2"),
    ("alsasrc", "alsa"),
    ("alsasink", "alsa"),
    ("screencapsrc", "screen-capture"),
    ("pipewiresrc", "pipewire"),
    ("pipewiresink", "pipewire"),
    ("libcamerasrc", "libcamera"),
    ("httpsrc", "http"),
    ("httpcachesrc", "http"),
    ("httpsink", "http"),
    ("hlssrc", "hls"),
    ("wssrc", "websocket"),
    ("wssink", "websocket"),
    ("h264enc", "h264"),
    ("h264dec", "h264"),
    ("av1enc", "av1-encode"),
    ("av1dec", "av1-decode"),
    ("vp8dec", "vpx"),
    ("vp9dec", "vpx"),
    ("opusenc", "opus"),
    ("opusdec", "opus"),
    ("mp3dec", "audio-mp3"),
    ("jpegenc", "image-jpeg"),
    ("jpegdec", "image-jpeg"),
    ("pngenc", "image-png"),
    ("pngdec", "image-png"),
    ("rtpsrc", "rtp"),
    ("rtpsink", "rtp"),
    ("rtpjitterbuffer", "rtp"),
    ("rtph264pay", "rtp"),
    ("rtph264depay", "rtp"),
    ("rtph265pay", "rtp"),
    ("rtph265depay", "rtp"),
    ("rtpvp8pay", "rtp"),
    ("rtpvp8depay", "rtp"),
    ("rtpvp9pay", "rtp"),
    ("rtpvp9depay", "rtp"),
    ("rtpopuspay", "rtp"),
    ("rtpopusdepay", "rtp"),
    ("rtpav1pay", "rtp"),
    ("zenohsrc", "zenoh"),
    ("zenohsink", "zenoh"),
    ("rtspsrc", "rtsp"),
];

/// Registry of element constructors.
pub struct ElementFactory {
    constructors: HashMap<String, ElementConstructor>,
    /// Optional plugin registry for dynamically loaded elements.
    plugin_registry: Option<Arc<PluginRegistry>>,
}

impl ElementFactory {
    /// Create a new factory with built-in elements registered.
    pub fn new() -> Self {
        let mut factory = Self {
            constructors: HashMap::new(),
            plugin_registry: None,
        };

        basics::register(&mut factory);
        transform::register(&mut factory);
        network::register(&mut factory);
        ipc::register(&mut factory);
        streaming::register(&mut factory);
        #[cfg(any(
            feature = "h264",
            feature = "av1-encode",
            feature = "av1-decode",
            feature = "vpx",
            feature = "opus",
            feature = "audio-mp3",
            feature = "image-jpeg",
            feature = "image-png",
            feature = "vaapi"
        ))]
        codec::register(&mut factory);
        device::register(&mut factory);
        rtp::register(&mut factory);

        factory
    }

    /// Create a factory with a plugin registry.
    ///
    /// Elements from the plugin registry will be available in addition
    /// to built-in elements. Built-in elements take precedence.
    pub fn with_plugin_registry(registry: Arc<PluginRegistry>) -> Self {
        let mut factory = Self::new();
        factory.plugin_registry = Some(registry);
        factory
    }

    /// Set the plugin registry.
    pub fn set_plugin_registry(&mut self, registry: Arc<PluginRegistry>) {
        self.plugin_registry = Some(registry);
    }

    /// Register a custom element constructor.
    pub fn register(&mut self, name: &str, constructor: SyncConstructor) {
        self.constructors
            .insert(name.to_string(), ElementConstructor::Sync(constructor));
    }

    /// Register a constructor that must be awaited.
    ///
    /// Deliberately a separate method rather than a generic `register` taking
    /// `impl Into<ElementConstructor>`: several domains register non-capturing
    /// **closures** (`|p| pay(p, Pay::H264)`), and closure-to-fn-pointer
    /// coercion does not fire through a generic bound — the parameter type
    /// stops being inferable and 11 call sites would need turbofishing.
    pub fn register_async(&mut self, name: &str, constructor: AsyncConstructor) {
        self.constructors
            .insert(name.to_string(), ElementConstructor::Async(constructor));
    }

    /// Create an element from a parsed description.
    ///
    /// A name whose constructor must be awaited errors here rather than
    /// falling through — falling through would reach the [`GATED_ELEMENTS`]
    /// arm and claim a missing cargo feature, which would be a lie.
    pub fn create(&self, parsed: &ParsedElement) -> Result<Box<DynAsyncElement<'static>>> {
        // First try built-in constructors
        if let Some(constructor) = self.constructors.get(&parsed.name) {
            let ElementConstructor::Sync(constructor) = constructor else {
                return Err(Error::Parse(format!(
                    "element '{}' performs I/O at construction; build the pipeline with                      Pipeline::parse_async (parallax-launch does)",
                    parsed.name
                )));
            };
            let map: HashMap<String, PropertyValue> = parsed.properties.iter().cloned().collect();
            let props = Props::new(&parsed.name, map);
            let element = constructor(&props)?;
            props.finish()?;
            return Ok(element);
        }

        // Then try the plugin registry
        if let Some(ref registry) = self.plugin_registry
            && registry.has_element(&parsed.name)
        {
            // The descriptor's constructor takes no argument: a property here
            // would be dropped in silence, so any but `name` is refused.
            let map: HashMap<String, PropertyValue> = parsed.properties.iter().cloned().collect();
            Props::new(&parsed.name, map).finish().map_err(|e| {
                Error::Parse(format!("{e}: a plugin's elements take no properties"))
            })?;
            return registry.create_element(&parsed.name).map_err(|e| {
                Error::Parse(format!("failed to create element '{}': {}", parsed.name, e))
            });
        }

        // A name no feature will ever provide gets the honest reason, not
        // advice the caller cannot act on.
        if let Some((_, why)) = UNAVAILABLE_ELEMENTS.iter().find(|(n, _)| *n == parsed.name) {
            return Err(Error::Parse(format!(
                "element '{}' is unavailable: {why}",
                parsed.name
            )));
        }

        // A known-but-compiled-out name gets a pointed error.
        if let Some((_, feature)) = GATED_ELEMENTS.iter().find(|(n, _)| *n == parsed.name) {
            return Err(Error::Parse(format!(
                "element '{}' requires cargo feature \"{feature}\" (rebuild with --features {feature})",
                parsed.name
            )));
        }

        // `tee` was a deprecated alias for `inspect` until 0.11 (#322); say
        // where it went rather than leave an old pipeline string guessing.
        if parsed.name == "tee" {
            return Err(Error::Parse(
                "unknown element: tee — it was never a fan-out, and its alias is gone: \
                 use `inspect` for the counter, and link one src pad to several sinks \
                 (programmatic API) to fan out"
                    .into(),
            ));
        }

        Err(Error::Parse(format!("unknown element: {}", parsed.name)))
    }

    /// Create an element, awaiting constructors that need it.
    ///
    /// The superset of [`create`](Self::create): sync names take the same
    /// path, async ones are awaited. `Props` is cloned before being moved into
    /// the future, and the consumption set is shared, so `finish()` still sees
    /// everything the constructor looked at.
    pub async fn create_async(
        &self,
        parsed: &ParsedElement,
    ) -> Result<Box<DynAsyncElement<'static>>> {
        if let Some(ElementConstructor::Async(constructor)) = self.constructors.get(&parsed.name) {
            let map: HashMap<String, PropertyValue> = parsed.properties.iter().cloned().collect();
            let props = Props::new(&parsed.name, map);
            let element = constructor(props.clone()).await?;
            props.finish()?;
            return Ok(element);
        }
        self.create(parsed)
    }

    /// Check if an element type is registered.
    pub fn is_registered(&self, name: &str) -> bool {
        if self.constructors.contains_key(name) {
            return true;
        }
        if let Some(ref registry) = self.plugin_registry {
            return registry.has_element(name);
        }
        false
    }

    /// List all available element names.
    pub fn list_elements(&self) -> Vec<String> {
        let mut names: Vec<String> = self.constructors.keys().cloned().collect();
        if let Some(ref registry) = self.plugin_registry {
            names.extend(registry.list_elements());
        }
        names.sort();
        names.dedup();
        names
    }

    /// Names in [`GATED_ELEMENTS`] whose feature is off in this build.
    pub fn unavailable_elements(&self) -> Vec<(&'static str, &'static str)> {
        GATED_ELEMENTS
            .iter()
            .filter(|(name, _)| !self.constructors.contains_key(*name))
            .copied()
            .collect()
    }
}

impl Default for ElementFactory {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::element::{AsyncElementDyn, ElementType};

    #[test]
    fn test_factory_creation() {
        let factory = ElementFactory::new();
        assert!(factory.is_registered("nullsource"));
        assert!(factory.is_registered("nullsink"));
        assert!(factory.is_registered("passthrough"));
        assert!(factory.is_registered("inspect"));
        assert!(
            !factory.is_registered("tee"),
            "the deprecated alias is gone (#322)"
        );
        assert!(factory.is_registered("filesrc"));
        assert!(factory.is_registered("filesink"));
        assert!(!factory.is_registered("unknown"));
    }

    #[test]
    fn test_create_nullsource() {
        let factory = ElementFactory::new();
        let parsed = ParsedElement {
            name: "nullsource".to_string(),
            properties: vec![("count".to_string(), PropertyValue::Integer(50))],
        };

        let element = factory.create(&parsed).unwrap();
        assert_eq!(element.element_type(), ElementType::Source);
    }

    #[test]
    fn test_create_nullsink() {
        let factory = ElementFactory::new();
        let parsed = ParsedElement {
            name: "nullsink".to_string(),
            properties: vec![],
        };

        let element = factory.create(&parsed).unwrap();
        assert_eq!(element.element_type(), ElementType::Sink);
    }

    #[test]
    fn test_create_passthrough() {
        let factory = ElementFactory::new();
        let parsed = ParsedElement {
            name: "passthrough".to_string(),
            properties: vec![],
        };

        let element = factory.create(&parsed).unwrap();
        assert_eq!(element.element_type(), ElementType::Transform);
    }

    #[test]
    fn test_create_filesrc_requires_location() {
        let factory = ElementFactory::new();
        let parsed = ParsedElement {
            name: "filesrc".to_string(),
            properties: vec![],
        };

        let result = factory.create(&parsed);
        assert!(result.is_err());
    }

    #[test]
    fn test_create_filesrc_with_location() {
        let factory = ElementFactory::new();
        let parsed = ParsedElement {
            name: "filesrc".to_string(),
            properties: vec![(
                "location".to_string(),
                PropertyValue::String("/path/to/file".to_string()),
            )],
        };

        let element = factory.create(&parsed).unwrap();
        assert_eq!(element.element_type(), ElementType::Source);
    }

    #[test]
    fn test_unknown_element() {
        let factory = ElementFactory::new();
        let parsed = ParsedElement {
            name: "unknown_element".to_string(),
            properties: vec![],
        };

        let result = factory.create(&parsed);
        assert!(result.is_err());
    }

    #[test]
    fn test_unknown_property_is_rejected() {
        let factory = ElementFactory::new();
        let parsed = ParsedElement {
            name: "nullsource".to_string(),
            properties: vec![("frobnicate".to_string(), PropertyValue::Integer(1))],
        };

        let err = match factory.create(&parsed) {
            Ok(_) => panic!("unknown property must be rejected"),
            Err(e) => e.to_string(),
        };
        assert!(
            err.contains("frobnicate") && err.contains("nullsource"),
            "{err}"
        );
    }

    #[test]
    fn test_name_property_is_always_accepted() {
        let factory = ElementFactory::new();
        let parsed = ParsedElement {
            name: "nullsink".to_string(),
            properties: vec![(
                "name".to_string(),
                PropertyValue::String("mysink".to_string()),
            )],
        };
        factory.create(&parsed).unwrap();
    }

    #[cfg(not(feature = "alsa"))]
    #[test]
    fn test_gated_element_error_names_the_feature() {
        let factory = ElementFactory::new();
        let parsed = ParsedElement {
            name: "alsasink".to_string(),
            properties: vec![],
        };
        let err = match factory.create(&parsed) {
            Ok(_) => panic!("gated element must not construct without its feature"),
            Err(e) => e.to_string(),
        };
        assert!(err.contains("alsa") && err.contains("feature"), "{err}");
    }

    #[cfg(feature = "zenoh")]
    #[test]
    fn an_async_element_tells_the_sync_parser_where_to_go() {
        // Falling through to the GATED_ELEMENTS arm would claim the feature is
        // missing, which would be a lie in a build that has it.
        let factory = ElementFactory::new();
        let parsed = ParsedElement {
            name: "zenohsrc".to_string(),
            properties: vec![("key".to_string(), PropertyValue::String("a/b".to_string()))],
        };
        let err = match factory.create(&parsed) {
            Ok(_) => panic!("the sync path must not build an async element"),
            Err(e) => e.to_string(),
        };
        assert!(
            err.contains("parse_async"),
            "the error must point at the async entry point, got: {err}"
        );
        assert!(
            !err.contains("cargo feature"),
            "must not claim a missing feature: {err}"
        );
    }

    #[cfg(feature = "zenoh")]
    #[test]
    fn async_names_count_as_registered() {
        // `--list-elements` and the gated-overlap invariant both read these.
        let factory = ElementFactory::new();
        assert!(factory.is_registered("zenohsrc"));
        assert!(factory.list_elements().iter().any(|n| n == "zenohsink"));
        assert!(
            !factory
                .unavailable_elements()
                .iter()
                .any(|(n, _)| *n == "zenohsrc"),
            "a registered name must not be reported unavailable"
        );
    }

    #[test]
    fn test_gated_names_never_overlap_registered() {
        // A name that registered under its cfg must not also be reported
        // unavailable; unavailable_elements() filters against the live map.
        let factory = ElementFactory::new();
        for (name, _) in factory.unavailable_elements() {
            assert!(!factory.is_registered(name), "{name} is both");
        }
    }

    /// A name no feature will ever provide must say so, not hand out advice
    /// the caller has already taken.
    ///
    /// `vaapih265dec` used to sit in `GATED_ELEMENTS`, so a build that *had*
    /// `vaapi` was told to "rebuild with --features vaapi". HEVC is not gated
    /// by a feature; it is not built at all (#200).
    #[test]
    fn an_unavailable_element_gives_a_reason_not_impossible_advice() {
        let parsed = ParsedElement {
            name: "vaapih265dec".to_string(),
            properties: vec![],
        };
        let err = match ElementFactory::new().create(&parsed) {
            Ok(_) => panic!("vaapih265dec is not built at any feature combination"),
            Err(e) => e.to_string(),
        };

        assert!(err.contains("unavailable"), "{err}");
        assert!(
            err.contains("#200"),
            "the reason must point somewhere: {err}"
        );
        assert!(
            !err.contains("rebuild with"),
            "no feature enables it, so do not suggest one: {err}"
        );
    }
}
