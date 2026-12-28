//! A real plugin library, loaded and run (#735).
//!
//! Every other plugin test hands the loader a path that does not exist, so
//! what it promises about a library it did open was held by review alone:
//! the library stays mapped after `unload_plugin` and after the registry is
//! dropped, while elements it made still run (#542); the same path loads
//! again after an unload and its elements run (the path #627 fixed a leak
//! on); and an element made inside the library runs in the host's pipeline.
//! This test checks all three on the cdylib of `examples/example-plugin`.
//!
//! The library comes from `PARALLAX_TEST_PLUGIN`, and the test skips,
//! saying so, when that is unset: `cargo build -p example-plugin` first,
//! then point the variable at `target/debug/libexample_plugin.so`. `just
//! test` does both, and so does CI's `test` job in its default-feature run.
//! The test does not build the plugin itself because the types that cross
//! the boundary must have one layout in the host and in the plugin,
//! features can change that layout, and nothing tells a test which features
//! it was built with: tokio's `parking_lot`, which `rtp` turns on, changes
//! the channel inside every `BusHandle` an element is handed. The plugin
//! builds with the default features, so only a default-feature host may
//! load it, and CI's feature runs leave the variable unset. Even that host
//! is not feature-identical to the plugin: a test build adds the features
//! its dev-dependencies turn on (tokio's `test-util`, the media crate's
//! `test-util`), which touch none of the types that cross. A
//! dev-dependency that turned on one that does, tokio's `parking_lot` for
//! one, would be the same hazard.
//!
//! One test, not several: the library is never unmapped, so what one step
//! leaves in `/proc/self/maps` is what the next one reads.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use parallax::element::{ElementType, SendAsyncElementDyn};
use parallax::pipeline::Pipeline;
use parallax::pipeline::factory::ElementFactory;
use parallax::pipeline::probe::{PadRef, ProbeReturn, ProbeType};
use parallax::plugin::{PluginError, PluginLoader, PluginRegistry};

/// Where the example plugin's library is: `PARALLAX_TEST_PLUGIN`, relative
/// to the repository root unless absolute, made canonical (the kernel names
/// the mapping in `/proc/self/maps` by its canonical path). None when the
/// variable is unset or empty.
fn example_plugin() -> Option<PathBuf> {
    let path = std::env::var_os("PARALLAX_TEST_PLUGIN").filter(|path| !path.is_empty())?;
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(path);
    Some(path.canonicalize().unwrap_or_else(|e| {
        panic!(
            "PARALLAX_TEST_PLUGIN names {}: {e} (build it with `cargo build -p example-plugin`)",
            path.display()
        )
    }))
}

/// How many executable mappings of `library` this process has.
fn executable_mappings(library: &Path) -> usize {
    let maps = std::fs::read_to_string("/proc/self/maps").expect("read /proc/self/maps");
    maps.lines()
        .filter(|line| {
            // address perms offset dev inode path
            let mut fields = line.splitn(6, ' ');
            let perms = fields.nth(1).unwrap_or_default();
            let path = fields.nth(3).unwrap_or_default().trim_start();
            perms.contains('x') && Path::new(path) == library
        })
        .count()
}

/// Count the buffers that leave the node named `node`.
fn count_buffers(pipeline: &Pipeline, node: &str) -> Arc<AtomicUsize> {
    let id = pipeline
        .get_node_id(node)
        .unwrap_or_else(|| panic!("no node named {node}"));
    let count = Arc::new(AtomicUsize::new(0));
    let seen = count.clone();
    let _ = pipeline.add_probe(PadRef::src(id), ProbeType::BUFFER, move |_| {
        seen.fetch_add(1, Ordering::Relaxed);
        ProbeReturn::Ok
    });
    count
}

#[tokio::test]
async fn example_plugin_loads_outlives_its_unload_and_reloads() {
    let Some(library) = example_plugin() else {
        println!(
            "PARALLAX_TEST_PLUGIN not set, skipping: run `cargo build -p example-plugin` and set \
             it to target/debug/libexample_plugin.so (`just test` does both)"
        );
        return;
    };

    // Through a registry and a factory, into a pipeline. This load comes
    // first: the reference a direct load takes on the library would keep it
    // mapped, and hide a registry that closes its own.
    let registry = Arc::new(PluginRegistry::new());
    unsafe { registry.load_plugin(&library) }.expect("the registry loads the plugin");
    assert!(registry.has_plugin("example"));
    assert!(registry.has_element("counter") && registry.has_element("doubler"));
    let mapped = executable_mappings(&library);
    assert!(
        mapped > 0,
        "no executable mapping of {} after loading it",
        library.display()
    );
    let factory = ElementFactory::with_plugin_registry(registry.clone());
    let mut pipeline = Pipeline::parse_with_factory(
        "nullsource count=50 ! counter name=counted ! nullsink",
        &factory,
    )
    .expect("parse a pipeline with a plugin element");
    let counted = count_buffers(&pipeline, "counted");

    // A plugin's constructor takes no argument, so a property could reach no
    // one: refused like a built-in's unknown one, not dropped (#857).
    match Pipeline::parse_with_factory("nullsource ! counter bogus=1 ! nullsink", &factory) {
        Ok(_) => panic!("a property no plugin element can read was accepted"),
        Err(e) => assert!(
            e.to_string()
                .contains("unknown property 'bogus' on element 'counter'"),
            "{e}"
        ),
    }

    // Unloaded: no new element, while the one made before keeps its code.
    assert!(registry.unload_plugin("example"));
    assert!(!registry.has_plugin("example"));
    assert!(!registry.has_element("counter") && !registry.has_element("doubler"));
    match Pipeline::parse_with_factory("nullsource ! counter ! nullsink", &factory) {
        Ok(_) => panic!("an unloaded plugin's element was created"),
        Err(e) => assert!(e.to_string().contains("unknown element: counter"), "{e}"),
    }
    drop(factory);
    drop(registry);
    let after_unload = executable_mappings(&library);
    if after_unload != mapped {
        // The element's code went with the mapping: dropping the pipeline
        // as this panic unwinds would kill the test (SIGSEGV) before it
        // could say why.
        std::mem::forget(pipeline);
        panic!(
            "unloading the plugin and dropping its registry unmapped the library while an \
             element it made was still in a pipeline (#542): {after_unload} executable \
             mappings of it, {mapped} before"
        );
    }
    pipeline
        .run()
        .await
        .expect("run the element made before the unload");
    assert_eq!(counted.load(Ordering::Relaxed), 50);
    drop(pipeline);

    // The same path again, by the loader itself: a second reference on the
    // library already mapped. The loader refuses a library whose ABI version
    // is not this host's (`AbiMismatch`) or whose descriptor does not
    // validate, so a load is both checks; the descriptor then reads as the
    // plugin wrote it.
    let plugin = unsafe { PluginLoader::new().load_from_path(&library) }
        .unwrap_or_else(|e| panic!("load {}: {e}", library.display()));
    let info = plugin.info();
    assert_eq!(
        (
            info.name.as_str(),
            info.version.as_str(),
            info.author.as_str()
        ),
        ("example", "0.1.0", "Parallax Team")
    );
    assert_eq!(
        info.description,
        "Example plugin with custom transform elements"
    );
    let elements: Vec<_> = info
        .elements
        .iter()
        .map(|e| (e.name.as_str(), e.element_type))
        .collect();
    assert_eq!(
        elements,
        [
            ("doubler", ElementType::Transform),
            ("counter", ElementType::Transform)
        ]
    );

    // An element made in the library answers from the library's code.
    let element = plugin.create_element("counter").expect("create counter");
    assert_eq!(element.name(), "example_plugin::Counter");
    assert_eq!(element.element_type(), ElementType::Transform);
    drop(element);
    assert!(matches!(
        plugin.create_element("absent"),
        Err(PluginError::ElementNotFound(_))
    ));

    assert_eq!(
        executable_mappings(&library),
        mapped,
        "a direct load of the same path mapped the library again"
    );
    drop(plugin);

    // And once more, found by name in a new registry, after an unload:
    // the path #627 fixed a leak on, a `Box` per load, which is heap and
    // which this cannot see. What it does see is that the elements run, and
    // that the dynamic loader hands back the mapping already there, as
    // `dlopen` does for a path it has loaded, whatever the loader does.
    let directory = library.parent().expect("the library has a directory");
    let registry = Arc::new(PluginRegistry::with_search_paths([directory]));
    unsafe { registry.load_plugin_by_name("example_plugin") }
        .expect("the plugin loads again after its unload");
    assert_eq!(
        executable_mappings(&library),
        mapped,
        "loading the same path after an unload mapped the library again"
    );
    let factory = ElementFactory::with_plugin_registry(registry);
    let mut pipeline = Pipeline::parse_with_factory(
        "nullsource count=30 ! doubler name=doubled ! counter name=counted ! nullsink",
        &factory,
    )
    .expect("parse a pipeline with two plugin elements");
    let doubled = count_buffers(&pipeline, "doubled");
    let counted = count_buffers(&pipeline, "counted");
    pipeline
        .run()
        .await
        .expect("run the reloaded plugin's elements");
    assert_eq!(doubled.load(Ordering::Relaxed), 30);
    assert_eq!(counted.load(Ordering::Relaxed), 30);
}
