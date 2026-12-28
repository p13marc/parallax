# Plugin Development

This guide explains how to create plugins for Parallax.

> **Which trait.** A transform plugin implements `Transform`, which is the plugin macros' default `element_type` (they also take `Source` and `Sink`).

## Overview

Parallax plugins are dynamic libraries (`.so` files on Linux) that provide additional elements. The descriptor a plugin exports is C-compatible, but its elements are Rust objects, so a plugin must be built like the host that loads it (see [Build discipline](#build-discipline)).

## Creating a Plugin

### 1. Create a New Crate

```bash
cargo new --lib my-plugin
cd my-plugin
```

### 2. Configure Cargo.toml

```toml
[package]
name = "my-plugin"
version = "0.1.0"
edition = "2024"

[lib]
crate-type = ["cdylib"]  # Important: creates a .so file

[dependencies]
parallax-pipeline = "0.19"  # lib name is `parallax`: code still writes `use parallax::...`
```

### 3. Implement Elements

```rust
// src/lib.rs
use parallax::buffer::Buffer;
use parallax::element::{Output, Transform};
use parallax::error::Result;

/// A simple element that doubles values
pub struct Doubler;

impl Default for Doubler {
    fn default() -> Self {
        Self
    }
}

impl Transform for Doubler {
    fn transform(&mut self, buffer: Buffer) -> Result<Output> {
        // Process the buffer...
        Ok(Output::single(buffer))
    }
}

/// A counter element
pub struct Counter {
    count: u64,
}

impl Default for Counter {
    fn default() -> Self {
        Self { count: 0 }
    }
}

impl Transform for Counter {
    fn transform(&mut self, buffer: Buffer) -> Result<Output> {
        self.count += 1;
        Ok(Output::single(buffer))
    }
}
```

### 4. Define the Plugin Descriptor

```rust
use parallax::element::{DynAsyncElement, TransformAdapter};

// Element type constants
const TRANSFORM: i32 = 1;

// Use the define_plugin! macro
parallax::define_plugin! {
    name: "my-plugin",
    version: "0.1.0",
    author: "Your Name",
    description: "My custom Parallax plugin",
    elements: [
        {
            name: "doubler",
            description: "Doubles values in buffers",
            element_type: TRANSFORM,
            create: || DynAsyncElement::new_box(TransformAdapter::new(Doubler::default())),
        },
        {
            name: "counter",
            description: "Counts buffers passing through",
            element_type: TRANSFORM,
            create: || DynAsyncElement::new_box(TransformAdapter::new(Counter::default())),
        },
    ]
}
```

### 5. Build the Plugin

```bash
cargo build --release
# Output: target/release/libmy_plugin.so
```

## Plugin Structure

### Plugin Descriptor

```rust
#[repr(C)]
pub struct PluginDescriptor {
    /// ABI version (must match PARALLAX_ABI_VERSION)
    pub abi_version: u32,
    
    /// Plugin name (null-terminated C string)
    pub name: *const c_char,
    
    /// Plugin version (null-terminated C string)
    pub version: *const c_char,
    
    /// Plugin author (null-terminated C string)
    pub author: *const c_char,
    
    /// Plugin description (null-terminated C string)
    pub description: *const c_char,
    
    /// Number of elements
    pub num_elements: u32,
    
    /// Array of element descriptors
    pub elements: *const ElementDescriptor,
}
```

### Element Descriptor

```rust
#[repr(C)]
pub struct ElementDescriptor {
    /// Element name (null-terminated C string)
    pub name: *const c_char,
    
    /// Element description (null-terminated C string)
    pub description: *const c_char,
    
    /// Element type (0=Source, 1=Transform, 2=Sink)
    pub element_type: i32,
    
    /// Factory function to create instances
    pub create: unsafe extern "C" fn() -> *mut c_void,
    
    /// Optional destructor function
    pub destroy: Option<unsafe extern "C" fn(*mut c_void)>,
}
```

Element instances cross the boundary as double-boxed `DynAsyncElement` raw pointers (`Box<Box<DynAsyncElement>>` → `*mut c_void`), so trait-object fat pointers survive the C ABI.

### Entry Point

Every plugin must export a function named `parallax_plugin_descriptor`:

```rust
#[no_mangle]
pub extern "C" fn parallax_plugin_descriptor() -> *const PluginDescriptor {
    &PLUGIN_DESCRIPTOR
}
```

The `define_plugin!` macro generates this automatically.

### Alternative: proc-macros

With the `macros` feature, the `parallax-macros` crate offers an attribute-based path instead of `define_plugin!`:

```rust
use parallax::macros::{pipeline_element, plugin};

#[pipeline_element(name = "doubler", description = "Doubles values", element_type = "Transform")]
#[derive(Default)]
pub struct Doubler { /* ... */ }

plugin! {
    name: "my-plugin",
    version: "0.1.0",
    author: "Your Name",
    description: "My plugin",
    elements: [Doubler],
}
```

Both paths generate the same descriptor and entry point.

### Build discipline

The descriptor is C ABI, but the element trait objects that cross the boundary, and the buffers and handles they are given, are Rust types. Their layout must be the same in the plugin and in the host, or the behavior is undefined. Build a plugin with:

- the **same Rust toolchain** as the host;
- the **same parallax version**;
- the **same parallax cargo features**;
- the **same resolved versions and features of the dependencies**. Cargo unifies features over everything it builds together, so a crate that neither manifest names can change a type that crosses. The `rtp` feature is one case: it pulls in a crate that turns on tokio's `parking_lot`, and that changes the channel inside the `BusHandle` every element is handed. A plugin built without `rtp` must not be loaded by a host built with it.

Building the host and the plugin with one `cargo build`, in one workspace, gives them all four.

**The loader cannot detect a mismatch.** It checks `PARALLAX_ABI_VERSION` and nothing else about the build: a plugin built with other features passes that check and then runs with the wrong layouts.

## Loading Plugins

Loading is `unsafe` — you are executing code from an arbitrary shared library. The loader validates the ABI version and descriptor before any element is created, but it cannot make the library's code safe.

```rust
use parallax::plugin::PluginRegistry;

let mut registry = PluginRegistry::new();
registry.add_search_path("/usr/lib/parallax/plugins");

// SAFETY: we trust this library to be a valid Parallax plugin.
unsafe {
    registry.load_plugin("path/to/libmy_plugin.so")?;   // by path
    registry.load_plugin_by_name("example")?;           // finds libexample.so in search paths
    let n = registry.load_all_from_dir("./plugins");    // every *.so in a directory
}

// Introspection
for name in registry.list_elements() {
    println!("available: {name}");
}
println!("{:?}", registry.plugin_info("example"));

// Instantiate an element (returns Box<DynAsyncElement>)
let element = registry.create_element("doubler")?;
```

Default search paths for `load_plugin_by_name`: the current directory, `/usr/lib/parallax/plugins`, `/usr/local/lib/parallax/plugins` (name `foo` → `libfoo.so`).

Failure modes surface as `PluginError`: `LoadFailed`, `MissingEntryPoint`, `NullDescriptor`, `AbiMismatch { expected, actual }`, `InvalidDescriptor`, `ElementNotFound`, `CreateFailed`.

A library that loads stays mapped for the rest of the process. `unload_plugin` removes the plugin from the registry, so no new elements can be made from it, but it does not close the library: elements it already made may still be running. Loading the same file again maps nothing new; it takes one more reference on the library already mapped.

### Using plugin elements in `Pipeline::parse`

Attach the registry to an `ElementFactory` and plugin element names become parseable (built-ins take precedence):

```rust
use std::sync::Arc;
use parallax::pipeline::{factory::ElementFactory, Pipeline};

let factory = ElementFactory::with_plugin_registry(Arc::new(registry));
let pipeline = Pipeline::parse_with_factory("nullsource ! doubler ! nullsink", &factory)?;
```

A plugin element takes no properties from the string: the descriptor's `create` has no argument to pass them in. `name=` works, because the pipeline reads it to name the node; any other property is an error, as an unknown one is on a built-in.

## Element Types

### Source Elements

```rust
use parallax::element::{DynAsyncElement, ProduceContext, ProduceResult, Source, SourceAdapter};

pub struct MySource {
    // ...
}

impl Source for MySource {
    fn produce(&mut self, ctx: &mut ProduceContext) -> Result<ProduceResult> {
        let data = b"...";
        ctx.output()[..data.len()].copy_from_slice(data);
        Ok(ProduceResult::Produced(data.len()))
        // or ProduceResult::Eos / OwnBuffer(..) / WouldBlock
    }
}

// In plugin descriptor:
create: || DynAsyncElement::new_box(SourceAdapter::new(MySource::new())),
```

### Sink Elements

```rust
use parallax::element::{ConsumeContext, DynAsyncElement, Sink, SinkAdapter};

pub struct MySink {
    // ...
}

impl Sink for MySink {
    fn consume(&mut self, ctx: &ConsumeContext) -> Result<()> {
        let bytes = ctx.input();
        // Consume bytes...
        Ok(())
    }
}

// In plugin descriptor:
create: || DynAsyncElement::new_box(SinkAdapter::new(MySink::new())),
```

### Transform Elements

```rust
use parallax::element::{Output, Transform, TransformAdapter};

pub struct MyTransform {
    // ...
}

impl Transform for MyTransform {
    fn transform(&mut self, buffer: Buffer) -> Result<Output> {
        // Transform buffer...
    }
}

// In plugin descriptor:
create: || DynAsyncElement::new_box(TransformAdapter::new(MyTransform::new())),
```

## Best Practices

### ABI Stability

- Always use `#[repr(C)]` for types crossing the ABI boundary
- Check `abi_version` before using plugin data
- Don't pass Rust-specific types (Vec, String) across the boundary

### Memory Safety

```rust
// Good: type-erase through DynAsyncElement::new_box
create: || DynAsyncElement::new_box(TransformAdapter::new(MyElement::default())),

// The plugin system handles memory correctly:
// - create() returns a Box that's converted to raw pointer
// - destroy() converts back to Box and drops it
```

### Error Handling

```rust
impl Transform for MyElement {
    fn transform(&mut self, buffer: Buffer) -> Result<Output> {
        // Use ? for error propagation
        let data = self.parse_data(&buffer)?;
        
        // Return errors for unrecoverable situations
        if data.is_invalid() {
            return Err(Error::Element("invalid data".into()));
        }
        
        Ok(Output::single(buffer))
    }
}
```

### Testing Plugins

```rust
#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_element_creation() {
        let _element = Doubler::default();
    }
    
    #[test]
    fn test_plugin_descriptor() {
        let desc = parallax_plugin_descriptor();
        assert!(!desc.is_null());
        
        unsafe {
            let desc = &*desc;
            assert_eq!(desc.abi_version, parallax::plugin::PARALLAX_ABI_VERSION);
        }
    }
}
```

## Example: Complete Plugin

See `examples/example-plugin/` in the Parallax repository for a complete working example.

```bash
# Build the example plugin
cd examples/example-plugin
cargo build --release

# The plugin is at:
# target/release/libexample_plugin.so
```

## Troubleshooting

### Plugin Won't Load

1. Check ABI version matches
2. Ensure crate-type is "cdylib"
3. Check for missing dependencies

### Symbol Not Found

```bash
# Check exported symbols
nm -D target/release/libmy_plugin.so | grep parallax
# Should show: parallax_plugin_descriptor
```

### Segmentation Fault

- Ensure all pointers are valid
- Check that strings are null-terminated
- Verify Box/raw pointer conversions are correct
