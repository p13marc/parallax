# src/wire — the IPC descriptor

This directory is the engine-side half of the wire module: `descriptor.rs`, the `#[repr(C)]` `IpcDescriptor` (a fixed-size projection of the wire schema, written scalar by scalar from `Metadata`). The code table and the rkyv `WireMetadata` are in `parallax-core/src/wire/`.

The paragraph that covers both halves — one schema, two encodings, the two version constants and their skew policy, `tests/wire_projection.rs` — is "The wire schema" in `parallax-core/CLAUDE.md`. Read it before changing the descriptor's layout.
