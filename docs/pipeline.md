# Pipelines

Everything about constructing, running, and controlling pipelines: the parse syntax, states, bus, events, seeking, probes, tracers, flow control, and type detection.

## Construction

### From a string

```rust
use parallax::pipeline::Pipeline;

let mut pipeline = Pipeline::parse(
    "filesrc name=reader location=input.bin ! passthrough ! filesink location=out.bin",
)?;
```

### Parse syntax

The grammar (winnow-based) is a **linear chain**:

```
pipeline   := element ( "!" element )*
element    := name ( property )*
property   := key "=" value
value      := "double-quoted" | 'single-quoted' | integer | float
            | true | false | yes | no | bareword
```

- Whitespace around `!` is optional.
- Identifiers may contain `-` and `_` (`buffer-size=4096`).
- `name=foo` is consumed by the pipeline (not passed to the element) and sets the node name for `get_element` lookups. Without it, nodes are auto-named `{factory}_{index}` (`filesrc_0`, `passthrough_1`, …).

**Limitations** (by design, for now):

- No caps filters (`video/x-raw,width=...` is not valid syntax).
- No branching — `tee name=t ! ... t. ! ...` style pad references don't exist. The grammar produces one **strictly linear chain**; [fan-out](#fan-out) requires the programmatic API or `PipelineBuilder`.
- No bins/parentheses.

**Built-in factory names**: `nullsource`, `nullsink`, `passthrough`, `inspect` (a counter, not a fan-out — the old `tee` alias is gone), `filesrc` (`location`, `chunk-size`), `filesink` (`location`), `videotestsrc` (`pattern`, `width`, `height`, `num-buffers`, `framerate`; output is RGBA), `videoconvert`, plus `autovideosink` (feature `display`) and `v4l2src` (feature `v4l2`). Plugin-provided elements become parseable via `Pipeline::parse_with_factory(desc, &factory)` with an `ElementFactory` that has a `PluginRegistry` attached.

### Programmatically

```rust
let mut p = Pipeline::new();
let src  = p.add_source("src", MySource);              // Source impl
let xfm  = p.add_transform("xfm", MyTransform);        // Transform impl
let sink = p.add_sink("sink", MySink);                 // Sink impl

p.link(src, xfm)?;                        // = link_pads(src, "src", xfm, "sink")
p.link_pads(xfm, "src", sink, "sink")?;   // explicit pads for multi-pad elements
```

Variants: `add_source_with_arena(name, src, arena)` and `add_source_with_pool(name, src, pool)` attach buffer backing. `add_async_source` takes an `AsyncSource` (e.g. a connected `RtspSession`).

Cycles are rejected (`daggy` enforces a DAG). Introspection: `sources()`, `sinks()`, `children(id)`, `parents(id)`, `nodes()`, `links()`, `validate()`, `describe()`, `to_dot()`, `to_json()`.

### Fan-out

**Fan-out needs no element.** Src-pads are genuinely 1:N — link the same node twice and the
executor hands each branch a clone of the buffer, which is a refcount bump on shared memory,
not a copy. (There is no `Tee`: the element of that name was a 1-in/1-out counter and is now
honestly called `Inspect`.)

```rust,ignore
let src  = p.add_source("camera", V4l2Src::new("/dev/video0")?);
let rec  = p.add_sink("recorder", recorder);
let live = p.add_sink("preview", preview);

p.link(src, rec)?;          // both links leave the same "src" pad
p.link_lossy(src, live)?;   // and this one may drop when it falls behind
```

The parse grammar is a strictly linear chain and cannot express this.

#### Link policy

Each **link** — not each pad, since fan-out means several links leave one pad — carries a
`LinkPolicy` and an optional channel capacity:

| Policy | Behaviour |
|--------|-----------|
| `Block` (default) | Wait for room. Back-pressures upstream — and, on a fan-out, **every sibling branch with it**. |
| `DropNewest` | Drop the **incoming** buffer and carry on (GStreamer leaky-upstream). Degrades *this* branch alone; the consumer sees the oldest queued data. |
| `DropOldest` | Evict the **oldest queued** buffer to make room (GStreamer leaky-downstream, #169). Also degrades this branch alone, but the consumer always sees the freshest data — right for live preview/monitoring. |

This matters more than it sounds. With every branch blocking, a persistently slow branch fills
its channel and stalls the source and all its siblings — so a cheap 2 fps preview drags down a
full-rate H.264 branch, which is the opposite of what anyone predicts. Make the branch that is
allowed to fall behind lossy.

```rust,ignore
p.link_lossy(src, preview)?;                                   // DropNewest, default pads
p.link_with(src, preview, LinkPolicy::DropNewest)?;            // same thing, explicit
p.link_with(src, monitor, LinkPolicy::DropOldest)?;            // keep the freshest frame
p.link_pads_with(src, "src", preview, "sink", LinkPolicy::DropNewest)?;
p.link_pads_full(src, "src", rec, "sink", LinkPolicy::Block, Some(64))?;  // deeper queue
```

A link keeps what it was given when negotiation splices a converter into it (`a → b` becoming
`a → videoconvert → b`): the hop that enters `b` is still the link you made — same policy, same
capacity, same `LinkId`, same flow handle from `monitor_link` — because those are all about the
queue in front of the consumer, and that is still that queue. The hops inside the chain are
ordinary blocking links. A `LinkId` names the link for the life of the pipeline, whatever the
graph is edited into.

**EOS and in-band events are never dropped or evicted**, whatever the policy — a sink that
missed them would wait forever. Only buffers are. Dropped buffers are reported to
`TracerRegistry::notify_drop` (so `DropTracer` counts them) and to the
`parallax_buffers_dropped` metric.

### Element retrieval

```rust
use parallax::elements::io::FileSrc;

if let Some(src) = pipeline.get_element::<FileSrc>("reader") {
    println!("path: {}", src.path().display());
}
if let Some(src) = pipeline.get_element_mut::<FileSrc>("reader") {
    *src = FileSrc::new("other.bin");
}
```

Downcasting is checked — a wrong type or unknown name returns `None`.

### Fluent builder

```rust
use parallax::pipeline::PipelineBuilder;

let pipeline = PipelineBuilder::new()
    .source(my_source)             // or source_named("src", ...)
    .then(my_transform)            // or then_named("xfm", ...)
    .sink(my_sink)                 // or sink_named("sink", ...)
    .build()?;
```

The builder is typestate-checked (`Empty → HasSource → Complete`) and supports `fanout(|f| f.branch(...))` for fan-out — which inserts a plain `Inspect` junction and starts every branch from it, so the duplication comes from the node's src-pad being 1:N, not from any element. See `examples/10_builder.rs`.

## States

```
Suspended <──> Idle <──> Running
                            │
          Error ◄───────────┘   (recover via Suspended)
```

| Method | Transition | What happens |
|--------|------------|--------------|
| `prepare()` | Suspended → Idle | validate graph, negotiate caps, apply converter policy, allocate pools |
| `activate()` | Idle → Running | start processing |
| `pause()` | Running → Idle | stop processing, keep resources |
| `suspend()` | Idle → Suspended | release resources |

`prepare_with_auto_converters()` is `prepare()` with converter auto-insertion enabled for that call. `run()`/`start()` auto-prepare a `Suspended` pipeline, and refuse one in `Error` before anything is spawned: `suspend()` it, then start it again. A run moves the elements out of the pipeline, so one that has run is refused too, in any state: build a new one. The PipeWire insight applies: "paused" and "stopped" are the same state (Idle) — the difference is intent.

## Running

```rust
// Simplest: run to completion
pipeline.run().await?;

// With a live bus handler (return false to stop; Error ends the run)
pipeline.run_with_bus(|msg| { println!("{msg}"); true }).await?;

// With a custom executor config
pipeline.run_with_config(config).await?;

// Detached: start returns a handle (synchronous call!)
let handle = pipeline.start()?;
// ... do other things ...
handle.wait().await?;
```

`PipelineHandle` gives you `wait()`, `abort()`, `stop()`, `subscribe()` (typed `PipelineEvent` channel), and access to the bus (`bus_mut()`, `take_bus()`, `bus_handle()`).

### How the run ended

`wait()` takes the handle by value, so the caller who keeps it to *control* the pipeline cannot use it to learn the outcome. `ended()` answers instead, and unlike `subscribe()` it **retains** the answer — an observer that arrives after the pipeline finished still gets it rather than waiting forever.

```rust
let ended = handle.ended();          // owned, so it survives `wait()`

tokio::select! {
    _ = tokio::signal::ctrl_c() => handle.abort(),
    reason = ended => match reason {
        EndReason::Eos           => println!("stream ran out"),
        EndReason::Error(err)    => eprintln!("{err}"),   // names the element
        EndReason::Aborted       => println!("torn down"),
    },
}
```

`end_reason()` is the non-blocking peek. `stopper()` hands out a `Stopper` that outlives the handle, for stopping a pipeline you have already `wait()`ed on elsewhere.

`stop()` reports `Eos` (the sources end their loop and EOS flows downstream as usual); `abort()` reports `Aborted`. The same `EndReason` is what an `AppSink` reports for its own branch — see [elements.md](elements.md).

In hybrid mode the answer waits for `wait()`/`abort()` to join the RT threads, which never end on their own.

### Stopping a live pipeline

A camera or a network source never reaches end-of-stream on its own, so an
application has to end the run itself. The whole mechanism is
`PipelineHandle::stopper()`:

```rust
let handle = pipeline.start()?;
let stopper = handle.stopper();          // outlives the handle

tokio::spawn(async move {
    tokio::signal::ctrl_c().await.ok();
    stopper.stop();                      // graceful: ends as EndReason::Eos
});

handle.wait().await?;                    // consumes the handle
```

`stopper()` exists because `wait()` takes the handle **by value**: the caller
who keeps the handle to control the pipeline cannot also use it to wait, and
vice versa. A `Stopper` is a cheap clone of the shutdown flag that survives
both.

| | Ends as | What happens |
|---|---|---|
| `stop()` / `Stopper::stop()` | `EndReason::Eos` | Sources end their produce loop at the next iteration and broadcast EOS, so transforms flush and sinks commit exactly as at a natural end. |
| `abort()` | `EndReason::Aborted` | Raises the same flag **first**, then aborts the tasks. A sink in a task gets no `finish()` — an aborted `Mp4FileSink` falls back to its `Drop`; a sink on an RT thread is told `Aborted` as the thread exits. Nothing still queued is delivered: a sink checks for the cut before every buffer, on a link or across an RT bridge (an RT-scheduled sink finishes the cycle it is in). |
| `abort_and_wait().await` | `EndReason::Aborted` | `abort()`, returning once every element has been dropped — so every device one held is released, and the next run may open it. What a player wants when it leaves a stream: `stop()` would have its sound sink play out whatever was queued first (#400). |

**The one caveat**, stated plainly: a source blocked *inside* a synchronous
`produce()` observes the flag only when that call returns. The bound is one
`produce()` — in practice one frame, or one device timeout. Some sources
bound that wait themselves, so one whose device or peer falls silent still
lets the pipeline stop: `V4l2Src` waits for its camera at most 100 ms per
call (#783), and a sync network source for the network at most 100 ms
(#572), its connect or accept included. Not every source does: `FdSrc`
makes a plain blocking `read()`, so on a pipe or terminal whose writer
falls silent it is held for as long as that read takes. Nothing in the
executor can do better without interrupting a call that may be mid-syscall.

#### You do not need to wrap your sources

An application does **not** need a `StoppableSource`-style wrapper around every
source it builds. Three claims that used to justify one are all false today:

- *Source loops run on blocking threads.* They do not — `spawn_source_task` is
  a plain `tokio::spawn`. The only `spawn_blocking` in `src/pipeline/` joins RT
  threads.
- *The executor ignores downstream channel closure.* It does not — the source
  loop breaks when every downstream branch is gone, logging
  "downstream is gone after N buffers, stopping".
- *`abort()` cannot stop a live source.* It can, since #191: it raises the
  cooperative flag before aborting tasks, and the source loop checks it at the
  top of every iteration.

A wrapper is also a standing hazard: every method added to the `Source` trait
becomes a fresh silent-swallow bug in it unless the wrapper is updated too.

For a live graph, `ExecutorConfig::live_video()` is the matching preset — fully
async, `channel_capacity = 4` so the link queue is a latency floor rather than
a buffer, and shedding rather than failing when an arena runs dry.

Executor configuration and the async/RT scheduling model are covered in [scheduling.md](scheduling.md).

## Bus & messages

The bus is the GStreamer-style channel from elements to the application.

```rust
use parallax::pipeline::bus::MessageKind;

let mut bus = pipeline.take_bus().unwrap();

// Poll (non-blocking)
if let Some(msg) = bus.poll() {
    match msg.kind {
        MessageKind::Eos => println!("done"),
        MessageKind::Error { error, .. } => eprintln!("error: {error}"),
        MessageKind::Buffering { percent, .. } => println!("buffering {percent}%"),
        _ => {}
    }
}

// Await one message
let msg = bus.next().await;

// Wait for terminal condition
bus.wait_for_eos_or_error().await?;

// As a futures::Stream — works with select! and combinators
use futures::StreamExt;
let mut stream = bus.into_stream();
tokio::select! {
    Some(msg) = stream.next() => { /* ... */ }
    _ = tokio::signal::ctrl_c() => { /* shutdown */ }
}

// Broadcast to multiple consumers
let mut rx = bus.subscribe();
```

`MessageKind` variants: `StateChanged`, `Eos`, `Error`, `Warning`, `Info`, `Tag` (with `TagList`), `DurationChanged`, `StreamCollection`, `Chapters` (a file's chapter list, from the MP4 and Matroska demuxers), `Qos`, `LatencyChanged`, `Buffering` (percent + rates + `BufferingMode`), `AsyncStart`/`AsyncDone`, `ClockLost`/`NewClock`, `SeekDone`, and generic `Element`/`Application` structures.

Elements post via their `BusHandle` (`ctx.post_message(...)` in produce/consume contexts, or typed helpers `post_error`, `post_tags`, `post_buffering`, …). See `examples/51_bus_messages.rs`.

**Terminal messages.** A run posts exactly one — `Eos`, or `Error` with `msg.source` naming the element that failed — never both, and never twice however many elements a single failure takes down; that is what makes `bus.wait_for_eos_or_error()` terminate. An aborted run posts neither: there is no `Aborted` message, and an `Eos` would claim the stream ran out when the caller cut it off. Nor does a `start()` that fails, since no run began: its error is the return value, and a `start()` tried again finds no stale `Eos` on the bus. (A task it had already spawned may have run and failed before `start()` gave up; that task's own `Error` stands.)

`pipeline.run_with_bus(handler)` delivers messages to the handler *as they arrive*, not after the run; returning `false` cooperatively stops the pipeline, and an `Error` message stops it and becomes the call's error.

## In-band events

Distinct from bus messages, `Event`s travel *through* the pipeline with the data (`src/event/`):

- **Downstream**: `StreamStart`, `Segment`, `Tags`, `Eos`, `CapsChanged`, `Gap`
- **Upstream**: `Seek`, `Qos` (#184 — sink-originated quality feedback via `Sink::take_upstream_event`, routed hop-by-hop toward the sources and mirrored on the bus as `MessageKind::Qos`)
- **Bidirectional**: `FlushStart`, `FlushStop`, `Custom`

Serialized events share channels with buffers via `PipelineItem::{Buffer, Event}` so ordering is preserved; flush events also travel in-band; their immediacy comes from the flush epoch (a seek stamps all pre-seek buffers stale, and consumers shed them at receive speed). Elements handle them in `handle_downstream_event` / `handle_upstream_event` returning `EventResult::{Handled, NotHandled, Error}`.

`FlushStart` is where an element forgets what it holds from before a seek: buffers waiting to leave, a parser's half-read unit, a decoder's reference frames, an "already drained" latch. `flush()` is called only at the end of the stream, so an element that overrides only `flush()` would give up pre-seek data after the seek (#832).

## Seeking & position

```rust
let seekable = pipeline.query_seekable();
if seekable.seekable {
    pipeline.seek_bytes(1024)?;                       // byte seek
    pipeline.seek_time(ClockTime::from_secs(10))?;    // time seek

    if let Some(pos) = pipeline.query_position() {
        println!("{:?} @ {:?}", pos.format, pos.position);
    }
    let dur = pipeline.query_duration();
}
```

The graph-level `pipeline.seek_*` only reaches elements *before* `Executor::start` moves them into their tasks. To seek a **running** pipeline, use the handle — the seek is delivered to each source task, which repositions the source, bumps the pipeline-wide flush epoch (buffers are stamped with the epoch they were produced under, so consumers shed the queued pre-seek backlog at receive speed) and runs the flush sequence in-band (FlushStart → FlushStop → Segment, then `MessageKind::SeekDone` on the bus):

```rust
let handle = executor.start(&mut pipeline)?;
handle.seek_time(ClockTime::from_secs(30)).await;     // or seek_bytes / seek(SeekEvent)
// watch the bus for MessageKind::SeekDone
```

A source that cannot seek posts a bus `Warning` and keeps producing. Sources scheduled on RT threads have no control channel — runtime seek covers the async path only.

Seeks carry a seqnum, and `MessageKind::SeekDone` reports it back, so an application driving a transport should coalesce keypresses into one target, keep one seek in flight, and match its completion by seqnum — `parallax-player` does exactly that. Recomputing the target from `position()` between presses does not work: it still reports the old position until the seek's `Segment` lands.

The handle also pauses and resumes a running pipeline, and reports the stream position:

```rust
handle.pause();                    // freezes the pipeline clock + gates sources
assert!(handle.is_paused());
let pos = handle.position();       // where in the content the last-presented frame is
handle.resume();                   // gap-free: running time continues where it froze
```

Pause freezes the shared clock, so clock-paced sinks (e.g. `AutoVideoSink` with `sync`) stall mid-wait and resume without a burst of late frames; sources stop producing until resumed, those on an RT thread included, but for the one picture of a seek (below). Each sink tells its element `Event::Pause` and holds what reaches it until `Event::Resume` — a sink fed by an RT thread too, whose held buffers wait in the bridge in front of it, and a sink scheduled on an RT thread, whose input waits in its bridge or on the thread (#722); at the end of the stream, what is left for a held sink waits for the resume. What a held sink does drop is what a flushing seek is about to, and only once that flush is actually on its way: when an element upstream has answered the seek with a flush, what reaches the sink before the flush was sent ahead of it, so it is discarded at once rather than held. Until then nothing is dropped — an element waiting for room on a full link reads the seek while it waits, so the seek needs no room made for it — and a seek that brings no flush (refused, or passed on as one that does not) loses nothing but one picture: a sink that shows pictures gives up the one it is waiting to show, at that pause or the next, because it cannot tell that no flush is coming (#950). `pause()` and `resume()` both post `MessageKind::StateChanged` (`Running ↔ Idle`), and both may be called from several threads at once: each changes the gate, the clock and the message together, so they always agree. Once the run is winding down (`stop()`, an abort, a fatal error, an element asking to quit), `pause()` does nothing, and a held sink or source stops holding whether or not the pipeline is resumed. The wind-down also resumes a paused run, so the sinks pacing against the clock can drain their tail, and posts `Idle → Running` as `resume()` does: `stop()` has posted it by the time it returns, and a failure posts it on the bus before the `Error` (on the event channel the failing element's own `Error` comes first). `position()` re-anchors on a runtime seek and falls back to running time before the first frame is presented.

**A flushing seek while paused shows one picture** (#950), so an application can step through a film or scrub it without resuming. Each sink with a raw-video input is given the first picture of the new position, or the one asked for when the seek is `ACCURATE`, and everything holds again: the clock does not move, no sound is played, `position()` is the picture's place, and `resume()` goes on with the picture after it and with the sound from the seek's start, nothing lost and nothing twice. To make that picture the sources run while paused, for up to 30 s, and the element sees one buffer for each such seek between its `Event::Pause` and `Event::Resume`. Things to know:

- After such a seek the end of the stream waits for the resume, so a seek past the last picture leaves the run open and shows nothing new. Without one, a stream that ends while paused ends the run.
- Wait for the picture before sending the next seek of a held key, or each will discard the one before: `parallax-player` waits until `FrameMailbox::last_presented()` is of a newer generation.
- To name a picture by its time, aim a little ahead of it. A container may round timestamps, and an `ACCURATE` seek a hair late shows the picture after.
- A pipeline with elements on RT threads shows the picture at the resume, as does a sink whose link negotiated no format (an `AppSink` behind a source that declares none).
- A subtitle that belongs to the picture comes up at the resume.
- The picture comes only if its video is read before the sound for the new position fills the link to the sound sink; otherwise it comes at the resume. Give that link room (`link_pads_full`): `parallax-player` does.
- An `AppSink` with a full queue takes nothing until the application pulls, the seek's flush included. Go on pulling while paused, or build it with `drop_on_full`.
- A transport stream has no index. An `ACCURATE` seek in one lands within half a second of the place asked for, on either side, and the picture is the first one from there.
- The pictures of a film can end before its sound, or its sound before the pictures. In a graph whose source can seek, each sink stays until the others have ended too, so a seek back finds it (#953): an element can be given a flush after `Event::Eos`, and `FrameMailbox::end_reason()` goes back to `None`. A sink's `finish()`, which closes a file or a socket, comes when the last of them has ended; a branch that never ends holds it until `stop()`, and a sink behind a muxer, which leaves at its own end, does not wait. An `AppSink` or an `IpcSink` does not reopen: its reader has been told that the stream is over.

A cooperative `stop()` additionally **detaches** the clock: one provided by a device stops when the device does, which is correct during playback and a deadlock on the way down, so from that point it runs at wall rate (never backwards — the device still wins while it plays out) and every paced branch can drain its tail.

### A seek near the end

A seek travels up from the sinks; the end of the stream travels down from the sources. When the user seeks during the last moments of a stream — or opens a short clip and immediately seeks into it — the two pass each other: the source has already produced its end, and the end is on its way to the sink, when the seek reaches the source. The seek still lands (#391):

- **No task finishes at the end of the stream.** It passes the end on and keeps listening, until everything downstream of it has finished; the sinks finish first and the run winds down from there. A source that has reached its end still takes a flushing seek and starts again from where it landed; every task between passes the seek up and the flush back down.
- **A sink holds the end while a seek it sent may still come back.** It ends the run only once the flush has arrived — then it is not the end — or every path upstream has answered without one. Each task records what it did with each seek (forwarded it, handled it with a flush, or ended it there) in a ledger the sink reads, so it never waits on a guess. That includes seeks the sink never sent — a TS demuxer's refinement of an `ACCURATE` seek — and stops at a task that has finished, since nothing above it can come through. As a guard against a seek nobody ever answers, the hold gives up after 10 s with a warning.
- **Only a flushing seek restarts an ended stream.** Without a flush, the end already sent would stand in front of whatever came next; such a seek is refused with a warning.
- **Nothing is refused in silence.** A seek that a source declines, or that cannot reach a task that has finished (a muxer still finishes at its end), is named on the bus with its seqnum.

Muxer tasks and anything behind an RT bridge still finish at the end of the stream, as before.

### A/V synchronization

Running time is `clock.now() - base`, where `base` is a **shared, re-anchorable** origin (`pipeline::SyncBase`) rather than a value snapshotted at `start()`. It matters because a flushing seek restarts every segment at running time zero while a master clock provided by an audio device keeps counting upward: without a shared origin the two sinks each guess, and the guesses disagree by however differently the two branches happened to restart.

The sink whose element provides the selected clock is the **sync master** — an `AlsaSink`, whose device's progress *is* the timeline. On the first in-segment buffer of each flush generation it publishes `base = clock_when_that_sample_is_heard - segment.to_running_time(pts)`; other sinks read it and present at `running_time >= segment.to_running_time(pts)`. A pipeline with no clock provider has no master and the first sink to see data anchors it. A master that never turns up is waited out (`AutoVideoSink::with_anchor_grace`, 250 ms by default) so a stalled audio branch cannot freeze the picture.

A live source at its edge delivers each buffer about when it is due, so whatever the network delays is late and dropped. `ExecutorConfig::with_playout_delay(d)` holds a reserve (#347): the sink that is to fix the origin, the master or the first sink there, holds its first buffer for `d` before it does, at start-up and after every flushing seek, and the other sinks wait for it. What arrives meanwhile waits in the links and the source. Time spent paused does not count. The origin itself is not moved, so running time never sits before zero. An audio sink that neither provides the clock nor paces itself plays on arrival, and in a graph with a paced video sink it plays early by the delay. `AlsaSink` and `PipeWireSink` do both, so they hold it.

Three consequences worth knowing when writing a sink:

- The generation is the seek's epoch, carried in band by `FlushStopEvent::epoch`, so both branches derive it from the same event.
- Audio sinks clip to the segment (`pipeline::clip_to_segment`). A container seeks its non-reference tracks at-or-before the reference keyframe on purpose, so the first post-seek audio buffer routinely straddles `segment.start` and must be trimmed rather than played.
- **The pacing wait must be interruptible.** A sink inside it cannot reach its loop head, so the `FlushStart` behind its buffer cannot free it — and waiting out a superseded presentation time fills its link, backs the producer up and starves the branch driving the clock it is waiting on. `SyncBase::flush_epoch` rises the moment a flushing seek is dispatched; a wait that began earlier should drop its buffer — that goes for the pacing wait and for `AnchorGate::settle`'s wait for the master alike. A wait for a buffer taken after the dispatch goes on until a source has answered the seek with a flush, since it may yet be refused: ask `AnchorGate::superseded()` at every slice of the wait, which knows of both (#956). While paused no wait against the clock ends by itself: a sink that shows pictures takes its gate from `AnchorGate::for_pictures()`, and asks `AnchorGate::superseded()` in any wait of its own, so that a seek's flush reaches it and the seek's picture goes up (#950). `StallWatch` is the backstop for a clock that stopped for some other reason: present after `STALL_LIMIT`, unless `sync.is_paused()`.

Under the hood, a `SeekEvent` travels upstream to the source's `handle_upstream_event` (e.g. `FileSrc`). After a seek, a `SegmentEvent` establishes the timestamp mapping:

```rust
use parallax::event::SegmentEvent;

// seek to 10 s after 5 s already played:
let running = seg.to_running_time(ClockTime::from_secs(12)); // → 7 s
let stream  = seg.to_stream_time(ClockTime::from_secs(12));  // → 12 s
```

Build a custom `SeekEvent` (`SeekEvent::new_time`/`new_bytes`) and pass it to `PipelineHandle::seek` for non-default flags. See `examples/52_seeking.rs`.

### Snap direction

Container demuxers snap a time seek to a keyframe (`KEY_UNIT`). By default MP4 snaps *backward* to the GOP's keyframe and MKV *forward* to the next cue; `SNAP_BEFORE`/`SNAP_AFTER` pick the direction explicitly, and both bits together mean "nearest":

```rust
use parallax::event::{SeekEvent, SeekFlags};

let seek = SeekEvent::new_time(ClockTime::from_secs(30))
    .with_flags(SeekFlags::FLUSH | SeekFlags::KEY_UNIT | SeekFlags::SNAP_AFTER);
handle.seek(seek).await;
```

The synthesized `Segment` and `SeekDone` report the keyframe actually landed on. MKV resolves the direction at cue granularity and degrades to forward snapping on cue-less files; `ACCURATE` triggers iterative refinement in push-mode demuxers (#173): `TsDemuxElement` compares the first post-seek PTS with the target and, past a 500 ms threshold, forwards a corrected byte seek (same seqnum, next refinement round) up to 3 times before reporting the landing. For container demuxers, `ACCURATE` also changes what the synthesized `Segment` says: it starts at the **requested** time while data still starts at the snapped keyframe, and the decoders decode-but-drop the gap — the first frame you see is the one you asked for. `SeekDone` still reports the keyframe actually landed on.

### Trick play

The seek's `rate` shapes playback until the next handled seek: `rate > 1` puts the container demuxers into keyframe-only fast-forward (audio muted), `rate < 0` walks keyframes backward — MP4 exactly along its sync-sample table, MKV at cue granularity (cue-less files refuse; reverse also needs a stop or a known duration). PTS stay true in both modes; the post-seek `Segment` carries the rate, and a pacing sink maps them to forward running time.

To change speed *without* repositioning — no flush, no keyframe snap, works on live pipelines — use an instant rate change:

```rust
handle.set_rate(2.0).await;   // SeekFlags::INSTANT_RATE_CHANGE under the hood
```

It terminates at the sinks: each pacing sink applies the rate to its own mapping immediately and posts `SeekDone` (position `None`). Sign flips are rejected (reverse needs a real seek — the data order itself must change), and any later real seek's `Segment` re-establishes its own rate.

### Seeking a fed demuxer (`filesrc ! tsdemux`)

Nothing in `filesrc ! tsdemux ! …` can seek in time: `FileSrc` seeks in bytes, and the demuxer does not own the reader. It works anyway, because the demuxer **translates** the seek:

```rust
let q = pipeline.query_seekable();
assert_eq!(q.format, SegmentFormat::Time);   // not Bytes — see below
handle.seek_time(ClockTime::from_secs(30)).await;
```

An element answers an upstream event with `EventResult::Forward(event)` to send a *different* event on in its place, built with `SeekEvent::derive(format, position)` so the seqnum survives — that identity is what keeps the flush epoch idempotent and lets `SeekDone` correlate. The executor forwards the replacement without bumping the epoch; the source that ultimately handles the derived seek does that, exactly as for an untranslated one.

Because the demuxer declares the conversion through `seek_translations()`, `query_seekable()` reports **`Time`, replacing the source's `Bytes`** — GStreamer's discipline, where a demuxer refuses byte seekability downstream. The range does not survive the swap (a byte count is not a duration), so `stop` reopens to 0 unless the demuxer itself knows a duration. `seek_bytes()` still works: it reaches `FileSrc` honestly.

Two completions reach the bus for one user seek, sharing a seqnum: the source's, in `Bytes`, at the offset it reached; and the demuxer's, in `Time`, carrying the PTS of the first buffer that actually arrived. The second is the one an application wants — it is measured, not estimated.

`TsDemux` places the seek with a `TsByteIndex`: sparse `(time, offset)` anchors harvested from the PCR clock as data flows past, interpolated linearly. Exact for CBR, approximate for VBR or ad-spliced streams. Known limits:

- an index with fewer than two anchors (under ~200 ms of stream seen, or no usable PCR) **refuses** the seek rather than guessing. An application that read the head of the file to probe it can hand over the index it got that way, and a seek sent right after `start()` is then placed too: `TsDemuxElement::with_demux(TsDemux::new().with_index(probe.index().clone()))`. Feed the probe the end of the file too: the rate of the first pictures alone can place a seek far off. Use that only if the end is on the same clock as the head, which `TsByteIndex::anchors()` lets you judge: in a file of joined recordings it is not;
- a TS with head-only PSI is unseekable — a seek resets the parser, and a stream that never repeats its PAT/PMT never recovers (`TsMuxElement` repeats them ahead of every video keyframe; a stream written with bare `TsMux::write_pes` needs `psi_interval`);
- `duration()` stays `NONE` for a fed TS: the last PCR seen is a floor, not a total.

A file small enough to fit in the pipeline's links is read to the end before most seeks arrive; that is fine — see *A seek near the end* above.

## Pad probes

Intercept buffers and events at any pad for inspection, filtering, or dropping:

```rust
use parallax::pipeline::probe::{PadRef, ProbeData, ProbeReturn, ProbeType};

let probe_id = pipeline.add_probe(PadRef::src(src_node), ProbeType::BUFFER, move |data| {
    if let ProbeData::Buffer(buf) = data {
        // inspect buf ...
    }
    ProbeReturn::Ok      // pass through
    // ProbeReturn::Drop    — drop this buffer
    // ProbeReturn::Remove  — one-shot probe
    // ProbeReturn::Handled — consume (don't forward)
});
pipeline.remove_probe(probe_id);
```

`ProbeType` is a bitflag set: `BUFFER`, `EVENT_DOWN`, `EVENT_UP`, `EVENT_FLUSH`, `BLOCK`, `IDLE`. The executor invokes buffer probes before forwarding downstream.

Probes fire on **every** element's pads — a transform's `PadRef::sink(node)` (before the element sees the buffer) and `PadRef::src(node)` (after it produces one), as well as sources and sinks. See `examples/53_pad_probes.rs`.

Callbacks run inline on the data path, so keep them fast and non-blocking. A callback that **panics** is caught, logged at `error!`, and removed; the run carries on and still ends with `EndReason::Eos`. An observer does not get to end the run it is watching, and the other probes on the same pad keep working. The same holds for tracers.

## Tracers & debugging

```rust
use parallax::pipeline::tracer::{LatencyTracer, TracerRegistry};

let registry = TracerRegistry::new();
registry.add(Box::new(LatencyTracer::new()));
pipeline.set_tracer_registry(registry.clone());

// after the run:
for (name, report) in registry.reports() {
    println!("{name}:\n{report}");
}
```

Built-in tracers: `LatencyTracer` (per-element min/avg/max processing time), `FramerateTracer` (buffers/sec), `DropTracer` (buffers dropped on lossy links). They cover **every** element, transforms included — so an encoder's cost shows up in the latency report, which is usually the number you actually wanted. Environment activation:

```bash
PARALLAX_TRACERS="latency;framerate;drops" ./my_pipeline   # tracers
PARALLAX_DOT_DIR=/tmp/dots ./my_pipeline                   # DOT dumps on state changes
```

Also: `pipeline.to_dot()` / `to_dot_with_options(DotOptions::verbose())`, `to_json()`, `stats_snapshot()` (element/link counts and stats). See `examples/54_tracers.rs`.

## Flow control & backpressure

Live sources (cameras, screen, audio) produce at a fixed rate regardless of downstream speed. The flow-control primitives (`src/pipeline/flow.rs`) let downstream congestion reach the source.

### Link monitoring

In a task-per-element engine the link channel *is* the queue, so that is where occupancy is observable. `Pipeline::monitor_link` attaches watermarks to a link and returns a `FlowStateHandle` the executor drives at runtime — `Busy` when the channel fills past the high mark, back to `Ready` when it drains to the low mark (sampled after every send *and* every receive, so the signal releases even while a gated source is idle):

```rust
let link = pipeline.link_with(cam, enc, LinkPolicy::DropNewest)?;
let flow = pipeline.monitor_link(link)?;   // 80/20 of the link capacity
// or: pipeline.monitor_link_with(link, WaterMarks::new(24, 4))?
pipeline.get_element_mut::<V4l2Src>("cam").unwrap().set_flow_state(flow);
```

The source checks `should_produce()` before doing capture work and skips the frame while the link is backed up — cheaper than a lossy policy alone, which discards the frame only *after* it was captured and copied. RT/bridge boundary edges carry no channel and are not monitored.

- **`FlowSignal`**: `Ready` | `Busy`, polled by the source via `FlowStateHandle::should_produce()`
- **`WaterMarks`**: high/low occupancy thresholds (default 80%/20% of the link capacity)
- **`FlowStateHandle::backpressure_events()`**: how many times the signal went `Busy`. That is an upper bound on how often the link backed up: a side of the link that set `Busy` on a stale reading reads the link again and takes it back at once (#534), and that brief `Busy` still counts, because a gated source may have skipped a frame on it

All device sources (`ScreenCaptureSrc`, `V4l2Src`, `LibCameraSrc`, `PipeWireSrc`, `AlsaSrc`) accept `set_flow_state`. In custom sources, check `flow_state.should_produce()` in `produce()` and return `ProduceResult::WouldBlock` when skipping. See `examples/47_flow_control.rs`.

### Network buffering: Queue2

`Queue2` provides GStreamer-queue2-style buffering strategies:

| Mode | Backing | Use case |
|------|---------|----------|
| `Queue2::stream(max_bytes)` | in-memory ring | HTTP/network streaming |
| `Queue2::download(path, total_size)` | progressive file | download with seek |
| `Queue2::timeshift(path, max_bytes)` | circular file | DVR rewind of live streams |

```rust
let q = Queue2::stream(10 * 1024 * 1024).with_watermarks(10, 95); // low%, high%
```

Buffering progress is posted as `MessageKind::Buffering { percent, mode, .. }` bus messages with rate estimates. See `examples/55_queue2_buffering.rs`.

## Media type detection

```rust
use parallax::pipeline::typefind::{MediaType, TypeFindRegistry};

let registry = TypeFindRegistry::with_builtins();
let result = registry.detect(b"\x00\x00\x00\x20ftypisom").unwrap();
assert_eq!(result.media_type, MediaType::Mp4);

let mt = registry.detect_from_extension("mkv");            // fallback by extension
let r  = registry.detect_with_fallback(&data, Some("mp4")); // bytes first, then ext
```

Built-in detectors cover MP4, Matroska/WebM, MPEG-TS, FLV, AVI, WAV, Ogg, FLAC, MP3, H.264 Annex B, PNG, JPEG, and more; results carry a `TypeFindProbability`. See `examples/56_typefind.rs`.

## Muxing (N-to-1)

Muxer elements synchronize multiple input pads by PTS before emitting:

```rust
use parallax::element::muxer::{MuxerSyncConfig, PadInfo, StreamType, SyncMode};

let config = MuxerSyncConfig::new()
    .with_mode(SyncMode::Strict)   // Auto | Strict | Loose | Timed { interval_ms }
    .with_interval_ms(40);         // 25 fps output cadence
```

`SyncMode::Auto` resolves to Strict for non-live and Loose for live inputs. `TsMuxElement` builds on `MuxerSyncState`; e.g. an MPEG-TS mux with video + KLV data tracks:

```rust
use parallax::elements::mux::{TsMuxConfig, TsMuxElement, TsMuxStreamType, TsMuxTrack};

let config = TsMuxConfig::new()
    .add_track(TsMuxTrack::new(256, TsMuxStreamType::H264).video())
    .add_track(TsMuxTrack::new(257, TsMuxStreamType::Klv).private_data());
let mux = pipeline.add_muxer("tsmux", TsMuxElement::new(config)?);

// Each input goes to the pad of the track it carries. The names are the
// muxer's own (`Muxer::pad_name`): video_0, audio_0, data_0, …
pipeline.link_pads(encoder, "src", mux, "video_0")?;
pipeline.link_pads(klv_src, "src", mux, "data_0")?;
```

Plain `pipeline.link(src, mux)` works too: those links take the pads no link named, in the order the links were made. A pad name the muxer does not declare is refused by `link_pads`, with the pads it does have; more plain links than pads is refused at `start()`. A muxer hears about each input's end as it happens (`Muxer::input_ended`), so one that waits on a required pad releases its other inputs when that pad ends rather than when the run does.
