// A live viewer for parallax `@media` streams: one tile per key.
//
//   zenoh-ts ──▶ AccessUnitGate ──▶ WebCodecs VideoDecoder ──▶ canvas
//   zenoh-ts ──▶ MetadataTrack (KLV, on a second key) ──▶ lines over it
//
// Live only: there is no seek, no pause and no sound — the plane carries
// pictures, and nothing travels upstream across a machine boundary. Each
// tile draws its newest decoded frame on the next animation frame and drops
// older ones: a viewer that queues is a viewer that falls behind.
//
// The tiles share one session and nothing else. A stream that cannot be
// decoded, stalls, or loses its publisher says so under its own tile and
// leaves the others alone.

import { Config, SampleKind, Session } from "@eclipse-zenoh/zenoh-ts";
import init, * as px from "./pkg/parallax_web.js";
import { AccessUnitGate } from "./gate.js";
import { MetadataTrack, Serial, StreamHealth, parseTiles, tileLabel } from "./streams.js";

// A decoder this far behind is not going to catch up by decoding.
const MAX_DECODE_QUEUE = 8;
const CONNECT_TIMEOUT_MS = 5000;

const $ = (id) => document.getElementById(id);

let session;
let tiles = [];

function status(text) {
  $("status").textContent = text;
}

function close(picture) {
  picture?.close?.();
}

class Tile {
  /** @param spec  `{key, metadata?}`: the picture's key, and the key its
   *               metadata is published on, if it has any */
  constructor(spec, label) {
    const { key } = spec;
    this.key = key;
    this.metadataKey = spec.metadata;
    this.metadata = spec.metadata ? new MetadataTrack(px) : undefined;
    this.gate = new AccessUnitGate(px, key); // throws on a key that names no codec
    if (!this.gate.key.preview && !("VideoDecoder" in window)) {
      throw new Error("this browser has no WebCodecs VideoDecoder");
    }
    this.health = new StreamHealth();
    this.shown = 0;
    this.pending = undefined; // the newest VideoFrame or ImageBitmap not yet drawn
    this.decoder = undefined;
    this.failed = undefined; // why this tile gave up, if it did
    this.closed = false;
    this.subscriptions = [];

    this.figure = document.createElement("figure");
    this.figure.title = spec.metadata ? `${key}\nmetadata: ${spec.metadata}` : key;
    this.canvas = document.createElement("canvas");
    // The metadata's lines, over the picture's top left corner.
    this.overlay = document.createElement("pre");
    this.ctx = this.canvas.getContext("2d");
    this.caption = document.createElement("figcaption");
    this.name = document.createElement("b");
    this.name.textContent = label;
    this.state = document.createElement("span");
    this.counts = document.createElement("small");
    this.caption.append(this.name, this.state, this.counts);
    this.figure.append(this.canvas, this.overlay, this.caption);
  }

  async open(session) {
    // Exact keys only: a wildcard would interleave every tier on one decoder.
    // One sample at a time, in arrival order: `onSample` awaits (the support
    // probe, a JPEG decode), and a delta frame overtaking the keyframe that
    // configures the decoder would be decoded by a decoder that is not one yet.
    const inOrder = new Serial();
    const handler = (sample) => inOrder.run(() => this.onSample(sample), (e) => this.fail(e));
    this.keep(await session.declareSubscriber(this.key, { handler }));

    // What is said about the picture arrives on a key of its own, from a
    // publisher of its own: nothing about it can stop the picture, and it is
    // read as it comes — the newest packet is the one that is true.
    if (this.metadataKey) {
      try {
        this.keep(
          await session.declareSubscriber(this.metadataKey, {
            handler: (sample) => {
              if (this.closed) return;
              this.metadata.push(sample.payload().toBytes(), performance.now());
            },
          }),
        );
      } catch (e) {
        console.warn(`${this.metadataKey}: no metadata subscription`, e);
        this.metadata.failed = "the subscription was refused";
      }
    }

    // The publisher's token, on the key it publishes to. `history` so that a
    // publisher already there is heard of; a router that does not carry
    // liveliness leaves the tile on samples and silence alone.
    try {
      this.keep(
        await session.liveliness().declareSubscriber(this.key, {
          history: true,
          handler: (sample) => {
            if (this.closed) return;
            const alive = sample.kind() === SampleKind.PUT;
            // Whoever publishes next starts a new stream: new sequence
            // numbers, and a decoder state nobody on the far side has. In
            // line behind the samples that arrived before the withdrawal:
            // done at once, one of those still waiting its turn — a keyframe
            // of the publisher that left — would open the gate again after
            // it. (The network may still bring a withdrawal after the next
            // publisher's first keyframe; that costs the wait for one more.)
            // The tile's health goes the same way, or one of those samples
            // would call a stream live again after it was called gone.
            inOrder.run(() => {
              this.health.publisher(alive);
              if (!alive) this.gate.reset();
            });
          },
        }),
      );
    } catch (e) {
      console.warn(`${this.key}: no liveliness subscription`, e);
    }
  }

  /** A subscription to undeclare with the tile — now, if the tile closed
   * (a first sample can fail it) while the subscription was being declared. */
  keep(subscription) {
    if (this.closed) subscription.undeclare().catch(() => {});
    else this.subscriptions.push(subscription);
  }

  present(picture) {
    close(this.pending); // superseded before it was ever drawn
    this.pending = picture;
  }

  /** This tile is finished; the others are not. */
  fail(error) {
    this.failed = String(error?.message ?? error);
    this.close();
  }

  async onSample(sample) {
    if (this.failed || this.closed) return;
    this.health.sample(performance.now());
    const payload = sample.payload().toBytes();
    const attachment = sample.attachment()?.toBytes();

    // Throws for a stream no browser can decode; retrying will not change
    // the answer, so the caller ends the tile.
    const verdict = this.gate.push(payload, attachment);
    if (!verdict.pass) return;

    if (this.gate.key.preview) {
      const picture = await createImageBitmap(new Blob([payload], { type: "image/jpeg" }));
      // The tile may have been closed while that was decoding.
      if (this.closed) picture.close();
      else this.present(picture);
      return;
    }

    if (verdict.configure) {
      const config = { codec: verdict.configure, optimizeForLatency: true };
      const { supported } = await VideoDecoder.isConfigSupported(config);
      // Closed while the browser was being asked: a decoder built now would
      // have nobody to close it.
      if (this.closed) return;
      if (!supported) throw new Error(`this browser cannot decode ${verdict.configure}`);
      if (!this.decoder || this.decoder.state === "closed") {
        this.decoder = new VideoDecoder({
          output: (frame) => this.present(frame),
          error: (e) => {
            // The decoder is closed after an error; start again at a keyframe.
            console.warn(`${this.key}: decoder: ${e.message}`);
            this.decoder = undefined;
            this.gate.reset();
          },
        });
      }
      // No `description`: the samples are Annex-B with parameter sets in band.
      this.decoder.configure(config);
    }
    if (!this.decoder) return;

    if (this.decoder.decodeQueueSize > MAX_DECODE_QUEUE && !verdict.keyframe) {
      // Shed to the next keyframe rather than play the backlog out late.
      this.gate.hold();
      return;
    }

    this.decoder.decode(
      new EncodedVideoChunk({
        type: verdict.keyframe ? "key" : "delta",
        // A stream without timestamps still needs increasing ones.
        timestamp: verdict.timestampUs ?? performance.now() * 1000,
        duration: verdict.durationUs,
        data: payload,
      }),
    );
  }

  draw() {
    if (!this.pending) return;
    const picture = this.pending;
    this.pending = undefined;
    const w = picture.displayWidth ?? picture.width;
    const h = picture.displayHeight ?? picture.height;
    const dpr = window.devicePixelRatio || 1;
    const cw = Math.round(this.canvas.clientWidth * dpr);
    const ch = Math.round(this.canvas.clientHeight * dpr);
    if (this.canvas.width !== cw || this.canvas.height !== ch) {
      this.canvas.width = cw;
      this.canvas.height = ch;
    }
    const [x, y, dw, dh] = px.letterbox(w, h, cw, ch);
    this.ctx.fillStyle = "black";
    this.ctx.fillRect(0, 0, cw, ch);
    this.ctx.drawImage(picture, x, y, dw, dh);
    close(picture);
    this.shown += 1;
  }

  /** The words under the picture. */
  report(now) {
    const state = this.failed ? "failed" : this.health.state(now);
    this.figure.dataset.state = state;
    this.state.textContent = this.failed ?? this.health.describe(now);
    const s = this.gate.stats;
    const m = this.metadata?.stats;
    this.counts.textContent =
      `${this.shown} shown · ${s.samples} received · ${s.heldForKeyframe} held · ${s.gaps} gaps` +
      (m ? ` · ${m.shown} metadata` + (m.damaged + m.unread > 0 ? ` (${m.damaged + m.unread} unreadable)` : "") : "");
    // A tile that is over says nothing about where its camera is now.
    this.overlay.textContent = this.metadata && !this.failed ? this.metadata.lines(now).join("\n") : "";
  }

  close() {
    // A sample already in the chain must not start a decoder behind us.
    this.closed = true;
    for (const s of this.subscriptions) s.undeclare().catch(() => {});
    this.subscriptions = [];
    if (this.decoder && this.decoder.state !== "closed") this.decoder.close();
    this.decoder = undefined;
    // The frame waiting for the next repaint belongs to a stream that ended.
    close(this.pending);
    this.pending = undefined;
  }
}

async function stop() {
  for (const tile of tiles) tile.close();
  tiles = [];
  $("wall").replaceChildren();
  await session?.close().catch(() => {});
  session = undefined;
  $("go").textContent = "Watch";
}

async function start() {
  const specs = parseTiles($("key").value);
  if (specs.length === 0) throw new Error("no key given");
  const keys = specs.map((spec) => spec.key);
  // Before any connection: a key that names no codec is a typing mistake.
  const wall = specs.map((spec) => new Tile(spec, tileLabel(spec.key, keys)));

  status("connecting…");
  // `Session.open` waits for a router for as long as it takes; a person
  // looking at a black rectangle should be told after a few seconds.
  const router = $("router").value.trim();
  const opening = Session.open(new Config(router));
  const late = new Promise((_, reject) =>
    setTimeout(() => reject(new Error(`no answer from ${router} — is zenohd running with the remote-api plugin?`)), CONNECT_TIMEOUT_MS),
  );
  try {
    session = await Promise.race([opening, late]);
  } catch (e) {
    // If it does connect after all, do not leave the session open behind us.
    opening.then((s) => s.close()).catch(() => {});
    throw e;
  }

  tiles = wall;
  const columns = Math.ceil(Math.sqrt(tiles.length));
  $("wall").style.gridTemplateColumns = `repeat(${columns}, 1fr)`;
  $("wall").replaceChildren(...tiles.map((t) => t.figure));
  await Promise.all(tiles.map((t) => t.open(session).catch((e) => t.fail(e))));
  $("go").textContent = "Stop";
  status(tiles.length === 1 ? `subscribed (${tiles[0].gate.codec})` : `subscribed to ${tiles.length} streams`);
}

async function toggle() {
  try {
    if (session) await stop();
    else await start();
  } catch (e) {
    status(String(e.message ?? e));
    await stop();
  }
}

$("form").addEventListener("submit", (event) => {
  event.preventDefault();
  toggle();
});

function frame() {
  for (const tile of tiles) tile.draw();
  requestAnimationFrame(frame);
}

setInterval(() => {
  const now = performance.now();
  for (const tile of tiles) tile.report(now);
  // For a harness, and for a person with the console open.
  window.parallaxViewer = tiles.map((t) => ({
    key: t.key,
    state: t.figure.dataset.state,
    shown: t.shown,
    ...t.gate.stats,
    metadata: t.metadata?.stats,
  }));
}, 500);

// The bundle lives in `dist/`, the module `just build-web` generated in `pkg/`.
await init({ module_or_path: new URL("../pkg/parallax_web_bg.wasm", import.meta.url) });
requestAnimationFrame(frame);
status("ready");

// `?router=ws://…&key=…&key=…` fills the form in and starts: a link to a wall.
const query = new URLSearchParams(location.search);
if (query.has("router")) $("router").value = query.get("router");
if (query.has("key")) {
  $("key").value = query.getAll("key").join(" ");
  toggle();
}
