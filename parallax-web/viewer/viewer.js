// A live viewer for one parallax `@media` stream.
//
//   zenoh-ts ──▶ AccessUnitGate ──▶ WebCodecs VideoDecoder ──▶ canvas
//
// Live only: there is no seek, no pause and no sound — the plane carries
// pictures, and nothing travels upstream across a machine boundary. The
// newest decoded frame is drawn on the next animation frame and older ones
// are dropped: a viewer that queues is a viewer that falls behind.

import { Config, Session } from "@eclipse-zenoh/zenoh-ts";
import init, * as px from "./pkg/parallax_web.js";
import { AccessUnitGate } from "./gate.js";

// A decoder this far behind is not going to catch up by decoding.
const MAX_DECODE_QUEUE = 8;
const CONNECT_TIMEOUT_MS = 5000;

const $ = (id) => document.getElementById(id);
const canvas = $("screen");
const ctx = canvas.getContext("2d");

let session, subscriber, decoder, gate;
let pending; // the newest VideoFrame or ImageBitmap not yet drawn
let shown = 0;

function status(text) {
  $("status").textContent = text;
}

function close(picture) {
  picture?.close?.();
}

function draw() {
  if (pending) {
    const picture = pending;
    pending = undefined;
    const w = picture.displayWidth ?? picture.width;
    const h = picture.displayHeight ?? picture.height;
    const dpr = window.devicePixelRatio || 1;
    const cw = Math.round(canvas.clientWidth * dpr);
    const ch = Math.round(canvas.clientHeight * dpr);
    if (canvas.width !== cw || canvas.height !== ch) {
      canvas.width = cw;
      canvas.height = ch;
    }
    const [x, y, dw, dh] = px.letterbox(w, h, cw, ch);
    ctx.fillStyle = "black";
    ctx.fillRect(0, 0, cw, ch);
    ctx.drawImage(picture, x, y, dw, dh);
    close(picture);
    shown += 1;
  }
  requestAnimationFrame(draw);
}

function present(picture) {
  close(pending); // superseded before it was ever drawn
  pending = picture;
}

function newDecoder() {
  return new VideoDecoder({
    output: present,
    error: (e) => {
      // The decoder is closed after an error; start again at a keyframe.
      status(`decoder: ${e.message}`);
      decoder = undefined;
      gate?.reset();
    },
  });
}

async function onSample(sample) {
  const payload = sample.payload().toBytes();
  const attachment = sample.attachment()?.toBytes();

  let verdict;
  try {
    verdict = gate.push(payload, attachment);
  } catch (e) {
    // A stream no browser can decode. Retrying will not change the answer.
    status(String(e.message ?? e));
    await stop();
    return;
  }
  if (!verdict.pass) return;

  if (gate.key.preview) {
    present(await createImageBitmap(new Blob([payload], { type: "image/jpeg" })));
    return;
  }

  if (verdict.configure) {
    const config = { codec: verdict.configure, optimizeForLatency: true };
    const { supported } = await VideoDecoder.isConfigSupported(config);
    if (!supported) {
      status(`this browser cannot decode ${verdict.configure}`);
      await stop();
      return;
    }
    if (!decoder || decoder.state === "closed") decoder = newDecoder();
    // No `description`: the samples are Annex-B with parameter sets in band.
    decoder.configure(config);
  }
  if (!decoder) return;

  if (decoder.decodeQueueSize > MAX_DECODE_QUEUE && !verdict.keyframe) {
    // Shed to the next keyframe rather than play the backlog out late.
    gate.hold();
    return;
  }

  decoder.decode(
    new EncodedVideoChunk({
      type: verdict.keyframe ? "key" : "delta",
      // A stream without timestamps still needs increasing ones.
      timestamp: verdict.timestampUs ?? performance.now() * 1000,
      duration: verdict.durationUs,
      data: payload,
    }),
  );
}

async function stop() {
  await subscriber?.undeclare().catch(() => {});
  await session?.close().catch(() => {});
  if (decoder && decoder.state !== "closed") decoder.close();
  // The frame waiting for the next repaint belongs to the stream that just
  // ended. The gate stays: a sample already in the chain still asks it, and
  // `start` replaces it.
  close(pending);
  subscriber = session = decoder = pending = undefined;
  $("go").textContent = "Watch";
}

async function start() {
  const key = $("key").value.trim();
  gate = new AccessUnitGate(px, key); // throws on a key that names no codec
  if (!gate.key.preview && !("VideoDecoder" in window)) {
    throw new Error("this browser has no WebCodecs VideoDecoder");
  }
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
  // Exact keys only: a wildcard would interleave every tier on one decoder.
  // One sample at a time, in arrival order: `onSample` awaits (the support
  // probe, a JPEG decode), and a delta frame overtaking the keyframe that
  // configures the decoder would be decoded by a decoder that is not one yet.
  let inOrder = Promise.resolve();
  const handler = (sample) => {
    inOrder = inOrder.then(() => onSample(sample)).catch((e) => status(String(e.message ?? e)));
  };
  subscriber = await session.declareSubscriber(key, { handler });
  $("go").textContent = "Stop";
  status(`subscribed (${gate.codec})`);
}

$("form").addEventListener("submit", async (event) => {
  event.preventDefault();
  try {
    if (session) await stop();
    else await start();
  } catch (e) {
    status(String(e.message ?? e));
    await stop();
  }
});

setInterval(() => {
  if (!session || !gate) return;
  const s = gate.stats;
  $("stats").textContent =
    `${shown} shown · ${s.samples} received · ${s.heldForKeyframe} held for a keyframe · ${s.gaps} gaps`;
}, 500);

// The bundle lives in `dist/`, the module `just build-web` generated in `pkg/`.
await init({ module_or_path: new URL("../pkg/parallax_web_bg.wasm", import.meta.url) });
requestAnimationFrame(draw);
status("ready");
