// The module as JavaScript sees it: `cargo test -p parallax-web` proves the
// logic on the host, this proves the *bindings* — names, optional values,
// thrown errors — against the same fixtures. Run by `just check-web`:
//
//   node parallax-web/smoke.mjs <dir with the nodejs-target glue>

import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const fixtures = join(here, "..", "tests", "fixtures");
const pkg = resolve(process.argv[2] ?? join(here, "pkg-node"));
const px = createRequire(import.meta.url)(join(pkg, "parallax_web.js"));

// --- keys -----------------------------------------------------------------
const key = px.parseMediaKey("site/v1/cam-a/@media/gw/front/video/h264/720p");
assert.equal(key.codec, "h264");
assert.equal(key.tier, "720p");
assert.equal(key.preview, false);
assert.equal(px.parseMediaKey("not/a/media/key").codec, undefined);

// --- FrameMeta: the corpus both parallax and zensight are held to ----------
const corpus = join(fixtures, "framemeta");
const vectors = readdirSync(corpus).filter((f) => f.endsWith(".cbor"));
assert.ok(vectors.length >= 2, "expected a corpus");
for (const name of vectors) {
  const info = px.decodeFrameMeta(readFileSync(join(corpus, name)));
  assert.ok(info, `${name} did not decode`);
  assert.equal(typeof info.keyframe, "boolean");
  assert.equal(typeof info.sequence, "number");
  if (name.startsWith("minimal")) {
    assert.equal(info.timestampUs, undefined, "absent on the wire is undefined here");
    assert.equal(info.durationUs, undefined);
  } else {
    assert.equal(typeof info.timestampUs, "number");
    assert.equal(typeof info.decodeTimestampUs, "number");
  }
}
assert.equal(px.decodeFrameMeta(new Uint8Array([1, 2, 3])), undefined);

// --- the bitstream ----------------------------------------------------------
const h264 = readFileSync(join(fixtures, "tiny_64x64.h264"));
const codec = px.codecString("h264", h264);
assert.match(codec, /^avc1\.[0-9a-f]{6}$/);
assert.equal(px.isKeyframe("h264", h264), true);

const delta = new Uint8Array([0, 0, 0, 1, 0x41, 0x9a, 0x00]);
assert.equal(px.codecString("h264", delta), undefined, "no SPS: not yet");
assert.equal(px.isKeyframe("h264", delta), false);
assert.equal(px.isKeyframe("av1", new Uint8Array([0xff])), undefined, "not OBUs");

// A profile no browser decodes is thrown, in words.
const high444 = new Uint8Array([0, 0, 0, 1, 0x67, 244, 0x00, 0x1f]);
assert.throws(() => px.codecString("h264", high444), /profile_idc 244/);
assert.throws(() => px.codecString("jpeg", delta), /image/);

// The other codecs on the plane, each from a real stream's first two frames.
const codecFixture = (name) => readFileSync(join(fixtures, "codec", name));
for (const [name, key, deltaFile, want] of [
  ["h265", "hevc_key.h265", "hevc_delta.h265", "hev1.1.6.L60.B0"],
  ["vp9", "vp9_key.bin", "vp9_delta.bin", "vp09.00.10.08"],
  ["av1", "av1_8_key.bin", "av1_8_delta.bin", "av01.0.00M.08"],
  ["av1", "av1_10_key.bin", "av1_10_delta.bin", "av01.0.00M.10"],
]) {
  assert.equal(px.codecString(name, codecFixture(key)), want);
  assert.equal(px.codecString(name, codecFixture(deltaFile)), undefined);
  assert.equal(px.isKeyframe(name, codecFixture(key)), true);
  assert.equal(px.isKeyframe(name, codecFixture(deltaFile)), false);
}
assert.equal(px.codecString("vp8", delta), "vp8");

// --- geometry ---------------------------------------------------------------
assert.deepEqual([...px.letterbox(1920, 1080, 1000, 1000)], [0, 219, 1000, 562]);
assert.deepEqual([...px.letterbox(0, 0, 640, 480)], [0, 0, 640, 480]);

// --- the viewer's gate, driven the way a lossy live stream drives it ----------
const { AccessUnitGate } = await import("./viewer/gate.js");
const KEY = "site/v1/cam-a/@media/gw/front/video/h264/720p";
// FrameMeta as the wire has it: a CBOR map, hand-assembled so this file needs
// no encoder. {keyframe: bool, sequence: n, width: 64, height: 64}, n < 24.
const text = (s) => [0x60 + s.length, ...Buffer.from(s)];
const frameMeta = (keyframe, sequence) =>
  new Uint8Array([
    0xa4,
    ...text("keyframe"), keyframe ? 0xf5 : 0xf4,
    ...text("sequence"), sequence,
    ...text("width"), 0x18, 64,
    ...text("height"), 0x18, 64,
  ]);
assert.equal(px.decodeFrameMeta(frameMeta(true, 3)).sequence, 3, "the hand-built vector is a FrameMeta");

const gate = new AccessUnitGate(px, KEY);
// Joining mid-GOP: nothing passes until a keyframe does.
assert.equal(gate.push(delta, frameMeta(false, 0)).pass, false);
const first = gate.push(h264, frameMeta(true, 1));
assert.equal(first.pass, true);
assert.equal(first.configure, codec, "the first keyframe configures the decoder");
assert.deepEqual([first.width, first.height], [64, 64]);
const second = gate.push(delta, frameMeta(false, 2));
assert.equal(second.pass, true);
assert.equal(second.configure, undefined, "a delta frame never reconfigures");
// A gap: sequence 3 never arrived. Hold until the next keyframe.
assert.equal(gate.push(delta, frameMeta(false, 4)).pass, false);
assert.equal(gate.push(delta, frameMeta(false, 5)).pass, false);
const rejoin = gate.push(h264, frameMeta(true, 6));
assert.equal(rejoin.pass, true);
assert.equal(rejoin.configure, undefined, "same stream, same codec string: no reconfigure");
assert.equal(gate.stats.gaps, 1);
assert.equal(gate.stats.heldForKeyframe, 3);

// Shedding a backlog holds for a keyframe without forgetting the stream.
gate.hold();
assert.equal(gate.push(delta, frameMeta(false, 7)).pass, false);
const resumed = gate.push(h264, frameMeta(true, 8));
assert.equal(resumed.pass, true);
assert.equal(resumed.configure, undefined, "held, not reset: the decoder is still configured");
// After a reset (a decoder error) the next keyframe configures again.
gate.reset();
assert.equal(gate.push(delta, frameMeta(false, 9)).pass, false);
assert.equal(gate.push(h264, frameMeta(true, 10)).configure, codec);

// No FrameMeta at all (a foreign publisher): the bytes are asked instead.
const bare = new AccessUnitGate(px, KEY);
assert.equal(bare.push(delta, undefined).pass, false);
assert.equal(bare.push(h264, undefined).keyframe, true);
// A flagged keyframe that carries no parameter sets cannot start a decoder.
const promised = new AccessUnitGate(px, KEY);
assert.equal(promised.push(delta, frameMeta(true, 0)).pass, false);
// A preview key is whole pictures: no gate, no codec string.
const preview = new AccessUnitGate(px, "site/v1/cam-a/@media/gw/front/preview/jpeg");
assert.equal(preview.push(new Uint8Array([0xff, 0xd8]), undefined).pass, true);
assert.throws(() => new AccessUnitGate(px, "not/a/media/key"), /not an @media key/);

// --- which streams, what to call them, and whether each is alive --------------
const klvBytesForFree = readFileSync(join(fixtures, "klv", "st0601.klv"));
const { MAX_STREAMS, MetadataTrack, Serial, StreamHealth, klvLines, parseTiles, tileLabel } =
  await import("./viewer/streams.js");

const keysOf = (text) => parseTiles(text).map((tile) => tile.key);
assert.deepEqual(keysOf("  a/b , c/d\n a/b\tc/e "), ["a/b", "c/d", "c/e"]);
assert.deepEqual(keysOf(["a/b c/d", "c/d"]), ["a/b", "c/d"]);
assert.deepEqual(parseTiles(" ,\n"), []);
assert.throws(
  () => parseTiles(Array.from({ length: MAX_STREAMS + 1 }, (_, i) => `k/${i}`).join(" ")),
  /at most/,
);
// A picture, and the key that says where it was taken from.
assert.deepEqual(parseTiles("a/b#a/klv c/d"), [{ key: "a/b", metadata: "a/klv" }, { key: "c/d" }]);
// One picture, one tile: the same thing twice is once, two different things
// over one picture is a mistake.
assert.deepEqual(parseTiles("a/b#a/klv a/b#a/klv"), [{ key: "a/b", metadata: "a/klv" }]);
for (const twice of ["a/b a/b#a/klv", "a/b#x a/b#y"]) {
  assert.throws(() => parseTiles(twice), /asked for twice/, twice);
}
// A field of a kind nobody wrote lines for is counted, not thrown.
const odd = new MetadataTrack({ decodeKlv: () => ({ checksumOk: true, sensorLatitude: "north", sensorLongitude: 1 }) });
odd.push(new Uint8Array([1]), 0);
assert.deepEqual(odd.stats, { packets: 1, shown: 0, damaged: 0, unread: 1 });
// What the decoder returns is wasm memory: given back once a packet, however
// the packet turned out.
let freed = 0;
const counted = (fields) => ({ ...fields, free: () => (freed += 1) });
const outcomes = [
  counted({ checksumOk: true, platformHeading: 90 }), // shown
  counted({ checksumOk: false }), // damaged
  counted({ checksumOk: true }), // nothing to show
  counted({ checksumOk: true, sensorLatitude: "north", sensorLongitude: 1 }), // lines throw
];
const frees = new MetadataTrack({ decodeKlv: () => outcomes.shift() });
for (let i = 0; i < 4; i++) frees.push(new Uint8Array([1]), i);
assert.equal(freed, 4);
assert.deepEqual(frees.stats, { packets: 4, shown: 1, damaged: 1, unread: 2 });
// And the real module's object has a `free` to call.
assert.equal(typeof px.decodeKlv(klvBytesForFree).free, "function");
for (const wrong of ["a/b#", "#a/klv", "a/b#c#d", "a/b#a/b"]) {
  assert.throws(() => parseTiles(wrong), /is not <picture key>/, wrong);
}

const door = "site/v1/hall/@media/gateway/door/video/h264/low";
const doorHigh = "site/v1/hall/@media/gateway/door/video/h264/high";
const yard = "site/v1/hall/@media/gateway/yard/preview/jpeg";
assert.equal(tileLabel(door, [door, yard]), "gateway/door");
assert.equal(tileLabel(yard, [door, yard]), "gateway/yard");
// The same stream twice is told apart by its tier.
assert.equal(tileLabel(door, [door, doorHigh]), "gateway/door (low)");
assert.equal(tileLabel(doorHigh, [door, doorHigh]), "gateway/door (high)");
// Not an @media key: the key itself, rather than a guess.
assert.equal(tileLabel("some/other/key"), "some/other/key");
// Also when it happens to hold a word a media key ends its stream name with.
assert.equal(tileLabel("cam/video/raw"), "cam/video/raw");
assert.equal(tileLabel("cam/video/raw", ["cam/video/raw", "cam/preview/jpeg"]), "cam/video/raw");

// One queue for a tile's two subscriptions: what is asked second runs second,
// however long the first takes, and a task that throws does not stop the rest.
{
  const serial = new Serial();
  const ran = [];
  const failures = [];
  serial.run(async () => {
    await new Promise((done) => setTimeout(done, 20));
    ran.push("slow sample");
  });
  serial.run(() => ran.push("reset"));
  serial.run(
    () => {
      throw new Error("bad sample");
    },
    (e) => failures.push(e.message),
  );
  // Nor does a handler that itself throws.
  const quiet = console.error;
  console.error = () => {};
  serial.run(
    () => {
      throw new Error("bad sample");
    },
    () => {
      throw new Error("bad handler");
    },
  );
  serial.run(() => ran.push("next sample"));
  await new Promise((done) => serial.run(done));
  console.error = quiet;
  assert.deepEqual(ran, ["slow sample", "reset", "next sample"]);
  assert.deepEqual(failures, ["bad sample"]);
}

const health = new StreamHealth({ stallAfterMs: 3000 });
assert.equal(health.state(0), "waiting");
assert.equal(health.describe(0), "no publisher yet");
health.publisher(true);
assert.equal(health.describe(0), "waiting for the first picture");
health.sample(1000);
assert.equal(health.state(1500), "live");
assert.equal(health.state(4000), "live"); // exactly the limit is not past it
assert.equal(health.state(4001), "stalled");
assert.equal(health.describe(7000), "stalled — nothing for 6 s");
health.sample(7100);
assert.equal(health.state(7200), "live");
// The token goes: gone at once, not after the stall time.
health.publisher(false);
assert.equal(health.state(7300), "gone");
assert.equal(health.losses, 1);
health.publisher(false); // said twice is lost once
assert.equal(health.losses, 1);
// A sample is believed over the token: the publisher is back.
health.sample(9000);
assert.equal(health.state(9100), "live");
health.publisher(true);
assert.equal(health.state(9200), "live");
// A router that carries no liveliness: samples and silence still tell.
const untold = new StreamHealth({ stallAfterMs: 1000 });
untold.sample(0);
assert.equal(untold.state(500), "live");
assert.equal(untold.state(1500), "stalled");

// --- KLV: sensor metadata beside the picture (MISB ST 0601) -------------------
const klvBytes = readFileSync(join(fixtures, "klv", "st0601.klv"));
const klv = px.decodeKlv(klvBytes);
assert.equal(klv.isSt0601, true);
assert.equal(klv.checksumOk, true);
assert.equal(klv.length, klvBytes.length);
assert.equal(klv.timestampUs, 1_700_000_000_123_456);
assert.equal(klv.missionId, "OVERWATCH");
assert.equal(klv.platformDesignation, "MQ-9");
assert.ok(Math.abs(klv.sensorLatitude - 37.235) < 1e-6);
assert.ok(Math.abs(klv.sensorLongitude + 115.8111) < 1e-6);
assert.ok(Math.abs(klv.sensorAltitude - 1500) < 0.2);
assert.ok(Math.abs(klv.platformRoll - 12.5) < 0.01);
assert.equal(klv.version, 17);
const damagedKlv = Uint8Array.from(klvBytes);
damagedKlv[damagedKlv.length - 5] ^= 1;
assert.equal(px.decodeKlv(damagedKlv).checksumOk, false, "damage is reported, not thrown");
assert.throws(() => px.decodeKlv(new Uint8Array([1, 2, 3])), /16-byte key/);

// What the viewer puts over a picture, from the same packet.
const lines = klvLines(klv);
assert.equal(lines[0], "MQ-9 · OVERWATCH");
assert.equal(lines[1], "sensor 37.23500°, -115.81110° · 1500 m");
assert.match(lines[2], /roll 12\.5°/);
assert.equal(lines.at(-1), "2023-11-14 22:13:20.123Z");
// Only what a packet states: one that states nothing is no lines.
assert.deepEqual(klvLines({}), []);
assert.deepEqual(klvLines({ platformHeading: 90 }), ["heading 90.0°"]);
// A time no calendar has — a damaged packet's — is left out, not thrown.
assert.deepEqual(klvLines({ platformHeading: 90, timestampUs: 1.8e19 }), ["heading 90.0°"]);
assert.deepEqual(klvLines({ timestampUs: 1.8e19 }), []);
const refused = new MetadataTrack(px);
refused.failed = "the subscription was refused";
assert.deepEqual(refused.lines(0), ["no metadata: the subscription was refused"]);

const track = new MetadataTrack(px, { stallAfterMs: 1000 });
assert.deepEqual(track.lines(0), [], "nothing arrived: nothing over the picture");
assert.equal(track.marksCentre(0), false);
track.push(klvBytes, 100);
assert.deepEqual(track.lines(200), lines);
// The packet names what the sensor looks at — the picture's centre — so the
// centre is marked while the packet is fresh, and not after.
assert.equal(typeof klv.frameCenterLatitude, "number", "the fixture names a frame centre");
assert.equal(typeof klv.frameCenterLongitude, "number");
assert.equal(track.marksCentre(200), true);
assert.equal(track.marksCentre(5100), false);
// Damage, and bytes that are no packet, are counted and change nothing shown.
track.push(damagedKlv, 300);
track.push(new Uint8Array([1, 2, 3]), 300);
// An empty sample is a publisher's goodbye, not a packet.
track.push(new Uint8Array(0), 300);
assert.deepEqual(track.stats, { packets: 3, shown: 1, damaged: 1, unread: 1 });
assert.deepEqual(track.lines(400), lines);
// Old metadata is shown as old, not as where the camera is.
assert.equal(track.lines(5100).at(-1), "metadata 5 s old");
assert.deepEqual(track.lines(5100).slice(0, -1), lines);

// --- WebGPU: the shader and its block come from the core ----------------------
for (const external of [false, true]) {
  const wgsl = px.tileShader(external);
  assert.match(wgsl, external ? /var picture: texture_external;/ : /var picture: texture_2d<f32>;/);
  assert.match(wgsl, /@vertex\s+fn vs\(/);
  assert.match(wgsl, /@fragment\s+fn fs\(/);
}
assert.deepEqual([...px.tileParams(0, 16, 64, 32, 64, 64, 0.5, 0.5)], [0, 16, 64, 32, 64, 64, 0.5, 0.5]);
assert.ok(px.tileParams(0, 0, 1, 1, 1, 1, -1, -1)[6] < 0, "no reticle is a negative x");

// --- MPEG-TS: a stream that arrives in a container ---------------------------
const ts = readFileSync(join(fixtures, "tiny_h264_aac.ts"));
const demux = new px.TsDemuxer();
const units = [];
for (let at = 0; at < ts.length; at += 1000) {
  units.push(...demux.push(ts.subarray(at, at + 1000)));
}
units.push(...demux.flush());
const pictures = units.filter((u) => u.video);
assert.equal(pictures.length, 20);
assert.equal(units.length - pictures.length, 88);
assert.equal(pictures[0].codec, "h264");
assert.equal(pictures[0].keyframe, true);
assert.equal(typeof pictures[0].timestampUs, "number");
assert.ok(pictures[0].data instanceof Uint8Array);
// What it hands out is what the bitstream functions read.
assert.match(px.codecString("h264", pictures[0].data), /^avc1\./);
assert.equal(units.find((u) => !u.video).codec, "aac");

// --- fragmented MP4 (CMAF): an init segment, then fragments ------------------
const cmaf = join(fixtures, "fmp4", "h264");
const fmp4 = new px.FMp4Demuxer();
const samples = [];
for (const name of ["init.mp4", "seg0.m4s", "seg1.m4s"]) {
  samples.push(...fmp4.push(readFileSync(join(cmaf, name))));
}
const frames = samples.filter((s) => s.video);
assert.ok(frames.length > 0 && samples.length > frames.length, "both tracks");
assert.equal(frames[0].codec, "h264");
assert.equal(frames[0].keyframe, true);
assert.equal(typeof frames[0].durationUs, "number");
assert.match(px.codecString("h264", frames[0].data), /^avc1\./);
assert.equal(samples.find((s) => !s.video).codec, "aac");

console.log(
  `parallax-web: ok (${vectors.length} FrameMeta vectors, codec ${codec}, ` +
    `${units.length} TS access units, ${samples.length} fMP4 samples)`,
);
