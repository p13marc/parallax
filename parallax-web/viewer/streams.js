// What the viewer knows about its streams that is not a picture: which keys
// were asked for, what to call them, and whether each one is still alive.
//
// No DOM and no zenoh in here, for the reason `gate.js` has none: this is
// logic with cases, and `smoke.mjs` runs it under Node.

/** More tiles than this is a wall of decoders, not a viewer. */
export const MAX_STREAMS = 16;

/**
 * The tiles in what a person typed, or what a URL carried: separated by
 * whitespace or commas, each one once, in the order given. A picture is on
 * the wall once: its key given twice with two different things to show
 * over it is a mistake, and is refused rather than decoded twice.
 *
 * A tile is a picture's key, and may name a second key that carries the
 * metadata to show over it — `<picture key>#<metadata key>`. `#` because a
 * zenoh key expression cannot hold one, so it cannot be part of either.
 * The `@media` plane carries pictures and nothing else, so no rule could
 * derive the second key from the first: it is given.
 *
 * @param {string | string[]} text
 * @returns {{key: string, metadata?: string}[]}
 */
export function parseTiles(text) {
  const parts = (Array.isArray(text) ? text : [text]).flatMap((t) => t.split(/[\s,]+/));
  const specs = [...new Set(parts.filter((s) => s.length > 0))];
  if (specs.length > MAX_STREAMS) {
    throw new Error(`${specs.length} streams asked for; this viewer shows at most ${MAX_STREAMS}`);
  }
  const seen = new Set();
  return specs.map((spec) => {
    const [key, metadata, ...more] = spec.split("#");
    // A picture's own key as its metadata is a typing mistake: every
    // picture would be read as a packet that cannot be.
    if (more.length > 0 || key.length === 0 || metadata === "" || metadata === key) {
      throw new Error(`"${spec}" is not <picture key> or <picture key>#<metadata key>`);
    }
    if (seen.has(key)) throw new Error(`${key} is asked for twice, and not with the same metadata key both times`);
    seen.add(key);
    return metadata === undefined ? { key } : { key, metadata };
  });
}

/**
 * A short name for a tile: what sits between `@media/` and the `video/` or
 * `preview/` that ends the stream's own part of the key — `gateway/door` for
 * `site/v1/hall/@media/gateway/door/video/h264/low` — and the tier, when the
 * same stream is on screen more than once.
 *
 * @param {string} key
 * @param {string[]=} others  every key on screen, to tell twins apart
 */
export function tileLabel(key, others = []) {
  const stream = (k) => {
    const chunks = k.split("/");
    const from = chunks.indexOf("@media") + 1;
    // Not a media key: there is no stream name in it to pick out.
    if (from === 0) return k;
    const to = chunks.findIndex((c, i) => i >= from && (c === "video" || c === "preview"));
    return to > from ? chunks.slice(from, to).join("/") : k;
  };
  const name = stream(key);
  const twins = others.filter((k) => k !== key && stream(k) === name);
  return twins.length > 0 && name !== key ? `${name} (${key.split("/").pop()})` : name;
}

/**
 * One thing at a time, in the order asked.
 *
 * A tile hears of its stream on two subscriptions — samples, and the
 * publisher's token — and handling a sample awaits (a support probe, a JPEG
 * decode). Without one queue for both, a withdrawal is acted on ahead of
 * samples that arrived before it and are still waiting their turn.
 */
export class Serial {
  #tail = Promise.resolve();

  /** Run `task` after everything asked before it; `failed` hears what it throws. */
  run(task, failed = () => {}) {
    this.#tail = this.#tail.then(task).catch((error) => {
      // What `failed` throws stops here too: left in the chain, it would be
      // the answer to everything asked afterwards.
      try {
        failed(error);
      } catch (e) {
        console.error(e);
      }
    });
  }
}

/** A stream with nothing arriving for this long is called stalled. */
export const STALL_AFTER_MS = 3000;

/**
 * Whether a stream is alive, from the two things a viewer can see: samples
 * arriving, and the publisher's liveliness token (a parallax `ZenohSink`
 * declares one on the key it publishes to, and zenoh withdraws it when the
 * publisher's session goes away, however it went).
 *
 *   waiting  no sample yet
 *   live     samples are arriving
 *   stalled  the publisher is there, or cannot be told, and has gone quiet
 *   gone     the publisher's token was withdrawn and nothing has come since
 *
 * Neither signal is enough alone. A token says nothing about a publisher
 * that is alive and stuck; silence says nothing about why. And a sample is
 * always believed over the token: one that arrives after the token went is
 * a publisher that came back before its new token was heard of.
 */
export class StreamHealth {
  constructor({ stallAfterMs = STALL_AFTER_MS } = {}) {
    this.stallAfterMs = stallAfterMs;
    this.lastSample = undefined;
    /** `undefined` until the first liveliness sample: nobody has said. */
    this.publisherAlive = undefined;
    this.losses = 0;
  }

  /** A sample arrived, at `now` (ms, any monotonic clock). */
  sample(now) {
    this.lastSample = now;
    if (this.publisherAlive === false) this.publisherAlive = undefined;
  }

  /** The publisher's token appeared (`true`) or was withdrawn (`false`). */
  publisher(alive) {
    if (!alive && this.publisherAlive !== false) this.losses += 1;
    this.publisherAlive = alive;
  }

  /** @returns {"waiting" | "live" | "stalled" | "gone"} */
  state(now) {
    if (this.publisherAlive === false) return "gone";
    if (this.lastSample === undefined) return "waiting";
    return now - this.lastSample > this.stallAfterMs ? "stalled" : "live";
  }

  /** The state in words, for under a tile. */
  describe(now) {
    switch (this.state(now)) {
      case "gone":
        return "publisher gone";
      case "waiting":
        return this.publisherAlive ? "waiting for the first picture" : "no publisher yet";
      case "stalled":
        return `stalled — nothing for ${Math.round((now - this.lastSample) / 1000)} s`;
      default:
        return "live";
    }
  }
}

/**
 * What a KLV packet says, as lines to put over a picture: what is flying,
 * where the sensor is and which way it points, what it is looking at, and
 * when. Only what the packet states — a line with nothing to say is left
 * out, and a packet that states none of it is no lines.
 *
 * @param info  what `decodeKlv` returned (MISB ST 0601)
 * @returns {string[]}
 */
export function klvLines(info) {
  const has = (v) => v !== undefined && v !== null;
  const degrees = (v, digits = 1) => `${v.toFixed(digits)}°`;
  const position = (lat, lon) => `${lat.toFixed(5)}°, ${lon.toFixed(5)}°`;
  const lines = [];

  const who = [info.platformDesignation, info.missionId].filter((s) => has(s) && s !== "");
  if (who.length > 0) lines.push(who.join(" · "));

  if (has(info.sensorLatitude) && has(info.sensorLongitude)) {
    const altitude = has(info.sensorAltitude) ? ` · ${Math.round(info.sensorAltitude)} m` : "";
    lines.push(`sensor ${position(info.sensorLatitude, info.sensorLongitude)}${altitude}`);
  }

  const attitude = [
    ["heading", info.platformHeading],
    ["pitch", info.platformPitch],
    ["roll", info.platformRoll],
  ].filter(([, v]) => has(v));
  if (attitude.length > 0) lines.push(attitude.map(([name, v]) => `${name} ${degrees(v)}`).join("  "));

  if (has(info.frameCenterLatitude) && has(info.frameCenterLongitude)) {
    const range = has(info.slantRange) ? ` · ${(info.slantRange / 1000).toFixed(1)} km away` : "";
    lines.push(`looking at ${position(info.frameCenterLatitude, info.frameCenterLongitude)}${range}`);
  }

  if (has(info.timestampUs)) {
    // The field is 64 bits of microseconds and the packet's checksum is a
    // 16-bit sum: a time no calendar has is a damaged packet's, and
    // `toISOString` throws on one.
    const when = new Date(info.timestampUs / 1000);
    if (Number.isFinite(when.getTime())) lines.push(when.toISOString().replace("T", " "));
  }
  return lines;
}

/**
 * The metadata beside one picture: the newest packet that could be read,
 * and a count of what arrived.
 *
 * A packet whose checksum does not match is counted and not shown — a
 * position that may be wrong is worse over a picture than an old one — and
 * so is a sample that is not a KLV packet at all. An empty sample is how a
 * parallax publisher says goodbye; it is neither.
 */
export class MetadataTrack {
  /** @param px  the parallax-web module (`decodeKlv`) */
  constructor(px, { stallAfterMs = STALL_AFTER_MS } = {}) {
    this.px = px;
    this.stallAfterMs = stallAfterMs;
    this.stats = { packets: 0, shown: 0, damaged: 0, unread: 0 };
    this.current = [];
    this.at = undefined;
    /** Why there will be no metadata, when the subscription was refused. */
    this.failed = undefined;
    /** Whether the newest packet says what the middle of the picture is. */
    this.centred = false;
  }

  /** A sample arrived on the metadata key, at `now` (ms, any monotonic clock). */
  push(payload, now) {
    if (payload.length === 0) return;
    this.stats.packets += 1;
    let info;
    try {
      info = this.px.decodeKlv(payload);
    } catch {
      this.stats.unread += 1;
      return;
    }
    let lines;
    // Read here, with the lines: the packet is given back below.
    let centred = false;
    try {
      if (info.checksumOk === false) {
        this.stats.damaged += 1;
        return;
      }
      lines = klvLines(info);
      centred = info.frameCenterLatitude !== undefined && info.frameCenterLongitude !== undefined;
    } catch {
      // A field of a kind the lines were not written for: not shown, and
      // not an error in whoever delivered the sample.
      lines = [];
    } finally {
      // What `decodeKlv` returns lives in the wasm module's memory, which
      // no garbage collector reaches: at a packet a frame, not giving it
      // back is a page that grows for as long as it is open.
      info.free?.();
    }
    // A packet of some other standard, or one that states none of this.
    if (lines.length === 0) {
      this.stats.unread += 1;
      return;
    }
    this.stats.shown += 1;
    this.current = lines;
    this.at = now;
    this.centred = centred;
  }

  /** Whether to mark the middle of the picture at `now`: the newest packet
   * names the place the sensor is looking at — which is the picture's
   * centre — and is not old. */
  marksCentre(now) {
    return this.centred && this.at !== undefined && now - this.at <= this.stallAfterMs;
  }

  /** What to put over the picture at `now`: the lines, and how old they are
   * when that is old enough to matter. */
  lines(now) {
    // Refused is not the same as not yet arrived, and should not look it.
    if (this.failed !== undefined) return [`no metadata: ${this.failed}`];
    if (this.at === undefined) return [];
    const age = now - this.at;
    if (age <= this.stallAfterMs) return this.current;
    return [...this.current, `metadata ${Math.round(age / 1000)} s old`];
  }
}
