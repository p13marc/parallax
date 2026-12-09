// What the viewer knows about its streams that is not a picture: which keys
// were asked for, what to call them, and whether each one is still alive.
//
// No DOM and no zenoh in here, for the reason `gate.js` has none: this is
// logic with cases, and `smoke.mjs` runs it under Node.

/** More tiles than this is a wall of decoders, not a viewer. */
export const MAX_STREAMS = 16;

/**
 * The keys in what a person typed, or what a URL carried: separated by
 * whitespace or commas, each one once, in the order given.
 *
 * @param {string | string[]} text
 * @returns {string[]}
 */
export function parseKeys(text) {
  const parts = (Array.isArray(text) ? text : [text]).flatMap((t) => t.split(/[\s,]+/));
  const keys = [...new Set(parts.filter((k) => k.length > 0))];
  if (keys.length > MAX_STREAMS) {
    throw new Error(`${keys.length} streams asked for; this viewer shows at most ${MAX_STREAMS}`);
  }
  return keys;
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
