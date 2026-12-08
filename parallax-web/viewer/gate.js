// What to do with each `@media` sample, decided without touching a decoder.
//
// A decoder fed a mid-GOP access unit produces nothing and complains for a
// whole GOP, so a viewer owes it the same discipline `ZenohSrc` keeps on the
// native side: start on a keyframe, and after a gap in the sequence numbers
// (the plane is best-effort and drop-on-congestion, so gaps are normal) hold
// everything until the next one.
//
// No DOM and no WebCodecs in here, on purpose: this is the part that can be
// wrong in interesting ways, and `smoke.mjs` runs it under Node.

export class AccessUnitGate {
  /**
   * @param px    the parallax-web module (`parseMediaKey`, `decodeFrameMeta`, …)
   * @param key   the exact `@media` key expression subscribed to
   */
  constructor(px, key) {
    this.px = px;
    this.key = px.parseMediaKey(key);
    if (!this.key.codec) {
      throw new Error(`"${key}" is not an @media key: no video/<codec>/<tier> or preview/<format>`);
    }
    this.codec = this.key.codec;
    this.reset();
    this.stats = { samples: 0, passed: 0, heldForKeyframe: 0, gaps: 0 };
  }

  /** Forget the stream position: the next sample passed will be a keyframe. */
  reset() {
    this.started = false;
    this.lastSequence = undefined;
    this.codecString = undefined;
  }

  /**
   * Stop passing samples until the next keyframe, for a stream that did not
   * change: a viewer shedding a backlog. Unlike {@link reset} the codec string
   * is kept, so that keyframe does not reconfigure a decoder that is fine.
   */
  hold() {
    this.started = false;
  }

  /**
   * @param {Uint8Array} payload      one whole access unit
   * @param {Uint8Array=} attachment  the sample's CBOR `FrameMeta`, if any
   * @returns {{pass: false, reason: string} |
   *           {pass: true, keyframe: boolean, timestampUs?: number, durationUs?: number,
   *            width: number, height: number, configure?: string}}
   *   `configure` is set on the sample a decoder must be (re)configured
   *   before: the stream's first keyframe, and any later one whose codec
   *   string changed.
   */
  push(payload, attachment) {
    this.stats.samples += 1;
    const meta = attachment ? this.px.decodeFrameMeta(attachment) : undefined;

    if (meta && this.lastSequence !== undefined && meta.sequence !== this.lastSequence + 1) {
      // Lost, reordered or a publisher that restarted: whichever it was, the
      // decoder's reference pictures are no longer the encoder's.
      this.stats.gaps += 1;
      this.started = false;
    }
    if (meta) this.lastSequence = meta.sequence;

    // The publisher's flag is a byte-level promise; without a FrameMeta the
    // bytes themselves are asked. A preview key is whole pictures throughout.
    const keyframe =
      this.key.preview || (meta ? meta.keyframe : this.px.isKeyframe(this.codec, payload) === true);

    if (!this.started && !keyframe) {
      this.stats.heldForKeyframe += 1;
      return { pass: false, reason: "waiting for a keyframe" };
    }

    let configure;
    if (keyframe && !this.key.preview) {
      // Throws for a stream no browser decodes — the caller should say so
      // and stop, not retry on every keyframe.
      const codecString = this.px.codecString(this.codec, payload);
      if (codecString === undefined && this.codecString === undefined) {
        // A keyframe with no parameter sets cannot start a decoder.
        this.stats.heldForKeyframe += 1;
        return { pass: false, reason: "keyframe carries no parameter sets" };
      }
      if (codecString !== undefined && codecString !== this.codecString) {
        this.codecString = codecString;
        configure = codecString;
      }
    }

    this.started = true;
    this.stats.passed += 1;
    return {
      pass: true,
      keyframe,
      timestampUs: meta?.timestampUs,
      durationUs: meta?.durationUs,
      width: meta?.width ?? 0,
      height: meta?.height ?? 0,
      configure,
    };
  }
}
