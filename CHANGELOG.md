# Changelog

Notable changes to `parallax-pipeline`. Format loosely follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions are
[semver](https://semver.org/), with the pre-1.0 caveat that breaking changes
ride minor bumps.

Earlier releases predate this file — their notes live in the `Bump to X.Y.Z`
commit messages and the Forgejo releases.

## [Unreleased]

### Added

- **Breaking:** `RtConfig::tail` sets how long `PipelineHandle::wait` gives an
  RT thread for what the ended tasks left it: five seconds by default, as
  before. A `RtConfig` written out in full needs the field, or
  `..Default::default()` (#797).
- `VideoConvert::converts(input, output)` (`parallax-pipeline-media`) says
  whether there is code to convert one pixel format to another (#943).
- `TsDemux::with_index` starts a demuxer with the `TsByteIndex` another one
  built from the same bytes, so that it can place a seek before it has been
  fed. `TsByteIndex::anchors` shows the times and offsets in it (#947).

### Changed

- **Breaking:** `Source::preferred_buffer_size` and
  `AsyncSource::preferred_buffer_size` are gone, with every implementation and
  `AsyncUdpSrc`'s method of the same name. They were documented as a hint for
  the executor's pools, and nothing read them. Delete the override; a source
  gets its memory from `add_source_with_arena`, `add_source_with_pool` or an
  arena of its own (#849).
- **Breaking:** a sink on an RT thread is told `Event::Eos` or `Event::Error`
  before its `finish`, as a sink in a task is. An abort has no event, and a
  sink that failed or asked to quit itself gets none (#796).
- **Breaking:** `AudioConvertElement::new()`, and `audioconvert` without `to`
  in a pipeline string, keep the input's sample format instead of converting
  it to F32. Ask for F32 with `with_output_format` or `to=f32`.
  `keep_input_format()` is gone: it is what `new()` does (#810).
- An `AudioConvertElement` forwards a buffer with nothing to change instead of
  copying it (#810).
- **Breaking:** `AudioResampleElement` and `AudioConvertElement` have no
  default input channel count; they took a buffer that states no format for
  stereo. Such a buffer, in an element not told a count (`with_channels`,
  `channels`), is now an error, for `audioconvert` only when it has channels
  to mix (#812).
- **Breaking:** `VideoConvert::new` refuses a pair of pixel formats it has no
  code for, such as RGB24 to YUYV. It was built, and `convert` failed (#943).
- **Breaking:** a seek no longer calls an element's `flush()`, and nothing in
  the compiler says so. An element of yours that buffers data and overrides
  only `flush` gives up what it held from before the seek after it. Drop it in
  `handle_downstream_event` on `Event::FlushStart`, together with any "already
  drained" latch; `flush()` is for the end of the stream alone. This holds for
  `Transform`, `AsyncTransform` and `Demuxer`. The executor used to call
  `flush()` at every flushing seek and throw the answer away, so a seek first
  finished the work it was about to discard (#832).
- **Breaking:** `VideoEncoder::reset` has no default. It must drop every frame
  and packet the encoder holds and leave it taking frames again; an encoder
  that holds nothing has an empty body (#832).
- `AudioResampleElement` and `AudioConform` have no `flush` of their own: it
  only reset the resampler, which `Event::FlushStart` does now (#832).
- **Breaking:** every sink of a graph with a seekable source stays until the
  last one has reached its end, not only the sinks of raw video: a sound,
  subtitle or encoded-stream sink can be given a flush and more buffers after
  `Event::Eos`. Its `finish()`, which closes a file or sends a WebSocket's
  Close, now comes when the last sink has ended and not at its own end, and a
  branch that never ends holds it until `stop()`. A sink behind a muxer still
  ends with it. A sink that lets something go at its own end does it at
  `Event::Eos` (#953).
- **Breaking:** the plugin ABI is 25 (`PARALLAX_ABI_VERSION`). `SyncBase`
  gained two fields, and a plugin reads the `Arc<SyncBase>` that `set_clock`
  hands it. Rebuild your plugins (#956).
- **Breaking:** `MkvDemux::video_only()` is `drop_audio()`, the name
  `Mp4DemuxSource` uses, and it keeps a subtitle track that was chosen
  (#945).

### Fixed

- An abort that lands while an RT thread is at the end of its stream ends it
  there: the thread went on delivering and flushing, and could hold `abort()`
  up for two seconds for each full bridge, waiting for room nobody was left to
  make (#795).
- A sink behind an RT thread is no longer told `Event::Eos` and `finish(Eos)`
  when the run is aborted while it is inside `consume`: a muxer there could
  complete a file that was cut short (#795).
- **Breaking:** a source that declares several channel counts, in a list or a
  range, may send any of them, so a sink that takes only some conflicts with
  it: `prepare()` plans an `audioconvert` when every count can be mixed, and
  fails otherwise. A source of 1 or 6 channels was linked directly to a mono
  sink. An `audioresample` inserted after such a source no longer reads a
  buffer that states no format as the count listed first (#812).
- **Breaking:** a link whose pixel formats `videoconvert` has no code between
  (P010, RGB24 or I420 into a sink that takes only YUYV) fails `prepare()`,
  not its first frame, and a sink that takes several formats is given one the
  source converts to (#943).
- The lockfile takes `zbus` 6.12.0, which fixes RUSTSEC-2026-0740 and
  RUSTSEC-2026-0752: a local program could make the player's D-Bus service use
  up memory, lose its connection or stop answering. An application that uses
  `screen-capture` gets the fix with `cargo update -p zbus`.
- A seek while an MP4 is being written with `Mp4MuxTransform` no longer costs
  the file. The seek finished it and threw it away, and the end of the stream
  gave nothing. The file now holds what follows the last seek. Once it has
  gone out at the end of the stream, a seek back makes no second file: the
  frames that follow are dropped with a warning (#832).
- `HwDecoderElement` resets its decoder at a seek, and after a seek back from
  the end of the stream the next end is drained too (#832).
- `V4l2M2mH264Encoder::reset` drops the frames the driver still holds (#832).
- `HwDecoderElement` gives every frame its decoder still holds at the end of
  the stream. It gave the first and lost the others (#832).
- `VpxDecoder` describes each picture by the packet it came from. A packet
  that shows nothing (a VP8 alt-ref) left its own description behind, so every
  later picture carried the time of an earlier packet, after a seek too
  (#832).
- A seek back while the pictures still play, after the sound or the subtitles
  have ended, has its sound and subtitles again: their sink had left the run
  at its own end (#953).
- `PipeWireSink` lets its clock go at the end of its stream, as `AlsaSink`
  does, and `AlsaSink` starts a device that a short clip left unstarted
  there. Both waited for `finish()` (#953).
- A seek while playing lands as soon as the source has answered it. A video
  sink could hold an old picture, and then the next ones, until their own time
  first, for up to a second each, with the flush queued behind them. A refused
  seek still costs no more than the picture in hand (#956).
- `MkvDemux::with_subtitle_track` after the audio was dropped brought the
  default soundtrack back, on a pad nobody had linked. The player, with no
  sound to play and a subtitle track on, counted every audio packet of a
  Matroska file as dropped (#945).
- **Player**: a Windows-1252 (Latin-1) `.srt` file that holds `é`, a
  non-breaking space and `»` in a row keeps its accents. Those three bytes are
  also one valid UTF-8 character, and a single one made the whole file be read
  as damaged UTF-8. Now a file is read as UTF-8 when it has more whole
  multi-byte sequences than broken ones (#957).
- **Player**: a subtitle file dropped, or a track or sound output changed,
  while the film is still being reopened after the change before it no longer
  sends the film back to its beginning. While the film is first opening, it no
  longer does away with the offer to resume (#947).
- **Player**: a `.ts` file resumes where it was left, and comes back to its
  place after a change of track. The seek is sent as soon as the film opens,
  and was often refused because nothing of the file had been read yet (#947).
- `FileSrc` answers a seek that comes before its first read by opening the
  file. It was an error (#947).

## [0.19.0] — 2026-12-28

The player shows the right picture when you seek or step while paused, plays
a video's original sound when you understand its language, and has YouTube
subtitles and chapter titles. The library has a batch of fixes to seeking,
muxing, negotiation and stopping.

These changes can break an application built on 0.18.0:

- `Caps::video_raw` takes the framerate as a fourth argument.
- `PipelineHandle::bus_handle()` returns `&BusHandle`, not an `Option`.
- `LossInfo` has a new field, `jitter`, and is `#[non_exhaustive]`.
- `MkvDemux::video_track()` and `audio_track()` return the track routed by
  default, not the first in the file.
- A property on a plugin's element in a pipeline string is an error.
- `UnixSink`'s write timeout is the time the peer took nothing, and a stall is
  an `Error::Io`.
- A `tcpsrc` in a pipeline string is a `TcpSrc`, not an `AsyncTcpSrc`:
  `get_element` finds it only as that.
- `Mp4FileSink::extract_sps_pps`, `Mp4FileSink::annex_b_to_avcc`,
  `UdpSrc::set_nonblocking` and `RtpSrc::set_nonblocking` are gone.
- A sink of raw video may be given a flush and more buffers after
  `Event::Eos`, and one buffer while paused after a seek.

The plugin ABI stays 24, and `parallax-pipeline-macros` stays 0.3.0.

### Added

- **Player**: a YouTube video's subtitles, uploaded or auto-generated, are in
  the ⚙ menu and on `j`, the languages you understand first (#930).
- **Player**: chapters say what they are. The one playing is named beside the
  time, the one under the pointer over the seek bar (a stream's too, which had
  no label there at all), and ⚙ → Chapters lists them to go to one (#935).
- **Player**: a subtitles button on the bar, where there are any: off, and on
  again to the same ones (#933).
- `annexb::NalCodec::nal_is_entry_point` says whether one H.264 or H.265 NAL
  unit is a place a decoder can start, for streams that are not Annex B
  (#820).
- Every public stats struct has a `Default`, so a test outside the crate can
  build one: 29 of these `#[non_exhaustive]` structs had none (`RtReport`
  keeps `detached()`) (#894).
- `tcpsink` in a pipeline string takes `listen` (bind and accept one client)
  and `timeout-ms` (end the run when the peer takes nothing for that long), as
  `unixsink` does (#829).
- `tcpsrc` in a pipeline string takes `listen` and `timeout-ms` (end the run
  when the peer sends nothing for that long) (#830).
- **Breaking**: `LossInfo` has `jitter`, the stream's interarrival jitter in
  RTP timestamp units, as an RTCP receiver report carries it, and is
  `#[non_exhaustive]` (#822).
- **Player**: opening an address says so ("opening youtube.com/…") while it is
  resolved, once that has taken 400 ms; the start page used to sit there for
  seconds as if nothing had been clicked (#939).
- **Player**: Ctrl+V opens the address or the file on the clipboard, which is
  read on that key only. The start page has an Open Location… button (#940).
- **Player**: `0` to `9` go to 0 % to 90 % of the film (#940).
- **Player**: Enter answers the resume prompt with Resume; Space still starts
  again, and the two tiles name their keys (#940).
- `AnchorGate::for_pictures()` and `AnchorGate::superseded()`, for a sink that
  shows pictures: with them its waits do not hold back the picture of a seek
  that lands while paused (#950).

### Changed

- **Player**: a dubbed YouTube video plays its original sound when you
  understand the language it was made in, whichever of yours that is; it used
  to play the first of yours it was dubbed in. Say which you understand under
  ⚙ → Audio → Languages I Understand… (remembered), or with `--audio-lang`
  for one run (#929).
- **Player**: the ⚙ menu is a short list with a page behind each entry, in
  place of one long scrolling list. A page of many languages opens on the
  original and the ones you understand, and the audio outputs without each
  card's speaker layouts; the rest is a row away. → and ← go in and out of a
  page (#933).
- **Player**: `--video-track`, `--audio-track` and `--subtitle-track` with an
  id the file does not have warn and play the default, instead of failing
  (#937).
- **Breaking**: `MkvDemux::video_track()` and `audio_track()` return the track
  that is routed by default (the enabled one the file flags as default, else
  the first enabled, else the first), not the first in the file, and
  `MkvDemux::new` routes that one without `with_tracks` too (#937).
- **Breaking**: `Caps::video_raw` (`parallax-pipeline-core`) takes the
  framerate as a fourth argument. It filled in 30 fps without saying so, so
  caps built with it met no stream at another rate (#806).
- **Breaking**: `PipelineHandle::bus_handle()` returns `&BusHandle`, not an
  `Option` that was never `None` (#792).
- **Breaking**: a property on a plugin's element in a pipeline string is an
  error, as an unknown one is on a built-in. It used to be dropped without a
  word; a plugin's elements take no properties, only `name=` (#857).
- **Plugins**: the guide says a plugin must be built with the host's cargo
  features and resolved dependencies too, not only its toolchain and parallax
  version, and that the loader cannot detect a mismatch (#858).
- **Player**: where a film was left is kept for the last 200 things opened,
  not the last 10, so a day of channels and clips no longer forgets it. More
  viewing history therefore stays on disk, in
  `$XDG_STATE_HOME/parallax-player/recent`; the start page still lists five
  (#938).
- **Breaking**: after a flushing seek that lands while paused, the end of the
  stream waits for the resume, and a sink of raw video is given one buffer
  between `Event::Pause` and `Event::Resume`: the seek's picture. Such a sink
  may also be given a flush, and buffers, after `Event::Eos`, while another
  sink still plays, so one that finishes its output there must be ready for
  more (#950).

### Fixed

- **Player**: a soundtrack or subtitle chosen in one film no longer stops the
  films after it from opening when they have no such track; they play their
  default (#937).
- **Player**: choosing another soundtrack decodes it as what it is. The
  decoder was built for the file's default track, so a film with, say, E-AC-3
  and AAC could not change between them (#937).
- **Player**: the bitmap subtitles of a Matroska file (PGS, VobSub) are no
  longer offered. They cannot be drawn, and choosing one closed the film
  (#937).
- **Player**: resuming a film, or changing its track or audio output, goes on
  where it was. In a Matroska file it skipped to the next keyframe (#937).
- **Player**: a frame step or a change of track after the end of a film shows
  a picture also when the sound runs on past the last one (#937).
- SubRip's styling tags are no longer shown as text: `<i>Bonjour</i>` in a
  `.srt` file, a YouTube caption or a Matroska `S_TEXT/UTF8` track reads
  `Bonjour`. `subtitle::text::srt_payload` drops `<i> <b> <u> <s> <font …>`
  and `{\an8}`-style overrides, and keeps every other `<` or `{` (`I <3 you`);
  `subtitle::srt::parse` and `AppSubtitleSink` (for plain text, MP4's `tx3g`
  included) use it (#941).
- **Player**: a Windows-1252 (Latin-1) `.srt` file keeps its accents, where
  every `é` used to become `�`, and a UTF-16 file with a byte-order mark opens
  instead of being refused. A file that holds any valid multi-byte UTF-8
  sequence is still read as UTF-8, so that a damaged one loses only its
  damaged characters (#941).
- `HlsSink` with `is_vod` set (`hlssink vod=true`) lists and keeps every
  segment, whatever `playlist_length` says. With the default `playlist_length`
  of 5 it slid the playlist like a live one and deleted the start of the
  recording (#802).
- `HlsSink` keeps a segment that left a live playlist for its own length and
  that of the longest playlist that listed it, in stream time, as RFC 8216
  §6.2.2 asks. It was kept for `playlist_length + 1` more segments, which
  deleted a segment longer than those after it (a force-cut one, say) too
  soon. With segments of equal length nothing changes (#862).
- `DashSink`'s `timeShiftBufferDepth` is the time from the start of the first
  listed segment to the end of the last one. It was the sum of the segments'
  durations, which left out the wait between two live Periods, so a client
  read the oldest listed segments as out of reach (#864).
- `FMp4Mux` goes on writing fragments when the video ends before the audio:
  from there on the audio ends them, once it has got as far as the video did.
  It piled up in memory until the end of the stream, and a video track of a
  single frame could hold the init segment back as long (#910).
- `TsMuxElement` writes what a pad still holds from before a backward jump
  ahead of the first frame after it; a frame past the current interval came
  out after the break (#818).
- `LibCameraSrc` ends the run when its capture thread ends while downstream is
  busy; it went on answering "nothing yet" for ever (#843).
- `LibCameraSrc` and `V4l2Src` warn about frames dropped under backpressure on
  the 1st, 2nd, 4th, 8th… one, not every 30th: a libcamera source not started
  yet, or paused, logged a warning about once a second (#901).
- `prepare()` no longer inserts a `videoconvert` for a sink that takes only
  pixel formats it cannot write (P010, I422, …), or for a source it cannot
  read. A sink that takes only P010 got four of them and a "do not settle"
  error; the error now says what each end takes, and nothing is inserted. For
  a sink that lists several formats, the converter emits the first it can
  write, where it used to emit RGBA if the sink's first was 10-bit (#807).
- A 10-bit source into a smaller 8-bit sink gets one `videoconvert` in front
  of the scaler, not a second one behind it that copied I420 to I420 (#808).
- An inserted `audioconvert` reads a buffer that states no format in the
  sample format the link delivers, unless the source declares only others. It
  took the source's first, or S16 for a source that leaves its format open, so
  S16 samples from a source declaring F32 or S16 were read as F32 (#811).
- Calling `prepare()` again after "converters do not settle" returns the same
  error at once, until the graph is edited or negotiated again. It used to
  insert four more converters each time (#860).
- `testsrc` and `datasrc` run from a parse string: `parallax-launch testsrc !
  nullsink` panicked on the first buffer, because a source built that way is
  given no arena. They keep one of their own now, as `nullsource` does. A
  `datasrc` `chunk-size` of 0 counts as 1; it never got to the end of the data
  (#827).
- A decoder, muxer or demuxer whose last flush fails at the end of the stream
  says so with a bus `Warning` naming the element. It was only logged, so a
  run that lost its tail looked like a clean one. The run still ends as `Eos`
  (#890).
- `start()` on a pipeline that has already run is refused before it does
  anything, and the error says why: an earlier `start()` moved the elements
  out of it. A suspended one used to be prepared again first, with a
  `StateChanged` on the bus for a run that never began (#798).
- An element on the RT thread that asks to quit (`Error::Shutdown`) while the
  pipeline is paused resumes it, as one in a task does. The run stayed paused,
  and a sink pacing against the clock waited for a `resume()` that never came
  (#794).
- **Breaking**: `stop()` reaches a `tcpsrc` of a pipeline string whose peer is
  silent. It was built from `AsyncTcpSrc`, whose read waits for as long as the
  peer does; it is a `TcpSrc` now, which is what `get_element` has to ask for
  (#830).
- **Breaking**: `UnixSink`'s write timeout is the time the peer took nothing,
  as `AsyncTcpSink`'s is, and a stall is an `Error::Io` of kind `TimedOut`,
  not an `Error::Element`. The timeout covered the whole buffer, so a slow
  peer that kept reading ended the run (#828).
- A client-mode `UnixSink` waits for room in a server's full accept queue
  instead of ending the run with `EAGAIN`. `abort()` cuts the wait (#826).
- A client-mode `IpcSink` or `IpcSrc` no longer blocks a tokio worker, where
  `abort()` could not reach it, while its peer's accept queue is full: that
  counts as no peer yet, and it tries again (#825).
- `TcpSrc` and `UnixSrc` keep to 100 ms in the `produce` call that connects or
  accepts, too: it answers `WouldBlock`, and the next call reads. It could
  wait twice that, and so could `stop()` (#869).
- **Player**: a film no longer starts at the previous one's position when a
  change of track, quality or device was interrupted by opening it, or failed
  (#938).
- **Player**: an entry removed from the queue while it was opening no longer
  plays anyway, and removing another one no longer gives its neighbour the
  subtitles, or the "could not be opened", of the one being opened (#938).
- **Player**: choosing a language, a quality or an audio output while the
  player asks whether to resume no longer forgets the position on offer: it
  asks again. Going to a chapter answers the question, as any other seek does
  (#938).
- **Player**: with repeat one on, a file that cannot be opened is passed over
  instead of stopping the whole list, and a file that opens on a later try is
  no longer listed as "could not be opened" (#938).
- **Player**: a file opened by a relative path, from the command line or the
  address line, is remembered by its whole path, so Recently Played opens it
  from anywhere, and two files of the same name no longer share a resume
  position. Entries already stored relative stay as they are (#938).
- **Player**: a film or stream that fails half-way is over: the button shows
  Play, the desktop is no longer told it is playing, the screen may blank, and
  Space tries again from where it was, or from where a seek was taking it (a
  live stream, from the live edge). It used to show Pause and do nothing
  (#939).
- **Player**: the last subtitle no longer stays on screen after its film is
  closed, or while the next one opens (#939).
- **Player**: `s` reaches 0.5×, which it never did, and the readout names only
  a speed that was set, with "no sound" where the film's sound is muted by it,
  also when a film opens at a speed remembered from the last run. A speed
  chosen with nothing playing, or after the end, is kept for the next film
  (#939).
- **Player**: marking the end of an A–B loop after the film has run out plays
  the loop, instead of saying "this source cannot seek" (#939).
- **Player**: a key is the character it types. `?` opens the shortcuts where
  it needs Shift, and `.` steps a frame on a French keyboard. With NumLock on,
  the numpad's digits no longer seek by 10 s, jump to an end or change the
  volume: they are digits, and its decimal key steps a frame where it types
  `.`. On a US keyboard Shift with `.`, `,` or `-` no longer does what the key
  does alone (#940).
- **Player**: End, in a file that does not state its length, no longer
  dismisses the resume prompt and forgets the place on offer (#940).
- **Player**: ☰ → Show in Files is grey while a stream plays, where it did
  nothing (#940).
- A flushing seek that lands while paused shows one picture in each video
  sink: the one asked for if it is `ACCURATE`, else the first at the new
  place. The clock stands still, no sound is played and the resume loses
  none. Until now the picture came only with the resume, and behind an
  `AppVideoSink` whose mailbox was full the seek itself did not land (#950).
- A seek back in the last pictures of a film whose sound still plays brings
  the pictures back, and shows one if it is paused. The sink of the pictures
  had ended with them, and the film went on without. It now ends with the last
  sink of its graph, so it can hear a flush after `Event::Eos`:
  `FrameMailbox::end_reason()` is `None` again after such a seek, and
  `parallax_iced::frames` goes on for as long as it is subscribed to (#950).
- `AlsaSink` through PipeWire: a flush of a device that holds nothing leaves
  the clock where it is. It went back by the latency PipeWire reports, about
  20 ms each time, so after a held step key the picture ran without a clock
  for the first half second, and after any seek it was 20 ms late (#951).
- A seek to exactly a keyframe of a Matroska file lands on it and not on the
  next one: in the player, Home skipped up to ten seconds of a film (#950).
- An MP4 file with an empty track, as a recording without sound has, can be
  sought in and looped; the seek was refused and the pictures jumped all the
  same. A loop with nothing to play ends instead of overflowing the stack
  (#950).
- An MP4 file played through a full output arena loses no sample: the reader
  took the shortage for the end of the track, whose sound or picture then
  stopped (#950).
- A sink that fails, or asks to quit, over the picture it is given while
  paused hears `Event::Resume` before its goodbye (#950).
- **Player**: `,` and `.` after a live stream has ended say that it cannot be
  stepped through; they opened it again (#950).
- **Player**: stepping (`.` and `,`), a digit, an arrow and the seek bar show
  where they went while paused, and a held step key shows the pictures on the
  way. `,` no longer sticks on a picture whose timestamp the file rounded, as
  Matroska does at 23.976 frames a second. A change of track while paused no
  longer plays a moment without sound to find its picture (#950).
- **Player**: the statistics panel no longer says that the pictures are over
  once a seek has brought them back (#950).

### Removed

- **Breaking**: `Mp4FileSink::extract_sps_pps` and
  `Mp4FileSink::annex_b_to_avcc`. Call `codec::annexb::extract_param_sets` and
  `codec::annexb::annex_b_to_avcc`, which is all they did (#815).
- **Breaking**: `UdpSrc::set_nonblocking` and `RtpSrc::set_nonblocking`, which
  made an idle source wake every millisecond. Without them a `produce` that
  hears nothing comes back after 100 ms (#824).

## [0.18.0] — 2026-12-27

YouTube opens again where its IPv6 addresses were refused, the player opens
in several windows, and a D-Bus security fix. The rest is a batch of small
fixes left over from 0.17.0.

Three changes can break an application built on 0.17.0:

- `metrics` is 0.25: a recorder built for 0.24 receives nothing.
- `Mp4Mux` refuses an AAC track of an audio object type other than 1 to 4.
- `PixelFormat::from_fourcc` answers `None` for `RGBP`, and `Argb` for `RGB4`.

The plugin ABI stays 24, and `parallax-pipeline-macros` stays 0.3.0.

### Fixed

- **Player**: YouTube videos open again on a network whose IPv6 addresses
  YouTube takes for a bot's ("Sign in to confirm you're not a bot"): a guest
  refused that way is asked for again over IPv4, before the sign-in is
  brought. And a stream is fetched over the IP family its address was signed
  for, so `--force-ipv4` in yt-dlp's configuration no longer ends in a 403 at
  the first segment.
- zbus 6.9.0: any program on the session bus could cut the player off from
  D-Bus (media keys, hand-over between windows, file dialogs) with one
  message (RUSTSEC-2026-0724).
- `HlsSink` and `DashSink` replace their playlists and manifests in one step,
  so a client polling them never reads an empty or half-written one (#801).
- Dropping a `PipelineHandle` of a hybrid run stops the task that drives the
  RT thread; it went on ticking for the life of the process (#859).
- `Pipeline::run_with_bus` keeps the pipeline's bus when the start fails, so
  a second try is heard (#800).
- `ReceptionStats` computes the RTCP interarrival jitter with signed steps: it
  was garbage once the jitter fell or a packet came out of order (#821).
- `V4l2Src` stamps compressed frames (MJPG, H.264…) with their codec, picture
  size and rate, as demuxers do (#850).
- `PixelFormat::from_fourcc` no longer reads V4L2's `RGBP` (RGB565) as RGBA,
  which dropped every frame of such a camera; it is no format it knows.
  `RGB4` is `Argb`, which is where V4L2 puts its first byte (#847).
- An `Ended` kept after the run no longer keeps the bus open, so a loop on
  `Bus::next()` ends with the run (#793).
- `Mp4Mux` refuses an AAC track of an audio object type other than 1 to 4. It
  wrote an unknown one as AAC-LC, and 5 (HE-AAC) as a track ffmpeg cannot
  open. Give HE-AAC as 2, at the rate and channels of its core (#813).
- `FMp4Mux`: an end of stream that fails fails again when asked again, rather
  than give a stream without the frames it still held (#816).
- Negotiation errors name the axes in conflict (`FORMAT|GEOMETRY`), not
  `ConvertAxes(3)` (#809), and the errors of a pipeline in the error state
  name the call that leaves it, `suspend()` (#799).

### Added

- **Player**: several windows. ☰ → New Window, `Ctrl+N` or the dock icon's
  *New Window* opens another player beside the running one. The windows share
  the recent files and the settings, and each now writes only the settings
  changed in it, so one no longer undoes a sign-in made in another. When the
  oldest window closes, the next one takes the files a file manager opens.
- `HttpClientBuilder::local_address`: the address connections are made from;
  the unspecified one of a family keeps a client to IPv4 or IPv6.
- `HlsMaster::url`: where the playlist was served from.

### Changed

- `metrics` 0.25: an application that installs a recorder for the engine's
  metrics needs one built for 0.25 (`metrics-exporter-prometheus` 0.19). One
  built for 0.24 compiles beside it and receives nothing.

## [0.17.0] — 2026-12-20

The fix release. Three rounds of fixes on the 0.17.0 milestone closed 173
issues, among them the 45 audit findings that 0.16.0 left open. The main
themes: pause and seek on the RT thread and through full links, decode
times for B-frame streams written to MP4, DASH and HLS output a client can
follow, and network sources and cameras that can be stopped. The player
gains no features; it gets the fixes to seeking, VA-API and HLS.

- **Engine**: a seek reaches a task waiting on a full link (#606, #892).
  Every sink holds for a pause, on the RT thread too, and lets go when the
  run winds down (#615, #658, #722, #746); `pause()` and `resume()` keep the
  gate and the clock agreeing, and the clock no longer goes back during a
  resume (#668, #537). A failed `start()` leaves nothing running and posts
  no `Eos` (#536, #755, #756). The RT thread no longer spins a core (#532);
  the arena release ring no longer jams (#543).
- **Containers**: `Mp4Mux` times samples by their timestamps (#554). Both
  MP4 muxers derive from the SPS the decode times of an H.264 stream that
  states none, such as Matroska's (#650, #717, #780), and rebuild those a
  demuxer clamped at zero (#716, #886). Matroska seeks land on video cues
  (#555); the TS demuxer reads a stream that stops sending delimiters after
  a break (#556).
- **Streaming**: `HlsSink` and `DashSink` keep a segment that left the live
  window while a client may still ask for it (#748, #553), and `DashSink`
  marks a live stream's start and end and starts a Period at a break
  (#749–#751). `HlsSrc` and the HTTP sources check where a 206 starts
  (#753, #579, #670).
- **Audio**: mono into a stereo device, or stereo into mono, is mixed, not
  played at the wrong speed (#653, #741, #742); `PipeWireSink`'s clock is
  exact at a coarse quantum (#611).
- **Network**: the RTP jitter buffer reorders for the whole stream (#562,
  #659); RTSP timestamps no longer jump to Unix time (#564); network sources
  can be stopped while idle or connecting (#572, #639, #640, #763).
- **Codecs and devices**: VA-API decoders no longer crash each other (#733),
  end the run on a dry frame pool (#575, #664) or lose a stream's tail
  (#728, #731). VP9's depth is read past a hidden frame, or from an
  intra-only one (#614, #665). A stalled `V4l2Src` no longer blocks `stop()`
  (#783).

**Breaking:** the plugin ABI is **24**: #540 changed what a `Buffer` holds,
and the bump was missed then, so plugins must be rebuilt (#917).
`handle_upstream_event` may now come while an element's last output is
still leaving (#606).
`IPC_RING_VERSION` is 3, so 0.16.0 IPC peers fail at attach (#540). The
public `*Stats` structs, `RtReport`, `ArenaMetrics` and `EncodeLatency` are
`#[non_exhaustive]` (#648); `FMp4DemuxStats`, `RtspStats`,
`JitterBufferStats`, `RtpSrcStats`, `RtReport` and `RtConfig` gained fields
(#548, #564, #562, #655, #658, #784). Removed: the `Caps::*_raw_any*`
constructors (#737); `Mp4Mux`'s HEVC track (#715); the sync `TcpSink`
(#764); the read timeouts of `UdpSrc`, `RtpSrc` and `UdpMulticastSrc`, and
`timeout-ms` on `udpsrc` and `multicastsrc` (#762); `Timeout`, `Debounce`
and `AsyncDelay`, and the `timeout` and `debounce` elements (#578);
`V4l2Src::frames_dropped()` and `LibCameraSrc::frames_dropped()` (#712); the
jitter buffer's `drop_late` (`drop-late`) and `max_dropout_time_ms` (#562).
Changed: `Mp4Mux`'s writers take `ClockTime`s (the video ones a DTS too),
its element configs take no size or frame rate, its default timescale is
90 kHz, and it refuses a stream it cannot time (#554, #590) or an AAC rate
or channel count it cannot state (#719); `Mp4FileSink` and
`Mp4MuxTransform` refuse video that is not H.264 (#715); `AudioConvert::new`
takes no channel count and returns no `Result` (#740); the audio converter
elements' `with_channels` takes a `u16` (#693); `AsyncTcpSink::listen` is
not `async` (#764); the jitter buffer's `push` returns an `Output`,
`latency-ms=0` no longer reorders and `clock-rate=0` is refused (#562,
#757); `Delay` and `RateLimiter` are async transforms (#573);
`VaDisplay::open` returns the process's one display (#733). `MkvDemux`
states no decode time, nor does `ZenohSrc` where the publisher's was
unstated or equal to the PTS (#650, #720); `FMp4Mux` writes an edit list
for a derived stream (#780); `V4l2Src` declares only the format it opened
(#725) and takes at least two buffers (#783); `LibCameraSrc`'s backpressure
count includes its capture thread's drops (#713); `AlsaSink` refuses a
buffer in a format its device does not play (#653); a 206 that does not say
where it starts is refused past byte zero (#670, #753); `pause()` during a
wind-down does nothing (#668).

Not in this release: VA-API H.264 frames still wait for the next IDR rather
than the stream's reorder depth (#732, which looks to be cros-codecs'
bumping rule), and a VP9 superframe that needs two frames of a pool with one
free still ends the run (#834). A seek still waits for room behind a full RT
bridge (#883). `Mp4Mux` writes no HEVC until it can write an `hvcC` (#877);
`TsMuxElement` writes H.265. `FMp4Mux`'s edit-listed B-frame output has
been read by ffprobe and Firefox's MSE, not yet by Chrome's MSE or dash.js
(#885). #732 and the follow-ups the rounds filed (#792 onward) stay open
on the milestone.

### Changed: the plugin ABI is 24, because #540 changed what a `Buffer` holds (#917)

#540 replaced `SharedArena`'s `fd` and `doorbell` fields with one
per-process mapping and moved the unmap from `SharedArena`'s `Drop` to the
mapping's. `SharedArena` travels by value inside every `Buffer`, and a
`Buffer` crosses the plugin boundary by value both ways, so a plugin built
against 0.16.0 would have loaded and then read the fields after the arena
at the wrong offsets, and could unmap an arena the engine still maps. The
constant had stayed 23. **Breaking:** `PARALLAX_ABI_VERSION` is 24; plugins
must be rebuilt, and an old one is refused at load.

### Changed: a stats or report struct gains a field without a break (#648)

A new counter on a public statistics struct was a breaking change: a
struct literal or a pattern naming every field outside the crate had to
name it too, and this release alone added fields to five of them. Every
public `*Stats` struct, and `RtReport`, `ArenaMetrics` and
`EncodeLatency`, is now `#[non_exhaustive]`, so the next field is an
addition.

**Breaking:** outside the crate that defines them, these structs can no
longer be built with a struct literal, `..Default::default()` and
`..RtReport::detached()` included, nor matched by a pattern without `..`.
Reading and assigning their public fields works as before. To build one,
start from `default()` where the struct derives `Default` and assign the
fields; start an `RtReport` from `RtReport::detached()`. A struct
without `Default` is built only inside its crate, by the element, handle
or arena that returns it. The types:

- `control`: `EncoderStats`, `EncodeLatency`.
- `element::muxer`: `MuxerSyncStats`.
- `memory`: `ArenaMetrics`, `PoolStats`.
- `pipeline`: `DriverStats`, `ElementStats`, `PipelineStats`, `RtReport`.
- `server`: `HttpServerStats`.
- `video`: `FrameStats`.
- `elements::app`: `AppSinkStats`, `AppSrcStats`.
- `elements::demux`: `StreamIdDemuxStats`.
- `elements::flow`: `ConcatStats`, `FunnelStats`, `InputSelectorStats`,
  `OutputSelectorStats`, `Queue2Stats`, `ValveStats`.
- `elements::mux`: `Mp4MuxStats`.
- `elements::network`: `HttpSinkStats`, `UdpMulticastStats`,
  `WebSocketStats`, `ZenohStats`.
- `elements::rtp`: `DepayStats`, `JitterBufferStats`, `PayStats`,
  `ReceptionStats`, `RtcpStats`, `RtpSinkStats`, `RtpSrcStats`,
  `RtspStats`, `SenderStats`.
- `elements::streaming`: `DashStats`, `HlsStats`.
- `elements::timing`: `DelayStats`, `ThrottleStats`.
- `elements::transform`: `BatchStats`, `BufferConcatStats`,
  `BufferJoinStats`, `BufferPadStats`, `BufferSplitStats`,
  `BufferTrimStats`, `DuplicateFilterStats`, `FilterStats`,
  `RangeFilterStats`, `RegexFilterStats`, `TimestampDebugStats`,
  `UnbatchStats`.
- `elements::util`: `IdentityStats`.
- `parallax-pipeline-media` (re-exported by `elements::demux` and
  `elements::mux`): `fmp4::FMp4DemuxStats`, `fmp4_mux::FMp4MuxStats`,
  `mp4::Mp4DemuxStats`, `ts::TsDemuxStats`, `ts_mux::TsMuxStats`.

### Removed: the `Caps` constructors named "any" that declared zeros (#737)

`Caps::video_raw_any_resolution`, `Caps::video_raw_any`,
`Caps::audio_raw_any_rate` and `Caps::audio_raw_any` (in
`parallax-pipeline-core`, re-exported as `parallax::format::Caps`) did not
say "any". A `Caps` lists concrete formats, so they built 0x0 video at
30 fps and 0 Hz audio (of 0 channels too, for `audio_raw_any`), and
nothing reads a zero as a wildcard: an element that declared one
negotiated fixed zeros, which conflict with every real stream. #654 was this bug in `AudioConvertElement`, and since
its fix nothing in the tree called them. **Breaking:** say "any" field by
field in the format caps, inside `ElementMediaCaps`:
`AudioFormatCaps::any()` for any raw audio,
`AudioFormatCaps::any().with_channels(n).with_format(f)` for any rate,
`VideoFormatCaps::any()` for any raw video, and `VideoFormatCaps::rgba()`,
`yuv420()` or `..VideoFormatCaps::any()` with a fixed `pixel_format` for
any size in one pixel format.

### Removed: `Mp4Mux`'s HEVC track, whose files no reader could open; an AAC rate or channel count it cannot state is refused (#715, #719)

**Breaking:** `VideoCodecConfig::H265`, `Mp4VideoTrackConfig::hevc` and
`Mp4MuxConfig::hevc` are gone. The `mp4` crate writes an HEVC sample
entry's `hvcC` record as one byte, without the parameter sets, so no
reader could open the file `Mp4Mux` wrote: our own `Mp4Demux` refused it
at `new`. It also derived no decode times for an HEVC stream that
states none (Matroska input), so its first B-frame was refused. `Mp4FileSink`
and `Mp4MuxTransform`, which write H.264, now refuse a buffer whose
`Metadata::format` states H.265, or any other video codec, with an error
that says why. An H.265 stream from an MPEG-TS demuxer, whose caps let
it through, used to be dropped buffer by buffer with nothing said.
`TsMuxElement` writes H.265.

`Mp4Mux::add_audio_track` wrote an AAC sample rate outside the 13 that
AAC has an index for as 44.1 kHz, and a channel count of 0, 7, or 9 and
more as stereo, while the track's timescale counted at the rate given. A
player that sets its decoder up from the `esds` played such a file at the
wrong rate or with the wrong channels. Such a track is now refused with
an error naming the value, and nothing of it is added.

### Removed: the sync `TcpSink`; `AsyncTcpSink` is the one TCP sink (#764)

`TcpSink` waited for its peer inside `consume`, on a tokio worker: in
`accept()` until somebody connected, and in `connect()` until the kernel
gave up on its SYN retries, about two minutes, against a host that drops
them. `abort()` cannot cancel a task inside a synchronous call, so a run
whose sink had no peer could not be cut, and the worker stayed parked. It
is deleted, and the one TCP sink is async, as the one Unix sink has been
since #172. `AsyncTcpSink` awaits the connect, the accept and every write,
so `abort()` ends it at once. It gains what `TcpSink` had: `local_addr`,
`peer_addr`, and `with_write_timeout`, which ends the run when the peer
takes nothing for that long (the time without progress, as `TcpSink`'s
socket timeout measured, not the time a buffer takes). Its `listen` binds
at once and needs no runtime. **Breaking:** `TcpSink` is gone; use
`AsyncTcpSink`, added with `add_async_sink`. `AsyncTcpSink::listen` is no
longer `async`: drop the `.await`. The factory's `tcpsink` already built
`AsyncTcpSink` and is unchanged.

### Removed: the read timeout of `UdpSrc`, `RtpSrc` and `UdpMulticastSrc` (#762)

Since #640 one `produce` of these sources waits at most 100 ms, and a wait
that hears nothing answers `WouldBlock`, however long it was. Their read
timeout went through a cap at those 100 ms, so a caller who asked for 30 s
got 100 ms, and all the setter could still do was shorten the poll: more
wakeups for nothing. The setters are gone. An idle source still answers
`WouldBlock` within 100 ms, so `stop()` and `abort()` reach it. `TcpSrc`
and `UnixSrc` keep theirs, because there the timeout is a silence measured
across calls, which ends the run or sends the heartbeat. **Breaking:**
`UdpSrc::with_read_timeout`, `RtpSrc::with_read_timeout` and
`UdpMulticastSrc::with_timeout` are removed, and `timeout-ms` on `udpsrc`
and `multicastsrc` is an unknown property, which fails the parse.
`udpsink`'s `timeout-ms`, its write timeout, stays.

### Removed: `Timeout`, `Debounce` and `AsyncDelay` (#578)

`Timeout` emitted its fallback only from `check_timeout`, and `Debounce`
released its buffer only from `check_quiet`. Nothing can call either method
once `start()` has moved the element into its task. In a pipeline, `Timeout`
passed everything through and never timed out, and `Debounce` held every
buffer until the end of the stream. An element that acts on silence needs
the executor to wake it without input, which no element can ask for today.
The factory names `timeout` and `debounce` are gone with them. `AsyncDelay`
was not an element (a `process` method no adapter calls) and slept on the
thread too. `Delay` replaces it.

### Fixed: a seek reaches an element waiting for room on a full link, and a refused seek while paused loses nothing (#606, #892)

A task waiting to send on a full link read nothing else until it had room,
so a seek sent up to it waited for everything downstream to drain. Since
#531 a paused sink made that room by discarding what it held as soon as a
flushing seek was asked for; if an element on the way refused the seek, or
passed it on as one that does not flush, what had been discarded was lost
and playback resumed further on. Without a pause, the seek waited behind a
sink that had stopped taking buffers. Every task now waits for room with
`Sender::reserve()` raced against its upstream inbox, and handles a seek
that comes meanwhile before it sends on; a fan-out send that is
interrupted goes on only to the branches that have not taken the message.
An element that answers the seek with a flush drops what it was sending
and the rest of what that input made. A seek that does not flush still
rides behind the data: read while a send waits, it is held, with whatever
comes up behind it, and handled once every output of the input in hand has
gone, so a `Segment` that answers it does not overtake data made before it.
Unless a flushing seek comes up behind it (#892): then everything held is
handled at once, in order, the queued seek first, and its `Segment` may
overtake data that the flush behind it supersedes. Held to the end of the
input, the flushing seek waited for room that, while paused, only its own
flush makes, and a pause made both seeks wait for the resume. The segment
that answers a queued seek waits for room reading the inbox too, so an
element parked on a full link that answers both seeks gets to the second.
A paused sink discards only once an element has answered the seek with a
flush that is on its way to it, so a refused seek discards nothing.

Element and plugin authors can see one change: `handle_upstream_event` may
now be called while what the element last made is still leaving — the
buffer a source produced, the outputs of one input after the first buffer
of an `Output::Multiple` has gone and before the rest have (they wait in
`take_pending`), part of a demuxer's routed batch. An element must not
assume that what it made has fully left. If it answers with a flush, the
executor drops the rest of what it made before (it drains `take_pending`
and stops the batch); otherwise it goes on sending it after the call, so
an element leaves its outputs as they are unless it flushes. Only a
flushing seek, or an event that is not a seek, comes in between: a seek
that does not flush, and anything that comes up behind it, is offered once
everything the input made has gone, unless a flushing seek follows it,
when they are all offered, in order, just ahead of that one.

### Fixed: a sink parked on an idle channel holds for a pause (#615)

A sink task saw the pause gate only at the top of its loop, so one parked
in `recv()` on an empty link saw it with the next message, and consumed
that message first. In the player, the first picture after a seek that
landed while paused could reach the screen before the seek did, which
`seek_held` promises it will not (#615's CI flake). A parked sink now also
wakes when the gate changes, and holds what arrives while paused like any
other sink.

### Fixed: a sink fed by an RT thread holds for a pause, and RT sources stop (#658)

In a hybrid graph, a sink fed by the RT thread read its bridge with no
pause gate. It never told its element `Pause`, and what was queued in the
bridge played out after `pause()`, busy or parked on an empty bridge: the
seconds of audio #156 stopped on the channel path. It now holds like any
other sink: `Pause` and `Resume` once per transition, nothing consumed in
between. What it holds waits in the bridge, in order, and a full bridge
holds the RT thread's transforms back, so nothing is dropped, at the end
of the stream either: the RT thread does not count paused time against its
wait for room in that bridge, so a held sink is not taken for a dead one
and its last buffers wait for the resume. A source on the RT thread now
makes nothing while paused, as a source in a task does not; left running,
it filled the held bridge and then dropped a buffer a cycle. For the
sources, `RtReport` has a new public field, `paused` (the pause gate):
code that builds one starts from `RtReport::detached()` and assigns the
fields it needs (#648).

### Fixed: a sink on the RT thread holds for a pause, and the RT thread's end-of-stream wait is a setting (#722, #784)

A sink scheduled on the RT thread (an `rt_safe()` sink in a hybrid graph,
or an RT-safe sink under `SchedulingMode::RealTime`) was handed its input
with no look at the pause gate, and #658 left it so. It was never told
`Pause`: what was queued in the bridge in front of it played out after
`pause()`, and behind a source on the RT thread, which #658 stops for a
pause, it was starved rather than paused, so a device sink underran. It
now holds like the other sinks: `Pause` and `Resume` once per transition,
nothing consumed in between. Its input waits where it is, in its bridge or
on the thread, holding the RT transforms in front of it back, so nothing
is dropped. At the end of the stream, what is left for it waits for the
resume, and an end with nothing left for it ends the hold; an abort that
lands meanwhile, paused or not, feeds it nothing more, and it is told
`Aborted`, not `Eos`. `wait()` no longer counts paused time against the
five seconds it gives such a thread to work through its inputs once the
tasks have ended.

The RT thread's wait for room in a full bridge at the end of the stream
was a two-second constant; it is now `RtConfig::end_of_stream_drain`, two
seconds by default, so the test of a pause across the end of a hybrid
stream sets it to 100 ms instead of waiting three seconds. **Breaking:**
`RtConfig` has a new public field, so code that builds one field by field
must set it, or end with `..Default::default()`.

### Fixed: a paused sink ends its hold when the run winds down, and `pause()` says what it drops (#746, #721)

A sink holding a buffer for a pause left its hold only when the pause gate
opened, and while it held a buffer it read nothing behind it: not the end
of the stream, and not the run's stop flag. `stop()` opens the gate, so it
worked, but one path raises the flag and opens no gate: an element on the
RT thread that answers `Error::Shutdown` while the pipeline is paused. A
sink in a task that was holding a buffer then never ended, and `wait()`
never returned. Both of the sink's paths, the link and the RT bridge, now
end the hold on the stop flag, as the sources' loops always did; a sink
held behind a bridge looks at the flag every 5 ms while paused. That RT
path still does not resume the pipeline (nor post `Idle → Running`), so a
sink pacing against the clock waits there until `resume()`. The rustdoc of `PipelineHandle::pause`
also said that a paused sink drops nothing. It drops what a flushing seek
on its way back to it would discard (#531), and a seek refused upstream
loses that backlog; it now says so.

### Fixed: `pause()` and `resume()` on two threads leave the gate and the clock agreeing (#668)

`PipelineHandle::pause()` and `resume()` take `&self`, but they wrote the
pause gate, the clock and `SyncBase`'s paused bit one at a time. A pause
on another thread that landed inside a resume found the gate already
open, paused a clock that was still frozen (which does nothing), and
closed the gate; the resume then started the clock. The sinks were held
while the clock ran, the last `StateChanged` said `Running`, and the next
resume released the held buffers late by the whole span. The wind-down's
un-pause wrote them the same way. Each of the three is now one step under
the gate's own lock, so the gate and the clock always agree, and so do the
`StateChanged` messages `pause()` and `resume()` post.

A change of behaviour: `pause()` on a run that is winding down (after
`stop()`, an abort, a fatal error or a sink's `Error::Shutdown`) now does
nothing and posts nothing. The wind-down un-pauses so that the held loops
can reach their stop checks (#191), and a pause after it held them again,
which is the hang that un-pause is there to prevent.

### Fixed: stopping a paused pipeline says it is running again (#745, #747)

`PipelineHandle::stop()` on a paused run un-paused it, so that the held
loops could reach their stop checks and the tail could play out, but it
posted no `StateChanged`. The last one on the bus and on the event channel
said `Running → Idle` while `is_paused()` said false, so a player that
follows the bus showed "paused" for a run that was winding down. An abort,
a fatal error and a sink's `Error::Shutdown` un-pause the same way, and
were as silent. The wind-down's un-pause now posts `Idle → Running` on
both, as `resume()` does, in the same step that opens the gate and starts
the clock. `stop()` has posted it by the time it returns. A failure posts
it on the bus before its `Error`; on the event channel the failing
element's own `Error` comes first, because the element's task sends it
before the failure ends the run. A run that was not paused posts nothing
new: a consumer sees one more `StateChanged` only when a paused run ends.
The pause state also has one owner now: `PipelineHandle` kept a second
copy of the pause clock and `SyncBase` beside the step that keeps them in
agreement with the gate (#668), and no longer does.

### Fixed: `PausableClock` neither goes back during a resume nor counts a pause twice (#537)

`PausableClock` kept its freeze point and its offset in two atomics. A
reading that fell inside `resume()` could take the frozen time with the
already-grown offset, a time from before the pause. Two resumes at once (a
user's resume against shutdown's un-pause) both added the paused span, and
the clock stayed behind by it for good. The state is one mutex now, the one
`now()` already took for its detached reading, and the inner clock is read
under it.

A pause while the inner clock has no reading (`NONE`) now does nothing, as
it did before #537. Frozen at `NONE`, the resume folded `NONE` into the
offset, and the clock read `NONE` from then on. A resume that finds no
reading folds nothing in.

### Fixed: `prepare()` inserts the converters a later negotiation pass finds (#739)

Under `ConverterPolicy::Warn` or `Allow`, `prepare()` spliced in the
converter chains the first negotiation pass found and negotiated again,
but never read what that second pass found. A converter that disagrees
with its own neighbour left that hop pending while `prepare()` returned
`Ok`: a 10-bit P010 source into a smaller I420 sink is a downscale, so
`videoscale` went first, the scaler takes no 10-bit format, and the run
failed at the first frame with "P010 cannot be scaled". `prepare()` now
inserts what each pass finds until a pass finds nothing (here a
`videoconvert` in front of the scaler), so a successful `prepare()`
leaves `pending_converters()` empty. A graph that still needs converters
after four rounds fails `prepare()` with an `Error::Negotiation` naming
the links, where it used to prepare and then run unconverted: a sink that
takes only a format `videoconvert` does not write, such as P010, was
handed the converter's default RGBA. The converters it inserted stay in
the graph after that error, and a second `prepare()` inserts more on top
of them: build such a pipeline again rather than retry it.

`MemoryCopy` now declares its caps: any format, in the memory it copies
from (and CPU, which it passes through), out in the memory it copies to.
It declared nothing, so behind an External-only producer the next pass
asked for another repack in front of the inserted one: `prepare()`
ignored that before, and would now have given up at the bound.
One placed by hand is held to those caps too: between elements that offer
or take neither memory, `prepare()` now fails where it used to run. Take it
out, or build it for the memory its producer makes (#889).

### Fixed: a `start()` that fails leaves nothing running (#536)

`start()` spawned the tasks one by one, and a muxer's pad links were checked
when the muxer's turn came. Two links into one named pad passed `link_pads`
and failed there. By then the sources' tasks were already running behind
the error, and their elements were gone from the pipeline. The muxers' links
are now checked before anything is spawned (`MuxInputs::check`), so the
pipeline is left as it was. Should something later still fail (the real-time
thread or its eventfd), the tasks already spawned are aborted.

### Fixed: a `start()` that fails posts no end of stream, and one in the error state starts nothing (#755, #756)

`Executor::start` held a share of the run's live count from before
`prepare()` to its end, and every error it returned dropped that share with
nothing recorded. The last share dropped declares the end of the stream, so
a failed `prepare()` or negotiation, a muxer's pad check or a refused
real-time thread put an `Eos` on the pipeline's bus for a stream that never
ran, and a `start()` tried again on the same pipeline took it along to its
handle, where `wait_for_eos_or_error` returned at once. A `start()` that
fails now posts neither `Eos` nor an `Error` of its own: what went wrong is
the error it returns. (A task it had already spawned may have run and
failed before `start()` gave up; that task's own `Error` stands.)

`start()` on a pipeline in the `Error` state (`Pipeline::set_error`)
spawned every task, and in hybrid mode the real-time thread and the task
that drives it, before `activate()` refused the state. The tasks were left
detached behind the error with the elements moved out of the pipeline, and
the driver task looped for good. Such a pipeline is now refused before
anything is spawned, with an error that names the way back, `suspend()`.

### Fixed: the shed limit ends a run like any other error (#535)

With `ExecutorConfig::shed_fatal_after` set, a task that reached the limit
returned at once. A sink skipped its goodbye (`finish`), so an
`Mp4FileSink` wrote no `moov`. A transform posted no error and sent none
downstream, so the sink below saw its links close and was told `Aborted`.
The limit now takes the same road as every other error: the sink's goodbye
says why, and the transform's error reaches the bus and everything below.

### Fixed: the real-time data thread sleeps between driver ticks (#532)

The data thread waited for the driver's tick by spinning on a non-blocking
read of its eventfd, so a hybrid or real-time run kept one core at 100% for
its whole length, at real-time priority where one was granted. It now sleeps
in `poll(2)` on that eventfd and wakes when the tick comes. It also wakes
every 10 ms to read its stop flag, so a stop that comes with no tick ends it
within that.

### Fixed: a monitored link no longer stays Busy for good (#534)

A link watched with `Pipeline::monitor_link` is sampled from both sides: the
sender after each send, the receiver after each receive. The reading that
decided a transition could be stale by the time the signal was written. A
sender read a full link and lost the CPU. The receiver then drained the link
and sampled it, found Ready and had nothing to do. The sender's Busy then
landed on an empty link. A source gated on the signal (`V4l2Src`,
`should_produce()`) then stopped sending, nothing was received, nothing
sampled again, and the camera stayed frozen. Each side now reads the link
again after it changes the signal, and takes the change back if the link has
moved.

### Fixed: a link seen `Busy` has its backpressure event counted (#632)

`SharedFlowState::set_signal` published `Busy` and only then incremented
`backpressure_events`, so a reader in between saw `Busy` with no event
counted. That made `backpressure_tests::monitored_link_reports_busy_then_ready`
flaky in CI. The event is now counted before the signal is published.

### Fixed: a pull beside `ended()` in a `select!` no longer misses a buffer (#574)

`AppSinkHandle::ended()` waited on the same signal as `pull_buffer()`, and a
push wakes only one waiter. When the woken one was `ended()`, it found the
queue not empty and went back to waiting. The pull beside it in the
`select!` the docs recommend never heard of the buffer until the next push,
which on a sparse stream (subtitles, metadata, a stalled feed) is a long
wait. `ended()` and `ended_blocking()` now wait on a signal of their own,
raised when the end is recorded or the queue empties after it.

### Fixed: `Delay` and `RateLimiter` wait on the timer, not on a worker (#573)

Both were sync transforms that called `std::thread::sleep`, which parked a
tokio worker for every wait. They are `AsyncTransform`s now, waiting with
`tokio::time::sleep`. **Breaking:** add them with `add_async_transform`. The
factory's `delay` and `ratelimiter` are unchanged.

### Fixed: a bare property value that begins like a bool or a number parses (#533)

In a pipeline string, `filesrc location=notes.mp4` was read as
`location=no` followed by `tes.mp4`, and `1080p.mp4` as `1080` followed by
`p.mp4`. The element then failed on the leftover with a parse error, as did
`yesterday.ts` and `true-story.mkv`, and `parallax-launch` inherited it. A
bool, an integer or a float is now one only when the value ends with it (at
whitespace, `!` or the end of the string). Anything else is a bare string.

### Fixed: an arena's release queue no longer loses a release and jams when full (#543)

A buffer released in any process goes back to its arena through a ring of
1024 entries in the shared memory, which the owner drains. The owner moved
the ring's head, and only then cleared the entry it had taken. With the ring
full, a producer sees room the moment the head moves, so it could reserve
that very entry and write into it in between. The late clear then erased the
producer's write. The release was lost, and once the head came round to the
empty entry the ring stopped draining for good. Every later release took the
slow full-ring path. The entry is now cleared before the head moves. A test
that keeps the ring full while it drains jammed within 10,000 releases
before and now gets all 1.2 million out.

### Fixed: a slice whose end wraps is out of bounds (#547)

`Buffer::slice`, `MemoryHandle::slice`, `SharedSlotRef::slice` and the
dma-buf and External constructors compared `offset + len` with the length
unchecked. In a release build a large `offset` wrapped and passed the bound,
then addressed memory outside the buffer. The sum is now checked.

### Fixed: a process unmaps an arena when it is done with it (#540)

Whether to unmap an arena was decided by a count in the arena's shared
memory, which counted every process's handles. A process whose own handles
were all gone still saw its peer's and kept its mapping. So every process
but the last to let go kept its view of every arena it had ever seen. Each
process now counts its own handles (one `Arc` over its mapping, shared by
every clone), and the last one unmaps. The header field is left unused, so
the shared-memory layout and the format version do not change. The
`SharedArena` a `Buffer` holds does change, which moves the plugin ABI to
24 (#917).

`IpcSrc` also kept every arena it was ever sent. A receiver of an element
that rebuilds its arena on every resize gained a mapping per resize. When
no clone of an arena it registered is left in its process, `IpcSink` now
sends a new `ControlMessage::ForgetArena` with its next buffer (so a sender
that leaves an arena and then goes idle sends it only then, #642), and
`IpcSrc` drops the arena.
Nothing can name the arena again by then: each of its descriptors was
acked, and the receiver acks only after mapping. An arena this process maps
twice (a relay handed it by two paths) is forgotten only when both mappings
are gone. A test that moves through
five arenas used to end with both sides still mapping each of the four it
left. Now none are mapped.

`IPC_RING_VERSION` is 3: an older `IpcSrc` cannot decode `ForgetArena`, so
peers of different versions now fail at attach rather than at the first
arena the sender leaves.

### Fixed: a plugin's library stays mapped while its elements can run (#542)

`PluginRegistry::unload_plugin`, and dropping the registry, closed the
plugin's shared library. The elements it had already made are plain boxes
with their code and vtables in that library, and nothing tied them to it,
so safe code could leave a running element pointing at unmapped code. A
library that loads and validates now stays mapped for the rest of the
process, as GStreamer does with its plugins. `unload_plugin` removes the
plugin from the registry, so no new elements can be created from it.

A plugin's author and descriptions are optional. `validate()` accepted null
ones, and `PluginInfo::from_descriptor` then dereferenced them. A null one
now reads as empty.

### Fixed: four value faults in the core (#581, #583, #585, #586)

- An SRT timestamp with a long fraction, padded with leading zeros so it
  still parsed as a number, panicked the parser: ten to the power of the
  extra digits overflowed from 23 digits (a panic in a debug build), and
  from 67 it wrapped to zero in a release build, which then divided by it.
  The first three digits are the milliseconds now, whatever follows them
  (#581).
- Two `FormatCaps::Text` caps never intersected, one codec on both sides
  included (#583).
- `Framerate` compared equal field by field but was ordered by value, so
  `30/1` and `60/2` were ordered `Equal` yet not `==`, and two sources
  stating one rate two ways failed to negotiate. Equality, ordering and the
  hash are all by value now. A zero denominator is no rate, and sorts after
  every rate (#585).
- `ClockTime::from_micros`/`from_millis`/`from_secs`/`from_secs_nanos`
  saturated to `u64::MAX`, which is `NONE` ("unset"), and
  `From<Duration>` cut the nanoseconds to 64 bits, so `Duration::MAX`
  became an arbitrary time. All of them stop at `ClockTime::MAX` (#586).

### Fixed: typed sources lost items and one never ended (#544, #545, #546)

- `temporal_join` sources spun forever at the end of their inputs when an
  item was still unmatched, and never answered the end of the stream. Plain
  `try_emit` waits for input that could still match, and under `Interpolate`
  it emits nothing at all. The new `TemporalJoin::finish` emits what still
  matches and gives up the rest one item at a time. The source calls it once
  both inputs have ended (#544). `TemporalJoin::finish_interpolated` is the
  same for an `Interpolate` join, which `TemporalJoinSource` does not pair:
  it matches with `try_emit`.
- `TypedSourceBridge` pulled an item, found no free slot, and dropped the
  item. It now keeps the item and offers it again on the next call (#545).
- `typed::join` kept one waiting item per key, so a second item with the same
  key replaced the first, which was never emitted. Each key now has a queue,
  and items with one key pair in the order they arrived (#546).

### Fixed: `Mp4Mux` times samples by their timestamps, and the MP4 elements take the picture size from the stream (#554, #590)

**Breaking:**

- `Mp4Mux`'s writers take `ClockTime`s:
  `write_sample(track, data, pts, dts, duration, sync)`,
  `write_video_sample(track, data, pts, dts, duration, key)`,
  `write_video_sample_annex_b(...)` likewise, and
  `write_audio_sample(track, data, pts, duration)`. They used to take
  milliseconds.
- `Mp4FileSinkConfig::new()` and `Mp4MuxTransformConfig::new()` take no
  size, and `with_framerate` is gone from both. The stream states both.
- `Mp4MuxConfig::timescale`, the movie's timescale, defaults to 90 000
  instead of 1000. The `mp4` crate adds each sample's duration to
  `mvhd`/`tkhd` in it, rounding down every time, so in milliseconds a 30 fps
  frame counted 33 ms and a 300 s file's header said 297 s.
- A stream with B-frames whose decode times are not stated (its DTS is its
  PTS, as Matroska input gave) is refused at its first B-frame. It used to
  be written, presented in decode order. Since #650 they are derived for an
  H.264 stream whose SPS states its reorder depth (above).
- So is a stream whose decode time does not advance from one sample to the
  next. A producer that stamps nothing (every `pts` ZERO) used to be timed
  by its frame count; now each sample would last no time at all.
- `Mp4MuxStats::video_samples`/`audio_samples` count every sample written,
  by its track's kind. `write_sample` used to count none, and only the
  typed writers counted.

The `mp4` crate writes a sample's duration and ignores its start time.
`Mp4FileSink` and `Mp4MuxTransform` gave every frame
`(1000 / framerate) as u64` milliseconds and wrote PTS as DTS. So a 30 fps
recording ran 1 % short, a dropped frame closed up, and a B-frame stream
was presented in decode order. A track now counts in its own timescale
(90 kHz for video, the sample rate for audio). Each sample lasts until the
next one's decode time; a track's last sample takes its stated duration,
or else the one before it. PTS − DTS is written as the composition offset.

The size written into `tkhd`/`avc1` came from the constructor whatever the
stream was, so a 2560×1440 screen recorded as 1920×1080 (example 46). It
now comes from the first keyframe's `Metadata::coded_video_dims`, or else
from its SPS (the new `parallax_core::codec::h264::sps_picture_size`), which
is where an MPEG-TS stream states it. A stream with neither is an error.
Both elements now begin the file at a keyframe even when given codec data.

### Fixed: a Matroska stream with B-frames muxes to MP4, its decode times derived from its SPS (#650, #682)

**Breaking:** `MkvDemux` no longer states a decode time. Matroska stores
presentation times only, and the demuxer gave every buffer its PTS as its
DTS, so `Mp4Mux` could not tell such a stream from one decoded in the order
it is shown. An x264 file with B-frames through `Mp4FileSink` or
`Mp4MuxTransform` ended the run at its first B-frame with "decode time went
back", and through `FMp4Mux` the same. Its buffers now carry `dts` =
`ClockTime::NONE`. Nothing else that reads a decode time changes: the muxer
interleave, `TsMux` and the wire already took a missing DTS as the PTS.

`Mp4Mux` works out the decode times of a stream that states none. On an
H.264 track whose SPS states how many frames the stream holds back
(`max_num_reorder_frames`, which x264 writes), it derives them as ffmpeg
does for the same input: each frame's decode time is the (depth + 1)-th
latest presentation time so far, and the first `depth` frames are decoded a
frame apart before the first is shown. That applies to any H.264 producer
that states no DTS and whose SPS states a depth above zero, not only to
Matroska. A track that derives does so to its last sample, and ignores a
decode time stated later, which would be on another time base. A stream
that reorders deeper than its SPS says, or repeats a presentation time, is
refused, never written wrong. On every other track (another codec, audio,
an SPS that does not say), a sample with no DTS is decoded at its PTS, and
so is one on a track that has stated a DTS before: an MPEG-TS PES leaves out
the DTS of a B-frame decoded when it is shown.

`Mp4Mux` writes an edit list. The file counts a track's decode times from
its first, so a track whose first frame is shown after it is decoded (any
B-frame stream, derived or stated) was presented that much late against
the audio beside it: an MPEG-TS remux by one to three frames. Such a track
now gets an `edts` with one edit that starts it at its earliest
presentation time, as ffmpeg writes; a track with nothing to shift gets
none, and its file is what it was. `Mp4DemuxSource` already honoured edit
lists, so a file the muxer writes reads back at the times it was given;
like ffmpeg's x264 output, its first frames then share a DTS of zero. An
edit lasts from the first frame shown to the end of the last, and the
track's `tkhd` and the movie's `mvhd` say so.

`FMp4Writer` (`FMp4Mux`, and through it `DashSink`'s input) derives decode
times the same way, from the H.264 track's SPS, moved on by the lead-in so
the first frame decodes when it is shown: a B-frame then has a negative
composition offset, which `trun` version 1 carries, and every frame is
presented at its own time with no edit list, as CMAF packagers write it.
ffmpeg's demuxer reads such fragments one frame late (it delays a track
with negative offsets by the most negative), which `FMp4Demux` and the
specification do not. `write_sample` used to refuse
a `NONE` DTS outright. `parallax_core::codec::h264::sps_max_num_reorder_frames`
reads the SPS, and `parallax_media::reorder::ReorderClock` is the deriver.

Also from the review of #554 (#682): `Mp4MuxConfig::timescale` says that at
its 90 kHz default a 44.1 kHz AAC frame is not a whole number of ticks, so
such a track's `tkhd` (and `mvhd`) runs 0.04 % short while its own sample
table is exact, and what to set instead. The elements' `Debug` and finalize
log show how many buffers before the first keyframe were left out, and
`with_codec_data` says the parameter sets are passed with their header
bytes.

### Fixed: an H.264 stream that opens with frames shown before its first keyframe muxes to MP4 (#717, #786)

`parallax_media::reorder::ReorderClock::next` (new in this release, #650)
returns `Option<Decode>` instead of `Option<i64>`. It answers `Decode::Pending` for
the first `depth` frames and `Decode::At(dts)` from then on, and the new
`ReorderClock::lead_in` gives the pending frames' decode times.

A stream that states no decode times (Matroska input) was refused when it
started at a keyframe shown after the frames decoded behind it: an open GOP,
as in a file cut at an I-frame that is not an IDR. `Mp4Mux` (and so
`Mp4FileSink` and `Mp4MuxTransform`) and `FMp4Writer` (and so `FMp4Mux`, and
a `DashSink` fed by it) stopped at its second or third frame with "starts
with frames shown before its first". The derived decode times of the first
`depth` frames hung off the first frame's presentation time, which left no
room for frames shown before it. They now go where ffmpeg puts them, a frame
apart before the earliest of the first `depth + 1` frames shown, so every
frame is kept. `Mp4Mux` decodes each no later than it is shown, and its edit
list starts the track at that frame; `FMp4Writer` moves them all on by the
lead-in, as it did (#780). Those first `depth` samples are written once the
frame after them arrives, or at the end of the stream. A stream whose first
frame is also its earliest, such as x264's default closed GOP, is timed
exactly as before.

A reorder depth above 16, more than a decoder holds, would have panicked
both muxers. Only the SPS reader's bound, in another function, kept one from
reaching them. It is now an error that names the depth.

### Fixed: an x264 MP4 with B-frames remuxes through `Mp4Mux` (#716)

A reordered stream decodes its first frames before it shows the first, so
an x264 MP4 with B-frames decodes its first one or two samples before
zero. `Mp4Demux` clamps those decode times at zero, and its first samples
share a DTS. `Mp4Mux` refused the second ("two samples on track 1 decode
at 0.000s"), so `Mp4DemuxSource` into `Mp4FileSink` or `Mp4MuxTransform`
ended the run there. The muxer now holds a run of a track's first samples that
state the first one's decode time, each after the first shown later than
it, at most 17 of them. At the first decode time that advances it decodes
them back from it, each its stated duration before the next, which gives
back the decode times of the source file; the edit list starts the track
at its first frame, as the source's did. A tie once the decode times have
advanced is still refused, and so is every frame of a producer that
stamps nothing.

### Changed: `FMp4Mux` presents a derived B-frame stream with an edit list (#780)

`FMp4Writer` (so `FMp4Mux`, and a `DashSink` fed by it) gives an H.264
stream that states no decode times, such as Matroska input, derived ones,
moved on by the lead-in so that none is before zero. It moved the decode
times alone, so each B-frame decoded after it was shown: a negative
composition offset, in a version 1 `trun`, and no edit list. That is how
CMAF packagers write B-frames, but ffmpeg's mov demuxer delays such a track
by its most negative offset, so a player built on it (mpv, VLC, ffplay)
showed the picture behind its sound: ffprobe gave
`tests/fixtures/tiny_h264_bframes.mkv` remuxed this way a video start of
0.042333 where the source starts at 0. The composition times now move with
the decode times, so no offset is negative and the track's `trun`s are
version 0, and the init segment carries an edit list that takes the
lead-in back off: one edit, which starts the presentation the lead-in into
the track's media. It is the form `Mp4Mux` writes, and the two share its
box writer, now in the media crate (`parallax_media::mp4::with_edit_lists`).
ffprobe reads the remux's start as 0.000000, Firefox's MSE buffers it from
0, and `FMp4Demux` reads every frame back at its own presentation time.

A `trun` is now version 1 only when one of its offsets is negative, which
only a stream that states a decode time past its presentation time has; it
was version 1 whenever an offset was not zero. A stream that states its
decode times with positive offsets, such as a transport stream's B-frames,
so gets version 0 `trun`s, with the same offsets as before and no edit
list. One whose offsets are all zero, or whose SPS states no reorder depth,
is written as before.

**Breaking:** for a stream whose decode times it derives, `FMp4Mux` writes
other bytes: the init segment gains an `edts`, and the composition offsets
grow by the lead-in. The decode times `FMp4Demux` reads back from it are
the derived ones, the lead-in's before zero and so clamped to it, as
`Mp4Demux` reads an x264 MP4. `Mp4Mux` rebuilds that clamped lead-in
(#716), so the read-back still remuxes into `Mp4FileSink` or
`Mp4MuxTransform` with every frame at its own time.

### Fixed: `FMp4Mux` gives back first decode times a demuxer clamped at zero (#886)

`FMp4Writer` (so `FMp4Mux`, and a `DashSink` fed by it) took a decode
time equal to the one before it and closed that sample at a duration of
zero. A reordered stream decodes its first frames before it shows the
first, and a demuxer that counts from zero clamps their decode times
there. So an x264 MP4 with B-frames read by `Mp4Demux`, or a derived
B-frame stream that `FMp4Mux` wrote (#780) read back by `FMp4Demux`,
starts with two or three samples that state one decode time, and each but
the last was written lasting nothing. The writer now does what `Mp4Mux`
does with the same samples (#716). It holds a run of a track's first
samples that state the first one's decode time, each after the first shown
later than it, at most 17 of them. At the first decode time that advances
it decodes them back, each its stated duration before the next. Those
times are before zero, which a fragment's `tfdt` cannot say, so the
track's media timeline is moved on by the earliest, and the init segment
carries an edit list that takes it back off, as for a derived track.
ffprobe gives the x264 MP4 remuxed this way the source's packet times and
a start of 0.000000, and it decodes to the source's frames. A derived
stream muxed, read back and muxed again is written the same bytes both
times. The two muxers share the arithmetic, now
`parallax_media::reorder::tied_lead_in`.

The edit is in the init segment, so for a video track that states its
decode times the init segment now waits for the track's second sample, or
for the end of a tied run at its start, or for the end of the stream. No
fragment can end before then, and a stream whose first decode time is not
tied is written the same bytes as before. A video track that states no
decode times, such as an encoder's, cannot tie and does not hold the init
segment back. A tie that gives back no lead-in is written as before: every
frame shown at the time it is decoded, as from a producer that stamps
nothing, or a run longer than 17.

### Changed: a decode time nobody stated crosses the `@media` plane unstated (#720)

`FrameMeta`, the `@media` plane's attachment, leaves `dts_ns` out when the
DTS equals the PTS, and since #357 also when no DTS was stated.
`FrameMeta::to_metadata`, and so `ZenohSrc`, brought every absent one back
as the PTS, stated. A stream that states no decode times (Matroska, #650)
therefore arrived as one decoded in the order it is shown: written to MP4
on the subscriber, `Mp4Mux` and `FMp4Mux` took those times as stated and
ended the run at the first B-frame with "decode time went back". An absent
`dts_ns` now arrives as `ClockTime::NONE`, as the DTS a TS PES leaves out
does, and the muxers derive the decode times from the SPS as they do for
the same stream read from the file.

**Breaking:** a buffer that `ZenohSrc` delivers on the `@media` plane, or
that `FrameMeta::to_metadata` builds, carries `dts` = `ClockTime::NONE`
where it carried the PTS, whenever the publisher's DTS was unstated or
equal to the PTS. `Metadata::effective_dts()` gives the PTS. The wire is
unchanged. A DTS stated equal to the PTS cannot be told from one never
stated (the specification sends `dts_ns` only "if distinct"), so an H.264
stream whose SPS states a reorder depth and whose first frame is decoded
when it is shown now has its decode times derived on the far side rather
than taken as stated.

### Fixed: a buffer without a PTS no longer stalls a muxer's interleave (#557)

`MuxerSyncState` took a buffer's PTS as given, and `ClockTime::NONE` is
`u64::MAX`. An unstamped buffer became its pad's furthest point, which no
later buffer passed, so the pad always read as past the target. An
unstamped first buffer became the first target, which no interval
reached. `TsDemux` leaves the second access unit of a PES unstamped, so
`tsdemux ! tsmux` hit it. An unstamped buffer is now due with its
predecessor (it is queued at the pad's furthest point, zero before
anything was stated), and the first target is the first buffer's queued
time, so a mux whose inputs never state a time still starts.

### Fixed: a muxer judges an unstamped `DISCONT` at the next stated time, and places an unstamped buffer by its DTS (#678)

Two cases the #557 fix left in `MuxerSyncState`, where an unstamped buffer
is queued at its predecessor's PTS:

- A `DISCONT` buffer that states no PTS was judged at that inherited time,
  which is on the old timeline. A pad that jumped back was read as not
  having moved, so its new timeline was merged ahead of the other pads'
  old tail. A pad joining a break the others had written carried its old
  high-water mark onto the new timeline, where it held the pad for the
  whole span of the jump. The flag is now judged at the pad's next stated
  time, as if that buffer carried it. The unstamped buffers before it stay
  on the timeline the pad is on. `TsDemux` flags the first access unit
  after a timeline change, stamped or not.
- An unstamped buffer that states a DTS had that DTS checked against the
  inherited PTS, so a later one was ignored and the buffer went out at its
  predecessor's time, ahead of other pads' buffers that decode before it.
  It is placed by its DTS again. It is still due with its predecessor.

### Fixed: a muxer reads a buffer that states only a DTS as stating a time, and judges a break only against pads that have stated one (#760, #761)

Two cases in `MuxerSyncState`, the sync state under `TsMuxElement`, where a
pad's time was read wrongly. No in-tree producer emits either; `AppSrc` or
a plugin can.

- A buffer that states a DTS and no PTS was placed by its DTS (#678) but
  queued at its predecessor's PTS, so it was due in an interval ahead of
  another pad's buffer that decodes before it. A `DISCONT` on it waited for
  the pad's next stated time, so the buffer stayed on the old timeline
  while its DTS, a time on the new one, placed it ahead of the other pads'
  old tail. A DTS now counts as a stated time, since no frame is shown
  before it is decoded: the buffer is judged at it, and due at it, or at
  its pad's last time where that is later. It raises the pad's last time.
  `TsMuxElement` moves its sync target to the DTS when such a buffer opens
  a break, and stamps an output buffer with the time its first access unit
  states, its DTS where it states no PTS, so the buffer flagged `DISCONT`
  carries the new timeline's time to `HlsSink`.
- A started pad that had pushed only unstamped buffers counted as being
  at zero when another pad's `DISCONT` was judged. A video pad restarting
  at 1 s from 10 s was then read as a gap on one pad, and the jump was
  written with no discontinuity. Such a pad is now left out of the
  judgement, and with no pad that has stated a time the flag is taken at
  its word. Behind a written break, the "left behind" warning now counts
  from the first time such a pad states, not from zero.

### Fixed: a Matroska seek lands only on the video track's cues (#555)

`MkvDemux` read every cue point as a video keyframe, whatever track it
indexed. mkvmerge writes cues for subtitle blocks, among others. On those, a
forward seek could land on a subtitle cue and report it as the landing.
Every track's skip floor went there while video waited for its next real
keyframe, and reverse playback scanned that cluster for a keyframe that was
not in it. The cue table now holds only the cues on the video track being
played (`CueTrack`), or every cue when there is no video. A cue that names no
track is still used. A kept time still lands at the smallest cluster any
track's position at that time names, so one landing covers every track. A
file whose cues name only other tracks now seeks without an index, as a
cue-less file does.

### Fixed: a hostile fragment can no longer make the fMP4 demuxer stage unbounded memory (#548)

`FMp4Demux` copied every sample a fragment listed out of the fragment's
`mdat`, with nothing to bound the bytes. A run may list half a million
samples, and each run states its own data offset, so every sample could name
the whole `mdat` again. One fragment from a server staged the `mdat` once per
sample. A fragment's samples together may now take at most what its `mdat`
holds, counted as they lie in it. Samples past that, and empty samples, are
counted as bad and dropped.
The parameter sets put in front of entry points get a budget of the same
size, except that each track's first entry point in a fragment always
carries them: a tiny keyframe with large sets is legal, and nothing before
it may have delivered them. A real fragment never meets either limit.
Staged samples wait while there is no room downstream, and fragments that
arrived meanwhile staged on top of them without limit. Past 64 MiB staged, a
new fragment is now dropped (`FMp4DemuxStats::dropped_fragments`), and each
pad's next unit is flagged discontinuous, so the decoder takes up the
stream at the next keyframe.

**Breaking:** `FMp4DemuxStats` (`parallax-pipeline-media`, re-exported by the
engine) has a new public field, `dropped_fragments`. The struct is
`#[non_exhaustive]` now (#648): build one from `default()`.

### Fixed: an fMP4 sample over its `mdat`'s header is refused, and the staging budgets count the payload (#723)

`FMp4Demux` resolved a fragment's sample offsets against the whole `mdat`
box, header included. A sample whose data offset pointed into the 8-byte
header (16 with a 64-bit size) was staged with header bytes (the box's
size and type) at its front, and an AV1 or AAC track passed them to the
decoder as they were. The per-fragment budgets (#548) were also 8 or 16
bytes larger than the data the `mdat` holds. Only the payload is read
now: such a sample is refused as lying outside its fragment's data and
counted in `FMp4DemuxStats::bad_samples`, and both budgets are the
payload's size. Real fragments, whose samples lie in the payload, are
unaffected.

### Fixed: opening an MP4 leaves its reader where it was; an oversized `mvex` is said (#616)

Two loose ends of the fragment scan (#551). Opening a fragmented MP4 took
the file's length by seeking to the end, after the scan that rewinds the
reader, and left the reader there. Nothing read from the wrong place, since
every sample read seeks first, but the next caller should not have to know
that. The length is now taken once, and the reader is put back where it
was. The `mvex` was read up to the `moof` cap (16 MiB) and silently cut
there. Now only its `trex` boxes are read, with their own cap (64 KiB, two
thousand tracks), and anything else in it is stepped over by its header, so
a large box cannot hide them. A warning says when track defaults past the
cap are not read.

### Fixed: the TS demuxer reads a stream that stops sending delimiters after a break (#556)

Once a video PID had shown an access unit delimiter, the demuxer cut units
only at delimiters, and after a loss no unit opened until the next one.
Some streams stop sending delimiters at a splice, such as an advertisement
from another muxer or a playlist segment from another encoder. On those,
every PES after the loss or the join was dropped for good. A break (a
continuity error, a counter restart at a join, a new stream on the PID) now
forgets that the stream delimits, and a stream that does delimit says so
again at its next delimiter. Until it does, a PES with no delimiter is taken
whole only if it opens an access unit: on a parameter set, an SEI, or the
first slice of a picture. The tail of a picture split over PES packets,
whose head the break took, is dropped as before. After 64 such PES in a row
the stream is taken to have stopped delimiting, and its PES are taken whole.

### Fixed: a video PES that never ends no longer grows the TS demuxer without limit (#549)

A video PES states no length and ends only when the next one on its PID
starts. A stream that never started another one, or a damaged stream, grew
the demuxer's buffer for as long as it ran. Past 32 MiB the PES is now
dropped with a warning and its remaining packets are ignored up to the
next PES.

### Fixed: `HlsSink` keeps a segment that left the live playlist until no client can still ask for it, and logs a file it cannot delete (#748)

When a live window slid, `HlsSink` deleted the oldest segment's file at
once, before it wrote the playlist that no longer listed it. A client that
had just read the previous playlist and started at its oldest segment
asked for a file that was gone. The file now stays for
`playlist_length + 1` more segments — RFC 8216 §6.2.2 keeps a removed
segment available for its own duration and that of the playlist that
listed it, which this count meets when the segments are equally long (a
segment longer than those after it, such as a force-cut one, goes sooner)
— and it is deleted only after a playlist has been written, so a cut
whose playlist cannot be written deletes nothing. A file that could not be
deleted was passed over in silence; it is logged now (`warn!`), unless it
was already gone. A live output directory holds `playlist_length + 1` more
segment files than before, and those still kept when the stream ends stay
there.

### Fixed: `DashSink` numbers a slid window from its first segment, and a static manifest keeps every segment (#553)

`DashSink` wrote `startNumber="1"` whatever it listed. Once a live window
slid past its first segment, clients asked for `chunk_000001.m4s`, which
was deleted by then, and got 404s. The window also slid for a static
manifest (`is_live: false`). With the defaults, a recording listed and
kept only its last five segments. `startNumber` is now the first listed
segment's number; only a live stream slides; and the final segment counts
against the window like the others (`finalize` used to list it beyond it).

A segment that leaves a live window now keeps its file for one window
more, and the live manifest states `timeShiftBufferDepth` (the window's
span). The file was deleted before the manifest that drops it was written,
so a client told to start at the oldest segment could find it gone.

### Fixed: `DashSink` says where its timeline starts, writes equal segments as one line, and logs a file it cannot delete (#669, #680)

`DashSink` wrote each segment's `S@t` from the fragment's own timestamp,
but no `presentationTimeOffset`, so presentation time zero was timestamp
zero. A stream whose first timestamp was 3600 s (a TS remux that does not
rebase, a recording begun after a seek) listed every segment after a
static presentation had ended, and a live one an hour after its
`availabilityStartTime`. The `SegmentTemplate` now states
`presentationTimeOffset`, the first segment's start (`0` for a stream that
starts at zero), and a live window that slides past that segment keeps it.

A static manifest lists every segment and is written again at every cut,
and it wrote one `S` per segment: 21,600 lines a Representation for a day
of four-second segments. Segments of one length, back to back, are now one
`S` with a repeat count (`r`). A segment of another length, or one that
does not start where the run ends, starts a new `S` with its own `t`.

A live stream that ended before its first segment wrote
`timeShiftBufferDepth="PT-0.000S"`; the attribute is left out now. A
segment file that could not be deleted when it left the live window was
passed over in silence; it is logged now (`warn!`), unless it was already
gone.

### Fixed: `DashSink` says when a live stream ended and when it began, and starts a Period at a break in the timeline (#749, #750, #751)

A live sink's last manifest, the one `finish()` writes, was still
`type="dynamic"` with a `minimumUpdatePeriod` and no duration, exactly
like a running one: ffmpeg, reading a finished live output, went on asking
for the segment after the last listed one, and the one after that. The
last manifest is now `type="static"` with its `mediaPresentationDuration`,
as ffmpeg's own DASH muxer writes it, the counterpart of `HlsSink`'s
`#EXT-X-ENDLIST`.

`availabilityStartTime` was the wall clock when the sink was built, so
every segment was announced as long before it was written as the pipeline
took to start; a client that finds the live edge by that clock asked for
segments that were not there. It is now the wall clock when the first
media buffer arrives, to the millisecond (it was written to the second).

A timeline that went back (#355) was written into the one Period there
was, before its `presentationTimeOffset`, where a client cannot place it,
and a buffer flagged `DISCONT` was not read at all: a jump forward
stretched the segment before it over the gap. Both now end the segment
and start a `Period` with its own `presentationTimeOffset`, starting
where the one before it ends (live, no sooner than its first buffer
arrived), as `HlsSink` writes `#EXT-X-DISCONTINUITY`. A static
`mediaPresentationDuration` is where the last Period ends. A live window
drops a Period once it lists none of its segments. ffmpeg's DASH reader
plays only one Period, the last, so it plays such a manifest from its last
break.

### Fixed: `HlsSrc` refuses a 206 that does not start where its byte range was asked to (#753)

`HlsSrc` makes its own segment and init-segment requests, and it read only
the total of a 206's `Content-Range`, never where its bytes start. A
segment that is a byte range of a larger file (#371), a byte-range
`EXT-X-MAP`, or an LL-HLS answer asked for again from where it stopped,
answered by a 206 that starts somewhere else or has no `Content-Range` at
all, was forwarded as the bytes asked for: the stream was shifted, or a
resumed answer played the head of its segment twice, and nothing was said.
A 206 is now held to the rule `HttpSrc` follows since #670, one function
for both: one that starts elsewhere is refused, and so is one that does not
say where it starts, unless the range starts at byte zero. A refused answer
is retried as a failed request is. Once the retries are spent the segment
fails (skipped with a warning when live, fatal on demand), or an answer
that resumed one ends it where it was cut and the next segment starts
discontinuous; an init segment fails as before, by name. Against a server
that leaves `Content-Range` out of its 206s, a byte range that starts past
byte zero no longer plays.

### Fixed: LL-HLS edge cases from #602's reviews (#608)

- A playlist with both a Twitch prefetch and an LL-HLS `PART` preload hint,
  and no part listed after its last segment, got both: the prefetch took
  the next sequence number, and the hint opened a segment in progress one
  sequence further on. `MediaPlaylist::promote_hints` now counts a `PART`
  preload hint as the segment in progress it becomes, so the two are
  exclusive whichever is promoted first. Both look at the first `PART`
  hint that has a URI: `promote_preload_hint` took the first `PART` hint,
  and gave up on one without a URI.
- A blocking reload stripped every `_HLS_` query parameter from the
  playlist's address, including one the address came with. Only the
  directives a reload adds (`_HLS_msn`, `_HLS_part`, `_HLS_skip`) are
  stripped now.

### Fixed: numbers a playlist or a Matroska file chooses no longer overflow (#559)

- An `#EXT-X-MEDIA-SEQUENCE` near `u64::MAX` overflowed the segments'
  sequence numbers, `end_sequence()` and `HlsSrc`'s count past them: a
  panic in a debug build, a wrap in a release one. A media sequence above
  2^62 is refused as a parse error (real ones are a counter or a Unix
  time).
- `parse_date_time` takes a four-digit year. An absurd year overflowed its
  `i64` day count.
- A Matroska backward seek answered `cue time * TimestampScale` unchecked.
  It saturates now, as block times already did.

### Fixed: an HTTP range answer is checked against the request, and a short answer is continued (#579)

`HttpSrc` and `HttpCacheSrc` took a 206 as the bytes from the position they
asked for, without reading where its `Content-Range` starts. They also took
a body that ended short of the stated total for the end of the resource.
HTTP lets a server answer a different or a shorter range, and then the
stream was shifted or cut short without a word, and the cache recorded the
wrong bytes at the requested offset. A 206 that starts somewhere else is
now refused with an error (the `bytes` unit read in any case). A body that
ends short of the total, or whose connection drops after bringing
something, is continued with a request from where it stopped. The answer
must state the same total: a resource that changed size while it was read
is an error, not two versions joined. An answer that brings nothing at all
is an error, not a loop.

### Fixed: an HTTP 206 that does not say where its bytes start is refused past byte zero (#670)

`HttpSrc`, `HttpCacheSrc` and `HttpReader` refused a 206 whose
`Content-Range` starts somewhere other than the byte asked for (#579), but
a 206 with no `Content-Range`, or one whose start could not be read, was
still taken for the bytes asked for. After a seek, a server that answered
with the whole resource that way shifted the stream, and the cache stored
those bytes at the wrong offset. Every request asks for one range, and HTTP
requires the 206 for one range to say which bytes it carries, so past byte
zero that answer is now an error, like one that starts elsewhere. The
continuation of a short answer was refused already, but by an error saying
the resource had changed size; the error now says what is wrong.

From the first byte the body of such an answer is still read, as a 200's
is, but it no longer counts as support for ranges, even when the server
also sends `Accept-Ranges: bytes`: `HttpSrc` and `HttpCacheSrc` are not
seekable against it. `PipelineHandle::seek` refuses a seek up front, where the
source would otherwise accept it only to refuse the server's answer, and
end the run. That includes a seek into `HttpCacheSrc`'s cache, which
worked before: as with a server that refuses ranges outright, the cache is
now reached only by a seek sent with `send_event_upstream`. `HttpReader`
reads such a file front to back when the answer still states a total
(`Content-Range: bytes */N`), and refuses it at open, as before, when it
does not.

### Fixed: `audioconvert` mixes a channel conflict, and the audio converters declare what they emit (#653, #654, #693)

Negotiation covered a channel-count conflict, such as a mono source into a
device pinned at stereo, with an `audioconvert`. That element converted
sample formats only, so the mono bytes reached the device unchanged and
played as stereo at twice the speed. `AudioConvertElement` now mixes mono
into stereo and stereo into mono (`with_output_channels`, parse property
`out-channels`), and the planner tells it the sink's count. The planner
inserts it for a channel conflict only between mono and stereo: any other
(5.1 into stereo) fails `prepare()` with no common format, since no inserted
converter mixes it. Given another count by hand, `audioconvert` fails at the
first buffer, naming `audiodownmix`, and never passes it through.

The caps of both converters did not say what they emit. `audioconvert`
declared Fixed(0 Hz, 0 channels, S16) on both pads, so one placed by hand
next to a pinned source or sink conflicted, and `prepare()` failed under
`Deny` asking for the converter already there. `audioresample` pinned its
input to the rate, channels and format it was built with, and declared F32
out while it emits the input's format, so an auto-inserted one left an
F32 → S16 conflict pending that did not exist. Each now takes any rate,
channel count and sample format, and declares only what it sets:
`audioconvert` its output sample format (and channel count, when set),
`audioresample` its output rate. A per-link declaration cannot say "the
input's", so an explicit resampler between an F32 source and an S16 sink
is no longer refused at negotiation; an `audioconvert` is what that link
needs, as before. For the same reason an `audioconvert` placed by hand
between ends that disagree on rate, or on channels without
`out-channels`, is not refused either: it passes those through. An
auto-inserted one is always told the sink's count. What such a link
carries says what it is, and `AlsaSink`, which writes its bytes as they
come, now refuses a buffer that states a rate, channel count or sample
format its device does not play, naming both, instead of playing mono at
double speed or F32 as noise. `PipeWireSink` opens its stream in the
format the first buffer states.

**Breaking:** `AudioResampleElement::with_channels` and
`AudioConvertElement::with_channels` take a `u16`, the type of
`AudioFormat::channels`, and are the count for a buffer that states none.
A `channels=` parse property above 65535 is a parse error; `audioresample`
used to wrap it, declaring 4464 channels for 70000 (#693).

### Fixed: an `audioconvert` planned for a channel conflict alone keeps the sample format (#741, #777, #740, #744)

When negotiation covered a channel conflict with an `audioconvert` and
neither end pinned a sample format, the converter kept its default output,
F32. A mono S16 stream into a stereo sink that takes any format was mixed
and also turned into F32, which nothing asked for. `AudioConvertElement`
can now keep the input's sample format (`keep_input_format()`): it then
only mixes, and its output caps leave the sample format open. The planner
builds it that way when neither end pins one, and an `audioresample`
chained behind it for a rate conflict reads a buffer that states no format
as the converter did. `AudioConvertElement::new()` and the parse element
`audioconvert` without `to=` still convert to F32. The
`AudioConvertElement` row of docs/elements.md named `AudioDownmix` where
the error it describes names `audiodownmix`; it names both now.

**Breaking:** `parallax_media::converters::AudioConvert::new` (re-exported as
`parallax::converters::AudioConvert`) no longer takes a channel count,
which it never used, and returns the converter instead of a `Result`, since
nothing in it can fail any more. `AudioConvertElement` still refuses a
stream of 0 channels.

### Fixed: a planned `audioconvert` never mixes on a guessed channel count (#742, #778)

Two holes the channel mixing of #653 left in the planner. On a link that
needs an `audioconvert` anyway (for its sample format, say), a buffer that
states no format was read as the source's first listed channel count (as
stereo, for a source that takes any), and mixed from that guess to the
sink's count. A stereo stream from a source declaring 1 or 2 channels was
read as mono, and every sample doubled on its way into a stereo device; a
6-channel stream from a source declaring any count failed at the first
buffer ("cannot mix 2 channels into 6") on its way into a 6-channel one.
Such a buffer is now assumed to have the one count both ends agree on,
when there is one, so a stream the sink already takes is converted and
never mixed; that includes a source declaring any count into a mono
device, whose unstamped stream was averaged in pairs as if it were stereo.
A source that pins one count is still mixed from it where the ends
disagree, and a buffer that states its format is read as it says.

A channel conflict counted as mixable when the source *could* be mono or
stereo, so a source declaring 1 or 6 channels into a stereo device got an
`audioconvert` that failed on the first 6-channel buffer. It is planned now
only when every count the source declares is mono or stereo and the sink
takes mono or stereo; `prepare()` refuses the rest, as it does 5.1 into
stereo. A sink that lists several counts, such as 6 or 2, is mixed into
the one the converter can produce instead of the first it lists, which
failed with "cannot mix 1 channels into 6".

### Fixed: `audioconvert` and `audioresample` read their input from the buffer and state their output (#568)

Both elements took their input format and rate from the constructor, and
copied the input's `Metadata.format` onto their output. `PipeWireSink`
trusts the buffer's format over its pinned one, so an `audioconvert`
inserted to turn F32 into S16 was played as F32, and an `audioresample`
from 44.1 to 48 kHz was played at 44.1. Each now reads the input's
`AudioRaw` from the buffer, using the constructor values only for a buffer
that states none, and rebuilds its converter when the input changes. The
output is stamped with its own `AudioRaw`: the output sample format, or the
output rate.

### Fixed: the audio converters scale a sample the same way in and out (#584)

`AudioConvert`, the channel mixer and the resampler read an integer sample
as `v / 32768` and wrote it as `v * 32767`, so every conversion moved
samples. S16LE → S16BE turned 32767 into 32766 and -32768 into -32767. One
pair of functions now reads and writes for all three, by the same power of
two both ways. A byte-order-only conversion and a widening one (and the way
back) are bit-exact. -1.0 is now written as the most negative sample
(-32768, it was -32767). A float output is no longer clamped to ±1.0, so a
float stream past full scale keeps its peaks; that includes the resampler's
cubic kernel (`ResampleQuality::Medium`, the default), which clamped while
the linear one did not.

### Fixed: `PipeWireSink`'s clock is exact at a coarse quantum: no late frames at start-up or across a pause (#611)

At a 170 ms graph cycle (`node.force-quantum=8192`), the clock the sink
provides read behind and then stepped forward. Paced video dropped frames:
two at start-up and five across a pause.

- **Silence counted as content.** A report computed `handed − ahead`, so
  silence in flight (the padding of a short first quantum, the silence of a
  pause) counted as content. The sink now records each buffer it hands the
  device (where it starts, its silence, its content). A report maps the
  device's position to content exactly. A report taken in silence is dated
  when the content resumes, so the clock holds through the silence and runs
  from there; with nothing after it (an underrun) the clock stalls.
- **Padding goes first.** A short quantum is padded at the front, so its
  audio runs on into the next quantum without a gap.
- **The pause takes the tail back.** What the graph already held when the
  pause came plays out after the clock froze, and a stream flush cannot
  recall it. The first paused cycle now rewinds the FIFO's ring to the
  frozen position (the ring keeps what the graph holds behind its head). The
  tail plays again after the resume and the clock does not step. The cost is
  hearing up to a quantum plus the graph's delay twice.
- **The resume holds the clock** until the first report after it, rather
  than interpolating from a report taken before the pause. The paused flag
  comes down only after the clock is unfrozen and stalled, so no report can
  land in between.
- **Records are kept until heard.** A report reads the device's position
  through every buffer it may still be playing, up to 256 of them, where
  sixteen did not cover a Bluetooth sink's delay at a small quantum. A
  position before the stream's first frame is silence, so a first quantum
  the queue filled no longer starts the clock a cycle early.

### Fixed: `PipeWireSink` says so when PipeWire gives no time report, and its clock still runs (#612)

The process callback read `stream.time().ok()` and dropped the error. If
the time report never came, the position was never updated, the master
clock read zero until shutdown, and paced video waited on it with nothing
in the log. Until a stream's first report, its clock now counts the audio
handed to the graph instead, which runs at the rate the graph takes it,
ahead of what is heard by the graph's latency. A pause, a seek and a new
stream treat that count as they treat a report. After 32 cycles of audio
with no report the sink warns, once per stream, from its own task.

### Fixed: `PipeWireSink` queues audio in a ring, not a `Vec` per buffer (#605)

`consume` copied every buffer into a new `Vec<u8>` of its size, and a
filled gap or a rate other than 1 into a `Vec` of silence: one heap
allocation per buffer, the size of the payload, against the allocation
rule. The FIFO is now a byte ring allocated when the stream is configured
(twice the queue limit at the longest cycle a default graph runs, 8192
frames at 48 kHz) and grown only by a graph configured past that.
Silence is written into it directly. `enqueue` pushes in pieces of at most
the queue limit, so a second of gap does not grow the ring to a second.

### Fixed: PipeWire capture keeps its timeline across a new rate and a clock that restarts (#609)

Two timing cases left from #607's review. An audio grant that changed the
sample rate mid-stream converted every frame counted so far at the new
rate, so an unstamped stream's PTS jumped. The count is now re-based to
where the old rate ended. A video stamp behind the last one (PipeWire's
clock restarting after a device change or a suspend) clamped to zero, and
every frame after it was stamped zero. The timeline now goes on a frame
after the last one, with a warning, as audio has done since #607. A stream
with no fixed rate goes on by the time between the two frames' arrivals.
A stamp less than a frame behind (and less than 50 ms) is jitter, not a
restart, and is left as it is.

### Fixed: the RTP jitter buffer reorders for the whole stream, and a late packet no longer stops it (#562)

`RtpJitterBuffer` had three faults:
- A packet from before a sequence wrap that arrived after it was keyed
  65536 ahead, and left minutes later in the middle of other data. It is
  now placed in the cycle before, as RFC 3550 A.1 does.
- The wait for a missing packet was counted from the stream's first
  packet. Once `latency + max_dropout` had passed, every gap was given up
  the moment it appeared, so nothing was reordered after start-up. A gap is
  now waited for `latency_ms` from when it was first seen.
- A late packet was, by default, inserted below the output, where it
  stopped the output at the next gap. It is now dropped and counted.

More than `max_packets` waiting now gives up the oldest gap instead of
throwing away the packet that would have gone out next.

Placing packets across the whole stream needs to know when the stream is
another one. A packet 3000 or more ahead of the highest received, or
further back than the reorder window, is a jump (RFC 3550 A.1): it is held,
and if four more jumped packets close to it come with none of the stream's
own between them, the sender restarted its numbering (#659). The old
stream's packets then go out in order, and the new one starts from scratch.
Otherwise the jumped packets were strays and are dropped. A packet from
another SSRC starts a new stream at once. The start of the stream moves
back to an earlier packet only while nothing has gone out, including through
`AsyncJitterBuffer::recv`. `get_loss_info` counts late packets as received,
and its range follows the start when it moves back.

**Breaking:**
- `JitterBufferConfig::drop_late`, `with_drop_late` and the factory's
  `drop-late` property are gone: a late packet is always dropped, since it
  can no longer leave in order.
- `max_dropout_time_ms` and `with_max_dropout_time_ms` are gone: the wait
  for a gap is the latency. So `latency-ms=0` no longer reorders at all: a
  gap is given up at once, and the packet that fills it is late. It used to
  wait a second regardless.
- `JitterBufferStats` has a new public field, `source_changes`. A jitter
  buffer orders one source: interleaved SSRCs restart it at every packet,
  so demultiplex them first. A repeating change is warned about.
- `RtpJitterBuffer::push` and `AsyncJitterBuffer::push` return an `Output`
  with every packet that may leave, not one `Option<Buffer>` that left a
  backlog behind.

### Fixed: the RTP jitter buffer takes no stale pair for a restart, and measures its jitter (#659, #660, #757, #758)

`RtpJitterBuffer` took a jump in the numbering followed by the next number
as a sender that had restarted its numbering, the rule #562 brought in (earlier
in this release). A delayed burst of two stale packets, further back than the
reorder window, looks exactly like that: the real stream was flushed, the
stale pair went out after newer packets as a new stream, and the stream's
own next packet then joined it across a gap counted as lost, or restarted
it a second time. A restart now takes five jumped packets with none of the
stream's own between them, as GStreamer's jitter buffer also waits for
several; a shorter run is dropped and counted in `packets_dropped`. The
five need only be different numbers in a stretch of ten, so a genuine
restart's first packets may arrive out of order, copied or with gaps (up to
five numbers missing among them): they wait for the fifth, and then start
the new stream as they arrived, its start-up counted from the first of them
(#659).

A sender that restarts to a number within the reorder window below the
highest received, or up to four beyond it, is still not seen as a restart,
as in RFC 3550 A.1: its packets are dropped as late until they pass the old
highest. The `RtpJitterBuffer` docs now say so (#660).

`stats().jitter_ms` was never computed, so it read 0.0, and the clock rate
(`with_clock_rate`, the factory's `clock-rate`) was stored and never read.
`jitter_ms` is now the RFC 3550 A.8 interarrival jitter of the current
stream, its timestamps read at the clock rate; a new source or a restart
starts it again from zero. **Breaking:** `rtpjitterbuffer clock-rate=0` is
refused at parse time, since a zero rate reads no timestamp (#757).

`AsyncJitterBuffer`'s docs said it released packets on tokio timers. It has
none: `recv` returns what may leave now, or `None` at once, without the
start-up wait `push` keeps. The docs say so now, and that a stream which
stops behind a gap keeps its packets until the next `push`, a later `recv`
or `flush` (#758).

### Fixed: an RTSP session's timestamps no longer jump to Unix time at the first Sender Report (#564)

`RtspSrc` mapped RTP time relative to the session's origin until a Sender
Report arrived, then to nanoseconds since 1970. Senders send their first
report a few seconds after PLAY, so every session's first seconds were on one
timeline and the rest some 56 years later, with no `DISCONT` and no new
segment. A paced sink waited decades for the next frame, and a recording got
a 56-year gap.

The session's first buffer out, whichever of `next_buffer` or `next_frame`
pulls it, now decides the timeline for the whole session. Frames dropped
before it (joining mid-GOP, `next_buffer`'s keyframe gate drops them)
decide nothing. If that buffer's stream already had a report, every
timestamp is a wallclock, and a stream still without its own report is
dropped until it has one. Otherwise every timestamp stays relative. Later
reports are still kept in `StreamInfo::sender_report`, and
`RtspSenderReport::to_unix_nanos` maps with them. A reconnect keeps the
session's timeline: on a wallclock session each stream's frames wait for
the new connection's first report, one RTCP interval, instead of the
session going relative for good.

Frames dropped for want of a report are counted in the new
`RtspStats::frames_unanchored`. `frames_dropped` still counts only frames
shed for a full output arena. A count that keeps rising means a stream's
RTCP never arrives, which `RtspUnknownRtcpSsrc::Drop` can cause.

**Breaking:** `RtspStats` has a new public field, `frames_unanchored`. The
struct is `#[non_exhaustive]` now (#648): build one from `default()`.

### Fixed: a corrupt Opus packet, or a datagram that is not RTP, no longer ends an RTP run (#561)

`RtpOpusDepay` returned an error on a payload it could not read, and so did
`AsyncRtpSrc::recv` on a datagram that did not parse as RTP. In a pipeline,
an element's error ends the run, so anyone who could send one datagram to
the port could stop it. Both now drop the packet, count it (`errors`,
`packets_dropped`) and warn at a falling rate, as the H.264, H.265, VP8 and
VP9 depayloaders already did. `RtpSrc` does the same since #572.

### Fixed: an idle network source can be stopped (#572)

`UdpSrc`, `UdpMulticastSrc`, `RtpSrc`, `TcpSrc` and `UnixSrc` waited for
data, or for a connection, in a socket call with no timeout. The source task
checks `stop()` only between `produce` calls, and `abort()` cannot cancel a
task inside a syscall. So with nobody sending, neither `stop()` nor
`abort_and_wait()` ever returned. Each now waits at most 100 ms in one
`produce`, whatever the read timeout of a `TcpSrc` or `UnixSrc` (#640), and
a client-mode `TcpSrc`'s connect too (#639). A listener waits for a
connection by polling, not in `accept()`. An idle source answers
`WouldBlock`, except where the timeout already meant something else:
`UnixSrc` still sends its `TIMEOUT` heartbeat, and `TcpSrc` now ends the run
with an error that says how long it heard nothing (before, the bare I/O
error ended it).

Related problems fixed on the way:
- `RtpSrc` received each datagram into a `Vec` and copied the payload out.
  It now receives into the slot the buffer leaves in, and reads the header
  in place.
- A malformed RTP packet was an `Err`, which ends the run. It is now dropped
  and counted.
- `UnixSrc` and `UdpMulticastSrc` panicked when added without an arena, as
  `fdsrc` did (#558). They now have arenas of their own.
- A read timeout of zero, which `set_read_timeout` refuses with an error,
  is now taken as 1 ms.
- `UnixSrc` reads at most its `buffer_size` (`with_buffer_size`, 64 KiB by
  default) per buffer, into memory the pipeline supplies as into its own
  arena. Into supplied memory it used to read as much as the buffer held.

### Fixed: a network source stops within 100 ms while it connects or under a long read timeout (#639, #640, #655)

#572 bounded each sync network source's wait, but two waits stayed long.
A client-mode `TcpSrc` connected with a blocking `connect()`, which against
a host that does not answer waited out the kernel's SYN retries, about two
minutes. And a caller's read timeout was the wait itself, so a `UnixSrc`
heartbeat or a `TcpSrc` read timeout of 30 s meant `stop()` and
`abort_and_wait()` could take 30 s. Now neither holds a `produce` call
longer than 100 ms. The connect is one non-blocking handshake followed
across calls, so a slow one still completes and a refused one still fails.
`UnixSrc`'s heartbeat and `TcpSrc`'s end of the run come once the peer has
been silent for the timeout, measured across calls. The read timeout of
`UdpSrc`, `RtpSrc` and `UdpMulticastSrc` meant nothing more than the wait,
and is gone (#762). A timeout too long for a `timespec`, such as
`Duration::MAX`, no longer fails the wait with `EINVAL`.

`AsyncRtpSrc` counted a packet lost to a full output arena in
`packets_dropped`, the count of datagrams that are not RTP, so the
not-RTP warning's rate and the number in it were off. Those losses have a
counter of their own, `RtpSrcStats::packets_no_slot`, and `RtpSrc` now warns
of a datagram that is not RTP as `AsyncRtpSrc` does. **Breaking:**
`RtpSrcStats` has a new public field. The struct is `#[non_exhaustive]`
now (#648): build one from `default()`.

### Fixed: a client-mode `UnixSrc` stops while the server's accept queue is full (#763)

A client-mode `UnixSrc` (`unixsrc path=…`) connected with a blocking
`connect()`. Against a server that had stopped calling `accept()` and
whose accept queue was full, that call waited for room for as long as the
server kept it full, and `stop()` and `abort_and_wait()` waited with it:
the source task checks for a stop only between `produce` calls. The
connect now waits at most 100 ms in one `produce` and is tried again on
the next, so it still goes through the moment the server makes room. A
socket nobody listens on, or a path with nothing there, still fails the
run at once.

### Fixed: zenohsrc's stream timeout ends a silent stream even with a shorter heartbeat (#576)

`ZenohSrc` armed the shorter of `with_timeout` (the heartbeat) and
`with_stream_timeout` afresh in every `produce`, and kept no record of the
last sample. With a heartbeat shorter than the stream timeout, the heartbeat
fired every time and the stream timeout never did, against its own doc. The
stream timeout now runs from the last sample, across heartbeats. It is wall
time from the last sample the source took off its receive queue, so a pause
of the receiving pipeline counts toward it (#672): a sample published during
the pause is waiting when the pipeline resumes and is taken first, and only a
publisher silent for longer than the timeout ends the stream.

### Fixed: VA-API decoders share one display and no longer crash each other (#733)

Every `VaapiDecoder`, and every `vaapi_available()`, opened a VA display of
its own, and the last user of each terminated it. With decoders built and
dropped on several threads at once, one display's `vaTerminate` could run
while another thread was inside `vaCreateConfig` on its own display, and the
iHD driver took the process down with a SIGSEGV. The VA-API tests hit it
now and then under `cargo test`; with a test that builds and drops decoders
on eight threads, the test binary crashed in 47 runs of 100. Two pipelines
decoding on the GPU, or a probe while a decoder was dropped, had the same
window. The process now has one display: `VaDisplay::open` initialises it
on first use and from then on returns a handle to it, on any thread, and
nothing terminates it. A failed open is not remembered, so the next call
tries again.

**Breaking:** `VaDisplay::open` no longer opens a display of the caller's own.
It returns a handle to the process's display, which stays initialised (its
driver loaded, its render node open) until the process exits, after every
decoder is gone. `VaDisplay` is now `Clone`.

### Fixed: the VA-API frame pool follows the output budget when its frames travel (#575)

On a dma-buf link the decoded surfaces ride the pipeline, but the pool held
the codec's references plus a fixed six. At the default link capacity a VP9
pool (8 references) ran out before the link filled, so the decoder never
felt back-pressure. Its input queue then reached its bound, and the run
ended with "the frame pool … is too small". When the frames travel, the
pool now reserves the references plus what the executor's budget says the
graph holds, never fewer than six. It is not clamped by memory as an arena
is: an arena that runs out sheds a buffer, but a decoder cannot decline
its input, so a pool smaller than the graph ends the run (an 8K frame is
50 MB, and the arenas' 512 MiB ceiling affords ten). A pool past that
ceiling is reported in a warning; a smaller `channel_capacity` lowers it.
With a readback copy it stays at six.

### Fixed: a dry VA-API frame pool grows instead of ending the run (#664)

On a dma-buf link the decoded surfaces travel, and since #575 the pool
reserves what the executor's budget says the graph holds. That budget is a
floor, not a guarantee: a consumer that keeps more decoded frames than its
`retained_buffers()` declares (an application holding the frames it pulled
from an `AppSink`, say) still ran the pool dry. The decoder cannot decline
an access unit, so its input queue filled and the run ended with "the frame
pool … is too small". When the queue fills now, the decoder first retries
what is queued, since downstream may have let frames go since the last call
(the old check came before that retry). If the pool is still dry, it grows
by the queue's depth, with a warning, up to twice what the budget sized.
Past that the run ends with an error that says something downstream keeps
more frames than it declares. A readback link keeps the error, since a
copied frame is back in the pool at once.

`VaapiDecoder` also hands over every frame it has finished with the call
that finished it, where it gave one per call. After a stall the frames it
decoded at once stayed in its queue until the end of the stream, each one
holding a surface and arriving that many frames late. On a readback link a
frame that finds no free slot in the output arena, once others have left,
waits in the decoder for the next call.

### Fixed: a VA-API decoder's flush hands over the whole end of the stream (#728, #731, #788)

`VaapiDecoder::flush` lost the tail of a stream in two ways, and said so
in a log line at most:

- On a dma-buf link, access units still queued behind a dry frame pool
  were offered to the decoder once. Nothing lets a frame go during a
  flush, since the drain keeps every frame it hands over until it returns,
  so the queue never moved and the flush ended without them, without a
  word. The flush now grows a dry pool of travelling frames as a full
  queue does mid-stream, to the same cap of twice what the budget sized.
  What still cannot reach the decoder is given up with a warning that
  counts it, and the frames the decoder holds still come out.
- On a readback link, every frame of the flush needs an arena slot at the
  same time, while the frames still downstream keep theirs. The H.264
  decoder gives up its last group of pictures only at the end of the
  stream, so the flush ran out of slots, and the error dropped every frame
  it had drained. A frame that finds the arena full during a flush now
  takes a slot from a spill arena kept for the length of the flush, sized
  for every frame the flush can still hand over.

`Output::drain`, which every one-buffer-at-a-time flush goes through, now
hands over what it drained when the element runs out of output slots
part-way, with a warning, instead of failing. The dav1d and openh264
decoders, the encoder element and the muxers lost a whole tail to one
missing slot the same way. With nothing drained yet, `PoolExhausted` is
still the error. Any other error still fails the drain, and the buffers it
collected go with it; its documentation now says so, as `VaapiDecoder`'s
does for the frames one call has collected (#788).

### Fixed: a VP9 superframe is walked to its keyframe (#614)

The stream's depth (and the WebCodecs codec string) was read from an
access unit's first frame only. A VP9 superframe
carries several frames, so a keyframe that changed the depth behind a
hidden frame went unseen, and `VaapiDecoder` allocated frames at the old
depth. `codec::vpx::vp9_frames` walks a superframe's index, and
`Vp9KeyframeHeader::find` reads the first of its frames that is a keyframe.
The VA-API and libvpx decoders and the codec string use it. The MKV probe
does not: it reads a block's first 64 bytes, and a superframe's index is at
the end of the block.

### Fixed: a VP9 intra-only frame states the depth, and a zero-size superframe entry is no frame (#665, #699)

`Vp9KeyframeHeader` read keyframes only. An intra-only frame (hidden, not
a keyframe) carries the sync code and, in profiles 1 to 3, the colour
configuration too, so a 10-bit stream that opened at one left
`VaapiDecoder` allocating 8-bit NV12 frames for it, and the failure was
the driver's bare "invalid parameter"; `VpxDecoder`'s high-bit-depth error and
the MKV track probe missed it the same way. `parse` and `find` now read an
intra-only frame's header as well: its colour configuration where it has
one, and 8-bit where it has none (profile 0, which is 4:2:0 8-bit by
definition). An inter frame and a show-existing frame still give `None`.
`codec::vpx::vp9_frames` yielded an empty frame for a superframe index
entry of size zero, which a caller reading the frame's first byte would
panic on. Such an entry is now skipped, so every frame it yields has at
least one byte.

### Fixed: `VpxDecoder` no longer hands libvpx a frame that is still on screen (#570)

A pooled frame buffer marked "in the pipeline" with a flag. VP9's
`show_existing_frame` outputs a buffer it has output before, so the flag
was set twice and cleared by the first of the two frames to drop. libvpx
could then decode into a picture the second frame was still showing. The
pool now counts the frames that hold a buffer.

### Fixed: `H264Encoder` writes a packet larger than its arena's slots (#569)

The encoder's arena built its slots at the first packet's size, with a
1 MiB floor, and never grew them. A larger packet later in the stream, such
as a keyframe at 4K or a high bitrate, was an error, and the run ended on
it. The arena now grows to the packet (`grow_to_fit`).

### Fixed: a seek no longer uses up a video encoder's end-of-stream drain (#565)

The executor calls `flush()` on every `FlushStart` and discards the answer.
`EncoderElement` latched `flushed` on that call, so after the first seek of
a run the real end of stream drained nothing and the encoder's tail was
lost. rav1e also refuses frames once its context is flushed, so the first
frame after a seek failed with `EnoughData`. `EncoderElement` now handles
`FlushStart` the way `AudioEncoderElement` does: it calls the encoder's new
`VideoEncoder::reset()`, forgets the frames waiting for their packets, and
re-arms the latch. `reset` is defaulted, a no-op for encoders that take
frames after a drain. `Rav1eEncoder` overrides it, and its own
`Transform`, to start a new context.

After a seek the element also asks for a keyframe at its first frame: the
flush dropped the packets in flight, and an encoder that keeps its GOP
across a reset (openh264, V4L2 M2M) sent deltas a decoder could not use
until its next scheduled keyframe, which by default never comes. Packets a
failed drain left behind are forgotten too, rather than handed out after
the seek with times from before it.

### Fixed: `JpegDecoder` labels a grayscale or CMYK picture by what it wrote (#566)

zune-jpeg writes RGB unless told otherwise, but the label came from the
file's component count. A grayscale JPEG decoded to three bytes a pixel
labelled `Gray8`, and a CMYK one to three bytes labelled `Rgba`. A grayscale
picture is now decoded as `Gray8`, one byte a pixel. Every frame is labelled
from the decoder's output colorspace, and its size is checked against that
label.

Since a grey picture now decodes to a third of a colour one's bytes, the
decoder's output arena grows to fit: sized by a grey first frame, it ended
the run at a colour one. A JPEG of two components (or more than four),
which zune-jpeg writes as RGB with bands left empty, is refused with an
error naming the count.

### Fixed: `VideoConvertElement` no longer guesses a stated format from the buffer size (#567)

A declared pixel format the converter cannot read was set aside, and the
buffer's size picked a format instead. I422 at 640×480 is YUYV's size and
I444 is RGB24's, so either was converted as the wrong picture. A stated
format with no dimensions was also guessed from the size. Now a format the
converter cannot read is `UnsupportedPixelFormat`, and a stated format
without dimensions is an error. Size detection is kept only for a buffer
that states no format to an element told none.

### Fixed: `AutoVideoSink` refuses to upload a tiled dma-buf (#577)

When importing a dma-buf failed, the GPU backend fell back to uploading,
and the CPU backend always uploads. Both read the frame's bytes as rows
without checking its modifier, so a VA-API frame (Y-tiled) was shown as
garbage. A dma-buf whose modifier is not linear is now an error on the
upload paths, naming the modifier, as `memorycopy` already refuses one.

### Fixed: a stalled V4L2 camera no longer blocks `stop()`, and camera sources count their drops where a running pipeline can read them (#711, #712, #713, #783)

`V4l2Src` waited for the driver with no timeout: for a frame on the copy
path, for a buffer on the dma-buf path, and for the frame a backpressure
drop discards. A camera that stopped delivering without an error held
`produce`, and a source sees `stop()` and `abort()` only between calls, so
the pipeline could not be stopped and `abort_and_wait()` never returned.
Each wait now lasts at most 100 ms, and `produce` answers `WouldBlock` when
it runs out. On the copy path the `v4l` crate's `next()` is called only
once the driver has a buffer filled: when its own wait runs out it has
already queued its buffer again, and the next call would queue it twice,
which the driver refuses. A camera slower than 100 ms to its first frame
loses that frame, with a debug-level log line. A `V4l2Config::buffer_count`
below 2 is raised to 2: the source holds one buffer while it waits for the
driver to fill another.

Some drops were not counted. `V4l2Src` dropped a frame silently when its
own arena was full, and `LibCameraSrc`'s capture thread dropped the frames
the queue to the element had no room for with only a trace-level log,
which is what a slow consumer causes. Both are counted and logged now: the
first as a full arena, at the 1st, 2nd, 4th… drop, the second as
backpressure. A backpressure drop is counted when a frame is discarded:
`V4l2Src` in dma-buf mode counted one each time it was asked while
downstream was busy, as often as every millisecond, though the frame
stayed with the driver.

The counters were `&self` getters on the elements, and `Executor::start()`
moves an element out of reach, so nothing could read them while they
changed. Both sources now implement `Controllable`: clone the
`CaptureStatsHandle` from `control()` before `start()`, and read
`frames_dropped_backpressure()`, `frames_dropped_arena_full()`,
`frames_dropped_incomplete()` (frames the V4L2 driver did not finish,
#580, which had no accessor) or their sum, `frames_dropped()`.

**Breaking:** `V4l2Src::frames_dropped()` and `LibCameraSrc::frames_dropped()`
are removed; read the handle from `control()` instead. `LibCameraSrc`'s
backpressure count now includes the frames its capture thread drops, which
start when the camera does, at construction: frames nobody reads before
`start()` or while paused are counted there too. A
`V4l2Config::buffer_count` below 2 is raised to 2.

### Fixed: `V4l2Src` declares the format it opened, and maps its buffers at the length the driver gave them (#725, #727)

`V4l2Src` declared every raw format the device lists, at every size it
lists, and never the one `VIDIOC_S_FMT` opened. A webcam opened with the
default config, which is MJPG, and listing YUYV too declared YUYV, the
link negotiated it, and the frames were JPEG: a consumer that trusted the
caps read JPEG bytes as YUYV. The caps are now the opened format alone: a
raw fourcc at the opened width and height, MJPG as `VideoCodec::Mjpeg`
(H264, HEVC, VP80 and VP90 as theirs), and any other fourcc as any
format, with DMA-BUF first when the buffers are exported. `BA24`,
declared as BGRA though its bytes are ARGB, is declared as any format.

**Breaking:** a default-config camera linked straight to a raw-video
consumer fails at `prepare()` now instead of handing it JPEG, and a raw
open no longer offers the device's other formats and sizes;
`supported_formats()` still lists them, for choosing one before opening.

With a driver that reports `sizeimage` as 0, the dma-buf path mapped each
exported buffer at a guess from the fourcc: width × height for MJPG, so a
larger frame was cut to it and sent on as whole, and four bytes a pixel
for a fourcc it did not know, which could be longer than the buffer and
fail the mapping at open. The CPU path sized its slots from the same kind
of guess, and a larger frame ended the run. Both take the length the
driver gave its buffers now (`VIDIOC_QUERYBUF`), which is what the CPU
path already mapped them at, and `preferred_buffer_size()` answers it. A
frame the driver says is longer than its buffer is dropped and counted
like an unfinished one, in the `CaptureStatsHandle`'s
`frames_dropped_incomplete()`; it was cut to the buffer and sent on as
whole.

### Fixed: `V4l2Src` sends the bytes the driver filled, and drops row padding (#580)

The `v4l` crate hands back the whole mapped buffer, and `V4l2Src` copied all
of it. An MJPG frame of 50 kB left as the driver's whole `sizeimage`, the
rest stale bytes, over the network too. Only the first `bytesused` bytes
are copied now. A driver that pads rows (`bytesperline` past the packed
row) produced sheared pictures under packed geometry. The copy now drops
the padding, so the frame leaves packed, as its metadata says. On the
dma-buf path, where the frame stays where the driver wrote it, the layout
is declared with `set_video_planes`.

Taking `bytesused` at its word exposed frames the driver gave up on part-way
(uvcvideo returns them with `nodrop=1`, its default, flagged as an error):
a raw one is shorter than its picture, and the first converter that checks
its input ended the run. A frame flagged as an error, or too short for its
layout, is now dropped with a warning.

### Fixed: `V4l2Src`'s dma-buf path sends the bytes the driver filled, and drops unfinished frames (#663)

The dma-buf path dequeued through the `v4l` crate, which keeps what the
driver says of a buffer to itself outside `next()`. So an exported buffer
went out at the driver's whole `sizeimage`: an MJPG frame of 50 kB came
with the rest of the buffer, stale bytes, as on the CPU path before #580.
A frame the driver flagged as an error, or filled short, went on too, at
the whole buffer's length, its unfilled rows what an earlier frame left
there: a torn picture. `V4l2Src` now makes the `VIDIOC_DQBUF` call itself
and keeps or drops a frame by the CPU path's rule: a compressed frame is
sliced to `bytesused`, a raw one keeps the whole buffer its plane layout
addresses, and an unfinished one is dropped with a warning, its buffer
queued to the driver again. Its PTS and `sequence` now come from the
driver too, as on the CPU path; they were the clock read at dequeue and a
count of the source's own.

### Fixed: `libcamerasrc` counts a frame dropped for a full arena apart from backpressure (#631)

Since #558, `LibCameraSrc` added without memory to write into copies each
frame into an arena of its own, and drops the frame when no slot is free.
It counted that drop in `frames_dropped()`, beside frames dropped because
downstream was busy, and logged nothing, so a budget too small for what
downstream holds looked like a slow consumer. Those drops are counted apart
now, in `frames_dropped_arena_full()` of the `CaptureStatsHandle` read from
`control()` (#712), a warning is logged at the 1st, 2nd, 4th, 8th… of them,
and the backpressure count holds backpressure drops only.

### Fixed: `fdsrc` and `libcamerasrc` no longer panic as the factory adds them (#558)

Both sources wrote into memory the pipeline hands a source added with an
arena. The factory adds them without one, and so does `add_source` /
`add_async_source`, so the first read panicked: `parallax-launch fdsrc fd=0
! …` ended with "ProduceContext has no buffer". Each now has an
`OutputArena` of its own, sized by the executor's budget. `FdSrc` reads up
to 64 KiB at a time (`with_chunk_size`). Memory handed in is still used
when there is some.

## [0.16.0] — 2026-12-15

The engine round. An audit of the engine filed 58 defects (#529–#586); the
thirteen that were severe or that a player meets are fixed here. So is the
open engine work: PipeWire capture and clock (#394, #444, #330), live and
low-latency HLS (#347), 10-bit VP9 (#324, #201), and an abort that ended as
`Eos` (#514). The player signs in to YouTube and Twitch and opens their
lists.

- **Engine**: `PipeWireSink` is the pipeline's clock; `PipeWireSrc` offers
  video formats and stamps what it captured, and when; `ScreenCaptureSrc`
  copies each frame once. `HlsSrc` plays LL-HLS parts, preload hints and
  blocking reloads, and downloads several segments ahead; a playout delay
  holds a live stream back from its edge. 10-bit VP9 decodes through libvpx
  and, into P010, through VA-API.
- **Fixed from the audit**: hybrid graphs that lost buffers or hung (#529,
  #530); a data race through `Buffer::as_bytes_mut` on a fanned-out slot
  (#541); an IPC or zenoh peer that could make the receiver read past a slot
  or panic (#538, #539); a seek while paused (#531); fragmented MP4 files,
  laced Matroska audio and a zero MP4 timescale (#551, #552, #550); RTP VP8
  and VP9 frames larger than a packet (#560); H.264 timing after a shed frame
  (#563); ALSA blocking its worker, suspends and capture (#571); a huge
  `EXTINF` (#582).
- **Player**: YouTube and Twitch accounts, YouTube playlists and feeds,
  Twitch clips and live followed channels, resume for streams, YouTube
  chapters, titles, dubbed sound in the viewer's language, and buffering
  instead of stuttering.

**Breaking**: the plugin ABI is **23** (`SyncBase` gained the playout delay,
#347): plugins must be rebuilt. `Buffer::as_bytes_mut` returns an `Option`
(#541); `SharedArena::slot_from_ipc` and `SharedArenaCache::get_slot` return
a `Result` (#538); `WirePlanes::to_layout` takes the frame's geometry (#539);
`AlsaClock` and `AlsaPosition` are `clock::AudioClock` and
`clock::PlayedPosition` (#330); `ScreenCaptureSrc` is an `AsyncSource`, and
`PipeWireSrc::screen_capture()` is gone (#394, #444);
`AudioSelect::Language` is `AudioSelect::Languages`; `tx3g_text` is
`tx3g_payload`. `ExecutorConfig`, `RtReport`, `Segment` and `MediaPlaylist`
gained fields. The `pipewire` feature needs PipeWire 0.3.50.

Not in this release: the other 45 audit findings, which stay open; LL-HLS
delta updates (`EXT-X-SKIP`) and rendition reports; a 10-bit dma-buf.
`PipeWireSrc` video has not yet been run against a camera, nor the new
`ScreenCaptureSrc` through the portal.

### Added: `PipeWireSink` is the pipeline's clock (#330)

- **A pipeline playing through PipeWire paced its video against the system
  clock** while the audio ran on the sound card's, which disagree by tens of
  ppm. Over a film that is audible lip-sync error. An underrun, which the sink
  pads with silence, moved the audio later for good. `PipeWireSink` now
  provides an `AudioClock` at priority 150, as `AlsaSink` does, so the
  executor selects it and makes the sink the sync master. Each graph cycle the
  process callback counts the frames it has handed the stream and subtracts
  what PipeWire's time report says still stands ahead of the device. That is
  the formula in `struct pw_time`: the resampler's frames, the buffers queued
  ahead, and the graph's delay less the time since it was measured. The count
  is of content: silence the sink queues on purpose counts, and the padding
  of an underrun does not. So an underrun stops the clock and the picture
  waits with the sound. Pause freezes the clock. At the end of the stream
  it counts the device playing out its queue and then runs on at wall rate.
  A seek after the end gives it back to the device, and a format change
  carries it over to the new stream.
- **The sink keeps its audio on the stream's timeline**, as `AlsaSink` does
  (#265). It anchors the running-time origin when the clock has played what
  is queued ahead of the first sample. It fills a gap in the stream with
  silence and trims an overlap (`with_gap_fill`, `with_max_gap`; same
  defaults as `AlsaSink`).
- **A long graph cycle.** PipeWire can run a quantum of 8192 frames (about
  170 ms at 48 kHz) when power saving is on or a client asks for it. The
  sink's queue held a fixed 100 ms, so every such cycle found it short and
  padded the rest with silence; with the clock counting content, the picture
  ran at 0.59x (6 s of media took 10.25 s on a null sink forced to 8192). The
  queue now holds 100 ms beyond what the graph took last cycle, and the
  clock interpolates for up to twice the report interval
  (`PlayedPosition::set_report_interval`, never less than the 100 ms it had).
  At 8192 the same run takes 6.25 s. A few frames are still late there
  across a pause or an underrun (#611). Before the first sample is heard,
  the sink reports nothing, so the clock stays at zero.
- Fixed in both sinks: at a rate other than 1, an overlap is measured in
  running time but cut from a buffer of media, so at 2x the sink trimmed half
  of what it should and its cursor ran ahead by the difference.
  `sync::media_frames_at_rate`, the inverse of `frames_at_rate`, converts it.
- The `pipewire` feature needs PipeWire 0.3.50 (from April 2022), for the
  `buffered` and `queued_buffers` fields of the time report; it needed 0.3.49.
- `tests/pipewire_clock_tests.rs` plays through a real PipeWire daemon to the
  sink named by `PARALLAX_PIPEWIRE_SINK` (a null sink) and checks the clock
  three ways. Video is paced against it, every frame on time. A pause holds
  it still. A 400 ms starvation of the source stops it at the content played
  (2.000 s, where counting the padding read 2.235 s). The tests are ignored
  unless asked for with `--ignored`.

### Changed (breaking): the audio clock types are `clock::PlayedPosition` and `clock::AudioClock` (#330)

- `elements::AlsaClock` and `AlsaPosition` are gone. `clock::PlayedPosition`
  is the position cell. Apart from its name, it changes in three ways.
  `unrelease(at)` returns where a released clock had got to, so a sink can
  rebase its count to it. `set_report_interval` raises the interpolation
  cap for a device that reports less often. `frames_at` converts a time to
  a count at the position's rate.
- `clock::AudioClock::new(position, name)` is the clock both audio sinks
  provide; it replaces `AlsaClock::new(sample_rate)` and
  `AlsaClock::from_position`. `clock::AudioClockProvider` is their shared
  `ClockProvider`. `AlsaSink::create_clock` returns an `AudioClock`,
  `AlsaSink::position` returns an `Arc<PlayedPosition>`, and
  `PipeWireSink::clock` is new.
- Fixed in both sinks: a seek long after the end of the stream held the
  clock still. After the end it runs on at the wall's rate, and the count a
  seek gave back was the device's, from before; the clock never runs
  backwards, so it waited for the count to catch up, for as long as the
  stream had sat past its end. The count now goes on from where the clock
  got to.

### Fixed: `PipeWireSrc` says what it captured, and when (#444)

- **Video** (`PipeWireSrc::video`) offered PipeWire no format and stamped no
  geometry. An audio stream that offered none was never linked, and its doc
  said the same might hold for video. It now offers what a camera sends raw
  (YUY2, UYVY, then packed RGB; MJPG is compressed and not offered). Each
  frame leaves packed, in the format and size PipeWire granted, with a
  duration at a fixed rate. YUY2 or UYVY at an odd width is not taken: its
  rows hold pixel pairs, which the core's packed layout does not describe.
  This uses the copy `ScreenCaptureSrc` has used since #394.
- **Timing.** Every buffer, audio and video, was stamped PTS zero. An
  `AlsaSink` behind `pipewiresrc` read every buffer after the first as
  overlapping the one before and trimmed it to near silence. PTS is now the
  buffer's `spa_meta_header` timestamp, relative to the first buffer's. An
  audio buffer without one is placed by the samples counted before it, and
  dropped buffers are counted too, so a drop is a gap and not a shift. That
  includes a buffer whose memory cannot be read. Audio keeps one timeline
  whatever its stamps do: a stream that loses them is counted on from the
  last stamped buffer, and a stamp that goes backwards (PipeWire's clock
  starting over) is re-based with a warning instead of taking the timeline
  back. Audio buffers carry their duration. An empty buffer (a compositor
  sends one when only the cursor moved) is no longer counted in
  `ScreenCaptureSrc`'s dropped frames, because nothing was lost.
- **Audio** reads back what PipeWire granted. A grant that differs from
  what was asked (PipeWire converts, so it should not happen) is stamped
  as granted, with a warning.

**Breaking:** `PipeWireSrc::screen_capture()` is gone. It asked the portal
and then connected to the session's own PipeWire rather than to the remote
the portal hands out, offered no format, and was a second way of doing what
`ScreenCaptureSrc` does.

### Changed: `ScreenCaptureSrc` copies each frame once, and says what it is (#394)

Each frame used to be copied twice. On PipeWire's thread it went into a
`Vec` (megabytes through the heap per frame), and `produce` then copied it
into a slot. Now PipeWire's thread copies it straight into a slot of the
element's arena, sized by the executor's budget, through the `Capture` that
`PipeWireSrc` uses since #443. The frame leaves as that buffer.

On the way:
- **What the frame is** comes from the format PipeWire granted. The old code
  labelled every frame `Bgra`, including RGB. BGRx/BGRA give `Bgra`,
  RGBx/RGBA `Rgba`, RGB `Rgb24` and BGR `Bgr24`. The geometry is the granted
  size, not one guessed from the stride.
- **The chunk's offset and stride are honoured.** The copy reads from where
  the chunk says the frame begins and repacks padded rows, so a frame is
  always packed. A frame that does not fit its grant is dropped and counted.
- **Duration** is stamped at a fixed granted rate. A variable rate, which
  is how a compositor sends a frame only when the screen changes, leaves
  it unset.
- **Caps no longer pin a size.** They used to pin the portal's size, or
  1920x1080 before the portal was asked, which made a scaler look
  necessary. The size travels in each frame.
- **Two frames wait at most** between PipeWire and `produce`, not sixteen.
  Every one is a whole screen.

**Breaking:**
- `ScreenCaptureSrc` is an `AsyncSource`. Add it with `add_async_source`;
  the factory's `screencapsrc` does. It waits for a frame instead of being
  polled every millisecond, and asks the portal with `.await` rather than
  `block_in_place`, which panicked on a current-thread runtime.
- `CapturedFrame`, `try_recv_frame`, `recv_frame` and `recv_frame_timeout`
  are gone: they handed out the `Vec` copies.
- The `screen-capture` feature no longer pulls in `crossbeam-channel`.

Example 46 compiles again. It called a `with_flow_policy` that no longer
exists, and no CI job builds its feature set.

### Added: `HlsSrc` plays LL-HLS parts, preload hints and blocking reloads (#347)

`HlsSrcConfig::with_low_latency(true)` (`low-latency=true`) now plays a
Low-Latency HLS playlist by its parts. It joins `PART-HOLD-BACK` from the
end, or three part targets where none is stated, moved back to a part
playback can start at (`INDEPENDENT`, or a segment's first). It fetches each
`EXT-X-PART` as it is listed, and asks for the part that
`EXT-X-PRELOAD-HINT` names before that part exists; the server answers as
the part is made. The segment the parts add up to is never fetched, so no
byte crosses the network twice. That includes parts that are byte ranges of
their segment, whose open-ended hint is answered with the rest of the
segment: the parts listed after the hint arrive with it and are not asked
for again. If that answer stops short, the rest is asked for from the byte
where it stopped. Stopping short means the connection drops, the answer goes
silent for the timeout, or it ends cleanly before the total its
`Content-Range` states. `segment_retries` counts the answers that bring
nothing. An answer that states no total is asked once more from where it
ended, and a 416 to that is the end, as is the whole resource sent again by
a cache that ignores ranges. A 416 to a hint's first request is a refusal
and is asked again: a server that does not hold hinted requests answers one
before the part exists. A hinted part that turns out to open the next
segment is found there by its address. A source that joined by whole
segments (`start=beginning`, or a playlist that had no parts yet) switches
to parts when it reaches the segment being written.

On a server that offers `CAN-BLOCK-RELOAD=YES`, the playlist is reloaded
with `_HLS_msn`/`_HLS_part`, held by the server until the next part exists,
instead of on a timer. A held reload that brings nothing new falls back to
the timer, so a server that answers at once is not asked as fast as it
answers.

- The parser (`parallax_core::m3u8`, re-exported as
  `elements::streaming::m3u8`) reads `EXT-X-PART`, `EXT-X-PART-INF`,
  `EXT-X-SERVER-CONTROL` and `EXT-X-PRELOAD-HINT`. New items:
  `Segment::parts` (`PartialSegment`, `PartRange`),
  `MediaPlaylist::{part_target, server_control, preload_hints,
  in_progress}` (`ServerControl`, `PreloadHint`; `in_progress` is the
  segment being written), and the methods `part_edge`, `next_part`,
  `promote_preload_hint`, `segment_or_in_progress` and `has_parts`.
  `Segment` and `MediaPlaylist` gained fields, so a struct literal of
  either needs `..Default::default()`.
- A part or a hint whose tag cannot be read costs that part or hint, not
  the playlist, with a warning. A part without a `URI` or `DURATION`, or
  with a `BYTERANGE` that cannot be placed, keeps its place as a gap
  (`PartialSegment::gap`), so the index of every part after it stays right.
  A bad hint is dropped. `HlsSrc` asks for no gap part, `GAP=YES` ones
  included, and marks what follows a gap `DISCONT`.
- `HlsSrcHandle::parts_started()` and `blocking_reloads()` count parts and
  held reloads. A part is not counted in `segments_fetched()`.
- Not built: `EXT-X-SKIP` delta updates (`CAN-SKIP-UNTIL` is read but not
  used) and `EXT-X-RENDITION-REPORT`. The allowance at the edge is the
  playout delay (`ExecutorConfig::with_playout_delay`, see its entry), which
  `parallax-player --low-latency` sets for a live stream.

### Added: a playout delay for live streams (#347)

`ExecutorConfig::with_playout_delay(d)` holds a reserve. The sink that fixes
the running-time origin holds its first buffer for `d` before it does, at
start-up and after every flushing seek. That sink is the clock master
(`AlsaSink` or `PipeWireSink`) or, with none, the first paced sink to get a
buffer. Every other paced sink waits for it. What arrives meanwhile waits in
the links and in the source. A live source at its edge delivers each buffer
about when it is due, so before this whatever the network delayed was late
and was dropped.

- `SyncBase::set_playout_delay`, `SyncBase::playout_delay` and
  `SyncHandle::playout_delay` carry it. `AnchorGate::settle` applies it, so a
  sink that uses the gate needs no code of its own. Time spent paused does
  not count, and a seek during the hold supersedes the buffer. A buffer that
  arrives after a seek was dispatched, but before its flush reaches the
  sink, is pre-seek data: it is not held, and the delay is held again by the
  generation the seek opens.
- A slave sink's wait for the master grows by the delay, because the master
  holds before it anchors. It does not grow while a seek is in flight, and
  time paused does not count towards it, as it does not count towards the
  hold: a pause during the hold used to let a slave fix an origin of its
  own.
- An audio sink that neither provides the clock nor paces itself plays on
  arrival, early by the delay next to a paced video sink. `AlsaSink` and
  `PipeWireSink` do both, so they hold it.
- `parallax-player --low-latency` holds a live stream for one second.
- **Breaking:** the plugin ABI is 23 (`PARALLAX_ABI_VERSION`). `SyncBase`
  gained a field, and a plugin reads the `Arc<SyncBase>` that `set_clock`
  hands it, so a plugin built for 22 is refused at load. `ExecutorConfig`
  gained the public field `playout_delay`: a struct literal of it needs the
  field, or `..ExecutorConfig::default()`.

### Added: a stream that runs dry waits instead of stuttering

YouTube serves each request at a fraction of the stream's rate — many 1080p
segments at 1–2 Mb/s against the 4.7 a video needs — so a source that
downloads one segment ahead runs dry, and a player whose sound clock keeps
going plays a slide show with holes in the sound until it catches up.

- `HlsSrcConfig::with_segments_ahead(n)` (`hlssrc segments-ahead=n`):
  downloads `n` segments at once ahead of the one being fed, default 1.
- `HlsSrcHandle::buffered()` → `HlsBuffer { ahead, runway, full, complete,
  emitted_to }`: what is downloaded, how long it lasts at the pace the
  downloads are arriving, and how far into the presentation the source's
  output reaches.
- **Player**: a stream downloads four segments at once, and one that runs
  dry — about to, or already behind the clock — pauses with
  "Buffering… n %" until eight seconds are in hand or the source holds all
  it will. The `stream:` summary line ends in `waits=… waited_ms=…`.

### Fixed: a YouTube video with dubbed sound plays in the viewer's language

YouTube's playlist for a video with dubbed tracks marks no audio rendition
`DEFAULT=YES`: every one is `AUTOSELECT=YES`, in the order of their language
codes, the original last. `AudioSelect::Auto` took the first — an Arabic dub,
whatever the video and whoever watched it.

- **Breaking:** `AudioSelect::Language(String)` is
  `AudioSelect::Languages(Vec<String>)` — preferences, best first; the first
  one the group offers wins. A rendition's `LANGUAGE` is matched on the whole
  tag before its primary subtag (`pt-BR` over `pt-PT`, `zh-Hant` over
  `zh-Hans`), and among several in one language the `DEFAULT=YES`, else the
  `AUTOSELECT=YES`, else the first. `FromStr` (and `hlssrc audio=`) reads a
  comma-separated list: `audio=fr,en`.
- A language or name that is not offered is reported only when the group
  offered more than one rendition — with one there was nothing else to play.
- **Breaking:** `HlsRenditionInfo` has `selected`;
  `HlsSrcHandle::audio_renditions()` lists the variant's whole audio group
  with the one playing marked, and `audio()` is the marked one.
- **Player**: a stream's sound is asked for in the viewer's languages —
  `--audio-lang fr,en`, else the system's (`LANGUAGE`, `LC_ALL`,
  `LC_MESSAGES`, `LANG`) — and then in the language the video was made in,
  which yt-dlp reports. The ⚙ menu lists a stream's languages, `a` goes
  round them, and a choice is that stream's and survives a quality change.

### Added: 10-bit VP9 decodes in software (#324)

`VpxDecoder` decodes VP9 Profile 2 at 10 bits to `I420_10Le`, on the packed
copy path and on the zero-copy one, and `VideoConvert` takes it from there
as it does 10-bit AV1. That needs a libvpx built with high bit depth:
Debian's and Ubuntu's are, Fedora's is not.
`VpxDecoder::decodes_high_bit_depth()` says which, and where the library
cannot decode such a stream the error says why instead of repeating
libvpx's generic answer.

A VP9 track states its depth: `MkvVideoInfo::bit_depth` reads it from the
track's first keyframe, which is the only place WebM's VP9 states it (ffmpeg
writes no `CodecPrivate` and no `BitsPerChannel`). `Mp4VideoInfo::bit_depth`
reads it from `vpcC`. The player brings a 10-bit VP9 picture to 8 bits
before the display, as it does for 10-bit AV1, and an 8-bit VP9 stream
still plays without a copy.

Fixed on the way: VP9 frames on the zero-copy path (`MemoryType::External`)
left out the colour the stream states. The copy path carried it; now both
do.

### Added: 10-bit VP9 decodes on the GPU (#201)

`VaapiDecoder` decodes VP9 Profile 2 at 10 bits into P010 frames. Before,
it allocated 8-bit NV12 frames whatever the stream, and the driver refused
a deep stream at its first frame. The decoder library reports `NV12` for
every stream, so the element reads the depth from each keyframe and
allocates frames to match (`VaFrameFormat`, chosen per stream in the frame
pool). A depth change at a keyframe is followed, at the same size too. P010
is NV12 at two bytes a sample, and the driver tiles it the same way, so the
readback that de-tiles is unchanged. The frames go out packed through the
readback (`PixelFormat::P010`), and `VideoConvert` takes them to 8 bits.
They never go out as a dma-buf: nothing imports a 10-bit one, so the caps
offer P010 to CPU memory only (and only where the GPU decodes Profile 2),
and a P010 frame on a link negotiated for NV12 dma-bufs is an error that
names the fix. Twelve bits is refused by name.

Many GPUs decode VP9 Profile 0 alone, and a VP9 decoder opens on them all
the same. `VaapiDecoder::decodes_bit_depth` says whether this one decodes a
stream's depth (`VaDisplay::decodes_ten_bit` is the probe: it creates the
10-bit config), and a 10-bit keyframe it does not decode is an error that
says so. The player asks before giving a 10-bit VP9 track to VA-API, keeps
libvpx otherwise, and converts the P010 to 8 bits for the display as it does
a software decode. Measured on Comet Lake (iHD): every sample of a 10-bit
lossless test pattern comes back exact.

`VaFrame::new` and `VaFramePool::{new, reset}` take the format. The frame
answers the `VideoFrame` trait's plane questions itself; the trait's
defaults panic on a P010 fourcc.

### Fixed: an aborted real-time run no longer tells its sinks `Eos` (#514)

`PipelineHandle::abort()` records the outcome, raises the cut and the
cooperative stop, and only then stops the data threads. A driver tick in
between read the stop as a cooperative one: a fully real-time thread ended
its sources, delivered and flushed what was in flight, and told its sinks
`Eos` instead of `Aborted`. It failed CI once, on a change that touched only
the player. The data thread now reads the cut too (`RtReport::cut`): a stop
seen with the cut raised ends the thread there, with nothing more delivered
or flushed, and its sinks hear `Aborted`, as a sink in a task does.

- **Breaking:** `RtReport` has a `cut` field (`RtReport::detached()` sets it
  false).

### Fixed: a hybrid graph delivers past and around its real-time thread (#529, #530)

Three shapes lost buffers in a hybrid run:
- **An async chain behind an RT node** (`source → rt → io → sink`): the
  executor built async links by walking from the async sources, and stopped
  at every bridge. The link from `io` to `sink` was never made, so `io`
  processed every buffer, the sink got none, and `run()` returned `Ok`
  (#529). Links are now built from every async node.
- **An RT node with two async consumers** got one bridge: the maps were
  keyed by node, and the second bridge overwrote the first. One consumer got
  every buffer, and the other waited for ever, hanging the run (#530).
- **An RT node with two RT readers, or one RT reader and one async
  consumer**, fed only one of them.

Every boundary edge now has its own bridge, and an RT node hands each
buffer to all its destinations. A node waits until every destination has
room, so siblings back-pressure each other as `Block` links do. A source is
never held back, and loses a buffer only where there is no room. An RT node
fed by several bridges, which only a muxer is, takes from them in turn. A
muxer that declares pads now stays async whatever its hints: it is routed
by pad, and the RT thread would have handed every input to the pad-less
path. `rt_scheduler::spawn_data_thread` takes its bridge maps as
`rt_scheduler::Bridges` (`HashMap<NodeId, Vec<Arc<AsyncRtBridge>>>`).

### Fixed: `Gain` no longer changes samples a fan-out sibling is reading (#541)

`Buffer::as_bytes_mut` handed out `&mut [u8]` over a slot without checking
that the buffer was the slot's only holder. Fan-out clones share one slot,
so with a source linked to `Gain` and to another consumer, the other
consumer read samples while `Gain` wrote them. That was a data race
reachable from safe code, and the sibling heard the gain. Bytes are now
writable only while this buffer is the slot's only holder. Clones, slices
and a process the slot was sent to all count in the slot's refcount. When
the slot is shared, `Gain` scales a copy in a slot of its own; linked
alone, it still scales in place. Its copy arena is built when the executor
hands it a budget, before the run, so a fanned-out `Gain` on a real-time
thread allocates nothing. `OutputArena::build(len, element)` is new for
that: it builds an arena ahead of its first `acquire`.

So that an element handed a buffer can still write it, the executor keeps
no clone of a buffer it has handed on. An async source feeding the
real-time thread, and that thread's end of stream for what a flush gives
up, now hand a buffer on the way a transform does: a clone to each place
but the last, which gets the buffer itself.

**Breaking:** `Buffer::as_bytes_mut` returns `Option<&mut [u8]>`: `None`
while the slot is shared, read-only DmaBuf or External. It used to panic on
the last two. `try_as_bytes_mut` is gone; `as_bytes_mut` is the one
accessor. `MemoryHandle::as_mut_slice` answers `None` while shared too.

### Fixed: `IpcSrc` checks the bytes a peer's slot reference names (#538)

`SharedArena::slot_from_ipc` built a slot reference from the descriptor's
`data_offset` and `len` without checking them. A peer that sent a range past
its slot made the receiver read the next slot, or outside the mapping.
`docs/security.md` said slot lookups were bounds-checked. The range must now
lie inside the slot the reference names (a slice of it, as a sliced buffer
sends), with overflow-checked arithmetic, or it is refused before the
refcount is touched.

**Breaking:** `SharedArena::slot_from_ipc` and `SharedArenaCache::get_slot`
return `Result`, not `Option`. The error names the refusal: wrong arena, a
slot the arena lacks, bytes outside the slot, or a slot already released.
`IpcSrc` used to report every refusal as "already released".

### Fixed: a peer's plane layout can no longer panic the receiver (#539)

The IPC descriptor and the zenoh attachment both rebuilt a received plane
layout with `PlaneLayout::from_planes`, which asserts 1–4 planes, so a
sample with a plane count of zero panicked the receiving element. Strides
were not checked either: a stride narrower than a row passed the
buffer-length gate and sent the scalar converter arms out of range. A
received layout now goes through `PlaneLayout::received`, which checks the
count, and, given the frame's geometry, checks the format's plane count and
that every stride covers its rows. The IPC descriptor refuses a bad layout
as it refuses any field it cannot read. The zenoh attachment drops it with
a warning, as it drops a colour code it cannot read.

**Breaking:** `WirePlanes::to_layout` takes the frame's geometry and
returns a `Result`.

### Fixed: a seek while paused lands when a transform waits on a full link (#531)

A paused sink keeps the first fresh buffer for after `resume()` and stops
draining its link. A transform parked on that full link reads no inbox until
it has room, so a seek sent through the sink did not reach the source until
`resume()`. Every player graph (demuxer → decoder → sink) has this shape.
While the seek ledger (#391) says a flush is on its way back to a paused
sink, the sink now discards its kept buffer and every buffer that reaches
it. Those buffers are from before the seek, and the flush would discard them
anyway. That frees the links, so each parked task upstream gets room, reads
its inbox and passes the seek on. A seek that is refused upstream, handled
there without a flush, or passed on translated into one that does not flush
settles the ledger, and the sink keeps buffers again; a refusal is posted on
the bus as a warning naming the seek, as before. Unless a flush comes back,
what the sink discarded before that answer is lost, because the answering
node reads the seek only once it has room: the backlog in front of it,
bounded by the links.
`a_seek_refused_while_paused_loses_only_the_backlog_in_front_of_the_refusal`
pins that down: three buffers behind a two-buffer link, then the stream in
order to its end. Keeping the backlog instead would bring the wedge back. A
second seek sent before the first one's flush arrives keeps the ledger open
until its own flush. A non-flushing seek while paused still waits for
`resume()`, because the data in front of it has to play.

### Fixed: `Mp4Demux` plays a fragmented `.mp4` file (#551)

OBS records "Fragmented MP4" by default, and ffmpeg writes one with
`-movflags frag_keyframe`. The file holds a `moov` with empty sample tables,
then `moof` + `mdat` fragments. `Mp4Demux` handed such tracks to the `mp4`
crate, which read every sample of a fragment at the `tfhd`'s base offset
(zero when positions count from the `moof`) and timed the samples by their
number. So these files did not play: CMAF segments joined end to end failed
with `AVCC NAL length 1836019574 overruns sample`, which is the bytes `moov`,
and an ffmpeg recording came out with every sample timed from zero.
`Mp4Demux` now reads every `moof` itself, with the same code that
`FMp4Demux` uses on a stream. It takes positions from either kind of base
offset and times from each fragment's `tfdt`. The samples go into slots the
way a plain file's do, and a seek lands on a fragmented track the way it
does on a plain one. A fragmented track's sample count, duration and frame
rate come from its fragments, because the header is written before them;
the file's `duration_ns()` follows. A file whose `moov` holds samples and
that also has fragments plays both, the `moov`'s first.

### Fixed: an MP4 header with a zero timescale no longer panics `Mp4Demux::new` (#550)

The track and movie durations came from the `mp4` crate's `duration()`,
which divides by the `mdhd`/`mvhd` timescale unchecked and multiplies the
duration in a `u64`. A file, or an HLS init segment (`FMp4Demux` reads
every one through `Mp4Demux::new`), with a timescale of zero panicked the
element. The demuxer now computes both itself. A zero timescale gives a
duration of zero, which every reader already takes as "not stated". A
video track's frame rate is computed the way the crate computed it, but
with the division checked, and it is `None` when there is no duration
(it was `Some(0.0)`).

### Fixed: the frames of a laced Matroska block are no longer all at the block's time (#552)

Lacing stores several audio frames in one block, and mkvmerge has used it
for audio tracks. The `matroska-demuxer` crate stamps every frame of the
block with the block's time, and `MkvDemux` passed that on. A decoder that
takes its input's PTS (`AudioDecoderElement` does) laid the frames on top
of each other, and `AlsaSink`'s realign trimmed the overlap, so most of the
sound of a laced file was cut. The first frame of a block keeps the block's
time. Each later frame is the track's `DefaultDuration` further on when the
track states one, and otherwise carries no PTS, which a decoder reads as
"straight after the last". A lace is recognised by consecutive frames of
one audio track that share a time; a seek or a loop forgets it. Only audio
is read that way: subtitle cues that share a time are separate blocks, and
each keeps it. Durations are as before: a block group's `BlockDuration`
reaches only a group's single frame, and the frames of a lace take the
track's `DefaultDuration`, or none.

### Fixed: the chapters a Matroska file shows, and `tx3g` text behind a byte-order mark (#327)

- **Matroska chapters** come from the edition flagged default
  (`EditionFlagDefault`), else the first, and never from a hidden edition;
  chapters flagged hidden (`ChapterFlagHidden`) or not enabled
  (`ChapterFlagEnabled` 0) are left out. They used to be the first
  edition's, every atom. `matroska-demuxer` models none of those flags, so
  the list is read off the raw file beside the cues and rotations. A
  Chapters element after the first Cluster is found through the SeekHead;
  where the scan cannot find it (indexed only by a second SeekHead, or a
  file with no SeekHead), the crate's list is used as before, flags
  unread.
- **`tx3g` subtitles**: a UTF-8 byte-order mark in front of a cue is no
  longer shown as U+FEFF, and UTF-16 text (announced by its mark) is
  converted to UTF-8 where it lands in the slot instead of being skipped.
  **Breaking:** `parallax_media::mp4::tx3g_text` is replaced by
  `tx3g_payload` (the text bytes) and `Tx3gText` (what they are, and how to
  turn them into UTF-8 in place), which both MP4 readers share.

### Fixed: a VP8 or VP9 frame in several RTP packets leaves the depayloader whole (#560)

`RtpVp8Depay` and `RtpVp9Depay` gave each packet's share of a frame its own
buffer, labelled a frame. The `rtp` crate's `depacketize` strips one
packet's payload descriptor and leaves putting the shares together to a
`SampleBuilder`, which this tree does not use. So every frame larger than a
packet, which is every keyframe at a real resolution, reached the decoder in
pieces. Now a frame starts at a packet whose descriptor says so (VP8's `S`
bit with partition 0, VP9's `B`). It takes the packets that follow with the
same RTP timestamp and no gap in the sequence, and ends at the RTP marker
(or VP9's `E` bit) in one arena slot. A frame missing a packet is dropped
whole, with a rate-limited warning, and counted once in the new
`DepayStats::frames_dropped`. A packet with no RTP header in its
metadata is still a frame of its own. A packet the crate cannot parse is
now dropped (counted in `DepayStats::errors`) instead of ending the run,
as the H.264 depayloader's already was (#191). A flush abandons a
half-assembled frame.

### Fixed: a frame `H264Decoder` sheds no longer shifts every later frame's time (#563)

The decoder queues each access unit's metadata and stamps a decoded picture
with the earliest entry. It took that entry only after it had a slot. When
the arena had none (`PoolExhausted`, an output the executor sheds), the
entry stayed, and from then on every frame carried the timestamp of the
frame before it. The lag was permanent and grew by one frame with each
shed: picture ran ahead of sound. The entry is now claimed first, so a shed
frame takes it along.

### Fixed: ALSA waits off the worker, wakes from a suspend, and capture works (#571)

- **`AlsaSink` and `AlsaSrc` blocked their tokio worker.** They opened the
  PCM in blocking mode, so `writei`/`readi` waited in the kernel on a worker
  thread: on a current-thread runtime, a 5 ms ticker beside a 2 s playback
  never ran at all. Both now open it non-blocking. A full or empty device
  answers `EAGAIN`, and the element waits on the PCM's poll descriptors
  through the reactor, each registered for the events ALSA names for it, as
  `snd_pcm_poll_descriptors_revents` reads them (the PipeWire plugin signals
  playback on an eventfd turning readable). A wait lasts a period at most,
  so a descriptor that never fires costs a retry, not the stream. Opening a
  busy device now fails at once with `DeviceError::Busy` instead of waiting
  for it to be free, and so does `is_available()`.
- **A system suspend ended the run.** After a laptop sleeps, the device
  answers `ESTRPIPE`, which was a plain error. Both elements now ask it to
  resume, every 100 ms for up to 5 s while it is still waking, and
  re-prepare a device that cannot resume. The sink skips the audio it lost,
  as after an underrun.
- **The end of the stream no longer blocks the sink.** The EOS event used to
  `snd_pcm_drain`, holding the worker for up to a device buffer. The sink now
  releases the clock from the position the device has reached, and
  `finish` sleeps until `snd_pcm_delay` says the device has played what it
  holds; an abort drops it instead (#400). `drain` is not used: in
  non-blocking mode it leaves the waiting to the caller, and the PipeWire
  plugin's drain blocks whatever the mode.
- **`AlsaSrc` panicked without an arena.** It read into `ctx.output()`, which
  only an arena given at `add_async_source_with_arena` provides, so `alsasrc`
  from the factory, or any `add_async_source`, panicked on its first buffer,
  and so did a run where downstream held every slot. It now owns an
  `OutputArena` sized by the executor's budget, a period per buffer, and
  returns its own buffers with a duration stamped. When downstream holds
  every slot, or its flow state says it is behind, the period is still read
  (into a scratch buffer allocated once) so that the device does not
  overrun, then dropped. That path used to allocate a `Vec` per call. The
  capture stream is started by the first `produce`, and again after an
  overrun or a suspend: prepared and never started, a capture stream does not
  fill, and the wait for its first period never ended. `samples_dropped()`
  counts periods dropped for either reason. A dropped period still counts
  on the sample-count timeline that PTS falls back to when the device gives
  no timestamp, so what follows keeps its true time. The next buffer handed
  on is flagged `DISCONT`. That fallback also stamps a buffer with its first
  sample now, where it used to stamp its last.
  Each buffer now declares its format (`Metadata.format`, the `AudioRaw` the
  device granted), as every decoder's does. Neither the old path nor the new
  one stamped it, so `alsasrc ! pipewiresink` without a pinned format was
  refused for a buffer that "declares no raw audio format".

### Fixed: a playlist's huge `EXTINF` no longer panics whoever asks how much is buffered (#582)

`HlsSrcHandle::buffered()` turned a sum of segment durations into a
`Duration` with `from_secs_f64`, which panics past `u64::MAX` seconds.
`#EXTINF:1e300` is a finite, non-negative number the parser accepts. A
server that wrote it panicked the caller, which is the player's UI. The sum
now goes through the helper the playlist code already used for this; a
level too large to hold reads as zero. A parse string could cause the same
panic: `throttle rate=0.000…01` divided one by the rate in the factory. It
now goes through `Throttle::rate`, which saturates.

### Added: sign in to YouTube through a browser, chosen in the player

- **Player**: ☰ → **Accounts…** chooses the browser whose YouTube session
  the player borrows, from the ones with a cookie store in the home
  directory (a Flatpak or Snap install listed apart), or a `cookies.txt`
  (#506). It is remembered (`sign_in=` in the settings file), handed to
  yt-dlp as `--cookies-from-browser <browser>:<profile root>` — a path, so
  the Flatpak finds Firefox's XDG profile and two installs are told apart —
  and checked against the subscriptions feed. `--cookies-from-browser` and
  `--cookies` set it for one run. Before, signing in meant editing
  yt-dlp's configuration, which the Flatpak's sandbox hides.
- **Player**: a YouTube video is asked for as nobody first, and again
  signed in only when YouTube refuses for a reason signing in answers (an
  age or bot check, a private or members-only video). Signed in, yt-dlp
  gives up the client that serves HLS without running YouTube's JavaScript;
  where no runtime is installed, the player says that is what is missing.
- **Player**: in the Flatpak the Accounts panel offers Firefox only, and
  says why: Chrome and the browsers built on it lock their cookies with the
  desktop's keyring, which the sandbox cannot open (a `cookies.txt` still
  works). Outside it, a keyring yt-dlp cannot open — Python's
  `secretstorage` or `kwallet-query` missing — is said in yt-dlp's words,
  not as the "sign in" refusal the cookie-less request then got. A bad
  `--cookies` path is a usage error.

### Added: sign in to Twitch

- **Player**: ☰ → Accounts… → **Sign in** signs in to Twitch as the
  browser chosen there is (#507): the session's `auth-token` cookie is read
  out of the browser through yt-dlp (a jar in a 0700 directory under
  `$XDG_RUNTIME_DIR`, removed before the read returns, and a `file://`
  address yt-dlp refuses, so nothing is fetched) or out of the chosen
  `cookies.txt`, checked with Twitch (`currentUser`), and kept in the
  desktop's keyring through the Secret Service — over the zbus the player
  already has, `secret.rs`. Each Twitch address is then asked for with
  `Authorization: OAuth …`, read from the keyring as it is opened; a
  session Twitch refuses (401) falls back to a guest's, with a notice. The
  settings file remembers only the name (`twitch=`). The Flatpak gains
  `--talk-name=org.freedesktop.secrets`.

### Added: Twitch says how it sees the viewer

- **Player**: what a Twitch playback token says about the viewer is now
  shown, not discarded (#508). The statistics panel gains a `twitch:` line
  ("signed in · advertisements · up to 2160p") and `--resolve` logs it.
  Qualities kept for the channel's subscribers are a notice when the stream
  opens, with the source by its name ("Source", not `chunked`). A stream or
  recording that needs a subscription tells a guest to sign in and a
  signed-in viewer that their account may not watch it. Who asked is read
  off the token in the refused address, so a sign-in Twitch refused is not
  reported as one that was used. Checked live: a guest's token stops at
  1080p, held back with `AUTHZ_NOT_LOGGED_IN`, and the same stream signed
  in goes to 2160p. **Breaking (player-internal)**: `TwitchError::Restricted`
  is now `{ reason, signed_in }`.

### Added: the followed Twitch channels that are live

- **Player**: signed in to Twitch, the welcome screen lists the followed
  channels that are live (#509), and **☰ → Live on Twitch…** opens the
  same list while something plays. Each row shows the title, channel,
  category, uptime and viewers, and opens the channel when clicked. It is
  asked for when shown and every minute while shown, never otherwise.
  The list is twitch.tv's side-bar query (`sideNav`, its followed-channels
  section), sent inline with the session and an `X-Device-Id`, as the site
  sends one. `currentUser { followedLiveUsers }` / `follows` answer
  "service error" to a web session, and Helix's `/streams/followed` wants
  a scope that session lacks. Not done: opening a live row with Enter,
  and the optional go-live notification.

### Added: YouTube playlists and feeds

- **Player**: a YouTube playlist address opens as its videos (#510). Each
  becomes an entry with its title, and the first plays. The listing is
  `yt-dlp -J --flat-playlist -I first:last`, 50 at a time, with **☰ →
  Queue More of the List** for the next 50, and each video is resolved
  when it plays. Lists expand where folders do, on the way into the
  playlist, so the dialog, drops, the address line, the command line,
  MPRIS and another instance all open them. Signed in, ☰ gains **YouTube
  Subscriptions / Watch Later / History** (`:ytsubs`, `:ytwatchlater`,
  `:ythis`, asked for signed in; a playlist is asked for as nobody first,
  like a video). A video opened from a playlist offers **☰ → Queue the
  Rest of Its Playlist**: what comes after it, from its `index=`.
  `--headless` plays a list's first video. `youtube::Target`'s address
  reading is shared with the new `youtube::List` (`Page`).

### Added: Twitch clips

- **Player**: `clips.twitch.tv/<slug>` and `twitch.tv/<channel>/clip/<slug>`
  play (#504). A clip is an MP4 file per quality at an address Twitch signs:
  one GraphQL request asks for its files and their token (and its title,
  channel and category), and the file plays through the remote-file path a
  film on a web server takes (#327), under the clip's own address — the
  signed one carries the token and is shown nowhere. The best quality,
  unless `--quality` names another by the words a stream's variant is
  chosen by (`720`, `480p30`, `lowest`); the ⚙ menu lists the clip's
  files as it lists a stream's qualities. A deleted clip says so.

### Added: a YouTube or Twitch video resumes where it was left

- **Player**: a YouTube video or a Twitch recording opened by its page is
  remembered where it was left and offers **Resume** on the next open, as
  a file does (#505); it was files only. Recently Played knows a stream by
  what its address names (`Location::same_as`), so `youtu.be/X`,
  `watch?v=X&t=30` and `shorts/X` are one entry and one position. A live
  stream, and a playlist's own address, are not remembered with a position.
  An address that names a start — YouTube's or Twitch's `t=` (`90`, `1m30s`,
  `1h02m03s`), YouTube's `start=` — starts there and offers nothing: what
  the address says outranks where it was left. `t=` used to be ignored.
  Recently Played keeps the video without its start, so opened from there
  it offers **Resume** again; a start past the end is no start.

### Added: YouTube chapters on the seek bar

- **Player**: a YouTube video's chapters (the ones its uploader wrote, as
  yt-dlp reads them) are marked on the seek bar, listed and stepped through
  with PgUp/PgDn, as a file's are (#503). A finished playlist's position is
  its playlist time, which is the time yt-dlp counts chapters in (checked:
  678.25 s of segments for a 678 s video). A broadcast has none.

### Added: a stream is called what its service calls it

The Twitch and YouTube resolvers fetched a stream's title and the player
showed `www.youtube.com/watch` (#502).

- **Player**: the window's title, the queue and Recently Played show
  "Title — Channel" (a broadcast's title is often no name on its own); the
  desktop's media controls get the title and the channel as `xesam:artist`.
  A reopen from the same session (a quality change) keeps it.
- **Twitch**: the token request also asks what is on — the broadcast's
  title, category, viewers and start — in the same GraphQL document, so it
  costs no request. A live channel's statistics panel says
  `broadcast: Counter-Strike · live for 3 h 07 min · 73,484 watching when
  opened`.
- The recently-played list keeps an address's title as a third
  tab-separated field.

### Fixed: a film on a server that states no length is not told it is no film (#327)

The player asks a web address for a file first. When the server answers
without a length (or refuses, or does not answer), the address goes on to
the HLS path, and when that failed too the player said the address was
"neither an MP4 nor a Matroska file, nor an HLS playlist", after the
reader's reason. That is wrong for a real MP4 served without
`Content-Length`: nobody read its bytes. The answer is now the reader's
reason, followed by what the playlist reader made of the address. The
"neither … nor" wording stays for an address whose first bytes were read
and are no film.

## [0.15.0] — 2026-12-12

The round after the architecture one: the player and playback (#325, #327),
the browser viewer (#450) and the first step toward WebRTC (#210).

- **Player**: a film on a web server plays as the file it is; chapters on
  the seek bar; MP4 `tx3g` subtitles; a turned Matroska picture shown turned;
  turn, zoom and shape; an A–B loop; menus from the keyboard; a window menu
  on X11.
- **Engine**: `HttpReader` (a remote file as `Read + Seek`), chapters on the
  bus, per-pad caps in negotiation (#481), a fully real-time graph that
  reaches its own end of stream (#486), and `parallax::server::HttpServer`
  (feature `http-server`).
- **Browser viewer**: KLV metadata over a picture, and WebGPU drawing with a
  2D fallback per tile.

**Breaking**: the plugin ABI is **22** (`MessageKind::Chapters`, #327) —
plugins must be rebuilt. A demuxer pad that declares its formats now
negotiates with them (#481): a link that carried the wrong codec and used to
fail in the data fails at `prepare()`.

Not in this release: multichannel AAC (the decoder crate does mono and
stereo), and the WebRTC egress itself.

### Added: an HTTP server service (#210)

`parallax::server::HttpServer` (feature `http-server`): HTTP/1.1 on tokio
through hyper, with routes (`/path/{param}`) answered by handlers over
parallax's own `Request` and `Response`. A request body is read whole up to
a limit (`413` past it), a silent peer is given up on, a panicking handler
is a `500`, `shutdown()` lets requests in progress finish, and `Cors` writes
the preflight answer and the response headers a page on another origin
needs. It is a service, not an element — what the WebRTC egress (#204) will
be signalled through.

### Fixed: a read is told when an `HttpReader`'s download thread is gone

A `read` waiting on a download whose thread had ended — a panic under it —
waited for ever; it now gets an error. (Its tests also stopped depending on
how fast a file downloads: one failed in CI when the whole file arrived
before the read that was meant to find a hole.)

### Added: the player opens a film on a web server (#327)

An `http(s)` address of an MP4 or a Matroska/WebM file plays through the
demuxers a local file does — seeking, track choice, subtitles, chapters —
over `HttpReader`. What the address is comes from its first bytes, not its
name; a playlist, a twitch.tv or a YouTube address is opened as before.
No seek preview for a remote film. An address that could not be read as a
file and is no stream either is told both reasons — a film on a server that
states no length is not told it is "no MP4".

### Added: `HttpReader` — a file on a web server as `Read + Seek` (#327)

`elements::HttpReader` (feature `http`) reads a remote file the way the
file demuxers read a local one, so `Mp4Demux::new(BufReader::new(reader),
len)` and `MkvDemux::new(..)` work on an address. A thread of its own
downloads into a sparse cache file; a read far from the download moves it
with a `Range` request, a read of what was already fetched costs nothing,
and the download stays 32 MiB in front of the reader. `open` and `read`
block (declared to a multi-threaded tokio runtime with `block_in_place`).

- A dropped or silent connection is resumed where it stopped.
- A server without `Range` is read front to back; one that does not state
  the file's length is refused at `open`.

### Added: chapters (#327)

A file's chapter list is read — Matroska's `Chapters` and MP4's `chpl` —
as one type, `elements::demux::Chapter { start, title }`
(`parallax_core::track::Chapter`).

- `MkvDemux::chapters()`, `Mp4Demux::chapters()`; `Chapter::at(list,
  position)` answers which one a position is in.
- `MessageKind::Chapters`, posted once by either demuxer when the file has
  chapters. **Breaking** for an exhaustive `match` on `MessageKind`, and
  for plugins: a plugin element posts bus messages by value, so
  `PARALLAX_ABI_VERSION` is **22** and plugins must be rebuilt.
- The player marks them on the seek bar, names the chapter under the seek
  preview, and steps through them with `PgUp` / `PgDn`.
- Not read: an MP4 whose only chapter list is a QuickTime chapter track.

### Added: MP4 `tx3g` subtitles (#327)

An MP4's text subtitle track (`tx3g`, ffmpeg's `mov_text`) is read:
`Mp4DemuxSource::with_subtitle_track(Some(id))` routes it to the
`"subtitle"` pad, one cue's UTF-8 text per buffer with the sample's time
and duration, declared `Text(Utf8)` — the pad and the format `MkvDemux`
uses, so the player offers it in ⚙ → Subtitles and shows it the same way.

- `Mp4Demux::subtitle_track_ids()`, `parallax_media::mp4::tx3g_text`.
- The length prefix and the style boxes are dropped (no styling); the
  empty samples the format uses to clear the screen are skipped; UTF-16
  text is not shown.
- `Mp4DemuxSource::with_tracks` and `drop_audio` keep a subtitle track that
  was routed.

### Added: MKV rotation (#327)

A Matroska file that says its picture is turned — the track's `Projection`
roll, which is what ffmpeg writes from a display matrix — is shown turned.
A roll under a projection that is not flat (a 360° picture) orients its
sphere and turns nothing.
`MkvVideoInfo::display` carries the rotation and every video buffer's
`Metadata.display` with it, as for MP4. The element is read off the raw
file beside the cues, because the demuxer crate does not model it; a roll
that is not a right angle is ignored.

### Changed: a pad negotiates with its own formats (#481)

Every pad of a demuxer or a muxer used to negotiate with the node's one
declaration, and the per-pad `Caps` of `Demuxer::outputs()` /
`Muxer::inputs()` were read by nothing — so a demuxer's video pad linked to
an audio decoder passed `prepare()` and failed at the first packet.

- `add_demuxer` and `add_muxer` record each pad's formats (`Pad::with_caps`,
  `Pad::caps`), and negotiation uses them for that pad. A pad declared
  `Caps::any()` keeps the element's caps.
- `MkvDemux` and `Mp4DemuxSource` declare the codec of each routed track
  (`Mp4Codec::media_format`). The MPEG-TS and fragmented-MP4 demuxers find
  their streams in the data and still declare `any`.
- The stream decoders declare the bitstream they take: `H264Decoder`,
  `Dav1dDecoder`, `VpxDecoder`, `VaapiDecoder` and `AudioDecoderElement`.
  Unchanged, still taking anything: the JPEG and PNG decoders and
  `HwDecoderElement` (Vulkan). A pad's formats say nothing of memory: a
  declared pad negotiates with its formats and the element's memory.
- **Breaking:** `AudioDecoder` has a required `codec()`. `MkvDemux::route`
  lost its `caps` argument — the pad carries what the track is. A graph that
  linked a pad to a consumer of another codec is now refused at `prepare()`.
- The formats are read when the node is added to the pipeline: select the
  tracks (`with_tracks`, `with_audio_track`) before `add_demuxer`.

### Added: the web viewer draws with WebGPU (#450)

Tiles are drawn with WebGPU where the browser has it: a frame is imported
as an external texture where that exists, copied into a texture where it
does not, and a tile whose picture the browser's WebGPU will not take draws
with the 2D canvas as before — its caption says which. The shader is the
core's (`parallax_core::video::{TILE_WGSL, tile_shader, tile_params}`,
bound for the browser as `tileShader`/`tileParams`) and the rectangle is
`letterbox`'s. A tile whose metadata names a frame centre marks the middle
of its picture. `just web-gpu-check` reads back what it draws. Both shaders
of the core are now compiled in CI (`tests/shader_validation.rs`, by wgpu's
WGSL compiler, under `display-gpu`).

### Added: the web viewer shows metadata over a picture (#450)

A tile may name a second key — `<picture key>#<metadata key>` — and the
viewer shows the KLV (MISB ST 0601) published there over the picture:
platform and mission, sensor position and attitude, what it looks at, the
packet's time. Damaged packets are counted and not shown; metadata that has
stopped arriving says how old it is. `streams.js`: `parseTiles` (replaces
`parseKeys`), `klvLines`, `MetadataTrack`.

### Fixed: a fully real-time graph reaches its own end of stream (#486)

A source on the RT data thread could not end the stream: the thread could
not tell its `Eos` from a cycle with nothing to give, so a graph that was
real-time from end to end ran until it was stopped from outside — and
`stop()` did not reach it.

- When every source on the RT thread has ended, the thread delivers what is
  in flight, flushes its elements, tells its sinks `Eos` and stops; the run
  ends as `EndReason::Eos`.
- `stop()` ends a source on the RT thread as it ends one in a task.
- `PipelineHandle::wait` waits for such a thread as long as its stream
  lasts. **Behaviour change:** with a source on the RT thread that never
  ends (a capture), `wait()` now returns after `stop()` or `abort()`, as
  it always has for a source in a task; it used to return at once.
- An element on the RT thread that answers `Error::Shutdown` winds the run
  down, as it does from a task: the sources in tasks stop too.
- Once every task has ended, a thread whose sources fed them is stopped:
  it was producing for nobody.
- **Breaking:** `RtReport` has a new public field, `stop` — a struct
  literal has to name it.
- `DataThreadHandle::has_sources`, `feeds_tasks`, and `exited()`, which
  `wait()` awaits where it used to poll every millisecond.

### Fixed: the player's title band has a window menu on X11 (#325)

A right-click on the title band asked the desktop for its window menu,
which winit can do on Wayland only — on X11 nothing happened. There the
player now draws the menu itself: Minimize, Maximize / Restore, Full
Screen, Close, reachable from the keyboard like its other menus.

### Added: turn, zoom and shape in the player (#327)

`t` turns the picture a quarter clockwise, `z` switches between the whole
picture and filling the window, `x` goes through the shapes to show it at
(as the film says, 16:9, 4:3, 2.35:1). They sit on top of what the stream
declares and last for the film they were set on.

- `parallax::video::fit::{ViewAdjust, Zoom, view_rect}`: the arithmetic,
  beside `display_rect` — which it equals when nothing is adjusted.
- `Rotation::then` adds two turns.
- `parallax_iced::VideoView::with_adjust`.

### Added: the player's menus take the keyboard (#325)

With the ⚙ or the ☰ menu open, `↑`/`↓` move through its entries (round the
ends), `Home`/`End` go to the first and the last, and `Enter` chooses the
one that is lit. The bare arrows no longer change the volume or seek behind
an open menu; every other key keeps its meaning, `Shift`+`←`/`→` (the fine
seek) included. Greyed entries are skipped,
and the ⚙ list scrolls to follow. The speeds and the subtitle text size are
not entries — they sit side by side and have keys of their own (`s`, `+`,
`-`).

### Added: an A–B loop in the player (#327)

`l` marks the start where the film is, a second press marks the end and
plays between the two over and over, a third lets go. Going back is a seek
to the frame, not to the keyframe before it. The loop belongs to the film
it was marked in: it survives a restart or a track change of that film and
is dropped when another is opened. A live stream has no two points to loop
between and says so.

## [0.14.0] — 2026-12-11

The architecture round (#446): three layers — core, media, engine — and one
of everything. A second wasm-clean crate, **`parallax-pipeline-media`**, is
published for the first time: the converters, the MPEG-TS and MP4 parsers
and writers, and KLV, all of which now also run in a browser through
`parallax-web`. The engine lost what it had two of: one element trait family
(`Transform`; `Element`, `SyncElement` and the `Simple*` generation are
gone), one `PixelFormat`, one `SampleFormat`, one caps declaration per pad.
The real-time thread was brought under the contract the tasks follow: it
back-pressures between its own nodes, flushes them at the end, ends the run
on an error and tells its sinks how the run ended.

**This release breaks source and plugins.** Plugin ABI **19 → 21**: rebuild
every plugin. Each section below marked *breaking* says what replaces what;
the ones most code meets are `Element` → `Transform`
(`process` → `transform`, returning `Output`), `SampleFormat::S16` →
`S16Le` (and the like), and `input_caps()`/`output_caps()` →
`input_media_caps()`/`output_media_caps()`.

Publish order: `parallax-pipeline-core` 0.14.0, `parallax-pipeline-media`
0.14.0, `parallax-pipeline-macros` **0.3.0** (its default `element_type` is
`Transform` now), then `parallax-pipeline` 0.14.0.

Not verified for this release: real ALSA or PipeWire devices in the sample
formats they newly accept; the browser viewer against a live stream
(`scripts/web_e2e.py` needs a zenoh router this machine does not have — the
Node smoke of the wasm module passes); a fully real-time graph running to
its own end of stream (such a thread still runs until the run stops it).
Colour conversion and the demux/decode path measure the same as 0.13.0.

### Fixed: an error on the RT thread ends the run, and a sink there is told how it ended (#480)

The real-time data thread logged an element's error and carried on, so a
hybrid pipeline whose RT element failed ended as a clean end of stream —
or did not end.

- An `Err` from an element on the RT thread follows the rule the tasks
  follow: `PoolExhausted` sheds the buffer, `Shutdown` is a clean quit, and
  anything else ends the run with that error, attributed to the element.
  The same for a `flush` that fails there.
- A sink on the RT thread gets `finish(EndReason)`, once, at every exit of
  the thread.
- `PipelineHandle::wait` no longer stops an RT thread the moment the last
  task ends: the thread first works through what is left in its input
  bridges. With a sink on the RT thread the last buffers of a stream were
  being lost.
- `spawn_data_thread` takes an `RtReport` (use `RtReport::detached()`
  outside an executor); `DataThreadHandle::ends_on_its_own`.

### Changed (breaking): one caps declaration per pad (#474)

A pad was described three ways — `Caps` from `input_caps()`/`output_caps()`,
`MediaCaps` in the solver, `ElementMediaCaps` from
`input_media_caps()`/`output_media_caps()` — and only the last was
negotiated. An element could declare one thing in each and nothing compared
them. Now there is one.

- **`input_caps()` and `output_caps()` are removed** from `Source`,
  `AsyncSource`, `Sink`, `AsyncSink`, `Transform`, `AsyncTransform` and
  `AsyncElementDyn`, and `Node::input_caps()`/`output_caps()` with them.
  Implement `input_media_caps()`/`output_media_caps()`. An element that
  returned a `Caps` keeps the same meaning with `.into()`:
  `fn output_media_caps(&self) -> ElementMediaCaps { Caps::new(f).into() }`.
- `Demuxer::input_caps` is `Demuxer::input_media_caps`, and
  `Muxer::output_caps` is `Muxer::output_media_caps`.
- **`MediaCaps` is removed**: it had the same two fields as
  `FormatMemoryCap`, which gains its `from_format`, `fixate_format`,
  `fixate_format_with_defaults` and `fixate_memory`.
  `ElementMediaCaps::from_media_caps` goes with it (`single`, or `.into()`).
  `CapsChangedEvent::new_caps` is a `FormatMemoryCap`.
- `ElementCaps::add_sink_pad`/`add_source_pad` take anything that converts
  into an `ElementMediaCaps` — one pair or a list — and
  `add_sink_pad_multi`/`add_source_pad_multi` are removed.
- `Caps` stays for what it describes well: the formats of a stream that was
  found (a demuxer's `outputs()`, a muxer's `inputs()`, the pad-added
  callback, the IPC elements).
- Two declarations that were being ignored are now read, which can change
  what `prepare()` accepts: an `AsyncTransform`'s
  `input_media_caps`/`output_media_caps` (its adapter forwarded only the
  format-only pair), and the formats given to `IpcSink::with_caps` (stored,
  and negotiated as any format).
- Plugin ABI **21**: two vtable slots are gone. Rebuild plugins.

### Changed: the MPEG-TS and fragmented-MP4 writers are in `parallax-media` (#448)

The second half of #448: the readers moved in 0.13's successor PRs, the
writers follow, so a consumer that cannot link the engine — a browser — can
write a transport stream or fMP4 fragments as well as read them.

- `TsMux`, `TsMuxConfig`, `TsMuxTrack`, `TsMuxStreamType`, `TsMuxStats` and
  `PesOptions` are `parallax_media::ts_mux`'s, re-exported where they were
  (`parallax::elements::mux`). The muxer already wrote into a caller's
  slice; nothing about its output changed (the byte-for-byte fingerprint
  test moved with it and passes).
- **Breaking:** `TsMux::write_buffer(pid, &Buffer)` is
  `TsMux::write_unit(pid, bytes, &Metadata)` — the media crate has no
  `Buffer`. Call it with `buffer.as_bytes()` and `buffer.metadata()`.
- `ts_mux::pes_timestamps` is public: the element needs it from the other
  side of the crate boundary, and it is the one place that says which of a
  unit's PTS and DTS a PES header carries.
- New `parallax_media::fmp4_mux::FMp4Writer<S: UnitStore>`: what `FMp4Mux`
  did, over any store. `FMp4Mux` is now the element around it and behaves
  as before.
- `UnitStore::acquire_now`: room for a run that cannot be offered again.
  Provided — `acquire`, or `PoolExhausted` — so existing stores need no
  change.

### Fixed: the RT thread back-pressures between its own nodes and flushes them at the end (#467)

Two real-time nodes next to each other pass buffers through one slot. A
transform that made several buffers from one input was still fed every
cycle, so its queue grew for as long as the stream ran — allocation on the
RT thread and arena slots pinned without limit — and a node holding a buffer
for a full bridge had its next input replaced unread. When the stream ended,
only output bridges were emptied, and `flush` was never called on an element
running on the RT thread: an encoder's last frames, or the remainder of a
`Chunk`, were lost in hybrid and real-time mode.

- A node on the RT thread takes no input while its own output is waiting or
  has nowhere to go, whatever feeds it; the wait reaches back to the async
  side, as a blocking link does.
  A source on the RT thread is not held back, as before. Towards an RT
  neighbour its new buffer replaces the one not read yet (the newest frame
  wins, as before); towards a full bridge the new buffer is the one dropped.
  Drops are counted and logged at 1, 2, 4, 8….
- Buffers already inside the RT graph travel on to its end within the cycle
  that produced them.
- At the end of the stream every element on the RT thread is flushed,
  upstream first, and what it gives up passes through the nodes after it.

### Changed (breaking): one `SampleFormat`, with the byte order in its name (#462)

There were four enums for an audio sample format: `format::SampleFormat`
(four variants, byte order unstated), `converters::audio::SampleFormat`
(nine, stated), the codec traits' `AudioSampleFormat` (three) and
`AlsaSampleFormat` (four), with private functions mapping between them —
one of which answered `S16` for big-endian input.

`format::SampleFormat` is now the nine-variant one and the only one:
`U8`, `S16Le`, `S16Be`, `S32Le`, `S32Be`, `F32Le`, `F32Be`, `F64Le`, `F64Be`.

- **Rename:** `SampleFormat::S16` → `S16Le`, `S32` → `S32Le`, `F32` → `F32Le`.
  `AudioSampleFormat` and `AlsaSampleFormat` are gone; use `SampleFormat`
  (`AlsaSampleFormat::S16LE` → `SampleFormat::S16Le`, and so on).
  `converters::SampleFormat` is a re-export of the same type.
- `SampleFormat::bytes()` is `bytes_per_sample()`; `is_little_endian()`,
  `is_float()`, `silence_byte()` and `SampleFormat::ALL` are on the one type.
  `AlsaSampleFormat::to_caps_format` has nothing left to convert.
- **Wire:** codes 0–3 keep their meaning, now stated as little-endian; the
  five new variants take codes 4–8. Nothing already on a wire changes.
- **Plugin ABI 20:** the enum crosses by value inside `MediaFormat` and caps.
- `Gain` scales every format; `AudioConform` conforms every format (it
  refused all but `F32` and `S16`, a limit of the mapping, not of the
  resampler); `AlsaSink`/`AlsaSrc` and the PipeWire elements can be
  configured for any of the nine, and a `format=` property takes the same
  names wherever it appears (`s16be`, `f64le`, …; a name without a byte
  order is little-endian). An audio encoder still takes `S16Le`, `S32Le` or
  `F32Le`: `AudioEncoderElement::new` refuses another format when it is
  built.

### Added: `video::layout::plane_textures`, the texture plan both presenters create from (#451)

The engine's presenter (wgpu 31) and `parallax-iced`'s (Iced's wgpu, 27)
cannot share a type, so they share everything that is not a wgpu call. The
last thing each still decided for itself was which three textures to create
for a frame and how big the chroma ones are. `plane_textures(format, w, h)`
answers it once — three bindings whatever the format, chroma rounded up, a
zero dimension created as one texel — beside `plane_uploads`,
`shader_params` and `PRESENT_WGSL`, which were shared already. The binding
numbers are `video::BINDING_SAMPLER`, `BINDING_PLANES` and `BINDING_PARAMS`,
held to what the shader declares by a test.

### Removed (breaking): second paths that were being kept (#454)

Each of these was dead or a duplicate, and was labelled as kept for
compatibility. None has a replacement to move to beyond what is named.

- **The `""` broadcast pad of a demuxer node.** A buffer routed to an empty
  pad name was sent to every pad. No demuxer names a pad that way (the
  default is `src_{n}`), so the arm was unreachable; a buffer for a pad with
  no link is dropped with a warning, as before.
- **`pipeline::UnifiedExecutorConfig` and `UnifiedPipelineHandle`.** Aliases
  for `ExecutorConfig` and `PipelineHandle` since there has been one executor.
  Use those names.
- **`metadata::ExtraField` and `metadata::MetadataValue`.** Nothing read or
  wrote them.
- **`FormatMemoryCap::into_media_caps` and `ElementMediaCaps::to_media_caps`.**
  Unused conversions back to the single-entry `MediaCaps`.

Comments that described live code by what it used to be are reworded to say
what it is for — the hybrid pipeline's direct seek dispatch is a property of
RT segments (they carry no events), and a source with an arena and no pool
is `add_source_with_arena`. `tests/no_second_paths.rs` fails if a source file
uses the word again.

### Fixed: transforms that handed on one buffer where they had made several, or kept their last (#465)

These were written when a transform could answer one buffer per call, and
lost data in a pipeline once that limit was the only thing they still obeyed.

- **`Chunk`** handed on the first chunk of each input and dropped the others.
  It hands on all of them, and the short remainder when the stream ends.
- **`FlatMap`**, **`Unbatch`** and **`BufferSplit`** paid out one output per
  call from a queue — and while the queue held anything, the input of that
  call was dropped unread (`FlatMap`, `BufferSplit`) or its pieces joined a
  queue that never emptied (`Unbatch`). Each returns everything its input
  made.
- **`Batch`**, **`BufferJoin`**, **`BufferConcat`** and **`Debounce`** had a
  `flush` method of their own that the pipeline never called, so the last
  short batch, the unjoined remainder and the held buffer stayed inside at the
  end of the stream. `Transform::flush` gives them up.
- **`RtpJitterBuffer`** likewise kept what it was still holding back when the
  stream ended, and released one packet per input even when a late packet
  freed a run of them.

Removed with it: `FlatMap::next_pending`, which only served the queue.

**Renamed (breaking):** the inherent `flush` of `Chunk`, `Batch`,
`BufferJoin`, `BufferConcat`, `Debounce` and `RtpJitterBuffer` is
`take_remaining`. Two methods called `flush` on one type, one inherent and
one the trait's, is what hid this: a call resolved to whichever was in
reach.

### Changed: KLV is in the media crate, reads as well as writes, and matches the standard (#449)

`KlvEncoder`, `StanagMetadataBuilder`, `KlvTag` and `Uls` moved to
`parallax-pipeline-media` (`parallax_media::klv`); `parallax::elements::…` are
the same paths. New: **`KlvPacket::parse`** reads a packet back (key, items,
checksum verdict, how many bytes it took) and **`Uas0601::read`** gives its
ST 0601 fields in engineering units. `parallax-web` exports it as
`decodeKlv(bytes)`.

Two things the encoder wrote did not match MISB ST 0601, and a decoder that
is right could not have read them:

- **Fixed — the checksum.** It was summed over the local set's items only.
  The standard sums the whole packet, from the first byte of the 16-byte key
  through the checksum item's length byte. Every packet this encoder wrote
  failed a conforming receiver's check.
- **Fixed — platform pitch and roll.** Both were scaled over ±90°. Tag 6 is
  ±20° and tag 7 is ±50°, so 5° of pitch was written as what a reader takes
  for 1.1°. A value outside the range is now the standard's out-of-range
  indicator, not the nearest limit.
- **Fixed — tags above 127.** A tag is a BER-OID; `KlvTag::Custom(n)` with
  `n ≥ 128` was written as one raw byte, which reads as the first half of a
  longer tag. It is two bytes now.
- `KlvPacket::checksum_ok` is `Some(false)` for a checksum item that does not
  close the packet: what follows it is not covered.

Breaking:

- `KlvEncoder::to_buffer` / `to_st0601_buffer` and
  `StanagMetadataBuilder::build_st0601_buffer` are gone, with the arena each
  encoder carried for them. `encoder.write_to(uls, &mut store)` writes into
  any `UnitStore`; `memory::ArenaStore::<KlvProfile>::default()` is the one
  that yields a `Buffer`.
- `add_current_timestamp()` and `timestamp_now()` are gone: nothing in the
  media crate reads a clock. Pass the time — `add_timestamp(micros)`,
  `.timestamp(micros)`.

### Fixed: a transform that returns several buffers per input no longer loses the inputs that follow (#463)

A `Transform` or `AsyncTransform` answering `Output::Multiple` had its
buffers handed out one per call — and each of those calls consumed the next
input without transforming it. Ten inputs through a transform that makes three
buffers each delivered 12, not 30. This reached the RTP payloaders on a
fragmented access unit and the encoder elements whenever one call yielded
several packets.

The executor now takes every buffer an input made before it offers the next
one. On the RT thread they cross the bridge while it has room; what does not
fit waits and crosses on later cycles, and at the end of the stream the thread
waits (up to two seconds) for the bridge to take the rest.

**Changed with it:** an RT node whose output bridge is full no longer takes
its next input from its input bridge and drops what it makes of it. The input
stays in the bridge and the async task feeding it waits for room, so a slow
consumer after an RT node holds the producer back, as a `Block` link does,
where it used to lose buffers with a warning. A node fed by another RT node
cannot wait and still drops on a full bridge.

An RT→RT edge is the exception to all of this: it carries one buffer a cycle, so there
the rest leave in order one per cycle, and whatever is still queued when the
stream ends is not delivered. A multi-output transform does not belong
between two RT nodes.

- **Plugin ABI 18**: `AsyncElementDyn::take_pending()` is a new vtable slot.
  Rebuild plugins.

### Removed (breaking): `Element`, `SyncElement` and the `Simple*` generation — one trait family (#452)

There were three ways to write a transform and two to write a source or a
sink. There is one of each now.

- **`Element` is gone**, with `ElementAdapter`, `BoxedElementAdapter` and the
  blanket `impl<T: Element> Transform for T`. Write `impl Transform`
  (`transform` → `Output`); a boxed one is `Box<dyn Transform + Send>`, which
  `TransformAdapter` takes.
- **`SyncElement` is gone**, with `SyncElementAdapter` and
  `AsyncElementDyn::as_sync_element`. The RT thread runs a sync author trait's
  own body (`dispatches_inline()` / `process_inline`), so an RT-safe element is
  a `Transform` that says `ExecutionHints::rt_safe()`.
- **The second generation is gone**: `PipelineElement`, `SimpleSource`,
  `SimpleSink`, `SimpleTransform`, the `Src`/`Snk`/`Xfm` wrappers,
  `ProcessOutput`, `PipelineElementAdapter`. Its adapter kept only the first
  buffer of a multi-buffer answer.
- **`Pipeline::add_element`, `add_element_auto` and `add_filter` are gone**;
  so are `PipelineBuilder::then_element*`. Use `add_source` / `add_transform` /
  `add_sink` and `then`.
- **`HlsSink` and `DashSink` are `Sink`s** (they were `Element`s that returned
  nothing): `add_sink`, and `consume(&ConsumeContext)` by hand.
- **`parallax-pipeline-macros` 0.3.0**: `#[pipeline_element]` defaults to
  `element_type = "Transform"`; the `"Element"` kind is refused.
  `define_plugin!` is unchanged; a `create` closure that wrapped its
  element in `ElementAdapter::new` wraps it in `TransformAdapter::new`.
- **Plugin ABI 19**: a vtable slot was removed. Rebuild plugins.
- The prelude no longer exports `Element`.

### Changed (breaking): every element in the tree is a `Transform` (#452)

Every implementation of `Element` in the library, the player, the tests,
benches and examples — filters, converters, decoders, encoders, payloaders —
implements `Transform` instead.
In a pipeline nothing changes beyond the method name: `add_transform` and the
parse factory take them as before.

For code that drives one by hand:

- `Element::process(&mut e, buf)?` → `Transform::transform(&mut e, buf)?`,
  which answers an `Output` (`None`, `Single`, `Multiple`), not an
  `Option<Buffer>`. `Output::into_vec()` or iterating gives the buffers.
- `flush()` is called **once** and returns everything, where `Element::flush`
  was called until `Ok(None)`. A `while let Some(b) = e.flush()?` loop becomes
  `for b in e.flush()?`.
- An element that still makes one buffer per call keeps doing so: the
  decoders and encoders that queue (`H264Decoder`, `Dav1dDecoder`,
  `VpxDecoder`, `EncoderElement`, …) hand on one per `transform` and the rest
  at `flush`, as before.

### Added: `Transform` and `AsyncTransform` can say everything `Element` could (#452)

Five hooks `Element` had and the transform traits lacked: `set_bus`,
`set_negotiated_memory`, `latency`, `retained_buffers` and `passthrough`, with
`TransformAdapter` and `AsyncTransformAdapter` forwarding each. All default to
what was assumed before, so no existing `impl Transform` changes. This is
the first step of removing `Element`: nothing now needs it.

**Fixed, and a behaviour change for that one case:** an `Element` handed to
`add_transform` (not `add_filter`) now takes part in scheduling and
negotiation as itself — an `rt_safe` low-latency one can be placed on an RT
thread in hybrid mode, and its media caps can make `prepare()` ask for a
converter where the link used to negotiate as `Any`. Before, it went through a blanket
`Transform` impl that forwarded five of its methods and dropped the rest —
its `execution_hints`, media caps, event handlers, latency, retained buffers
and passthrough were the defaults, so the same element was scheduled, sized
and negotiated differently by which `add_*` it was given to. The blanket impl
forwards all of them.

### Changed: `display-gpu` is on wgpu 31 (#421)

`AutoVideoSink`'s GPU backend moves from wgpu 30 to 31. wgpu 31 dropped the
`VULKAN_EXTERNAL_MEMORY_DMA_BUF` feature bit: it enables the three Vulkan
extensions a dma-buf import needs on every device whose adapter has them. So
`gpu_dmabuf_import_available()` now asks the adapter for the extensions, the
device is created once with no feature requested, and what was enabled is read
back from it. An imported texture is declared *cleared* to wgpu, which
otherwise clears a wrapped texture before its first read — black over the
frame. `parallax-iced` and the player are untouched: they use Iced's wgpu (27).

Checked on Intel UHD (Vulkan): the import read-back test is exact, and a test
pattern presents through the GPU backend under a private weston.

### Changed: the MP4 reader and the fragmented-MP4 parser are in the media crate too (#448)

`Mp4Demux` (the file reader: tracks, sample tables, seeking, Annex-B and ADTS
on the way out) and the box parser inside `FMp4Demux` moved to
`parallax-pipeline-media` (`parallax_media::mp4`, `::fmp4`, feature `mp4`),
over the same `UnitStore`. `Mp4DemuxSource` and `FMp4Demux` — the pipeline
elements — stay in the engine and wrap them.

- `parallax::elements::{Mp4Demux, Mp4Sample}` are type aliases for the reader
  over `memory::ArenaStore`; `FMp4Demux` keeps its whole public surface.
- **Breaking**: `Mp4Demux::set_output_budget(b)` is
  `store_mut().set_budget(b)`; `TrackLabel::to_tags()` is the free function
  `elements::track_tags(&label)` (the type moved to the core, the tag list
  did not).
- `SeekSnap` and `TrackLabel` are defined in the core now
  (`parallax_core::seek`, `::track`); `parallax::event::SeekSnap` and
  `parallax::elements::TrackLabel` are the same paths as before.
- A store that refuses a run is an error from `FMp4Parser::take` (and so
  from `FMp4Demux::push`), with that run's samples dropped — the same rule
  `TsDemux` and `PackedAudio` follow. "None free" still loses nothing.
- `parallax-web` gains `FMp4Demuxer` / `Mp4Unit`. With both container parsers
  the wasm module is 496 kB (153 kB before #448; the `mp4` crate is most of
  the difference).

### Changed: the MPEG-TS parser is in the media crate, and runs in a browser (#448)

`TsDemux` and `PackedAudio` — packets in, access units out — moved to
`parallax-pipeline-media` (`parallax_media::ts`, `::packed_audio`, feature
`mpeg-ts`), generic over a new `output::UnitStore`: where an access unit's
bytes go. The engine's store is an arena slot; `VecStore` is the heap. The
elements (`TsDemuxElement`, seeking, renditions) stay in the engine.

- `parallax::elements::{TsDemux, TsFrame, PackedAudio}` are now type aliases
  for the parser over `memory::ArenaStore`; `new()`, `push()`,
  `flush()` and the frame's fields are unchanged.
- **Breaking**: `TsDemux::set_output_budget(b)` and
  `PackedAudio::set_output_budget(b)` are `store_mut().set_budget(b)`.
- **Changed**: a store that *refuses* a run (`acquire` → `Err`: too large
  for it ever to hold, a failed mapping) is now an error from `push` /
  `push_into`, and the access units of that run are dropped. Both parsers
  used to treat it like "none free" and offer the same, growing run again on
  every call. "None free" is unchanged: nothing is lost, the units wait.
- `parallax-web` gains `TsDemuxer` / `TsUnit`: the same parser from
  JavaScript, handing out what `codecString` and WebCodecs take. The wasm
  module grows from 153 kB to 259 kB.

### Changed (breaking): one `PixelFormat` (#447)

`converters::PixelFormat` was a second enum, 11 variants beside
`format::PixelFormat`'s 15, with a `From` one way and a `TryFrom` the other.
It is now a re-export of `format::PixelFormat`; the converters take the type
caps and `Metadata` already use.

- `PixelFormat::ALL` is **`PixelFormat::CONVERTIBLE`** (the nine formats read
  and written); `HIGH_BIT_DEPTH` keeps its name; `is_convertible()` is new.
- `buffer_size`, `bytes_per_pixel`, `is_yuv`, `is_rgb`, `is_high_bit_depth`,
  `eight_bit` and `from_fourcc` are methods of the one enum (in the core
  crate), and answer for all 15 variants.
- A format with no conversion code (`I422`, `I444`, `Argb`, `Gray16Le`) is
  refused by `VideoConvert::new` and `ScaleEngine::new` with
  `UnsupportedPixelFormat`, rather than being a value the type could not hold.
- The `From`/`TryFrom` impls between the two are gone. Code that converted
  with `.into()` or `try_from` drops the call; code that used `try_from` to
  ask "can this be converted?" calls `is_convertible()`.
- **`VideoConvertElement::with_input_format` / `with_output_format` now panic**
  on a format with no conversion code — the type used to make that
  unwritable. They are for a format written in source. For one that arrives
  at run time (out of `Metadata`, caps, a file), where `try_from(format)?`
  used to stand, call the new **`try_with_input_format` /
  `try_with_output_format`**, which return `UnsupportedPixelFormat`.

`SampleFormat` is still two types; see the note on #447.

### Added: `parallax-pipeline-media`, a second wasm-clean crate, holding the converters (#447)

The converters — `VideoConvert`, `ScaleEngine`, `AudioConvert`,
`AudioChannelMix`, `AudioResample` — move out of the engine into a new crate,
`parallax-pipeline-media` (lib `parallax_media`), which depends on the core
only. Its rule is the core's with one word relaxed: no operating system and no
runtime, but it may allocate. CI builds it for `wasm32-unknown-unknown`, with
and without `simd-colorspace`. It is the first step of #446: code that turns
bytes into bytes becomes reachable from a browser.

Nothing moves for a user of the engine: `parallax::converters::…` is the same
path (the engine re-exports the crate), and the engine's `simd-colorspace`
feature forwards to the new crate's. The code is moved, not changed;
`benches/colorspace.rs` reads the same before and after (within 1 % at VGA,
720p, 1080p and 4K, both directions).

For a release this is a third crate to publish: core, then media, then the
engine (`publish-crates.yml` has it as a choice).

## [0.13.0] — 2026-12-10

Camera to browser: a gateway example takes RTSP cameras, rescales and
re-encodes them and publishes on zenoh's `@media` plane, and a browser page
(`parallax-web`, WebCodecs) shows them as a wall. The branch it runs holds
1080p at 60 frames a second on the development machine, after the scaler
and the default build's colour conversion went to fixed point. The OS-free
half of the engine is published for the first time as its own crate,
**`parallax-pipeline-core`** (0.13.0; publish it before `parallax-pipeline`,
which depends on it). `parallax-pipeline-macros` is unchanged at **0.2.0**.
`parallax-player` gains track keys and three fixes, and `PipeWireSrc` audio
capture works.

**Breaking, on the receiving side:** the sequence number a zenoh sample
carries is now the publisher's own count, on both planes, not whatever
`Metadata::sequence` the last element left. A receiver that read gaps in it
as its own signal sees different numbers; one that only relied on parallax's
loss accounting sees it corrected (see the `zenohsink` entry below).

Not verified for this release: the gateway against a real RTSP camera (the
tests and measurements use test patterns), the viewer in a browser with GPU
decode (headless Firefox, software), AV1 at live rates without rav1e's
assembly, the just-ended-broadcast fix against YouTube itself (#412 stays
open for that), and the track keys against a file with several audio tracks
(the choice logic is unit-tested; no such fixture exists).

- **Fixed: `PipeWireSrc` captured nothing, and a pipeline with it could not
  be stopped** (part of #394). An audio capture stream offered PipeWire no
  format, so there was nothing to negotiate: the stream was never linked and
  no buffer arrived — and `produce` waited for one without a bound, which is
  the one place `stop()` cannot reach. It now asks for a format (48 kHz
  stereo S16 by default, `PipeWireSrc::audio_with_format` for another),
  stamps it on every buffer, and waits at most 100 ms at a time. The
  captured bytes are copied once, on PipeWire's thread, straight into a slot
  of the element's own arena — they used to go through a `Vec` and then into
  a slot sized for a 1080p RGB frame, which anything larger indexed past —
  and a buffer with no slot or no room in the queue is dropped and counted
  in `frames_dropped()`. Checked against a temporary virtual source; the
  video and screen-capture targets share the copy but were not run, and
  `ScreenCaptureSrc`'s own `Vec` is still there.
- **Fixed: `--no-audio` on a stream with a separate audio rendition still
  downloaded it** (#419) — a second lane of requests, read by the demuxer
  and shed a frame at a time at an `audio` pad nothing was linked to, which
  the player's diagnostics counted as hundreds of dropped frames on a
  perfect run. The player now asks `HlsSrc` for no rendition when it will
  play no sound, and a `TsDemuxElement` built over a demuxer that takes no
  audio (`TsDemux::video_only()`) does not read one that arrives anyway: one
  warning, nothing emitted.
- **A YouTube broadcast that has just ended plays from its start** (#412).
  For a while after it ends YouTube serves it from the broadcast's own
  playlist, which may not say it is over — and a playlist that looks live
  is joined a few segments from its end. yt-dlp calls the state
  `post_live`; the player now reads it and opens such a stream with
  `HlsStart::Beginning`, which changes nothing when the playlist does end.
  Not seen against the real service: the fixture is the recorded live
  document with its status edited, and says so.
- **Fixed: the player could crash as it closed** (#417) — about one exit in
  sixty under a headless weston ended with `Io error` and a segmentation
  fault. The drag-and-drop thread reads the window's own Wayland display,
  and nothing stopped it before winit disconnected that display, so it went
  on dispatching on a connection that had been freed. It now waits on a
  stop pipe beside the display, `dnd::shutdown()` stops it and waits for it
  before the event loop is asked to end, and if the display does go away
  under it, it lets go of nothing and touches nothing more.
- **`parallax-player`: keys for the tracks** (#325). `a` moves to the next
  audio track and round again; `j` goes through the subtitle tracks and then
  off. Both are what the ⚙ menu's choices already did, say which track they
  landed on, and are on the shortcuts sheet.
- `scripts/web_e2e.py` says a bad `--size`, `--streams 0` or `--fps 0` as a
  usage error, and a publisher that exits during `--measure` is a reported
  failure rather than a traceback.
- **Every format `VideoScale` takes but YUYV/UYVY is scaled in fixed point, in both
  modes.** NV12's chroma, RGB and RGBA were still `f32` per sample, and
  nearest-neighbour divided twice per pixel — which made the cheap mode
  slower than the interpolating one. One loop over the samples of a pixel
  replaces the three. From 1080p to 720p, frames a second on one thread:
  I420 nearest 75 → 568, NV12 bilinear 59 → 163, RGBA bilinear 13 → 64.
  Bilinear output is the old formula to within one level; nearest is
  unchanged. YUYV/UYVY keep their own loop.
- **The camera gateway's branch can be measured without cameras.**
  `examples/67_gateway_load.rs` (feature `h264`) replays an encoded clip
  into decode → scale → encode at a camera's pace, for any picture size,
  rate, output height and number of branches, and says whether each branch
  kept up and what the run cost in cores; it exits 1 when one fell behind.
  `just bench-gateway` times the same stages one at a time, in frames a
  second (`benches/media_path.rs`, `gateway/…`).
- **`H264EncoderConfig::threads(n)` threads.** OpenH264 runs one thread per
  slice and the wrapper always asked for one slice, so the setting (and
  `h264enc threads=`) changed nothing. Two or more now cut each picture into
  that many slices, each a NAL unit, encoded side by side — about 1.5× at
  1080p with four on a four-core laptop, for a little compression. 0 and 1
  are one slice on one thread, which is what every value used to be; a
  `max_slice_len` still decides the slices when set. The camera gateway
  example takes `--encoder-threads`.
- **`VideoTestSrc` keeps up with the cameras it stands in for.** Every
  pattern was drawn a pixel at a time through a function call, every frame —
  at 1080p between 10 frames a second (the gradient, an `f32` hue conversion
  per pixel) and 70, so a "1080p60 test camera" was neither. A pattern that
  does not move is now drawn once and copied (over 1000 a second), and the
  moving ball clears its frame with a fill. `snow` is still drawn per pixel:
  it is noise.
- **`Rav1eConfig::low_latency(true)` / `av1enc low-latency=true`**: no
  reordering and one frame of lookahead, so a packet leaves for nearly every
  frame that goes in. Without it rav1e holds tens of frames and releases
  packets several at a time — right for a file, and on a live `@media`
  stream a viewer that draws the newest frame it has drew one in four.
  Found by `scripts/web_e2e.py --codec av1`, new, which is also the first
  time an `av01.…` codec string from `codec_string` met a browser's decoder
  (Firefox took it). AV1 is not yet a live codec here all the same: rav1e is
  built without its assembly, and encodes 320×240 at under 20 frames a second.
- **`VideoScale`'s bilinear plane scaler is fixed point** (I420's three
  planes, NV12's luma, Gray8): column positions are worked out when the
  engine is built, and a pixel costs four loads and integer arithmetic. It
  was `f32` per pixel, and the slowest stage of a 1080p pipeline — making a
  720p frame from a 1080p one took 21 ms, under 48 a second; it now runs at
  over 170 with the source that feeds it. Output is the old formula to
  within one level.
- **Fixed: the default build converted RGB to YUV at ten 1080p frames a
  second.** Without `simd-colorspace`, every pixel went through the `f32`
  reference in `video::color` — twice for 4:2:0 — and without SSE4.1 each
  `f32::round` in it is a call into libm: 100 ms for a 1080p RGBA frame.
  The scalar arms now use the same coefficients in fixed point, multiplied
  out once per converter (85 frames a second for the same frame; both
  directions). `simd-colorspace` is still about three times faster again.
- `just web-e2e` (`scripts/web_e2e.py`): the browser viewer against a real
  router and a real publisher — `zenohd` with the remote-api plugin,
  `parallax-launch videotestsrc … ! zenohsink profile=media`, headless
  Firefox — passing when the page has drawn frames. The first time the
  camera-to-browser path has been run whole; it needed no fix.
- **The OS-free half of the engine is its own crate, `parallax-pipeline-core`**
  (lib `parallax_core`), and it builds for `wasm32-unknown-unknown`.
  `format`, `metadata`, `error`, `codec` (the Annex-B/ADTS/VPx/AV1/ID3
  readers), `subtitle`, `ClockTime`, `MemoryType`, the wire schema
  (`wire::codes`, `WireMetadata`, `FrameMeta`), the presentation maths
  (`video::{color, fit, layout}`, `PRESENT_WGSL`), the `m3u8` parser and the
  `@media` key reader moved there. **Nothing moves for a user of `parallax`**:
  every module is re-exported under the path it had. Three things are
  visible: `Error::Device` and `DeviceError` now exist whichever device
  features are on (the type moved beside `Error`); `FrameMeta::{to_cbor,
  from_cbor}` are gated on the core's `cbor` feature, which `zenoh` turns on;
  and a release now publishes the core crate first.
- **`parallax-web`** (new, not published as a crate): the core's readers
  behind `wasm-bindgen` — `parseMediaKey`, `decodeFrameMeta`, `codecString`,
  `isKeyframe`, `letterbox` — and `parallax-web/viewer`, a live browser
  viewer for one `@media` stream (zenoh-ts → WebCodecs → canvas). `just
  check-web` drives the generated module from Node against the engine's own
  fixtures; CI's new `web` job does the same and holds the core to its
  wasm32 build. The viewer decoding a real stream is checked by hand.
- **`codec::webcodecs::codec_string(codec, access_unit)`** (core, so
  `parallax::codec::webcodecs` too): the RFC 6381 string a browser's decoder
  is configured with, read from the stream — `avc1.…` and `hev1.…` from the
  SPS, `vp09.…` from a keyframe's header, `av01.…` from the sequence header,
  `vp8`. `Ok(None)` for an access unit that cannot say yet. With it come
  `vpx::Vp9KeyframeHeader` (profile, bit depth, frame size),
  `av1::SequenceHeader` (the in-band twin of `Av1Config`) and
  `av1::av1_is_entry_point`. VP9's level is not in its bitstream; the string
  carries the smallest level that holds the frame. `parallax-web`'s
  `codecString` and `isKeyframe` now cover every codec the `@media` plane
  names. Raw-bitstream fixtures for them are in `tests/fixtures/codec/`
  (`make.sh` regenerates them from the container fixtures with ffmpeg).
- **A camera gateway**, `examples/66_camera_gateway.rs`: several RTSP
  cameras in, each decoded, thinned, scaled, re-encoded and published on its
  own `@media` key — and encoded only while somebody watches it.
  `tests/camera_gateway.rs` runs the graph without cameras (a pattern, and
  the RTSP fixture server) against a bare zenoh subscriber. Two additions
  made it possible:
  - **`ZenohSinkHandle::open_valve_while_watched(ValveControl)`** keeps a
    valve open exactly while the stream has a subscriber. Call
    `ZenohSink::ensure_publisher` first: behind a closed valve the sink never
    sees the buffer that would have declared its publisher.
  - **`Pipeline::add_async_source_with_arena`**, the async twin of
    `add_source_with_arena`. `AsyncVideoTestSrc` writes through
    `ctx.output()` and had no way to be given memory: added with
    `add_async_source`, its first `produce` panicked.

- `videotestsrc` takes **`is-live`** in a pipeline string: paced at its
  framerate, a stand-in camera. Without it the source runs as fast as
  downstream takes frames, which is what a test wants and what
  `videotestsrc ! … ! zenohsink` should never have been shown doing.
- **Fixed: a source that waits inside `produce` was delivered a link-full at
  a time.** A sync source that blocks for its data — a device read, a sleep
  to its frame rate (`VideoTestSrc::live`) — never awaits between buffers,
  and the consumer its send had just woken sat in that worker's LIFO slot
  until the link filled. At 30 fps that was four frames every 133 ms through
  `live_video()`'s links and sixteen every 533 ms through the default: a
  link's capacity of latency on every frame. The source task now steps aside
  after a `produce` that took a millisecond or more.
  `tests/live_source_latency.rs`.
- **Fixed: anything behind a muxer arrived broken over `zenohsink`'s default
  (parallax) plane.** The sink sent each buffer's `Metadata::sequence` as the
  wire sequence, and `ZenohSrc` reads a gap in that as samples lost. A muxer
  leaves zero on every buffer, so every sample was flagged `DISCONT` —
  behind which `TsDemuxElement` restarted its parser each time, and 3
  pictures in 90 came out. The sink now counts its own samples, as it
  already did on `@media`. **Breaking, on the receiving side**: the
  `sequence` a `ZenohSrc` buffer carries is the publisher's count, not the
  number the buffer had upstream of the sink.
- **Fixed: `ZenohSrcHandle::lost_wire` wrapped** when a sequence went back —
  a publisher restarting, a duplicate — adding 2^64 − n. A step back is still
  a `DISCONT`; it counts as nothing lost.
- `tests/zenoh_ts_roundtrip.rs`: encoder → `TsMuxElement` → zenoh →
  `TsDemuxElement` → decoder, every picture and its timestamp, the end of
  stream crossing. `docs/multi-machine.md` has the recipe.

- **The browser viewer shows a wall**: several `@media` keys, one tile each,
  sharing a session and nothing else. Every tile says how its stream is —
  *live*, *stalled* (nothing for three seconds), *publisher gone* (the
  publisher's liveliness token was withdrawn) — dims a picture that is no
  longer current, and recovers by itself. `?router=…&key=…&key=…` opens a
  wall from a link. The state logic is `viewer/streams.js`, DOM-free and
  run under Node by `smoke.mjs` beside the gate.

## [0.12.1] — 2026-12-06

A Flatpak release: YouTube addresses play in `parallax-player`'s Flatpak,
which now bundles `yt-dlp`. The library is unchanged from 0.12.0, so
`parallax-pipeline` 0.12.1 is not published to crates.io.

- **`parallax-player`'s Flatpak plays YouTube** (#415). The sandbox cannot
  see the host's `yt-dlp`, so the Flatpak bundles the release zipapp,
  pinned by version and sha256 and run by the Platform's `python3`.
  YouTube breaks old yt-dlp releases within weeks, so `just update-yt-dlp`
  (`scripts/update_yt_dlp.py`) re-pins it from the release's
  `SHA2-256SUMS` before each release; `renovate.json` carries a custom
  manager for the same bump. A new `Flatpak` workflow builds the Flatpak on
  pull requests that change `flatpak/`, so a manifest that does not build
  is caught before a tag is cut from it.

## [0.12.0] — 2026-12-06

Live streaming playback: `HlsSrc` plays HLS from a URL — live and on
demand, MPEG-TS and fragmented MP4, low-latency prefetch, separate audio
renditions, seeking — and `parallax-player` uses it to open Twitch and
YouTube addresses. The plugin ABI is now **17**; `parallax-pipeline-macros`
is unchanged at **0.2.0**. See the **Breaking** entries: HTTP is async on
`reqwest`, encoders write into the arena they are handed,
`Metadata::default().dts` is `NONE`, and HLS audio renditions are opt-in.

- **MP3 and FLAC play from containers and transport streams** (#323).
  `SymphoniaDecoder` decodes a whole file in memory and nothing else; there
  was no decoder a demuxer could feed either codec to.
  - New: `Mp3Decoder` (feature `audio-mp3`, which now also enables
    symphonia's Layer I and II decoders): MPEG audio Layers I–III, built
    from the first frame's header and rebuilt when the stream changes
    shape. Input may be cut anywhere; a damaged frame is skipped, not fatal.
  - New: `FlacDecoder` (feature `audio-flac`), from Matroska's CodecPrivate,
    an MP4 `dfLa` body or a bare STREAMINFO.
  - New: `codec::mpa` — MPEG audio frame headers, `frames()`, `find_sync()`;
    `AdtsClock::stamp_frame(rate, samples)` stamps any framed audio.
  - `TsDemux` splits an MPEG audio PES into one buffer per frame, stamped by
    sample count, as it does ADTS — a frame straddling two packets keeps
    the time it started at.
  - `MkvDemux` maps `A_FLAC` (new `MkvCodec::Flac`) and `A_MPEG/L1`/`L2`
    (to `MkvCodec::Mp3`, which already named `L3`).
  - **Breaking — plugin ABI 17**: `AudioCodec` grew `Flac` (wire code 7,
    zenoh encoding `audio/flac`). It crosses the plugin boundary by value.
  - `parallax-player` plays both, in Matroska and in MPEG-TS.

- **10-bit video plays** (#324): a 10-bit AV1 file — common for anime and
  modern encodes — decoded and then had nowhere to go, because no
  conversion engine read `I420_10Le` or `P010`. It plays now, shown at 8
  bits; HDR (PQ/HLG, tone mapping) is the next step and is not this one.
  - `converters::PixelFormat` grew `I420_10Le` and `P010`, which
    `VideoConvert` **reads** — to I420 or NV12 from either (a rounded
    division by four) and to RGB — in both the scalar and the SIMD arm,
    each held to one reference; any other target is refused at
    construction. It does not write them; `ScaleEngine` refuses them at
    construction. `PixelFormat::ALL` is unchanged (the formats read *and*
    written); `HIGH_BIT_DEPTH`, `is_high_bit_depth()` and `eight_bit()` are
    new.
  - New: `video::color::yuv_to_rgb_at(y, cb, cr, bits, matrix, range)`, the
    colour reference at any depth (8 bits is `yuv_to_rgb` exactly).
  - New: `codec::av1::Av1Config`, the `av1C` record's fixed part.
    `Mp4VideoInfo` and `MkvVideoInfo` gained `bit_depth` (from it, and from
    Matroska's `BitsPerChannel`) — breaking only for code that builds
    either struct by hand.
  - **Breaking:** `AppVideoSink` refuses a frame whose format its host does
    not draw (`FrameAcceptance::formats`), naming it, instead of passing it
    on to be drawn as noise. The list was already the sink's caps; a host
    that declares fewer formats than it draws must now declare them all.
  - `parallax-player` converts a 10-bit picture to I420 before the display
    (the decoder label says `10-bit shown at 8`), and previews it.

- **Fragmented MP4 is written: `FMp4Mux`, and `DashSink` has a producer**
  (#353, feature `mp4-demux`). A `Muxer` with pads `video_0` (H.264) and
  `audio_0` (AAC) — `TsMuxElement`'s names, so a graph changes container by
  changing that one element. Its first buffer is the init segment (`ftyp` +
  `moov` with an `mvex`), flagged `HEADER`; then a `moof` + `mdat` fragment
  at each keyframe past `with_fragment_duration` (1 s), flagged
  `SYNC_POINT`. Sample durations come from the next sample's decode time,
  so only the stream's last is taken on trust; in steady state it asks the
  heap for nothing. A declared track that stays silent for ten seconds of
  the others, or ends without a word, is left out rather than holding the
  stream back; raw AAC needs `with_audio(Some(AdtsConfig))`, ADTS describes
  itself (`codec::adts::is_whole_frames`, now shared with the TS muxer).
  `examples/26_dash_output.rs` is the whole pipeline, and its manifest
  plays in ffmpeg.
  - **Fixed — `DashSink`'s manifest never named its own segments.** Its
    media template was `{prefix}$Number%06d$.m4s` while the files are
    written `{prefix}_{number}.m4s`. Nothing produced DASH before, so
    nothing noticed.
- **`TsMuxElement` carries `DISCONT` through** (#379). A break announced on
  the inputs opens one output buffer flagged `DISCONT` — so `HlsSink`
  writes `#EXT-X-DISCONTINUITY` for a *forward* jump too, which its
  timestamp rule cannot see — with the discontinuity indicator on each
  PID's first packet after it, the PCR restarted on the new clock and
  PAT/PMT ahead of the next PES. `MuxerSyncState` merges by
  `(timeline, decode time)` (new: `CollectedInput::timeline`), so a pad that
  has crossed never goes ahead of what another still holds from before.
  A flag is a break only if the clock moved: a `DISCONT` on one pad that
  leaves it within `TIMELINE_JUMP` (2 s) of the others — packet loss, an
  audio encoder re-anchoring, a reconnect — is a gap on that pad. A pad
  still on the old timeline more than 2 s after the others crossed never
  flagged the break, and is named once in a warning.
- **Breaking — an `AacAdts` TS track writes ADTS, whatever framing its AAC
  arrives in** (#361). `AacEncoder::new` emits raw access units, so
  `AacEncoder → TsMuxElement` wrote a stream whose audio nothing decoded.
  `TsMux::write_unit_into` (what `TsMuxElement` and `write_buffer` use)
  passes ADTS frames through, gives a raw unit the header of
  `TsMuxTrack::with_aac_config(AdtsConfig)`, and refuses a raw unit on a
  track without one, before anything is written. `write_pes*` stays the
  raw path.
  - New: `AacEncoder::adts()` (FDK's ADTS transport), `adts_config()`,
    `AdtsConfig::lc(rate, channels)`.
  - Breaking: `TsMuxTrack` has an `aac_config` field, and
    `create_av_klv_muxer(h265, aac)` takes the `AdtsConfig` of raw AAC
    input (`None` for ADTS frames).
- **HLS: a variant's separate audio rendition plays** (#360 — every YouTube
  stream). `HlsSrcConfig::with_audio(AudioSelect::{Auto, Language, Named,
  Off})` fetches the rendition beside the variant (packed audio — ID3 +
  ADTS — or an audio-only transport stream), interleaved a segment at a
  time; its buffers carry `Metadata::stream_id` 1, and `TsDemuxElement`
  merges them into its `audio` pad by time. Two lanes without dates are
  ordered by position, not by their playlists' own sequence numbers,
  which need not agree (#404). New: `codec::id3`,
  `demux/packed_audio.rs`, `codec::adts::AdtsClock`,
  `m3u8::{AUDIO_RENDITION_STREAM, DISCONTINUITY_SEQUENCE}`.
  - **Breaking: renditions are opt-in.** `HlsSrcConfig::default()` plays
    none (`AudioSelect::Off`), as the `hlssrc` factory already did: the
    second stream is one only `TsDemuxElement` reads. With `Off` and a
    rendition that would have played, a warning says the stream has no
    sound. `Auto` takes `DEFAULT=YES`, else the first `AUTOSELECT=YES`,
    else the first rendition with a URI.
- **Fixed — a forwarder's hand was not in the budget of the arena feeding
  it** (#396). Down a chain of `passthrough()` elements each hop holds a
  buffer while it waits to send; the budget counted one. The player's
  audio tail is four such hops, so with sound ahead of the clock the AAC
  decoder shed frames and the picture froze: 58 sheds a minute on YouTube
  480p, none now.
- **Fixed — a seek that passed the end of the stream was lost** (#391).
  The seek travels up while the end travels down; when they crossed, the
  source's task had finished and the seek was dropped at `debug!` while
  `seek()` returned `true`. Tasks now pass the end on and keep listening,
  and the run winds down from the sinks up: a sink holds its end while a
  flushing seek it sent can still come back as a flush
  (`pipeline/seek_ledger.rs`) — its own, or one a node above it began: a
  fed demuxer's ACCURATE refinement round is recorded before it leaves
  (#403). A seek that cannot reach a finished parent, and one a seekable
  source declines, are named on the bus. Muxers and anything behind an RT
  bridge still finish at their end.
- **`PipelineHandle::abort_and_wait()`** (#400): abort, then return once
  every task has been cancelled and its element dropped — so a device is
  released before the next run opens it. **`abort()` no longer plays out a
  sink's queue**: tokio cancels a task only when it next waits, and a sink
  with buffers in front of it never did until they were gone. A `cut` flag
  raised before any task is cancelled makes the sink stop where it stands.
- **Dependencies refreshed** (#399): 51 semver-compatible updates. Held
  back: `pretty-hex` at 0.4.2 (0.4.3 added a public field `retina` builds
  as a literal). The `ring` rustls provider is kept, deprecation allowed.
  `serde_json` is now a dependency of the `zenoh` feature only — nothing
  else reads JSON.
- **`parallax-player` opens YouTube addresses** (#395): watch, youtu.be,
  `/live/`, `/shorts/`, `/embed/` and `@channel/live` go through `yt-dlp`
  (`PARALLAX_YTDLP` names the program) to `HlsSrc`, with a refresher for
  the six-hour address. A googlevideo address carries its credentials and
  the viewer's IP address in the path, so a URL is shown as its host and
  its file name — a last segment whose extension has a letter in it, so a
  dotted IP or a version number is not one. That is the library's rule
  too, public as `elements::redact_url`.
- **`parallax-player` is driven over MPRIS and by media keys** (#318):
  `org.mpris.MediaPlayer2(.Player)` — play/pause, stop, next/previous,
  seek and position, metadata, volume, rate, loop, fullscreen — so the
  desktop's media controls, a headset and `playerctl` drive it. What
  arrives off the bus is checked before it is used: a NaN volume or rate
  is ignored, a position that does not fit is refused, and `xesam:url` is
  withheld for an address with credentials or a query in it.
- **`parallax-player` polish** (#325): F11, Ctrl+Q, Home/End, Shift+←/→
  (one second, frame-accurate) — each chord exactly, so Ctrl+Shift+← is
  not Shift+←; **Escape no longer closes the window** (q and Ctrl+Q quit);
  a double-click goes fullscreen without pausing on the way; ↑/↓ over the
  seek bar change the volume; previous/next buttons; tooltips naming each
  button's key; an About sheet; a folder opens as its videos in natural
  order, listed off the window's thread; a snapshot that cannot be written
  beside its file goes to the pictures directory.
- **`parallax-player` leaves a stream at once** (#400): a quality change,
  Next or Stop cuts the old pipeline rather than playing out its queue —
  it used to wait five seconds with the old stream still audible.

- **`HttpSink` and `WebSocketSink` send a buffer from where it lies** (#381).
  Each copied the payload to have something a client library could own —
  `Bytes::copy_from_slice` for the request body, `to_vec()` for the
  message. They lend the arena slot instead. Per 512 kB buffer: `HttpSink`
  544 kB of heap → 19 kB, which is what `reqwest` asks for any request
  and is the same for an 8 kB one; `WebSocketSink` 525 kB → 709 bytes.
  - New: `Buffer::lend() -> bytes::Bytes`, the buffer's bytes themselves
    as a `Bytes` — the handle cloned, nothing copied, the slot held until
    the last piece of the loan is dropped. `ZenohSink` and the RTP
    payloaders each had a private copy of it and now use this one.
  - `WebSocketSink` in text mode sends valid UTF-8 as it is, checked in
    place; text that is not valid is still sent repaired, from a copy.
- **MPEG-TS is muxed and demuxed without the heap** (#381).
  - `TsMuxElement` writes transport packets straight into the arena slot
    they leave in. An access unit used to be copied into a PES, the PES into
    packets, the packets into a vector, that into the interval's, and that
    into the slot: 48 kB asked of the heap for a 7.6 kB buffer. It is now
    3 bytes. The stream is byte for byte what it was — a test pins it.
  - `TsMux::write_pes_into(pid, data, pts, dts, options, out)` is the form
    that does it, with `TsMux::pes_bound(len)` for the room it needs;
    `write_pes`/`write_pes_with` remain, as the same thing into a `Vec`.
  - `TsDemux` reads its input where it lies. Every call used to copy the
    whole input so that a packet cut in two by the end of the last one could
    be put in front of it; that one packet is now put back together on its
    own. `TsDemux::push_into(data, &mut frames)` is `push` into a list of
    the caller's. 14 kB per 7.3 kB of output, now 14 bytes — for input cut
    on the packet grid and off it alike.
  - `MuxerSyncState::pop_next(limit)` takes the next input to write off the
    pads' queues; `collect_for_output` and `flush` are that, collected.
  - A consumer holding every slot of `TsMuxElement`'s arena no longer costs
    anything but time: inputs wait unmuxed, with the stream's continuity
    counters and PCR where they were.
- **H.264 over RTP is packetized and reassembled in the arena** (#381).
  `RtpH264Pay` and `RtpH264Depay` went through the `rtp` crate, which
  builds every FU-A fragment in a `BytesMut` of its own and every
  reassembled NAL unit in a growing one, around a copy of each input made
  to have a `Bytes` to give it: 2.5 heap bytes per byte packetized, 5.3 per
  byte put back together, eighteen allocations per access unit. Both are
  parallax's own now and write straight into the slot the data leaves in.
  The depayloader asks the heap for nothing; the payloader for the list its
  packets are returned in.
  - The packets are byte for byte the ones the crate makes (a test holds
    the packetizer to that).
  - **`RtpH264Depay` no longer fails on a bad packet.** A malformed or
    unsupported payload is dropped and counted (`DepayStats::errors`, a
    rate-limited warning), as `RtpH265Depay` has done since #240. It
    returned an error, and an error out of an element ends the run: one
    corrupt datagram stopped a camera.
  - A fragmented NAL unit whose last fragment is lost is no longer glued to
    the next unit, and one whose first is lost no longer comes out without
    its head: a start fragment opens a unit, and a fragment with no start
    before it is dropped. `FlushStart` abandons a unit half put together.
  - One-byte NAL units (end of sequence, end of stream) pass; they were
    refused as too short.
  - `RtpH265Depay` reassembles into the slot the same way, and the
    payloaders still on the `rtp` crate (H.265, VP8, VP9, Opus, AV1) are
    lent their input instead of copying it.
- **The containers are measured, and two of them stop copying** (#381).
  `tests/media_alloc_tests.rs` has a row for `Mp4DemuxSource`, `MkvDemux`,
  `FMp4Demux`, `AudioDecoderElement<AacDecoder>`, `Mp4FileSink` and
  `HlsSink`. `MkvDemux`, the AAC decoder and `HlsSink` asked the heap for
  nothing already. Two did not:
  - `Mp4FileSink` and `Mp4MuxTransform` converted every access unit to
    AVCC in a `Vec` and had `Mp4Mux` copy that into a `Bytes`: two heap
    bytes per byte written. `Mp4Mux` keeps one scratch that it takes back
    after each sample, and `Mp4Mux::write_video_sample_annex_b` converts
    into it. 14 kB of heap per 7 kB sample, now 16 bytes; the file is byte
    for byte what it was.
  - `FMp4Demux` copied every box out of its input into a `Vec` of its own
    before reading it — the `mdat`, which is the media, included — and
    built three lists per fragment. It reads a box where it lies and keeps
    its lists. What is left is the list of handles a fragment's samples
    leave in.
- **`V4l2Src` copies a frame once** (#381). On the mmap path every frame
  went from the driver's mapping into a `Vec` and from the `Vec` into the
  arena slot — for raw video, megabytes through the heap per frame. It
  goes from the mapping into the slot. (The dma-buf path never copied.)
- **`Mp4Demux` reads a sample from the file into the buffer it leaves in**
  (#389). The `mp4` crate read each one into a `Vec` of its own, from
  which it was copied — every sample of every MP4 played, once through the
  heap. The demuxer now finds a sample from the track's tables itself
  (`demux/mp4_samples.rs`, held to the crate's answers sample for sample)
  and reads it into the arena slot; H.264 and HEVC are turned into Annex-B
  where they were read. One heap byte per byte emitted, now none.
  - Reading in order no longer rescans the tables for every sample. The
    crate's lookups start from the top each time, and `ctts` has an entry
    per sample in a stream with B-frames: quadratic in the length of the
    file.
  - Tables that contradict themselves — a chunk of no samples, chunk
    zero, a sample the `stts` gives no time — are errors. In the crate
    they are a division by zero, an underflow and an `unwrap`.
  - A sample a table places outside the file is refused before memory is
    sized by it.
  - `codec::annexb::avcc4_to_annex_b_in_place` is the conversion.
- **A link keeps what it was given when a converter is spliced into it**
  (#362). Auto-inserting `videoconvert` on `a → b` replaced the link with
  default ones: a branch made lossy (`link_lossy`, `LinkPolicy::DropOldest`)
  so that it could not hold up its siblings went back to blocking them, a
  capacity set on purpose became the executor's default, and the `LinkId`
  the application held named some other edge. The hop that enters `b` is
  now the link that was made — policy, capacity, watermarks, the
  `monitor_link` handle. **`LinkId` is stable**: it names the link for the
  life of the pipeline (it was an edge index, which removing any link
  renumbers), and `LinkId::index()` is now the order the link was made in.
- **`HlsSink`: breaks in the timeline, an honest last segment, dated
  segments** (#355).
  - A buffer flagged `DISCONT` — or one whose timestamp is more than a
    segment behind the last — starts a new segment and is written as
    `#EXT-X-DISCONTINUITY`, with `EXT-X-DISCONTINUITY-SEQUENCE` counting the
    tags that have left a live window. `HlsConfig::enable_discontinuity`
    existed and was never read; it is read now and **defaults to `true`**.
    A stream that restarted its timestamps used to produce one segment as
    long as it took the new timeline to catch up with the old.
  - The last segment's `EXTINF` covers its last buffer (`…2.000, 2.000,
    1.967` is now `2.000`), and so does the segment before a break.
    `DashSink` takes the same fix.
  - `HlsConfig::program_date_time` (factory: `program-date-time`) writes
    `#EXT-X-PROGRAM-DATE-TIME` on every segment; `m3u8::format_date_time`
    is the writer beside `parse_date_time`.
  - Removed: `SegmentWriter::mark_keyframe`, which nothing called and which
    set "starts with a keyframe" under a name that said "contains one".
- **Breaking: audio encoders are handed the arena too, and packets are
  stamped from a sample clock** (part of #381).
  - `AudioEncoder::encode(samples, &mut dyn AudioPacketSink)` and
    `flush(&mut dyn AudioPacketSink)`; the `Packet` associated type is gone
    and `codec()` is required. Opus and FDK-AAC encode straight into the
    arena slot. Measured per packet through `AudioEncoderElement<Opus>`: 6
    allocations and 12.6 kB of heap for a 321-byte packet → **0 and 0**.
  - `AudioEncoderElement` gave every packet the timestamp of the buffer
    that was going in — the same one for two packets out of one buffer, and
    nobody's when the codec's frame is not the source's period. A packet is
    now stamped with the time of its first sample, by count, with its
    `duration`; a jump in the input re-anchors and is flagged `DISCONT`.
  - Encoded audio says what it is: `Metadata.format` is `Audio(codec)`,
    where it kept the input's `AudioRaw`.
  - The end-of-stream drain returns every packet (it returned the first).
  - New: `AudioPacketSink`, `OwnedAudioPackets`.
  - `AudioEncoderElement` starts over on a flush: the clock is
    un-anchored (a seek to zero is stamped zero, where mid-stream a zero
    reads as "unstamped"), the encoder is told through the new defaulted
    `AudioEncoder::reset()`, and the end-of-stream drain is re-armed — the
    executor drains on every seek and discards it, so the first seek of a
    run used to cost the stream its last packet.
- **Breaking: an encoder is handed the arena; it no longer returns packets**
  (#376, part of #381). `VideoEncoder::encode` returned `Vec<Self::Packet>`
  with `Packet = Vec<u8>`, and `EncoderElement` copied each packet into a
  second `Vec` before copying it into an arena slot — three homes for every
  packet, two of them on the heap — with nothing but bytes to say which
  frame it encoded.
  - `encode(frame, FrameId, &mut dyn PacketSink)` and
    `flush(&mut dyn PacketSink)`; the `Packet` associated type is gone.
    `PacketSink::write` lets an encoder produce straight into the slot,
    `PacketSink::copy` takes bytes it holds: one copy, into pipeline memory,
    and none on the heap. Measured per packet: `EncoderElement` 3
    allocations and 24.5 kB of heap → **0 and 0**; `H264Encoder` 10.4 kB →
    **0**.
  - A packet names its frame (`PacketOf { frame, keyframe }`) and the
    wrapper puts that frame's metadata on it. Behind `EncoderElement`,
    timestamps are now right under lookahead and reorder, AV1 keyframes are
    flagged, and the end-of-stream drain returns every packet (it returned
    the first).
  - New: `FrameId`, `PacketOf`, `PacketSink`, `InFlight`, `OwnedPackets`
    (the sink for driving an encoder by hand).
  - `V4l2M2mH264Encoder` puts the frame's number, not its PTS, in the
    buffer timestamp the driver echoes.
  - `InFlight` is the one queue of frames-inside-a-codec: `H264Decoder`,
    `VaapiDecoder` and `Rav1eEncoder` each kept their own, written by hand
    the same way. They differ only in how the codec names the frame that
    came out — by number (`claim`), in the order fed (`claim_oldest`), in
    display order (`claim_earliest`).
- **`Metadata::dts` defaults to `ClockTime::NONE`** (#357) — it was zero,
  like `pts`, so "no decode time stated" and "decodes at zero" were one
  value. Every encoder here leaves `dts` alone, which meant every frame said
  it decoded at zero, and each consumer ordering by decode time had to
  refuse to believe a zero: `TsMux` dropped the DTS of a reordered stream's
  first frame (and took its first PCR from the PTS), `effective_dts()`
  answered zero instead of the PTS on fresh metadata, the `@media` zenoh
  attachment published `dts_ns: 0` on every frame. `pts` and `duration`
  still default to zero. **If you compared `dts` with zero to mean
  "unset", compare with `is_some()`.**
- **`HlsSrc` keeps a segment to its byte range, whatever the server sends**
  (#371). A segment that is a range of a larger file (`#EXT-X-BYTERANGE`)
  was forwarded as whatever the request for it brought back — and a server
  or cache that ignores `Range` brings back the whole file, once per
  segment. The range is now cut out of the answer: skipped up to, when the
  answer is a `200`, and never longer than was asked for. A range more than
  32 MiB into an answer that ignored it fails the segment, and so does one
  that starts past the end of what the server has.
- **`Rav1eEncoder` describes each packet by the frame it encodes** (#354).
  As an `Element` it gave every packet a clone of the metadata of whichever
  frame was going in at the time. rav1e looks ahead, so that was a later
  frame: timestamps ran late by the lookahead; every packet was flagged a
  keyframe, because every raw frame is one; and the stream was labelled raw
  video. Packets now carry their own frame's timestamps, `SYNC_POINT` on
  key frames only, and `Video(Av1)` with the coded size. A resize's drained
  tail leaves ahead of the new context's packets instead of at end of
  stream. New: `Rav1eConfig::keyframe_interval` (factory:
  `keyframe-interval`), the longest a decoder joining the stream waits.
- **A URL's user and password no longer appear in errors and element names**
  (#367). `https://user:secret@host/…` is sent as Basic auth, and was quoted
  whole by every message that named the address — `HttpSrc`, `HttpCacheSrc`,
  `HttpSink`, `HlsSrc`. The query string was already left out; the userinfo
  now is too.
- **A live HLS stream can be caught up with, and changes quality without
  starting over** (#350, from the first desktop session with it).
  - **`HlsSrc` takes a seek to the end of a live presentation** —
    `SeekEvent::new(SegmentFormat::Time, SeekPosition::end(0))` — as "put me
    back at the live edge": the playlist is loaded again and the stream is
    taken up `with_live_edge` segments from its end. Flushing, so it is seen
    at once. The source is still not *seekable* (there is no range), so the
    seek goes through `PipelineHandle::send_event_upstream`. In
    `parallax-player` that is what `→` does on a live stream; it used to
    answer "there is nothing to skip to", which after a pause was not true.
  - **`HlsSrc::open_master`** opens another variant of a presentation from
    the multivariant playlist a source already read (`HlsSrc::master()`,
    `HlsSrcHandle::master()` → `HlsMaster`) instead of fetching it again.
    Twitch starts a viewing session — and an advertisement — with every
    request for that playlist, so the player's quality menu replayed the ad
    on every choice. It now stays in the session; when the origin has
    stopped honouring it, it opens a new one.
  - Fixed on the way: a fed demuxer that had passed a seek on and never saw
    it answered took the flush of the *next*, unrelated seek for the answer,
    and re-anchored its pads around the old target.
- **Fragmented MP4: `FMp4Demux`, and `EXT-X-MAP` in `HlsSrc`** (#348).
  Modern HLS is mostly not MPEG-TS: an initialization segment (`ftyp` +
  `moov`), then fragments of `moof` + `mdat`. Both halves of playing it:
  - **`FMp4Demux`** (feature `mp4-demux`) is a *fed* demuxer — bytes in,
    `video` and `audio` pads out, the shape of `TsDemuxElement`. The init
    segment is read by `Mp4Demux` itself, so a track means what it means in
    a file: H.264/HEVC leave as Annex-B with their parameter sets on entry
    points, AAC with its `AudioSpecificConfig` beside it, AV1 and Opus as
    stored, each buffer stamped with codec, size, colour and timestamps
    (decode time from `tfdt`, composition offsets from `trun`, the edit
    list applied). A fragment's tracks leave interleaved by decode time.
    `video_only()` for a graph with no sound.
  - **`HlsSrc` plays presentations with `EXT-X-MAP`** instead of refusing
    them, and **`HlsSrc::container()`** says which demuxer its bytes are
    for. The init segment is fetched once and sent ahead of the first
    media segment, of the first after it changes, and of any that does not
    continue the one before (a discontinuity, a skipped segment, a seek).
    **Behaviour change**: opening an fMP4 presentation used to be an
    error; a caller that always put `TsDemuxElement` behind `HlsSrc` now
    has to look at `container()`. `m3u8::Unsupported::FragmentedMp4` is
    gone, `m3u8::Container`, `MediaPlaylist::container()` and
    `Segment::map_byte_range` are new.
  - `parallax-player` picks the graph from the container: Twitch channels
    on the multi-codec ladder, which answer in fMP4 whatever is asked for,
    play (1350 frames in 45 s on two of them, none dropped), as does
    Apple's fMP4 test presentation.
  - Checked against ffmpeg, not against a writer of ours:
    `tests/fixtures/fmp4/` is ffmpeg's HLS muxer output — H.264 with
    B-frames + AAC, and AV1 + Opus — with ffprobe's per-packet table
    beside it, and every sample's time, size and keyframe flag is compared
    with that table.
  - Not here: seeking in a fragmented *file* (`sidx`/`mfra`), encrypted
    samples, more than one video and one audio track.

- **`HlsSrc` can play segments that are still being made** (#347, the
  prefetch half). Under the plain rules a segment exists once it is
  complete and a client joins three back: six to ten seconds behind the
  camera on two-second segments. `HlsSrcConfig::with_low_latency(true)`
  (factory: `low-latency=true`) treats the segments an origin *announces*
  as the end of the playlist — it asks for each at once, the origin answers
  as it encodes, and every chunk leaves the source as it arrives — and
  joins two from that end.
  - The announcement read is Twitch's `#EXT-X-TWITCH-PREFETCH`
    (`MediaPlaylist::{prefetch_hints, promote_hints}`, `Segment::prefetch`);
    a hinted segment takes the sequence number it will have when a later
    playlist lists it, so it is fetched once.
    `HlsSrcHandle::segments_prefetched()` counts them. (`m3u8::Segment`
    gained a public field for this; a struct literal without
    `..Default::default()` needs it added.)
  - `parallax-player --low-latency` turns it on and asks twitch.tv for the
    playlist that carries the hints (`fast_bread=true`). `--headless` now
    prints a `stream:` line — segments, prefetched, skipped, and how far
    behind the broadcast the source was reading.
  - Measured on a live channel, 75 s each: **6.7 s behind without, 3.0 s
    with**, no segment skipped. What it costs is there too: at the edge
    nothing is held in reserve, and 2 % of frames arrived after their time
    and were dropped, against none. A playout allowance for live streams
    is not built.
  - Not in this change: LL-HLS proper (`EXT-X-PART`, preload hints,
    blocking reloads).

- **A finished HLS presentation seeks, and a pipeline's position is where
  it is in the content** (#346). `HlsSrc` is seekable when its playlist has
  ended: a TIME seek lands on the start of the segment the time falls in
  (`SNAP_AFTER` and nearest are honoured), the first buffer after it is
  `DISCONT`, and the completion reports the landing. A live playlist, and a
  recording still being written, are not seekable.
  - **Two clocks, one answer.** A playlist counts from zero; the transport
    stream inside it counts from wherever the encoder's clock was — ten
    seconds, or nine hours. `SegmentEvent` has always had a field for this
    (`position`, the stream time of `start`) and nothing used it: it is now
    set by `with_stream_time`, and **`PipelineHandle::position()` reports
    stream time**, not the last timestamp. For every other source the two
    are the same number and nothing changes. Behind `HlsSrc`, a
    presentation whose first timestamp is 10 s is at position 0, its
    duration is its length, and "one minute in" is a seek to one minute.
    The position also runs on through an `EXT-X-DISCONTINUITY`, where the
    timestamps leap.
  - `TsDemuxElement` learns what its source counts in from the source's
    segments. Behind a file it still turns a TIME seek into a byte
    estimate; behind a source that counts in time it passes the seek on
    (less `ACCURATE` — the pads' new segment starts at the request either
    way, so a seek into the middle of a ten-second segment shows the frame
    that was asked for). One `SeekDone` per seek, the source's.
  - A source that answers `query_duration` in Time and stamps nothing opens
    a Time segment from zero, where it used to get "bytes from zero".
  - `parallax-player`: the seek bar, the seek keys, frame step and resume
    work on an on-demand stream — a twitch.tv video included — and the bar
    starts at zero.
  - New: `SegmentEvent::{with_stream_time, stream_shift}`,
    `SeekFlags::without`, `MediaPlaylist::locate`.

- **`HlsSrc`: an HLS client** (#345, feature `hls` = `http` + `mpeg-ts`).
  Plays a master or media playlist, live or on demand, as one continuous
  MPEG-TS byte stream — it is a *source*, not a demuxer, so the graph behind
  it is the one a `.ts` file plays through
  (`HlsSrc → TsDemuxElement → decoders`) and everything `TsDemuxElement`
  learned in #342/#343 applies unchanged.
  - Variant selection at construction (`VariantSelect::{Best, Lowest,
    MaxHeight, MaxBandwidth, Named}`), among the variants this build can
    decode — and among those with a picture: an audio-only variant is the
    lowest of every menu it is on, and is played when asked for by name; the menu is posted as a `StreamCollection`. No mid-stream
    adaptation: a different variant can be a different codec, hence a
    different graph.
  - The live loop of RFC 8216 §6.3.4: joins three segments back from the
    end (`HlsStart::Beginning` instead plays a recording that is still
    being written from its first segment), reloads one segment duration after a load that brought something
    and half a target duration after one that did not (the rule of the
    RFC's successor draft, and of every deployed player — the RFC's own
    "a target duration" turns 2 s segments under a 6 s target into bursts
    of three), follows the media sequence, ends at `#EXT-X-ENDLIST`. One
    segment downloads ahead of the one being fed to the pipeline. A window
    that slides past the read position, and a segment that cannot be
    fetched, are skipped with a bus warning and a `DISCONT` on the next
    buffer; on demand a missing segment is an error instead.
  - Falling out of the live window resumes at the oldest segment still
    listed, or with `HlsRejoin::LiveEdge` near the live edge. A source that
    was not read from for longer than its playlist covers — a paused
    pipeline — reloads the playlist first instead of requesting, one 404 at
    a time, the segments the origin has discarded since.
  - `#EXT-X-DISCONTINUITY` becomes `BufferFlags::DISCONT` on the first
    buffer of its segment, which is what `TsDemuxElement` re-anchors on.
  - `HlsSrcHandle` (`control()`): variant, media sequence, segment and
    reload counters, bit rate, and `live_latency()` from
    `EXT-X-PROGRAM-DATE-TIME`. `with_url_refresher` supplies a new playlist
    URL when a signed one expires mid-session.
  - `elements::streaming::m3u8` — the playlist parser, public and
    unfeatured. `HlsSink`'s playlists are round-tripped through it.
  - Factory name `hlssrc` (`parse_async`); `examples/65_hls_play.rs`.
  - Not yet: LL-HLS parts (#347). Encrypted playlists are refused by name.
- **`parallax-player` opens addresses, and knows a live stream from a
  file** (#350). `parallax-player twitch.tv/somebody`, an HLS playlist URL,
  a link dropped on the window, or **Open Location…** (`Ctrl+L`). The graph
  is `HlsSrc → TsDemuxElement → H.264 / AAC`, and the same graph behind
  `FileSrc` plays a local `.ts` file, which nothing in the player could
  before. A live stream shows `● LIVE` and its latency where the seek bar
  would be; the seek keys, frame step and speed control say why they do
  nothing; a pause that outlasts the playlist's window rejoins at the live
  edge and says so; the ⚙ menu lists the stream's qualities (`--quality`
  from the command line); a broadcast that stops is "The stream has ended",
  not an error. Recents remember the address, not the token-bearing
  playlist it resolved to. `--headless` takes an address.
- **`AudioConform`** (#350): an element that brings whatever audio arrives
  to one fixed rate and channel count, reading the input format per buffer
  and passing matching buffers through untouched. For the sink behind a
  stream whose encodings need not agree — a 44.1 kHz advertisement spliced
  into a 48 kHz programme played 8.8 % fast through a device opened for the
  programme.
- **Fixed — `AudioResample` clicked at every buffer boundary.** Both its
  kernels interpolated the last output samples of each block against input
  that had not arrived yet — read as zero (cubic) or as a repeat of the last
  sample (linear) — so anything that went through `audioresample`, which
  negotiation inserts by itself, carried a discontinuity every 21 ms. Output
  is now produced only once the samples it depends on have arrived; where
  the input is cut into blocks no longer shows.
- **Fixed — an HTTP error quoted the whole URL, query string included.**
  `HttpClient` names the URL in its errors without the query — where a
  signed URL keeps its credential — and then appended reqwest's own message,
  which ends "for url (…)" with the URL whole. Every connection error since
  #341 carried the token it was written to leave out, onto the bus and into
  logs. The cause chain is now described without its URL.
- **`parallax-player` resolves twitch.tv addresses** (#349).
  `src/twitch.rs` turns `twitch.tv/<channel>` and `twitch.tv/videos/<id>`
  into the HLS playlist `HlsSrc` opens: one GraphQL request for the
  channel's state and a playback token, then the playlist URL the token
  unlocks. It lives in the player because it depends on Twitch's
  undocumented web API; the library knows the name of no service. What
  goes wrong is said in words — the channel does not exist, is not live,
  is not shown in this region, is for subscribers, or the API now wants a
  browser integrity check — instead of as an HTTP status.
  `parallax-player --resolve <address>` prints the playlist URL (or the
  reason), and `just play-twitch <channel>` resolves and plays a live
  channel for the check no test can make. `Resolver::refresher` is the
  hook `HlsSrcConfig::with_url_refresher` takes, so a session outlives its
  token.
- **Fixed — `TsDemux` took a video PES packet for an access unit.** It is
  one in most streams and the format does not promise it: a PES timestamp
  refers to the first access unit that *commences* in the packet. A muxer
  that puts its packet boundaries late — each packet opening with the tail
  of the previous picture — produced a stream in which not one frame
  decoded. H.264 and H.265 access units are now cut at their delimiters
  once a stream has shown one (the tail ahead of a packet's first delimiter
  finishes the unit before; the packet's timestamp goes to the unit the
  delimiter opens), and a stream with no delimiters is one unit per PES as
  before.
- **Fixed — `TsDemux` lost an access unit per stream at every HLS segment
  join.** A packager that writes each segment with a fresh muxer restarts
  every PID's continuity counter, and the demuxer read the jump as packet
  loss and dropped the unit it was assembling — which at a join is the last
  one of the old segment, and whole. Measured on a public test stream: one
  video frame and seven audio frames per join. A counter jump on a packet
  that *starts* a PES now closes the unit before it as complete, unless that
  unit declared a length and falls short of it; a jump in the middle of a
  unit drops it, as before.

- **Breaking — the HTTP elements are async, on `reqwest`** (#341). `ureq`
  arrived when every element was synchronous, and the tree has since moved
  the other way: `HttpSrc` and `HttpCacheSrc` were the last built-in sources
  whose `produce` did a blocking socket read on a tokio worker, their
  seekability probe was a blocking GET inside `is_seekable(&self)` — so
  `Executor::start`, documented as synchronous, blocked for up to the timeout
  against a server that had stopped answering — and `HttpSink`'s request ran
  on the blocking pool, where nothing can cancel it.
  - **`HttpClient`**: a cheap-to-clone handle to one connection pool, with
    parallax's own `HttpRequest`/`HttpResponse` — no reqwest type is public.
    Every HTTP element takes one (`with_client`); `HttpClient::shared()` is
    the default. TLS is rustls with the `ring` provider (handed to the
    client, never installed process-wide) and Mozilla's roots compiled in.
  - **`HttpSrc::new(url)` → `HttpSrc::open(url).await`**, or
    `HttpSrc::builder(url).with_timeout(..).with_header(..).open().await`;
    `add_source` → `add_async_source`. The same for `HttpCacheSrc`
    (`with_cache_file` is a builder option and no longer fallible on its
    own). Opening issues the first GET — which is also the response
    `produce` reads, so it costs no extra request — and fails there if the
    server is unreachable or answers 4xx/5xx.
  - **`Pipeline::parse("httpsrc …")` → `parse_async`**, likewise
    `httpcachesrc` (`parallax-launch` already uses it).
  - `with_timeout` bounds the wait for response headers and how long a body
    may go quiet — not the whole download, which the old client's did.
  - `stop()` and seeks no longer wait for the network: every wait is bounded
    at 100 ms. A body chunk larger than the chunk size is split across
    buffers; a smaller one is emitted at once.
  - `HttpSink` issues its request natively; the factory accepts
    `method=patch`.
  - Kept, and tested as before: `Range: bytes=N-` on every request, a 200
    after a real Range is an error, a past-the-end seek clamps to a clean
    EOS without a request, an End-relative seek needs a known total, a
    backward seek into `HttpCacheSrc`'s cache is served from disk with no
    request.
  - Element names and error messages no longer include a URL's query string
    (where a signed URL keeps its token), and building a name no longer
    panics on a multi-byte character at byte 30.

- **A muxer is told which pad a buffer arrived on** (#351). The executor kept
  a muxer's inputs per pad and then called `AsyncElementDyn::process`, which
  has no pad argument; `MuxerAdapter` filled the gap with a counter that
  advanced on every *buffer*. The first buffer arrived on `PadId(0)`, the
  second on `PadId(1)`, the third on `PadId(2)` — so `TsMuxElement`, the one
  muxer in the tree that looks, failed with `Unknown pad ID: PadId(1)` on the
  second buffer of every pipeline it was ever put in. Nothing caught it: every
  test muxer ignored its pad and every `TsMuxElement` test drove `push`/`pull`
  by hand. Now `Muxer::pad_name` names the input pads (the mirror of
  `Demuxer::pad_name`; `TsMuxElement` answers `video_0`/`audio_0`/`data_0`),
  `Pipeline::add_muxer` registers them, and the executor resolves every input
  link to a pad at `start()`: `link_pads(src, "src", mux, "audio_0")` goes to
  that pad, plain `link(src, mux)` links take the pads no link named **in the
  order the links were made**, and a pad name the muxer does not have is
  refused by `link_pads` with the list of pads it does have. `Muxer::input_ended`
  reports each pad's end as it happens — a muxer waiting on a required pad used
  to hold its other inputs until the whole run was over.
  **Breaking — plugin ABI 16**: `AsyncElementDyn` gained `mux_pads`,
  `process_mux`, `process_mux_inline` and `mux_pad_ended`. A `Muxer` whose
  `inputs()` is empty is unaffected and sees every buffer on `PadId(0)`.

- **HLS and DASH segments start at keyframes** (#344). `HlsSink` and
  `DashSink` decided where a segment may start from a custom metadata key,
  `"video/keyframe"`, that nothing in the tree ever set — so the answer was
  always no, and every segment was force-cut at twice the target duration, in
  the middle of a GOP, with a warning per segment. A player joining at the
  live edge had nothing to decode until the next IDR. Both sinks read
  `SYNC_POINT` now, and the flag survives the muxer: **`TsMuxElement` opens an
  output buffer at every video keyframe**, flags it, and writes PAT/PMT and a
  PCR ahead of it with `random_access_indicator` set, so a file cut there is
  one a decoder can open cold. `tests/hls_segment_tests.rs` runs
  `videotestsrc → H264Encoder → TsMuxElement → HlsSink` and puts every segment
  through a fresh decoder. `DashSink` also takes its initialization segment as
  the `HEADER`-flagged buffer rather than a second key nothing set
  (`"mp4/init_segment"`); it still has no producer — there is no fMP4 muxer.
  `examples/25_hls_output.rs` is a real encode now (features `h264`,
  `mpeg-ts`), where it used to feed the sink fake packets and set the key
  itself.

- **The MPEG-TS muxer, as a real pipeline found it** (#344):
  - `psi_interval` counts packets since the last PSI. The counter was never
    reset, so past the first interval PAT/PMT preceded *every* PES.
  - A PES shorter than a packet, on a packet that also carried a PCR, was
    padded with `0xFF` **after the payload** — so the padding was part of the
    access unit. Stuffing is always adaptation-field stuffing now.
  - An access unit at PTS zero went out with no PTS and no PCR (`nanos() > 0`
    was the test for "has a timestamp"), which is the first frame of every
    stream an encoder produces. On audio and video tracks only `NONE` is
    absent; a data track keeps "zero is unstamped", because asynchronous KLV
    is a legitimate stream. A DTS is written only when it differs.
  - The PCR follows the DTS, not the PTS.
  - `TsMuxElement`'s sync target stalled on the first empty interval and never
    moved again: any stream under 25 fps was buffered whole until `flush`.
  - An output buffer's PTS is its first access unit's; it was the *next*
    interval's target, one interval late. Buffers are stamped
    `format = MpegTs`.
  - **Pads are merged, not sorted.** `MuxerSyncState` sorted everything it
    collected by PTS, which put a B-frame ahead of the P-frame it references.
    A pad's own order — decode order — is never disturbed now; pads are
    interleaved by decode time, video first on a tie.
  - New: `TsMux::write_pes_with(.., PesOptions)` for per-access-unit
    signalling; `TsMux::write_buffer` passes the buffer's keyframe flag.

- **`EncoderElement` says which packets are keyframes** (#344). Its output
  metadata is a clone of the raw input frame's, and every raw frame is a sync
  point — so every encoded packet claimed to be one. The flag is read from the
  bitstream now (H.264/H.265 IDR/IRAP, VP8/VP9 frame header, every MJPEG
  frame) and cleared where there is no parser (AV1). `H264Encoder`, which is
  an `Element` in its own right, was already correct; this is the generic
  wrapper `V4l2M2mH264Encoder` runs in.

- **A transport stream's timeline may break, and running time carries on**
  (#343). Two things break one, and `TsDemux` handled neither:
  - **The 33-bit rollover.** PTS, DTS and the PCR wrap every 26.5 hours and
    encoders do not start at zero, so a 24/7 channel can wrap at any moment
    of a session; read raw, the timestamp jumped back 26.5 hours. All three
    are unwrapped now (nearest-value rule; a PES's PTS and DTS share an
    epoch).
  - **A discontinuity** — an HLS ad break, an encoder restart, two captures
    concatenated. The jump ran straight into the segment anchored at the
    first PTS: forward, every paced sink waited out the gap and the picture
    froze for as long as the jump; backward, everything was below the
    segment start and dropped. `TsDemuxElement` now reacts to
    `BufferFlags::DISCONT` on its input (`TsDemux::discontinuity()`): it
    emits what the old timeline was still assembling, rebuilds the parser
    (the PMT may name new PIDs under the same table version), and stages a
    `Segment` anchored at the new timeline's first timestamp, whose `base`
    the executor fills with the running time already played — the hand-off
    `with_loop` uses. Both pads cross together; the first buffer each emits
    afterwards is flagged `DISCONT`.
  - **A clock that jumps unannounced** is treated the same, keeping the
    parser: a PCR more than `TsDemux::with_jump_threshold` (default 2 s,
    `None` to disable) from the one before it starts a new timeline at that
    packet.
  - `H264Decoder` and `VaapiDecoder` start clean on a `DISCONT` **keyframe**
    (their in-flight timestamps would otherwise be dealt to the new
    timeline's pictures); `AudioDecoderElement` resets its decoder and its
    running position on any `DISCONT`. A `DISCONT` delta frame — a gap on a
    lossy link, not a splice — leaves the video decoders alone.
  - The executor's fed-demuxer branch polls `Demuxer::take_downstream_event`
    (only the source-style branch did).

- **`TsDemuxElement` seeks a stream that does not start at zero** (#343). The
  byte index stored nanoseconds *since the first PCR it saw*, while every
  seek target is an absolute PTS. The two agree only for a stream starting at
  zero — every test fixture, no broadcast or camera stream. A capture ten
  hours into its clock looked up "ten hours" in an index spanning a minute
  and landed at the end of the file.

- **AAC plays out of MPEG-TS** (#342). A transport stream carries AAC as
  ADTS — every frame behind its own header, several frames to a PES, one
  timestamp per PES. `TsDemux` handed that PES on whole, and `AacDecoder`
  needed an `AudioSpecificConfig` at construction and bare access units, so
  `TsDemuxElement → AudioDecoderElement(AacDecoder)` could not be built: no
  `.ts` file's audio could be decoded by anything in the tree.
  - `codec::adts`, always compiled like `annexb`: `AdtsHeader::parse`, a
    frame iterator, `find_sync`, `AdtsConfig::audio_specific_config`, and
    the header writer, moved from `mp4.rs` so one module owns both
    directions.
  - **`TsDemux` emits one buffer per ADTS frame**, header on, stamped from
    the PES timestamp plus a sample count (not a sum of rounded durations),
    with `dts = pts` and a duration. A frame split across two PES packets is
    carried over.
  - **`AacDecoder::adts()`** configures itself from the first header and
    rebuilds when the configuration changes mid-stream — an ad break
    switching 44.1 ↔ 48 kHz. `AudioDecoderElement` stamps the new `AudioRaw`
    on the first frame after. LATM is refused by name. HE-AAC in ADTS is
    signalled implicitly and decodes its LC core only.
  - **Breaking, in behaviour**: an `AacAdts` PID's buffers are frames now,
    not PES payloads, and bytes on such a PID that are not ADTS are skipped
    with a warning rather than passed through.

- **`TsDemux` returns every access unit** (#342). Two losses, both silent:
  - The last access unit on each PID. A PES has no end marker — the parser
    learns one is complete when the next starts — and `TsDemux::flush`
    drained the output queue without the one still being assembled. Every
    stream lost its final video frame and its final audio frame.
  - Everything past the arena's free slots. A slot was taken per frame, all
    frames from one input are alive at once before the first is routed, and
    the collector's answer to an exhausted arena was to drop the access unit.
    64 KiB of 128 kbit/s audio is some 190 frames. Frames from one call now share
    one arena slot, sliced; with none free they wait for the next call.
  Also: a PES with no timestamp leaves `pts = NONE` rather than zero.

- **`TsMux` rounds timestamps to the nearest 90 kHz tick** (#342). It
  truncated, and so does a demuxer converting ticks back to nanoseconds — so
  the two errors added, and every `tsdemux → tsmux` pass moved every
  timestamp one tick earlier.

- **`Mp4Demux::with_adts_aac` no longer mislabels what ADTS cannot say**
  (#342). The header's profile field is two bits; the old writer masked the
  object type into them, so an explicitly signalled HE-AAC track (object type
  5) got a header claiming AAC Main. Such a sample now goes out without one.

- **A source with its own arena no longer starves after `slot_count` buffers**
  (#351). `SourceAdapter::with_arena` — what `Pipeline::add_source_with_arena`
  builds — took slots with `SharedArena::acquire` and never called `reclaim`,
  so slots its consumers had dropped stayed *released* rather than *free* and
  the source saw an exhausted arena for the rest of the run: an endless
  `WouldBlock` for a source that checks `ctx.has_buffer()`, a panic in
  `ctx.output()` for one that does not. It reclaims on a miss now. Found by
  `examples/16_mpegts.rs`, which could not get past its eighth frame and now
  runs to the end.

## [0.11.0] — 2026-11-29

A cleanup release with breaking changes throughout — see the **Breaking**
entries; the plugin ABI is now **15**, and `parallax-pipeline-macros` is
**0.2.0** (publish it first). The headline fixes are `PipeWireSink`
actually playing what it is given, AC-3 audio, MP4 composition-time
timestamps, and a `parallax-player` that behaves like a desktop video
player.

- **`LoopControl`: the gapless loop is a live switch** (`956abc6`).
  `Mp4DemuxSource::with_loop`/`MkvDemux::with_loop` were construction-time
  flags; both demuxers now implement `Controllable`, and `control()` hands out
  a `LoopControl` (cloned before `start()`) that can be flipped while the file
  plays. It is read only at end of file: switched off mid-lap, the lap plays
  out and the stream ends; switched on after EOS, that run is over. No ABI
  change.

- **`parallax-player`'s interface, after GNOME Showtime** (`6889a4f`). A
  borderless window with the picture edge to edge and a fading chrome
  (top-corner controls with the band between them as the title bar, ±10 s
  and play/pause in the middle, title, repeat, volume, settings and a
  full-width seek bar along the bottom); menus for volume, playback speed,
  audio language, subtitles and output; a keyboard-shortcuts sheet built from
  the tested key map. **Repeat** cycles off / all / one, and *one* switches
  the demuxer's loop through `LoopControl`, so a repeating video rewinds in
  place. **Resume** offers to pick a file up where it was left, holding the
  pipeline paused so the opening is never heard. **Show in Files** goes
  through the portal, and **drag-and-drop works on Wayland**, which winit
  does not implement: the player runs its own data device on the window's
  connection, renewed on keyboard focus changes because mutter routes a drag
  to the first device in its list.

- **Packaging** (#309). docs.rs now builds the pure-Rust feature set with
  `doc_cfg` labels (it built no features, so codecs, demuxers, network and
  display were undocumented there); the crate ships `src`, `examples`,
  `benches` and the top-level docs only (it carried `plans/`, CLAUDE.md, the
  flatpak and CI files); the `data-structures` category is gone.
  `parallax-player --version` works, the player and `parallax-iced` are
  versioned with the engine, the AppStream data lists every release and has
  screenshots, and the release workflow refuses a tag that disagrees with
  `Cargo.toml`.

- **CI covers what it claimed to** (#320, #300). The real player window runs
  under a headless weston on lavapipe, `parallax-iced`'s render tests fail
  rather than skip without an adapter, the desktop file and AppStream data
  are validated, `libcamera,hotplug` and the PipeWire tests run, and the
  media job enables `eac3`. #300's "flaky under load" test was in fact
  exhausting its arena: a pusher that lost the serialized `reclaim()` race
  found no slot and died (713 of 800 = one pusher after its 13th buffer).

- **`parallax-player` remembers, shows and says** (#317). Volume, mute,
  speed, subtitle size, repeat and window size persist in
  `$XDG_STATE_HOME/parallax-player/settings` (command-line flags win), and
  the resume point is written every 30 s while playing rather than only on
  quit or a switch. Volume, mute, speed, repeat and subtitle-size keys leave
  a transient readout. A film that plays without sound says why ("No sound:
  the audio device 'x' is unavailable", "No sound: … audio is not
  supported") instead of only logging it. The window title is the film's
  name, then "Parallax Player", not codec details. A player that cannot open
  its window posts a desktop notification when not started from a terminal
  (the Flatpak gains `--talk-name=org.freedesktop.Notifications` for it).

- **`parallax-player`: playback states and subtitles from the interface**
  (#315, #316).
  - The end of the last file is a state, not a dead end: Play shows, the
    chrome stays up, Space or a seek rebuilds the file at the target (a seek
    used to be sent to a finished pipeline: "this source cannot seek"), Esc
    goes back to the start page.
  - A track or output-device change resumes through the resume prompt's
    hold → seek → release, so no moment of the opening is seen or heard, and
    a paused film stays paused.
  - A recent file on the start page opens even after a failed open (it was
    queued behind the failed entry).
  - Subtitles: a dropped or opened `.srt` attaches to the film playing
    instead of stopping it; `film.srt`/`film.*.srt` beside a film are
    offered in ⚙ → Subtitles, which also gains *Load from File…*; sidecars
    belong to playlist entries (`--sub` attaches to the first). A sidecar is
    no longer pushed into the engine's cue store: it is parsed off the
    interface thread and looked up by media position, which fixes three bugs
    the store had for a whole file — a 64-cue cap, drift after a seek or a
    rate change, and no re-show on a backward seek. Latin-1 files load
    (lossily) instead of failing.

- **`parallax-player` keeps the screen awake and behaves as one application**
  (#312, #313). It holds an XDG-portal idle inhibition while a film plays
  (released on pause, at the end, on close) — anything longer than the blank
  timeout used to go dark mid-scene. The window now has an application id
  (`com.github.p13marc.ParallaxPlayer`: the Wayland `app_id`, the X11
  `WM_CLASS`, and `StartupWMClass`), so the desktop matches it to its desktop
  file — it was empty, giving a wrong icon and a second dock entry. A second
  launch hands its files to the running player over the session bus
  (`org.freedesktop.Application`) and exits, instead of opening another
  window; `--new-window` opts out. The desktop file takes `%F` (one process
  for a multi-file selection, not one per file) and adds
  `video/quicktime`/`video/x-m4v`. The recent-files list is saved atomically.

- **AC-3 plays** (#311). `MkvDemux` recognised `A_AC3` and declared no
  format for it, and the player mapped only E-AC-3 to a decoder, so the most
  common audio track in disc rips played as silence. AC-3 is now declared as
  `AudioCodec::Eac3` (one decoder takes both bitstreams) by the MKV, MP4 and
  MPEG-TS demuxers. MP4 recognises the `ac-3`/`ec-3` sample entries the mp4
  crate drops — new `Mp4Codec::Ac3`/`Eac3` (**breaking** for exhaustive
  matches) — and reads the rate and layout from `dac3`/`dec3`; it reported
  every such track as 44.1 kHz, which opened the device at the wrong rate.
  The player names AC-3 apart from E-AC-3 in its track list. With only the
  `eac3` feature, `parallax::elements` now exports the `AudioDecoder` trait
  `Eac3Decoder` implements. Fixtures `tiny_h264_ac3.{mkv,mp4}` and
  `tiny_h264_eac3.mp4`.

- **`PipeWireSink` plays what it is given** (#321). It connected with no
  format at all and copied `min(buffer, quantum)` per cycle, dropping the
  rest of every pipeline buffer — three quarters of each 4096-frame buffer
  at a 1024-frame quantum. It now connects in the format the buffer declares
  (`MediaFormat::AudioRaw`; a new stream on a format change; `with_format`
  pins one and fixes the caps — **breaking** only in that an undeclared
  payload with no pinned format is now an error instead of noise), carries
  audio across quanta and pads underruns with silence, queues at most
  100 ms (that is the back-pressure), declares that latency, holds its queue
  through a pause, mutes at rate ≠ 1 the way `AlsaSink` does (#280), and at
  end of stream waits until the device has played the last sample. A
  missing daemon fails construction; a named `device` that is absent fails
  the run rather than falling back to the default output. The factory takes
  `rate`/`channels`/`format`. Verified against a PipeWire null sink: a 2 s
  tone records as 2.000 s with no gap or discontinuity, and a 1 s pause
  loses nothing. It does not provide a clock yet (#330).

- **Breaking — honest error variants** (#314). `Error::InvalidSegment`
  ("invalid memory segment: …") was what most *pipeline* errors were built
  as: state-machine misuse, bad links, `validate()`, negotiation failures, a
  dav1d decode error. It is gone. `Error::Memory` covers the arena/IPC/
  mapping faults it was named for, the new `Error::Negotiation` covers caps
  negotiation (including converters needed under `ConverterPolicy::Deny`),
  graph and executor errors are `Error::Pipeline`, codec failures
  `Error::Element`, unsupported pixel formats `Error::InvalidCaps`.

- **Breaking — the pre-0.11 API cleanup** (#322). Plugin ABI **14 → 15**.
  - `elements::AudioFormat` → `SymphoniaFormat` (`#[non_exhaustive]`, no
    `Pcm`): its variants are feature-gated, so enabling `audio-flac` anywhere
    in a graph broke downstream matches, and it shared a name with the
    prelude's `format::AudioFormat`.
  - One pixel-format type for frames: `codec::common::PixelFormat` (exported
    as `elements::CodecPixelFormat`) and `testing::videotestsrc::PixelFormat`
    (exported as a bare `elements::PixelFormat`, with its own `Rgba32`
    spelling) are folded into `format::PixelFormat`. `VideoTestSrc::with_pixel_format`
    takes it and returns `Result` (it draws Rgb24/Rgba/Bgr24/Bgra). The codec
    `SampleFormat` is folded into `format::SampleFormat` the same way.
  - Deleted: the deprecated zenoh `samples_sent`/`bytes_sent` shims, the `tee`
    parse alias (an unknown-element error now says where it went),
    `HwEncoderElement` and the `HwVideoEncoder` trait (no implementation ever
    existed), `Dav1dDecoder::with_settings` (use `with_operating_point`,
    `with_all_layers`, `with_frame_size_limit`, new), and `ExecutionHints`'
    `trust_level`/`crash_safe`/`uses_native_code` with `TrustLevel`,
    `trusted()`, `native()`, `untrusted()` — process isolation was removed long
    ago and nothing read them.
  - `memorycopy` no longer registers CPU↔GPU converters that passed buffers
    through untouched: such a mismatch is now a negotiation error, and a
    `MemoryCopy` asked for a direction it cannot do refuses the buffer.
  - Third-party types out of signatures: `RtspConfig::teardown` is an
    `RtspTeardown`, `ZenohSink::with_encoding` takes a string, and the zenoh
    crate is re-exported as `parallax::zenoh` for session sharing.
  - A node name used twice is a construction error (`validate`/`prepare`) —
    the second node used to replace the first in every name lookup, silently.
    `PipelineBuilder` no longer panics on a link failure: `build()` returns it,
    and the `>>` chains surface it from `run()`.
  - `LibCameraSrc` reports device faults (mapping a buffer, creating or
    filling a request) as errors instead of panicking its capture thread.
  - **The `macros` feature works**: `parallax::macros::{pipeline_element,
    plugin}`. The proc-macros generated code naming a trait that no longer
    existed and `#[no_mangle]` (rejected by edition 2024), and the feature
    re-exported nothing. They now pick the adapter from `element_type`
    (`Element` default, `Transform`, `Source`, `Sink`) and are compiled by
    `tests/proc_macros.rs`. `parallax-pipeline-macros` goes to **0.2.0** and
    must be published before this crate.

- **Toolchain 1.100, and the dependency round Renovate could not land**
  (#310). The pin moves to Rust 1.100 (`rust-toolchain.toml`, CI's
  `RUST_VERSION`, and now `publish-crates.yml` too — `tests/toolchain_pin.rs`
  checks all three); the MSRV stays 1.97. `dav1d` 0.12.1 (0.12.0's
  `Dav1dPicture` binding omitted `n_itut_t35`, shifting every field after
  it), `libcamera` 0.8 (bindings for the system 0.7.1/0.7.2 the hosts ship),
  `oxideav-ac3` 0.0.12, and `h264-reader` 0.9 — whose scaling lists are now
  raw `next_scale` syntax rather than resolved values, so the Vulkan SPS/PPS
  marshalling resolves them itself (a list that freezes part-way repeats its
  last value). `retina` already used 0.9, so the duplicate 0.8 is gone. `lru`
  and `opus` 0.4 stay declined, now as Renovate rules, and Renovate no longer
  touches the toolchain at all — a lone pin bump is exactly the drift the pin
  exists to stop.
  Rust 1.100's cargo reports unused dependencies: `anyhow` is gone,
  `tracing-subscriber` is only built with `cli` (a library must not install
  a subscriber), and `define_plugin!` now expands through
  `parallax::plugin::paste` — it used to name `paste` directly, which
  resolved in the *plugin's* crate and made every plugin author add `paste`
  to their own manifest.

- **MP4: files whose sample entry has its configuration box second now
  open** (#305). mp4 0.14 takes the first child of `avc1`, `hev1`, `vp09`
  and `mp4a` for its `avcC`/`hvcC`/`vpcC`/`esds`, and rejected the whole
  file ("avcc not found") when a muxer had written `pasp` first. `Mp4Demux`
  now shows the crate those entries with the configuration box moved to
  the front, a same-length reordering that moves no other byte of the file.

- **MP4: B-frame streams are stamped on composition time** (#304).
  `Mp4Demux` read `mp4::Mp4Sample::start_time`, which is the crate's
  *decode* time, as the PTS, and derived the DTS by subtracting the `ctts`
  offset. A reordering decoder (VA-API H.264) then emitted frames out of
  timestamp order, and the player dropped up to half of them as late; the
  software path hid it. The PTS is now `start_time + ctts` and the DTS
  `start_time`, both less the edit list's shift, so that an x264 file's
  first frame is shown at zero instead of one to three frames behind its
  audio. A seek's reported landing equals the PTS of the sample it lands
  on, and its target is taken onto `stts`'s decode clock before the lookup:
  audio behind a leading empty edit was sought that edit's duration late,
  and on a B-frame track `SeekSnap::Before` could land after its target.

- **Dependencies refreshed, and two registrations no longer outlive their
  fd.** `cargo update` across the tree, plus `ashpd` 0.13 → 0.14,
  `quick-xml` 0.41 → 0.42 and `oxideav-ac3` 0.0.11. It clears what
  `cargo deny` had started failing on — `url`'s `Url::origin()` stack
  overflow, the quinn-proto and rustls batches under zenoh, and the zbus 5
  family ashpd 0.13 held in place. Two bumps are deliberately not taken:
  `lru` 0.18 would sit beside the 0.16 iced's text renderer pins, and
  `opus` 0.4 swaps the system libopus for a vendored copy built with cmake.
  tokio deprecated `AsyncFd::new`/`with_interest` as unsound and made the
  replacement `unsafe`, with a contract: the fd stays open, and the same fd,
  until the `AsyncFd` is dropped. Writing that contract down at the four
  call sites found two that did not keep it. `AlsaSink` declared its PCM
  above the cached poll registration, and fields drop in declaration order
  — so it closed the device first and then deregistered a number the kernel
  was already free to reissue; the fields are reordered. `FdSink` had the
  same shape and, for a borrowed fd, no way to promise anything at all; its
  registration now owns a duplicate of the descriptor. The minimum tokio is
  **1.53.3**, the first release with `AsyncFd::register`.

## [0.10.1] — 2026-08-30

- Flatpak: the 0.10.0 flatpak job died in bindgen — the base freedesktop
  Sdk ships no clang at all. The manifest now pulls the `llvm20` Sdk
  extension and sets `LIBCLANG_PATH`; verified with a full local
  flatpak-builder run on the 25.08 runtime (app builds, binary runs).
  No engine changes.

## [0.10.0] — 2026-08-29

The fleet-uniformity release (myserver#33). No engine features — this is
the release that packages and re-plumbs:

- **`parallax-player` ships as a flatpak**: `com.github.p13marc.ParallaxPlayer`
  on flatpak.marcpardo.eu, built by CI on the freedesktop 25.08 runtime
  (software rendering in CI; the GPU lane stays on the workstation).
- **Toolchain rejoins the fleet at 1.97** (the 1.98.0 pin was the hotfix for
  the `@stable` drift of 2026-08-18; bumps are now fleet-wide by checklist).
- **zenoh 1.9 → 1.10** (no code changes).
- CI: `workflow_dispatch` re-runs with a tag input on the release workflow
  (API-driven create+attach, idempotent), cargo-deny supply-chain lane,
  `publish-crates.yml` dispatch lane.

## [0.9.0] — 2026-08-28

Sixty-one commits since 0.8.0, and the release the engine grew an
*application*. `parallax-player` and `parallax-iced` are new workspace crates
(both `publish = false`): a real player — playlist, seek previews, frame
stepping, subtitles, track and audio-device selection, a diagnostics panel —
built on the public API, plus the reusable Iced widget layer under it.

That application is what earned this release its `Fixed` section. Nothing
exercises a pipeline like a human scrubbing, pausing and backgrounding it, and
almost every fix below was found that way: A/V synchronization anchored on two
independent guesses, a flushing seek that could deadlock a paced pipeline, a
sink that reported what it *offered* as what it *sent*, and a hidden window
that dragged the whole pipeline — audio included — into a self-sustaining
low-rate equilibrium it never left.

Every out-of-tree plugin must be rebuilt: the plugin ABI went **12 → 14**.

### Breaking

- **A zenoh publish error drops the sample instead of ending the run** (#258).
  A failed `put` returned `Err` from `ZenohSink::consume`, which the sink task
  turned into `EndReason::Error` — so one transport fault ended a 24/7
  publisher, and `publish_errors` was structurally bounded by one, which is why
  #246 gave it no rate. It now counts the failure, warns on a 1st/10th/100th
  ladder with a matching bus `Warning`, and carries on, for the same reason the
  executor sheds a `PoolExhausted`: a dropped frame beats a dead live pipeline,
  and on `@media` the frame was best-effort and droppable by contract anyway.
  `ZenohSink::with_fatal_publish_errors(true)` (`fatal-publish-errors=true`
  from a pipeline string) restores the old behaviour, which is what batch work
  wants. Failing to *declare* the publisher stays fatal either way — that is a
  configuration fault, not a hiccup. `publish_errors` is a real unbounded
  counter now, with `publish_errors_per_second()` beside it.

- **`ZenohSinkHandle::samples_sent`/`bytes_sent` are `samples_offered`/
  `bytes_offered`** (#289), with deprecated shims. The old names promised
  delivery the sink cannot observe: under `CongestionControl::Drop` — which the
  `@media` profile pins, correctly — zenoh discards a sample inside its
  transport when the queue is full and `put()` still returns `Ok`. Measured on
  a shaped veth lab at 1.69 Mbps offered, a receiver got 44 of 255 sequences
  over a 300 kbit link and 14 of 193 over a 100 kbit one, while every
  sender-side counter read zero. There is no fix inside the sink — zenoh counts
  transport drops only under its `stats` feature and only per *link*, never per
  publisher, and `Block` would trade the loss for a stall behind the slowest
  viewer — so delivery is a receiver-side measurement, and
  `ZenohSrcHandle::last_frame_age()` is the second axis it needed.
  `lost_wire()` says how much went missing; age says *why*, because the two
  modes differ by orders of magnitude: congestion backs samples up behind a
  full queue (medians of 3.5 s and 9.1 s in the same lab) while genuine
  in-flight loss discards frames without delaying the survivors (0.77 ms while
  losing 20 %). Only as good as the clock sync between the two machines, and
  said so.

- **A/V synchronization has one origin instead of two guesses** (#265).
  Running time used to be `clock.now() - base_time`, where `base_time` was a
  `ClockTime` snapshotted at `Executor::start` and copied into every element.
  A flushing seek restarts every segment at running time zero while an
  audio-provided master clock keeps counting monotonically upward, so after a
  seek the two quantities no longer named the same instant — and each sink
  papered over that on its own. `AutoVideoSink` pinned its first post-seek
  frame's mapped time to whatever running time it happened to *arrive* at;
  `AlsaSink` was entirely PTS-blind, with no `Event::Segment` arm at all, and
  simply wrote whatever bytes it was handed. The post-seek A/V offset was
  therefore the arrival skew between the two branches — a rebuilt openh264 and
  a keyframe decode on one side against a freshly emptied device accepting a
  buffer instantly on the other — and it stayed until the next seek re-rolled
  it. Measured on the test rig: −130 ms at start-up, −330 ms after one seek,
  430 ms worst across four.

  `base_time` is now a shared, re-anchorable `SyncBase`, reachable through
  `ProduceContext`/`ConsumeContext`. On the first in-segment buffer of each
  flush generation exactly one designated **sync master** — the sink whose
  element provided the selected clock — publishes
  `base = clock_when_that_sample_is_heard − segment.to_running_time(pts)`;
  every other sink reads it. A pipeline with no clock provider has no master
  and the first sink to see data anchors it, which is what the old private
  anchor did, only shared. A master that never arrives is waited out, so a
  stalled audio branch cannot freeze the picture. `AutoVideoSink` presents at
  `running_time >= segment.to_running_time(pts)` and nothing else.

  API breaks: `set_clock` (on `AsyncElementDyn`, the author traits and both
  contexts) takes a `SyncHandle` instead of a `ClockTime`; `base_time()` keeps
  its name but reads the live shared cell; `FlushStopEvent` grew the seek
  epoch that names the generation; `Demuxer` grew `take_downstream_event`.
- **`Mp4SeekPoint.time_ns` is a composition time**, not a decode time (#265).
  The seek tables are `stts`/`stss`, which are decode time, while `read_sample`
  stamps `pts` from composition time — so the landing that becomes the
  synthesized segment's `start`, the `SeekDone` position and the target every
  non-reference track is re-sought to was on the wrong clock. On any B-frame
  stream that put audio ahead of video by the reorder delay, 40–125 ms.
- **`MkvDemux` reports a forward seek's landing** instead of `None`, and uses
  it as the skip floor for every track (#265). Cues are video keyframes, so
  the landing is knowable up front; it used to start audio at the requested
  time and video at the next keyframe, up to a whole GOP apart.
- **Audio sinks drop out-of-segment audio.** `AlsaSink` and `PipeWireSink`
  clip head and tail sample-accurately; they previously played every byte they
  were handed. A container seeks its non-reference tracks at-or-before the
  reference keyframe on purpose, so the first post-seek audio buffer routinely
  straddles `segment.start`.
- **`with_loop` is no longer a silent rewind.** Both source-style demuxers
  stage a `Segment` at the lap boundary, so running time stays monotonic
  across it. Absolute pacing requires it: without the segment, lap two reads
  as uniformly late and the picture freezes for good.
- `AudioDecoder` gained a defaulted `reset()`. Out-of-tree decoders keep
  compiling, but any with inter-packet state should override it — it is what a
  flushing seek now calls.

### Added

- **Seek previews in `parallax-player`** (#282). Hovering the scrubber shows
  the frame at that instant, decoded by a second demuxer and decoder over a
  second file handle. The issue proposed a short-lived second *pipeline* per
  hover; it is right that nothing here decoded a frame at an arbitrary time and
  wrong that a pipeline was needed. Every video decoder implements `Element`
  directly (#160), so `Mp4Demux::read_sample` → `decoder.process` → `flush` is
  the whole thumbnailer — no `Executor`, no `AppSink`, no seek event, no flush
  epoch — which is already how `tests/mp4_av1_tests.rs` and
  `benches/media_path.rs` drive a decoder. The `JpegEncoder` went too: the
  consumer is an Iced `image::Handle`, which wants pixels.

  The demuxer and decoder stay **open** between requests, because an MP4 index
  parse is 100 ms and rebuilding one per hover tick would be the entire latency
  budget. One decode runs at a time with a single pending slot behind it, so a
  fast drag decodes where the cursor started and where it stopped and nothing
  in between — an Iced `Task` cannot be cancelled, so "cancel on hover-move" is
  really "let the answer arrive and decide it is stale", the same generation
  counter the probe path uses.

  Two limits are surfaced rather than hidden, both in the diagnostics panel: a
  **cue-less Matroska** (which still *seeks* — it degrades to a linear scan
  from the start, so a scrubber must decline rather than appear to hang;
  `MkvDemux::has_cues` is new for this) and a file with no declared duration.
  HEVC never gets that far, since `engine::probe` refuses to open it at all.

  The trap worth naming: a decoder driven off a pipeline never receives
  `set_output_budget`, so `OutputBudget::resolve` falls back to the static
  floor and a preview would map `VIDEO_DECODER_SLOT_COUNT` megabyte-plus slots
  — hundreds of megabytes. `OutputBudget::new(1, 2)` is what stands between the
  two.

- **`parallax::video` — presentation maths without a graphics dependency**
  (#263). Plane strides, the letterbox rect, the YUV matrices, the WGSL and
  the `(format, matrix) → shader mode` table now live in a public, unfeatured
  module, over a graphics-free `TexelFormat` instead of `wgpu::TextureFormat`.
  That is what lets parallax's own `display-gpu` backend and a GUI host on a
  *different wgpu major* share the arithmetic and the golden tests that pin it.
  `FrameView::from_metadata` is the one read of a buffer's format, geometry and
  strides — `AutoVideoSink` uses it, so a host presenter cannot disagree with
  the sink about what a buffer is. Thirteen of the twenty-two tests here
  previously ran only under `--features display`; they run in the default
  `cargo test` job now. No golden value changed.

- **`AppVideoSink` — a paced sink that hands frames to a GUI** (#264).
  `AutoVideoSink` builds the process's one winit event loop, so an application
  that owns that loop itself cannot use it. This one keeps everything needing a
  `ConsumeContext` — the anchor handshake, segment mapping, flush generations,
  out-of-segment clipping, QoS — and publishes each frame into a `FrameMailbox`
  stamped with the running time it is due at; the host decides when to show it,
  because only the host knows when the next vertical blank is. Unfeatured: no
  winit, no wgpu. Back-pressure is the wait for mailbox space, which is what
  makes the pipeline run at playback speed — **bounded**, because an occluded
  window stops redrawing and blocking there would starve the audio branch and
  freeze the master clock. See `examples/64_appvideosink.rs`.

- **`PipelineHandle::dispatch_seek` / `dispatch_event_upstream`** (#272), the
  synchronous twins of `seek` / `send_event_upstream`. Dispatching an upstream
  event never blocked — every channel it touches is unbounded, and what takes
  time is the flush trio running elsewhere — but a GUI event handler is neither
  async nor able to move a `PipelineHandle` into a task, so the async versions
  now call these rather than leaving callers to rely on the fact.

- **Two new workspace crates**, both `publish = false`: `parallax-iced` (a
  `shader` widget that draws a `FrameMailbox`, on Iced's wgpu) and the
  rewritten `parallax-player` built on it. The crossterm/winit demo that held
  that name is gone (#277) — the new one took the name and the binary path, so
  `scripts/decode_matrix.py` and every `cargo run -p parallax-player` are
  unchanged. `just check-iced`, `just play-headless` (the real widget under
  weston) and `just play-smoke` (`--headless`, no compositor) are its gates.

- **`parallax-player --headless`** (#277) plays with no window at all: this
  process becomes the host and drains the frame mailbox at the same due times,
  with the same lateness budget, that the widget uses. It needs no compositor,
  no GPU and no sound card, so CI runs the player end to end for the first
  time. It reports the same frame counts the windowed run does — that
  agreement is the point, and the reason it calls `take_due` and
  `parallax_iced::DEFAULT_MAX_LATENESS` rather than inventing a second pacing
  policy.

- **Subtitles** (#279). `parallax::subtitle` is a new unfeatured module beside
  `parallax::video`: a `Cue` (text plus its interval), a `CueTrack` that
  retains cues until they expire, `srt` for sidecar files and `text` for
  taking the words out of an ASS event body. `AppSubtitleSink` publishes into
  a `CueTrack` the way `AppVideoSink` publishes into a `FrameMailbox`, sharing
  its flush discipline; the player draws them with Iced's own text stack,
  bottom-centred, mounted only while a cue is on screen.

  **A cue is an interval, and that is why it needed its own store.**
  `FrameMailbox::take_due` pops and forgets — right for a frame, wrong for a
  subtitle, which would then show for exactly one repaint. `CueTrack::active`
  answers "what is on screen now" as many times as it is asked, and
  `retire()` clears the cue *being displayed* as well as the queue: a seek
  that left the old subtitle burnt over the new picture is precisely the bug
  the video path's generations exist to prevent.

  **Matroska never stores SRT as SRT.** A muxer converts it to `S_TEXT/UTF8`
  with the timing in the container, so a subtitle track inside an MKV needs no
  parsing at all — the block payload *is* the cue text and `BlockDuration`
  *is* the out-time. The SRT parser exists for the sidecar `.srt` next to the
  video, which is where a downloaded subtitle actually lives. ASS is degraded
  to plain text (eight commas to the event body, then `{...}` overrides
  stripped and `\N` turned into a line break) and says so; PGS and VobSub are
  bitmap formats and are refused rather than shown as garbage.

  Subtitles are **off until asked for**: a container's default-subtitle flag
  is a hint about a language preference the engine does not have.

- **`MediaFormat::Text(TextCodec)`** (#279), with its wire code and its arm in
  both projections. A cue that crossed a process or machine boundary as
  anonymous bytes is the drift #219 and #238 exist to prevent. `WIRE_VERSION`
  is 6 and the **plugin ABI is 14**: caps cross the plugin boundary by value,
  so a plugin compiled against the old enum could be handed a discriminant it
  has no arm for — the same reason `MemoryType::External` minted 11.

- **Track enumeration and selection** (#278). `Mp4Track` and `MkvTrack` carry
  a `TrackLabel` — language, name, and the default/forced/enabled flags — so a
  picker has something to label a row with. MKV had all of it available and
  unread; MP4 needed three sources (`mdhd`'s packed language code, `hdlr`'s
  name where several muxers write a title, and `tkhd`'s enabled bit), and its
  missing pieces are an honest `None` rather than something invented: there is
  no forced flag in MP4 at all, and `elng` is not modelled by the crate.

  `MkvDemux::with_tracks` and `Mp4DemuxSource::with_tracks` select by
  container id, falling back to the container's own default flag and then to
  the first playable track. A track id that does not exist, or names a track
  of the wrong type, is an **error** — a picker offered it, so a silent
  fall-back would hide a real bug. `MkvDemux::route` is public with them.

  Selection is construction-time by design, and the player switches tracks by
  rebuilding and resuming where it was: an AAC track and an E-AC-3 track need
  different decoder elements, so a switch is a different graph rather than a
  re-pointed pad. `--video-track` / `--audio-track` and a picker in the
  diagnostics panel.

- **`MessageKind::StreamCollection` and `MessageKind::Tag` have producers**
  (#278). Both, plus `StreamInfo`, `BusHandle::post_tags` and all of
  `pipeline::tags`, shipped as types with no caller anywhere in the tree. The
  file demuxers now post one collection and one tag list on their first
  `produce` — a track list with each stream's language, flags and whether it
  is the one playing, and the container format, duration and selected codecs.
  `Demuxer` gained a defaulted `set_bus` to reach the bus at all; the executor
  already called `set_bus` on every element, and the adapter simply had
  nowhere to forward it to. No ABI change.

- **`TagValue::Bool`** and the `track-default` / `track-forced` /
  `track-selected` tag keys (#278). `StreamInfo` has no field for which stream
  is playing, and a collection that cannot say that is half an answer.

- **Audio output device selection** (#284). `--audio-device NAME` picks it,
  `--audio-device list` prints what ALSA offers, and the diagnostics panel
  has a picker; choosing one rebuilds the pipeline and resumes where it was,
  because the graph is fixed at `start()` and an ALSA sink is opened once for
  one device.

- **`PipeWireSink::audio(Some(name))` reaches the named node** (#284). The
  device parameter was carried as far as `playback_thread` and then dropped —
  the parameter was literally named `_device`, and the stream connected with
  `AUTOCONNECT` and no target, so a named device played out of whatever the
  session manager chose. It sets `TARGET_OBJECT` now, and so does the capture
  side, which had the same hole one indirection later.

- **Snapshot the frame on screen** (#283). `c` writes the *decoder's* frame —
  full resolution, source colour, no scaling, letterbox or overlay — through
  the same `VideoConvert` the pipeline uses, so a saved still and the picture
  it was taken from agree about the matrix and range the stream declared.

  Not the pipeline branch the issue proposes, and `snapshot.rs` says why:
  a closed `Valve` *drops* rather than queues and has no one-shot mode, so
  opening and closing it from the interface thread lets an unbounded number
  of frames through; `FileSink` cannot be re-targeted and appends, so N
  snapshots would concatenate into one broken PNG; and `Valve::passthrough()`
  is true, which means the branch adds its whole downstream capacity to the
  decoder's hold rather than costing nothing while idle. The host already has
  the frame.

- **`FrameMailbox::last_presented()`** (#283) — the frame the host last took,
  kept for whoever wants it afterwards. A `PacedFrame` clone moves no pixels,
  and the slot it holds is one a host displaying a frame retains anyway. It
  survives a flush on purpose: the frame on screen after a seek is still the
  frame on screen.

- **Frame stepping** (#281). `.` and `,` step one frame forward or back,
  pausing first. It is a flushing `ACCURATE` seek per frame — wasteful, and
  correct: `plans/30_iced_player.md` carries the design for the real
  `Event::Step` that a paced sink would consume without a flush.

  Two details decide whether it works at all. `SeekEvent::new_time` is
  `FLUSH | KEY_UNIT` and `with_flags` *replaces* rather than ORs, so a step
  restates the whole set — and it must add **`SNAP_BEFORE`** as well as
  `ACCURATE`, because MKV's default snap is *forward*: without it a step from
  600 ms to 700 ms lands on the keyframe at 1000 ms, skipping most of a GOP in
  the name of advancing one frame. And the step size comes from the container
  header, carried on the player's `VideoStream`, because nothing on the buffer
  path has a framerate — the demuxers emit encoded buffers, whose
  `MediaFormat::Video` has no slot for one, and `Framerate::default()` is
  30 fps, so a decoded frame cannot be asked either. A file that states no
  frame rate refuses to step rather than guessing 33 ms and calling it a frame.

- **The gestures a GUI is expected to have** (#274). Wheel to change the
  volume, a pointer that disappears with the chrome (under the same rule, so
  the film is alone on screen when it is playing), `o` for a file dialog
  through the XDG portal, files dropped on the window, and a list of what was
  played lately on the empty screen. `Esc` leaves fullscreen rather than
  entering it; `f` is still the toggle.

  The dialog is `ashpd`, not `rfd`: parallax already depends on ashpd 0.13 for
  the screencast portal, and `rfd` would pull a second major of it into the
  same binary — `just check-iced` now refuses that the way it refuses two
  wgpus. Drag-and-drop is deliberately the garnish rather than the mechanism:
  Iced's `window::Event::FileDropped` says "**Wayland:** Not implemented" in
  its own documentation, and this player enables both backends.

- **A playlist, and open-next** (#276). Several files on the command line, or
  dropped on the window, are a queue: it plays through them and stops, or
  repeats one or all. A file that will not open is marked and skipped rather
  than stopping the list, and a full lap with nothing playable stops rather
  than spinning.

  Advancing keys off the bus's `MessageKind::Eos`, which is an *edge* —
  posted once, after every task finished, and scoped to the engine whose bus
  carries it. `FrameMailbox::end_reason()` is a level that stays set, and the
  sink raises it when the EOS *event* arrives, with frames still queued and
  the audio device buffer still to play; `PipelineHandle::ended()` would
  outlive the engine it belongs to and fire again on every manual Next, since
  `stop()` reports `Eos` too.

  The open chain became a state machine because it had a race. `open()` took
  the engine and spawned a teardown, so a second Next 50 ms later found
  `engine == None`, took the "nothing to tear down" path, and built a second
  pipeline — two demuxers, two decoders and two ALSA devices — while the
  first was still winding down. And a probe answering a superseded request
  would install itself over a live engine, which leaks it outright:
  `PipelineHandle` has no `Drop`, so dropping one detaches its tasks. Now an
  engine exists only in `Stage::Playing`, exactly one teardown is ever in
  flight (N rapid presses collapse into one teardown and one probe of the
  last target), and a probe is built only if its seqnum is still the one being
  waited for.

- **The diagnostics panel says what the pipeline is doing** (#275). Which
  decoder actually won (`--hwdec auto` leaves that open, and the answer used
  to be logged once and forgotten), which adapter and backend Iced is drawing
  on, the elected clock, buffering and download progress, the newest QoS
  advisory, worst observed lateness, and a `d` key that writes the running
  graph out as GraphViz. Bus warnings and errors are **toasts** now rather
  than one sticky banner: a warning fades after eight seconds, an error waits
  to be dismissed, because a message that vanishes before it is read is the
  same as no message. `MessageKind::DurationChanged` finally reaches the seek
  bar — a file whose length only becomes known after the probe used to keep
  the "live / unknown length" label for the whole run.

- **A `feature-union` CI job** (#277). The retired player's Cargo.toml was the
  only build of `mp4-demux,mkv-demux,vpx,av1-decode,opus,h264,display,
  display-gpu,simd-colorspace,audio-aac,audio-vorbis,eac3,alsa,vaapi` in one
  dependency graph. Every feature in it is built by some other job; the
  *union* was not. Against the root crate with `--all-targets` it also
  compiles `present/dmabuf_import.rs`'s `hardware_tests` for the first time,
  which the old job could never reach — it built the root crate as a
  dependency, with `cfg(test)` off.

### Fixed

- **Backgrounding `parallax-player` no longer drags the whole pipeline down
  with it** (#293). Putting the window behind another made playback crawl —
  audio breaking up along with the picture — and it stayed that way until a
  seek. Measured in the new regression test, the pipeline ran at **0.08x** real
  time and never climbed back.

  An occluded surface stops getting frame callbacks, so nothing drains the
  `FrameMailbox`; that part is the compositor's business and iced 0.14 exposes
  no occlusion event to react to. What was ours is what `AppVideoSink` did
  about it. `enqueue` recomputed its `shed_after` deadline **per frame**, so a
  host that had stopped did not make the sink shed at source rate — it made the
  video branch consume at two frames a second. The video link filled, the
  demuxer blocked on the video pad, the audio branch starved behind it, the
  device underran and the master clock crept.

  Bounding the wait was never going to be enough, which is why the original
  bound did not help: every rate in a paced graph is defined by every other one
  — sink consumption sets demuxer routing, which sets the audio feed, which
  sets playback, which drives the master clock, which through `schedule` sets
  sink consumption — so the loop is self-consistent at *any* rate and stays
  wherever it lands. `StallWatch` could not break it either; it wants a
  bit-identical clock reading and a creeping clock never gives one.

  So past the deadline the sink stops waiting on the host and paces itself: it
  holds each frame until its presentation time, then sheds it. The pipeline
  runs at exactly playback speed with nobody watching, and the picture is the
  only thing that pays. Pacing does not starve the graph even though waiting
  for the *host* did — the sink consumes one frame per frame interval, so it
  unblocks the demuxer at exactly the rate the other branches drain at. What
  put it inside the bad loop was consuming slower than frames come due, which
  is what a wall-clock deadline does and a due-time wait cannot.

  Shedding at source rate instead — letting the audio device do the pacing —
  was tried and is worse: with no back-pressure the demuxer runs ahead by the
  *other* branch's link depth (2.05 s of audio against 1.24 s of video), so
  frames reach the mailbox two seconds early, `schedule`'s `MAX_WAIT` hatch
  presents them on arrival, and the picture runs two seconds ahead of the
  sound. The regression test measures exactly that, which is how it was caught.

  A host that has taken nothing because nothing is *due* is a correctly paced
  host, not a stopped one; without that distinction the two states alternate
  and the picture arrives in bursts a second apart.

    `with_shed_after` therefore means "how long before concluding the host has
  stopped", paid once per stall rather than per frame, and `with_stall_limit`
  joins it for the master-less case.

- **`FrameMailbox::take_due` wakes the producer whenever it frees a slot**
  (#293), not only when it hands a frame back. Both early returns skipped the
  `space` notify, and both are reachable after the loop has already popped
  frames on the stale and drop-late branches — so a host that had fallen behind
  emptied the ring by dropping every frame as late, freed the whole queue and
  told the producer nothing. It then slept out its full shed deadline in
  exactly the case where it was already behind, which is self-reinforcing.
  Independent of the occlusion bug and reachable with the window in front.

  `push_evicting` also carries a displaced frame's `must_present` forward onto
  its replacement in the same generation: "the first frame of a generation goes
  up however late" is a promise about the generation, and shedding at source
  rate made evicting the frame that carried it routine.

- **`ZenohSink` no longer turns on `express` for the `@media` frame profile**
  (#262). Both halves of the reasoning it was added under are true and neither
  of them is express: "a stale frame is worthless" is `Drop` plus
  `InteractiveHigh`, "the encoder must never block" is best-effort plus drop,
  and the profile already set all four. Express is a third, independent axis —
  *do not wait to batch* — and batching engages only under back-pressure, so it
  is a no-op on an unsaturated link and spends per-message framing at exactly
  the moment a `drop` profile should be shedding. zenkey RFC v1.26 M1 removes
  it from `frame` for that reason, keeping it on `alert`, and it was enough to
  stop a downstream consumer adopting the sink at all: it validates its
  `@media` plane against the convention, and `zenctl doctor` compares exactly
  these four axes. `with_express(true)` still overrides it, from the
  pipeline-string API too. `ZenohSink` gained `express()`,
  `congestion_control()` and `priority()`, because the profile was previously
  unobservable outside a packet capture.

- **A third demuxer pad would have been called "audio"** (#279). Both file
  demuxers' `pad_name` ended in `_ => "audio"`, so routing anything to
  `PadId(2)` would have sent it silently down the audio branch. Exhaustive
  now, in both.

- **MKV could not describe two video tracks** (#278). `nal_config` was a
  single `Option<NalConfig>` where MP4 has a per-track map, so routing a
  second video track overwrote the first one's parameter sets outright. It
  never bit because nothing could select a track; `with_tracks` would have
  made it reachable. Fixed with it rather than left as a landmine.

- **ALSA no longer plays at a rate the hardware is not using** (#284).
  `AlsaSink::new` asks for a rate with `ValueOr::Nearest`, so a driver that
  cannot do 44.1 kHz **substitutes** the closest it can and says nothing —
  while `self.format.sample_rate` kept the *requested* value. Everything
  derived from it then ran on a fiction: the pinned caps, the declared
  latency, `frames_to_nanos`, and `AlsaPosition`, which is the master clock
  the whole pipeline paces against. The result was audio at the wrong pitch
  and a clock that drifts, with no error anywhere.

  The granted rate, channels, buffer and period are read back after
  `hw_params` now. A rounded buffer is accepted and the real numbers stored,
  because that is normal and harmless once the latency follows it; a
  substituted *rate* is refused with `DeviceError::FormatNotSupported` — which
  was defined and never constructed in this file — naming both rates and
  saying to resample upstream. `AlsaSrc` had the same hole and gets the same
  treatment: its timestamps are derived from that rate too.

- **Playback speed survives a track change** (#276). `reset_transport` cleared
  position, pause and the seek state; `build` re-applied the volume. Nothing
  re-applied the rate, so opening a second file left the transport showing
  `2x` and the label saying "muted" while the new pipeline played at 1x.

- **A packed frame's length is measured by its own packing** (#264).
  The geometry read checked declared dimensions against a hardcoded four bytes
  per pixel. `AutoVideoSink` could assume that because its caps admit nothing
  else, but shared it made a 320×240 `Rgb24` frame fail the check, fall through
  to the size guess, and report 278×207.

- `AudioDecoderElement` had no `handle_downstream_event` at all, so a seek
  never reset the wrapped decoder, its running `current_pts` carried the
  abandoned position into the new one, and the executor's discarded
  `FlushStart` drain consumed the one-shot `flushed` latch — losing the real
  EOS tail from the first seek of a run onwards. A buffer legitimately stamped
  at `pts == 0` was also treated as unstamped.
- `AutoVideoSink` had no `FlushStart` arm, so up to four pre-seek frames
  queued for the display thread were blitted *after* the seek — the old
  picture flashing back over the new one.
- `PipeWireSink` had no event handling at all: a flushing seek left up to
  sixteen buffers of pre-seek audio to play out.
- A demuxer's pads each anchored their own segment, which forced every stream
  to running time zero at its own start and erased the offset *between* them.
  One origin per node now, shared by every pad.
- `TsDemuxElement`'s ACCURATE refinement judged whichever stream's PTS arrived
  first — normally audio, running ahead of video — rather than the video the
  segment and the picture are driven by.
- `AlsaSink` declared no latency, so a pipeline's audio path was reported as
  instantaneous; its ~85 ms device buffer is now in
  `PipelineHandle::latency()`. Its clock also no longer interpolates through a
  flush gap the device is not playing through, and a seek after EOS no longer
  leaves the master clock free-running at wall rate forever.
- `broadcast_eos`/`broadcast_event` fan out concurrently, as buffers already
  did: a branch that cannot accept the message no longer holds up a sibling
  that could — which deadlocked teardown in an A/V graph.
- `PipelineHandle::abort` recorded `Aborted` after raising the cooperative
  stop, leaving a window for a source to report a clean EOS for a torn-down
  run.
- **A flushing seek could deadlock a paced pipeline.** A sink inside its
  pacing wait cannot reach its own loop head, so it never sees the
  `FlushStart` queued behind the buffer it is holding — a buffer from the
  position the seek just abandoned. It waited out a superseded presentation
  time while its link filled, which backed the demuxer up, which starved the
  branch whose device drives the clock it was waiting on. `--loop` plus
  repeated seeks reached it in about half a second. `SyncBase::flush_epoch`
  now rises the instant a flushing seek is dispatched, and a wait that began
  before it drops its buffer — the pacing wait and the wait for the sync
  master alike. `StallWatch` presents after `STALL_LIMIT` of a motionless
  clock as a backstop, excluding a deliberate pause.
- `parallax-player` applied arrow presses to `handle.position()`, which still
  reports the old position until the seek lands, so a held key walked a target
  that kept being recomputed from where playback had not moved from yet and
  each press fired its own flush. Presses coalesce now, one seek is in flight
  at a time and is matched back by seqnum, and the status line shows the
  target it is heading for.

## [0.8.0] — 2026-08-25

63 commits since 0.7.0, and the release a parallax pipeline becomes a
*multi-machine* one: it publishes and consumes the ratified zenkey `@media`
plane, ingests RTSP well enough to leave running, and reports enough about
itself for a consumer to measure what it is getting.

Every out-of-tree plugin must be rebuilt: the plugin ABI went **11 → 12**.
Peers must be upgraded together: the zenoh attachment went **v1 → v4** and the
IPC descriptor **128 → 192 bytes**. Several wire-format breaks land in one
release on purpose, so that no intermediate build advertises a half-migrated
format.

### Breaking

- **`RtspSrc` no longer attaches `RtpMeta`** (#208). `Metadata.rtp` is now
  `None` on buffers from an RTSP source, where it used to be `Some` with three
  of its five fields zeroed. retina hands back demuxed access units, not
  packets, so `seq`, `ssrc` and `pt` were never available — and zeros are not
  "absent", they are plausible-looking garbage that anything reading them
  believed, including the IPC descriptor, which faithfully carries `RtpMeta`
  across a process boundary. `marker` was worse than wrong: it was being set to
  mean "keyframe", which `BufferFlags::SYNC_POINT` already says correctly two
  lines earlier, while the RTP marker bit actually means "last packet of an
  access unit" — so an RTP-aware consumer read the one field that lied. The RTP
  timestamp is not lost; `pts` is derived from it. `RtpSrc` is untouched: it
  reads real packets and populates `RtpMeta` honestly.

- **`EncoderStats` is no longer `Eq`** (#246). It gained three `f64` rate fields
  and an `EncodeLatency`, so the derive had to go. `PartialEq`, `Copy`, `Clone`,
  `Debug` and `Default` all remain, which is everything `assert_eq!` and the
  rest of the tree actually used — and asking whether two stats snapshots taken
  at different instants are *equal* was never a meaningful question. Matches
  `Queue2Stats`, which has carried `f64` rates beside `u64` counters all along.

**`MediaFormat` and encoded geometry** (#236). `VideoCodec` gains `Mjpeg`,
appended last so the discriminants `ipc_ring`'s `descriptor_enum_discriminants_locked`
pins do not move. `Metadata` gains a `coded` field carrying encoded video's
geometry, written by `set_coded_video_dims` and read by `coded_video_dims`.
`MediaFormat::Video(VideoCodec)` is unchanged: most of its uses are caps
declarations or producers that know the codec and nothing else, and
`MediaFormat::compatible` compares the whole payload, so a struct variant
would have made two H.264 caps at different resolutions incompatible.

`video_dims()` deliberately still answers only for raw video. Several readers
treat a `Some` from it as proof that a buffer has addressable planes.

Every video encoder now stamps what it produced instead of cloning its input's
`VideoRaw` — including `EncoderElement`'s flush path, which used to emit
`format: None` so the tail of a stream disagreed with its head. `VideoEncoder`
gains `codec()`; it is not part of the plugin ABI, so the ABI version is
unchanged.

**Zenoh attachment v1 → v2** (#236). `WireMetadata` carries the coded
geometry. Peers of different versions fall back to foreign-publisher handling,
as they always have.

**IPC descriptor semantics** (#236). `FMT_VIDEO` now uses the four payload
words `FMT_VIDEO_RAW` already spent, so the descriptor stays 128 bytes and
`IPC_RING_VERSION` does not move: an older peer never reads them and a newer
one sees zeros, so both directions degrade to "geometry unknown".

**`ZenohSink` builders return `Result`** (#231). `without_metadata()` and
`with_forward_custom_keys()` are meaningless on `@media` and now say so
instead of silently doing nothing.

**Plugin ABI 11 → 12** (#221). `AsyncElementDyn` gains `finish`, a terminal
hook the sink task awaits after the last buffer and before dropping the
element. New vtable slot, so every out-of-tree plugin must be rebuilt.

**Zenoh attachment v2 → v3** (#224). `WireMetadata` gains `terminal`. A
zero-payload sample carrying it is the parallax plane's end-of-stream marker;
it rides the media key expression, because zenoh orders only within a flow and
a terminal on a sibling key could overtake the last frame.

**Zenoh attachment v3 → v4, and the IPC descriptor 128 → 192 bytes** (#219).
One schema, one code table, two encodings — and both grew the three fields the
drift had eaten: `rtp` (carried by IPC, dropped by zenoh), `planes` (dropped by
both, so a strided producer's frame arrived claiming to be packed) and
`WireFormat::Rtp`. The descriptor takes `planes` inline rather than pushing it
through the control socket, which is what costs the extra 64 bytes; it is still
written scalar-by-scalar with nothing allocated per buffer.

`IPC_RING_VERSION` stays 2 — the *layout* around the descriptor did not change
— so note that the two version constants move independently and on purpose:
`WIRE_VERSION` is semantics, `IPC_RING_VERSION` is mechanics. Skew policy
differs by transport, also on purpose: zenoh treats an unknown version as a
foreign publisher and falls back, IPC gates on exact equality and errors,
because both ends of an IPC channel are parallax and a mismatch is a
deployment error rather than someone else's traffic.

**`RtspSrc` reconnects by default** (#206). A stream error used to end the run;
it now rebuilds the session against the same URL with exponential backoff and
full jitter, unlimited retries, posting a bus `Warning` per attempt and
stamping `DISCONT` on the first resumed buffer. That is right for a camera and
wrong for batch work, which wants a failure to be a failure — `.without_reconnect()`
or `reconnect=false` restores the old behaviour. EOS is never retried: a server
that said goodbye said goodbye.

**The RTP payloaders are `Transform`s** (#218). All six emit one buffer per RTP
packet via `Output::Multiple` instead of concatenating an access unit's packets
into one buffer for `RtpSink` to wrap in a single header — which produced a
malformed, oversized packet for every frame that fragmented.

**Demuxers stamp `Metadata.format`** (#238). MKV and MP4 also stamp `coded`
from the track header. Nothing was declared before, so `mp4demux ! zenohsink`
published H.264 as `zenoh/bytes`.

**`RtpH265Depay` emits NAL units** (#240). It used to hand back the RTP payload
verbatim — payload header attached, no start codes, fragmentation units never
reassembled. Anything consuming its output was consuming garbage.

**Element factory** (#222). `ElementConstructor` is an enum (`Sync`/`Async`)
rather than a bare fn-pointer alias, and `Props` is owning and cloneable
instead of borrowing, with its consumption set shared between clones. Both are
`pub`, though neither is referenced anywhere outside the factory module and
the plugin ABI does not use either — so no ABI bump. `register` is unchanged;
`register_async` is new.

### Added

- **Receive-side rates on `ZenohSrcHandle`** (#256). `samples_per_second()` and
  `bits_per_second()`, measured the way #246 measures the sink side — payload
  bits, same window — so the two are comparable across the wire and the gap
  between them is loss rather than an artefact of two definitions. The drop and
  loss counters stay counters: they mean deliberately different things and
  point at different machines, and a smoothed version of any of them says less.
- **CI compiles nine features and three crates it never did** (#255): `opus`,
  `av1-decode`, `av1-encode`, `eac3`, `audio-flac`, `audio-mp3`, `display-gpu`,
  `macros` and `cli` — the last of which gates `parallax-launch` and its test
  suite — plus `parallax-player`, `parallax-pipeline-macros` and
  `examples/example-plugin`, which no job built because none passes `-p`.
  Two new jobs (`codec-libs`, `workspace-members`) and two extensions.
  `default-members` is unchanged, so a bare `cargo build` is unaffected.

- **VP9 decodes into buffers parallax supplies** (#198). With
  `MemoryType::External` negotiated, `VpxDecoder` hands libvpx its own frame
  buffers through `vpx_codec_set_frame_buffer_functions` and emits the decoded
  frame in an `ExternalSlot` with libvpx's real strides — no plane copy at all,
  the shape `Dav1dDecoder` already used for its pictures. **VP9 only**: libvpx's
  header says the API "currently only works with VP9", so VP8 declares
  `cpu_only()` caps rather than advertising a capability it would silently fall
  back from on every frame. The pool's load-bearing rule is that a buffer has
  **two** independent holders — libvpx's release callback and the pipeline's
  last `Buffer` — and returns to the free list only when both are done; handing
  it back early would let the decoder draw the next frame over one still on
  screen. A frame whose planes do not satisfy `PlaneLayout::full_span_len`
  falls back to the packed copy with a warn-once, which is always legal because
  `external_preferred()` consumers also accept CPU memory.
  `VpxDecoder::pooled_frame_buffers()` reports the pool size.

- **Rates beside the counters, and an encode-latency distribution** (#246).
  Every control handle reported monotonic counters and not one rate, so every
  consumer wrote its own sampling loop with its own window — three
  implementations of one EWMA are three chances to disagree about what "encoded
  fps" means. `control::RateMeter` is now that one definition: a counter that
  also knows its own rate, folded over a stated `RATE_WINDOW` of 500 ms with a
  `RATE_TIME_CONSTANT` of 0.72 s, lock-free and allocation-free, and free on the
  hot path because the encoders already read the clock to time themselves.
  `EncoderStatsHandle` gains `frames_encoded_per_second`, `bits_per_second`
  (the same units as `EncoderControl::set_bitrate`, so the reading and the knob
  are directly comparable) and `rc_drops_per_second`; `ZenohSinkHandle` gains
  `samples_per_second` and `bits_per_second`. The counters are unchanged — a
  rate is what a human reads, a counter is what you difference and export.
  A stopped stream decays toward zero rather than freezing at its last value.
  `EncoderStatsHandle::encode_latency()` returns an `EncodeLatency`: p50/p95/p99
  plus min/max from a 768-byte lock-free histogram, four sub-buckets per octave
  so a percentile is located within 19% rather than within a factor of two.
  `last_encode_ns` stays — one sample cannot show a tail, and a tail is what
  causes a dropped frame. `docs/elements.md` § "Runtime control" has one table
  saying which figure is a counter, which is a rate, and over what window.

- **`rtspsrc`, `zenohsrc` and `zenohsink` from a pipeline string** (#222).
  `Pipeline::parse_async` / `parse_with_factory_async` await constructors that
  perform real I/O; `Pipeline::parse` stays and, on such an element, points at
  the async entry point rather than claiming a missing cargo feature.
  `parallax-launch` uses the async path, so

  ```
  parallax-launch "zenohsrc key=…/@media/parallax/cam0/video/h264/high profile=media ! h264dec ! autovideosink"
  ```

  works. Both zenoh elements share one process-wide session, opened on first
  use and configurable with `PARALLAX_ZENOH_CONFIG`.
- **Demand signalling on `ZenohSink`** (#234). `ZenohSinkHandle` (via
  `control()`, cloned before `start()`) reports `has_viewers()` plus monotonic
  rise/fall edge counters, delivers `ZenohDemandEvent` on a bounded lossy
  channel, exposes the publish counters, and carries `request_keyframe()`.
  A viewer arriving raises `Event::ForceKeyUnit` upstream automatically, so a
  late joiner does not wait out a GOP.

  There is deliberately **no viewer count**: zenoh's `MatchingStatus` is a
  boolean, and a count cannot be synthesised. On a build without
  `zenoh-unstable`, `has_viewers()` fails **open** so an idle reaper never
  kills a live stream because the build cannot tell.
- **The `@media` plane** (#231, #223). `ZenohSink::media` / `ZenohSrc::media`
  speak the ratified contract: one access unit per sample, codec on the
  `Encoding`, CBOR `FrameMeta` on the attachment, the `frame` QoS profile,
  exact keys only. The publisher owns the wire sequence and decides the
  keyframe flag from the bytes it is sending; the subscriber gates on the
  first keyframe and derives its caps from the key expression, so
  `prepare()` is deterministic.
- **`wire::FrameMeta`** (#232), with a CBOR conformance corpus under
  `tests/fixtures/framemeta/`.
- **`codec::annexb`**: `NalCodec`, `is_entry_point`, `has_param_sets`,
  `param_set_blob`, `ParamSetCache` (#233) and `h264_profile_level_id` +
  `h264_browser_compatible` (#215).
- **`Event::ForceKeyUnit`** (#213), the third upstream family. Consumed by
  the encoders, originated by `ZenohSink::request_keyframe`.
- **RTSP buffers describe themselves** (#205): codec from the SDP rtpmap name,
  geometry from `sprop-parameter-sets` / `a=framesize` / the first in-band SPS.
- **A terminal hook for sinks** (#221). `finish(EndReason)` on `Sink`,
  `AsyncSink`, `SimpleSink` and `AsyncElementDyn`, awaited from **all seven**
  exits the sink task has and bounded by `ExecutorConfig::finish_timeout`
  (default 2 s). `Mp4FileSink`, `HlsSink`, `DashSink` and `WebSocketSink` move
  their finalization out of `Drop`, where the error went nowhere.
- **End of stream across the wire** (#224). A terminal sample on the parallax
  plane — `Eos`, or `Error` with a message, so a stream that failed at the far
  end does not read as a clean end at this one — plus a **liveliness token on
  both planes**, which covers `kill -9` and network partition. `PublisherLoss`
  is `Wait` by default, because a camera pipeline restarting is normal
  operation. Also `ZenohSrcHandle::end_stream()` and `with_stream_timeout`.
- **`ExecutorConfig::live_video()`** (#237) and a "Stopping a live pipeline"
  section in `docs/pipeline.md`: `stopper()` outlives the handle `wait()`
  consumes, and no source wrapper is needed.
- **`codec::vpx`** (#239): `vp8_is_keyframe` / `vp9_is_keyframe`, the VPx half
  of `annexb::is_entry_point`.
- **`docs/multi-machine.md`** (#229), the deployment guide, and
  `examples/62_zenoh.rs` / `examples/63_media_consume.rs` (#228).
- **RTSP reconnection** (#206), on by default with exponential backoff and
  full jitter, `DISCONT` on the resumed stream and a re-armed keyframe gate.
  `without_reconnect()` restores fail-the-run for batch work.
- **RTCP Sender Reports** (#207): `StreamInfo::sender_report` and a PTS that
  is a wallclock rather than a per-session relative number, so two machines
  can agree on when a frame was captured. Plus `RtspUnknownRtcpSsrc`, because
  retina's default drops RTCP from an unexpected SSRC — and the anchor with it.
- **An RTSP test server** (#209) in `tests/support/`, hand rolled, whose
  failure modes are the point: a mid-stream disconnect, a stalled DESCRIBE, an
  SDP missing its parameter sets.
- **One interned custom-key registry** (#220) and **one wire schema** (#219),
  with `tests/wire_projection.rs` proving the IPC descriptor and the zenoh
  attachment agree.

### Fixed

- **`HlsSink::finish` never closed a live playlist.** `#EXT-X-ENDLIST` was
  written only when `is_vod`, so a live stream that ended left a playlist every
  player reads as still-running and keeps polling — the exact failure the
  `finish` hook's own doc comment describes. It is now written whenever the
  stream is over, which is what the tag means: no more segments are coming.
  Found by writing the first end-to-end test of #221's two real users; before
  it, the only `ENDLIST` assertion in the tree asserted its *absence*.
- **`vaapih265dec` handed out advice you could not act on.** It sat in
  `GATED_ELEMENTS`, so a build that already had `vaapi` was told to "rebuild
  with --features vaapi". HEVC is not gated by a feature — it is not built at
  any combination, because `cros-codecs`' `h265` feature does not compile
  against its published release (#200). A second category,
  `UNAVAILABLE_ELEMENTS`, now says that instead.
- **CI compiled four combos it never ran.** `display-check` and `vulkan-check`
  were clippy/check only, leaving 75 already-written test functions compiled and
  never executed — the display geometry and colour maths, the dma-buf plane
  validation, and the CPU-only half of the Vulkan decoder (slice headers, POC,
  reference marking). Both run `nextest` now. `image-png` was linted and
  documented but never tested, and `cli` and `zenoh` were never enabled
  together, so the three async-constructor acceptance tests for #222 had never
  run at all. Both are fixed in `feature-gates`.

- **`Queue2`'s rate estimation is `control::RateMeter`** (#257) instead of a
  second hand-rolled EWMA. One user-visible change: the buffering ETA now
  responds in about 0.72 s rather than 1.4 s, so it is a little jumpier and a
  lot more honest — the old estimator held its last value indefinitely, so a
  stalled download kept reporting the throughput it used to have.
- **The README's feature table** (#259) documented three features that had been
  deleted (`huge-pages`, `gpu`, `rdma`) and omitted six that exist (`cli`,
  `display-gpu`, `eac3`, `hotplug`, `v4l2-m2m`, `zenoh-unstable`). A test now
  diffs it against `[features]` in both directions.
- **`toolchain_pin` checked the action ref, not the compiler** (#254). A job
  written as `rust-toolchain@master` with `toolchain: stable` floated exactly
  as badly as a floating action ref and passed the check meant to stop it.

- **`tests/zenoh_media.rs` asserted delivery on a plane that promises none.**
  Two separate failures, one root cause each. `settle()` slept a fixed 300 ms
  and hoped the subscription had propagated; it now declares a throwaway probe
  subscriber and publishes to it until something arrives, which *proves*
  propagation — sound because the probe is declared after whatever the test
  declared and both travel the same link, which delivers declarations in order.
  It is also faster than the sleep it replaced. Separately,
  `the_gate_holds_until_the_first_keyframe` published one burst and required all
  of it to arrive: instrumenting a starved run showed the sink reporting four
  samples sent against two received with `lost_wire == 0` — no wire gap, just
  samples `CongestionControl::Drop` was entitled to discard. It now republishes
  until a round lands, and only checks the pre-keyframe counter when a delta
  actually arrived. Verified 25/25 and the whole binary 5/5 under twenty
  spinning threads pinned to two cores, where it previously failed one run in
  six.

- **`just check-media-full` was red on master** and had been since the 1.98
  toolchain pin. `f2625b1` swept clippy's new `drain_collect` out of the AAC
  encoder but missed its twin in the Opus one, because no CI job builds `opus` —
  the feature appears only in that recipe, which no workflow mirrors. It is also
  the only recipe that covers `vpx`, so the gap hid a second thing.

- **`a_stalled_consumer_bounds_memory_instead_of_growing_it` was flaky, and had
  turned CI red on master.** It published one fixed burst 300 ms after
  declaring the subscriber, then gave the callback one second to show an
  eviction. Under CPU contention the subscription had not propagated yet, so
  the whole burst went into the unmatched window and vanished — `@media` is
  best-effort and drop-by-contract — leaving `samples_received == 0` and a
  failure that said nothing about the bound under test. It now republishes
  until the queue visibly evicts, and its assertion prints
  `samples_received` so a future failure distinguishes a lost handshake from a
  real regression. Verified at 10/10 under 24 spinning threads on a 6-core
  box, still finishing in under a second.

- **Two `ZenohSinkHandle` counters had no writer at all** (#246).
  `keyframes_sent` and `publish_errors` were declared, exposed on the handle and
  never incremented by anything; `tests/zenoh_media.rs` asserted
  `publish_errors() == 0` and passed vacuously. Both are wired now. Note what
  `publish_errors` does and does not mean: a failed publish is fatal to the sink
  task, so it is bounded by one, and it is **not** a congestion signal — under
  `CongestionControl::Drop`, which the `@media` profile pins, a congested link
  drops the sample and returns success, and zenoh offers no way to read that
  back. That is why neither counter has a rate.

- **Every `@media` sample parallax published was unstamped** (#245). zenoh
  enables session timestamping for *routers* by default and parallax opens as a
  peer, so its publishers ran without an HLC. `FrameMeta` carries no wallclock
  on purpose, which makes that stamp a consumer's only clock for frame age — and
  the failure was silent in the worst way: a receiving session with timestamping
  on stamps unstamped incoming samples itself, so consumers read their own clock
  as the publisher's and saw a frame age of zero. Every session parallax opens
  now enables `timestamping/enabled` (`network::session_config`, exported beside
  `shared_session`). An operator's `PARALLAX_ZENOH_CONFIG` still wins: a file
  that turns timestamping off keeps it and gets one warning, while a file that
  says nothing about it gets the default filled in.

- **`ZenohSrc`'s receive queue was unbounded** (#225). A pipeline that stopped
  pulling grew memory without limit. It is now a bounded drop-oldest queue
  (8 samples — deep queues turn publisher-side loss into latency, which is the
  wrong trade for live media), with three *separate* drop counters, because
  they point at different machines: `dropped_queue` (this host is too slow),
  `dropped_no_slot` (this pipeline's arena is undersized), `lost_wire` (the
  samples never arrived). Exposed through `ZenohSrcHandle` via `Controllable`.
- **A deliberately dropped sample cost 1 ms** (#225). The keyframe gate and
  arena exhaustion both returned `Ok(None)`, which `produce` mapped to
  `WouldBlock`, which the executor answers with a 1 ms sleep — so a pre-keyframe
  burst was paced at 1 kHz. They are now distinguishable, and only real
  back-pressure yields.
- **`ZenohSrc` did not hold its session alive**. It declared a subscriber and
  dropped the `Session`; dropping the last clone closes the session and makes
  `produce` report EOS on its first poll. Invisible until a test stopped
  sharing one process-wide session.
- **RTP keyframe detection** (#239). H.264 read only the first NAL, so the
  canonical `SPS | PPS | IDR` keyframe was delivered *unflagged*; H.265 and VP9
  had no detection at all and inherited a `SYNC_POINT` that `RtpSrc` sets from
  the RTP **marker** bit — "end of access unit", not "keyframe" — so roughly
  every frame claimed to be an entry point. Every verdict now sets *and clears*
  from the bitstream.
- **Three payload copies per zenoh buffer, down to one** (#226). Publishing
  hands zenoh the arena's own bytes; receiving walks `ZBytes::slices()` straight
  into a slot. In-flight publishes therefore pin producer slots, which
  `ZenohSink::retained_buffers()` declares — on the parallax plane that turns
  unbounded heap growth under `CongestionControl::Block` into real backpressure.
- **`@media` no longer emits a zero-length "heartbeat" frame** (#224).
  `with_timeout` on that plane produced an empty `TIMEOUT`-flagged buffer, which
  a decoder cannot tell apart from a malformed access unit.
- **A load-dependent test flake** (#241). `monitored_link_reports_busy_then_ready`
  bounded its wait with 200 000 `yield_now()` calls — a CPU budget, not a
  timeout, and one that shrinks on a faster box while the thing it waits for
  gets slower under load.

## [0.7.0] — 2026-08-19

175 commits since 0.6.0. Every out-of-tree plugin must be rebuilt: the plugin
ABI went **1 → 11** and the shared-arena format **v4 → v5**.

### Breaking

**Plugin ABI 1 → 11.** Element instances cross the boundary as double-boxed
`DynAsyncElement`, so any method added to `AsyncElementDyn` changes the vtable.
Ten bumps this cycle: `set_output_budget` (#84), `process_demux` (#76),
`EventResult::Handled` gaining a landing position, `EventResult::Forward` +
`seek_translations`, the inline fast-path slots (#175), `take_upstream_event`
(#173), `latency` (#184), `set_negotiated_memory` (#145), `retained_buffers` +
`passthrough` (#189), and `MemoryType::External` (#194).

**Arena format v4 → v5** (#177). `validate()` rejects v4. The byte layout is
unchanged; the bump guards the *access pattern* — each `SlotHeader` is now one
`AtomicU64` acquired with a single CAS, and a v4 peer CASing the state
half-word alone would race the v5 orphan sweep back into double allocation.

**IPC wire format** (#179). `ControlMessage` is incompatible with pre-#179
peers. The per-buffer path moved to a shared-memory descriptor ring with
eventfd doorbells; the socket now carries only registration and shutdown.

**Memory**
- `MemoryHandle` is a `#[non_exhaustive]` enum — `Cpu` | `DmaBuf` |
  `External` (#145, #194). `new`/`with_len` still build `Cpu`. `as_mut_slice`,
  `slot`, `ipc_ref` and the `arena_*` accessors return `Option`;
  `as_bytes_mut` panics on a read-only mapping, `try_as_bytes_mut` is the
  checked form.
- `ProduceResult::OwnDmaBuf` and `DmaBufBuffer` are gone — a dmabuf frame is
  `OwnBuffer` carrying `MemoryHandle::DmaBuf`, and `Buffer::copy_to_cpu`
  replaces `DmaBufBuffer::to_buffer`.
- `EventFd` moved from `pipeline::rt_bridge` to `memory` (#180).
- `MemorySegment`, `IpcHandle`, `MappedFileSegment`, `HugePageSegment`,
  `AtomicBitmap`, `MemorySrc`, `MemorySink`, `SharedMemorySink` deleted, along
  with the `huge-pages` and `rdma` features — nothing consumed them (#186).

**Pipeline**
- The `Queue` element is gone: the link *is* the queue (#167). `FlowPolicy`,
  `FlowStats` and `Source::handle_flow_signal` went with it, and `FlowSignal`
  narrows to `Ready | Busy`.
- `LinkPolicy::Drop` is now `DropNewest`, with no deprecated alias, and
  `DropOldest` joins it (#169).
- Fan-in into anything that is not a muxer is a **link-time error** (#183).
  Graphs that linked two producers into one sink used to compile and silently
  drop one of them.
- `parallax::link` deleted — `IpcPublisher`, `IpcSubscriber`, `NetworkSender`,
  `NetworkReceiver`. Use the IPC and network *elements* (#179).

**Elements**
- `AppSink` is an `AsyncSink` only: `add_sink` becomes `add_async_sink`
  (#168). `IpcSrc` likewise becomes `add_async_source` (#179), and
  `IpcSink::with_max_pending` is `with_capacity`.
- The `VideoDecoder` trait and `DecoderElement` are gone; video decoders
  implement `Element` directly (#160). The legacy `"width"`/`"height"` custom
  metadata keys carry no geometry any more — `Metadata::set_video_dims` and
  `video_dims()` are the representation.
- `Gain::process` requires `MediaFormat::AudioRaw` on every buffer and errors
  without it, at any factor including unity; mute writes per-format digital
  silence.
- Pull results are a `Pulled { Buffer, Empty, Flushing, Ended(EndReason) }`
  rather than a `Result`; `is_eos()` is replaced by `end_reason()`/`ended()`
  (#85).
- `Error::Shutdown` and `Error::Panic` added. `Shutdown` is a cooperative
  quit ending the run as `EndReason::Eos` — `AutoVideoSink` returns it on
  window close, so string-matching `"Display window closed"` must stop
  (#191, #85).
- `SeekableSource`, `SeekRequest`, `Event::LatencyQuery` removed;
  `MessageKind::Qos` redesigned to match the new `QosEvent` (#184).
- MP4 `seek_to_time`/`seek_all_to_time` take a `SeekSnap` (#166).
- `kanal` dropped for `tokio::sync::mpsc`; `MetadataExtract::new` returns a
  tokio `UnboundedReceiver`.

**VA-API** (new this cycle, so this is scoping rather than a break): HEVC
hardware decode is **not built**. `cros-codecs`' `h265` feature does not
compile against its published release, and a driver without an H.264 decode
config gets no VA-API at all, because the dependency initialises every backend
with a hardcoded H.264 config and panics without one. Both are upstream
defects tracked in #200; `[patch.crates-io]` used to hide them from us alone
and was removed, since cargo strips it from the published manifest (#202).

### Added

- **VA-API hardware decode** (#193) — H.264, VP8 and VP9 on the GPU video
  engine, each verified bit-exactly against its software counterpart, with the
  decoded dma-buf handed to the display instead of copied (#62). 1080p H.264:
  0.54 → 0.12 CPU cores, arena 88 MB → 34 MB.
- **`parallax-launch`** (#187, feature `cli`) — the gst-launch equivalent,
  plus factory registration for ~65 element names.
- **GPU presentation** (#190, feature `display-gpu`) — wgpu backend taking
  I420/NV12 and doing colorspace conversion and letterbox scaling in a shader.
- **`parallax-player`** — a real player over the engine: A/V sync, pause,
  seek, position/duration, volume, container and codec dispatch.
- **Seeking, end to end** (#162–#166, #173, #183) — seekability queries and
  gating, hop-by-hop upstream dispatch, seek translation for push-mode
  demuxers, `SNAP_BEFORE`/`SNAP_AFTER`, `ACCURATE` with iterative refinement,
  SEGMENT seeks with `SegmentDone`, keyframe-only fast-forward and reverse,
  instant rate change, and segment discipline throughout.
- **Zero-copy memory** — `MemoryType::External` with per-buffer `PlaneLayout`
  so producers keep their own strided frames (#194), strided input across the
  converters, scaler and encoders (#196), dmabuf flow-through (#145),
  executor-sized output arenas with admission control (#84, #91, #189), a
  release-queue doorbell (#180) and orphaned-slot recovery (#177).
- **Cross-process IPC on a descriptor ring** (#179) — zero-alloc hot path,
  eventfd doorbells, start-order independence.
- **`HttpCacheSrc`** (#188) — ranged HTTP download fused with a sparse
  write-through cache, so a backward seek into a downloaded span is served
  from disk. Queue2 gained buffering-aware seeking and downloaded ranges
  (#164).
- **QoS and latency** (#184) — sink-originated `Event::Qos` travelling
  upstream and mirrored to the bus, plus static latency aggregation.
- **Runtime pause/resume/position** (#71) and terminal-outcome reporting via
  `PipelineHandle::ended()`.
- New codecs and containers: VP8/VP9 (`vpx`), Vorbis, AAC and AC-3/E-AC-3
  (`eac3`) decoders, Matroska/WebM demux (`mkv-demux`), AV1 and Opus tracks in
  MP4, audio downmix.

### Fixed

- A fatal element error now winds the whole run down instead of letting
  siblings drain to EOS (#191).
- A panicking probe or tracer callback is caught, logged and unregistered
  rather than killing the pipeline (#92).
- Adapters drain the author `flush()` until `None`, so EOS no longer truncates
  held frames.
- `PipeWireSrc`/`PipeWireSink` never ran at all — an inverted shutdown check.
- `aac-encode` did not compile, against any published `fdk-aac`, and no CI job
  or `just` recipe built it. Fixed, and `aac-encode`, `websocket`, `alsa` and
  `v4l2-m2m` now have a CI job of their own.
- `screen-capture` ported to ashpd 0.13.

## [0.6.0] — 2026-08-08

Breaking: `GpuMemory::free` removed (GPU buffers free on `Drop` — a manual
free would double-free); `HwVideoDecoder` gained a required `read_frame`;
`HwDecoderElement::with_dimensions` removed per the geometry-in-Metadata
invariant; `h264_std::std_sps`/`std_pps` return the scaling lists alongside
the struct.

Also: `HwDecoderElement` bridges decoded pixels into pipeline buffers (#57),
`Mp4Demux` emits decodable Annex-B with in-band SPS/PPS (#58), `frame_num`
gaps error-then-skip-until-IDR instead of decoding corrupt (#59),
`AppSrcHandle::try_push_buffer` (#60), H.264 scaling matrices are marshalled
rather than rejected (#61).

0.4.0 and 0.5.0 were never published to crates.io, so 0.6.0 carried
everything since 0.3.0.

[Unreleased]: https://github.com/p13marc/parallax/compare/0.19.0...HEAD
[0.19.0]: https://github.com/p13marc/parallax/releases/tag/0.19.0
[0.18.0]: https://github.com/p13marc/parallax/releases/tag/0.18.0
[0.17.0]: https://github.com/p13marc/parallax/releases/tag/0.17.0
[0.16.0]: https://github.com/p13marc/parallax/releases/tag/0.16.0
[0.15.0]: https://github.com/p13marc/parallax/releases/tag/0.15.0
[0.14.0]: https://github.com/p13marc/parallax/releases/tag/0.14.0
[0.13.0]: https://github.com/p13marc/parallax/releases/tag/0.13.0
[0.12.1]: https://github.com/p13marc/parallax/releases/tag/0.12.1
[0.12.0]: https://github.com/p13marc/parallax/releases/tag/0.12.0
[0.11.0]: https://github.com/p13marc/parallax/releases/tag/0.11.0
[0.10.1]: https://github.com/p13marc/parallax/releases/tag/0.10.1
[0.10.0]: https://github.com/p13marc/parallax/releases/tag/0.10.0
[0.9.0]: https://github.com/p13marc/parallax/releases/tag/0.9.0
[0.8.0]: https://github.com/p13marc/parallax/releases/tag/0.8.0
[0.7.0]: https://github.com/p13marc/parallax/releases/tag/0.7.0
[0.6.0]: https://github.com/p13marc/parallax/releases/tag/0.6.0
