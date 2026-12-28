# parallax-player

A video player built on the [parallax](../) pipeline engine and
[Iced](https://iced.rs) 0.14.

```bash
cargo run -p parallax-player --release -- movie.mp4
cargo run -p parallax-player --release -- one.mp4 two.mkv three.webm
cargo run -p parallax-player --release -- https://example.com/live/master.m3u8
cargo run -p parallax-player --release -- twitch.tv/somechannel
cargo run -p parallax-player --release -- youtu.be/aqz-KE-bpKQ
```

Several files are a playlist: it plays through them and stops, or repeats one
or all (the repeat button, or `r`). A file that will not open is marked and
skipped rather than stopping the list. Files can also be opened with `o` — the
XDG portal's dialog, so it works from a sandbox — or by dropping them on the
window; either way the first of them plays at once. A folder is the videos
directly in it, in name order with numbers read as numbers (episode 2 before
episode 10). winit only delivers drops
on X11, so on Wayland the player listens for them itself (`src/dnd.rs`: a data
device of its own on the window's connection).

Repeating a single file is gapless: whenever the next file would be this one
again — repeat **one**, or repeat **all** over a list of one — the player
switches the demuxer's loop on through its `LoopControl`, and the file rewinds
in place instead of ending and being rebuilt. It is a live switch, so the
button works mid-film; `--repeat` only sets where it starts.

The engine does the hard parts — demux, decode, A/V sync, seeking — and this
is the front end: a window, a video surface, and the transport.

```text
demux ─┬─ video ─▶ decode ─▶ AppVideoSink ⇄ mailbox ⇄ VideoView (parallax-iced)
       └─ audio ─▶ decode ─▶ downmix ─▶ gain ─▶ AlsaSink (provides the clock)
```

`AppVideoSink` keeps everything that needs a pipeline context — the anchor
handshake, segment mapping, flush generations, out-of-segment clipping, QoS —
and hands each frame to the host stamped with the running time it is due at.
The host decides when to show it, because only the host knows when the next
vertical blank is.

MP4/MOV and MKV/WebM, with H.264, VP8, VP9 and AV1 video and AAC, Opus, Vorbis
and AC-3/E-AC-3 audio; MPEG-TS files and HLS streams with H.264 and AAC. VA-API
is tried first for H.264/VP8/VP9 and falls back to software without comment
when the driver has not got it.

## Network streams

An address plays like a file: on the command line, dropped onto the window
(a link dragged out of a browser), typed into **Open Location…**
(`Ctrl+L`, the start page or the ☰ menu), or opened straight from the
clipboard with `Ctrl+V`. What it can be:

- a **twitch.tv** channel, video or clip — resolved to its playlist (a
  clip: its file) first, see [Twitch addresses](#twitch-addresses);
- a **YouTube** video or live broadcast — resolved through yt-dlp, see
  [YouTube addresses](#youtube-addresses);
- a **film on a web server**: an `http(s)` address of an MP4 or a Matroska/WebM file. It plays as the file does — seeking, tracks, chapters — fetched as it is needed and kept in a temporary file until the film is closed; the seek preview is for local files only.
- an **HLS playlist** (`….m3u8`), live or on demand, with MPEG-TS segments.

Anything else over HTTP is refused with a sentence saying so.

For a stream, the graph is the file graph with a different front:

```text
HlsSrc ─▶ TsDemux ─┬─ video ─▶ decode ─▶ AppVideoSink
                   └─ audio ─▶ AAC ─▶ downmix ─▶ conform ─▶ gain ─▶ AlsaSink
```

A transport stream says nothing up front about what is in it, so the head of
the stream is read before the pipeline is built — whether there is sound, and
at what rate the device should be opened — and then handed back to the
pipeline, since a live stream cannot be rewound (`src/stream.rs`). `conform`
is there because a stream is several encodings spliced together: an
advertisement at 44.1 kHz in a 48 kHz programme would otherwise play fast and
sharp through a device opened for the programme.

An **on-demand** stream — a playlist that has ended, a twitch.tv video — is a
film: the seek bar, the seek keys, frame step and resume all work, and the
bar counts from zero whatever the stream's own timestamps start at. A seek
lands on a segment boundary and the decoder drops what lies before the
moment asked for.

**A live stream is not a file with the end missing**, and the interface says
so rather than offering controls that do nothing:

- where the seek bar would be there is `● LIVE`, and how far behind the
  broadcaster the picture is when the stream says;
- the frame step and the speed control answer with a notice — "This is a
  live stream — it plays at the speed it is sent" — instead of silence, and
  so does `←`: there is nothing behind to wind back to;
- **pause** works, and holds the picture. Resumed inside the playlist's
  window, it carries on where it was — behind the broadcast by as long as
  it was paused; resumed after the window has moved on, it rejoins near the
  live edge and says that it did;
- **`→` catches up**: it puts the stream back at its live edge, at once,
  and un-pauses it if it was paused. It is a seek, not a reopening, so
  nothing of the stream's opening is sat through again;
- **⚙ → Quality** lists the qualities the stream offers, under **Auto** (the
  best there is, and the way back from a choice). Choosing one rebuilds the
  pipeline, as choosing an audio track does — another quality can be
  another codec — and the choice is that stream's: the next address opened
  starts from Auto, or from `--quality` if the command line gave one. The
  rebuild stays in the viewing session the stream was opened in, so on
  twitch.tv a quality change does not bring the opening advertisement back;
- a stream whose sound comes in several languages — a YouTube video with
  dubbed tracks — plays as it was made when you understand that language, else
  dubbed in the first of yours it offers, else as it was made. Yours are the
  ones set under **⚙ → Audio → Languages I Understand…** (`fr, en`, best
  first; it is under ⚙ → Subtitles too, and on ⚙'s first page while nothing is
  open), or `--audio-lang` for one run (until you set some in it); without
  either, the system's (`LANGUAGE` then `LANG`). **⚙ → Audio** lists its
  languages and `a` goes round them; a choice is that stream's, and stays
  across a quality change;
- a stream that **runs dry** — YouTube serves each request at a fraction of
  what a 1080p video needs, so the player downloads four segments at once,
  and even so the first ones can come slowly — pauses with "Buffering… n %"
  until there is enough to go on, rather than stuttering with holes in the
  sound. A live stream is never held back;
- a stream that **ends** — the broadcast stops — is "The stream has ended",
  not an error, and is not started again by a repeat mode;
- a lost connection is retried, with the reason shown as it happens.

The desktop entry takes addresses (`%U`), so a launcher hands a film on a
network share over as `smb://…` rather than as a path. The player asks GIO
where the share is mounted (`gio info`) and plays the file from there; a
share that is not mounted is refused by name.

A snapshot (`c`) of a stream goes to the pictures directory, named after
the stream — a file's goes beside the file, and a stream has no beside. Where
beside the file cannot be written (a disc, a read-only share, the document
portal's path in the Flatpak) it goes to the pictures directory too, under the
same name.

Recently played remembers the address that was opened — `twitch.tv/somebody`,
`youtube.com/watch?v=…` — never the playlist it resolved to, whose token is
good for minutes (Twitch) or hours and one machine (YouTube). A Twitch or
YouTube stream is shown as its service names it — "Title — Channel" in the
window's title, the queue and Recently Played; the title, with the channel
as the artist, in the desktop's media controls — and a live Twitch
channel's statistics panel says what is on, since when and to how many.
What is shown and logged of any other address is its host and file name: a
query, a password or a path can each carry a credential.

`--headless` takes an address too, which is how `just play-twitch <channel>`
and `just play-youtube <address>` check the whole path without a display.

## The interface

Modelled on GNOME Showtime. The window is borderless and the picture runs to
its edges; everything else is drawn over it and fades out after two idle
seconds (and stays while the pointer rests on the bottom bar or a menu is
open):

- **top corners** — fullscreen on the left; the main menu (☰) and close on
  the right. The band between them is the title bar: drag to move,
  double-click to maximise, right-click for the window menu (the desktop's
  on Wayland; on X11, one the player draws). Thin grips along
  the edges resize.
- **centre** — back 10 s, play / pause, forward 10 s.
- **bottom** — the title, then previous / next file (once the queue holds
  more than one), repeat (off / all / one), volume (a popover
  with mute and level), the subtitles, where there are any (off, and on again
  to the same ones), and ⚙ (see below); a full-width seek bar; elapsed time on
  the left, with the chapter playing where the film names them (click it for
  the list), and the length on the right — click it for the time remaining.
- **⚙** — a short list of what there is a choice of, each row saying what is
  in force and opening a page of its own: chapters, speed, quality, audio,
  subtitles and their size, audio output. A long page opens on what you are
  likely to want — the original and the languages you understand, a sound card
  without its dozen speaker layouts, and always what is in force — with the
  rest behind **More**.
- **☰** — open, queue, snapshot, show in files, accounts, statistics, keyboard
  shortcuts, about, quit.

Every button names itself, and its key, on hover. A click on the picture
pauses once it is clear it was not half of a double-click — so the pause
waits Iced's 300 ms double-click interval, and a double-click is fullscreen
without a pause and resume on the way.

At the end of the last file the picture stays up with Play showing: Space
plays it again, a seek or a click on the bar starts it from there, Esc goes
back to the start page. A film that fails half-way stops the same way, with
the error on screen, and Space tries again from where it was. A track or
output change rebuilds the pipeline where it was — paused if it was paused —
without a moment of the opening.

**Subtitles.** A SubRip file next to the film (`film.srt`, `film.en.srt`) is
offered in ⚙ → Subtitles; opening or dropping a `.srt` while a film plays
attaches it to that film and shows it; ⚙ → Subtitles → *Load from File…*
asks for one. `--sub FILE.srt` attaches to the first file on the command
line. A sidecar is timed against the film's own position, so seeking, speed
and going backwards keep it in step. The file may be UTF-8, UTF-16 with a
byte-order mark, or Windows-1252 (Latin-1).

A file left part-way through (more than 10 s in, less than 95 % of the way)
is remembered, and opening it again offers **Resume** (`Enter`) or **Start
Again** (`Space`) before anything plays. So is a YouTube video or a twitch.tv
recording opened by its page, under whichever of its addresses it is opened
by next —
`youtu.be/…`, `watch?v=…&t=…` and `shorts/…` are one video; a live stream
and a playlist's own address are not, having no position to come back to and
a token that expires. An address that names a start (`t=90`, `t=1m30s`,
YouTube's `start=`) starts there instead, and asks nothing. The position lives in the recent-files list,
`$XDG_STATE_HOME/parallax-player/recent` — the last 200 things opened, of
which the start page shows five — and is written every 30 s while a
film plays, so a crash or a logout does not lose it. Volume, mute, speed,
subtitle size, repeat, the languages you understand and the window's size are
remembered in `settings`
in the same directory; a command-line flag wins over what was remembered.
A key that changes one of them leaves a short readout on screen.

**☰ → New Window** (`Ctrl+N`, or *New Window* on the dock icon) opens a
second player beside this one, to watch a film while a stream goes on. Each
window is a process of its own, with its own queue, volume and media
controls; they share the recent files and the remembered settings, where
each writes only what was changed in it. A sign-in made in one window is
seen by those opened after it.

Without asking for a window there is one player per session. A second launch — opening files from the
file manager while it plays — hands them to the running player over the
session bus (`org.freedesktop.Application` at
`com.github.p13marc.ParallaxPlayer`, the window's app id too) and exits;
`--new-window` and `--exit-after` opt out. With several windows it is the
oldest one still open that takes the files. While a film plays the player holds
an idle inhibition through the XDG portal, so the screen does not blank; it
is released on pause, at the end and on close.

The desktop's media controls drive it (MPRIS, `org.mpris.MediaPlayer2.ParallaxPlayer`
— a second player under `--new-window` takes a name of its own beneath that):
GNOME's top bar, KDE's applet, a headset's buttons, the keyboard's media
keys, `playerctl`. They see the title, the length, where it is, play/pause,
volume, speed and repeat, and can move all of them, go to the next or
previous file and seek; a seek past the end goes to the next file. A live
stream says it cannot seek. What they ask is the same gesture as the key that
does it, so the two cannot disagree.

The icons are Material Symbols (Apache 2.0), embedded from `assets/icons/`.

## Seek previews

Hovering the seek bar shows the frame at that instant. It comes from a
**second** demuxer and decoder over a second file handle, driven directly
rather than through a pipeline — `thumbnail.rs` explains why that is smaller
rather than larger — opened on the first hover and kept until the file closes.

One decode runs at a time and at most one waits behind it, so a fast drag
decodes where the cursor started and where it stopped, and nothing in between.
Sixty previews are cached.

Two kinds of file get a bar with nothing above it, which the diagnostics panel
(`i`) names: **Matroska with no cue table**, where every seek is a linear scan
from the start, and anything with **no declared duration**. HEVC never gets
this far — the player will not open it at all.

## Keys

| | |
|---|---|
| `Space`, click | play / pause |
| `Enter`, `Space` | when asked whether to resume: resume, start again |
| `←` `→` | seek 10 s; on a live stream `→` goes to the live edge |
| `Shift+←` `Shift+→` | seek 1 s, to the frame |
| `Home` `End` | the start / the end (live: `End` is the live edge) |
| `0` … `9` | to 0 % … 90 % of the film |
| `PgDn` `PgUp` | the previous / next chapter, where the file or the YouTube video has them (they are marked on the seek bar, which names the one under the pointer; ⚙ → Chapters lists them) |
| `↑` `↓`, wheel | volume — over the seek bar too |
| `m` | mute |
| `f`, `F11`, double-click | fullscreen |
| `Esc` | close a menu or a sheet, else leave fullscreen; never the window |
| `o` | open files |
| `Ctrl+L` | open an address |
| `Ctrl+V` | open the address or file on the clipboard |
| `Ctrl+N` | another window |
| `.` `,` | step one frame forward / back (pauses) |
| `+` `-` | subtitle size |
| `a` | the next audio track (a stream's next language) |
| `j` | the next subtitle track, then off (of a YouTube video, its own in your languages, if it has any; a `.srt` file is chosen in ⚙) |
| `s` | playback speed |
| `Shift+F10` | playback options (⚙) |
| `↑` `↓` `Home` `End`, `Enter` | in an open ⚙ or ☰ menu: move through its entries, choose one |
| `→` `←` | in the ⚙ menu: open the page behind an entry, go back (as `Esc` does) |
| `?`, `F1` | keyboard shortcuts |
| `i` | diagnostics |
| `p` | playlist |
| `n` `b` | next / previous file |
| `r` | repeat off / all / one |
| `l` | A–B loop: mark the start, mark the end and loop, let go |
| `t` | turn the picture a quarter clockwise |
| `z` | the whole picture / fill the window |
| `x` | the picture's shape: as the film says, 16:9, 4:3, 2.35:1 |
| media keys | play / pause, stop, next / previous, seek 10 s |
| `c` | save the frame on screen as a PNG |
| `d` | write the running graph as GraphViz |
| `q`, `Ctrl+Q` | quit |

Audio is muted at any speed other than 1×: `AlsaSink` plays at the hardware
rate and there is no pitch-preserving time-stretch in this tree, so the
alternative is chipmunks. The picture stays locked either way — the sink
writes `frames / |rate|` frames of silence, which keeps its clock, and
therefore the video, at wall rate.

## Flags

| | |
|---|---|
| `--no-audio` | video only |
| `--repeat` (`--loop`) | start with repeat set to *one* — gapless |
| `--hwdec auto\|off` | whether to try the GPU video engine |
| `--decode-ahead N` | finished frames the decoder may run ahead |
| `--dav1d-threads N` | 0 picks by resolution |
| `--frame-delay N` | dav1d frame-delay bound; 0 leaves its own choice |
| `--channel-capacity N` | executor link capacity |
| `--no-sync` | decode as fast as possible; the batch-decode floor |
| `--headless` | play with no window at all |
| `--audio-device NAME` | ALSA device to play through; `list` prints them |
| `--video-track ID` | video track to play, by container id; a file without it plays its default |
| `--audio-track ID` | audio track to play, by container id; a file without it plays its default |
| `--subtitle-track ID` | subtitle track to show; none by default, or in a file without it |
| `--sub FILE.srt` | a SubRip file to show over the first file |
| `--exit-after N` | quit after N seconds, printing the summary |
| `--new-window` | a separate player, rather than handing the files to the running one (☰ → New Window does this) |
| `--quality NAME` | for a network stream: `best` (default), `lowest`, a height (`720`), or a variant's name (`720p60`) |
| `--audio-lang LANG[,LANG…]` | for a stream with sound in several languages (a dubbed YouTube video): the ones you understand, best first — `fr`, `pt-BR,en`. The original plays if it is in one of them, else the first dub in them, else the original. Default: the ones set in the player, else the system's |
| `--low-latency` | for a live stream: play segments as they are made — on twitch.tv a few seconds behind the broadcast instead of seven. The stream is held a second before it starts, as a reserve against a hesitant network |
| `--resolve URL` | print the HLS playlist a twitch.tv or YouTube address resolves to, and exit |

## Twitch addresses

`src/twitch.rs` turns `twitch.tv/<channel>` and `twitch.tv/videos/<id>` into
an HLS playlist. It is here and not in the library because it depends on
Twitch's web-client API, which is undocumented and changes without notice;
the library's `HlsSrc` plays HLS and knows the name of no service.

Two requests, as the web player makes them: one to Twitch's GraphQL endpoint
for the channel's state and a playback token, then the playlist the token
unlocks. When it will not play, the reason is said in words — there is no
such channel, it is not live, it is not shown in your region, it is for
subscribers, or Twitch now wants a browser integrity check for the request.

**Signing in** (☰ → Accounts…): with the browser you are signed in to
twitch.tv with chosen there (see [Signing in](#signing-in) under YouTube),
**Sign in** reads that browser's Twitch session — its `auth-token` cookie,
through yt-dlp, into a file in a directory only you can enter under
`$XDG_RUNTIME_DIR` that is removed at once — asks Twitch whose it is, and
keeps it in the desktop's keyring (the Secret Service: GNOME Keyring,
KWallet). From then on a Twitch address is asked for as you, with what
your account allows. The session is in the keyring and nowhere else; the
settings file only remembers the name. If Twitch stops accepting it, the
stream plays as a guest and the player says so. **Sign out** forgets it.

What that gets is Twitch's to say, and the player repeats it: the
statistics panel (`i`) has a `twitch:` line, for example "as a guest ·
advertisements · up to 1080p, more signed in" or "signed in · subscriber ·
no advertisements · up to 2160p". A guest is held at 1080p on channels
that stream higher. Qualities kept for the channel's subscribers are named
when the stream opens, and a stream or recording only subscribers may watch
says whether signing in, or another account, is what it needs.

Signed in, the channels you follow that are live are on the welcome
screen under **Live on Twitch**, and in **☰ → Live on Twitch…** while
something plays: name, title, category, how long they have been live, and
how many are watching. Click one to open it. The list is asked for when it
comes on screen and every minute while it stays there, never in the
background. It is the list twitch.tv's own side bar shows.

A clip — `clips.twitch.tv/<slug>` or `twitch.tv/<channel>/clip/<slug>` — is
no stream but an MP4 file per quality, signed by the same kind of token: one
request finds them, and the clip plays as a film on a web server does, the
best quality unless `--quality` names another (`720`, `480p30`, `lowest`).

```bash
parallax-player --resolve https://twitch.tv/somechannel   # the playlist URL, or why not
just play-twitch somechannel                              # play it headless for 20 s
```

The URL `--resolve` prints carries a playback token: anonymous and good for
a few minutes, but a credential all the same. No test talks to Twitch — the
resolver's tests replay recorded responses — so `just play-twitch` is the
check that the API still answers the way it did.

Not done: signing in (so nothing for subscribers only), filtering the
advertisement Twitch stitches in front of a stream, chat. A channel on
Twitch's multi-codec ladder is served as fragmented MP4 rather than MPEG-TS;
both play, the player picking the demuxer from what the playlist says.

## YouTube addresses

`src/youtube.rs` hands `youtube.com/watch?v=…`, `youtu.be/…`, `/live/…`,
`/shorts/…` and `youtube.com/@channel/live` to
[yt-dlp](https://github.com/yt-dlp/yt-dlp) (`yt-dlp -J --no-playlist`) and
plays the HLS playlist it reports, picture and sound — every YouTube video
and broadcast has one. yt-dlp has to be installed (`dnf install yt-dlp`,
`apt install yt-dlp`, `pipx install yt-dlp`); `PARALLAX_YTDLP` points at it
when it is not on `PATH`. Getting that playlist means running YouTube's
player JavaScript and keeping up with changes YouTube makes every few weeks,
which yt-dlp's maintainers do full time; this player asks them, as mpv does.

When it will not play, the reason is yt-dlp's, in its words: unavailable,
private, members-only, age-restricted, not in your region, a premiere not
started yet. yt-dlp's own configuration file applies. Running yt-dlp with no
JavaScript runtime (deno) installed still works today, with fewer formats;
`RUST_LOG=parallax_player=debug` shows its warning.

A YouTube stream plays only from the IP address it was asked for from, so
where there are both IPv4 and IPv6 the player fetches it over the one yt-dlp
was answered on. When YouTube takes the network for a bot's ("confirm you're
not a bot"), the player asks again over IPv4: it is often the IPv6 network
alone that is distrusted.

### Signing in

**☰ → Accounts…** picks the browser you are signed in to YouTube with —
the ones with a cookie store in your home are listed (Firefox, Chrome,
Chromium, Brave, Edge, Opera, Vivaldi, Whale; a Flatpak or Snap install
separately) — or a `cookies.txt` you exported. The choice is remembered,
and the panel asks YouTube whether it sees you signed in (one entry of your
subscriptions feed). The player keeps no password and never opens the
cookie store: yt-dlp reads it on each run (`--cookies-from-browser`). For
one run, `--cookies-from-browser firefox[:PROFILE]` or `--cookies FILE` on
the command line wins over the remembered choice.

A video is still asked for as nobody first, and again as you only when
YouTube refuses for a reason signing in answers — an age check, "confirm
you're not a bot" over IPv4 too, a private or members-only video. Signed in, yt-dlp
cannot use the client that hands out HLS without running YouTube's
JavaScript, so a video played that way needs a JavaScript runtime for
yt-dlp: deno, or node with `--js-runtimes node` in yt-dlp's configuration.
The player says so when that is what is missing. An age-restricted video
comes without HLS even signed in, and DASH is not played.

```bash
parallax-player --resolve youtu.be/aqz-KE-bpKQ   # the playlist URL, or why not
just play-youtube youtu.be/aqz-KE-bpKQ           # play it headless for 20 s
```

The URL `--resolve` prints is good for about six hours, from this machine
only, and has its IP address in its path — keep it to yourself. A session
that outlives it asks yt-dlp again. H.264 tops out at 1080p60 on YouTube:
the VP9 variants above it are not offered. Not done: channel pages, DASH,
chat.

### Subtitles

A video's subtitles are under ⚙ → Subtitles, the button on the bar turns them
on and off, and `j` goes round them: the ones in the languages you understand
first, the one YouTube made
from the sound marked "auto-generated". None is on until you choose it. The
one chosen is downloaded then, and stays on across a quality or language
change; the next video starts without. A broadcast's are not offered, nor are
YouTube's machine translations, which it soon refuses to serve.

### Playlists and feeds

A playlist's address (`youtube.com/playlist?list=…`) opens as its videos,
each one an entry in the queue under its title, the first playing. yt-dlp
lists them without resolving each (`--flat-playlist`), and each is
resolved when it plays. They come 50 at a time, and **☰ → Queue More of
the List** queues the next 50. A video opened from a playlist
(`watch?v=…&list=…`) plays on its own, and **☰ → Queue the Rest of Its
Playlist** queues the videos that come after it.

Signed in (above), the ☰ menu has your feeds: **YouTube Subscriptions**,
**YouTube Watch Later** and **YouTube History**. Only the listing is asked
for as you. Each video is still asked for as nobody first. `--headless`,
which plays one thing, plays a list's first video.

## The machine-readable summary

`--exit-after` (in either mode) prints this line to stdout:

```text
stats: position_ns=1900000000 dropped=0 presented=20 queued=0 late=0 full=0 stale=0 clipped=0
```

`position_ns` and `dropped` stay adjacent and in that order:
`scripts/decode_matrix.py` parses that pair. Everything after is frame
accounting — `late` is past the lateness budget, `stale` is superseded by a
seek, `full` is this host failing to drain fast enough, `clipped` is
out-of-segment pre-roll after an accurate seek. A network stream adds a
second line, `stream: …`, its download counters and the waits for a stream
that ran dry (`waits=2 waited_ms=4120`). Logs go to stderr, so stdout carries
these lines and nothing else.

`--headless` runs the same pipeline with this process as the host: it drains
the frame mailbox at the same due times, with the same lateness budget, that
the widget uses. It needs no compositor, no GPU and no sound card, which is
why CI runs it — but it exercises none of the shader, the upload or the
swapchain. `just play-headless` runs the real widget under weston for that,
and `just play-smoke` runs this.
