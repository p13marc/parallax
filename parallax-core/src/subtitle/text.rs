//! Turning what a container hands over into text a host can draw.

/// The plain text of an ASS/SSA event body.
///
/// Matroska stores an ASS event as the `Dialogue:` line with its prefix and
/// its two timestamps removed — the timing became the block's own — leaving
/// `ReadOrder,Layer,Style,Name,MarginL,MarginR,MarginV,Effect,Text`. Eight
/// commas, and everything after the eighth is the text (which may itself
/// contain commas, so this counts rather than splits).
///
/// Override tags in `{...}` are dropped and `\N` / `\n` become real line
/// breaks. That is a *degradation*, and a deliberate one: rendering ASS
/// positioning, karaoke and per-glyph animation is a project of its own, and
/// showing the dialogue in the player's own style beats showing
/// `{\pos(190,270)}` to the viewer.
pub fn ass_dialogue(body: &str) -> String {
    // Nine fields means eight separators; a line with fewer is malformed, and
    // showing it raw is more useful than showing nothing.
    let text = match body.match_indices(',').nth(8 - 1) {
        Some((at, _)) => &body[at + 1..],
        None => body,
    };
    strip_ass_markup(text)
}

/// Remove `{...}` override blocks and convert ASS line breaks.
fn strip_ass_markup(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    let mut depth = 0usize;
    while let Some(c) = chars.next() {
        match c {
            '{' => depth += 1,
            '}' => depth = depth.saturating_sub(1),
            _ if depth > 0 => {}
            // `\N` is a hard break, `\n` a soft one; a player that wraps
            // anyway can treat both as a break. `\h` is a non-breaking space.
            '\\' => match chars.peek() {
                Some('N') | Some('n') => {
                    chars.next();
                    out.push('\n');
                }
                Some('h') => {
                    chars.next();
                    out.push('\u{a0}');
                }
                _ => out.push('\\'),
            },
            _ => out.push(c),
        }
    }
    out.trim().to_string()
}

/// The plain text of a WebVTT cue payload.
///
/// Only the inline tags, because a Matroska WebVTT block is the cue payload
/// and nothing else — settings and identifiers live in `CodecPrivate` and
/// `BlockAdditions`, which parallax does not route.
pub fn webvtt_payload(body: &str) -> String {
    let mut out = String::with_capacity(body.len());
    let mut in_tag = false;
    for c in body.chars() {
        match c {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if in_tag => {}
            _ => out.push(c),
        }
    }
    out.trim().to_string()
}

/// The plain text of a SubRip cue: a `.srt` block, or a Matroska
/// `S_TEXT/UTF8` block, which keeps the tags of the file it was made from.
///
/// SubRip has no escape for `<`, so only the tags the format really uses are
/// dropped and every other angle bracket is dialogue: `I <3 you` is a line
/// somebody wrote. `{\an8}` and its like are ASS overrides that players came
/// to accept in SubRip; a brace without the backslash is text.
pub fn srt_payload(body: &str) -> String {
    let mut out = String::with_capacity(body.len());
    let mut rest = body;
    while let Some(at) = rest.find(['<', '{']) {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        // What is not markup is text: keep the bracket and read on behind it.
        let skip = srt_markup_len(rest).unwrap_or_else(|| {
            out.push_str(&rest[..1]);
            1
        });
        rest = &rest[skip..];
    }
    out.push_str(rest);
    out.trim().to_string()
}

/// How long the tag or override block at the start of `text` is, if it is one.
///
/// It must close on its own line and before another one opens, so that an
/// unclosed `<i` costs the viewer two odd characters and not the dialogue
/// behind it.
fn srt_markup_len(text: &str) -> Option<usize> {
    let (open, close) = if text.starts_with('{') {
        ('{', '}')
    } else {
        ('<', '>')
    };
    let inner = text.strip_prefix(open)?;
    let end = inner.find([open, close, '\r', '\n'])?;
    if !inner[end..].starts_with(close) {
        return None;
    }
    let inner = &inner[..end];
    let is_markup = if open == '{' {
        inner.starts_with('\\')
    } else {
        let name = inner.strip_prefix('/').unwrap_or(inner);
        ["i", "b", "u", "s", "font"]
            .iter()
            .any(|tag| name.eq_ignore_ascii_case(tag))
            // The one tag that takes attributes: `<font color="#ffff00">`.
            || inner
                .split_once(char::is_whitespace)
                .is_some_and(|(name, _)| name.eq_ignore_ascii_case("font"))
    };
    is_markup.then_some(end + 2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_ass_event_body_is_its_ninth_field_onward() {
        assert_eq!(
            ass_dialogue("0,0,Default,,0,0,0,,Hello there"),
            "Hello there"
        );
        // The text may contain commas of its own; the split counts, it does
        // not partition.
        assert_eq!(
            ass_dialogue("1,0,Default,Bob,0,0,0,,Well, yes, quite"),
            "Well, yes, quite"
        );
    }

    #[test]
    fn override_tags_are_dropped_and_breaks_are_kept() {
        assert_eq!(
            ass_dialogue(r"0,0,Default,,0,0,0,,{\pos(190,270)}Up here"),
            "Up here"
        );
        assert_eq!(
            ass_dialogue(r"0,0,Default,,0,0,0,,First line\NSecond line"),
            "First line\nSecond line"
        );
        assert_eq!(
            ass_dialogue(r"0,0,Default,,0,0,0,,soft\nbreak"),
            "soft\nbreak"
        );
        // A nested or unbalanced brace must not eat the rest of the line
        // forever — a malformed file should lose styling, not dialogue.
        assert_eq!(
            ass_dialogue(r"0,0,Default,,0,0,0,,{\i1}italic{\i0} plain"),
            "italic plain"
        );
        // A lone backslash is text.
        assert_eq!(ass_dialogue(r"0,0,Default,,0,0,0,,a\b"), r"a\b");
    }

    #[test]
    fn a_malformed_event_shows_its_text_rather_than_nothing() {
        // Fewer than eight commas: there is no field to take, so show it all.
        assert_eq!(ass_dialogue("just some text"), "just some text");
    }

    #[test]
    fn webvtt_inline_tags_are_dropped() {
        assert_eq!(webvtt_payload("<v Roger>Hello <b>there</b>"), "Hello there");
        assert_eq!(webvtt_payload("plain"), "plain");
    }

    #[test]
    fn subrip_tags_are_dropped_and_other_angle_brackets_kept() {
        assert_eq!(srt_payload("<i>Bonjour</i>"), "Bonjour");
        assert_eq!(srt_payload("<B><u>a</u></B> <s>b</s>\n<I>c</I>"), "a b\nc");
        assert_eq!(
            srt_payload("<font color=\"#ffff00\" size=14>Été</font>"),
            "Été"
        );
        assert_eq!(srt_payload(r"{\an8}Up here{\i1}!"), "Up here!");

        for text in [
            "I <3 you",
            "a < b, b > c",
            "<image> <strong> <fontaine x>",
            "{sighs} well",
            "<v Roger>Hello",
        ] {
            assert_eq!(srt_payload(text), text);
        }
    }

    /// Unclosed markup stays on screen: dropping it would mean guessing how
    /// much of the dialogue belongs to it.
    #[test]
    fn unclosed_subrip_markup_does_not_eat_the_cue() {
        for text in [
            "<i",
            "{",
            r"{\",
            r"{\an8 Hello",
            "<font color=red Hello\nthere >",
            "Hello <",
        ] {
            assert_eq!(srt_payload(text), text);
        }
        assert_eq!(srt_payload("<i<b>Hello</b>"), "<iHello");
        assert_eq!(srt_payload(r"{\an8{\i1}Hello"), r"{\an8Hello");
    }
}
