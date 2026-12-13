//! Opening a YouTube playlist or feed (#510): what is opened is the list's
//! videos, a page at a time, each resolved only when it plays.
//!
//! A list is expanded where a folder is (`folder::expand`), on the way into
//! the playlist, so everything that opens things — the dialog, a drop, the
//! address line, the command line, MPRIS, another instance — opens lists.

use crate::engine::About;
use crate::folder::Listed;
use crate::location::Location;
use crate::signin::SignIn;
use crate::youtube::{self, List};

/// How many videos are asked for at a time. A feed (Subscriptions) goes
/// on and on; the rest of a list is a menu row away.
pub const PAGE: usize = 50;

/// The rest of a list, to be queued when asked for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct More {
    pub list: List,
    /// What it is called: its title, else what it is.
    pub title: String,
    /// Where the rest starts, counted from 1.
    pub next: usize,
}

/// Replace each YouTube list among `listed.items` by its first videos, in
/// its place; a list that cannot be listed is said, and leaves nothing.
pub async fn expand(listed: &mut Listed, sign_in: Option<SignIn>) {
    if !listed.items.iter().any(|item| list_of(item).is_some()) {
        return;
    }
    let resolver = youtube::Resolver::new().with_sign_in(sign_in);
    let mut items = Vec::with_capacity(listed.items.len());
    for item in std::mem::take(&mut listed.items) {
        let Some(list) = list_of(&item) else {
            items.push(item);
            continue;
        };
        match resolver.list(&list, 1, PAGE).await {
            Ok(page) => add(listed, &mut items, list, page),
            Err(why) => listed.refused.push(format!("{}: {why}", list.address())),
        }
    }
    listed.items = items;
}

/// The next page of a list, as what was opened. A page that cannot be
/// had is the list refused, with `more` handed back, so the menu offers it
/// again: a timeout must not lose the rest of the list.
pub async fn more(more: More, sign_in: Option<SignIn>) -> Listed {
    let resolver = youtube::Resolver::new().with_sign_in(sign_in);
    let mut listed = Listed::default();
    match resolver.list(&more.list, more.next, PAGE).await {
        Ok(page) => {
            let mut items = Vec::new();
            add(&mut listed, &mut items, more.list, page);
            listed.items = items;
        }
        Err(why) => {
            listed.refused.push(format!("{}: {why}", more.title));
            listed.more = Some(more);
        }
    }
    listed
}

/// What comes after the video `address` names in the playlist it says it
/// was opened from (#510: `watch?v=X&list=Y`): listed from its `index=`
/// when the address has one, else from the start, with the video and what
/// comes before it left out. The rest of the list is `more`, as any list's.
pub async fn rest_of(address: String, sign_in: Option<SignIn>) -> Listed {
    let mut listed = Listed::default();
    let (Some(list), Some(video)) = (List::of_video(&address), youtube::Target::parse(&address))
    else {
        return listed;
    };
    let from = List::index_of_video(&address).map_or(1, |at| at.saturating_sub(SLACK).max(1));
    let resolver = youtube::Resolver::new().with_sign_in(sign_in);
    let mut page = match resolver.list(&list, from, SLACK + 1 + PAGE).await {
        Ok(page) => page,
        Err(why) => {
            listed.refused.push(format!("{}: {why}", list.address()));
            return listed;
        }
    };
    let title = page
        .title
        .clone()
        .unwrap_or_else(|| list.name().to_string());
    if !after(&mut page, &video) {
        // Queued whole, the page would be what comes before the video.
        listed.refused.push(format!(
            "{title}: this video is not among its videos {from} to {}, so what comes after it \
             is not known",
            from + SLACK + PAGE
        ));
        return listed;
    }
    if page.videos.is_empty() {
        let Some(next) = page.next else {
            listed
                .refused
                .push(format!("nothing comes after this video in {title}"));
            return listed;
        };
        // The video ended the page: the rest is the next one.
        page = match resolver.list(&list, next, PAGE).await {
            Ok(page) => page,
            Err(why) => {
                listed.refused.push(format!("{}: {why}", list.address()));
                return listed;
            }
        };
    }
    let mut items = Vec::new();
    add(&mut listed, &mut items, list, page);
    listed.items = items;
    listed
}

/// How far before its `index=` a video is looked for: a playlist that lost
/// a video since the address was made has moved the rest up.
const SLACK: usize = 10;

/// Leave `video`, and what comes before it, out of `page`: whether the page
/// holds it. A page that does not is left whole.
fn after(page: &mut youtube::Listed, video: &youtube::Target) -> bool {
    let Some(at) = page
        .videos
        .iter()
        .position(|listing| &listing.target == video)
    else {
        return false;
    };
    page.videos.drain(..=at);
    true
}

/// The first video of the list `location` names, when it names one: what
/// `--headless`, which plays one thing, plays of a list.
pub async fn first_of(location: Location, sign_in: Option<SignIn>) -> anyhow::Result<Location> {
    let Some(list) = list_of(&location) else {
        return Ok(location);
    };
    let page = youtube::Resolver::new()
        .with_sign_in(sign_in)
        .list(&list, 1, 1)
        .await?;
    let first = page
        .videos
        .into_iter()
        .next()
        .ok_or_else(|| anyhow::anyhow!("there are no videos in {}", list.address()))?;
    Ok(Location::Url(first.target.url()))
}

fn list_of(location: &Location) -> Option<List> {
    match location {
        Location::Url(address) => List::parse(address),
        Location::File(_) => None,
    }
}

/// One page of `list`, into `items` and what goes with them.
fn add(listed: &mut Listed, items: &mut Vec<Location>, list: List, page: youtube::Listed) {
    let title = page.title.unwrap_or_else(|| list.name().to_string());
    if page.videos.is_empty() {
        listed.empty_lists.push(title.clone());
    }
    for video in page.videos {
        let location = Location::Url(video.target.url());
        listed.about.push((
            location.clone(),
            About {
                title: video.title,
                by: video.channel,
                ..About::default()
            },
        ));
        items.push(location);
    }
    listed.lists.push(title.clone());
    listed.more = page.next.map(|next| More { list, title, next });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn page(ids: &[&str], next: Option<usize>) -> youtube::Listed {
        youtube::Listed {
            title: None,
            videos: ids
                .iter()
                .map(|id| youtube::Listing {
                    target: youtube::Target::parse(&format!("https://youtu.be/{id}")).unwrap(),
                    title: None,
                    channel: None,
                })
                .collect(),
            next,
        }
    }

    /// The rest offered is the last list's (#510): one that has more, then
    /// one that is whole, leaves nothing to offer.
    #[test]
    fn the_last_list_says_what_more_there_is() {
        let long = List::Playlist("PLa1F2ddGya_-Ymw4YlOjqrdQxiRMJql5x".into());
        let short = List::Playlist("PLshort0000".into());
        let mut listed = Listed::default();
        let mut items = Vec::new();
        add(
            &mut listed,
            &mut items,
            long.clone(),
            page(&["VZ5022VaMmA"], Some(51)),
        );
        assert_eq!(listed.more.as_ref().map(|more| more.next), Some(51));
        add(&mut listed, &mut items, short, page(&["o_a-mslVsA0"], None));
        assert_eq!(listed.more, None);
        assert_eq!(items.len(), 2);
        // The other way round, the long one's rest is offered.
        let mut listed = Listed::default();
        add(
            &mut listed,
            &mut items,
            List::Playlist("PLshort0000".into()),
            page(&[], None),
        );
        add(
            &mut listed,
            &mut items,
            long.clone(),
            page(&["VZ5022VaMmA"], Some(51)),
        );
        assert_eq!(listed.more.map(|more| more.list), Some(long));
    }

    /// The rest of a playlist a video was opened from is what comes after
    /// it (#510); a page without the video is left whole.
    #[test]
    fn the_rest_of_a_playlist_is_what_comes_after_the_video() {
        let video = |id: &str| youtube::Target::parse(&format!("https://youtu.be/{id}")).unwrap();
        let ids = |page: &youtube::Listed| -> Vec<youtube::Target> {
            page.videos
                .iter()
                .map(|listing| listing.target.clone())
                .collect()
        };
        let mut listed = page(&["VZ5022VaMmA", "o_a-mslVsA0", "aqz-KE-bpKQ"], None);
        assert!(after(&mut listed, &video("o_a-mslVsA0")));
        assert_eq!(ids(&listed), [video("aqz-KE-bpKQ")]);
        let mut elsewhere = page(&["VZ5022VaMmA", "o_a-mslVsA0"], Some(3));
        assert!(
            !after(&mut elsewhere, &video("dQw4w9WgXcQ")),
            "not found is said"
        );
        assert_eq!(ids(&elsewhere).len(), 2);

        let opened = "https://www.youtube.com/watch?v=o_a-mslVsA0&list=PLx1&index=2";
        assert_eq!(List::index_of_video(opened), Some(2));
        assert_eq!(
            List::index_of_video("https://www.youtube.com/watch?v=o_a-mslVsA0&list=PLx1"),
            None
        );
        assert_eq!(
            List::index_of_video("https://www.youtube.com/watch?v=o_a-mslVsA0&list=PLx1&index=0"),
            None
        );
        // Further than any list, pasted: not believed.
        for absurd in ["18446744073709551615", "99999999999999999999", "16777217"] {
            let pasted =
                format!("https://www.youtube.com/watch?v=o_a-mslVsA0&list=PLx1&index={absurd}");
            assert_eq!(List::index_of_video(&pasted), None, "{absurd}");
        }
    }
}
