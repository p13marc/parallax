//! The desktop's keyring (#507): the Secret Service, over the session bus.
//!
//! Where the Twitch sign-in's token is kept: never in `settings`, a log or a
//! `Debug` line. Spoken to with plain method calls over the zbus the player
//! already has; a keyring crate would bring a D-Bus stack of its own. The
//! session is "plain", as `secret-tool`'s is: the secret crosses the user's
//! own bus as it is. A locked keyring — after the screen locked, on some
//! desktops — is unlocked through the desktop's own prompt, which is the
//! service's to draw, when the viewer has asked for something: filing or
//! forgetting. Dismissing it is an error, not an empty keyring. Reading
//! never prompts: it is done for every stream, by runs nobody may be
//! watching, and a locked keyring is [`LOCKED`] for the caller to word.

use std::collections::HashMap;
use std::time::Duration;

use iced::futures::StreamExt;
use zbus::{OwnedObjectPath, OwnedVariant, Variant};

const DESTINATION: &str = "org.freedesktop.secrets";
const SERVICE_PATH: &str = "/org/freedesktop/secrets";
const SERVICE: &str = "org.freedesktop.Secret.Service";
const COLLECTION: &str = "org.freedesktop.Secret.Collection";

/// What [`Keyring::get`] answers, as a `zbus::Error::Failure`, for a secret
/// filed only behind a lock it does not ask to open.
pub const LOCKED: &str = "the keyring is locked";
const ITEM: &str = "org.freedesktop.Secret.Item";
const PROMPT: &str = "org.freedesktop.Secret.Prompt";

/// The Secret Service's `Secret`: session, parameters, value, content type.
type Secret = (OwnedObjectPath, Vec<u8>, Vec<u8>, String);

/// What a secret is filed under: the attributes it is found by.
pub type Attributes<'a> = &'a [(&'a str, &'a str)];

/// How long the desktop's prompt is given to be answered: time to type a
/// password, not to wait forever on one that was never drawn or was left
/// on another workspace — the panel's button and a Twitch probe wait on it.
pub const PROMPT_WAIT: Duration = Duration::from_secs(120);

/// A session with the keyring.
pub struct Keyring {
    connection: zbus::Connection,
    session: OwnedObjectPath,
    prompt_wait: Duration,
}

impl Keyring {
    /// The user's keyring, on the session bus.
    pub async fn open() -> zbus::Result<Self> {
        Self::on(zbus::Connection::session().await?).await
    }

    /// The keyring on `connection`: a test's private bus.
    pub async fn on(connection: zbus::Connection) -> zbus::Result<Self> {
        let reply = connection
            .call_method(
                Some(DESTINATION),
                SERVICE_PATH,
                Some(SERVICE),
                "OpenSession",
                &("plain", Variant::from("")),
            )
            .await?;
        let (_, session): (OwnedVariant, OwnedObjectPath) = reply.body().deserialize()?;
        Ok(Self {
            connection,
            session,
            prompt_wait: PROMPT_WAIT,
        })
    }

    /// The same, giving a prompt `wait` to be answered: a test's.
    #[cfg(test)]
    fn with_prompt_wait(self, wait: Duration) -> Self {
        Self {
            prompt_wait: wait,
            ..self
        }
    }

    /// The secret filed under `attributes`, if there is one. Never prompts:
    /// one filed only behind a lock is the error [`LOCKED`].
    pub async fn get(&self, attributes: Attributes<'_>) -> zbus::Result<Option<String>> {
        let (unlocked, locked) = self.search_items(attributes).await?;
        let Some(item) = unlocked.into_iter().next() else {
            return if locked.is_empty() {
                Ok(None)
            } else {
                Err(zbus::Error::Failure(LOCKED.into()))
            };
        };
        let reply = self
            .connection
            .call_method(
                Some(DESTINATION),
                item.as_str(),
                Some(ITEM),
                "GetSecret",
                &(&self.session,),
            )
            .await?;
        let ((_, _, value, _),): (Secret,) = reply.body().deserialize()?;
        String::from_utf8(value)
            .map(Some)
            .map_err(|_| zbus::Error::Failure("the secret is not text".into()))
    }

    /// File `secret` under `attributes`, labelled `label` for the desktop's
    /// keyring manager; one already filed there is replaced.
    pub async fn set(
        &self,
        label: &str,
        attributes: Attributes<'_>,
        secret: &str,
    ) -> zbus::Result<()> {
        let reply = self
            .connection
            .call_method(
                Some(DESTINATION),
                SERVICE_PATH,
                Some(SERVICE),
                "ReadAlias",
                &("default",),
            )
            .await?;
        let (collection,): (OwnedObjectPath,) = reply.body().deserialize()?;
        if collection.as_str() == "/" {
            return Err(zbus::Error::Failure(
                "the keyring has no default collection".into(),
            ));
        }
        // A locked collection refuses `CreateItem` — gnome-keyring answers
        // `IsLocked` rather than a prompt, and libsecret unlocks and asks
        // again — so it is opened first: at once when it is open already,
        // through the desktop's prompt when it is not.
        self.unlock(vec![collection.clone()]).await?;
        let mut properties: HashMap<&str, Variant<'_>> = HashMap::new();
        properties.insert("org.freedesktop.Secret.Item.Label", Variant::from(label));
        properties.insert(
            "org.freedesktop.Secret.Item.Attributes",
            Variant::from(map(attributes)),
        );
        let secret = (
            &self.session,
            Vec::<u8>::new(),
            secret.as_bytes(),
            "text/plain; charset=utf8",
        );
        let reply = self
            .connection
            .call_method(
                Some(DESTINATION),
                collection.as_str(),
                Some(COLLECTION),
                "CreateItem",
                &(properties, secret, true),
            )
            .await?;
        let (_, prompt): (OwnedObjectPath, OwnedObjectPath) = reply.body().deserialize()?;
        self.prompt(&prompt).await.map(drop)
    }

    /// Forget whatever is filed under `attributes`.
    pub async fn delete(&self, attributes: Attributes<'_>) -> zbus::Result<()> {
        for item in self.search(attributes).await? {
            let reply = self
                .connection
                .call_method(Some(DESTINATION), item.as_str(), Some(ITEM), "Delete", &())
                .await?;
            let (prompt,): (OwnedObjectPath,) = reply.body().deserialize()?;
            self.prompt(&prompt).await?;
        }
        Ok(())
    }

    /// The items filed under `attributes`: those open, and those locked.
    async fn search_items(
        &self,
        attributes: Attributes<'_>,
    ) -> zbus::Result<(Vec<OwnedObjectPath>, Vec<OwnedObjectPath>)> {
        let reply = self
            .connection
            .call_method(
                Some(DESTINATION),
                SERVICE_PATH,
                Some(SERVICE),
                "SearchItems",
                &(map(attributes),),
            )
            .await?;
        reply.body().deserialize()
    }

    /// The items filed under `attributes`, unlocked — through the prompt
    /// when the keyring is locked.
    async fn search(&self, attributes: Attributes<'_>) -> zbus::Result<Vec<OwnedObjectPath>> {
        let (mut unlocked, locked) = self.search_items(attributes).await?;
        if locked.is_empty() {
            return Ok(unlocked);
        }
        unlocked.extend(self.unlock(locked).await?);
        // A service may list an item both as unlocked at once and in the
        // prompt's answer; deleting it twice would fail the second time.
        unlocked.sort_by(|a, b| a.as_str().cmp(b.as_str()));
        unlocked.dedup();
        Ok(unlocked)
    }

    /// Open `objects`, through the desktop's prompt if the keyring is
    /// locked: what is open now. What is open already is answered at once,
    /// with no prompt.
    async fn unlock(&self, objects: Vec<OwnedObjectPath>) -> zbus::Result<Vec<OwnedObjectPath>> {
        let reply = self
            .connection
            .call_method(
                Some(DESTINATION),
                SERVICE_PATH,
                Some(SERVICE),
                "Unlock",
                &(objects,),
            )
            .await?;
        let (mut open, prompt): (Vec<OwnedObjectPath>, OwnedObjectPath) =
            reply.body().deserialize()?;
        if let Some(result) = self.prompt(&prompt).await? {
            open.extend(Vec::<OwnedObjectPath>::try_from(result).unwrap_or_default());
        }
        Ok(open)
    }

    /// Have the desktop ask the viewer (to unlock the keyring, most often),
    /// and wait for the answer: what the service returns, or `None` when
    /// there was nothing to ask (`/`). Dismissed, it is an error.
    async fn prompt(&self, path: &OwnedObjectPath) -> zbus::Result<Option<OwnedVariant>> {
        if path.as_str() == "/" {
            return Ok(None);
        }
        let proxy = zbus::Proxy::new(&self.connection, DESTINATION, path.as_str(), PROMPT).await?;
        // Listening before asking: the answer may come before the reply.
        let mut completed = proxy.receive_signal("Completed").await?;
        proxy.call_method("Prompt", &("",)).await?;
        let Ok(answer) = tokio::time::timeout(self.prompt_wait, completed.next()).await else {
            // Given up on: the dialog goes too, rather than stay on a
            // workspace the viewer is not looking at.
            let _ = proxy.call_method("Dismiss", &()).await;
            return Err(zbus::Error::Failure(format!(
                "the keyring's prompt had no answer within {} s",
                self.prompt_wait.as_secs()
            )));
        };
        let answer =
            answer.ok_or_else(|| zbus::Error::Failure("the keyring's prompt went away".into()))?;
        let (dismissed, result): (bool, OwnedVariant) = answer.body().deserialize()?;
        if dismissed {
            return Err(zbus::Error::Failure("the keyring was left locked".into()));
        }
        Ok(Some(result))
    }
}

fn map<'a>(attributes: Attributes<'a>) -> HashMap<&'a str, &'a str> {
    attributes.iter().copied().collect()
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use zbus::ObjectPath;
    use zbus::object_server::{ObjectServer, SignalEmitter};

    use super::*;
    use crate::test_bus::private_bus_or_skip;

    /// The keyring a test speaks to: items in memory, and a lock that is
    /// opened through a prompt, as a locked login keyring is.
    #[derive(Default)]
    struct Store {
        items: Vec<(String, HashMap<String, String>, Vec<u8>)>,
        locked: bool,
        /// The viewer dismisses the next prompt.
        dismiss: bool,
        /// The next prompt is never answered: not drawn, or ignored.
        ignore: bool,
        made: u32,
        /// Prompts drawn so far: each has its own path, as a service's do.
        prompts: u32,
        /// Prompts dismissed by the client, having given up on them.
        dismissed: u32,
    }

    type Shared = Arc<Mutex<Store>>;

    fn path(text: &str) -> OwnedObjectPath {
        ObjectPath::try_from(text).unwrap().into()
    }

    struct Service(Shared);

    #[zbus::interface(name = "org.freedesktop.Secret.Service")]
    impl Service {
        fn open_session(
            &self,
            algorithm: &str,
            _input: Variant<'_>,
        ) -> zbus::fdo::Result<(OwnedVariant, OwnedObjectPath)> {
            if algorithm != "plain" {
                return Err(zbus::fdo::Error::NotSupported(algorithm.into()));
            }
            let output = OwnedVariant::try_from(Variant::from("")).unwrap();
            Ok((output, path("/org/freedesktop/secrets/session/1")))
        }

        fn search_items(
            &self,
            attributes: HashMap<String, String>,
        ) -> (Vec<OwnedObjectPath>, Vec<OwnedObjectPath>) {
            let store = self.0.lock().unwrap();
            let found: Vec<OwnedObjectPath> = store
                .items
                .iter()
                .filter(|(_, filed, _)| attributes.iter().all(|(k, v)| filed.get(k) == Some(v)))
                .map(|(at, ..)| path(at))
                .collect();
            if store.locked {
                (Vec::new(), found)
            } else {
                (found, Vec::new())
            }
        }

        async fn unlock(
            &self,
            objects: Vec<OwnedObjectPath>,
            #[zbus(object_server)] server: &ObjectServer,
        ) -> zbus::fdo::Result<(Vec<OwnedObjectPath>, OwnedObjectPath)> {
            let at = {
                let mut store = self.0.lock().unwrap();
                if !store.locked {
                    return Ok((objects, path("/")));
                }
                store.prompts += 1;
                format!("/org/freedesktop/secrets/prompt/{}", store.prompts)
            };
            let prompt = Prompt {
                store: self.0.clone(),
                objects,
            };
            server.at(at.as_str(), prompt).await?;
            Ok((Vec::new(), path(&at)))
        }

        fn read_alias(&self, name: &str) -> OwnedObjectPath {
            path(if name == "default" {
                "/org/freedesktop/secrets/collection/login"
            } else {
                "/"
            })
        }
    }

    struct Collection(Shared);

    #[zbus::interface(name = "org.freedesktop.Secret.Collection")]
    impl Collection {
        async fn create_item(
            &self,
            properties: HashMap<String, OwnedVariant>,
            secret: Secret,
            replace: bool,
            #[zbus(object_server)] server: &ObjectServer,
        ) -> zbus::fdo::Result<(OwnedObjectPath, OwnedObjectPath)> {
            let attributes: HashMap<String, String> = properties
                .get("org.freedesktop.Secret.Item.Attributes")
                .and_then(|value| value.try_clone().ok())
                .and_then(|value| value.try_into().ok())
                .ok_or_else(|| zbus::fdo::Error::InvalidArgs("no attributes".into()))?;
            let at = {
                let mut store = self.0.lock().unwrap();
                // As gnome-keyring answers: no prompt, a refusal.
                if store.locked {
                    return Err(zbus::fdo::Error::AccessDenied("IsLocked".into()));
                }
                if replace {
                    store.items.retain(|(_, filed, _)| *filed != attributes);
                }
                store.made += 1;
                let at = format!("/org/freedesktop/secrets/collection/login/{}", store.made);
                store.items.push((at.clone(), attributes, secret.2));
                at
            };
            server
                .at(
                    at.as_str(),
                    Item {
                        store: self.0.clone(),
                        at: at.clone(),
                    },
                )
                .await?;
            Ok((path(&at), path("/")))
        }
    }

    struct Item {
        store: Shared,
        at: String,
    }

    #[zbus::interface(name = "org.freedesktop.Secret.Item")]
    impl Item {
        fn get_secret(&self, session: OwnedObjectPath) -> zbus::fdo::Result<Secret> {
            let store = self.store.lock().unwrap();
            if store.locked {
                return Err(zbus::fdo::Error::AccessDenied("locked".into()));
            }
            let (_, _, value) = store
                .items
                .iter()
                .find(|(at, ..)| *at == self.at)
                .ok_or_else(|| zbus::fdo::Error::UnknownObject(self.at.clone()))?;
            Ok((session, Vec::new(), value.clone(), "text/plain".into()))
        }

        fn delete(&self) -> OwnedObjectPath {
            let at = self.at.clone();
            self.store
                .lock()
                .unwrap()
                .items
                .retain(|(item, ..)| *item != at);
            path("/")
        }
    }

    struct Prompt {
        store: Shared,
        objects: Vec<OwnedObjectPath>,
    }

    #[zbus::interface(name = "org.freedesktop.Secret.Prompt")]
    impl Prompt {
        async fn prompt(
            &self,
            _window_id: &str,
            #[zbus(signal_emitter)] emitter: SignalEmitter<'_>,
        ) -> zbus::fdo::Result<()> {
            let dismissed = {
                let mut store = self.store.lock().unwrap();
                if std::mem::take(&mut store.ignore) {
                    return Ok(());
                }
                let dismissed = std::mem::take(&mut store.dismiss);
                store.locked &= dismissed;
                dismissed
            };
            let unlocked = if dismissed {
                Vec::new()
            } else {
                self.objects.clone()
            };
            Self::completed(&emitter, dismissed, Variant::from(unlocked)).await?;
            Ok(())
        }

        fn dismiss(&self) {
            self.store.lock().unwrap().dismissed += 1;
        }

        #[zbus(signal)]
        async fn completed(
            emitter: &SignalEmitter<'_>,
            dismissed: bool,
            result: Variant<'_>,
        ) -> zbus::Result<()>;
    }

    /// The whole round trip against a keyring on a private bus: nothing
    /// filed, filed, replaced; behind a lock, not read (and no prompt
    /// drawn), but filed through the prompt — not when it is dismissed or
    /// never answered; and forgotten.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_secret_is_kept_found_and_forgotten() {
        let Some(bus) = private_bus_or_skip() else {
            return;
        };
        let store = Shared::default();
        let server = bus.connect().await;
        server
            .object_server()
            .at(SERVICE_PATH, Service(store.clone()))
            .await
            .unwrap();
        server
            .object_server()
            .at(
                "/org/freedesktop/secrets/collection/login",
                Collection(store.clone()),
            )
            .await
            .unwrap();
        server.request_name(DESTINATION).await.unwrap();

        let keyring = Keyring::on(bus.connect().await).await.unwrap();
        let filed = [("application", "parallax-player"), ("service", "twitch")];
        assert_eq!(keyring.get(&filed).await.unwrap(), None);

        keyring.set("Twitch", &filed, "first").await.unwrap();
        keyring.set("Twitch", &filed, "second").await.unwrap();
        assert_eq!(
            keyring.get(&filed).await.unwrap().as_deref(),
            Some("second")
        );
        assert_eq!(store.lock().unwrap().items.len(), 1, "replaced, not added");
        // Locked, reading draws no prompt: it is an error, for the caller
        // to word, and the keyring stays locked.
        store.lock().unwrap().locked = true;
        let locked = keyring.get(&filed).await.unwrap_err();
        assert!(locked.to_string().contains(LOCKED), "{locked}");
        assert_eq!(store.lock().unwrap().prompts, 0, "no prompt drawn");
        assert!(store.lock().unwrap().locked);
        // Nothing filed is still nothing, locked or not.
        let other = [("application", "parallax-player"), ("service", "other")];
        assert_eq!(keyring.get(&other).await.unwrap(), None);

        // Locked, a session is filed all the same: the collection is opened
        // first, through the prompt — the collection refuses while locked.
        store.lock().unwrap().locked = true;
        keyring.set("Twitch", &filed, "third").await.unwrap();
        assert!(!store.lock().unwrap().locked);
        assert_eq!(keyring.get(&filed).await.unwrap().as_deref(), Some("third"));
        // And dismissed, nothing is filed and that is an error.
        {
            let mut store = store.lock().unwrap();
            store.locked = true;
            store.dismiss = true;
        }
        let refused = keyring.set("Twitch", &filed, "fourth").await.unwrap_err();
        assert!(refused.to_string().contains("left locked"), "{refused}");
        store.lock().unwrap().locked = false;
        assert_eq!(keyring.get(&filed).await.unwrap().as_deref(), Some("third"));

        // Locked, and the prompt is never answered: an error once its time
        // is up, not a wait for ever.
        {
            let mut store = store.lock().unwrap();
            store.locked = true;
            store.ignore = true;
        }
        let keyring = keyring.with_prompt_wait(Duration::from_millis(200));
        let unanswered = keyring.set("Twitch", &filed, "fifth").await.unwrap_err();
        assert!(
            unanswered.to_string().contains("no answer within"),
            "{unanswered}"
        );
        assert_eq!(
            store.lock().unwrap().dismissed,
            1,
            "the dialog given up on goes"
        );
        store.lock().unwrap().locked = false;

        keyring.delete(&filed).await.unwrap();
        assert_eq!(keyring.get(&filed).await.unwrap(), None);
        assert!(store.lock().unwrap().items.is_empty());
    }
}
