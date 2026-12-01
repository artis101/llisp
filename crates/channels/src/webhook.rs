//! A webhook: something outside posts to the shell, in its own format, to a
//! URL that carries this channel's secret.
//!
//! What the payload means is configured, not coded. The settings name the
//! fields worth keeping, which of them identifies an event, how they read as
//! one line for the model, and where an image is. One payload can hold
//! several events (`each`). A sender this shell has never heard of is set up
//! with a settings file, the same way for a camera system, a doorbell or a
//! greenhouse.
//!
//! Decoding is tolerant: a field that is missing drops the part of the line
//! that needs it, and a payload is recorded whatever shape it has. Settings
//! that cannot work are refused at load.
//!
//! ```json
//! {
//!   "secret": "at least sixteen characters",
//!   "each": "alarm.triggers",
//!   "keep": [
//!     { "name": "event", "path": "alarm.triggers[*].eventId" },
//!     { "name": "camera", "path": "alarm.triggers[*].device", "map": { "AABBCCDDEE01": "porch" } },
//!     { "name": "what", "path": ["alarm.triggers[*].sourceEvent.smartDetectTypes", "alarm.triggers[*].key"] },
//!     { "name": "time", "path": "alarm.triggers[*].sourceEvent.start", "format": "epoch_ms" }
//!   ],
//!   "key": "event",
//!   "body": "{what} on {camera}[ at {time}].[ Event {event}.]",
//!   "image": "alarm.thumbnail"
//! }
//! ```

use std::collections::BTreeMap;

use llisp_caps::{MediaStore, State};
use llisp_core::MediaHandle;
use serde::Deserialize;
use serde_json::Value;

use crate::{Channel, ChannelError, Receive, Signal};

/// The shortest secret a webhook accepts.
pub const MIN_SECRET: usize = 16;

/// Long strings, such as an inline image, are left out of a body that
/// shows the payload as it came.
const LONG: usize = 1024;
/// The most of a payload shown when no fields are configured.
const SHOWN: usize = 4000;

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    /// The secret in the URL the sender posts to. Without one this channel
    /// takes only what the owner posts with the device token.
    #[serde(default)]
    pub secret: String,
    /// An array in the payload. Each element is one event; `[*]` in a path
    /// stands for the element at hand.
    #[serde(default)]
    pub each: Option<String>,
    #[serde(default)]
    pub keep: Vec<Keep>,
    /// The kept field that identifies an event. Repeats of a key are
    /// recorded and can be kept from the model by the wake rule.
    #[serde(default)]
    pub key: Option<String>,
    /// The line the model reads, with `{name}` for a kept field. A part in
    /// `[...]` is left out when a field in it is missing. Without a body the
    /// kept fields are listed as `name=value`; without those either, the
    /// payload is shown as it came.
    #[serde(default)]
    pub body: Option<String>,
    /// Where an image is: a `data:` URI or plain base64. It goes to the
    /// media store and arrives with the event.
    #[serde(default)]
    pub image: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Keep {
    pub name: String,
    /// A dotted path with `[n]` and `[*]` indices, or several, of which the
    /// first present one is taken.
    pub path: Paths,
    #[serde(default)]
    pub format: Format,
    /// Values to the words used here, such as a device id to a camera name.
    #[serde(default)]
    pub map: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum Paths {
    One(String),
    Several(Vec<String>),
}

impl Paths {
    fn all(&self) -> Vec<&str> {
        match self {
            Paths::One(path) => vec![path.as_str()],
            Paths::Several(paths) => paths.iter().map(String::as_str).collect(),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Format {
    #[default]
    Text,
    /// Milliseconds since the epoch, written as the shell writes times.
    EpochMs,
    /// Seconds since the epoch.
    EpochS,
}

pub struct Webhook {
    receiver: Option<Box<dyn Receive>>,
}

impl Webhook {
    pub fn load(settings: Settings, state: &State) -> Result<Self, ChannelError> {
        let refuse = |why: String| ChannelError::Settings {
            kind: "webhook".to_string(),
            why,
        };
        let decoder = Decoder::new(&settings).map_err(refuse)?;
        if settings.secret.is_empty() {
            return Ok(Webhook { receiver: None });
        }
        let store = match settings.image {
            Some(_) => Some(
                MediaStore::open(state).map_err(|error| ChannelError::State(error.to_string()))?,
            ),
            None => None,
        };
        Ok(Webhook {
            receiver: Some(Box::new(Posted {
                secret: settings.secret,
                decoder,
                store,
            })),
        })
    }
}

impl Channel for Webhook {
    fn receiver(&mut self) -> Option<Box<dyn Receive>> {
        self.receiver.take()
    }
}

/// One step of a path.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Step {
    Field(String),
    Index(usize),
    /// The element of `each` at hand.
    Current,
}

fn parse_path(path: &str) -> Result<Vec<Step>, String> {
    let mut steps = Vec::new();
    for part in path.split('.') {
        let (name, mut rest) = match part.find('[') {
            Some(at) => (&part[..at], &part[at..]),
            None => (part, ""),
        };
        if !name.is_empty() {
            steps.push(Step::Field(name.to_string()));
        } else if rest.is_empty() {
            return Err(format!("`{path}` has an empty step"));
        }
        while !rest.is_empty() {
            let close = rest
                .find(']')
                .filter(|_| rest.starts_with('['))
                .ok_or_else(|| format!("`{path}` has a bad index"))?;
            let index = &rest[1..close];
            steps.push(if index == "*" {
                Step::Current
            } else {
                Step::Index(
                    index
                        .parse()
                        .map_err(|_| format!("`{path}` has a bad index"))?,
                )
            });
            rest = &rest[close + 1..];
        }
    }
    Ok(steps)
}

fn walk<'a>(root: &'a Value, steps: &[Step], current: Option<usize>) -> Option<&'a Value> {
    steps.iter().try_fold(root, |value, step| match step {
        Step::Field(name) => value.get(name),
        Step::Index(index) => value.get(index),
        Step::Current => value.get(current?),
    })
}

/// One part of a body template.
#[derive(Debug, Clone)]
enum Part {
    Text(String),
    Field(String),
    /// Left out when a field in it is missing.
    Optional(Vec<Part>),
}

fn parse_template(template: &str) -> Result<Vec<Part>, String> {
    fn parse(
        chars: &mut std::iter::Peekable<std::str::Chars>,
        inside: bool,
    ) -> Result<Vec<Part>, String> {
        let mut parts = Vec::new();
        let mut text = String::new();
        while let Some(c) = chars.next() {
            match c {
                '{' => {
                    let name: String = chars.by_ref().take_while(|&c| c != '}').collect();
                    if name.is_empty() {
                        return Err("the body has an empty or unclosed `{}`".to_string());
                    }
                    parts.push(Part::Text(std::mem::take(&mut text)));
                    parts.push(Part::Field(name));
                }
                '[' if !inside => {
                    parts.push(Part::Text(std::mem::take(&mut text)));
                    parts.push(Part::Optional(parse(chars, true)?));
                }
                '[' => return Err("the body nests `[...]`".to_string()),
                ']' if inside => {
                    parts.push(Part::Text(text));
                    return Ok(parts);
                }
                ']' => return Err("the body has a `]` with no `[`".to_string()),
                c => text.push(c),
            }
        }
        if inside {
            return Err("the body has a `[` with no `]`".to_string());
        }
        parts.push(Part::Text(text));
        Ok(parts)
    }
    parse(&mut template.chars().peekable(), false)
}

fn fields(parts: &[Part]) -> Vec<&str> {
    parts
        .iter()
        .flat_map(|part| match part {
            Part::Field(name) => vec![name.as_str()],
            Part::Optional(inner) => fields(inner),
            Part::Text(_) => Vec::new(),
        })
        .collect()
}

/// The parsed settings: everything that can be wrong with them is found
/// when the channel loads.
struct Decoder {
    each: Option<Vec<Step>>,
    keep: Vec<(Keep, Vec<Vec<Step>>)>,
    key: Option<String>,
    body: Option<Vec<Part>>,
    image: Option<Vec<Step>>,
}

impl Decoder {
    fn new(settings: &Settings) -> Result<Decoder, String> {
        if !settings.secret.is_empty() && settings.secret.chars().count() < MIN_SECRET {
            return Err(format!(
                "the secret must be at least {MIN_SECRET} characters"
            ));
        }
        let each = settings.each.as_deref().map(parse_path).transpose()?;
        let current_ok = |steps: &[Step], path: &str| {
            if each.is_none() && steps.contains(&Step::Current) {
                Err(format!("`{path}` uses `[*]` but `each` is not set"))
            } else {
                Ok(())
            }
        };
        let mut keep = Vec::new();
        for field in &settings.keep {
            if keep
                .iter()
                .any(|(kept, _): &(Keep, _)| kept.name == field.name)
            {
                return Err(format!("`{}` is kept twice", field.name));
            }
            let mut paths = Vec::new();
            for path in field.path.all() {
                let steps = parse_path(path)?;
                current_ok(&steps, path)?;
                paths.push(steps);
            }
            if paths.is_empty() {
                return Err(format!("`{}` has no path", field.name));
            }
            keep.push((field.clone(), paths));
        }
        let known = |name: &str| keep.iter().any(|(field, _)| field.name == name);
        if let Some(key) = &settings.key
            && !known(key)
        {
            return Err(format!("the key `{key}` is not a kept field"));
        }
        let body = settings.body.as_deref().map(parse_template).transpose()?;
        if let Some(body) = &body
            && let Some(name) = fields(body).into_iter().find(|name| !known(name))
        {
            return Err(format!(
                "the body names `{name}`, which is not a kept field"
            ));
        }
        let image = match settings.image.as_deref() {
            Some(path) => {
                let steps = parse_path(path)?;
                current_ok(&steps, path)?;
                Some(steps)
            }
            None => None,
        };
        Ok(Decoder {
            each,
            keep,
            key: settings.key.clone(),
            body,
            image,
        })
    }

    /// The kept fields of one event, by name. A field that is missing is
    /// not in the map.
    fn kept(&self, payload: &Value, current: Option<usize>) -> BTreeMap<&str, String> {
        let mut kept = BTreeMap::new();
        for (field, paths) in &self.keep {
            let value = paths
                .iter()
                .filter_map(|steps| walk(payload, steps, current))
                .find_map(|value| show(value, field));
            if let Some(value) = value {
                kept.insert(field.name.as_str(), value);
            }
        }
        kept
    }

    fn body(&self, payload: &Value, kept: &BTreeMap<&str, String>) -> String {
        match &self.body {
            Some(parts) => fill(parts, kept, false)
                .unwrap_or_default()
                .trim()
                .to_string(),
            None if !self.keep.is_empty() => self
                .keep
                .iter()
                .filter_map(|(field, _)| {
                    let value = kept.get(field.name.as_str())?;
                    Some(format!("{}={value}", field.name))
                })
                .collect::<Vec<_>>()
                .join(" "),
            None => {
                let mut shown = payload.clone();
                shorten(&mut shown);
                let text = shown.to_string();
                match text.char_indices().nth(SHOWN) {
                    Some((at, _)) => format!("{}…", &text[..at]),
                    None => text,
                }
            }
        }
    }
}

/// A value as text, after the field's format and map. `None` when there is
/// nothing to show: null, an empty string or an empty array.
fn show(value: &Value, field: &Keep) -> Option<String> {
    let one = |value: &Value| -> Option<String> {
        let text = match (value, field.format) {
            (Value::Null, _) => return None,
            (Value::Number(n), Format::EpochMs) => llisp_core::timestamp(n.as_u64()? / 1000),
            (Value::Number(n), Format::EpochS) => llisp_core::timestamp(n.as_u64()?),
            (Value::String(s), _) => s.clone(),
            (Value::Array(_) | Value::Object(_), _) => return None,
            (other, _) => other.to_string(),
        };
        let text = field.map.get(&text).cloned().unwrap_or(text);
        (!text.is_empty()).then_some(text)
    };
    match value {
        Value::Array(items) => {
            let shown: Vec<String> = items.iter().filter_map(one).collect();
            (!shown.is_empty()).then(|| shown.join(", "))
        }
        other => one(other),
    }
}

/// A template filled in. A missing field reads `unknown`, except inside
/// `[...]`, where it leaves that part out (`None`).
fn fill(parts: &[Part], kept: &BTreeMap<&str, String>, optional: bool) -> Option<String> {
    let mut out = String::new();
    for part in parts {
        match part {
            Part::Text(text) => out.push_str(text),
            Part::Field(name) => match kept.get(name.as_str()) {
                Some(value) => out.push_str(value),
                None if optional => return None,
                None => out.push_str("unknown"),
            },
            Part::Optional(inner) => out.push_str(&fill(inner, kept, true).unwrap_or_default()),
        }
    }
    Some(out)
}

/// Leave long strings, such as inline images, out of a shown payload.
fn shorten(value: &mut Value) {
    match value {
        Value::String(text) if text.len() > LONG => *text = "…".to_string(),
        Value::Array(items) => items.iter_mut().for_each(shorten),
        Value::Object(fields) => fields.values_mut().for_each(shorten),
        _ => {}
    }
}

/// Lives on the API server's thread.
struct Posted {
    secret: String,
    decoder: Decoder,
    store: Option<MediaStore>,
}

impl Posted {
    /// The image at `path`, stored, or why there is none.
    fn image(
        &self,
        payload: &Value,
        steps: &[Step],
        current: Option<usize>,
    ) -> Result<Result<MediaHandle, String>, ChannelError> {
        let Some(text) = walk(payload, steps, current).and_then(Value::as_str) else {
            return Ok(Err("no image in the payload".to_string()));
        };
        let encoded = match text.strip_prefix("data:") {
            Some(rest) => match rest.split_once(',') {
                Some((meta, data)) if meta.ends_with(";base64") => data,
                _ => return Ok(Err("the image is not a base64 data URI".to_string())),
            },
            None => text,
        };
        let Some(bytes) = base64(encoded) else {
            return Ok(Err("the image is not base64".to_string()));
        };
        if !bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
            return Ok(Err("the image is not a JPEG".to_string()));
        }
        let Some(store) = &self.store else {
            return Ok(Err("no media store".to_string()));
        };
        llisp_caps::image::Images::new(store.clone())
            .take(&bytes)
            .map(Ok)
            .map_err(|error| ChannelError::State(error.to_string()))
    }
}

impl Receive for Posted {
    fn opens(&self, secret: &str) -> bool {
        // Compared in full, whatever the length, so timing says nothing.
        let (given, want) = (secret.as_bytes(), self.secret.as_bytes());
        let mut difference = given.len() ^ want.len();
        for (index, byte) in want.iter().enumerate() {
            difference |= usize::from(byte ^ given.get(index).copied().unwrap_or(0));
        }
        !want.is_empty() && difference == 0
    }

    fn receive(&self, bytes: &[u8]) -> Result<Vec<Signal>, ChannelError> {
        let payload: Value = serde_json::from_slice(bytes)
            .map_err(|error| ChannelError::Failed(format!("not JSON: {error}")))?;
        let digest = llisp_core::digest(bytes);

        // One event per element of `each`; an empty or missing array is
        // still one event, so nothing posted goes unrecorded.
        let count = match &self.decoder.each {
            Some(steps) => walk(&payload, steps, None)
                .and_then(Value::as_array)
                .map_or(0, Vec::len),
            None => 1,
        };
        let elements: Vec<Option<usize>> = match (&self.decoder.each, count) {
            (Some(_), 0) | (None, _) => vec![None],
            (Some(_), count) => (0..count).map(Some).collect(),
        };

        let mut signals = Vec::new();
        for (index, current) in elements.into_iter().enumerate() {
            let kept = self.decoder.kept(&payload, current);
            let key = self
                .decoder
                .key
                .as_deref()
                .and_then(|name| kept.get(name).cloned())
                // The same payload twice gives the same key.
                .unwrap_or_else(|| format!("{digest}-{index}"));
            let mut signal = Signal::new(key, self.decoder.body(&payload, &kept));
            if let Some(steps) = &self.decoder.image {
                match self.image(&payload, steps, current)? {
                    Ok(handle) => signal.attachments.push(handle),
                    Err(why) => signal.remarks.push(why),
                }
            }
            signals.push(signal);
        }
        Ok(signals)
    }
}

/// Standard or URL-safe base64, padding optional, whitespace ignored.
fn base64(text: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() * 3 / 4);
    let mut buffer = 0u32;
    let mut bits = 0;
    for byte in text.bytes() {
        let value = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' => break,
            b' ' | b'\n' | b'\r' | b'\t' => continue,
            _ => return None,
        };
        buffer = (buffer << 6) | u32::from(value);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buffer >> bits) as u8);
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    const SECRET: &str = "a-test-secret-of-some-length";
    /// A tiny blob that starts like a JPEG.
    const JPEG: &str = "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQ==";

    fn state(name: &str) -> State {
        let root =
            std::env::temp_dir().join(format!("llisp-webhook-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        State::open(root).unwrap()
    }

    fn receiver(name: &str, settings: Value) -> Box<dyn Receive> {
        let mut settings = settings;
        settings["secret"] = json!(SECRET);
        let settings: Settings = serde_json::from_value(settings).unwrap();
        Webhook::load(settings, &state(name))
            .unwrap()
            .receiver()
            .unwrap()
    }

    fn refused(settings: Value) -> String {
        let settings: Settings = serde_json::from_value(settings).unwrap();
        match Webhook::load(settings, &state("refused")) {
            Err(ChannelError::Settings { why, .. }) => why,
            other => panic!("loaded: {}", other.is_ok()),
        }
    }

    /// Settings for a made-up sender that posts several events at once.
    fn events_settings() -> Value {
        json!({
            "each": "batch.items",
            "keep": [
                { "name": "id", "path": "batch.items[*].id" },
                { "name": "where", "path": "batch.items[*].sensor", "map": { "S1": "porch" } },
                { "name": "what", "path": ["batch.items[*].labels", "batch.items[*].kind"] },
                { "name": "time", "path": "batch.items[*].at", "format": "epoch_ms" },
                { "name": "link", "path": "batch.link" }
            ],
            "key": "id",
            "body": "{what} on {where}[ at {time}].[ Link {link}.]",
            "image": "batch.picture"
        })
    }

    #[test]
    fn each_element_becomes_a_signal_with_its_fields_and_the_image() {
        let receiver = receiver("each", events_settings());
        let payload = json!({
            "batch": {
                "items": [
                    { "id": "e-1", "sensor": "S1", "labels": ["person"], "at": 1_795_920_343_756u64 },
                    { "id": "e-2", "sensor": "S9", "kind": "glass_break" }
                ],
                "picture": JPEG,
                "link": "https://192.0.2.1/e"
            }
        });
        let signals = receiver.receive(payload.to_string().as_bytes()).unwrap();
        assert_eq!(signals.len(), 2);
        assert_eq!(signals[0].key, "e-1");
        assert_eq!(
            signals[0].body,
            "person on porch at 2026-11-29 02:45Z. Link https://192.0.2.1/e."
        );
        assert_eq!(signals[0].attachments.len(), 1);
        // Unmapped value as it came; no time, so that part is left out.
        assert_eq!(
            signals[1].body,
            "glass_break on S9. Link https://192.0.2.1/e."
        );
    }

    #[test]
    fn a_payload_without_events_or_an_image_is_still_recorded_and_says_why() {
        let receiver = receiver("empty", events_settings());
        let payload =
            json!({ "batch": { "items": [], "picture": "data:image/png;base64,iVBORw0KGgo=" } });
        let bytes = payload.to_string();
        let signals = receiver.receive(bytes.as_bytes()).unwrap();
        assert_eq!(signals.len(), 1);
        // No key field: a key from the payload itself, the same for a repeat.
        assert_eq!(
            signals[0].key,
            receiver.receive(bytes.as_bytes()).unwrap()[0].key
        );
        assert!(signals[0].attachments.is_empty());
        assert_eq!(signals[0].remarks, ["the image is not a JPEG"]);

        // A field the body needs outside `[...]` reads `unknown`.
        assert_eq!(signals[0].body, "unknown on unknown.");
        let none = json!({ "batch": {} }).to_string();
        assert_eq!(
            receiver.receive(none.as_bytes()).unwrap()[0].remarks,
            ["no image in the payload"]
        );
    }

    #[test]
    fn without_a_body_the_fields_are_listed_and_without_fields_the_payload_shown() {
        let listed = receiver(
            "listed",
            json!({ "keep": [{ "name": "temp", "path": "reading.c" }, { "name": "room", "path": "room" }] }),
        );
        let payload = json!({ "reading": { "c": 21.5 }, "room": "cellar" }).to_string();
        assert_eq!(
            listed.receive(payload.as_bytes()).unwrap()[0].body,
            "temp=21.5 room=cellar"
        );

        let raw = receiver("raw", json!({}));
        let payload = json!({ "door": "open", "photo": "x".repeat(2000) }).to_string();
        assert_eq!(
            raw.receive(payload.as_bytes()).unwrap()[0].body,
            r#"{"door":"open","photo":"…"}"#
        );
        assert!(raw.receive(b"not json").is_err());
    }

    #[test]
    fn settings_that_cannot_work_are_refused_at_load() {
        assert!(refused(json!({ "secret": "short" })).contains("16"));
        assert!(refused(json!({ "keep": [{ "name": "a", "path": "x[*]" }] })).contains("each"));
        assert!(refused(json!({ "key": "a" })).contains("not a kept field"));
        assert!(refused(json!({ "body": "{a}" })).contains("not a kept field"));
        assert!(
            refused(json!({ "keep": [{ "name": "a", "path": "x" }], "body": "[{a}" }))
                .contains("no `]`")
        );
        assert!(
            refused(json!({ "keep": [{ "name": "a", "path": "x[y]" }] })).contains("bad index")
        );
        assert!(
            refused(
                json!({ "keep": [{ "name": "a", "path": "x" }, { "name": "a", "path": "y" }] })
            )
            .contains("twice")
        );
    }

    #[test]
    fn only_the_secret_opens_it_and_no_secret_means_no_receiver() {
        let receiver = receiver("secret", json!({}));
        assert!(receiver.opens(SECRET));
        assert!(!receiver.opens("a-test-secret-of-some-lengtX"));
        assert!(!receiver.opens(""));
        let mut plain = Webhook::load(Settings::default(), &state("plain")).unwrap();
        assert!(plain.receiver().is_none());
    }
}
