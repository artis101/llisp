//! The events plugin: the model reads the shell's event log, everything
//! that arrived on any channel, and looks at an event's picture.
//!
//! Read-only by construction: both capabilities hold an area granted from
//! `read:events`. The log is what ingress wrote before the model heard of
//! anything, so it holds events no run ever saw.

use llisp_caps::{Area, AreaError, CapError, CapResult, Capability, State};
use llisp_core::{CapId, CapabilitySpec, CostHint, Effect, MediaHandle, MediaKind};
use serde_json::{Value, json};

use crate::PluginError;

const FILE: &str = "events.jsonl";
const DEFAULT_LAST: u64 = 10;
const MAX_LAST: u64 = 50;

pub fn effect() -> Effect {
    Effect::Read("events".to_string())
}

pub fn load(state: &State) -> Result<Vec<Box<dyn Capability>>, PluginError> {
    let grant = || {
        state
            .grant(&effect())?
            .ok_or_else(|| AreaError::BadName(effect().to_string()))
    };
    Ok(vec![
        Box::new(EventsList::new(grant()?)),
        Box::new(EventsView::new(grant()?)),
    ])
}

/// The log's events, newest first.
fn read(events: &Area) -> Result<Vec<Value>, CapError> {
    let text = match events.read(FILE) {
        Ok(text) => text,
        // Nothing has arrived yet.
        Err(AreaError::Io(error)) if error.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(error) => return Err(CapError::Failed(error.to_string())),
    };
    Ok(text
        .lines()
        .rev()
        .filter_map(|line| serde_json::from_str(line).ok())
        .collect())
}

fn has_picture(event: &Value) -> bool {
    event["media"]
        .as_array()
        .is_some_and(|media| !media.is_empty())
}

/// `events.list`: the latest events, newest first, optionally only those
/// whose text holds a word or that came on one channel.
pub struct EventsList {
    spec: CapabilitySpec,
    events: Area,
}

impl EventsList {
    pub fn new(events: Area) -> Self {
        EventsList {
            spec: CapabilitySpec {
                id: CapId::new("events.list", 1),
                summary: format!(
                    "List what arrived on the channels, such as camera events, newest first. \
                     `text` keeps events whose text contains it, `channel` keeps one channel, \
                     `last` is how many: {DEFAULT_LAST} if absent, at most {MAX_LAST}."
                ),
                args: json!({
                    "type": "object",
                    "properties": {
                        "text": { "type": "string" },
                        "channel": { "type": "string" },
                        "last": { "type": "integer" },
                    },
                }),
                result: json!({
                    "type": "object",
                    "properties": { "events": { "type": "array" } },
                }),
                effects: vec![effect()],
                cost: CostHint {
                    latency_ms: 1,
                    image_tokens: 0,
                },
            },
            events,
        }
    }
}

impl Capability for EventsList {
    fn spec(&self) -> &CapabilitySpec {
        &self.spec
    }

    fn call(&mut self, args: &Value) -> Result<CapResult, CapError> {
        let last = match &args["last"] {
            Value::Null => DEFAULT_LAST,
            given => match given.as_u64() {
                Some(last) if (1..=MAX_LAST).contains(&last) => last,
                _ => {
                    return Err(CapError::Invalid(format!(
                        "`last` is a whole number from 1 to {MAX_LAST}"
                    )));
                }
            },
        };
        let text = args["text"].as_str().map(str::to_lowercase);
        let channel = args["channel"].as_str();
        let events: Vec<Value> = read(&self.events)?
            .into_iter()
            .filter(|event| channel.is_none_or(|name| event["channel"] == name))
            .filter(|event| {
                text.as_deref().is_none_or(|text| {
                    let body = event["body"].as_str().unwrap_or_default().to_lowercase();
                    let key = event["key"].as_str().unwrap_or_default().to_lowercase();
                    body.contains(text) || key.contains(text)
                })
            })
            .take(last as usize)
            .map(|event| {
                json!({
                    "arrived": llisp_core::timestamp(event["at"].as_u64().unwrap_or(0)),
                    "channel": event["channel"],
                    "key": event["key"],
                    "text": event["body"],
                    "picture": has_picture(&event),
                })
            })
            .collect();
        Ok(CapResult::value(json!({ "events": events })))
    }
}

/// `events.view`: one event and its picture, by key.
pub struct EventsView {
    spec: CapabilitySpec,
    events: Area,
}

impl EventsView {
    pub fn new(events: Area) -> Self {
        EventsView {
            spec: CapabilitySpec {
                id: CapId::new("events.view", 1),
                summary: "Look at one event's picture, by the key `events.list` gave.".to_string(),
                args: json!({
                    "type": "object",
                    "properties": { "key": { "type": "string" } },
                    "required": ["key"],
                }),
                result: json!({
                    "type": "object",
                    "properties": {
                        "key": { "type": "string" },
                        "text": { "type": "string" },
                    },
                }),
                effects: vec![effect()],
                cost: CostHint {
                    latency_ms: 1,
                    image_tokens: 1024,
                },
            },
            events,
        }
    }
}

impl Capability for EventsView {
    fn spec(&self) -> &CapabilitySpec {
        &self.spec
    }

    fn call(&mut self, args: &Value) -> Result<CapResult, CapError> {
        let key = args["key"].as_str().unwrap_or_default().trim();
        if key.is_empty() {
            return Err(CapError::Invalid("`key` names an event".to_string()));
        }
        let event = read(&self.events)?
            .into_iter()
            .find(|event| event["key"] == key)
            .ok_or_else(|| CapError::Invalid(format!("no event has the key `{key}`")))?;
        let media = event["media"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|id| id.as_str())
            // Ids come from the log ingress wrote; anything else is skipped
            // rather than handed on.
            .filter(|id| {
                !id.is_empty() && id.len() <= 64 && id.bytes().all(|b| b.is_ascii_hexdigit())
            })
            .map(|id| MediaHandle {
                id: id.to_string(),
                kind: MediaKind::Image,
            })
            .collect();
        Ok(CapResult {
            value: json!({
                "key": key,
                "arrived": llisp_core::timestamp(event["at"].as_u64().unwrap_or(0)),
                "text": event["body"],
            }),
            media,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state(name: &str) -> State {
        let root = std::env::temp_dir().join(format!("llisp-events-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        State::open(&root).unwrap()
    }

    fn log(state: &State, lines: &[Value]) {
        let append = state
            .grant(&Effect::Append("events".to_string()))
            .unwrap()
            .unwrap();
        for line in lines {
            append.append_line(FILE, &line.to_string()).unwrap();
        }
    }

    fn capabilities(state: &State) -> (Box<dyn Capability>, Box<dyn Capability>) {
        let mut loaded = load(state).unwrap().into_iter();
        (loaded.next().unwrap(), loaded.next().unwrap())
    }

    #[test]
    fn nothing_arrived_is_an_empty_list() {
        let state = state("empty");
        let (mut list, _) = capabilities(&state);
        assert_eq!(
            list.call(&json!({})).unwrap().value,
            json!({ "events": [] })
        );
    }

    #[test]
    fn the_list_is_newest_first_and_filters_by_text_and_channel() {
        let state = state("list");
        log(
            &state,
            &[
                json!({ "at": 0, "channel": "alarms", "key": "e-1", "body": "person on porch" }),
                json!({ "at": 60, "channel": "backfill", "key": "tick", "body": "The timer fired." }),
                json!({ "at": 120, "channel": "alarms", "key": "e-2", "body": "animal on porch", "media": ["00ff"] }),
            ],
        );
        let (mut list, _) = capabilities(&state);
        let all = list.call(&json!({})).unwrap().value;
        let keys: Vec<_> = all["events"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| e["key"].clone())
            .collect();
        assert_eq!(keys, [json!("e-2"), json!("tick"), json!("e-1")]);
        assert_eq!(all["events"][0]["picture"], true);
        assert_eq!(all["events"][2]["arrived"], "1970-01-01 00:00Z");

        let persons = list.call(&json!({ "text": "PERSON" })).unwrap().value;
        assert_eq!(persons["events"].as_array().unwrap().len(), 1);
        let protect = list
            .call(&json!({ "channel": "alarms", "last": 1 }))
            .unwrap()
            .value;
        assert_eq!(protect["events"][0]["key"], "e-2");
        assert!(list.call(&json!({ "last": 0 })).is_err());
    }

    #[test]
    fn view_hands_on_the_picture_and_skips_a_forged_id() {
        let state = state("view");
        log(
            &state,
            &[
                json!({ "at": 0, "channel": "alarms", "key": "e-1", "body": "b", "media": ["00ff", "../x"] }),
            ],
        );
        let (_, mut view) = capabilities(&state);
        let result = view.call(&json!({ "key": "e-1" })).unwrap();
        assert_eq!(result.media.len(), 1);
        assert_eq!(result.media[0].id, "00ff");
        assert!(view.call(&json!({ "key": "nope" })).is_err());
        assert!(view.call(&json!({})).is_err());
    }
}
