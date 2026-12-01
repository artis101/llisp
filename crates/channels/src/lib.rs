//! Channels: the sources information arrives from.
//!
//! A channel can be anything: an endpoint something outside posts to, a
//! clock, a set of cameras, later a greenhouse's sensors. The shell does not
//! know which. It knows a channel by its name, gives it its own settings,
//! and gets two things back:
//!
//! - [`Signal`]s: what arrived. The shell records each one, applies the
//!   channel's wake rule and queues it as a message.
//! - capabilities: how the model looks into the channel when it wants more,
//!   such as taking a frame from a camera.
//!
//! Cameras are the main use today, and they are one channel among others.
//! None of this is the core.

pub mod camera;
pub mod webhook;

use std::fmt;

use llisp_caps::{Capability, MediaStore, State};
use llisp_core::MediaHandle;
use serde::Deserialize;
use serde_json::Value;

/// Something that arrived on a channel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Signal {
    /// Identifies what arrived, within its channel. Signals with the same
    /// key coalesce while they wait, and a wake rule can drop a repeat.
    pub key: String,
    pub body: String,
    /// Media that arrives with it, such as an event's thumbnail.
    pub attachments: Vec<MediaHandle>,
    /// What the channel wants on the record about it, such as why an image
    /// it expected is missing. Written to the event log, not to the model.
    pub remarks: Vec<String>,
}

impl Signal {
    pub fn new(key: impl Into<String>, body: impl Into<String>) -> Self {
        Signal {
            key: key.into(),
            body: body.into(),
            attachments: Vec::new(),
            remarks: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChannelError {
    /// No channel is of this kind.
    UnknownKind(String),
    /// The channel could not read its settings.
    Settings {
        kind: String,
        why: String,
    },
    /// The channel could not get the state area it needs.
    State(String),
    Failed(String),
}

impl fmt::Display for ChannelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ChannelError::UnknownKind(kind) => write!(f, "no channel of kind `{kind}`"),
            ChannelError::Settings { kind, why } => {
                write!(f, "channel kind `{kind}`: settings: {why}")
            }
            ChannelError::State(why) => write!(f, "state: {why}"),
            ChannelError::Failed(why) => write!(f, "channel failed: {why}"),
        }
    }
}

impl std::error::Error for ChannelError {}

pub trait Channel {
    /// Capabilities the model can use to look into this channel. Asked for
    /// once, at load.
    fn capabilities(&mut self) -> Vec<Box<dyn Capability>> {
        Vec::new()
    }

    /// What has arrived since the last poll. A channel that is only pushed
    /// to from outside has nothing to report here.
    fn poll(&mut self, _now: u64) -> Result<Vec<Signal>, ChannelError> {
        Ok(Vec::new())
    }

    /// What turns a payload posted from outside into signals, for a channel
    /// that is posted to in its own format. Asked for once, at load; the
    /// shell hands it to the API server.
    fn receiver(&mut self) -> Option<Box<dyn Receive>> {
        None
    }
}

/// Decodes what something outside posts to a channel, in that sender's own
/// format. It runs on the API server's thread, before the model hears of
/// anything, so it holds only what decoding needs.
pub trait Receive: Send + Sync {
    /// Whether the secret in the URL opens this channel. A channel without
    /// a secret cannot be posted to this way.
    fn opens(&self, _secret: &str) -> bool {
        false
    }

    fn receive(&self, payload: &[u8]) -> Result<Vec<Signal>, ChannelError>;
}

/// Every kind of channel that can be named in the shell's config.
pub const KINDS: [&str; 3] = ["webhook", "timer", "camera"];

/// Build one channel from its own settings, or `Null` when it has none.
/// A channel takes from `state` only the areas its capabilities declare.
pub fn load(kind: &str, settings: Value, state: &State) -> Result<Box<dyn Channel>, ChannelError> {
    match kind {
        "webhook" => Ok(Box::new(webhook::Webhook::load(
            parse(kind, settings)?,
            state,
        )?)),
        "timer" => Ok(Box::new(Timer::new(parse(kind, settings)?))),
        "camera" => {
            let settings: camera::Settings = parse(kind, settings)?;
            settings.check().map_err(|why| ChannelError::Settings {
                kind: kind.to_string(),
                why,
            })?;
            let store =
                MediaStore::open(state).map_err(|error| ChannelError::State(error.to_string()))?;
            Ok(Box::new(camera::Cameras::new(settings, store)))
        }
        _ => Err(ChannelError::UnknownKind(kind.to_string())),
    }
}

fn parse<T: for<'de> Deserialize<'de> + Default>(
    kind: &str,
    settings: Value,
) -> Result<T, ChannelError> {
    if settings.is_null() {
        return Ok(T::default());
    }
    serde_json::from_value(settings).map_err(|error| ChannelError::Settings {
        kind: kind.to_string(),
        why: error.to_string(),
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TimerSettings {
    pub every_secs: u64,
}

impl Default for TimerSettings {
    fn default() -> Self {
        TimerSettings { every_secs: 1800 }
    }
}

/// A clock. A tick arrives when it is first polled and then every
/// `every_secs`.
pub struct Timer {
    settings: TimerSettings,
    last: Option<u64>,
}

impl Timer {
    pub fn new(settings: TimerSettings) -> Self {
        Timer {
            settings,
            last: None,
        }
    }
}

impl Channel for Timer {
    fn poll(&mut self, now: u64) -> Result<Vec<Signal>, ChannelError> {
        let due = self
            .last
            .is_none_or(|last| now.saturating_sub(last) >= self.settings.every_secs);
        if !due {
            return Ok(Vec::new());
        }
        self.last = Some(now);
        // One key for every tick: ticks that pile up while the model is
        // busy coalesce into one message.
        Ok(vec![Signal::new("tick", "The timer fired.")])
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn state(name: &str) -> State {
        let root =
            std::env::temp_dir().join(format!("llisp-channels-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        State::open(root).unwrap()
    }

    #[test]
    fn a_timer_reports_a_tick_only_when_one_is_due() {
        let state = state("timer");
        let mut timer = load("timer", json!({ "every_secs": 1800 }), &state).unwrap();
        assert_eq!(timer.poll(1_000).unwrap().len(), 1);
        assert_eq!(timer.poll(1_010).unwrap().len(), 0);
        assert_eq!(timer.poll(2_800).unwrap().len(), 1);
    }

    #[test]
    fn an_unknown_kind_or_bad_settings_is_refused() {
        let state = state("kinds");
        assert!(matches!(
            load("greenhouse", Value::Null, &state),
            Err(ChannelError::UnknownKind(_))
        ));
        assert!(matches!(
            load("timer", json!({ "every": 5 }), &state),
            Err(ChannelError::Settings { .. })
        ));
        assert!(load("webhook", Value::Null, &state).is_ok());
    }
}
