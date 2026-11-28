//! Ingress: every input becomes a message in the queue. This is the edge of
//! the system where the deterministic work lives, so no model turn is spent
//! on it: a signal is recorded before anything else, and a wake rule decides
//! whether the model hears about it at all.
//!
//! There are two ways in. The owner asks, or something arrives on a
//! channel. The shell treats every channel alike.

use llisp_caps::AreaError;
use llisp_channels::Signal;
use llisp_core::{Draft, MessageId, Trigger, now};
use serde_json::{Value, json};

use crate::{Error, Shell, config::Wake};

const EVENT_LOG: &str = "events.jsonl";

impl Shell {
    /// The owner asks something. Returns at once with an id.
    pub fn ask(&mut self, text: &str) -> Result<MessageId, Error> {
        let policy = &self.policies[&self.config.ask_policy];
        let draft = Draft {
            trigger: Trigger::Ask,
            policy: policy.id.clone(),
            body: text.to_string(),
            attachments: Vec::new(),
            coalesce_key: None,
        };
        Ok(self.queue.submit(draft, policy.priority)?)
    }

    /// Something arrived on a channel. The raw signal is written to the
    /// event log first; `None` means the channel's wake rule kept it from
    /// the model.
    pub fn arrive(&mut self, channel: &str, signal: Signal) -> Result<Option<MessageId>, Error> {
        let config = self
            .config
            .channel(channel)
            .cloned()
            .ok_or_else(|| Error::UnknownChannel(channel.to_string()))?;
        let seen = config.wake == Wake::OncePerKey && self.seen(channel, &signal.key)?;
        let line = json!({
            "at": now(),
            "channel": channel,
            "key": signal.key,
            "body": signal.body,
        });
        self.events.append_line(EVENT_LOG, &line.to_string())?;
        if seen {
            return Ok(None);
        }
        let policy = &self.policies[&config.policy];
        let draft = Draft {
            trigger: Trigger::Channel {
                name: channel.to_string(),
            },
            policy: policy.id.clone(),
            coalesce_key: Some(format!("{channel}/{}", signal.key)),
            body: signal.body,
            attachments: signal.attachments,
        };
        Ok(Some(self.queue.submit(draft, policy.priority)?))
    }

    /// Ask every channel what has arrived since the last call, and take it
    /// all in. Returns the messages that were queued.
    pub fn pump(&mut self) -> Result<Vec<MessageId>, Error> {
        let now = now();
        let mut arrived = Vec::new();
        for (name, channel) in &mut self.channels {
            let signals = channel
                .poll(now)
                .map_err(|error| Error::Channel(format!("`{name}`: {error}")))?;
            arrived.extend(signals.into_iter().map(|signal| (name.clone(), signal)));
        }
        let mut queued = Vec::new();
        for (name, signal) in arrived {
            queued.extend(self.arrive(&name, signal)?);
        }
        Ok(queued)
    }

    fn seen(&self, channel: &str, key: &str) -> Result<bool, Error> {
        let log = match self.events_seen.read(EVENT_LOG) {
            Ok(log) => log,
            Err(AreaError::Io(error)) if error.kind() == std::io::ErrorKind::NotFound => {
                return Ok(false);
            }
            Err(error) => return Err(error.into()),
        };
        Ok(log
            .lines()
            .filter_map(|line| serde_json::from_str::<Value>(line).ok())
            .any(|event| event["channel"] == channel && event["key"] == key))
    }
}
