use std::fmt;

use serde::{Deserialize, Serialize};

use crate::MediaHandle;

/// Returned the moment a message is submitted. The answer comes later.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct MessageId(pub u64);

impl fmt::Display for MessageId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "m{:06}", self.0)
    }
}

/// Where a message came from. Everything ends up in the same queue.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Trigger {
    /// The owner asked something.
    Ask,
    /// Something arrived on a channel. The core knows the channel's name
    /// and nothing about what kind of source it is.
    Channel { name: String },
}

impl fmt::Display for Trigger {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Trigger::Ask => write!(f, "ask"),
            Trigger::Channel { name } => write!(f, "channel:{name}"),
        }
    }
}

/// Queue order: every question goes before any background message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Priority {
    Question,
    Background,
}

/// A message before the queue has stamped it with an id and a time.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Draft {
    pub trigger: Trigger,
    /// Id of the policy this message runs under.
    pub policy: String,
    pub body: String,
    /// Media that arrives with the message.
    #[serde(default)]
    pub attachments: Vec<MediaHandle>,
    /// Messages with the same key replace each other while they wait,
    /// such as a channel's name plus an event id.
    #[serde(default)]
    pub coalesce_key: Option<String>,
    /// The posted payload this message was decoded from, kept in the
    /// shell's state until the message is handled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub payload: Option<String>,
}

/// One input to the model. A run is the handling of one message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Message {
    pub id: MessageId,
    pub received_at: u64,
    #[serde(flatten)]
    pub draft: Draft,
}
