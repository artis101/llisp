use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::{CapId, Effect, Priority};

/// Hard bounds on one run. They apply to every run, chat included.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Limits {
    pub turns: u32,
    pub tool_calls: u32,
    pub images: u32,
    /// Tokens the model may generate in one turn.
    pub tokens: u32,
    pub seconds: u64,
}

impl Default for Limits {
    /// The defaults carried over from the fork's `agent.json`.
    fn default() -> Self {
        Limits {
            turns: 6,
            tool_calls: 5,
            images: 4,
            tokens: 1024,
            seconds: 300,
        }
    }
}

/// What one run has used so far, counted against its policy's limits.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Usage {
    pub turns: u32,
    pub tool_calls: u32,
    pub images: u32,
    pub seconds: u64,
    /// Calls that succeeded, by capability name, for the policy's
    /// `max_calls`.
    pub calls: BTreeMap<String, u32>,
}

impl Usage {
    /// The first limit this run has reached, if any.
    pub fn reached(&self, limits: &Limits) -> Option<&'static str> {
        if self.turns >= limits.turns {
            Some("turns")
        } else if self.seconds >= limits.seconds {
            Some("seconds")
        } else if self.images > limits.images {
            Some("images")
        } else {
            None
        }
    }
}

/// What a run may call and how far it may go. The worst a run can do is
/// bounded here, not by how well the model behaves.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Policy {
    pub id: String,
    pub version: u32,
    /// The only capabilities a run under this policy can reach.
    pub capabilities: Vec<CapId>,
    #[serde(default)]
    pub limits: Limits,
    pub priority: Priority,
    /// Effects a person must confirm before they happen.
    #[serde(default)]
    pub confirm: Vec<Effect>,
    /// Engines this policy may run on. Empty means any. Camera runs can be
    /// pinned to the local runtime so frames never leave the device.
    #[serde(default)]
    pub engines: Vec<String>,
    /// The policy cannot do its job without image input.
    #[serde(default)]
    pub needs_images: bool,
    /// Stop rule: the run ends when this capability succeeds.
    #[serde(default)]
    pub stop_after: Option<CapId>,
    /// How many times a run may call a capability, by name, such as one
    /// closer look per question. Only calls that succeed count.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub max_calls: BTreeMap<String, u32>,
}

impl Policy {
    /// The capability this policy grants under `name`, if any.
    pub fn grants(&self, name: &str) -> Option<&CapId> {
        self.capabilities.iter().find(|id| id.name == name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_limits_match_the_spec() {
        let limits = Limits::default();
        assert_eq!(
            (
                limits.turns,
                limits.tool_calls,
                limits.images,
                limits.tokens,
                limits.seconds
            ),
            (6, 5, 4, 1024, 300)
        );
    }
}
