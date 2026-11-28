use std::{fmt, str::FromStr};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::Effect;

/// A capability's name and version, written `camera.snapshot@1`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct CapId {
    pub name: String,
    pub version: u32,
}

impl CapId {
    pub fn new(name: &str, version: u32) -> Self {
        CapId {
            name: name.to_string(),
            version,
        }
    }
}

impl fmt::Display for CapId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}@{}", self.name, self.version)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdParseError(pub String);

impl fmt::Display for IdParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "not a capability id (want `name@version`): `{}`", self.0)
    }
}

impl std::error::Error for IdParseError {}

impl FromStr for CapId {
    type Err = IdParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let bad = || IdParseError(s.to_string());
        let (name, version) = s.split_once('@').ok_or_else(bad)?;
        if name.is_empty() {
            return Err(bad());
        }
        Ok(CapId {
            name: name.to_string(),
            version: version.parse().map_err(|_| bad())?,
        })
    }
}

impl TryFrom<String> for CapId {
    type Error = IdParseError;

    fn try_from(s: String) -> Result<Self, Self::Error> {
        s.parse()
    }
}

impl From<CapId> for String {
    fn from(id: CapId) -> String {
        id.to_string()
    }
}

/// What a result costs the run, so the shell can budget before calling.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CostHint {
    pub latency_ms: u32,
    pub image_tokens: u32,
}

/// Everything the shell and the model know about a capability.
///
/// The resources a capability holds (stream URLs, tokens, certificates) are
/// deliberately absent: they live inside the implementation and have no
/// route into this struct, so they have no route into the model's context.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CapabilitySpec {
    pub id: CapId,
    pub summary: String,
    /// JSON Schema for the arguments.
    pub args: Value,
    /// JSON Schema for the result.
    pub result: Value,
    pub effects: Vec<Effect>,
    #[serde(default)]
    pub cost: CostHint,
}

/// A capability call as the model writes it: a name and arguments.
/// The version comes from the message's policy, not from the model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    pub capability: String,
    pub args: Value,
}
