use std::{fmt, str::FromStr};

use serde::{Deserialize, Serialize};

/// What a capability may touch. The set is closed on purpose: a capability
/// that needs something not listed here cannot be declared, so it cannot run.
///
/// Written as `read:notes`, `net:192.0.2.10:7441`, `actuate:valve-1`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub enum Effect {
    /// Read from one of the shell's state areas.
    Read(String),
    /// Append to a state area. Existing content cannot change.
    Append(String),
    /// Create or replace content in a state area.
    Write(String),
    /// Open a connection to one host and port.
    Net { host: String, port: u16 },
    /// Use a device on this machine, such as `nvdec`.
    Device(String),
    /// Change the physical world. Separate from `Write` so a policy can
    /// require a person to confirm it.
    Actuate(String),
}

impl fmt::Display for Effect {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Effect::Read(area) => write!(f, "read:{area}"),
            Effect::Append(area) => write!(f, "append:{area}"),
            Effect::Write(area) => write!(f, "write:{area}"),
            Effect::Net { host, port } => write!(f, "net:{host}:{port}"),
            Effect::Device(name) => write!(f, "device:{name}"),
            Effect::Actuate(device) => write!(f, "actuate:{device}"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffectParseError(pub String);

impl fmt::Display for EffectParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "not an effect: `{}`", self.0)
    }
}

impl std::error::Error for EffectParseError {}

impl FromStr for Effect {
    type Err = EffectParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let bad = || EffectParseError(s.to_string());
        let (kind, rest) = s.split_once(':').ok_or_else(bad)?;
        if rest.is_empty() {
            return Err(bad());
        }
        Ok(match kind {
            "read" => Effect::Read(rest.to_string()),
            "append" => Effect::Append(rest.to_string()),
            "write" => Effect::Write(rest.to_string()),
            "device" => Effect::Device(rest.to_string()),
            "actuate" => Effect::Actuate(rest.to_string()),
            "net" => {
                let (host, port) = rest.rsplit_once(':').ok_or_else(bad)?;
                if host.is_empty() {
                    return Err(bad());
                }
                Effect::Net {
                    host: host.to_string(),
                    port: port.parse().map_err(|_| bad())?,
                }
            }
            _ => return Err(bad()),
        })
    }
}

impl TryFrom<String> for Effect {
    type Error = EffectParseError;

    fn try_from(s: String) -> Result<Self, Self::Error> {
        s.parse()
    }
}

impl From<Effect> for String {
    fn from(effect: Effect) -> String {
        effect.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_kind_round_trips() {
        for text in [
            "read:events",
            "append:notes",
            "write:media",
            "net:192.0.2.10:7441",
            "device:nvdec",
            "actuate:valve-1",
        ] {
            let effect: Effect = text.parse().unwrap();
            assert_eq!(effect.to_string(), text);
        }
    }

    #[test]
    fn nothing_outside_the_fixed_set_parses() {
        for text in ["exec:sh", "read:", "net:host", "net::80", "shell"] {
            assert!(text.parse::<Effect>().is_err(), "{text} parsed");
        }
    }
}
