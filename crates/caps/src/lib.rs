//! The capability host. A capability is a typed function the shell exposes
//! to the model; this crate is where every call is checked against the
//! message's policy before it runs. It is the security boundary: a decoding
//! grammar may stop the model writing a bad call, but nothing here assumes
//! it did.

mod host;
pub mod image;
pub mod mcp;
mod media;
mod prompt;
mod schema;
mod state;

use std::fmt;

use llisp_core::{CapabilitySpec, MediaHandle};
use serde_json::Value;

pub use host::{CallError, Host, LoadError, Refusal};
pub use media::MediaStore;
pub use prompt::Prompt;
pub use state::{Area, AreaError, State};

/// What a capability hands back: a value for the model, and media by handle.
#[derive(Debug, Clone, PartialEq)]
pub struct CapResult {
    pub value: Value,
    pub media: Vec<MediaHandle>,
}

impl CapResult {
    pub fn value(value: Value) -> Self {
        CapResult {
            value,
            media: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CapError {
    /// The input was wrong. The model sees this message and can try again.
    Invalid(String),
    /// The capability cannot run right now, such as an unreachable host.
    Unavailable(String),
    /// It ran and failed.
    Failed(String),
}

impl fmt::Display for CapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CapError::Invalid(why) => write!(f, "invalid input: {why}"),
            CapError::Unavailable(why) => write!(f, "unavailable: {why}"),
            CapError::Failed(why) => write!(f, "failed: {why}"),
        }
    }
}

impl std::error::Error for CapError {}

/// A typed function with declared effects.
///
/// `call` takes arguments that already passed the spec's schema. There is no
/// way to pass a command, a script or a path: an implementation reaches the
/// world only through what it was constructed with, such as an [`Area`].
pub trait Capability {
    fn spec(&self) -> &CapabilitySpec;

    fn call(&mut self, args: &Value) -> Result<CapResult, CapError>;
}
