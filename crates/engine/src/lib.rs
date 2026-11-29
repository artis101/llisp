//! The engine interface. The shell reaches inference only through [`Engine`].
//!
//! Four operations are required. Everything that makes edge runs fast is an
//! optional operation: an engine that has one returns it from the matching
//! accessor, and for one that does not the shell takes the fallback listed in
//! [`Optional::fallback`]. The edge runtime implements all of them; a remote
//! llama-server has grammar decoding and, with a projector, image input.

mod grammar;
mod http;
mod mock;
mod optional;
mod remote;

use std::fmt;

use llisp_core::{MediaHandle, ToolCall};
use serde::{Deserialize, Serialize};

pub use grammar::Grammar;
pub use mock::MockEngine;
pub use optional::{
    Checkpoint, Fallback, GrammarDecoding, ImageInput, KvAppend, Optional, PauseResume,
    PrefixCache, Slots, VisualToken, VisualTokens,
};
pub use remote::RemoteEngine;

pub type Result<T> = std::result::Result<T, EngineError>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngineError {
    NotLoaded,
    NotImplemented(&'static str),
    Backend(String),
    /// The engine is not there to ask: it cannot be reached, it broke the
    /// connection, or it answered that it failed. The request may be fine,
    /// so trying it again later is the right thing to do.
    Unavailable(String),
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EngineError::NotLoaded => write!(f, "no model is loaded"),
            EngineError::NotImplemented(what) => write!(f, "not implemented yet: {what}"),
            EngineError::Backend(why) => write!(f, "engine failed: {why}"),
            EngineError::Unavailable(why) => write!(f, "engine unavailable: {why}"),
        }
    }
}

impl std::error::Error for EngineError {}

/// Answer to "describe": what is loaded and what it costs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Description {
    /// The engine's name, as policies refer to it in `engines`.
    pub engine: String,
    pub model: Option<String>,
    pub context_len: u32,
    pub slots: u32,
    pub memory_bytes: u64,
}

/// Which part of the one context a segment belongs to. The layout is always
/// warm prefix, then the open conversation, then the message being handled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    /// The system prompt and capability set, shared by every message.
    Prefix,
    /// Names what this message may call. Follows the prefix, so the prefix
    /// never changes between policies.
    Header,
    User,
    Model,
    /// A capability result.
    Result,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Segment {
    pub role: Role,
    pub text: String,
    #[serde(default)]
    pub media: Vec<MediaHandle>,
}

impl Segment {
    pub fn new(role: Role, text: impl Into<String>) -> Self {
        Segment {
            role,
            text: text.into(),
            media: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sampling {
    /// Zero is greedy, which is what model parity is checked with.
    pub temperature: f32,
    pub seed: u64,
}

impl Default for Sampling {
    fn default() -> Self {
        Sampling {
            temperature: 0.0,
            seed: 0,
        }
    }
}

/// One model turn. The shell passes the whole context every time; an engine
/// with a KV cache reuses the longest prefix it already holds, and an engine
/// without one resends it.
#[derive(Debug, Clone, Copy)]
pub struct GenerateRequest<'a> {
    pub context: &'a [Segment],
    pub sampling: Sampling,
    /// Stop rule: tokens the model may generate this turn.
    pub max_tokens: u32,
    /// Only honoured by engines with [`GrammarDecoding`].
    pub grammar: Option<&'a Grammar>,
}

/// What the model produced in one turn: an answer, or one capability call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Output {
    Text(String),
    Call(ToolCall),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Turn {
    pub output: Output,
    pub tokens_in: u32,
    pub tokens_out: u32,
    /// Input tokens that were already in the KV cache.
    pub tokens_cached: u32,
}

/// A model to load. Local engines read a GGUF file; a remote one takes the
/// name its endpoint knows the model by.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelRef {
    pub name: String,
    #[serde(default)]
    pub path: Option<std::path::PathBuf>,
    /// The vision projector (`mmproj`), when the model has one.
    #[serde(default)]
    pub projector: Option<std::path::PathBuf>,
}

pub trait Engine {
    // Required.

    fn describe(&self) -> Description;

    fn load(&mut self, model: &ModelRef) -> Result<()>;

    fn unload(&mut self) -> Result<()>;

    /// Tokenize, so the shell can count against budgets.
    fn tokenize(&self, text: &str) -> Result<Vec<u32>>;

    /// Generate one turn. `on_text` receives text as it is decoded.
    fn generate(
        &mut self,
        request: &GenerateRequest<'_>,
        on_text: &mut dyn FnMut(&str),
    ) -> Result<Turn>;

    // Optional. `None` means the shell takes `Optional::fallback`.

    fn image_input(&mut self) -> Option<&mut dyn ImageInput> {
        None
    }

    fn slots(&mut self) -> Option<&mut dyn Slots> {
        None
    }

    fn prefix_cache(&mut self) -> Option<&mut dyn PrefixCache> {
        None
    }

    fn grammar_decoding(&mut self) -> Option<&mut dyn GrammarDecoding> {
        None
    }

    fn kv_append(&mut self) -> Option<&mut dyn KvAppend> {
        None
    }

    fn pause_resume(&mut self) -> Option<&mut dyn PauseResume> {
        None
    }

    fn visual_tokens(&mut self) -> Option<&mut dyn VisualTokens> {
        None
    }

    /// Whether this engine has an optional operation.
    fn supports(&mut self, operation: Optional) -> bool {
        match operation {
            Optional::ImageInput => self.image_input().is_some(),
            Optional::Slots => self.slots().is_some(),
            Optional::PrefixCache => self.prefix_cache().is_some(),
            Optional::GrammarDecoding => self.grammar_decoding().is_some(),
            Optional::KvAppend => self.kv_append().is_some(),
            Optional::PauseResume => self.pause_resume().is_some(),
            Optional::VisualTokens => self.visual_tokens().is_some(),
        }
    }
}
