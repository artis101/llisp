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

/// What the model produced in one turn: an answer, one capability call, or
/// several calls at once. Several calls are independent pieces of work the
/// model asked for together, as when a question names more than one thing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Output {
    Text(String),
    Call(ToolCall),
    Calls(Vec<ToolCall>),
}

impl Output {
    /// Read a turn's answer text. Output that opens with `{` is a call only
    /// if it is nothing but calls, each a capability name and an object of
    /// arguments, one after another. Anything else, a cut-off call
    /// included, stays text for the shell to deal with.
    pub fn read(content: &str) -> Output {
        // Only the blanks the answer grammar itself keeps out of an
        // answer's start: a wider trim would let an answer that the grammar
        // took as text, for the other blank it opens with, be read as a call.
        let text = content.trim_matches([' ', '\t', '\n', '\r']);
        if !text.starts_with('{') {
            return Output::Text(text.to_string());
        }
        let mut calls = Vec::new();
        for call in serde_json::Deserializer::from_str(text).into_iter::<ToolCall>() {
            match call {
                Ok(call) if call.args.is_object() => calls.push(call),
                _ => return Output::Text(text.to_string()),
            }
        }
        match calls.len() {
            0 => Output::Text(text.to_string()),
            1 => Output::Call(calls.remove(0)),
            _ => Output::Calls(calls),
        }
    }

    /// The calls this output makes, none for an answer.
    pub fn calls(&self) -> &[ToolCall] {
        match self {
            Output::Text(_) => &[],
            Output::Call(call) => std::slice::from_ref(call),
            Output::Calls(calls) => calls,
        }
    }
}

/// A piece of a turn, handed to the caller as it is decoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Piece<'a> {
    /// The prompt is in: generation starts now.
    Prefilled,
    /// One token was generated, whatever it decoded to.
    Token,
    /// Reasoning text.
    Thinking(&'a str),
    /// Answer text, calls included.
    Text(&'a str),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Turn {
    pub output: Output,
    pub tokens_in: u32,
    pub tokens_out: u32,
    /// Input tokens that were already in the KV cache.
    pub tokens_cached: u32,
    /// Time spent on the prompt (images included), and on generation, when
    /// the engine measures them; zero otherwise.
    pub prompt_ms: u64,
    pub generate_ms: u64,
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

    /// Generate one turn. `on_piece` receives the turn as it is decoded.
    fn generate(
        &mut self,
        request: &GenerateRequest<'_>,
        on_piece: &mut dyn FnMut(Piece<'_>),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn several_calls_in_a_row_are_read_as_calls() {
        let one = r#"{"capability":"camera.snapshot","args":{"camera":"cabin-inside"}}"#;
        let two = r#"{"capability":"camera.snapshot","args":{"camera":"cabin-outside"}}"#;
        assert!(matches!(Output::read(one), Output::Call(_)));
        for joined in [
            format!("{one}\n{two}"),
            format!("{one}{two}"),
            format!("{one} \n {two}\n"),
        ] {
            let Output::Calls(calls) = Output::read(&joined) else {
                panic!("not calls: {joined}");
            };
            assert_eq!(calls.len(), 2);
            assert_eq!(calls[1].args["camera"], "cabin-outside");
        }
        // Anything else after the calls makes it all text.
        let mixed = format!("{one}\nand then some");
        assert_eq!(Output::read(&mixed), Output::Text(mixed.clone()));
        let cut = format!("{one}\n{{\"capability\":\"camera.snap");
        assert_eq!(Output::read(&cut), Output::Text(cut.clone()));
    }
}
