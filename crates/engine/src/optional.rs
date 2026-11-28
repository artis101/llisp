//! The optional engine operations and what the shell does without each.

use llisp_core::MediaHandle;

use crate::{Result, Segment};

/// The optional operations, as a closed list the shell can iterate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Optional {
    ImageInput,
    Slots,
    PrefixCache,
    GrammarDecoding,
    KvAppend,
    PauseResume,
    VisualTokens,
}

/// What the shell does when an engine lacks an optional operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fallback {
    /// Policies that need images refuse to load for this engine.
    RefusePolicy,
    /// One context; chat waits for a background turn to end.
    OneContext,
    /// The prefix is prefilled again on every run.
    PrefillEveryRun,
    /// Schema check after decoding, one retry turn.
    CheckAfterDecoding,
    /// Results are resent as a message.
    ResendAsMessage,
    /// Chat waits for the run's turn to end.
    WaitForTurn,
    /// Whole images go through the native projector.
    NativeProjector,
}

impl Optional {
    pub const ALL: [Optional; 7] = [
        Optional::ImageInput,
        Optional::Slots,
        Optional::PrefixCache,
        Optional::GrammarDecoding,
        Optional::KvAppend,
        Optional::PauseResume,
        Optional::VisualTokens,
    ];

    pub fn fallback(self) -> Fallback {
        match self {
            Optional::ImageInput => Fallback::RefusePolicy,
            Optional::Slots => Fallback::OneContext,
            Optional::PrefixCache => Fallback::PrefillEveryRun,
            Optional::GrammarDecoding => Fallback::CheckAfterDecoding,
            Optional::KvAppend => Fallback::ResendAsMessage,
            Optional::PauseResume => Fallback::WaitForTurn,
            Optional::VisualTokens => Fallback::NativeProjector,
        }
    }
}

/// Whole images through the model's own projector.
pub trait ImageInput {
    /// How many tokens this image will take, for the policy's image budget.
    fn image_tokens(&self, image: &MediaHandle) -> Result<u32>;
}

/// Several contexts, each with its own KV cache. For devices with memory to
/// spare; the default is one context and a queue.
pub trait Slots {
    fn count(&self) -> u32;
}

/// Save the warm prefix once, restore it whenever the context is rebuilt.
pub trait PrefixCache {
    fn save(&mut self, key: &str, prefix: &[Segment]) -> Result<()>;

    /// `false` when nothing is saved under `key`.
    fn restore(&mut self, key: &str) -> Result<bool>;
}

/// The engine decodes under `GenerateRequest::grammar`, so a malformed call
/// cannot be produced. Not the security boundary: the capability host checks
/// every call whether or not a grammar shaped it.
pub trait GrammarDecoding {}

/// Append a capability result to the KV cache as tokens, with no round trip
/// through a chat template.
pub trait KvAppend {
    /// Returns the number of tokens appended.
    fn append(&mut self, result: &Segment) -> Result<u32>;
}

/// A point between turns the run can be resumed from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Checkpoint {
    pub tokens: u32,
}

/// Pause a run between turns so a question can go next, then resume it.
pub trait PauseResume {
    fn checkpoint(&mut self) -> Result<Checkpoint>;

    fn resume(&mut self, checkpoint: Checkpoint) -> Result<()>;
}

/// One visual token with an explicit (time, row, column) position, so a
/// full-resolution crop, its low-resolution surroundings and the next frame
/// share one coordinate space.
#[derive(Debug, Clone, PartialEq)]
pub struct VisualToken {
    /// Where the token came from, so encoder output is cacheable by source,
    /// frame and patch.
    pub source: MediaHandle,
    pub frame: u32,
    pub patch: u32,
    pub position: [f32; 3],
}

/// The owned multimodal path: the shell decides which pixels become tokens
/// and where they sit. Nothing uses it yet; it reserves the slot.
pub trait VisualTokens {
    fn push(&mut self, tokens: &[VisualToken]) -> Result<()>;
}
