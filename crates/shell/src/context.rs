//! The one context. Its layout never changes:
//!
//! ```text
//! [ warm prefix ][ open conversation ][ message being handled ]
//! ```
//!
//! Everything that leaves is cut from the end, so nothing before the cut is
//! ever rebuilt. On an engine with a KV cache each cut is a truncation.

use llisp_engine::Segment;

/// A conversation ends after this long without a question.
pub const CONVERSATION_IDLE_SECS: u64 = 600;

/// A conversation ends when the context is this full. Both numbers are
/// starting points for the evaluation suite to tune.
pub const CONVERSATION_FULL: f32 = 0.8;

#[derive(Debug, Clone)]
pub struct Context {
    segments: Vec<Segment>,
    prefix_len: usize,
    last_question_at: Option<u64>,
}

impl Context {
    pub fn new(prefix: Vec<Segment>) -> Self {
        Context {
            prefix_len: prefix.len(),
            segments: prefix,
            last_question_at: None,
        }
    }

    pub fn segments(&self) -> &[Segment] {
        &self.segments
    }

    pub fn prefix(&self) -> &[Segment] {
        &self.segments[..self.prefix_len]
    }

    /// Where the next message will start.
    pub fn mark(&self) -> usize {
        self.segments.len()
    }

    pub fn push(&mut self, segment: Segment) {
        self.segments.push(segment);
    }

    /// Cut a background message off the end. It never shows up in the
    /// conversation.
    pub fn truncate(&mut self, mark: usize) {
        self.segments.truncate(mark.max(self.prefix_len));
    }

    /// A question was handled: its turns stay, as the open conversation.
    pub fn keep_as_conversation(&mut self, now: u64) {
        self.last_question_at = Some(now);
    }

    /// Whether the open conversation should end before the next message.
    pub fn conversation_is_over(&self, now: u64, tokens: u32, context_len: u32) -> bool {
        let idle = self
            .last_question_at
            .is_some_and(|at| now.saturating_sub(at) >= CONVERSATION_IDLE_SECS);
        let full = context_len > 0 && tokens as f32 >= context_len as f32 * CONVERSATION_FULL;
        idle || full
    }

    /// End the conversation: back to the prefix, which stays warm.
    pub fn end_conversation(&mut self) {
        self.segments.truncate(self.prefix_len);
        self.last_question_at = None;
    }
}
