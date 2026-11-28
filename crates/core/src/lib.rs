//! The shell's vocabulary. Every other crate speaks these types and nothing
//! here does any work: a message arrives, a policy bounds its run, and a
//! capability is a typed function with its effects declared up front.

mod capability;
mod effect;
mod media;
mod message;
mod policy;

pub use capability::{CapId, CapabilitySpec, CostHint, IdParseError, ToolCall};
pub use effect::{Effect, EffectParseError};
pub use media::{MediaHandle, MediaKind};
pub use message::{Draft, Message, MessageId, Priority, Trigger};
pub use policy::{Limits, Policy, Usage};

/// Short content digest for audit records (FNV-1a, 64 bit).
///
/// A placeholder with the right shape: stable across runs and cheap. Media
/// that is addressed by content hash needs a cryptographic hash instead.
pub fn digest(bytes: &[u8]) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

/// Seconds since the Unix epoch.
pub fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}
