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

/// A time as the shell writes it for the model and in notes: UTC, to the
/// minute, `2026-11-28 20:14Z`.
///
/// The date is worked out by hand (days since the epoch to a civil date in
/// the proleptic Gregorian calendar) so the vocabulary crate needs no
/// calendar dependency.
pub fn timestamp(unix_secs: u64) -> String {
    let days = unix_secs / 86_400;
    let secs = unix_secs % 86_400;
    // Count from 0000-03-01, so a leap day is the last day of its year and
    // every 400-year era has the same 146,097 days.
    let z = days + 719_468;
    let era = z / 146_097;
    let day_of_era = z % 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    // Months counted from March: 0 is March, 11 is February.
    let march_month = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * march_month + 2) / 5 + 1;
    let month = if march_month < 10 {
        march_month + 3
    } else {
        march_month - 9
    };
    let year = year_of_era + era * 400 + u64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02} {:02}:{:02}Z",
        secs / 3_600,
        secs % 3_600 / 60
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_timestamp_is_utc_to_the_minute() {
        // Each pair was checked against `date -u -r <secs>`.
        for (secs, text) in [
            (0, "1970-01-01 00:00Z"),
            (951_782_400, "2000-02-29 00:00Z"),
            (1_582_934_400, "2020-02-29 00:00Z"),
            (1_583_020_799, "2020-02-29 23:59Z"),
            (1_583_020_800, "2020-03-01 00:00Z"),
            (1_709_210_096, "2024-02-29 12:34Z"),
            (1_785_369_600, "2026-07-30 00:00Z"),
            (4_102_444_799, "2099-12-31 23:59Z"),
        ] {
            assert_eq!(timestamp(secs), text);
        }
    }
}
