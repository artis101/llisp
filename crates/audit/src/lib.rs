//! The audit log. Every run leaves a set of records that answers "why did
//! it do that?" without guessing: one JSON object per line, append-only.
//! It is a read-only surface for the operator, never a way to drive the
//! shell.

use std::{
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
};

use llisp_core::{MessageId, ToolCall, now};
use serde::{Deserialize, Serialize};

/// Whether the run started from the saved prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Prefix {
    /// Restored from the engine's prefix cache.
    Hit,
    /// The engine has a prefix cache but held nothing under this key.
    Miss,
    /// The engine has no prefix cache; the prefix is prefilled every run.
    Prefilled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Ok,
    Refused,
    Invalid,
    Unavailable,
    Failed,
}

/// How a run ended.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum Outcome {
    Finished,
    HitLimit { limit: String },
    FailedCheck { why: String },
    Interrupted { why: String },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "record", rename_all = "snake_case")]
pub enum Event {
    RunStarted {
        message: MessageId,
        trigger: String,
        policy: String,
        policy_version: u32,
        prompt_hash: String,
        engine: String,
        prefix: Prefix,
    },
    Turn {
        turn: u32,
        tokens_in: u32,
        tokens_out: u32,
        /// Input tokens the engine already had cached.
        #[serde(default)]
        tokens_cached: u32,
        ms: u64,
        /// The capability call the model made this turn, with arguments.
        call: Option<ToolCall>,
        /// Calls the model made after the first in the same turn.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        more_calls: Vec<ToolCall>,
        /// The thread of the run this turn belongs to; 0 is the run itself.
        #[serde(default, skip_serializing_if = "is_zero")]
        thread: u32,
    },
    Result {
        turn: u32,
        #[serde(default, skip_serializing_if = "is_zero")]
        thread: u32,
        capability: String,
        status: Status,
        ms: u64,
        /// Digest of the result, or the reason when it was not `ok`.
        digest: String,
        /// Media in the result, by content hash.
        media: Vec<String>,
    },
    RunEnded {
        turns: u32,
        tool_calls: u32,
        #[serde(flatten)]
        outcome: Outcome,
    },
}

fn is_zero(n: &u32) -> bool {
    *n == 0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Record {
    pub run: String,
    pub at: u64,
    #[serde(flatten)]
    pub event: Event,
}

#[derive(Debug, Clone)]
pub struct AuditLog {
    path: PathBuf,
}

impl AuditLog {
    pub fn open(path: impl AsRef<Path>) -> io::Result<AuditLog> {
        let path = path.as_ref().to_path_buf();
        fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)?;
        Ok(AuditLog { path })
    }

    pub fn append(&self, run: &str, event: Event) -> io::Result<()> {
        let record = Record {
            run: run.to_string(),
            at: now(),
            event,
        };
        let mut line = serde_json::to_string(&record)?;
        line.push('\n');
        fs::OpenOptions::new()
            .append(true)
            .open(&self.path)?
            .write_all(line.as_bytes())
    }

    /// Every record, oldest first. Behind `GET /runs`. A line that cannot
    /// be read, such as one torn by a crash, is skipped: one bad line must
    /// not hide every other record.
    pub fn records(&self) -> io::Result<Vec<Record>> {
        Ok(fs::read_to_string(&self.path)?
            .lines()
            .filter_map(|line| serde_json::from_str(line).ok())
            .collect())
    }

    /// One run's records. Behind `GET /runs/<id>`.
    pub fn run(&self, run: &str) -> io::Result<Vec<Record>> {
        let mut records = self.records()?;
        records.retain(|record| record.run == run);
        Ok(records)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_round_trip_one_per_line() {
        let path = std::env::temp_dir().join(format!("llisp-audit-{}.jsonl", std::process::id()));
        let _ = fs::remove_file(&path);
        let log = AuditLog::open(&path).unwrap();
        log.append(
            "r1",
            Event::RunEnded {
                turns: 2,
                tool_calls: 1,
                outcome: Outcome::HitLimit {
                    limit: "turns".to_string(),
                },
            },
        )
        .unwrap();
        log.append(
            "r2",
            Event::RunEnded {
                turns: 1,
                tool_calls: 0,
                outcome: Outcome::Finished,
            },
        )
        .unwrap();

        assert_eq!(fs::read_to_string(&path).unwrap().lines().count(), 2);
        let run = log.run("r1").unwrap();
        assert_eq!(run.len(), 1);
        assert!(matches!(
            &run[0].event,
            Event::RunEnded { outcome: Outcome::HitLimit { limit }, .. } if limit == "turns"
        ));
        let _ = fs::remove_file(&path);
    }
}
