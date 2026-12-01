//! The message queue. Questions, camera events and timer ticks all wait here
//! and the model takes one at a time.
//!
//! Order: questions before background messages, then newest first. Waiting
//! messages with the same key coalesce into one. Every change is written to
//! disk before the call returns, so a restart resumes the queue, and a
//! message that was interrupted restarts from its last completed turn.

use std::{
    fs, io,
    path::{Path, PathBuf},
};

use llisp_core::{Draft, Message, MessageId, Priority, now};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Entry {
    pub message: Message,
    pub priority: Priority,
    /// Turns that finished before the last checkpoint.
    pub completed_turns: u32,
    /// The model is handling it now.
    pub running: bool,
    /// Times the model has started on it. More than one means a retry.
    #[serde(default)]
    pub attempts: u32,
    /// How many of those attempts failed only because the engine was not
    /// there. They are not held against the message.
    #[serde(default)]
    pub outages: u32,
}

impl Entry {
    /// Attempts that count against the message: all but the ones lost to
    /// an engine outage.
    pub fn failures(&self) -> u32 {
        self.attempts.saturating_sub(self.outages)
    }

    /// The id of the run handling this message. A retry is a run of its
    /// own, so its records never mix with the attempt it replaces.
    pub fn run_id(&self) -> String {
        match self.attempts {
            0 | 1 => format!("r-{}", self.message.id),
            attempt => format!("r-{}-{attempt}", self.message.id),
        }
    }
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct Saved {
    next_id: u64,
    entries: Vec<Entry>,
}

#[derive(Debug)]
pub struct Queue {
    path: Option<PathBuf>,
    saved: Saved,
    interrupted: Vec<Entry>,
}

impl Queue {
    /// A queue that lives only as long as the process. For tests.
    pub fn in_memory() -> Queue {
        Queue {
            path: None,
            saved: Saved::default(),
            interrupted: Vec::new(),
        }
    }

    /// Open the queue at `path`, resuming whatever a previous run left.
    pub fn open(path: impl AsRef<Path>) -> io::Result<Queue> {
        let path = path.as_ref().to_path_buf();
        let mut saved: Saved = match fs::read(&path) {
            Ok(bytes) => serde_json::from_slice(&bytes)?,
            Err(error) if error.kind() == io::ErrorKind::NotFound => Saved::default(),
            Err(error) => return Err(error),
        };
        // Nothing is running after a restart: interrupted messages wait
        // again, keeping the turns they completed.
        let mut interrupted = Vec::new();
        for entry in &mut saved.entries {
            if entry.running {
                interrupted.push(entry.clone());
                entry.running = false;
            }
        }
        let queue = Queue {
            path: Some(path),
            saved,
            interrupted,
        };
        // Written back at once, so a run is reported interrupted only once.
        if !queue.interrupted.is_empty() {
            queue.save()?;
        }
        Ok(queue)
    }

    /// Messages that were running when the previous process stopped. Their
    /// runs never ended, so the shell records that they were interrupted.
    pub fn interrupted(&mut self) -> Vec<Entry> {
        std::mem::take(&mut self.interrupted)
    }

    /// Queue a message and return its id at once.
    ///
    /// If a waiting message has the same coalesce key, the new one replaces
    /// its content and the existing id is returned.
    pub fn submit(&mut self, draft: Draft, priority: Priority) -> io::Result<MessageId> {
        let waiting = self.saved.entries.iter_mut().find(|entry| {
            !entry.running
                && draft.coalesce_key.is_some()
                && entry.message.draft.coalesce_key == draft.coalesce_key
        });
        let id = match waiting {
            Some(entry) => {
                entry.message.draft = draft;
                entry.message.received_at = now();
                entry.priority = priority;
                entry.message.id
            }
            None => {
                let id = MessageId(self.saved.next_id);
                self.saved.next_id += 1;
                self.saved.entries.push(Entry {
                    message: Message {
                        id,
                        received_at: now(),
                        draft,
                    },
                    priority,
                    completed_turns: 0,
                    running: false,
                    attempts: 0,
                    outages: 0,
                });
                id
            }
        };
        self.save()?;
        Ok(id)
    }

    /// Take the message the model should handle next and mark it running.
    pub fn take(&mut self) -> io::Result<Option<Entry>> {
        let next = self
            .saved
            .entries
            .iter_mut()
            .filter(|entry| !entry.running)
            .min_by_key(|entry| {
                (
                    entry.priority,
                    std::cmp::Reverse(entry.message.received_at),
                    std::cmp::Reverse(entry.message.id),
                )
            });
        let Some(entry) = next else { return Ok(None) };
        entry.running = true;
        entry.attempts += 1;
        let taken = entry.clone();
        // If the take cannot be saved it did not happen: otherwise the
        // message would stay marked running with nobody handling it.
        if let Err(error) = self.save() {
            if let Some(entry) = self.entry_mut(taken.message.id) {
                entry.running = false;
                entry.attempts -= 1;
            }
            return Err(error);
        }
        Ok(Some(taken))
    }

    /// Record that a running message finished another turn.
    pub fn checkpoint(&mut self, id: MessageId, completed_turns: u32) -> io::Result<()> {
        if let Some(entry) = self.entry_mut(id) {
            entry.completed_turns = completed_turns;
        }
        self.save()
    }

    /// Put a running message back to wait: so a question can go first, or
    /// because its run failed and it has to be tried again.
    pub fn pause(&mut self, id: MessageId) -> io::Result<()> {
        if let Some(entry) = self.entry_mut(id) {
            entry.running = false;
        }
        self.save()
    }

    /// Put a running message back to wait after an attempt that failed
    /// because the engine was unavailable. That attempt does not count.
    pub fn forgive(&mut self, id: MessageId) -> io::Result<()> {
        if let Some(entry) = self.entry_mut(id) {
            entry.running = false;
            entry.outages += 1;
        }
        self.save()
    }

    /// The message is handled. It leaves the queue.
    pub fn done(&mut self, id: MessageId) -> io::Result<()> {
        self.saved.entries.retain(|entry| entry.message.id != id);
        self.save()
    }

    /// Whether a waiting or running message was decoded from this payload.
    pub fn holds_payload(&self, payload: &str) -> bool {
        self.saved
            .entries
            .iter()
            .any(|entry| entry.message.draft.payload.as_deref() == Some(payload))
    }

    /// The payload a waiting or running message was decoded from.
    pub fn payload_of(&self, id: MessageId) -> Option<String> {
        self.saved
            .entries
            .iter()
            .find(|entry| entry.message.id == id)?
            .message
            .draft
            .payload
            .clone()
    }

    /// Whether a message is still waiting or running.
    pub fn contains(&self, id: MessageId) -> bool {
        self.saved
            .entries
            .iter()
            .any(|entry| entry.message.id == id)
    }

    /// Messages waiting or running.
    pub fn depth(&self) -> usize {
        self.saved.entries.len()
    }

    /// Whether a question is waiting, which is when a background run should
    /// yield between turns.
    pub fn question_waiting(&self) -> bool {
        self.saved
            .entries
            .iter()
            .any(|entry| !entry.running && entry.priority == Priority::Question)
    }

    fn entry_mut(&mut self, id: MessageId) -> Option<&mut Entry> {
        self.saved
            .entries
            .iter_mut()
            .find(|entry| entry.message.id == id)
    }

    fn save(&self) -> io::Result<()> {
        let Some(path) = &self.path else {
            return Ok(());
        };
        let temporary = path.with_extension("tmp");
        fs::write(&temporary, serde_json::to_vec_pretty(&self.saved)?)?;
        fs::rename(temporary, path)
    }
}

#[cfg(test)]
mod tests {
    use llisp_core::Trigger;

    use super::*;

    fn draft(body: &str, key: Option<&str>) -> Draft {
        Draft {
            trigger: Trigger::Ask,
            policy: "chat".to_string(),
            body: body.to_string(),
            attachments: Vec::new(),
            coalesce_key: key.map(str::to_string),
            payload: None,
        }
    }

    #[test]
    fn questions_go_first_then_newest() {
        let mut queue = Queue::in_memory();
        let old = queue
            .submit(draft("old event", None), Priority::Background)
            .unwrap();
        let new = queue
            .submit(draft("new event", None), Priority::Background)
            .unwrap();
        let question = queue
            .submit(draft("who is home?", None), Priority::Question)
            .unwrap();

        let order: Vec<MessageId> = std::iter::from_fn(|| queue.take().unwrap())
            .map(|entry| entry.message.id)
            .collect();
        assert_eq!(order, [question, new, old]);
    }

    #[test]
    fn waiting_messages_with_the_same_key_coalesce() {
        let mut queue = Queue::in_memory();
        let first = queue
            .submit(draft("motion", Some("front-door/e1")), Priority::Background)
            .unwrap();
        let second = queue
            .submit(
                draft("motion, person", Some("front-door/e1")),
                Priority::Background,
            )
            .unwrap();
        assert_eq!(first, second);
        assert_eq!(queue.depth(), 1);
        assert_eq!(
            queue.take().unwrap().unwrap().message.draft.body,
            "motion, person"
        );
    }

    #[test]
    fn a_restart_resumes_the_queue_from_the_last_completed_turn() {
        let path = std::env::temp_dir().join(format!("llisp-queue-{}.json", std::process::id()));
        let _ = fs::remove_file(&path);

        let mut queue = Queue::open(&path).unwrap();
        let id = queue
            .submit(draft("event", None), Priority::Background)
            .unwrap();
        queue.take().unwrap().unwrap();
        queue.checkpoint(id, 2).unwrap();
        drop(queue); // the shell dies mid-run

        let mut queue = Queue::open(&path).unwrap();
        assert_eq!(queue.interrupted()[0].run_id(), format!("r-{id}"));
        let resumed = queue.take().unwrap().unwrap();
        assert_eq!(resumed.message.id, id);
        assert_eq!(resumed.completed_turns, 2);
        assert_eq!(resumed.run_id(), format!("r-{id}-2"));

        queue.done(id).unwrap();
        assert_eq!(Queue::open(&path).unwrap().depth(), 0);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn an_attempt_lost_to_an_outage_is_not_held_against_the_message() {
        let mut queue = Queue::in_memory();
        let id = queue
            .submit(draft("event", None), Priority::Background)
            .unwrap();
        for _ in 0..5 {
            queue.take().unwrap().unwrap();
            queue.forgive(id).unwrap();
        }
        let entry = queue.take().unwrap().unwrap();
        // Six starts, five of them outages: one counts.
        assert_eq!((entry.attempts, entry.failures()), (6, 1));
        // Each start is still a run of its own.
        assert_eq!(entry.run_id(), format!("r-{id}-6"));
    }
}
