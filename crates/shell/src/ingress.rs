//! Ingress: every input becomes a message in the queue. This is the edge of
//! the system where the deterministic work lives, so no model turn is spent
//! on it: a signal is recorded before anything else, and a wake rule decides
//! whether the model hears about it at all.
//!
//! There are two ways in. The owner asks, or something arrives on a
//! channel. The shell treats every channel alike.
//!
//! [`Ingress`] is the part of the shell that other threads may hold. The
//! API server submits through it and reads answers from it while the model
//! is busy with a run, so submitting never waits on the model.

use std::{
    collections::BTreeMap,
    fs,
    io::{self, Write},
    path::PathBuf,
    sync::{Arc, Mutex, MutexGuard},
};

use llisp_audit::{AuditLog, Outcome};
use llisp_caps::{Area, AreaError};
use llisp_channels::Signal;
use llisp_core::{Draft, MessageId, Priority, Trigger, now};
use llisp_engine::Description;
use llisp_queue::Queue;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{Error, config::Wake};

const EVENT_LOG: &str = "events.jsonl";

/// What a message came to, fetched by its id.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Answer {
    pub run: String,
    #[serde(flatten)]
    pub outcome: Outcome,
    pub text: Option<String>,
}

/// Where a submitted message is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Status {
    /// In the queue, waiting or being handled.
    Queued,
    Done(Answer),
    /// No message has this id.
    Unknown,
}

/// How one channel's signals become messages.
#[derive(Debug, Clone)]
pub(crate) struct Route {
    pub policy: String,
    pub priority: Priority,
    pub wake: Wake,
}

/// What the run loop reports about itself, for `/health` and `/metrics`.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Vitals {
    /// The prefix is warm and the engine answers.
    pub ready: bool,
    pub started_at: u64,
    pub engine: Option<String>,
    pub model: Option<String>,
    pub context_len: u32,
    pub context_tokens: u32,
    pub context_segments: usize,
    pub messages_handled: u64,
    /// Generation speed of the latest turn.
    pub tokens_per_second: f64,
    pub last_error: Option<String>,
}

struct Answers {
    path: Option<PathBuf>,
    by_id: BTreeMap<MessageId, Answer>,
}

#[derive(Serialize, Deserialize)]
struct SavedAnswer {
    message: MessageId,
    #[serde(flatten)]
    answer: Answer,
}

struct Inner {
    ask: Route,
    channels: BTreeMap<String, Route>,
    queue: Mutex<Queue>,
    answers: Mutex<Answers>,
    vitals: Mutex<Vitals>,
    /// The event log, as ingress writes it and as wake rules read it.
    events: Area,
    events_seen: Area,
    audit: AuditLog,
}

#[derive(Clone)]
pub struct Ingress {
    inner: Arc<Inner>,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    // A panic elsewhere must not take the queue down with it.
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

impl Ingress {
    pub(crate) fn new(
        ask: Route,
        channels: BTreeMap<String, Route>,
        queue: Queue,
        audit: AuditLog,
        events: Area,
        events_seen: Area,
        answers_path: Option<PathBuf>,
    ) -> Result<Ingress, Error> {
        // Answers survive a restart: one line each, read back here.
        let mut by_id = BTreeMap::new();
        if let Some(path) = &answers_path {
            match fs::read_to_string(path) {
                Ok(saved) => {
                    for line in saved.lines() {
                        if let Ok(saved) = serde_json::from_str::<SavedAnswer>(line) {
                            by_id.insert(saved.message, saved.answer);
                        }
                    }
                }
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(error.into()),
            }
        }
        // An answer is recorded before its message leaves the queue. If the
        // shell stopped between the two, the message is finished here, so
        // it is not run a second time.
        let mut queue = queue;
        for id in by_id.keys() {
            if queue.contains(*id) {
                queue.done(*id)?;
            }
        }
        Ok(Ingress {
            inner: Arc::new(Inner {
                ask,
                channels,
                queue: Mutex::new(queue),
                answers: Mutex::new(Answers {
                    path: answers_path,
                    by_id,
                }),
                vitals: Mutex::new(Vitals {
                    started_at: now(),
                    ..Vitals::default()
                }),
                events,
                events_seen,
                audit,
            }),
        })
    }

    /// The owner asks something. Returns at once with an id.
    pub fn ask(&self, text: &str) -> Result<MessageId, Error> {
        let route = &self.inner.ask;
        let draft = Draft {
            trigger: Trigger::Ask,
            policy: route.policy.clone(),
            body: text.to_string(),
            attachments: Vec::new(),
            coalesce_key: None,
        };
        Ok(self.queue().submit(draft, route.priority)?)
    }

    /// Something arrived on a channel. The raw signal is written to the
    /// event log first; `None` means the channel's wake rule kept it from
    /// the model.
    pub fn arrive(&self, channel: &str, signal: Signal) -> Result<Option<MessageId>, Error> {
        let route = self
            .inner
            .channels
            .get(channel)
            .ok_or_else(|| Error::UnknownChannel(channel.to_string()))?;
        // One lock across the check and the write, so two copies of a
        // signal arriving together cannot both pass the wake rule.
        let mut queue = self.queue();
        let seen = route.wake == Wake::OncePerKey && self.seen(channel, &signal.key)?;
        let line = json!({
            "at": now(),
            "channel": channel,
            "key": signal.key,
            "body": signal.body,
        });
        self.inner
            .events
            .append_line(EVENT_LOG, &line.to_string())?;
        if seen {
            return Ok(None);
        }
        let draft = Draft {
            trigger: Trigger::Channel {
                name: channel.to_string(),
            },
            policy: route.policy.clone(),
            coalesce_key: Some(format!("{channel}/{}", signal.key)),
            body: signal.body,
            attachments: signal.attachments,
        };
        Ok(Some(queue.submit(draft, route.priority)?))
    }

    /// Whether a channel of this name exists.
    pub fn has_channel(&self, channel: &str) -> bool {
        self.inner.channels.contains_key(channel)
    }

    /// Where a message is, and its answer once it has one.
    pub fn status(&self, id: MessageId) -> Status {
        if let Some(answer) = lock(&self.inner.answers).by_id.get(&id) {
            return Status::Done(answer.clone());
        }
        if self.queue().contains(id) {
            Status::Queued
        } else {
            Status::Unknown
        }
    }

    /// The answer to a message, once its run has ended.
    pub fn answer(&self, id: MessageId) -> Option<Answer> {
        lock(&self.inner.answers).by_id.get(&id).cloned()
    }

    pub fn audit(&self) -> &AuditLog {
        &self.inner.audit
    }

    pub fn queue_depth(&self) -> usize {
        self.queue().depth()
    }

    pub fn vitals(&self) -> Vitals {
        lock(&self.inner.vitals).clone()
    }

    pub(crate) fn queue(&self) -> MutexGuard<'_, Queue> {
        lock(&self.inner.queue)
    }

    pub(crate) fn update_vitals(&self, update: impl FnOnce(&mut Vitals)) {
        update(&mut lock(&self.inner.vitals));
    }

    pub(crate) fn describe(&self, description: &Description) {
        self.update_vitals(|vitals| {
            vitals.engine = Some(description.engine.clone());
            vitals.model = description.model.clone();
            vitals.context_len = description.context_len;
        });
    }

    /// Record a message's answer, durably when the shell has a state file.
    pub(crate) fn record(&self, id: MessageId, answer: Answer) -> Result<(), Error> {
        let mut answers = lock(&self.inner.answers);
        if let Some(path) = &answers.path {
            let mut line = serde_json::to_string(&SavedAnswer {
                message: id,
                answer: answer.clone(),
            })?;
            line.push('\n');
            fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)?
                .write_all(line.as_bytes())?;
        }
        answers.by_id.insert(id, answer);
        Ok(())
    }

    fn seen(&self, channel: &str, key: &str) -> Result<bool, Error> {
        let log = match self.inner.events_seen.read(EVENT_LOG) {
            Ok(log) => log,
            Err(AreaError::Io(error)) if error.kind() == io::ErrorKind::NotFound => {
                return Ok(false);
            }
            Err(error) => return Err(error.into()),
        };
        Ok(log
            .lines()
            .filter_map(|line| serde_json::from_str::<Value>(line).ok())
            .any(|event| event["channel"] == channel && event["key"] == key))
    }
}
