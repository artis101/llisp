//! The reactive model. A run is the handling of one message: the model
//! reads it, calls capabilities and answers. The shell builds no pipeline
//! around that. It only bounds the run with the message's policy and writes
//! down everything that happens.

use std::time::Instant;

use llisp_audit::{Event, Outcome, Status};
use llisp_caps::{CallError, CapError};
use llisp_core::{CapabilitySpec, Message, MessageId, Policy, Priority, Usage, digest, now};
use llisp_engine::{
    EngineError, GenerateRequest, Grammar, Optional, Output, Role, Sampling, Segment,
};

use crate::{Answer, Error, Shell};

/// How many times a message is tried before the shell gives up on it, so
/// one that always fails cannot block the queue.
const MAX_ATTEMPTS: u32 = 3;

impl Shell {
    /// Warm the prefix: one short turn over it, so the engine has it cached
    /// before the first real message. The shell reports ready after this.
    pub fn warm(&mut self) -> Result<(), Error> {
        let mut context = self.context.prefix().to_vec();
        context.push(Segment::new(Role::User, "Reply with the word ready."));
        let request = GenerateRequest {
            context: &context,
            sampling: Sampling::default(),
            max_tokens: 64,
            grammar: None,
        };
        let turn = self.engine.generate(&request, &mut |_| {})?;
        self.context_tokens = 0;
        let description = self.engine.describe();
        self.ingress.describe(&description);
        self.ingress.update_vitals(|vitals| {
            vitals.ready = true;
            vitals.context_tokens = turn.tokens_in;
            vitals.last_error = None;
        });
        Ok(())
    }

    /// Handle the next message in the queue, if there is one.
    ///
    /// An error means the run did not end: the message is back in the queue
    /// and the next call tries it again, as a new run, up to
    /// [`MAX_ATTEMPTS`] times.
    pub fn step(&mut self) -> Result<Option<MessageId>, Error> {
        let Some(entry) = self.ingress.queue().take()? else {
            return Ok(None);
        };
        let run = entry.run_id();
        let failures = entry.failures();
        let message = entry.message;
        // Policies are checked at load, so this is a message queued under a
        // config that has since changed. Trying again cannot help.
        let Some(policy) = self.policies.get(&message.draft.policy).cloned() else {
            let why = format!("its policy `{}` no longer exists", message.draft.policy);
            return self.give_up(run, message.id, why);
        };
        if failures > MAX_ATTEMPTS {
            let why = format!("gave up after {MAX_ATTEMPTS} attempts");
            return self.give_up(run, message.id, why);
        }

        // A stale or overfull conversation ends before the next message
        // reads it. The cut goes back to the prefix; nothing is rebuilt.
        let tokens = self.context_tokens();
        let context_len = self.engine.describe().context_len;
        if self
            .context
            .conversation_is_over(now(), tokens, context_len)
        {
            self.context.end_conversation();
            self.context_tokens = 0;
        }

        let mark = self.context.mark();
        let tokens_at_mark = self.context_tokens;
        let (outcome, answer) = match self.run(&run, &message, &policy) {
            Ok(ended) => ended,
            Err(error) => {
                // The run did not end. Nothing of it stays in the context,
                // and the message waits in the queue to be tried again.
                self.context.truncate(mark);
                self.context_tokens = tokens_at_mark;
                // An outage is not the message's fault and is not counted
                // against it.
                if matches!(error, Error::Engine(EngineError::Unavailable(_))) {
                    self.ingress.queue().forgive(message.id)?;
                } else {
                    self.ingress.queue().pause(message.id)?;
                }
                let why = error.to_string();
                self.ingress
                    .update_vitals(|vitals| vitals.last_error = Some(why));
                return Err(error);
            }
        };
        match policy.priority {
            // A question's turns stay as the open conversation, so a
            // follow-up finds them already in the cache. Only an answered
            // one: a question with no reply would run into the next.
            Priority::Question if answer.is_some() => self.context.keep_as_conversation(now()),
            // Anything else is cut off where it started.
            _ => {
                self.context.truncate(mark);
                self.context_tokens = tokens_at_mark;
            }
        }
        self.finish(message.id, run, outcome, answer)?;
        let (tokens, segments) = (self.context_tokens, self.context.segments().len());
        self.ingress.update_vitals(|vitals| {
            vitals.messages_handled += 1;
            vitals.context_tokens = tokens;
            vitals.context_segments = segments;
            vitals.last_error = None;
        });
        Ok(Some(message.id))
    }

    /// Record a message's answer, then take it out of the queue. In that
    /// order, so a failure between the two leaves an answered message in the
    /// queue, which the next start clears, rather than a message with no
    /// answer and nothing left to retry.
    fn finish(
        &mut self,
        id: MessageId,
        run: String,
        outcome: Outcome,
        text: Option<String>,
    ) -> Result<(), Error> {
        self.ingress.record(id, Answer { run, outcome, text })?;
        self.ingress.queue().done(id)?;
        Ok(())
    }

    /// End a message that will not be run, on the record.
    fn give_up(
        &mut self,
        run: String,
        id: MessageId,
        why: String,
    ) -> Result<Option<MessageId>, Error> {
        let outcome = Outcome::Interrupted { why };
        let ended = self.audit.append(
            &run,
            Event::RunEnded {
                turns: 0,
                tool_calls: 0,
                outcome: outcome.clone(),
            },
        );
        if let Err(error) = ended {
            // Back to waiting, so the next step can try to end it again.
            self.ingress.queue().pause(id)?;
            return Err(error.into());
        }
        self.finish(id, run, outcome, None)?;
        Ok(Some(id))
    }

    /// Whether the engine answers right now. Used to wait out an outage
    /// instead of spending a message's attempts on it.
    pub fn engine_answers(&mut self) -> bool {
        let answers = self.engine.tokenize("ready").is_ok();
        self.ingress.update_vitals(|vitals| vitals.ready = answers);
        answers
    }

    /// One run, from the message joining the context to its last record.
    fn run(
        &mut self,
        run: &str,
        message: &Message,
        policy: &Policy,
    ) -> Result<(Outcome, Option<String>), Error> {
        // The message joins the context behind a header naming what it may
        // call. The header narrows the capability set; the prefix is the
        // same for every policy and stays warm.
        let granted: Vec<&CapabilitySpec> = policy
            .capabilities
            .iter()
            .filter_map(|id| self.host.spec(id))
            .collect();
        let names: Vec<&str> = granted.iter().map(|spec| spec.id.name.as_str()).collect();
        let grammar = self
            .engine
            .supports(Optional::GrammarDecoding)
            .then(|| Grammar::for_capabilities(&granted));
        self.context.push(Segment::new(
            Role::Header,
            format!("This message may call: {}.", names.join(", ")),
        ));
        self.context.push(Segment {
            role: Role::User,
            text: message.draft.body.clone(),
            media: message.draft.attachments.clone(),
        });

        self.audit.append(
            run,
            Event::RunStarted {
                message: message.id,
                trigger: message.draft.trigger.to_string(),
                policy: policy.id.clone(),
                policy_version: policy.version,
                prompt_hash: self.prompt.hash(),
                engine: self.engine.describe().engine,
                prefix: self.prefix,
            },
        )?;

        let started = Instant::now();
        let mut usage = Usage::default();
        let mut answer = None;
        let (outcome, failed) = loop {
            usage.seconds = started.elapsed().as_secs();
            if let Some(limit) = usage.reached(&policy.limits) {
                break (
                    Outcome::HitLimit {
                        limit: limit.to_string(),
                    },
                    None,
                );
            }

            let turn_started = Instant::now();
            let request = GenerateRequest {
                context: self.context.segments(),
                sampling: Sampling::default(),
                max_tokens: policy.limits.tokens,
                grammar: grammar.as_ref(),
            };
            let turn = match self.engine.generate(&request, &mut |_| {}) {
                Ok(turn) => turn,
                Err(error) => {
                    break (
                        Outcome::Interrupted {
                            why: error.to_string(),
                        },
                        Some(error),
                    );
                }
            };
            usage.turns += 1;
            // What the engine counted is the truth about the context's
            // size: it includes images, which the shell cannot count.
            self.context_tokens = turn.tokens_in + turn.tokens_out;
            let seconds = turn_started.elapsed().as_secs_f64();
            if seconds > 0.0 && turn.tokens_out > 0 {
                let speed = f64::from(turn.tokens_out) / seconds;
                self.ingress
                    .update_vitals(|vitals| vitals.tokens_per_second = speed);
            }
            let record = |call| Event::Turn {
                turn: usage.turns,
                tokens_in: turn.tokens_in,
                tokens_out: turn.tokens_out,
                tokens_cached: turn.tokens_cached,
                ms: turn_started.elapsed().as_millis() as u64,
                call,
            };

            let call = match turn.output {
                // An empty answer means the turn's tokens ran out, usually
                // while the model was still reasoning. That is a limit, not
                // an answer.
                Output::Text(text) if text.trim().is_empty() => {
                    self.audit.append(run, record(None))?;
                    break (
                        Outcome::HitLimit {
                            limit: "tokens".to_string(),
                        },
                        None,
                    );
                }
                Output::Text(text) => {
                    self.audit.append(run, record(None))?;
                    self.context.push(Segment::new(Role::Model, text.clone()));
                    answer = Some(text);
                    break (Outcome::Finished, None);
                }
                Output::Call(call) => call,
            };
            self.audit.append(run, record(Some(call.clone())))?;
            self.context
                .push(Segment::new(Role::Model, serde_json::to_string(&call)?));

            // The host decides. Whatever comes back, refusals included,
            // goes to the model as the result of its call.
            let call_started = Instant::now();
            let result = self.host.call(policy, &mut usage, &call);
            let (status, text, media, succeeded) = match result {
                Ok((id, result)) => (Status::Ok, result.value.to_string(), result.media, Some(id)),
                Err(error) => {
                    let status = match &error {
                        CallError::Refused(_) => Status::Refused,
                        CallError::Capability(CapError::Invalid(_)) => Status::Invalid,
                        CallError::Capability(CapError::Unavailable(_)) => Status::Unavailable,
                        CallError::Capability(CapError::Failed(_)) => Status::Failed,
                    };
                    (status, error.to_string(), Vec::new(), None)
                }
            };
            self.audit.append(
                run,
                Event::Result {
                    turn: usage.turns,
                    capability: call.capability.clone(),
                    status,
                    ms: call_started.elapsed().as_millis() as u64,
                    digest: if status == Status::Ok {
                        digest(text.as_bytes())
                    } else {
                        text.clone()
                    },
                    media: media.iter().map(|handle| handle.id.clone()).collect(),
                },
            )?;
            let result = Segment {
                role: Role::Result,
                text,
                media,
            };
            // With KV append the result's tokens go straight into the cache.
            // Without it, the result is resent as part of the next request.
            if let Some(kv) = self.engine.kv_append() {
                kv.append(&result)?;
            }
            self.context.push(result);
            self.ingress.queue().checkpoint(message.id, usage.turns)?;

            // Stop rule: the goal capability succeeded, so no turn is spent
            // on the model saying so.
            if succeeded.is_some() && succeeded == policy.stop_after {
                break (Outcome::Finished, None);
            }
        };

        self.audit.append(
            run,
            Event::RunEnded {
                turns: usage.turns,
                tool_calls: usage.tool_calls,
                outcome: outcome.clone(),
            },
        )?;
        match failed {
            Some(error) => Err(error.into()),
            None => Ok((outcome, answer)),
        }
    }

    /// Tokens in the context: what the engine last counted when it has
    /// run a turn, otherwise a count of the text alone.
    fn context_tokens(&self) -> u32 {
        if self.context_tokens > 0 {
            return self.context_tokens;
        }
        self.context
            .segments()
            .iter()
            .filter_map(|segment| self.engine.tokenize(&segment.text).ok())
            .map(|tokens| tokens.len() as u32)
            .sum()
    }
}
