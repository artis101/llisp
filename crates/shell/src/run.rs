//! The reactive model. A run is the handling of one message: the model
//! reads it, calls capabilities and answers. The shell builds no pipeline
//! around that. It only bounds the run with the message's policy and writes
//! down everything that happens.

use std::time::Instant;

use llisp_audit::{Event, Outcome, Status};
use llisp_caps::{CallError, CapError};
use llisp_core::{CapabilitySpec, Message, MessageId, Policy, Priority, Usage, digest, now};
use llisp_engine::{GenerateRequest, Grammar, Optional, Output, Role, Sampling, Segment};

use crate::{Answer, Error, Shell};

impl Shell {
    /// Handle the next message in the queue, if there is one.
    ///
    /// An error means the run did not end: the message is back in the queue
    /// and the next call tries it again, as a new run.
    pub fn step(&mut self) -> Result<Option<MessageId>, Error> {
        let Some(entry) = self.queue.take()? else {
            return Ok(None);
        };
        let run = entry.run_id();
        let message = entry.message;
        // Policies are checked at load, so this is a message queued under a
        // config that has since changed.
        let Some(policy) = self.policies.get(&message.draft.policy).cloned() else {
            self.queue.pause(message.id)?;
            return Err(Error::UnknownPolicy(message.draft.policy.clone()));
        };

        // A stale or overfull conversation ends before the next message
        // reads it. The cut goes back to the prefix; nothing is rebuilt.
        let tokens = self.context_tokens();
        let context_len = self.engine.describe().context_len;
        if self
            .context
            .conversation_is_over(now(), tokens, context_len)
        {
            self.context.end_conversation();
        }

        let mark = self.context.mark();
        let (outcome, answer) = match self.run(&run, &message, &policy) {
            Ok(ended) => ended,
            Err(error) => {
                // The run did not end. Nothing of it stays in the context,
                // and the message waits in the queue to be tried again.
                self.context.truncate(mark);
                self.queue.pause(message.id)?;
                return Err(error);
            }
        };
        match policy.priority {
            // A question's turns stay as the open conversation, so a
            // follow-up finds them already in the cache.
            Priority::Question => self.context.keep_as_conversation(now()),
            // A background message is cut off where it started.
            Priority::Background => self.context.truncate(mark),
        }
        self.queue.done(message.id)?;
        self.answers.insert(
            message.id,
            Answer {
                run,
                outcome,
                text: answer,
            },
        );
        Ok(Some(message.id))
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
            let record = |call| Event::Turn {
                turn: usage.turns,
                tokens_in: turn.tokens_in,
                tokens_out: turn.tokens_out,
                ms: turn_started.elapsed().as_millis() as u64,
                call,
            };

            let call = match turn.output {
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
            self.queue.checkpoint(message.id, usage.turns)?;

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

    /// Tokens in the context, or zero for an engine that cannot say yet.
    fn context_tokens(&self) -> u32 {
        self.context
            .segments()
            .iter()
            .filter_map(|segment| self.engine.tokenize(&segment.text).ok())
            .map(|tokens| tokens.len() as u32)
            .sum()
    }
}
