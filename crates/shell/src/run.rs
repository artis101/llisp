//! The reactive model. A run is the handling of one message: the model
//! reads it, calls capabilities and answers. The shell builds no pipeline
//! around that. It only bounds the run with the message's policy and writes
//! down everything that happens.

use std::time::{Duration, Instant};

use llisp_audit::{Event, Outcome, Status};
use llisp_caps::{CallError, CapError};
use llisp_core::{
    CapId, CapabilitySpec, Message, MessageId, Policy, Priority, ToolCall, Usage, digest, now,
};
use llisp_engine::{
    EngineError, GenerateRequest, Grammar, Optional, Output, Piece, Role, Sampling, Segment, Turn,
};
use serde_json::{Value, json};

use crate::{Answer, Error, Ingress, Shell, ThreadAnswer, TurnStats};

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
        // The owner cleared the conversation. Back to the prefix, which
        // stays warm.
        if self.ingress.take_clear() {
            self.context.end_conversation();
            self.context_tokens = 0;
            let segments = self.context.segments().len();
            self.ingress.update_vitals(|vitals| {
                vitals.context_tokens = 0;
                vitals.context_segments = segments;
            });
        }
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
        let ending = match self.run(&run, &message, &policy) {
            Ok(ending) => ending,
            Err(error) => {
                // The page starts over with the next attempt.
                self.ingress.emit(
                    message.id,
                    json!({ "kind": "restart", "why": error.to_string() }),
                );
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
        // Every message is a conversation of its own: its turns are cut off
        // when it ends, back to the prefix, which stays warm. A follow-up
        // question starts fresh, with the whole context to think, look and
        // answer in; what should be remembered goes in the notes.
        self.context.end_conversation();
        self.context_tokens = tokens_at_mark;
        self.finish(
            message.id,
            run,
            ending.outcome,
            ending.answer,
            ending.threads,
            ending.summary,
        )?;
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
        threads: Vec<ThreadAnswer>,
        summary: Option<String>,
    ) -> Result<(), Error> {
        let event = json!({ "kind": "done", "outcome": outcome, "text": text });
        let outcome_finished = outcome == Outcome::Finished;
        self.ingress.record(
            id,
            Answer {
                run,
                outcome,
                text,
                threads,
                summary,
            },
        )?;
        let payload = self.ingress.queue().payload_of(id);
        let finished = outcome_finished;
        self.ingress.queue().done(id)?;
        // Handled: the payload it came from is no longer needed, unless
        // another message made from it still waits. A run that did not
        // finish keeps it, for a look at what went wrong.
        if let (Some(payload), true) = (payload, finished) {
            self.ingress.release_payload(&payload)?;
        }
        self.ingress.emit(id, event);
        self.ingress.close(id);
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
        self.finish(id, run, outcome, None, Vec::new(), None)?;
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
    ) -> Result<Ending, Error> {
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
        self.ingress.emit(
            message.id,
            json!({ "kind": "start", "run": run, "policy": policy.id }),
        );

        let mut state = RunState {
            id: run.to_string(),
            message: message.id,
            policy: policy.clone(),
            grammar,
            usage: Usage::default(),
            started: Instant::now(),
            turns: 0,
            threads: 0,
            owners: Vec::new(),
        };
        // Only a question is taken apart: a background message has one
        // job, and its calls run one after another.
        let may_fork = policy.priority == Priority::Question;
        let ending = self.converse(&mut state, 0, may_fork)?;

        self.audit.append(
            run,
            Event::RunEnded {
                turns: state.turns,
                tool_calls: state.usage.tool_calls,
                outcome: ending.outcome.clone(),
            },
        )?;
        match ending.failed {
            Some(error) => Err(error.into()),
            None => Ok(ending),
        }
    }

    /// Turns until an answer, a limit or a failure: the run itself as
    /// thread 0, or one of its threads.
    fn converse(
        &mut self,
        state: &mut RunState,
        thread: u32,
        may_fork: bool,
    ) -> Result<Ending, Error> {
        loop {
            state.usage.seconds = state.started.elapsed().as_secs();
            if let Some(limit) = state.usage.reached(&state.policy.limits) {
                return self.last_word(state, thread, limit.to_string());
            }

            let turn_started = Instant::now();
            let turn = match self.turn(state, thread) {
                Ok(turn) => turn,
                Err(error) => {
                    return Ok(Ending {
                        failed: Some(error.clone()),
                        ..Ending::new(Outcome::Interrupted {
                            why: error.to_string(),
                        })
                    });
                }
            };
            state.usage.turns += 1;
            state.turns += 1;
            let calls = turn.output.calls();
            self.audit.append(
                &state.id,
                Event::Turn {
                    turn: state.turns,
                    tokens_in: turn.tokens_in,
                    tokens_out: turn.tokens_out,
                    tokens_cached: turn.tokens_cached,
                    ms: turn_started.elapsed().as_millis() as u64,
                    call: calls.first().cloned(),
                    more_calls: calls.iter().skip(1).cloned().collect(),
                    thread,
                },
            )?;

            let calls = match turn.output {
                // An empty answer means the turn's tokens ran out, usually
                // while the model was still reasoning. That is a limit, not
                // an answer.
                Output::Text(text) if text.trim().is_empty() => {
                    return self.last_word(state, thread, "tokens".to_string());
                }
                Output::Text(text) => {
                    self.context.push(Segment::new(Role::Model, text.clone()));
                    self.ingress.emit(
                        state.message,
                        json!({ "kind": "answer", "thread": thread, "text": text }),
                    );
                    return Ok(Ending {
                        answer: Some(text),
                        ..Ending::new(Outcome::Finished)
                    });
                }
                Output::Call(call) => vec![call],
                Output::Calls(calls) => calls,
            };

            // Several calls at once are several pieces of work: each gets a
            // thread of its own, and an answer of its own.
            if may_fork && calls.len() > 1 {
                return self.fork(state, calls);
            }

            let written: Vec<String> = calls
                .iter()
                .map(serde_json::to_string)
                .collect::<Result<_, _>>()?;
            self.context
                .push(Segment::new(Role::Model, written.join("\n")));
            let mut goal = false;
            for call in &calls {
                let succeeded = self.execute(state, thread, call, None)?;
                goal |= succeeded.is_some() && succeeded == state.policy.stop_after;
            }
            self.ingress
                .queue()
                .checkpoint(state.message, state.turns)?;

            // Stop rule: the goal capability succeeded, so no turn is spent
            // on the model saying so.
            if goal {
                return Ok(Ending::new(Outcome::Finished));
            }
        }
    }

    /// A run that reaches a limit before it answers ends without an
    /// answer, unless someone is waiting for one. Then the model gets one
    /// more turn, with no calls allowed, to answer from what it has. A
    /// background message has no one waiting, and ends at its limit.
    fn last_word(
        &mut self,
        state: &mut RunState,
        thread: u32,
        limit: String,
    ) -> Result<Ending, Error> {
        let ending = Ending::new(Outcome::HitLimit { limit });
        if state.policy.priority != Priority::Question {
            return Ok(ending);
        }
        let answer = self.answer_now(
            state,
            thread,
            "Nothing more may be called for this message. Answer the owner now, \
             in plain text, from what you have seen and been told.",
        )?;
        Ok(match answer {
            Some(text) => Ending {
                answer: Some(text),
                ..Ending::new(Outcome::Finished)
            },
            None => ending,
        })
    }

    /// One turn with no calls allowed, after an instruction: the model
    /// answers in plain text from what is already in the context. Nothing
    /// of it stays when it gives no answer.
    fn answer_now(
        &mut self,
        state: &mut RunState,
        thread: u32,
        instruction: &str,
    ) -> Result<Option<String>, Error> {
        let mark = self.context.mark();
        self.context
            .push(Segment::new(Role::Header, instruction.to_string()));
        let calls_allowed = state.grammar.take();
        state.grammar = calls_allowed
            .as_ref()
            .map(|_| Grammar::for_capabilities(&[]));
        let turn_started = Instant::now();
        let turn = self.turn(state, thread);
        state.grammar = calls_allowed;
        let Ok(turn) = turn else {
            self.context.truncate(mark);
            return Ok(None);
        };
        state.usage.turns += 1;
        state.turns += 1;
        self.audit.append(
            &state.id,
            Event::Turn {
                turn: state.turns,
                tokens_in: turn.tokens_in,
                tokens_out: turn.tokens_out,
                tokens_cached: turn.tokens_cached,
                ms: turn_started.elapsed().as_millis() as u64,
                call: None,
                more_calls: Vec::new(),
                thread,
            },
        )?;
        match turn.output {
            Output::Text(text) if !text.trim().is_empty() => {
                self.context.push(Segment::new(Role::Model, text.clone()));
                self.ingress.emit(
                    state.message,
                    json!({ "kind": "answer", "thread": thread, "text": text }),
                );
                Ok(Some(text))
            }
            _ => {
                self.context.truncate(mark);
                Ok(None)
            }
        }
    }

    /// Run each call in a thread of its own. A thread sees the message, its
    /// one call and that call's result, and answers for that alone; then
    /// the context goes back to the message, so the next thread starts from
    /// the same place. What stays in the conversation is the threads'
    /// answers, one after another.
    fn fork(&mut self, state: &mut RunState, calls: Vec<ToolCall>) -> Result<Ending, Error> {
        let titles: Vec<String> = calls.iter().map(title).collect();
        let first = state.threads + 1;
        state.threads += calls.len() as u32;
        let listed: Vec<Value> = titles
            .iter()
            .enumerate()
            .map(|(index, title)| json!({ "thread": first + index as u32, "title": title }))
            .collect();
        self.ingress
            .emit(state.message, json!({ "kind": "fork", "threads": listed }));

        // Each call belongs to its thread: another thread asking for it is
        // refused, so the threads stay apart.
        state.owners = calls
            .iter()
            .enumerate()
            .map(|(index, call)| (first + index as u32, titles[index].clone(), call.clone()))
            .collect();
        let mark = self.context.mark();
        let mut threads = Vec::new();
        for (index, call) in calls.iter().enumerate() {
            let thread = first + index as u32;
            self.context.truncate(mark);
            self.context
                .push(Segment::new(Role::Model, serde_json::to_string(call)?));
            let others: Vec<&str> = titles
                .iter()
                .enumerate()
                .filter(|(other, _)| *other != index)
                .map(|(_, title)| title.as_str())
                .collect();
            let note = format!(
                "Thread {} of {}: {} only. Other threads look at {} and answer for it; \
                 do not. Answer for {} alone, in a sentence or two.",
                index + 1,
                calls.len(),
                titles[index],
                others.join(", "),
                titles[index]
            );
            // Each thread has the run's turn limit to itself; calls, images
            // and time are the run's, shared.
            let turns = state.usage.turns;
            state.usage.turns = 0;
            self.ingress.emit(
                state.message,
                json!({ "kind": "thread", "thread": thread, "title": titles[index] }),
            );
            self.execute(state, thread, call, Some(&note))?;
            let ending = self.converse(state, thread, false)?;
            state.usage.turns = turns;
            self.ingress.emit(
                state.message,
                json!({
                    "kind": "thread_end",
                    "thread": thread,
                    "outcome": ending.outcome,
                }),
            );
            if ending.failed.is_some() {
                self.context.truncate(mark);
                return Ok(ending);
            }
            threads.push(ThreadAnswer {
                title: titles[index].clone(),
                outcome: ending.outcome,
                text: ending.answer,
            });
        }
        self.context.truncate(mark);
        state.owners.clear();

        let answered = threads.iter().any(|thread| thread.text.is_some());
        let text = threads
            .iter()
            .map(|thread| match &thread.text {
                Some(text) => format!("{}: {text}", thread.title),
                None => format!("{}: no answer ({})", thread.title, said(&thread.outcome)),
            })
            .collect::<Vec<_>>()
            .join("\n\n");
        if !answered {
            let outcome = threads[0].outcome.clone();
            return Ok(Ending {
                threads,
                ..Ending::new(outcome)
            });
        }
        self.context.push(Segment::new(Role::Model, text.clone()));
        // Several answers are brought together in one, for the owner to
        // read first; each thread's own answer stays as it was.
        let summary = if threads.len() > 1 {
            self.ingress
                .emit(state.message, json!({ "kind": "summary" }));
            self.answer_now(
                state,
                0,
                "Each thread answered for its own part, above. Now answer the owner's \
                 message as a whole, in two or three sentences: bring the threads' answers \
                 together and say what matters most, without repeating each one.",
            )?
        } else {
            None
        };
        Ok(Ending {
            answer: Some(summary.clone().unwrap_or(text)),
            summary,
            threads,
            ..Ending::new(Outcome::Finished)
        })
    }

    /// One model turn, streamed to the message's live record as it comes.
    fn turn(&mut self, state: &RunState, thread: u32) -> Result<Turn, EngineError> {
        let ingress = self.ingress.clone();
        ingress.emit(state.message, json!({ "kind": "turn", "thread": thread }));
        ingress.update_vitals(|vitals| {
            vitals.phase = "prefill".to_string();
            vitals.live_tokens = 0;
        });
        let mut stream = Stream::new(&ingress, state.message, thread);
        let request = GenerateRequest {
            context: self.context.segments(),
            sampling: Sampling::default(),
            max_tokens: state.policy.limits.tokens,
            grammar: state.grammar.as_ref(),
        };
        let result = self
            .engine
            .generate(&request, &mut |piece| stream.piece(piece));
        ingress.update_vitals(|vitals| vitals.phase = "idle".to_string());
        let turn = result?;
        // What the engine counted is the truth about the context's size:
        // it includes images, which the shell cannot count.
        self.context_tokens = turn.tokens_in + turn.tokens_out;

        // The engine's own timings where it has them, the stream's if not.
        let prompt_ms = match turn.prompt_ms {
            0 => stream.prefill_ms(),
            ms => ms,
        };
        let generate_ms = match turn.generate_ms {
            0 => stream.generate_ms(),
            ms => ms,
        };
        let per_second = |tokens: u32, ms: u64| {
            if ms == 0 {
                0.0
            } else {
                f64::from(tokens) * 1000.0 / ms as f64
            }
        };
        let stats = TurnStats {
            tokens_in: turn.tokens_in,
            tokens_cached: turn.tokens_cached,
            tokens_out: turn.tokens_out,
            prompt_ms,
            generate_ms,
            first_token_ms: stream.first_token_ms(),
            prompt_tokens_per_second: per_second(
                turn.tokens_in.saturating_sub(turn.tokens_cached),
                prompt_ms,
            ),
            tokens_per_second: per_second(turn.tokens_out, generate_ms),
        };
        ingress.emit(
            state.message,
            json!({ "kind": "turn_end", "thread": thread, "stats": stats }),
        );
        ingress.update_vitals(|vitals| {
            if stats.tokens_per_second > 0.0 {
                vitals.tokens_per_second = stats.tokens_per_second;
            }
            vitals.tokens_generated += u64::from(stats.tokens_out);
            vitals.live_tokens = 0;
            vitals.last_turn = Some(stats);
        });
        Ok(turn)
    }

    /// Call one capability and put its result in the context. The host
    /// decides; whatever comes back, refusals included, goes to the model
    /// as the result of its call.
    fn execute(
        &mut self,
        state: &mut RunState,
        thread: u32,
        call: &ToolCall,
        note: Option<&str>,
    ) -> Result<Option<CapId>, Error> {
        self.ingress.emit(
            state.message,
            json!({
                "kind": "call",
                "thread": thread,
                "capability": call.capability,
                "args": call.args,
            }),
        );
        let call_started = Instant::now();
        // A thread asking for what another thread looks at is refused.
        let mine = state
            .owners
            .iter()
            .find(|(owner, _, _)| *owner == thread)
            .map(|(_, title, _)| title.clone());
        let refusal = state
            .owners
            .iter()
            .find(|(owner, _, taken)| *owner != thread && taken == call)
            .zip(mine)
            .map(|((owner, title, _), mine)| {
                format!(
                    "refused: thread {owner} looks at {title} and answers for it. \
                     Answer for {mine} alone, from what you already have."
                )
            });
        let (status, text, media, succeeded) = match refusal {
            Some(why) => (Status::Refused, why, Vec::new(), None),
            None => match self.host.call(&state.policy, &mut state.usage, call) {
                Ok((id, result)) => (Status::Ok, readable(&result), result.media, Some(id)),
                Err(error) => {
                    let status = match &error {
                        CallError::Refused(_) => Status::Refused,
                        CallError::Capability(CapError::Invalid(_)) => Status::Invalid,
                        CallError::Capability(CapError::Unavailable(_)) => Status::Unavailable,
                        CallError::Capability(CapError::Failed(_)) => Status::Failed,
                    };
                    (status, error.to_string(), Vec::new(), None)
                }
            },
        };
        let ms = call_started.elapsed().as_millis() as u64;
        let media_ids: Vec<String> = media.iter().map(|handle| handle.id.clone()).collect();
        self.audit.append(
            &state.id,
            Event::Result {
                turn: state.turns,
                thread,
                capability: call.capability.clone(),
                status,
                ms,
                digest: if status == Status::Ok {
                    digest(text.as_bytes())
                } else {
                    text.clone()
                },
                media: media_ids.clone(),
            },
        )?;
        self.ingress.emit(
            state.message,
            json!({
                "kind": "result",
                "thread": thread,
                "capability": call.capability,
                "status": status,
                "ms": ms,
                "text": preview(&text),
                "media": media_ids,
            }),
        );
        let text = match note {
            Some(note) => format!("[{note}]\n{text}"),
            None => text,
        };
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
        Ok(succeeded)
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

/// One run in progress: what it may do and what it has used.
struct RunState {
    id: String,
    message: MessageId,
    policy: Policy,
    grammar: Option<Grammar>,
    usage: Usage,
    started: Instant,
    /// Turns across every thread, for the record.
    turns: u32,
    /// The last thread number handed out; the run itself is thread 0.
    threads: u32,
    /// While the run is forked: each thread, what it is about, and the
    /// call that is its own.
    owners: Vec<(u32, String, ToolCall)>,
}

/// How the run, or one of its threads, ended.
struct Ending {
    outcome: Outcome,
    answer: Option<String>,
    /// The engine failed: the run did not end, and is tried again.
    failed: Option<EngineError>,
    threads: Vec<ThreadAnswer>,
    /// Several threads' answers, brought together in one.
    summary: Option<String>,
}

impl Ending {
    fn new(outcome: Outcome) -> Ending {
        Ending {
            outcome,
            answer: None,
            failed: None,
            threads: Vec::new(),
            summary: None,
        }
    }
}

/// How often a turn reports its speed while it runs.
const STATS_EVERY: Duration = Duration::from_millis(250);

/// One turn as the page sees it: pieces become events, and the speed is
/// reported as it goes.
struct Stream<'a> {
    ingress: &'a Ingress,
    message: MessageId,
    thread: u32,
    started: Instant,
    prefilled: Option<Instant>,
    first_token: Option<Instant>,
    ended: Option<Instant>,
    tokens: u32,
    reported: Instant,
    /// Whether the answer text is shown as it comes. Not when it opens
    /// like a call: the call is shown as one once it is read.
    shown: Option<bool>,
}

impl<'a> Stream<'a> {
    fn new(ingress: &'a Ingress, message: MessageId, thread: u32) -> Stream<'a> {
        let now = Instant::now();
        Stream {
            ingress,
            message,
            thread,
            started: now,
            prefilled: None,
            first_token: None,
            ended: None,
            tokens: 0,
            reported: now,
            shown: None,
        }
    }

    fn emit(&self, event: Value) {
        self.ingress.emit(self.message, event);
    }

    fn piece(&mut self, piece: Piece<'_>) {
        match piece {
            Piece::Prefilled => {
                let now = Instant::now();
                self.prefilled = Some(now);
                self.reported = now;
                self.emit(json!({
                    "kind": "prefilled",
                    "thread": self.thread,
                    "ms": self.prefill_ms(),
                }));
                self.ingress
                    .update_vitals(|vitals| vitals.phase = "generating".to_string());
            }
            Piece::Token => {
                let now = Instant::now();
                self.tokens += 1;
                self.first_token.get_or_insert(now);
                self.ended = Some(now);
                if self.reported.elapsed() >= STATS_EVERY {
                    self.report();
                }
            }
            Piece::Thinking(text) => {
                self.emit(json!({ "kind": "thinking", "thread": self.thread, "text": text }));
            }
            Piece::Text(text) => {
                if self.shown.is_none()
                    && let Some(first) = text.trim_start().chars().next()
                {
                    self.shown = Some(first != '{');
                }
                if self.shown == Some(true) {
                    self.emit(json!({ "kind": "text", "thread": self.thread, "text": text }));
                }
            }
        }
    }

    fn report(&mut self) {
        self.reported = Instant::now();
        let rate = match self.prefilled {
            Some(at) if at.elapsed().as_secs_f64() > 0.0 => {
                f64::from(self.tokens) / at.elapsed().as_secs_f64()
            }
            _ => 0.0,
        };
        self.emit(json!({
            "kind": "stats",
            "thread": self.thread,
            "tokens": self.tokens,
            "tokens_per_second": rate,
        }));
        let tokens = self.tokens;
        self.ingress.update_vitals(|vitals| {
            vitals.live_tokens = tokens;
            vitals.tokens_per_second = rate;
        });
    }

    fn prefill_ms(&self) -> u64 {
        let end = self.prefilled.unwrap_or_else(Instant::now);
        end.duration_since(self.started).as_millis() as u64
    }

    fn generate_ms(&self) -> u64 {
        match (self.prefilled, self.ended) {
            (Some(from), Some(to)) => to.duration_since(from).as_millis() as u64,
            _ => 0,
        }
    }

    fn first_token_ms(&self) -> u64 {
        self.first_token
            .map_or(0, |at| at.duration_since(self.started).as_millis() as u64)
    }
}

/// What a thread is about, from its call: the arguments' values, or the
/// capability's name when it takes none.
fn title(call: &ToolCall) -> String {
    let values: Vec<String> = call
        .args
        .as_object()
        .into_iter()
        .flat_map(|args| args.values())
        .filter_map(|value| match value {
            Value::String(text) => Some(text.clone()),
            Value::Number(number) => Some(number.to_string()),
            Value::Bool(flag) => Some(flag.to_string()),
            _ => None,
        })
        .collect();
    if values.is_empty() {
        call.capability.clone()
    } else {
        values.join(" ")
    }
}

/// An outcome in a few words, for a thread that did not answer.
fn said(outcome: &Outcome) -> String {
    match outcome {
        Outcome::Finished => "finished".to_string(),
        Outcome::HitLimit { limit } => format!("hit the {limit} limit"),
        Outcome::FailedCheck { why } | Outcome::Interrupted { why } => why.clone(),
    }
}

/// A result as the page shows it: the start of it.
fn preview(text: &str) -> String {
    const KEEP: usize = 600;
    match text.char_indices().nth(KEEP) {
        Some((end, _)) => format!("{}…", &text[..end]),
        None => text.to_string(),
    }
}

/// A result as the model reads it. A result that brings pictures names
/// them, so the model can refer to a picture it has seen, such as to look
/// closer at it.
fn readable(result: &llisp_caps::CapResult) -> String {
    let mut value = result.value.clone();
    if let (Some(fields), Some(first)) = (value.as_object_mut(), result.media.first()) {
        if result.media.len() == 1 {
            fields
                .entry("image")
                .or_insert_with(|| first.id.clone().into());
        } else if !fields.contains_key("images") {
            let ids: Vec<serde_json::Value> = result
                .media
                .iter()
                .map(|handle| handle.id.clone().into())
                .collect();
            fields.insert("images".to_string(), ids.into());
        }
    }
    value.to_string()
}
