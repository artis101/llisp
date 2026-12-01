use std::{collections::BTreeMap, fs};

use llisp_audit::{AuditLog, Event, Outcome, Prefix};
use llisp_caps::{Area, Host, Prompt, State};
use llisp_channels::{Channel, Signal};
use llisp_core::{Effect, MessageId, Policy, now};
use llisp_engine::{Description, Engine, Optional, Role, Segment};
use llisp_queue::Queue;

use crate::{
    Config, Context, Error,
    config::Wake,
    ingress::{Answer, Ingress, Route},
};

/// How the model calls a capability. The grammar enforces the shape where
/// the engine has one; this tells the model what the shape is for.
const CALLING: &str = "\nTo call a capability, reply with JSON and nothing else: \
{\"capability\":\"<name>\",\"args\":{...}}, where args holds the arguments by name, \
or {} when there are none. Its result arrives as the next message. \
When a question is about several things, such as two cameras, reply with one call for \
each, one after another: each runs in a thread of its own and you answer for each \
separately. When you have what you need, reply in plain text.\n";

/// A capability's arguments as the model should read them: `camera: string`
/// or `last?: integer`, not a JSON Schema it might copy back as arguments.
fn signature(schema: &serde_json::Value) -> String {
    let required: Vec<&str> = schema["required"]
        .as_array()
        .map(|names| names.iter().filter_map(|name| name.as_str()).collect())
        .unwrap_or_default();
    let Some(properties) = schema["properties"].as_object() else {
        return String::new();
    };
    properties
        .iter()
        .map(|(name, property)| {
            let optional = if required.contains(&name.as_str()) {
                ""
            } else {
                "?"
            };
            // A closed set reads as its choices.
            if let Some(choices) = property["enum"].as_array() {
                let choices: Vec<&str> = choices.iter().filter_map(|c| c.as_str()).collect();
                return format!("{name}{optional}: {}", choices.join(" | "));
            }
            let kind = property["type"].as_str().unwrap_or("any");
            format!("{name}{optional}: {kind}")
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// The one process. It owns all state; the engine and the capabilities are
/// reached only through their interfaces.
pub struct Shell {
    pub(crate) config: Config,
    pub(crate) engine: Box<dyn Engine>,
    pub(crate) host: Host,
    /// Channels by name. The shell does not know what kind each one is.
    pub(crate) channels: BTreeMap<String, Box<dyn Channel>>,
    /// Everything other threads may reach: the queue, answers and logs.
    pub(crate) ingress: Ingress,
    pub(crate) audit: AuditLog,
    pub(crate) policies: BTreeMap<String, Policy>,
    pub(crate) prompt: Prompt,
    /// How the warm prefix came to be, for every run's record.
    pub(crate) prefix: Prefix,
    pub(crate) context: Context,
    /// Tokens the engine last counted in the context, images included.
    pub(crate) context_tokens: u32,
}

impl Shell {
    /// Start the shell, or refuse to. Everything that can be wrong with a
    /// config is found here, not by the model in the middle of a run.
    pub fn load(config: Config, mut engine: Box<dyn Engine>) -> Result<Shell, Error> {
        let state = State::open(&config.state_dir)?;
        let grant = |effect: &Effect| -> Result<Area, Error> {
            state
                .grant(effect)?
                .ok_or_else(|| Error::Config(format!("`{effect}` grants no state area")))
        };

        // Plugins, by name. The shell passes each its own settings without
        // reading them, and gets capabilities back.
        let mut host = Host::new();
        for name in &config.plugins {
            let settings = config.plugin_settings(name)?;
            let capabilities = llisp_plugins::load(name, settings, &state)
                .map_err(|error| Error::Plugin(error.to_string()))?;
            for capability in capabilities {
                host.register(capability)?;
            }
        }

        // Images are the shell's own: the model can look closer at any
        // picture and mark it, whatever it came from.
        let media = llisp_caps::MediaStore::open(&state)?;
        for capability in llisp_caps::image::capabilities(media) {
            host.register(capability)?;
        }

        // Channels, by name. Each brings the capabilities the model uses to
        // look into it.
        let mut channels = BTreeMap::new();
        let mut receivers = BTreeMap::new();
        for channel in &config.channels {
            let settings = config.channel_settings(channel)?;
            let mut loaded = llisp_channels::load(&channel.kind, settings, &state)
                .map_err(|error| Error::Channel(format!("`{}`: {error}", channel.name)))?;
            for capability in loaded.capabilities() {
                host.register(capability)?;
            }
            if let Some(receiver) = loaded.receiver() {
                receivers.insert(channel.name.clone(), receiver);
            }
            if channels.insert(channel.name.clone(), loaded).is_some() {
                return Err(Error::Channel(format!(
                    "`{}` is configured twice",
                    channel.name
                )));
            }
        }

        // The prompt and every policy must name only what exists.
        let source = fs::read_to_string(&config.prompt)
            .map_err(|error| Error::Config(format!("{}: {error}", config.prompt.display())))?;
        let prompt = Prompt::new(source);
        host.check_prompt(&prompt)?;

        let engine_name = engine.describe().engine;
        let mut policies = BTreeMap::new();
        for policy in &config.policies {
            host.check_policy(policy)?;
            if !policy.engines.is_empty() && !policy.engines.contains(&engine_name) {
                return Err(Error::EngineNotAllowed {
                    policy: policy.id.clone(),
                    engine: engine_name,
                });
            }
            if policy.needs_images && !engine.supports(Optional::ImageInput) {
                return Err(Error::NeedsImages {
                    policy: policy.id.clone(),
                    engine: engine_name,
                });
            }
            policies.insert(policy.id.clone(), policy.clone());
        }
        let named = config
            .channels
            .iter()
            .map(|channel| &channel.policy)
            .chain([&config.ask_policy]);
        for id in named {
            if !policies.contains_key(id) {
                return Err(Error::UnknownPolicy(id.clone()));
            }
        }

        // One prefix for every message: the prompt and the whole capability
        // set. Built once, saved if the engine can, and never changed.
        let model = config.engine.model();
        engine.load(&model)?;
        let mut prefix = prompt.render();
        prefix.push_str("\n\nCapabilities:\n");
        for spec in host.specs() {
            prefix.push_str(&format!(
                "- {}({}): {}\n",
                spec.id.name,
                signature(&spec.args),
                spec.summary
            ));
        }
        prefix.push_str(CALLING);
        let context = Context::new(vec![Segment::new(Role::Prefix, prefix)]);
        let prefix_key = format!("{}-{}", model.name, prompt.hash());
        // Saved once here. It is restored only when the context has to be
        // rebuilt, which nothing does yet: every cut is a truncation.
        let prefix = match engine.prefix_cache() {
            Some(cache) => {
                cache.save(&prefix_key, context.prefix())?;
                Prefix::Hit
            }
            None => Prefix::Prefilled,
        };

        // A run the last process never finished is recorded as interrupted;
        // its message is still in the queue and will be tried again.
        let mut queue = Queue::open(config.state_dir.join("queue.json"))?;
        let audit = AuditLog::open(config.state_dir.join("audit.jsonl"))?;
        for entry in queue.interrupted() {
            audit.append(
                &entry.run_id(),
                Event::RunEnded {
                    turns: entry.completed_turns,
                    tool_calls: 0,
                    outcome: Outcome::Interrupted {
                        why: "the shell stopped during the run".to_string(),
                    },
                },
            )?;
        }

        let route = |policy: &str, wake| Route {
            policy: policy.to_string(),
            priority: policies[policy].priority,
            wake,
        };
        let ingress = Ingress::new(
            route(&config.ask_policy, Wake::Always),
            config
                .channels
                .iter()
                .map(|channel| (channel.name.clone(), route(&channel.policy, channel.wake)))
                .collect(),
            receivers,
            queue,
            audit.clone(),
            grant(&Effect::Append("events".to_string()))?,
            grant(&Effect::Read("events".to_string()))?,
            grant(&Effect::Write("payloads".to_string()))?,
            Some(config.state_dir.join("answers.jsonl")),
        )?;
        ingress.describe(&engine.describe());

        Ok(Shell {
            ingress,
            audit,
            config,
            engine,
            host,
            channels,
            policies,
            prompt,
            prefix,
            context,
            context_tokens: 0,
        })
    }

    /// The part of the shell other threads may hold: submit, and read
    /// answers and logs, while the model is busy.
    pub fn ingress(&self) -> Ingress {
        self.ingress.clone()
    }

    /// The owner asks something. Returns at once with an id.
    pub fn ask(&mut self, text: &str) -> Result<MessageId, Error> {
        self.ingress.ask(text)
    }

    /// Something arrived on a channel; see [`Ingress::arrive`].
    pub fn arrive(&mut self, channel: &str, signal: Signal) -> Result<Option<MessageId>, Error> {
        self.ingress.arrive(channel, signal)
    }

    /// Ask every channel what has arrived since the last call, and take it
    /// all in. Returns the messages that were queued.
    pub fn pump(&mut self) -> Result<Vec<MessageId>, Error> {
        let now = now();
        let mut arrived = Vec::new();
        for (name, channel) in &mut self.channels {
            let signals = channel
                .poll(now)
                .map_err(|error| Error::Channel(format!("`{name}`: {error}")))?;
            arrived.extend(signals.into_iter().map(|signal| (name.clone(), signal)));
        }
        let mut queued = Vec::new();
        for (name, signal) in arrived {
            queued.extend(self.ingress.arrive(&name, signal)?);
        }
        Ok(queued)
    }

    /// The answer to a message, once its run has ended.
    pub fn answer(&self, id: MessageId) -> Option<Answer> {
        self.ingress.answer(id)
    }

    pub fn host(&self) -> &Host {
        &self.host
    }

    /// Each channel's name, kind and policy.
    pub fn channels(&self) -> impl Iterator<Item = (&str, &str, &str)> {
        self.config.channels.iter().map(|channel| {
            (
                channel.name.as_str(),
                channel.kind.as_str(),
                channel.policy.as_str(),
            )
        })
    }

    pub fn policies(&self) -> impl Iterator<Item = &Policy> {
        self.policies.values()
    }

    /// What the engine says about itself. The engine is not handed out: a
    /// model call happens only inside a run, under a policy, on the record.
    pub fn describe(&self) -> Description {
        self.engine.describe()
    }

    pub fn supports(&mut self, operation: Optional) -> bool {
        self.engine.supports(operation)
    }

    pub fn audit(&self) -> &AuditLog {
        &self.audit
    }

    pub fn queue_depth(&self) -> usize {
        self.ingress.queue_depth()
    }

    /// Segments in the one context right now.
    pub fn context(&self) -> &Context {
        &self.context
    }
}
