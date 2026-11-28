use std::{collections::BTreeMap, fs};

use llisp_audit::{AuditLog, Event, Outcome, Prefix};
use llisp_caps::{Area, Host, Prompt, State};
use llisp_channels::Channel;
use llisp_core::{Effect, MessageId, Policy};
use llisp_engine::{Description, Engine, Optional, Role, Segment};
use llisp_queue::Queue;

use crate::{Config, Context, Error};

/// What a message came to, fetched by its id.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Answer {
    pub run: String,
    pub outcome: Outcome,
    pub text: Option<String>,
}

/// The one process. It owns all state; the engine and the capabilities are
/// reached only through their interfaces.
pub struct Shell {
    pub(crate) config: Config,
    pub(crate) engine: Box<dyn Engine>,
    pub(crate) host: Host,
    /// Channels by name. The shell does not know what kind each one is.
    pub(crate) channels: BTreeMap<String, Box<dyn Channel>>,
    pub(crate) queue: Queue,
    pub(crate) audit: AuditLog,
    pub(crate) policies: BTreeMap<String, Policy>,
    pub(crate) prompt: Prompt,
    /// How the warm prefix came to be, for every run's record.
    pub(crate) prefix: Prefix,
    pub(crate) context: Context,
    /// The event log, as ingress writes it and as wake rules read it.
    pub(crate) events: Area,
    pub(crate) events_seen: Area,
    pub(crate) answers: BTreeMap<MessageId, Answer>,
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

        // Channels, by name. Each brings the capabilities the model uses to
        // look into it.
        let mut channels = BTreeMap::new();
        for channel in &config.channels {
            let settings = config.channel_settings(channel)?;
            let mut loaded = llisp_channels::load(&channel.kind, settings)
                .map_err(|error| Error::Channel(format!("`{}`: {error}", channel.name)))?;
            for capability in loaded.capabilities() {
                host.register(capability)?;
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
                "- {}: {} args={}\n",
                spec.id.name, spec.summary, spec.args
            ));
        }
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

        Ok(Shell {
            events: grant(&Effect::Append("events".to_string()))?,
            events_seen: grant(&Effect::Read("events".to_string()))?,
            queue,
            audit,
            config,
            engine,
            host,
            channels,
            policies,
            prompt,
            prefix,
            context,
            answers: BTreeMap::new(),
        })
    }

    /// The answer to a message, once its run has ended.
    pub fn answer(&self, id: MessageId) -> Option<&Answer> {
        self.answers.get(&id)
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
        self.queue.depth()
    }

    /// Segments in the one context right now.
    pub fn context(&self) -> &Context {
        &self.context
    }
}
