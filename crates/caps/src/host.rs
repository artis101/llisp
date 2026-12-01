use std::{collections::BTreeMap, fmt};

use llisp_core::{CapId, CapabilitySpec, Effect, Policy, ToolCall, Usage};

use crate::{CapError, CapResult, Capability, Prompt, schema};

/// Why the shell refused to start with this configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoadError {
    /// Two plugins provide the same capability.
    Duplicate(CapId),
    /// A policy lists a capability no plugin provides.
    PolicyNamesUnknown { policy: String, capability: CapId },
    /// The prompt names a capability no plugin provides.
    PromptNamesUnknown { name: String },
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LoadError::Duplicate(id) => write!(f, "capability {id} is provided twice"),
            LoadError::PolicyNamesUnknown { policy, capability } => write!(
                f,
                "policy `{policy}` lists {capability}, which no plugin provides"
            ),
            LoadError::PromptNamesUnknown { name } => {
                write!(f, "the prompt names `{name}`, which no plugin provides")
            }
        }
    }
}

impl std::error::Error for LoadError {}

/// Why the host would not run a call. The capability never saw it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Refusal {
    /// The message's policy does not grant this capability. The answer is
    /// the same whether or not the capability exists.
    NotInPolicy(String),
    ToolCallLimit(u32),
    /// The run has called this capability as often as its policy allows.
    CapabilityLimit(String, u32),
    /// The run already holds as many images as its policy allows.
    ImageLimit(u32),
    /// A person has to confirm this effect first.
    NeedsConfirmation(Effect),
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Refusal::NotInPolicy(name) => write!(f, "`{name}` is not available to this message"),
            Refusal::ToolCallLimit(limit) => write!(f, "this message is limited to {limit} calls"),
            Refusal::CapabilityLimit(name, 1) => write!(
                f,
                "this message may call `{name}` once, and it has; answer from what you have"
            ),
            Refusal::CapabilityLimit(name, limit) => write!(
                f,
                "this message may call `{name}` {limit} times, and it has; answer from what you have"
            ),
            Refusal::ImageLimit(limit) => write!(
                f,
                "this message is limited to {limit} images; answer with the ones you have"
            ),
            Refusal::NeedsConfirmation(effect) => {
                write!(f, "a person must confirm `{effect}` first")
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CallError {
    Refused(Refusal),
    Capability(CapError),
}

impl fmt::Display for CallError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CallError::Refused(refusal) => write!(f, "refused: {refusal}"),
            CallError::Capability(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for CallError {}

/// Holds every capability and is the only way to call one.
#[derive(Default)]
pub struct Host {
    capabilities: BTreeMap<CapId, Box<dyn Capability>>,
}

impl Host {
    pub fn new() -> Self {
        Host::default()
    }

    pub fn register(&mut self, capability: Box<dyn Capability>) -> Result<(), LoadError> {
        let id = capability.spec().id.clone();
        if self.capabilities.contains_key(&id) {
            return Err(LoadError::Duplicate(id));
        }
        self.capabilities.insert(id, capability);
        Ok(())
    }

    /// Every capability, in id order. This is the one capability set in the
    /// warm prefix, the same for every message.
    pub fn specs(&self) -> impl Iterator<Item = &CapabilitySpec> {
        self.capabilities.values().map(|c| c.spec())
    }

    pub fn spec(&self, id: &CapId) -> Option<&CapabilitySpec> {
        self.capabilities.get(id).map(|c| c.spec())
    }

    /// Load check: every capability the policy lists must exist.
    pub fn check_policy(&self, policy: &Policy) -> Result<(), LoadError> {
        match policy
            .capabilities
            .iter()
            .chain(policy.stop_after.iter())
            .find(|id| !self.capabilities.contains_key(id))
        {
            Some(missing) => Err(LoadError::PolicyNamesUnknown {
                policy: policy.id.clone(),
                capability: missing.clone(),
            }),
            None => Ok(()),
        }
    }

    /// Load check: every capability the prompt names must exist.
    pub fn check_prompt(&self, prompt: &Prompt) -> Result<(), LoadError> {
        for name in prompt.names() {
            if !self.capabilities.keys().any(|id| id.name == name) {
                return Err(LoadError::PromptNamesUnknown {
                    name: name.to_string(),
                });
            }
        }
        Ok(())
    }

    /// Run one call for a message, or refuse it.
    ///
    /// Checked in order: the policy grants the capability, the run has calls
    /// left, no effect is waiting on a person, the arguments fit the schema.
    /// Only then does the capability run.
    pub fn call(
        &mut self,
        policy: &Policy,
        usage: &mut Usage,
        call: &ToolCall,
    ) -> Result<(CapId, CapResult), CallError> {
        let refuse = |refusal| Err(CallError::Refused(refusal));
        let Some(id) = policy.grants(&call.capability) else {
            return refuse(Refusal::NotInPolicy(call.capability.clone()));
        };
        let Some(capability) = self.capabilities.get_mut(id) else {
            return refuse(Refusal::NotInPolicy(call.capability.clone()));
        };
        if usage.tool_calls >= policy.limits.tool_calls {
            return refuse(Refusal::ToolCallLimit(policy.limits.tool_calls));
        }
        if let Some(&most) = policy.max_calls.get(&id.name)
            && usage.calls.get(&id.name).copied().unwrap_or(0) >= most
        {
            return refuse(Refusal::CapabilityLimit(id.name.clone(), most));
        }
        // A capability that returns images is refused once the run holds
        // its limit, before another frame is taken, so the model can still
        // answer with what it has.
        let spec = capability.spec();
        if spec.cost.image_tokens > 0 && usage.images >= policy.limits.images {
            return refuse(Refusal::ImageLimit(policy.limits.images));
        }
        usage.tool_calls += 1;
        if let Some(effect) = spec.effects.iter().find(|e| policy.confirm.contains(e)) {
            return refuse(Refusal::NeedsConfirmation(effect.clone()));
        }
        schema::check(&spec.args, &call.args)
            .map_err(|why| CallError::Capability(CapError::Invalid(why)))?;
        let mut result = capability.call(&call.args).map_err(CallError::Capability)?;
        usage.images += result.media.len() as u32;
        let made = usage.calls.entry(id.name.clone()).or_default();
        *made += 1;
        // The last call allowed says so in its result, so the model knows
        // at once to work with what it has rather than learn it by trying.
        if policy.max_calls.get(&id.name) == Some(made)
            && let Some(fields) = result.value.as_object_mut()
        {
            fields.insert(
                "last".to_string(),
                format!(
                    "this was the last `{}` this message may call: answer from what you have",
                    id.name
                )
                .into(),
            );
        }
        Ok((id.clone(), result))
    }
}

#[cfg(test)]
mod tests {
    use llisp_core::{CostHint, Limits, Priority};
    use serde_json::{Value, json};

    use super::*;

    struct Echo(CapabilitySpec);

    impl Echo {
        fn boxed(name: &str, effects: Vec<Effect>) -> Box<dyn Capability> {
            Box::new(Echo(CapabilitySpec {
                id: CapId::new(name, 1),
                summary: "Echo the text back.".to_string(),
                args: json!({
                    "type": "object",
                    "properties": { "text": { "type": "string" } },
                    "required": ["text"],
                }),
                result: json!({ "type": "object" }),
                effects,
                cost: CostHint::default(),
            }))
        }
    }

    impl Capability for Echo {
        fn spec(&self) -> &CapabilitySpec {
            &self.0
        }

        fn call(&mut self, args: &Value) -> Result<CapResult, CapError> {
            Ok(CapResult::value(args.clone()))
        }
    }

    fn host() -> Host {
        let mut host = Host::new();
        host.register(Echo::boxed("notes.append", vec![])).unwrap();
        host.register(Echo::boxed(
            "valve.open",
            vec![Effect::Actuate("valve-1".into())],
        ))
        .unwrap();
        host
    }

    fn policy(capabilities: &[&str]) -> Policy {
        Policy {
            id: "test".to_string(),
            version: 1,
            capabilities: capabilities.iter().map(|n| CapId::new(n, 1)).collect(),
            limits: Limits::default(),
            priority: Priority::Background,
            confirm: Vec::new(),
            engines: Vec::new(),
            needs_images: false,
            stop_after: None,
            max_calls: Default::default(),
        }
    }

    fn call(name: &str, args: Value) -> ToolCall {
        ToolCall {
            capability: name.to_string(),
            args,
        }
    }

    #[test]
    fn a_call_outside_the_policy_is_refused_by_the_host() {
        let mut host = host();
        let policy = policy(&["notes.append"]);
        let mut usage = Usage::default();

        // No grammar is involved: the call is well formed and the capability
        // exists, and the host still refuses it.
        let refused = host.call(
            &policy,
            &mut usage,
            &call("valve.open", json!({ "text": "x" })),
        );
        assert_eq!(
            refused.unwrap_err(),
            CallError::Refused(Refusal::NotInPolicy("valve.open".to_string()))
        );
        // A capability that does not exist gets the same answer.
        let unknown = host.call(&policy, &mut usage, &call("shell.exec", json!({})));
        assert_eq!(
            unknown.unwrap_err(),
            CallError::Refused(Refusal::NotInPolicy("shell.exec".to_string()))
        );
        assert_eq!(usage.tool_calls, 0);

        let allowed = host.call(
            &policy,
            &mut usage,
            &call("notes.append", json!({ "text": "x" })),
        );
        assert!(allowed.is_ok());
    }

    #[test]
    fn the_tool_call_limit_holds() {
        let mut host = host();
        let mut policy = policy(&["notes.append"]);
        policy.limits.tool_calls = 1;
        let mut usage = Usage::default();
        let ok = call("notes.append", json!({ "text": "x" }));
        assert!(host.call(&policy, &mut usage, &ok).is_ok());
        assert_eq!(
            host.call(&policy, &mut usage, &ok).unwrap_err(),
            CallError::Refused(Refusal::ToolCallLimit(1))
        );
    }

    #[test]
    fn an_effect_that_needs_a_person_does_not_happen_without_one() {
        let mut host = host();
        let mut policy = policy(&["valve.open"]);
        policy.confirm = vec![Effect::Actuate("valve-1".into())];
        let refused = host.call(
            &policy,
            &mut Usage::default(),
            &call("valve.open", json!({ "text": "x" })),
        );
        assert!(matches!(
            refused,
            Err(CallError::Refused(Refusal::NeedsConfirmation(_)))
        ));
    }

    #[test]
    fn arguments_are_checked_before_the_capability_runs() {
        let mut host = host();
        let policy = policy(&["notes.append"]);
        for args in [
            json!({}),
            json!({ "text": 1 }),
            json!({ "text": "x", "path": "/etc" }),
        ] {
            let result = host.call(&policy, &mut Usage::default(), &call("notes.append", args));
            assert!(matches!(
                result,
                Err(CallError::Capability(CapError::Invalid(_)))
            ));
        }
    }

    #[test]
    fn a_policy_or_prompt_naming_a_missing_capability_fails_to_load() {
        let host = host();
        assert!(host.check_policy(&policy(&["notes.append"])).is_ok());
        assert_eq!(
            host.check_policy(&policy(&["camera.snapshot"])),
            Err(LoadError::PolicyNamesUnknown {
                policy: "test".to_string(),
                capability: CapId::new("camera.snapshot", 1),
            })
        );

        assert!(
            host.check_prompt(&Prompt::new("Use {{notes.append}}."))
                .is_ok()
        );
        assert_eq!(
            host.check_prompt(&Prompt::new("Read /secrets with {{shell.exec}}.")),
            Err(LoadError::PromptNamesUnknown {
                name: "shell.exec".to_string()
            })
        );
    }

    #[test]
    fn a_capability_is_refused_once_it_has_been_called_as_often_as_allowed() {
        let mut host = host();
        let mut policy = policy(&["notes.append"]);
        policy.max_calls.insert("notes.append".to_string(), 1);
        let mut usage = Usage::default();
        let args = json!({ "text": "one" });
        let (_, result) = host
            .call(&policy, &mut usage, &call("notes.append", args.clone()))
            .unwrap();
        // It says at once that it was the last.
        assert!(
            result.value["last"]
                .as_str()
                .is_some_and(|last| last.contains("last `notes.append`")),
            "{}",
            result.value
        );
        assert!(matches!(
            host.call(&policy, &mut usage, &call("notes.append", args)),
            Err(CallError::Refused(Refusal::CapabilityLimit(name, 1))) if name == "notes.append"
        ));
    }
}
