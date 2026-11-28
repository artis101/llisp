use llisp_caps::{Area, AreaError, CapError, CapResult, Capability, State};
use llisp_core::{CapId, CapabilitySpec, CostHint, Effect};
use serde_json::{Value, json};

use crate::PluginError;

const FILE: &str = "notes.md";
const MAX_LEN: usize = 500;

/// `notes.append`: add one line to the notes. Append-only by construction:
/// the area it holds was granted from `append:notes` and cannot rewrite.
pub struct NotesAppend {
    spec: CapabilitySpec,
    notes: Area,
}

impl NotesAppend {
    pub fn effect() -> Effect {
        Effect::Append("notes".to_string())
    }

    /// `notes` must be the area granted for [`NotesAppend::effect`].
    pub fn new(notes: Area) -> Self {
        NotesAppend {
            spec: CapabilitySpec {
                id: CapId::new("notes.append", 1),
                summary: "Append one line to the notes.".to_string(),
                args: json!({
                    "type": "object",
                    "properties": { "text": { "type": "string" } },
                    "required": ["text"],
                }),
                result: json!({
                    "type": "object",
                    "properties": { "appended": { "type": "boolean" } },
                }),
                effects: vec![Self::effect()],
                cost: CostHint {
                    latency_ms: 1,
                    image_tokens: 0,
                },
            },
            notes,
        }
    }
}

/// The notes plugin: it asks the state for exactly the area it declares.
pub fn load(state: &State) -> Result<Vec<Box<dyn Capability>>, PluginError> {
    let effect = NotesAppend::effect();
    let area = state
        .grant(&effect)?
        .ok_or_else(|| AreaError::BadName(effect.to_string()))?;
    Ok(vec![Box::new(NotesAppend::new(area))])
}

impl Capability for NotesAppend {
    fn spec(&self) -> &CapabilitySpec {
        &self.spec
    }

    /// The capability validates its own input: a malformed line is rejected
    /// and the model sees why.
    fn call(&mut self, args: &Value) -> Result<CapResult, CapError> {
        let text = args["text"].as_str().unwrap_or_default().trim();
        if text.is_empty() {
            return Err(CapError::Invalid("the note is empty".to_string()));
        }
        if text.contains(['\n', '\r']) {
            return Err(CapError::Invalid("a note is one line".to_string()));
        }
        if text.len() > MAX_LEN {
            return Err(CapError::Invalid(format!(
                "a note is at most {MAX_LEN} bytes"
            )));
        }
        self.notes
            .append_line(FILE, text)
            .map_err(|error| CapError::Failed(error.to_string()))?;
        Ok(CapResult::value(json!({ "appended": true })))
    }
}

#[cfg(test)]
mod tests {
    use llisp_caps::State;

    use super::*;

    #[test]
    fn a_malformed_line_is_rejected_and_nothing_is_written() {
        let root = std::env::temp_dir().join(format!("llisp-notes-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let state = State::open(&root).unwrap();
        let area = state.grant(&NotesAppend::effect()).unwrap().unwrap();
        let mut notes = NotesAppend::new(area);

        for bad in ["", "   ", "one\ntwo"] {
            let result = notes.call(&json!({ "text": bad }));
            assert!(matches!(result, Err(CapError::Invalid(_))));
        }
        notes
            .call(&json!({ "text": "front door: courier" }))
            .unwrap();

        let written = std::fs::read_to_string(root.join("notes").join(FILE)).unwrap();
        assert_eq!(written, "front door: courier\n");
    }
}
