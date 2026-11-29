use llisp_caps::{Area, AreaError, CapError, CapResult, Capability, State};
use llisp_core::{CapId, CapabilitySpec, CostHint, Effect};
use serde_json::{Value, json};

use crate::PluginError;

const FILE: &str = "notes.md";
const MAX_LEN: usize = 500;
/// How many lines `notes.read` returns when not told, and at most.
const DEFAULT_LAST: u64 = 20;
const MAX_LAST: u64 = 100;

/// `notes.append`: add one line to the notes. Append-only by construction:
/// the area it holds was granted from `append:notes` and cannot rewrite.
///
/// Each line is stored as `<time> <text>`. The time is the shell's clock at
/// the moment of the call: the model does not supply it and cannot set it.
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

/// The notes plugin: it asks the state for exactly the areas it declares,
/// one handle per capability, each in its own mode.
pub fn load(state: &State) -> Result<Vec<Box<dyn Capability>>, PluginError> {
    let grant = |effect: Effect| {
        state
            .grant(&effect)?
            .ok_or_else(|| AreaError::BadName(effect.to_string()))
    };
    Ok(vec![
        Box::new(NotesAppend::new(grant(NotesAppend::effect())?)),
        Box::new(NotesRead::new(grant(NotesRead::effect())?)),
    ])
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
        let line = format!("{} {text}", llisp_core::timestamp(llisp_core::now()));
        self.notes
            .append_line(FILE, &line)
            .map_err(|error| CapError::Failed(error.to_string()))?;
        Ok(CapResult::value(json!({ "appended": true })))
    }
}

/// `notes.read`: the most recent lines of the notes, as they were stored.
/// Read-only by construction: its area was granted from `read:notes`.
pub struct NotesRead {
    spec: CapabilitySpec,
    notes: Area,
}

impl NotesRead {
    pub fn effect() -> Effect {
        Effect::Read("notes".to_string())
    }

    /// `notes` must be the area granted for [`NotesRead::effect`].
    pub fn new(notes: Area) -> Self {
        NotesRead {
            spec: CapabilitySpec {
                id: CapId::new("notes.read", 1),
                summary: format!(
                    "Read the most recent lines of the notes, oldest first. \
                     `last` is how many: {DEFAULT_LAST} if absent, at most {MAX_LAST}."
                ),
                args: json!({
                    "type": "object",
                    "properties": { "last": { "type": "integer" } },
                }),
                result: json!({
                    "type": "object",
                    "properties": { "lines": { "type": "array" } },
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

impl Capability for NotesRead {
    fn spec(&self) -> &CapabilitySpec {
        &self.spec
    }

    fn call(&mut self, args: &Value) -> Result<CapResult, CapError> {
        let last = match &args["last"] {
            Value::Null => DEFAULT_LAST,
            given => match given.as_u64() {
                Some(last) if (1..=MAX_LAST).contains(&last) => last,
                _ => {
                    return Err(CapError::Invalid(format!(
                        "`last` is a whole number from 1 to {MAX_LAST}"
                    )));
                }
            },
        };
        let text = match self.notes.read(FILE) {
            Ok(text) => text,
            // Nothing has been noted yet.
            Err(AreaError::Io(error)) if error.kind() == std::io::ErrorKind::NotFound => {
                String::new()
            }
            Err(error) => return Err(CapError::Failed(error.to_string())),
        };
        let lines: Vec<&str> = text.lines().collect();
        let recent = &lines[lines.len().saturating_sub(last as usize)..];
        Ok(CapResult::value(json!({ "lines": recent })))
    }
}

#[cfg(test)]
mod tests {
    use llisp_caps::State;

    use super::*;

    fn state(name: &str) -> (State, std::path::PathBuf) {
        let root = std::env::temp_dir().join(format!("llisp-notes-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        (State::open(&root).unwrap(), root)
    }

    /// `2026-11-28 20:14Z`, as `llisp_core::timestamp` writes it.
    fn is_a_timestamp(text: &str) -> bool {
        text.len() == 17
            && text
                .bytes()
                .zip("dddd-dd-dd dd:ddZ".bytes())
                .all(|(have, want)| {
                    if want == b'd' {
                        have.is_ascii_digit()
                    } else {
                        have == want
                    }
                })
    }

    #[test]
    fn a_malformed_line_is_rejected_and_nothing_is_written() {
        let (state, root) = state("append");
        let area = state.grant(&NotesAppend::effect()).unwrap().unwrap();
        let mut notes = NotesAppend::new(area);

        for bad in ["", "   ", "one\ntwo"] {
            let result = notes.call(&json!({ "text": bad }));
            assert!(matches!(result, Err(CapError::Invalid(_))));
        }
        let before = llisp_core::timestamp(llisp_core::now());
        notes
            .call(&json!({ "text": "front door: courier" }))
            .unwrap();
        let after = llisp_core::timestamp(llisp_core::now());

        // One line, stamped by the shell's clock, not by the caller.
        let written = std::fs::read_to_string(root.join("notes").join(FILE)).unwrap();
        let (stamp, text) = written.split_at(17);
        assert!(is_a_timestamp(stamp), "{stamp}");
        assert!(stamp == before || stamp == after, "{stamp}");
        assert_eq!(text, " front door: courier\n");
    }

    #[test]
    fn reading_gives_the_most_recent_lines_oldest_first() {
        let (state, _) = state("read");
        let mut capabilities = load(&state).unwrap();
        let names: Vec<String> = capabilities
            .iter()
            .map(|capability| capability.spec().id.to_string())
            .collect();
        assert_eq!(names, ["notes.append@1", "notes.read@1"]);
        let mut read = capabilities.pop().unwrap();
        let mut append = capabilities.pop().unwrap();
        assert_eq!(read.spec().effects, [Effect::Read("notes".to_string())]);

        // Nothing noted yet: no file, and an empty list.
        let empty = read.call(&json!({})).unwrap();
        assert_eq!(empty.value, json!({ "lines": [] }));

        for n in 1..=25 {
            append
                .call(&json!({ "text": format!("note {n}") }))
                .unwrap();
        }
        let texts = |result: CapResult| -> Vec<String> {
            result.value["lines"]
                .as_array()
                .unwrap()
                .iter()
                .map(|line| {
                    let (stamp, text) = line.as_str().unwrap().split_at(17);
                    assert!(is_a_timestamp(stamp), "{stamp}");
                    text.trim_start().to_string()
                })
                .collect()
        };
        let default = texts(read.call(&json!({})).unwrap());
        assert_eq!(default.len(), 20);
        assert_eq!(
            (default[0].as_str(), default[19].as_str()),
            ("note 6", "note 25")
        );
        let two = texts(read.call(&json!({ "last": 2 })).unwrap());
        assert_eq!(two, ["note 24", "note 25"]);
        let all = texts(read.call(&json!({ "last": 100 })).unwrap());
        assert_eq!(all.len(), 25);

        for bad in [json!(0), json!(101), json!(-1), json!(1.5), json!("2")] {
            let result = read.call(&json!({ "last": bad }));
            assert!(matches!(result, Err(CapError::Invalid(_))));
        }
    }
}
