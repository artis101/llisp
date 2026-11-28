use llisp_core::digest;

/// The one system prompt. It names capabilities as `{{camera.snapshot}}`,
/// so the shell can check at load that every name is real instead of the
/// model finding out mid-run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Prompt {
    source: String,
}

impl Prompt {
    pub fn new(source: impl Into<String>) -> Self {
        Prompt {
            source: source.into(),
        }
    }

    /// Every capability name the prompt refers to.
    pub fn names(&self) -> Vec<&str> {
        let mut names = Vec::new();
        let mut rest = self.source.as_str();
        while let Some(open) = rest.find("{{") {
            let after = &rest[open + 2..];
            let Some(close) = after.find("}}") else { break };
            names.push(after[..close].trim());
            rest = &after[close + 2..];
        }
        names
    }

    /// The text the model reads, with the reference marks removed.
    pub fn render(&self) -> String {
        self.source.replace("{{", "").replace("}}", "")
    }

    /// Identifies this prompt version in audit records and prefix cache keys.
    pub fn hash(&self) -> String {
        digest(self.source.as_bytes())
    }
}
