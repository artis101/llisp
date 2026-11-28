use crate::{Description, Engine, EngineError, GenerateRequest, ModelRef, Result, Turn};

/// An OpenAI- or Anthropic-compatible endpoint: a llama-server on the Mac
/// mini, a bigger model on another machine, or a hosted API.
///
/// Required operations only, so every optional operation takes its fallback.
/// Step 1 of the build plan fills this in; today it only describes itself.
#[derive(Debug, Clone)]
pub struct RemoteEngine {
    pub base_url: String,
    pub model: Option<String>,
}

impl RemoteEngine {
    pub const NAME: &'static str = "remote";

    pub fn new(base_url: impl Into<String>) -> Self {
        RemoteEngine {
            base_url: base_url.into(),
            model: None,
        }
    }
}

impl Engine for RemoteEngine {
    fn describe(&self) -> Description {
        Description {
            engine: Self::NAME.to_string(),
            model: self.model.clone(),
            context_len: 0,
            slots: 1,
            memory_bytes: 0,
        }
    }

    fn load(&mut self, model: &ModelRef) -> Result<()> {
        self.model = Some(model.name.clone());
        Ok(())
    }

    fn unload(&mut self) -> Result<()> {
        self.model = None;
        Ok(())
    }

    fn tokenize(&self, _text: &str) -> Result<Vec<u32>> {
        Err(EngineError::NotImplemented("remote tokenize"))
    }

    fn generate(
        &mut self,
        _request: &GenerateRequest<'_>,
        _on_text: &mut dyn FnMut(&str),
    ) -> Result<Turn> {
        Err(EngineError::NotImplemented("remote generate"))
    }
}
