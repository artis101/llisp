use std::collections::{BTreeSet, VecDeque};

use crate::{
    Description, Engine, EngineError, GenerateRequest, ModelRef, Output, PrefixCache, Result,
    Segment, Turn,
};

/// An engine that replays a script. It lets the harness be built and tested
/// before any real engine exists, and stands in for one in the demo.
#[derive(Debug, Default)]
pub struct MockEngine {
    script: VecDeque<Output>,
    model: Option<String>,
    prefix_cache: bool,
    saved: BTreeSet<String>,
    /// Number of context segments seen by each `generate` call.
    pub seen: Vec<usize>,
}

impl MockEngine {
    pub const NAME: &'static str = "mock";

    /// Required operations only.
    pub fn new(script: impl IntoIterator<Item = Output>) -> Self {
        MockEngine {
            script: script.into_iter().collect(),
            ..MockEngine::default()
        }
    }

    /// Also offer the optional prefix cache.
    pub fn with_prefix_cache(mut self) -> Self {
        self.prefix_cache = true;
        self
    }
}

impl Engine for MockEngine {
    fn describe(&self) -> Description {
        Description {
            engine: Self::NAME.to_string(),
            model: self.model.clone(),
            context_len: 65_536,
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

    fn tokenize(&self, text: &str) -> Result<Vec<u32>> {
        Ok((0u32..).take(text.split_whitespace().count()).collect())
    }

    fn generate(
        &mut self,
        request: &GenerateRequest<'_>,
        on_text: &mut dyn FnMut(&str),
    ) -> Result<Turn> {
        if self.model.is_none() {
            return Err(EngineError::NotLoaded);
        }
        self.seen.push(request.context.len());
        let output = self
            .script
            .pop_front()
            .ok_or_else(|| EngineError::Backend("the mock's script ran out".to_string()))?;
        let count = |text: &str| text.split_whitespace().count() as u32;
        let tokens_out = match &output {
            Output::Text(text) => {
                on_text(text);
                count(text)
            }
            Output::Call(call) => count(&call.args.to_string()) + 1,
        };
        Ok(Turn {
            output,
            tokens_in: request.context.iter().map(|s| count(&s.text)).sum(),
            tokens_out,
            tokens_cached: 0,
        })
    }

    fn prefix_cache(&mut self) -> Option<&mut dyn PrefixCache> {
        if self.prefix_cache { Some(self) } else { None }
    }
}

impl PrefixCache for MockEngine {
    fn save(&mut self, key: &str, _prefix: &[Segment]) -> Result<()> {
        self.saved.insert(key.to_string());
        Ok(())
    }

    fn restore(&mut self, key: &str) -> Result<bool> {
        Ok(self.saved.contains(key))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Fallback, Optional};

    #[test]
    fn an_engine_without_an_operation_reports_its_fallback() {
        let mut bare = MockEngine::new([]);
        for operation in Optional::ALL {
            assert!(!bare.supports(operation));
        }
        assert_eq!(Optional::PrefixCache.fallback(), Fallback::PrefillEveryRun);

        let mut cached = MockEngine::new([]).with_prefix_cache();
        assert!(cached.supports(Optional::PrefixCache));
        assert!(!cached.supports(Optional::ImageInput));
    }
}
