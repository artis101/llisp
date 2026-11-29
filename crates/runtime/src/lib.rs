//! The edge runtime: the project's own engine and the reference for the
//! engine interface. It will implement every optional operation.
//!
//! Rust schedules; it does not compute. Weights, KV cache and activations
//! stay in device memory shared with the CPU, and the kernels in `kernels/`
//! (Metal shaders, CUDA C++) are compiled at build time and called through
//! a [`DeviceLayer`]. Nothing here runs a model yet: this is step 5 of the
//! build plan, and model parity is its first gate. What exists is the Metal
//! device layer with its first kernel, checked by the kernel-correctness
//! suite in `llisp-eval`.

pub mod device;
pub mod gguf;
pub mod memory;
#[cfg(target_os = "macos")]
pub mod metal;

use llisp_engine::{Description, Engine, EngineError, GenerateRequest, ModelRef, Result, Turn};

pub use device::{Buffer, DeviceLayer, WeightFormat};

pub struct EdgeRuntime {
    device: Box<dyn DeviceLayer>,
    model: Option<ModelRef>,
}

impl EdgeRuntime {
    pub const NAME: &'static str = "edge";

    pub fn new(device: Box<dyn DeviceLayer>) -> Self {
        EdgeRuntime {
            device,
            model: None,
        }
    }

    /// The runtime on the device layer this machine has.
    pub fn for_this_device() -> Result<Self> {
        Ok(EdgeRuntime::new(device::for_this_device()?))
    }
}

impl Engine for EdgeRuntime {
    fn describe(&self) -> Description {
        Description {
            engine: Self::NAME.to_string(),
            model: self.model.as_ref().map(|m| m.name.clone()),
            context_len: 65_536,
            slots: 1,
            memory_bytes: 0,
        }
    }

    fn load(&mut self, _model: &ModelRef) -> Result<()> {
        let _ = self.device.name();
        Err(EngineError::NotImplemented("edge runtime: load from GGUF"))
    }

    fn unload(&mut self) -> Result<()> {
        self.model = None;
        Ok(())
    }

    fn tokenize(&self, _text: &str) -> Result<Vec<u32>> {
        Err(EngineError::NotImplemented("edge runtime: tokenizer"))
    }

    fn generate(
        &mut self,
        _request: &GenerateRequest<'_>,
        _on_text: &mut dyn FnMut(&str),
    ) -> Result<Turn> {
        Err(EngineError::NotImplemented("edge runtime: generate"))
    }

    // Each optional operation moves here from its default as it lands:
    // prefix_cache, grammar_decoding, kv_append, pause_resume, image_input,
    // visual_tokens. Slots stay off; the design is one context and a queue.
}
