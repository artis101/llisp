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

pub mod chat;
pub mod device;
pub mod engine;
pub mod gguf;
#[cfg(target_os = "macos")]
pub mod gpu;
#[cfg(target_os = "linux")]
#[path = "cuda.rs"]
pub mod gpu;
pub mod memory;
#[cfg(target_os = "macos")]
pub mod metal;
pub mod model;
pub mod quant;
pub mod sample;
pub mod tokenizer;
pub mod vision;

pub use device::{Buffer, DeviceLayer, WeightFormat};
pub use engine::{EdgeRuntime, Embedder, Generation, GenerationStats};
