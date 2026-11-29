//! The evaluation suite. Kernel work and model changes are measured on the
//! device instead of guessed, and a decoding trick lands only if a suite
//! shows a win.
//!
//! Each result is JSON stamped with the device, build and model hash, so any
//! two builds can be compared. Two suites run today: kernel correctness, on
//! generated weights, and model tensors, which holds the same kernels to
//! the same reference on the tensors of a real GGUF file and reports how
//! much of that file has a kernel. The rest come with step 4 of the build
//! plan, before the runtime, so every kernel is written against a suite.

pub mod kernels;
pub mod model;
pub mod reference;

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Suite {
    /// The same greedy tokens as the reference build. The first gate.
    ModelParity,
    KernelCorrectness,
    /// The kernels on a real model file's own tensors.
    ModelTensors,
    Placement,
    LayerProfile,
    Benchmarks,
    Multimodal,
    TaskReplay,
}

impl Suite {
    pub const ALL: [Suite; 8] = [
        Suite::ModelParity,
        Suite::KernelCorrectness,
        Suite::ModelTensors,
        Suite::Placement,
        Suite::LayerProfile,
        Suite::Benchmarks,
        Suite::Multimodal,
        Suite::TaskReplay,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Suite::ModelParity => "model-parity",
            Suite::KernelCorrectness => "kernel-correctness",
            Suite::ModelTensors => "model-tensors",
            Suite::Placement => "placement",
            Suite::LayerProfile => "layer-profile",
            Suite::Benchmarks => "benchmarks",
            Suite::Multimodal => "multimodal",
            Suite::TaskReplay => "task-replay",
        }
    }

    /// The question this suite answers.
    pub fn answers(self) -> &'static str {
        match self {
            Suite::ModelParity => {
                "Does the runtime produce the same greedy tokens as the reference build?"
            }
            Suite::KernelCorrectness => {
                "Does each kernel match a reference within tolerance, for every shape and type?"
            }
            Suite::ModelTensors => {
                "Does each kernel decode a model file's own tensors as the reference does, and how much of the file has a kernel?"
            }
            Suite::Placement => "Which layers run on the GPU, which fall back to the CPU, and why?",
            Suite::LayerProfile => "Where do time and memory go, per layer, in prefill and decode?",
            Suite::Benchmarks => {
                "Prefill and generation tokens/s from depth 0 to 32,768, and peak memory?"
            }
            Suite::Multimodal => {
                "Tokens per image or clip, encoder time, and quality against the native path?"
            }
            Suite::TaskReplay => {
                "The same notes on a recorded day of events, in how many turns and seconds?"
            }
        }
    }
}

/// What a result is stamped with, so two builds can be compared.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Stamp {
    pub device: String,
    pub build: String,
    pub model_hash: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Report {
    pub suite: Suite,
    pub stamp: Stamp,
    pub passed: bool,
    /// The suite's own measurements.
    pub results: Value,
}
