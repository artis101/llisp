//! Times evaluation as the context grows: a recorded prompt's tokens,
//! repeated to the length asked for, in batches, with the rate over each
//! stretch; then some positions one at a time, as generation runs.
//!
//! usage: long <model.gguf> <recording directory> <positions>

use std::{fs, path::Path, time::Instant};

use llisp_runtime::model::{Input, Model, State};
use serde_json::Value;

const STRETCH: usize = 512;
const SINGLE: usize = 30;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: long <model.gguf> <recording directory> <positions>");
        std::process::exit(2);
    }
    let manifest: Value = serde_json::from_slice(
        &fs::read(Path::new(&args[2]).join("manifest.json")).expect("manifest.json"),
    )
    .expect("manifest.json is JSON");
    let tokens: Vec<u32> = manifest["prompt_tokens"]
        .as_array()
        .expect("prompt_tokens")
        .iter()
        .map(|id| id.as_u64().expect("a token id") as u32)
        .collect();
    let length: usize = args[3].parse().expect("a number of positions");
    let model = Model::open(&args[1]).expect("the model loads");
    let inputs: Vec<Input> = tokens
        .iter()
        .cycle()
        .take(length)
        .map(|&id| Input::Token(id))
        .collect();
    let single = |state: &mut State| {
        let started = Instant::now();
        for &input in inputs.iter().take(SINGLE) {
            model.step(state, input, None);
        }
        println!(
            "at {:5}: {:5.1} positions/s one at a time",
            state.pos(),
            SINGLE as f32 / started.elapsed().as_secs_f32()
        );
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        llisp_runtime::gpu::print_profile();
    };
    single(&mut State::new(&model));
    let mut state = State::new(&model);
    for stretch in inputs.chunks(STRETCH) {
        let started = Instant::now();
        model.steps(&mut state, stretch);
        println!(
            "to {:5}: {:5.1} positions/s in batches",
            state.pos(),
            stretch.len() as f32 / started.elapsed().as_secs_f32()
        );
    }
    single(&mut state);
}
