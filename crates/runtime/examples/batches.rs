//! Holds batched evaluation to evaluation one position at a time: the
//! same recorded prompt both ways, with the final hidden state compared
//! bit for bit wherever a batch ends, and the time each way.
//!
//! usage: batches <model.gguf> <recording directory> [max tokens]

use std::{fs, path::Path, time::Instant};

use llisp_runtime::model::{Input, Model, State};
use serde_json::Value;

/// The largest difference between two states, over the second's RMS.
fn apart(ours: &[f32], theirs: &[f32]) -> f32 {
    let max = ours
        .iter()
        .zip(theirs)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let rms = (theirs.iter().map(|&v| f64::from(v * v)).sum::<f64>() / theirs.len() as f64).sqrt();
    max / (rms as f32).max(1e-12)
}

/// Batch sizes, taken in turn: odd ones, single positions and full ones.
const SIZES: [usize; 10] = [1, 2, 3, 7, 16, 33, 64, 5, 200, 256];

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: batches <model.gguf> <recording directory> [max tokens]");
        std::process::exit(2);
    }
    let manifest: Value = serde_json::from_slice(
        &fs::read(Path::new(&args[2]).join("manifest.json")).expect("manifest.json"),
    )
    .expect("manifest.json is JSON");
    let mut tokens: Vec<u32> = manifest["prompt_tokens"]
        .as_array()
        .expect("prompt_tokens")
        .iter()
        .map(|id| id.as_u64().expect("a token id") as u32)
        .collect();
    if let Some(limit) = args.get(3).and_then(|n| n.parse::<usize>().ok()) {
        tokens.truncate(limit);
    }
    let model = Model::open(&args[1]).expect("the model loads");
    let inputs: Vec<Input> = tokens.iter().map(|&id| Input::Token(id)).collect();
    // One more position after the prompt shows what the batches left
    // behind for the next one.
    let after = Input::Token(tokens[0]);

    let started = Instant::now();
    let mut state = State::new(&model);
    let mut single: Vec<Vec<f32>> = inputs
        .iter()
        .map(|&input| model.step(&mut state, input, None))
        .collect();
    let one_by_one = started.elapsed().as_secs_f32();
    single.push(model.step(&mut state, after, None));
    println!(
        "{} positions one at a time: {:.1} s, {:.1} positions/s",
        tokens.len(),
        one_by_one,
        tokens.len() as f32 / one_by_one
    );

    let mut state = State::new(&model);
    let pick = |hidden: &[f32]| {
        let logits = model.logits(hidden);
        (0..logits.len())
            .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
            .expect("a vocabulary")
    };
    let (mut at, mut batches, mut wrong, mut worst, mut same) = (0, 0, 0, 0.0f32, 0);
    for size in SIZES.iter().cycle() {
        let size = (*size).min(inputs.len() - at);
        if size == 0 {
            break;
        }
        let hidden = model.steps(&mut state, &inputs[at..at + size]);
        at += size;
        batches += 1;
        same += usize::from(pick(&hidden) == pick(&single[at - 1]));
        if hidden != single[at - 1] {
            wrong += 1;
            worst = worst.max(apart(&hidden, &single[at - 1]));
        }
    }
    let next = model.step(&mut state, after, None);
    if next != single[tokens.len()] {
        wrong += 1;
        worst = worst.max(apart(&next, &single[tokens.len()]));
    }
    println!(
        "{batches} batches of mixed sizes: {wrong} differ, by at most {worst:.2e} of the state's RMS; \
         {same} of {batches} pick the same next token"
    );

    let started = Instant::now();
    let mut state = State::new(&model);
    let hidden = model.steps(&mut state, &inputs);
    let batched = started.elapsed().as_secs_f32();
    println!(
        "{} positions in full batches: {:.1} s, {:.1} positions/s, {}",
        tokens.len(),
        batched,
        tokens.len() as f32 / batched,
        if hidden == single[tokens.len() - 1] {
            "the same bits".to_string()
        } else {
            format!(
                "apart by {:.2e} of the state's RMS",
                apart(&hidden, &single[tokens.len() - 1])
            )
        }
    );
    // With LLISP_EXACT a batch is held to the same bits; without it, to
    // the same numbers as closely as single precision keeps them.
    let exact = std::env::var_os("LLISP_EXACT").is_some();
    if (exact && wrong > 0) || worst > 1e-2 {
        std::process::exit(1);
    }
}
