//! Runs a recorded prompt through the model and compares every stage with
//! what the reference recorded for it.
//!
//! usage: parity <model.gguf> <recording directory> [max tokens]
//!
//! A recording directory holds `manifest.json`, `logits_plain.bin` and
//! `tensors/`, as the reference recorder writes them.

use std::{collections::HashMap, fs, path::Path, time::Instant};

use llisp_runtime::model::{Input, Model, State};
use serde_json::Value;

fn floats(path: &Path) -> Vec<f32> {
    let bytes = fs::read(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

/// (largest absolute difference, that over the reference's RMS).
fn compare(ours: &[f32], theirs: &[f32]) -> (f32, f32) {
    let max = ours
        .iter()
        .zip(theirs)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let rms = (theirs.iter().map(|&v| f64::from(v * v)).sum::<f64>() / theirs.len() as f64).sqrt();
    (max, max / (rms as f32).max(1e-12))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: parity <model.gguf> <recording directory> [max tokens]");
        std::process::exit(2);
    }
    let dir = Path::new(&args[2]);
    let manifest: Value =
        serde_json::from_slice(&fs::read(dir.join("manifest.json")).expect("manifest.json"))
            .expect("manifest.json is JSON");
    let mut tokens: Vec<u32> = manifest["prompt_tokens"]
        .as_array()
        .expect("prompt_tokens")
        .iter()
        .map(|id| id.as_u64().expect("a token id") as u32)
        .collect();
    let recorded = tokens.len();
    if let Some(limit) = args.get(3).and_then(|n| n.parse::<usize>().ok()) {
        tokens.truncate(limit);
    }

    let started = Instant::now();
    let model = Model::open(&args[1]).expect("the model loads");
    println!("loaded in {:.1} s", started.elapsed().as_secs_f32());

    let mut state = State::new(&model);
    let mut traced: HashMap<(String, i32), Vec<f32>> = HashMap::new();
    let mut hidden = Vec::new();
    let started = Instant::now();
    for &id in &tokens {
        let mut trace = |name: &str, slot: i32, values: &[f32]| {
            traced
                .entry((name.to_string(), slot))
                .or_default()
                .extend_from_slice(values);
        };
        hidden.push(model.step(&mut state, Input::Token(id), Some(&mut trace)));
        if hidden.len().is_multiple_of(100) {
            println!(
                "  {} positions at {:.1} s",
                hidden.len(),
                started.elapsed().as_secs_f32()
            );
        }
    }
    println!(
        "{} positions in {:.1} s",
        tokens.len(),
        started.elapsed().as_secs_f32()
    );

    // Stage by stage, in the order the reference evaluated them.
    let mut worst: HashMap<String, (f32, f32, i32)> = HashMap::new();
    let mut order: Vec<String> = Vec::new();
    let empty = Vec::new();
    for tensor in manifest["tensors"].as_array().unwrap_or(&empty) {
        let stem = tensor["stem"].as_str().unwrap_or_default();
        let slot = tensor["slot"].as_i64().unwrap_or(-1) as i32;
        if tensor["occ"].as_u64() != Some(0) || tensor["dtype"].as_str() != Some("f32") {
            continue;
        }
        let Some(ours) = traced.get(&(stem.to_string(), slot)) else {
            continue;
        };
        let theirs = floats(&dir.join(tensor["file"].as_str().expect("a file")));
        let per = theirs.len() / recorded;
        let theirs = &theirs[..per * tokens.len()];
        if ours.len() != theirs.len() {
            println!(
                "{stem}-{slot}: {} values, the reference has {}",
                ours.len(),
                theirs.len()
            );
            continue;
        }
        let (max, relative) = compare(ours, theirs);
        if std::env::var_os("PARITY_VERBOSE").is_some() {
            println!("{stem:>24} slot {slot:>2}  max {max:.3e}  rel {relative:.3e}");
        }
        let entry = worst.entry(stem.to_string()).or_insert_with(|| {
            order.push(stem.to_string());
            (0.0, 0.0, slot)
        });
        if relative > entry.1 {
            *entry = (max, relative, slot);
        }
    }
    println!("worst case per stage (max abs, relative to the reference's RMS, slot):");
    for stem in &order {
        let (max, relative, slot) = worst[stem];
        println!("{stem:>24}  max {max:.3e}  rel {relative:.3e}  slot {slot}");
    }

    let positions: Vec<usize> = manifest["logits_positions"]
        .as_array()
        .map(|rows| {
            rows.iter()
                .map(|p| p.as_u64().unwrap_or(0) as usize)
                .collect()
        })
        .unwrap_or_default();
    let reference = floats(&dir.join("logits_plain.bin"));
    let vocab = model.hp.vocab;
    let mut agree = 0;
    let mut checked = 0;
    let mut worst_logit = 0.0f32;
    for (row, &position) in positions.iter().enumerate() {
        if position >= tokens.len() {
            continue;
        }
        let ours = model.logits(&hidden[position]);
        let theirs = &reference[row * vocab..(row + 1) * vocab];
        let argmax = |v: &[f32]| {
            v.iter()
                .enumerate()
                .fold((0, f32::NEG_INFINITY), |best, (i, &x)| {
                    if x > best.1 { (i, x) } else { best }
                })
                .0
        };
        checked += 1;
        agree += usize::from(argmax(&ours) == argmax(theirs));
        worst_logit = worst_logit.max(compare(&ours, theirs).0);
    }
    println!(
        "logits: {agree} of {checked} positions pick the same token; largest difference {worst_logit:.3e}"
    );
}
