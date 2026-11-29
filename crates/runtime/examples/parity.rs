//! Runs a recorded prompt through the model and compares every stage with
//! what the reference recorded for it.
//!
//! usage: parity <model.gguf> <recording directory> [max tokens]
//!
//! With PARITY_BATCHED set, the scores are compared again with each
//! position's prefix evaluated in batches.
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

    // Routing: where the experts we chose are not the reference's, and
    // how close a call that was by our own ranking. The chosen experts
    // are traced by the processor's graph (LLISP_HYBRID or LLISP_CPU).
    let n_expert = model.hp.n_expert;
    let used = model.hp.n_expert_used;
    let (mut visits, mut differ) = (0, 0);
    let mut first: HashMap<usize, (i32, f32)> = HashMap::new();
    for tensor in manifest["tensors"].as_array().unwrap_or(&empty) {
        if tensor["stem"].as_str() != Some("ffn_moe_probs") || tensor["occ"].as_u64() != Some(0) {
            continue;
        }
        let slot = tensor["slot"].as_i64().unwrap_or(-1) as i32;
        let (Some(ours), Some(ranked)) = (
            traced.get(&("ffn_moe_topk".to_string(), slot)),
            traced.get(&("ffn_moe_ranked".to_string(), slot)),
        ) else {
            continue;
        };
        let probs = floats(&dir.join(tensor["file"].as_str().expect("a file")));
        let weights = floats(&dir.join(format!("tensors/ffn_moe_weights-{slot}.0.bin")));
        for position in 0..tokens.len() {
            let probs = &probs[position * n_expert..(position + 1) * n_expert];
            let weights = &weights[position * used..(position + 1) * used];
            let mine: Vec<usize> = ours[position * used..(position + 1) * used]
                .iter()
                .map(|&e| e as usize)
                .collect();
            let ranked = &ranked[position * n_expert..(position + 1) * n_expert];
            let theirs: Vec<usize> = (0..n_expert)
                .filter(|&e| weights.contains(&probs[e]))
                .collect();
            visits += 1;
            let extra: Vec<usize> = theirs
                .iter()
                .copied()
                .filter(|e| !mine.contains(e))
                .collect();
            if extra.is_empty() {
                continue;
            }
            differ += 1;
            // Our weakest choice against the best of theirs we left out.
            let weakest = mine
                .iter()
                .map(|&e| ranked[e])
                .fold(f32::INFINITY, f32::min);
            let best = extra
                .iter()
                .map(|&e| ranked[e])
                .fold(f32::NEG_INFINITY, f32::max);
            let entry = first.entry(position).or_insert((slot, weakest - best));
            if slot < entry.0 {
                *entry = (slot, weakest - best);
            }
        }
    }
    if visits > 0 {
        println!(
            "routing: {differ} of {visits} layer visits chose other experts than the reference"
        );
        // A position's later visits follow from its first difference,
        // so that one says how close the call was.
        let mut gaps: Vec<f32> = first.values().map(|entry| entry.1).collect();
        gaps.sort_by(f32::total_cmp);
        if !gaps.is_empty() {
            println!(
                "  {} of {} positions have one; the first, in our ranking of experts, is by a median of \
                 {:.1e}, nine in ten under {:.1e}, the widest {:.1e}",
                gaps.len(),
                tokens.len(),
                gaps[gaps.len() / 2],
                gaps[gaps.len() * 9 / 10],
                gaps[gaps.len() - 1],
            );
        }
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
    // With PARITY_BATCHED, each recorded position's state comes from its
    // whole prefix evaluated in batches, as a prompt is, on a fresh state.
    if std::env::var_os("PARITY_BATCHED").is_some() {
        let inputs: Vec<Input> = tokens.iter().map(|&id| Input::Token(id)).collect();
        for &position in positions.iter().filter(|&&p| p < tokens.len()) {
            let mut state = State::new(&model);
            hidden[position] = model.steps(&mut state, &inputs[..=position]);
        }
        println!("in batches:");
    }
    let vocab = model.hp.vocab;
    let mut agree = 0;
    let mut checked = 0;
    let mut worst_logit = 0.0f32;
    // Each distribution's own top two, and how far apart the two
    // distributions are, in nats.
    let top_two = |v: &[f32]| {
        let mut best = (0, f32::NEG_INFINITY);
        let mut second = f32::NEG_INFINITY;
        for (i, &x) in v.iter().enumerate() {
            if x > best.1 {
                second = best.1;
                best = (i, x);
            } else if x > second {
                second = x;
            }
        }
        (best.0, best.1 - second)
    };
    let log_probs = |v: &[f32]| -> Vec<f64> {
        let top = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f64 = v.iter().map(|&x| f64::from(x - top).exp()).sum();
        v.iter().map(|&x| f64::from(x - top) - sum.ln()).collect()
    };
    let (mut margins, mut divergences) = (Vec::new(), Vec::new());
    for (row, &position) in positions.iter().enumerate() {
        if position >= tokens.len() {
            continue;
        }
        let ours = model.logits(&hidden[position]);
        let theirs = &reference[row * vocab..(row + 1) * vocab];
        let ((mine, my_margin), (their, their_margin)) = (top_two(&ours), top_two(theirs));
        let (p, q) = (log_probs(theirs), log_probs(&ours));
        let divergence: f64 = p.iter().zip(&q).map(|(p, q)| p.exp() * (p - q)).sum();
        checked += 1;
        agree += usize::from(mine == their);
        margins.push(their_margin);
        divergences.push(divergence);
        worst_logit = worst_logit.max(compare(&ours, theirs).0);
        if mine != their {
            // How strongly each side holds its own pick over the other's.
            println!(
                "  position {position}: the reference picks {their} by {:.3} over ours ({mine}), \
                 which is {:.1}% likely to it against {:.1}%; we pick ours by {:.3}; \
                 its top two are {their_margin:.3} apart, ours {my_margin:.3}; KL {divergence:.4}",
                theirs[their] - theirs[mine],
                100.0 * p[mine].exp(),
                100.0 * p[their].exp(),
                ours[mine] - ours[their],
            );
        }
    }
    margins.sort_by(f32::total_cmp);
    divergences.sort_by(f64::total_cmp);
    if !margins.is_empty() {
        println!(
            "the reference's top two are apart by a median of {:.3}; KL from it, in nats: median {:.5}, \
             mean {:.5}, largest {:.4}",
            margins[margins.len() / 2],
            divergences[divergences.len() / 2],
            divergences.iter().sum::<f64>() / divergences.len() as f64,
            divergences[divergences.len() - 1],
        );
    }
    println!(
        "logits: {agree} of {checked} positions pick the same token; largest difference {worst_logit:.3e}"
    );
}
