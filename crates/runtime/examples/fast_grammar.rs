//! Holds the fast paths of grammar-constrained generation to the slow
//! path: the same turns, under the grammars the shell builds, with the
//! fast paths off and on, greedy and sampled with fixed seeds. Every pair
//! must give the same tokens; the times and the share of forced tokens
//! are printed.
//!
//! `bits` first holds a batch of positions evaluated together to the same
//! positions one at a time, and the allowed rows of the output head to
//! the whole head, bit for bit.
//!
//! usage: fast_grammar <model.gguf> [bits | turns | all] [max tokens] [scenarios]

use std::time::Instant;

use llisp_core::{CapId, CapabilitySpec};
use llisp_engine::{Engine, GenerateRequest, Grammar, ModelRef, Role, Sampling, Segment};
use llisp_runtime::{
    EdgeRuntime, GenerationStats,
    model::{Head, Input, Model, State},
    tokenizer::Tokenizer,
};

/// The capabilities the shell's plugins and channels offer, as its
/// prefix lists them.
const CAPABILITIES: [(&str, &str, &str); 4] = [
    ("camera.list", "", "List the cameras by name."),
    (
        "camera.snapshot",
        "camera: string",
        "Take one frame from a camera.",
    ),
    (
        "notes.append",
        "text: string",
        "Append one line to the notes.",
    ),
    (
        "notes.read",
        "last?: integer",
        "Read the most recent lines of the notes, oldest first. `last` is how many: 10 if absent, at most 100.",
    ),
];

/// The shell's own words on calling, as its prefix ends.
const CALLING: &str = "\nTo call a capability, reply with exactly one JSON object and nothing else: \
{\"capability\":\"<name>\",\"args\":{...}}, where args holds the arguments by name, \
or {} when there are none. Its result arrives as the next message. \
When you have what you need, reply in plain text.\n";

fn prefix() -> String {
    let prompt = include_str!("../../../config/prompt.md");
    let mut prefix = prompt.replace("{{", "").replace("}}", "");
    prefix.push_str("\n\nCapabilities:\n");
    for (name, args, summary) in CAPABILITIES {
        prefix.push_str(&format!("- {name}({args}): {summary}\n"));
    }
    prefix.push_str(CALLING);
    prefix
}

/// The grammar the shell builds for a policy that grants `names`.
fn grammar(names: &[&str]) -> Grammar {
    let specs: Vec<CapabilitySpec> = names
        .iter()
        .map(|name| CapabilitySpec {
            id: CapId::new(name, 1),
            summary: String::new(),
            args: Default::default(),
            result: Default::default(),
            effects: Vec::new(),
            cost: Default::default(),
        })
        .collect();
    let refs: Vec<&CapabilitySpec> = specs.iter().collect();
    Grammar::for_capabilities(&refs)
}

/// A message as the shell puts it in the context: a header naming what
/// it may call, then the message, and what came of it so far.
struct Scenario {
    name: &'static str,
    grants: &'static [&'static str],
    after: &'static [(Role, &'static str)],
}

const ALL: &[&str] = &[
    "camera.list",
    "camera.snapshot",
    "notes.append",
    "notes.read",
];
const EVENT: &[&str] = &["camera.snapshot", "notes.append"];

const SCENARIOS: &[Scenario] = &[
    Scenario {
        name: "ask-notes",
        grants: ALL,
        after: &[(Role::User, "What happened today? Look at the last 5 notes.")],
    },
    Scenario {
        name: "event-snapshot",
        grants: EVENT,
        after: &[(
            Role::User,
            "Camera event: motion detected on camera cabin-porch at 14:02.",
        )],
    },
    Scenario {
        name: "event-note",
        grants: EVENT,
        after: &[
            (
                Role::User,
                "Camera event: motion detected on camera cabin-porch at 14:02.",
            ),
            (
                Role::Model,
                r#"{"capability":"camera.snapshot","args":{"camera":"cabin-porch"}}"#,
            ),
            (
                Role::Result,
                r#"{"ok":true,"frame":"a deer is standing on the lawn in front of the porch, no people"}"#,
            ),
        ],
    },
    Scenario {
        name: "ask-cameras",
        grants: &["camera.list"],
        after: &[(Role::User, "Which cameras do you have?")],
    },
    Scenario {
        name: "timer-note",
        grants: &["notes.append"],
        after: &[(
            Role::User,
            "Timer tick, 18:00. Append the evening note: all quiet at the home and the cabin.",
        )],
    },
    Scenario {
        name: "answer-only",
        grants: &[],
        after: &[(Role::User, "Say hello to the owner in one sentence.")],
    },
];

fn context(scenario: &Scenario) -> Vec<Segment> {
    let names = scenario.grants.join(", ");
    let mut segments = vec![
        Segment::new(Role::Prefix, prefix()),
        Segment::new(Role::Header, format!("This message may call: {names}.")),
    ];
    for &(role, text) in scenario.after {
        segments.push(Segment::new(role, text));
    }
    segments
}

/// The bits of a batch against one position at a time, and of the
/// allowed rows against the whole head.
fn bits(path: &str) {
    let tokenizer = Tokenizer::open(path).expect("the tokenizer loads");
    let model = Model::open(path).expect("the model loads");
    // Past the windowed layers' 1024 positions, where a batch and a
    // single position see different stretches of the cache.
    let mut prompt = Vec::new();
    while prompt.len() < 1100 {
        prompt.extend(tokenizer.tokenize(prefix(), false));
    }
    prompt.truncate(1100);
    let run = tokenizer.tokenize(
        r#"{"capability":"notes.append","args":{"text":"14:02 cabin-porch: a deer on the lawn"}}"#,
        false,
    );
    let inputs = |ids: &[u32]| ids.iter().map(|&id| Input::Token(id)).collect::<Vec<_>>();
    // One state, taken back to the end of the prompt for each variant.
    let mut state = State::new(&model);
    model.steps(&mut state, &inputs(&prompt));
    let start = state.mark();
    let same = |a: &[f32], b: &[f32]| {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    };
    let mut failed = 0;
    let after = Input::Token(run[0]);
    for k in 1..=12usize {
        let tokens = &run[..k.min(run.len())];
        assert!(state.rewind(&start));
        let mut scores = Vec::new();
        let mut hidden = Vec::new();
        for &id in tokens {
            (hidden, scores) = model.step_scored(&mut state, Input::Token(id));
        }
        // And one more position, from what each way left in the cache.
        let (one_next, _) = model.step_scored(&mut state, after);
        assert!(state.rewind(&start));
        let (batch_hidden, batch_scores) =
            model.steps_scored(&mut state, &inputs(tokens), Head::All);
        let batch_scores = batch_scores.expect("scores");
        let (many_next, _) = model.step_scored(&mut state, after);
        let ok = same(&hidden, &batch_hidden)
            && same(&scores, &batch_scores)
            && same(&one_next, &many_next);
        failed += usize::from(!ok);
        println!(
            "batch of {k:2} at position {}: hidden, scores and the next position {}",
            prompt.len(),
            if ok { "bit for bit equal" } else { "DIFFER" }
        );
    }
    // Rows: every pattern of ids, runs of consecutive ones among them.
    assert!(state.rewind(&start));
    let (_, all) = model.step_scored(&mut state, after);
    let sets: [Vec<u32>; 5] = [
        vec![1],
        vec![0, 1, 2, 3, 200_057],
        (15..25).chain([90, 92, 1000, 1001]).collect(),
        (0..4096).map(|i| i * 48 + 7).collect(),
        (100_000..104_096).collect(),
    ];
    let mut worst = 0.0f32;
    for ids in &sets {
        assert!(state.rewind(&start));
        let (_, rows) = model.steps_scored(&mut state, &[after], Head::Rows(ids));
        let rows = rows.expect("scores");
        let expected: Vec<f32> = ids.iter().map(|&id| all[id as usize]).collect();
        for (a, b) in rows.iter().zip(&expected) {
            worst = worst.max((a - b).abs());
        }
        let ok = same(&rows, &expected);
        failed += usize::from(!ok);
        println!(
            "{} rows of the head: {}",
            ids.len(),
            if ok {
                "bit for bit the whole head's"
            } else {
                "DIFFER"
            }
        );
    }
    // What the head costs: all of it, and some rows.
    let repeat = 8;
    let time = |state: &mut State, tokens: &[u32], head: Head| {
        let mut took = Vec::new();
        for _ in 0..repeat {
            assert!(state.rewind(&start));
            let started = Instant::now();
            model.steps_scored(state, &inputs(tokens), head);
            took.push(started.elapsed().as_secs_f64());
        }
        took.sort_by(f64::total_cmp);
        took[repeat / 2] * 1e3
    };
    let whole = time(&mut state, &run[..1], Head::All);
    let none = time(&mut state, &run[..1], Head::Skip);
    println!("one position: {whole:.1} ms with the whole head, {none:.1} ms with none (medians)");
    for ids in &sets {
        let some = time(&mut state, &run[..1], Head::Rows(ids));
        println!(
            "one position with {} rows of the head: {some:.1} ms",
            ids.len()
        );
    }
    for k in [1usize, 2, 4, 6, 8, 12] {
        let took = time(&mut state, &run[..k], Head::All);
        println!("a run of {k:2} positions with the whole head after: {took:.1} ms");
    }
    println!("largest difference in rows: {worst}");
    assert_eq!(failed, 0, "{failed} comparisons differ");
}

struct Totals {
    stats: GenerationStats,
    seconds: f64,
}

fn turns(path: &str, max_tokens: u32, only: Option<&str>) {
    let mut engine = EdgeRuntime::new();
    engine
        .load(&ModelRef {
            name: "inkling-2-mini".to_string(),
            path: Some(path.into()),
            projector: None,
        })
        .expect("the model loads");
    let warm = [Segment::new(Role::Prefix, prefix())];
    engine
        .prefix_cache()
        .expect("the engine keeps a prefix")
        .save("warm", &warm)
        .expect("the prefix is evaluated");
    let samplings = [
        Sampling::default(),
        Sampling {
            temperature: 0.7,
            seed: 7,
        },
    ];
    let mut differ = 0;
    // Index 0 off, 1 on: the turns' bound parts, summed.
    let mut totals: [Totals; 2] = std::array::from_fn(|_| Totals {
        stats: GenerationStats::default(),
        seconds: 0.0,
    });
    for scenario in SCENARIOS
        .iter()
        .filter(|s| only.is_none_or(|only| only.split(',').any(|n| n == s.name)))
    {
        let context = context(scenario);
        let grammar = grammar(scenario.grants);
        for sampling in &samplings {
            let mut runs: Vec<(bool, Vec<u32>, String)> = Vec::new();
            // Greedy twice each way, which also shows the slow path
            // repeats itself; a sampled turn once each way.
            let order: &[bool] = if sampling.temperature > 0.0 {
                &[false, true]
            } else {
                &[false, true, false, true]
            };
            for &fast in order {
                engine.set_fast_paths(fast);
                let started = Instant::now();
                let turn = engine
                    .generate(
                        &GenerateRequest {
                            context: &context,
                            sampling: *sampling,
                            max_tokens,
                            grammar: Some(&grammar),
                        },
                        &mut |_| {},
                    )
                    .expect("a turn");
                let seconds = started.elapsed().as_secs_f64();
                let generation = engine.last_generation().expect("loaded").clone();
                let stats = &generation.stats;
                let total = &mut totals[usize::from(fast)];
                total.seconds += seconds;
                total.stats.tokens += stats.tokens;
                total.stats.bound += stats.bound;
                total.stats.bound_time += stats.bound_time;
                total.stats.forced += stats.forced;
                total.stats.runs += stats.runs;
                total.stats.longest = total.stats.longest.max(stats.longest);
                total.stats.narrow += stats.narrow;
                total.stats.batches += stats.batches;
                total.stats.batched += stats.batched;
                println!(
                    "{:15} T={} seed {} fast {:5}: {:3} tokens in {seconds:5.1} s; {:3} under the grammar in {:5.2} s ({:5.1}/s), {:3} forced in {:2} runs (longest {}), {:3} narrow; {:?}",
                    scenario.name,
                    sampling.temperature,
                    sampling.seed,
                    fast,
                    stats.tokens,
                    stats.bound,
                    stats.bound_time.as_secs_f64(),
                    stats.bound as f64 / stats.bound_time.as_secs_f64().max(1e-9),
                    stats.forced,
                    stats.runs,
                    stats.longest,
                    stats.narrow,
                    turn.output,
                );
                runs.push((fast, generation.tokens, format!("{:?}", turn.output)));
            }
            let first = &runs[0].1;
            for (fast, tokens, _) in &runs[1..] {
                if tokens != first {
                    differ += 1;
                    let at = tokens.iter().zip(first).take_while(|(a, b)| a == b).count();
                    println!(
                        "  DIFFER (fast {fast}): first difference at token {at} of {} / {}",
                        tokens.len(),
                        first.len()
                    );
                }
            }
            if runs.iter().all(|(_, tokens, _)| tokens == first) {
                println!("  same {} tokens in all {} runs", first.len(), runs.len());
            }
        }
    }
    for (label, total) in ["off", "on"].iter().zip(&totals) {
        let s = &total.stats;
        println!(
            "fast paths {label}: {} tokens in {:.1} s; under the grammar {} tokens in {:.2} s = {:.2} tokens/s; forced {} ({:.1}%) in {} runs, longest {}; narrow {}; {} runs through the model holding {} positions",
            s.tokens,
            total.seconds,
            s.bound,
            s.bound_time.as_secs_f64(),
            s.bound as f64 / s.bound_time.as_secs_f64().max(1e-9),
            s.forced,
            100.0 * s.forced as f64 / s.bound.max(1) as f64,
            s.runs,
            s.longest,
            s.narrow,
            s.batches,
            s.batched,
        );
    }
    assert_eq!(differ, 0, "{differ} runs gave other tokens");
    println!("every run gave the same tokens");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: fast_grammar <model.gguf> [bits | turns | all] [max tokens] [scenarios]");
        std::process::exit(2);
    }
    let what = args.get(2).map_or("all", String::as_str);
    let max_tokens = args.get(3).and_then(|n| n.parse().ok()).unwrap_or(256);
    if matches!(what, "bits" | "all") {
        bits(&args[1]);
    }
    if matches!(what, "turns" | "all") {
        turns(&args[1], max_tokens, args.get(4).map(String::as_str));
    }
}
