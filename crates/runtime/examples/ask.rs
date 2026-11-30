//! Asks the model one question through the engine interface.
//!
//! usage: ask <model.gguf> <question> [max tokens]

use std::{io::Write, time::Instant};

use llisp_engine::{Engine, GenerateRequest, ModelRef, Piece, Role, Sampling, Segment};
use llisp_runtime::EdgeRuntime;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: ask <model.gguf> <question> [max tokens]");
        std::process::exit(2);
    }
    let max_tokens = args.get(3).and_then(|n| n.parse().ok()).unwrap_or(256);
    let mut engine = EdgeRuntime::new();
    let started = Instant::now();
    engine
        .load(&ModelRef {
            name: "inkling-2-mini".to_string(),
            path: Some(args[1].clone().into()),
            projector: None,
        })
        .expect("the model loads");
    println!("loaded in {:.1} s", started.elapsed().as_secs_f32());

    let mut context = vec![
        Segment::new(Role::Prefix, "You are a helpful assistant. Answer briefly."),
        Segment::new(Role::User, args[2].clone()),
    ];
    for round in 0..2 {
        let started = Instant::now();
        let turn = engine
            .generate(
                &GenerateRequest {
                    context: &context,
                    sampling: Sampling::default(),
                    max_tokens,
                    grammar: None,
                },
                &mut |piece| {
                    if let Piece::Text(text) = piece {
                        print!("{text}");
                        let _ = std::io::stdout().flush();
                    }
                },
            )
            .expect("a turn");
        let seconds = started.elapsed().as_secs_f32();
        println!(
            "\n[{} in ({} cached), {} out, {seconds:.1} s, {:.2} tokens/s]",
            turn.tokens_in,
            turn.tokens_cached,
            turn.tokens_out,
            (turn.tokens_in - turn.tokens_cached + turn.tokens_out) as f32 / seconds
        );
        if round == 0 {
            if let llisp_engine::Output::Text(text) = turn.output {
                context.push(Segment::new(Role::Model, text));
            }
            context.push(Segment::new(Role::User, "Say that again in five words."));
        }
    }
}
