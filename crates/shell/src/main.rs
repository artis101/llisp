//! The operator's command line. It reads and checks; it does not drive the
//! shell. The only way to use the system is to send it a message.

use std::{error::Error, fs, process::ExitCode};

use llisp::{
    Config, Shell,
    api::ROUTES,
    config::{EngineConfig, Wake},
};
use llisp_channels::Signal;
use llisp_core::ToolCall;
use llisp_engine::{Engine, MockEngine, Optional, Output, RemoteEngine};
use llisp_eval::Suite;
use llisp_runtime::EdgeRuntime;
use serde_json::json;

const USAGE: &str = "\
llisp: the agent harness for an edge device

  llisp check [config]   load the config and report what the shell would run
  llisp demo  [config]   push two messages through the whole path, scripted
  llisp eval             list the evaluation suites

The config defaults to config/llisp.json.";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let config = args.get(1).map_or("config/llisp.json", String::as_str);
    let result = match args.first().map(String::as_str) {
        Some("check") => check(config),
        Some("demo") => demo(config),
        Some("eval") => {
            for suite in Suite::ALL {
                println!("{:<20} {}", suite.name(), suite.answers());
            }
            println!("\nNo suite runs yet.");
            Ok(())
        }
        _ => {
            println!("{USAGE}");
            Ok(())
        }
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("llisp: {error}");
            ExitCode::FAILURE
        }
    }
}

fn engine(config: &Config) -> Box<dyn Engine> {
    match &config.engine {
        EngineConfig::Mock => Box::new(MockEngine::new([])),
        EngineConfig::Remote { base_url, .. } => Box::new(RemoteEngine::new(base_url)),
        EngineConfig::Edge { .. } => Box::new(EdgeRuntime::for_this_device()),
    }
}

/// Load everything the way the shell would at start, and say what it found.
fn check(path: &str) -> Result<(), Box<dyn Error>> {
    let config = Config::read(path)?;
    let engine = engine(&config);
    let mut shell = Shell::load(config, engine)?;
    report(&mut shell);
    println!("\nReady.");
    Ok(())
}

fn report(shell: &mut Shell) {
    let description = shell.describe();
    println!(
        "engine    {} ({})",
        description.engine,
        description.model.as_deref().unwrap_or("no model")
    );
    for operation in Optional::ALL {
        if shell.supports(operation) {
            println!("  {operation:?}: yes");
        } else {
            println!("  {operation:?}: no, so {:?}", operation.fallback());
        }
    }

    println!("\ncapabilities");
    for spec in shell.host().specs() {
        let effects: Vec<String> = spec.effects.iter().map(ToString::to_string).collect();
        let effects = if effects.is_empty() {
            "no effects".to_string()
        } else {
            effects.join(", ")
        };
        println!("  {:<20} {effects}", spec.id.to_string());
    }

    println!("\nchannels");
    for (name, kind, policy) in shell.channels() {
        println!("  {name:<10} kind {kind}; messages run under `{policy}`");
    }

    println!("\npolicies");
    for policy in shell.policies() {
        let capabilities: Vec<&str> = policy
            .capabilities
            .iter()
            .map(|id| id.name.as_str())
            .collect();
        println!(
            "  {:<10} {:?}; may call {}; {} turns, {} calls, {} s",
            policy.id,
            policy.priority,
            capabilities.join(", "),
            policy.limits.turns,
            policy.limits.tool_calls,
            policy.limits.seconds
        );
    }

    println!("\napi (not listening yet)");
    for route in ROUTES {
        println!("  {:<5}{:<28} {}", route.method, route.path, route.does);
    }
}

fn person_at_the_door() -> Signal {
    Signal::new("front-door/e1", "Person at the front door.")
}

/// The whole path with a scripted engine in place of a model: an event on
/// a channel, a duplicate of it, and a question that reaches outside its
/// policy.
fn demo(path: &str) -> Result<(), Box<dyn Error>> {
    let mut config = Config::read(path)?;
    config.engine = EngineConfig::Mock;
    config.state_dir = config.state_dir.join("demo");
    let _ = fs::remove_dir_all(&config.state_dir);
    let Some(channel) = config
        .channels
        .iter()
        .find(|channel| channel.wake == Wake::OncePerKey)
        .map(|channel| channel.name.clone())
    else {
        return Err("the demo needs a channel with `once_per_key`".into());
    };

    // In the order the model will be asked: the question goes first.
    let script = [
        Output::Call(ToolCall {
            capability: "home.call".to_string(),
            args: json!({ "service": "lock.unlock", "entity": "front_door" }),
        }),
        Output::Text("I can't unlock the door: nothing I may call reaches the lock.".to_string()),
        Output::Call(ToolCall {
            capability: "notes.append".to_string(),
            args: json!({ "text": "20:14 front-door: a courier left a parcel" }),
        }),
    ];
    let engine = Box::new(MockEngine::new(script).with_prefix_cache());
    let state_dir = config.state_dir.clone();
    let mut shell = Shell::load(config, engine)?;

    println!("1. An event arrives on channel `{channel}`.");
    let event = shell.arrive(&channel, person_at_the_door())?;
    println!(
        "   recorded in the event log, queued as {}",
        event.map_or("nothing".to_string(), |id| id.to_string())
    );
    let again = shell.arrive(&channel, person_at_the_door())?;
    println!(
        "   the same event again: recorded, and {}",
        again.map_or(
            "the wake rule keeps it from the model".to_string(),
            |id| format!("queued as {id}")
        )
    );

    println!("2. A question arrives while the event waits.");
    let question = shell.ask("Unlock the front door.")?;
    println!("   queued as {question}, {} waiting", shell.queue_depth());

    println!("3. The model takes one message at a time, questions first.");
    while let Some(id) = shell.step()? {
        let answer = shell.answer(id).expect("a handled message has an answer");
        println!(
            "   {id}: {:?}, {}; context holds {} segments",
            answer.outcome,
            answer
                .text
                .as_deref()
                .map_or("no answer text".to_string(), |text| format!("\"{text}\"")),
            shell.context().segments().len()
        );
    }

    println!("\naudit log ({})", state_dir.join("audit.jsonl").display());
    for record in shell.audit().records()? {
        println!("  {}", serde_json::to_string(&record)?);
    }
    println!("\nnotes");
    print!(
        "  {}",
        fs::read_to_string(state_dir.join("notes/notes.md"))?
    );
    Ok(())
}
