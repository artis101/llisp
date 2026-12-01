//! The shell end to end, with a scripted engine in place of a model.

use std::{fs, path::PathBuf};

use llisp::{Config, Error, Shell};
use llisp_audit::{Event, Outcome, Prefix, Status};
use llisp_caps::LoadError;
use llisp_channels::Signal;
use llisp_core::ToolCall;
use llisp_engine::{MockEngine, Output};
use serde_json::json;

/// The repository's own config, with its state in a fresh directory.
fn config(test: &str) -> Config {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut config = Config::read(root.join("config/llisp.json")).unwrap();
    config.state_dir =
        std::env::temp_dir().join(format!("llisp-shell-{test}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&config.state_dir);
    config
}

fn call(capability: &str, args: serde_json::Value) -> Output {
    Output::Call(ToolCall {
        capability: capability.to_string(),
        args,
    })
}

#[test]
fn an_event_and_a_question_go_through_the_whole_path() {
    let config = config("path");
    let state = config.state_dir.clone();
    let engine = MockEngine::new([
        call("notes.read", json!({})),
        Output::Text("Two cameras: front-door and cabin.".to_string()),
        call(
            "notes.append",
            json!({ "text": "20:14 front-door: courier" }),
        ),
    ]);
    let mut shell = Shell::load(config, Box::new(engine)).unwrap();
    let prefix_only = shell.context().segments().len();

    // The event is queued first, but the question is handled first.
    let event = shell
        .arrive("cameras", Signal::new("front-door/e1", "Person."))
        .unwrap()
        .unwrap();
    let question = shell.ask("Which cameras are there?").unwrap();
    assert_eq!(shell.step().unwrap(), Some(question));
    assert_eq!(
        shell.answer(question).unwrap().text.as_deref(),
        Some("Two cameras: front-door and cabin.")
    );
    // Every message is a conversation of its own: once answered, the
    // context is back to the prefix.
    assert_eq!(shell.context().segments().len(), prefix_only);

    // The event ends on its stop rule, with no turn spent on an answer, and
    // is cut off the context too.
    assert_eq!(shell.step().unwrap(), Some(event));
    let answer = shell.answer(event).unwrap().clone();
    assert_eq!((&answer.outcome, &answer.text), (&Outcome::Finished, &None));
    assert_eq!(shell.context().segments().len(), prefix_only);
    assert_eq!(shell.step().unwrap(), None);

    // The shell stamps the note; the model did not supply the time.
    let notes = fs::read_to_string(state.join("notes/notes.md")).unwrap();
    assert!(notes.ends_with("Z 20:14 front-door: courier\n"), "{notes}");
    assert_eq!(notes.lines().count(), 1);
    // Every run has a complete record: a start, its turns and results, an end.
    let run = shell.audit().run(&answer.run).unwrap();
    assert!(matches!(run[0].event, Event::RunStarted { .. }));
    assert!(matches!(run[1].event, Event::Turn { call: Some(_), .. }));
    assert!(matches!(
        run[2].event,
        Event::Result {
            status: Status::Ok,
            ..
        }
    ));
    assert!(matches!(
        run[3].event,
        Event::RunEnded {
            turns: 1,
            tool_calls: 1,
            ..
        }
    ));
}

#[test]
fn a_call_outside_the_policy_is_refused_and_the_model_is_told() {
    let engine = MockEngine::new([
        // `notes.read` exists, but the `protect` policy does not grant it.
        call("notes.read", json!({})),
        Output::Text("I could not read the notes.".to_string()),
    ]);
    let mut shell = Shell::load(config("refuse"), Box::new(engine)).unwrap();
    let event = shell
        .arrive("cameras", Signal::new("cabin/e7", "Motion."))
        .unwrap()
        .unwrap();
    shell.step().unwrap();

    let answer = shell.answer(event).unwrap();
    let run = shell.audit().run(&answer.run).unwrap();
    assert!(run.iter().any(|record| matches!(
        &record.event,
        Event::Result { status: Status::Refused, capability, .. } if capability == "notes.read"
    )));
    assert!(matches!(
        run.last().unwrap().event,
        Event::RunEnded {
            tool_calls: 0,
            outcome: Outcome::Finished,
            ..
        }
    ));
}

#[test]
fn a_prompt_naming_a_capability_no_plugin_provides_fails_to_load() {
    let mut config = config("prompt");
    fs::create_dir_all(&config.state_dir).unwrap();
    config.prompt = config.state_dir.join("stale.md");
    fs::write(
        &config.prompt,
        "Read /secrets/cameras.txt and run ffmpeg with {{shell.exec}}.",
    )
    .unwrap();

    let refused = Shell::load(config, Box::new(MockEngine::new([])));
    assert!(matches!(
        refused,
        Err(Error::Load(LoadError::PromptNamesUnknown { name })) if name == "shell.exec"
    ));
}

#[test]
fn a_policy_that_needs_what_the_engine_lacks_fails_to_load() {
    let mut needs_images = config("images");
    needs_images.policies[0].needs_images = true;
    assert!(matches!(
        Shell::load(needs_images, Box::new(MockEngine::new([]))),
        Err(Error::NeedsImages { .. })
    ));

    let mut pinned = config("pinned");
    pinned.policies[1].engines = vec!["edge".to_string()];
    assert!(matches!(
        Shell::load(pinned, Box::new(MockEngine::new([]))),
        Err(Error::EngineNotAllowed { .. })
    ));
}

#[test]
fn an_engine_without_a_prefix_cache_takes_the_fallback() {
    let prefix_of_first_run = |test: &str, engine: MockEngine| {
        let mut shell = Shell::load(config(test), Box::new(engine)).unwrap();
        let id = shell.ask("Hello?").unwrap();
        shell.step().unwrap();
        let run = shell.audit().run(&shell.answer(id).unwrap().run).unwrap();
        match run[0].event {
            Event::RunStarted { prefix, .. } => prefix,
            _ => panic!("a run starts with RunStarted"),
        }
    };
    let script = || [Output::Text("Hello.".to_string())];

    assert_eq!(
        prefix_of_first_run("bare", MockEngine::new(script())),
        Prefix::Prefilled
    );
    assert_eq!(
        prefix_of_first_run("cached", MockEngine::new(script()).with_prefix_cache()),
        Prefix::Hit
    );
}

#[test]
fn a_question_at_its_limit_gets_one_turn_to_answer_with_no_calls() {
    let mut config = config("last-word");
    config.policies[0].limits.turns = 2;
    let engine = MockEngine::new([
        call("notes.read", json!({})),
        call("notes.read", json!({})),
        Output::Text("From what I read: nothing new.".to_string()),
    ]);
    let mut shell = Shell::load(config, Box::new(engine)).unwrap();
    let id = shell.ask("Look at everything.").unwrap();
    shell.step().unwrap();
    let answer = shell.answer(id).unwrap();
    assert_eq!(answer.outcome, Outcome::Finished);
    assert_eq!(
        answer.text.as_deref(),
        Some("From what I read: nothing new.")
    );
}

#[test]
fn a_run_stops_at_its_turn_limit() {
    let mut config = config("limit");
    config.policies[0].limits.turns = 2;
    let engine = MockEngine::new([
        call("notes.read", json!({})),
        call("notes.read", json!({})),
        call("notes.read", json!({})),
    ]);
    let mut shell = Shell::load(config, Box::new(engine)).unwrap();
    let id = shell.ask("Loop forever.").unwrap();
    shell.step().unwrap();
    assert_eq!(
        shell.answer(id).unwrap().outcome,
        Outcome::HitLimit {
            limit: "turns".to_string()
        }
    );
}

#[test]
fn a_duplicate_event_is_recorded_but_never_wakes_the_model() {
    let config = config("wake");
    let state = config.state_dir.clone();
    let mut shell = Shell::load(config, Box::new(MockEngine::new([]))).unwrap();
    assert!(
        shell
            .arrive("cameras", Signal::new("front-door/e1", "Person."))
            .unwrap()
            .is_some()
    );
    assert!(
        shell
            .arrive("cameras", Signal::new("front-door/e1", "Person."))
            .unwrap()
            .is_none()
    );
    assert_eq!(shell.queue_depth(), 1);
    let log = fs::read_to_string(state.join("events/events.jsonl")).unwrap();
    assert_eq!(log.lines().count(), 2);
}

#[test]
fn a_run_the_engine_fails_leaves_no_trace_in_the_context_and_is_retried() {
    // The script covers the question and nothing else, so the event's run
    // fails at its first turn.
    let engine = MockEngine::new([Output::Text("Hello.".to_string())]);
    let mut shell = Shell::load(config("failed"), Box::new(engine)).unwrap();
    let question = shell.ask("Hello?").unwrap();
    shell
        .arrive("cameras", Signal::new("cabin/e2", "Motion."))
        .unwrap()
        .unwrap();
    assert_eq!(shell.step().unwrap(), Some(question));
    let conversation = shell.context().segments().len();

    assert!(matches!(shell.step(), Err(Error::Engine(_))));
    assert_eq!(shell.context().segments().len(), conversation);
    assert_eq!(shell.queue_depth(), 1);
    let first = shell.audit().run("r-m000001").unwrap();
    assert!(matches!(
        first.last().unwrap().event,
        Event::RunEnded {
            outcome: Outcome::Interrupted { .. },
            ..
        }
    ));

    // The retry is a run of its own.
    assert!(shell.step().is_err());
    assert_eq!(shell.audit().run("r-m000001-2").unwrap().len(), 2);
}

#[test]
fn a_run_cut_short_by_a_restart_is_recorded_as_interrupted_once() {
    let config = config("restart");
    let state = config.state_dir.clone();
    let mut shell = Shell::load(config.clone(), Box::new(MockEngine::new([]))).unwrap();
    shell.ask("Hello?").unwrap();
    drop(shell);
    // The shell died with the message running.
    let queue = state.join("queue.json");
    let running = fs::read_to_string(&queue)
        .unwrap()
        .replace("\"running\": false", "\"running\": true");
    fs::write(&queue, running).unwrap();

    for _ in 0..2 {
        let shell = Shell::load(config.clone(), Box::new(MockEngine::new([]))).unwrap();
        assert_eq!(shell.queue_depth(), 1);
        let run = shell.audit().run("r-m000000").unwrap();
        assert_eq!(run.len(), 1);
        assert!(matches!(
            run[0].event,
            Event::RunEnded {
                outcome: Outcome::Interrupted { .. },
                ..
            }
        ));
    }
}

#[test]
fn the_shell_knows_a_channel_only_by_its_name() {
    // Without the cameras channel there are no camera capabilities, so the
    // repository's prompt and policies, which name them, fail to load.
    let mut without = config("channels");
    without.channels.retain(|channel| channel.name != "cameras");
    assert!(matches!(
        Shell::load(without, Box::new(MockEngine::new([]))),
        Err(Error::Load(_))
    ));

    let mut unknown_kind = config("kind");
    unknown_kind.channels[0].kind = "greenhouse".to_string();
    assert!(matches!(
        Shell::load(unknown_kind, Box::new(MockEngine::new([]))),
        Err(Error::Channel(_))
    ));

    let mut unknown_plugin = config("plugin");
    unknown_plugin.plugins.push("greenhouse".to_string());
    assert!(matches!(
        Shell::load(unknown_plugin, Box::new(MockEngine::new([]))),
        Err(Error::Plugin(_))
    ));

    let mut shell = Shell::load(config("arrive"), Box::new(MockEngine::new([]))).unwrap();
    assert!(matches!(
        shell.arrive("doorbell", Signal::new("e1", "Ring.")),
        Err(Error::UnknownChannel(_))
    ));
}

#[test]
fn a_channel_that_polls_is_pumped_into_the_queue() {
    // The timer channel reports a tick on its first poll and not again
    // until one is due. The cameras channel is push only.
    let mut shell = Shell::load(config("pump"), Box::new(MockEngine::new([]))).unwrap();
    assert_eq!(shell.pump().unwrap().len(), 1);
    assert_eq!(shell.pump().unwrap().len(), 0);
    assert_eq!(shell.queue_depth(), 1);
}

#[test]
fn a_question_with_no_answer_is_not_kept_as_the_conversation() {
    // The first question runs out of turns, and its last turn, with no
    // calls allowed, calls anyway; the second is answered. The first must
    // not sit in the context for the second to run into.
    let mut config = config("unanswered");
    config.policies[0].limits.turns = 1;
    let engine = MockEngine::new([
        call("notes.read", json!({})),
        call("notes.read", json!({})),
        Output::Text("Hello.".to_string()),
    ]);
    let mut shell = Shell::load(config, Box::new(engine)).unwrap();
    let prefix_only = shell.context().segments().len();

    let first = shell.ask("List the cameras.").unwrap();
    shell.step().unwrap();
    assert_eq!(shell.answer(first).unwrap().text, None);
    assert_eq!(shell.context().segments().len(), prefix_only);

    let second = shell.ask("Hello?").unwrap();
    shell.step().unwrap();
    assert_eq!(
        shell.answer(second).unwrap().text.as_deref(),
        Some("Hello.")
    );
    // Answered, and gone from the context: the next question starts fresh.
    assert_eq!(shell.context().segments().len(), prefix_only);
}

#[test]
fn an_image_is_refused_once_the_run_holds_its_limit() {
    let mut config = config("images-limit");
    config.policies[0].limits.images = 0;
    let engine = MockEngine::new([
        call("camera.snapshot", json!({ "camera": "front-door" })),
        Output::Text("I may not look.".to_string()),
    ]);
    let mut shell = Shell::load(config, Box::new(engine)).unwrap();
    let id = shell.ask("Look at the door.").unwrap();
    shell.step().unwrap();
    let answer = shell.answer(id).unwrap();
    assert_eq!(answer.text.as_deref(), Some("I may not look."));
    let run = shell.audit().run(&answer.run).unwrap();
    assert!(run.iter().any(|record| matches!(
        &record.event,
        Event::Result { status: Status::Refused, capability, media, .. }
            if capability == "camera.snapshot" && media.is_empty()
    )));
}

#[test]
fn an_answer_recorded_before_a_crash_is_not_run_again() {
    let config = config("answered");
    let state = config.state_dir.clone();
    let engine = MockEngine::new([Output::Text("Hello.".to_string())]);
    let mut shell = Shell::load(config.clone(), Box::new(engine)).unwrap();
    let id = shell.ask("Hello?").unwrap();
    let queued = fs::read(state.join("queue.json")).unwrap();
    shell.step().unwrap();
    drop(shell);
    // As if the shell died after recording the answer and before the
    // message left the queue.
    fs::write(state.join("queue.json"), queued).unwrap();

    let mut shell = Shell::load(config, Box::new(MockEngine::new([]))).unwrap();
    assert_eq!(shell.queue_depth(), 0);
    assert_eq!(shell.step().unwrap(), None);
    assert_eq!(shell.answer(id).unwrap().text.as_deref(), Some("Hello."));
}

#[test]
fn a_question_about_two_things_is_answered_in_two_threads() {
    let config = config("threads");
    let engine = MockEngine::new([
        Output::Calls(vec![
            ToolCall {
                capability: "notes.read".to_string(),
                args: json!({ "last": 1 }),
            },
            ToolCall {
                capability: "notes.read".to_string(),
                args: json!({ "last": 2 }),
            },
        ]),
        // Thread 1 reaches for what thread 2 looks at, and is refused.
        call("notes.read", json!({ "last": 2 })),
        Output::Text("The last note is empty.".to_string()),
        Output::Text("The last two notes are empty.".to_string()),
        // The two answers, brought together.
        Output::Text("There are no notes yet.".to_string()),
    ]);
    let mut shell = Shell::load(config, Box::new(engine)).unwrap();
    let prefix_only = shell.context().segments().len();
    let id = shell
        .ask("What are the last note and the last two?")
        .unwrap();
    shell.step().unwrap();

    let answer = shell.answer(id).unwrap();
    assert_eq!(answer.outcome, Outcome::Finished);
    assert_eq!(answer.threads.len(), 2);
    assert_eq!(answer.threads[0].title, "1");
    assert_eq!(
        answer.threads[1].text.as_deref(),
        Some("The last two notes are empty.")
    );
    assert_eq!(answer.text.as_deref(), Some("There are no notes yet."));
    assert_eq!(answer.summary.as_deref(), Some("There are no notes yet."));
    // Answered, the question leaves the context.
    assert_eq!(shell.context().segments().len(), prefix_only);

    // Each thread is on the record under its own number.
    let run = shell.audit().run(&answer.run).unwrap();
    let threads: Vec<u32> = run
        .iter()
        .filter_map(|record| match &record.event {
            Event::Result { thread, .. } => Some(*thread),
            _ => None,
        })
        .collect();
    assert_eq!(threads, [1, 1, 2]);
    assert!(run.iter().any(|record| matches!(
        &record.event,
        Event::Result {
            thread: 1,
            status: Status::Refused,
            ..
        }
    )));

    // The page can follow it all: a fork, two threads, and the end.
    let (events, done) = shell
        .ingress()
        .follow(id, 0, std::time::Duration::ZERO)
        .unwrap();
    assert!(done);
    let kinds: Vec<&str> = events
        .iter()
        .filter_map(|event| event["kind"].as_str())
        .collect();
    assert_eq!(kinds.first(), Some(&"queued"));
    assert!(kinds.contains(&"fork"));
    assert_eq!(kinds.iter().filter(|kind| **kind == "thread").count(), 2);
    assert!(kinds.contains(&"summary"));
    assert_eq!(kinds.last(), Some(&"done"));
}

#[test]
fn every_question_starts_from_the_prefix_and_clearing_changes_nothing() {
    let engine = MockEngine::new([
        Output::Text("Hello.".to_string()),
        Output::Text("Hello again.".to_string()),
    ]);
    let mut shell = Shell::load(config("clear"), Box::new(engine)).unwrap();
    let prefix_only = shell.context().segments().len();
    shell.ask("Hello?").unwrap();
    shell.step().unwrap();
    assert_eq!(shell.context().segments().len(), prefix_only);

    // `/clear` still works, and has nothing left to clear.
    shell.ingress().clear_conversation();
    let second = shell.ask("Hello?").unwrap();
    shell.step().unwrap();
    assert_eq!(shell.answer(second).unwrap().text.as_deref(), Some("Hello again."));
    assert_eq!(shell.context().segments().len(), prefix_only);
}

#[test]
fn a_payload_posted_with_its_secret_becomes_an_event_and_is_deleted_once_handled() {
    const SECRET: &str = "a-test-secret-of-some-length";
    let mut config = config("webhook");
    let state = config.state_dir.clone();
    // A made-up camera system, set up entirely in the channel's settings.
    config.channels.push(llisp::config::ChannelConfig {
        name: "alarms".to_string(),
        kind: "webhook".to_string(),
        policy: "protect".to_string(),
        wake: llisp::config::Wake::OncePerBody,
        settings: Some(json!({
            "secret": SECRET,
            "each": "alarm.triggers",
            "keep": [
                { "name": "event", "path": "alarm.triggers[*].eventId" },
                { "name": "camera", "path": "alarm.triggers[*].device", "map": { "AABBCCDDEE01": "front-door" } },
                { "name": "what", "path": "alarm.triggers[*].key" }
            ],
            "key": "event",
            "body": "{what} on {camera}.",
            "image": "alarm.thumbnail"
        })),
    });
    let engine = MockEngine::new([call(
        "notes.append",
        json!({ "text": "front-door: a courier event=e-1" }),
    )]);
    let mut shell = Shell::load(config, Box::new(engine)).unwrap();
    let ingress = shell.ingress();
    let alarm = json!({
        "alarm": {
            "triggers": [{ "key": "person", "device": "AABBCCDDEE01", "eventId": "e-1" }],
            "thumbnail": "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQ=="
        }
    })
    .to_string();
    let payloads = || fs::read_dir(state.join("payloads")).unwrap().count();

    // The wrong secret, an unknown channel and a channel without a secret
    // look the same.
    assert!(
        ingress
            .receive("alarms", "wrong", alarm.as_bytes())
            .is_none()
    );
    assert!(
        ingress
            .receive("doorbell", SECRET, alarm.as_bytes())
            .is_none()
    );
    assert!(
        ingress
            .receive("cameras", SECRET, alarm.as_bytes())
            .is_none()
    );

    let queued = ingress
        .receive("alarms", SECRET, alarm.as_bytes())
        .unwrap()
        .unwrap();
    let id = queued[0].unwrap();
    assert_eq!(payloads(), 1);

    // Sent again: recorded, kept from the model, and the payload the first
    // one still needs stays.
    let again = ingress
        .receive("alarms", SECRET, alarm.as_bytes())
        .unwrap()
        .unwrap();
    assert_eq!(again, [None]);
    assert_eq!(payloads(), 1);

    let events = ingress.event_log(Some("alarms"), 10).unwrap();
    assert_eq!(events.len(), 2);
    assert_eq!(events[0]["key"], "e-1");
    assert_eq!(events[0]["body"], "person on front-door.");
    assert_eq!(events[0]["media"].as_array().unwrap().len(), 1);

    // Handled: the payload goes.
    assert_eq!(shell.step().unwrap(), Some(id));
    assert_eq!(payloads(), 0);

    // An update to the same event that says something new wakes the model
    // again, under the same key.
    let update = alarm.replace(r#""key":"person""#, r#""key":"animal""#);
    assert_ne!(update, alarm);
    let woken = ingress
        .receive("alarms", SECRET, update.as_bytes())
        .unwrap()
        .unwrap();
    assert!(woken[0].is_some());
    assert_eq!(
        ingress.event_log(Some("alarms"), 1).unwrap()[0]["key"],
        "e-1"
    );

    // One that does not decode is kept, for a look at what came.
    assert!(matches!(
        ingress.receive("alarms", SECRET, b"not json"),
        Some(Err(Error::Channel(_)))
    ));
    // The update's, still waiting, and this one.
    assert_eq!(payloads(), 2);
}
