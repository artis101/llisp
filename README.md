# llisp

An LLM Lisp machine: one process, the **shell**, that is the agent harness for
an AI-capable edge device. The model is the evaluator, capabilities are its
primitives, and the shell is the live image that keeps state.

Agents never get a command line. They get typed capabilities with declared
effects, and the shell decides what each run may touch. The full design is in
[the spec](docs/llisp%20—%20spec.md).

This repository is a skeleton: the boundaries are real and one thin path runs
through all of them, with a scripted engine where the model will be.

```bash
cargo run -- demo
```

```bash
cargo run -- check
```

```bash
cargo test --workspace
```

## How a message flows

```text
   ask API            channels              a channel is any source information
      \           (cameras, timers, ...)    arrives from; a signal is recorded
       +---------------+                    before queueing
                    |
         durable message queue              questions first, then newest;
                    |                       coalesced by key; survives restarts
                    |
     one context  <-+->  policies           one warm prefix; a policy says what
                    |                       each message may use
              reactive model                reads the message, calls
              /            \                capabilities, answers
   engine interface      capability host    every call checked against policy
              \            /
        audit log and metrics               every turn, call and result
```

Every input becomes a message. The model handles one message at a time under
its policy, and every model call and capability call lands in the audit log.

## Core, and what is not core

The core is the Lisp machine: messages, the queue, the one context, policies,
the capability host, the engine interface and the audit log. It has no idea
what it is being used for.

Three things plug into it, and the shell knows each only by a name in its
config:

- **Channels** are where information arrives from. Cameras are the main use
  today, and they are one channel among others: a webhook, a timer, later a
  greenhouse. A channel reports signals, which become messages, and may offer
  capabilities for looking into it, such as taking a frame. Its settings,
  stream URLs included, are its own file.
- **Plugins** add capabilities, such as `notes.append`.
- **Media** is hardware encode and decode. Edge devices have it and it should
  be used, but which accelerator is a fact about the platform, so it sits
  behind one trait with a backend per platform. A channel that handles frames
  is given the backend and never names a device.

## Layout

```text
crates/
  core/      the vocabulary: Message, Policy, Limits, Effect, CapabilitySpec
  engine/    the Engine trait: 4 required operations, 7 optional ones with
             a fallback each; a scripted mock and a remote stub
  runtime/   the project's own edge runtime: device layer, memory planner,
             GGUF types; kernels/ is where Metal and CUDA code will live
  caps/      the capability host: registry, the policy check on every call,
             state areas, load checks, MCP manifests
  plugins/   capabilities outside the core, loaded by name: notes
  channels/  sources information arrives from: webhook, timer, camera
  media/     hardware encode and decode, one backend per platform
  queue/     the one durable priority queue
  audit/     the append-only JSONL record of every run
  eval/      the evaluation suites, by name
  shell/     the binary: config, ingress, the one context, the run loop
config/
  llisp.json engine, policies, and the names of plugins and channels
  channels/  one settings file per channel; cameras.json holds the stream URLs
  prompt.md  the one system prompt
docs/        the spec
```

Dependencies point one way: `core` ← `engine`, `caps`, `queue`, `audit` ←
`runtime`, `plugins`, `media` ← `channels` ← `shell`. The shell is the only crate that knows them
all.

## What makes it what it is

Each of these is a type or a test, not a convention.

| The spec says | Where it lives |
| --- | --- |
| Effects come from a fixed set | `Effect` is a closed enum; `exec:sh` does not parse |
| No command, script or raw path | `Capability::call` takes schema-checked JSON; an `Area` rejects any name that is not a plain file name |
| A call outside the policy is refused by the host, not by a grammar | `Host::call`, tested with well-formed calls to real capabilities |
| A prompt naming a missing capability fails to load | `Host::check_prompt`, run in `Shell::load` |
| No secrets in context | `CapabilitySpec` has no field for resources; the camera test looks for the stream URL in every spec and result |
| The core knows a channel or plugin only by its name | the shell passes `channels/<name>.json` on unread; `Trigger` is `Ask` or `Channel { name }`; no core crate has a camera type |
| Hardware media is platform-specific and outside the core | `llisp_media::Media`; `camera.snapshot` declares the device its backend names (`videotoolbox` here, `nvdec` on a Jetson) |
| Narrow file effects | `State::grant` turns `append:notes` into a directory handle that cannot rewrite |
| Optional engine operations each have a fallback | `Optional::fallback`; an engine without a prefix cache is recorded as `prefilled` |
| One prompt, always warm | one `Prefix` segment for every message; the policy narrows it with a header |
| Background messages never show up in the conversation | `Context::truncate` back to the mark, tested end to end |
| The queue survives restarts | `Queue::open`, tested by dropping it mid-run |
| Record first, wake rules, stop rules | `Shell::arrive` and `Policy::stop_after` |
| Bounded runs | `Limits`, defaults 6 turns, 5 calls, 4 images, 1,024 tokens, 300 s |
| At least 1.5 GiB stays free | `memory::Plan::check` names the part to shrink |

## What is not here yet

- **No model runs.** `MockEngine` replays a script. `RemoteEngine` and
  `EdgeRuntime` describe themselves and return `NotImplemented`.
- **No server.** `api.rs` lists the routes; nothing listens, so nothing
  checks a token yet.
- **No MCP client and no sandbox.** `caps::mcp` has the manifest types only.
- **No media.** Both media backends are stubs, so `camera.snapshot` is
  declared in full and returns `unavailable`. There is no media store and no
  image path.
- **No kernels.** `crates/runtime/kernels/` is empty.
- **No evaluation suite runs.** `llisp eval` lists them.
- **An interrupted message restarts from turn 0.** The queue records its
  completed turns, but the context is not saved with it.
- **A failed run is retried on the next step, with no limit.** A message
  that always fails blocks the queue behind it.
- **The prefix is saved at load and never restored.** Nothing rebuilds the
  context yet; every cut is a truncation.
- **A question waits for the whole background run**, not just its turn.
  The queue can pause a message; the run loop does not yield yet.
- **A conversation ends without a summary** being written to state.
- **Answers are kept in memory** and lost on restart.
- **Nothing pumps the channels.** `Shell::pump` asks every channel what has
  arrived, which is how a timer fires; no loop calls it yet. Push channels
  wait on the server.

## License

MIT.
