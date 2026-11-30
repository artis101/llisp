<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/artis101/llisp/6831cd94b994e4f78c4de2dc748d25f48fe6d543/docs/logo-dark.svg">
  <img src="https://raw.githubusercontent.com/artis101/llisp/6831cd94b994e4f78c4de2dc748d25f48fe6d543/docs/logo.svg" alt="LLisp" width="240">
</picture>

# LLisp

An LLM Lisp machine: one process, the **shell**, that is the agent harness for
an AI-capable edge device. The model is the evaluator, capabilities are its
primitives, and the shell is the live image that keeps state.

Agents never get a command line. They get typed capabilities with declared
effects, and the shell decides what each run may touch. The full design is in
[the spec](https://github.com/artis101/llisp/blob/main/docs/llisp%20—%20spec.md).

## What works today

A minimal version runs end to end on an Apple silicon Mac with a real model:

- You ask a question over HTTP, or from the built-in page, and get an answer
  from the model. Submitting returns an id at once; the answer comes later.
- The model decides what to call. Its calls are decoded under a grammar built
  from the message's policy, and the capability host checks every one.
- It can take a frame from a camera, look at it, and keep notes. The shell
  stamps each note with the time; the model does not supply it.
- A timer wakes it to look at each camera and note what is there.
- Every run leaves a complete audit record, and a restart loses nothing.

Inference runs on the project's own engine, `EdgeRuntime`: the model's
graph, tokenizer, chat format, grammar-constrained sampling and image
projector are written here, and the heavy products run in Metal kernels on
the weights as the file stores them. It was built against llama.cpp as the
reference and is measured against recordings of it; llama.cpp is not needed
to run. On an M4 Mac mini it generates about 30 tokens a second with Inkling 2
Mini, where llama.cpp reaches about 20 on the same machine. A remote
`llama-server` can still be used instead, behind the same interface.

## Run it

Without a model, with a scripted engine:

```bash
cargo run -- demo
```

```bash
cargo test --workspace
```

With a model, set `engine` in the config to
`{"kind": "edge", "model": {"name": ..., "path": ..., "projector": ...}}`
with the GGUF model and its projector, put a token of at least 16
characters in `config/token`, then:

```bash
cargo run --release -- serve
```

The page is at the address in the config's `api.listen`. To check a running
shell from outside:

```bash
scripts/acceptance.sh http://127.0.0.1:8080 config/token
```

To check the Metal kernels on this machine, on generated data and then on a
real model file's own weights:

```bash
cargo run --release -- eval kernel-correctness
```

```bash
cargo run --release -- eval model-tensors path/to/model.gguf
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
- **Plugins** add capabilities, such as `notes.append` and `notes.read`.
- **Media** is getting a picture out of a source on the device's own
  accelerators. Which accelerator is a fact about the platform, so it sits
  behind one trait. A channel that handles frames is given the backend and
  never names a device.

## Layout

```text
crates/
  core/      the vocabulary: Message, Policy, Limits, Effect, CapabilitySpec
  engine/    the Engine trait: 4 required operations, 7 optional ones with
             a fallback each; a remote engine for llama-server, a scripted mock
  runtime/   the project's own engine: the model graph, weight decoders,
             tokenizer, chat format, sampler, image projector, the Metal
             layer and its kernels, the GGUF reader; kernels/ holds shaders
  caps/      the capability host: registry, the policy check on every call,
             state areas, the media store, load checks, MCP manifests
  plugins/   capabilities outside the core, loaded by name: notes
  channels/  sources information arrives from: webhook, timer, camera
  media/     one frame from a source, one backend per platform
  queue/     the one durable priority queue
  audit/     the append-only JSONL record of every run
  eval/      the evaluation suites; kernel correctness and model tensors
             run, against CPU references ported from ggml
  shell/     the binary: config, ingress, the one context, the run loop,
             the API server and its page
config/
  llisp.json engine, API, policies, and the names of plugins and channels
  channels/  one settings file per channel; cameras.json holds stream URLs
  prompt.md  the one system prompt
scripts/     acceptance checks for a running shell
docs/        the spec
```

Dependencies point one way: `core` ← `engine`, `caps`, `queue`, `audit` ←
`runtime`, `plugins`, `media` ← `channels` ← `shell`. The shell is the only
crate that knows them all. The only third-party crates are `serde`,
`serde_json` and, on macOS, the `objc2` bindings for Metal.

## What makes it what it is

Each of these is a type or a test, not a convention.

| The spec says | Where it lives |
| --- | --- |
| Effects come from a fixed set | `Effect` is a closed enum; `exec:sh` does not parse |
| No command, script or raw path | `Capability::call` takes schema-checked JSON; an `Area` rejects any name that is not a plain file name |
| A call outside the policy is refused by the host, not by a grammar | `Host::call`, tested with well-formed calls to real capabilities |
| Tool calls are decoded under a grammar | `Grammar::for_capabilities`, sent with every turn to an engine that decodes under one |
| A prompt naming a missing capability fails to load | `Host::check_prompt`, run in `Shell::load` |
| No secrets in context | `CapabilitySpec` has no field for resources; a media error has no text field a URL could end up in; tests look for the stream URL in specs, results and errors |
| The core knows a channel or plugin only by its name | the shell passes `channels/<name>.json` on unread; `Trigger` is `Ask` or `Channel { name }`; no core crate has a camera type |
| Media is platform-specific and outside the core | `llisp_media::Media`; `camera.snapshot` declares the device its backend names |
| Narrow file effects | `State::grant` turns `append:notes` into a directory handle that cannot read back or rewrite |
| Optional engine operations each have a fallback | `Optional::fallback`; an engine without a prefix cache is recorded as `prefilled` |
| One prompt, always warm | one `Prefix` segment for every message; the policy narrows it with a header |
| Background messages never show up in the conversation | `Context::truncate` back to the mark, on success and on failure |
| The queue survives restarts | `Queue::open`; a run cut short is recorded as interrupted, once |
| Record first, wake rules, stop rules | `Ingress::arrive` and `Policy::stop_after` |
| Bounded runs | `Limits`, defaults 6 turns, 5 calls, 4 images, 1,024 tokens, 300 s; a message is tried 3 times at most, not counting attempts lost to an engine outage |
| An engine outage loses nothing | the run loop waits for the engine instead of spending attempts; tested by stopping the model server with a question queued |
| Nothing is open without a token | every route but the static page needs the device token, which lives in a file of its own |
| Kernels are measured against a reference, not trusted | `llisp eval kernel-correctness`; the references share no code with the kernels, and a test proves the suite fails a kernel that reads nibbles in the wrong order |
| At least 1.5 GiB stays free | `memory::Plan::check` names the part to shrink |

## What is not here yet

- **The engine runs one model.** It evaluates Inkling 2 Mini
  (`inkling2_loop`) and nothing else. A whole position is one batch on the
  GPU; the processor path is kept as the definition it is checked against.
  Every weight is read in the format the file stores it in. A prompt's
  positions go through the graph up to 512 at a time: about 185 a second
  on an M4 at short context and about 160 at 4,000 positions, in single
  precision, where llama.cpp reaches about 90 in half precision. With
  `LLISP_HALF` set the batches' products are multiplied in half precision
  too, good to three digits each. Generation is one position at a time,
  about 30 a second, 27 at 1,000 positions. Images are projected on the
  GPU, about a second for a 1280x720 frame. `LLISP_TIMING` prints where
  each turn's time went. Under a grammar, a token the grammar leaves
  no choice about is taken without asking the model, and only the tokens
  it allows are scored; the output is the same, token for token. Two
  switches make an image cheaper and are off unless set:
  `LLISP_IMAGE_TOKENS` caps the positions a frame becomes by shrinking
  it first (288 halved the time on 23 test questions with every answer
  still right), and `LLISP_IMAGE_EXPERTS` has an image's positions
  choose fewer experts (4 kept every answer; 1 did not). The model's file is pinned in memory. On
  Linux the same graph runs in CUDA kernels: on a Jetson Orin NX, at its
  stock clocks, about 14 positions a second one at a time, 11 at 1,000
  positions, and 45 in batches, and the image projector takes about 5 s
  for a 1280x720 frame. Those kernels are bound by the instructions the
  exact arithmetic takes, not by memory.
- **Parity is measured, not proven.** Against recordings of llama.cpp the
  engine picks the same next token on 91 of 98 positions of a chat prompt,
  where llama.cpp's own two runs of it differ by as much. The decoders,
  tokenizer, chat format and grammar matcher match the reference exactly on
  what was tested.
- **Frames come from an `ffmpeg` program**, not from an in-process decoder.
  It is run with a fixed argument vector and a hard timeout, and its output
  is never read into a message. Hardware decode is requested and falls back
  to software, because VideoToolbox decode through ffmpeg sometimes hangs.
- **Answers are fetched, not streamed.**
- **No MCP client and no sandbox.** `caps::mcp` has the manifest types only.
- **Channels are pushed to with the device token.** Per-channel secrets in
  the URL are not built.
- **Two evaluation suites run**, kernel correctness and model tensors. The
  others are listed by `llisp eval`.
- **An interrupted message restarts from turn 0.** The queue records its
  completed turns, but the context is not saved with it.
- **A question waits for the whole background run**, not just its turn.
- **A conversation ends without a summary** being written to state.
- **The time limit is checked between turns**, so one slow turn can overrun
  it.
- **The prefix is saved at load and never restored.** Nothing rebuilds the
  context yet; every cut is a truncation.
- **Timestamps are UTC.**

## Standing on

- [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT): the model
  server, the GGUF format, and the reference for every weight format. The
  CPU references in `crates/eval` are ports of ggml's quantizers, and the
  Metal kernels follow its Metal backend where noted in each shader.
- [MLX](https://github.com/ml-explore/mlx) (MIT): the accumulate-then-scale
  pattern in the 4-bit float kernels.

## License

MIT.
