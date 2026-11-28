# llisp — spec

Nov 28, 2026 · @Artis Avotins

## Goal and scope

Build **llisp**, one process, the **shell**, that is the agent harness for AI-capable edge devices, with inference behind one engine interface. The first engine is the project's own edge runtime, and the reference device is a 16 GB Jetson Orin NX running Inkling 2 Mini. The project is meant to be open source. Agents never get a command line. They get typed capabilities, and the shell decides what each run may touch.

It gives agents first-class access to the device, the way Claude Code does for a codebase, but self-contained and built for edge deployment. It is multimodal by design: images and video are first-class inputs, not an add-on.

**Positioning.** Think of it as a Lisp machine for local models: the model is the evaluator, capabilities are its primitives, and the shell is the live image that keeps state.

- It does not replace llama.cpp and a few scripts. It is for when you want more speed and efficiency, and want local models to be genuinely useful in contexts like a home or a cabin.
- The model is the only way to use the system. It is a black box by design: you say what you want in natural language, and the model works out what to do. The audit log, metrics and evaluation CLI are read-only surfaces for the operator, not another way to drive it.
- It is anti-RAG. Nothing retrieves context and stuffs it into the prompt ahead of time; the model decides what to look up, and calls search like any other capability.

Why from scratch: today's appliance is a llama.cpp fork with 18 commits on top, Python MCP servers, a Docker tools container and a shell tool. Most of the hard-won behaviour (slot pinning, leases, raw-first recording) lives in patches against a general-purpose server. AI-capable edge devices where you can run your own kernels are a short list (Jetson Orin, Apple silicon), so the design can be built for them and drop everything that exists only for datacenter serving.

**Decisions**

- **Rust** for the shell and the runtime. It is one of the best languages to build with AI: the compiler catches what a generated change gets wrong. Device kernels are the exception: CUDA C++ and Metal shaders, compiled at build time and called from Rust across a zero-copy boundary. Weights, KV cache and activations stay in shared device memory, and Rust only schedules. Speed comes first: any layer the evaluation suite shows costs time goes.
- **GGUF** as the model format, so existing quantized files and projectors load as they are.
- **MIT** license for the open-source release.
- **Multimodal by design**, with native projector models and an owned image and video pipeline (see Multimodal pipeline).
- **Hardware media stays out of the core.** JPEG encode and decode, video decode and camera streams are plugins, even though they matter a lot on the device.
- **Model first.** The model drives the tools; the shell builds no pipelines around it. Even detail is a capability the model calls (`camera.zoom`).
- **MCP** for every capability from outside the shell, with a shell-side manifest per server.
- **Asynchronous native API**: submit a message, get an id, get the answer later. An OpenAI-compatible endpoint is an optional adapter for existing UIs.
- **Metal is the first device layer**, on the Mac mini; CUDA on the Jetson is second.
- **Every decoding trick gets tried**, DSpark speculative decoding first. A trick lands only if the evaluation suite shows a win.
- **One prompt, always warm.** One system prompt and capability set for every message; each trigger's policy is enforced by the decoding grammar, so the prefix never has to change.
- **MCP reaches the shell, but the shell is not built on it.** An MCP adapter is one way in; the shell's own API stays its own.
- **Trackers are plugins.** Whatever works on the device, using accelerators such as the Jetson's DLA0 and DLA1 when they help. No DeepStream.
- **Sensible hardware:** 16 GB-class devices. Development happens on a Mac mini M4 16 GB; the Jetson Orin NX 16 GB is the first deployment, replacing Inkling's current server.

**In scope**

- 16 GB-class edge devices with a programmable GPU and shared memory: a Mac mini M4 16 GB for development, a Jetson Orin NX 16 GB as the first deployment. Reference device: Jetson Orin NX 16 GB, `sm_87`, CUDA, NVDEC/NVJPG.
- One model family at a time (Inkling 2 Mini today), plus a small embedding model.
- Interactive chat, webhook-triggered runs and timed runs, through one queue.
- Camera and event capabilities for the home and cabin cameras.

**Not in scope**

- Datacenter serving: large batches, many concurrent users, multi-GPU, frontier-size models.
- Multiple users or tenants on one device. Each device has one owner, and access is by device and token.
- A general-purpose inference library. The runtime supports the models and devices the project uses, and no more. The Orin kernel work from the fork (indexed-bias Flash Attention with `sm_87` MMA, `F16` `loop_ctrl`, `UE4M3` decode) is ported into it, not linked.
- A general shell or code execution for agents.

## What carries over

Most of the fork's behaviour carries over as design, not code. The shell tool, the Docker tools runtime and the secrets mount are dropped.

| Today (`ssmcpchat` fork) | In the shell |
| --- | --- |
| Webhook triggers write evidence and a raw event line before the model runs | Kept: ingress records before the message is queued |
| Slot 0 pinned to chat, last slot to background runs | Replaced by one context and a priority queue; slots become optional |
| Prefixes warmed from `--slot-save-path` at startup | Kept: one prefix for every message, always warm |
| Chat holds a lease so background runs wait between tool calls | Kept; chat may also pause a background run between turns |
| `attach`, `seed_view`, `finish_after_tools`, `skip_if_all_noted` | Kept as wake rules, attachments, stop rules and capability checks |
| Per-trigger tool allow-lists and limits in `agent.json` | Become policies over typed capabilities |
| Media store with `[media id]` handles | Kept, in-process |
| Vision and events MCP servers in Python | MCP servers, each with a shell-side manifest |
| `exec_shell_command`, `appliance-tools` container, `/secrets` mount | Dropped |
| `--allow-unauthenticated-tools` | Dropped; every request is authenticated |

**Lessons from running it (2026-11-28)**

- The system prompt still told the model to read `/secrets/cameras.txt` and run ffmpeg in a shell, long after a snapshot tool existed. Prompts must name capabilities that the shell checks at load.
- `cameras.py` assumed ffmpeg 6 flags on a box with ffmpeg 4.4.2, and the GStreamer path's own ffmpeg had gone missing. The media stack must ship pinned with its plugin.
- The vision MCP process kept old code loaded until a service restart. Capability code reloads must be explicit and visible.
- A restart during an event delayed its run. The run queue must survive restarts.
- A network move silently cut the cabin camera streams. Capabilities declare the hosts and ports they need, so a check can say which one is unreachable.

## Architecture

&#91;embedded content: the shell's components and how a message flows through them\]

Every input becomes a message in the queue. The model handles one message at a time under its policy, and every model call and capability call lands in the audit log.

## Capabilities and policy

A capability is a typed function the shell exposes to the model, with its effects declared up front. A policy says which capabilities a run gets and with what limits. Nothing else is reachable: no shell, no raw file paths, no network the capability did not declare.

**A capability declares**

- `id` and version, e.g. `camera.snapshot@1`.
- Argument and result schemas. The result may carry media handles.
- Effects, from a fixed set: `read:<area>`, `append:<area>`, `write:<area>`, `net:<host>:<port>`, `device:<name>`, `actuate:<device>`.
- Cost hints: typical latency and how many image tokens a result adds.
- Resources it holds, such as stream URLs and tokens. These never enter the model's context.

**First capability set**

| Capability | Effects | Replaces |
| --- | --- | --- |
| `camera.snapshot` | `net` to each camera host, `device:nvdec` | `vision_camera_snapshot`, the shell ffmpeg recipe |
| `camera.list` | none | the camera list typed into `system.md` |
| `image.view`, `image.crop`, `image.annotate` | `read:media` | `view_image`, `vision_crop_image`, `vision_annotate_image` |
| `events.search` | `read:events` | `events_search` |
| `events.read` | `read:events`, `read:evidence` | `read_file`, `grep_search`, `file_glob_search` on event files |
| `notes.append` | `append:notes` | `append_file` |
| `home.call` | `net` to Home Assistant | `http_bridge.py` |

**A policy declares**

- The capabilities a run may call, by id.
- Limits: turns, tool calls, images, tokens, seconds. Today's `agent.json` defaults are 6, 5, 4, 1,024 and 300.
- Its priority in the queue: question or background.
- Whether a person must confirm an effect before it happens. Nothing in the camera set needs that; greenhouse actuators may.

The shell checks policies and prompts at load. A prompt that names a capability no plugin provides fails to load, instead of the model finding out mid-run.

**MCP**

MCP is the protocol for capabilities from outside the shell, such as Home Assistant, and the plugins can speak it too. MCP tools declare no effects, so each MCP server gets a manifest in the shell listing its effects, hosts and limits. The shell enforces that manifest at the MCP boundary: which tools are called, with what arguments and how often. It cannot limit what a server process does on its own, so servers the shell launches run sandboxed with only their declared files and network. Servers it only connects to, such as Home Assistant, are trusted and listed as trusted.

## Messages and the reactive model

The model is the program. It reacts to messages and decides which capabilities to call; the shell builds no pipeline around it. The shell is stateful, the model is not. In this spec, a run is the handling of one message.

**Everything is a message**

- A question ("Who is home?"), a camera event, a timer tick: each becomes a message with a policy.
- Submitting a message returns an id at once. The answer arrives later, streamed or fetched. Nothing blocks.
- Messages wait in one durable priority queue: questions before background events, newest first, coalesced by key such as camera and event id. A restart resumes the queue, and an interrupted message restarts from its last completed turn.

**State lives in the shell**

The event log, notes, conversation history and a vector index are the shell's state. The model reaches them through capabilities such as `events.search` and a vector search, so "Who is home?" is answered by the model calling what it needs.

**Conversations in one context** (proposal)

- The context is laid out as: warm prefix, then the open conversation, then the message being handled.
- A follow-up question continues the conversation. Its earlier turns are already in the KV cache, so nothing is prefilled again.
- A background message runs after the conversation and is cut off the KV cache when it ends. It never shows up in the conversation, and the cut is free: the cache is truncated back to where the message started.
- A conversation ends after 10 minutes without a question, or when the context passes 80% full. Ending it truncates the cache back to the prefix; nothing is rebuilt.
- Before a conversation ends, the model writes a short summary into the shell's state. A later question finds it through search, rather than keeping it in context.

The 10 minutes and the 80% are starting points for the evaluation suite to tune. One cost to measure: a background message also reads the open conversation, which adds attention time and may colour its answer.

**What stays deterministic, and why**

A model turn costs seconds at about 11 tokens/s on the reference device, so the fork's measured wins stay. They move to the edges of the system instead of forming a pipeline:

| In the fork | In the shell |
| --- | --- |
| Record the raw event and evidence first | Ingress writes the event log before the message is queued |
| Gate duplicates and noted events (`skip_if_all_noted`) | Each trigger's wake rule: these never wake the model |
| Prepare turn 0 (`attach`, `seed_view`) | The event message arrives with its thumbnail attached |
| Finish after the goal tool (`finish_after_tools`) | A stop rule: a background message ends when its goal capability succeeds |
| Check the result | The capability validates its own input: `notes.append` rejects a malformed line and the model sees the error |

## Engine interface and edge runtime

The shell talks to every engine through one interface. Only four operations are required; the features that make edge runs fast are optional, and the shell falls back when an engine lacks one.

| Engine operation | Required | Fallback when missing |
| --- | --- | --- |
| Describe: model, context length, slots, memory use | yes | none |
| Generate, streaming, with sampling and stop rules | yes | none |
| Tokenize and count tokens, for budgets | yes | none |
| Load and unload a model | yes | none |
| Image input | no | policies that need images refuse to load for this engine |
| Slots with their own KV cache | no | one context; chat waits for a background turn to end |
| Save and restore a prefix | no | the prefix is prefilled again on every run |
| Grammar-constrained decoding | no | schema check after decoding, one retry turn |
| Append tool results to the KV cache directly | no | results are resent as a message |
| Pause and resume a run between turns | no | chat waits for the run's turn to end |

**Backends**

- **Edge runtime**, the project's own. It implements every operation above and is the reference engine.
- **Remote endpoint**, OpenAI- or Anthropic-compatible: a bigger model on another machine, such as Chonkster, or a hosted API. Required operations only.
- Each policy names the engines it may use. Camera runs can be pinned to the local runtime so frames never leave the device.

**The edge runtime**

- **Models:** the families the project runs, today Inkling 2 Mini (hybrid, MoE) with its vision projector. Nothing else until it is needed.
- **Weights and KV:** read from GGUF; 4-bit weights as the Orin repack uses (`Q4_0` with `F16` control tensors), KV in `q4_0` or `q8_0`.
- **Device layer:** a small set of operations per device (quantized matmul, Flash Attention, norms, RoPE, MoE routing), plus a memory planner that knows memory is shared with the CPU. The first device layer is Metal on the Mac mini M4, then CUDA on `sm_87`.
- **Media:** hardware JPEG, video decode and camera streams are plugins on top of the core, not part of it. On Jetson the media plugin uses NVDEC and NVJPG, so `camera.snapshot` needs no separate ffmpeg and GStreamer stack.

## Multimodal pipeline

Images and video are first-class inputs, and the shell owns the path from pixels to tokens. That lets it decide what each frame costs in tokens, and where the detail goes.

**Two input paths**

- **Native projector.** The model's own vision encoder and projector from GGUF (`mmproj`), fed whole images at the model's native resolution. This is the baseline, and its tokens must match the reference implementation.
- **Owned pipeline.** The same encoder, but the shell decides which pixels reach it, at what resolution, and where the resulting tokens sit in the sequence.

**Techniques the design must leave room for** (to explore later, not part of the first build)

- **Subject-aware resolution.** A tracker finds subjects; patches around them go in at full resolution and the rest downscaled. Fewer tokens, with detail where it matters, and the subject's track carries over between frames.
- **Temporal feature caching.** For video or repeated snapshots, encoder features for patches that did not change since the last frame are reused; only changed patches are encoded.
- **Dynamic spatial sparsity.** Tokens for static or empty regions are dropped or merged before they reach the language model.
- **3D M-RoPE coordinate offsets.** Every visual token gets a (time, row, column) position in one shared space. A full-resolution crop, its low-resolution surroundings and the next frame then line up by position, instead of reading as separate images.

**What that means for the design now**

- The engine interface gets an optional operation for visual tokens with explicit 3D positions, beside plain image input. An engine without it gets whole images through the native projector.
- Encoder outputs are addressable and cacheable by source, frame and patch.
- Detail is a capability: the model calls `camera.zoom` with a subject or a region and gets a high-resolution view. Feature caching, sparsity and M-RoPE offsets stay inside the runtime's visual input path, and their cost is recorded in the audit log.
- Every technique is judged by the evaluation suite against the native path on the same clips: tokens used, time, and answer quality.

## Inference integration

With its own edge runtime as the engine, the harness can use what only the engine knows: which tokens are cached, whether a message is waiting, and what the next token is allowed to be.

**One context and a queue**

- The default is one context. Every message shares one always-warm prefix: one system prompt and one capability set. A short header after the prefix names what this message may call. When the context has to be rebuilt, a prefix restores and warms in about 0.8 s on the reference device, against 19–95 s per background run.
- The cost: a question waits behind a running message. The runtime checkpoints between turns, so a question goes next at the end of the current turn, and the paused message resumes after it.
- Several slots stay an optional engine feature, for devices with memory to spare.

**Prefix cache**

- There is one prefix per model and prompt version. It is built and saved at load, and restored whenever the context is rebuilt.
- Today's fork keeps one prefix per policy: the chat prefix is 5,334 tokens and the `protect` prefix 2,562, each restored and warmed in about 0.8 s.
- Policies narrow what a message may call without changing the prefix, so it stays warm.

**Constrained tool calls**

- Tool calls are decoded under a grammar built from the policy's capability schemas. A malformed call or a capability outside the policy cannot be produced, so no turn is spent on a retry. The grammar is not the security boundary: the capability host checks every call against the message's policy, and remote engines have no grammar at all.
- Capability results are appended to the context's KV cache as tokens directly, with no round trip through the chat API.

**Image tokens** are budgeted per policy, today 1,024 per image (`--image-max-tokens`).

**Measured speed on the Orin NX** (from the Inkling 2 Mini lab post, `-ub 512`): prefill 170 tokens/s at 512 tokens and 141 tokens/s at 16,384 tokens deep; generation 12.8 tokens/s, falling to 10.9 tokens/s at 16,384 deep. Each model turn saved by a wake rule, an attachment or a stop rule is several seconds saved.

## Memory budget on the reference device

Today the reference device uses 12.95 GiB of its 15.29 GiB, with about 2.1 GiB available. The weights take most of it, and the shell must leave at least 1.5 GiB free under load, because GPU memory on a Jetson cannot swap.

| Part | Size | Source |
| --- | --- | --- |
| Inkling 2 Mini weights, `hyb-D8-orin-q40` | 9.16 GiB | measured (file) |
| Vision projector, `mmproj-Q8_0` | 0.32 GiB | measured (file) |
| Embedding model, `bge-small-en-v1.5-q8_0` | 0.17 GiB | measured (RSS) |
| KV cache, compute buffers, OS and CUDA context | about 3.3 GiB | the remainder of 12.95 GiB in use |
| Free | about 2.1 GiB available | measured (`free -h`, `tegrastats`) |

**Rules for the shell**

- Weights load without mmap (`-lm none`), so they are not cached twice in unified memory. The lab post measured no speed cost.
- KV cache in `q4_0`. The lab post measured the same speed as `q8_0` at half the KV memory. Today's server still runs `q8_0`.
- The shell refuses a config whose estimated peak leaves less than 1.5 GiB free, and says which part to shrink.
- Memory use per part is reported on a metrics endpoint, so a budget is checked against measurements, not guesses.

With `q4_0` KV, one 65,536-token context should fit in about today's KV footprint. That is an estimate until the shell measures it.

## Audit log and observability

Every run leaves a record that answers "why did it do that?" without guessing. That question took several commands to answer on 2026-11-28, when the model read `/secrets` because of a stale prompt line.

**Per run, one append-only JSONL record set**

- Run id, trigger, policy id and version, prompt hash, prefix cache hit or miss.
- Each turn: tokens in and out, time, and the capability call with its arguments.
- Each capability result: status, duration, a digest, and media by content hash.
- How the run ended: finished, hit a limit, failed a check, or was interrupted.

**Endpoints**

- `GET /runs` and `GET /runs/<id>` to read records.
- `GET /metrics`: tokens per second, queue depth, context use, memory per part, NVDEC use.
- `GET /health`: ready only once prefixes are warm.

**Retention**

Records are kept 30 days and media digests 7 days, as a starting point. Evidence and notes keep their own lifetimes, as today.

## Evaluation suite

The shell ships with an evaluation suite, so kernel work and model changes are measured on the device instead of guessed. It runs from the shell's own command line and stores each result as JSON with the device, build and model hash, so any two builds can be compared.

| Suite | What it answers | Where today's work needed it |
| --- | --- | --- |
| Kernel correctness | Does each kernel match a reference within tolerance, for every shape and type used? | the fork's `test-backend-ops` checks: Flash Attention 54/54, `LOOP_CTRL` 4/4 |
| Placement | Which layers and operations run on the GPU, which fall back to the CPU, and why | the Vulkan run where `NVFP4` weights spilled 11 GB to the CPU |
| Layer profile | Time and memory per layer and operation, for prefill and for decode | finding where decode time goes at 12.8 tokens/s |
| Benchmarks | Prefill and generation tokens/s from depth 0 to 32,768, and peak memory | the lab post's benchmark tables |
| Multimodal | Tokens per image or clip, encoder time, and answer quality against the native path | the owned-pipeline techniques |
| Task replay | The same notes on a recorded day of events, with turns and time per run | `protect` and `backfill` |

**Model parity comes first.** On fixed prompts and images, the runtime must produce the same greedy tokens as the reference build. It is the first gate of the runtime step.

The suite is also a capability set. An agent can run a benchmark or a kernel test through the shell, read the results, and propose the next change, but it cannot install a build on its own.

## Security model

The model's input is untrusted: camera images, webhook text and notes can all carry text written by someone else. So the worst a run can do is bounded by its policy, not by how well the model behaves.

**Rules**

- **No code execution.** There is no shell capability, and no capability takes a command, a script or a raw path.
- **No secrets in context.** Stream URLs, tokens and certificates are capability resources. The model names a camera; the capability resolves it.
- **Narrow file effects.** Notes are append-only, and evidence and raw events are read-only. Each capability gets a handle to its own directory, never the filesystem.
- **Declared network.** A capability reaches only the hosts and ports it declares, such as each camera's host and stream port. These match the firewall policies of the network the device sits on.
- **Authenticated API.** Chat needs a token from the device's own config, and webhook URLs carry a per-trigger secret. Nothing is open without one.
- **Bounded runs.** Turn, tool-call, image, token and time limits apply to every run, chat included.

**Network placement**

In the reference deployment, the device stays in its own network zone. Inbound: the API port, from the networks its owner uses. Outbound: the camera ports, Home Assistant, and the internet for model downloads. Nothing else is allowed in either direction.

## Second application: the cabin greenhouse

The greenhouse is the opposite of the cameras: it acts on the world. That tests the design where the cameras never do, and anything only one of the two needs belongs in a plugin, not the core.

|  | Cameras | Greenhouse |
| --- | --- | --- |
| What it does | Observes | Waters, vents, heats |
| Main data | Images and video | Sensor time series |
| Pace | Events; seconds matter | Minutes to hours |
| Cost of a wrong action | A wrong note | A dead crop or a flooded floor |
| Network | Home network and the tunnel | The cabin, often offline |

**What it adds to the core**

- **An `actuate:<device>` effect** for capabilities that change the physical world, separate from reads and writes, so policies can treat it differently.
- **Interrupts, and hard limits below them.** As on a Lisp machine, the controller raises interrupts (a threshold crossed, a sensor gone quiet) and the model reacts as their handler. The hard limits themselves, such as a maximum temperature or watering time, stay in the controller, its firmware or Home Assistant: a handler that is not running cannot react, so during a power cut, crash or hang the controller keeps the greenhouse safe on its own.
- **Rate limits and confirmation per policy.** A policy can let an actuator run within limits, or require a person to confirm first.
- **A safe state when the shell is not running.** The controller falls back to it on its own, such as watering off and vents open above a set temperature. The shell sends a heartbeat the controller watches, so a hung shell counts as down.
- **Time-series capabilities**, such as `sensors.read` and `sensors.history` with a time range and downsampling. The model asks for the readings it needs instead of getting a dump.
- **Offline first.** The shell runs on a device at the cabin with its queue and state there. Syncing with home is optional.

Sensors and actuators are plugins, often over MCP, for example through Home Assistant. There is no greenhouse hardware yet; it is planned for spring 2027. Keeping the greenhouse to plugins and a controller interface means whatever hardware is chosen then will fit.

## Build plan

The shell replaces the fork in seven steps. Development happens on the Mac mini M4. The Jetson keeps today's server until cut-over, when Inkling's current server is shut down and the shell takes its place.

1. **Engine interface and remote backend.** Define the interface, and implement the remote backend first, pointed at a llama-server on the Mac mini. The harness can then be built and tested before the runtime exists. *Done when* a question and a replayed event work through the interface.
2. **Capabilities, policies and MCP.** The image tools, `events.search`, `notes.append`, the camera plugin with pinned TLS, the MCP client with manifests and sandboxed launch, and the policy checks in the capability host. *Done when* every capability, local or over MCP, is callable from a test harness, a call outside a message's policy is refused, and a prompt naming a capability no plugin provides fails to load.
3. **Messages, queue and API.** Durable priority queue, webhook and timer triggers, wake and stop rules, the asynchronous API and the optional OpenAI adapter. The shell's ingress can record webhooks from here on, so switching them over at cut-over loses nothing. *Done when* `protect` and `backfill` produce the same notes as today on a replay of one day's events, in fewer model turns.
4. **Evaluation suite.** Model parity, benchmarks and task replay against the remote backend, kernel correctness against a CPU reference. It comes before the runtime so every kernel is written against it. *Done when* it reproduces llama-server's numbers on the Mac mini.
5. **Edge runtime, Metal first, then CUDA.** Inkling 2 Mini from GGUF on Metal on the Mac mini, then on CUDA `sm_87` with the ported Orin kernels, one context, prefix save and restore, `q4_0` KV, constrained tool calls, then the native `mmproj` path. *Done when* model parity passes first, then the suite shows it at least as fast as llama.cpp on the Mac mini and as the lab post on the Jetson (prefill 170 tokens/s at 512, generation 12.8 tokens/s), the same vision tokens as the reference, and the memory budget holding.
6. **Audit and cut-over.** The audit log and metrics, then the swap on the Jetson: shut down Inkling's current server, run the shell on its own runtime, and remove the Docker tools container and the `/secrets` mount. *Done when* a week passes with no missed events and every run has a complete record.
7. **After cut-over**, one at a time and each judged by the suite: DSpark speculative decoding, the greenhouse plugins and their controller, and the owned multimodal techniques.

## Open questions

None right now. The name is settled: **llisp**, an LLM Lisp machine.
