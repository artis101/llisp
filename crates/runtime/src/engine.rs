//! The engine the shell talks to: [`EdgeRuntime`] is the project's own
//! implementation of `llisp_engine::Engine`, built from the pieces in this
//! crate. A turn is: map the shell's segments to chat messages, render the
//! prompt, bring the one sequence in memory up to it, then generate token
//! by token while a parser splits reasoning from the answer.
//!
//! The sequence is kept between turns. The shell sends its whole context
//! every time, and almost all of it is what was sent before, so a turn
//! evaluates only what follows the longest shared prefix.

use std::{
    collections::HashMap,
    fs,
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};

use llisp_core::{MediaHandle, ToolCall};
use llisp_engine::{
    Description, Engine, EngineError, GenerateRequest, GrammarDecoding, ImageInput, ModelRef,
    Output, PrefixCache, Result, Role, Segment, Turn,
};

use crate::{
    chat::{self, ChatVocab, Delta, Effort, Message, Parser, Part, PromptPart, Region},
    model::{Input, Mark, Model, State},
    sample::{self, Constraint, Controls, Sampler, SamplerParams, TokenTable},
    tokenizer::Tokenizer,
    vision::Projector,
};

/// The longest sequence the runtime holds. Keys and values for this many
/// positions are a little over 1 GiB.
pub const CONTEXT_LEN: u32 = 8192;

/// Turns an image into the embeddings the model reads in its place.
pub trait Embedder: Send {
    /// One `n_embd` run per image token, row after row.
    fn embed_jpeg(&self, jpeg: &[u8]) -> std::result::Result<Vec<f32>, String>;
}

impl Embedder for Projector {
    fn embed_jpeg(&self, jpeg: &[u8]) -> std::result::Result<Vec<f32>, String> {
        let started = Instant::now();
        let image = crate::vision::decode_jpeg(jpeg).map_err(|error| error.to_string())?;
        let decoded = started.elapsed();
        let started = Instant::now();
        let embeddings = self
            .embed_rgb(image.width, image.height, &image.rgb8)
            .map_err(|error| error.to_string())?;
        if timing() {
            eprintln!(
                "timing: {}x{} image decoded in {:.2} s, embedded in {:.2} s{}",
                image.width,
                image.height,
                decoded.as_secs_f32(),
                started.elapsed().as_secs_f32(),
                if self.on_device() {
                    " on the device"
                } else {
                    " on the processor"
                }
            );
        }
        Ok(embeddings.data)
    }
}

/// One position of the sequence: a token, or one row of an image.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Item {
    Token(u32),
    Image { id: Arc<str>, row: u32 },
}

struct Loaded {
    name: String,
    model: Model,
    tokenizer: Tokenizer,
    embedder: Option<Box<dyn Embedder>>,
    state: State,
    /// What the state has evaluated, position by position.
    seq: Vec<Item>,
    /// The final hidden state of the last position.
    hidden: Option<Vec<f32>>,
    /// Points the sequence can be cut back to, oldest first. The first is
    /// the empty sequence.
    marks: Vec<Mark>,
    /// Embeddings by media id, so an image in the context is projected
    /// once.
    images: HashMap<Arc<str>, Arc<Vec<f32>>>,
    end_message: u32,
    /// The vocabulary as the grammar matcher wants it.
    table: Arc<TokenTable>,
    /// Parsed grammars by their text: a policy's grammar comes back with
    /// every turn.
    grammars: HashMap<String, Arc<sample::Grammar>>,
}

impl ChatVocab for Tokenizer {
    fn id_of_special(&self, text: &str) -> Option<u32> {
        self.special(text)
    }

    fn piece(&self, id: u32) -> &[u8] {
        self.token_to_piece(id)
    }
}

fn backend(error: impl std::fmt::Display) -> EngineError {
    EngineError::Backend(error.to_string())
}

/// The shell's segments as chat messages, and the media they carry in the
/// order the prompt will ask for it. The same mapping as the remote
/// engine's, so both engines put the same prompt in front of the model.
fn messages(context: &[Segment]) -> Result<(Vec<Message>, Vec<&MediaHandle>)> {
    let mut system: Vec<&str> = Vec::new();
    let mut out: Vec<Message> = Vec::new();
    let mut media: Vec<&MediaHandle> = Vec::new();
    let mut header: Option<String> = None;
    let push = |out: &mut Vec<Message>, role: chat::Role, text: String, images: usize| {
        let message = match out.last_mut() {
            Some(last) if last.role == role => last,
            _ => {
                out.push(Message::new(role, Vec::new()));
                out.last_mut().expect("just pushed")
            }
        };
        match message.parts.last_mut() {
            Some(Part::Text(earlier)) => {
                earlier.push_str("\n\n");
                earlier.push_str(&text);
            }
            _ => message.parts.push(Part::Text(text)),
        }
        message
            .parts
            .extend(std::iter::repeat_n(Part::Image, images));
    };
    for segment in context {
        let no_media = |what: &str| match segment.media.first() {
            Some(handle) => Err(EngineError::Backend(format!(
                "media {}: {what} cannot carry media",
                handle.id
            ))),
            None => Ok(()),
        };
        match segment.role {
            Role::Prefix => {
                no_media("the prefix")?;
                system.push(&segment.text);
            }
            Role::Header => {
                no_media("a header")?;
                header = Some(match header.take() {
                    Some(earlier) => format!("{earlier}\n{}", segment.text),
                    None => segment.text.clone(),
                });
            }
            Role::User => {
                let text = match header.take() {
                    Some(header) => format!("[{header}]\n{}", segment.text),
                    None => segment.text.clone(),
                };
                push(&mut out, chat::Role::User, text, segment.media.len());
                media.extend(&segment.media);
            }
            Role::Model => {
                no_media("a model turn")?;
                push(&mut out, chat::Role::Assistant, segment.text.clone(), 0);
            }
            Role::Result => {
                let text = format!("[result] {}", segment.text);
                push(&mut out, chat::Role::User, text, segment.media.len());
                media.extend(&segment.media);
            }
        }
    }
    if let Some(header) = header {
        push(&mut out, chat::Role::User, format!("[{header}]"), 0);
    }
    if !system.is_empty() {
        out.insert(0, Message::text(chat::Role::System, system.join("\n\n")));
    }
    Ok((out, media))
}

/// What the model's answer is. Output that opens with `{` is a call only
/// if it is exactly one: a capability name and an object of arguments.
fn output(content: &str) -> Output {
    // Only the blanks the answer grammar itself keeps out of an answer's
    // start: a wider trim would let an answer that the grammar took as
    // text, for the other blank it opens with, be read as a call.
    let text = content.trim_matches([' ', '\t', '\n', '\r']);
    if !text.starts_with('{') {
        return Output::Text(text.to_string());
    }
    match serde_json::from_str::<ToolCall>(text) {
        Ok(call) if call.args.is_object() => Output::Call(call),
        _ => Output::Text(text.to_string()),
    }
}

impl Loaded {
    /// The prompt as positions: text tokenized with control tokens
    /// recognized, as the reference does, and each image as its rows.
    fn items(
        &mut self,
        prompt: &chat::Prompt,
        media: &[&MediaHandle],
        dir: Option<&PathBuf>,
    ) -> Result<Vec<Item>> {
        let mut items = Vec::new();
        for part in &prompt.parts {
            match part {
                PromptPart::Text(text) => {
                    items.extend(
                        self.tokenizer
                            .tokenize(text, true)
                            .into_iter()
                            .map(Item::Token),
                    );
                }
                // A message's own text is never control tokens.
                PromptPart::Input(text) => {
                    items.extend(
                        self.tokenizer
                            .tokenize(text, false)
                            .into_iter()
                            .map(Item::Token),
                    );
                }
                PromptPart::Image(index) => {
                    let handle = media.get(*index).ok_or_else(|| {
                        backend("the prompt asks for an image the context does not carry")
                    })?;
                    let id: Arc<str> = Arc::from(handle.id.as_str());
                    let rows = self.image(&id, dir)?.len() / self.model.hp.n_embd;
                    items.extend((0..rows as u32).map(|row| Item::Image {
                        id: Arc::clone(&id),
                        row,
                    }));
                }
            }
        }
        Ok(items)
    }

    /// An image's embeddings, projected on first use.
    fn image(&mut self, id: &Arc<str>, dir: Option<&PathBuf>) -> Result<Arc<Vec<f32>>> {
        if let Some(rows) = self.images.get(id) {
            return Ok(Arc::clone(rows));
        }
        let refuse = |why: String| EngineError::Backend(format!("media {id}: {why}"));
        let plain = |c: char| c.is_ascii_alphanumeric() || c == '-' || c == '_';
        if id.is_empty() || !id.chars().all(plain) {
            return Err(refuse("not a media id".into()));
        }
        let Some(embedder) = &self.embedder else {
            return Err(refuse("the model was loaded without a projector".into()));
        };
        let Some(dir) = dir else {
            return Err(refuse("the engine was given no media directory".into()));
        };
        let jpeg =
            fs::read(dir.join(format!("{id}.jpg"))).map_err(|error| refuse(error.to_string()))?;
        let rows = Arc::new(embedder.embed_jpeg(&jpeg).map_err(refuse)?);
        if rows.is_empty() || !rows.len().is_multiple_of(self.model.hp.n_embd) {
            return Err(refuse("the projector gave no whole embeddings".into()));
        }
        // A handful of frames is all a context ever holds.
        if self.images.len() >= 16 {
            self.images.clear();
        }
        self.images.insert(Arc::clone(id), Arc::clone(&rows));
        Ok(rows)
    }

    /// Evaluates the next items of the sequence, some blocks at a time:
    /// positions that go through the model together are much faster than
    /// one after another, the more so the more of them there are.
    fn extend(&mut self, items: &[Item]) -> Result<()> {
        let end = Item::Token(self.end_message);
        // A block's end is where two prompts most often part ways, and a
        // mark records the state where a run through the model stopped:
        // so a run is whole blocks, as many short ones as make it worth
        // it, and its end is marked.
        let mut runs: Vec<&[Item]> = Vec::new();
        let (mut from, mut to) = (0, 0);
        for block in items.split_inclusive(|item| *item == end) {
            if to > from && to - from + block.len() > RUN {
                runs.push(&items[from..to]);
                from = to;
            }
            to += block.len();
        }
        runs.push(&items[from..to]);
        for block in runs.into_iter().filter(|run| !run.is_empty()) {
            let images: Vec<Arc<Vec<f32>>> = block
                .iter()
                .filter_map(|item| match item {
                    Item::Image { id, .. } => Some(self.images.get(id).cloned()),
                    Item::Token(_) => None,
                })
                .collect::<Option<_>>()
                .ok_or_else(|| backend("an image left the cache while it was being read"))?;
            let e = self.model.hp.n_embd;
            let mut images = images.iter();
            let inputs: Vec<Input> = block
                .iter()
                .map(|item| match item {
                    Item::Token(id) => Input::Token(*id),
                    Item::Image { row, .. } => {
                        let rows = images.next().expect("one per image item");
                        let at = *row as usize * e;
                        Input::Embedding(&rows[at..at + e])
                    }
                })
                .collect();
            self.hidden = Some(self.model.steps(&mut self.state, &inputs));
            self.seq.extend_from_slice(block);
            if block.last() == Some(&end) {
                self.mark();
            }
        }
        Ok(())
    }

    fn mark(&mut self) {
        if self
            .marks
            .last()
            .is_some_and(|mark| mark.pos() == self.state.pos())
        {
            return;
        }
        if self.marks.len() >= 96 {
            // Keep the oldest, which the warm prefix needs, and the newest.
            self.marks.remove(self.marks.len() / 2);
        }
        self.marks.push(self.state.mark());
    }

    /// Brings the sequence to exactly `items`, evaluating only what the
    /// state does not already hold. Returns how many positions were kept.
    fn sync(&mut self, items: &[Item]) -> Result<u32> {
        if items.is_empty() {
            return Err(backend("the prompt is empty"));
        }
        let common = self
            .seq
            .iter()
            .zip(items)
            .take_while(|(have, want)| have == want)
            .count();
        if common == items.len() && common == self.seq.len() && self.hidden.is_some() {
            return Ok(common as u32);
        }
        // The last position is always evaluated, for its hidden state.
        let limit = common.min(items.len() - 1);
        while self.marks.last().is_some_and(|mark| mark.pos() > limit) {
            self.marks.pop();
        }
        // The latest mark the state can still go back to. A long run may
        // have let go of what a late mark needs; the warm prefix is pinned
        // and can always be returned to.
        let mut rewound = false;
        while let Some(mark) = self.marks.last() {
            if self.state.rewind(mark) {
                rewound = true;
                break;
            }
            self.marks.pop();
        }
        if !rewound {
            self.state = State::new(&self.model);
            self.marks = vec![self.state.mark()];
        }
        let kept = self.state.pos();
        self.seq.truncate(kept);
        self.hidden = None;
        self.extend(&items[kept..])?;
        self.mark();
        Ok(kept as u32)
    }
}

/// Whether `LLISP_TIMING` asks for a line of timings per turn on stderr.
fn timing() -> bool {
    std::env::var_os("LLISP_TIMING").is_some()
}

/// Positions the engine aims to give the model at a time, when the
/// blocks are short enough to choose.
const RUN: usize = 1024;

/// The project's own engine.
pub struct EdgeRuntime {
    loaded: Option<Loaded>,
    media_dir: Option<PathBuf>,
    /// Makes the projector for a model that names one.
    #[allow(clippy::type_complexity)]
    projector:
        Option<Box<dyn Fn(&std::path::Path) -> std::result::Result<Box<dyn Embedder>, String>>>,
}

impl Default for EdgeRuntime {
    fn default() -> Self {
        Self::new()
    }
}

impl EdgeRuntime {
    pub const NAME: &'static str = "edge";

    pub fn new() -> Self {
        EdgeRuntime {
            loaded: None,
            media_dir: None,
            projector: None,
        }
    }

    /// The runtime on the device this machine has.
    pub fn for_this_device() -> Result<Self> {
        Ok(EdgeRuntime::new())
    }

    /// Say where media handles resolve to files, as `<id>.jpg`.
    pub fn with_media_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.media_dir = Some(dir.into());
        self
    }

    /// Say how a projector file becomes an [`Embedder`], in place of the
    /// built-in projector.
    pub fn with_projector(
        mut self,
        open: impl Fn(&std::path::Path) -> std::result::Result<Box<dyn Embedder>, String> + 'static,
    ) -> Self {
        self.projector = Some(Box::new(open));
        self
    }

    fn loaded(&mut self) -> Result<&mut Loaded> {
        self.loaded.as_mut().ok_or(EngineError::NotLoaded)
    }

    fn prepare(&mut self, context: &[Segment]) -> Result<(u32, u32, Region)> {
        let dir = self.media_dir.clone();
        let loaded = self.loaded()?;
        let (messages, media) = messages(context)?;
        let prompt = chat::render(&messages, Effort::default()).map_err(backend)?;
        let started = Instant::now();
        let items = loaded.items(&prompt, &media, dir.as_ref())?;
        let read = started.elapsed();
        if items.len() >= CONTEXT_LEN as usize {
            return Err(backend(format!(
                "the context is {} positions and the engine holds {CONTEXT_LEN}",
                items.len()
            )));
        }
        let started = Instant::now();
        let kept = loaded.sync(&items)?;
        if timing() {
            let new = items.len() - kept as usize;
            let took = started.elapsed().as_secs_f32();
            eprintln!(
                "timing: prompt read (tokens, images) {:.2} s; {new} of {} positions evaluated in {took:.2} s, {:.1}/s",
                read.as_secs_f32(),
                items.len(),
                new as f32 / took.max(1e-6)
            );
        }
        Ok((items.len() as u32, kept, prompt.starts_in))
    }
}

impl Engine for EdgeRuntime {
    fn describe(&self) -> Description {
        Description {
            engine: Self::NAME.to_string(),
            model: self.loaded.as_ref().map(|loaded| loaded.name.clone()),
            context_len: CONTEXT_LEN,
            slots: 1,
            memory_bytes: self.loaded.as_ref().map_or(0, |loaded| {
                loaded.model.bytes() + loaded.state.bytes() as u64
            }),
        }
    }

    fn load(&mut self, model: &ModelRef) -> Result<()> {
        let Some(path) = &model.path else {
            return Err(backend("the edge engine needs the model's file path"));
        };
        let tokenizer = Tokenizer::open(path).map_err(backend)?;
        let weights = Model::open(path).map_err(backend)?;
        let embedder: Option<Box<dyn Embedder>> = match (&model.projector, &self.projector) {
            (Some(path), Some(open)) => Some(open(path).map_err(backend)?),
            (Some(path), None) => Some(Box::new(Projector::open(path).map_err(backend)?)),
            (None, _) => None,
        };
        let end_message = tokenizer
            .special("<|end_message|>")
            .ok_or_else(|| backend("the vocabulary has no <|end_message|>"))?;
        let state = State::new(&weights);
        let marks = vec![state.mark()];
        let table = Arc::new(TokenTable::new(&tokenizer));
        self.loaded = Some(Loaded {
            name: model.name.clone(),
            model: weights,
            tokenizer,
            embedder,
            state,
            seq: Vec::new(),
            hidden: None,
            marks,
            images: HashMap::new(),
            end_message,
            table,
            grammars: HashMap::new(),
        });
        Ok(())
    }

    fn unload(&mut self) -> Result<()> {
        self.loaded = None;
        Ok(())
    }

    fn tokenize(&self, text: &str) -> Result<Vec<u32>> {
        match &self.loaded {
            Some(loaded) => Ok(loaded.tokenizer.tokenize(text, false)),
            None => Err(EngineError::NotLoaded),
        }
    }

    fn generate(
        &mut self,
        request: &GenerateRequest<'_>,
        on_text: &mut dyn FnMut(&str),
    ) -> Result<Turn> {
        let (tokens_in, tokens_cached, starts_in) = self.prepare(request.context)?;
        let loaded = self.loaded()?;
        let budget = (CONTEXT_LEN - tokens_in).min(request.max_tokens);
        let mut generated: Vec<u32> = Vec::new();
        // The grammar binds inside the answer block only. The model opens
        // its turn with block headers and, usually, a thinking block; a
        // grammar that had to match those would either forbid them or, by
        // accepting them as free text, accept everything after them too.
        let mut constraint = match request.grammar {
            Some(grammar) => {
                let parsed = match loaded.grammars.get(&grammar.gbnf) {
                    Some(parsed) => Arc::clone(parsed),
                    None => {
                        let parsed =
                            Arc::new(sample::Grammar::parse(&grammar.gbnf).map_err(backend)?);
                        loaded
                            .grammars
                            .insert(grammar.gbnf.clone(), Arc::clone(&parsed));
                        parsed
                    }
                };
                Some(
                    Constraint::with_controls(
                        parsed,
                        Arc::clone(&loaded.table),
                        Controls::Rejected,
                    )
                    .with_end_tokens(&[loaded.end_message]),
                )
            }
            None => None,
        };
        let mut sampler = Sampler::new(SamplerParams {
            temperature: request.sampling.temperature,
            seed: request.sampling.seed,
            ..SamplerParams::default()
        });
        let mut spent = [Duration::ZERO; 3];
        // Whether every token of the answer went through the grammar.
        let mut vouched = true;
        let mut scores: Option<Vec<f32>> = None;
        let parsed = {
            let mut parser = Parser::new(&loaded.tokenizer, starts_in).map_err(backend)?;
            while (generated.len() as u32) < budget {
                let started = Instant::now();
                let hidden = loaded
                    .hidden
                    .as_ref()
                    .ok_or_else(|| backend("no position has been evaluated"))?;
                // A position evaluated here left its scores with it.
                let logits = match scores.take() {
                    Some(scores) => scores,
                    None => loaded.model.logits(hidden),
                };
                spent[0] += started.elapsed();
                let started = Instant::now();
                let bound = constraint
                    .as_ref()
                    .filter(|_| parser.region() == Region::Text);
                let id = sampler
                    .sample(&logits, bound)
                    .ok_or_else(|| backend("the grammar allows no token here"))?;
                generated.push(id);
                let step = parser.feed(id);
                if let (Some(constraint), Region::Text) = (&mut constraint, step.region) {
                    if id == loaded.end_message {
                        // A later answer block starts the grammar again.
                        constraint.reset();
                    } else if constraint.accept(id).is_err() {
                        // The parser read as answer text a token the
                        // grammar was not asked about and does not take:
                        // the model wrote text where a block's header
                        // belongs. It is let through as text, and the
                        // answer is then not one the grammar vouches for.
                        vouched = false;
                    }
                }
                if let Delta::Content(text) = step.delta {
                    on_text(&text);
                }
                spent[1] += started.elapsed();
                if parser.region() == Region::Ended {
                    break;
                }
                let started = Instant::now();
                // The parser borrows the tokenizer, not the state.
                let (hidden, next) = loaded
                    .model
                    .step_scored(&mut loaded.state, Input::Token(id));
                scores = Some(next);
                loaded.hidden = Some(hidden);
                loaded.seq.push(Item::Token(id));
                spent[2] += started.elapsed();
            }
            parser.finish()
        };
        if timing() {
            let [logits, sample, step] = spent.map(|d| d.as_secs_f32());
            eprintln!(
                "timing: {} tokens generated: logits {logits:.2} s, sampling {sample:.2} s, positions {step:.2} s",
                generated.len()
            );
        }
        if std::env::var_os("LLISP_TRACE_TOKENS").is_some() {
            // The raw turn, control tokens spelled out, for debugging.
            let raw: Vec<u8> = generated
                .iter()
                .flat_map(|&id| loaded.tokenizer.token_to_text(id).to_vec())
                .collect();
            eprintln!("turn: {}", String::from_utf8_lossy(&raw));
        }
        let mut output = output(&parsed.content);
        // A call is only taken from an answer the grammar vouches for.
        if !vouched && matches!(output, Output::Call(_)) {
            output = Output::Text(parsed.content.clone());
        }
        // A turn cut off in the middle of a call is a fragment of JSON,
        // not an answer: no text, which the shell records as the limit.
        if !parsed.ended && matches!(&output, Output::Text(text) if text.starts_with('{')) {
            output = Output::Text(String::new());
        }
        Ok(Turn {
            output,
            tokens_in,
            tokens_out: generated.len() as u32,
            tokens_cached,
        })
    }

    fn prefix_cache(&mut self) -> Option<&mut dyn PrefixCache> {
        Some(self)
    }

    fn image_input(&mut self) -> Option<&mut dyn ImageInput> {
        let has = self
            .loaded
            .as_ref()
            .is_some_and(|loaded| loaded.embedder.is_some());
        if has { Some(self) } else { None }
    }

    fn grammar_decoding(&mut self) -> Option<&mut dyn GrammarDecoding> {
        Some(self)
    }
}

/// The warm prefix is the head of the one sequence: saving it evaluates
/// it, and every later turn finds it already there.
impl PrefixCache for EdgeRuntime {
    fn save(&mut self, _key: &str, prefix: &[Segment]) -> Result<()> {
        self.prepare(prefix)?;
        self.loaded()?.state.pin();
        Ok(())
    }

    fn restore(&mut self, _key: &str) -> Result<bool> {
        Ok(self
            .loaded
            .as_ref()
            .is_some_and(|loaded| !loaded.seq.is_empty()))
    }
}

impl GrammarDecoding for EdgeRuntime {}

impl ImageInput for EdgeRuntime {
    fn image_tokens(&self, _image: &MediaHandle) -> Result<u32> {
        // The projector gives one embedding per 40 by 40 pixels; a frame
        // from the media backend is at most 1280 wide.
        Ok(1024)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segments_map_to_the_same_messages_as_the_remote_engine() {
        let context = [
            Segment::new(Role::Prefix, "You are the shell's model."),
            Segment::new(Role::Prefix, "Capabilities: notes.append."),
            Segment::new(Role::Header, "This message may call: ."),
            Segment::new(Role::User, "What is on the list?"),
            Segment::new(Role::Model, "Milk."),
            Segment::new(Role::Header, "This message may call: notes.append."),
            Segment::new(Role::User, "Add eggs."),
            Segment::new(Role::Model, r#"{"capability":"notes.append","args":{}}"#),
            Segment::new(Role::Result, r#"{"ok":true}"#),
            Segment::new(Role::Result, "{}"),
        ];
        let (messages, media) = messages(&context).unwrap();
        assert!(media.is_empty());
        let texts: Vec<(chat::Role, &str)> = messages
            .iter()
            .map(|message| match message.parts.as_slice() {
                [Part::Text(text)] => (message.role, text.as_str()),
                other => panic!("one text expected, got {other:?}"),
            })
            .collect();
        assert_eq!(
            texts,
            [
                (
                    chat::Role::System,
                    "You are the shell's model.\n\nCapabilities: notes.append."
                ),
                (
                    chat::Role::User,
                    "[This message may call: .]\nWhat is on the list?"
                ),
                (chat::Role::Assistant, "Milk."),
                (
                    chat::Role::User,
                    "[This message may call: notes.append.]\nAdd eggs."
                ),
                (
                    chat::Role::Assistant,
                    r#"{"capability":"notes.append","args":{}}"#
                ),
                (chat::Role::User, "[result] {\"ok\":true}\n\n[result] {}"),
            ]
        );
    }

    #[test]
    fn output_is_a_call_only_when_it_is_exactly_one() {
        assert_eq!(output("  hello "), Output::Text("hello".into()));
        assert!(matches!(
            output(r#"{"capability":"notes.read","args":{"last":2}}"#),
            Output::Call(_)
        ));
        assert!(matches!(
            output(r#"{"capability":"notes.read""#),
            Output::Text(_)
        ));
    }
}
