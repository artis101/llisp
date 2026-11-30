use std::path::PathBuf;
use std::time::Duration;

use llisp_core::{MediaHandle, MediaKind};
use serde_json::{Value, json};

use crate::http::{Client, HttpError};
use crate::{
    Description, Engine, EngineError, GenerateRequest, GrammarDecoding, ImageInput, ModelRef,
    Output, Piece, Result, Role, Segment, Turn,
};

/// How long `/props` and `/tokenize` may take.
const QUICK: Duration = Duration::from_secs(15);

/// How long one turn may take. Nothing arrives until the turn is complete,
/// reasoning included, so this is the whole turn and not a gap between bytes.
const TURN: Duration = Duration::from_secs(240);

/// A llama-server, reached over its OpenAI-compatible HTTP API: the one on
/// the Mac mini, or a bigger model on another machine.
///
/// It has the four required operations and two optional ones. The server
/// decodes under a grammar, and takes whole images when it was started with
/// a vision projector. Every other optional operation takes its fallback;
/// the server keeps its own KV cache and reports how much of each prompt it
/// reused, but the shell cannot steer it.
#[derive(Debug, Clone)]
pub struct RemoteEngine {
    pub base_url: String,
    pub model: Option<String>,
    /// Where the shell's media store keeps images, as `<id>.jpg`.
    media_dir: Option<PathBuf>,
    /// The server's context length, known once a model is loaded.
    context_len: u32,
    /// Whether the server said it takes images.
    vision: bool,
}

impl RemoteEngine {
    pub const NAME: &'static str = "remote";

    pub fn new(base_url: impl Into<String>) -> Self {
        RemoteEngine {
            base_url: base_url.into(),
            model: None,
            media_dir: None,
            context_len: 0,
            vision: false,
        }
    }

    /// Say where media handles resolve to files. Without it, a context that
    /// carries media cannot be sent.
    pub fn with_media_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.media_dir = Some(dir.into());
        self
    }

    fn client(&self) -> Result<Client> {
        Client::new(&self.base_url).map_err(|error| self.failed(error))
    }

    /// An unreachable server is the failure a person has to act on, so it
    /// is said in those words and with the address.
    fn failed(&self, error: HttpError) -> EngineError {
        match error {
            HttpError::Connect(why) => EngineError::Unavailable(format!(
                "the server at {} is unreachable: {why}",
                self.base_url
            )),
            // A broken connection or a 5xx says the server is in trouble,
            // not that the request was wrong.
            HttpError::Io(_) | HttpError::Status { status: 500.., .. } => {
                EngineError::Unavailable(format!("the server at {}: {error}", self.base_url))
            }
            other => EngineError::Backend(format!("the server at {}: {other}", self.base_url)),
        }
    }

    /// The image part for one handle, read from the media directory.
    fn image_part(&self, handle: &MediaHandle) -> Result<Part> {
        let refuse = |why: String| EngineError::Backend(format!("media {}: {why}", handle.id));
        if handle.kind != MediaKind::Image {
            return Err(refuse("only images can be sent to this engine".into()));
        }
        if !self.vision {
            return Err(refuse("the server does not take images".into()));
        }
        let Some(dir) = &self.media_dir else {
            return Err(refuse("the engine was given no media directory".into()));
        };
        // A handle is a name in the store, never a path out of it.
        let id = &handle.id;
        if id.is_empty() || id.starts_with('.') || id.contains(['/', '\\']) {
            return Err(refuse("not a plain file name".into()));
        }
        let path = dir.join(format!("{id}.jpg"));
        let bytes = std::fs::read(&path)
            .map_err(|error| refuse(format!("cannot read {}: {error}", path.display())))?;
        Ok(Part::Image(format!(
            "data:image/jpeg;base64,{}",
            base64(&bytes)
        )))
    }

    /// Map the context to chat messages.
    ///
    /// Every prefix segment goes into the one system message. A header is
    /// not a message: it is put in square brackets at the top of the next
    /// user message. A result is a user message that opens with `[result] `,
    /// since the server's chat template has no role the shell could use for
    /// it. Neighbours of the same role are merged, because chat templates
    /// expect the roles to alternate.
    fn messages(&self, context: &[Segment]) -> Result<Vec<Value>> {
        let mut system = Vec::new();
        let mut messages: Vec<(&'static str, Vec<Part>)> = Vec::new();
        let mut header: Option<String> = None;
        let mut push = |role: &'static str, parts: Vec<Part>| match messages.last_mut() {
            Some((last, existing)) if *last == role => existing.extend(parts),
            _ => messages.push((role, parts)),
        };

        for segment in context {
            let no_media = |what: &str| match segment.media.first() {
                Some(handle) => Err(EngineError::Backend(format!(
                    "media {}: {what} cannot carry media",
                    handle.id
                ))),
                None => Ok(()),
            };
            let with_media = |text: String| -> Result<Vec<Part>> {
                let mut parts = vec![Part::Text(text)];
                for handle in &segment.media {
                    parts.push(self.image_part(handle)?);
                }
                Ok(parts)
            };
            match segment.role {
                Role::Prefix => {
                    no_media("the prefix")?;
                    system.push(segment.text.as_str());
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
                    push("user", with_media(text)?);
                }
                Role::Model => {
                    no_media("a model turn")?;
                    push("assistant", vec![Part::Text(segment.text.clone())]);
                }
                Role::Result => {
                    push("user", with_media(format!("[result] {}", segment.text))?);
                }
            }
        }
        // A header with no message after it still reaches the model.
        if let Some(header) = header {
            push("user", vec![Part::Text(format!("[{header}]"))]);
        }

        let mut out = Vec::new();
        if !system.is_empty() {
            out.push(json!({"role": "system", "content": system.join("\n\n")}));
        }
        for (role, parts) in messages {
            out.push(json!({"role": role, "content": content(parts)}));
        }
        Ok(out)
    }
}

/// One piece of a message: text, or an image as a `data:` URL.
#[derive(Debug)]
enum Part {
    Text(String),
    Image(String),
}

/// A message's content: a plain string when it is all text, and otherwise
/// the parts in order, with neighbouring texts joined.
fn content(parts: Vec<Part>) -> Value {
    let mut out: Vec<Value> = Vec::new();
    let mut text: Option<String> = None;
    let mut images = false;
    let flush = |text: &mut Option<String>, out: &mut Vec<Value>| {
        if let Some(text) = text.take() {
            out.push(json!({"type": "text", "text": text}));
        }
    };
    for part in parts {
        match part {
            Part::Text(more) => {
                text = Some(match text.take() {
                    Some(earlier) => format!("{earlier}\n\n{more}"),
                    None => more,
                });
            }
            Part::Image(url) => {
                images = true;
                flush(&mut text, &mut out);
                out.push(json!({"type": "image_url", "image_url": {"url": url}}));
            }
        }
    }
    if !images {
        return Value::String(text.unwrap_or_default());
    }
    flush(&mut text, &mut out);
    Value::Array(out)
}

/// Standard base64 with padding, for `data:` URLs.
fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let n = (u32::from(chunk[0]) << 16)
            | (u32::from(*chunk.get(1).unwrap_or(&0)) << 8)
            | u32::from(*chunk.get(2).unwrap_or(&0));
        for (i, shift) in [18, 12, 6, 0].into_iter().enumerate() {
            if i <= chunk.len() {
                out.push(ALPHABET[(n >> shift) as usize & 63] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// A count from a response, if the server reported it.
fn count(response: &Value, pointer: &str) -> Option<u32> {
    response
        .pointer(pointer)
        .and_then(Value::as_u64)
        .map(|n| u32::try_from(n).unwrap_or(u32::MAX))
}

/// A duration llama-server reports in milliseconds, as a float.
fn millis(response: &Value, pointer: &str) -> u64 {
    response
        .pointer(pointer)
        .and_then(Value::as_f64)
        .map_or(0, |ms| ms.max(0.0) as u64)
}

impl Engine for RemoteEngine {
    fn describe(&self) -> Description {
        Description {
            engine: Self::NAME.to_string(),
            model: self.model.clone(),
            context_len: self.context_len,
            slots: 1,
            memory_bytes: 0,
        }
    }

    /// The server already holds its model, so loading is asking what it has:
    /// the context length and whether it takes images.
    fn load(&mut self, model: &ModelRef) -> Result<()> {
        let props = self
            .client()?
            .get("/props", QUICK)
            .map_err(|error| self.failed(error))?;
        self.context_len =
            count(&props, "/default_generation_settings/n_ctx").ok_or_else(|| {
                EngineError::Backend(format!(
                    "the server at {} did not report a context length",
                    self.base_url
                ))
            })?;
        self.vision = props
            .pointer("/modalities/vision")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        self.model = Some(model.name.clone());
        Ok(())
    }

    fn unload(&mut self) -> Result<()> {
        self.model = None;
        self.context_len = 0;
        self.vision = false;
        Ok(())
    }

    fn tokenize(&self, text: &str) -> Result<Vec<u32>> {
        let response = self
            .client()?
            .post("/tokenize", &json!({"content": text}), QUICK)
            .map_err(|error| self.failed(error))?;
        response
            .get("tokens")
            .and_then(Value::as_array)
            .and_then(|tokens| {
                tokens
                    .iter()
                    .map(|token| token.as_u64().and_then(|id| u32::try_from(id).ok()))
                    .collect::<Option<Vec<u32>>>()
            })
            .ok_or_else(|| {
                EngineError::Backend(format!(
                    "the server at {} answered /tokenize without a list of tokens",
                    self.base_url
                ))
            })
    }

    fn generate(
        &mut self,
        request: &GenerateRequest<'_>,
        on_piece: &mut dyn FnMut(Piece<'_>),
    ) -> Result<Turn> {
        let Some(model) = &self.model else {
            return Err(EngineError::NotLoaded);
        };
        let mut body = json!({
            "model": model,
            "messages": self.messages(request.context)?,
            "temperature": request.sampling.temperature,
            "seed": request.sampling.seed,
            // Covers the model's reasoning as well as its answer.
            "max_tokens": request.max_tokens,
            "cache_prompt": true,
        });
        if let Some(grammar) = request.grammar {
            body["grammar"] = Value::String(grammar.gbnf.clone());
        }
        let response = self
            .client()?
            .post("/v1/chat/completions", &body, TURN)
            .map_err(|error| self.failed(error))?;

        // Reasoning arrives in its own field and is left there.
        let content = response
            .pointer("/choices/0/message/content")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                EngineError::Backend(format!(
                    "the server at {} answered without message content",
                    self.base_url
                ))
            })?;
        let mut output = Output::read(content);
        // A reply cut off by the token limit in the middle of a call is a
        // fragment of JSON, not an answer. It is reported as no text at all,
        // which the shell records as the token limit being hit.
        let cut_off = response
            .pointer("/choices/0/finish_reason")
            .and_then(Value::as_str)
            == Some("length");
        if cut_off && matches!(&output, Output::Text(text) if text.starts_with('{')) {
            output = Output::Text(String::new());
        }
        on_piece(Piece::Prefilled);
        if let Some(reasoning) = response
            .pointer("/choices/0/message/reasoning_content")
            .and_then(Value::as_str)
        {
            on_piece(Piece::Thinking(reasoning));
        }
        if let Output::Text(text) = &output {
            on_piece(Piece::Text(text));
        }
        Ok(Turn {
            output,
            tokens_in: count(&response, "/usage/prompt_tokens").unwrap_or(0),
            tokens_out: count(&response, "/usage/completion_tokens").unwrap_or(0),
            tokens_cached: count(&response, "/timings/cache_n")
                .or_else(|| count(&response, "/usage/prompt_tokens_details/cached_tokens"))
                .unwrap_or(0),
            prompt_ms: millis(&response, "/timings/prompt_ms"),
            generate_ms: millis(&response, "/timings/predicted_ms"),
        })
    }

    fn image_input(&mut self) -> Option<&mut dyn ImageInput> {
        if self.vision { Some(self) } else { None }
    }

    fn grammar_decoding(&mut self) -> Option<&mut dyn GrammarDecoding> {
        Some(self)
    }
}

impl GrammarDecoding for RemoteEngine {}

impl ImageInput for RemoteEngine {
    /// The server only says what an image cost after it has been sent.
    fn image_tokens(&self, _image: &MediaHandle) -> Result<u32> {
        Err(EngineError::NotImplemented("remote image token count"))
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use crate::http::fake::{self, Server};
    use crate::{Grammar, Optional, Sampling};
    use llisp_core::ToolCall;

    fn props(vision: bool) -> String {
        fake::ok(&json!({
            "default_generation_settings": {"n_ctx": 16384},
            "modalities": {"vision": vision},
        }))
    }

    fn completion(content: &str) -> String {
        fake::ok(&json!({
            "choices": [{
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": content,
                    "reasoning_content": "{\"capability\":\"never.this\",\"args\":{}}",
                },
            }],
            "usage": {"prompt_tokens": 24, "completion_tokens": 59, "total_tokens": 83},
            "timings": {"cache_n": 20, "prompt_n": 4},
        }))
    }

    fn model() -> ModelRef {
        ModelRef {
            name: "a-model".to_string(),
            path: None,
            projector: None,
        }
    }

    fn request<'a>(context: &'a [Segment], grammar: Option<&'a Grammar>) -> GenerateRequest<'a> {
        GenerateRequest {
            context,
            sampling: Sampling {
                temperature: 0.0,
                seed: 7,
            },
            max_tokens: 512,
            grammar,
        }
    }

    /// Load against a fake server and run one turn that gets `reply`.
    /// Returns the turn, the text passed to `on_text`, and the request body.
    fn turn(
        engine: RemoteEngine,
        vision: bool,
        context: &[Segment],
        grammar: Option<&Grammar>,
        reply: String,
    ) -> (Result<Turn>, Vec<String>, Value) {
        let server = Server::start(vec![props(vision), reply]);
        let mut engine = RemoteEngine {
            base_url: server.base_url.clone(),
            ..engine
        };
        engine.load(&model()).unwrap();
        let mut heard = Vec::new();
        let turn = engine.generate(&request(context, grammar), &mut |piece| {
            if let Piece::Text(text) = piece {
                heard.push(text.to_string());
            }
        });
        let mut requests = server.requests();
        assert_eq!(requests[0].line, "GET /props");
        assert_eq!(requests[1].line, "POST /v1/chat/completions");
        (turn, heard, requests.remove(1).body)
    }

    /// A media directory of its own for one test, holding `files`.
    fn media_dir(test: &str, files: &[(&str, &[u8])]) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("llisp-engine-{}-{test}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (name, bytes) in files {
            std::fs::write(dir.join(name), bytes).unwrap();
        }
        dir
    }

    fn image(id: &str) -> MediaHandle {
        MediaHandle {
            id: id.to_string(),
            kind: MediaKind::Image,
        }
    }

    #[test]
    fn base64_matches_the_standard_vectors() {
        for (plain, encoded) in [
            ("", ""),
            ("f", "Zg=="),
            ("fo", "Zm8="),
            ("foo", "Zm9v"),
            ("foob", "Zm9vYg=="),
            ("fooba", "Zm9vYmE="),
            ("foobar", "Zm9vYmFy"),
        ] {
            assert_eq!(base64(plain.as_bytes()), encoded);
        }
        assert_eq!(base64(&[0xfb, 0xff, 0xfe]), "+//+");
    }

    #[test]
    fn load_asks_the_server_what_it_has() {
        let server = Server::start(vec![props(true), props(false)]);
        let mut engine = RemoteEngine::new(format!("{}/", server.base_url));
        assert_eq!(engine.describe().context_len, 0);
        assert!(!engine.supports(Optional::ImageInput));

        engine.load(&model()).unwrap();
        let description = engine.describe();
        assert_eq!(description.engine, "remote");
        assert_eq!(description.model.as_deref(), Some("a-model"));
        assert_eq!(description.context_len, 16384);
        assert!(engine.supports(Optional::ImageInput));
        assert!(engine.supports(Optional::GrammarDecoding));
        assert!(!engine.supports(Optional::PrefixCache));

        // A server without a projector does not offer image input.
        engine.load(&model()).unwrap();
        assert!(!engine.supports(Optional::ImageInput));
        assert!(engine.supports(Optional::GrammarDecoding));
        assert_eq!(server.requests()[0].line, "GET /props");
    }

    #[test]
    fn an_unreachable_server_is_named_as_such() {
        // Bind and drop, so the port is known to be closed.
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let url = format!("http://127.0.0.1:{port}");
        let mut engine = RemoteEngine::new(&url);
        match engine.load(&model()) {
            Err(EngineError::Unavailable(why)) => {
                assert!(why.contains("unreachable"), "{why}");
                assert!(why.contains(&url), "{why}");
            }
            other => panic!("expected an unavailable error, got {other:?}"),
        }
        assert_eq!(engine.describe().model, None);

        let mut engine = RemoteEngine::new("https://example.test");
        assert!(matches!(
            engine.load(&model()),
            Err(EngineError::Backend(_))
        ));
    }

    #[test]
    fn generate_needs_a_loaded_model() {
        let mut engine = RemoteEngine::new("http://127.0.0.1:1");
        let result = engine.generate(&request(&[], None), &mut |_| {});
        assert_eq!(result, Err(EngineError::NotLoaded));
    }

    #[test]
    fn tokenize_posts_the_text_and_returns_the_ids() {
        let server = Server::start(vec![
            fake::ok(&json!({"tokens": [32205, 150770]})),
            fake::ok(&json!({"tokens": [{"id": 1, "piece": "x"}]})),
        ]);
        let engine = RemoteEngine::new(&server.base_url);
        assert_eq!(engine.tokenize("hello world").unwrap(), [32205, 150770]);
        assert!(matches!(engine.tokenize("x"), Err(EngineError::Backend(_))));
        let requests = server.requests();
        assert_eq!(requests[0].line, "POST /tokenize");
        assert_eq!(requests[0].body, json!({"content": "hello world"}));
    }

    #[test]
    fn the_context_maps_to_alternating_messages() {
        let context = [
            Segment::new(Role::Prefix, "You are the shell's model."),
            Segment::new(Role::Prefix, "Capabilities: notes.append."),
            // An earlier question, kept as the open conversation.
            Segment::new(Role::Header, "This message may call: ."),
            Segment::new(Role::User, "What is on the list?"),
            Segment::new(Role::Model, "Milk."),
            // The message being handled.
            Segment::new(Role::Header, "This message may call: notes.append."),
            Segment::new(Role::User, "Add eggs."),
            Segment::new(
                Role::Model,
                r#"{"capability":"notes.append","args":{"text":"eggs"}}"#,
            ),
            Segment::new(Role::Result, r#"{"ok":true}"#),
        ];
        let (turn, _, body) = turn(
            RemoteEngine::new(""),
            false,
            &context,
            None,
            completion("Done."),
        );
        turn.unwrap();

        assert_eq!(
            body["messages"],
            json!([
                {
                    "role": "system",
                    "content": "You are the shell's model.\n\nCapabilities: notes.append.",
                },
                {
                    "role": "user",
                    "content": "[This message may call: .]\nWhat is on the list?",
                },
                {"role": "assistant", "content": "Milk."},
                {
                    "role": "user",
                    "content": "[This message may call: notes.append.]\nAdd eggs.",
                },
                {
                    "role": "assistant",
                    "content": r#"{"capability":"notes.append","args":{"text":"eggs"}}"#,
                },
                {"role": "user", "content": r#"[result] {"ok":true}"#},
            ])
        );
        assert_eq!(body["model"], "a-model");
        assert_eq!(body["temperature"], 0.0);
        assert_eq!(body["seed"], 7);
        assert_eq!(body["max_tokens"], 512);
        assert_eq!(body["cache_prompt"], true);
        // No grammar was asked for, so none is sent.
        assert!(body.get("grammar").is_none());
    }

    #[test]
    fn neighbours_of_one_role_are_merged() {
        let context = [
            Segment::new(Role::User, "First."),
            Segment::new(Role::User, "Second."),
            Segment::new(Role::Model, "One."),
            Segment::new(Role::Model, "Two."),
            // A result is a user message, so the next message joins it and
            // its header lands between the two.
            Segment::new(Role::Result, "{}"),
            Segment::new(Role::Header, "This message may call: notes.append."),
            Segment::new(Role::User, "Next."),
            Segment::new(Role::Model, "Three."),
            // Nothing follows this header; it is still sent.
            Segment::new(Role::Header, "This message may call: ."),
        ];
        let (turn, _, body) = turn(
            RemoteEngine::new(""),
            false,
            &context,
            None,
            completion("ok"),
        );
        turn.unwrap();
        assert_eq!(
            body["messages"],
            json!([
                {"role": "user", "content": "First.\n\nSecond."},
                {"role": "assistant", "content": "One.\n\nTwo."},
                {
                    "role": "user",
                    "content":
                        "[result] {}\n\n[This message may call: notes.append.]\nNext.",
                },
                {"role": "assistant", "content": "Three."},
                {"role": "user", "content": "[This message may call: .]"},
            ])
        );
    }

    #[test]
    fn media_becomes_image_parts_read_from_the_media_dir() {
        let dir = media_dir("parts", &[("frame1.jpg", b"foo"), ("frame2.jpg", b"fo")]);
        let context = [
            Segment::new(Role::Header, "This message may call: camera.snapshot."),
            Segment {
                role: Role::User,
                text: "What is this?".to_string(),
                media: vec![image("frame1")],
            },
            Segment::new(Role::Model, r#"{"capability":"camera.snapshot","args":{}}"#),
            Segment {
                role: Role::Result,
                text: r#"{"frame":"[media frame2]"}"#.to_string(),
                media: vec![image("frame2")],
            },
            Segment::new(Role::User, "And now?"),
        ];
        let (turn, _, body) = turn(
            RemoteEngine::new("").with_media_dir(&dir),
            true,
            &context,
            None,
            completion("A door."),
        );
        turn.unwrap();
        assert_eq!(
            body["messages"],
            json!([
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "[This message may call: camera.snapshot.]\nWhat is this?",
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/jpeg;base64,Zm9v"},
                        },
                    ],
                },
                {
                    "role": "assistant",
                    "content": r#"{"capability":"camera.snapshot","args":{}}"#,
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": r#"[result] {"frame":"[media frame2]"}"#},
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/jpeg;base64,Zm8="},
                        },
                        {"type": "text", "text": "And now?"},
                    ],
                },
            ])
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Run `generate` on a context whose one user message carries `handle`,
    /// and return the error. Nothing is sent, so only `/props` is served.
    fn media_error(engine: RemoteEngine, vision: bool, handle: MediaHandle) -> String {
        let server = Server::start(vec![props(vision)]);
        let mut engine = RemoteEngine {
            base_url: server.base_url.clone(),
            ..engine
        };
        engine.load(&model()).unwrap();
        let context = [Segment {
            role: Role::Result,
            text: "{}".to_string(),
            media: vec![handle],
        }];
        let result = engine.generate(&request(&context, None), &mut |_| {});
        server.requests();
        match result {
            Err(EngineError::Backend(why)) => why,
            other => panic!("expected a backend error, got {other:?}"),
        }
    }

    #[test]
    fn media_that_cannot_be_sent_is_an_error_naming_the_handle() {
        let dir = media_dir("missing", &[("secret.jpg", b"x")]);
        let with_dir = || RemoteEngine::new("").with_media_dir(&dir);

        let why = media_error(with_dir(), true, image("gone"));
        assert!(
            why.contains("media gone") && why.contains("cannot read"),
            "{why}"
        );

        let why = media_error(RemoteEngine::new(""), true, image("frame1"));
        assert!(
            why.contains("media frame1") && why.contains("no media directory"),
            "{why}"
        );

        let why = media_error(with_dir(), false, image("secret"));
        assert!(
            why.contains("media secret") && why.contains("does not take images"),
            "{why}"
        );

        // A handle is a name in the store, not a way out of it.
        let inner = dir.join("inner");
        std::fs::create_dir_all(&inner).unwrap();
        let engine = RemoteEngine::new("").with_media_dir(&inner);
        let why = media_error(engine, true, image("../secret"));
        assert!(why.contains("not a plain file name"), "{why}");

        let video = MediaHandle {
            id: "secret".to_string(),
            kind: MediaKind::Video,
        };
        let why = media_error(with_dir(), true, video);
        assert!(
            why.contains("media secret") && why.contains("only images"),
            "{why}"
        );

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn the_grammar_is_sent_when_the_request_has_one() {
        let grammar = Grammar::for_capabilities(&[]);
        let context = [Segment::new(Role::User, "Hi.")];
        let (turn, _, body) = turn(
            RemoteEngine::new(""),
            false,
            &context,
            Some(&grammar),
            completion("Hello."),
        );
        turn.unwrap();
        assert_eq!(body["grammar"], Value::String(grammar.gbnf.clone()));
    }

    #[test]
    fn a_text_answer_is_trimmed_counted_and_passed_on_once() {
        let context = [Segment::new(Role::User, "Hi.")];
        let (turn, heard, _) = turn(
            RemoteEngine::new(""),
            false,
            &context,
            None,
            completion("\n Hello there. \n"),
        );
        assert_eq!(
            turn.unwrap(),
            Turn {
                output: Output::Text("Hello there.".to_string()),
                tokens_in: 24,
                tokens_out: 59,
                tokens_cached: 20,
                prompt_ms: 0,
                generate_ms: 0,
            }
        );
        assert_eq!(heard, ["Hello there."]);
    }

    #[test]
    fn a_call_is_parsed_and_not_passed_on_as_text() {
        let context = [Segment::new(Role::User, "Add eggs.")];
        let (turn, heard, _) = turn(
            RemoteEngine::new(""),
            false,
            &context,
            None,
            completion("{\"capability\":\"notes.append\",\"args\":{ \"text\" : \"eggs\" }}\n"),
        );
        assert_eq!(
            turn.unwrap().output,
            Output::Call(ToolCall {
                capability: "notes.append".to_string(),
                args: json!({"text": "eggs"}),
            })
        );
        assert!(heard.is_empty());
    }

    #[test]
    fn a_brace_that_is_not_a_call_stays_text() {
        for content in [
            // Cut off by the token limit.
            r#"{"capability":"notes.append","args":{"text":"eg"#,
            // JSON, but not a call.
            r#"{"answer": 42}"#,
            // The arguments are not an object.
            r#"{"capability":"notes.append","args":5}"#,
            r#"{"capability":7,"args":{}}"#,
            "{curly} braces in prose",
            // What the server sends when the token limit ran out during the
            // model's reasoning: no answer at all.
            "",
        ] {
            let context = [Segment::new(Role::User, "Hi.")];
            let (turn, heard, _) = turn(
                RemoteEngine::new(""),
                false,
                &context,
                None,
                completion(content),
            );
            assert_eq!(turn.unwrap().output, Output::Text(content.to_string()));
            assert_eq!(heard, [content]);
        }
    }

    #[test]
    fn counts_the_server_leaves_out_are_zero() {
        let reply = fake::chunked(
            &json!({"choices": [{"message": {"role": "assistant", "content": "Hi."}}]}),
            16,
        );
        let context = [Segment::new(Role::User, "Hi.")];
        let (turn, _, _) = turn(RemoteEngine::new(""), false, &context, None, reply);
        assert_eq!(
            turn.unwrap(),
            Turn {
                output: Output::Text("Hi.".to_string()),
                tokens_in: 0,
                tokens_out: 0,
                tokens_cached: 0,
                prompt_ms: 0,
                generate_ms: 0,
            }
        );
    }

    #[test]
    fn a_server_error_reaches_the_caller_with_its_status() {
        let context = [Segment::new(Role::User, "Hi.")];
        let reply = fake::response(
            "400 Bad Request",
            r#"{"error":{"code":400,"message":"failed to parse grammar"}}"#,
        );
        let (turn, heard, _) = turn(RemoteEngine::new(""), false, &context, None, reply);
        match turn {
            Err(EngineError::Backend(why)) => {
                assert!(why.contains("HTTP 400"), "{why}");
                assert!(why.contains("failed to parse grammar"), "{why}");
            }
            other => panic!("expected a backend error, got {other:?}"),
        }
        assert!(heard.is_empty());

        // A 200 with no message in it is an error too, not an empty answer.
        let (turn, _, _) = turn_without_content();
        assert!(matches!(turn, Err(EngineError::Backend(_))));
    }

    fn turn_without_content() -> (Result<Turn>, Vec<String>, Value) {
        let context = [Segment::new(Role::User, "Hi.")];
        turn(
            RemoteEngine::new(""),
            false,
            &context,
            None,
            fake::ok(&json!({"choices": []})),
        )
    }

    /// The real thing. Runs only when `LLISP_TEST_SERVER` holds the base URL
    /// of a llama-server, and sends it a handful of small requests. With
    /// `LLISP_TEST_IMAGE` set to a JPEG file, it also sends that image.
    #[test]
    fn a_real_server_loads_tokenizes_answers_and_calls() {
        let Ok(url) = std::env::var("LLISP_TEST_SERVER") else {
            eprintln!("LLISP_TEST_SERVER is not set; skipping the real-server test");
            return;
        };
        let mut engine = RemoteEngine::new(url);
        engine.load(&model()).unwrap();
        let description = engine.describe();
        println!("describe: {description:?}");
        assert!(description.context_len > 0);
        let vision = engine.supports(Optional::ImageInput);
        println!("image input: {vision}");
        assert!(engine.supports(Optional::GrammarDecoding));

        let tokens = engine.tokenize("hello world").unwrap();
        println!("tokenize: {tokens:?}");
        assert!(!tokens.is_empty());

        let prefix = Segment::new(
            Role::Prefix,
            "You are the model inside a small device. Answer in one short sentence. \
             To call a capability, answer with JSON only, in exactly this shape: \
             {\"capability\":\"<name>\",\"args\":{...}}. \
             notes.append saves a note; its args are {\"text\": string}.",
        );
        let ask = |engine: &mut RemoteEngine, context: &[Segment], grammar: &Grammar| {
            let mut heard = Vec::new();
            let turn = engine
                .generate(
                    &GenerateRequest {
                        context,
                        sampling: Sampling::default(),
                        max_tokens: 1024,
                        grammar: Some(grammar),
                    },
                    &mut |piece| {
                        if let Piece::Text(text) = piece {
                            heard.push(text.to_string());
                        }
                    },
                )
                .unwrap();
            println!("turn: {turn:?}");
            (turn, heard)
        };

        // A text answer, under the grammar of a policy with no capabilities.
        let nothing = Grammar::for_capabilities(&[]);
        let context = [
            prefix.clone(),
            Segment::new(Role::Header, "This message may call: ."),
            Segment::new(Role::User, "What is the capital of France?"),
        ];
        let (turn, heard) = ask(&mut engine, &context, &nothing);
        let Output::Text(text) = &turn.output else {
            panic!("expected text, got {:?}", turn.output);
        };
        assert!(text.contains("Paris"), "{text}");
        assert_eq!(heard, std::slice::from_ref(text));
        assert!(turn.tokens_in > 0 && turn.tokens_out > 0);

        // A call, under the grammar of a policy that grants the capability.
        let spec = serde_json::from_value(json!({
            "id": "notes.append@1",
            "summary": "",
            "args": {},
            "result": {},
            "effects": [],
        }))
        .unwrap();
        let granted = Grammar::for_capabilities(&[&spec]);
        let mut context = vec![
            prefix.clone(),
            Segment::new(Role::Header, "This message may call: notes.append."),
            Segment::new(Role::User, "Use notes.append to save the note: buy milk"),
        ];
        let (turn, heard) = ask(&mut engine, &context, &granted);
        let Output::Call(call) = &turn.output else {
            panic!("expected a call, got {:?}", turn.output);
        };
        assert_eq!(call.capability, "notes.append");
        assert!(call.args.is_object());
        assert!(heard.is_empty());
        // The prefix is usually still in the server's cache from the first
        // turn. The server is shared, so that is printed and not asserted.
        println!("cached on the second turn: {}", turn.tokens_cached);

        // The result goes back as a user message and the run can end.
        context.push(Segment::new(
            Role::Model,
            serde_json::to_string(call).unwrap(),
        ));
        context.push(Segment::new(Role::Result, r#"{"ok":true}"#));
        let (turn, _) = ask(&mut engine, &context, &granted);
        assert!(matches!(turn.output, Output::Text(_)), "{:?}", turn.output);

        let Ok(image) = std::env::var("LLISP_TEST_IMAGE") else {
            println!("LLISP_TEST_IMAGE is not set; no image was sent");
            return;
        };
        assert!(vision, "the server does not take images");
        let dir = media_dir("real", &[]);
        std::fs::copy(Path::new(&image), dir.join("frame.jpg")).unwrap();
        let mut engine = engine.with_media_dir(&dir);
        let context = [
            prefix,
            Segment::new(Role::Header, "This message may call: ."),
            Segment {
                role: Role::User,
                text: "What is in this picture?".to_string(),
                media: vec![super::tests::image("frame")],
            },
        ];
        let (turn, _) = ask(&mut engine, &context, &nothing);
        assert!(matches!(turn.output, Output::Text(_)), "{:?}", turn.output);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
