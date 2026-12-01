//! The API server: the routes in [`crate::api`], over plain HTTP/1.1.
//!
//! It holds only an [`Ingress`], so it can accept a message or serve an
//! answer while the model is in the middle of a run. Every route needs the
//! device token except `/`, which is a static page that holds no data and
//! asks for the token itself.
//!
//! Small on purpose: one thread per connection, one request per connection,
//! bodies capped, timeouts on every read and write. It is meant for the
//! owner's own network, not the internet.

use std::{
    fs,
    io::{self, BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use llisp_channels::Signal;
use llisp_core::{MessageId, now};
use serde_json::{Value, json};

use crate::{Error, Ingress, Status};

const PAGE: &str = include_str!("page.html");
const MAX_HEADER: usize = 16 * 1024;
/// Big enough for a webhook with an image inline.
const MAX_BODY: usize = 1024 * 1024;
const TIMEOUT: Duration = Duration::from_secs(15);
const MAX_CONNECTIONS: usize = 32;
/// How long an event stream waits before it sends a blank line.
const KEEPALIVE: Duration = Duration::from_secs(10);

/// What the server needs besides the ingress: the token, and where the
/// read-only operator views find notes and media.
#[derive(Clone)]
pub struct Server {
    pub ingress: Ingress,
    pub token: String,
    pub state_dir: PathBuf,
}

struct Request {
    method: String,
    path: String,
    query: String,
    bearer: Option<String>,
    body: Vec<u8>,
}

struct Response {
    status: u16,
    content_type: &'static str,
    body: Vec<u8>,
}

impl Response {
    fn json(status: u16, value: Value) -> Response {
        Response {
            status,
            content_type: "application/json",
            body: value.to_string().into_bytes(),
        }
    }

    fn error(status: u16, why: &str) -> Response {
        Response::json(status, json!({ "error": why }))
    }
}

impl Server {
    /// Listen and serve on a thread of its own. Returns once the socket is
    /// bound, so a caller knows the address was free.
    pub fn start(self, listen: &str) -> io::Result<thread::JoinHandle<()>> {
        let listener = TcpListener::bind(listen)?;
        let live = Arc::new(AtomicUsize::new(0));
        Ok(thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(stream) = stream else {
                    // Out of descriptors, most likely. Do not spin on it.
                    thread::sleep(Duration::from_millis(100));
                    continue;
                };
                // More than this at once is not the owner's page: drop it.
                if live.fetch_add(1, Ordering::SeqCst) >= MAX_CONNECTIONS {
                    live.fetch_sub(1, Ordering::SeqCst);
                    continue;
                }
                let (server, live) = (self.clone(), live.clone());
                thread::spawn(move || {
                    let _ = server.connection(stream);
                    live.fetch_sub(1, Ordering::SeqCst);
                });
            }
        }))
    }

    fn connection(&self, mut stream: TcpStream) -> io::Result<()> {
        stream.set_read_timeout(Some(TIMEOUT))?;
        stream.set_write_timeout(Some(TIMEOUT))?;
        let deadline = Instant::now() + TIMEOUT;
        let response = match read_request(&stream, deadline) {
            Ok(request) => {
                if let Some(id) = self.wants_events(&request) {
                    return self.events(stream, id, &request.query);
                }
                self.route(&request)
            }
            Err(why) => Response::error(400, why),
        };
        let reason = match response.status {
            200 => "OK",
            202 => "Accepted",
            400 => "Bad Request",
            401 => "Unauthorized",
            404 => "Not Found",
            405 => "Method Not Allowed",
            503 => "Service Unavailable",
            _ => "Error",
        };
        write!(
            stream,
            "HTTP/1.1 {} {reason}\r\nContent-Type: {}\r\nContent-Length: {}\r\n\
             Cache-Control: no-store\r\nConnection: close\r\n\r\n",
            response.status,
            response.content_type,
            response.body.len()
        )?;
        stream.write_all(&response.body)?;
        stream.flush()
    }

    fn route(&self, request: &Request) -> Response {
        let segments: Vec<&str> = request
            .path
            .split('/')
            .filter(|segment| !segment.is_empty())
            .collect();
        let get = request.method == "GET";
        let post = request.method == "POST";

        if get && segments.is_empty() {
            return Response {
                status: 200,
                content_type: "text/html; charset=utf-8",
                body: PAGE.as_bytes().to_vec(),
            };
        }
        // The one route a URL secret opens. Matched before the token, so a
        // device that can only post to a URL can push; never the token in
        // a URL.
        // `/v1/agent/trigger/<name>/<secret>` is the URL the earlier agent
        // server took, so a sender set up for it keeps working unchanged.
        if let (true, ["channels", name, secret] | ["v1", "agent", "trigger", name, secret]) =
            (post, segments.as_slice())
        {
            return self.receive(name, secret, request);
        }
        if !self.authorized(request) {
            return Response::error(401, "this needs the device token");
        }
        let result = match segments.as_slice() {
            ["health"] if get => Ok(self.health()),
            ["metrics"] if get => Ok(self.metrics()),
            ["messages"] if post => self.submit(request),
            ["messages", id] if get => Ok(self.message(id)),
            ["messages", _, "events"] => Ok(Response::error(405, "wrong method for this route")),
            ["conversation", "clear"] if post => {
                self.ingress.clear_conversation();
                Ok(Response::json(202, json!({ "cleared": true })))
            }
            ["conversation", "clear"] => Ok(Response::error(405, "wrong method for this route")),
            ["channels", name] if post => self.arrive(name, request),
            ["events"] if get => self.event_log(&request.query),
            ["runs"] if get => self.runs(&request.query),
            ["runs", id] if get => self.run(id),
            ["notes"] if get => Ok(self.notes()),
            ["media", id] if get => Ok(self.media(id)),
            [
                "health" | "metrics" | "messages" | "runs" | "notes" | "events",
                ..,
            ]
            | ["channels" | "media", _] => Ok(Response::error(405, "wrong method for this route")),
            _ => Ok(Response::error(404, "no such route")),
        };
        result.unwrap_or_else(|error| Response::error(503, &error.to_string()))
    }

    /// The message whose events an authorized request asks to follow.
    fn wants_events(&self, request: &Request) -> Option<MessageId> {
        let segments: Vec<&str> = request
            .path
            .split('/')
            .filter(|segment| !segment.is_empty())
            .collect();
        match segments.as_slice() {
            ["messages", id, "events"] if request.method == "GET" && self.authorized(request) => {
                parse_id(id)
            }
            _ => None,
        }
    }

    /// Follow a message's run: one JSON event per line, as they happen,
    /// from the first (or from `?from=`) to the end. A blank line now and
    /// then keeps the connection alive and finds out when the page left.
    fn events(&self, mut stream: TcpStream, id: MessageId, query: &str) -> io::Result<()> {
        let mut from = query
            .split('&')
            .find_map(|pair| pair.strip_prefix("from="))
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(0);
        let Some((first, mut done)) = self.ingress.follow(id, from, Duration::ZERO) else {
            let body = json!({ "error": "this message has no live record" }).to_string();
            write!(
                stream,
                "HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\n\
                 Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )?;
            return stream.flush();
        };
        stream.set_nodelay(true)?;
        write!(
            stream,
            "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\n\
             Cache-Control: no-store\r\nX-Accel-Buffering: no\r\nConnection: close\r\n\r\n"
        )?;
        let mut events = first;
        loop {
            let mut out = String::new();
            for event in &events {
                out.push_str(&event.to_string());
                out.push('\n');
            }
            from += events.len();
            if out.is_empty() {
                out.push('\n');
            }
            stream.write_all(out.as_bytes())?;
            stream.flush()?;
            if done {
                return Ok(());
            }
            match self.ingress.follow(id, from, KEEPALIVE) {
                Some((more, ended)) => (events, done) = (more, ended),
                None => return Ok(()),
            }
        }
    }

    fn authorized(&self, request: &Request) -> bool {
        // Compared in full, whatever the length, so timing says nothing.
        let Some(given) = &request.bearer else {
            return false;
        };
        let (given, want) = (given.as_bytes(), self.token.as_bytes());
        let mut difference = given.len() ^ want.len();
        for (index, byte) in want.iter().enumerate() {
            difference |= usize::from(byte ^ given.get(index).copied().unwrap_or(0));
        }
        difference == 0
    }

    fn health(&self) -> Response {
        let vitals = self.ingress.vitals();
        if vitals.ready {
            Response::json(200, json!({ "status": "ok" }))
        } else {
            Response::json(
                503,
                json!({ "status": "warming", "error": vitals.last_error }),
            )
        }
    }

    fn metrics(&self) -> Response {
        let vitals = self.ingress.vitals();
        let mut metrics = serde_json::to_value(&vitals).unwrap_or_default();
        metrics["queue_depth"] = json!(self.ingress.queue_depth());
        metrics["uptime_seconds"] = json!(now().saturating_sub(vitals.started_at));
        Response::json(200, metrics)
    }

    fn submit(&self, request: &Request) -> Result<Response, Error> {
        let Some(text) = body_field(request, "text") else {
            return Ok(Response::error(400, "send {\"text\": \"...\"}"));
        };
        let id = self.ingress.ask(&text)?;
        Ok(Response::json(202, json!({ "id": id.to_string() })))
    }

    fn message(&self, id: &str) -> Response {
        let Some(id) = parse_id(id) else {
            return Response::error(400, "not a message id");
        };
        match self.ingress.status(id) {
            Status::Unknown => Response::error(404, "no message has this id"),
            Status::Queued => {
                Response::json(200, json!({ "id": id.to_string(), "status": "queued" }))
            }
            Status::Done(answer) => {
                let mut value = serde_json::to_value(&answer).unwrap_or_default();
                value["id"] = json!(id.to_string());
                value["status"] = json!("done");
                Response::json(200, value)
            }
        }
    }

    fn arrive(&self, channel: &str, request: &Request) -> Result<Response, Error> {
        if !self.ingress.has_channel(channel) {
            return Ok(Response::error(404, "no such channel"));
        }
        let (Some(key), Some(body)) = (body_field(request, "key"), body_field(request, "body"))
        else {
            return Ok(Response::error(
                400,
                "send {\"key\": \"...\", \"body\": \"...\"}",
            ));
        };
        let queued = self.ingress.arrive(channel, Signal::new(key, body))?;
        Ok(Response::json(
            202,
            json!({ "recorded": true, "id": queued.map(|id| id.to_string()) }),
        ))
    }

    /// A payload in a channel's own format. An unknown channel and a wrong
    /// secret get the same answer.
    fn receive(&self, channel: &str, secret: &str, request: &Request) -> Response {
        match self.ingress.receive(channel, secret, &request.body) {
            None => Response::error(404, "no such route"),
            Some(Ok(queued)) => Response::json(
                202,
                json!({
                    "recorded": queued.len(),
                    "ids": queued.iter().flatten().map(|id| id.to_string()).collect::<Vec<_>>(),
                }),
            ),
            Some(Err(Error::Channel(why))) => Response::error(400, &why),
            Some(Err(error)) => Response::error(503, &error.to_string()),
        }
    }

    /// The latest events, newest first. `?limit=` caps how many and
    /// `?channel=` keeps one channel. Each carries the note lines that name
    /// its key, so the page shows what the model made of it.
    fn event_log(&self, query: &str) -> Result<Response, Error> {
        let param = |name: &str| {
            query
                .split('&')
                .find_map(|pair| pair.strip_prefix(name)?.strip_prefix('='))
        };
        let limit = param("limit")
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(50)
            .min(500);
        let mut events = self.ingress.event_log(param("channel"), limit)?;
        let notes =
            fs::read_to_string(self.state_dir.join("notes").join("notes.md")).unwrap_or_default();
        for event in &mut events {
            let key = event["key"].as_str().unwrap_or_default().to_string();
            // A short key such as `tick` would match notes by accident.
            if key.len() < 8 {
                continue;
            }
            let matching: Vec<&str> = notes.lines().filter(|line| line.contains(&key)).collect();
            if !matching.is_empty() {
                event["notes"] = json!(matching);
            }
        }
        Ok(Response::json(200, json!({ "events": events })))
    }

    /// The latest audit records, newest last. `?limit=` caps how many.
    fn runs(&self, query: &str) -> Result<Response, Error> {
        let limit = query
            .split('&')
            .find_map(|pair| pair.strip_prefix("limit="))
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(200)
            .min(2000);
        let records = self.ingress.audit().records()?;
        let from = records.len().saturating_sub(limit);
        Ok(Response::json(200, json!({ "records": records[from..] })))
    }

    fn run(&self, id: &str) -> Result<Response, Error> {
        let records = self.ingress.audit().run(id)?;
        if records.is_empty() {
            return Ok(Response::error(404, "no run has this id"));
        }
        Ok(Response::json(200, json!({ "records": records })))
    }

    /// The notes, as the operator reads them. The model reaches the same
    /// file only through its capabilities.
    fn notes(&self) -> Response {
        let notes =
            fs::read_to_string(self.state_dir.join("notes").join("notes.md")).unwrap_or_default();
        let lines: Vec<&str> = notes.lines().collect();
        let from = lines.len().saturating_sub(500);
        Response::json(200, json!({ "lines": lines[from..] }))
    }

    fn media(&self, id: &str) -> Response {
        // An id is a hex digest. Anything else never becomes a path.
        let plain = !id.is_empty() && id.len() <= 64 && id.chars().all(|c| c.is_ascii_hexdigit());
        if !plain {
            return Response::error(400, "not a media id");
        }
        // A view the model reads a grid on has a plain twin for people.
        let media = self.state_dir.join("media");
        let shown = fs::read(media.join(format!("{id}{}", llisp_caps::image::PLAIN)))
            .or_else(|_| fs::read(media.join(format!("{id}.jpg"))));
        match shown {
            Ok(body) => Response {
                status: 200,
                content_type: "image/jpeg",
                body,
            },
            Err(_) => Response::error(404, "no media has this id"),
        }
    }
}

/// `m000012` or `12`.
fn parse_id(text: &str) -> Option<MessageId> {
    text.trim_start_matches('m').parse().ok().map(MessageId)
}

fn body_field(request: &Request, field: &str) -> Option<String> {
    let body: Value = serde_json::from_slice(&request.body).ok()?;
    let text = body.get(field)?.as_str()?.trim();
    (!text.is_empty()).then(|| text.to_string())
}

/// A stream that must be read by a deadline. The socket's own timeout only
/// bounds one read, so a client sending a byte now and then could hold a
/// connection for as long as it liked.
struct Until<'a> {
    stream: &'a TcpStream,
    deadline: Instant,
}

impl Read for Until<'_> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let left = self.deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(io::ErrorKind::TimedOut.into());
        }
        self.stream.set_read_timeout(Some(left))?;
        self.stream.read(buffer)
    }
}

fn read_request(stream: &TcpStream, deadline: Instant) -> Result<Request, &'static str> {
    let stream = Until { stream, deadline };
    let mut reader = BufReader::new(stream.take((MAX_HEADER + MAX_BODY) as u64));
    let mut line = String::new();
    reader.read_line(&mut line).map_err(|_| "no request")?;
    let mut parts = line.split_whitespace();
    let (Some(method), Some(target)) = (parts.next(), parts.next()) else {
        return Err("not an HTTP request");
    };
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    let mut request = Request {
        method: method.to_string(),
        path: path.to_string(),
        query: query.to_string(),
        bearer: None,
        body: Vec::new(),
    };

    let mut length = 0usize;
    let mut read = line.len();
    loop {
        line.clear();
        let count = reader.read_line(&mut line).map_err(|_| "bad headers")?;
        read += count;
        if count == 0 || read > MAX_HEADER {
            return Err("headers too long");
        }
        let header = line.trim_end();
        if header.is_empty() {
            break;
        }
        let Some((name, value)) = header.split_once(':') else {
            continue;
        };
        let value = value.trim();
        if name.eq_ignore_ascii_case("content-length") {
            length = value.parse().map_err(|_| "bad content length")?;
        } else if name.eq_ignore_ascii_case("authorization") {
            request.bearer = value
                .strip_prefix("Bearer ")
                .or_else(|| value.strip_prefix("bearer "))
                .map(|token| token.trim().to_string());
        }
    }
    if length > MAX_BODY {
        return Err("body too large");
    }
    request.body = vec![0; length];
    reader
        .read_exact(&mut request.body)
        .map_err(|_| "body shorter than its length")?;
    Ok(request)
}
