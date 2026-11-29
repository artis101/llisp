//! A minimal blocking HTTP/1.1 client: GET and POST of JSON over plain
//! `http://`, one connection per request. It is all the remote engine needs
//! to talk to a llama-server on the local network, and it keeps the crate
//! free of an HTTP stack and an async runtime.

use std::fmt;
use std::io::{self, BufRead, BufReader, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

use serde_json::Value;

/// How long a connection attempt may take, per resolved address.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);

/// How much of an error body is kept in [`HttpError::Status`].
const EXCERPT_CHARS: usize = 200;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum HttpError {
    /// The base URL is not one this client can use.
    Url(String),
    /// Nothing answered at the address.
    Connect(String),
    /// The connection broke or timed out after it was made.
    Io(String),
    /// The server answered with a status outside 2xx.
    Status { status: u16, body: String },
    /// The response was not HTTP, or its body was not JSON.
    Malformed(String),
}

impl fmt::Display for HttpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HttpError::Url(why) => write!(f, "bad server address: {why}"),
            HttpError::Connect(why) => write!(f, "cannot connect: {why}"),
            HttpError::Io(why) => write!(f, "connection failed: {why}"),
            HttpError::Status { status, body } => write!(f, "HTTP {status}: {body}"),
            HttpError::Malformed(why) => write!(f, "malformed response: {why}"),
        }
    }
}

/// One server, addressed by its base URL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Client {
    /// `host:port`, as it goes in the `Host` header and to the resolver.
    authority: String,
    /// Path the base URL ends in, without a trailing slash. Usually empty.
    base_path: String,
}

impl Client {
    /// Accepts `http://host[:port][/path]`. Anything else, `https://`
    /// included, is refused here and not at the first request.
    pub(crate) fn new(base_url: &str) -> Result<Client, HttpError> {
        let Some(rest) = base_url.strip_prefix("http://") else {
            return Err(HttpError::Url(format!(
                "{base_url} is not an http:// address; only plain http is supported"
            )));
        };
        let (authority, path) = match rest.find('/') {
            Some(slash) => rest.split_at(slash),
            None => (rest, ""),
        };
        if authority.is_empty() {
            return Err(HttpError::Url(format!("{base_url} has no host")));
        }
        let has_port = authority
            .rsplit_once(':')
            .is_some_and(|(_, port)| !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()));
        let authority = if has_port {
            authority.to_string()
        } else {
            format!("{authority}:80")
        };
        Ok(Client {
            authority,
            base_path: path.trim_end_matches('/').to_string(),
        })
    }

    pub(crate) fn get(&self, path: &str, timeout: Duration) -> Result<Value, HttpError> {
        self.request("GET", path, None, timeout)
    }

    pub(crate) fn post(
        &self,
        path: &str,
        body: &Value,
        timeout: Duration,
    ) -> Result<Value, HttpError> {
        self.request("POST", path, Some(body), timeout)
    }

    /// `timeout` bounds every single read and write. A generation that is
    /// not streamed sends nothing until it is done, so the caller passes a
    /// timeout as long as the longest turn it is willing to wait for.
    fn request(
        &self,
        method: &str,
        path: &str,
        body: Option<&Value>,
        timeout: Duration,
    ) -> Result<Value, HttpError> {
        let mut stream = self.connect()?;
        let io = |error: io::Error| match error.kind() {
            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut => HttpError::Io(format!(
                "no answer to {method} {path} within {} s",
                timeout.as_secs()
            )),
            _ => HttpError::Io(error.to_string()),
        };
        stream.set_read_timeout(Some(timeout)).map_err(io)?;
        stream.set_write_timeout(Some(timeout)).map_err(io)?;

        let mut request = format!(
            "{method} {}{path} HTTP/1.1\r\nHost: {}\r\nAccept: application/json\r\nConnection: close\r\n",
            self.base_path, self.authority
        )
        .into_bytes();
        match body {
            Some(body) => {
                let body = body.to_string();
                request.extend_from_slice(
                    format!(
                        "Content-Type: application/json\r\nContent-Length: {}\r\n\r\n",
                        body.len()
                    )
                    .as_bytes(),
                );
                request.extend_from_slice(body.as_bytes());
            }
            None => request.extend_from_slice(b"\r\n"),
        }
        stream.write_all(&request).map_err(io)?;
        stream.flush().map_err(io)?;

        let (status, body) =
            read_response(&mut BufReader::new(stream)).map_err(|error| match error.kind() {
                io::ErrorKind::InvalidData => HttpError::Malformed(error.to_string()),
                _ => io(error),
            })?;
        if !(200..300).contains(&status) {
            let text = String::from_utf8_lossy(&body);
            let mut excerpt: String = text.trim().chars().take(EXCERPT_CHARS).collect();
            if text.trim().chars().count() > EXCERPT_CHARS {
                excerpt.push_str("...");
            }
            return Err(HttpError::Status {
                status,
                body: excerpt,
            });
        }
        serde_json::from_slice(&body)
            .map_err(|error| HttpError::Malformed(format!("the body is not JSON: {error}")))
    }

    /// Try every address the name resolves to, each with its own timeout.
    fn connect(&self) -> Result<TcpStream, HttpError> {
        let addresses = self
            .authority
            .to_socket_addrs()
            .map_err(|error| HttpError::Connect(format!("{}: {error}", self.authority)))?;
        let mut last = "the name resolved to no address".to_string();
        for address in addresses {
            match TcpStream::connect_timeout(&address, CONNECT_TIMEOUT) {
                Ok(stream) => return Ok(stream),
                Err(error) => last = error.to_string(),
            }
        }
        Err(HttpError::Connect(format!("{}: {last}", self.authority)))
    }
}

fn invalid(why: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, why.into())
}

/// One line without its line ending. Header bytes are not required to be
/// UTF-8, so anything else is replaced and not refused.
fn read_line(reader: &mut impl BufRead) -> io::Result<String> {
    let mut line = Vec::new();
    reader.read_until(b'\n', &mut line)?;
    if line.last() != Some(&b'\n') {
        return Err(invalid("the connection closed in the middle of a line"));
    }
    Ok(String::from_utf8_lossy(&line).trim_end().to_string())
}

/// Read a whole response: the status, and the body with any chunking undone.
fn read_response(reader: &mut impl BufRead) -> io::Result<(u16, Vec<u8>)> {
    let status_line = read_line(reader)?;
    let mut parts = status_line.split_whitespace();
    let status = match (parts.next(), parts.next()) {
        (Some(version), Some(code)) if version.starts_with("HTTP/1.") => code.parse::<u16>().ok(),
        _ => None,
    }
    .ok_or_else(|| invalid(format!("not an HTTP status line: {status_line:?}")))?;

    let mut content_length = None;
    let mut chunked = false;
    loop {
        let line = read_line(reader)?;
        if line.is_empty() {
            break;
        }
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        let value = value.trim();
        if name.eq_ignore_ascii_case("content-length") {
            content_length = Some(
                value
                    .parse::<usize>()
                    .map_err(|_| invalid(format!("bad Content-Length: {value:?}")))?,
            );
        } else if name.eq_ignore_ascii_case("transfer-encoding") {
            chunked = value.to_ascii_lowercase().contains("chunked");
        }
    }

    let mut body = Vec::new();
    if chunked {
        loop {
            let line = read_line(reader)?;
            // A chunk size may be followed by extensions after a semicolon.
            let size = line.split(';').next().unwrap_or_default().trim();
            let size = usize::from_str_radix(size, 16)
                .map_err(|_| invalid(format!("bad chunk size: {line:?}")))?;
            if size == 0 {
                // Trailers, if any, are not needed.
                break;
            }
            let start = body.len();
            body.resize(start + size, 0);
            reader.read_exact(&mut body[start..])?;
            read_line(reader)?;
        }
    } else if let Some(length) = content_length {
        body.resize(length, 0);
        reader.read_exact(&mut body)?;
    } else {
        reader.read_to_end(&mut body)?;
    }
    Ok((status, body))
}

/// An in-process server for tests: it answers each connection with the next
/// canned response and hands back what it was sent.
#[cfg(test)]
pub(crate) mod fake {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;
    use std::thread::JoinHandle;

    use serde_json::Value;

    /// One request as the server received it.
    #[derive(Debug)]
    pub(crate) struct Request {
        /// Method and path, such as `POST /tokenize`.
        pub line: String,
        /// Header lines, lower-cased.
        pub headers: Vec<String>,
        /// The JSON body, or `Null` when there was none.
        pub body: Value,
    }

    pub(crate) struct Server {
        pub base_url: String,
        thread: JoinHandle<Vec<Request>>,
    }

    impl Server {
        /// Serve `responses` in order, one connection each, then stop.
        pub(crate) fn start(responses: Vec<String>) -> Server {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let base_url = format!("http://{}", listener.local_addr().unwrap());
            let thread = std::thread::spawn(move || {
                let mut requests = Vec::new();
                for response in responses {
                    let (stream, _) = listener.accept().unwrap();
                    let mut reader = BufReader::new(stream);
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    let line = line.trim_end().trim_end_matches(" HTTP/1.1").to_string();
                    let mut headers = Vec::new();
                    let mut length = 0;
                    loop {
                        let mut header = String::new();
                        reader.read_line(&mut header).unwrap();
                        let header = header.trim_end().to_ascii_lowercase();
                        if header.is_empty() {
                            break;
                        }
                        if let Some(value) = header.strip_prefix("content-length:") {
                            length = value.trim().parse().unwrap();
                        }
                        headers.push(header);
                    }
                    let mut body = vec![0; length];
                    reader.read_exact(&mut body).unwrap();
                    let body = if body.is_empty() {
                        Value::Null
                    } else {
                        serde_json::from_slice(&body).unwrap()
                    };
                    requests.push(Request {
                        line,
                        headers,
                        body,
                    });
                    reader.get_mut().write_all(response.as_bytes()).unwrap();
                }
                requests
            });
            Server { base_url, thread }
        }

        /// The requests received, once every response has been served.
        pub(crate) fn requests(self) -> Vec<Request> {
            self.thread.join().unwrap()
        }
    }

    /// A response with a status line and a `Content-Length` body.
    pub(crate) fn response(status: &str, body: &str) -> String {
        format!(
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
    }

    pub(crate) fn ok(body: &Value) -> String {
        response("200 OK", &body.to_string())
    }

    /// The same body as [`ok`], sent in chunks of at most `size` bytes.
    pub(crate) fn chunked(body: &Value, size: usize) -> String {
        let body = body.to_string();
        let mut out = "HTTP/1.1 200 OK\r\ntransfer-encoding: Chunked\r\n\r\n".to_string();
        let mut rest = body.as_str();
        while !rest.is_empty() {
            let mut cut = size.min(rest.len());
            while !rest.is_char_boundary(cut) {
                cut += 1;
            }
            let (chunk, tail) = rest.split_at(cut);
            out.push_str(&format!("{:x};note=1\r\n{chunk}\r\n", chunk.len()));
            rest = tail;
        }
        out.push_str("0\r\n\r\n");
        out
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    const QUICK: Duration = Duration::from_secs(5);

    #[test]
    fn only_plain_http_addresses_are_accepted() {
        assert!(matches!(
            Client::new("https://example.test"),
            Err(HttpError::Url(_))
        ));
        assert!(matches!(Client::new("http://"), Err(HttpError::Url(_))));
        let client = Client::new("http://example.test/api/").unwrap();
        assert_eq!(client.authority, "example.test:80");
        assert_eq!(client.base_path, "/api");
        let client = Client::new("http://127.0.0.1:9000/").unwrap();
        assert_eq!(client.authority, "127.0.0.1:9000");
        assert_eq!(client.base_path, "");
    }

    #[test]
    fn a_get_and_a_post_carry_what_a_server_needs() {
        let server = fake::Server::start(vec![
            fake::ok(&json!({"a": 1})),
            fake::ok(&json!({"b": "två"})),
        ]);
        let client = Client::new(&server.base_url).unwrap();
        assert_eq!(client.get("/props", QUICK).unwrap(), json!({"a": 1}));
        assert_eq!(
            client.post("/echo", &json!({"x": "é"}), QUICK).unwrap(),
            json!({"b": "två"})
        );

        let requests = server.requests();
        assert_eq!(requests[0].line, "GET /props");
        assert_eq!(requests[0].body, Value::Null);
        assert!(requests[0].headers.iter().any(|h| h.starts_with("host: ")));
        assert_eq!(requests[1].line, "POST /echo");
        assert_eq!(requests[1].body, json!({"x": "é"}));
        assert!(
            requests[1]
                .headers
                .contains(&"content-type: application/json".to_string())
        );
        assert!(
            requests[1]
                .headers
                .contains(&"connection: close".to_string())
        );
    }

    #[test]
    fn a_chunked_body_is_put_back_together() {
        let body = json!({"text": "chunks of a longer body, with é in it", "n": [1, 2, 3]});
        let server = fake::Server::start(vec![fake::chunked(&body, 7)]);
        let client = Client::new(&server.base_url).unwrap();
        assert_eq!(client.get("/", QUICK).unwrap(), body);
    }

    #[test]
    fn a_body_without_a_length_runs_to_the_end_of_the_connection() {
        let server = fake::Server::start(vec!["HTTP/1.1 200 OK\r\n\r\n{\"ok\":true}".to_string()]);
        let client = Client::new(&server.base_url).unwrap();
        assert_eq!(client.get("/", QUICK).unwrap(), json!({"ok": true}));
    }

    #[test]
    fn a_status_outside_2xx_is_an_error_with_a_short_excerpt() {
        let long = "é".repeat(500);
        let server = fake::Server::start(vec![
            fake::response("400 Bad Request", "{\"error\":\"failed to parse grammar\"}"),
            fake::response("500 Internal Server Error", &long),
        ]);
        let client = Client::new(&server.base_url).unwrap();
        assert_eq!(
            client.get("/", QUICK),
            Err(HttpError::Status {
                status: 400,
                body: "{\"error\":\"failed to parse grammar\"}".to_string(),
            })
        );
        match client.get("/", QUICK) {
            Err(HttpError::Status { status: 500, body }) => {
                assert_eq!(body.chars().count(), EXCERPT_CHARS + 3);
            }
            other => panic!("expected a 500, got {other:?}"),
        }
    }

    #[test]
    fn a_closed_port_and_a_non_http_answer_are_told_apart() {
        // Bind and drop, so the port is known to be closed.
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let client = Client::new(&format!("http://127.0.0.1:{port}")).unwrap();
        assert!(matches!(client.get("/", QUICK), Err(HttpError::Connect(_))));

        let server = fake::Server::start(vec!["SSH-2.0-nope\r\n".to_string()]);
        let client = Client::new(&server.base_url).unwrap();
        assert!(matches!(
            client.get("/", QUICK),
            Err(HttpError::Malformed(_))
        ));
    }
}
