//! Media: getting a picture out of a source, on the device's own
//! accelerators where it has them. Which accelerator is a fact about the
//! platform. It has nothing to do with the shell, and nothing to do with any
//! one channel, so it sits behind one trait: whatever handles frames is
//! given a [`Media`] and never names a device itself.
//!
//! What is real today is one backend, [`Ffmpeg`], and it is a stopgap: it
//! shells out to an `ffmpeg` program, whose path is pinned in the channel's
//! settings, and asks it for one frame. On macOS it asks ffmpeg to decode
//! with VideoToolbox. Native VideoToolbox and NVDEC backends, which hold the
//! decoder in this process and run no program, come later and will sit
//! behind the same trait.
//!
//! Running a program is the one thing the shell otherwise never does, so
//! the rules here are narrow. The argument vector is built from constants
//! and the channel's settings and handed straight to the program: no shell
//! reads it. Every run has a hard deadline, after which the child is killed
//! and reaped. And ffmpeg's own messages are thrown away unread, because
//! they quote the stream URL and its token: a [`MediaError`] has no text
//! field for one to end up in.

use std::{
    fmt,
    io::{self, Read},
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};

use llisp_core::Effect;

/// The program run when the settings name none: `ffmpeg`, found on `PATH`.
pub const DEFAULT_PROGRAM: &str = "ffmpeg";

/// How long one snapshot may take before its child is killed.
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(20);

/// Frames wider than this are scaled down to it, keeping their shape.
pub const MAX_WIDTH: u32 = 1280;

/// The longest label a test pattern takes.
pub const MAX_LABEL: usize = 24;

/// A picture larger than this is not a snapshot.
const MAX_BYTES: u64 = 32 * 1024 * 1024;

/// What ffmpeg is asked to decode with on this platform, if anything.
#[cfg(target_os = "macos")]
const HWACCEL: Option<&str> = Some("videotoolbox");
#[cfg(not(target_os = "macos"))]
const HWACCEL: Option<&str> = None;

/// Where a picture comes from.
#[derive(Clone, PartialEq, Eq)]
pub enum Source {
    /// A stream URL: `rtsp`, `rtsps`, `http` or `https`. It is a resource
    /// and may carry a token.
    Stream(String),
    /// The same, read only from a server that proves who it is: an
    /// `rtsps` or `https` stream whose certificate must chain to the
    /// authorities in a file kept with the settings.
    PinnedStream(String, Pin),
    /// A generated picture with this label and the current time drawn on
    /// it, so the whole path can be proven without a camera.
    TestPattern(String),
}

/// What a pinned stream's server must present.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pin {
    /// A PEM file of the certificate authorities to trust for this stream,
    /// and no others.
    pub ca_file: String,
    /// The name the certificate must carry, when it is not the host in the
    /// URL: a camera hub reached by address presents its own name.
    pub verify_host: Option<String>,
}

impl Pin {
    /// What is wrong with this pin, if anything. Both values become
    /// arguments of the media program, so neither may look like an option.
    pub fn check(&self) -> Result<(), &'static str> {
        if self.ca_file.is_empty() || self.ca_file.starts_with('-') {
            return Err("`ca_file` must be a file path");
        }
        if let Some(host) = &self.verify_host {
            let plain = |c: char| c.is_ascii_alphanumeric() || c == '.' || c == '-';
            if host.is_empty() || host.starts_with('-') || !host.chars().all(plain) {
                return Err("`verify_host` must be a plain host name");
            }
        }
        Ok(())
    }
}

/// Never prints a stream URL, so a source cannot leak through `{:?}`.
impl fmt::Debug for Source {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Source::Stream(_) => write!(f, "Stream(..)"),
            Source::PinnedStream(..) => write!(f, "PinnedStream(..)"),
            Source::TestPattern(label) => write!(f, "TestPattern({label:?})"),
        }
    }
}

/// Why there is no picture. It says what happened and nothing the program
/// printed: no variant can hold a URL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MediaError {
    /// The source cannot be used as it is written in the settings.
    Source(&'static str),
    /// The media program could not be started.
    Start(io::ErrorKind),
    /// No picture within the time allowed; the program was killed.
    TimedOut(Duration),
    /// The program exited with this status, or was ended by a signal.
    Exited(Option<i32>),
    /// The program finished and what it produced is not an image.
    NoImage,
}

impl fmt::Display for MediaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MediaError::Source(why) => write!(f, "the source cannot be used: {why}"),
            MediaError::Start(kind) => {
                write!(f, "the media program could not be started: {kind}")
            }
            MediaError::TimedOut(limit) => {
                write!(f, "no picture within {} s", limit.as_secs_f32())
            }
            MediaError::Exited(Some(status)) => {
                write!(f, "the media program exited with status {status}")
            }
            MediaError::Exited(None) => write!(f, "the media program was ended by a signal"),
            MediaError::NoImage => write!(f, "the media program produced no image"),
        }
    }
}

impl std::error::Error for MediaError {}

pub trait Media {
    fn name(&self) -> &'static str;

    /// The device this backend holds, as the effect a capability declares.
    fn device(&self) -> Effect;

    /// One picture from the source, as a JPEG no wider than [`MAX_WIDTH`].
    fn snapshot(&mut self, source: &Source) -> Result<Vec<u8>, MediaError>;
}

/// Takes one frame by running the `ffmpeg` program. See the crate docs for
/// why this is a stopgap and what rules it keeps.
#[derive(Debug, Clone)]
pub struct Ffmpeg {
    program: String,
    timeout: Duration,
    /// The hardware decoder ffmpeg is asked for, if any.
    hwaccel: Option<&'static str>,
    /// Set once hardware decode failed on a stream that software decode
    /// then read. Later snapshots go straight to software.
    hardware_failed: bool,
}

impl Ffmpeg {
    /// `program` is the path or name of the ffmpeg to run. Hardware decode
    /// is requested where this platform has it.
    pub fn new(program: impl Into<String>, timeout: Duration) -> Self {
        Ffmpeg {
            program: program.into(),
            timeout,
            hwaccel: HWACCEL,
            hardware_failed: false,
        }
    }

    /// The same backend, never asking for hardware decode.
    pub fn software(mut self) -> Self {
        self.hwaccel = None;
        self
    }

    /// One frame from an input ffmpeg can open, with everything to finish
    /// by `deadline`.
    ///
    /// Hardware decode is tried first and given half the time, because it
    /// can hang instead of failing: on the reference Mac, VideoToolbox H.264
    /// decode through ffmpeg 8.1 sometimes never returns a frame. Software
    /// decode gets the rest. ffmpeg's messages are not read, so a failure
    /// that has nothing to do with the decoder is retried too; both tries
    /// together still end by the deadline.
    fn stream(&mut self, input: &str, pin: Option<&Pin>) -> Result<Vec<u8>, MediaError> {
        let deadline = Instant::now() + self.timeout;
        let hwaccel = self.hwaccel.filter(|_| !self.hardware_failed);
        if hwaccel.is_some() {
            let first = Instant::now() + self.timeout / 2;
            match self.run(&stream_args(input, hwaccel, pin), first) {
                Ok(jpeg) => return Ok(jpeg),
                // No program to run: software decode would not start either.
                Err(Stopped::Failed(error @ MediaError::Start(_))) => return Err(error),
                Err(_) => {}
            }
        }
        let jpeg = self
            .run(&stream_args(input, None, pin), deadline)
            .map_err(|stopped| self.error(stopped))?;
        self.hardware_failed = hwaccel.is_some();
        Ok(jpeg)
    }

    fn run(&self, args: &[String], deadline: Instant) -> Result<Vec<u8>, Stopped> {
        let jpeg = run(&self.program, args, deadline)?;
        if jpeg.starts_with(&[0xff, 0xd8]) {
            Ok(jpeg)
        } else {
            Err(Stopped::Failed(MediaError::NoImage))
        }
    }

    fn error(&self, stopped: Stopped) -> MediaError {
        match stopped {
            Stopped::TimedOut => MediaError::TimedOut(self.timeout),
            Stopped::Failed(error) => error,
        }
    }
}

impl Media for Ffmpeg {
    fn name(&self) -> &'static str {
        "ffmpeg"
    }

    /// The decoder ffmpeg is asked for. Where none is requested the work is
    /// done on the processor, and the effect says so instead of naming an
    /// accelerator that is not used.
    fn device(&self) -> Effect {
        Effect::Device(self.hwaccel.unwrap_or("cpu").to_string())
    }

    fn snapshot(&mut self, source: &Source) -> Result<Vec<u8>, MediaError> {
        match source {
            Source::Stream(url) => {
                // Only network streams. This also keeps a setting from
                // naming a local file, a device or an option.
                let known = ["rtsp://", "rtsps://", "http://", "https://"];
                if !known.iter().any(|scheme| url.starts_with(scheme)) {
                    return Err(MediaError::Source(
                        "a stream URL starts with rtsp://, rtsps://, http:// or https://",
                    ));
                }
                self.stream(url, None)
            }
            Source::PinnedStream(url, pin) => {
                // A certificate can only be checked where there is one.
                if !url.starts_with("rtsps://") && !url.starts_with("https://") {
                    return Err(MediaError::Source(
                        "a pinned stream URL starts with rtsps:// or https://",
                    ));
                }
                pin.check().map_err(MediaError::Source)?;
                self.stream(url, Some(pin))
            }
            Source::TestPattern(label) => {
                let args = test_pattern_args(label, llisp_core::now())?;
                self.run(&args, Instant::now() + self.timeout)
                    .map_err(|stopped| self.error(stopped))
            }
        }
    }
}

/// The backend for the platform this was built for. Today that is
/// [`Ffmpeg`] everywhere, asking for VideoToolbox on macOS and for no
/// accelerator elsewhere. `None` takes the default.
pub fn for_this_platform(program: Option<String>, timeout: Option<Duration>) -> Box<dyn Media> {
    Box::new(Ffmpeg::new(
        program.unwrap_or_else(|| DEFAULT_PROGRAM.to_string()),
        timeout.unwrap_or(DEFAULT_TIMEOUT),
    ))
}

/// Quiet, and never reading the shell's own input.
const QUIET: [&str; 4] = ["-nostdin", "-hide_banner", "-loglevel", "error"];

/// One video frame, as one good-quality JPEG on standard output.
const ONE_JPEG: [&str; 10] = [
    "-an",
    "-frames:v",
    "1",
    "-c:v",
    "mjpeg",
    "-q:v",
    "3",
    "-f",
    "image2pipe",
    "pipe:1",
];

fn strings(parts: &[&str]) -> Vec<String> {
    parts.iter().map(|part| part.to_string()).collect()
}

/// The arguments that take one frame from `input`.
fn stream_args(input: &str, hwaccel: Option<&str>, pin: Option<&Pin>) -> Vec<String> {
    let mut args = strings(&QUIET);
    if let Some(hwaccel) = hwaccel {
        args.extend(strings(&["-hwaccel", hwaccel]));
    }
    // RTSP over TCP: one declared port, and no frames torn by lost packets.
    // ffmpeg refuses the option on any other kind of input.
    if input.starts_with("rtsp://") || input.starts_with("rtsps://") {
        args.extend(strings(&["-rtsp_transport", "tcp"]));
    }
    // Without these ffmpeg accepts any certificate: TLS that hides the
    // stream's token from the network but not from an impostor.
    if let Some(pin) = pin {
        args.extend(strings(&["-ca_file", &pin.ca_file, "-tls_verify", "1"]));
        if let Some(host) = &pin.verify_host {
            args.extend(strings(&["-verifyhost", host]));
        }
    }
    args.extend(strings(&["-i", input]));
    args.extend(strings(&[
        "-vf",
        &format!("scale='min({MAX_WIDTH},iw)':-2"),
    ]));
    args.extend(strings(&ONE_JPEG));
    args
}

/// The arguments that draw a test picture with `label` and the time on it.
///
/// The label becomes part of an ffmpeg filter description, which is a
/// language of its own. Nothing is escaped: a label that is not plain is
/// refused.
fn test_pattern_args(label: &str, now: u64) -> Result<Vec<String>, MediaError> {
    let plain = !label.is_empty()
        && label.len() <= MAX_LABEL
        && label
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, ' ' | '-' | '_'));
    if !plain {
        return Err(MediaError::Source(
            "a test pattern's label is 1 to 24 letters, digits, spaces, `-` or `_`",
        ));
    }
    // A colon separates a filter's options, so the one in the time is
    // escaped.
    let time = llisp_core::timestamp(now).replace(':', "\\:");
    let text = "expansion=none:fontcolor=white";
    let filter = format!(
        "drawbox=x=40:y=110:w=560:h=140:color=black@0.8:t=fill,\
         drawtext={text}:fontsize=36:x=60:y=135:text='{label}',\
         drawtext={text}:fontsize=30:x=60:y=195:text='{time}'"
    );
    let mut args = strings(&QUIET);
    args.extend(strings(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=640x360:rate=1",
    ]));
    args.extend(strings(&["-vf", &filter]));
    args.extend(strings(&ONE_JPEG));
    Ok(args)
}

/// How a run ended without a picture.
#[derive(Debug, PartialEq, Eq)]
enum Stopped {
    /// The deadline passed and the child was killed.
    TimedOut,
    Failed(MediaError),
}

/// Run a program and return what it wrote to standard output.
///
/// The arguments go to the program as they are; no shell is involved. Its
/// standard error is discarded, never read. If it has not exited by
/// `deadline` it is killed, and either way it is reaped before this returns.
fn run(program: &str, args: &[String], deadline: Instant) -> Result<Vec<u8>, Stopped> {
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|error| Stopped::Failed(MediaError::Start(error.kind())))?;

    // Read on another thread so a full pipe never blocks the child while
    // this one watches the clock. Past the size limit the rest is drained
    // and dropped.
    let mut stdout = child.stdout.take().expect("stdout was piped");
    let reader = thread::spawn(move || {
        let mut output = Vec::new();
        let read = stdout.by_ref().take(MAX_BYTES).read_to_end(&mut output);
        let extra = io::copy(&mut stdout, &mut io::sink()).unwrap_or(0);
        (read.is_ok() && extra == 0).then_some(output)
    });

    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) if Instant::now() < deadline => thread::sleep(Duration::from_millis(20)),
            // Past the deadline, or the child cannot be watched: end it.
            Ok(None) | Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
        }
    };
    // The child is gone, so its end of the pipe is closed and this returns.
    let output = reader.join().ok().flatten();

    match status {
        None => Err(Stopped::TimedOut),
        Some(status) if !status.success() => {
            Err(Stopped::Failed(MediaError::Exited(status.code())))
        }
        Some(_) => output.ok_or(Stopped::Failed(MediaError::NoImage)),
    }
}

#[cfg(test)]
mod tests {
    use std::net::TcpListener;

    use super::*;

    /// The backend, or `None` with a message when there is no ffmpeg to run.
    fn ffmpeg(timeout: Duration) -> Option<Ffmpeg> {
        let found = Command::new(DEFAULT_PROGRAM)
            .arg("-version")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|status| status.success());
        if !found {
            eprintln!("SKIPPED: no `{DEFAULT_PROGRAM}` program on PATH");
        }
        found.then(|| Ffmpeg::new(DEFAULT_PROGRAM, timeout))
    }

    /// Width and height from a JPEG's frame header.
    fn size(jpeg: &[u8]) -> (u16, u16) {
        let mut at = 2;
        loop {
            assert_eq!(jpeg[at], 0xff, "not at a marker");
            let marker = jpeg[at + 1];
            let length = usize::from(u16::from_be_bytes([jpeg[at + 2], jpeg[at + 3]]));
            if matches!(marker, 0xc0..=0xc2) {
                let height = u16::from_be_bytes([jpeg[at + 5], jpeg[at + 6]]);
                let width = u16::from_be_bytes([jpeg[at + 7], jpeg[at + 8]]);
                return (width, height);
            }
            at += 2 + length;
        }
    }

    #[test]
    fn the_argument_vectors_are_what_was_checked_against_ffmpeg() {
        assert_eq!(
            stream_args("rtsps://192.0.2.10:7441/x", Some("videotoolbox"), None).join(" "),
            "-nostdin -hide_banner -loglevel error -hwaccel videotoolbox \
             -rtsp_transport tcp -i rtsps://192.0.2.10:7441/x \
             -vf scale='min(1280,iw)':-2 \
             -an -frames:v 1 -c:v mjpeg -q:v 3 -f image2pipe pipe:1"
        );
        // Not RTSP, no hardware: neither option is passed.
        assert_eq!(
            stream_args("http://192.0.2.10:80/x", None, None).join(" "),
            "-nostdin -hide_banner -loglevel error -i http://192.0.2.10:80/x \
             -vf scale='min(1280,iw)':-2 \
             -an -frames:v 1 -c:v mjpeg -q:v 3 -f image2pipe pipe:1"
        );
        // 2026-11-28 20:14 UTC.
        assert_eq!(
            test_pattern_args("FRONT DOOR", 1_795_896_840).unwrap(),
            [
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=640x360:rate=1",
                "-vf",
                "drawbox=x=40:y=110:w=560:h=140:color=black@0.8:t=fill,\
                 drawtext=expansion=none:fontcolor=white:fontsize=36:x=60:y=135:text='FRONT DOOR',\
                 drawtext=expansion=none:fontcolor=white:fontsize=30:x=60:y=195:text='2026-11-28 20\\:14Z'",
                "-an",
                "-frames:v",
                "1",
                "-c:v",
                "mjpeg",
                "-q:v",
                "3",
                "-f",
                "image2pipe",
                "pipe:1",
            ]
        );
    }

    #[test]
    fn a_pinned_stream_asks_for_its_certificate_to_be_checked() {
        let pin = Pin {
            ca_file: "certs/hub.pem".to_string(),
            verify_host: Some("hub.example".to_string()),
        };
        let args = stream_args("rtsps://192.0.2.10:7441/x", None, Some(&pin)).join(" ");
        assert!(args.contains(
            "-rtsp_transport tcp -ca_file certs/hub.pem -tls_verify 1 -verifyhost hub.example \
             -i rtsps://192.0.2.10:7441/x"
        ));
    }

    #[test]
    fn a_pin_cannot_smuggle_an_option_or_guard_a_plain_stream() {
        let pin = |ca: &str, host: Option<&str>| Pin {
            ca_file: ca.to_string(),
            verify_host: host.map(str::to_string),
        };
        assert!(pin("certs/hub.pem", Some("hub.example")).check().is_ok());
        assert!(pin("-y", None).check().is_err());
        assert!(pin("", None).check().is_err());
        assert!(pin("a.pem", Some("-i")).check().is_err());
        assert!(pin("a.pem", Some("a b")).check().is_err());

        let mut media = Ffmpeg::new(DEFAULT_PROGRAM, Duration::from_secs(1));
        let plain =
            Source::PinnedStream("rtsp://127.0.0.1:9/SECRET".to_string(), pin("a.pem", None));
        let error = media.snapshot(&plain).unwrap_err();
        assert!(matches!(error, MediaError::Source(_)));
        assert!(!error.to_string().contains("SECRET"));
    }

    #[test]
    fn a_label_that_is_not_plain_is_refused_before_anything_runs() {
        // The program does not exist, so reaching it would be a Start error.
        let mut media = Ffmpeg::new("/nonexistent/ffmpeg", Duration::from_secs(1));
        for label in [
            "",
            "a'b",
            "a:b",
            "a,b",
            "a\\b",
            "%{pts}",
            "[in]",
            &"x".repeat(25),
        ] {
            let result = media.snapshot(&Source::TestPattern(label.to_string()));
            assert!(matches!(result, Err(MediaError::Source(_))), "{label}");
        }
        assert_eq!(
            media.snapshot(&Source::TestPattern("ok".to_string())),
            Err(MediaError::Start(io::ErrorKind::NotFound))
        );
    }

    #[test]
    fn only_a_network_stream_is_a_stream_and_no_error_quotes_it() {
        let mut media = Ffmpeg::new("/nonexistent/ffmpeg", Duration::from_secs(1));
        for url in ["/etc/SECRET", "file:/etc/SECRET", "-SECRET", "lavfi:SECRET"] {
            let source = Source::Stream(url.to_string());
            let error = media.snapshot(&source).unwrap_err();
            assert!(matches!(error, MediaError::Source(_)));
            assert!(!format!("{error} {error:?} {source:?}").contains("SECRET"));
        }
    }

    #[test]
    fn a_test_pattern_is_a_jpeg() {
        let Some(mut media) = ffmpeg(DEFAULT_TIMEOUT) else {
            return;
        };
        let jpeg = media
            .snapshot(&Source::TestPattern("FRONT DOOR".to_string()))
            .unwrap();
        assert!(jpeg.starts_with(&[0xff, 0xd8]) && jpeg.ends_with(&[0xff, 0xd9]));
        assert_eq!(size(&jpeg), (640, 360));
    }

    #[test]
    fn a_wide_frame_is_scaled_down() {
        let Some(mut media) = ffmpeg(DEFAULT_TIMEOUT) else {
            return;
        };
        // Two seconds of 1920x1080 H.264, the kind of thing a camera sends.
        let file = std::env::temp_dir().join(format!("llisp-wide-{}.mp4", std::process::id()));
        let path = file.to_str().unwrap();
        let mut make = strings(&QUIET);
        make.extend(strings(&[
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=1920x1080:rate=5",
        ]));
        make.extend(strings(&[
            "-t", "2", "-pix_fmt", "yuv420p", "-c:v", "libx264",
        ]));
        make.extend(strings(&["-y", path]));
        if run(DEFAULT_PROGRAM, &make, Instant::now() + DEFAULT_TIMEOUT).is_err() {
            eprintln!("SKIPPED: this ffmpeg could not make an H.264 file to read back");
            return;
        }
        // Hardware decode is asked for first where the platform has it; if
        // it fails or hangs, software decode still gives the picture.
        let jpeg = media.stream(path, None);
        let _ = std::fs::remove_file(&file);
        assert_eq!(size(&jpeg.unwrap()), (1280, 720));
        eprintln!(
            "hardware decode: {}",
            match (media.hwaccel, media.hardware_failed) {
                (None, _) => "not requested on this platform".to_string(),
                (Some(name), false) => format!("{name} gave the frame"),
                (Some(name), true) => format!("{name} FAILED, software gave the frame"),
            }
        );
    }

    #[test]
    fn software_decode_takes_over_when_hardware_decode_fails() {
        let Some(mut media) = ffmpeg(DEFAULT_TIMEOUT) else {
            return;
        };
        let file = std::env::temp_dir().join(format!("llisp-small-{}.mp4", std::process::id()));
        let path = file.to_str().unwrap();
        let mut make = strings(&QUIET);
        make.extend(strings(&[
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x180:rate=5",
        ]));
        make.extend(strings(&[
            "-t", "1", "-pix_fmt", "yuv420p", "-c:v", "mpeg4",
        ]));
        make.extend(strings(&["-y", path]));
        if run(DEFAULT_PROGRAM, &make, Instant::now() + DEFAULT_TIMEOUT).is_err() {
            eprintln!("SKIPPED: this ffmpeg could not make a video file to read back");
            return;
        }
        // An accelerator ffmpeg does not have stands in for one that fails.
        media.hwaccel = Some("no-such-accelerator");
        let first = media.stream(path, None);
        let failed_after_first = media.hardware_failed;
        let second = media.stream(path, None);
        let _ = std::fs::remove_file(&file);
        assert_eq!(size(&first.unwrap()), (320, 180));
        assert!(failed_after_first, "hardware decode was not seen to fail");
        assert_eq!(size(&second.unwrap()), (320, 180));
    }

    #[test]
    fn a_stream_that_refuses_fails_without_its_url() {
        let Some(mut media) = ffmpeg(DEFAULT_TIMEOUT) else {
            return;
        };
        let started = Instant::now();
        // Port 9 is discard; nothing listens there.
        let error = media
            .snapshot(&Source::Stream("rtsp://127.0.0.1:9/SECRET".to_string()))
            .unwrap_err();
        assert!(started.elapsed() < DEFAULT_TIMEOUT);
        assert!(matches!(error, MediaError::Exited(Some(_))), "{error:?}");
        let text = format!("{error} {error:?}");
        assert!(!text.contains("SECRET") && !text.contains("rtsp") && !text.contains("127.0.0.1"));
    }

    #[test]
    fn a_stream_that_never_answers_is_killed_at_the_timeout() {
        let timeout = Duration::from_secs(2);
        let Some(mut media) = ffmpeg(timeout) else {
            return;
        };
        // Accepts the connection (the backlog does) and never says a word.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let started = Instant::now();
        let error = media
            .snapshot(&Source::Stream(format!("rtsp://127.0.0.1:{port}/SECRET")))
            .unwrap_err();
        let took = started.elapsed();
        assert_eq!(error, MediaError::TimedOut(timeout));
        assert!(
            took >= timeout && took < timeout + Duration::from_secs(2),
            "{took:?}"
        );
        assert!(!format!("{error} {error:?}").contains("SECRET"));
    }

    #[test]
    fn a_hung_child_is_killed_and_reaped() {
        let started = Instant::now();
        let deadline = started + Duration::from_millis(300);
        let result = run("sleep", &strings(&["30"]), deadline);
        assert_eq!(result, Err(Stopped::TimedOut));
        // `run` only returns after `wait`, so the child is not left behind.
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn output_that_is_not_an_image_is_not_returned() {
        let media = Ffmpeg::new("echo", Duration::from_secs(5));
        let result = media.run(&strings(&["hello"]), Instant::now() + media.timeout);
        assert_eq!(result, Err(Stopped::Failed(MediaError::NoImage)));
        let media = Ffmpeg::new("false", Duration::from_secs(5));
        let result = media.run(&[], Instant::now() + media.timeout);
        assert_eq!(result, Err(Stopped::Failed(MediaError::Exited(Some(1)))));
    }
}
