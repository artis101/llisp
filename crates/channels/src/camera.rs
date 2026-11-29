//! Cameras, as a channel. Events from the cameras arrive on it by push, and
//! the model looks into it through two capabilities: it names a camera, and
//! the capability resolves the name to a stream URL the model never sees.
//!
//! Frames go through whatever [`Media`] the platform has; this file names no
//! decoder. A frame ends up in the media store and the model gets a handle.

use std::time::Duration;

use llisp_caps::{CapError, CapResult, Capability, MediaStore};
use llisp_core::{CapId, CapabilitySpec, CostHint, Effect, MediaKind};
use llisp_media::{Media, Pin, Source};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::Channel;

/// A `stream_url` that starts with this is not a stream: the rest is the
/// label of a generated test picture.
const TEST: &str = "test:";

/// The channel's own settings file. Stream URLs live here and nowhere else:
/// the shell hands the file over without reading it.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    #[serde(default)]
    pub cameras: Vec<Camera>,
    /// The media program to run, as a path or a name on `PATH`. The media
    /// backend's default when absent.
    #[serde(default)]
    pub ffmpeg: Option<String>,
    /// How long one snapshot may take. The media backend's default when
    /// absent.
    #[serde(default)]
    pub timeout_secs: Option<u64>,
}

impl Settings {
    /// What is wrong with these settings, if anything. The answer names a
    /// camera and never quotes its URL.
    pub fn check(&self) -> Result<(), String> {
        if self.timeout_secs == Some(0) {
            return Err("`timeout_secs` must be at least 1".to_string());
        }
        for (at, camera) in self.cameras.iter().enumerate() {
            let name = &camera.name;
            if self.cameras[..at].iter().any(|other| other.name == *name) {
                return Err(format!("camera `{name}` is listed twice"));
            }
            // A real camera's host and port are its declared network effect.
            if !camera.is_test() && (camera.host.is_empty() || camera.port == 0) {
                return Err(format!("camera `{name}` needs a `host` and a `port`"));
            }
            if camera.verify_host.is_some() && camera.ca_file.is_none() {
                return Err(format!(
                    "camera `{name}` has a `verify_host` and no `ca_file`"
                ));
            }
            if let Some(pin) = camera.pin() {
                let secure = ["rtsps://", "https://"];
                if !secure
                    .iter()
                    .any(|scheme| camera.stream_url.starts_with(scheme))
                {
                    return Err(format!("camera `{name}` has a `ca_file` and no TLS stream"));
                }
                pin.check()
                    .map_err(|why| format!("camera `{name}`: {why}"))?;
            }
        }
        Ok(())
    }
}

pub struct Cameras {
    settings: Settings,
    store: MediaStore,
}

impl Cameras {
    /// `store` is where `camera.snapshot` puts its frames.
    pub fn new(settings: Settings, store: MediaStore) -> Self {
        Cameras { settings, store }
    }
}

impl Channel for Cameras {
    fn capabilities(&mut self) -> Vec<Box<dyn Capability>> {
        let media = llisp_media::for_this_platform(
            self.settings.ffmpeg.clone(),
            self.settings.timeout_secs.map(Duration::from_secs),
        );
        vec![
            Box::new(CameraList::new(self.settings.cameras.clone())),
            Box::new(CameraSnapshot::new(
                self.settings.cameras.clone(),
                media,
                self.store.clone(),
            )),
        ]
    }
}

/// One camera, as the channel's settings describe it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Camera {
    /// What the model calls it.
    pub name: String,
    /// Where its stream is served. A test camera needs neither.
    #[serde(default)]
    pub host: String,
    #[serde(default)]
    pub port: u16,
    /// A resource: held here, never put in a result. `test:LABEL` asks for
    /// a generated picture with that label instead of a stream, so the whole
    /// path can be proven without a camera.
    pub stream_url: String,
    /// A PEM file of the only certificate authorities this camera's server
    /// may be signed by, as a path from where the shell runs. Without it
    /// the stream's certificate is not checked at all.
    #[serde(default)]
    pub ca_file: Option<String>,
    /// The name that certificate must carry, when it is not `host`.
    #[serde(default)]
    pub verify_host: Option<String>,
}

impl Camera {
    /// A camera whose picture is generated on this device.
    pub fn is_test(&self) -> bool {
        self.stream_url.starts_with(TEST)
    }

    /// Where the media backend takes this camera's picture from.
    pub fn source(&self) -> Source {
        match self.stream_url.strip_prefix(TEST) {
            Some(label) => Source::TestPattern(label.to_string()),
            None => match self.pin() {
                Some(pin) => Source::PinnedStream(self.stream_url.clone(), pin),
                None => Source::Stream(self.stream_url.clone()),
            },
        }
    }

    /// What this camera's server must present, if the settings pin it.
    fn pin(&self) -> Option<Pin> {
        self.ca_file.clone().map(|ca_file| Pin {
            ca_file,
            verify_host: self.verify_host.clone(),
        })
    }

    /// The connection a snapshot opens. A test camera opens none.
    pub fn net(&self) -> Option<Effect> {
        (!self.is_test()).then(|| Effect::Net {
            host: self.host.clone(),
            port: self.port,
        })
    }
}

/// `camera.list`: the camera names, and nothing else about them.
pub struct CameraList {
    spec: CapabilitySpec,
    cameras: Vec<Camera>,
}

impl CameraList {
    pub fn new(cameras: Vec<Camera>) -> Self {
        CameraList {
            spec: CapabilitySpec {
                id: CapId::new("camera.list", 1),
                summary: "List the cameras by name.".to_string(),
                args: json!({ "type": "object", "properties": {} }),
                result: json!({
                    "type": "object",
                    "properties": { "cameras": { "type": "array" } },
                }),
                effects: Vec::new(),
                cost: CostHint::default(),
            },
            cameras,
        }
    }
}

impl Capability for CameraList {
    fn spec(&self) -> &CapabilitySpec {
        &self.spec
    }

    fn call(&mut self, _args: &Value) -> Result<CapResult, CapError> {
        let names: Vec<&str> = self.cameras.iter().map(|c| c.name.as_str()).collect();
        Ok(CapResult::value(json!({ "cameras": names })))
    }
}

/// `camera.snapshot`: one frame from a camera, as a media handle.
///
/// It declares everything it touches: a connection to each real camera's
/// host and port, the device the platform's media backend names, and the
/// media store it writes the frame to.
pub struct CameraSnapshot {
    spec: CapabilitySpec,
    cameras: Vec<Camera>,
    media: Box<dyn Media>,
    store: MediaStore,
}

impl CameraSnapshot {
    /// `store` must be the store granted for [`MediaStore::effect`].
    pub fn new(cameras: Vec<Camera>, media: Box<dyn Media>, store: MediaStore) -> Self {
        let mut effects: Vec<Effect> = cameras.iter().filter_map(Camera::net).collect();
        effects.sort();
        effects.dedup();
        effects.push(media.device());
        effects.push(MediaStore::effect());
        CameraSnapshot {
            spec: CapabilitySpec {
                id: CapId::new("camera.snapshot", 1),
                summary: "Take one frame from a camera.".to_string(),
                args: json!({
                    "type": "object",
                    "properties": { "camera": { "type": "string" } },
                    "required": ["camera"],
                }),
                result: json!({
                    "type": "object",
                    "properties": {
                        "camera": { "type": "string" },
                        "taken_at": { "type": "string" },
                    },
                }),
                effects,
                cost: CostHint {
                    latency_ms: 800,
                    image_tokens: 1024,
                },
            },
            cameras,
            media,
            store,
        }
    }
}

impl Capability for CameraSnapshot {
    fn spec(&self) -> &CapabilitySpec {
        &self.spec
    }

    /// Every error here is written from the camera's name and what
    /// happened. Nothing formats the camera or its source, so the URL has no
    /// way into the text the model reads.
    fn call(&mut self, args: &Value) -> Result<CapResult, CapError> {
        let name = args["camera"].as_str().unwrap_or_default();
        let Some(camera) = self.cameras.iter().find(|c| c.name == name) else {
            return Err(CapError::Invalid(format!("no camera named `{name}`")));
        };
        let jpeg = self
            .media
            .snapshot(&camera.source())
            .map_err(|error| CapError::Unavailable(format!("camera `{name}`: {error}")))?;
        let handle = self
            .store
            .put(&jpeg, MediaKind::Image)
            .map_err(|error| CapError::Unavailable(format!("the media store: {error}")))?;
        Ok(CapResult {
            value: json!({
                "camera": name,
                "taken_at": llisp_core::timestamp(llisp_core::now()),
            }),
            media: vec![handle],
        })
    }
}

#[cfg(test)]
mod tests {
    use llisp_caps::State;
    use llisp_media::MediaError;

    use super::*;

    fn state(name: &str) -> State {
        let root = std::env::temp_dir().join(format!("llisp-camera-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        State::open(root).unwrap()
    }

    /// A backend that only ever fails, the way a real one can.
    struct Broken(MediaError);

    impl Media for Broken {
        fn name(&self) -> &'static str {
            "broken"
        }

        fn device(&self) -> Effect {
            Effect::Device("none".to_string())
        }

        fn snapshot(&mut self, _: &Source) -> Result<Vec<u8>, MediaError> {
            Err(self.0.clone())
        }
    }

    fn has_ffmpeg() -> bool {
        let found = std::process::Command::new(llisp_media::DEFAULT_PROGRAM)
            .arg("-version")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|status| status.success());
        if !found {
            eprintln!(
                "SKIPPED: no `{}` program on PATH",
                llisp_media::DEFAULT_PROGRAM
            );
        }
        found
    }

    #[test]
    fn a_stream_url_never_reaches_a_spec_a_result_or_an_error() {
        let state = state("secret");
        let store = MediaStore::open(&state).unwrap();
        // Nothing listens on port 9, so the snapshot fails for real.
        let cameras = vec![Camera {
            name: "front-door".to_string(),
            host: "127.0.0.1".to_string(),
            port: 9,
            stream_url: "rtsp://127.0.0.1:9/SECRET".to_string(),
            ca_file: None,
            verify_host: None,
        }];
        let mut list = CameraList::new(cameras.clone());
        let media = llisp_media::for_this_platform(None, Some(Duration::from_secs(4)));
        let device = media.device();
        let mut snapshot = CameraSnapshot::new(cameras.clone(), media, store.clone());

        let listed = list.call(&json!({})).unwrap().value.to_string();
        let specs = format!(
            "{}{}",
            serde_json::to_string(list.spec()).unwrap(),
            serde_json::to_string(snapshot.spec()).unwrap()
        );
        assert!(listed.contains("front-door"));
        assert!(!listed.contains("SECRET") && !specs.contains("SECRET"));
        assert_eq!(
            snapshot.spec().effects,
            [
                Effect::Net {
                    host: "127.0.0.1".to_string(),
                    port: 9
                },
                // The device comes from the platform's backend, not from
                // this file.
                device,
                Effect::Write("media".to_string()),
            ]
        );

        // The real backend failing on the real URL, then every other way a
        // backend can fail, then a camera that does not exist.
        let mut errors = vec![
            snapshot
                .call(&json!({ "camera": "front-door" }))
                .unwrap_err(),
        ];
        assert!(matches!(errors[0], CapError::Unavailable(_)));
        for error in [
            MediaError::TimedOut(Duration::from_secs(20)),
            MediaError::Exited(Some(195)),
            MediaError::Exited(None),
            MediaError::NoImage,
            MediaError::Start(std::io::ErrorKind::NotFound),
            MediaError::Source("a stream URL starts with rtsp://"),
        ] {
            let mut broken =
                CameraSnapshot::new(cameras.clone(), Box::new(Broken(error)), store.clone());
            errors.push(broken.call(&json!({ "camera": "front-door" })).unwrap_err());
        }
        let unknown = snapshot.call(&json!({ "camera": "garage" })).unwrap_err();
        assert_eq!(
            unknown,
            CapError::Invalid("no camera named `garage`".to_string())
        );
        errors.push(unknown);
        for error in errors {
            let text = format!("{error} {error:?}");
            assert!(
                !text.contains("SECRET") && !text.contains("127.0.0.1") && !text.contains(":9"),
                "{text}"
            );
        }
        assert_eq!(
            snapshot
                .call(&json!({ "camera": "front-door" }))
                .unwrap_err()
                .to_string()
                .split(": ")
                .take(2)
                .collect::<Vec<_>>(),
            ["unavailable", "camera `front-door`"]
        );
    }

    #[test]
    fn a_test_camera_gives_a_stored_jpeg_and_declares_no_network() {
        if !has_ffmpeg() {
            return;
        }
        let state = state("pattern");
        let settings = json!({
            "cameras": [{ "name": "front-door", "stream_url": "test:FRONT DOOR" }],
            "timeout_secs": 20,
        });
        let mut channel = crate::load("camera", settings, &state).unwrap();
        let mut snapshot = channel
            .capabilities()
            .into_iter()
            .find(|capability| capability.spec().id.name == "camera.snapshot")
            .unwrap();
        let effects = &snapshot.spec().effects;
        assert!(!effects.iter().any(|e| matches!(e, Effect::Net { .. })));
        assert!(effects.contains(&Effect::Write("media".to_string())));

        let before = llisp_core::timestamp(llisp_core::now());
        let result = snapshot.call(&json!({ "camera": "front-door" })).unwrap();
        let after = llisp_core::timestamp(llisp_core::now());
        assert_eq!(result.value["camera"], "front-door");
        let taken_at = result.value["taken_at"].as_str().unwrap();
        assert!(taken_at == before || taken_at == after, "{taken_at}");

        // The handle reads back from the store as the JPEG that was taken.
        assert_eq!(result.media.len(), 1);
        assert_eq!(result.media[0].kind, MediaKind::Image);
        let stored = MediaStore::open(&state)
            .unwrap()
            .get(&result.media[0])
            .unwrap();
        assert!(stored.starts_with(&[0xff, 0xd8]));
        assert_eq!(result.media[0].id, llisp_core::digest(&stored));
    }

    #[test]
    fn settings_are_checked_without_quoting_a_url() {
        let state = state("settings");
        for (settings, wanted) in [
            (
                json!({ "cameras": [{ "name": "a", "stream_url": "rtsps://192.0.2.10:7441/SECRET" }] }),
                "camera `a` needs a `host` and a `port`",
            ),
            (
                json!({ "cameras": [
                    { "name": "a", "stream_url": "test:A" },
                    { "name": "a", "stream_url": "test:SECRET" },
                ] }),
                "camera `a` is listed twice",
            ),
            (
                json!({ "timeout_secs": 0 }),
                "`timeout_secs` must be at least 1",
            ),
        ] {
            match crate::load("camera", settings, &state) {
                Err(crate::ChannelError::Settings { why, .. }) => assert_eq!(why, wanted),
                _ => panic!("loaded, or failed some other way: wanted `{wanted}`"),
            }
        }
        assert!(matches!(
            crate::load("camera", json!({ "hwaccel": "x" }), &state),
            Err(crate::ChannelError::Settings { .. })
        ));
        // The settings the repository ships with still load.
        let shipped = json!({
            "cameras": [{
                "name": "front-door",
                "host": "192.0.2.10",
                "port": 7441,
                "stream_url": "rtsps://192.0.2.10:7441/REPLACE_ME",
            }],
            "ffmpeg": "/opt/homebrew/bin/ffmpeg",
        });
        assert!(crate::load("camera", shipped, &state).is_ok());
    }
}
