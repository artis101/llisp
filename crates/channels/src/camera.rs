//! Cameras, as a channel. Events from the cameras arrive on it by push, and
//! the model looks into it through two capabilities: it names a camera, and
//! the capability resolves the name to a stream URL the model never sees.
//!
//! Frames go through whatever [`Media`] the platform has; this file names no
//! decoder.

use llisp_caps::{CapError, CapResult, Capability};
use llisp_core::{CapId, CapabilitySpec, CostHint, Effect};
use llisp_media::Media;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::Channel;

/// The channel's own settings file. Stream URLs live here and nowhere else:
/// the shell hands the file over without reading it.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    #[serde(default)]
    pub cameras: Vec<Camera>,
}

pub struct Cameras {
    settings: Settings,
}

impl Cameras {
    pub fn new(settings: Settings) -> Self {
        Cameras { settings }
    }
}

impl Channel for Cameras {
    fn capabilities(&mut self) -> Vec<Box<dyn Capability>> {
        vec![
            Box::new(CameraList::new(self.settings.cameras.clone())),
            Box::new(CameraSnapshot::new(
                self.settings.cameras.clone(),
                llisp_media::for_this_platform(),
            )),
        ]
    }
}

/// One camera, as the channel's settings describe it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Camera {
    /// What the model calls it.
    pub name: String,
    pub host: String,
    pub port: u16,
    /// A resource: held here, never put in a result.
    pub stream_url: String,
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
/// Declared in full, so policies and prompts can name it and its network
/// effects are checkable. Taking the frame waits on the platform's media
/// backend, which decides the device the capability declares.
pub struct CameraSnapshot {
    spec: CapabilitySpec,
    cameras: Vec<Camera>,
    media: Box<dyn Media>,
}

impl CameraSnapshot {
    pub fn new(cameras: Vec<Camera>, media: Box<dyn Media>) -> Self {
        let mut effects: Vec<Effect> = cameras
            .iter()
            .map(|camera| Effect::Net {
                host: camera.host.clone(),
                port: camera.port,
            })
            .collect();
        effects.sort();
        effects.dedup();
        effects.push(media.device());
        CameraSnapshot {
            spec: CapabilitySpec {
                id: CapId::new("camera.snapshot", 1),
                summary: "Take one frame from a camera.".to_string(),
                args: json!({
                    "type": "object",
                    "properties": { "camera": { "type": "string" } },
                    "required": ["camera"],
                }),
                result: json!({ "type": "object" }),
                effects,
                cost: CostHint {
                    latency_ms: 800,
                    image_tokens: 1024,
                },
            },
            cameras,
            media,
        }
    }
}

impl Capability for CameraSnapshot {
    fn spec(&self) -> &CapabilitySpec {
        &self.spec
    }

    fn call(&mut self, args: &Value) -> Result<CapResult, CapError> {
        let name = args["camera"].as_str().unwrap_or_default();
        let Some(_camera) = self.cameras.iter().find(|c| c.name == name) else {
            return Err(CapError::Invalid(format!("no camera named `{name}`")));
        };
        // The stream would be read here and handed to the backend.
        match self.media.decode_frame(&[]) {
            Ok(_frame) => Err(CapError::Unavailable(
                "the media store is not built yet".to_string(),
            )),
            Err(error) => Err(CapError::Unavailable(error.to_string())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stream_url_never_reaches_a_spec_or_a_result() {
        let cameras = vec![Camera {
            name: "front-door".to_string(),
            host: "192.0.2.10".to_string(),
            port: 7441,
            stream_url: "rtsps://192.0.2.10:7441/SECRET".to_string(),
        }];
        let mut list = CameraList::new(cameras.clone());
        let media = llisp_media::for_this_platform();
        let device = media.device();
        let snapshot = CameraSnapshot::new(cameras, media);

        let listed = list.call(&json!({})).unwrap().value.to_string();
        let specs = format!(
            "{}{}",
            serde_json::to_string(list.spec()).unwrap(),
            serde_json::to_string(snapshot.spec()).unwrap()
        );
        assert!(listed.contains("front-door"));
        assert!(!listed.contains("SECRET") && !specs.contains("SECRET"));
        assert!(snapshot.spec().effects.contains(&Effect::Net {
            host: "192.0.2.10".to_string(),
            port: 7441
        }));
        // The device comes from the platform's backend, not from this file.
        assert!(snapshot.spec().effects.contains(&device));
    }
}
