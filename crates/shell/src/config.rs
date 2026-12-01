//! The device's own config: one JSON file, checked in full at load.

use std::{
    fs,
    path::{Path, PathBuf},
};

use llisp_core::Policy;
use llisp_engine::ModelRef;
use serde::{Deserialize, Serialize};

use crate::Error;

#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    /// Where the event log, notes, queue and audit log live.
    pub state_dir: PathBuf,
    /// The one system prompt.
    pub prompt: PathBuf,
    pub engine: EngineConfig,
    /// The policy questions run under.
    pub ask_policy: String,
    pub policies: Vec<Policy>,
    /// Plugins to load, by name. Each one's settings are its own file,
    /// `plugins/<name>.json` beside this one.
    #[serde(default)]
    pub plugins: Vec<String>,
    /// The sources information arrives from.
    #[serde(default)]
    pub channels: Vec<ChannelConfig>,
    /// The shell's own API. Without it nothing listens.
    #[serde(default)]
    pub api: Option<ApiConfig>,
    /// The directory this config was read from.
    #[serde(skip)]
    pub dir: PathBuf,
}

/// Where the API listens and where its token is kept. The token is a file
/// of its own so a config can be shared, or published, without it.
#[derive(Debug, Clone, Deserialize)]
pub struct ApiConfig {
    /// Address and port, such as `127.0.0.1:8080`.
    pub listen: String,
    /// A file holding the device token. Nothing is served without one.
    pub token_file: PathBuf,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum EngineConfig {
    /// A scripted engine, for building the harness before a real one.
    Mock,
    /// An OpenAI- or Anthropic-compatible endpoint.
    Remote { base_url: String, model: String },
    /// The project's own runtime on this device. `effort` is how hard the
    /// model is asked to think: `none`, `minimal`, `low`, `medium`, `high`
    /// (the default) or `max`, or a number from 0.0 to 0.99.
    Edge {
        model: ModelRef,
        #[serde(default)]
        effort: Option<String>,
    },
}

impl EngineConfig {
    pub fn model(&self) -> ModelRef {
        match self {
            EngineConfig::Mock => ModelRef {
                name: "scripted".to_string(),
                path: None,
                projector: None,
            },
            EngineConfig::Remote { model, .. } => ModelRef {
                name: model.clone(),
                path: None,
                projector: None,
            },
            EngineConfig::Edge { model, .. } => model.clone(),
        }
    }
}

/// One channel, as far as the shell needs to know it: a name, a kind to
/// hand to the channel loader, and how its signals become messages. What the
/// channel is and what it connects to are in its own settings, which the
/// shell passes on unread.
#[derive(Debug, Clone, Deserialize)]
pub struct ChannelConfig {
    pub name: String,
    pub kind: String,
    /// The policy this channel's messages run under.
    pub policy: String,
    #[serde(default)]
    pub wake: Wake,
    /// Settings given inline. Without them the channel's own file is used:
    /// `channels/<name>.json` beside this config.
    #[serde(default)]
    pub settings: Option<serde_json::Value>,
}

/// A wake rule decides, without the model, whether a signal becomes a
/// message at all. Every turn it saves is seconds saved.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Wake {
    #[default]
    Always,
    /// A signal whose key is already in the event log never wakes the model.
    OncePerKey,
    /// A signal whose key and body are both already in the event log never
    /// wakes the model: an exact repeat. An update to an event, with the
    /// same key and something new to say, wakes it again.
    OncePerBody,
}

impl Config {
    /// Read a config. Relative paths in it are relative to the file.
    pub fn read(path: impl AsRef<Path>) -> Result<Config, Error> {
        let path = path.as_ref();
        let bytes = fs::read(path)
            .map_err(|error| Error::Config(format!("{}: {error}", path.display())))?;
        let mut config: Config = serde_json::from_slice(&bytes)?;
        let base = path.parent().unwrap_or(Path::new("."));
        config.state_dir = base.join(&config.state_dir);
        config.prompt = base.join(&config.prompt);
        if let Some(api) = &mut config.api {
            api.token_file = base.join(&api.token_file);
        }
        config.dir = base.to_path_buf();
        Ok(config)
    }

    /// A plugin's own settings, parsed but not interpreted.
    pub fn plugin_settings(&self, name: &str) -> Result<serde_json::Value, Error> {
        self.settings_file("plugins", name)
    }

    /// A channel's own settings, parsed but not interpreted.
    pub fn channel_settings(&self, channel: &ChannelConfig) -> Result<serde_json::Value, Error> {
        match &channel.settings {
            Some(inline) => Ok(inline.clone()),
            None => self.settings_file("channels", &channel.name),
        }
    }

    /// `<kind>/<name>.json` beside the config, or `Null` when there is none.
    fn settings_file(&self, kind: &str, name: &str) -> Result<serde_json::Value, Error> {
        let path = self.dir.join(kind).join(format!("{name}.json"));
        match fs::read(&path) {
            Ok(bytes) => serde_json::from_slice(&bytes)
                .map_err(|error| Error::Config(format!("{}: {error}", path.display()))),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                Ok(serde_json::Value::Null)
            }
            Err(error) => Err(Error::Config(format!("{}: {error}", path.display()))),
        }
    }

    /// The device token, read from its file.
    pub fn api_token(&self) -> Result<String, Error> {
        let api = self
            .api
            .as_ref()
            .ok_or_else(|| Error::Config("no `api` section".to_string()))?;
        let token = fs::read_to_string(&api.token_file)
            .map_err(|error| Error::Config(format!("{}: {error}", api.token_file.display())))?;
        let token = token.trim().to_string();
        if token.len() < 16 {
            return Err(Error::Config(
                "the device token must be at least 16 characters".to_string(),
            ));
        }
        Ok(token)
    }

    pub fn channel(&self, name: &str) -> Option<&ChannelConfig> {
        self.channels.iter().find(|channel| channel.name == name)
    }
}
