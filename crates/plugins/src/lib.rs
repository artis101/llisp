//! Capabilities that ship with the shell but are not the shell. The core
//! knows a plugin only by its name: it hands the plugin its own settings and
//! the shell's state, and gets back ordinary [`Capability`] values.
//!
//! A plugin adds capabilities. Where information comes from is a different
//! thing: that is a channel, in `llisp-channels`.

pub mod events;
pub mod notes;

use std::fmt;

use llisp_caps::{AreaError, Capability, State};
use serde_json::Value;

#[derive(Debug)]
pub enum PluginError {
    /// No plugin has this name.
    Unknown(String),
    /// The plugin could not read its settings.
    Settings {
        plugin: String,
        why: String,
    },
    State(AreaError),
}

impl fmt::Display for PluginError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PluginError::Unknown(name) => write!(f, "no plugin named `{name}`"),
            PluginError::Settings { plugin, why } => {
                write!(f, "plugin `{plugin}`: settings: {why}")
            }
            PluginError::State(error) => write!(f, "state: {error}"),
        }
    }
}

impl std::error::Error for PluginError {}

impl From<AreaError> for PluginError {
    fn from(error: AreaError) -> Self {
        PluginError::State(error)
    }
}

/// Every plugin that can be named in the shell's config.
pub const NAMES: [&str; 2] = ["notes", "events"];

/// Build one plugin's capabilities.
///
/// `settings` is the plugin's own file, parsed, or `Null` when it has none.
/// A plugin takes from `state` only the areas its effects declare.
pub fn load(
    name: &str,
    _settings: Value,
    state: &State,
) -> Result<Vec<Box<dyn Capability>>, PluginError> {
    match name {
        "notes" => notes::load(state),
        "events" => events::load(state),
        _ => Err(PluginError::Unknown(name.to_string())),
    }
}
