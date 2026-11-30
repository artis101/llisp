//! The shell: the live image that keeps state while the model, which keeps
//! none, reacts to one message at a time.
//!
//! ```text
//!   ask          channels                    api.rs, ingress.rs, llisp-channels
//!     \           /                          (a signal is recorded first)
//!      durable message queue                 llisp-queue
//!               |
//!      one context, one warm prefix          context.rs
//!               |            policy          llisp-core
//!        reactive model                      run.rs
//!         /            \
//!   engine interface   capability host       llisp-engine, llisp-caps
//!         \            /
//!      audit log and metrics                 llisp-audit
//! ```

pub mod api;
pub mod config;
mod context;
mod ingress;
mod run;
pub mod server;
mod shell;

use std::{fmt, io};

use llisp_caps::{AreaError, LoadError};
use llisp_engine::EngineError;

pub use config::Config;
pub use context::Context;
pub use ingress::{Answer, Ingress, Status, ThreadAnswer, TurnStats, Vitals};
pub use shell::Shell;

#[derive(Debug)]
pub enum Error {
    /// A prompt or policy names a capability no plugin provides.
    Load(LoadError),
    /// The policy needs image input and this engine has none.
    NeedsImages {
        policy: String,
        engine: String,
    },
    /// The policy is pinned to other engines.
    EngineNotAllowed {
        policy: String,
        engine: String,
    },
    /// A plugin is unknown or could not read its settings.
    Plugin(String),
    UnknownPolicy(String),
    /// A channel is of an unknown kind or could not read its settings.
    Channel(String),
    UnknownChannel(String),
    Engine(EngineError),
    State(AreaError),
    Io(io::Error),
    Config(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Load(error) => write!(f, "{error}"),
            Error::NeedsImages { policy, engine } => write!(
                f,
                "policy `{policy}` needs image input, which engine `{engine}` does not have"
            ),
            Error::EngineNotAllowed { policy, engine } => {
                write!(f, "policy `{policy}` may not run on engine `{engine}`")
            }
            Error::Plugin(why) => write!(f, "{why}"),
            Error::UnknownPolicy(id) => write!(f, "no policy named `{id}`"),
            Error::Channel(why) => write!(f, "channel {why}"),
            Error::UnknownChannel(name) => write!(f, "no channel named `{name}`"),
            Error::Engine(error) => write!(f, "{error}"),
            Error::State(error) => write!(f, "state: {error}"),
            Error::Io(error) => write!(f, "{error}"),
            Error::Config(why) => write!(f, "config: {why}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<LoadError> for Error {
    fn from(error: LoadError) -> Self {
        Error::Load(error)
    }
}

impl From<EngineError> for Error {
    fn from(error: EngineError) -> Self {
        Error::Engine(error)
    }
}

impl From<AreaError> for Error {
    fn from(error: AreaError) -> Self {
        Error::State(error)
    }
}

impl From<io::Error> for Error {
    fn from(error: io::Error) -> Self {
        Error::Io(error)
    }
}

impl From<serde_json::Error> for Error {
    fn from(error: serde_json::Error) -> Self {
        Error::Config(error.to_string())
    }
}
