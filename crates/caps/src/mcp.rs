//! MCP is how capabilities from outside the shell come in.
//!
//! An MCP tool declares no effects, so each server gets a manifest here that
//! does. The host enforces the manifest at the boundary: which tools are
//! called, with what arguments, how often. Types only for now; the client
//! and the sandboxed launch are step 2 of the build plan.

use std::collections::BTreeMap;

use llisp_core::{CapId, Effect};
use serde::{Deserialize, Serialize};

/// How the shell reaches a server, which decides how far it is trusted.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Server {
    /// The shell starts the process, sandboxed to the files and network the
    /// manifest's effects declare.
    Launched { command: Vec<String> },
    /// The shell only connects. It cannot limit what the server does on its
    /// own, so the server is trusted, and listed as trusted.
    Trusted { url: String },
}

/// One MCP tool, mapped onto a capability with declared effects.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tool {
    /// The capability id the model and policies know this tool by.
    pub capability: CapId,
    pub effects: Vec<Effect>,
    /// Calls allowed per run, on top of the policy's own limit.
    #[serde(default)]
    pub max_calls: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Manifest {
    pub name: String,
    pub server: Server,
    /// Tools by their MCP name. A tool the server offers that is not listed
    /// here does not exist as far as the model is concerned.
    pub tools: BTreeMap<String, Tool>,
}
