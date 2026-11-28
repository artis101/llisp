//! The shell's own API, as a table. No server listens yet: step 3 of the
//! build plan adds one, and the methods it will call already exist on
//! [`crate::Shell`].
//!
//! The API is asynchronous by shape: submitting a message returns an id at
//! once and the answer is fetched or streamed later. Nothing is open without
//! a token. An OpenAI-compatible endpoint and an MCP server are optional
//! adapters over these routes, not what the shell is built on.

/// What a request must present.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Auth {
    /// The token from the device's own config.
    DeviceToken,
    /// The per-channel secret carried in the URL.
    ChannelSecret,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Route {
    pub method: &'static str,
    pub path: &'static str,
    pub auth: Auth,
    pub does: &'static str,
}

pub const ROUTES: [Route; 7] = [
    Route {
        method: "POST",
        path: "/messages",
        auth: Auth::DeviceToken,
        does: "submit a question, get an id",
    },
    Route {
        method: "GET",
        path: "/messages/<id>",
        auth: Auth::DeviceToken,
        does: "fetch or stream the answer",
    },
    Route {
        method: "POST",
        path: "/channels/<name>/<secret>",
        auth: Auth::ChannelSecret,
        does: "record a signal, then queue it",
    },
    Route {
        method: "GET",
        path: "/runs",
        auth: Auth::DeviceToken,
        does: "read audit records",
    },
    Route {
        method: "GET",
        path: "/runs/<id>",
        auth: Auth::DeviceToken,
        does: "read one run's records",
    },
    Route {
        method: "GET",
        path: "/metrics",
        auth: Auth::DeviceToken,
        does: "tokens/s, queue depth, context use, memory per part",
    },
    Route {
        method: "GET",
        path: "/health",
        auth: Auth::DeviceToken,
        does: "ready only once the prefix is warm",
    },
];
