//! The shell's own API, as a table. [`crate::server`] serves it.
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
    /// A per-channel secret carried in the URL, so a device that can only
    /// post to a URL can still push.
    ChannelSecret,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Route {
    pub method: &'static str,
    pub path: &'static str,
    pub auth: Auth,
    pub does: &'static str,
}

pub const ROUTES: [Route; 14] = [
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
        does: "fetch the answer",
    },
    Route {
        method: "GET",
        path: "/messages/<id>/events",
        auth: Auth::DeviceToken,
        does: "stream the run as it happens (NDJSON)",
    },
    Route {
        method: "POST",
        path: "/conversation/clear",
        auth: Auth::DeviceToken,
        does: "start a fresh conversation",
    },
    Route {
        method: "POST",
        path: "/channels/<name>",
        auth: Auth::DeviceToken,
        does: "record a signal, then queue it",
    },
    Route {
        method: "POST",
        path: "/channels/<name>/<secret>",
        auth: Auth::ChannelSecret,
        does: "a payload in the sender's own format, decoded by the channel's settings",
    },
    Route {
        method: "POST",
        path: "/v1/agent/trigger/<name>/<secret>",
        auth: Auth::ChannelSecret,
        does: "the same, at the URL the earlier agent server took",
    },
    Route {
        method: "GET",
        path: "/events",
        auth: Auth::DeviceToken,
        does: "read the latest events, newest first, with their notes",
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
        path: "/notes",
        auth: Auth::DeviceToken,
        does: "read the notes",
    },
    Route {
        method: "GET",
        path: "/media/<id>",
        auth: Auth::DeviceToken,
        does: "read one stored frame",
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
