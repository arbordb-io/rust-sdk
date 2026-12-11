use std::fmt;
use std::io;

/// Result alias for this crate.
pub type Result<T> = std::result::Result<T, Error>;

/// An error reply from the server.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServerError {
    /// Op code of the request that failed.
    pub op: u8,
    /// Server message, truncated to 512 bytes with control characters and invalid UTF-8 replaced by `?`.
    pub message: String,
}

impl fmt::Display for ServerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "server error (op 0x{:02x}): {}", self.op, self.message)
    }
}

impl std::error::Error for ServerError {}

/// Errors returned by the client.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The configuration is contradictory or unusable.
    #[error("invalid config: {0}")]
    Config(String),
    /// The request was refused client-side; nothing was sent.
    #[error("invalid request: {0}")]
    Invalid(String),
    /// Transport failure.
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    /// Dialing or the TLS handshake failed.
    #[error("failed to connect to {addr}: {message}")]
    Connect {
        /// Address dialed.
        addr: String,
        /// Failure detail.
        message: String,
    },
    /// The connection handshake failed.
    #[error("handshake failed: {0}")]
    Handshake(Box<Error>),
    /// The peer sent something that is not valid protocol.
    #[error("protocol error: {0}")]
    Protocol(String),
    /// A frame declared a payload above the limit; the connection is dropped.
    #[error("frame payload of {len} bytes exceeds the {limit} byte maximum")]
    FrameTooLarge {
        /// Declared payload length.
        len: u32,
        /// Maximum accepted.
        limit: u32,
    },
    /// The server refused the request.
    #[error(transparent)]
    Server(#[from] ServerError),
    /// `learn` needs a non-zero episode.
    #[error("an episode id is required (EPISODE_NONE was given)")]
    NoEpisode,
    /// The server does not support prediction; nothing is substituted.
    #[error("this server does not support prediction version 3; nothing is substituted: {0}")]
    PredictUnsupported(String),
    /// The client was closed.
    #[error("client is closed")]
    Closed,
}

pub(crate) fn invalid<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::Invalid(msg.into()))
}

const MAX_SERVER_MESSAGE: usize = 512;

/// Truncates to 512 bytes and replaces control characters and invalid UTF-8 bytes with `?`.
pub(crate) fn sanitize_server_message(p: &[u8]) -> String {
    let mut p = &p[..p.len().min(MAX_SERVER_MESSAGE)];
    let mut out = String::with_capacity(p.len());
    loop {
        match std::str::from_utf8(p) {
            Ok(s) => {
                push_clean(&mut out, s);
                return out;
            }
            Err(e) => {
                let (good, rest) = p.split_at(e.valid_up_to());
                push_clean(&mut out, std::str::from_utf8(good).unwrap_or_default());
                let bad = e.error_len().unwrap_or(rest.len());
                out.extend(std::iter::repeat_n('?', bad));
                p = &rest[bad..];
            }
        }
    }
}

fn push_clean(out: &mut String, s: &str) {
    for c in s.chars() {
        out.push(if c.is_control() || c == '\u{fffd}' {
            '?'
        } else {
            c
        });
    }
}
