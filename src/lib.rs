//! Rust client for ArborDB.
//!
//! ArborDB stores references to your own things (a type and an id) with their features, and:
//!
//! - [`search`](Client::search) finds references by likeness: keyword, vector, or both combined.
//! - [`recall`](Client::recall) returns references related to all of your cues together, in
//!   context, based on what the engine has learned from use.
//! - [`learn`](Client::learn) teaches the engine, through episodes, which results were useful.
//! - [`predict_share`](Client::predict_share) estimates which references are likely to come next
//!   given cue references.
//!
//! A client connects to one namespace for its whole life; requests carry no namespace. Results are
//! references: fetch content from your own store. One reference (type plus id, within an optional
//! isolation key) is one stored item: upserting it again updates it, and deleting it removes it.
//!
//! Learning is opt-in per request through an episode id: a search or recall carrying one opens it
//! on the returned hits (a search's first 4), an upsert on the written reference, and `learn`
//! teaches on the same id. Episode [`EPISODE_NONE`] (0) means nothing is learned.
//!
//! Connections use TLS unless [`Config::plaintext`] is set.

mod client;
mod config;
mod error;
mod learn;
mod mock;
mod predict;
mod recall;
mod search;
mod terms;
mod wire;
mod write;

#[cfg(test)]
mod tests;

pub use client::{ArborClient, Client};
pub use config::Config;
pub use error::{Error, Result, ServerError};
pub use learn::{LearnReport, LearnRequest, MAX_DREW_ON};
pub use mock::MockClient;
pub use predict::{
    KeyStatus, PredictShareHit, PredictShareRequest, PredictShareResult, PredictStatus,
    MAX_PREDICT_CUES, MAX_PREDICT_WORK,
};
pub use recall::{
    Cue, LearningOutcome, RecallHit, RecallLearning, RecallRequest, RecallResult, Ref, MAX_CARRIED,
    MAX_CUES,
};
pub use search::{SearchHit, SearchMode, SearchRequest, SearchResult};
pub use terms::{
    hash_isolation_key, new_episode_id, query_terms, term_id, term_ids, tokenize, TokenWeight,
    MAX_QUERY_TERMS, MAX_TYPES, TOKENIZER_VERSION,
};
pub use wire::{DEFAULT_REF_TYPE, EPISODE_NONE};
pub use write::{DeleteRequest, UpsertRequest, UpsertResult};
