use std::collections::BTreeMap;

use crate::error::{Error, Result};

/// Version of the tokenizer. Every client writing to one namespace must use the same version, or
/// term ids will not match.
pub const TOKENIZER_VERSION: u32 = 1;

/// Most term ids one search or recall feature cue may carry.
pub const MAX_QUERY_TERMS: usize = 256;

/// Most reference types a search or recall filter may name.
pub const MAX_TYPES: usize = 8;

const FNV_OFFSET: u64 = 14_695_981_039_346_656_037;
const FNV_PRIME: u64 = 1_099_511_628_211;
const MAX_TERM_LEN: usize = 64;

/// One sparse feature: a term id and its term frequency.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TokenWeight {
    /// Term id, see [`term_id`].
    pub id: u64,
    /// Term frequency.
    pub weight: f32,
}

/// Hashes one already-normalized token to its term id (FNV-1a, 64 bit).
///
/// The token is neither lowercased nor truncated; [`tokenize`] does that.
pub fn term_id(token: &str) -> u64 {
    fnv1a(token.as_bytes())
}

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(FNV_OFFSET, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(FNV_PRIME)
    })
}

/// Tokenizes text into sparse features.
///
/// Splits on every byte that is not ASCII alphanumeric (non-ASCII bytes separate), lowercases
/// ASCII, truncates each token to 64 bytes, counts term frequency, and returns the run sorted
/// ascending by id with no duplicates. No stemming, stop words or Unicode folding; single
/// characters are kept. Usable directly as `UpsertRequest::sparse`.
pub fn tokenize(text: &str) -> Vec<TokenWeight> {
    let mut tf: BTreeMap<u64, f32> = BTreeMap::new();
    for tok in text
        .as_bytes()
        .split(|b| !b.is_ascii_alphanumeric())
        .filter(|t| !t.is_empty())
    {
        let mut buf = [0u8; MAX_TERM_LEN];
        let n = tok.len().min(MAX_TERM_LEN);
        buf[..n].copy_from_slice(&tok[..n]);
        buf[..n].make_ascii_lowercase();
        *tf.entry(fnv1a(&buf[..n])).or_insert(0.0) += 1.0;
    }
    tf.into_iter()
        .map(|(id, weight)| TokenWeight { id, weight })
        .collect()
}

/// Tokenizes text into a query term run: sorted, deduplicated ids.
pub fn query_terms(text: &str) -> Vec<u64> {
    term_ids(&tokenize(text))
}

/// Ids of a sparse feature run, in order.
pub fn term_ids(pairs: &[TokenWeight]) -> Vec<u64> {
    pairs.iter().map(|p| p.id).collect()
}

/// Derives an isolation key from bytes (FNV-1a, 64 bit); 0 means no isolation.
///
/// An isolation key is a partition label, not a security boundary: derive it from server-issued
/// ids, never from user-controlled strings. Every client writing to a namespace must derive keys
/// the same way.
pub fn hash_isolation_key(b: &[u8]) -> u64 {
    fnv1a(b)
}

/// Returns a random non-zero episode id.
///
/// Send it in a search, recall or upsert to add the results to that episode, then `learn` on the
/// same id. `RecallRequest::new_episode` has the server choose one instead.
pub fn new_episode_id() -> Result<u64> {
    let provider = rustls::crypto::ring::default_provider();
    loop {
        let mut b = [0u8; 8];
        provider
            .secure_random
            .fill(&mut b)
            .map_err(|_| Error::Protocol("episode id: no randomness available".into()))?;
        let id = u64::from_le_bytes(b);
        if id != 0 {
            return Ok(id);
        }
    }
}

/// Sorts ascending and removes duplicates; the input is not modified.
pub(crate) fn normalize_terms(ids: &[u64]) -> Vec<u64> {
    let mut out = ids.to_vec();
    out.sort_unstable();
    out.dedup();
    out
}

/// Sorts by id and merges duplicates by summing weights.
pub(crate) fn normalize_sparse(pairs: &[TokenWeight]) -> Vec<TokenWeight> {
    let mut out = pairs.to_vec();
    out.sort_by_key(|p| p.id);
    let mut w = 0;
    for r in 0..out.len() {
        if w > 0 && out[w - 1].id == out[r].id {
            out[w - 1].weight += out[r].weight;
        } else {
            out[w] = out[r];
            w += 1;
        }
    }
    out.truncate(w);
    out
}
