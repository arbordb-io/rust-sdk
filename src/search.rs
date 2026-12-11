use crate::error::{invalid, Error, Result};
use crate::terms::{normalize_terms, MAX_QUERY_TERMS, MAX_TYPES};
use crate::wire::{put_dense, put_terms, put_types, put_u16, put_u32, put_u64, Cursor, HIT_FIRED};

const SF_ISO: u8 = 0x01;
const SF_MODE_SHIFT: u8 = 1;
const SF_DENSE: u8 = 0x10;
const SF_TYPES: u8 = 0x20;

/// How a search matches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SearchMode {
    /// Hybrid with terms and an embedding, dense with an embedding only, sparse with terms only.
    #[default]
    Auto,
    /// Keyword: matches the query's terms.
    Sparse,
    /// Vector: matches the query's embedding.
    Dense,
    /// Both combined (keyword only when there is no embedding).
    Hybrid,
}

impl SearchMode {
    fn resolve(self, terms: usize, dim: usize) -> u8 {
        match self {
            SearchMode::Sparse => 0,
            SearchMode::Dense => 1,
            SearchMode::Hybrid => 2,
            SearchMode::Auto => match (terms > 0, dim > 0) {
                (true, true) => 2,
                (false, true) => 1,
                _ => 0,
            },
        }
    }
}

/// A lookup by likeness: keyword, vector, or both combined.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SearchRequest {
    /// Matching mode; the default picks from what the request carries.
    pub mode: SearchMode,
    /// Caps the results; 0 means the server default.
    pub limit: u32,
    /// Query term ids (see [`query_terms`](crate::query_terms)). Sorted and deduplicated by the
    /// SDK, at most 256. May be empty only with an embedding.
    pub terms: Vec<u64>,
    /// Query embedding.
    pub embedding: Vec<f32>,
    /// Restricts the search to one partition; 0 means none.
    pub isolation_key: u64,
    /// Keeps only hits of these reference types, before the limit cut; at most 8.
    pub types: Vec<String>,
    /// Non-zero opens (or extends) that episode on the first 4 returned hits, for `learn` to
    /// teach on. 0 is a pure read.
    pub episode: u64,
}

/// One search result: the best match of one distinct reference.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchHit {
    /// Reference type.
    pub ref_type: String,
    /// Reference id.
    pub ref_id: Vec<u8>,
    /// Orders hits within one search. Not comparable across searches or modes.
    pub score: f32,
    /// True when the hit was added to the request's episode; always false without one.
    pub fired: bool,
}

/// The complete output of a search.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SearchResult {
    /// Hits in rank order.
    pub hits: Vec<SearchHit>,
    /// The request's episode id; 0 when the search opened none.
    pub episode_id: u64,
    /// Number of hits that were upserted with `generated` set.
    pub generated: u8,
}

/// Normalizes one feature set (a search's, or a recall feature cue's).
pub(crate) fn check_features(terms: &[u64], dim: usize) -> Result<Vec<u64>> {
    let t = normalize_terms(terms);
    if t.len() > MAX_QUERY_TERMS {
        return invalid(format!(
            "{} query terms, at most {MAX_QUERY_TERMS}",
            t.len()
        ));
    }
    if t.is_empty() && dim == 0 {
        return invalid("a query needs terms or a dense embedding");
    }
    if dim > usize::from(u16::MAX) {
        return invalid(format!("embedding of {dim} dims exceeds 65535"));
    }
    Ok(t)
}

impl SearchRequest {
    pub(crate) fn encode(&self) -> Result<Vec<u8>> {
        if self.types.len() > MAX_TYPES {
            return invalid(format!(
                "a type filter names at most {MAX_TYPES} types, got {}",
                self.types.len()
            ));
        }
        let terms = check_features(&self.terms, self.embedding.len())?;
        let mode = self.mode.resolve(terms.len(), self.embedding.len());
        let mut flags = mode << SF_MODE_SHIFT;
        if self.isolation_key != 0 {
            flags |= SF_ISO;
        }
        if !self.embedding.is_empty() {
            flags |= SF_DENSE;
        }
        if !self.types.is_empty() {
            flags |= SF_TYPES;
        }
        let mut b = Vec::new();
        put_u16(&mut b, terms.len() as u16);
        put_terms(&mut b, &terms);
        put_u32(&mut b, self.limit);
        b.push(flags);
        if flags & SF_ISO != 0 {
            put_u64(&mut b, self.isolation_key);
        }
        if flags & SF_DENSE != 0 {
            put_dense(&mut b, &self.embedding);
        }
        if flags & SF_TYPES != 0 {
            put_types(&mut b, &self.types)?;
        }
        Ok(b)
    }
}

pub(crate) fn decode_search_hit(p: &[u8]) -> Result<SearchHit> {
    let mut c = Cursor::new(p);
    c.skip(8);
    let score = c.f32();
    let fired = c.u8() & HIT_FIRED != 0;
    let (ref_type, ref_id) = c.reference();
    if !c.ok {
        return Err(Error::Protocol("truncated search result frame".into()));
    }
    Ok(SearchHit {
        ref_type,
        ref_id,
        score,
        fired,
    })
}

const SEARCH_END_LEN: usize = 10;

/// Returns the episode id and the generated count.
pub(crate) fn decode_search_end(p: &[u8]) -> Result<(u64, u8)> {
    if p.len() != SEARCH_END_LEN {
        return Err(Error::Protocol(format!(
            "search end payload of {} bytes (want {SEARCH_END_LEN})",
            p.len()
        )));
    }
    let mut c = Cursor::new(p);
    let ep = c.u64();
    c.skip(1);
    Ok((ep, c.u8()))
}
