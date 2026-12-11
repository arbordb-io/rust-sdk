use std::fmt;

use crate::error::{invalid, Error, Result};
use crate::search::check_features;
use crate::terms::MAX_TYPES;
use crate::wire::{
    put_dense, put_ref, put_terms, put_types, put_u16, put_u32, put_u64, Cursor, HIT_FIRED,
    HIT_GENERATED, HIT_LEARNED,
};

/// Most cues one recall may carry.
pub const MAX_CUES: usize = 8;
/// Most carried cues one recall may hold.
pub const MAX_CARRIED: usize = 3;

const CUE_FEATURES: u8 = 1;
const CUE_REFERENCE: u8 = 2;
const CUE_CARRIED: u8 = 3;
const RF_ISO: u8 = 0x01;
const RF_TYPES: u8 = 0x02;
const RF_NEW_EPISODE: u8 = 0x04;

/// A customer reference: the type and id it was upserted under.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Ref {
    /// Reference type.
    pub ref_type: String,
    /// Reference id.
    pub ref_id: Vec<u8>,
}

impl Ref {
    /// Builds a reference.
    pub fn new(ref_type: impl Into<String>, ref_id: impl Into<Vec<u8>>) -> Self {
        Ref {
            ref_type: ref_type.into(),
            ref_id: ref_id.into(),
        }
    }
}

/// One thing a recall is about.
#[derive(Debug, Clone, PartialEq)]
pub enum Cue {
    /// Lookup features: brings in the references that look like them. At most 256 terms (sorted
    /// and deduplicated by the SDK); may be empty only with an embedding.
    Features {
        /// Term ids, see [`query_terms`](crate::query_terms).
        terms: Vec<u64>,
        /// One embedding in the namespace's model space.
        embedding: Vec<f32>,
    },
    /// A stored reference, resolved in the request's isolation partition. Shapes the recall and is
    /// never returned.
    Reference(Ref),
    /// A reference carried over from an earlier recall in the same conversation. Shapes the recall
    /// like a reference cue and is never returned; at most 3 per recall. Experimental.
    Carried(Ref),
}

impl Cue {
    /// A feature cue of keyword terms.
    pub fn terms(terms: Vec<u64>) -> Self {
        Cue::Features {
            terms,
            embedding: Vec::new(),
        }
    }
}

/// Returns references related to all of the cues together, in context, based on what the engine
/// has learned from use. Learned results come first, then what the cues found directly.
///
/// A recall only reads unless it carries an episode (`episode` or `new_episode`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RecallRequest {
    /// 1..=8 cues; bit `c` of [`RecallHit::cues`] refers to `cues[c]`.
    pub cues: Vec<Cue>,
    /// Caps the results; 0 means the server default (20). The server returns at most 64.
    pub limit: u32,
    /// Restricts the recall, and resolves its reference cues, in one partition; 0 means none.
    pub isolation_key: u64,
    /// Keeps only hits of these reference types, before the limit cut; at most 8.
    pub types: Vec<String>,
    /// Non-zero joins (or opens) that episode on the returned hits, for `learn` to teach on.
    pub episode: u64,
    /// Asks the server to open a fresh episode ([`RecallResult::episode_id`]). Requires `episode` to be 0.
    pub new_episode: bool,
}

/// One recall result. Hits arrive in recall order, which is the answer; there is no score.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecallHit {
    /// Reference type.
    pub ref_type: String,
    /// Reference id.
    pub ref_id: Vec<u8>,
    /// True when the hit came from what the engine has learned rather than directly from a cue.
    /// Learned hits come first.
    pub learned: bool,
    /// True when the hit was upserted with `generated` set.
    pub generated: bool,
    /// True when the hit was added to the request's episode; always false without one.
    pub fired: bool,
    /// Bit `c` is set when cue `c` found this hit directly. A learned hit may have no bits set.
    pub cues: u8,
}

/// Whether what the engine has learned shaped a recall.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LearningOutcome {
    /// Learned results were returned.
    Applied,
    /// The key has learned state, but nothing learned yet goes with these cues.
    NothingYet,
    /// There is no learned state for the key yet.
    Absent,
    /// The learned part of the recall did not complete; the result holds what the cues found.
    Failed,
}

impl fmt::Display for LearningOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            LearningOutcome::Applied => "applied",
            LearningOutcome::NothingYet => "nothing-yet",
            LearningOutcome::Absent => "absent",
            LearningOutcome::Failed => "failed",
        })
    }
}

/// What a recall reports about learning. Only [`LearningOutcome::Applied`] means learned results
/// were returned; every other outcome returns what the cues found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecallLearning {
    /// Whether learned results were returned.
    pub outcome: LearningOutcome,
    /// Number of carried cues the recall counted.
    pub carried: u8,
    /// Number of returned hits that were upserted with `generated` set.
    pub generated: u8,
    /// Number of reference and carried cues naming a reference upserted with `generated` set.
    pub generated_cues: u8,
    /// True when the recall stopped at a work bound, so learned results may be incomplete.
    pub capped: bool,
}

/// The complete output of a recall.
#[derive(Debug, Clone, PartialEq)]
pub struct RecallResult {
    /// Hits in recall order.
    pub hits: Vec<RecallHit>,
    /// The episode the recall added its hits to: the request's, the one opened by `new_episode`,
    /// else 0.
    pub episode_id: u64,
    /// What the recall reports about learning.
    pub learning: RecallLearning,
}

impl RecallRequest {
    /// Validates the request and returns each feature cue's normalized terms.
    fn check(&self) -> Result<Vec<Vec<u64>>> {
        if self.cues.is_empty() || self.cues.len() > MAX_CUES {
            return invalid(format!(
                "a recall carries 1..{MAX_CUES} cues, got {}",
                self.cues.len()
            ));
        }
        if self.new_episode && self.episode != 0 {
            return invalid("new_episode asks the server for an episode; episode must be 0");
        }
        if self.types.len() > MAX_TYPES {
            return invalid(format!(
                "a type filter names at most {MAX_TYPES} types, got {}",
                self.types.len()
            ));
        }
        let mut carried = 0;
        let mut terms = Vec::with_capacity(self.cues.len());
        for (i, cue) in self.cues.iter().enumerate() {
            match cue {
                Cue::Features {
                    terms: t,
                    embedding,
                } => {
                    let t = check_features(t, embedding.len())
                        .map_err(|e| Error::Invalid(format!("cue {i}: {e}")))?;
                    terms.push(t);
                }
                Cue::Reference(r) | Cue::Carried(r) => {
                    if matches!(cue, Cue::Carried(_)) {
                        carried += 1;
                    }
                    if r.ref_type.is_empty() || r.ref_id.is_empty() {
                        return invalid(format!("reference cue {i} needs a non-empty type and id"));
                    }
                    terms.push(Vec::new());
                }
            }
        }
        if carried > MAX_CARRIED {
            return invalid(format!(
                "a recall holds at most {MAX_CARRIED} carried cues, got {carried}"
            ));
        }
        Ok(terms)
    }

    pub(crate) fn encode(&self) -> Result<Vec<u8>> {
        let terms = self.check()?;
        let mut flags = 0;
        if self.isolation_key != 0 {
            flags |= RF_ISO;
        }
        if !self.types.is_empty() {
            flags |= RF_TYPES;
        }
        if self.new_episode {
            flags |= RF_NEW_EPISODE;
        }
        let mut b = vec![self.cues.len() as u8];
        for (cue, t) in self.cues.iter().zip(&terms) {
            match cue {
                Cue::Reference(r) | Cue::Carried(r) => {
                    b.push(if matches!(cue, Cue::Carried(_)) {
                        CUE_CARRIED
                    } else {
                        CUE_REFERENCE
                    });
                    put_ref(&mut b, &r.ref_type, &r.ref_id)?;
                }
                Cue::Features { embedding, .. } => {
                    b.push(CUE_FEATURES);
                    put_u16(&mut b, t.len() as u16);
                    put_terms(&mut b, t);
                    put_dense(&mut b, embedding);
                }
            }
        }
        put_u32(&mut b, self.limit);
        b.push(flags);
        if flags & RF_ISO != 0 {
            put_u64(&mut b, self.isolation_key);
        }
        if flags & RF_TYPES != 0 {
            put_types(&mut b, &self.types)?;
        }
        Ok(b)
    }
}

pub(crate) fn decode_recall_hit(p: &[u8]) -> Result<RecallHit> {
    let mut c = Cursor::new(p);
    c.skip(8);
    let flags = c.u8();
    let cues = c.u8();
    let (ref_type, ref_id) = c.reference();
    c.skip(10);
    if !c.ok {
        return Err(Error::Protocol("truncated recall result frame".into()));
    }
    if !c.p.is_empty() {
        return Err(Error::Protocol(format!(
            "recall result frame has {} trailing bytes",
            c.p.len()
        )));
    }
    Ok(RecallHit {
        ref_type,
        ref_id,
        learned: flags & HIT_LEARNED != 0,
        generated: flags & HIT_GENERATED != 0,
        fired: flags & HIT_FIRED != 0,
        cues,
    })
}

const RECALL_END_LEN: usize = 26;

pub(crate) fn decode_recall_end(p: &[u8]) -> Result<(u64, RecallLearning)> {
    if p.len() != RECALL_END_LEN {
        return Err(Error::Protocol(format!(
            "recall end payload of {} bytes (want {RECALL_END_LEN})",
            p.len()
        )));
    }
    let outcome = match p[8] {
        1 => LearningOutcome::Applied,
        2 => LearningOutcome::NothingYet,
        3 => LearningOutcome::Absent,
        4 => LearningOutcome::Failed,
        n => {
            return Err(Error::Protocol(format!(
                "recall end has unknown learning outcome {n}"
            )))
        }
    };
    let mut c = Cursor::new(p);
    let episode = c.u64();
    Ok((
        episode,
        RecallLearning {
            outcome,
            capped: p[20] != 0,
            carried: p[21],
            generated: p[22],
            generated_cues: p[23],
        },
    ))
}
