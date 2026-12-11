use std::fmt;

use crate::error::{invalid, Error, Result};
use crate::recall::Ref;
use crate::terms::MAX_TYPES;
use crate::wire::{put_ref, put_types, put_u32, put_u64, Cursor};

/// Prediction request version this SDK speaks.
pub const PREDICT_VERSION: u8 = 3;
/// Most cues one prediction carries.
pub const MAX_PREDICT_CUES: usize = 8;
/// Largest work budget one prediction may ask for.
pub const MAX_PREDICT_WORK: u32 = 16384;

const PDF_ISO: u8 = 0x01;
const PDF_TYPES: u8 = 0x02;
const PDF_MIN_GEN: u8 = 0x04;
const PREDICT_END: usize = 46;
const PREDICT_TAIL: usize = 32;
const READ_SHARE: u8 = 3;
const HIT_SHARE: u8 = 4;
const END_FLAGS: u8 = 0x07;

pub(crate) const OBSERVE_STATUS_KIND: u8 = 0x16;
const KEY_STATUS_GEN_AT: usize = 10;
const KEY_STATUS_PRESENT_AT: usize = 18;
pub(crate) const KEY_STATUS_LEN: usize = 2 + 8 + 8 + 1 + 7 * 8 + 2 * 4;

/// Asks which references are likely to come next given the cue references.
///
/// A pure read: it opens no episode and changes nothing. It costs more than recall, so prefer
/// recall on latency-sensitive paths.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PredictShareRequest {
    /// 1..=8 stored references. A cue stored nowhere under the key is counted in
    /// [`PredictShareResult::unresolved`] and the rest are read.
    pub cues: Vec<Ref>,
    /// Partition the read and the cues belong to; 0 means none.
    pub isolation_key: u64,
    /// Only these reference types may answer; at most 8.
    pub types: Vec<String>,
    /// When non-zero, answers [`PredictStatus::Stale`] instead of reading state older than this
    /// generation (see [`KeyStatus::generation`]).
    pub min_generation: u64,
    /// Bounds the read's work, at most 16384; 0 takes the server default.
    pub work_budget: u32,
}

/// Whether a prediction answered, and if not, why.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PredictStatus {
    /// One most likely answer: the first hit.
    Answered,
    /// The strongest answers tie, so no single one is picked.
    Ambiguous,
    /// Nothing learned applies to the cues.
    NoInformation,
    /// The state was older than `min_generation`; no hits.
    Stale,
    /// The work budget ran out before an answer; no hits.
    Incomplete,
}

impl fmt::Display for PredictStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            PredictStatus::Answered => "answered",
            PredictStatus::Ambiguous => "ambiguous",
            PredictStatus::NoInformation => "no-information",
            PredictStatus::Stale => "stale",
            PredictStatus::Incomplete => "incomplete",
        })
    }
}

/// One likely next reference.
#[derive(Debug, Clone, PartialEq)]
pub struct PredictShareHit {
    /// Position in the answer, most likely first.
    pub rank: u16,
    /// Reference type.
    pub ref_type: String,
    /// Reference id.
    pub ref_id: Vec<u8>,
    /// Relative part of this answer. Shares of the full answer sum to 1 (returned hits sum to
    /// less when `truncated`). Not calibrated; do not compare across predictions.
    pub share: f64,
}

/// One prediction.
#[derive(Debug, Clone, PartialEq)]
pub struct PredictShareResult {
    /// Whether the prediction answered.
    pub status: PredictStatus,
    /// Likely next references, most likely first.
    pub hits: Vec<PredictShareHit>,
    /// Opaque, increases when learned state for the key changes; compare only via `min_generation`.
    pub generation: u64,
    /// Number of cues that name no stored reference under the key.
    pub unresolved: u16,
    /// True when the read was cut at a work bound.
    pub capped: bool,
    /// True when there were more answers than `hits` holds.
    pub truncated: bool,
}

/// Learned-state status of one isolation key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KeyStatus {
    /// True when the key has learned state.
    pub present: bool,
    /// Opaque, increases when learned state for the key changes; compare only via `min_generation`.
    pub generation: u64,
}

impl PredictShareRequest {
    pub(crate) fn encode(&self) -> Result<Vec<u8>> {
        if self.cues.is_empty() || self.cues.len() > MAX_PREDICT_CUES {
            return invalid(format!(
                "a predict carries 1..{MAX_PREDICT_CUES} cues, got {}",
                self.cues.len()
            ));
        }
        if self.types.len() > MAX_TYPES {
            return invalid(format!(
                "a type filter names at most {MAX_TYPES} types, got {}",
                self.types.len()
            ));
        }
        if self.work_budget > MAX_PREDICT_WORK {
            return invalid(format!(
                "a predict work budget is at most {MAX_PREDICT_WORK}, got {}",
                self.work_budget
            ));
        }
        let mut b = vec![PREDICT_VERSION, self.cues.len() as u8];
        for c in &self.cues {
            put_ref(&mut b, &c.ref_type, &c.ref_id)?;
        }
        let mut flags = 0;
        if self.isolation_key != 0 {
            flags |= PDF_ISO;
        }
        if !self.types.is_empty() {
            flags |= PDF_TYPES;
        }
        if self.min_generation != 0 {
            flags |= PDF_MIN_GEN;
        }
        b.push(flags);
        if flags & PDF_ISO != 0 {
            put_u64(&mut b, self.isolation_key);
        }
        if flags & PDF_TYPES != 0 {
            put_types(&mut b, &self.types)?;
        }
        if flags & PDF_MIN_GEN != 0 {
            put_u64(&mut b, self.min_generation);
        }
        put_u32(&mut b, self.work_budget);
        Ok(b)
    }
}

pub(crate) fn decode_predict_hit(p: &[u8]) -> Result<PredictShareHit> {
    let mut c = Cursor::new(p);
    let rank = c.u16();
    let kind = c.u8();
    let share = f64::from_bits(c.u64());
    c.skip(8);
    let (ref_type, ref_id) = c.reference();
    if !c.ok {
        return Err(Error::Protocol("truncated predict result frame".into()));
    }
    if !c.p.is_empty() {
        return Err(Error::Protocol(format!(
            "predict result frame has {} trailing bytes",
            c.p.len()
        )));
    }
    if kind != HIT_SHARE {
        return Err(Error::Protocol(format!(
            "predict hit has unknown kind {kind}"
        )));
    }
    Ok(PredictShareHit {
        rank,
        ref_type,
        ref_id,
        share,
    })
}

/// Decodes the prediction end payload; `hits` are the result frames already collected.
pub(crate) fn decode_predict_end(
    p: &[u8],
    hits: Vec<PredictShareHit>,
) -> Result<PredictShareResult> {
    if !p.is_empty() && p[0] != PREDICT_VERSION {
        return Err(Error::PredictUnsupported(format!(
            "server answered version {}",
            p[0]
        )));
    }
    let want = PREDICT_END + PREDICT_TAIL;
    if p.len() != want {
        return Err(Error::Protocol(format!(
            "predict end payload of {} bytes (want {want})",
            p.len()
        )));
    }
    if p[1] != READ_SHARE {
        return Err(Error::Protocol(format!(
            "predict end has unknown read kind {}",
            p[1]
        )));
    }
    let status = match p[2] {
        2 => PredictStatus::Answered,
        3 => PredictStatus::Ambiguous,
        4 => PredictStatus::NoInformation,
        5 => PredictStatus::Stale,
        6 => PredictStatus::Incomplete,
        n => {
            return Err(Error::Protocol(format!(
                "predict end has unknown status {n}"
            )))
        }
    };
    if p[3] & !END_FLAGS != 0 {
        return Err(Error::Protocol(format!(
            "predict end has unknown flags 0x{:02x}",
            p[3]
        )));
    }
    let le16 = |at: usize| u16::from_le_bytes([p[at], p[at + 1]]);
    let returned = usize::from(le16(40));
    if returned != hits.len() {
        return Err(Error::Protocol(format!(
            "predict end counts {returned} hits, {} arrived",
            hits.len()
        )));
    }
    if matches!(status, PredictStatus::Incomplete | PredictStatus::Stale) && !hits.is_empty() {
        return Err(Error::Protocol(
            "an incomplete or stale predict returned hits; refusing the result".into(),
        ));
    }
    Ok(PredictShareResult {
        status,
        hits,
        generation: u64::from_le_bytes(p[4..12].try_into().unwrap()),
        unresolved: le16(38),
        capped: p[3] & 0x01 != 0,
        truncated: p[3] & 0x04 != 0,
    })
}

pub(crate) fn decode_key_status(p: &[u8]) -> Result<KeyStatus> {
    if p.len() != KEY_STATUS_LEN {
        return Err(Error::Protocol(format!(
            "status payload of {} bytes (want {KEY_STATUS_LEN})",
            p.len()
        )));
    }
    Ok(KeyStatus {
        present: p[KEY_STATUS_PRESENT_AT] != 0,
        generation: u64::from_le_bytes(
            p[KEY_STATUS_GEN_AT..KEY_STATUS_GEN_AT + 8]
                .try_into()
                .unwrap(),
        ),
    })
}
