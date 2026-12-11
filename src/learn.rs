use crate::error::{invalid, Error, Result};
use crate::recall::Ref;
use crate::wire::{put_f32, put_ref};

/// Most references one learn may name in `drew_on`.
pub const MAX_DREW_ON: usize = 16;

const LF_ACTED: u8 = 0x01;
const LF_REWARD: u8 = 0x02;
const LF_CLOSE: u8 = 0x04;
const LF_DREW: u8 = 0x08;
const LF_SCOPED: u8 = 0x20;

/// Teaches through one episode, opened by a search, recall or upsert that carried it.
///
/// Set any of `acted`, `reward`, `drew_on` and `close`; they are applied together. An unknown or
/// closed episode, or a `drew_on` reference not stored under the episode's key, is a
/// [`ServerError`](crate::ServerError) and nothing is applied.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct LearnRequest {
    /// Episode to teach on. 0 is refused with [`Error::NoEpisode`].
    pub episode: u64,
    /// The caller engaged with the episode's results; a weaker signal than `reward`.
    pub acted: bool,
    /// Instructive signal in `[-1, 1]`; outside that range or NaN is refused, never clamped.
    pub reward: Option<f32>,
    /// 1..=16 references the caller actually used, not everything that was returned; empty sends
    /// none. Each must be stored under the episode's isolation key. Naming one again is accepted
    /// and adds nothing.
    pub drew_on: Vec<Ref>,
    /// Binds `reward` to the `drew_on` references instead of the episode as a whole. Requires both.
    pub scoped_reward: bool,
    /// Ends the episode now instead of letting it expire. Retrying the exact learn that closed a
    /// recently closed episode returns that learn's report again and applies nothing.
    pub close: bool,
}

/// What a learn reports about the episode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LearnReport {
    /// Number of `drew_on` references this learn named.
    pub drew_on: u8,
    /// How many of those were upserted with `generated` set.
    pub drew_on_generated: u8,
    /// Number of references in the episode after this learn (the closed episode when `close` is set).
    pub trace: u8,
    /// How many of those were upserted with `generated` set.
    pub trace_generated: u8,
}

impl LearnRequest {
    pub(crate) fn encode(&self) -> Result<Vec<u8>> {
        if self.episode == 0 {
            return Err(Error::NoEpisode);
        }
        if !self.acted && self.reward.is_none() && !self.close && self.drew_on.is_empty() {
            return invalid("a learn request sets acted, reward, drew_on or close");
        }
        if self.scoped_reward && self.reward.is_none() {
            return invalid("scoped_reward requires reward");
        }
        if self.scoped_reward && self.drew_on.is_empty() {
            return invalid("scoped_reward requires a non-empty drew_on");
        }
        let mut flags = 0;
        if self.scoped_reward {
            flags |= LF_SCOPED;
        }
        if self.acted {
            flags |= LF_ACTED;
        }
        if self.close {
            flags |= LF_CLOSE;
        }
        if let Some(r) = self.reward {
            if !(-1.0..=1.0).contains(&r) {
                return invalid(format!("a learn reward must be in [-1, 1], got {r}"));
            }
            flags |= LF_REWARD;
        }
        if !self.drew_on.is_empty() {
            if self.drew_on.len() > MAX_DREW_ON {
                return invalid(format!(
                    "drew_on names 1..{MAX_DREW_ON} references, got {}",
                    self.drew_on.len()
                ));
            }
            flags |= LF_DREW;
        }
        let mut b = vec![flags];
        if let Some(r) = self.reward {
            put_f32(&mut b, r);
        }
        if flags & LF_DREW != 0 {
            b.push(self.drew_on.len() as u8);
            for (i, d) in self.drew_on.iter().enumerate() {
                put_ref(&mut b, &d.ref_type, &d.ref_id)
                    .map_err(|e| Error::Invalid(format!("drew_on reference {i}: {e}")))?;
            }
        }
        Ok(b)
    }
}

const LEARN_ACK_LEN: usize = 4;

pub(crate) fn decode_learn_ack(p: &[u8]) -> Result<LearnReport> {
    if p.len() != LEARN_ACK_LEN {
        return Err(Error::Protocol(format!(
            "learn ack payload of {} bytes (want {LEARN_ACK_LEN})",
            p.len()
        )));
    }
    Ok(LearnReport {
        drew_on: p[0],
        drew_on_generated: p[1],
        trace: p[2],
        trace_generated: p[3],
    })
}
