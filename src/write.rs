use crate::error::{invalid, Result};
use crate::terms::{normalize_sparse, TokenWeight};
use crate::wire::{
    put_dense, put_f32, put_ref, put_u16, put_u32, put_u64, Cursor, DEFAULT_REF_TYPE, HIT_FIRED,
};

const UF_DENSE: u8 = 0x01;
const UF_SPARSE: u8 = 0x02;
const UF_ISO: u8 = 0x04;
const UF_PROVENANCE: u8 = 0x20;
const PF_GENERATED: u8 = 0x20;
const DF_ISO: u8 = 0x01;

/// Writes one reference with its features. Re-upserting the same reference updates it.
#[derive(Debug, Clone, PartialEq)]
pub struct UpsertRequest {
    /// Reference type, free-form; empty means `"uuid"`.
    pub ref_type: String,
    /// Opaque reference id, 1..=65535 bytes.
    pub ref_id: Vec<u8>,
    /// Embedding, at most 65535 dimensions; empty sends none.
    pub dense: Vec<f32>,
    /// Sparse features (see [`tokenize`](crate::tokenize)). Sorted and merged by the SDK, at most 65535.
    pub sparse: Vec<TokenWeight>,
    /// Partition key; 0 means none. See [`hash_isolation_key`](crate::hash_isolation_key).
    pub isolation_key: u64,
    /// Marks the reference as written from the caller's own output rather than from the world.
    /// Reported back on search, recall and learn.
    pub generated: bool,
    /// Non-zero adds the reference to that episode once the write is durable; 0 adds nothing.
    pub episode: u64,
}

impl Default for UpsertRequest {
    fn default() -> Self {
        UpsertRequest {
            ref_type: DEFAULT_REF_TYPE.to_string(),
            ref_id: Vec::new(),
            dense: Vec::new(),
            sparse: Vec::new(),
            isolation_key: 0,
            generated: false,
            episode: 0,
        }
    }
}

/// Outcome of an upsert.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct UpsertResult {
    /// True when the reference was added to the request's episode; always false without one.
    pub fired: bool,
}

impl UpsertRequest {
    pub(crate) fn encode(&self) -> Result<Vec<u8>> {
        let ref_type = if self.ref_type.is_empty() {
            DEFAULT_REF_TYPE
        } else {
            &self.ref_type
        };
        let sparse = normalize_sparse(&self.sparse);
        if sparse.len() > usize::from(u16::MAX) {
            return invalid(format!("{} sparse terms exceeds 65535", sparse.len()));
        }
        if self.dense.len() > usize::from(u16::MAX) {
            return invalid(format!(
                "embedding of {} dims exceeds 65535",
                self.dense.len()
            ));
        }
        let mut b = Vec::new();
        put_ref(&mut b, ref_type, &self.ref_id)?;
        let mut flags = 0;
        if !self.dense.is_empty() {
            flags |= UF_DENSE;
        }
        if !sparse.is_empty() {
            flags |= UF_SPARSE;
        }
        if self.isolation_key != 0 {
            flags |= UF_ISO;
        }
        if self.generated {
            flags |= UF_PROVENANCE;
        }
        b.push(flags);
        put_u32(&mut b, 0);
        if flags & UF_DENSE != 0 {
            put_dense(&mut b, &self.dense);
        }
        if flags & UF_SPARSE != 0 {
            put_u16(&mut b, sparse.len() as u16);
            for p in &sparse {
                put_u64(&mut b, p.id);
            }
            for p in &sparse {
                put_f32(&mut b, p.weight);
            }
        }
        if flags & UF_ISO != 0 {
            put_u64(&mut b, self.isolation_key);
        }
        if self.generated {
            b.push(PF_GENERATED);
        }
        Ok(b)
    }
}

/// Removes one reference.
#[derive(Debug, Clone, PartialEq)]
pub struct DeleteRequest {
    /// Reference type; empty means `"uuid"`.
    pub ref_type: String,
    /// Opaque reference id.
    pub ref_id: Vec<u8>,
    /// Partition the reference lives in; 0 means none. A namespace that requires isolation refuses 0.
    pub isolation_key: u64,
}

impl Default for DeleteRequest {
    fn default() -> Self {
        DeleteRequest {
            ref_type: DEFAULT_REF_TYPE.to_string(),
            ref_id: Vec::new(),
            isolation_key: 0,
        }
    }
}

impl DeleteRequest {
    pub(crate) fn encode(&self) -> Result<Vec<u8>> {
        let ref_type = if self.ref_type.is_empty() {
            DEFAULT_REF_TYPE
        } else {
            &self.ref_type
        };
        let mut b = Vec::new();
        put_ref(&mut b, ref_type, &self.ref_id)?;
        if self.isolation_key != 0 {
            b.push(DF_ISO);
            put_u64(&mut b, self.isolation_key);
        }
        Ok(b)
    }
}

const UPSERT_ACK_LEN: usize = 9;

pub(crate) fn decode_upsert_ack(p: &[u8]) -> Result<UpsertResult> {
    if p.len() != UPSERT_ACK_LEN {
        return Err(crate::Error::Protocol(format!(
            "upsert ack payload of {} bytes (want {UPSERT_ACK_LEN})",
            p.len()
        )));
    }
    let mut c = Cursor::new(p);
    c.skip(8);
    Ok(UpsertResult {
        fired: c.u8() & HIT_FIRED != 0,
    })
}
