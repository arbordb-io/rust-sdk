//! Frame layout, op codes and little-endian body helpers.

use tokio::io::{AsyncRead, AsyncReadExt};

use crate::error::{invalid, Error, Result};
use crate::terms::MAX_TYPES;

pub(crate) const OP_HELLO: u8 = 0x01;
pub(crate) const OP_AUTH: u8 = 0x02;
pub(crate) const OP_CAPAB: u8 = 0x03;
pub(crate) const OP_PING: u8 = 0x05;
pub(crate) const OP_UPSERT: u8 = 0x10;
pub(crate) const OP_DELETE: u8 = 0x11;
pub(crate) const OP_LEARN: u8 = 0x12;
pub(crate) const OP_FLUSH: u8 = 0x13;
pub(crate) const OP_SEARCH: u8 = 0x20;
pub(crate) const OP_RECALL: u8 = 0x24;
pub(crate) const OP_OBSERVE: u8 = 0x26;
pub(crate) const OP_PREDICT: u8 = 0x27;
pub(crate) const OP_ACK: u8 = 0x30;
pub(crate) const OP_ERROR: u8 = 0x31;
pub(crate) const OP_READY: u8 = 0x32;
pub(crate) const OP_PONG: u8 = 0x33;
pub(crate) const OP_RESULT: u8 = 0x35;
pub(crate) const OP_RESULT_END: u8 = 0x36;

pub(crate) const FRAME_MAGIC: u32 = 0x4152_4252;
pub(crate) const PROTOCOL_VERSION: u16 = 1;
pub(crate) const HEADER_SIZE: usize = 28;

/// Largest payload accepted for one frame, checked before allocating.
pub(crate) const MAX_FRAME_PAYLOAD: u32 = 16 << 20;
/// Largest total payload of one streamed response.
pub(crate) const MAX_RESPONSE_BYTES: usize = 64 << 20;
/// Most result frames accepted when the request states no smaller limit.
pub(crate) const MAX_RESULT_HITS: usize = 4096;

/// Episode id meaning no episode: a read that teaches nothing.
pub const EPISODE_NONE: u64 = 0;

/// Reference type used when none is given.
pub const DEFAULT_REF_TYPE: &str = "uuid";

pub(crate) const HIT_LEARNED: u8 = 0x01 | 0x02 | 0x10;
pub(crate) const HIT_GENERATED: u8 = 0x04;
pub(crate) const HIT_FIRED: u8 = 0x08;

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct Frame {
    pub op: u8,
    pub flags: u8,
    pub stream_id: u64,
    pub episode: u64,
    pub payload: Vec<u8>,
}

impl Frame {
    pub fn encode(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(HEADER_SIZE + self.payload.len());
        put_u32(&mut b, FRAME_MAGIC);
        put_u16(&mut b, PROTOCOL_VERSION);
        b.push(self.op);
        b.push(self.flags);
        put_u64(&mut b, self.stream_id);
        put_u64(&mut b, self.episode);
        put_u32(&mut b, self.payload.len() as u32);
        b.extend_from_slice(&self.payload);
        b
    }
}

pub(crate) async fn read_frame<R: AsyncRead + Unpin>(r: &mut R) -> Result<Frame> {
    let mut h = [0u8; HEADER_SIZE];
    r.read_exact(&mut h).await?;
    let magic = u32::from_le_bytes(h[0..4].try_into().unwrap());
    if magic != FRAME_MAGIC {
        return Err(Error::Protocol(format!(
            "bad magic: expected 0x{FRAME_MAGIC:08x}, got 0x{magic:08x}"
        )));
    }
    let version = u16::from_le_bytes(h[4..6].try_into().unwrap());
    if version != PROTOCOL_VERSION {
        return Err(Error::Protocol(format!(
            "unsupported protocol version: {version}"
        )));
    }
    let len = u32::from_le_bytes(h[24..28].try_into().unwrap());
    if len > MAX_FRAME_PAYLOAD {
        return Err(Error::FrameTooLarge {
            len,
            limit: MAX_FRAME_PAYLOAD,
        });
    }
    let mut payload = vec![0u8; len as usize];
    r.read_exact(&mut payload).await?;
    Ok(Frame {
        op: h[6],
        flags: h[7],
        stream_id: u64::from_le_bytes(h[8..16].try_into().unwrap()),
        episode: u64::from_le_bytes(h[16..24].try_into().unwrap()),
        payload,
    })
}

pub(crate) fn put_u16(b: &mut Vec<u8>, v: u16) {
    b.extend_from_slice(&v.to_le_bytes());
}
pub(crate) fn put_u32(b: &mut Vec<u8>, v: u32) {
    b.extend_from_slice(&v.to_le_bytes());
}
pub(crate) fn put_u64(b: &mut Vec<u8>, v: u64) {
    b.extend_from_slice(&v.to_le_bytes());
}
pub(crate) fn put_f32(b: &mut Vec<u8>, v: f32) {
    b.extend_from_slice(&v.to_le_bytes());
}

pub(crate) fn put_str16(b: &mut Vec<u8>, s: &[u8]) -> Result<()> {
    let n = u16::try_from(s.len()).or_else(|_| {
        invalid(format!(
            "field of {} bytes exceeds the u16 length prefix",
            s.len()
        ))
    })?;
    put_u16(b, n);
    b.extend_from_slice(s);
    Ok(())
}

pub(crate) fn put_ref(b: &mut Vec<u8>, ref_type: &str, ref_id: &[u8]) -> Result<()> {
    if ref_type.is_empty() || ref_id.is_empty() {
        return invalid("a reference needs a non-empty type and id");
    }
    put_str16(b, ref_type.as_bytes())?;
    put_str16(b, ref_id)
}

pub(crate) fn put_dense(b: &mut Vec<u8>, v: &[f32]) {
    put_u32(b, v.len() as u32);
    b.reserve(4 * v.len());
    for &f in v {
        put_f32(b, f);
    }
}

pub(crate) fn put_terms(b: &mut Vec<u8>, terms: &[u64]) {
    for &id in terms {
        put_u64(b, id);
    }
}

pub(crate) fn put_types(b: &mut Vec<u8>, types: &[String]) -> Result<()> {
    if types.is_empty() || types.len() > MAX_TYPES {
        return invalid(format!(
            "a type filter names 1..{MAX_TYPES} types, got {}",
            types.len()
        ));
    }
    b.push(types.len() as u8);
    for t in types {
        put_str16(b, t.as_bytes())?;
    }
    Ok(())
}

/// Response reader: any over-read latches `ok` to false.
pub(crate) struct Cursor<'a> {
    pub p: &'a [u8],
    pub ok: bool,
}

impl<'a> Cursor<'a> {
    pub fn new(p: &'a [u8]) -> Self {
        Cursor { p, ok: true }
    }

    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        if !self.ok || self.p.len() < n {
            self.ok = false;
            return None;
        }
        let (head, rest) = self.p.split_at(n);
        self.p = rest;
        Some(head)
    }

    pub fn u8(&mut self) -> u8 {
        self.take(1).map_or(0, |b| b[0])
    }
    pub fn u16(&mut self) -> u16 {
        self.take(2)
            .map_or(0, |b| u16::from_le_bytes(b.try_into().unwrap()))
    }
    pub fn u32(&mut self) -> u32 {
        self.take(4)
            .map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap()))
    }
    pub fn u64(&mut self) -> u64 {
        self.take(8)
            .map_or(0, |b| u64::from_le_bytes(b.try_into().unwrap()))
    }
    pub fn f32(&mut self) -> f32 {
        f32::from_bits(self.u32())
    }
    pub fn skip(&mut self, n: usize) {
        self.take(n);
    }
    pub fn bytes(&mut self, n: usize) -> Vec<u8> {
        self.take(n).map(<[u8]>::to_vec).unwrap_or_default()
    }
    pub fn reference(&mut self) -> (String, Vec<u8>) {
        let tn = usize::from(self.u16());
        let t = self.bytes(tn);
        let n = usize::from(self.u16());
        let id = self.bytes(n);
        (String::from_utf8_lossy(&t).into_owned(), id)
    }
}
