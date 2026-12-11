use std::fmt;
use std::future::Future;
use std::io;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use tokio::io::{AsyncRead, AsyncWrite, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio_rustls::TlsConnector;

use crate::config::Config;
use crate::error::{sanitize_server_message, Error, Result, ServerError};
use crate::learn::{decode_learn_ack, LearnReport, LearnRequest};
use crate::predict::{
    decode_key_status, decode_predict_end, decode_predict_hit, KeyStatus, PredictShareRequest,
    PredictShareResult, OBSERVE_STATUS_KIND,
};
use crate::recall::{decode_recall_end, decode_recall_hit, RecallRequest, RecallResult};
use crate::search::{decode_search_end, decode_search_hit, SearchRequest, SearchResult};
use crate::wire::*;
use crate::write::{decode_upsert_ack, DeleteRequest, UpsertRequest, UpsertResult};

/// The operations of an ArborDB client, implemented by [`Client`] and [`MockClient`](crate::MockClient).
///
/// Write application code against this trait to swap in the mock in tests.
pub trait ArborClient {
    /// Checks the connection.
    fn ping(&self) -> impl Future<Output = Result<()>> + Send;
    /// Returns when the server acknowledges a flush.
    fn flush(&self) -> impl Future<Output = Result<()>> + Send;
    /// Writes one reference with its features, adding it to `req.episode` when set.
    fn upsert_atom(&self, req: &UpsertRequest)
        -> impl Future<Output = Result<UpsertResult>> + Send;
    /// Removes one reference. Idempotent.
    fn delete(&self, req: &DeleteRequest) -> impl Future<Output = Result<()>> + Send;
    /// Finds references by likeness: keyword, vector, or both combined.
    fn search(&self, req: &SearchRequest) -> impl Future<Output = Result<SearchResult>> + Send;
    /// Returns references related to all of the cues together, in context, based on what the
    /// engine has learned from use.
    fn recall(&self, req: &RecallRequest) -> impl Future<Output = Result<RecallResult>> + Send;
    /// Teaches through an episode opened by a search, recall or upsert.
    fn learn(&self, req: &LearnRequest) -> impl Future<Output = Result<LearnReport>> + Send;
    /// Estimates which references are likely to come next given cue references. A pure read that
    /// costs more than recall.
    fn predict_share(
        &self,
        req: &PredictShareRequest,
    ) -> impl Future<Output = Result<PredictShareResult>> + Send;
    /// Reports whether an isolation key has learned state, and its generation.
    fn observe_status(&self, isolation_key: u64) -> impl Future<Output = Result<KeyStatus>> + Send;
}

trait Io: AsyncRead + AsyncWrite + Unpin + Send {}
impl<T: AsyncRead + AsyncWrite + Unpin + Send> Io for T {}
type Conn = Box<dyn Io>;

struct Inner {
    cfg: Config,
    tls: Option<TlsConnector>,
    idle: Mutex<Vec<Conn>>,
    closed: AtomicBool,
    stream_id: AtomicU64,
}

/// A pooled ArborDB client for one namespace. Cloning shares the pool.
///
/// Each request borrows one connection. A request whose future is dropped before it finishes
/// discards its connection rather than pooling it.
#[derive(Clone)]
pub struct Client {
    inner: Arc<Inner>,
}

impl fmt::Debug for Client {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Client")
            .field("config", &self.inner.cfg)
            .finish()
    }
}

impl Client {
    /// Dials and authenticates one connection to validate the config, then returns the client.
    ///
    /// The dial and handshake are bounded by `Config::connect_timeout` (10 seconds by default).
    pub async fn connect(cfg: Config) -> Result<Client> {
        cfg.validate()?;
        let tls = if cfg.plaintext {
            None
        } else {
            cfg.server_name()?;
            Some(TlsConnector::from(Arc::new(cfg.tls_config()?)))
        };
        let client = Client {
            inner: Arc::new(Inner {
                cfg,
                tls,
                idle: Mutex::new(Vec::new()),
                closed: AtomicBool::new(false),
                stream_id: AtomicU64::new(0),
            }),
        };
        let conn = client.dial().await?;
        client.release(conn);
        Ok(client)
    }

    /// Closes idle connections; later requests fail with [`Error::Closed`].
    pub fn close(&self) {
        let mut idle = self.inner.idle.lock().unwrap();
        self.inner.closed.store(true, Ordering::SeqCst);
        idle.clear();
    }

    async fn dial(&self) -> Result<Conn> {
        let limit = self.inner.cfg.dial_timeout();
        match tokio::time::timeout(limit, self.dial_inner()).await {
            Ok(r) => r,
            Err(_) => Err(Error::Io(io::Error::new(
                io::ErrorKind::TimedOut,
                "connect timed out",
            ))),
        }
    }

    async fn dial_inner(&self) -> Result<Conn> {
        let cfg = &self.inner.cfg;
        let connect_err = |message: String| Error::Connect {
            addr: cfg.addr.clone(),
            message,
        };
        let tcp = TcpStream::connect(&cfg.addr)
            .await
            .map_err(|e| connect_err(e.to_string()))?;
        let _ = tcp.set_nodelay(true);
        let mut conn: Conn = match &self.inner.tls {
            None => Box::new(tcp),
            Some(connector) => {
                let name = cfg.server_name()?;
                let tls = connector.connect(name, tcp).await.map_err(|e| {
                    connect_err(format!(
                        "{e} (TLS is the default; set Config.plaintext only for a local or trusted-network server without TLS)"
                    ))
                })?;
                Box::new(tls)
            }
        };
        self.handshake(&mut conn)
            .await
            .map_err(|e| Error::Handshake(Box::new(e)))?;
        Ok(conn)
    }

    /// Hello (no reply), Auth, server Capab (ignored), client Capab, Ready.
    async fn handshake(&self, conn: &mut Conn) -> Result<()> {
        let cfg = &self.inner.cfg;
        let mut hello = Vec::with_capacity(8);
        put_u32(&mut hello, u32::from(PROTOCOL_VERSION));
        put_u32(&mut hello, 1);
        self.write(conn, OP_HELLO, EPISODE_NONE, hello).await?;
        let mut auth = Vec::new();
        put_str16(&mut auth, cfg.token.as_bytes())?;
        put_str16(&mut auth, cfg.namespace.as_bytes())?;
        self.write(conn, OP_AUTH, EPISODE_NONE, auth).await?;
        read_expected(conn, OP_AUTH, OP_CAPAB).await?;
        self.write(conn, OP_CAPAB, EPISODE_NONE, vec![0x07]).await?;
        read_expected(conn, OP_CAPAB, OP_READY).await?;
        Ok(())
    }

    async fn write(&self, conn: &mut Conn, op: u8, episode: u64, payload: Vec<u8>) -> Result<()> {
        let f = Frame {
            op,
            stream_id: self.inner.stream_id.fetch_add(1, Ordering::Relaxed) + 1,
            episode,
            payload,
            ..Frame::default()
        };
        conn.write_all(&f.encode()).await?;
        conn.flush().await?;
        Ok(())
    }

    async fn acquire(&self) -> Result<Conn> {
        if self.inner.closed.load(Ordering::SeqCst) {
            return Err(Error::Closed);
        }
        let idle = self.inner.idle.lock().unwrap().pop();
        match idle {
            Some(c) => Ok(c),
            None => self.dial().await,
        }
    }

    fn release(&self, conn: Conn) {
        let mut idle = self.inner.idle.lock().unwrap();
        if !self.inner.closed.load(Ordering::SeqCst) && idle.len() < self.inner.cfg.pool_size() {
            idle.push(conn);
        }
    }

    /// Sends one request and expects a single reply frame of op `want`.
    async fn round_trip(&self, op: u8, episode: u64, payload: Vec<u8>, want: u8) -> Result<Frame> {
        let mut conn = self.acquire().await?;
        self.write(&mut conn, op, episode, payload).await?;
        match read_expected(&mut conn, op, want).await {
            Ok(f) => {
                self.release(conn);
                Ok(f)
            }
            Err(e @ Error::Server(_)) => {
                // An error reply leaves the connection in sync; any other failure may not.
                self.release(conn);
                Err(e)
            }
            Err(e) => Err(e),
        }
    }

    /// Sends one request and calls `on_result` for each Result frame until ResultEnd, whose
    /// payload it returns. At most `max_hits` results and `MAX_RESPONSE_BYTES` of payload are
    /// accepted; exceeding either, or any unexpected op, drops the connection.
    async fn stream(
        &self,
        op: u8,
        episode: u64,
        payload: Vec<u8>,
        max_hits: usize,
        mut on_result: impl FnMut(&[u8]) -> Result<()>,
    ) -> Result<Vec<u8>> {
        let mut conn = self.acquire().await?;
        self.write(&mut conn, op, episode, payload).await?;
        let (mut hits, mut total) = (0usize, 0usize);
        loop {
            let f = read_frame(&mut conn).await?;
            total += f.payload.len();
            if total > MAX_RESPONSE_BYTES {
                return Err(Error::Protocol(format!(
                    "response to op 0x{op:02x} exceeds {MAX_RESPONSE_BYTES} bytes"
                )));
            }
            match f.op {
                OP_RESULT => {
                    hits += 1;
                    if hits > max_hits {
                        return Err(Error::Protocol(format!(
                            "server sent more than the {max_hits} results allowed for op 0x{op:02x}"
                        )));
                    }
                    on_result(&f.payload)?;
                }
                OP_RESULT_END => {
                    self.release(conn);
                    return Ok(f.payload);
                }
                OP_ERROR => {
                    self.release(conn);
                    return Err(server_error(op, &f.payload));
                }
                other => {
                    return Err(Error::Protocol(format!(
                        "unexpected response op 0x{other:02x} to op 0x{op:02x}"
                    )))
                }
            }
        }
    }

    /// Checks the connection.
    pub async fn ping(&self) -> Result<()> {
        self.round_trip(OP_PING, EPISODE_NONE, Vec::new(), OP_PONG)
            .await
            .map(drop)
    }

    /// Returns when the server acknowledges a flush.
    pub async fn flush(&self) -> Result<()> {
        self.round_trip(OP_FLUSH, EPISODE_NONE, Vec::new(), OP_ACK)
            .await
            .map(drop)
    }

    /// Writes one reference with its features, adding it to `req.episode` when set.
    pub async fn upsert_atom(&self, req: &UpsertRequest) -> Result<UpsertResult> {
        let body = req.encode()?;
        let ack = self
            .round_trip(OP_UPSERT, req.episode, body, OP_ACK)
            .await?;
        decode_upsert_ack(&ack.payload)
    }

    /// Removes one reference. Idempotent.
    pub async fn delete(&self, req: &DeleteRequest) -> Result<()> {
        let body = req.encode()?;
        self.round_trip(OP_DELETE, EPISODE_NONE, body, OP_ACK)
            .await
            .map(drop)
    }

    /// Finds references by likeness: keyword, vector, or both combined.
    pub async fn search(&self, req: &SearchRequest) -> Result<SearchResult> {
        let body = req.encode()?;
        let mut hits = Vec::new();
        let end = self
            .stream(OP_SEARCH, req.episode, body, hit_cap(req.limit), |p| {
                hits.push(decode_search_hit(p)?);
                Ok(())
            })
            .await?;
        let (episode_id, generated) = decode_search_end(&end)?;
        Ok(SearchResult {
            hits,
            episode_id,
            generated,
        })
    }

    /// Returns references related to all of the cues together, in context, based on what the
    /// engine has learned from use.
    pub async fn recall(&self, req: &RecallRequest) -> Result<RecallResult> {
        let body = req.encode()?;
        let mut hits = Vec::new();
        let end = self
            .stream(OP_RECALL, req.episode, body, hit_cap(req.limit), |p| {
                hits.push(decode_recall_hit(p)?);
                Ok(())
            })
            .await?;
        let (episode_id, learning) = decode_recall_end(&end)?;
        Ok(RecallResult {
            hits,
            episode_id,
            learning,
        })
    }

    /// Teaches through an episode opened by a search, recall or upsert.
    pub async fn learn(&self, req: &LearnRequest) -> Result<LearnReport> {
        let body = req.encode()?;
        let ack = self.round_trip(OP_LEARN, req.episode, body, OP_ACK).await?;
        decode_learn_ack(&ack.payload)
    }

    /// Estimates which references are likely to come next given cue references. A pure read that
    /// costs more than recall; servers without it fail with [`Error::PredictUnsupported`].
    pub async fn predict_share(&self, req: &PredictShareRequest) -> Result<PredictShareResult> {
        let body = req.encode()?;
        let mut hits = Vec::new();
        let end = self
            .stream(OP_PREDICT, EPISODE_NONE, body, MAX_RESULT_HITS, |p| {
                hits.push(decode_predict_hit(p)?);
                Ok(())
            })
            .await;
        let end = match end {
            Err(Error::Server(se))
                if se.message == "unknown op" || se.message == "predict version unsupported" =>
            {
                return Err(Error::PredictUnsupported(se.message));
            }
            other => other?,
        };
        decode_predict_end(&end, hits)
    }

    /// Reports whether an isolation key has learned state, and its generation.
    pub async fn observe_status(&self, isolation_key: u64) -> Result<KeyStatus> {
        let mut b = vec![OBSERVE_STATUS_KIND];
        put_u64(&mut b, isolation_key);
        let f = self
            .round_trip(OP_OBSERVE, EPISODE_NONE, b, OP_RESULT)
            .await?;
        decode_key_status(&f.payload)
    }
}

impl ArborClient for Client {
    fn ping(&self) -> impl Future<Output = Result<()>> + Send {
        Client::ping(self)
    }
    fn flush(&self) -> impl Future<Output = Result<()>> + Send {
        Client::flush(self)
    }
    fn upsert_atom(
        &self,
        req: &UpsertRequest,
    ) -> impl Future<Output = Result<UpsertResult>> + Send {
        Client::upsert_atom(self, req)
    }
    fn delete(&self, req: &DeleteRequest) -> impl Future<Output = Result<()>> + Send {
        Client::delete(self, req)
    }
    fn search(&self, req: &SearchRequest) -> impl Future<Output = Result<SearchResult>> + Send {
        Client::search(self, req)
    }
    fn recall(&self, req: &RecallRequest) -> impl Future<Output = Result<RecallResult>> + Send {
        Client::recall(self, req)
    }
    fn learn(&self, req: &LearnRequest) -> impl Future<Output = Result<LearnReport>> + Send {
        Client::learn(self, req)
    }
    fn predict_share(
        &self,
        req: &PredictShareRequest,
    ) -> impl Future<Output = Result<PredictShareResult>> + Send {
        Client::predict_share(self, req)
    }
    fn observe_status(&self, isolation_key: u64) -> impl Future<Output = Result<KeyStatus>> + Send {
        Client::observe_status(self, isolation_key)
    }
}

/// Most result frames a response to a request with the given limit may carry.
pub(crate) fn hit_cap(limit: u32) -> usize {
    if limit == 0 || limit as usize > MAX_RESULT_HITS {
        MAX_RESULT_HITS
    } else {
        limit as usize
    }
}

fn server_error(op: u8, payload: &[u8]) -> Error {
    Error::Server(ServerError {
        op,
        message: sanitize_server_message(payload),
    })
}

async fn read_expected<R: AsyncRead + Unpin>(r: &mut R, req_op: u8, want: u8) -> Result<Frame> {
    let f = read_frame(r).await?;
    if f.op == OP_ERROR {
        return Err(server_error(req_op, &f.payload));
    }
    if f.op != want {
        return Err(Error::Protocol(format!(
            "expected op 0x{want:02x}, got 0x{:02x}",
            f.op
        )));
    }
    Ok(f)
}
