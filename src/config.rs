use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::{ring, CryptoProvider};
use rustls::pki_types::{CertificateDer, ServerName, UnixTime};
use rustls::{ClientConfig, DigitallySignedStruct, RootCertStore, SignatureScheme};

use crate::error::{Error, Result};

const REDACTED_TOKEN: &str = "arb_…redacted";

/// Client connection settings. Connections use TLS unless `plaintext` is set.
#[derive(Clone)]
pub struct Config {
    /// Server address, `host:port`.
    pub addr: String,
    /// The API key. Never printed by `Debug` or `Display`.
    pub token: String,
    /// Namespace every connection of this client uses, fixed when it authenticates.
    pub namespace: String,
    /// Sends the API key unencrypted; only for local development or a trusted private network.
    /// Without it the client dials TLS and refuses to talk to a server that does not.
    pub plaintext: bool,
    /// Disables verification of the server's certificate chain and host name, so anyone on the
    /// network path can impersonate the server and read the API key. Do not use in production;
    /// prefer `root_certs`. An error together with `plaintext`.
    pub insecure_skip_verify: bool,
    /// Extra trusted root certificates, DER encoded, added to the built-in public roots.
    /// An error together with `plaintext`.
    pub root_certs: Vec<Vec<u8>>,
    /// Most idle pooled connections; 0 means 10.
    pub max_conns: usize,
    /// Bound on one dial plus handshake; zero means 10 seconds.
    pub connect_timeout: Duration,
}

impl Config {
    /// A config for `addr`, `token` and `namespace` with every other setting at its default.
    pub fn new(
        addr: impl Into<String>,
        token: impl Into<String>,
        namespace: impl Into<String>,
    ) -> Self {
        Config {
            addr: addr.into(),
            token: token.into(),
            namespace: namespace.into(),
            plaintext: false,
            insecure_skip_verify: false,
            root_certs: Vec::new(),
            max_conns: 0,
            connect_timeout: Duration::ZERO,
        }
    }

    pub(crate) fn validate(&self) -> Result<()> {
        if self.plaintext && self.insecure_skip_verify {
            return Err(Error::Config(
                "plaintext and insecure_skip_verify are contradictory: plaintext has no certificate to verify"
                    .into(),
            ));
        }
        if self.plaintext && !self.root_certs.is_empty() {
            return Err(Error::Config(
                "plaintext and root_certs are contradictory: plaintext does not use TLS".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn pool_size(&self) -> usize {
        if self.max_conns == 0 {
            10
        } else {
            self.max_conns
        }
    }

    pub(crate) fn dial_timeout(&self) -> Duration {
        if self.connect_timeout.is_zero() {
            Duration::from_secs(10)
        } else {
            self.connect_timeout
        }
    }

    /// Host part of `addr`, used as the TLS server name.
    pub(crate) fn host(&self) -> &str {
        split_host(&self.addr)
    }

    pub(crate) fn tls_config(&self) -> Result<ClientConfig> {
        let provider = Arc::new(ring::default_provider());
        let builder = ClientConfig::builder_with_provider(provider.clone())
            .with_safe_default_protocol_versions()
            .map_err(|e| Error::Config(e.to_string()))?;
        if self.insecure_skip_verify {
            return Ok(builder
                .dangerous()
                .with_custom_certificate_verifier(Arc::new(NoVerify(provider)))
                .with_no_client_auth());
        }
        let mut roots = RootCertStore::empty();
        roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
        for der in &self.root_certs {
            roots
                .add(CertificateDer::from(der.clone()))
                .map_err(|e| Error::Config(format!("root_certs: {e}")))?;
        }
        Ok(builder.with_root_certificates(roots).with_no_client_auth())
    }

    pub(crate) fn server_name(&self) -> Result<ServerName<'static>> {
        ServerName::try_from(self.host().to_string())
            .map_err(|_| Error::Config(format!("{:?} is not a valid TLS server name", self.host())))
    }
}

fn split_host(addr: &str) -> &str {
    if let Some(rest) = addr.strip_prefix('[') {
        if let Some((host, _)) = rest.split_once(']') {
            return host;
        }
    }
    match addr.rsplit_once(':') {
        Some((host, _)) if !host.contains(':') => host,
        _ => addr,
    }
}

impl fmt::Debug for Config {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let token = if self.token.is_empty() {
            ""
        } else {
            REDACTED_TOKEN
        };
        f.debug_struct("Config")
            .field("addr", &self.addr)
            .field("token", &token)
            .field("namespace", &self.namespace)
            .field("plaintext", &self.plaintext)
            .field("insecure_skip_verify", &self.insecure_skip_verify)
            .field("root_certs", &self.root_certs.len())
            .field("max_conns", &self.max_conns)
            .field("connect_timeout", &self.connect_timeout)
            .finish()
    }
}

impl fmt::Display for Config {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

#[derive(Debug)]
struct NoVerify(Arc<CryptoProvider>);

impl ServerCertVerifier for NoVerify {
    fn verify_server_cert(
        &self,
        _: &CertificateDer<'_>,
        _: &[CertificateDer<'_>],
        _: &ServerName<'_>,
        _: &[u8],
        _: UnixTime,
    ) -> std::result::Result<ServerCertVerified, rustls::Error> {
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> std::result::Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls12_signature(
            message,
            cert,
            dss,
            &self.0.signature_verification_algorithms,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> std::result::Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(
            message,
            cert,
            dss,
            &self.0.signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.0.signature_verification_algorithms.supported_schemes()
    }
}
