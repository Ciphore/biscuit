//! Role-inverted Cloudflare Tunnel HTTP/2 server, header serializer,
//! control-stream Cap'n Proto driver, and 4-connection HA supervisor.

use std::fmt;
use std::future::Future;
use std::io;
use std::net::IpAddr;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicI64, AtomicU64, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use base64::engine::general_purpose::STANDARD_NO_PAD;
use base64::Engine as _;
use bytes::{Buf, Bytes, BytesMut};
use h2::server::{self, SendResponse};
use h2::{RecvStream, SendStream};
use http::{HeaderMap, HeaderName, HeaderValue, Method, Request, Response, StatusCode};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncRead, AsyncReadExt, ReadBuf};
use tokio::net::TcpStream;
use tokio::sync::{watch, Mutex, Notify};
use tokio::time::{sleep, timeout};
use tokio_rustls::TlsConnector;

use crate::cf_tunnel::capnp::{
    self, CallTarget, ConnectionDetails, ConnectionResponse, RegisterConnectionRequest,
    RpcMessage, RpcReturnPayload,
};
use crate::cf_tunnel::discovery::{
    discover_edges, EdgeAddr, EdgeDiscoveryResult, EdgeIpVersion, EdgePool,
};
use crate::cf_tunnel::tls::{build_tunnel_tls_config, tunnel_server_name, TUNNEL_SNI};
use crate::cf_tunnel::token::TunnelToken;

pub const HTTP2_CLIENT_PREFACE: &[u8; 24] = b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n";
pub const MAX_CONCURRENT_STREAMS: u32 = 512;
pub const INITIAL_CONNECTION_WINDOW_SIZE: u32 = 2 * 1024 * 1024;
pub const INITIAL_STREAM_WINDOW_SIZE: u32 = 512 * 1024;
pub const MAX_SEND_BUFFER_SIZE: usize = 512 * 1024;
pub const INLINE_MAX_BODY_BYTES: usize = 16 * 1024;
pub const DEFAULT_HA_CONNECTIONS: usize = 4;
pub const REGISTRATION_STAGGER: Duration = Duration::from_secs(1);
pub const TCP_DIAL_TIMEOUT: Duration = Duration::from_secs(15);
pub const RPC_TIMEOUT: Duration = Duration::from_secs(5);
pub const DEFAULT_GRACE_PERIOD: Duration = Duration::from_secs(30);
pub const DUPLICATE_CONNECTION_ERROR: &str = "EDUPCONN";

pub const HDR_PROXY_UPGRADE: &str = "cf-cloudflared-proxy-connection-upgrade";
pub const HDR_PROXY_SRC: &str = "cf-cloudflared-proxy-src";
pub const HDR_RESPONSE_USER_HEADERS: &str = "cf-cloudflared-response-headers";
pub const HDR_RESPONSE_META: &str = "cf-cloudflared-response-meta";
pub const HDR_INT_TRACING: &str = "cf-int-cloudflared-tracing";

pub const META_ORIGIN: &str = r#"{"src":"origin"}"#;
pub const META_CLOUDFLARED: &str = r#"{"src":"cloudflared"}"#;
pub const META_CLOUDFLARED_RATE_LIMITED: &str = r#"{"src":"cloudflared","flow_rate_limited":true}"#;

/// Trusted marker passed to fused origin handlers so `CF-Connecting-IP` is trusted
/// on tunnel traffic while remaining untrusted on direct LAN `:8081`.
pub const TRUSTED_TUNNEL_REMOTE_ADDR: &str = "@";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamType {
    Configuration,
    Websocket,
    Tcp,
    ControlStream,
    Http,
}

/// Evaluates incoming HTTP/2 stream type in the exact order specified by `cloudflared` 2026.11.2.
pub fn determine_stream_type(headers: &HeaderMap) -> StreamType {
    if let Some(upgrade) = headers.get(HDR_PROXY_UPGRADE).and_then(|v| v.to_str().ok()) {
        if upgrade == "update-configuration" {
            return StreamType::Configuration;
        }
        if upgrade == "websocket" {
            return StreamType::Websocket;
        }
    }
    if headers
        .get(HDR_PROXY_SRC)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|s| !s.is_empty())
    {
        return StreamType::Tcp;
    }
    if headers
        .get(HDR_PROXY_UPGRADE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|u| u == "control-stream")
    {
        return StreamType::ControlStream;
    }
    StreamType::Http
}

/// Drops unused browser/Cloudflare metadata headers before origin dispatch,
/// matching `server/cloudflared-2026.11.2-performance.patch`.
pub fn drop_unused_origin_header(name: &str) -> bool {
    if name.eq_ignore_ascii_case("accept")
        || name.eq_ignore_ascii_case("accept-language")
        || name.eq_ignore_ascii_case("cache-control")
        || name.eq_ignore_ascii_case("cdn-loop")
        || name.eq_ignore_ascii_case("cookie")
        || name.eq_ignore_ascii_case("cf-device-type")
        || name.eq_ignore_ascii_case("cf-ipcountry")
        || name.eq_ignore_ascii_case("cf-ray")
        || name.eq_ignore_ascii_case("cf-visitor")
        || name.eq_ignore_ascii_case("dnt")
        || name.eq_ignore_ascii_case("pragma")
        || name.eq_ignore_ascii_case("priority")
        || name.eq_ignore_ascii_case("purpose")
        || name.eq_ignore_ascii_case("referer")
        || name.eq_ignore_ascii_case("sec-gpc")
        || name.eq_ignore_ascii_case("upgrade-insecure-requests")
        || name.eq_ignore_ascii_case("x-forwarded-for")
        || name.eq_ignore_ascii_case("x-forwarded-proto")
        || name.eq_ignore_ascii_case("x-real-ip")
    {
        return true;
    }
    has_prefix_ascii_ci(name, "cf-int-")
        || has_prefix_ascii_ci(name, "cf-cloudflared-")
        || has_prefix_ascii_ci(name, "sec-ch-")
        || has_prefix_ascii_ci(name, "sec-fetch-")
}

fn has_prefix_ascii_ci(value: &str, prefix: &str) -> bool {
    value.len() >= prefix.len() && value.as_bytes()[..prefix.len()].eq_ignore_ascii_case(prefix.as_bytes())
}

pub fn is_control_response_header(name: &str) -> bool {
    name.starts_with(':')
        || has_prefix_ascii_ci(name, "cf-int-")
        || has_prefix_ascii_ci(name, "cf-cloudflared-")
        || has_prefix_ascii_ci(name, "cf-proxy-")
}

pub fn is_websocket_client_header(name: &str) -> bool {
    name.eq_ignore_ascii_case("sec-websocket-accept")
        || name.eq_ignore_ascii_case("connection")
        || name.eq_ignore_ascii_case("upgrade")
}

/// Pre-encoded `RawStdEncoding` header names from `server/cloudflared-2026.11.2-performance.patch`.
fn preencoded_header_name(name: &str) -> Option<&'static str> {
    if name.eq_ignore_ascii_case("Content-Type") {
        Some("Q29udGVudC1UeXBl")
    } else if name.eq_ignore_ascii_case("Content-Length") {
        Some("Q29udGVudC1MZW5ndGg")
    } else if name.eq_ignore_ascii_case("Cache-Control") {
        Some("Q2FjaGUtQ29udHJvbA")
    } else if name.eq_ignore_ascii_case("X-Content-Type-Options") {
        Some("WC1Db250ZW50LVR5cGUtT3B0aW9ucw")
    } else if name.eq_ignore_ascii_case("Content-Encoding") {
        Some("Q29udGVudC1FbmNvZGluZw")
    } else if name.eq_ignore_ascii_case("Vary") {
        Some("VmFyeQ")
    } else if name.eq_ignore_ascii_case("Etag") {
        Some("RXRhZw")
    } else if name.eq_ignore_ascii_case("Expires") {
        Some("RXhwaXJlcw")
    } else if name.eq_ignore_ascii_case("Last-Modified") {
        Some("TGFzdC1Nb2RpZmllZA")
    } else {
        None
    }
}

/// Serializes origin headers into `cf-cloudflared-response-headers` format:
/// `base64raw(name):base64raw(value);...` (NO `=` padding).
pub fn serialize_response_headers<'a, I>(headers: I) -> String
where
    I: IntoIterator<Item = (&'a str, &'a [u8])>,
{
    let mut out = String::with_capacity(256);
    let mut tmp = [0u8; 512];
    let mut wrote = false;
    for (name, value) in headers {
        if wrote {
            out.push(';');
        } else {
            wrote = true;
        }
        if let Some(pre) = preencoded_header_name(name) {
            out.push_str(pre);
        } else {
            write_b64_raw(&mut out, &mut tmp, name.as_bytes());
        }
        out.push(':');
        write_b64_raw(&mut out, &mut tmp, value);
    }
    out
}

fn write_b64_raw(out: &mut String, tmp: &mut [u8; 512], input: &[u8]) {
    let encoded_len = (input.len() * 4 + 2) / 3;
    if encoded_len <= tmp.len() {
        let n = STANDARD_NO_PAD
            .encode_slice(input, &mut tmp[..encoded_len])
            .expect("exact RawStdEncoding length");
        out.push_str(std::str::from_utf8(&tmp[..n]).expect("valid ascii base64"));
    } else {
        out.push_str(&STANDARD_NO_PAD.encode(input));
    }
}

/// Canonicalizes an origin response header map into the exact HTTP/2 response block
/// expected by the Cloudflare edge.
///
/// - Rewrites `101 Switching Protocols` -> `200 OK`.
/// - Sets `cf-cloudflared-response-meta: {"src":"origin"}`.
/// - Packs user headers into `cf-cloudflared-response-headers` (`RawStdBase64`).
/// - Duplicates `content-length` as a top-level HTTP/2 header.
/// - Passes `cf-int-cloudflared-tracing` top-level only (not inside serialized blob).
/// - Never synthesizes `date` or `content-type` at the HTTP/2 layer.
pub fn build_edge_response_headers(
    status: StatusCode,
    origin_headers: &[(String, Vec<u8>)],
) -> (StatusCode, HeaderMap) {
    let edge_status = if status == StatusCode::SWITCHING_PROTOCOLS {
        StatusCode::OK
    } else {
        status
    };
    let mut h2_headers = HeaderMap::with_capacity(4);
    let mut serialized_pairs: Vec<(&str, &[u8])> = Vec::with_capacity(origin_headers.len());

    for (name, val) in origin_headers {
        if name.eq_ignore_ascii_case("content-length") {
            if let Ok(hv) = HeaderValue::from_bytes(val) {
                h2_headers.append(http::header::CONTENT_LENGTH, hv);
            }
        }
        if name.eq_ignore_ascii_case(HDR_INT_TRACING) {
            if let Ok(hv) = HeaderValue::from_bytes(val) {
                h2_headers.append(HeaderName::from_static(HDR_INT_TRACING), hv);
            }
            continue;
        }
        if !is_control_response_header(name) || is_websocket_client_header(name) {
            serialized_pairs.push((name.as_str(), val.as_slice()));
        }
    }

    let packed = serialize_response_headers(serialized_pairs);
    h2_headers.insert(
        HeaderName::from_static(HDR_RESPONSE_USER_HEADERS),
        HeaderValue::from_str(&packed).unwrap_or_else(|_| HeaderValue::from_static("")),
    );
    h2_headers.insert(
        HeaderName::from_static(HDR_RESPONSE_META),
        HeaderValue::from_static(META_ORIGIN),
    );

    (edge_status, h2_headers)
}

pub fn response_has_no_body(method: &Method, status: StatusCode) -> bool {
    let code = status.as_u16();
    method == Method::HEAD
        || (100..200).contains(&code)
        || status == StatusCode::NO_CONTENT
        || status == StatusCode::NOT_MODIFIED
}

/// Filters an incoming edge HTTP/2 request into an origin request representation.
pub struct OriginRequest {
    pub method: Method,
    pub path_and_query: String,
    pub authority: String,
    pub scheme: String,
    pub remote_addr: &'static str,
    pub headers: HeaderMap,
    pub body: RecvStream,
    pub is_websocket: bool,
}

pub struct OriginResponse {
    pub status: StatusCode,
    pub headers: Vec<(String, Vec<u8>)>,
    pub body: Bytes,
}

/// Pre-encoded HTTP/2 tunnel response for the zero-spawn, zero-base64 inline fast path.
///
/// Cloning is O(1) refcount bumps on `HeaderValue` / `Bytes`.
#[derive(Clone)]
pub struct FastH2Response {
    pub status: StatusCode,
    pub packed_user_headers: HeaderValue,
    pub content_length: Option<HeaderValue>,
    pub body: Bytes,
}

impl FastH2Response {
    /// Precomputes `cf-cloudflared-response-headers` (`RawStdBase64`) and optional
    /// duplicated top-level `content-length` once at startup or snapshot refresh time.
    pub fn from_headers(
        status: StatusCode,
        origin_headers: &[(String, Vec<u8>)],
        body: Bytes,
    ) -> Self {
        let edge_status = if status == StatusCode::SWITCHING_PROTOCOLS {
            StatusCode::OK
        } else {
            status
        };
        let mut content_length = None;
        let mut serialized_pairs: Vec<(&str, &[u8])> = Vec::with_capacity(origin_headers.len());
        for (name, val) in origin_headers {
            if name.eq_ignore_ascii_case("content-length") {
                content_length = HeaderValue::from_bytes(val).ok();
            }
            if !is_control_response_header(name) || is_websocket_client_header(name) {
                serialized_pairs.push((name.as_str(), val.as_slice()));
            }
        }
        let packed = serialize_response_headers(serialized_pairs);
        let packed_user_headers =
            HeaderValue::from_str(&packed).unwrap_or_else(|_| HeaderValue::from_static(""));
        Self {
            status: edge_status,
            packed_user_headers,
            content_length,
            body,
        }
    }

    pub fn from_static_pairs(
        status: StatusCode,
        origin_headers: &[(&str, &[u8])],
        body: Bytes,
    ) -> Self {
        let edge_status = if status == StatusCode::SWITCHING_PROTOCOLS {
            StatusCode::OK
        } else {
            status
        };
        let mut content_length = None;
        let mut serialized_pairs: Vec<(&str, &[u8])> = Vec::with_capacity(origin_headers.len());
        for &(name, val) in origin_headers {
            if name.eq_ignore_ascii_case("content-length") {
                content_length = HeaderValue::from_bytes(val).ok();
            }
            if !is_control_response_header(name) || is_websocket_client_header(name) {
                serialized_pairs.push((name, val));
            }
        }
        let packed = serialize_response_headers(serialized_pairs);
        let packed_user_headers =
            HeaderValue::from_str(&packed).unwrap_or_else(|_| HeaderValue::from_static(""));
        Self {
            status: edge_status,
            packed_user_headers,
            content_length,
            body,
        }
    }

    #[inline]
    pub fn with_empty_body(&self) -> Self {
        Self {
            status: self.status,
            packed_user_headers: self.packed_user_headers.clone(),
            content_length: self.content_length.clone(),
            body: Bytes::new(),
        }
    }

    #[inline]
    pub fn into_http_response(&self) -> Response<()> {
        let mut resp = Response::new(());
        *resp.status_mut() = self.status;
        let headers = resp.headers_mut();
        headers.reserve(3);
        if let Some(ref cl) = self.content_length {
            headers.insert(http::header::CONTENT_LENGTH, cl.clone());
        }
        headers.insert(
            HeaderName::from_static(HDR_RESPONSE_USER_HEADERS),
            self.packed_user_headers.clone(),
        );
        headers.insert(
            HeaderName::from_static(HDR_RESPONSE_META),
            HeaderValue::from_static(META_ORIGIN),
        );
        resp
    }
}

/// Plug-in trait for fused Echo site handlers (Phase 2).
pub trait OriginHandler: Send + Sync + 'static {
    /// Synchronous zero-spawn, zero-base64 fast path called directly from `h2_conn.accept()`.
    ///
    /// Return `None` to fall back to the spawned async `handle_http` path.
    fn try_handle_inline(
        &self,
        _method: &Method,
        _path: &str,
        _headers: &HeaderMap,
    ) -> Option<FastH2Response> {
        None
    }

    fn handle_http(
        &self,
        req: OriginRequest,
    ) -> Pin<Box<dyn Future<Output = Result<OriginResponse, OriginError>> + Send>>;
}

#[derive(Debug, Clone)]
pub struct OriginError {
    pub message: String,
    pub flow_rate_limited: bool,
}

#[derive(Deserialize)]
struct ConfigurationUpdateBody {
    version: i32,
    config: serde_json::Value,
}

#[derive(Serialize)]
struct UpdateConfigurationAck<'a> {
    #[serde(rename = "lastAppliedVersion")]
    last_applied_version: i32,
    err: Option<&'a str>,
}

/// Tracks remotely pushed ingress configuration versions.
pub struct ConfigState {
    last_applied_version: AtomicI32,
    last_config: Mutex<Option<serde_json::Value>>,
}

impl Default for ConfigState {
    fn default() -> Self {
        Self {
            last_applied_version: AtomicI32::new(0),
            last_config: Mutex::new(None),
        }
    }
}

impl ConfigState {
    pub async fn apply(&self, version: i32, config: serde_json::Value) -> i32 {
        *self.last_config.lock().await = Some(config);
        self.last_applied_version.store(version, Ordering::Relaxed);
        version
    }

    pub fn last_version(&self) -> i32 {
        self.last_applied_version.load(Ordering::Relaxed)
    }
}

/// Wrapper that replays already-read prefix bytes before delegating to the inner stream.
struct ReplayIo<S> {
    prefix: Bytes,
    inner: S,
}

impl<S: AsyncRead + Unpin> AsyncRead for ReplayIo<S> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        if !self.prefix.is_empty() {
            let take = self.prefix.len().min(buf.remaining());
            buf.put_slice(&self.prefix[..take]);
            self.prefix.advance(take);
            return Poll::Ready(Ok(()));
        }
        Pin::new(&mut self.inner).poll_read(cx, buf)
    }
}

impl<S: tokio::io::AsyncWrite + Unpin> tokio::io::AsyncWrite for ReplayIo<S> {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.inner).poll_write(cx, buf)
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_shutdown(cx)
    }
}

/// Result of a live token-free edge protocol probe (`--probe-edge`).
#[derive(Debug)]
pub struct EdgeProbeReport {
    pub dns_source: String,
    pub srv_count: usize,
    pub region1_addrs: Vec<String>,
    pub region2_addrs: Vec<String>,
    pub probed_addr: String,
    pub tcp_connect_ms: u64,
    pub tls_handshake_ms: u64,
    pub tls_version: String,
    pub cipher_suite: String,
    pub alpn_negotiated: Option<String>,
    pub peer_cert_count: usize,
    pub preface_matched: bool,
    pub control_stream_method: String,
    pub control_stream_path: String,
    pub control_stream_headers: Vec<(String, String)>,
    pub total_ms: u64,
}

impl fmt::Display for EdgeProbeReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "dns_source: {}", self.dns_source)?;
        writeln!(f, "srv_count: {}", self.srv_count)?;
        writeln!(f, "region1_addrs: {}", self.region1_addrs.join(", "))?;
        writeln!(f, "region2_addrs: {}", self.region2_addrs.join(", "))?;
        writeln!(f, "probed_addr: {}", self.probed_addr)?;
        writeln!(f, "tcp_connect_ms: {}", self.tcp_connect_ms)?;
        writeln!(f, "tls_handshake_ms: {}", self.tls_handshake_ms)?;
        writeln!(f, "tls_version: {}", self.tls_version)?;
        writeln!(f, "cipher_suite: {}", self.cipher_suite)?;
        writeln!(
            f,
            "alpn_negotiated: {}",
            self.alpn_negotiated.as_deref().unwrap_or("<none>")
        )?;
        writeln!(f, "peer_cert_count: {}", self.peer_cert_count)?;
        writeln!(f, "h2_preface_matched: {}", self.preface_matched)?;
        writeln!(f, "control_stream_method: {}", self.control_stream_method)?;
        writeln!(f, "control_stream_path: {}", self.control_stream_path)?;
        writeln!(f, "control_stream_headers:")?;
        for (k, v) in &self.control_stream_headers {
            writeln!(f, "  {k}: {v}")?;
        }
        write!(f, "total_ms: {}", self.total_ms)
    }
}

/// Performs a non-disruptive live Cloudflare edge handshake without touching any tunnel token.
///
/// Steps:
/// 1. DNS SRV `_v2-origintunneld._tcp.argotunnel.com` + A/AAAA (DoT fallback if needed)
/// 2. TCP connect to one edge IP on port `7844`
/// 3. TLS 1.3 handshake (`SNI = h2.cftunnel.com`, empty ALPN)
/// 4. Explicitly read & verify `PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n`
/// 5. Replay preface into `h2::server` with `max_concurrent_streams(512)`
/// 6. Complete `SETTINGS` exchange & wait for the edge's `control-stream` `HEADERS`
/// 7. Exit cleanly
pub async fn probe_edge(ip_version: EdgeIpVersion) -> Result<EdgeProbeReport, String> {
    let t_start = Instant::now();
    let discovery: EdgeDiscoveryResult = discover_edges(None, ip_version)
        .await
        .map_err(|e| e.to_string())?;
    let mut pool = EdgePool::from_discovery(&discovery).map_err(|e| e.to_string())?;
    let target = pool.pick_for_conn(0);

    let tls_cfg = build_tunnel_tls_config()?;
    let connector = TlsConnector::from(tls_cfg);

    let t_tcp = Instant::now();
    let tcp = timeout(TCP_DIAL_TIMEOUT, TcpStream::connect(target.socket_addr()))
        .await
        .map_err(|_| format!("TCP connect timeout to {}", target.socket_addr()))?
        .map_err(|e| format!("TCP connect failed to {}: {e}", target.socket_addr()))?;
    let _ = tcp.set_nodelay(true);
    let tcp_connect_ms = t_tcp.elapsed().as_millis() as u64;

    let t_tls = Instant::now();
    let mut tls = timeout(
        TCP_DIAL_TIMEOUT,
        connector.connect(tunnel_server_name(), tcp),
    )
    .await
    .map_err(|_| format!("TLS handshake timeout ({TUNNEL_SNI})"))?
    .map_err(|e| format!("TLS handshake failed ({TUNNEL_SNI}): {e}"))?;
    let tls_handshake_ms = t_tls.elapsed().as_millis() as u64;

    let (_, conn_info) = tls.get_ref();
    let tls_version = format!("{:?}", conn_info.protocol_version());
    let cipher_suite = format!("{:?}", conn_info.negotiated_cipher_suite());
    let alpn_negotiated = conn_info
        .alpn_protocol()
        .map(|b| String::from_utf8_lossy(b).into_owned());
    let peer_cert_count = conn_info.peer_certificates().map(|c| c.len()).unwrap_or(0);

    // Explicitly verify the exact 24-byte HTTP/2 client preface sent by the edge.
    let mut preface = [0u8; 24];
    timeout(Duration::from_secs(10), tls.read_exact(&mut preface))
        .await
        .map_err(|_| "timeout waiting for HTTP/2 client preface from edge".to_owned())?
        .map_err(|e| format!("failed reading HTTP/2 client preface: {e}"))?;
    let preface_matched = &preface == HTTP2_CLIENT_PREFACE;
    if !preface_matched {
        return Err(format!(
            "unexpected HTTP/2 preface bytes: {:?}",
            String::from_utf8_lossy(&preface)
        ));
    }

    let replay = ReplayIo {
        prefix: Bytes::copy_from_slice(&preface),
        inner: tls,
    };

    let mut h2_conn: server::Connection<_, Bytes> = timeout(
        Duration::from_secs(10),
        server::Builder::new()
            .max_concurrent_streams(MAX_CONCURRENT_STREAMS)
            .initial_connection_window_size(INITIAL_CONNECTION_WINDOW_SIZE)
            .initial_window_size(INITIAL_STREAM_WINDOW_SIZE)
            .max_send_buffer_size(MAX_SEND_BUFFER_SIZE)
            .handshake(replay),
    )
    .await
    .map_err(|_| "HTTP/2 SETTINGS handshake timeout".to_owned())?
    .map_err(|e| format!("HTTP/2 SETTINGS handshake failed: {e}"))?;

    let (req, mut respond) = timeout(Duration::from_secs(10), h2_conn.accept())
        .await
        .map_err(|_| "timeout waiting for control-stream HEADERS from edge".to_owned())?
        .ok_or_else(|| "edge closed HTTP/2 connection before opening control-stream".to_owned())?
        .map_err(|e| format!("failed accepting first HTTP/2 stream: {e}"))?;

    let method = req.method().to_string();
    let path = req.uri().to_string();
    let headers: Vec<(String, String)> = req
        .headers()
        .iter()
        .map(|(k, v)| (k.to_string(), String::from_utf8_lossy(v.as_bytes()).into_owned()))
        .collect();

    // Cleanly reset the probe stream without sending any auth credentials and close H2.
    respond.send_reset(h2::Reason::CANCEL);
    h2_conn.graceful_shutdown();
    let _ = timeout(Duration::from_millis(200), h2_conn.accept()).await;

    Ok(EdgeProbeReport {
        dns_source: format!("{:?}", discovery.source),
        srv_count: discovery.srv_records.len(),
        region1_addrs: discovery
            .region1
            .iter()
            .map(|a| a.socket_addr().to_string())
            .collect(),
        region2_addrs: discovery
            .region2
            .iter()
            .map(|a| a.socket_addr().to_string())
            .collect(),
        probed_addr: target.socket_addr().to_string(),
        tcp_connect_ms,
        tls_handshake_ms,
        tls_version,
        cipher_suite,
        alpn_negotiated,
        peer_cert_count,
        preface_matched,
        control_stream_method: method,
        control_stream_path: path,
        control_stream_headers: headers,
        total_ms: t_start.elapsed().as_millis() as u64,
    })
}

/// Configuration for the 4-connection HA tunnel supervisor.
pub struct TunnelConfig {
    pub token: TunnelToken,
    pub ha_connections: usize,
    pub ip_version: EdgeIpVersion,
    pub version: String,
    pub arch: String,
    pub grace_period: Duration,
}

pub fn parse_ha_connections(raw: Option<&str>) -> usize {
    raw.and_then(|s| s.trim().parse::<usize>().ok())
        .map(|n| n.clamp(1, 16))
        .unwrap_or(DEFAULT_HA_CONNECTIONS)
}

impl TunnelConfig {
    pub fn from_token(token: TunnelToken) -> Self {
        Self {
            token,
            ha_connections: parse_ha_connections(std::env::var("ECHO_HA_CONNECTIONS").ok().as_deref()),
            ip_version: EdgeIpVersion::Auto,
            version: "2026.11.2".to_owned(),
            arch: format!(
                "{}_{}",
                std::env::consts::OS,
                match std::env::consts::ARCH {
                    "aarch64" => "arm64",
                    "arm" => "arm",
                    other => other,
                }
            ),
            grace_period: DEFAULT_GRACE_PERIOD,
        }
    }
}

pub struct TunnelMetrics {
    pub ha_connections: Arc<AtomicI64>,
    pub request_errors: Arc<AtomicU64>,
}

impl TunnelMetrics {
    pub fn new(ha_connections: Arc<AtomicI64>, request_errors: Arc<AtomicU64>) -> Self {
        Self {
            ha_connections,
            request_errors,
        }
    }
}

/// Runs the HA Cloudflare Tunnel supervisor until `shutdown` fires.
///
/// Connection `0` registers first; once registered, connections `1..N-1` start
/// staggered by `1s` (`REGISTRATION_STAGGER`).
pub async fn run_supervisor<H: OriginHandler>(
    cfg: TunnelConfig,
    handler: Arc<H>,
    metrics: Option<TunnelMetrics>,
    mut shutdown: watch::Receiver<bool>,
) -> Result<(), String> {
    let discovery = discover_edges(cfg.token.endpoint.as_deref(), cfg.ip_version)
        .await
        .map_err(|e| e.to_string())?;
    eprintln!(
        "tunnel: discovered {} region1 + {} region2 edge IPs via {:?} (ha_connections={})",
        discovery.region1.len(),
        discovery.region2.len(),
        discovery.source,
        cfg.ha_connections
    );
    let pool = Arc::new(Mutex::new(
        EdgePool::from_discovery(&discovery).map_err(|e| e.to_string())?,
    ));
    let config_state = Arc::new(ConfigState::default());
    let conn0_registered = Arc::new(Notify::new());
    let conn0_done = Arc::new(AtomicBool::new(false));
    let mut client_id = [0u8; 16];
    let rng = ring::rand::SystemRandom::new();
    ring::rand::SecureRandom::fill(&rng, &mut client_id)
        .map_err(|_| "failed to generate connector UUID".to_owned())?;

    let ha_gauge = metrics.as_ref().map(|m| Arc::clone(&m.ha_connections));
    let err_counter = metrics.as_ref().map(|m| Arc::clone(&m.request_errors));

    let cfg = Arc::new(cfg);
    let mut handles = Vec::with_capacity(cfg.ha_connections);
    for conn_index in 0..cfg.ha_connections as u8 {
        let cfg = Arc::clone(&cfg);
        let pool = Arc::clone(&pool);
        let handler = Arc::clone(&handler);
        let config_state = Arc::clone(&config_state);
        let conn0_registered = Arc::clone(&conn0_registered);
        let conn0_done = Arc::clone(&conn0_done);
        let ha_gauge = ha_gauge.clone();
        let err_counter = err_counter.clone();
        let mut rx = shutdown.clone();
        handles.push(tokio::spawn(async move {
            if conn_index > 0 {
                if !conn0_done.load(Ordering::Acquire) {
                    tokio::select! {
                        _ = conn0_registered.notified() => {}
                        _ = rx.changed() => return,
                    }
                }
                let stagger = REGISTRATION_STAGGER * (conn_index as u32);
                tokio::select! {
                    _ = sleep(stagger) => {}
                    _ = rx.changed() => return,
                }
            }

            let mut current_addr = pool.lock().await.pick_for_conn(conn_index);
            let mut backoff_ms = 500u64;
            let mut attempts = 0u8;

            while !*rx.borrow() {
                let session_registered = Arc::new(AtomicBool::new(false));
                let session_start = Instant::now();
                let res = run_single_connection(
                    conn_index,
                    &current_addr,
                    client_id,
                    &cfg,
                    &handler,
                    &config_state,
                    attempts,
                    if conn_index == 0 {
                        Some((Arc::clone(&conn0_registered), Arc::clone(&conn0_done)))
                    } else {
                        None
                    },
                    Arc::clone(&session_registered),
                    ha_gauge.clone(),
                    err_counter.clone(),
                    rx.clone(),
                )
                .await;
                let uptime = session_start.elapsed();
                let uptime_secs = uptime.as_secs_f64();
                let was_reg = session_registered.load(Ordering::Acquire);
                let fast_retry = was_reg && uptime >= Duration::from_secs(2);

                match res {
                    Ok(()) => {
                        if *rx.borrow() {
                            break;
                        }
                        if fast_retry {
                            eprintln!(
                                "tunnel: connIndex={conn_index} disconnected from {} after {uptime_secs:.1}s, retrying in 25ms",
                                current_addr.socket_addr()
                            );
                            backoff_ms = 500;
                            attempts = 0;
                            tokio::select! {
                                _ = sleep(Duration::from_millis(25)) => {}
                                _ = rx.changed() => break,
                            }
                        } else {
                            eprintln!(
                                "tunnel: connIndex={conn_index} disconnected from {} after {uptime_secs:.1}s, retrying in {backoff_ms}ms",
                                current_addr.socket_addr()
                            );
                            attempts = attempts.saturating_add(1);
                            tokio::select! {
                                _ = sleep(Duration::from_millis(backoff_ms)) => {}
                                _ = rx.changed() => break,
                            }
                            backoff_ms = (backoff_ms * 2).min(30_000);
                        }
                    }
                    Err(ConnFailure::DuplicateEdge) => {
                        eprintln!(
                            "tunnel: connIndex={conn_index} EDUPCONN on {} after {uptime_secs:.1}s, rotating edge IP",
                            current_addr.socket_addr()
                        );
                        current_addr = pool.lock().await.rotate_dup(conn_index, &current_addr);
                        continue;
                    }
                    Err(ConnFailure::Fatal(msg)) => {
                        let wait_ms = if fast_retry { 25 } else { backoff_ms };
                        eprintln!(
                            "tunnel: connIndex={conn_index} fatal error on {} after {uptime_secs:.1}s: {msg} (retrying in {wait_ms}ms)",
                            current_addr.socket_addr()
                        );
                        current_addr = pool.lock().await.rotate_dup(conn_index, &current_addr);
                        if fast_retry {
                            backoff_ms = 500;
                            attempts = 0;
                            tokio::select! {
                                _ = sleep(Duration::from_millis(25)) => {}
                                _ = rx.changed() => break,
                            }
                        } else {
                            attempts = attempts.saturating_add(1);
                            tokio::select! {
                                _ = sleep(Duration::from_millis(backoff_ms)) => {}
                                _ = rx.changed() => break,
                            }
                            backoff_ms = (backoff_ms * 2).min(30_000);
                        }
                    }
                    Err(ConnFailure::Retryable(msg)) => {
                        let wait_ms = if fast_retry { 25 } else { backoff_ms };
                        eprintln!(
                            "tunnel: connIndex={conn_index} disconnected from {} after {uptime_secs:.1}s ({msg}), retrying in {wait_ms}ms",
                            current_addr.socket_addr()
                        );
                        current_addr = pool.lock().await.rotate_dup(conn_index, &current_addr);
                        if fast_retry {
                            backoff_ms = 500;
                            attempts = 0;
                            tokio::select! {
                                _ = sleep(Duration::from_millis(25)) => {}
                                _ = rx.changed() => break,
                            }
                        } else {
                            attempts = attempts.saturating_add(1);
                            tokio::select! {
                                _ = sleep(Duration::from_millis(backoff_ms)) => {}
                                _ = rx.changed() => break,
                            }
                            backoff_ms = (backoff_ms * 2).min(30_000);
                        }
                    }
                }
            }
        }));
    }

    let _ = shutdown.changed().await;
    for h in handles {
        let _ = h.await;
    }
    eprintln!("tunnel: all HA connections shut down cleanly");
    Ok(())
}

enum ConnFailure {
    DuplicateEdge,
    Retryable(String),
    Fatal(String),
}

#[allow(clippy::too_many_arguments)]
async fn run_single_connection<H: OriginHandler>(
    conn_index: u8,
    edge: &EdgeAddr,
    client_id: [u8; 16],
    cfg: &TunnelConfig,
    handler: &Arc<H>,
    config_state: &Arc<ConfigState>,
    num_previous_attempts: u8,
    conn0_signal: Option<(Arc<Notify>, Arc<AtomicBool>)>,
    session_registered: Arc<AtomicBool>,
    ha_gauge: Option<Arc<AtomicI64>>,
    err_counter: Option<Arc<AtomicU64>>,
    mut shutdown: watch::Receiver<bool>,
) -> Result<(), ConnFailure> {
    let tls_cfg = build_tunnel_tls_config().map_err(ConnFailure::Fatal)?;
    let connector = TlsConnector::from(tls_cfg);

    let tcp = timeout(TCP_DIAL_TIMEOUT, TcpStream::connect(edge.socket_addr()))
        .await
        .map_err(|_| ConnFailure::Retryable("tcp connect timeout".to_owned()))?
        .map_err(|e| ConnFailure::Retryable(format!("tcp connect: {e}")))?;
    let _ = tcp.set_nodelay(true);
    let local_ip = tcp.local_addr().ok().map(|a| a.ip());

    let tls = timeout(
        TCP_DIAL_TIMEOUT,
        connector.connect(tunnel_server_name(), tcp),
    )
    .await
    .map_err(|_| ConnFailure::Retryable("tls handshake timeout".to_owned()))?
    .map_err(|e| ConnFailure::Retryable(format!("tls handshake: {e}")))?;

    let mut h2_conn: server::Connection<_, Bytes> = timeout(
        TCP_DIAL_TIMEOUT,
        server::Builder::new()
            .max_concurrent_streams(MAX_CONCURRENT_STREAMS)
            .initial_connection_window_size(INITIAL_CONNECTION_WINDOW_SIZE)
            .initial_window_size(INITIAL_STREAM_WINDOW_SIZE)
            .max_send_buffer_size(MAX_SEND_BUFFER_SIZE)
            .handshake(tls),
    )
    .await
    .map_err(|_| ConnFailure::Retryable("h2 handshake timeout".to_owned()))?
    .map_err(|e| ConnFailure::Retryable(format!("h2 handshake: {e}")))?;

    let (ctrl_err_tx, mut ctrl_err_rx) = tokio::sync::oneshot::channel::<Result<(), ConnFailure>>();
    let mut ctrl_err_tx = Some(ctrl_err_tx);

    loop {
        tokio::select! {
            _ = shutdown.changed() => {
                h2_conn.graceful_shutdown();
                break;
            }
            res = &mut ctrl_err_rx => {
                h2_conn.graceful_shutdown();
                if let Ok(Err(e)) = res {
                    return Err(e);
                }
                break;
            }
            next = h2_conn.accept() => {
                let Some(stream) = next else {
                    break;
                };
                let (req, respond) = match stream {
                    Ok(pair) => pair,
                    Err(e) => return Err(ConnFailure::Retryable(format!("h2 accept: {e}"))),
                };
                let stype = determine_stream_type(req.headers());
                match stype {
                    StreamType::ControlStream => {
                        let Some(tx) = ctrl_err_tx.take() else {
                            let mut respond = respond;
                            respond.send_reset(h2::Reason::REFUSED_STREAM);
                            continue;
                        };
                        let token = cfg.token.clone();
                        let version = cfg.version.clone();
                        let arch = cfg.arch.clone();
                        let grace = cfg.grace_period;
                        let s_rx = shutdown.clone();
                        let sig = conn0_signal.clone();
                        let sess_reg = Arc::clone(&session_registered);
                        let edge_addr = edge.clone();
                        let gauge = ha_gauge.clone();
                        tokio::spawn(async move {
                            let res = drive_control_stream(
                                req,
                                respond,
                                token,
                                conn_index,
                                edge_addr,
                                client_id,
                                version,
                                arch,
                                local_ip,
                                num_previous_attempts,
                                grace,
                                s_rx,
                                sig,
                                sess_reg,
                                gauge,
                            ).await;
                            let _ = tx.send(res);
                        });
                    }
                    StreamType::Configuration => {
                        let cs = Arc::clone(config_state);
                        tokio::spawn(async move {
                            handle_configuration_stream(req, respond, cs).await;
                        });
                    }
                    StreamType::Http => {
                        let path = req.uri().path();
                        if let Some(fast) = handler.try_handle_inline(req.method(), path, req.headers()) {
                            let mut respond = respond;
                            let resp = fast.into_http_response();
                            if fast.body.is_empty() {
                                let _ = respond.send_response(resp, true);
                            } else if let Ok(mut send) = respond.send_response(resp, false) {
                                let body_len = fast.body.len();
                                if body_len <= INLINE_MAX_BODY_BYTES {
                                    send.reserve_capacity(body_len);
                                    if send.capacity() >= body_len {
                                        let _ = send.send_data(fast.body, true);
                                    } else {
                                        tokio::spawn(send_body_with_flow_control(send, fast.body));
                                    }
                                } else {
                                    tokio::spawn(send_body_with_flow_control(send, fast.body));
                                }
                            }
                            drop(req);
                        } else {
                            let h = Arc::clone(handler);
                            let ec = err_counter.clone();
                            tokio::spawn(async move {
                                handle_http_stream(req, respond, h, false, ec).await;
                            });
                        }
                    }
                    StreamType::Websocket => {
                        let h = Arc::clone(handler);
                        let ec = err_counter.clone();
                        tokio::spawn(async move {
                            handle_http_stream(req, respond, h, true, ec).await;
                        });
                    }
                    StreamType::Tcp => {
                        let mut resp = Response::new(());
                        *resp.status_mut() = StatusCode::BAD_GATEWAY;
                        resp.headers_mut().insert(
                            HeaderName::from_static(HDR_RESPONSE_META),
                            HeaderValue::from_static(META_CLOUDFLARED),
                        );
                        let mut respond = respond;
                        let _ = respond.send_response(resp, true);
                    }
                }
            }
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn drive_control_stream(
    req: Request<RecvStream>,
    mut respond: SendResponse<Bytes>,
    token: TunnelToken,
    conn_index: u8,
    edge: EdgeAddr,
    client_id: [u8; 16],
    version: String,
    arch: String,
    origin_local_ip: Option<IpAddr>,
    num_previous_attempts: u8,
    grace_period: Duration,
    mut shutdown: watch::Receiver<bool>,
    conn0_signal: Option<(Arc<Notify>, Arc<AtomicBool>)>,
    session_registered: Arc<AtomicBool>,
    ha_gauge: Option<Arc<AtomicI64>>,
) -> Result<(), ConnFailure> {
    let (_, mut recv) = req.into_parts();
    let resp = Response::builder()
        .status(StatusCode::OK)
        .body(())
        .expect("static 200");
    let mut send = respond
        .send_response(resp, false)
        .map_err(|e| ConnFailure::Retryable(format!("control stream response: {e}")))?;

    // 1. Send Bootstrap { questionId: 0 }
    send_capnp_frame(&mut send, capnp::encode_bootstrap(0))
        .await
        .map_err(ConnFailure::Retryable)?;

    // 2. Pipeline Call(registerConnection) targeting promised bootstrap answer 0.
    let reg_bytes = capnp::encode_register_connection(&RegisterConnectionRequest {
        question_id: 1,
        target: CallTarget::PromisedAnswer { question_id: 0 },
        account_tag: &token.account_tag,
        tunnel_secret: &token.tunnel_secret,
        tunnel_id: token.tunnel_id,
        conn_index,
        client_id,
        features: &[],
        version: &version,
        arch: &arch,
        origin_local_ip,
        replace_existing: false,
        compression_quality: 0,
        num_previous_attempts,
    });
    send_capnp_frame(&mut send, reg_bytes)
        .await
        .map_err(ConnFailure::Retryable)?;

    let mut rx_buf = BytesMut::with_capacity(1024);
    let mut bootstrap_cap: Option<u32> = None;
    let mut details: Option<ConnectionDetails> = None;

    let reg_deadline = tokio::time::Instant::now() + RPC_TIMEOUT;
    while bootstrap_cap.is_none() || details.is_none() {
        let frame = timeout(
            reg_deadline.saturating_duration_since(tokio::time::Instant::now()),
            read_next_capnp_frame(&mut recv, &mut rx_buf),
        )
        .await
        .map_err(|_| ConnFailure::Retryable("registerConnection RPC timeout".to_owned()))?
        .map_err(ConnFailure::Retryable)?;

        let msg = capnp::decode_rpc_message(&frame)
            .map_err(|e| ConnFailure::Retryable(format!("capnp decode: {e}")))?;
        match msg {
            RpcMessage::Return { answer_id: 0, .. } => {
                let cap_id = capnp::decode_bootstrap_export_id(&frame)
                    .map_err(|e| ConnFailure::Retryable(format!("bootstrap decode: {e}")))?;
                bootstrap_cap = Some(cap_id);
                send_capnp_frame(&mut send, capnp::encode_finish(0, false))
                    .await
                    .map_err(ConnFailure::Retryable)?;
            }
            RpcMessage::Return { answer_id: 1, .. } => {
                let res = capnp::decode_register_connection_return(&frame)
                    .map_err(|e| ConnFailure::Retryable(format!("register decode: {e}")))?;
                send_capnp_frame(&mut send, capnp::encode_finish(1, false))
                    .await
                    .map_err(ConnFailure::Retryable)?;
                match res {
                    Ok(ConnectionResponse::Details(d)) => details = Some(d),
                    Ok(ConnectionResponse::Error(err)) => {
                        if err.cause == DUPLICATE_CONNECTION_ERROR {
                            return Err(ConnFailure::DuplicateEdge);
                        }
                        if err.should_retry {
                            return Err(ConnFailure::Retryable(err.cause));
                        }
                        return Err(ConnFailure::Fatal(err.cause));
                    }
                    Err(exc) => return Err(ConnFailure::Retryable(exc.reason)),
                }
            }
            RpcMessage::Abort(exc) => return Err(ConnFailure::Retryable(exc.reason)),
            _ => {}
        }
    }

    let det = details.unwrap();
    session_registered.store(true, Ordering::Release);
    eprintln!(
        "tunnel: registered connIndex={conn_index} colo={} edge={} remote_managed={}",
        det.location_name,
        edge.socket_addr(),
        det.tunnel_is_remotely_managed
    );
    if let Some(ref g) = ha_gauge {
        g.fetch_add(1, Ordering::Relaxed);
    }
    if let Some((n, b)) = conn0_signal {
        b.store(true, Ordering::Release);
        n.notify_waiters();
    }
    let target = bootstrap_cap
        .map(CallTarget::ImportedCap)
        .unwrap_or(CallTarget::PromisedAnswer { question_id: 0 });

    // Wait for graceful shutdown or edge closing the control stream.
    tokio::select! {
        _ = shutdown.changed() => {
            let unreg = capnp::encode_unregister_connection(2, &target);
            let _ = send_capnp_frame(&mut send, unreg).await;
            let _ = timeout(grace_period, async {
                loop {
                    let Ok(frame) = read_next_capnp_frame(&mut recv, &mut rx_buf).await else {
                        break;
                    };
                    if let Ok(RpcMessage::Return { answer_id: 2, payload: RpcReturnPayload::Results { .. } | RpcReturnPayload::Exception(_) | RpcReturnPayload::Canceled, .. }) = capnp::decode_rpc_message(&frame) {
                        let _ = send_capnp_frame(&mut send, capnp::encode_finish(2, false)).await;
                        break;
                    }
                }
            }).await;
            let _ = send.send_data(Bytes::new(), true);
            eprintln!("tunnel: unregistered connIndex={conn_index} colo={}", det.location_name);
        }
        _ = read_next_capnp_frame(&mut recv, &mut rx_buf) => {}
    }

    if let Some(ref g) = ha_gauge {
        g.fetch_sub(1, Ordering::Relaxed);
    }

    Ok(())
}

async fn send_capnp_frame(send: &mut SendStream<Bytes>, frame: Vec<u8>) -> Result<(), String> {
    let bytes = Bytes::from(frame);
    send.reserve_capacity(bytes.len());
    send.send_data(bytes, false)
        .map_err(|e| format!("h2 control send: {e}"))
}

async fn read_next_capnp_frame(
    recv: &mut RecvStream,
    buf: &mut BytesMut,
) -> Result<Bytes, String> {
    loop {
        if let Some(len) =
            capnp::peek_framed_message_len(buf).map_err(|e| format!("capnp frame len: {e}"))?
        {
            return Ok(buf.split_to(len).freeze());
        }
        match recv.data().await {
            Some(Ok(chunk)) => {
                let len = chunk.len();
                buf.extend_from_slice(&chunk);
                let _ = recv.flow_control().release_capacity(len);
            }
            Some(Err(e)) => return Err(format!("h2 control recv: {e}")),
            None => return Err("control stream EOF".to_owned()),
        }
    }
}

async fn handle_configuration_stream(
    req: Request<RecvStream>,
    mut respond: SendResponse<Bytes>,
    config_state: Arc<ConfigState>,
) {
    let mut body = req.into_body();
    let mut raw = BytesMut::new();
    while let Some(Ok(chunk)) = body.data().await {
        let len = chunk.len();
        raw.extend_from_slice(&chunk);
        let _ = body.flow_control().release_capacity(len);
    }

    let ack_json = match serde_json::from_slice::<ConfigurationUpdateBody>(&raw) {
        Ok(update) => {
            let applied = config_state.apply(update.version, update.config).await;
            eprintln!("tunnel: update-configuration applied version={applied}");
            serde_json::to_vec(&UpdateConfigurationAck {
                last_applied_version: applied,
                err: None,
            })
            .unwrap_or_default()
        }
        Err(e) => {
            let err_msg = e.to_string();
            serde_json::to_vec(&UpdateConfigurationAck {
                last_applied_version: config_state.last_version(),
                err: Some(&err_msg),
            })
            .unwrap_or_default()
        }
    };

    let resp = Response::builder()
        .status(StatusCode::OK)
        .body(())
        .expect("static 200");
    if let Ok(mut send) = respond.send_response(resp, false) {
        let _ = send.send_data(Bytes::from(ack_json), true);
    }
}

async fn send_body_with_flow_control(mut send: SendStream<Bytes>, mut body: Bytes) {
    while !body.is_empty() {
        send.reserve_capacity(body.len());
        let cap = std::future::poll_fn(|cx| send.poll_capacity(cx)).await;
        match cap {
            Some(Ok(n)) if n > 0 => {
                let take = n.min(body.len());
                let chunk = body.split_to(take);
                if send.send_data(chunk, body.is_empty()).is_err() {
                    return;
                }
            }
            _ => return,
        }
    }
}

async fn handle_http_stream<H: OriginHandler>(
    req: Request<RecvStream>,
    mut respond: SendResponse<Bytes>,
    handler: Arc<H>,
    is_websocket: bool,
    err_counter: Option<Arc<AtomicU64>>,
) {
    let (parts, body) = req.into_parts();
    let method = parts.method;
    let authority = parts
        .uri
        .authority()
        .map(|a| a.as_str().to_owned())
        .or_else(|| {
            parts
                .headers
                .get(http::header::HOST)
                .and_then(|v| v.to_str().ok())
                .map(str::to_owned)
        })
        .unwrap_or_default();
    let scheme = parts.uri.scheme_str().unwrap_or("http").to_owned();
    let path_and_query = parts
        .uri
        .path_and_query()
        .map(|pq| pq.as_str().to_owned())
        .unwrap_or_else(|| "/".to_owned());

    let mut filtered = HeaderMap::with_capacity(8);
    for (name, val) in &parts.headers {
        let ns = name.as_str();
        if ns.eq_ignore_ascii_case(HDR_PROXY_UPGRADE) || drop_unused_origin_header(ns) {
            continue;
        }
        filtered.append(name.clone(), val.clone());
    }
    if is_websocket {
        filtered.insert(http::header::CONNECTION, HeaderValue::from_static("Upgrade"));
        filtered.insert(http::header::UPGRADE, HeaderValue::from_static("websocket"));
        filtered.insert(
            HeaderName::from_static("sec-websocket-version"),
            HeaderValue::from_static("13"),
        );
    }

    let origin_req = OriginRequest {
        method: method.clone(),
        path_and_query,
        authority,
        scheme,
        remote_addr: TRUSTED_TUNNEL_REMOTE_ADDR,
        headers: filtered,
        body,
        is_websocket,
    };

    match handler.handle_http(origin_req).await {
        Ok(origin_resp) => {
            let (edge_status, h2_headers) =
                build_edge_response_headers(origin_resp.status, &origin_resp.headers);
            let mut resp = Response::new(());
            *resp.status_mut() = edge_status;
            *resp.headers_mut() = h2_headers;

            let no_body = response_has_no_body(&method, edge_status) || origin_resp.body.is_empty();
            if let Ok(mut send) = respond.send_response(resp, no_body) {
                if !no_body {
                    let _ = send.send_data(origin_resp.body, true);
                }
            }
        }
        Err(err) => {
            if let Some(ref ec) = err_counter {
                ec.fetch_add(1, Ordering::Relaxed);
            }
            let mut resp = Response::new(());
            *resp.status_mut() = StatusCode::BAD_GATEWAY;
            resp.headers_mut().insert(
                HeaderName::from_static(HDR_RESPONSE_META),
                HeaderValue::from_static(if err.flow_rate_limited {
                    META_CLOUDFLARED_RATE_LIMITED
                } else {
                    META_CLOUDFLARED
                }),
            );
            let _ = respond.send_response(resp, true);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_type_priority_matches_cloudflared() {
        let mut h = HeaderMap::new();
        assert_eq!(determine_stream_type(&h), StreamType::Http);

        h.insert(HDR_PROXY_UPGRADE, HeaderValue::from_static("control-stream"));
        assert_eq!(determine_stream_type(&h), StreamType::ControlStream);

        h.insert(HDR_PROXY_SRC, HeaderValue::from_static("10.0.0.1:443"));
        assert_eq!(determine_stream_type(&h), StreamType::Tcp);

        h.insert(HDR_PROXY_UPGRADE, HeaderValue::from_static("websocket"));
        assert_eq!(determine_stream_type(&h), StreamType::Websocket);

        h.insert(HDR_PROXY_UPGRADE, HeaderValue::from_static("update-configuration"));
        assert_eq!(determine_stream_type(&h), StreamType::Configuration);
    }

    #[test]
    fn header_serializer_uses_unpadded_base64_and_preencoded_names() {
        let serialized = serialize_response_headers([
            ("Content-Type", b"text/plain; charset=utf-8".as_slice()),
            ("Content-Length", b"3".as_slice()),
            ("Cache-Control", b"no-store".as_slice()),
            ("X-Custom", b"val!".as_slice()),
        ]);
        assert!(!serialized.contains('='), "must not contain base64 padding: {serialized}");
        let parts: Vec<&str> = serialized.split(';').collect();
        assert_eq!(parts.len(), 4);
        assert!(parts[0].starts_with("Q29udGVudC1UeXBl:"));
        assert!(parts[1].starts_with("Q29udGVudC1MZW5ndGg:"));
        assert!(parts[2].starts_with("Q2FjaGUtQ29udHJvbA:"));
        // Verify full round-trip decoding.
        for pair in parts {
            let (k, v) = pair.split_once(':').unwrap();
            let _ = STANDARD_NO_PAD.decode(k).unwrap();
            let _ = STANDARD_NO_PAD.decode(v).unwrap();
        }
    }

    #[test]
    fn edge_response_duplicates_content_length_and_rewrites_101() {
        let (status, h2) = build_edge_response_headers(
            StatusCode::SWITCHING_PROTOCOLS,
            &[
                ("Content-Length".to_owned(), b"0".to_vec()),
                ("Sec-WebSocket-Accept".to_owned(), b"abc".to_vec()),
                ("Connection".to_owned(), b"Upgrade".to_vec()),
                ("Upgrade".to_owned(), b"websocket".to_vec()),
                (HDR_INT_TRACING.to_owned(), b"trace1".to_vec()),
                ("Cf-Proxy-Secret".to_owned(), b"drop".to_vec()),
            ],
        );
        assert_eq!(status, StatusCode::OK);
        assert_eq!(h2.get(HDR_RESPONSE_META).unwrap(), META_ORIGIN);
        assert_eq!(h2.get(http::header::CONTENT_LENGTH).unwrap(), "0");
        assert_eq!(h2.get(HDR_INT_TRACING).unwrap(), "trace1");
        assert!(h2.get(http::header::DATE).is_none());
        assert!(h2.get(http::header::CONTENT_TYPE).is_none());

        let packed = h2.get(HDR_RESPONSE_USER_HEADERS).unwrap().to_str().unwrap();
        let decoded: Vec<(String, String)> = packed
            .split(';')
            .map(|p| {
                let (k, v) = p.split_once(':').unwrap();
                (
                    String::from_utf8(STANDARD_NO_PAD.decode(k).unwrap()).unwrap(),
                    String::from_utf8(STANDARD_NO_PAD.decode(v).unwrap()).unwrap(),
                )
            })
            .collect();
        assert!(decoded.iter().any(|(k, v)| k == "Content-Length" && v == "0"));
        assert!(decoded.iter().any(|(k, _)| k == "Sec-WebSocket-Accept"));
        assert!(decoded.iter().any(|(k, _)| k == "Connection"));
        assert!(decoded.iter().any(|(k, _)| k == "Upgrade"));
        assert!(!decoded.iter().any(|(k, _)| k == HDR_INT_TRACING));
        assert!(!decoded.iter().any(|(k, _)| k == "Cf-Proxy-Secret"));
    }

    #[test]
    fn header_filter_matches_performance_patch() {
        assert!(drop_unused_origin_header("Cf-Ray"));
        assert!(drop_unused_origin_header("sec-fetch-mode"));
        assert!(drop_unused_origin_header("Cookie"));
        assert!(drop_unused_origin_header("X-Forwarded-For"));
        assert!(!drop_unused_origin_header("User-Agent"));
        assert!(!drop_unused_origin_header("Cf-Connecting-Ip"));
        assert!(!drop_unused_origin_header("Accept-Encoding"));
        assert!(!drop_unused_origin_header("Authorization"));
        assert!(!drop_unused_origin_header("Origin"));
        assert!(!drop_unused_origin_header("X-Custom-Header"));
    }

    #[test]
    fn parse_ha_connections_defaults_and_clamps() {
        assert_eq!(parse_ha_connections(None), DEFAULT_HA_CONNECTIONS);
        assert_eq!(parse_ha_connections(Some("")), DEFAULT_HA_CONNECTIONS);
        assert_eq!(parse_ha_connections(Some("abc")), DEFAULT_HA_CONNECTIONS);
        assert_eq!(parse_ha_connections(Some("0")), 1);
        assert_eq!(parse_ha_connections(Some("1")), 1);
        assert_eq!(parse_ha_connections(Some("8")), 8);
        assert_eq!(parse_ha_connections(Some("99")), 16);
    }

    #[test]
    fn preencoded_table_matches_raw_base64() {
        for name in [
            "Content-Type",
            "Content-Length",
            "Cache-Control",
            "X-Content-Type-Options",
            "Content-Encoding",
            "Vary",
            "Etag",
            "Expires",
            "Last-Modified",
        ] {
            assert_eq!(
                preencoded_header_name(name).unwrap(),
                STANDARD_NO_PAD.encode(name.as_bytes()),
                "mismatch for {name}"
            );
        }
    }
}
