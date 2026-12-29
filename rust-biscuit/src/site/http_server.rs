//! Lightweight HTTP/1.1 keep-alive server for direct LAN HTTP (`:8081`),
//! optional direct LAN HTTPS (`:8443`), and local Prometheus metrics (`127.0.0.1:20241/metrics`).
//!
//! Enforces `SITE_CONTRACT.md` §6.1 timeouts:
//! - ReadHeaderTimeout: 3s
//! - ReadTimeout: 6s
//! - WriteTimeout: 15s
//! - IdleTimeout: 25s
//! - MaxHeaderBytes: 16384
//! - Omits the `Date` response header.

use std::fs;
use std::io;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use bytes::Bytes;
use http::{HeaderMap, HeaderName, HeaderValue, Method};
use rustls::ServerConfig;
use rustls_pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs1KeyDer, PrivatePkcs8KeyDer, PrivateSec1KeyDer};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::watch;
use tokio::time::timeout;
use tokio_rustls::TlsAcceptor;

use crate::cf_tunnel::tls::parse_pem_certs;
use crate::site::metrics::PrometheusMetrics;
use crate::site::{EchoSite, SiteRequest, SiteResponse};

const READ_HEADER_TIMEOUT: Duration = Duration::from_secs(3);
const READ_TIMEOUT: Duration = Duration::from_secs(6);
const WRITE_TIMEOUT: Duration = Duration::from_secs(15);
const IDLE_TIMEOUT: Duration = Duration::from_secs(25);
const MAX_HEADER_BYTES: usize = 16 * 1024;
const MAX_BODY_BYTES: usize = 1 << 20;

pub async fn serve_http(
    addr: String,
    site: Arc<EchoSite>,
    mut shutdown: watch::Receiver<bool>,
) -> io::Result<()> {
    let listener = TcpListener::bind(&addr).await?;
    eprintln!("http: listening on http://{addr}");
    loop {
        tokio::select! {
            _ = shutdown.changed() => break,
            res = listener.accept() => {
                let (stream, peer) = match res {
                    Ok(v) => v,
                    Err(_) => continue,
                };
                let _ = stream.set_nodelay(true);
                let site = Arc::clone(&site);
                let peer_str = peer.to_string();
                let rx = shutdown.clone();
                tokio::spawn(async move {
                    site.telemetry.note_connection_open().await;
                    let _ = handle_conn(stream, peer_str, site.clone(), rx).await;
                    site.telemetry.note_connection_close();
                });
            }
        }
    }
    Ok(())
}

pub async fn serve_https(
    addr: String,
    cert_path: String,
    key_path: String,
    site: Arc<EchoSite>,
    mut shutdown: watch::Receiver<bool>,
) -> Result<(), String> {
    let tls_cfg = load_server_tls_config(Path::new(&cert_path), Path::new(&key_path))?;
    let acceptor = TlsAcceptor::from(tls_cfg);
    let listener = TcpListener::bind(&addr)
        .await
        .map_err(|e| format!("https bind {addr}: {e}"))?;
    eprintln!("https: listening on https://{addr}");
    loop {
        tokio::select! {
            _ = shutdown.changed() => break,
            res = listener.accept() => {
                let (tcp, peer) = match res {
                    Ok(v) => v,
                    Err(_) => continue,
                };
                let _ = tcp.set_nodelay(true);
                let acceptor = acceptor.clone();
                let site = Arc::clone(&site);
                let peer_str = peer.to_string();
                let rx = shutdown.clone();
                tokio::spawn(async move {
                    if let Ok(Ok(tls)) = timeout(READ_HEADER_TIMEOUT, acceptor.accept(tcp)).await {
                        site.telemetry.note_connection_open().await;
                        let _ = handle_conn(tls, peer_str, site.clone(), rx).await;
                        site.telemetry.note_connection_close();
                    }
                });
            }
        }
    }
    Ok(())
}

pub async fn serve_metrics(
    addr: String,
    prom: Arc<PrometheusMetrics>,
    mut shutdown: watch::Receiver<bool>,
) -> io::Result<()> {
    let listener = TcpListener::bind(&addr).await?;
    eprintln!("metrics: listening on http://{addr}/metrics");
    loop {
        tokio::select! {
            _ = shutdown.changed() => break,
            res = listener.accept() => {
                let (mut stream, _) = match res {
                    Ok(v) => v,
                    Err(_) => continue,
                };
                let _ = stream.set_nodelay(true);
                let prom = Arc::clone(&prom);
                tokio::spawn(async move {
                    let mut buf = [0u8; 1024];
                    let Ok(Ok(n)) = timeout(READ_HEADER_TIMEOUT, stream.read(&mut buf)).await else {
                        return;
                    };
                    if n == 0 {
                        return;
                    }
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let first_line = req.lines().next().unwrap_or("");
                    let body = if first_line.contains(" /metrics") {
                        prom.render()
                    } else {
                        let resp = "HTTP/1.1 404 Not Found\r\nContent-Type: text/plain\r\nContent-Length: 10\r\nConnection: close\r\n\r\nnot found\n";
                        let _ = stream.write_all(resp.as_bytes()).await;
                        return;
                    };
                    let head = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = stream.write_all(head.as_bytes()).await;
                    let _ = stream.write_all(body.as_bytes()).await;
                });
            }
        }
    }
    Ok(())
}

async fn handle_conn<S: AsyncRead + AsyncWrite + Unpin>(
    mut stream: S,
    peer_addr: String,
    site: Arc<EchoSite>,
    mut shutdown: watch::Receiver<bool>,
) -> io::Result<()> {
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];

    loop {
        // Read until end of headers (`\r\n\r\n`) or idle timeout.
        let header_end = loop {
            if let Some(pos) = find_double_crlf(&buf) {
                break pos;
            }
            if buf.len() > MAX_HEADER_BYTES {
                return Ok(());
            }
            let wait = if buf.is_empty() { IDLE_TIMEOUT } else { READ_HEADER_TIMEOUT };
            tokio::select! {
                _ = shutdown.changed() => return Ok(()),
                res = timeout(wait, stream.read(&mut tmp)) => {
                    match res {
                        Ok(Ok(0)) | Err(_) | Ok(Err(_)) => return Ok(()),
                        Ok(Ok(n)) => buf.extend_from_slice(&tmp[..n]),
                    }
                }
            }
        };

        let header_bytes = buf[..header_end].to_vec();
        buf.drain(..header_end + 4);

        let Ok((method, target, headers, content_length, wants_close)) = parse_http_head(&header_bytes) else {
            let _ = stream.write_all(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").await;
            return Ok(());
        };
        if content_length > MAX_BODY_BYTES {
            let _ = stream.write_all(b"HTTP/1.1 413 Payload Too Large\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").await;
            return Ok(());
        }

        while buf.len() < content_length {
            match timeout(READ_TIMEOUT, stream.read(&mut tmp)).await {
                Ok(Ok(0)) | Err(_) | Ok(Err(_)) => return Ok(()),
                Ok(Ok(n)) => buf.extend_from_slice(&tmp[..n]),
            }
        }
        let body = if content_length > 0 {
            let b = Bytes::copy_from_slice(&buf[..content_length]);
            buf.drain(..content_length);
            b
        } else {
            Bytes::new()
        };

        let is_head = method == Method::HEAD;
        let resp = site
            .handle_request(SiteRequest {
                method,
                path_and_query: target,
                remote_addr: peer_addr.clone(),
                headers,
                body,
            })
            .await;

        timeout(WRITE_TIMEOUT, write_http_response(&mut stream, resp, is_head, wants_close))
            .await
            .map_err(|_| io::Error::new(io::ErrorKind::TimedOut, "write timeout"))??;

        if wants_close {
            return Ok(());
        }
    }
}

fn find_double_crlf(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn parse_http_head(raw: &[u8]) -> Result<(Method, String, HeaderMap, usize, bool), ()> {
    let text = std::str::from_utf8(raw).map_err(|_| ())?;
    let mut lines = text.split("\r\n");
    let req_line = lines.next().ok_or(())?;
    let mut parts = req_line.split_whitespace();
    let method_str = parts.next().ok_or(())?;
    let target = parts.next().ok_or(())?;
    let version = parts.next().ok_or(())?;
    if version != "HTTP/1.1" && version != "HTTP/1.0" {
        return Err(());
    }
    let method = Method::from_bytes(method_str.as_bytes()).map_err(|_| ())?;

    let mut headers = HeaderMap::new();
    let mut content_length = 0usize;
    let mut wants_close = version == "HTTP/1.0";
    let mut header_count = 0usize;

    for line in lines {
        if line.is_empty() {
            continue;
        }
        header_count += 1;
        if header_count > 64 {
            return Err(());
        }
        let (name_s, val_s) = line.split_once(':').ok_or(())?;
        let name = HeaderName::from_bytes(name_s.trim().as_bytes()).map_err(|_| ())?;
        let val_trimmed = val_s.trim();
        let val = HeaderValue::from_str(val_trimmed).map_err(|_| ())?;
        if name == http::header::CONTENT_LENGTH {
            content_length = val_trimmed.parse::<usize>().map_err(|_| ())?;
        } else if name == http::header::CONNECTION {
            if val_trimmed.eq_ignore_ascii_case("close") {
                wants_close = true;
            } else if val_trimmed.eq_ignore_ascii_case("keep-alive") {
                wants_close = false;
            }
        }
        headers.append(name, val);
    }

    Ok((method, target.to_owned(), headers, content_length, wants_close))
}

async fn write_http_response<W: AsyncWrite + Unpin>(
    w: &mut W,
    resp: SiteResponse,
    is_head: bool,
    wants_close: bool,
) -> io::Result<()> {
    let reason = resp.status.canonical_reason().unwrap_or("OK");
    let mut out = Vec::with_capacity(256 + if is_head { 0 } else { resp.body.len() });
    out.extend_from_slice(format!("HTTP/1.1 {} {reason}\r\n", resp.status.as_u16()).as_bytes());
    for (k, v) in &resp.headers {
        // Explicit contract: omit `Date` header.
        if k.eq_ignore_ascii_case("date") {
            continue;
        }
        out.extend_from_slice(k.as_bytes());
        out.extend_from_slice(b": ");
        out.extend_from_slice(v);
        out.extend_from_slice(b"\r\n");
    }
    if wants_close {
        out.extend_from_slice(b"Connection: close\r\n");
    }
    out.extend_from_slice(b"\r\n");
    let code = resp.status.as_u16();
    if !is_head && code != 204 && code != 304 && !(100..200).contains(&code) && !resp.body.is_empty() {
        out.extend_from_slice(&resp.body);
    }
    w.write_all(&out).await?;
    w.flush().await
}

fn load_server_tls_config(cert_path: &Path, key_path: &Path) -> Result<Arc<ServerConfig>, String> {
    let cert_pem = fs::read_to_string(cert_path)
        .map_err(|e| format!("read TLS cert {}: {e}", cert_path.display()))?;
    let key_pem = fs::read_to_string(key_path)
        .map_err(|e| format!("read TLS key {}: {e}", key_path.display()))?;
    let certs: Vec<CertificateDer<'static>> = parse_pem_certs(&cert_pem)?;
    if certs.is_empty() {
        return Err(format!("no certificates found in {}", cert_path.display()));
    }
    let key = parse_first_private_key(&key_pem)?;

    #[allow(deprecated)]
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let cfg = ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| e.to_string())?
        .with_no_client_auth()
        .with_single_cert(certs, key)
        .map_err(|e| format!("invalid server TLS cert/key: {e}"))?;
    Ok(Arc::new(cfg))
}

fn parse_first_private_key(pem: &str) -> Result<PrivateKeyDer<'static>, String> {
    for (begin, end, kind) in [
        ("-----BEGIN PRIVATE KEY-----", "-----END PRIVATE KEY-----", 0u8),
        ("-----BEGIN EC PRIVATE KEY-----", "-----END EC PRIVATE KEY-----", 1u8),
        ("-----BEGIN RSA PRIVATE KEY-----", "-----END RSA PRIVATE KEY-----", 2u8),
    ] {
        if let Some(s) = pem.find(begin) {
            let after = &pem[s + begin.len()..];
            let e = after.find(end).ok_or_else(|| "unterminated private key PEM".to_owned())?;
            let b64: String = after[..e]
                .bytes()
                .filter(|b| !b.is_ascii_whitespace())
                .map(|b| b as char)
                .collect();
            let der = STANDARD
                .decode(b64.as_bytes())
                .map_err(|err| format!("invalid key base64: {err}"))?;
            return Ok(match kind {
                0 => PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(der)),
                1 => PrivateKeyDer::Sec1(PrivateSec1KeyDer::from(der)),
                _ => PrivateKeyDer::Pkcs1(PrivatePkcs1KeyDer::from(der)),
            });
        }
    }
    Err("no supported PEM private key block found".to_owned())
}
