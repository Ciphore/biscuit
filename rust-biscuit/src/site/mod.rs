//! Complete drop-in Echo site router implementing `SITE_CONTRACT.md` §1 & §5
//! plus direct `OriginHandler` fusion with `cf_tunnel::http2`.

pub mod assets;
pub mod http_server;
pub mod metrics;
pub mod telemetry;
pub mod timeutil;
pub mod visitors;

use std::fs;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use http::{HeaderMap, Method, StatusCode};
use ring::rand::{SecureRandom, SystemRandom};
use tokio::sync::watch;

use crate::cf_tunnel::http2::{
    FastH2Response, OriginError, OriginHandler, OriginRequest, OriginResponse,
    TRUSTED_TUNNEL_REMOTE_ADDR,
};
use crate::hw::ring::{RingRequest, RingWriteError};
use crate::site::assets::{accepts_encoding, to_lower_hex, SeoAsset, StaticAsset, StaticAssets};
use crate::site::telemetry::{PreencodedPayload, TelemetryState};
use crate::site::visitors::{atomic_write_0600, mask_ip, request_client_ip, synthetic_visitor_ua};

const MAX_RING_BODY_BYTES: usize = 1024;
const MAX_TUNNEL_BODY_BYTES: usize = 1 << 20;

pub struct SiteRequest {
    pub method: Method,
    pub path_and_query: String,
    pub remote_addr: String,
    pub headers: HeaderMap,
    pub body: Bytes,
}

pub struct SiteResponse {
    pub status: StatusCode,
    pub headers: Vec<(String, Vec<u8>)>,
    pub body: Bytes,
}

pub struct EchoSite {
    pub assets: StaticAssets,
    pub telemetry: Arc<TelemetryState>,
    operator_token: String,
    shutdown_tx: watch::Sender<bool>,
    healthz_h2: FastH2Response,
    healthz_head_h2: FastH2Response,
    no_content_h2: FastH2Response,
}

impl EchoSite {
    pub fn new(
        assets: StaticAssets,
        telemetry: Arc<TelemetryState>,
        operator_key_path: PathBuf,
        shutdown_tx: watch::Sender<bool>,
    ) -> Arc<Self> {
        let operator_token = load_or_create_operator_token(&operator_key_path);
        let healthz_h2 = FastH2Response::from_static_pairs(
            StatusCode::OK,
            &[
                ("Content-Type", b"text/plain; charset=utf-8"),
                ("Content-Length", b"3"),
            ],
            Bytes::from_static(b"ok\n"),
        );
        let healthz_head_h2 = healthz_h2.with_empty_body();
        let no_content_h2 = FastH2Response::from_static_pairs(
            StatusCode::NO_CONTENT,
            &[
                ("Cache-Control", b"no-store"),
                ("X-Content-Type-Options", b"nosniff"),
            ],
            Bytes::new(),
        );
        Arc::new(Self {
            assets,
            telemetry,
            operator_token,
            shutdown_tx,
            healthz_h2,
            healthz_head_h2,
            no_content_h2,
        })
    }

    pub async fn handle_request(&self, req: SiteRequest) -> SiteResponse {
        self.telemetry.note_request();

        let path = match req.path_and_query.split_once('?') {
            Some((p, _)) => p,
            None => req.path_and_query.as_str(),
        };
        let ua = header_str(&req.headers, "user-agent").unwrap_or("");
        let cf_ip = header_str(&req.headers, "cf-connecting-ip");
        let accept_enc = header_str(&req.headers, "accept-encoding");

        match path {
            "/" => {
                if req.method != Method::GET && req.method != Method::HEAD {
                    return method_not_allowed("GET, HEAD");
                }
                serve_html(&self.assets.index, &req.headers, accept_enc)
            }
            "/build-story.html" => {
                if req.method != Method::GET && req.method != Method::HEAD {
                    return method_not_allowed("GET, HEAD");
                }
                serve_html(&self.assets.build_story, &req.headers, accept_enc)
            }
            "/robots.txt" => serve_seo_route(&self.assets.robots, &req.method, &req.headers),
            "/sitemap.xml" => serve_seo_route(&self.assets.sitemap, &req.method, &req.headers),
            "/favicon.svg" => serve_seo_route(&self.assets.favicon, &req.method, &req.headers),
            "/og.png" => serve_seo_route(&self.assets.og_png, &req.method, &req.headers),
            "/healthz" => SiteResponse {
                status: StatusCode::OK,
                headers: vec![
                    ("Content-Type".to_owned(), b"text/plain; charset=utf-8".to_vec()),
                    ("Content-Length".to_owned(), b"3".to_vec()),
                ],
                body: Bytes::from_static(b"ok\n"),
            },
            "/api/pulse" => {
                if req.method != Method::GET && req.method != Method::HEAD {
                    return method_not_allowed("GET, HEAD");
                }
                self.telemetry
                    .visitors
                    .lock()
                    .expect("visitors lock")
                    .record_presence(&req.remote_addr, cf_ip, ua);
                let cached = self
                    .telemetry
                    .pulse_cache
                    .read()
                    .expect("pulse cache lock")
                    .clone();
                serve_snapshot(&cached, "no-store", accept_enc)
            }
            "/api/pulse-public" => {
                if req.method != Method::GET && req.method != Method::HEAD {
                    return method_not_allowed("GET, HEAD");
                }
                let cached = self
                    .telemetry
                    .pulse_public_cache
                    .read()
                    .expect("pulse public cache lock")
                    .clone();
                serve_snapshot(&cached, "public, max-age=2", accept_enc)
            }
            "/api/stats" => {
                // Demand noted BEFORE method check per SITE_CONTRACT.md §1.2.
                self.telemetry.note_full_stats_demand();
                if req.method != Method::GET && req.method != Method::HEAD {
                    return method_not_allowed("GET, HEAD");
                }
                self.telemetry
                    .visitors
                    .lock()
                    .expect("visitors lock")
                    .record_presence(&req.remote_addr, cf_ip, ua);
                let cached = self
                    .telemetry
                    .stats_cache
                    .read()
                    .expect("stats cache lock")
                    .clone();
                serve_snapshot(&cached, "no-store", accept_enc)
            }
            "/api/visit" => {
                if req.method != Method::POST && req.method != Method::GET {
                    return method_not_allowed("GET, POST");
                }
                self.telemetry
                    .visitors
                    .lock()
                    .expect("visitors lock")
                    .record_visit(&req.remote_addr, cf_ip, ua);
                let cached = self
                    .telemetry
                    .pulse_cache
                    .read()
                    .expect("pulse cache lock")
                    .clone();
                serve_snapshot(&cached, "no-store", accept_enc)
            }
            "/api/ping" => {
                if req.method != Method::POST && req.method != Method::GET {
                    return method_not_allowed("GET, POST");
                }
                self.telemetry
                    .visitors
                    .lock()
                    .expect("visitors lock")
                    .record_presence(&req.remote_addr, cf_ip, ua);
                no_content()
            }
            "/api/leave" => {
                if req.method != Method::POST {
                    return method_not_allowed("POST");
                }
                self.telemetry
                    .visitors
                    .lock()
                    .expect("visitors lock")
                    .remove_presence(&req.remote_addr, cf_ip, ua);
                no_content()
            }
            "/api/ring" => self.handle_ring(&req, cf_ip).await,
            "/api/operator" => SiteResponse {
                status: StatusCode::MOVED_PERMANENTLY,
                headers: vec![
                    ("Location".to_owned(), b"/api/operator/".to_vec()),
                    ("Content-Length".to_owned(), b"0".to_vec()),
                ],
                body: Bytes::new(),
            },
            p if p.starts_with("/api/operator/") => self.handle_operator(p, &req).await,
            _ => SiteResponse {
                status: StatusCode::NOT_FOUND,
                headers: vec![
                    ("Content-Type".to_owned(), b"text/plain; charset=utf-8".to_vec()),
                    ("X-Content-Type-Options".to_owned(), b"nosniff".to_vec()),
                    ("Content-Length".to_owned(), b"19".to_vec()),
                ],
                body: Bytes::from_static(b"404 page not found\n"),
            },
        }
    }

    async fn handle_ring(&self, req: &SiteRequest, cf_ip: Option<&str>) -> SiteResponse {
        match req.method {
            Method::GET => {
                let state = self.telemetry.ring.snapshot().await;
                write_json(StatusCode::OK, &state, &[])
            }
            Method::POST => {
                if req.body.len() > MAX_RING_BODY_BYTES {
                    return write_json_bytes(
                        StatusCode::BAD_REQUEST,
                        br#"{"error":"invalid JSON body"}"#.to_vec(),
                        &[],
                    );
                }
                let parsed = match serde_json::from_slice::<RingRequest>(&req.body) {
                    Ok(v) => v,
                    Err(_) => {
                        return write_json_bytes(
                            StatusCode::BAD_REQUEST,
                            br#"{"error":"invalid JSON body"}"#.to_vec(),
                            &[],
                        );
                    }
                };
                let client_ip = request_client_ip(&req.remote_addr, cf_ip);
                let masked = mask_ip(&client_ip);
                match self
                    .telemetry
                    .ring
                    .apply_http_request(&parsed, &client_ip, &masked)
                    .await
                {
                    Ok(updated) => write_json(StatusCode::OK, &updated, &[]),
                    Err(RingWriteError::RateLimited {
                        retry_after_ms,
                        retry_after_secs,
                    }) => {
                        let body = serde_json::json!({
                            "error": "ring updates are rate limited",
                            "retryAfterMilliseconds": retry_after_ms,
                            "retryAfterSeconds": retry_after_secs,
                        });
                        let retry_hdr = retry_after_secs.to_string();
                        write_json(
                            StatusCode::TOO_MANY_REQUESTS,
                            &body,
                            &[("Retry-After", retry_hdr.as_str())],
                        )
                    }
                    Err(RingWriteError::Unsupported(msg))
                    | Err(RingWriteError::Validation(msg)) => {
                        let body = serde_json::json!({ "error": msg });
                        write_json(StatusCode::BAD_REQUEST, &body, &[])
                    }
                    Err(RingWriteError::Io(msg)) => {
                        let body = serde_json::json!({ "error": msg });
                        write_json(StatusCode::INTERNAL_SERVER_ERROR, &body, &[])
                    }
                }
            }
            _ => method_not_allowed("GET, POST"),
        }
    }

    async fn handle_operator(&self, path: &str, req: &SiteRequest) -> SiteResponse {
        // Auth checked BEFORE method or action per SITE_CONTRACT.md §1.2 / §5.1.
        if !self.is_operator_authorized(&req.headers) {
            return write_json_bytes(
                StatusCode::UNAUTHORIZED,
                br#"{"error":"operator token required"}"#.to_vec(),
                &[("WWW-Authenticate", r#"Bearer realm="echo-site""#)],
            );
        }

        let action = path
            .strip_prefix("/api/operator/")
            .unwrap_or("")
            .trim_matches('/');

        match action {
            "ping" => {
                let body = serde_json::json!({
                    "ok": true,
                    "pid": std::process::id(),
                    "uptimeSeconds": self.telemetry.started_at.elapsed().as_secs_f64(),
                });
                write_json(StatusCode::OK, &body, &[])
            }
            "clear-visitors" => {
                if req.method != Method::POST {
                    return method_not_allowed("POST");
                }
                let dirty = {
                    let mut v = self.telemetry.visitors.lock().expect("visitors lock");
                    v.clear();
                    v.take_dirty_json(true)
                };
                if let Ok(Some((path, json))) = dirty {
                    let _ = atomic_write_0600(&path, &json, true);
                }
                let tel = Arc::clone(&self.telemetry);
                tokio::spawn(async move {
                    tel.refresh_fast_snapshot().await;
                });
                write_json_bytes(StatusCode::OK, br#"{"ok":true}"#.to_vec(), &[])
            }
            "ring-off" => {
                if req.method != Method::POST {
                    return method_not_allowed("POST");
                }
                match self
                    .telemetry
                    .ring
                    .set_internal("#000000", "", "operator")
                    .await
                {
                    Ok(state) => write_json(StatusCode::OK, &state, &[]),
                    Err(err) => {
                        let msg = match err {
                            RingWriteError::Io(m) => m,
                            RingWriteError::Validation(m) | RingWriteError::Unsupported(m) => {
                                m.to_owned()
                            }
                            RingWriteError::RateLimited { .. } => "rate limited".to_owned(),
                        };
                        write_json(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            &serde_json::json!({ "error": msg }),
                            &[],
                        )
                    }
                }
            }
            "restart" => {
                if req.method != Method::POST {
                    return method_not_allowed("POST");
                }
                let tx = self.shutdown_tx.clone();
                tokio::spawn(async move {
                    tokio::time::sleep(Duration::from_millis(700)).await;
                    if Path::new("/system/bin/sh").exists() {
                        let pid = std::process::id();
                        let restart_cmd = std::env::var("ECHO_SITE_RESTART_CMD")
                            .unwrap_or_else(|_| "setsid /data/local/start-echo-site.sh".to_owned());
                        let script = format!(
                            "sleep 1; kill -TERM {pid} 2>/dev/null; sleep 1; kill -KILL {pid} 2>/dev/null; {restart_cmd} >/data/local/echo-site.log 2>&1 </dev/null &"
                        );
                        let _ = std::process::Command::new("/system/bin/sh")
                            .args(["-c", &script])
                            .spawn();
                    } else {
                        let _ = tx.send(true);
                    }
                });
                write_json_bytes(StatusCode::OK, br#"{"status":"restarting"}"#.to_vec(), &[])
            }
            "reboot" => {
                if req.method != Method::POST {
                    return method_not_allowed("POST");
                }
                tokio::spawn(async move {
                    tokio::time::sleep(Duration::from_millis(700)).await;
                    if Path::new("/system/bin/reboot").exists() {
                        let _ = std::process::Command::new("/system/bin/sh")
                            .args(["-c", "sleep 1; /system/bin/reboot"])
                            .spawn();
                    } else if Path::new("/sbin/reboot").exists() {
                        let _ = std::process::Command::new("/sbin/reboot").spawn();
                    }
                });
                write_json_bytes(StatusCode::OK, br#"{"status":"rebooting"}"#.to_vec(), &[])
            }
            _ => write_json_bytes(
                StatusCode::NOT_FOUND,
                br#"{"error":"unknown operator action"}"#.to_vec(),
                &[],
            ),
        }
    }

    pub fn is_operator_authorized(&self, headers: &HeaderMap) -> bool {
        if self.operator_token.is_empty() {
            return false;
        }
        let Some(auth) = header_str(headers, "authorization") else {
            return false;
        };
        let trimmed = auth.trim();
        let Some(token) = trimmed.strip_prefix("Bearer ") else {
            return false;
        };
        constant_time_eq(token.trim().as_bytes(), self.operator_token.as_bytes())
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let max_len = a.len().max(b.len());
    let mut diff: usize = a.len() ^ b.len();
    for i in 0..max_len {
        let ba = a.get(i).copied().unwrap_or(0) as usize;
        let bb = b.get(i).copied().unwrap_or(0) as usize;
        diff |= ba ^ bb;
    }
    std::hint::black_box(diff) == 0
}

/// Bridges `EchoSite` directly into `cf_tunnel::http2::OriginHandler` (zero-copy fused path).
pub struct FusedOrigin(pub Arc<EchoSite>);

impl OriginHandler for FusedOrigin {
    /// Zero-spawn, zero-base64, zero-HeaderMap-clone inline fast path for tunnel traffic.
    fn try_handle_inline(
        &self,
        method: &Method,
        path: &str,
        headers: &HeaderMap,
    ) -> Option<FastH2Response> {
        let site = &self.0;
        let is_head = method == Method::HEAD;

        match path {
            "/healthz" => {
                site.telemetry.note_request();
                Some(if is_head {
                    site.healthz_head_h2.clone()
                } else {
                    site.healthz_h2.clone()
                })
            }
            "/" if method == Method::GET || is_head => {
                site.telemetry.note_request();
                if let Some(inm) = header_str(headers, "if-none-match") {
                    if inm == site.assets.index.etag {
                        return Some(site.assets.index.h2_304.clone());
                    }
                }
                Some(
                    site.assets
                        .index
                        .select_h2(header_str(headers, "accept-encoding"), is_head),
                )
            }
            "/build-story.html" if method == Method::GET || is_head => {
                site.telemetry.note_request();
                if let Some(inm) = header_str(headers, "if-none-match") {
                    if inm == site.assets.build_story.etag {
                        return Some(site.assets.build_story.h2_304.clone());
                    }
                }
                Some(
                    site.assets
                        .build_story
                        .select_h2(header_str(headers, "accept-encoding"), is_head),
                )
            }
            "/robots.txt" if (method == Method::GET || is_head) && site.assets.robots.is_present() => {
                site.telemetry.note_request();
                Some(site.assets.robots.select_h2(header_str(headers, "if-none-match"), is_head))
            }
            "/sitemap.xml" if (method == Method::GET || is_head) && site.assets.sitemap.is_present() => {
                site.telemetry.note_request();
                Some(site.assets.sitemap.select_h2(header_str(headers, "if-none-match"), is_head))
            }
            "/favicon.svg" if (method == Method::GET || is_head) && site.assets.favicon.is_present() => {
                site.telemetry.note_request();
                Some(site.assets.favicon.select_h2(header_str(headers, "if-none-match"), is_head))
            }
            "/og.png" if (method == Method::GET || is_head) && site.assets.og_png.is_present() => {
                site.telemetry.note_request();
                Some(site.assets.og_png.select_h2(header_str(headers, "if-none-match"), is_head))
            }
            "/api/ping" if method == Method::POST || method == Method::GET => {
                site.telemetry.note_request();
                let ua = header_str(headers, "user-agent").unwrap_or("");
                if !synthetic_visitor_ua(ua) {
                    let cf_ip = header_str(headers, "cf-connecting-ip");
                    site.telemetry
                        .visitors
                        .lock()
                        .expect("visitors lock")
                        .record_presence(TRUSTED_TUNNEL_REMOTE_ADDR, cf_ip, ua);
                }
                Some(site.no_content_h2.clone())
            }
            "/api/leave" if method == Method::POST => {
                site.telemetry.note_request();
                let ua = header_str(headers, "user-agent").unwrap_or("");
                if !synthetic_visitor_ua(ua) {
                    let cf_ip = header_str(headers, "cf-connecting-ip");
                    site.telemetry
                        .visitors
                        .lock()
                        .expect("visitors lock")
                        .remove_presence(TRUSTED_TUNNEL_REMOTE_ADDR, cf_ip, ua);
                }
                Some(site.no_content_h2.clone())
            }
            "/api/visit" if method == Method::POST || method == Method::GET => {
                site.telemetry.note_request();
                let ua = header_str(headers, "user-agent").unwrap_or("");
                if !synthetic_visitor_ua(ua) {
                    let cf_ip = header_str(headers, "cf-connecting-ip");
                    site.telemetry
                        .visitors
                        .lock()
                        .expect("visitors lock")
                        .record_visit(TRUSTED_TUNNEL_REMOTE_ADDR, cf_ip, ua);
                }
                let guard = site.telemetry.pulse_cache.read().expect("pulse cache lock");
                Some(select_snapshot_h2(&guard, header_str(headers, "accept-encoding"), false))
            }
            "/api/pulse" if method == Method::GET || is_head => {
                site.telemetry.note_request();
                let ua = header_str(headers, "user-agent").unwrap_or("");
                if !synthetic_visitor_ua(ua) {
                    let cf_ip = header_str(headers, "cf-connecting-ip");
                    site.telemetry
                        .visitors
                        .lock()
                        .expect("visitors lock")
                        .record_presence(TRUSTED_TUNNEL_REMOTE_ADDR, cf_ip, ua);
                }
                let guard = site.telemetry.pulse_cache.read().expect("pulse cache lock");
                Some(select_snapshot_h2(&guard, header_str(headers, "accept-encoding"), is_head))
            }
            "/api/pulse-public" if method == Method::GET || is_head => {
                site.telemetry.note_request();
                let guard = site
                    .telemetry
                    .pulse_public_cache
                    .read()
                    .expect("pulse public cache lock");
                Some(select_snapshot_h2(&guard, header_str(headers, "accept-encoding"), is_head))
            }
            "/api/stats" if method == Method::GET || is_head => {
                site.telemetry.note_request();
                site.telemetry.note_full_stats_demand();
                let ua = header_str(headers, "user-agent").unwrap_or("");
                if !synthetic_visitor_ua(ua) {
                    let cf_ip = header_str(headers, "cf-connecting-ip");
                    site.telemetry
                        .visitors
                        .lock()
                        .expect("visitors lock")
                        .record_presence(TRUSTED_TUNNEL_REMOTE_ADDR, cf_ip, ua);
                }
                let guard = site.telemetry.stats_cache.read().expect("stats cache lock");
                Some(select_snapshot_h2(&guard, header_str(headers, "accept-encoding"), is_head))
            }
            "/api/ring" if method == Method::GET => {
                site.telemetry.note_request();
                Some(site.telemetry.ring.cached_h2_response())
            }
            _ => None,
        }
    }

    fn handle_http(
        &self,
        mut req: OriginRequest,
    ) -> Pin<Box<dyn Future<Output = Result<OriginResponse, OriginError>> + Send>> {
        let site = Arc::clone(&self.0);
        Box::pin(async move {
            let mut body = Vec::new();
            let bodyless = matches!(
                req.method,
                Method::GET | Method::HEAD | Method::OPTIONS | Method::DELETE
            );
            if !bodyless {
                while let Some(chunk) = req.body.data().await {
                    let data = chunk.map_err(|e| OriginError {
                        message: format!("body read: {e}"),
                        flow_rate_limited: false,
                    })?;
                    let len = data.len();
                    if body.len() + len > MAX_TUNNEL_BODY_BYTES {
                        return Err(OriginError {
                            message: "request body too large".to_owned(),
                            flow_rate_limited: false,
                        });
                    }
                    body.extend_from_slice(&data);
                    let _ = req.body.flow_control().release_capacity(len);
                }
            }

            let resp = site
                .handle_request(SiteRequest {
                    method: req.method,
                    path_and_query: req.path_and_query,
                    remote_addr: req.remote_addr.to_owned(), // "@" trusted marker
                    headers: req.headers,
                    body: Bytes::from(body),
                })
                .await;

            Ok(OriginResponse {
                status: resp.status,
                headers: resp.headers,
                body: resp.body,
            })
        })
    }
}

#[inline]
fn select_snapshot_h2(
    cached: &PreencodedPayload,
    accept_enc: Option<&str>,
    is_head: bool,
) -> FastH2Response {
    let use_gz = accept_enc.is_some_and(|ae| accepts_encoding(ae, "gzip")) && !cached.gz.is_empty();
    let base = if use_gz {
        &cached.h2_gz
    } else {
        &cached.h2_raw
    };
    if is_head {
        base.with_empty_body()
    } else {
        base.clone()
    }
}

fn serve_seo_route(asset: &SeoAsset, method: &Method, req_headers: &HeaderMap) -> SiteResponse {
    if !asset.is_present() {
        return SiteResponse {
            status: StatusCode::NOT_FOUND,
            headers: vec![
                ("Content-Type".to_owned(), b"text/plain; charset=utf-8".to_vec()),
                ("X-Content-Type-Options".to_owned(), b"nosniff".to_vec()),
                ("Content-Length".to_owned(), b"19".to_vec()),
            ],
            body: Bytes::from_static(b"404 page not found\n"),
        };
    }
    if method != Method::GET && method != Method::HEAD {
        return method_not_allowed("GET, HEAD");
    }
    if let Some(inm) = header_str(req_headers, "if-none-match") {
        if inm == asset.etag {
            return SiteResponse {
                status: StatusCode::NOT_MODIFIED,
                headers: vec![
                    ("Content-Type".to_owned(), asset.content_type.as_bytes().to_vec()),
                    ("Cache-Control".to_owned(), asset.cache_control.as_bytes().to_vec()),
                    ("ETag".to_owned(), asset.etag.as_bytes().to_vec()),
                    ("X-Content-Type-Options".to_owned(), b"nosniff".to_vec()),
                ],
                body: Bytes::new(),
            };
        }
    }
    SiteResponse {
        status: StatusCode::OK,
        headers: vec![
            ("Content-Type".to_owned(), asset.content_type.as_bytes().to_vec()),
            ("Cache-Control".to_owned(), asset.cache_control.as_bytes().to_vec()),
            ("ETag".to_owned(), asset.etag.as_bytes().to_vec()),
            ("X-Content-Type-Options".to_owned(), b"nosniff".to_vec()),
            ("Content-Length".to_owned(), asset.raw.len().to_string().into_bytes()),
        ],
        body: if method == Method::HEAD {
            Bytes::new()
        } else {
            asset.raw.clone()
        },
    }
}

fn serve_html(asset: &StaticAsset, req_headers: &HeaderMap, accept_enc: Option<&str>) -> SiteResponse {
    if let Some(inm) = header_str(req_headers, "if-none-match") {
        if inm == asset.etag {
            return SiteResponse {
                status: StatusCode::NOT_MODIFIED,
                headers: vec![
                    ("Content-Type".to_owned(), b"text/html; charset=utf-8".to_vec()),
                    ("Cache-Control".to_owned(), b"public, max-age=60".to_vec()),
                    ("ETag".to_owned(), asset.etag.as_bytes().to_vec()),
                    ("Vary".to_owned(), b"Accept-Encoding".to_vec()),
                    ("X-Content-Type-Options".to_owned(), b"nosniff".to_vec()),
                ],
                body: Bytes::new(),
            };
        }
    }

    let (enc, body) = asset.select(accept_enc);
    let mut headers = vec![
        ("Content-Type".to_owned(), b"text/html; charset=utf-8".to_vec()),
        ("Cache-Control".to_owned(), b"public, max-age=60".to_vec()),
        ("ETag".to_owned(), asset.etag.as_bytes().to_vec()),
        ("Vary".to_owned(), b"Accept-Encoding".to_vec()),
        ("X-Content-Type-Options".to_owned(), b"nosniff".to_vec()),
    ];
    if !enc.is_empty() {
        headers.push(("Content-Encoding".to_owned(), enc.as_bytes().to_vec()));
    }
    headers.push(("Content-Length".to_owned(), body.len().to_string().into_bytes()));
    SiteResponse {
        status: StatusCode::OK,
        headers,
        body,
    }
}

fn serve_snapshot(
    cached: &PreencodedPayload,
    cache_control: &'static str,
    accept_enc: Option<&str>,
) -> SiteResponse {
    let use_gz = accept_enc.is_some_and(|ae| accepts_encoding(ae, "gzip")) && !cached.gz.is_empty();
    let body = if use_gz {
        cached.gz.clone()
    } else {
        cached.raw.clone()
    };
    let mut headers = vec![
        ("Content-Type".to_owned(), b"application/json; charset=utf-8".to_vec()),
        ("Cache-Control".to_owned(), cache_control.as_bytes().to_vec()),
        ("Vary".to_owned(), b"Accept-Encoding".to_vec()),
        ("X-Content-Type-Options".to_owned(), b"nosniff".to_vec()),
    ];
    if use_gz {
        headers.push(("Content-Encoding".to_owned(), b"gzip".to_vec()));
    }
    headers.push(("Content-Length".to_owned(), body.len().to_string().into_bytes()));
    SiteResponse {
        status: StatusCode::OK,
        headers,
        body,
    }
}

fn no_content() -> SiteResponse {
    SiteResponse {
        status: StatusCode::NO_CONTENT,
        headers: vec![
            ("Cache-Control".to_owned(), b"no-store".to_vec()),
            ("X-Content-Type-Options".to_owned(), b"nosniff".to_vec()),
        ],
        body: Bytes::new(),
    }
}

fn method_not_allowed(allow: &'static str) -> SiteResponse {
    let body = Bytes::from_static(b"method not allowed\n");
    SiteResponse {
        status: StatusCode::METHOD_NOT_ALLOWED,
        headers: vec![
            ("Allow".to_owned(), allow.as_bytes().to_vec()),
            ("Content-Type".to_owned(), b"text/plain; charset=utf-8".to_vec()),
            ("X-Content-Type-Options".to_owned(), b"nosniff".to_vec()),
            ("Content-Length".to_owned(), body.len().to_string().into_bytes()),
        ],
        body,
    }
}

fn write_json<T: serde::Serialize>(
    status: StatusCode,
    value: &T,
    extra: &[(&str, &str)],
) -> SiteResponse {
    let body = serde_json::to_vec(value).unwrap_or_else(|_| b"{}".to_vec());
    write_json_bytes(status, body, extra)
}

fn write_json_bytes(status: StatusCode, body: Vec<u8>, extra: &[(&str, &str)]) -> SiteResponse {
    let mut headers = vec![
        ("Content-Type".to_owned(), b"application/json; charset=utf-8".to_vec()),
        ("Cache-Control".to_owned(), b"no-store".to_vec()),
        ("X-Content-Type-Options".to_owned(), b"nosniff".to_vec()),
    ];
    for (k, v) in extra {
        headers.push(((*k).to_owned(), v.as_bytes().to_vec()));
    }
    headers.push(("Content-Length".to_owned(), body.len().to_string().into_bytes()));
    SiteResponse {
        status,
        headers,
        body: Bytes::from(body),
    }
}

fn header_str<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers.get(name).and_then(|v| v.to_str().ok())
}

fn load_or_create_operator_token(path: &Path) -> String {
    if let Ok(raw) = fs::read_to_string(path) {
        let trimmed = raw.trim();
        if trimmed.len() >= 24 {
            return trimmed.to_owned();
        }
    }
    let mut bytes = [0u8; 24];
    let rng = SystemRandom::new();
    let _ = rng.fill(&mut bytes);
    let token = to_lower_hex(&bytes);
    let line = format!("{token}\n");
    let _ = atomic_write_0600(path, line.as_bytes(), true);
    token
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hw::als::{AlsCalibration, Tsl2584Sensor};
    use crate::hw::ring::RingController;
    use crate::site::metrics::PrometheusMetrics;
    use http::HeaderValue;

    fn test_site(tag: &str) -> (Arc<EchoSite>, PathBuf) {
        let dir = std::env::temp_dir().join(format!("rust-biscuit-site-test-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let ring = RingController::open(
            dir.join("ring.json"),
            dir.join("no-frame"),
            dir.join("no-i2c"),
            dir.join("no-leds"),
            false,
        );
        let als = Tsl2584Sensor::new(dir.join("no-als"), AlsCalibration::default());
        let prom = Arc::new(PrometheusMetrics::default());
        let tel = TelemetryState::init(
            dir.join("visitors.json"),
            dir.join("runtime.json"),
            dir.join("crash.json"),
            ring,
            als,
            false,
            prom,
            None,
        );
        let (tx, _rx) = watch::channel(false);
        let site = EchoSite::new(StaticAssets::load(), tel, dir.join("op.key"), tx);
        (site, dir)
    }

    #[tokio::test]
    async fn covers_all_11_routes_and_additive_schema() {
        let (site, dir) = test_site("routes");
        site.telemetry.refresh_fast_snapshot().await;
        site.telemetry.refresh_full_snapshot().await;

        // 1. `/` with br & 304 ETag
        let mut h = HeaderMap::new();
        h.insert("accept-encoding", HeaderValue::from_static("gzip, br"));
        let r_idx = site
            .handle_request(SiteRequest {
                method: Method::GET,
                path_and_query: "/".to_owned(),
                remote_addr: "@".to_owned(),
                headers: h,
                body: Bytes::new(),
            })
            .await;
        assert_eq!(r_idx.status, StatusCode::OK);
        let etag = String::from_utf8(
            r_idx.headers.iter().find(|(k, _)| k == "ETag").unwrap().1.clone(),
        )
        .unwrap();
        assert!(r_idx.headers.iter().any(|(k, v)| k == "Content-Encoding" && v == b"br"));

        let mut h304 = HeaderMap::new();
        h304.insert("if-none-match", HeaderValue::from_str(&etag).unwrap());
        let r_304 = site
            .handle_request(SiteRequest {
                method: Method::GET,
                path_and_query: "/".to_owned(),
                remote_addr: "@".to_owned(),
                headers: h304,
                body: Bytes::new(),
            })
            .await;
        assert_eq!(r_304.status, StatusCode::NOT_MODIFIED);
        assert!(r_304.body.is_empty());

        // 2. `/build-story.html`
        let r_story = site
            .handle_request(SiteRequest {
                method: Method::GET,
                path_and_query: "/build-story.html".to_owned(),
                remote_addr: "@".to_owned(),
                headers: HeaderMap::new(),
                body: Bytes::new(),
            })
            .await;
        assert_eq!(r_story.status, StatusCode::OK);

        // 3. `/healthz`
        let r_hz = site
            .handle_request(SiteRequest {
                method: Method::GET,
                path_and_query: "/healthz".to_owned(),
                remote_addr: "@".to_owned(),
                headers: HeaderMap::new(),
                body: Bytes::new(),
            })
            .await;
        assert_eq!(r_hz.status, StatusCode::OK);
        assert_eq!(r_hz.body.as_ref(), b"ok\n");

        // 4. `/api/visit` returns 200 pulse JSON with additive fields
        let mut hv = HeaderMap::new();
        hv.insert("user-agent", HeaderValue::from_static("Mozilla/5.0 Firefox/130.0"));
        hv.insert("cf-connecting-ip", HeaderValue::from_static("203.0.113.42"));
        let r_visit = site
            .handle_request(SiteRequest {
                method: Method::POST,
                path_and_query: "/api/visit".to_owned(),
                remote_addr: "@".to_owned(),
                headers: hv,
                body: Bytes::new(),
            })
            .await;
        assert_eq!(r_visit.status, StatusCode::OK);
        let pulse_json: serde_json::Value = serde_json::from_slice(&r_visit.body).unwrap();
        assert_eq!(pulse_json["engine"]["name"], "rust");
        assert_eq!(pulse_json["engine"]["version"], "1.100.0");
        assert_eq!(pulse_json["engine"]["transport"], "clean-room-h2");
        assert_eq!(pulse_json["engine"]["gc"], false);
        assert_eq!(pulse_json["engine"]["ioUring"], false);
        assert_eq!(pulse_json["ambient"]["ringCompensated"], true);
        assert!(pulse_json["pmu"].is_object());
        assert_eq!(pulse_json["watchdog"]["timeoutSec"], 31);
        assert_eq!(pulse_json["runtime"]["lastCrashAt"], "0001-01-01T00:00:00Z");

        // 5. `/api/pulse`, `/api/pulse-public`, `/api/stats`
        let r_pulse = site
            .handle_request(SiteRequest {
                method: Method::GET,
                path_and_query: "/api/pulse".to_owned(),
                remote_addr: "@".to_owned(),
                headers: HeaderMap::new(),
                body: Bytes::new(),
            })
            .await;
        assert_eq!(r_pulse.status, StatusCode::OK);

        let r_pub = site
            .handle_request(SiteRequest {
                method: Method::GET,
                path_and_query: "/api/pulse-public".to_owned(),
                remote_addr: "@".to_owned(),
                headers: HeaderMap::new(),
                body: Bytes::new(),
            })
            .await;
        assert!(r_pub
            .headers
            .iter()
            .any(|(k, v)| k == "Cache-Control" && v == b"public, max-age=2"));

        let r_stats = site
            .handle_request(SiteRequest {
                method: Method::GET,
                path_and_query: "/api/stats".to_owned(),
                remote_addr: "@".to_owned(),
                headers: HeaderMap::new(),
                body: Bytes::new(),
            })
            .await;
        let stats_json: serde_json::Value = serde_json::from_slice(&r_stats.body).unwrap();
        assert_eq!(stats_json["device"]["model"], "AEOBC");
        assert_eq!(stats_json["engine"]["name"], "rust");

        // 6. `/api/ping` & `/api/leave`
        let r_ping = site
            .handle_request(SiteRequest {
                method: Method::POST,
                path_and_query: "/api/ping".to_owned(),
                remote_addr: "@".to_owned(),
                headers: HeaderMap::new(),
                body: Bytes::new(),
            })
            .await;
        assert_eq!(r_ping.status, StatusCode::NO_CONTENT);
        let r_leave = site
            .handle_request(SiteRequest {
                method: Method::POST,
                path_and_query: "/api/leave".to_owned(),
                remote_addr: "@".to_owned(),
                headers: HeaderMap::new(),
                body: Bytes::new(),
            })
            .await;
        assert_eq!(r_leave.status, StatusCode::NO_CONTENT);

        // 7. `/api/operator/ping` auth check (401 before method/action!)
        let r_unauth = site
            .handle_request(SiteRequest {
                method: Method::GET,
                path_and_query: "/api/operator/nonexistent".to_owned(),
                remote_addr: "127.0.0.1:9999".to_owned(),
                headers: HeaderMap::new(),
                body: Bytes::new(),
            })
            .await;
        assert_eq!(r_unauth.status, StatusCode::UNAUTHORIZED);

        let token = fs::read_to_string(dir.join("op.key")).unwrap().trim().to_owned();
        let mut hop = HeaderMap::new();
        hop.insert(
            "authorization",
            HeaderValue::from_str(&format!("Bearer {token}")).unwrap(),
        );
        let r_op = site
            .handle_request(SiteRequest {
                method: Method::GET,
                path_and_query: "/api/operator/ping".to_owned(),
                remote_addr: "127.0.0.1:9999".to_owned(),
                headers: hop.clone(),
                body: Bytes::new(),
            })
            .await;
        assert_eq!(r_op.status, StatusCode::OK);

        // 8. 404 on unknown route
        let r_404 = site
            .handle_request(SiteRequest {
                method: Method::GET,
                path_and_query: "/nope".to_owned(),
                remote_addr: "@".to_owned(),
                headers: HeaderMap::new(),
                body: Bytes::new(),
            })
            .await;
        assert_eq!(r_404.status, StatusCode::NOT_FOUND);
        assert_eq!(r_404.body.as_ref(), b"404 page not found\n");

        // 9. Method check 405
        let r_405 = site
            .handle_request(SiteRequest {
                method: Method::POST,
                path_and_query: "/".to_owned(),
                remote_addr: "@".to_owned(),
                headers: HeaderMap::new(),
                body: Bytes::new(),
            })
            .await;
        assert_eq!(r_405.status, StatusCode::METHOD_NOT_ALLOWED);

        // 10. Zero-spawn inline H2 fast path coverage
        let fused = FusedOrigin(Arc::clone(&site));
        let hz_fast = fused.try_handle_inline(&Method::GET, "/healthz", &HeaderMap::new()).unwrap();
        assert_eq!(hz_fast.status, StatusCode::OK);
        assert_eq!(hz_fast.body.as_ref(), b"ok\n");
        assert_eq!(hz_fast.content_length.unwrap(), "3");
        let hz_head = fused.try_handle_inline(&Method::HEAD, "/healthz", &HeaderMap::new()).unwrap();
        assert!(hz_head.body.is_empty());
        assert_eq!(hz_head.content_length.unwrap(), "3");
        assert_eq!(
            fused.try_handle_inline(&Method::POST, "/api/ping", &HeaderMap::new()).unwrap().status,
            StatusCode::NO_CONTENT
        );
        assert_eq!(
            fused.try_handle_inline(&Method::POST, "/api/visit", &HeaderMap::new()).unwrap().status,
            StatusCode::OK
        );
        assert_eq!(
            fused.try_handle_inline(&Method::GET, "/api/pulse", &HeaderMap::new()).unwrap().status,
            StatusCode::OK
        );
        assert_eq!(
            fused.try_handle_inline(&Method::GET, "/api/pulse-public", &HeaderMap::new()).unwrap().status,
            StatusCode::OK
        );
        assert_eq!(
            fused.try_handle_inline(&Method::GET, "/api/stats", &HeaderMap::new()).unwrap().status,
            StatusCode::OK
        );
        assert_eq!(
            fused.try_handle_inline(&Method::GET, "/api/ring", &HeaderMap::new()).unwrap().status,
            StatusCode::OK
        );
        let mut hbr = HeaderMap::new();
        hbr.insert("accept-encoding", HeaderValue::from_static("br, gzip"));
        let idx_fast = fused.try_handle_inline(&Method::GET, "/", &hbr).unwrap();
        assert_eq!(idx_fast.status, StatusCode::OK);
        assert!(!idx_fast.packed_user_headers.to_str().unwrap().contains('='));
        assert!(fused.try_handle_inline(&Method::GET, "/build-story.html", &hbr).is_some());
        // Fallbacks to spawned async path
        assert!(fused.try_handle_inline(&Method::POST, "/api/ring", &HeaderMap::new()).is_none());
        assert!(fused.try_handle_inline(&Method::GET, "/api/operator/ping", &HeaderMap::new()).is_none());

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn seo_static_assets_headers_etag_head_and_inline_h2() {
        let (mut site_arc, dir) = test_site("seo");
        let site_mut = Arc::get_mut(&mut site_arc).expect("unique site");
        site_mut.assets.robots = SeoAsset::from_bytes(
            Bytes::from_static(b"User-agent: *\nAllow: /\n"),
            "text/plain; charset=utf-8",
            "public, max-age=3600",
        );
        site_mut.assets.sitemap = SeoAsset::from_bytes(
            Bytes::from_static(b"<?xml version=\"1.0\"?><urlset/>"),
            "application/xml; charset=utf-8",
            "public, max-age=3600",
        );
        site_mut.assets.favicon = SeoAsset::from_bytes(
            Bytes::from_static(b"<svg xmlns=\"http://www.w3.org/2000/svg\"/>"),
            "image/svg+xml",
            "public, max-age=86400",
        );
        site_mut.assets.og_png = SeoAsset::from_bytes(
            Bytes::from_static(b"\x89PNG\r\n\x1a\nfake"),
            "image/png",
            "public, max-age=86400",
        );
        let site = site_arc;
        let fused = FusedOrigin(Arc::clone(&site));

        let cases = [
            ("/robots.txt", "text/plain; charset=utf-8", "public, max-age=3600", &site.assets.robots),
            ("/sitemap.xml", "application/xml; charset=utf-8", "public, max-age=3600", &site.assets.sitemap),
            ("/favicon.svg", "image/svg+xml", "public, max-age=86400", &site.assets.favicon),
            ("/og.png", "image/png", "public, max-age=86400", &site.assets.og_png),
        ];

        for (path, ctype, cc, asset) in cases {
            let r_get = site
                .handle_request(SiteRequest {
                    method: Method::GET,
                    path_and_query: path.to_owned(),
                    remote_addr: "@".to_owned(),
                    headers: HeaderMap::new(),
                    body: Bytes::new(),
                })
                .await;
            assert_eq!(r_get.status, StatusCode::OK, "GET {path}");
            assert_eq!(r_get.body, asset.raw);
            assert!(r_get.headers.iter().any(|(k, v)| k == "Content-Type" && v == ctype.as_bytes()));
            assert!(r_get.headers.iter().any(|(k, v)| k == "Cache-Control" && v == cc.as_bytes()));
            assert!(r_get.headers.iter().any(|(k, v)| k == "X-Content-Type-Options" && v == b"nosniff"));
            assert!(r_get.headers.iter().any(|(k, v)| k == "ETag" && v == asset.etag.as_bytes()));

            let r_head = site
                .handle_request(SiteRequest {
                    method: Method::HEAD,
                    path_and_query: path.to_owned(),
                    remote_addr: "@".to_owned(),
                    headers: HeaderMap::new(),
                    body: Bytes::new(),
                })
                .await;
            assert_eq!(r_head.status, StatusCode::OK, "HEAD {path}");
            assert!(r_head.body.is_empty());

            let mut inm = HeaderMap::new();
            inm.insert("if-none-match", HeaderValue::from_str(&asset.etag).unwrap());
            let r_304 = site
                .handle_request(SiteRequest {
                    method: Method::GET,
                    path_and_query: path.to_owned(),
                    remote_addr: "@".to_owned(),
                    headers: inm.clone(),
                    body: Bytes::new(),
                })
                .await;
            assert_eq!(r_304.status, StatusCode::NOT_MODIFIED, "304 {path}");

            let r_405 = site
                .handle_request(SiteRequest {
                    method: Method::POST,
                    path_and_query: path.to_owned(),
                    remote_addr: "@".to_owned(),
                    headers: HeaderMap::new(),
                    body: Bytes::new(),
                })
                .await;
            assert_eq!(r_405.status, StatusCode::METHOD_NOT_ALLOWED, "POST {path}");

            let fast = fused.try_handle_inline(&Method::GET, path, &HeaderMap::new()).unwrap();
            assert_eq!(fast.status, StatusCode::OK);
            assert_eq!(fast.body, asset.raw);
            let fast_head = fused.try_handle_inline(&Method::HEAD, path, &HeaderMap::new()).unwrap();
            assert_eq!(fast_head.status, StatusCode::OK);
            assert!(fast_head.body.is_empty());
            let fast_304 = fused.try_handle_inline(&Method::GET, path, &inm).unwrap();
            assert_eq!(fast_304.status, StatusCode::NOT_MODIFIED);
        }

        // Empty SEO asset falls through to 404.
        let empty = SeoAsset::from_bytes(Bytes::new(), "text/plain; charset=utf-8", "public, max-age=3600");
        assert_eq!(serve_seo_route(&empty, &Method::GET, &HeaderMap::new()).status, StatusCode::NOT_FOUND);

        let _ = fs::remove_dir_all(&dir);
    }
}
