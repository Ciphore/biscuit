//! Visitor accounting, synthetic UA filtering, `CF-Connecting-IP` trust rule,
//! O(1) presence tracking with deferred 90s expiry sweep, and atomic `.tmp` (0600) persistence.

use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::time::Duration;

use ring::digest::{digest, SHA256};
use serde::{Deserialize, Serialize};

use crate::site::assets::to_lower_hex;
use crate::site::timeutil::{serde_rfc3339, UtcTime};

pub const PRESENCE_WINDOW: Duration = Duration::from_secs(90);
pub const MAX_UNIQUE_VISITORS: usize = 1000;
pub const MAX_RECENT_VISITORS: usize = 12;

pub const VISITOR_NOTICE: &str = "Yes — the operator can see that you visited. Human visits are counted with time, browser family, and a masked network address. Automated probes and load-test clients are ignored; no cookies or third-party analytics are used.";

/// Exact 21 synthetic/bot UA substrings from `SITE_CONTRACT.md` §3.1 plus `"biscuit-bench"`.
const SYNTHETIC_UA_MARKERS: [&str; 22] = [
    "apachebench",
    "curl",
    "wget",
    "httpie",
    "python-requests",
    "go-http-client",
    "postman",
    "insomnia",
    "headless",
    "bot",
    "spider",
    "crawler",
    "crawling",
    "wrk",
    "vegeta",
    "k6",
    "hey",
    "ab/",
    "artillery",
    "siege",
    "httperf",
    "biscuit-bench",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredVisitor {
    pub id: String,
    pub address: String,
    pub browser: String,
    #[serde(rename = "firstSeen", with = "serde_rfc3339")]
    pub first_seen: UtcTime,
    #[serde(rename = "lastSeen", with = "serde_rfc3339")]
    pub last_seen: UtcTime,
    pub count: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisitorView {
    pub browser: String,
    pub address: String,
    #[serde(rename = "firstSeen", with = "serde_rfc3339")]
    pub first_seen: UtcTime,
    #[serde(rename = "lastSeen", with = "serde_rfc3339")]
    pub last_seen: UtcTime,
    pub count: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisitorStats {
    #[serde(rename = "totalVisits")]
    pub total_visits: u64,
    #[serde(rename = "uniqueVisitors")]
    pub unique_visitors: usize,
    #[serde(rename = "activeVisitors")]
    pub active_visitors: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recent: Option<Vec<VisitorView>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub notice: Option<&'static str>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisitorFile {
    #[serde(rename = "totalVisits", default)]
    pub total_visits: u64,
    #[serde(default)]
    pub unique: HashMap<String, StoredVisitor>,
    #[serde(default)]
    pub recent: Option<Vec<StoredVisitor>>,
}

impl Default for VisitorFile {
    fn default() -> Self {
        Self {
            total_visits: 0,
            unique: HashMap::new(),
            recent: None,
        }
    }
}

pub struct VisitorTracker {
    path: PathBuf,
    data: VisitorFile,
    active: HashMap<String, UtcTime>,
    dirty: bool,
}

impl VisitorTracker {
    pub fn load(path: impl Into<PathBuf>) -> Self {
        let path = path.into();
        let data = fs::read(&path)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<VisitorFile>(&bytes).ok())
            .unwrap_or_default();
        Self {
            path,
            data,
            active: HashMap::new(),
            dirty: false,
        }
    }

    /// O(1) presence update (no sweep on hot path).
    pub fn record_presence(&mut self, remote_addr: &str, cf_connecting_ip: Option<&str>, ua: &str) {
        if synthetic_visitor_ua(ua) {
            return;
        }
        let ip = request_client_ip(remote_addr, cf_connecting_ip);
        let id = visitor_id(&ip, ua);
        self.active.insert(id, UtcTime::now());
    }

    /// O(1) presence removal.
    pub fn remove_presence(&mut self, remote_addr: &str, cf_connecting_ip: Option<&str>, ua: &str) {
        if synthetic_visitor_ua(ua) {
            return;
        }
        let ip = request_client_ip(remote_addr, cf_connecting_ip);
        let id = visitor_id(&ip, ua);
        self.active.remove(&id);
    }

    /// Records a visit and refreshes active presence.
    pub fn record_visit(&mut self, remote_addr: &str, cf_connecting_ip: Option<&str>, ua: &str) {
        if synthetic_visitor_ua(ua) {
            return;
        }
        let now = UtcTime::now();
        let ip = request_client_ip(remote_addr, cf_connecting_ip);
        let id = visitor_id(&ip, ua);
        let address = mask_ip(&ip);
        let browser = browser_name(ua).to_owned();

        self.active.insert(id.clone(), now);
        self.data.total_visits = self.data.total_visits.saturating_add(1);

        let entry = if let Some(existing) = self.data.unique.get_mut(&id) {
            existing.address = address;
            existing.browser = browser;
            existing.last_seen = now;
            existing.count = existing.count.saturating_add(1);
            existing.clone()
        } else {
            let v = StoredVisitor {
                id: id.clone(),
                address,
                browser,
                first_seen: now,
                last_seen: now,
                count: 1,
            };
            if self.data.unique.len() < MAX_UNIQUE_VISITORS {
                self.data.unique.insert(id.clone(), v.clone());
            }
            v
        };

        let mut recent = self.data.recent.take().unwrap_or_default();
        recent.retain(|r| r.id != id);
        recent.insert(0, entry);
        if recent.len() > MAX_RECENT_VISITORS {
            recent.truncate(MAX_RECENT_VISITORS);
        }
        self.data.recent = Some(recent);
        self.dirty = true;
    }

    /// Deferred 90s expiry sweep; returns active visitor count.
    pub fn active_visitor_count(&mut self, now: UtcTime) -> usize {
        let cutoff = now.minus_duration(PRESENCE_WINDOW);
        self.active.retain(|_, seen| *seen >= cutoff);
        self.active.len()
    }

    pub fn stats(&mut self, now: UtcTime) -> VisitorStats {
        let active_visitors = self.active_visitor_count(now);
        let recent = self.data.recent.as_ref().map(|items| {
            items
                .iter()
                .take(MAX_RECENT_VISITORS)
                .map(|v| VisitorView {
                    browser: v.browser.clone(),
                    address: v.address.clone(),
                    first_seen: v.first_seen,
                    last_seen: v.last_seen,
                    count: v.count,
                })
                .collect()
        });
        VisitorStats {
            total_visits: self.data.total_visits,
            unique_visitors: self.data.unique.len(),
            active_visitors,
            recent,
            notice: Some(VISITOR_NOTICE),
        }
    }

    pub fn clear(&mut self) {
        self.data = VisitorFile::default();
        self.dirty = true;
    }

    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Serializes dirty state for lock-free disk writes.
    pub fn take_dirty_json(&mut self, force: bool) -> std::io::Result<Option<(PathBuf, Vec<u8>)>> {
        if !force && !self.dirty {
            return Ok(None);
        }
        let json = serde_json::to_vec(&self.data)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        self.dirty = false;
        Ok(Some((self.path.clone(), json)))
    }

    pub fn flush(&mut self, force: bool) -> std::io::Result<()> {
        if let Some((path, json)) = self.take_dirty_json(force)? {
            atomic_write_0600(&path, &json, true)?;
        }
        Ok(())
    }
}

pub fn atomic_write_0600(path: &Path, data: &[u8], mkdir_parent: bool) -> std::io::Result<()> {
    if mkdir_parent {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
    }
    let tmp = PathBuf::from(format!("{}.tmp", path.display()));
    {
        let mut opts = OpenOptions::new();
        opts.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts.open(&tmp)?;
        file.write_all(data)?;
        file.flush()?;
    }
    fs::rename(&tmp, path)
}

#[inline]
fn contains_ascii_ci(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    if haystack.len() < needle.len() {
        return false;
    }
    haystack
        .windows(needle.len())
        .any(|w| w.eq_ignore_ascii_case(needle))
}

#[inline]
pub fn synthetic_visitor_ua(ua: &str) -> bool {
    let trimmed = ua.trim();
    if trimmed.is_empty() {
        return true;
    }
    let bytes = trimmed.as_bytes();
    SYNTHETIC_UA_MARKERS
        .iter()
        .any(|m| contains_ascii_ci(bytes, m.as_bytes()))
}

/// Extracts client IP honoring `CF-Connecting-IP` ONLY when peer is `@`, empty, or loopback.
pub fn request_client_ip(remote_addr: &str, cf_connecting_ip: Option<&str>) -> String {
    let remote = split_host(remote_addr);
    let parsed_remote: Option<IpAddr> = remote.parse().ok();
    let trusted_proxy = remote.is_empty()
        || remote == "@"
        || parsed_remote.is_some_and(|ip| ip.is_loopback());
    if trusted_proxy {
        if let Some(cf_ip) = cf_connecting_ip.map(str::trim).filter(|s| !s.is_empty()) {
            if let Ok(parsed) = cf_ip.parse::<IpAddr>() {
                return parsed.to_string();
            }
        }
    }
    remote.to_owned()
}

fn split_host(remote_addr: &str) -> &str {
    let s = remote_addr.trim();
    if let Some(rest) = s.strip_prefix('[') {
        if let Some(idx) = rest.find(']') {
            return &rest[..idx];
        }
    }
    if let Some((host, port)) = s.rsplit_once(':') {
        if !host.contains(':') && port.bytes().all(|b| b.is_ascii_digit()) {
            return host;
        }
    }
    s
}

/// Lowercase hex `SHA-256(ip + "\0" + ua)` truncated to 16 hex characters.
pub fn visitor_id(ip: &str, ua: &str) -> String {
    let mut input = Vec::with_capacity(ip.len() + 1 + ua.len());
    input.extend_from_slice(ip.as_bytes());
    input.push(0);
    input.extend_from_slice(ua.as_bytes());
    let hash = digest(&SHA256, &input);
    to_lower_hex(&hash.as_ref()[..8])
}

pub fn mask_ip(host: &str) -> String {
    if host.is_empty() {
        return "unknown".to_owned();
    }
    if host == "127.0.0.1" || host == "::1" || host.eq_ignore_ascii_case("localhost") {
        return "localhost".to_owned();
    }
    match host.parse::<IpAddr>() {
        Ok(IpAddr::V4(v4)) => {
            let o = v4.octets();
            format!("{}.{}.\u{00d7}.\u{00d7}", o[0], o[1])
        }
        Ok(IpAddr::V6(v6)) => {
            if let Some(v4) = v6.to_ipv4_mapped() {
                let o = v4.octets();
                format!("{}.{}.\u{00d7}.\u{00d7}", o[0], o[1])
            } else {
                let s = v6.to_string();
                let mut parts = s.split(':');
                match (parts.next(), parts.next()) {
                    (Some(p0), Some(p1)) => format!("{p0}:{p1}::\u{2026}"),
                    _ => "ipv6\u{2026}".to_owned(),
                }
            }
        }
        Err(_) => {
            if host.len() > 8 {
                format!("{}\u{2026}", &host[..4])
            } else {
                host.to_owned()
            }
        }
    }
}

pub fn browser_name(ua: &str) -> &'static str {
    if ua.is_empty() {
        "unknown client"
    } else if ua.contains("Firefox/") {
        "Firefox"
    } else if ua.contains("Edg/") {
        "Edge"
    } else if ua.contains("Chrome/") || ua.contains("Chromium/") {
        "Chrome/Chromium"
    } else if ua.contains("Safari/") {
        "Safari"
    } else if ua.contains("curl/") {
        "curl"
    } else if ua.contains("Wget/") {
        "wget"
    } else {
        "other client"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_all_synthetic_markers_including_biscuit_bench() {
        assert!(synthetic_visitor_ua(""));
        assert!(synthetic_visitor_ua("  "));
        for marker in SYNTHETIC_UA_MARKERS {
            let ua = format!("Mozilla/5.0 {marker} test");
            assert!(synthetic_visitor_ua(&ua), "expected filtered: {marker}");
        }
        assert!(synthetic_visitor_ua("biscuit-bench/1.0"));
        assert!(!synthetic_visitor_ua(
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/605.1.15 Safari/605.1.15"
        ));
    }

    #[test]
    fn enforces_cf_connecting_ip_trust_rule() {
        assert_eq!(request_client_ip("@", Some("203.0.113.10")), "203.0.113.10");
        assert_eq!(
            request_client_ip("127.0.0.1:54321", Some("203.0.113.10")),
            "203.0.113.10"
        );
        assert_eq!(
            request_client_ip("[::1]:1234", Some("2001:db8::1")),
            "2001:db8::1"
        );
        // Untrusted LAN peer cannot spoof CF-Connecting-IP.
        assert_eq!(
            request_client_ip("192.168.1.50:4444", Some("203.0.113.10")),
            "192.168.1.50"
        );
        // Invalid CF-Connecting-IP falls back to remote.
        assert_eq!(request_client_ip("@", Some("not-an-ip")), "@");
    }

    #[test]
    fn masks_ips_and_hashes_id_properly() {
        assert_eq!(mask_ip(""), "unknown");
        assert_eq!(mask_ip("127.0.0.1"), "localhost");
        assert_eq!(mask_ip("203.0.113.5"), "203.0.×.×");
        assert_eq!(mask_ip("::ffff:203.0.113.5"), "203.0.×.×");
        assert_eq!(mask_ip("2001:db8:1::1"), "2001:db8::…");
        assert_eq!(visitor_id("203.0.113.5", "Mozilla/5.0").len(), 16);
    }

    #[test]
    fn presence_window_sweeps_on_count() {
        let mut tracker = VisitorTracker::load("/tmp/rust-biscuit-nonexistent-visits.json");
        let ua = "Mozilla/5.0 Firefox/130.0";
        tracker.record_visit("@", Some("203.0.113.9"), ua);
        assert_eq!(tracker.data.total_visits, 1);
        assert_eq!(tracker.data.unique.len(), 1);
        assert_eq!(tracker.active_visitor_count(UtcTime::now()), 1);

        // Manually age out past 90s.
        let old = UtcTime::now().minus_duration(Duration::from_secs(91));
        for v in tracker.active.values_mut() {
            *v = old;
        }
        assert_eq!(tracker.active_visitor_count(UtcTime::now()), 0);
    }
}
