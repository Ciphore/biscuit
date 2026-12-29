//! Embedded static HTML assets, SHA-256 ETags, startup gzip level-9 compression,
//! and exact `Accept-Encoding` negotiation per `SITE_CONTRACT.md`.

use std::io::Write;

use bytes::Bytes;
use flate2::write::GzEncoder;
use flate2::Compression;
use http::StatusCode;
use ring::digest::{digest, SHA256};

use crate::cf_tunnel::http2::FastH2Response;

const INDEX_HTML_RAW: &[u8] = include_bytes!("../../../server/static/index.html");
const INDEX_HTML_BR: &[u8] = include_bytes!("../../../server/static/index.html.br");
const BUILD_STORY_RAW: &[u8] = include_bytes!("../../../server/static/build-story.html");
const BUILD_STORY_BR: &[u8] = include_bytes!("../../../server/static/build-story.html.br");
const ROBOTS_TXT_RAW: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/robots.txt"));
const SITEMAP_XML_RAW: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/sitemap.xml"));
const FAVICON_SVG_RAW: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/favicon.svg"));
const OG_PNG_RAW: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/og.png"));

pub struct StaticAsset {
    pub raw: Bytes,
    pub br: Bytes,
    pub gz: Bytes,
    pub etag: String,
    pub h2_raw: FastH2Response,
    pub h2_br: FastH2Response,
    pub h2_gz: FastH2Response,
    pub h2_304: FastH2Response,
}

pub struct SeoAsset {
    pub raw: Bytes,
    pub content_type: &'static str,
    pub cache_control: &'static str,
    pub etag: String,
    pub h2_raw: FastH2Response,
    pub h2_304: FastH2Response,
}

impl SeoAsset {
    pub fn from_bytes(
        raw: Bytes,
        content_type: &'static str,
        cache_control: &'static str,
    ) -> Self {
        let sum = digest(&SHA256, &raw);
        let etag = format!("\"{}\"", to_lower_hex(sum.as_ref()));
        let etag_b = etag.as_bytes();
        let cl = raw.len().to_string();

        let h2_304 = FastH2Response::from_static_pairs(
            StatusCode::NOT_MODIFIED,
            &[
                ("Content-Type", content_type.as_bytes()),
                ("Cache-Control", cache_control.as_bytes()),
                ("ETag", etag_b),
                ("X-Content-Type-Options", b"nosniff"),
            ],
            Bytes::new(),
        );
        let h2_raw = FastH2Response::from_static_pairs(
            StatusCode::OK,
            &[
                ("Content-Type", content_type.as_bytes()),
                ("Cache-Control", cache_control.as_bytes()),
                ("ETag", etag_b),
                ("X-Content-Type-Options", b"nosniff"),
                ("Content-Length", cl.as_bytes()),
            ],
            raw.clone(),
        );

        Self {
            raw,
            content_type,
            cache_control,
            etag,
            h2_raw,
            h2_304,
        }
    }

    #[inline]
    pub fn is_present(&self) -> bool {
        !self.raw.is_empty()
    }

    #[inline]
    pub fn select_h2(&self, if_none_match: Option<&str>, is_head: bool) -> FastH2Response {
        if let Some(inm) = if_none_match {
            if inm == self.etag {
                return self.h2_304.clone();
            }
        }
        if is_head {
            self.h2_raw.with_empty_body()
        } else {
            self.h2_raw.clone()
        }
    }
}

pub struct StaticAssets {
    pub index: StaticAsset,
    pub build_story: StaticAsset,
    pub robots: SeoAsset,
    pub sitemap: SeoAsset,
    pub favicon: SeoAsset,
    pub og_png: SeoAsset,
}

impl StaticAssets {
    pub fn load() -> Self {
        Self {
            index: StaticAsset::from_embedded(INDEX_HTML_RAW, INDEX_HTML_BR),
            build_story: StaticAsset::from_embedded(BUILD_STORY_RAW, BUILD_STORY_BR),
            robots: SeoAsset::from_bytes(
                Bytes::from_static(ROBOTS_TXT_RAW),
                "text/plain; charset=utf-8",
                "public, max-age=3600",
            ),
            sitemap: SeoAsset::from_bytes(
                Bytes::from_static(SITEMAP_XML_RAW),
                "application/xml; charset=utf-8",
                "public, max-age=3600",
            ),
            favicon: SeoAsset::from_bytes(
                Bytes::from_static(FAVICON_SVG_RAW),
                "image/svg+xml",
                "public, max-age=86400",
            ),
            og_png: SeoAsset::from_bytes(
                Bytes::from_static(OG_PNG_RAW),
                "image/png",
                "public, max-age=86400",
            ),
        }
    }
}

impl StaticAsset {
    fn from_embedded(raw: &'static [u8], br: &'static [u8]) -> Self {
        let sum = digest(&SHA256, raw);
        let etag = format!("\"{}\"", to_lower_hex(sum.as_ref()));
        let gz = Bytes::from(gzip_best(raw));
        let raw_b = Bytes::from_static(raw);
        let br_b = Bytes::from_static(br);
        let etag_b = etag.as_bytes();

        let h2_304 = FastH2Response::from_static_pairs(
            StatusCode::NOT_MODIFIED,
            &[
                ("Content-Type", b"text/html; charset=utf-8"),
                ("Cache-Control", b"public, max-age=60"),
                ("ETag", etag_b),
                ("Vary", b"Accept-Encoding"),
                ("X-Content-Type-Options", b"nosniff"),
            ],
            Bytes::new(),
        );
        let raw_cl = raw_b.len().to_string();
        let h2_raw = FastH2Response::from_static_pairs(
            StatusCode::OK,
            &[
                ("Content-Type", b"text/html; charset=utf-8"),
                ("Cache-Control", b"public, max-age=60"),
                ("ETag", etag_b),
                ("Vary", b"Accept-Encoding"),
                ("X-Content-Type-Options", b"nosniff"),
                ("Content-Length", raw_cl.as_bytes()),
            ],
            raw_b.clone(),
        );
        let br_cl = br_b.len().to_string();
        let h2_br = FastH2Response::from_static_pairs(
            StatusCode::OK,
            &[
                ("Content-Type", b"text/html; charset=utf-8"),
                ("Cache-Control", b"public, max-age=60"),
                ("ETag", etag_b),
                ("Vary", b"Accept-Encoding"),
                ("X-Content-Type-Options", b"nosniff"),
                ("Content-Encoding", b"br"),
                ("Content-Length", br_cl.as_bytes()),
            ],
            br_b.clone(),
        );
        let gz_cl = gz.len().to_string();
        let h2_gz = FastH2Response::from_static_pairs(
            StatusCode::OK,
            &[
                ("Content-Type", b"text/html; charset=utf-8"),
                ("Cache-Control", b"public, max-age=60"),
                ("ETag", etag_b),
                ("Vary", b"Accept-Encoding"),
                ("X-Content-Type-Options", b"nosniff"),
                ("Content-Encoding", b"gzip"),
                ("Content-Length", gz_cl.as_bytes()),
            ],
            gz.clone(),
        );

        Self {
            raw: raw_b,
            br: br_b,
            gz,
            etag,
            h2_raw,
            h2_br,
            h2_gz,
            h2_304,
        }
    }

    #[inline]
    pub fn select_h2(&self, accept_encoding: Option<&str>, is_head: bool) -> FastH2Response {
        let base = if let Some(ae) = accept_encoding {
            if accepts_encoding(ae, "br") && !self.br.is_empty() {
                &self.h2_br
            } else if accepts_encoding(ae, "gzip") && !self.gz.is_empty() {
                &self.h2_gz
            } else {
                &self.h2_raw
            }
        } else {
            &self.h2_raw
        };
        if is_head {
            base.with_empty_body()
        } else {
            base.clone()
        }
    }

    pub fn select(&self, accept_encoding: Option<&str>) -> (&'static str, Bytes) {
        if let Some(ae) = accept_encoding {
            if accepts_encoding(ae, "br") && !self.br.is_empty() {
                return ("br", self.br.clone());
            }
            if accepts_encoding(ae, "gzip") && !self.gz.is_empty() {
                return ("gzip", self.gz.clone());
            }
        }
        ("", self.raw.clone())
    }
}

/// Compresses bytes once using gzip level 9 (`BestCompression`).
pub fn gzip_best(input: &[u8]) -> Vec<u8> {
    let mut enc = GzEncoder::new(Vec::with_capacity(input.len() / 3), Compression::best());
    let _ = enc.write_all(input);
    enc.finish().unwrap_or_default()
}

/// Implements exact `acceptsEncoding` logic from `SITE_CONTRACT.md` §1.4:
/// - Case-sensitive token match (`"br"`, `"gzip"`) or `"*"`.
/// - Rejects any token carrying `q=0`, `q=0.0`, `q=0.00`, or `q=0.000`.
pub fn accepts_encoding(header_val: &str, target: &str) -> bool {
    for part in header_val.split(',') {
        let mut fields = part.split(';');
        let name = fields.next().unwrap_or("").trim();
        if name != target && name != "*" {
            continue;
        }
        let mut rejected = false;
        for param in fields {
            let p = param.trim();
            if matches!(p, "q=0" | "q=0.0" | "q=0.00" | "q=0.000") {
                rejected = true;
                break;
            }
        }
        if !rejected {
            return true;
        }
    }
    false
}

pub fn to_lower_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accept_encoding_honors_q_zero_and_case() {
        assert!(accepts_encoding("gzip, deflate, br", "br"));
        assert!(!accepts_encoding("gzip, br;q=0", "br"));
        assert!(!accepts_encoding("br;q=0.000, gzip;q=1.0", "br"));
        assert!(accepts_encoding("br;q=0.000, gzip;q=1.0", "gzip"));
        assert!(accepts_encoding("*", "gzip"));
        assert!(!accepts_encoding("*;q=0", "gzip"));
        assert!(!accepts_encoding("GZIP", "gzip"));
    }

    #[test]
    fn loads_embedded_assets_with_quoted_sha256_etag() {
        let assets = StaticAssets::load();
        assert!(assets.index.raw.len() > 10_000);
        assert!(assets.index.br.len() < assets.index.raw.len());
        assert!(assets.index.gz.len() < assets.index.raw.len());
        assert!(assets.index.etag.starts_with('"') && assets.index.etag.ends_with('"'));
        assert_eq!(assets.index.etag.len(), 66);

        let (enc, body) = assets.index.select(Some("gzip, br"));
        assert_eq!(enc, "br");
        assert_eq!(body.len(), assets.index.br.len());

        let (enc, body) = assets.index.select(Some("br;q=0, gzip"));
        assert_eq!(enc, "gzip");
        assert_eq!(body.len(), assets.index.gz.len());

        let (enc, body) = assets.index.select(Some("br;q=0, gzip;q=0"));
        assert_eq!(enc, "");
        assert_eq!(body.len(), assets.index.raw.len());
    }
}
