use std::fmt;
use std::fs;
use std::path::Path;

use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use serde::Deserialize;

/// Parsed Cloudflare Tunnel credentials from `--token-file`.
///
/// Never logs or formats raw secrets in `Debug`/`Display`.
#[derive(Clone)]
pub struct TunnelToken {
    pub account_tag: String,
    pub tunnel_id: [u8; 16],
    pub tunnel_secret: Vec<u8>,
    pub endpoint: Option<String>,
}

impl fmt::Debug for TunnelToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TunnelToken")
            .field("account_tag", &self.account_tag)
            .field("tunnel_id", &format_uuid(&self.tunnel_id))
            .field("tunnel_secret_len", &self.tunnel_secret.len())
            .field("endpoint", &self.endpoint)
            .finish()
    }
}

#[derive(Deserialize)]
struct RawToken {
    a: String,
    t: String,
    s: String,
    #[serde(default)]
    e: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenError {
    Io(String),
    Base64(String),
    Json(String),
    InvalidUuid(String),
    InvalidSecret(String),
    EmptyField(&'static str),
}

impl fmt::Display for TokenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "failed to read token file: {e}"),
            Self::Base64(e) => write!(f, "invalid base64 token envelope: {e}"),
            Self::Json(e) => write!(f, "invalid token JSON: {e}"),
            Self::InvalidUuid(e) => write!(f, "invalid tunnel UUID: {e}"),
            Self::InvalidSecret(e) => write!(f, "invalid base64 tunnel secret: {e}"),
            Self::EmptyField(field) => write!(f, "token field '{field}' is empty"),
        }
    }
}

impl std::error::Error for TokenError {}

impl TunnelToken {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, TokenError> {
        let contents = fs::read_to_string(path).map_err(|e| TokenError::Io(e.to_string()))?;
        Self::parse(&contents)
    }

    /// Parses a base64.StdEncoding-encoded JSON token `{a, t, s, e}`.
    pub fn parse(encoded: &str) -> Result<Self, TokenError> {
        let trimmed = encoded.trim();
        let json_bytes = STANDARD
            .decode(trimmed)
            .map_err(|e| TokenError::Base64(e.to_string()))?;
        let raw: RawToken =
            serde_json::from_slice(&json_bytes).map_err(|e| TokenError::Json(e.to_string()))?;

        if raw.a.is_empty() {
            return Err(TokenError::EmptyField("a"));
        }
        let tunnel_id = parse_uuid(&raw.t)?;
        let tunnel_secret = STANDARD
            .decode(raw.s.trim())
            .map_err(|e| TokenError::InvalidSecret(e.to_string()))?;
        if tunnel_secret.is_empty() {
            return Err(TokenError::EmptyField("s"));
        }
        let endpoint = raw.e.filter(|s| !s.is_empty());

        Ok(Self {
            account_tag: raw.a,
            tunnel_id,
            tunnel_secret,
            endpoint,
        })
    }

    pub fn tunnel_id_string(&self) -> String {
        format_uuid(&self.tunnel_id)
    }
}

/// Parses a standard hyphenated RFC 4122 UUID into big-endian bytes.
pub fn parse_uuid(s: &str) -> Result<[u8; 16], TokenError> {
    let bytes = s.as_bytes();
    if bytes.len() != 36
        || bytes[8] != b'-'
        || bytes[13] != b'-'
        || bytes[18] != b'-'
        || bytes[23] != b'-'
    {
        return Err(TokenError::InvalidUuid(s.to_owned()));
    }
    let mut out = [0u8; 16];
    let mut hex_idx = 0usize;
    let mut out_idx = 0usize;
    while hex_idx < 36 {
        if bytes[hex_idx] == b'-' {
            hex_idx += 1;
            continue;
        }
        let hi = hex_nibble(bytes[hex_idx]).ok_or_else(|| TokenError::InvalidUuid(s.to_owned()))?;
        let lo =
            hex_nibble(bytes[hex_idx + 1]).ok_or_else(|| TokenError::InvalidUuid(s.to_owned()))?;
        out[out_idx] = (hi << 4) | lo;
        out_idx += 1;
        hex_idx += 2;
    }
    Ok(out)
}

pub fn format_uuid(uuid: &[u8; 16]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(36);
    for (i, &b) in uuid.iter().enumerate() {
        if matches!(i, 4 | 6 | 8 | 10) {
            s.push('-');
        }
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_standard_padded_token_with_endpoint() {
        let json = r#"{"a":"acct123","t":"11223344-5566-7788-99aa-bbccddeeff00","s":"AQIDBAU=","e":"us"}"#;
        let encoded = format!("  {}\n", STANDARD.encode(json.as_bytes()));
        let token = TunnelToken::parse(&encoded).unwrap();
        assert_eq!(token.account_tag, "acct123");
        assert_eq!(
            token.tunnel_id,
            [
                0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee,
                0xff, 0x00
            ]
        );
        assert_eq!(token.tunnel_secret, vec![1, 2, 3, 4, 5]);
        assert_eq!(token.endpoint.as_deref(), Some("us"));
        assert_eq!(
            token.tunnel_id_string(),
            "11223344-5566-7788-99aa-bbccddeeff00"
        );
        let dbg = format!("{token:?}");
        assert!(!dbg.contains("AQIDBAU"));
    }

    #[test]
    fn omits_empty_endpoint_and_rejects_unpadded() {
        let json = r#"{"a":"acct1","t":"00000000-0000-0000-0000-000000000001","s":"AA=="}"#;
        let padded = STANDARD.encode(json.as_bytes());
        assert!(padded.ends_with('='));
        let token = TunnelToken::parse(&padded).unwrap();
        assert_eq!(token.endpoint, None);
        assert_eq!(token.tunnel_secret, vec![0]);

        let unpadded = padded.trim_end_matches('=');
        assert!(matches!(
            TunnelToken::parse(unpadded),
            Err(TokenError::Base64(_))
        ));
    }

    #[test]
    fn rejects_bad_uuid_and_empty_fields() {
        assert!(parse_uuid("not-a-uuid").is_err());
        let bad = STANDARD.encode(r#"{"a":"","t":"00000000-0000-0000-0000-000000000001","s":"AA=="}"#);
        assert_eq!(TunnelToken::parse(&bad).unwrap_err(), TokenError::EmptyField("a"));
    }
}
