//! Zero-dependency RFC 3339 UTC timestamp formatting/parsing and Go-compatible rounding.
//!
//! Preserves Go `time.Time` JSON quirks required by `SITE_CONTRACT.md`:
//! - Zero timestamps serialize as `"0001-01-01T00:00:00Z"`.
//! - `truncate_sec()` truncates to whole seconds.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Unix timestamp (seconds) corresponding to Go's zero `time.Time` (`0001-01-01T00:00:00Z`).
pub const ZERO_UNIX_SECS: i64 = -62_135_596_800;

/// UTC timestamp stored as nanoseconds relative to the Unix epoch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct UtcTime {
    pub secs: i64,
    pub nanos: u32,
}

impl Default for UtcTime {
    fn default() -> Self {
        Self::ZERO
    }
}

impl UtcTime {
    pub const ZERO: Self = Self {
        secs: ZERO_UNIX_SECS,
        nanos: 0,
    };

    pub fn now() -> Self {
        match SystemTime::now().duration_since(UNIX_EPOCH) {
            Ok(d) => Self {
                secs: d.as_secs() as i64,
                nanos: d.subsec_nanos(),
            },
            Err(e) => {
                let d = e.duration();
                if d.subsec_nanos() == 0 {
                    Self {
                        secs: -(d.as_secs() as i64),
                        nanos: 0,
                    }
                } else {
                    Self {
                        secs: -(d.as_secs() as i64) - 1,
                        nanos: 1_000_000_000 - d.subsec_nanos(),
                    }
                }
            }
        }
    }

    pub fn from_system_time(t: SystemTime) -> Self {
        match t.duration_since(UNIX_EPOCH) {
            Ok(d) => Self {
                secs: d.as_secs() as i64,
                nanos: d.subsec_nanos(),
            },
            Err(_) => Self::ZERO,
        }
    }

    pub fn is_zero(&self) -> bool {
        self.secs == ZERO_UNIX_SECS && self.nanos == 0
    }

    pub fn truncate_sec(&self) -> Self {
        Self {
            secs: self.secs,
            nanos: 0,
        }
    }

    pub fn saturating_sub_secs(&self, other: Self) -> f64 {
        let ds = (self.secs - other.secs) as f64;
        let dn = (self.nanos as f64 - other.nanos as f64) / 1e9;
        ds + dn
    }

    pub fn minus_duration(&self, d: Duration) -> Self {
        let sub_secs = d.as_secs() as i64;
        let sub_nanos = d.subsec_nanos();
        if self.nanos >= sub_nanos {
            Self {
                secs: self.secs - sub_secs,
                nanos: self.nanos - sub_nanos,
            }
        } else {
            Self {
                secs: self.secs - sub_secs - 1,
                nanos: 1_000_000_000 + self.nanos - sub_nanos,
            }
        }
    }

    /// Formats as RFC 3339 UTC matching Go's `time.RFC3339Nano` trimming trailing zeros.
    pub fn to_rfc3339(&self) -> String {
        if self.is_zero() {
            return "0001-01-01T00:00:00Z".to_owned();
        }
        let days = self.secs.div_euclid(86_400);
        let sod = self.secs.rem_euclid(86_400);
        let (year, month, day) = civil_from_days(days);
        let hour = sod / 3600;
        let min = (sod % 3600) / 60;
        let sec = sod % 60;
        if self.nanos == 0 {
            format!("{year:04}-{month:02}-{day:02}T{hour:02}:{min:02}:{sec:02}Z")
        } else {
            let mut frac = format!("{:09}", self.nanos);
            while frac.ends_with('0') {
                frac.pop();
            }
            format!("{year:04}-{month:02}-{day:02}T{hour:02}:{min:02}:{sec:02}.{frac}Z")
        }
    }

    /// Formats truncated to whole seconds (`"YYYY-MM-DDTHH:MM:SSZ"` or `"0001-01-01T00:00:00Z"`).
    pub fn to_rfc3339_sec(&self) -> String {
        self.truncate_sec().to_rfc3339()
    }

    /// Parses RFC 3339 timestamps emitted by Go (`Z` or `±HH:MM`, optional fractional seconds).
    pub fn parse_rfc3339(s: &str) -> Option<Self> {
        let s = s.trim();
        let b = s.as_bytes();
        if b.len() < 20 || b[4] != b'-' || b[7] != b'-' || (b[10] != b'T' && b[10] != b't' && b[10] != b' ') {
            return None;
        }
        let year: i64 = s[0..4].parse().ok()?;
        let month: u32 = s[5..7].parse().ok()?;
        let day: u32 = s[8..10].parse().ok()?;
        if b[13] != b':' || b[16] != b':' {
            return None;
        }
        let hour: i64 = s[11..13].parse().ok()?;
        let min: i64 = s[14..16].parse().ok()?;
        let sec: i64 = s[17..19].parse().ok()?;
        if !(1..=12).contains(&month) || !(1..=31).contains(&day) || hour > 23 || min > 59 || sec > 59 {
            return None;
        }
        let mut idx = 19;
        let mut nanos = 0u32;
        if idx < b.len() && b[idx] == b'.' {
            idx += 1;
            let start = idx;
            while idx < b.len() && b[idx].is_ascii_digit() {
                idx += 1;
            }
            let frac = &s[start..idx];
            if !frac.is_empty() {
                let mut val = 0u32;
                let mut scale = 100_000_000u32;
                for ch in frac.bytes().take(9) {
                    val += ((ch - b'0') as u32) * scale;
                    scale /= 10;
                }
                nanos = val;
            }
        }
        let tz = &s[idx..];
        let offset_secs: i64 = if tz == "Z" || tz == "z" {
            0
        } else if tz.len() == 6 && (tz.starts_with('+') || tz.starts_with('-')) && &tz[3..4] == ":" {
            let sign = if tz.starts_with('+') { 1 } else { -1 };
            let oh: i64 = tz[1..3].parse().ok()?;
            let om: i64 = tz[4..6].parse().ok()?;
            sign * (oh * 3600 + om * 60)
        } else {
            return None;
        };

        let days = days_from_civil(year, month, day);
        let secs = days * 86_400 + hour * 3600 + min * 60 + sec - offset_secs;
        Some(Self { secs, nanos })
    }
}

/// Howard Hinnant's `civil_from_days` algorithm (UTC proleptic Gregorian).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    (y, m as u32, d as u32)
}

/// Inverse of `civil_from_days`.
fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400) as u64;
    let m = m as u64;
    let d = d as u64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + (doe as i64) - 719_468
}

/// Serde helper for Go-style RFC 3339 timestamps (serializes zero as `0001-01-01T00:00:00Z`).
pub mod serde_rfc3339 {
    use super::UtcTime;
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(val: &UtcTime, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&val.to_rfc3339())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<UtcTime, D::Error> {
        let raw = Option::<String>::deserialize(d)?;
        match raw {
            Some(ref text) if !text.is_empty() => Ok(UtcTime::parse_rfc3339(text).unwrap_or(UtcTime::ZERO)),
            _ => Ok(UtcTime::ZERO),
        }
    }
}

/// Serde helper for RFC 3339 timestamps truncated to whole seconds.
pub mod serde_rfc3339_sec {
    use super::UtcTime;
    use serde::{Deserializer, Serializer};

    pub fn serialize<S: Serializer>(val: &UtcTime, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&val.to_rfc3339_sec())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<UtcTime, D::Error> {
        super::serde_rfc3339::deserialize(d)
    }
}

/// Matches Go's `roundTo(value, quantum)` helper from `server/main.go`.
pub fn round_to(value: f64, quantum: f64) -> f64 {
    if !value.is_finite() || quantum <= 0.0 {
        return 0.0;
    }
    let rounded = (value / quantum).round() * quantum;
    let places = (-quantum.log10()).ceil() as i32;
    if (0..=6).contains(&places) {
        let factor = 10f64.powi(places);
        let norm = (rounded * factor).round() / factor;
        if norm == 0.0 { 0.0 } else { norm }
    } else if rounded == 0.0 {
        0.0
    } else {
        rounded
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrips_rfc3339_and_zero_time() {
        assert_eq!(UtcTime::ZERO.to_rfc3339(), "0001-01-01T00:00:00Z");
        let parsed_zero = UtcTime::parse_rfc3339("0001-01-01T00:00:00Z").unwrap();
        assert!(parsed_zero.is_zero());

        let sample = "2026-12-28T23:59:59.123456Z";
        let t = UtcTime::parse_rfc3339(sample).unwrap();
        assert_eq!(t.to_rfc3339(), sample);
        assert_eq!(t.to_rfc3339_sec(), "2026-12-28T23:59:59Z");

        let with_tz = UtcTime::parse_rfc3339("2026-12-28T16:00:00-08:00").unwrap();
        assert_eq!(with_tz.to_rfc3339(), "2026-12-29T00:00:00Z");
    }

    #[test]
    fn rounds_to_quantum_without_neg_zero() {
        assert_eq!(round_to(12.3456, 0.1), 12.3);
        assert_eq!(round_to(12.3456, 0.01), 12.35);
        assert_eq!(round_to(456.7, 1.0), 457.0);
        assert_eq!(round_to(-0.001, 0.1).to_bits(), 0.0f64.to_bits());
    }
}
