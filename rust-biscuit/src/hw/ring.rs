//! IS31FL3236A 12-segment RGB LED ring driver, pattern engine, rate limiter,
//! and atomic `echo-site-ring.json` persistence matching `SITE_CONTRACT.md` §4.

use std::collections::HashMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use http::StatusCode;
use serde::{Deserialize, Serialize};
use tokio::sync::{watch, Mutex};
use tokio::time::sleep;

use crate::cf_tunnel::http2::FastH2Response;
use crate::site::timeutil::{serde_rfc3339, UtcTime};
use crate::site::visitors::atomic_write_0600;

pub const DEFAULT_RING_FRAME_PATH: &str = "/sys/bus/i2c/devices/0-003f/frame";
pub const DEFAULT_RING_I2C_PATH: &str = "/dev/i2c-0";
pub const DEFAULT_RING_LEDS_ROOT: &str = "/sys/class/leds";
pub const IS31FL3236_ADDR: u16 = 0x3f;
#[cfg(target_os = "linux")]
const I2C_SLAVE_FORCE: libc::Ioctl = 0x0706;

pub const MAX_RING_PWM: u32 = 223; // 0xdf ceiling
pub const RING_GLOBAL_LIMIT: Duration = Duration::from_millis(100);
pub const RING_PER_IP_LIMIT: Duration = Duration::from_millis(350);

pub const RING_PATTERN_CYCLE: [&str; 9] = [
    "solid", "spin", "comet", "chase", "breathe", "pulse", "wave", "aurora", "rainbow",
];

pub const RING_COLOR_CYCLE: [&str; 8] = [
    "#00ff00", "#00e5ff", "#0000ff", "#7a00ff", "#ff00a8", "#ff0000", "#ff6a00", "#ffffff",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RingState {
    #[serde(default)]
    pub color: String,
    #[serde(rename = "secondaryColor", default, skip_serializing_if = "String::is_empty")]
    pub secondary_color: String,
    #[serde(default)]
    pub pattern: String,
    #[serde(default, skip_serializing_if = "is_zero_i32")]
    pub brightness: i32,
    #[serde(default, skip_serializing_if = "is_zero_f64")]
    pub speed: f64,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub direction: String,
    #[serde(rename = "setBy", default, skip_serializing_if = "String::is_empty")]
    pub set_by: String,
    #[serde(rename = "updatedAt", default, with = "serde_rfc3339")]
    pub updated_at: UtcTime,
    #[serde(default)]
    pub changes: u64,
    #[serde(default)]
    pub supported: bool,
}

fn is_zero_i32(v: &i32) -> bool {
    *v == 0
}

fn is_zero_f64(v: &f64) -> bool {
    *v == 0.0
}

impl Default for RingState {
    fn default() -> Self {
        Self {
            color: String::new(),
            secondary_color: String::new(),
            pattern: "spin".to_owned(),
            brightness: 100,
            speed: 1.0,
            direction: "clockwise".to_owned(),
            set_by: String::new(),
            updated_at: UtcTime::ZERO,
            changes: 0,
            supported: false,
        }
    }
}

impl RingState {
    pub fn pulse_copy(&self) -> Self {
        let mut c = self.clone();
        c.set_by.clear();
        c
    }
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct RingRequest {
    #[serde(default)]
    pub color: String,
    #[serde(rename = "secondaryColor", default)]
    pub secondary_color: String,
    #[serde(default)]
    pub pattern: String,
    #[serde(default)]
    pub brightness: i32,
    #[serde(default)]
    pub speed: f64,
    #[serde(default)]
    pub direction: String,
}

#[derive(Debug, Clone)]
pub enum RingWriteError {
    RateLimited {
        retry_after_ms: i64,
        retry_after_secs: i64,
    },
    Unsupported(&'static str),
    Validation(&'static str),
    Io(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RingBackendKind {
    None,
    Frame,
    I2c,
    Sysfs,
}

impl RingBackendKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Frame => "frame",
            Self::I2c => "i2c",
            Self::Sysfs => "sysfs",
        }
    }
}

struct HardwareWriter {
    kind: RingBackendKind,
    frame_path: PathBuf,
    i2c_file: Option<File>,
    leds_root: PathBuf,
    last_values: [u8; 37], // 1-indexed PWM registers 1..=36
    cache_valid: bool,
}

impl HardwareWriter {
    fn probe(frame_path: PathBuf, i2c_path: PathBuf, leds_root: PathBuf, exclusive: bool) -> Self {
        if frame_path.exists() {
            if exclusive {
                #[cfg(target_os = "linux")]
                {
                    let _ = std::process::Command::new("/system/bin/setprop")
                        .args(["ctl.stop", "ledcontroller"])
                        .output();
                }
            }
            if let Some(parent) = frame_path.parent() {
                let _ = fs::write(parent.join("boot_animation"), b"0");
            }
            return Self {
                kind: RingBackendKind::Frame,
                frame_path,
                i2c_file: None,
                leds_root,
                last_values: [0; 37],
                cache_valid: false,
            };
        }

        if let Some(file) = open_i2c_ring(&i2c_path) {
            return Self {
                kind: RingBackendKind::I2c,
                frame_path,
                i2c_file: Some(file),
                leds_root,
                last_values: [0; 37],
                cache_valid: false,
            };
        }

        if leds_root.join("biscuit:ring:segment-00:red/brightness").exists() {
            return Self {
                kind: RingBackendKind::Sysfs,
                frame_path,
                i2c_file: None,
                leds_root,
                last_values: [0; 37],
                cache_valid: false,
            };
        }

        Self {
            kind: RingBackendKind::None,
            frame_path,
            i2c_file: None,
            leds_root,
            last_values: [0; 37],
            cache_valid: false,
        }
    }

    fn write_frame(&mut self, segments: &[[u8; 3]; 12]) -> Result<u32, String> {
        let mut values = [0u8; 37];
        let mut sum: u32 = 0;
        for (seg_idx, rgb) in segments.iter().enumerate() {
            for (color_idx, &val) in rgb.iter().enumerate() {
                let ch = ((seg_idx * 3 + color_idx + 3) % 36) + 1;
                values[ch] = val;
                sum += val as u32;
            }
        }

        match self.kind {
            RingBackendKind::None => Ok(0),
            RingBackendKind::Frame => {
                if let Some(parent) = self.frame_path.parent() {
                    let _ = fs::write(parent.join("boot_animation"), b"0");
                }
                let hex = format_frame_hex(segments);
                fs::write(&self.frame_path, hex.as_bytes()).map_err(|e| e.to_string())?;
                self.last_values = values;
                self.cache_valid = true;
                Ok(sum)
            }
            RingBackendKind::I2c => {
                if self.cache_valid && self.last_values[1..37] == values[1..37] {
                    return Ok(sum);
                }
                let Some(ref mut file) = self.i2c_file else {
                    return Err("i2c device closed".to_owned());
                };
                // Single 38-byte auto-increment burst: reg 0x01 + PWM[1..=36] + update reg 0x25 = 0x00.
                let mut burst = [0u8; 38];
                burst[0] = 0x01;
                burst[1..37].copy_from_slice(&values[1..37]);
                burst[37] = 0x00;
                use std::io::Write;
                file.write_all(&burst).map_err(|e| e.to_string())?;
                self.last_values = values;
                self.cache_valid = true;
                Ok(sum)
            }
            RingBackendKind::Sysfs => {
                for ch in 1..=36 {
                    if self.cache_valid && self.last_values[ch] == values[ch] {
                        continue;
                    }
                    let path = mainline_ring_led_path(&self.leds_root, ch);
                    fs::write(path, values[ch].to_string()).map_err(|e| e.to_string())?;
                }
                self.last_values = values;
                self.cache_valid = true;
                Ok(sum)
            }
        }
    }
}

#[cfg(target_os = "linux")]
fn open_i2c_ring(path: &Path) -> Option<File> {
    use std::os::unix::io::AsRawFd;
    let file = fs::OpenOptions::new().read(true).write(true).open(path).ok()?;
    let rc = unsafe { libc::ioctl(file.as_raw_fd(), I2C_SLAVE_FORCE, IS31FL3236_ADDR as libc::c_ulong) };
    if rc < 0 {
        return None;
    }
    Some(file)
}

#[cfg(not(target_os = "linux"))]
fn open_i2c_ring(_path: &Path) -> Option<File> {
    None
}

pub fn mainline_ring_led_path(root: &Path, channel: usize) -> PathBuf {
    let (seg, color) = if channel >= 4 {
        ((channel - 4) / 3, (channel - 4) % 3)
    } else {
        (11, channel - 1)
    };
    let cname = match color {
        0 => "red",
        1 => "green",
        _ => "blue",
    };
    root.join(format!("biscuit:ring:segment-{seg:02}:{cname}/brightness"))
}

struct RateState {
    last_global: Option<Instant>,
    per_ip: HashMap<String, Instant>,
}

pub struct RingController {
    state_path: PathBuf,
    state: Mutex<RingState>,
    cached_h2: std::sync::RwLock<FastH2Response>,
    writer: Mutex<HardwareWriter>,
    rate: Mutex<RateState>,
    supported: bool,
    backend_kind: RingBackendKind,
    total_pwm_drive: AtomicU32,
}

fn encode_ring_h2(state: &RingState) -> FastH2Response {
    let body = Bytes::from(serde_json::to_vec(state).unwrap_or_else(|_| b"{}".to_vec()));
    let cl = body.len().to_string();
    FastH2Response::from_static_pairs(
        StatusCode::OK,
        &[
            ("Content-Type", b"application/json; charset=utf-8"),
            ("Cache-Control", b"no-store"),
            ("X-Content-Type-Options", b"nosniff"),
            ("Content-Length", cl.as_bytes()),
        ],
        body,
    )
}

impl RingController {
    pub fn open(
        state_path: PathBuf,
        frame_path: PathBuf,
        i2c_path: PathBuf,
        leds_root: PathBuf,
        exclusive: bool,
    ) -> Arc<Self> {
        let mut writer = HardwareWriter::probe(frame_path, i2c_path, leds_root, exclusive);
        let backend_kind = writer.kind;
        let supported = backend_kind != RingBackendKind::None;
        let mut state = load_ring_state(&state_path);
        state.supported = supported;

        let mut initial_drive = 0u32;
        if supported && !state.color.is_empty() {
            let segs = ring_effect_frame(&state, 0);
            if let Ok(sum) = writer.write_frame(&segs) {
                initial_drive = sum;
            }
        }

        let initial_h2 = encode_ring_h2(&state);
        Arc::new(Self {
            state_path,
            state: Mutex::new(state),
            cached_h2: std::sync::RwLock::new(initial_h2),
            writer: Mutex::new(writer),
            rate: Mutex::new(RateState {
                last_global: None,
                per_ip: HashMap::new(),
            }),
            supported,
            backend_kind,
            total_pwm_drive: AtomicU32::new(initial_drive),
        })
    }

    #[inline]
    pub fn cached_h2_response(&self) -> FastH2Response {
        self.cached_h2
            .read()
            .expect("ring h2 cache lock")
            .clone()
    }

    pub fn is_supported(&self) -> bool {
        self.supported
    }

    pub fn backend(&self) -> RingBackendKind {
        self.backend_kind
    }

    /// Returns the sum of all 36 PWM channels currently driven (for TSL2584 self-illumination compensation).
    pub fn total_pwm_drive(&self) -> u32 {
        self.total_pwm_drive.load(Ordering::Relaxed)
    }

    pub async fn snapshot(&self) -> RingState {
        let mut s = self.state.lock().await.clone();
        s.supported = self.supported;
        s
    }

    pub async fn allow_write(&self, ip: &str) -> Result<(), (i64, i64)> {
        let mut rate = self.rate.lock().await;
        if rate.per_ip.len() > 512 {
            rate.per_ip.clear();
        }
        let now = Instant::now();
        if let Some(last) = rate.last_global {
            let elapsed = now.duration_since(last);
            if elapsed < RING_GLOBAL_LIMIT {
                let retry_ms = (RING_GLOBAL_LIMIT - elapsed).as_millis() as i64;
                let retry_secs = (retry_ms + 999) / 1000;
                return Err((retry_ms, retry_secs));
            }
        }
        if let Some(last) = rate.per_ip.get(ip) {
            let elapsed = now.duration_since(*last);
            if elapsed < RING_PER_IP_LIMIT {
                let retry_ms = (RING_PER_IP_LIMIT - elapsed).as_millis() as i64;
                let retry_secs = (retry_ms + 999) / 1000;
                return Err((retry_ms, retry_secs));
            }
        }
        rate.last_global = Some(now);
        rate.per_ip.insert(ip.to_owned(), now);
        Ok(())
    }

    /// Applies an HTTP `POST /api/ring` request following `SITE_CONTRACT.md` §4.6 validation order.
    pub async fn apply_http_request(
        &self,
        req: &RingRequest,
        client_ip: &str,
        masked_ip: &str,
    ) -> Result<RingState, RingWriteError> {
        if let Err((retry_after_ms, retry_after_secs)) = self.allow_write(client_ip).await {
            return Err(RingWriteError::RateLimited {
                retry_after_ms,
                retry_after_secs,
            });
        }
        if !self.supported {
            return Err(RingWriteError::Unsupported("ring device is not available"));
        }

        let current = self.state.lock().await.clone();

        let color_raw = if req.color.trim().is_empty() {
            current.color.as_str()
        } else {
            req.color.as_str()
        };
        let color = normalize_hex_color(color_raw)
            .ok_or(RingWriteError::Validation("color must be a 6-digit hex RGB value"))?;

        let pattern_raw = if req.pattern.trim().is_empty() {
            if current.pattern.is_empty() {
                "spin"
            } else {
                current.pattern.as_str()
            }
        } else {
            req.pattern.as_str()
        };
        let pattern = normalize_pattern(pattern_raw).ok_or(RingWriteError::Validation(
            "pattern must be solid, spin, comet, chase, breathe, pulse, wave, aurora, or rainbow",
        ))?;

        let brightness = if req.brightness != 0 {
            if !(15..=100).contains(&req.brightness) {
                return Err(RingWriteError::Validation(
                    "brightness must be between 15 and 100",
                ));
            }
            req.brightness
        } else if (15..=100).contains(&current.brightness) {
            current.brightness
        } else {
            100
        };

        let speed = if req.speed != 0.0 {
            if !req.speed.is_finite() || !(0.35..=3.0).contains(&req.speed) {
                return Err(RingWriteError::Validation(
                    "speed must be between 0.35 and 3",
                ));
            }
            req.speed
        } else if (0.35..=3.0).contains(&current.speed) {
            current.speed
        } else {
            1.0
        };

        let direction = if !req.direction.is_empty() {
            if req.direction != "clockwise" && req.direction != "counterclockwise" {
                return Err(RingWriteError::Validation(
                    "direction must be clockwise or counterclockwise",
                ));
            }
            req.direction.clone()
        } else if current.direction == "counterclockwise" {
            "counterclockwise".to_owned()
        } else {
            "clockwise".to_owned()
        };

        let secondary_color = if !req.secondary_color.is_empty() {
            normalize_hex_color(&req.secondary_color).ok_or(RingWriteError::Validation(
                "secondaryColor must be a 6-digit hex RGB value",
            ))?
        } else {
            current.secondary_color
        };

        self.commit_state(
            color,
            secondary_color,
            pattern,
            brightness,
            speed,
            direction,
            masked_ip.to_owned(),
        )
        .await
    }

    /// Sets ring state internally (buttons / operator `ring-off`), bypassing HTTP rate limits.
    pub async fn set_internal(
        &self,
        color: &str,
        pattern: &str,
        set_by: &str,
    ) -> Result<RingState, RingWriteError> {
        let current = self.state.lock().await.clone();
        let next_color = normalize_hex_color(color)
            .ok_or(RingWriteError::Validation("color must be a 6-digit hex RGB value"))?;
        let next_pattern = if pattern.is_empty() {
            if current.pattern.is_empty() {
                "spin".to_owned()
            } else {
                current.pattern.clone()
            }
        } else {
            normalize_pattern(pattern).ok_or(RingWriteError::Validation("invalid pattern"))?
        };
        let brightness = if (15..=100).contains(&current.brightness) {
            current.brightness
        } else {
            100
        };
        let speed = if (0.35..=3.0).contains(&current.speed) {
            current.speed
        } else {
            1.0
        };
        let direction = if current.direction == "counterclockwise" {
            "counterclockwise".to_owned()
        } else {
            "clockwise".to_owned()
        };
        self.commit_state(
            next_color,
            current.secondary_color,
            next_pattern,
            brightness,
            speed,
            direction,
            set_by.to_owned(),
        )
        .await
    }

    pub async fn cycle_color(&self) {
        let current = self.state.lock().await.color.clone();
        let next = next_ring_value(&current, &RING_COLOR_CYCLE);
        let _ = self.set_internal(next, "", "volume + button").await;
    }

    pub async fn cycle_pattern(&self) {
        let current = self.state.lock().await.pattern.clone();
        let next = next_ring_value(&current, &RING_PATTERN_CYCLE);
        let cur_color = self.state.lock().await.color.clone();
        let color = if cur_color.is_empty() {
            RING_COLOR_CYCLE[0].to_owned()
        } else {
            cur_color
        };
        let _ = self.set_internal(&color, next, "volume - button").await;
    }

    #[allow(clippy::too_many_arguments)]
    async fn commit_state(
        &self,
        color: String,
        secondary_color: String,
        pattern: String,
        brightness: i32,
        speed: f64,
        direction: String,
        set_by: String,
    ) -> Result<RingState, RingWriteError> {
        let mut s = self.state.lock().await;
        let next = RingState {
            color,
            secondary_color,
            pattern,
            brightness,
            speed,
            direction,
            set_by,
            updated_at: UtcTime::now(),
            changes: s.changes.saturating_add(1),
            // Match Go quirk: disk JSON stores `supported: false` unless overridden in API response.
            supported: false,
        };

        if self.supported {
            let frame = ring_effect_frame(&next, 0);
            let sum = self
                .writer
                .lock()
                .await
                .write_frame(&frame)
                .map_err(RingWriteError::Io)?;
            self.total_pwm_drive.store(sum, Ordering::Relaxed);
        }

        let json = serde_json::to_vec(&next).map_err(|e| RingWriteError::Io(e.to_string()))?;
        let _ = atomic_write_0600(&self.state_path, &json, false);

        *s = next.clone();
        let mut ret = next;
        ret.supported = self.supported;
        *self.cached_h2.write().expect("ring h2 cache lock") = encode_ring_h2(&ret);
        Ok(ret)
    }

    /// Background animation loop matching `SITE_CONTRACT.md` §4.5.
    pub async fn run_effect_loop(self: Arc<Self>, mut shutdown: watch::Receiver<bool>) {
        let mut step: i32 = 0;
        while !*shutdown.borrow() {
            let snapshot = self.state.lock().await.clone();
            if !self.supported || snapshot.color.is_empty() || snapshot.pattern == "solid" {
                tokio::select! {
                    _ = sleep(Duration::from_millis(500)) => {}
                    _ = shutdown.changed() => break,
                }
                continue;
            }

            let frame = ring_effect_frame(&snapshot, step);
            if let Ok(sum) = self.writer.lock().await.write_frame(&frame) {
                self.total_pwm_drive.store(sum, Ordering::Relaxed);
            }
            step = step.wrapping_add(1);

            let speed = if snapshot.speed <= 0.0 {
                1.0
            } else {
                snapshot.speed.clamp(0.35, 3.0)
            };
            let delay_ms = (80.0 / speed).round() as u64;
            tokio::select! {
                _ = sleep(Duration::from_millis(delay_ms.max(16))) => {}
                _ = shutdown.changed() => break,
            }
        }
    }
}

fn load_ring_state(path: &Path) -> RingState {
    let Ok(bytes) = fs::read(path) else {
        return RingState::default();
    };
    let Ok(mut s) = serde_json::from_slice::<RingState>(&bytes) else {
        return RingState::default();
    };
    let Some(color) = normalize_hex_color(&s.color) else {
        return RingState::default();
    };
    s.color = color;
    if s.pattern.is_empty() || normalize_pattern(&s.pattern).is_none() {
        s.pattern = "spin".to_owned();
    } else {
        s.pattern = s.pattern.trim().to_ascii_lowercase();
    }
    if !(15..=100).contains(&s.brightness) {
        s.brightness = 100;
    }
    if !s.speed.is_finite() || !(0.35..=3.0).contains(&s.speed) {
        s.speed = 1.0;
    }
    if s.direction != "counterclockwise" {
        s.direction = "clockwise".to_owned();
    }
    if !s.secondary_color.is_empty() {
        s.secondary_color = normalize_hex_color(&s.secondary_color).unwrap_or_default();
    }
    s
}

pub fn normalize_hex_color(input: &str) -> Option<String> {
    let trimmed = input.trim().to_ascii_lowercase();
    let hex = trimmed.strip_prefix('#').unwrap_or(&trimmed);
    if hex.len() != 6 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    Some(format!("#{hex}"))
}

pub fn normalize_pattern(input: &str) -> Option<String> {
    let p = input.trim().to_ascii_lowercase();
    RING_PATTERN_CYCLE
        .iter()
        .any(|&allowed| allowed == p)
        .then_some(p)
}

pub fn next_ring_value<'a>(current: &str, cycle: &'a [&'a str]) -> &'a str {
    if let Some(pos) = cycle.iter().position(|&item| item.eq_ignore_ascii_case(current)) {
        cycle[(pos + 1) % cycle.len()]
    } else {
        cycle[0]
    }
}

pub fn normalize_ring_rgb(r: u32, g: u32, b: u32) -> [u32; 3] {
    let max = r.max(g).max(b);
    if max > MAX_RING_PWM && max > 0 {
        [
            r * MAX_RING_PWM / max,
            g * MAX_RING_PWM / max,
            b * MAX_RING_PWM / max,
        ]
    } else {
        [r, g, b]
    }
}

pub fn scale_ring_rgb(c: [u32; 3], k: f64) -> [u32; 3] {
    let k = k.clamp(0.0, 1.0);
    [
        (c[0] as f64 * k + 0.5) as u32,
        (c[1] as f64 * k + 0.5) as u32,
        (c[2] as f64 * k + 0.5) as u32,
    ]
}

/// Gamma-1.6 LUT over `0..=223` (`0xdf`).
pub fn gamma_ring_channel(v: u32) -> u8 {
    let i = v.min(MAX_RING_PWM) as f64;
    ((i / MAX_RING_PWM as f64).powf(1.6) * (MAX_RING_PWM as f64) + 0.5) as u8
}

fn rgb_from_hex(hex: &str) -> Option<[u32; 3]> {
    let norm = normalize_hex_color(hex)?;
    let s = &norm[1..];
    let r = u32::from_str_radix(&s[0..2], 16).ok()?;
    let g = u32::from_str_radix(&s[2..4], 16).ok()?;
    let b = u32::from_str_radix(&s[4..6], 16).ok()?;
    Some([r, g, b])
}

fn hsv_ring_rgb(hue_in: f64) -> [u32; 3] {
    let h = (hue_in - hue_in.floor()) * 6.0;
    let sector = h.floor() as i32;
    let f = h - h.floor();
    let v = MAX_RING_PWM as f64;
    let q = (v * (1.0 - f) + 0.5) as u32;
    let t = (v * f + 0.5) as u32;
    let vi = MAX_RING_PWM;
    match sector.rem_euclid(6) {
        0 => [vi, t, 0],
        1 => [q, vi, 0],
        2 => [0, vi, t],
        3 => [0, q, vi],
        4 => [t, 0, vi],
        _ => [vi, 0, q],
    }
}

pub fn ring_effect_frame(state: &RingState, step: i32) -> [[u8; 3]; 12] {
    let brightness = if state.brightness <= 0 || state.brightness > 100 {
        1.0
    } else {
        (state.brightness as f64) / 100.0
    };
    let direction: i32 = if state.direction == "counterclockwise" {
        -1
    } else {
        1
    };
    let base = rgb_from_hex(&state.color).unwrap_or([0, 255, 0]);
    let secondary = rgb_from_hex(&state.secondary_color).unwrap_or_else(|| scale_ring_rgb(base, 0.35));
    let position = |offset: i32| -> usize { ((direction * step + offset).rem_euclid(12)) as usize };
    let two_pi = std::f64::consts::TAU;

    let mut segs = [[0u32; 3]; 12];
    let is_rainbow = state.pattern == "rainbow";

    match state.pattern.as_str() {
        "solid" => {
            for s in &mut segs {
                *s = base;
            }
        }
        "spin" => {
            let head = position(0) as i32;
            for (tail, &k) in [1.0, 0.52, 0.2, 0.055].iter().enumerate() {
                let idx = (head - tail as i32).rem_euclid(12) as usize;
                segs[idx] = scale_ring_rgb(base, k);
            }
        }
        "comet" => {
            let head = position(0) as i32;
            for (tail, &k) in [1.0, 0.72, 0.42, 0.2, 0.07].iter().enumerate() {
                let idx = (head - tail as i32).rem_euclid(12) as usize;
                segs[idx] = scale_ring_rgb(base, k);
            }
        }
        "chase" => {
            for h in [position(0) as i32, position(6) as i32] {
                for (tail, &k) in [1.0, 0.28].iter().enumerate() {
                    let idx = (h - tail as i32).rem_euclid(12) as usize;
                    segs[idx] = scale_ring_rgb(base, k);
                }
            }
        }
        "breathe" => {
            let phase = (step.rem_euclid(32) as f64) / 32.0;
            let k = 0.18 + 0.82 * ((two_pi * phase).sin() + 1.0) / 2.0;
            let c = scale_ring_rgb(base, k);
            for s in &mut segs {
                *s = c;
            }
        }
        "pulse" => {
            let k = if step.rem_euclid(16) < 4 { 1.0 } else { 0.28 };
            let c = scale_ring_rgb(base, k);
            for s in &mut segs {
                *s = c;
            }
        }
        "wave" => {
            for i in 0..12 {
                let phase = ((i as i32 - direction * step).rem_euclid(12) as f64) / 12.0;
                let k = 0.18 + 0.82 * ((two_pi * phase).sin() + 1.0) / 2.0;
                segs[i] = scale_ring_rgb(base, k);
            }
        }
        "aurora" => {
            for i in 0..12 {
                let phase = ((i as i32 - direction * step).rem_euclid(12) as f64) / 12.0;
                let w = ((two_pi * phase).sin() + 1.0) / 2.0;
                let r = (base[0] as f64 * (1.0 - w) + secondary[0] as f64 * w) as u32;
                let g = (base[1] as f64 * (1.0 - w) + secondary[1] as f64 * w) as u32;
                let b = (base[2] as f64 * (1.0 - w) + secondary[2] as f64 * w) as u32;
                segs[i] = normalize_ring_rgb(r, g, b);
            }
        }
        "rainbow" => {
            // Preserve Go `%` signed remainder behavior wrapped inside hsv_ring_rgb.
            let offset = (direction * step % 48) as f64 / 48.0;
            for i in 0..12 {
                let rgb = hsv_ring_rgb((i as f64) / 12.0 + offset);
                segs[i] = scale_ring_rgb(rgb, brightness);
            }
        }
        _ => {
            for s in &mut segs {
                *s = base;
            }
        }
    }

    let mut out = [[0u8; 3]; 12];
    for i in 0..12 {
        let rgb = if !is_rainbow && brightness < 1.0 {
            normalize_ring_rgb(
                scale_ring_rgb(segs[i], brightness)[0],
                scale_ring_rgb(segs[i], brightness)[1],
                scale_ring_rgb(segs[i], brightness)[2],
            )
        } else {
            normalize_ring_rgb(segs[i][0], segs[i][1], segs[i][2])
        };
        out[i] = [
            gamma_ring_channel(rgb[0]),
            gamma_ring_channel(rgb[1]),
            gamma_ring_channel(rgb[2]),
        ];
    }
    out
}

pub fn format_frame_hex(segments: &[[u8; 3]; 12]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(72);
    for rgb in segments {
        for &b in rgb {
            s.push(HEX[(b >> 4) as usize] as char);
            s.push(HEX[(b & 0x0f) as usize] as char);
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gamma_and_ceiling_match_contract() {
        assert_eq!(gamma_ring_channel(0), 0);
        assert_eq!(gamma_ring_channel(223), 223);
        assert_eq!(gamma_ring_channel(255), 223);
        assert_eq!(normalize_ring_rgb(255, 128, 0), [223, 111, 0]);
    }

    #[test]
    fn all_9_patterns_produce_72_hex_chars() {
        let mut s = RingState::default();
        s.color = "#00ff88".to_owned();
        for pattern in RING_PATTERN_CYCLE {
            s.pattern = pattern.to_owned();
            let frame = ring_effect_frame(&s, 3);
            let hex = format_frame_hex(&frame);
            assert_eq!(hex.len(), 72, "bad frame for {pattern}");
            assert!(hex.bytes().all(|b| b.is_ascii_hexdigit()));
        }
    }

    #[test]
    fn led_channel_mapping_puts_segment_11_on_channels_1_to_3() {
        let root = Path::new("/sys/class/leds");
        assert_eq!(
            mainline_ring_led_path(root, 1),
            PathBuf::from("/sys/class/leds/biscuit:ring:segment-11:red/brightness")
        );
        assert_eq!(
            mainline_ring_led_path(root, 4),
            PathBuf::from("/sys/class/leds/biscuit:ring:segment-00:red/brightness")
        );
    }

    #[tokio::test]
    async fn ring_rate_limits_enforced_with_ms_retry() {
        let ctl = RingController::open(
            PathBuf::from("/tmp/rust-biscuit-test-ring.json"),
            PathBuf::from("/nonexistent/frame"),
            PathBuf::from("/nonexistent/i2c"),
            PathBuf::from("/nonexistent/leds"),
            false,
        );
        assert!(ctl.allow_write("10.0.0.1").await.is_ok());
        let err = ctl.allow_write("10.0.0.1").await.unwrap_err();
        assert!(err.0 > 0);
        // Immediate second IP hits global 100ms limit.
        let err2 = ctl.allow_write("10.0.0.2").await.unwrap_err();
        assert!(err2.0 > 0 && err2.0 <= 100);
    }
}
