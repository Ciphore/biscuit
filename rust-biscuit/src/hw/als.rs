//! TSL2584TSV ambient light sensor (`/sys/bus/iio/devices/iio:device1`)
//! with ring self-illumination subtraction and IDME `alscal` calibration.
//!
//! Note upstream `tsl2583` driver quirk on Echo Dot Linux 7.0:
//! `in_illuminance_integration_time` scales by 1/1000×, so writing `"0.000650"`
//! selects the 650 ms integration window reported in `_available` as `0.650`.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

pub const DEFAULT_ALS_DIR: &str = "/sys/bus/iio/devices/iio:device1";
pub const DEFAULT_IDME_ALSCAL: &str = "/proc/device-tree/idme/alscal/value";

pub const TARGET_CALIBSCALE: u32 = 111;
/// 650 ms integration time, accounting for the upstream 1000× `tsl2583` scaling bug.
pub const TARGET_INTEGRATION_TIME_SYSFS: &str = "0.000650";

/// Empirical LED ring self-illumination leakage at max total PWM drive `9180` (`36 * 255`).
pub const RING_LEAK_BOTH_AT_MAX: f64 = 38.0;
pub const RING_LEAK_IR_AT_MAX: f64 = 6.0;
pub const MAX_RING_PWM_DRIVE: f64 = 9180.0;

#[derive(Debug, Clone, PartialEq)]
pub struct AlsCalibration {
    pub dark_offset: f64,
    pub ams_400_coeff: f64,
}

impl Default for AlsCalibration {
    fn default() -> Self {
        Self {
            dark_offset: 0.0,
            ams_400_coeff: 292.333,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct AlsReading {
    pub raw_both: f64,
    pub raw_ir: f64,
    pub comp_both: f64,
    pub comp_ir: f64,
    pub calibscale: u32,
    pub integration_time_raw: String,
    pub lux: f64,
}

pub struct Tsl2584Sensor {
    dir: PathBuf,
    cal: AlsCalibration,
}

impl Tsl2584Sensor {
    pub fn new(dir: impl Into<PathBuf>, cal: AlsCalibration) -> Self {
        Self {
            dir: dir.into(),
            cal,
        }
    }

    pub fn open_default() -> Self {
        let cal = fs::read_to_string(DEFAULT_IDME_ALSCAL)
            .ok()
            .and_then(|s| parse_idme_alscal(&s))
            .unwrap_or_default();
        Self::new(DEFAULT_ALS_DIR, cal)
    }

    /// Explicitly configures gain (`111`) and integration time (`"0.000650"`).
    /// Call only in active daemon mode, not during read-only probes.
    pub fn configure(&self) -> io::Result<()> {
        fs::write(
            self.dir.join("in_illuminance_calibscale"),
            TARGET_CALIBSCALE.to_string(),
        )?;
        fs::write(
            self.dir.join("in_illuminance_integration_time"),
            TARGET_INTEGRATION_TIME_SYSFS,
        )?;
        Ok(())
    }

    pub fn read(&self, ring_total_pwm_drive: u32) -> io::Result<AlsReading> {
        let raw_both: f64 = read_trimmed(&self.dir.join("in_illuminance_both_raw"))?
            .parse()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let raw_ir: f64 = read_trimmed(&self.dir.join("in_illuminance_ir_raw"))?
            .parse()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let calibscale: u32 = read_trimmed(&self.dir.join("in_illuminance_calibscale"))?
            .parse()
            .unwrap_or(1);
        let integration_time_raw =
            read_trimmed(&self.dir.join("in_illuminance_integration_time"))?;

        Ok(compute_als_reading(
            raw_both,
            raw_ir,
            calibscale,
            integration_time_raw,
            ring_total_pwm_drive,
            &self.cal,
        ))
    }

    pub fn calibration(&self) -> &AlsCalibration {
        &self.cal
    }
}

/// Parses `/proc/device-tree/idme/alscal/value` such as:
/// `" ams_0_0=0,0.000,0 ams_400_0=255,292.333,36\0"`.
pub fn parse_idme_alscal(raw: &str) -> Option<AlsCalibration> {
    let cleaned = raw.trim_matches(|c: char| c == '\0' || c.is_ascii_whitespace());
    let mut cal = AlsCalibration::default();
    let mut found = false;
    for token in cleaned.split_ascii_whitespace() {
        if let Some(rest) = token.strip_prefix("ams_400_0=") {
            let parts: Vec<&str> = rest.split(',').collect();
            if parts.len() >= 2 {
                if let Ok(coeff) = parts[1].parse::<f64>() {
                    cal.ams_400_coeff = coeff;
                    found = true;
                }
            }
        } else if let Some(rest) = token.strip_prefix("ams_0_0=") {
            let parts: Vec<&str> = rest.split(',').collect();
            if parts.len() >= 2 {
                if let Ok(dark) = parts[1].parse::<f64>() {
                    cal.dark_offset = dark;
                }
            }
        }
    }
    found.then_some(cal)
}

/// Computes ring-compensated lux estimate using the TSL2584 dual-channel ratio and IDME `ams_400_0`.
pub fn compute_als_reading(
    raw_both: f64,
    raw_ir: f64,
    calibscale: u32,
    integration_time_raw: String,
    ring_total_pwm_drive: u32,
    cal: &AlsCalibration,
) -> AlsReading {
    let drive_frac = (ring_total_pwm_drive as f64).clamp(0.0, MAX_RING_PWM_DRIVE) / MAX_RING_PWM_DRIVE;
    let comp_both = (raw_both - RING_LEAK_BOTH_AT_MAX * drive_frac).max(0.0);
    let comp_ir = (raw_ir - RING_LEAK_IR_AT_MAX * drive_frac).max(0.0);
    let visible = (comp_both - comp_ir).max(0.0);

    // Scale relative to configured target gain (`111`) and 650 ms integration window (`0.000650` sysfs).
    let gain_scale = (TARGET_CALIBSCALE as f64) / (calibscale.max(1) as f64);
    let itime_sysfs: f64 = integration_time_raw.parse().unwrap_or(0.000650);
    let time_scale = 0.000650 / itime_sysfs.max(0.000010);
    let normalized = (visible * gain_scale * time_scale - cal.dark_offset).max(0.0);

    // Map normalized counts using the device-specific `ams_400_0` calibration coefficient (400 lux ref).
    let lux = if cal.ams_400_coeff > 0.0 {
        normalized * (400.0 / cal.ams_400_coeff)
    } else {
        normalized
    };

    AlsReading {
        raw_both,
        raw_ir,
        comp_both,
        comp_ir,
        calibscale,
        integration_time_raw,
        lux,
    }
}

fn read_trimmed(path: &Path) -> io::Result<String> {
    Ok(fs::read_to_string(path)?.trim().to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_real_echo_idme_alscal() {
        let sample = " ams_0_0=0,0.000,0 ams_400_0=255,292.333,36\0";
        let cal = parse_idme_alscal(sample).unwrap();
        assert!((cal.dark_offset - 0.0).abs() < 1e-9);
        assert!((cal.ams_400_coeff - 292.333).abs() < 1e-6);
    }

    #[test]
    fn subtracts_ring_self_illumination_and_scales() {
        let cal = AlsCalibration::default();
        let at_max = compute_als_reading(138.0, 26.0, 111, "0.000650".to_owned(), 9180, &cal);
        assert!((at_max.comp_both - 100.0).abs() < 1e-9);
        assert!((at_max.comp_ir - 20.0).abs() < 1e-9);
        let expected_lux = 80.0 * (400.0 / 292.333);
        assert!((at_max.lux - expected_lux).abs() < 1e-6);

        let dark = compute_als_reading(30.0, 5.0, 111, "0.000650".to_owned(), 9180, &cal);
        assert_eq!(dark.comp_both, 0.0);
        assert_eq!(dark.comp_ir, 0.0);
        assert_eq!(dark.lux, 0.0);
    }
}
