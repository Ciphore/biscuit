//! `evdev` volume button listener matching `/sys/class/input/event*/device/name` == `"gpio-keys"`.
//!
//! Decodes 24-byte `input_event` on 64-bit (16-byte on 32-bit):
//! - `EV_KEY` (`type == 1`), key press (`value == 1`)
//! - `KEY_VOLUMEUP` (`115`) -> cycles ring color
//! - `KEY_VOLUMEDOWN` (`114`) -> cycles ring pattern
//! - 300ms per-code debounce.

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use tokio::sync::watch;

use crate::hw::ring::RingController;

#[cfg(target_os = "linux")]
const EV_KEY: u16 = 1;
#[cfg(target_os = "linux")]
const KEY_VOLUMEDOWN: u16 = 114;
#[cfg(target_os = "linux")]
const KEY_VOLUMEUP: u16 = 115;
#[cfg(target_os = "linux")]
const DEBOUNCE: std::time::Duration = std::time::Duration::from_millis(300);

#[cfg(any(target_os = "linux", test))]
#[cfg(target_pointer_width = "64")]
const INPUT_EVENT_SIZE: usize = 24;
#[cfg(any(target_os = "linux", test))]
#[cfg(target_pointer_width = "32")]
const INPUT_EVENT_SIZE: usize = 16;

/// Finds all `/dev/input/event*` paths whose sysfs `device/name` equals `"gpio-keys"`.
pub fn discover_gpio_keys_devices() -> Vec<PathBuf> {
    let mut found = Vec::new();
    let Ok(entries) = fs::read_dir("/sys/class/input") else {
        return found;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if !name_str.starts_with("event") {
            continue;
        }
        let dev_name_path = entry.path().join("device/name");
        if let Ok(dev_name) = fs::read_to_string(&dev_name_path) {
            if dev_name.trim() == "gpio-keys" {
                found.push(PathBuf::from(format!("/dev/input/{name_str}")));
            }
        }
    }
    found.sort();
    found
}

/// Spawns listeners for detected `gpio-keys` evdev devices.
pub fn spawn_button_listeners(ring: Arc<RingController>, shutdown: watch::Receiver<bool>) -> usize {
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ring, shutdown);
        0
    }
    #[cfg(target_os = "linux")]
    {
        let devices = discover_gpio_keys_devices();
        let count = devices.len();
        for dev in devices {
            let ring = Arc::clone(&ring);
            let rx = shutdown.clone();
            tokio::spawn(async move {
                run_evdev_loop(dev, ring, rx).await;
            });
        }
        count
    }
}

#[cfg(target_os = "linux")]
async fn run_evdev_loop(
    path: PathBuf,
    ring: Arc<RingController>,
    mut shutdown: watch::Receiver<bool>,
) {
    use std::collections::HashMap;
    use std::io::Read;
    use std::os::unix::fs::OpenOptionsExt;
    use std::time::Instant;
    use tokio::io::unix::AsyncFd;

    let Ok(file) = fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK)
        .open(&path)
    else {
        return;
    };
    // SAFETY: `file` is exclusively owned by `async_fd`, so the fd remains valid for the registration lifetime.
    let Ok(async_fd) = (unsafe { AsyncFd::register_with_interest(file, tokio::io::Interest::READABLE) }) else {
        return;
    };

    let mut buf = vec![0u8; INPUT_EVENT_SIZE * 32];
    let mut last_press: HashMap<u16, Instant> = HashMap::new();

    loop {
        tokio::select! {
            _ = shutdown.changed() => break,
            ready = async_fd.readable() => {
                let Ok(mut guard) = ready else {
                    break;
                };
                match guard.try_io(|inner| inner.get_ref().read(&mut buf)) {
                    Ok(Ok(0)) => break,
                    Ok(Ok(n)) => {
                        for chunk in buf[..n].chunks_exact(INPUT_EVENT_SIZE) {
                            let tail = &chunk[INPUT_EVENT_SIZE - 8..];
                            let ev_type = u16::from_le_bytes([tail[0], tail[1]]);
                            let ev_code = u16::from_le_bytes([tail[2], tail[3]]);
                            let ev_val = u32::from_le_bytes([tail[4], tail[5], tail[6], tail[7]]);
                            if ev_type != EV_KEY || ev_val != 1 {
                                continue;
                            }
                            let now = Instant::now();
                            if let Some(prev) = last_press.get(&ev_code) {
                                if now.duration_since(*prev) < DEBOUNCE {
                                    continue;
                                }
                            }
                            last_press.insert(ev_code, now);
                            match ev_code {
                                KEY_VOLUMEUP => ring.cycle_color().await,
                                KEY_VOLUMEDOWN => ring.cycle_pattern().await,
                                _ => {}
                            }
                        }
                    }
                    Ok(Err(_)) => break,
                    Err(_would_block) => continue,
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn input_event_size_matches_pointer_width() {
        let expected = if cfg!(target_pointer_width = "64") { 24 } else { 16 };
        assert_eq!(INPUT_EVENT_SIZE, expected);
        let _ = discover_gpio_keys_devices();
    }
}
