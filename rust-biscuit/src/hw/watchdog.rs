//! Opt-in `/dev/watchdog0` keeper with clean magic-close (`'V'`) on graceful shutdown.
//!
//! Hardware facts (`10007000.watchdog` on MT8163):
//! - Default timeout: `31s`
//! - `nowayout=0`, so writing `'V'` before close disarms the watchdog cleanly.

use std::io;
use std::path::PathBuf;

pub const DEFAULT_WATCHDOG_PATH: &str = "/dev/watchdog0";
pub const MAGIC_CLOSE_BYTE: u8 = b'V';

#[cfg(target_os = "linux")]
mod imp {
    use super::MAGIC_CLOSE_BYTE;
    use std::fs::{File, OpenOptions};
    use std::io::{self, Write};
    use std::path::Path;

    pub struct Watchdog {
        file: Option<File>,
        disarmed: bool,
    }

    impl Watchdog {
        pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
            let file = OpenOptions::new().write(true).open(path)?;
            Ok(Self {
                file: Some(file),
                disarmed: false,
            })
        }

        pub fn pet(&mut self) -> io::Result<()> {
            let file = self
                .file
                .as_mut()
                .ok_or_else(|| io::Error::new(io::ErrorKind::BrokenPipe, "watchdog closed"))?;
            file.write_all(&[b'1'])?;
            file.flush()
        }

        /// Writes `'V'` magic-close byte to disarm `nowayout=0` watchdog cleanly.
        pub fn disarm(&mut self) -> io::Result<()> {
            if self.disarmed {
                return Ok(());
            }
            if let Some(mut file) = self.file.take() {
                file.write_all(&[MAGIC_CLOSE_BYTE])?;
                file.flush()?;
            }
            self.disarmed = true;
            Ok(())
        }
    }

    impl Drop for Watchdog {
        fn drop(&mut self) {
            if !self.disarmed {
                let _ = self.disarm();
            }
        }
    }
}

#[cfg(not(target_os = "linux"))]
mod imp {
    use std::io;
    use std::path::Path;

    pub struct Watchdog;

    impl Watchdog {
        pub fn open(_path: impl AsRef<Path>) -> io::Result<Self> {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "watchdog device requires Linux",
            ))
        }

        pub fn pet(&mut self) -> io::Result<()> {
            Ok(())
        }

        pub fn disarm(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
}

pub use imp::Watchdog;

pub fn open_default_if_enabled(enabled: bool) -> io::Result<Option<Watchdog>> {
    if !enabled {
        return Ok(None);
    }
    Watchdog::open(PathBuf::from(DEFAULT_WATCHDOG_PATH)).map(Some)
}
