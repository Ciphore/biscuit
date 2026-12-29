//! Cortex-A53 hardware PMUv3 counters via `perf_event_open`.
//!
//! Opens `PERF_COUNT_HW_CPU_CYCLES`, `PERF_COUNT_HW_INSTRUCTIONS`,
//! `PERF_COUNT_HW_CACHE_MISSES`, and `PERF_COUNT_HW_BRANCH_MISSES`.
//! Gracefully returns unavailable when running on non-Linux hosts or without permission.

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PmuSample {
    pub cycles: u64,
    pub instructions: u64,
    pub cache_misses: u64,
    pub branch_misses: u64,
}

impl PmuSample {
    pub fn ipc(&self) -> f64 {
        if self.cycles == 0 {
            0.0
        } else {
            (self.instructions as f64) / (self.cycles as f64)
        }
    }
}

#[cfg(target_os = "linux")]
mod imp {
    use super::PmuSample;
    use std::io;
    use std::mem;
    use std::os::unix::io::RawFd;

    const PERF_TYPE_HARDWARE: u32 = 0;
    const PERF_COUNT_HW_CPU_CYCLES: u64 = 0;
    const PERF_COUNT_HW_INSTRUCTIONS: u64 = 1;
    const PERF_COUNT_HW_CACHE_MISSES: u64 = 3;
    const PERF_COUNT_HW_BRANCH_MISSES: u64 = 5;

    // Linux ioctl numbers for perf_event (asm-generic/ioctl.h: _IO('$', 0/1/3)).
    const PERF_EVENT_IOC_ENABLE: libc::Ioctl = 0x2400;
    const PERF_EVENT_IOC_DISABLE: libc::Ioctl = 0x2401;
    const PERF_EVENT_IOC_RESET: libc::Ioctl = 0x2403;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct PerfEventAttr {
        type_: u32,
        size: u32,
        config: u64,
        sample_period_or_freq: u64,
        sample_type: u64,
        read_format: u64,
        flags: u64,
        wakeup_events_or_watermark: u32,
        bp_type: u32,
        bp_addr_or_config1: u64,
        bp_len_or_config2: u64,
        branch_sample_type: u64,
        sample_regs_user: u64,
        sample_stack_user: u32,
        clockid: i32,
        sample_regs_intr: u64,
        aux_watermark: u32,
        sample_max_stack: u16,
        reserved_2: u16,
    }

    pub struct PmuCounters {
        fds: [Option<RawFd>; 4],
    }

    impl PmuCounters {
        pub fn open() -> io::Result<Self> {
            Self::open_for_pid(0, true)
        }

        pub fn open_for_pid(pid: libc::pid_t, inherit: bool) -> io::Result<Self> {
            let configs = [
                PERF_COUNT_HW_CPU_CYCLES,
                PERF_COUNT_HW_INSTRUCTIONS,
                PERF_COUNT_HW_CACHE_MISSES,
                PERF_COUNT_HW_BRANCH_MISSES,
            ];
            let mut fds = [None; 4];
            let mut any_open = false;
            for (i, config) in configs.into_iter().enumerate() {
                if let Ok(fd) = open_hw_event_for_pid(pid, config, inherit) {
                    fds[i] = Some(fd);
                    any_open = true;
                }
            }
            if !any_open {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "no hardware PMU counters accessible",
                ));
            }
            Ok(Self { fds })
        }

        pub fn reset_and_enable(&self) {
            for fd in self.fds.into_iter().flatten() {
                unsafe {
                    libc::ioctl(fd, PERF_EVENT_IOC_RESET, 0);
                    libc::ioctl(fd, PERF_EVENT_IOC_ENABLE, 0);
                }
            }
        }

        pub fn disable(&self) {
            for fd in self.fds.into_iter().flatten() {
                unsafe {
                    libc::ioctl(fd, PERF_EVENT_IOC_DISABLE, 0);
                }
            }
        }

        pub fn read(&self) -> io::Result<PmuSample> {
            Ok(PmuSample {
                cycles: read_opt_fd(self.fds[0])?,
                instructions: read_opt_fd(self.fds[1])?,
                cache_misses: read_opt_fd(self.fds[2])?,
                branch_misses: read_opt_fd(self.fds[3])?,
            })
        }

        pub fn is_available(&self) -> bool {
            self.fds.iter().any(Option::is_some)
        }
    }

    impl Drop for PmuCounters {
        fn drop(&mut self) {
            for fd in self.fds.into_iter().flatten() {
                unsafe {
                    libc::close(fd);
                }
            }
        }
    }

    fn open_hw_event_for_pid(pid: libc::pid_t, config: u64, inherit: bool) -> io::Result<RawFd> {
        let mut attr: PerfEventAttr = unsafe { mem::zeroed() };
        attr.type_ = PERF_TYPE_HARDWARE;
        attr.size = mem::size_of::<PerfEventAttr>() as u32;
        attr.config = config;
        // disabled=1 (bit 0), optional inherit=1 (bit 1), exclude_kernel=1 (bit 5), exclude_hv=1 (bit 6).
        attr.flags = (1 << 0) | if inherit { 1 << 1 } else { 0 } | (1 << 5) | (1 << 6);

        let fd = unsafe {
            libc::syscall(
                libc::SYS_perf_event_open,
                &attr as *const PerfEventAttr,
                pid,               // 0 = calling thread, else specific tid
                -1 as libc::c_int, // any CPU
                -1 as libc::c_int, // group fd
                0 as libc::c_ulong,
            )
        };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(fd as RawFd)
    }

    /// Aggregates hardware PMUv3 deltas across all process threads.
    ///
    /// Prefers a single `inherit=1` counter set opened on the main thread *before*
    /// Tokio spawns its worker pool; falls back to per-TID `/proc/self/task` sampling
    /// when no inherited counter set is supplied.
    pub struct ProcessPmuSampler {
        inherited: Option<(PmuCounters, PmuSample)>,
        threads: std::collections::HashMap<libc::pid_t, (PmuCounters, PmuSample)>,
        supported: bool,
    }

    impl ProcessPmuSampler {
        pub fn new() -> Self {
            Self::from_inherited(None)
        }

        pub fn from_inherited(inherited: Option<PmuCounters>) -> Self {
            if let Some(counters) = inherited {
                if counters.is_available() {
                    return Self {
                        inherited: Some((counters, PmuSample::default())),
                        threads: std::collections::HashMap::new(),
                        supported: true,
                    };
                }
            }
            let mut s = Self {
                inherited: None,
                threads: std::collections::HashMap::new(),
                supported: false,
            };
            s.refresh_threads();
            s.supported = !s.threads.is_empty();
            s
        }

        pub fn is_supported(&self) -> bool {
            self.supported
        }

        fn refresh_threads(&mut self) {
            let Ok(entries) = std::fs::read_dir("/proc/self/task") else {
                return;
            };
            let mut live = std::collections::HashSet::new();
            for entry in entries.flatten() {
                if let Ok(tid) = entry.file_name().to_string_lossy().parse::<libc::pid_t>() {
                    live.insert(tid);
                    if !self.threads.contains_key(&tid) {
                        if let Ok(c) = PmuCounters::open_for_pid(tid, false) {
                            c.reset_and_enable();
                            self.threads.insert(tid, (c, PmuSample::default()));
                        }
                    }
                }
            }
            self.threads.retain(|tid, _| live.contains(tid));
        }

        pub fn sample_delta(&mut self) -> PmuSample {
            if let Some((ref counter, ref mut last)) = self.inherited {
                let mut total = PmuSample::default();
                if let Ok(cur) = counter.read() {
                    total.cycles = cur.cycles.saturating_sub(last.cycles);
                    total.instructions = cur.instructions.saturating_sub(last.instructions);
                    total.cache_misses = cur.cache_misses.saturating_sub(last.cache_misses);
                    total.branch_misses = cur.branch_misses.saturating_sub(last.branch_misses);
                    *last = cur;
                }
                return total;
            }
            self.refresh_threads();
            let mut total = PmuSample::default();
            for (counter, last) in self.threads.values_mut() {
                if let Ok(cur) = counter.read() {
                    total.cycles = total.cycles.saturating_add(cur.cycles.saturating_sub(last.cycles));
                    total.instructions = total.instructions.saturating_add(cur.instructions.saturating_sub(last.instructions));
                    total.cache_misses = total.cache_misses.saturating_add(cur.cache_misses.saturating_sub(last.cache_misses));
                    total.branch_misses = total.branch_misses.saturating_add(cur.branch_misses.saturating_sub(last.branch_misses));
                    *last = cur;
                }
            }
            total
        }
    }

    fn read_opt_fd(fd: Option<RawFd>) -> io::Result<u64> {
        let Some(fd) = fd else {
            return Ok(0);
        };
        let mut val: u64 = 0;
        let n = unsafe {
            libc::read(
                fd,
                (&mut val as *mut u64).cast::<libc::c_void>(),
                mem::size_of::<u64>(),
            )
        };
        if n != mem::size_of::<u64>() as isize {
            return Err(io::Error::last_os_error());
        }
        Ok(val)
    }
}

#[cfg(not(target_os = "linux"))]
mod imp {
    use super::PmuSample;
    use std::io;

    pub struct PmuCounters;

    impl PmuCounters {
        pub fn open() -> io::Result<Self> {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "PMUv3 counters require Linux perf_event_open",
            ))
        }

        pub fn reset_and_enable(&self) {}
        pub fn disable(&self) {}
        pub fn read(&self) -> io::Result<PmuSample> {
            Ok(PmuSample::default())
        }
        pub fn is_available(&self) -> bool {
            false
        }
    }

    pub struct ProcessPmuSampler;

    impl ProcessPmuSampler {
        pub fn new() -> Self {
            Self
        }

        pub fn from_inherited(_inherited: Option<PmuCounters>) -> Self {
            Self
        }

        pub fn is_supported(&self) -> bool {
            false
        }

        pub fn sample_delta(&mut self) -> PmuSample {
            PmuSample::default()
        }
    }
}

pub use imp::{PmuCounters, ProcessPmuSampler};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pmu_open_fails_gracefully_off_linux_or_works_on_linux() {
        let _ = PmuCounters::open();
        let s = PmuSample {
            cycles: 200,
            instructions: 100,
            cache_misses: 4,
            branch_misses: 2,
        };
        assert!((s.ipc() - 0.5).abs() < 1e-9);
    }
}
