//! System telemetry collector, additive hardware telemetry (`engine`, `ambient`, `pmu`, `watchdog`),
//! runtime/crash persistence, and pre-encoded plain/gzip snapshot cache (`SITE_CONTRACT.md` §2).

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use http::StatusCode;
use serde::{Deserialize, Serialize};
use tokio::sync::{watch, Mutex};
use tokio::time::sleep;

use crate::cf_tunnel::http2::FastH2Response;
use crate::hw::als::Tsl2584Sensor;
use crate::hw::pmu::{PmuCounters, ProcessPmuSampler};
use crate::hw::ring::{RingController, RingState};
use crate::site::assets::gzip_best;
use crate::site::metrics::PrometheusMetrics;
use crate::site::timeutil::{round_to, serde_rfc3339, serde_rfc3339_sec, UtcTime};
use crate::site::visitors::{atomic_write_0600, VisitorStats, VisitorTracker};

pub const FAST_REFRESH_INTERVAL: Duration = Duration::from_millis(1500);
pub const FULL_REFRESH_INTERVAL: Duration = Duration::from_secs(10);
pub const FULL_DEMAND_WINDOW: Duration = Duration::from_secs(45);
pub const STORAGE_CACHE_TTL: Duration = Duration::from_secs(30);
pub const PERSIST_INTERVAL: Duration = Duration::from_secs(3);

#[derive(Clone)]
pub struct PreencodedPayload {
    pub raw: Bytes,
    pub gz: Bytes,
    pub h2_raw: FastH2Response,
    pub h2_gz: FastH2Response,
}

impl PreencodedPayload {
    pub fn from_json_value<T: Serialize>(value: &T, cache_control: &str) -> Self {
        let raw_vec = serde_json::to_vec(value).unwrap_or_else(|_| b"{}".to_vec());
        let gz_vec = gzip_best(&raw_vec);
        Self::from_bytes(Bytes::from(raw_vec), Bytes::from(gz_vec), cache_control)
    }

    pub fn from_bytes(raw: Bytes, gz: Bytes, cache_control: &str) -> Self {
        let raw_cl = raw.len().to_string();
        let h2_raw = FastH2Response::from_static_pairs(
            StatusCode::OK,
            &[
                ("Content-Type", b"application/json; charset=utf-8"),
                ("Cache-Control", cache_control.as_bytes()),
                ("Vary", b"Accept-Encoding"),
                ("X-Content-Type-Options", b"nosniff"),
                ("Content-Length", raw_cl.as_bytes()),
            ],
            raw.clone(),
        );
        let gz_cl = gz.len().to_string();
        let h2_gz = FastH2Response::from_static_pairs(
            StatusCode::OK,
            &[
                ("Content-Type", b"application/json; charset=utf-8"),
                ("Cache-Control", cache_control.as_bytes()),
                ("Vary", b"Accept-Encoding"),
                ("X-Content-Type-Options", b"nosniff"),
                ("Content-Encoding", b"gzip"),
                ("Content-Length", gz_cl.as_bytes()),
            ],
            gz.clone(),
        );
        Self {
            raw,
            gz,
            h2_raw,
            h2_gz,
        }
    }
}

// --- Additive hardware telemetry structs ---

#[derive(Debug, Clone, Serialize)]
pub struct EngineInfo {
    pub name: &'static str,
    pub version: &'static str,
    pub transport: &'static str,
    #[serde(rename = "binaryBytes")]
    pub binary_bytes: u64,
    #[serde(rename = "rssKB")]
    pub rss_kb: u64,
    pub gc: bool,
    #[serde(rename = "ioUring")]
    pub io_uring: bool,
    #[serde(rename = "haConnections")]
    pub ha_connections: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct AmbientInfo {
    pub lux: f64,
    #[serde(rename = "rawCh0")]
    pub raw_ch0: u32,
    #[serde(rename = "rawCh1")]
    pub raw_ch1: u32,
    #[serde(rename = "ringCompensated")]
    pub ring_compensated: bool,
    pub supported: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct PmuInfo {
    pub cycles: u64,
    pub instructions: u64,
    pub ipc: f64,
    #[serde(rename = "cacheMisses")]
    pub cache_misses: u64,
    #[serde(rename = "branchMisses")]
    pub branch_misses: u64,
    #[serde(rename = "cyclesPerReq")]
    pub cycles_per_req: u64,
    pub supported: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct WatchdogInfo {
    pub enabled: bool,
    #[serde(rename = "timeoutSec")]
    pub timeout_sec: u32,
}

// --- SITE_CONTRACT.md §2.3 schemas ---

#[derive(Debug, Clone, Serialize)]
pub struct DeviceInfo {
    pub model: String,
    pub product: String,
    pub build: String,
    pub abi: String,
    pub kernel: String,
    #[serde(rename = "bootSlot")]
    pub boot_slot: String,
    pub unlocked: bool,
    pub rooted: bool,
    #[serde(rename = "fireOS")]
    pub fire_os: String,
    #[serde(rename = "amazonOTA")]
    pub amazon_ota: String,
    #[serde(rename = "deviceClass")]
    pub device_class: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct CpuInfo {
    pub cores: usize,
    #[serde(rename = "overallPercent")]
    pub overall_percent: f64,
    #[serde(rename = "perCorePercent")]
    pub per_core_percent: Vec<f64>,
    #[serde(rename = "frequenciesMHz")]
    pub frequencies_mhz: Vec<i32>,
    #[serde(rename = "maxFrequencyMHz")]
    pub max_frequency_mhz: i32,
    #[serde(rename = "loadAvg")]
    pub load_avg: Vec<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sampled: Option<bool>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MemoryInfo {
    #[serde(rename = "totalKB")]
    pub total_kb: u64,
    #[serde(rename = "freeKB", skip_serializing_if = "Option::is_none")]
    pub free_kb: Option<u64>,
    #[serde(rename = "availableKB")]
    pub available_kb: u64,
    #[serde(rename = "buffersKB")]
    pub buffers_kb: u64,
    #[serde(rename = "cachedKB")]
    pub cached_kb: u64,
    #[serde(rename = "usedKB", skip_serializing_if = "Option::is_none")]
    pub used_kb: Option<u64>,
    #[serde(rename = "usedPercent")]
    pub used_percent: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct MountInfo {
    pub path: String,
    pub device: String,
    #[serde(rename = "fsType")]
    pub fs_type: String,
    #[serde(rename = "readOnly")]
    pub read_only: bool,
    #[serde(rename = "totalBytes")]
    pub total_bytes: u64,
    #[serde(rename = "usedBytes")]
    pub used_bytes: u64,
    #[serde(rename = "availBytes")]
    pub avail_bytes: u64,
    #[serde(rename = "usePercent")]
    pub use_percent: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct StorageUsage {
    pub path: String,
    #[serde(rename = "usePercent")]
    pub use_percent: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ThermalZone {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(rename = "type")]
    pub zone_type: String,
    pub celsius: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct NetworkInfo {
    #[serde(rename = "rxBytesSec")]
    pub rx_bytes_sec: f64,
    #[serde(rename = "txBytesSec")]
    pub tx_bytes_sec: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct HttpLoad {
    #[serde(rename = "requestsTotal", skip_serializing_if = "Option::is_none")]
    pub requests_total: Option<u64>,
    #[serde(rename = "requestsPerSecond")]
    pub requests_per_second: f64,
    #[serde(rename = "activeConnections", skip_serializing_if = "Option::is_none")]
    pub active_connections: Option<i64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RuntimeStats {
    #[serde(rename = "serverStarts")]
    pub server_starts: u64,
    #[serde(rename = "lastStartedAt", with = "serde_rfc3339_sec")]
    pub last_started_at: UtcTime,
    #[serde(rename = "lastCrashAt", with = "serde_rfc3339_sec")]
    pub last_crash_at: UtcTime,
    #[serde(rename = "lastCrashExitStatus")]
    pub last_crash_exit_status: i32,
    #[serde(rename = "crashCount")]
    pub crash_count: u64,
    #[serde(rename = "secondsSinceLastCrash")]
    pub seconds_since_last_crash: f64,
    #[serde(rename = "peakActiveVisitors")]
    pub peak_active_visitors: usize,
    #[serde(rename = "peakActiveVisitorsAt", with = "serde_rfc3339_sec")]
    pub peak_active_visitors_at: UtcTime,
    #[serde(rename = "peakConnections")]
    pub peak_connections: i64,
    #[serde(rename = "peakConnectionsAt", with = "serde_rfc3339_sec")]
    pub peak_connections_at: UtcTime,
    #[serde(rename = "peakRequestsPerSecond")]
    pub peak_requests_per_second: f64,
    #[serde(rename = "peakRequestsPerSecondAt", with = "serde_rfc3339_sec")]
    pub peak_requests_per_second_at: UtcTime,
}

#[derive(Debug, Clone, Serialize)]
pub struct Pulse {
    #[serde(with = "serde_rfc3339_sec")]
    pub timestamp: UtcTime,
    pub cpu: CpuInfo,
    pub memory: MemoryInfo,
    pub storage: Vec<StorageUsage>,
    pub thermal: Vec<ThermalZone>,
    pub network: NetworkInfo,
    pub visitors: VisitorStats,
    pub ring: RingState,
    pub runtime: RuntimeStats,
    pub http: HttpLoad,
    // Additive Project Biscuit telemetry fields:
    pub engine: EngineInfo,
    pub ambient: AmbientInfo,
    pub pmu: PmuInfo,
    pub watchdog: WatchdogInfo,
}

#[derive(Debug, Clone, Serialize)]
pub struct Stats {
    #[serde(with = "serde_rfc3339")]
    pub timestamp: UtcTime,
    #[serde(rename = "uptimeSeconds", skip_serializing_if = "is_zero_f64")]
    pub uptime_seconds: f64,
    #[serde(rename = "serverUptimeSeconds", skip_serializing_if = "is_zero_f64")]
    pub server_uptime_seconds: f64,
    pub device: DeviceInfo,
    pub cpu: CpuInfo,
    pub memory: MemoryInfo,
    pub storage: Vec<MountInfo>,
    pub thermal: Vec<ThermalZone>,
    pub network: NetworkInfo,
    pub visitors: VisitorStats,
    pub ring: RingState,
    pub runtime: RuntimeStats,
    pub http: HttpLoad,
    // Additive Project Biscuit telemetry fields:
    pub engine: EngineInfo,
    pub ambient: AmbientInfo,
    pub pmu: PmuInfo,
    pub watchdog: WatchdogInfo,
}

fn is_zero_f64(v: &f64) -> bool {
    *v == 0.0
}

// --- On-disk runtime & crash state ---

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RuntimeFile {
    #[serde(rename = "serverStarts", default)]
    pub server_starts: u64,
    #[serde(rename = "lastStartedAt", default, with = "serde_rfc3339")]
    pub last_started_at: UtcTime,
    #[serde(rename = "cleanShutdownAt", default, with = "serde_rfc3339")]
    pub clean_shutdown_at: UtcTime,
    #[serde(rename = "lastCrashAt", default, with = "serde_rfc3339")]
    pub last_crash_at: UtcTime,
    #[serde(rename = "lastCrashExitStatus", default)]
    pub last_crash_exit_status: i32,
    #[serde(rename = "crashCount", default)]
    pub crash_count: u64,
    #[serde(rename = "peakActiveVisitors", default)]
    pub peak_active_visitors: usize,
    #[serde(rename = "peakActiveVisitorsAt", default, with = "serde_rfc3339")]
    pub peak_active_visitors_at: UtcTime,
    #[serde(rename = "peakConnections", default)]
    pub peak_connections: i64,
    #[serde(rename = "peakConnectionsAt", default, with = "serde_rfc3339")]
    pub peak_connections_at: UtcTime,
    #[serde(rename = "peakRequestsPerSecond", default)]
    pub peak_requests_per_second: f64,
    #[serde(rename = "peakRequestsPerSecondAt", default, with = "serde_rfc3339")]
    pub peak_requests_per_second_at: UtcTime,
}

#[derive(Debug, Clone, Deserialize, Default)]
struct CrashRecord {
    #[serde(default, with = "serde_rfc3339")]
    at: UtcTime,
    #[serde(rename = "exitStatus", default)]
    exit_status: i32,
}

#[derive(Clone, Copy, Default)]
struct CpuSample {
    total: u64,
    idle_all: u64,
}

#[derive(Clone, Copy, Default)]
struct NetSample {
    rx_bytes: u64,
    tx_bytes: u64,
}

struct SamplerState {
    prev_cpu_overall: Option<CpuSample>,
    prev_cpu_cores: Vec<CpuSample>,
    prev_cpu_time: Option<Instant>,
    prev_net: HashMap<String, NetSample>,
    prev_net_time: Option<Instant>,
    last_req_count: u64,
    last_req_time: Option<Instant>,
    current_rps: f64,
    cached_storage: Vec<MountInfo>,
    cached_storage_at: Option<Instant>,
    pmu: ProcessPmuSampler,
    last_sampled: Option<Stats>,
}

pub struct TelemetryState {
    pub started_at: Instant,
    pub started_utc: UtcTime,
    pub binary_bytes: u64,
    pub watchdog_enabled: bool,
    pub device_info: DeviceInfo,
    pub runtime_path: PathBuf,
    pub runtime: Mutex<(RuntimeFile, bool)>,
    pub visitors: std::sync::Mutex<VisitorTracker>,
    pub ring: Arc<RingController>,
    pub als: Tsl2584Sensor,
    pub prom: Arc<PrometheusMetrics>,
    pub requests_total: AtomicU64,
    pub active_connections: AtomicI64,
    pub pulse_cache: std::sync::RwLock<Arc<PreencodedPayload>>,
    pub pulse_public_cache: std::sync::RwLock<Arc<PreencodedPayload>>,
    pub stats_cache: std::sync::RwLock<Arc<PreencodedPayload>>,
    pub last_full_demand: AtomicU64,
    pub full_snapshot_at: AtomicU64,
    full_refresh_active: AtomicBool,
    sampler: Mutex<SamplerState>,
}

impl TelemetryState {
    #[allow(clippy::too_many_arguments)]
    pub fn init(
        visits_path: PathBuf,
        runtime_path: PathBuf,
        crash_path: PathBuf,
        ring: Arc<RingController>,
        als: Tsl2584Sensor,
        watchdog_enabled: bool,
        prom: Arc<PrometheusMetrics>,
        inherited_pmu: Option<PmuCounters>,
    ) -> Arc<Self> {
        let now_utc = UtcTime::now();
        let binary_bytes = std::env::current_exe()
            .ok()
            .and_then(|p| fs::metadata(p).ok())
            .map(|m| m.len())
            .unwrap_or(0);

        let mut runtime = fs::read(&runtime_path)
            .ok()
            .and_then(|b| serde_json::from_slice::<RuntimeFile>(&b).ok())
            .unwrap_or_default();

        // Consume one-shot crash record if present.
        if let Ok(bytes) = fs::read(&crash_path) {
            let rec = serde_json::from_slice::<CrashRecord>(&bytes).unwrap_or_default();
            let crash_at = if !rec.at.is_zero() {
                rec.at
            } else {
                fs::metadata(&crash_path)
                    .ok()
                    .and_then(|m| m.modified().ok())
                    .map(UtcTime::from_system_time)
                    .unwrap_or(now_utc)
            };
            runtime.last_crash_at = crash_at;
            runtime.last_crash_exit_status = rec.exit_status;
            runtime.crash_count = runtime.crash_count.saturating_add(1);
            let _ = fs::remove_file(&crash_path);
        }

        runtime.server_starts = runtime.server_starts.saturating_add(1);
        runtime.last_started_at = now_utc;
        if let Ok(json) = serde_json::to_vec(&runtime) {
            let _ = atomic_write_0600(&runtime_path, &json, true);
        }

        let visitors = VisitorTracker::load(visits_path);
        let empty = Arc::new(PreencodedPayload::from_bytes(
            Bytes::from_static(b"{}"),
            Bytes::from(gzip_best(b"{}")),
            "no-store",
        ));
        let empty_pub = Arc::new(PreencodedPayload::from_bytes(
            Bytes::from_static(b"{}"),
            Bytes::from(gzip_best(b"{}")),
            "public, max-age=2",
        ));

        let state = Arc::new(Self {
            started_at: Instant::now(),
            started_utc: now_utc,
            binary_bytes,
            watchdog_enabled,
            device_info: collect_device_info(),
            runtime_path,
            runtime: Mutex::new((runtime, false)),
            visitors: std::sync::Mutex::new(visitors),
            ring,
            als,
            prom,
            requests_total: AtomicU64::new(0),
            active_connections: AtomicI64::new(0),
            pulse_cache: std::sync::RwLock::new(Arc::clone(&empty)),
            pulse_public_cache: std::sync::RwLock::new(empty_pub),
            stats_cache: std::sync::RwLock::new(empty),
            last_full_demand: AtomicU64::new(0),
            full_snapshot_at: AtomicU64::new(0),
            full_refresh_active: AtomicBool::new(false),
            sampler: Mutex::new(SamplerState {
                prev_cpu_overall: None,
                prev_cpu_cores: Vec::new(),
                prev_cpu_time: None,
                prev_net: HashMap::new(),
                prev_net_time: None,
                last_req_count: 0,
                last_req_time: None,
                current_rps: 0.0,
                cached_storage: Vec::new(),
                cached_storage_at: None,
                pmu: ProcessPmuSampler::from_inherited(inherited_pmu),
                last_sampled: None,
            }),
        });
        state
    }

    pub fn note_request(&self) {
        self.requests_total.fetch_add(1, Ordering::Relaxed);
        self.prom.total_requests.fetch_add(1, Ordering::Relaxed);
    }

    pub async fn note_connection_open(&self) {
        let active = self.active_connections.fetch_add(1, Ordering::Relaxed) + 1;
        let mut rt = self.runtime.lock().await;
        if active > rt.0.peak_connections {
            rt.0.peak_connections = active;
            rt.0.peak_connections_at = UtcTime::now();
            rt.1 = true;
        }
    }

    pub fn note_connection_close(&self) {
        self.active_connections.fetch_sub(1, Ordering::Relaxed);
    }

    pub fn note_full_stats_demand(self: &Arc<Self>) {
        let now_s = self.started_at.elapsed().as_secs().max(1);
        self.last_full_demand.store(now_s, Ordering::Relaxed);
        let last_full = self.full_snapshot_at.load(Ordering::Relaxed);
        if last_full == 0 || now_s.saturating_sub(last_full) >= FULL_REFRESH_INTERVAL.as_secs() {
            let st = Arc::clone(self);
            tokio::spawn(async move {
                st.refresh_full_snapshot().await;
            });
        }
    }

    pub async fn refresh_fast_snapshot(&self) {
        let now_utc = UtcTime::now();
        let now_inst = Instant::now();
        let reqs_total = self.requests_total.load(Ordering::Relaxed);
        let active_conns = self.active_connections.load(Ordering::Relaxed);

        let (cpu, network, storage, http_rps, req_delta, pmu_sample, pmu_supported) = {
            let mut s = self.sampler.lock().await;
            let cpu = read_cpu_info(&mut s, now_inst);
            let network = read_network_info(&mut s, now_inst);
            let storage = if s
                .cached_storage_at
                .is_some_and(|t| now_inst.duration_since(t) < STORAGE_CACHE_TTL)
            {
                s.cached_storage.clone()
            } else {
                let fresh = read_storage_info();
                s.cached_storage = fresh.clone();
                s.cached_storage_at = Some(now_inst);
                fresh
            };

            let req_delta = reqs_total.saturating_sub(s.last_req_count);
            let rps = match s.last_req_time {
                None => {
                    s.last_req_count = reqs_total;
                    s.last_req_time = Some(now_inst);
                    0.0
                }
                Some(prev_t) => {
                    let elapsed = now_inst.duration_since(prev_t).as_secs_f64();
                    if elapsed <= 0.0 {
                        s.current_rps
                    } else {
                        let rate = (req_delta as f64) / elapsed;
                        s.current_rps = rate;
                        s.last_req_count = reqs_total;
                        s.last_req_time = Some(now_inst);
                        round_to(rate, 0.1)
                    }
                }
            };

            let pmu_supported = s.pmu.is_supported();
            let pmu_sample = s.pmu.sample_delta();
            (cpu, network, storage, rps, req_delta, pmu_sample, pmu_supported)
        };

        let memory = read_memory_info();
        let thermal = read_thermal_zones();
        let visitors_full = self.visitors.lock().expect("visitors lock").stats(now_utc);
        let ring = self.ring.snapshot().await;
        let rss_kb = read_self_rss_kb();
        self.prom.rss_bytes.store(rss_kb * 1024, Ordering::Relaxed);

        let ha_conns = self.prom.ha_connections.load(Ordering::Relaxed);
        let engine = EngineInfo {
            name: "rust",
            version: "1.100.0",
            transport: "clean-room-h2",
            binary_bytes: self.binary_bytes,
            rss_kb,
            gc: false,
            io_uring: false,
            ha_connections: ha_conns,
        };

        let ring_drive = self.ring.total_pwm_drive();
        let ambient = match self.als.read(ring_drive) {
            Ok(r) => {
                let lux = round_to(r.lux, 0.1);
                self.prom
                    .ambient_lux_deci
                    .store((lux * 10.0).round() as i64, Ordering::Relaxed);
                AmbientInfo {
                    lux,
                    raw_ch0: r.raw_both.max(0.0).round() as u32,
                    raw_ch1: r.raw_ir.max(0.0).round() as u32,
                    ring_compensated: true,
                    supported: true,
                }
            }
            Err(_) => AmbientInfo {
                lux: 0.0,
                raw_ch0: 0,
                raw_ch1: 0,
                ring_compensated: true,
                supported: false,
            },
        };

        let ipc = round_to(pmu_sample.ipc(), 0.01);
        self.prom
            .pmu_ipc_milli
            .store((ipc * 1000.0).round() as i64, Ordering::Relaxed);
        let cycles_per_req = if req_delta > 0 {
            pmu_sample.cycles / req_delta
        } else {
            0
        };
        let pmu = PmuInfo {
            cycles: pmu_sample.cycles,
            instructions: pmu_sample.instructions,
            ipc,
            cache_misses: pmu_sample.cache_misses,
            branch_misses: pmu_sample.branch_misses,
            cycles_per_req,
            supported: pmu_supported,
        };

        let watchdog = WatchdogInfo {
            enabled: self.watchdog_enabled,
            timeout_sec: 31,
        };

        let runtime_stats = {
            let mut rt = self.runtime.lock().await;
            if visitors_full.active_visitors > rt.0.peak_active_visitors {
                rt.0.peak_active_visitors = visitors_full.active_visitors;
                rt.0.peak_active_visitors_at = now_utc;
                rt.1 = true;
            }
            if req_delta > 0 && http_rps > rt.0.peak_requests_per_second {
                rt.0.peak_requests_per_second = http_rps;
                rt.0.peak_requests_per_second_at = now_utc;
                rt.1 = true;
            }
            build_runtime_stats(&rt.0, now_utc)
        };

        let stats = Stats {
            timestamp: now_utc,
            uptime_seconds: read_system_uptime_secs(),
            server_uptime_seconds: self.started_at.elapsed().as_secs_f64(),
            device: self.device_info.clone(),
            cpu,
            memory,
            storage,
            thermal,
            network,
            visitors: visitors_full,
            ring,
            runtime: runtime_stats,
            http: HttpLoad {
                requests_total: Some(reqs_total),
                requests_per_second: http_rps,
                active_connections: Some(active_conns),
            },
            engine,
            ambient,
            pmu,
            watchdog,
        };

        let pulse = pulse_from_stats(&stats);
        let pulse_raw = Bytes::from(serde_json::to_vec(&pulse).unwrap_or_else(|_| b"{}".to_vec()));
        let pulse_gz = Bytes::from(gzip_best(&pulse_raw));
        let pulse_enc = Arc::new(PreencodedPayload::from_bytes(
            pulse_raw.clone(),
            pulse_gz.clone(),
            "no-store",
        ));
        let pulse_pub_enc = Arc::new(PreencodedPayload::from_bytes(
            pulse_raw,
            pulse_gz,
            "public, max-age=2",
        ));
        *self.pulse_cache.write().expect("pulse cache lock") = pulse_enc;
        *self.pulse_public_cache.write().expect("pulse public cache lock") = pulse_pub_enc;

        let stats_already_empty = self.full_snapshot_at.load(Ordering::Relaxed) == 0;
        self.sampler.lock().await.last_sampled = Some(stats.clone());
        if stats_already_empty {
            let stats_enc = Arc::new(PreencodedPayload::from_json_value(&stats, "no-store"));
            *self.stats_cache.write().expect("stats cache lock") = stats_enc;
            self.full_snapshot_at
                .store(self.started_at.elapsed().as_secs().max(1), Ordering::Relaxed);
        }
    }

    pub async fn refresh_full_snapshot(&self) {
        if self
            .full_refresh_active
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        let sampled = self.sampler.lock().await.last_sampled.clone();
        if let Some(mut stats) = sampled {
            stats.storage = read_storage_info();
            let enc = Arc::new(PreencodedPayload::from_json_value(&stats, "no-store"));
            *self.stats_cache.write().expect("stats cache lock") = enc;
            self.full_snapshot_at
                .store(self.started_at.elapsed().as_secs().max(1), Ordering::Relaxed);
        }
        self.full_refresh_active.store(false, Ordering::Release);
    }

    pub async fn flush_all(&self, clean_shutdown: bool) {
        if clean_shutdown {
            let mut rt = self.runtime.lock().await;
            rt.0.clean_shutdown_at = UtcTime::now();
            rt.1 = true;
        }
        self.flush_runtime(clean_shutdown).await;
        let dirty = self
            .visitors
            .lock()
            .expect("visitors lock")
            .take_dirty_json(clean_shutdown);
        match dirty {
            Ok(Some((path, json))) => {
                if let Err(e) = atomic_write_0600(&path, &json, true) {
                    eprintln!("warn: visitor flush failed: {e}");
                }
            }
            Ok(None) => {}
            Err(e) => eprintln!("warn: visitor serialize failed: {e}"),
        }
    }

    pub async fn flush_runtime(&self, force: bool) {
        let payload = {
            let mut rt = self.runtime.lock().await;
            if !force && !rt.1 {
                return;
            }
            let bytes = serde_json::to_vec(&rt.0).ok();
            rt.1 = false;
            bytes
        };
        if let Some(data) = payload {
            if let Err(e) = atomic_write_0600(&self.runtime_path, &data, true) {
                eprintln!("warn: runtime flush failed: {e}");
            }
        }
    }

    pub async fn run_fast_loop(self: Arc<Self>, mut shutdown: watch::Receiver<bool>) {
        while !*shutdown.borrow() {
            tokio::select! {
                _ = sleep(FAST_REFRESH_INTERVAL) => {
                    self.refresh_fast_snapshot().await;
                }
                _ = shutdown.changed() => break,
            }
        }
    }

    pub async fn run_full_loop(self: Arc<Self>, mut shutdown: watch::Receiver<bool>) {
        while !*shutdown.borrow() {
            tokio::select! {
                _ = sleep(FULL_REFRESH_INTERVAL) => {
                    let demand = self.last_full_demand.load(Ordering::Relaxed);
                    let now_s = self.started_at.elapsed().as_secs().max(1);
                    if demand != 0 && now_s.saturating_sub(demand) <= FULL_DEMAND_WINDOW.as_secs() {
                        self.refresh_full_snapshot().await;
                    }
                }
                _ = shutdown.changed() => break,
            }
        }
    }

    pub async fn run_persistence_loop(self: Arc<Self>, mut shutdown: watch::Receiver<bool>) {
        while !*shutdown.borrow() {
            tokio::select! {
                _ = sleep(PERSIST_INTERVAL) => {
                    self.flush_runtime(false).await;
                    let dirty = self.visitors.lock().expect("visitors lock").take_dirty_json(false);
                    if let Ok(Some((path, json))) = dirty {
                        let _ = atomic_write_0600(&path, &json, true);
                    }
                }
                _ = shutdown.changed() => break,
            }
        }
    }
}

fn pulse_from_stats(stats: &Stats) -> Pulse {
    let mut cpu = stats.cpu.clone();
    cpu.overall_percent = round_to(cpu.overall_percent, 0.1);
    cpu.per_core_percent = cpu.per_core_percent.iter().map(|&v| round_to(v, 0.1)).collect();
    cpu.load_avg = cpu.load_avg.iter().map(|&v| round_to(v, 0.01)).collect();
    cpu.sampled = None;

    let mut memory = stats.memory.clone();
    memory.used_percent = round_to(memory.used_percent, 0.1);
    memory.free_kb = None;
    memory.used_kb = None;

    let storage = stats
        .storage
        .iter()
        .filter(|m| m.total_bytes > 0)
        .map(|m| StorageUsage {
            path: m.path.clone(),
            use_percent: round_to(m.use_percent, 0.1),
        })
        .collect();

    let thermal = stats
        .thermal
        .iter()
        .map(|z| ThermalZone {
            name: None,
            zone_type: z.zone_type.clone(),
            celsius: round_to(z.celsius, 0.1),
        })
        .collect();

    let network = NetworkInfo {
        rx_bytes_sec: round_to(stats.network.rx_bytes_sec, 1.0),
        tx_bytes_sec: round_to(stats.network.tx_bytes_sec, 1.0),
    };

    let visitors = VisitorStats {
        total_visits: stats.visitors.total_visits,
        unique_visitors: stats.visitors.unique_visitors,
        active_visitors: stats.visitors.active_visitors,
        recent: None,
        notice: None,
    };

    Pulse {
        timestamp: stats.timestamp.truncate_sec(),
        cpu,
        memory,
        storage,
        thermal,
        network,
        visitors,
        ring: stats.ring.pulse_copy(),
        runtime: stats.runtime.clone(),
        http: HttpLoad {
            requests_total: None,
            requests_per_second: stats.http.requests_per_second,
            active_connections: None,
        },
        engine: stats.engine.clone(),
        ambient: stats.ambient.clone(),
        pmu: stats.pmu.clone(),
        watchdog: stats.watchdog.clone(),
    }
}

fn build_runtime_stats(rt: &RuntimeFile, now: UtcTime) -> RuntimeStats {
    let seconds_since_last_crash = if rt.last_crash_at.is_zero() {
        -1.0
    } else {
        round_to(now.saturating_sub_secs(rt.last_crash_at).max(0.0), 0.1)
    };
    RuntimeStats {
        server_starts: rt.server_starts,
        last_started_at: rt.last_started_at.truncate_sec(),
        last_crash_at: rt.last_crash_at.truncate_sec(),
        last_crash_exit_status: rt.last_crash_exit_status,
        crash_count: rt.crash_count,
        seconds_since_last_crash,
        peak_active_visitors: rt.peak_active_visitors,
        peak_active_visitors_at: rt.peak_active_visitors_at.truncate_sec(),
        peak_connections: rt.peak_connections,
        peak_connections_at: rt.peak_connections_at.truncate_sec(),
        peak_requests_per_second: round_to(rt.peak_requests_per_second, 0.1),
        peak_requests_per_second_at: rt.peak_requests_per_second_at.truncate_sec(),
    }
}

fn collect_device_info() -> DeviceInfo {
    let kernel = fs::read_to_string("/proc/version")
        .map(|s| s.trim().to_owned())
        .unwrap_or_default();
    let cmdline = fs::read_to_string("/proc/cmdline").unwrap_or_default();
    let boot_slot = cmdline
        .split_whitespace()
        .find_map(|tok| tok.strip_prefix("androidboot.slot_suffix="))
        .map(str::to_owned)
        .or_else(|| fs::read_to_string("/run/techo5/slot").ok().map(|s| s.trim().to_owned()))
        .unwrap_or_default();
    let unlocked = cmdline.contains("androidboot.unlocked_kernel=true");
    let rooted = is_root_uid();
    let release = fs::read_to_string("/etc/techo5-release")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());

    DeviceInfo {
        model: "AEOBC".to_owned(),
        product: "biscuit_puffin".to_owned(),
        build: release.unwrap_or_else(|| "minimal Linux".to_owned()),
        abi: std::env::consts::ARCH.to_owned(),
        kernel,
        boot_slot,
        unlocked,
        rooted,
        fire_os: "not running".to_owned(),
        amazon_ota: "not present".to_owned(),
        device_class: "Amazon Echo Dot 2 / RS03QR / biscuit".to_owned(),
    }
}

#[cfg(unix)]
fn is_root_uid() -> bool {
    unsafe { libc::geteuid() == 0 }
}

#[cfg(not(unix))]
fn is_root_uid() -> bool {
    false
}

fn read_self_rss_kb() -> u64 {
    let Ok(status) = fs::read_to_string("/proc/self/status") else {
        return 0;
    };
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            if let Some(kb) = rest.split_whitespace().next() {
                return kb.parse::<u64>().unwrap_or(0);
            }
        }
    }
    0
}

fn read_system_uptime_secs() -> f64 {
    fs::read_to_string("/proc/uptime")
        .ok()
        .and_then(|s| s.split_whitespace().next()?.parse::<f64>().ok())
        .unwrap_or(0.0)
}

fn read_cpu_info(sampler: &mut SamplerState, now: Instant) -> CpuInfo {
    let stat_text = fs::read_to_string("/proc/stat").unwrap_or_default();
    let mut overall_cur = None;
    let mut core_cur: Vec<(usize, CpuSample)> = Vec::new();
    for line in stat_text.lines() {
        let mut cols = line.split_whitespace();
        let Some(label) = cols.next() else {
            continue;
        };
        if label == "cpu" {
            overall_cur = Some(parse_cpu_sample(cols));
        } else if let Some(rest) = label.strip_prefix("cpu") {
            if let Ok(idx) = rest.parse::<usize>() {
                core_cur.push((idx, parse_cpu_sample(cols)));
            }
        }
    }
    core_cur.sort_by_key(|(idx, _)| *idx);

    let cores = core_cur.len().max(1);
    let elapsed_ok = sampler
        .prev_cpu_time
        .is_some_and(|t| now.duration_since(t) > Duration::from_millis(150));

    let mut overall_percent = 0.0;
    let mut per_core_percent = vec![0.0; core_cur.len()];
    let mut sampled = false;

    if elapsed_ok && sampler.prev_cpu_overall.is_some() {
        if let (Some(prev), Some(cur)) = (sampler.prev_cpu_overall, overall_cur) {
            overall_percent = cpu_pct(prev, cur);
            sampled = true;
        }
        for (i, (_, cur)) in core_cur.iter().enumerate() {
            if let Some(prev) = sampler.prev_cpu_cores.get(i) {
                per_core_percent[i] = cpu_pct(*prev, *cur);
            }
        }
    }

    sampler.prev_cpu_overall = overall_cur;
    sampler.prev_cpu_cores = core_cur.iter().map(|(_, s)| *s).collect();
    sampler.prev_cpu_time = Some(now);

    let mut frequencies_mhz = Vec::with_capacity(cores);
    let mut max_frequency_mhz = 0i32;
    for i in 0..cores {
        let cur_khz = fs::read_to_string(format!(
            "/sys/devices/system/cpu/cpu{i}/cpufreq/scaling_cur_freq"
        ))
        .ok()
        .and_then(|s| s.trim().parse::<i32>().ok())
        .unwrap_or(0);
        frequencies_mhz.push(cur_khz / 1000);
        let max_khz = fs::read_to_string(format!(
            "/sys/devices/system/cpu/cpu{i}/cpufreq/cpuinfo_max_freq"
        ))
        .ok()
        .and_then(|s| s.trim().parse::<i32>().ok())
        .unwrap_or(0);
        max_frequency_mhz = max_frequency_mhz.max(max_khz / 1000);
    }

    let load_avg = fs::read_to_string("/proc/loadavg")
        .ok()
        .map(|s| {
            s.split_whitespace()
                .take(3)
                .filter_map(|t| t.parse::<f64>().ok())
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();

    CpuInfo {
        cores,
        overall_percent,
        per_core_percent,
        frequencies_mhz,
        max_frequency_mhz,
        load_avg,
        sampled: sampled.then_some(true),
    }
}

fn parse_cpu_sample<'a>(cols: impl Iterator<Item = &'a str>) -> CpuSample {
    let mut vals = [0u64; 8];
    for (i, c) in cols.take(8).enumerate() {
        vals[i] = c.parse::<u64>().unwrap_or(0);
    }
    let total: u64 = vals.iter().sum();
    let idle_all = vals[3].saturating_add(vals[4]);
    CpuSample { total, idle_all }
}

fn cpu_pct(prev: CpuSample, cur: CpuSample) -> f64 {
    let total_d = cur.total.saturating_sub(prev.total);
    if total_d == 0 {
        return 0.0;
    }
    let idle_d = cur.idle_all.saturating_sub(prev.idle_all);
    let busy_d = total_d.saturating_sub(idle_d);
    (100.0 * (busy_d as f64) / (total_d as f64)).clamp(0.0, 100.0)
}

fn read_memory_info() -> MemoryInfo {
    let text = fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let mut total = 0u64;
    let mut free = 0u64;
    let mut avail = 0u64;
    let mut buffers = 0u64;
    let mut cached = 0u64;
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let Some(key) = parts.next() else { continue };
        let val = parts.next().and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
        match key {
            "MemTotal:" => total = val,
            "MemFree:" => free = val,
            "MemAvailable:" => avail = val,
            "Buffers:" => buffers = val,
            "Cached:" => cached = val,
            _ => {}
        }
    }
    if avail == 0 {
        avail = free.saturating_add(buffers).saturating_add(cached);
    }
    let used = total.saturating_sub(avail);
    let used_percent = if total > 0 {
        100.0 * (used as f64) / (total as f64)
    } else {
        0.0
    };
    MemoryInfo {
        total_kb: total,
        free_kb: Some(free),
        available_kb: avail,
        buffers_kb: buffers,
        cached_kb: cached,
        used_kb: Some(used),
        used_percent,
    }
}

fn read_network_info(sampler: &mut SamplerState, now: Instant) -> NetworkInfo {
    let text = fs::read_to_string("/proc/net/dev").unwrap_or_default();
    let mut cur_map = HashMap::new();
    for line in text.lines().skip(2) {
        let Some((iface, rest)) = line.split_once(':') else {
            continue;
        };
        let name = iface.trim();
        let cols: Vec<u64> = rest
            .split_whitespace()
            .filter_map(|t| t.parse::<u64>().ok())
            .collect();
        if cols.len() >= 10 {
            cur_map.insert(
                name.to_owned(),
                NetSample {
                    rx_bytes: cols[0],
                    tx_bytes: cols[8],
                },
            );
        }
    }

    let mut rx_rate = 0.0;
    let mut tx_rate = 0.0;
    if let Some(prev_t) = sampler.prev_net_time {
        let elapsed = now.duration_since(prev_t).as_secs_f64();
        if elapsed > 0.1 {
            for (name, cur) in &cur_map {
                if name == "lo" {
                    continue;
                }
                if let Some(prev) = sampler.prev_net.get(name) {
                    if cur.rx_bytes >= prev.rx_bytes {
                        rx_rate += ((cur.rx_bytes - prev.rx_bytes) as f64) / elapsed;
                    }
                    if cur.tx_bytes >= prev.tx_bytes {
                        tx_rate += ((cur.tx_bytes - prev.tx_bytes) as f64) / elapsed;
                    }
                }
            }
        }
    }
    sampler.prev_net = cur_map;
    sampler.prev_net_time = Some(now);
    NetworkInfo {
        rx_bytes_sec: rx_rate,
        tx_bytes_sec: tx_rate,
    }
}

fn read_thermal_zones() -> Vec<ThermalZone> {
    let Ok(entries) = fs::read_dir("/sys/class/thermal") else {
        return Vec::new();
    };
    let mut names = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with("thermal_zone") {
            names.push(name);
        }
    }
    names.sort();

    let mut out = Vec::with_capacity(names.len());
    for name in names {
        let dir = Path::new("/sys/class/thermal").join(&name);
        let ztype = fs::read_to_string(dir.join("type"))
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| name.clone());
        let raw = fs::read_to_string(dir.join("temp"))
            .ok()
            .and_then(|s| s.trim().parse::<i64>().ok())
            .unwrap_or(0);
        let celsius = if raw > 1000 {
            (raw as f64) / 1000.0
        } else {
            raw as f64
        };
        out.push(ThermalZone {
            name: Some(name),
            zone_type: ztype,
            celsius,
        });
    }
    out
}

fn read_storage_info() -> Vec<MountInfo> {
    let mounts_text = fs::read_to_string("/proc/mounts").unwrap_or_default();
    let mut by_path: HashMap<String, (String, String, bool)> = HashMap::new();
    for line in mounts_text.lines() {
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() >= 4 {
            let ro = format!(",{},", cols[3]).contains(",ro,");
            by_path.insert(cols[1].to_owned(), (cols[0].to_owned(), cols[2].to_owned(), ro));
        }
    }

    let mut out = Vec::new();
    for path in ["/", "/data", "/cache", "/store"] {
        let Some((total_bytes, used_bytes, avail_bytes)) = statfs_bytes(path) else {
            continue;
        };
        if total_bytes == 0 {
            continue;
        }
        let (device, fs_type, read_only) = by_path
            .get(path)
            .cloned()
            .unwrap_or_else(|| (String::new(), String::new(), false));
        let use_percent = 100.0 * (used_bytes as f64) / (total_bytes as f64);
        out.push(MountInfo {
            path: path.to_owned(),
            device,
            fs_type,
            read_only,
            total_bytes,
            used_bytes,
            avail_bytes,
            use_percent,
        });
    }
    out
}

#[cfg(unix)]
fn statfs_bytes(path: &str) -> Option<(u64, u64, u64)> {
    use std::ffi::CString;
    let cpath = CString::new(path).ok()?;
    let mut st: libc::statfs = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::statfs(cpath.as_ptr(), &mut st) };
    if rc != 0 {
        return None;
    }
    let bsize = st.f_bsize as u64;
    let total = (st.f_blocks as u64).saturating_mul(bsize);
    let free = (st.f_bfree as u64).saturating_mul(bsize);
    let avail = (st.f_bavail as u64).saturating_mul(bsize);
    let used = total.saturating_sub(free);
    Some((total, used, avail))
}

#[cfg(not(unix))]
fn statfs_bytes(_path: &str) -> Option<(u64, u64, u64)> {
    None
}
