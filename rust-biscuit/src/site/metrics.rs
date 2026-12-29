//! Prometheus exposition metrics served on `127.0.0.1:20241/metrics`.

use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};

#[derive(Default)]
pub struct PrometheusMetrics {
    pub ha_connections: AtomicI64,
    pub total_requests: AtomicU64,
    pub request_errors: AtomicU64,
    pub rss_bytes: AtomicU64,
    pub pmu_ipc_milli: AtomicI64,
    pub ambient_lux_deci: AtomicI64,
}

impl PrometheusMetrics {
    pub fn render(&self) -> String {
        let ha = self.ha_connections.load(Ordering::Relaxed);
        let reqs = self.total_requests.load(Ordering::Relaxed);
        let errs = self.request_errors.load(Ordering::Relaxed);
        let rss = self.rss_bytes.load(Ordering::Relaxed);
        let ipc = (self.pmu_ipc_milli.load(Ordering::Relaxed) as f64) / 1000.0;
        let lux = (self.ambient_lux_deci.load(Ordering::Relaxed) as f64) / 10.0;

        format!(
            "# HELP cloudflared_tunnel_ha_connections Number of active HA tunnel connections.\n\
             # TYPE cloudflared_tunnel_ha_connections gauge\n\
             cloudflared_tunnel_ha_connections {ha}\n\
             # HELP cloudflared_tunnel_total_requests Total HTTP requests handled.\n\
             # TYPE cloudflared_tunnel_total_requests counter\n\
             cloudflared_tunnel_total_requests {reqs}\n\
             # HELP cloudflared_tunnel_request_errors Total HTTP request errors.\n\
             # TYPE cloudflared_tunnel_request_errors counter\n\
             cloudflared_tunnel_request_errors {errs}\n\
             # HELP process_resident_memory_bytes Resident memory size in bytes.\n\
             # TYPE process_resident_memory_bytes gauge\n\
             process_resident_memory_bytes {rss}\n\
             # HELP biscuit_pmu_ipc Hardware PMUv3 instructions per cycle.\n\
             # TYPE biscuit_pmu_ipc gauge\n\
             biscuit_pmu_ipc {ipc:.3}\n\
             # HELP biscuit_ambient_lux Ring-compensated ambient illuminance in lux.\n\
             # TYPE biscuit_ambient_lux gauge\n\
             biscuit_ambient_lux {lux:.1}\n"
        )
    }
}
