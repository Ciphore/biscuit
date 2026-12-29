use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ring::aead::{Aad, LessSafeKey, Nonce, UnboundKey, AES_128_GCM, CHACHA20_POLY1305};
use rust_biscuit::cf_tunnel::discovery::EdgeIpVersion;
use rust_biscuit::cf_tunnel::http2::{probe_edge, run_supervisor, TunnelConfig, TunnelMetrics};
use rust_biscuit::cf_tunnel::token::TunnelToken;
use rust_biscuit::hw::als::Tsl2584Sensor;
use rust_biscuit::hw::buttons::spawn_button_listeners;
use rust_biscuit::hw::pmu::PmuCounters;
use rust_biscuit::hw::ring::{
    RingController, DEFAULT_RING_FRAME_PATH, DEFAULT_RING_I2C_PATH, DEFAULT_RING_LEDS_ROOT,
};
use rust_biscuit::hw::watchdog;
use rust_biscuit::site::assets::StaticAssets;
use rust_biscuit::site::http_server::{serve_http, serve_https, serve_metrics};
use rust_biscuit::site::metrics::PrometheusMetrics;
use rust_biscuit::site::telemetry::TelemetryState;
use rust_biscuit::site::{EchoSite, FusedOrigin};
use tokio::sync::watch;

fn read_proc_kib(key: &str) -> Option<u64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix(key) {
            return rest.split_whitespace().next()?.parse::<u64>().ok();
        }
    }
    None
}

fn bench_aead(name: &str, alg: &'static ring::aead::Algorithm, total_bytes: usize) {
    let key_bytes = vec![0x42u8; alg.key_len()];
    let key = LessSafeKey::new(UnboundKey::new(alg, &key_bytes).expect("key"));
    let chunk_len = 16 * 1024;
    let iters = (total_bytes / chunk_len).max(1);
    let mut buf = vec![0xa5u8; chunk_len + alg.tag_len()];
    let mut nonce_bytes = [0u8; 12];

    let pmu = PmuCounters::open().ok();
    if let Some(ref p) = pmu {
        p.reset_and_enable();
    }
    let start = Instant::now();
    for i in 0..iters {
        nonce_bytes[4..12].copy_from_slice(&(i as u64).to_le_bytes());
        buf.truncate(chunk_len);
        key.seal_in_place_append_tag(
            Nonce::assume_unique_for_key(nonce_bytes),
            Aad::empty(),
            &mut buf,
        )
        .expect("seal");
        let pt = key
            .open_in_place(
                Nonce::assume_unique_for_key(nonce_bytes),
                Aad::empty(),
                &mut buf,
            )
            .expect("open");
        std::hint::black_box(pt.len());
    }
    let elapsed = start.elapsed();
    if let Some(ref p) = pmu {
        p.disable();
    }

    let processed = (iters * chunk_len * 2) as f64;
    let mb_s = (processed / (1024.0 * 1024.0)) / elapsed.as_secs_f64();
    let ns_per_b = elapsed.as_nanos() as f64 / processed;
    println!(
        "aead={name} chunk=16KiB seal+open_total_mib={:.1} elapsed_ms={:.2} throughput_mib_s={:.2} ns_per_byte={:.2}",
        processed / (1024.0 * 1024.0),
        elapsed.as_secs_f64() * 1000.0,
        mb_s,
        ns_per_b
    );
    if let Some(ref p) = pmu {
        if let Ok(sample) = p.read() {
            println!(
                "  pmu cycles={} instructions={} ipc={:.3} cache_misses={} branch_misses={} cycles_per_byte={:.2}",
                sample.cycles,
                sample.instructions,
                sample.ipc(),
                sample.cache_misses,
                sample.branch_misses,
                (sample.cycles as f64) / processed
            );
        }
    }
}

fn probe_hw() {
    println!("arch={} os={}", env::consts::ARCH, env::consts::OS);
    if let Ok(pmu) = PmuCounters::open() {
        pmu.reset_and_enable();
        let mut x = 1u64;
        for i in 0..1_000_000u64 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(i);
        }
        std::hint::black_box(x);
        pmu.disable();
        match pmu.read() {
            Ok(s) => println!(
                "pmu: ok cycles={} instructions={} ipc={:.3} cache_misses={} branch_misses={}",
                s.cycles,
                s.instructions,
                s.ipc(),
                s.cache_misses,
                s.branch_misses
            ),
            Err(e) => println!("pmu: read_err={e}"),
        }
    } else {
        println!("pmu: unavailable");
    }

    let sensor = Tsl2584Sensor::open_default();
    println!(
        "als_cal: dark_offset={} ams_400_coeff={}",
        sensor.calibration().dark_offset,
        sensor.calibration().ams_400_coeff
    );
    match sensor.read(0) {
        Ok(r) => println!(
            "als: raw_both={} raw_ir={} calibscale={} itime={} lux={:.2}",
            r.raw_both, r.raw_ir, r.calibscale, r.integration_time_raw, r.lux
        ),
        Err(e) => println!("als: unavailable ({e})"),
    }
    if let Some(rss) = read_proc_kib("VmRSS:") {
        println!("mem: rss_kib={rss} hwm_kib={}", read_proc_kib("VmHWM:").unwrap_or(rss));
    }
}

fn normalize_bind_addr(addr: &str) -> String {
    if let Some(port) = addr.strip_prefix(':') {
        format!("0.0.0.0:{port}")
    } else {
        addr.to_owned()
    }
}

fn env_path(key: &str, default: &str) -> PathBuf {
    PathBuf::from(env::var(key).unwrap_or_else(|_| default.to_owned()))
}

async fn wait_for_shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        let mut sigterm = signal(SignalKind::terminate()).expect("SIGTERM handler");
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                eprintln!("shutdown: received SIGINT");
            }
            _ = sigterm.recv() => {
                eprintln!("shutdown: received SIGTERM");
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

async fn run_daemon(
    token_path: Option<PathBuf>,
    inherited_pmu: Option<PmuCounters>,
) -> Result<(), String> {
    let token = match token_path {
        Some(path) => Some(TunnelToken::from_file(&path).map_err(|e| e.to_string())?),
        None => None,
    };

    let http_addr = normalize_bind_addr(
        &env::var("ECHO_SITE_ADDR").unwrap_or_else(|_| ":8081".to_owned()),
    );
    let https_addr = env::var("ECHO_SITE_HTTPS_ADDR").ok().filter(|s| !s.is_empty());
    let tls_cert = env::var("ECHO_SITE_TLS_CERT")
        .unwrap_or_else(|_| "/data/local/echo-site-tls/fullchain.pem".to_owned());
    let tls_key = env::var("ECHO_SITE_TLS_KEY")
        .unwrap_or_else(|_| "/data/local/echo-site-tls/privkey.pem".to_owned());
    let metrics_addr = env::var("ECHO_METRICS_ADDR")
        .unwrap_or_else(|_| "127.0.0.1:20241".to_owned());

    let visits_path = env_path("ECHO_SITE_VISITS", "/data/local/echo-site-visitors.json");
    let ring_state_path = env_path("ECHO_SITE_RING_STATE", "/data/local/echo-site-ring.json");
    let runtime_path = env_path("ECHO_SITE_RUNTIME_STATE", "/data/local/echo-site-runtime.json");
    let crash_path = env_path("ECHO_SITE_CRASH_RECORD", "/data/local/echo-site-crash.json");
    let operator_key_path = env_path("ECHO_SITE_OPERATOR_KEY", "/data/local/echo-site-operator.key");
    let ring_frame = env_path("ECHO_SITE_RING_DEVICE", DEFAULT_RING_FRAME_PATH);
    let ring_i2c = env_path("ECHO_SITE_RING_I2C", DEFAULT_RING_I2C_PATH);
    let ring_leds = env_path("ECHO_SITE_RING_LEDS", DEFAULT_RING_LEDS_ROOT);
    let ring_exclusive = env::var("ECHO_SITE_RING_EXCLUSIVE").unwrap_or_else(|_| "1".to_owned()) != "0";

    // Opt-in hardware watchdog (`ECHO_WATCHDOG=1`), 31s timeout, pet every 10s.
    let watchdog_req = env::var("ECHO_WATCHDOG").unwrap_or_default() == "1";
    let mut wd = match watchdog::open_default_if_enabled(watchdog_req) {
        Ok(opt) => {
            if opt.is_some() {
                eprintln!("watchdog: armed /dev/watchdog0 (timeout=31s, pet=10s)");
            }
            opt
        }
        Err(e) => {
            eprintln!("watchdog: failed to open /dev/watchdog0: {e}");
            None
        }
    };
    let watchdog_enabled = wd.is_some();

    // Configure TSL2584TSV ambient light sensor once at startup on Linux (111x gain, 650ms quirk).
    let als = Tsl2584Sensor::open_default();
    #[cfg(target_os = "linux")]
    {
        if let Err(e) = als.configure() {
            eprintln!("als: configure skipped ({e})");
        } else {
            eprintln!("als: configured TSL2584TSV calibscale=111 integration_time=0.000650");
        }
    }

    let ring = RingController::open(ring_state_path, ring_frame, ring_i2c, ring_leds, ring_exclusive);
    eprintln!("ring: backend={} supported={}", ring.backend().as_str(), ring.is_supported());

    let prom = Arc::new(PrometheusMetrics::default());
    let telemetry = TelemetryState::init(
        visits_path,
        runtime_path,
        crash_path,
        Arc::clone(&ring),
        als,
        watchdog_enabled,
        Arc::clone(&prom),
        inherited_pmu,
    );
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let site = EchoSite::new(StaticAssets::load(), Arc::clone(&telemetry), operator_key_path, shutdown_tx.clone());

    // Initial snapshot before serving requests.
    telemetry.refresh_fast_snapshot().await;
    telemetry.refresh_full_snapshot().await;

    let mut tasks = Vec::new();
    tasks.push(tokio::spawn(Arc::clone(&telemetry).run_fast_loop(shutdown_rx.clone())));
    tasks.push(tokio::spawn(Arc::clone(&telemetry).run_full_loop(shutdown_rx.clone())));
    tasks.push(tokio::spawn(Arc::clone(&telemetry).run_persistence_loop(shutdown_rx.clone())));
    tasks.push(tokio::spawn(Arc::clone(&ring).run_effect_loop(shutdown_rx.clone())));

    let btn_count = spawn_button_listeners(Arc::clone(&ring), shutdown_rx.clone());
    if btn_count > 0 {
        eprintln!("buttons: listening on {btn_count} gpio-keys evdev device(s)");
    }

    if let Some(mut w) = wd.take() {
        let mut rx = shutdown_rx.clone();
        tasks.push(tokio::spawn(async move {
            loop {
                let _ = w.pet();
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_secs(10)) => {}
                    _ = rx.changed() => {
                        if let Err(e) = w.disarm() {
                            eprintln!("watchdog: disarm error: {e}");
                        } else {
                            eprintln!("watchdog: disarmed cleanly with magic-close 'V'");
                        }
                        break;
                    }
                }
            }
        }));
    }

    let http_site = Arc::clone(&site);
    let http_rx = shutdown_rx.clone();
    tasks.push(tokio::spawn(async move {
        if let Err(e) = serve_http(http_addr, http_site, http_rx).await {
            eprintln!("http: server error: {e}");
        }
    }));

    if let Some(haddr) = https_addr {
        let https_bind = normalize_bind_addr(&haddr);
        let https_site = Arc::clone(&site);
        let https_rx = shutdown_rx.clone();
        tasks.push(tokio::spawn(async move {
            if let Err(e) = serve_https(https_bind, tls_cert, tls_key, https_site, https_rx).await {
                eprintln!("https: server error: {e}");
            }
        }));
    }

    let prom_srv = Arc::clone(&prom);
    let prom_rx = shutdown_rx.clone();
    tasks.push(tokio::spawn(async move {
        if let Err(e) = serve_metrics(metrics_addr, prom_srv, prom_rx).await {
            eprintln!("metrics: server error: {e}");
        }
    }));

    let tunnel_handle = token.map(|tok| {
        let cfg = TunnelConfig::from_token(tok);
        let origin = Arc::new(FusedOrigin(Arc::clone(&site)));
        let prom_ha = Arc::clone(&prom);
        let prom_err = Arc::clone(&prom);
        let shared_ha = Arc::new(std::sync::atomic::AtomicI64::new(0));
        let shared_err = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let ha_mirror = Arc::clone(&shared_ha);
        let err_mirror = Arc::clone(&shared_err);
        let mut mirror_rx = shutdown_rx.clone();
        tokio::spawn(async move {
            loop {
                prom_ha.ha_connections.store(
                    ha_mirror.load(std::sync::atomic::Ordering::Relaxed),
                    std::sync::atomic::Ordering::Relaxed,
                );
                prom_err.request_errors.store(
                    err_mirror.load(std::sync::atomic::Ordering::Relaxed),
                    std::sync::atomic::Ordering::Relaxed,
                );
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_millis(250)) => {}
                    _ = mirror_rx.changed() => break,
                }
            }
        });
        let tm = TunnelMetrics::new(shared_ha, shared_err);
        let rx = shutdown_rx.clone();
        tokio::spawn(async move {
            if let Err(e) = run_supervisor(cfg, origin, Some(tm), rx).await {
                eprintln!("tunnel: supervisor error: {e}");
            }
        })
    });

    let mut sig_rx = shutdown_rx.clone();
    tokio::select! {
        _ = wait_for_shutdown_signal() => {
            let _ = shutdown_tx.send(true);
        }
        _ = sig_rx.changed() => {}
    }

    if let Some(th) = tunnel_handle {
        let _ = tokio::time::timeout(Duration::from_secs(10), th).await;
    }
    for t in tasks {
        let _ = tokio::time::timeout(Duration::from_secs(3), t).await;
    }
    telemetry.flush_all(true).await;
    eprintln!("shutdown: complete");
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!(
            "usage: rust-biscuit [--probe-edge] [--bench-crypto] [--probe-hw] [--lan-only] [--token-file PATH]"
        );
        return ExitCode::FAILURE;
    }

    let workers = env::var("ECHO_WORKERS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(2);

    let mut i = 0;
    let mut lan_only = false;
    let mut token_file: Option<PathBuf> = None;
    let mut mode: Option<&'static str> = None;

    while i < args.len() {
        match args[i].as_str() {
            "--probe-edge" => {
                mode = Some("probe-edge");
            }
            "--bench-crypto" => {
                mode = Some("bench-crypto");
            }
            "--probe-hw" => {
                mode = Some("probe-hw");
            }
            "--lan-only" => {
                lan_only = true;
            }
            "--token-file" => {
                let Some(path) = args.get(i + 1) else {
                    eprintln!("--token-file requires a path");
                    return ExitCode::FAILURE;
                };
                i += 1;
                token_file = Some(PathBuf::from(path));
            }
            other => {
                eprintln!("unknown argument: {other}");
                return ExitCode::FAILURE;
            }
        }
        i += 1;
    }

    match mode {
        Some("bench-crypto") => {
            bench_aead("AES-128-GCM", &AES_128_GCM, 64 * 1024 * 1024);
            bench_aead("CHACHA20-POLY1305", &CHACHA20_POLY1305, 64 * 1024 * 1024);
            return ExitCode::SUCCESS;
        }
        Some("probe-hw") => {
            probe_hw();
            return ExitCode::SUCCESS;
        }
        Some("probe-edge") => {
            let rt = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(workers)
                .enable_all()
                .build()
                .expect("tokio runtime");
            return rt.block_on(async move {
                match probe_edge(EdgeIpVersion::Auto).await {
                    Ok(report) => {
                        println!("{report}");
                        if let Some(rss) = read_proc_kib("VmRSS:") {
                            println!(
                                "rss_kib: {rss}\nhwm_kib: {}",
                                read_proc_kib("VmHWM:").unwrap_or(rss)
                            );
                        }
                        ExitCode::SUCCESS
                    }
                    Err(e) => {
                        eprintln!("probe-edge failed: {e}");
                        ExitCode::FAILURE
                    }
                }
            });
        }
        _ => {}
    }

    if !(token_file.is_some() || lan_only) {
        return ExitCode::FAILURE;
    }

    // Open and enable PMUv3 counters with `inherit=1` BEFORE building the Tokio
    // runtime so every worker thread (and blocking/effect thread) inherits them.
    let inherited_pmu = match PmuCounters::open() {
        Ok(pmu) => {
            pmu.reset_and_enable();
            eprintln!("pmu: opened inherited PMUv3 counters before Tokio runtime spawn");
            Some(pmu)
        }
        Err(e) => {
            eprintln!("pmu: pre-runtime inherited open unavailable ({e}); will use fallback");
            None
        }
    };

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(workers)
        .enable_all()
        .build()
        .expect("tokio runtime");

    rt.block_on(async move {
        eprintln!(
            "rust-biscuit: starting daemon workers={workers} tunnel={}",
            token_file.is_some()
        );
        match run_daemon(token_file, inherited_pmu).await {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("fatal: {e}");
                ExitCode::FAILURE
            }
        }
    })
}
