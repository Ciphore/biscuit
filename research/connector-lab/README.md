# Biscuit connector benchmark

This harness compares the Dot's patched cloudflared Unix transport with cloudflared's local HTTP handler interface. Both modes run the site's actual handlers and Cloudflare's HTTP/2 request classification, ingress selection, and response metadata writer. An authenticated TLS client on a nearby computer stands in for the Cloudflare edge. The benchmark uses the Go HTTP/2 server with the same per-connection stream limit as the connector.

## Build

Use the project's patched cloudflared 2026.11.2 checkout and the stack16k Go toolchain on PATH. The script builds from temporary copies of the site and benchmark sources.

```sh
research/connector-lab/build.sh /path/to/patched/cloudflared /tmp/connector-lab
go build -o /tmp/connector-load research/connector-lab/client/main.go
```

The optional third argument to `build.sh` is a CPU profile for profile-guided optimization. Supply `-profile-port` when starting a benchmark process to serve its CPU profile on loopback.

## Run

Copy the ARM64 harness to a scratch directory on the Dot's data partition. Use fresh scratch paths for the socket and state. Each site instance keeps its own visitor file, operator key, runtime counters, and simulated ring frames. Small temporary state fits in the Dot's RAM-backed temporary filesystem. Keep binaries on the data partition.

Use an ephemeral test CA. Issue a TLS server certificate for the DNS name `biscuit-bench` and a client certificate with client authentication usage. The device needs `ca.pem`, `server.pem`, and `server.key`. The load computer needs `ca.pem`, `client.pem`, and `client.key`. The client validates the certificate against `biscuit-bench` while dialing the USB address directly.

Example device commands assume an existing private scratch directory, an absolute socket path, and the TLS files in `$scratch/tls`.

```sh
GOGC=300 GOMAXPROCS=1 ./connector-lab -mode origin -state "$scratch/origin" -socket "$scratch/test.sock" &
GOGC=300 GOMAXPROCS=2 ./connector-lab -mode split -state "$scratch/split" -socket "$scratch/test.sock" -tls-dir "$scratch/tls" -addr "$usb_ip:18443" &
GOGC=300 GOMAXPROCS=3 ./connector-lab -mode fused -state "$scratch/fused" -socket "$scratch/test.sock" -tls-dir "$scratch/tls" -addr "$usb_ip:18444" &
```

Run the load client on the host, cycling ports in split–fused–fused–split order. At fixed rate the latency clock starts at the scheduled request time and includes client queueing. At rate zero, the workers and a bounded work queue determine the offered load. Output includes per-route acknowledgements, expected ring rate limits, other failures, and p99 latency in milliseconds. The final histogram bin includes latencies of 5,001 ms and above.

```sh
/tmp/connector-load -tls-dir "$tls_dir" -addr "$usb_ip:18443" -workers 96 -rate 1400 -duration 30s
/tmp/connector-load -tls-dir "$tls_dir" -addr "$usb_ip:18444" -workers 96 -rate 0 -duration 30s
```

The client mixes 65% presence pings, 11% arrivals, 17% pulse reads, 4.5% deep snapshots, 2% ring reads, and 0.5% ring writes across 25,000 possible identities. Public pulse requests here exercise the origin, including reads a CDN could satisfy in production. Both modes use four client transports. Divide the change in the sum of all participating service processes' user and system CPU seconds by completed responses to compare CPU cost.

## Scope

The public site's separate-process supervisor and managed tunnel configuration remain authoritative. The harness exercises ordinary HTTP streams, uses a file-backed ring, and restricts operator requests to the authenticated ping. A managed-edge canary needs the production application's LAN listeners, state lifecycle, connector metrics, and restart behavior validated together. Measured results and deployment fingerprints are recorded in the project AGENTS.md.
