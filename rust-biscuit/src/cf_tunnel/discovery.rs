use std::fmt;
use std::fs;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpStream, UdpSocket};
use tokio::time::timeout;
use tokio_rustls::TlsConnector;

use crate::cf_tunnel::tls::{build_dot_tls_config, dot_server_name};

pub const DEFAULT_SRV_NAME: &str = "_v2-origintunneld._tcp.argotunnel.com";
pub const DEFAULT_DOT_ADDR: SocketAddr = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(1, 1, 1, 1)), 853);
const DNS_TIMEOUT: Duration = Duration::from_secs(5);
const DOT_TIMEOUT: Duration = Duration::from_secs(15);

const TYPE_A: u16 = 1;
const TYPE_AAAA: u16 = 28;
const TYPE_SRV: u16 = 33;
const CLASS_IN: u16 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeIpVersion {
    Auto,
    V4,
    V6,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DnsSource {
    SystemUdp,
    SystemTcp,
    DotCloudflare,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SrvRecord {
    pub priority: u16,
    pub weight: u16,
    pub port: u16,
    pub target: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EdgeAddr {
    pub ip: IpAddr,
    pub port: u16,
    pub region: u8, // 1 or 2
}

impl EdgeAddr {
    pub fn socket_addr(&self) -> SocketAddr {
        SocketAddr::new(self.ip, self.port)
    }
}

#[derive(Debug, Clone)]
pub struct EdgeDiscoveryResult {
    pub source: DnsSource,
    pub srv_records: Vec<SrvRecord>,
    pub region1: Vec<EdgeAddr>,
    pub region2: Vec<EdgeAddr>,
}

/// Manages edge IP selection and `EDUPCONN` rotation across `region1` and `region2`.
#[derive(Debug, Clone)]
pub struct EdgePool {
    region1: Vec<EdgeAddr>,
    region2: Vec<EdgeAddr>,
    cursor: [usize; 2],
}

impl EdgePool {
    pub fn from_discovery(res: &EdgeDiscoveryResult) -> Result<Self, DiscoveryError> {
        if res.region1.is_empty() && res.region2.is_empty() {
            return Err(DiscoveryError::NoAddresses);
        }
        Ok(Self {
            region1: res.region1.clone(),
            region2: res.region2.clone(),
            cursor: [0, 0],
        })
    }

    /// Selects an initial edge address for `conn_index` balanced across region1/region2.
    pub fn pick_for_conn(&mut self, conn_index: u8) -> EdgeAddr {
        let prefer = (conn_index % 2) as usize;
        let addr = self.pick_from_region(prefer);
        addr
    }

    /// Rotates to the next edge IP after `EDUPCONN` without penalizing health.
    pub fn rotate_dup(&mut self, conn_index: u8, current: &EdgeAddr) -> EdgeAddr {
        let primary = (conn_index % 2) as usize;
        let list_len = if primary == 0 {
            self.region1.len()
        } else {
            self.region2.len()
        };
        if list_len > 1 {
            let next = self.pick_from_region(primary);
            if next != *current {
                return next;
            }
            return self.pick_from_region(primary);
        }
        // Single IP in preferred region; fall back to the alternate region.
        let other = 1 - primary;
        self.pick_from_region(other)
    }

    fn pick_from_region(&mut self, idx: usize) -> EdgeAddr {
        let (primary, secondary) = if idx == 0 {
            (&self.region1, &self.region2)
        } else {
            (&self.region2, &self.region1)
        };
        if !primary.is_empty() {
            let pos = self.cursor[idx] % primary.len();
            self.cursor[idx] = self.cursor[idx].wrapping_add(1);
            primary[pos].clone()
        } else {
            let other = 1 - idx;
            let pos = self.cursor[other] % secondary.len();
            self.cursor[other] = self.cursor[other].wrapping_add(1);
            secondary[pos].clone()
        }
    }

    pub fn all_addrs(&self) -> Vec<EdgeAddr> {
        let mut out = Vec::with_capacity(self.region1.len() + self.region2.len());
        out.extend_from_slice(&self.region1);
        out.extend_from_slice(&self.region2);
        out
    }
}

#[derive(Debug, Clone)]
pub enum DiscoveryError {
    NoNameservers,
    Dns(String),
    TooFewSrv(usize),
    NoAddresses,
}

impl fmt::Display for DiscoveryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoNameservers => write!(f, "no DNS nameservers configured in /etc/resolv.conf"),
            Self::Dns(e) => write!(f, "DNS resolution error: {e}"),
            Self::TooFewSrv(n) => write!(f, "expected at least 2 SRV records, got {n}"),
            Self::NoAddresses => write!(f, "SRV targets resolved to zero A/AAAA addresses"),
        }
    }
}

impl std::error::Error for DiscoveryError {}

pub fn srv_name_for_region(region: Option<&str>) -> String {
    match region.map(str::trim).filter(|s| !s.is_empty()) {
        Some(r) => format!("_{r}-v2-origintunneld._tcp.argotunnel.com"),
        None => DEFAULT_SRV_NAME.to_owned(),
    }
}

pub async fn discover_edges(
    region: Option<&str>,
    ip_version: EdgeIpVersion,
) -> Result<EdgeDiscoveryResult, DiscoveryError> {
    let srv_name = srv_name_for_region(region);
    let system_ns = read_resolv_conf_nameservers();

    let (srv_records, source) = match query_srv_with_fallback(&system_ns, &srv_name).await {
        Ok(res) => res,
        Err(e) => return Err(e),
    };

    if srv_records.len() < 2 {
        return Err(DiscoveryError::TooFewSrv(srv_records.len()));
    }

    let mut region1_srv = srv_records[0].clone();
    let mut region2_srv = srv_records[1].clone();
    // Deterministic ordering by target name so region1/region2 remain stable.
    if region2_srv.target < region1_srv.target {
        std::mem::swap(&mut region1_srv, &mut region2_srv);
    }

    let r1_ips = resolve_host_ips(&system_ns, &region1_srv.target, ip_version, source).await?;
    let r2_ips = resolve_host_ips(&system_ns, &region2_srv.target, ip_version, source).await?;

    let region1: Vec<EdgeAddr> = r1_ips
        .into_iter()
        .map(|ip| EdgeAddr {
            ip,
            port: region1_srv.port,
            region: 1,
        })
        .collect();
    let region2: Vec<EdgeAddr> = r2_ips
        .into_iter()
        .map(|ip| EdgeAddr {
            ip,
            port: region2_srv.port,
            region: 2,
        })
        .collect();

    if region1.is_empty() && region2.is_empty() {
        return Err(DiscoveryError::NoAddresses);
    }

    Ok(EdgeDiscoveryResult {
        source,
        srv_records,
        region1,
        region2,
    })
}

async fn query_srv_with_fallback(
    system_ns: &[SocketAddr],
    srv_name: &str,
) -> Result<(Vec<SrvRecord>, DnsSource), DiscoveryError> {
    let txid = random_txid();
    let query = build_dns_query(txid, srv_name, TYPE_SRV)?;

    for &ns in system_ns {
        if let Ok((resp, source)) = query_udp_then_tcp(ns, &query, txid).await {
            if let Ok(mut records) = parse_srv_response(&resp, txid) {
                if records.len() >= 2 {
                    records.sort_by_key(|r| (r.priority, std::cmp::Reverse(r.weight)));
                    return Ok((records, source));
                }
            }
        }
    }

    // Fallback to DoT 1.1.1.1:853 (SNI cloudflare-dns.com, 15s timeout).
    let resp = query_dot(DEFAULT_DOT_ADDR, &query).await?;
    let mut records = parse_srv_response(&resp, txid)?;
    records.sort_by_key(|r| (r.priority, std::cmp::Reverse(r.weight)));
    Ok((records, DnsSource::DotCloudflare))
}

async fn resolve_host_ips(
    system_ns: &[SocketAddr],
    host: &str,
    ip_version: EdgeIpVersion,
    preferred_source: DnsSource,
) -> Result<Vec<IpAddr>, DiscoveryError> {
    let mut ips = Vec::new();
    let want_v4 = matches!(ip_version, EdgeIpVersion::Auto | EdgeIpVersion::V4);
    let want_v6 = matches!(ip_version, EdgeIpVersion::Auto | EdgeIpVersion::V6);

    if want_v4 {
        if let Ok(mut v4) = query_addrs(system_ns, host, TYPE_A, preferred_source).await {
            ips.append(&mut v4);
        }
    }
    if want_v6 && (ip_version == EdgeIpVersion::V6 || ips.is_empty()) {
        if let Ok(mut v6) = query_addrs(system_ns, host, TYPE_AAAA, preferred_source).await {
            ips.append(&mut v6);
        }
    }
    // Also fetch AAAA if Auto and we want full visibility when v4 succeeds? Keeping first family matches cloudflared `auto`.
    Ok(ips)
}

async fn query_addrs(
    system_ns: &[SocketAddr],
    host: &str,
    qtype: u16,
    preferred_source: DnsSource,
) -> Result<Vec<IpAddr>, DiscoveryError> {
    let txid = random_txid();
    let query = build_dns_query(txid, host, qtype)?;

    if preferred_source != DnsSource::DotCloudflare {
        for &ns in system_ns {
            if let Ok((resp, _)) = query_udp_then_tcp(ns, &query, txid).await {
                if let Ok(ips) = parse_addr_response(&resp, txid, qtype) {
                    if !ips.is_empty() {
                        return Ok(ips);
                    }
                }
            }
        }
    }

    let resp = query_dot(DEFAULT_DOT_ADDR, &query).await?;
    parse_addr_response(&resp, txid, qtype)
}

async fn query_udp_then_tcp(
    ns: SocketAddr,
    query: &[u8],
    txid: u16,
) -> Result<(Vec<u8>, DnsSource), DiscoveryError> {
    let bind_addr: SocketAddr = if ns.is_ipv4() {
        SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 0)
    } else {
        SocketAddr::new(IpAddr::V6(Ipv6Addr::UNSPECIFIED), 0)
    };
    let sock = UdpSocket::bind(bind_addr)
        .await
        .map_err(|e| DiscoveryError::Dns(e.to_string()))?;
    sock.connect(ns)
        .await
        .map_err(|e| DiscoveryError::Dns(e.to_string()))?;
    sock.send(query)
        .await
        .map_err(|e| DiscoveryError::Dns(e.to_string()))?;

    let mut buf = [0u8; 4096];
    let n = timeout(DNS_TIMEOUT, sock.recv(&mut buf))
        .await
        .map_err(|_| DiscoveryError::Dns("UDP DNS timeout".to_owned()))?
        .map_err(|e| DiscoveryError::Dns(e.to_string()))?;
    if n < 12 {
        return Err(DiscoveryError::Dns("short UDP DNS response".to_owned()));
    }
    let resp_id = u16::from_be_bytes([buf[0], buf[1]]);
    let flags = u16::from_be_bytes([buf[2], buf[3]]);
    if resp_id != txid {
        return Err(DiscoveryError::Dns("DNS txid mismatch".to_owned()));
    }
    let truncated = (flags & 0x0200) != 0;
    if !truncated {
        return Ok((buf[..n].to_vec(), DnsSource::SystemUdp));
    }

    let tcp_resp = query_tcp(ns, query).await?;
    Ok((tcp_resp, DnsSource::SystemTcp))
}

async fn query_tcp(ns: SocketAddr, query: &[u8]) -> Result<Vec<u8>, DiscoveryError> {
    let mut stream = timeout(DNS_TIMEOUT, TcpStream::connect(ns))
        .await
        .map_err(|_| DiscoveryError::Dns("TCP DNS connect timeout".to_owned()))?
        .map_err(|e| DiscoveryError::Dns(e.to_string()))?;
    timeout(DNS_TIMEOUT, write_tcp_dns_message(&mut stream, query))
        .await
        .map_err(|_| DiscoveryError::Dns("TCP DNS write timeout".to_owned()))??;
    timeout(DNS_TIMEOUT, read_tcp_dns_message(&mut stream))
        .await
        .map_err(|_| DiscoveryError::Dns("TCP DNS read timeout".to_owned()))?
}

async fn query_dot(dot_addr: SocketAddr, query: &[u8]) -> Result<Vec<u8>, DiscoveryError> {
    let tls_cfg = build_dot_tls_config().map_err(DiscoveryError::Dns)?;
    let connector = TlsConnector::from(tls_cfg);
    let tcp = timeout(DOT_TIMEOUT, TcpStream::connect(dot_addr))
        .await
        .map_err(|_| DiscoveryError::Dns("DoT connect timeout".to_owned()))?
        .map_err(|e| DiscoveryError::Dns(e.to_string()))?;
    let mut tls = timeout(DOT_TIMEOUT, connector.connect(dot_server_name(), tcp))
        .await
        .map_err(|_| DiscoveryError::Dns("DoT TLS timeout".to_owned()))?
        .map_err(|e| DiscoveryError::Dns(e.to_string()))?;
    timeout(DOT_TIMEOUT, write_tcp_dns_message(&mut tls, query))
        .await
        .map_err(|_| DiscoveryError::Dns("DoT write timeout".to_owned()))??;
    timeout(DOT_TIMEOUT, read_tcp_dns_message(&mut tls))
        .await
        .map_err(|_| DiscoveryError::Dns("DoT read timeout".to_owned()))?
}

async fn write_tcp_dns_message<W: AsyncWriteExt + Unpin>(
    w: &mut W,
    msg: &[u8],
) -> Result<(), DiscoveryError> {
    let len = u16::try_from(msg.len())
        .map_err(|_| DiscoveryError::Dns("DNS query too large".to_owned()))?;
    w.write_all(&len.to_be_bytes())
        .await
        .map_err(|e| DiscoveryError::Dns(e.to_string()))?;
    w.write_all(msg)
        .await
        .map_err(|e| DiscoveryError::Dns(e.to_string()))?;
    w.flush()
        .await
        .map_err(|e| DiscoveryError::Dns(e.to_string()))
}

async fn read_tcp_dns_message<R: AsyncReadExt + Unpin>(
    r: &mut R,
) -> Result<Vec<u8>, DiscoveryError> {
    let mut len_buf = [0u8; 2];
    r.read_exact(&mut len_buf)
        .await
        .map_err(|e| DiscoveryError::Dns(e.to_string()))?;
    let len = u16::from_be_bytes(len_buf) as usize;
    let mut msg = vec![0u8; len];
    r.read_exact(&mut msg)
        .await
        .map_err(|e| DiscoveryError::Dns(e.to_string()))?;
    Ok(msg)
}

pub fn read_resolv_conf_nameservers() -> Vec<SocketAddr> {
    let Ok(text) = fs::read_to_string("/etc/resolv.conf") else {
        return Vec::new();
    };
    parse_resolv_conf(&text)
}

pub fn parse_resolv_conf(text: &str) -> Vec<SocketAddr> {
    let mut out = Vec::new();
    for line in text.lines() {
        let line = line.split('#').next().unwrap_or("").trim();
        if let Some(rest) = line.strip_prefix("nameserver") {
            let ip_str = rest.trim();
            if let Ok(ip) = ip_str.parse::<IpAddr>() {
                out.push(SocketAddr::new(ip, 53));
            }
        }
    }
    out
}

fn random_txid() -> u16 {
    let rng = ring::rand::SystemRandom::new();
    let mut b = [0u8; 2];
    let _ = ring::rand::SecureRandom::fill(&rng, &mut b);
    u16::from_be_bytes(b)
}

pub fn build_dns_query(txid: u16, name: &str, qtype: u16) -> Result<Vec<u8>, DiscoveryError> {
    let mut buf = Vec::with_capacity(64);
    buf.extend_from_slice(&txid.to_be_bytes());
    buf.extend_from_slice(&0x0100u16.to_be_bytes()); // RD = 1
    buf.extend_from_slice(&1u16.to_be_bytes()); // QDCOUNT = 1
    buf.extend_from_slice(&0u16.to_be_bytes()); // ANCOUNT = 0
    buf.extend_from_slice(&0u16.to_be_bytes()); // NSCOUNT = 0
    buf.extend_from_slice(&0u16.to_be_bytes()); // ARCOUNT = 0

    for label in name.trim_end_matches('.').split('.') {
        if label.is_empty() || label.len() > 63 {
            return Err(DiscoveryError::Dns(format!("invalid DNS label in '{name}'")));
        }
        buf.push(label.len() as u8);
        buf.extend_from_slice(label.as_bytes());
    }
    buf.push(0);
    buf.extend_from_slice(&qtype.to_be_bytes());
    buf.extend_from_slice(&CLASS_IN.to_be_bytes());
    Ok(buf)
}

pub fn parse_srv_response(msg: &[u8], expected_txid: u16) -> Result<Vec<SrvRecord>, DiscoveryError> {
    let (qdcount, ancount) = validate_header(msg, expected_txid)?;
    let mut off = 12;
    for _ in 0..qdcount {
        let (_, next) = read_name(msg, off)?;
        off = next.checked_add(4).ok_or_else(|| DiscoveryError::Dns("truncated question".into()))?;
        if off > msg.len() {
            return Err(DiscoveryError::Dns("truncated question".into()));
        }
    }

    let mut records = Vec::new();
    for _ in 0..ancount {
        let (_, next) = read_name(msg, off)?;
        if next + 10 > msg.len() {
            return Err(DiscoveryError::Dns("truncated answer header".into()));
        }
        let rtype = u16::from_be_bytes([msg[next], msg[next + 1]]);
        let rclass = u16::from_be_bytes([msg[next + 2], msg[next + 3]]);
        let rdlen = u16::from_be_bytes([msg[next + 8], msg[next + 9]]) as usize;
        let rdata_start = next + 10;
        let rdata_end = rdata_start + rdlen;
        if rdata_end > msg.len() {
            return Err(DiscoveryError::Dns("truncated answer rdata".into()));
        }
        if rtype == TYPE_SRV && rclass == CLASS_IN && rdlen >= 7 {
            let priority = u16::from_be_bytes([msg[rdata_start], msg[rdata_start + 1]]);
            let weight = u16::from_be_bytes([msg[rdata_start + 2], msg[rdata_start + 3]]);
            let port = u16::from_be_bytes([msg[rdata_start + 4], msg[rdata_start + 5]]);
            let (target, _) = read_name(msg, rdata_start + 6)?;
            records.push(SrvRecord {
                priority,
                weight,
                port,
                target,
            });
        }
        off = rdata_end;
    }
    Ok(records)
}

pub fn parse_addr_response(
    msg: &[u8],
    expected_txid: u16,
    want_type: u16,
) -> Result<Vec<IpAddr>, DiscoveryError> {
    let (qdcount, ancount) = validate_header(msg, expected_txid)?;
    let mut off = 12;
    for _ in 0..qdcount {
        let (_, next) = read_name(msg, off)?;
        off = next.checked_add(4).ok_or_else(|| DiscoveryError::Dns("truncated question".into()))?;
        if off > msg.len() {
            return Err(DiscoveryError::Dns("truncated question".into()));
        }
    }

    let mut ips = Vec::new();
    for _ in 0..ancount {
        let (_, next) = read_name(msg, off)?;
        if next + 10 > msg.len() {
            return Err(DiscoveryError::Dns("truncated answer header".into()));
        }
        let rtype = u16::from_be_bytes([msg[next], msg[next + 1]]);
        let rclass = u16::from_be_bytes([msg[next + 2], msg[next + 3]]);
        let rdlen = u16::from_be_bytes([msg[next + 8], msg[next + 9]]) as usize;
        let rdata_start = next + 10;
        let rdata_end = rdata_start + rdlen;
        if rdata_end > msg.len() {
            return Err(DiscoveryError::Dns("truncated answer rdata".into()));
        }
        if rtype == want_type && rclass == CLASS_IN {
            if want_type == TYPE_A && rdlen == 4 {
                ips.push(IpAddr::V4(Ipv4Addr::new(
                    msg[rdata_start],
                    msg[rdata_start + 1],
                    msg[rdata_start + 2],
                    msg[rdata_start + 3],
                )));
            } else if want_type == TYPE_AAAA && rdlen == 16 {
                let mut b = [0u8; 16];
                b.copy_from_slice(&msg[rdata_start..rdata_end]);
                ips.push(IpAddr::V6(Ipv6Addr::from(b)));
            }
        }
        off = rdata_end;
    }
    Ok(ips)
}

fn validate_header(msg: &[u8], expected_txid: u16) -> Result<(usize, usize), DiscoveryError> {
    if msg.len() < 12 {
        return Err(DiscoveryError::Dns("short DNS response".into()));
    }
    let txid = u16::from_be_bytes([msg[0], msg[1]]);
    if txid != expected_txid {
        return Err(DiscoveryError::Dns("DNS txid mismatch".into()));
    }
    let flags = u16::from_be_bytes([msg[2], msg[3]]);
    let rcode = flags & 0x000f;
    if rcode != 0 {
        return Err(DiscoveryError::Dns(format!("DNS rcode={rcode}")));
    }
    let qdcount = u16::from_be_bytes([msg[4], msg[5]]) as usize;
    let ancount = u16::from_be_bytes([msg[6], msg[7]]) as usize;
    Ok((qdcount, ancount))
}

fn read_name(msg: &[u8], start: usize) -> Result<(String, usize), DiscoveryError> {
    let mut labels = Vec::new();
    let mut pos = start;
    let mut end_pos = None;
    let mut jumps = 0u8;

    loop {
        if pos >= msg.len() {
            return Err(DiscoveryError::Dns("DNS name out of bounds".into()));
        }
        let len = msg[pos];
        if len == 0 {
            if end_pos.is_none() {
                end_pos = Some(pos + 1);
            }
            break;
        }
        if (len & 0xc0) == 0xc0 {
            if pos + 1 >= msg.len() {
                return Err(DiscoveryError::Dns("truncated DNS pointer".into()));
            }
            jumps += 1;
            if jumps > 16 {
                return Err(DiscoveryError::Dns("DNS compression loop".into()));
            }
            if end_pos.is_none() {
                end_pos = Some(pos + 2);
            }
            let ptr = (((len & 0x3f) as usize) << 8) | (msg[pos + 1] as usize);
            pos = ptr;
            continue;
        }
        if (len & 0xc0) != 0 {
            return Err(DiscoveryError::Dns("invalid DNS label tag".into()));
        }
        let label_start = pos + 1;
        let label_end = label_start + (len as usize);
        if label_end > msg.len() {
            return Err(DiscoveryError::Dns("truncated DNS label".into()));
        }
        let s = std::str::from_utf8(&msg[label_start..label_end])
            .map_err(|_| DiscoveryError::Dns("non-UTF8 DNS label".into()))?;
        labels.push(s.to_owned());
        pos = label_end;
    }

    Ok((labels.join("."), end_pos.unwrap_or(pos + 1)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_resolv_conf_and_srv_name() {
        let ns = parse_resolv_conf("# comment\nnameserver 192.168.1.1 # router\nnameserver 1.1.1.1\nsearch local\n");
        assert_eq!(
            ns,
            vec![
                SocketAddr::new(IpAddr::V4(Ipv4Addr::new(192, 168, 1, 1)), 53),
                SocketAddr::new(IpAddr::V4(Ipv4Addr::new(1, 1, 1, 1)), 53),
            ]
        );
        assert_eq!(srv_name_for_region(None), "_v2-origintunneld._tcp.argotunnel.com");
        assert_eq!(srv_name_for_region(Some("us")), "_us-v2-origintunneld._tcp.argotunnel.com");
    }

    #[test]
    fn parses_compressed_srv_and_a_records() {
        let mut msg = build_dns_query(0x1234, DEFAULT_SRV_NAME, TYPE_SRV).unwrap();
        msg[2] = 0x81;
        msg[3] = 0x80;
        msg[7] = 1; // ANCOUNT = 1
        // Answer pointing to name at offset 12.
        msg.extend_from_slice(&[0xc0, 0x0c]);
        msg.extend_from_slice(&TYPE_SRV.to_be_bytes());
        msg.extend_from_slice(&CLASS_IN.to_be_bytes());
        msg.extend_from_slice(&60u32.to_be_bytes());
        // RDATA: prio=1, weight=10, port=7844, "region1.v2.argotunnel.com"
        let target = b"\x07region1\x02v2\x0aargotunnel\x03com\x00";
        let rdlen = (6 + target.len()) as u16;
        msg.extend_from_slice(&rdlen.to_be_bytes());
        msg.extend_from_slice(&1u16.to_be_bytes());
        msg.extend_from_slice(&10u16.to_be_bytes());
        msg.extend_from_slice(&7844u16.to_be_bytes());
        msg.extend_from_slice(target);

        let srvs = parse_srv_response(&msg, 0x1234).unwrap();
        assert_eq!(
            srvs,
            vec![SrvRecord {
                priority: 1,
                weight: 10,
                port: 7844,
                target: "region1.v2.argotunnel.com".to_owned(),
            }]
        );

        let mut amsg = build_dns_query(0xabcd, "region1.v2.argotunnel.com", TYPE_A).unwrap();
        amsg[2] = 0x81;
        amsg[3] = 0x80;
        amsg[7] = 1;
        amsg.extend_from_slice(&[0xc0, 0x0c]);
        amsg.extend_from_slice(&TYPE_A.to_be_bytes());
        amsg.extend_from_slice(&CLASS_IN.to_be_bytes());
        amsg.extend_from_slice(&60u32.to_be_bytes());
        amsg.extend_from_slice(&4u16.to_be_bytes());
        amsg.extend_from_slice(&[198, 41, 192, 7]);
        let ips = parse_addr_response(&amsg, 0xabcd, TYPE_A).unwrap();
        assert_eq!(ips, vec![IpAddr::V4(Ipv4Addr::new(198, 41, 192, 7))]);
    }

    #[test]
    fn edge_pool_balances_and_rotates_edupconn() {
        let res = EdgeDiscoveryResult {
            source: DnsSource::SystemUdp,
            srv_records: vec![],
            region1: vec![
                EdgeAddr { ip: IpAddr::V4(Ipv4Addr::new(198, 41, 192, 1)), port: 7844, region: 1 },
                EdgeAddr { ip: IpAddr::V4(Ipv4Addr::new(198, 41, 192, 2)), port: 7844, region: 1 },
            ],
            region2: vec![
                EdgeAddr { ip: IpAddr::V4(Ipv4Addr::new(198, 41, 200, 1)), port: 7844, region: 2 },
                EdgeAddr { ip: IpAddr::V4(Ipv4Addr::new(198, 41, 200, 2)), port: 7844, region: 2 },
            ],
        };
        let mut pool = EdgePool::from_discovery(&res).unwrap();
        let c0 = pool.pick_for_conn(0);
        let c1 = pool.pick_for_conn(1);
        assert_eq!(c0.region, 1);
        assert_eq!(c1.region, 2);
        let c0_rot = pool.rotate_dup(0, &c0);
        assert_eq!(c0_rot.region, 1);
        assert_ne!(c0_rot.ip, c0.ip);
    }
}
