//! Asks the local phonegpud daemon which phone GPUs are connected right now.

use serde_json::Value;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::Duration;

/// What the phone's browser reported about its GPU (WebGPU adapter info + limits).
#[derive(Clone, Debug, Default)]
pub struct PhoneInfo {
    pub worker_id: u64,
    pub name: String,
    pub is_iphone: bool,
    /// A worker page on this laptop itself (the laptop's GPU), not a phone.
    pub local: bool,
    pub features: Vec<String>,
    pub limits: serde_json::Map<String, Value>,
}

impl PhoneInfo {
    pub fn limit(&self, key: &str, fallback: u64) -> u64 {
        self.limits.get(key).and_then(Value::as_u64).unwrap_or(fallback)
    }
    pub fn has(&self, feature: &str) -> bool {
        self.features.iter().any(|f| f == feature)
    }
}

fn daemon_port() -> u16 {
    std::env::var("PHONEGPU_PORT").ok().and_then(|p| p.parse().ok()).unwrap_or(8765)
}

fn http_get(path: &str) -> Option<String> {
    let addr = SocketAddr::from(([127, 0, 0, 1], daemon_port()));
    let mut s = TcpStream::connect_timeout(&addr, Duration::from_millis(300)).ok()?;
    s.set_read_timeout(Some(Duration::from_secs(2))).ok()?;
    write!(s, "GET {path} HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n").ok()?;
    let mut raw = String::new();
    s.read_to_string(&mut raw).ok()?;
    let (head, body) = raw.split_once("\r\n\r\n")?;
    head.starts_with("HTTP/1.1 200").then(|| body.to_string())
}

/// Send one job to the phone through the daemon and wait for its reply.
/// Wire format both ways: [u32 LE header length][JSON header][buffers back to back].
pub fn run_job(header: Value, buffers: &[(String, Vec<u8>)]) -> Result<(Value, Vec<(String, Vec<u8>)>), String> {
    finish_job(start_job(header, buffers, None)?)
}

type Reply = (Value, Vec<(String, Vec<u8>)>);

/// Send a job and return without waiting for the answer. `seq` numbers jobs so the daemon can
/// keep them in order even when several uploads are in flight at once.
/// One message: [u32 LE header length][JSON header][buffers back to back].
pub fn encode(mut header: Value, buffers: &[(String, Vec<u8>)]) -> Result<Vec<u8>, String> {
    header["buffers"] = buffers.iter().map(|(n, b)| serde_json::json!({ "name": n, "size": b.len() })).collect();
    let head = serde_json::to_vec(&header).map_err(|e| e.to_string())?;
    let mut body = Vec::with_capacity(4 + head.len() + buffers.iter().map(|b| b.1.len()).sum::<usize>());
    body.extend_from_slice(&(head.len() as u32).to_le_bytes());
    body.extend_from_slice(&head);
    for (_, b) in buffers {
        body.extend_from_slice(b);
    }
    Ok(body)
}

pub fn start_job(mut header: Value, buffers: &[(String, Vec<u8>)], seq: Option<u64>) -> Result<TcpStream, String> {
    if let Some(seq) = seq {
        header["stream"] = std::process::id().into();
        header["seq"] = seq.into();
    }
    let body = encode(header, buffers)?;

    let addr = SocketAddr::from(([127, 0, 0, 1], daemon_port()));
    let mut s = TcpStream::connect_timeout(&addr, Duration::from_millis(500)).map_err(|e| format!("daemon not running: {e}"))?;
    s.set_read_timeout(Some(Duration::from_secs(130))).ok();
    write!(s, "POST /api/job?wait=5 HTTP/1.0\r\nHost: 127.0.0.1\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\n\r\n", body.len())
        .map_err(|e| e.to_string())?;
    s.write_all(&body).map_err(|e| e.to_string())?;
    Ok(s)
}

pub fn finish_job(mut s: TcpStream) -> Result<Reply, String> {
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).map_err(|e| e.to_string())?;

    let split = raw.windows(4).position(|w| w == b"\r\n\r\n").ok_or("bad reply from daemon")?;
    let status = String::from_utf8_lossy(&raw[..split]).to_string();
    let rest = &raw[split + 4..];
    if !status.starts_with("HTTP/1.1 200") {
        return Err(format!("{} {}", status.lines().next().unwrap_or(""), String::from_utf8_lossy(rest)));
    }
    if rest.len() < 4 {
        return Err("short reply".into());
    }
    let hlen = u32::from_le_bytes(rest[..4].try_into().unwrap()) as usize;
    let reply: Value = serde_json::from_slice(&rest[4..4 + hlen]).map_err(|e| e.to_string())?;
    if let Some(err) = reply["error"].as_str() {
        return Err(format!("phone: {err}"));
    }
    let mut pos = 4 + hlen;
    let mut out = vec![];
    for b in reply["buffers"].as_array().into_iter().flatten() {
        let size = b["size"].as_u64().unwrap_or(0) as usize;
        out.push((b["name"].as_str().unwrap_or("").to_string(), rest[pos..pos + size].to_vec()));
        pos += size;
    }
    Ok((reply, out))
}

/// Connected, ready phones. Empty if the daemon isn't running or nothing is connected,
/// in which case the driver reports no GPUs and apps fall back to the laptop's own GPU.
pub fn connected_phones() -> Vec<PhoneInfo> {
    let Some(body) = http_get("/api/status") else { return vec![] };
    let Ok(status) = serde_json::from_str::<Value>(&body) else { return vec![] };
    let mut out = vec![];
    for w in status["workers"].as_array().into_iter().flatten() {
        // The PhoneGPU iPhone app's own link does AI only (it has no WebGPU to draw with); only
        // its game page, which connects separately, is a GPU.
        if w["ready"] != Value::Bool(true) || w["native"] == Value::Bool(true) {
            continue;
        }
        let info = &w["info"];
        let adapter = &info["adapter"];
        let ua = info["ua"].as_str().unwrap_or("");
        let is_iphone = ua.contains("iPhone");
        let desc: Vec<&str> = ["vendor", "architecture", "description"]
            .iter()
            .filter_map(|k| adapter[*k].as_str())
            .filter(|s| !s.is_empty())
            .collect();
        let kind = if is_iphone { "iPhone" } else if ua.contains("iPad") { "iPad" } else { "Browser" };
        out.push(PhoneInfo {
            worker_id: w["id"].as_u64().unwrap_or(0),
            name: format!("PhoneGPU {kind} #{} ({})", w["id"], if desc.is_empty() { "WebGPU".into() } else { desc.join(" ") }),
            is_iphone,
            local: w["local"].as_bool().unwrap_or(false),
            features: adapter["features"]
                .as_array()
                .map(|a| a.iter().filter_map(|f| f.as_str().map(String::from)).collect())
                .unwrap_or_default(),
            limits: adapter["limits"].as_object().cloned().unwrap_or_default(),
        });
    }
    out
}
