//! Shared helpers for the blocksd integration tests.
#![allow(dead_code)]

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use blocks_engine::Session;
use blocksd::{DaemonState, HttpConfig, HttpServerHandle, StateConfig, WorkspaceRoots};
use serde_json::{Value, json};

pub const TOKEN: &str = "test-token-0123456789abcdef0123456789abcdef";

static N: AtomicU64 = AtomicU64::new(0);

/// A fresh, empty, uniquely named directory under the system temp dir.
pub fn unique_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!(
        "blocksd_it_{tag}_{}_{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A short socket path (macOS limits sun_path to 104 bytes).
pub fn unique_sock(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "bd_{tag}_{}_{}.sock",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ))
}

/// State backed by a CPU-only session (cheap to build; used by everything that does not need
/// the auto-selected backend).
pub fn state_with(roots: WorkspaceRoots, max_queued_jobs: usize) -> Arc<DaemonState> {
    blocksd::log::set_enabled(false);
    DaemonState::new(
        || Session::new_cpu_only(512 * 1024 * 1024),
        StateConfig {
            workspace_roots: roots,
            max_queued_jobs,
        },
    )
    .unwrap()
}

/// State backed by the default (auto backend) session, as the daemon itself builds it.
pub fn state_default_backend() -> Arc<DaemonState> {
    blocksd::log::set_enabled(false);
    DaemonState::new(|| Session::new(512 * 1024 * 1024), StateConfig::default()).unwrap()
}

pub fn state() -> Arc<DaemonState> {
    state_with(WorkspaceRoots::none(), 32)
}

pub fn http(state: &Arc<DaemonState>) -> HttpServerHandle {
    HttpServerHandle::spawn("127.0.0.1:0", Arc::clone(state), HttpConfig::new(TOKEN)).unwrap()
}

pub struct HttpReply {
    pub status: u16,
    pub headers: String,
    pub body: Vec<u8>,
}

impl HttpReply {
    pub fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or_else(|e| {
            panic!(
                "body is not JSON ({e}): {}",
                String::from_utf8_lossy(&self.body)
            )
        })
    }
}

pub fn parse_reply(raw: &[u8]) -> HttpReply {
    let sep = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .unwrap_or_else(|| {
            panic!(
                "no header terminator in reply: {}",
                String::from_utf8_lossy(raw)
            )
        });
    let headers = String::from_utf8_lossy(&raw[..sep]).into_owned();
    let status: u16 = headers
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| panic!("no status in: {headers}"));
    HttpReply {
        status,
        headers,
        body: raw[sep + 4..].to_vec(),
    }
}

/// Send raw bytes and read the whole reply.
pub fn raw_request(addr: SocketAddr, bytes: &[u8]) -> HttpReply {
    let mut tcp = TcpStream::connect(addr).unwrap();
    tcp.set_read_timeout(Some(Duration::from_secs(120)))
        .unwrap();
    tcp.write_all(bytes).unwrap();
    let mut out = Vec::new();
    let _ = tcp.read_to_end(&mut out);
    parse_reply(&out)
}

/// A well-formed authenticated request (correct Host, token, JSON content type for POST).
pub fn request(addr: SocketAddr, method: &str, path: &str, body: Option<&Value>) -> HttpReply {
    request_with(
        addr,
        method,
        path,
        body,
        &[("Authorization", &format!("Bearer {TOKEN}"))],
    )
}

/// A well-formed request with caller-chosen extra headers (no Authorization unless given).
pub fn request_with(
    addr: SocketAddr,
    method: &str,
    path: &str,
    body: Option<&Value>,
    headers: &[(&str, &str)],
) -> HttpReply {
    let payload = body
        .map(|b| serde_json::to_vec(b).unwrap())
        .unwrap_or_default();
    let mut head = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n",
        addr.port()
    );
    for (k, v) in headers {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    if body.is_some() {
        head.push_str(&format!(
            "Content-Type: application/json\r\nContent-Length: {}\r\n",
            payload.len()
        ));
    }
    head.push_str("Connection: close\r\n\r\n");
    let mut bytes = head.into_bytes();
    bytes.extend_from_slice(&payload);
    raw_request(addr, &bytes)
}

/// JSON-RPC over HTTP; returns (http status, envelope).
pub fn rpc(addr: SocketAddr, method: &str, params: Value) -> (u16, Value) {
    let r = request(
        addr,
        "POST",
        "/v1/rpc",
        Some(&json!({ "jsonrpc": "2.0", "id": 7, "method": method, "params": params })),
    );
    (r.status, r.json())
}

pub fn steel() -> Value {
    json!({
        "name": "Steel",
        "youngs_modulus_pa": 200e9,
        "poissons_ratio": 0.3,
        "density_kg_m3": 7850.0,
        "yield_strength_pa": 250e6,
        "thermal_conductivity_w_mk": null,
        "specific_heat_j_kgk": null,
        "thermal_expansion_1_k": null,
        "dynamic_viscosity_pa_s": null
    })
}

/// `configure_study` params for a 100 x 10 x 10 mm cantilever on a box model.
pub fn cantilever_spec(model_id: &str) -> Value {
    json!({
        "model_id": model_id,
        "spec": {
            "name": "cantilever",
            "physics": "solid_mechanics",
            "solid_material": steel(),
            "fluid_material": null,
            "features": [
                { "id": "fix", "type": "fixed", "targets": ["x_min"], "values": {} },
                { "id": "load", "type": "force", "targets": ["x_max"], "values": { "y": -500.0 } }
            ],
            "settings": {
                "voxel_size_m": 0.0025,
                "target_active_voxels": 50000,
                "relative_tolerance": 1e-3,
                "max_iterations": 40,
                "warm_start": true,
                "backend": "auto"
            }
        }
    })
}

pub fn box_geometry() -> Value {
    json!({
        "name": "beam",
        "source": { "kind": "box", "min_m": [0.0, 0.0, 0.0], "max_m": [0.1, 0.01, 0.01] }
    })
}

/// The Sprint verify body used by the original round-trip test (100 x 10 x 10 mm, 500 N tip load).
pub fn sprint_body() -> Value {
    json!({
        "name": "sprint_cantilever",
        "voxel_size_m": 0.0025,
        "mesh": {
            "vertices_in_mm": true,
            "vertices": [
                [0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [100.0, 10.0, 0.0], [0.0, 10.0, 0.0],
                [0.0, 0.0, 10.0], [100.0, 0.0, 10.0], [100.0, 10.0, 10.0], [0.0, 10.0, 10.0]
            ],
            "indices": [
                [0, 7, 3], [0, 4, 7],
                [1, 6, 5], [1, 2, 6],
                [0, 1, 5], [0, 5, 4],
                [3, 6, 2], [3, 7, 6],
                [0, 2, 1], [0, 3, 2],
                [4, 5, 6], [4, 6, 7]
            ],
            "face_pick_ids": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6],
            "face_id_to_entity_ref": {
                "1": "b1:F01", "2": "b1:F02", "3": "b1:F03",
                "4": "b1:F04", "5": "b1:F05", "6": "b1:F06"
            }
        },
        "manifest": {
            "schema_version": "0.2",
            "units": { "length": "mm", "force": "N", "stress": "MPa" },
            "materials": {
                "b1": { "name": "6061-T6 Aluminum", "E_mpa": 68900.0, "nu": 0.33, "rho_kg_m3": 2700.0, "yield_mpa": 276.0 }
            },
            "boundary_conditions": [
                { "id": "bc_fix", "kind": "fixed_support", "targets": ["b1:F01"] },
                { "id": "bc_load", "kind": "bearing_load", "targets": ["b1:F02"], "force_n": [0.0, -500.0, 0.0] }
            ]
        }
    })
}
