//! Lightweight local HTTP/1.1 JSON + binary field server for Sprint (`sprint_verify(mode="blocks")`)
//! and WebGPU scalar-field streaming.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use blocks_core::Result;
use serde_json::{Value, json};

use crate::rpc::{DaemonState, RpcRequest};

pub struct HttpServerHandle {
    addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl HttpServerHandle {
    /// Bind and spawn the local HTTP/1.1 server on `bind_addr` (pass `"127.0.0.1:0"` for an ephemeral port).
    pub fn spawn(bind_addr: &str, state: Arc<DaemonState>) -> Result<Self> {
        let listener = TcpListener::bind(bind_addr)?;
        let addr = listener.local_addr()?;
        listener.set_nonblocking(true)?;
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);

        let join = thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let st = Arc::clone(&state);
                        thread::spawn(move || handle_http(stream, st));
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        Ok(Self {
            addr,
            shutdown,
            join: Some(join),
        })
    }

    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn stop(mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

impl Drop for HttpServerHandle {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

fn handle_http(stream: TcpStream, state: Arc<DaemonState>) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let Ok(mut writer) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(stream);

    // Parse request line
    let mut req_line = String::new();
    if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
        return;
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        write_json(&mut writer, 400, &json!({ "error": "malformed HTTP request" }));
        return;
    }
    let method = parts[0];
    let path = parts[1];

    // Parse headers
    let mut content_length = 0usize;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':')
            && k.eq_ignore_ascii_case("content-length")
        {
            content_length = v.trim().parse().unwrap_or(0);
        }
    }

    // Read body
    let mut body = vec![0u8; content_length];
    if content_length > 0 && reader.read_exact(&mut body).is_err() {
        write_json(&mut writer, 400, &json!({ "error": "incomplete HTTP body" }));
        return;
    }

    match (method, path) {
        ("GET", "/v1/health") => {
            let resp = state.dispatch(RpcRequest {
                jsonrpc: "2.0".into(),
                id: Value::Null,
                method: "health".into(),
                params: Value::Null,
            });
            write_json(&mut writer, 200, &resp.result.unwrap_or(Value::Null));
        }
        ("POST", "/v1/rpc") => match serde_json::from_slice::<RpcRequest>(&body) {
            Ok(rpc_req) => {
                let resp = state.dispatch(rpc_req);
                write_json(&mut writer, 200, &serde_json::to_value(resp).unwrap());
            }
            Err(e) => write_json(
                &mut writer,
                400,
                &json!({ "error": format!("invalid JSON-RPC body: {e}") }),
            ),
        },
        ("POST", "/v1/sprint/verify") | ("POST", "/solve") => match serde_json::from_slice::<Value>(&body) {
            Ok(params) => {
                let resp = state.dispatch(RpcRequest {
                    jsonrpc: "2.0".into(),
                    id: json!(1),
                    method: "sprint_verify".into(),
                    params,
                });
                if let Some(err) = resp.error {
                    write_json(&mut writer, 400, &serde_json::to_value(err).unwrap());
                } else {
                    write_json(&mut writer, 200, &resp.result.unwrap_or(Value::Null));
                }
            }
            Err(e) => write_json(
                &mut writer,
                400,
                &json!({ "error": format!("invalid sprint_verify payload: {e}") }),
            ),
        },
        ("GET", p) if p.starts_with("/v1/fields/") => {
            let rest = &p["/v1/fields/".len()..];
            let mut segs = rest.splitn(2, '/');
            let study_id = segs.next().unwrap_or("");
            let field_name = segs.next().unwrap_or("default");
            match state.extract_field(study_id, field_name) {
                Ok(fb) => {
                    let raw: &[u8] = bytemuck::cast_slice(&fb.data);
                    let header = format!(
                        "HTTP/1.1 200 OK\r\n\
                         Content-Type: application/octet-stream\r\n\
                         Content-Length: {}\r\n\
                         X-Blocks-Field: {}\r\n\
                         X-Blocks-Unit: {}\r\n\
                         X-Blocks-Dims: {},{},{}\r\n\
                         X-Blocks-Origin: {},{},{}\r\n\
                         X-Blocks-Voxel-Size: {}\r\n\
                         X-Blocks-Components: {}\r\n\
                         Connection: close\r\n\r\n",
                        raw.len(),
                        fb.field_name,
                        fb.unit,
                        fb.dims[0],
                        fb.dims[1],
                        fb.dims[2],
                        fb.origin_m[0],
                        fb.origin_m[1],
                        fb.origin_m[2],
                        fb.voxel_size_m,
                        fb.components
                    );
                    let _ = writer.write_all(header.as_bytes());
                    let _ = writer.write_all(raw);
                    let _ = writer.flush();
                }
                Err(e) => write_json(&mut writer, 404, &json!({ "error": e.to_string() })),
            }
        }
        _ => write_json(&mut writer, 404, &json!({ "error": "not found" })),
    }
}

fn write_json(writer: &mut TcpStream, status: u16, body: &Value) {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        _ => "Error",
    };
    let payload = serde_json::to_vec(body).unwrap_or_else(|_| b"{}".to_vec());
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n",
        payload.len()
    );
    let _ = writer.write_all(header.as_bytes());
    let _ = writer.write_all(&payload);
    let _ = writer.flush();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use blocks_engine::Session;
    use crate::ipc::{IpcClient, IpcServerHandle};
    use crate::shm::{ShmFieldDescriptor, ShmPool, read_field_f32};

    #[test]
    fn blocksd_unix_ipc_http_sprint_verify_and_mmap_shm_roundtrip() {
        let pid = std::process::id();
        let sock = std::env::temp_dir().join(format!("blocks_test_{pid}.sock"));
        let shm_path = std::env::temp_dir().join(format!("blocks_test_{pid}.shm"));

        let session = Session::new(512 * 1024 * 1024);
        let shm = ShmPool::create(&shm_path, 16 * 1024 * 1024).unwrap();
        let state = DaemonState::new(session, shm);

        let ipc_srv = IpcServerHandle::spawn(&sock, Arc::clone(&state)).unwrap();
        let http_srv = HttpServerHandle::spawn("127.0.0.1:0", Arc::clone(&state)).unwrap();

        // 1. Unix domain socket JSON-RPC 2.0 round-trip: load -> configure -> solve -> publish shm -> mmap read
        let mut client = IpcClient::connect(&sock).unwrap();
        let health = client.call("health", Value::Null).unwrap();
        assert_eq!(health["status"], "ok");

        let model = client
            .call(
                "load_geometry",
                json!({
                    "name": "beam",
                    "source": { "kind": "box", "min_m": [0.0, 0.0, 0.0], "max_m": [0.1, 0.01, 0.01] }
                }),
            )
            .unwrap();
        let model_id = model["model_id"].as_str().unwrap().to_string();

        let study = client
            .call(
                "configure_study",
                json!({
                    "model_id": model_id,
                    "spec": {
                        "name": "ipc_cantilever",
                        "physics": "solid_mechanics",
                        "solid_material": {
                            "name": "Steel",
                            "youngs_modulus_pa": 200e9,
                            "poissons_ratio": 0.3,
                            "density_kg_m3": 7850.0,
                            "yield_strength_pa": 250e6,
                            "thermal_conductivity_w_mk": null,
                            "specific_heat_j_kgk": null,
                            "thermal_expansion_1_k": null,
                            "dynamic_viscosity_pa_s": null
                        },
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
                }),
            )
            .unwrap();
        let study_id = study["study_id"].as_str().unwrap().to_string();

        let solved = client
            .call("solve", json!({ "study_id": study_id }))
            .unwrap();
        let disp_m = solved["estimates"]["max_displacement_m"].as_f64().unwrap();
        assert!(disp_m > 1.0e-3 && disp_m < 2.0e-3, "disp_m={disp_m}");

        // Publish von Mises stress into mmap shared memory ring & read back zero-copy!
        let desc_val = client
            .call(
                "publish_field_shm",
                json!({ "study_id": study_id, "field_name": "von_mises_pa" }),
            )
            .unwrap();
        let desc: ShmFieldDescriptor = serde_json::from_value(desc_val).unwrap();
        let field_data = read_field_f32(&desc).unwrap();
        assert_eq!(
            field_data.len(),
            (desc.dims[0] * desc.dims[1] * desc.dims[2]) as usize
        );
        let peak_shm = field_data.iter().copied().fold(0.0f32, f32::max);
        assert!(peak_shm > 50e6, "expected > 50 MPa in shm field, got {peak_shm}");

        // 2. HTTP /v1/sprint/verify endpoint round-trip (Sprint EntityRef face_pick_id mesh + mm/MPa manifest)
        let sprint_body = json!({
            "name": "sprint_cantilever",
            "voxel_size_m": 0.0025,
            "publish_shm": true,
            "mesh": {
                "vertices_in_mm": true,
                "vertices": [
                    [0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [100.0, 10.0, 0.0], [0.0, 10.0, 0.0],
                    [0.0, 0.0, 10.0], [100.0, 0.0, 10.0], [100.0, 10.0, 10.0], [0.0, 10.0, 10.0]
                ],
                "indices": [
                    [0, 3, 7], [0, 7, 4], // x_min = 1
                    [1, 5, 6], [1, 6, 2], // x_max = 2
                    [0, 1, 5], [0, 5, 4], // y_min = 3
                    [3, 2, 6], [3, 6, 7], // y_max = 4
                    [0, 2, 1], [0, 3, 2], // z_min = 5
                    [4, 5, 6], [4, 6, 7]  // z_max = 6
                ],
                "face_pick_ids": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6],
                "face_id_to_entity_ref": {
                    "1": "b1:F01", "2": "b1:F02", "3": "b1:F03",
                    "4": "b1:F04", "5": "b1:F05", "6": "b1:F06"
                }
            },
            "manifest": {
                "schema_version": "0.1",
                "units": { "length": "mm", "force": "N", "stress": "MPa" },
                "materials": {
                    "b1": { "name": "6061-T6 Aluminum", "E_mpa": 68900.0, "nu": 0.33, "rho_kg_m3": 2700.0, "yield_mpa": 276.0 }
                },
                "boundary_conditions": [
                    { "id": "bc_fix", "type": "fixed_support", "targets": ["b1:F01"] },
                    { "id": "bc_load", "type": "bearing_load", "targets": ["b1:F02"], "force_n": [0.0, -500.0, 0.0] }
                ]
            }
        });
        let payload = serde_json::to_vec(&sprint_body).unwrap();
        let mut tcp = TcpStream::connect(http_srv.addr()).unwrap();
        write!(
            tcp,
            "POST /v1/sprint/verify HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            payload.len()
        )
        .unwrap();
        tcp.write_all(&payload).unwrap();
        let mut resp_bytes = Vec::new();
        tcp.read_to_end(&mut resp_bytes).unwrap();
        let resp_str = String::from_utf8(resp_bytes).unwrap();
        let (_, json_body) = resp_str.split_once("\r\n\r\n").unwrap();
        let v: Value = serde_json::from_str(json_body).unwrap();
        assert!(v["max_disp_mm"].as_f64().unwrap() > 3.5);
        assert!(v["max_stress_mpa"].as_f64().unwrap() > 80.0);
        assert!(v["shm_field_id"].is_string());

        // 3. HTTP binary field endpoint GET /v1/fields/<study_id>/von_mises_pa
        let mut tcp2 = TcpStream::connect(http_srv.addr()).unwrap();
        write!(
            tcp2,
            "GET /v1/fields/{study_id}/von_mises_pa HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
        )
        .unwrap();
        let mut bin_resp = Vec::new();
        tcp2.read_to_end(&mut bin_resp).unwrap();
        let sep = bin_resp.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
        let headers = std::str::from_utf8(&bin_resp[..sep]).unwrap();
        assert!(headers.contains("200 OK"));
        assert!(headers.contains("X-Blocks-Unit: Pa"));
        let raw_body = &bin_resp[sep + 4..];
        assert_eq!(raw_body.len(), desc.byte_len);

        ipc_srv.stop();
        http_srv.stop();
    }
}
