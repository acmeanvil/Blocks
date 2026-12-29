//! Unified JSON-RPC 2.0 dispatcher shared across Unix domain socket IPC and local HTTP/1.1.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use blocks_core::{Aabb, BlocksError, SolverSettings, StudySpec};
use blocks_engine::{
    FieldBuffer, GeometrySourceSpec, LoadGeometryRequest, ProbeQuery, Session, SolveOptions,
};
use blocks_puzzle::sprint::{
    SprintMeshPayload, SprintTagManifest, SprintVerifyResponse, hotspots_to_sprint,
    sprint_manifest_to_study_spec,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::shm::ShmPool;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RpcRequest {
    #[serde(default = "default_jsonrpc")]
    pub jsonrpc: String,
    #[serde(default)]
    pub id: Value,
    pub method: String,
    #[serde(default)]
    pub params: Value,
}

fn default_jsonrpc() -> String {
    "2.0".into()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RpcError {
    pub code: i32,
    pub error_code: String,
    pub message: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RpcResponse {
    pub jsonrpc: String,
    pub id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<RpcError>,
}

impl RpcResponse {
    pub fn ok(id: Value, result: Value) -> Self {
        Self {
            jsonrpc: "2.0".into(),
            id,
            result: Some(result),
            error: None,
        }
    }

    pub fn err(id: Value, code: i32, err: &BlocksError) -> Self {
        Self {
            jsonrpc: "2.0".into(),
            id,
            result: None,
            error: Some(RpcError {
                code,
                error_code: err.code().into(),
                message: err.to_string(),
            }),
        }
    }

    pub fn err_msg(id: Value, code: i32, error_code: &str, message: impl Into<String>) -> Self {
        Self {
            jsonrpc: "2.0".into(),
            id,
            result: None,
            error: Some(RpcError {
                code,
                error_code: error_code.into(),
                message: message.into(),
            }),
        }
    }
}

/// Shared daemon state wrapping `blocks-engine::Session`, `ShmPool`, and cooperative cancellation.
pub struct DaemonState {
    pub session: Mutex<Session>,
    pub shm: Mutex<ShmPool>,
    pub cancel_flag: Arc<AtomicBool>,
    pub last_activity_s: AtomicU64,
}

impl DaemonState {
    pub fn new(session: Session, shm: ShmPool) -> Arc<Self> {
        Arc::new(Self {
            session: Mutex::new(session),
            shm: Mutex::new(shm),
            cancel_flag: Arc::new(AtomicBool::new(false)),
            last_activity_s: AtomicU64::new(now_unix_s()),
        })
    }

    pub fn touch(&self) {
        self.last_activity_s.store(now_unix_s(), Ordering::Relaxed);
    }

    pub fn idle_seconds(&self) -> u64 {
        now_unix_s().saturating_sub(self.last_activity_s.load(Ordering::Relaxed))
    }

    pub fn extract_field(&self, study_id: &str, field_name: &str) -> blocks_core::Result<FieldBuffer> {
        self.touch();
        let sess = self.session.lock().unwrap();
        sess.extract_field_f32(study_id, field_name)
    }

    /// Dispatch a single JSON-RPC 2.0 request.
    pub fn dispatch(&self, req: RpcRequest) -> RpcResponse {
        self.touch();
        let id = req.id.clone();
        match self.dispatch_inner(&req.method, req.params) {
            Ok(val) => RpcResponse::ok(id, val),
            Err(e) => RpcResponse::err(id, -32000, &e),
        }
    }

    fn dispatch_inner(&self, method: &str, params: Value) -> blocks_core::Result<Value> {
        match method {
            "health" => {
                let sess = self.session.lock().unwrap();
                Ok(json!({
                    "status": "ok",
                    "version": env!("CARGO_PKG_VERSION"),
                    "backend": sess.backend_name(),
                    "memory_budget_bytes": sess.memory_budget_bytes(),
                }))
            }
            "cancel" => {
                self.cancel_flag.store(true, Ordering::Relaxed);
                Ok(json!({ "cancelled": true }))
            }
            "load_geometry" => {
                let req: LoadGeometryRequest = parse_params(params)?;
                let mut sess = self.session.lock().unwrap();
                to_json(sess.load_geometry(req)?)
            }
            "update_geometry" => {
                #[derive(Deserialize)]
                struct P {
                    model_id: String,
                    source: GeometrySourceSpec,
                    #[serde(default)]
                    target_voxels: Option<usize>,
                }
                let p: P = parse_params(params)?;
                let mut sess = self.session.lock().unwrap();
                to_json(sess.update_geometry(&p.model_id, &p.source, p.target_voxels)?)
            }
            "configure_study" => {
                #[derive(Deserialize)]
                struct P {
                    model_id: String,
                    spec: StudySpec,
                    #[serde(default)]
                    fluid_domain_min_m: Option<[f32; 3]>,
                    #[serde(default)]
                    fluid_domain_max_m: Option<[f32; 3]>,
                }
                let p: P = parse_params(params)?;
                let dom = match (p.fluid_domain_min_m, p.fluid_domain_max_m) {
                    (Some(mn), Some(mx)) => Some(Aabb::new(mn, mx)),
                    _ => None,
                };
                let mut sess = self.session.lock().unwrap();
                to_json(sess.configure_study(&p.model_id, p.spec, dom)?)
            }
            "solve" => {
                #[derive(Deserialize)]
                struct P {
                    study_id: String,
                    #[serde(default)]
                    options: SolveOptions,
                }
                let p: P = parse_params(params)?;
                self.cancel_flag.store(false, Ordering::Relaxed);
                let mut sess = self.session.lock().unwrap();
                to_json(sess.solve(&p.study_id, p.options, Some(&self.cancel_flag))?)
            }
            "probe" => {
                #[derive(Deserialize)]
                struct P {
                    study_id: String,
                    #[serde(default)]
                    query: ProbeQuery,
                }
                let p: P = parse_params(params)?;
                let sess = self.session.lock().unwrap();
                to_json(sess.probe(&p.study_id, p.query)?)
            }
            "compare" => {
                #[derive(Deserialize)]
                struct P {
                    study_a: String,
                    study_b: String,
                }
                let p: P = parse_params(params)?;
                let sess = self.session.lock().unwrap();
                to_json(sess.compare(&p.study_a, &p.study_b)?)
            }
            "export_puzzle" => {
                #[derive(Deserialize)]
                struct P {
                    study_id: String,
                    out_dir: PathBuf,
                    #[serde(default)]
                    design_name: Option<String>,
                    #[serde(default = "default_true")]
                    write_vti: bool,
                }
                let p: P = parse_params(params)?;
                let sess = self.session.lock().unwrap();
                to_json(sess.export_puzzle(
                    &p.study_id,
                    &p.out_dir,
                    p.design_name.as_deref(),
                    p.write_vti,
                )?)
            }
            "publish_field_shm" => {
                #[derive(Deserialize)]
                struct P {
                    study_id: String,
                    #[serde(default = "default_field")]
                    field_name: String,
                }
                let p: P = parse_params(params)?;
                let field = {
                    let sess = self.session.lock().unwrap();
                    sess.extract_field_f32(&p.study_id, &p.field_name)?
                };
                let mut shm = self.shm.lock().unwrap();
                to_json(shm.write_field(&field)?)
            }
            "sprint_verify" => {
                #[derive(Deserialize)]
                struct P {
                    #[serde(default = "default_part")]
                    name: String,
                    mesh: SprintMeshPayload,
                    manifest: SprintTagManifest,
                    #[serde(default)]
                    voxel_size_m: Option<f32>,
                    #[serde(default = "default_true")]
                    publish_shm: bool,
                }
                let p: P = parse_params(params)?;
                let resp = self.run_sprint_verify(
                    &p.name,
                    p.mesh,
                    &p.manifest,
                    p.voxel_size_m,
                    p.publish_shm,
                )?;
                to_json(resp)
            }
            other => Err(BlocksError::InvalidParameter(format!(
                "unknown RPC method '{other}'"
            ))),
        }
    }

    /// Execute the single-round-trip `Sprint <-> Blocks` `sprint_verify(mode="blocks")` flow.
    pub fn run_sprint_verify(
        &self,
        name: &str,
        mesh: SprintMeshPayload,
        manifest: &SprintTagManifest,
        voxel_size_m: Option<f32>,
        publish_shm: bool,
    ) -> blocks_core::Result<SprintVerifyResponse> {
        let mut settings = SolverSettings::default();
        settings.voxel_size_m = voxel_size_m;
        let study_spec = sprint_manifest_to_study_spec(name, manifest, settings)?;

        self.cancel_flag.store(false, Ordering::Relaxed);
        let (model_id, study_id, summary, field_buf) = {
            let mut sess = self.session.lock().unwrap();
            let model = sess.load_geometry(LoadGeometryRequest {
                name: name.into(),
                source: GeometrySourceSpec::SprintMesh { payload: mesh },
                target_voxels: None,
            })?;
            let study = sess.configure_study(&model.model_id, study_spec, None)?;
            let summary = sess.solve(
                &study.study_id,
                SolveOptions::default(),
                Some(&self.cancel_flag),
            )?;
            let field_buf = if publish_shm {
                sess.extract_field_f32(&study.study_id, "von_mises_pa").ok()
            } else {
                None
            };
            (model.model_id, study.study_id, summary, field_buf)
        };

        let shm_field_id = if let Some(fb) = field_buf {
            let mut shm = self.shm.lock().unwrap();
            shm.write_field(&fb).ok().map(|d| d.shm_id)
        } else {
            None
        };

        Ok(SprintVerifyResponse {
            model_id,
            study_id: Some(study_id),
            max_stress_mpa: summary.estimates.peak_von_mises_pa.unwrap_or(0.0) * 1e-6,
            min_safety_factor: summary.estimates.min_safety_factor,
            max_disp_mm: summary.estimates.max_displacement_m.unwrap_or(0.0) * 1e3,
            solve_time_ms: summary.estimates.solve_time_ms.unwrap_or(0.0),
            hotspots: hotspots_to_sprint(&summary.hotspots),
            confidence: summary.confidence,
            shm_field_id,
        })
    }
}

fn default_true() -> bool {
    true
}
fn default_field() -> String {
    "default".into()
}
fn default_part() -> String {
    "sprint_part".into()
}

fn parse_params<T: for<'de> Deserialize<'de>>(params: Value) -> blocks_core::Result<T> {
    serde_json::from_value(params)
        .map_err(|e| BlocksError::InvalidParameter(format!("invalid RPC params: {e}")))
}

fn to_json<T: Serialize>(v: T) -> blocks_core::Result<Value> {
    serde_json::to_value(v)
        .map_err(|e| BlocksError::InvalidParameter(format!("serialization error: {e}")))
}

fn now_unix_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}
