//! JSON-RPC 2.0 dispatcher shared by the Unix-socket IPC server and the local HTTP server.
//!
//! # Error contract
//!
//! Every failure carries a JSON-RPC `code`, a stable machine-readable `error_code`, a human
//! `message` and (over HTTP) a status. Nothing is collapsed into one catch-all code.
//!
//! | JSON-RPC code | `error_code`            | HTTP | Meaning |
//! |---|---|---|---|
//! | -32700 | `parse_error`        | 400 | body / line is not JSON |
//! | -32600 | `invalid_request`    | 400 | not a JSON-RPC 2.0 request object |
//! | -32601 | `method_not_found`   | 404 | unknown RPC method |
//! | -32602 | `invalid_params`     | 400 | params do not match the method (unknown fields included) |
//! | -32000 | `solver_failure`     | 500 | the solver failed, or produced a non-finite result (`data.reason = "non_finite_result"`) |
//! | -32001 | `invalid_parameter`, `invalid_geometry`, `invalid_mesh`, `unbounded_sdf`, `empty_domain`, `unsupported_feature`, `ill_posed`, `memory_budget_exceeded` | 422 | well-formed request the engine cannot honour |
//! | -32002 | `not_found`          | 404 | unknown model, study or job id (`BlocksError::NotFound`) |
//! | -32003 | `path_not_allowed`   | 403 | file-system path outside the workspace roots |
//! | -32004 | `cancelled`          | 409 | the job was cancelled |
//! | -32005 | `busy`               | 503 | job queue full |
//! | -32006 | `internal_panic`     | 500 | the solver panicked; the session was rebuilt |
//! | -32007 | `io_error`           | 500 | file-system error |
//! | -32008 | `gpu_unavailable`    | 500 | compute backend unavailable |
//! | -32010 | `not_solved`         | 409 | the study has no solution (never solved, or evicted) (`BlocksError::NotSolved`) |
//! | -32011 | `removed`            | 410 | the method was removed (shared-memory data plane) |
//! | -32012 | `unavailable`        | 503 | solver worker not running |
//! | -32013 | `job_id_conflict`    | 409 | the `client_job_id` is already in use |
//! | -32603 | `internal_error`     | 500 | daemon bug |
//!
//! Engine errors are classified by their `BlocksError` variant only; no message text is
//! inspected.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use blocks_core::{Aabb, BlocksError, SolverSettings, StudySpec};
use blocks_engine::{
    FieldBuffer, GeometrySourceSpec, LoadGeometryRequest, ProbeQuery, Session, SolveOptions,
    SolveProgress, SolveSummary, VoxelPlanRequest,
};
use blocks_puzzle::sprint::{
    InterpretedBc, SPRINT_MANIFEST_SCHEMA_VERSION, SprintFaceAnchor, SprintMaterialUsed,
    SprintMeshPayload, SprintResultUnits, SprintTagManifest, SprintVerifyResponse,
    hotspots_to_sprint, interpret_sprint_manifest, sprint_manifest_capabilities,
    validate_sprint_request,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::fields::{contain_results_export, export_results, list_study_fields};
use crate::jobs::{JobFn, JobManager, JobProgress, JobState, JobStatus, progress_reporter};
use crate::paths::{
    ContainedOpError, PathDenied, WorkspaceRoots, contain_export, contain_geometry_source,
    export_contained,
};

/// Version of the daemon's HTTP / RPC contract.
///
/// - 2: authentication, the job API, strict Sprint manifests, nullable verify results, removal
///   of the shared-memory plane.
/// - 3: Sprint manifest schema `0.2` (`kind` and `pressure_mpa` only, mandatory units, anchors,
///   32-bit pick ids), `client_job_id` on verify, `/v1/capabilities`, `capabilities_hash` in
///   health, `DELETE /v1/studies/{id}` and `/v1/models/{id}`, `export_puzzle` renamed
///   `export_study_bundle`, `confidence.escalation` instead of `ready_for_puzzle`, `POST /solve`
///   removed.
pub const API_VERSION: u32 = 3;

/// Longest `wait_ms` honoured by `job_result` in one call.
pub const MAX_JOB_RESULT_WAIT_MS: u64 = 60_000;

const SHM_REMOVED: &str = "the shared-memory field data plane was removed (no client used it and it was unsafe); fetch fields with GET /v1/fields/<study_id>/<field_name>";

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

/// Wire form of an error: the `error` member of a JSON-RPC response, and the whole body of a
/// failed HTTP request on the non-RPC routes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct RpcError {
    /// JSON-RPC error code (see the table in the `rpc` module documentation).
    pub code: i32,
    /// Stable machine-readable code, e.g. `not_found`, `invalid_params`, `cancelled`.
    pub error_code: String,
    /// Human-readable explanation naming the offending field, id or boundary condition.
    pub message: String,
    /// Optional structured detail (e.g. `{ "reason": "non_finite_result" }`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

/// Body of every failed HTTP response. Failures raised by the HTTP layer itself (bad framing,
/// authentication, unknown route) carry no JSON-RPC `code`; failures of a request that reached
/// the dispatcher carry all of [`RpcError`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ErrorBody {
    /// JSON-RPC error code; absent on HTTP-layer refusals.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<i32>,
    /// Stable machine-readable code.
    pub error_code: String,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

/// Body of `POST /v1/sprint/verify` (and params of the `sprint_verify` RPC method).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SprintVerifyRequest {
    /// Model name used in logs and the study name (default `sprint_part`).
    #[serde(default = "default_part")]
    pub name: String,
    pub mesh: SprintMeshPayload,
    pub manifest: SprintTagManifest,
    /// Voxel size in metres; omitted = chosen from the default voxel budget.
    #[serde(default)]
    pub voxel_size_m: Option<f32>,
    /// Re-solve this many of the highest stress hotspots on a local patch at half the voxel size
    /// (default 0 = off).
    #[serde(default)]
    pub refine_hotspots: usize,
    /// 1-64 characters of `[A-Za-z0-9_-]`. The solve is registered under this id for as long
    /// as the call is open, so `POST /v1/jobs/{client_job_id}/cancel` on another connection
    /// cancels it. An id that is already in use is refused with 409 `job_id_conflict`.
    #[serde(default)]
    pub client_job_id: Option<String>,
    /// Deprecated and ignored: the shared-memory data plane was removed.
    #[serde(default)]
    pub publish_shm: Option<bool>,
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

    pub fn failure(id: Value, failure: &RpcFailure) -> Self {
        Self {
            jsonrpc: "2.0".into(),
            id,
            result: None,
            error: Some(failure.to_wire()),
        }
    }
}

/// A classified failure: JSON-RPC code, stable `error_code`, message and HTTP status.
#[derive(Clone, Debug, PartialEq)]
pub struct RpcFailure {
    pub code: i32,
    pub error_code: String,
    pub message: String,
    pub http_status: u16,
    pub data: Option<Value>,
}

impl RpcFailure {
    fn new(code: i32, error_code: &str, http_status: u16, message: impl Into<String>) -> Self {
        Self {
            code,
            error_code: error_code.into(),
            message: message.into(),
            http_status,
            data: None,
        }
    }

    pub fn to_wire(&self) -> RpcError {
        RpcError {
            code: self.code,
            error_code: self.error_code.clone(),
            message: self.message.clone(),
            data: self.data.clone(),
        }
    }

    pub fn parse_error(m: impl Into<String>) -> Self {
        Self::new(-32700, "parse_error", 400, m)
    }
    pub fn invalid_request(m: impl Into<String>) -> Self {
        Self::new(-32600, "invalid_request", 400, m)
    }
    pub fn method_not_found(method: &str) -> Self {
        Self::new(
            -32601,
            "method_not_found",
            404,
            format!("unknown RPC method '{method}'"),
        )
    }
    pub fn invalid_params(m: impl Into<String>) -> Self {
        Self::new(-32602, "invalid_params", 400, m)
    }
    pub fn solver_failure(m: impl Into<String>) -> Self {
        Self::new(-32000, "solver_failure", 500, m)
    }
    /// A solver produced NaN or infinity for `quantity`. Never reported as a number.
    pub fn non_finite_result(quantity: &str) -> Self {
        let mut f = Self::solver_failure(format!(
            "the solver produced a non-finite value for {quantity}; the result is not usable"
        ));
        f.data = Some(json!({ "reason": "non_finite_result", "quantity": quantity }));
        f
    }
    pub fn validation(error_code: &str, m: impl Into<String>) -> Self {
        Self::new(-32001, error_code, 422, m)
    }
    pub fn not_found(m: impl Into<String>) -> Self {
        Self::new(-32002, "not_found", 404, m)
    }
    pub fn path_not_allowed(m: impl Into<String>) -> Self {
        Self::new(-32003, "path_not_allowed", 403, m)
    }
    pub fn cancelled(m: impl Into<String>) -> Self {
        Self::new(-32004, "cancelled", 409, m)
    }
    pub fn busy(m: impl Into<String>) -> Self {
        Self::new(-32005, "busy", 503, m)
    }
    pub fn internal_panic(m: impl Into<String>) -> Self {
        Self::new(-32006, "internal_panic", 500, m)
    }
    pub fn io_error(m: impl Into<String>) -> Self {
        Self::new(-32007, "io_error", 500, m)
    }
    pub fn gpu_unavailable(m: impl Into<String>) -> Self {
        Self::new(-32008, "gpu_unavailable", 500, m)
    }
    pub fn not_solved(m: impl Into<String>) -> Self {
        Self::new(-32010, "not_solved", 409, m)
    }
    pub fn removed(m: impl Into<String>) -> Self {
        Self::new(-32011, "removed", 410, m)
    }
    pub fn unavailable(m: impl Into<String>) -> Self {
        Self::new(-32012, "unavailable", 503, m)
    }
    pub fn job_id_conflict(m: impl Into<String>) -> Self {
        Self::new(-32013, "job_id_conflict", 409, m)
    }
    pub fn internal(m: impl Into<String>) -> Self {
        Self::new(-32603, "internal_error", 500, m)
    }
}

impl std::fmt::Display for RpcFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "[{}] {}", self.error_code, self.message)
    }
}

impl From<BlocksError> for RpcFailure {
    /// Classify an engine error by its variant. No message text is inspected: the engine says
    /// "not found" and "not solved" with dedicated variants.
    fn from(e: BlocksError) -> Self {
        let msg = e.to_string();
        match &e {
            BlocksError::NotFound(_) => Self::not_found(msg),
            BlocksError::NotSolved(_) => Self::not_solved(msg),
            BlocksError::InvalidParameter(_)
            | BlocksError::InvalidGeometry(_)
            | BlocksError::UnboundedSdf(_)
            | BlocksError::InvalidMesh(_)
            | BlocksError::EmptyDomain
            | BlocksError::UnsupportedFeature { .. }
            | BlocksError::IllPosed(_)
            | BlocksError::MemoryBudgetExceeded(_) => Self::validation(e.code(), msg),
            BlocksError::GpuUnavailable(_) => Self::gpu_unavailable(msg),
            BlocksError::SolverFailure(_) => Self::solver_failure(msg),
            BlocksError::Cancelled(_) => Self::cancelled(msg),
            BlocksError::NonFiniteResult(_) => {
                let mut f = Self::solver_failure(msg);
                f.data = Some(json!({ "reason": "non_finite_result" }));
                f
            }
            BlocksError::Io(io) => {
                if io.kind() == std::io::ErrorKind::NotFound {
                    Self::not_found(msg)
                } else {
                    Self::io_error(msg)
                }
            }
            // `BlocksError` may grow variants; an unclassified one is still reported with its
            // own stable code rather than being mistaken for something else.
            #[allow(unreachable_patterns)]
            _ => Self::new(-32000, e.code(), 500, msg),
        }
    }
}

impl From<PathDenied> for RpcFailure {
    fn from(e: PathDenied) -> Self {
        Self::path_not_allowed(e.0)
    }
}

impl From<ContainedOpError> for RpcFailure {
    fn from(e: ContainedOpError) -> Self {
        match e {
            ContainedOpError::Denied(d) => d.into(),
            ContainedOpError::Engine(b) => b.into(),
        }
    }
}

/// Daemon counters exposed through `/v1/metrics` (all monotonic except `connections_open`).
#[derive(Default)]
pub struct Metrics {
    pub http_requests: AtomicU64,
    pub http_2xx: AtomicU64,
    pub http_4xx: AtomicU64,
    pub http_5xx: AtomicU64,
    pub http_auth_failures: AtomicU64,
    pub http_host_rejections: AtomicU64,
    pub http_origin_rejections: AtomicU64,
    pub http_connections_rejected: AtomicU64,
    pub http_timeouts: AtomicU64,
    pub http_oversize: AtomicU64,
    pub connections_open: AtomicU64,
    pub ipc_connections: AtomicU64,
    pub ipc_peer_rejections: AtomicU64,
    pub ipc_connections_rejected: AtomicU64,
    pub rpc_calls: AtomicU64,
    pub rpc_errors: AtomicU64,
}

/// Start-up options for [`DaemonState`].
#[derive(Clone, Debug)]
pub struct StateConfig {
    /// Allow-list for client-supplied file-system paths. Default: none (all paths refused).
    pub workspace_roots: WorkspaceRoots,
    /// Bound on jobs waiting behind the running one. Default 32.
    pub max_queued_jobs: usize,
}

impl Default for StateConfig {
    fn default() -> Self {
        Self {
            workspace_roots: WorkspaceRoots::none(),
            max_queued_jobs: 32,
        }
    }
}

/// Shared daemon state: the job manager (which owns the engine session on its worker thread),
/// the path policy and activity / metrics bookkeeping.
pub struct DaemonState {
    jobs: JobManager,
    roots: WorkspaceRoots,
    last_activity_s: AtomicU64,
    started: Instant,
    pub metrics: Metrics,
}

impl DaemonState {
    /// Start the solver worker with a session built by `session_factory` (called again to
    /// rebuild the session if a job panics).
    pub fn new(
        session_factory: impl Fn() -> Session + Send + 'static,
        config: StateConfig,
    ) -> Result<Arc<Self>, String> {
        let jobs = JobManager::start(Box::new(session_factory), config.max_queued_jobs)?;
        Ok(Arc::new(Self {
            jobs,
            roots: config.workspace_roots,
            last_activity_s: AtomicU64::new(now_unix_s()),
            started: Instant::now(),
            metrics: Metrics::default(),
        }))
    }

    pub fn jobs(&self) -> &JobManager {
        &self.jobs
    }

    pub fn workspace_roots(&self) -> &WorkspaceRoots {
        &self.roots
    }

    pub fn backend_name(&self) -> String {
        self.jobs.backend_name()
    }

    pub fn touch(&self) {
        self.last_activity_s.store(now_unix_s(), Ordering::Relaxed);
    }

    /// Seconds since the daemon last did anything. Always `0` while a job is queued or running,
    /// and measured from the later of the last request and the last job completion, so a long
    /// solve is never mistaken for idleness.
    pub fn idle_seconds(&self) -> u64 {
        if self.jobs.has_active_jobs() {
            return 0;
        }
        let last = self
            .last_activity_s
            .load(Ordering::Relaxed)
            .max(self.jobs.last_finish_unix_s());
        now_unix_s().saturating_sub(last)
    }

    /// Stop the solver worker (cancelling in-flight jobs) and wait for it.
    pub fn shutdown(&self) {
        self.jobs.shutdown();
    }

    /// Liveness payload safe to serve without authentication: name and version only.
    pub fn liveness() -> Value {
        json!({ "name": "blocksd", "version": env!("CARGO_PKG_VERSION") })
    }

    /// Health. Never touches the session, so it answers during a solve. Fails (HTTP 503) when
    /// the solver worker is not running.
    pub fn health(&self) -> Result<Value, RpcFailure> {
        if !self.jobs.worker_alive() {
            return Err(RpcFailure::unavailable(
                "the solver worker is not running; restart blocksd",
            ));
        }
        let (queued, running) = self.jobs.load();
        Ok(json!({
            "status": "ok",
            "name": "blocksd",
            "version": env!("CARGO_PKG_VERSION"),
            "api_version": API_VERSION,
            "backend": self.jobs.backend_name(),
            "session_generation": self.jobs.session_generation(),
            "capabilities_hash": capabilities_hash(),
            "sprint_manifest_schema_version": SPRINT_MANIFEST_SCHEMA_VERSION,
            "memory_budget_bytes": self.jobs.memory_budget_bytes(),
            "uptime_s": self.started.elapsed().as_secs(),
            "jobs": {
                "queued": queued,
                "running": running,
                "queue_capacity": self.jobs.queue_capacity(),
            },
            "workspace_roots_configured": !self.roots.is_empty(),
        }))
    }

    pub fn metrics_json(&self) -> Value {
        let m = &self.metrics;
        let c = self.jobs.counters();
        let (queued, running) = self.jobs.load();
        let g = |a: &AtomicU64| a.load(Ordering::Relaxed);
        json!({
            "uptime_s": self.started.elapsed().as_secs(),
            "idle_s": self.idle_seconds(),
            "session_generation": self.jobs.session_generation(),
            "worker_alive": self.jobs.worker_alive(),
            "http": {
                "requests": g(&m.http_requests),
                "responses_2xx": g(&m.http_2xx),
                "responses_4xx": g(&m.http_4xx),
                "responses_5xx": g(&m.http_5xx),
                "auth_failures": g(&m.http_auth_failures),
                "host_rejections": g(&m.http_host_rejections),
                "origin_rejections": g(&m.http_origin_rejections),
                "connections_rejected": g(&m.http_connections_rejected),
                "timeouts": g(&m.http_timeouts),
                "oversize": g(&m.http_oversize),
            },
            "ipc": {
                "connections": g(&m.ipc_connections),
                "peer_rejections": g(&m.ipc_peer_rejections),
                "connections_rejected": g(&m.ipc_connections_rejected),
            },
            "connections_open": g(&m.connections_open),
            "rpc": { "calls": g(&m.rpc_calls), "errors": g(&m.rpc_errors) },
            "jobs": {
                "queued": queued,
                "running": running,
                "queue_capacity": self.jobs.queue_capacity(),
                "submitted": g(&c.submitted),
                "succeeded": g(&c.succeeded),
                "failed": g(&c.failed),
                "cancelled": g(&c.cancelled),
                "panicked": g(&c.panicked),
                "rejected_busy": g(&c.rejected_busy),
            },
        })
    }

    /// Dispatch one already-parsed JSON-RPC request.
    pub fn dispatch(&self, req: RpcRequest) -> RpcResponse {
        self.dispatch_with_status(req).0
    }

    /// Dispatch and also return the HTTP status that corresponds to the outcome.
    pub fn dispatch_with_status(&self, req: RpcRequest) -> (RpcResponse, u16) {
        let id = req.id.clone();
        if req.jsonrpc != "2.0" {
            let f = RpcFailure::invalid_request(format!(
                "unsupported jsonrpc version '{}' (expected \"2.0\")",
                req.jsonrpc
            ));
            return (RpcResponse::failure(id, &f), f.http_status);
        }
        match self.call(&req.method, req.params) {
            Ok(val) => (RpcResponse::ok(id, val), 200),
            Err(f) => (RpcResponse::failure(id, &f), f.http_status),
        }
    }

    /// Parse and dispatch a raw JSON-RPC message (one line of IPC, or an HTTP body).
    pub fn dispatch_bytes(&self, raw: &[u8]) -> (RpcResponse, u16) {
        let value: Value = match serde_json::from_slice(raw) {
            Ok(v) => v,
            Err(e) => {
                let f = RpcFailure::parse_error(format!("invalid JSON: {e}"));
                return (RpcResponse::failure(Value::Null, &f), f.http_status);
            }
        };
        if value.is_array() {
            let f = RpcFailure::invalid_request("JSON-RPC batch requests are not supported");
            return (RpcResponse::failure(Value::Null, &f), f.http_status);
        }
        let id = value.get("id").cloned().unwrap_or(Value::Null);
        match serde_json::from_value::<RpcRequest>(value) {
            Ok(req) => self.dispatch_with_status(req),
            Err(e) => {
                let f = RpcFailure::invalid_request(format!("not a JSON-RPC 2.0 request: {e}"));
                (RpcResponse::failure(id, &f), f.http_status)
            }
        }
    }

    /// Execute one RPC method.
    pub fn call(&self, method: &str, params: Value) -> Result<Value, RpcFailure> {
        self.touch();
        self.metrics.rpc_calls.fetch_add(1, Ordering::Relaxed);
        let out = self.call_inner(method, params);
        if out.is_err() {
            self.metrics.rpc_errors.fetch_add(1, Ordering::Relaxed);
        }
        self.touch();
        out
    }

    fn call_inner(&self, method: &str, params: Value) -> Result<Value, RpcFailure> {
        match method {
            // --- Never touch the session: answer immediately even during a solve. ---
            "health" => self.health(),
            "capabilities" => {
                parse_params::<NoParams>(params)?;
                Ok(capabilities_document())
            }
            "metrics" => Ok(self.metrics_json()),
            "cancel" | "job_cancel" => {
                #[derive(Deserialize)]
                #[serde(deny_unknown_fields)]
                struct P {
                    #[serde(default)]
                    job_id: Option<String>,
                }
                let p: P = parse_params(params)?;
                match p.job_id {
                    Some(id) => {
                        let status = self.jobs.cancel(&id).ok_or_else(|| {
                            RpcFailure::not_found(format!("unknown job_id '{id}'"))
                        })?;
                        to_json(status)
                    }
                    None if method == "job_cancel" => {
                        Err(RpcFailure::invalid_params("job_cancel requires job_id"))
                    }
                    // `cancel` with no job_id is an explicit "cancel everything in flight".
                    None => Ok(json!({ "cancelled_job_ids": self.jobs.cancel_all() })),
                }
            }
            "job_submit" => {
                #[derive(Deserialize)]
                #[serde(deny_unknown_fields)]
                struct P {
                    method: String,
                    #[serde(default)]
                    params: Value,
                    /// Optional client-chosen id (1-64 characters of `[A-Za-z0-9_-]`) the job
                    /// is registered under, so the client can poll and cancel it without
                    /// waiting for this reply. An id still in the job table is refused with
                    /// `job_id_conflict`.
                    #[serde(default)]
                    client_job_id: Option<String>,
                }
                let p: P = parse_params(params)?;
                if let Some(id) = &p.client_job_id {
                    crate::jobs::validate_client_job_id(id)?;
                }
                let job = self.build_job(&p.method, p.params)?;
                let job_id = self
                    .jobs
                    .submit_as(&p.method, job, p.client_job_id.as_deref())?;
                Ok(json!({ "job_id": job_id, "state": JobState::Queued, "method": p.method }))
            }
            "job_status" => {
                let id = parse_job_id(params)?;
                let status = self
                    .jobs
                    .status(&id)
                    .ok_or_else(|| RpcFailure::not_found(format!("unknown job_id '{id}'")))?;
                to_json(status)
            }
            "job_result" => {
                #[derive(Deserialize)]
                #[serde(deny_unknown_fields)]
                struct P {
                    job_id: String,
                    #[serde(default)]
                    wait_ms: u64,
                }
                let p: P = parse_params(params)?;
                let (status, result) = self.job_result(&p.job_id, p.wait_ms)?;
                Ok(job_result_json(&status, result))
            }
            "job_list" => Ok(json!({ "jobs": self.jobs.list() })),
            "publish_field_shm" => Err(RpcFailure::removed(SHM_REMOVED)),
            // --- Everything else runs on the solver worker. ---
            // A Sprint verify may be registered under a client-chosen job id.
            "sprint_verify" => {
                let client_job_id = match params.get("client_job_id") {
                    None | Some(Value::Null) => None,
                    Some(Value::String(id)) => Some(id.clone()),
                    Some(_) => {
                        return Err(RpcFailure::invalid_params(
                            "invalid params: client_job_id must be a string",
                        ));
                    }
                };
                if let Some(id) = &client_job_id {
                    crate::jobs::validate_client_job_id(id)?;
                }
                let job = self.build_job(method, params)?;
                self.jobs.run_sync_as(method, job, client_job_id.as_deref())
            }
            other => {
                let job = self.build_job(other, params)?;
                self.jobs.run_sync(other, job)
            }
        }
    }

    /// Status (and result, if finished successfully) of a job, waiting up to `wait_ms`
    /// (capped at [`MAX_JOB_RESULT_WAIT_MS`]).
    pub fn job_result(
        &self,
        job_id: &str,
        wait_ms: u64,
    ) -> Result<(JobStatus, Option<Value>), RpcFailure> {
        let wait = Duration::from_millis(wait_ms.min(MAX_JOB_RESULT_WAIT_MS));
        self.jobs
            .result(job_id, wait)
            .ok_or_else(|| RpcFailure::not_found(format!("unknown job_id '{job_id}'")))
    }

    /// Validate a session-touching request completely (parameters, path containment, Sprint
    /// manifest interpretation) and turn it into work for the solver thread. Everything that
    /// can be rejected without the session is rejected here, before the job is queued.
    pub fn build_job(&self, method: &str, params: Value) -> Result<JobFn, RpcFailure> {
        match method {
            "load_geometry" => {
                let mut req: LoadGeometryRequest = parse_params(params)?;
                contain_geometry_source(&self.roots, &mut req.source)?;
                Ok(Box::new(move |sess, _| to_json(sess.load_geometry(req)?)))
            }
            "plan_voxel_size" => {
                let mut req: VoxelPlanRequest = parse_params(params)?;
                contain_geometry_source(&self.roots, &mut req.source)?;
                Ok(Box::new(move |sess, _| {
                    to_json(sess.plan_voxel_size(&req)?)
                }))
            }
            "update_geometry" => {
                #[derive(Deserialize)]
                #[serde(deny_unknown_fields)]
                struct P {
                    model_id: String,
                    source: GeometrySourceSpec,
                    #[serde(default)]
                    target_voxels: Option<usize>,
                }
                let mut p: P = parse_params(params)?;
                contain_geometry_source(&self.roots, &mut p.source)?;
                Ok(Box::new(move |sess, _| {
                    to_json(sess.update_geometry(&p.model_id, &p.source, p.target_voxels)?)
                }))
            }
            "configure_study" => {
                #[derive(Deserialize)]
                #[serde(deny_unknown_fields)]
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
                    (None, None) => None,
                    _ => {
                        return Err(RpcFailure::invalid_params(
                            "fluid_domain_min_m and fluid_domain_max_m must be given together",
                        ));
                    }
                };
                Ok(Box::new(move |sess, _| {
                    to_json(sess.configure_study(&p.model_id, p.spec, dom)?)
                }))
            }
            "solve" => {
                #[derive(Deserialize)]
                #[serde(deny_unknown_fields)]
                struct P {
                    study_id: String,
                    #[serde(default)]
                    options: SolveOptions,
                }
                let p: P = parse_params(params)?;
                Ok(Box::new(move |sess, cancel| {
                    let report = engine_progress_sink();
                    to_json(sess.solve_with_progress(
                        &p.study_id,
                        p.options,
                        Some(cancel),
                        Some(&report),
                    )?)
                }))
            }
            "probe" => {
                #[derive(Deserialize)]
                #[serde(deny_unknown_fields)]
                struct P {
                    study_id: String,
                    #[serde(default)]
                    query: ProbeQuery,
                }
                let p: P = parse_params(params)?;
                Ok(Box::new(move |sess, _| {
                    to_json(sess.probe(&p.study_id, p.query)?)
                }))
            }
            "list_fields" => {
                #[derive(Deserialize)]
                #[serde(deny_unknown_fields)]
                struct P {
                    study_id: String,
                }
                let p: P = parse_params(params)?;
                Ok(Box::new(move |sess, _| {
                    to_json(list_study_fields(sess, &p.study_id)?)
                }))
            }
            "export_results" => {
                #[derive(Deserialize)]
                #[serde(deny_unknown_fields)]
                struct P {
                    study_id: String,
                    out_dir: PathBuf,
                    /// Only `vti` is written today; the default.
                    #[serde(default)]
                    format: Option<String>,
                    /// Replace an existing `results.vti` / `results.json` (default false).
                    #[serde(default)]
                    overwrite: bool,
                }
                let p: P = parse_params(params)?;
                if let Some(f) = p.format.as_deref()
                    && f != "vti"
                {
                    return Err(RpcFailure::validation(
                        "unsupported_feature",
                        format!(
                            "result export format '{f}' is not supported; the only format is 'vti' (VTK XML ImageData)"
                        ),
                    ));
                }
                let dest = contain_results_export(&self.roots, &p.out_dir, p.overwrite)?;
                Ok(Box::new(move |sess, _| {
                    progress_reporter().phase("exporting");
                    to_json(export_results(sess, &p.study_id, &dest)?)
                }))
            }
            "compare" => {
                #[derive(Deserialize)]
                #[serde(deny_unknown_fields)]
                struct P {
                    study_a: String,
                    study_b: String,
                }
                let p: P = parse_params(params)?;
                Ok(Box::new(move |sess, _| {
                    to_json(sess.compare(&p.study_a, &p.study_b)?)
                }))
            }
            "drop_study" => {
                #[derive(Deserialize)]
                #[serde(deny_unknown_fields)]
                struct P {
                    study_id: String,
                }
                let p: P = parse_params(params)?;
                Ok(Box::new(move |sess, _| {
                    sess.drop_study(&p.study_id)?;
                    Ok(json!({ "dropped": true, "study_id": p.study_id }))
                }))
            }
            "drop_model" => {
                #[derive(Deserialize)]
                #[serde(deny_unknown_fields)]
                struct P {
                    model_id: String,
                }
                let p: P = parse_params(params)?;
                Ok(Box::new(move |sess, _| {
                    let studies = sess.drop_model(&p.model_id)?;
                    Ok(json!({
                        "dropped": true,
                        "model_id": p.model_id,
                        "dropped_study_ids": studies,
                    }))
                }))
            }
            "export_study_bundle" => {
                #[derive(Deserialize)]
                #[serde(deny_unknown_fields)]
                struct P {
                    study_id: String,
                    out_dir: PathBuf,
                    #[serde(default)]
                    design_name: Option<String>,
                    #[serde(default = "default_true")]
                    write_vti: bool,
                    /// Allow writing into an existing non-empty directory (default false).
                    #[serde(default)]
                    overwrite: bool,
                }
                let p: P = parse_params(params)?;
                let dest = contain_export(&self.roots, &p.out_dir, p.overwrite)?;
                Ok(Box::new(move |sess, _| {
                    to_json(export_contained(
                        sess,
                        &dest,
                        &p.study_id,
                        p.design_name.as_deref(),
                        p.write_vti,
                    )?)
                }))
            }
            "sprint_verify" => {
                let p: SprintVerifyRequest = parse_params(params)?;
                if let Some(id) = &p.client_job_id {
                    crate::jobs::validate_client_job_id(id)?;
                }
                let mut deprecations = Vec::new();
                if p.publish_shm.is_some() {
                    deprecations.push(format!(
                        "publish_shm is deprecated and ignored: {SHM_REMOVED}; shm_field_id is no longer returned"
                    ));
                }
                let settings = SolverSettings {
                    voxel_size_m: p.voxel_size_m,
                    ..SolverSettings::default()
                };
                let interp = interpret_sprint_manifest(p.name.clone(), &p.manifest, settings)?;
                // Units against the mesh, and every target / anchor an EntityRef the mesh carries.
                validate_sprint_request(&p.manifest, &p.mesh)?;
                let anchors = p.manifest.anchors;
                let client_job_id = p.client_job_id;
                let options = SolveOptions {
                    refine_hotspots: p.refine_hotspots,
                    ..SolveOptions::default()
                };
                let name = p.name;
                let mesh = p.mesh;
                Ok(Box::new(move |sess, cancel| {
                    let progress = progress_reporter();
                    progress.phase("loading_geometry");
                    let model = sess.load_geometry(LoadGeometryRequest {
                        name,
                        source: GeometrySourceSpec::SprintMesh { payload: mesh },
                        target_voxels: None,
                    })?;
                    progress.phase("configuring_study");
                    let study = sess.configure_study(&model.model_id, interp.spec, None)?;
                    let report = engine_progress_sink();
                    let summary = sess.solve_with_progress(
                        &study.study_id,
                        options,
                        Some(cancel),
                        Some(&report),
                    )?;
                    let mut resp = build_sprint_verify_response(
                        model.model_id,
                        &summary,
                        interp.material_used,
                        interp.boundary_conditions,
                        &anchors,
                        deprecations,
                    )?;
                    resp.client_job_id = client_job_id;
                    to_json(resp)
                }))
            }
            "publish_field_shm" => Err(RpcFailure::removed(SHM_REMOVED)),
            other => Err(RpcFailure::method_not_found(other)),
        }
    }

    /// Extract a dense field for the HTTP binary field route (runs on the solver worker).
    pub fn extract_field(
        &self,
        study_id: &str,
        field_name: &str,
    ) -> Result<FieldBuffer, RpcFailure> {
        self.touch();
        let (tx, rx) = mpsc::channel::<FieldBuffer>();
        let study = study_id.to_string();
        let field = field_name.to_string();
        let job: JobFn = Box::new(move |sess: &mut Session, _: &AtomicBool| {
            progress_reporter().phase("extracting_field");
            let fb = sess.extract_field_f32(&study, &field)?;
            let _ = tx.send(fb);
            Ok(Value::Null)
        });
        self.jobs.run_sync("extract_field", job)?;
        self.touch();
        rx.recv()
            .map_err(|_| RpcFailure::internal("field extraction produced no buffer"))
    }
}

/// Build the Sprint verify response from a solve summary.
///
/// Scalars the solver did not produce stay `None` (serialised as `null`); they are never turned
/// into `0.0`. Any non-finite scalar or hotspot is a structured solver failure, not a response.
pub fn build_sprint_verify_response(
    model_id: String,
    summary: &SolveSummary,
    material_used: SprintMaterialUsed,
    interpreted_boundary_conditions: Vec<InterpretedBc>,
    anchors: &BTreeMap<String, SprintFaceAnchor>,
    deprecations: Vec<String>,
) -> Result<SprintVerifyResponse, RpcFailure> {
    let est = &summary.estimates;
    let max_stress_mpa = est.peak_von_mises_pa.map(|v| v * 1e-6);
    let max_disp_mm = est.max_displacement_m.map(|v| v * 1e3);
    for (name, v) in [
        ("max_stress_mpa", max_stress_mpa),
        ("max_disp_mm", max_disp_mm),
        ("min_safety_factor", est.min_safety_factor),
        ("solve_time_ms", est.solve_time_ms),
    ] {
        if let Some(x) = v
            && !x.is_finite()
        {
            return Err(RpcFailure::non_finite_result(name));
        }
    }
    for h in &summary.hotspots {
        if !h.value_si.is_finite() || h.position_m.iter().any(|c| !c.is_finite()) {
            return Err(RpcFailure::non_finite_result(&format!(
                "hotspot rank {} ({})",
                h.rank, h.quantity
            )));
        }
    }
    Ok(SprintVerifyResponse {
        model_id,
        study_id: summary.study_id.clone(),
        client_job_id: None,
        max_stress_mpa,
        min_safety_factor: est.min_safety_factor,
        max_disp_mm,
        solve_time_ms: est.solve_time_ms,
        hotspots: hotspots_to_sprint(&summary.hotspots, anchors),
        confidence: summary.confidence.clone(),
        material_used,
        interpreted_boundary_conditions,
        units: SprintResultUnits::default(),
        deprecations,
    })
}

/// The document served by `GET /v1/capabilities` (RPC `capabilities`): the engine's
/// `blocks_core::capabilities()` table with a `sprint_manifest` member describing what
/// `POST /v1/sprint/verify` accepts. It is fixed for the lifetime of the process.
pub fn capabilities_document() -> Value {
    let mut doc = serde_json::to_value(blocks_core::capabilities()).unwrap_or_else(|_| json!({}));
    if let Some(obj) = doc.as_object_mut() {
        obj.insert("sprint_manifest".into(), sprint_manifest_capabilities());
        obj.insert("api_version".into(), json!(API_VERSION));
    }
    doc
}

/// The callback handed to `Session::solve_with_progress`: copies each engine report into the
/// running job's `progress`, one to one. Nothing is derived: a value the engine did not give
/// stays `null`.
///
/// One adjustment. Inside the modal stages (`modal/...`, `modal_error_estimate/...`) the
/// eigen-solver runs many short inner linear solves, whose iteration counters restart every
/// few steps and say nothing about how far the modes are. For those inner solves only the
/// phase is reported; the subspace iteration itself (`.../modal_subspace`) is reported in full.
fn engine_progress_sink() -> impl Fn(&SolveProgress) {
    let reporter = progress_reporter();
    move |p: &SolveProgress| reporter.report(job_progress_from_engine(p))
}

/// How an engine progress report appears in a job's `progress` (also used by `blocks-mcp`
/// for its in-process solves, so both paths report alike).
pub fn job_progress_from_engine(p: &SolveProgress) -> JobProgress {
    let modal_inner = (p.phase.starts_with("modal/")
        || p.phase.starts_with("modal_error_estimate/"))
        && !p.phase.ends_with("/modal_subspace");
    if modal_inner {
        return JobProgress::phase(p.phase.clone());
    }
    JobProgress {
        phase: p.phase.clone(),
        iteration: Some(p.iteration),
        max_iterations: p.max_iterations,
        residual: p.residual,
        fraction: p.fraction,
    }
}

/// 16 hex digits identifying the capabilities document (FNV-1a 64 over its canonical JSON:
/// `serde_json` writes object keys in sorted order). A client caches `/v1/capabilities` and
/// refetches when the hash reported by `/v1/health` changes.
pub fn capabilities_hash() -> String {
    static HASH: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    HASH.get_or_init(|| {
        let bytes = serde_json::to_vec(&capabilities_document()).unwrap_or_default();
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        format!("{h:016x}")
    })
    .clone()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NoParams {}

/// JSON body for `job_result` / `GET /v1/jobs/<id>/result`: the status fields plus `result`
/// when the job succeeded.
pub fn job_result_json(status: &JobStatus, result: Option<Value>) -> Value {
    let mut v = serde_json::to_value(status).unwrap_or_else(|_| json!({}));
    if let (Some(obj), Some(r)) = (v.as_object_mut(), result) {
        obj.insert("result".into(), r);
    }
    v
}

fn parse_job_id(params: Value) -> Result<String, RpcFailure> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct P {
        job_id: String,
    }
    Ok(parse_params::<P>(params)?.job_id)
}

fn default_true() -> bool {
    true
}
fn default_part() -> String {
    "sprint_part".into()
}

/// Deserialize params; absent / `null` params are treated as an empty object.
fn parse_params<T: for<'de> Deserialize<'de>>(params: Value) -> Result<T, RpcFailure> {
    let params = if params.is_null() { json!({}) } else { params };
    serde_json::from_value(params)
        .map_err(|e| RpcFailure::invalid_params(format!("invalid params: {e}")))
}

fn to_json<T: Serialize>(v: T) -> Result<Value, RpcFailure> {
    serde_json::to_value(v)
        .map_err(|e| RpcFailure::internal(format!("response serialization error: {e}")))
}

fn now_unix_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use blocks_core::{Feature, FeatureType, Hotspot, Material, Physics};
    use blocks_puzzle::EstimateScalars;

    fn engine_progress(phase: &str) -> SolveProgress {
        SolveProgress {
            phase: phase.to_string(),
            iteration: 7,
            max_iterations: Some(200),
            residual: Some(1.5e-4),
            fraction: None,
        }
    }

    #[test]
    fn engine_progress_is_passed_on_except_inside_modal_inner_solves() {
        // An ordinary solver loop: every number the engine reported, nothing added.
        for phase in [
            "structural_pcg",
            "error_estimate/structural_pcg",
            "thermal_pcg",
            "cht_energy_bicgstab",
            "modal/modal_subspace",
            "modal_error_estimate/modal_subspace",
        ] {
            let p = job_progress_from_engine(&engine_progress(phase));
            assert_eq!(p.phase, phase);
            assert_eq!(p.iteration, Some(7));
            assert_eq!(p.max_iterations, Some(200));
            assert_eq!(p.residual, Some(1.5e-4));
            assert_eq!(
                p.fraction, None,
                "no fraction is derived from the iteration cap"
            );
        }
        // The inner linear solves of a modal stage restart for every mode and sweep, so their
        // counters say nothing about how far the stage is: the phase alone is reported.
        for phase in ["modal/structural_pcg", "modal_error_estimate/agfem_pcg"] {
            let p = job_progress_from_engine(&engine_progress(phase));
            assert_eq!(p, JobProgress::phase(phase));
            assert_eq!(p.iteration, None);
            assert_eq!(p.residual, None);
        }
        // A fraction is passed on only where the engine supplied one.
        let mut lbm = engine_progress("lbm_time_stepping");
        lbm.fraction = Some(0.25);
        assert_eq!(job_progress_from_engine(&lbm).fraction, Some(0.25));
    }

    /// A summary from a real (tiny, CPU) solve, so these tests never construct the engine's
    /// `SolveSummary` / `ConfidenceReport` field by field and keep compiling when they grow.
    fn real_summary() -> SolveSummary {
        static CACHE: std::sync::OnceLock<SolveSummary> = std::sync::OnceLock::new();
        CACHE
            .get_or_init(|| {
                let mut sess = Session::new_cpu_only(256 * 1024 * 1024);
                let model = sess
                    .load_geometry(LoadGeometryRequest {
                        name: "beam".into(),
                        source: GeometrySourceSpec::Box {
                            min_m: [0.0, 0.0, 0.0],
                            max_m: [0.04, 0.01, 0.01],
                        },
                        target_voxels: None,
                    })
                    .unwrap();
                let feature = |id: &str, t: FeatureType, target: &str, v: &[(&str, f64)]| Feature {
                    id: id.into(),
                    feature_type: t,
                    targets: vec![target.into()],
                    values: v.iter().map(|(k, x)| ((*k).to_string(), *x)).collect(),
                };
                let spec = StudySpec {
                    name: "s".into(),
                    physics: Physics::SolidMechanics,
                    solid_material: Some(Material::structural_steel()),
                    fluid_material: None,
                    features: vec![
                        feature("fix", FeatureType::Fixed, "x_min", &[]),
                        feature("load", FeatureType::Force, "x_max", &[("y", -10.0)]),
                    ],
                    settings: SolverSettings {
                        voxel_size_m: Some(0.0025),
                        ..SolverSettings::default()
                    },
                };
                let study = sess.configure_study(&model.model_id, spec, None).unwrap();
                sess.solve(&study.study_id, SolveOptions::default(), None)
                    .unwrap()
            })
            .clone()
    }

    fn summary(estimates: EstimateScalars, hotspots: Vec<Hotspot>) -> SolveSummary {
        let mut s = real_summary();
        s.study_id = "study_1".into();
        s.estimates = estimates;
        s.hotspots = hotspots;
        s
    }

    fn material() -> SprintMaterialUsed {
        SprintMaterialUsed {
            bodies: vec!["b1".into()],
            name: "m".into(),
            e_mpa: 1.0,
            nu: 0.3,
            rho_kg_m3: 1.0,
            yield_mpa: None,
        }
    }

    #[test]
    fn missing_results_are_null_never_zero() {
        let resp = build_sprint_verify_response(
            "model_1".into(),
            &summary(EstimateScalars::default(), vec![]),
            material(),
            vec![],
            &BTreeMap::new(),
            vec![],
        )
        .unwrap();
        assert_eq!(resp.max_stress_mpa, None);
        assert_eq!(resp.max_disp_mm, None);
        assert_eq!(resp.min_safety_factor, None);
        assert_eq!(resp.solve_time_ms, None);
        let v = serde_json::to_value(&resp).unwrap();
        // The keys are present and explicitly null, so a client cannot mistake absence for 0.
        for key in [
            "max_stress_mpa",
            "max_disp_mm",
            "min_safety_factor",
            "solve_time_ms",
        ] {
            assert!(v.as_object().unwrap().contains_key(key), "{key} missing");
            assert!(v[key].is_null(), "{key} must be null, got {}", v[key]);
        }
        assert_eq!(v["study_id"], "study_1");
        assert!(v.get("shm_field_id").is_none());
    }

    #[test]
    fn present_results_are_converted_to_sprint_units() {
        let est = EstimateScalars {
            peak_von_mises_pa: Some(185.0e6),
            max_displacement_m: Some(1.5e-3),
            min_safety_factor: Some(1.49),
            solve_time_ms: Some(12.0),
            ..Default::default()
        };
        let resp = build_sprint_verify_response(
            "m".into(),
            &summary(est, vec![]),
            material(),
            vec![],
            &BTreeMap::new(),
            vec![],
        )
        .unwrap();
        assert!((resp.max_stress_mpa.unwrap() - 185.0).abs() < 1e-9);
        assert!((resp.max_disp_mm.unwrap() - 1.5).abs() < 1e-9);
        assert_eq!(resp.min_safety_factor, Some(1.49));
    }

    #[test]
    fn non_finite_results_are_a_structured_solver_failure() {
        type Setter = fn(&mut EstimateScalars, f64);
        let cases: [(&str, Setter); 4] = [
            ("max_stress_mpa", |e, v| e.peak_von_mises_pa = Some(v)),
            ("max_disp_mm", |e, v| e.max_displacement_m = Some(v)),
            ("min_safety_factor", |e, v| e.min_safety_factor = Some(v)),
            ("solve_time_ms", |e, v| e.solve_time_ms = Some(v)),
        ];
        for (name, set) in cases {
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let mut est = EstimateScalars {
                    peak_von_mises_pa: Some(1.0e6),
                    max_displacement_m: Some(1.0e-3),
                    ..Default::default()
                };
                set(&mut est, bad);
                let err = build_sprint_verify_response(
                    "m".into(),
                    &summary(est, vec![]),
                    material(),
                    vec![],
                    &BTreeMap::new(),
                    vec![],
                )
                .unwrap_err();
                assert_eq!(err.error_code, "solver_failure", "{name} {bad}");
                assert_eq!(err.code, -32000);
                assert_eq!(err.http_status, 500);
                let data = err.data.unwrap();
                assert_eq!(data["reason"], "non_finite_result");
                assert_eq!(data["quantity"], name);
            }
        }
        // A non-finite hotspot is refused too.
        let hs = Hotspot {
            rank: 1,
            quantity: "von_mises_pa".into(),
            value_si: f64::NAN,
            position_m: [0.0; 3],
            suggested_refine_radius_m: 0.001,
            region_id: 0,
            region_name: None,
            entity_ref: None,
        };
        let err = build_sprint_verify_response(
            "m".into(),
            &summary(EstimateScalars::default(), vec![hs]),
            material(),
            vec![],
            &BTreeMap::new(),
            vec![],
        )
        .unwrap_err();
        assert_eq!(err.data.unwrap()["reason"], "non_finite_result");
    }

    #[test]
    fn engine_errors_map_to_distinct_codes_and_statuses() {
        let cases: Vec<(BlocksError, i32, &str, u16)> = vec![
            (
                BlocksError::NotFound("unknown study_id 's'".into()),
                -32002,
                "not_found",
                404,
            ),
            (
                BlocksError::NotSolved("study 's' has not been solved yet".into()),
                -32010,
                "not_solved",
                409,
            ),
            (
                BlocksError::InvalidParameter("voxel_size_m must be finite".into()),
                -32001,
                "invalid_parameter",
                422,
            ),
            (
                BlocksError::InvalidGeometry("x".into()),
                -32001,
                "invalid_geometry",
                422,
            ),
            (
                BlocksError::InvalidMesh("x".into()),
                -32001,
                "invalid_mesh",
                422,
            ),
            (
                BlocksError::UnboundedSdf("x".into()),
                -32001,
                "unbounded_sdf",
                422,
            ),
            (BlocksError::EmptyDomain, -32001, "empty_domain", 422),
            (
                BlocksError::UnsupportedFeature {
                    physics: "p".into(),
                    feature: "f".into(),
                },
                -32001,
                "unsupported_feature",
                422,
            ),
            (BlocksError::IllPosed("x".into()), -32001, "ill_posed", 422),
            (
                BlocksError::MemoryBudgetExceeded("x".into()),
                -32001,
                "memory_budget_exceeded",
                422,
            ),
            (
                BlocksError::SolverFailure("PCG diverged".into()),
                -32000,
                "solver_failure",
                500,
            ),
            (
                BlocksError::NonFiniteResult("x".into()),
                -32000,
                "solver_failure",
                500,
            ),
            (
                BlocksError::Cancelled("by the client".into()),
                -32004,
                "cancelled",
                409,
            ),
            (
                BlocksError::GpuUnavailable("x".into()),
                -32008,
                "gpu_unavailable",
                500,
            ),
            (
                BlocksError::Io(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "x",
                )),
                -32007,
                "io_error",
                500,
            ),
        ];
        for (err, code, error_code, status) in cases {
            let label = err.to_string();
            let f = RpcFailure::from(err);
            assert_eq!(
                (f.code, f.error_code.as_str(), f.http_status),
                (code, error_code, status),
                "{label}"
            );
        }
    }

    #[test]
    fn classification_ignores_message_text() {
        // Wording that the pre-v3 mapper keyed on must no longer change the class.
        let cases = [
            (
                BlocksError::InvalidParameter("unknown study_id 's'".into()),
                "invalid_parameter",
            ),
            (
                BlocksError::InvalidParameter("study 's' not found or unsolved".into()),
                "invalid_parameter",
            ),
            (
                BlocksError::SolverFailure("study 's' has not been solved yet".into()),
                "solver_failure",
            ),
            (
                BlocksError::SolverFailure("solve cancelled before start".into()),
                "solver_failure",
            ),
            (
                BlocksError::NotFound("PCG diverged; cancelled".into()),
                "not_found",
            ),
        ];
        for (err, code) in cases {
            let label = err.to_string();
            assert_eq!(RpcFailure::from(err).error_code, code, "{label}");
        }
    }

    #[test]
    fn response_echoes_units_anchors_and_escalation() {
        let hs = Hotspot {
            rank: 1,
            quantity: "von_mises_pa".into(),
            value_si: 3.0e6,
            position_m: [0.001, 0.0, 0.0],
            suggested_refine_radius_m: 0.001,
            region_id: 1,
            region_name: Some("b1:F01".into()),
            entity_ref: Some("b1:F01".into()),
        };
        let anchor = SprintFaceAnchor {
            centroid: [0.0, 5.0, 5.0],
            area: 100.0,
            normal: [-1.0, 0.0, 0.0],
        };
        let anchors = BTreeMap::from([("b1:F01".to_string(), anchor.clone())]);
        let resp = build_sprint_verify_response(
            "m".into(),
            &summary(EstimateScalars::default(), vec![hs]),
            material(),
            vec![],
            &anchors,
            vec![],
        )
        .unwrap();
        assert_eq!(resp.hotspots[0].anchor, Some(anchor));
        let v = serde_json::to_value(&resp).unwrap();
        assert_eq!(
            v["units"],
            json!({ "stress": "MPa", "displacement": "mm", "position": "mm", "time": "ms" })
        );
        assert!(v["confidence"]["escalation"]["recommended"].is_boolean());
        assert!(v["confidence"].get("ready_for_puzzle").is_none());
        assert!(v.get("client_job_id").is_none());
    }

    #[test]
    fn capabilities_document_and_hash_are_stable_and_complete() {
        let doc = capabilities_document();
        assert_eq!(doc["schema_version"], "1");
        assert_eq!(doc["api_version"], API_VERSION);
        assert_eq!(doc["sprint_manifest"]["schema_version"], "0.2");
        assert!(doc["sprint_manifest"]["bc_kinds"].as_array().unwrap().len() >= 5);
        assert_eq!(doc["sprint_manifest"]["units"]["stress"], "MPa");
        let h = capabilities_hash();
        assert_eq!(h.len(), 16);
        assert!(h.bytes().all(|b| b.is_ascii_hexdigit()));
        assert_eq!(h, capabilities_hash());
    }
}
