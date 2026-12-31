//! MCP JSON-RPC 2.0 protocol implementation & tool dispatcher.
//!
//! Path policy: every file-system path an agent supplies (`source.path`, `source.dir`,
//! `out_dir`) is checked against the server's [`WorkspaceRoots`] before the engine or the
//! daemon sees it. A server built with [`McpServer::local`] / [`McpServer::remote_socket`] has
//! **no** roots (all paths refused) until [`McpServer::with_workspace_roots`] is called; the
//! `blocks-mcp` and `blocks mcp` binaries default the root to their working directory.
//!
//! Remote mode: if `blocksd` has gone away (idle timeout, restart) the next tool call
//! reconnects once and retries. A restarted daemon has lost its models and studies, so ids
//! issued before the reconnect are refused with `not_found` (rather than risk addressing a
//! different model) until they are issued afresh.
//!
//! # Progress and cancellation
//!
//! `blocks_solve` is the one long-running tool. While it runs:
//! - if the request carried `_meta.progressToken`, the server sends `notifications/progress`
//!   about once a second. `progress` is the number of whole seconds elapsed and there is no
//!   `total`. In remote mode the daemon job's `progress` object (phase, iteration,
//!   max_iterations, residual, fraction; `null` where the solver reported nothing) is passed
//!   on in `_meta.blocks_progress` and spelled out in the message, with whether the job is
//!   queued or running. In local mode the same object is built from the engine's own
//!   progress reports. Nothing is estimated in either mode: a completed fraction exists only
//!   where the solver has a known step count (the fluid time stepping), and the inner linear
//!   solves of a modal analysis are reported by phase alone;
//! - a `notifications/cancelled` naming the request, or a `blocks_cancel` tool call, stops it.
//!   A solve cancelled by notification gets no response (as the protocol asks); one cancelled
//!   by `blocks_cancel` returns a `cancelled` tool error.
//!
//! Both need the server to read its input while a solve is running, which [`McpServer::run_stdio`]
//! does on a second thread. [`McpServer::handle_json_line`] handles one message at a time, so
//! through it a cancellation can only arrive before or after a solve, never during one.

use std::collections::HashSet;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, mpsc};
use std::time::{Duration, Instant};

use blocks_core::{
    Aabb, BlocksError, Feature, Material, Physics, Result, SolverSettings, StudySpec,
};
use blocks_engine::{LoadGeometryRequest, ProbeQuery, Session, SolveOptions};
use blocksd::fields::{contain_results_export, export_results, list_study_fields};
use blocksd::paths::{
    ContainedOpError, WorkspaceRoots, contain_export, contain_geometry_source, export_contained,
};
use blocksd::{IpcCallError, IpcClient};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::tools::{
    CancelArgs, CompareArgs, ExportResultsArgs, ExportStudyBundleArgs, ProbeArgs, SolveArgs,
    StudyArgs, input_schema, output_schema,
};

pub const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

/// A tool failure with a stable machine-readable code, reported to the agent as an MCP tool
/// result with `isError: true`.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolError {
    pub error_code: String,
    pub message: String,
}

impl ToolError {
    fn new(error_code: &str, message: impl Into<String>) -> Self {
        Self {
            error_code: error_code.into(),
            message: message.into(),
        }
    }

    fn invalid_args(tool: &str, e: impl std::fmt::Display) -> Self {
        Self::new("invalid_params", format!("invalid {tool} args: {e}"))
    }
}

impl std::fmt::Display for ToolError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "[{}] {}", self.error_code, self.message)
    }
}

impl std::error::Error for ToolError {}

impl From<BlocksError> for ToolError {
    fn from(e: BlocksError) -> Self {
        Self::new(e.code(), e.to_string())
    }
}

impl From<blocksd::PathDenied> for ToolError {
    fn from(e: blocksd::PathDenied) -> Self {
        Self::new("path_not_allowed", e.0)
    }
}

impl From<ContainedOpError> for ToolError {
    fn from(e: ContainedOpError) -> Self {
        match e {
            ContainedOpError::Denied(d) => d.into(),
            ContainedOpError::Engine(b) => b.into(),
        }
    }
}

pub type ToolResult = std::result::Result<Value, ToolError>;

/// How often `notifications/progress` is sent during a solve.
pub const PROGRESS_INTERVAL: Duration = Duration::from_secs(1);
/// How long one `job_result` poll waits in remote mode (also the cancellation latency there).
const REMOTE_POLL_MS: u64 = 250;
/// Most cancellations remembered for requests that have not started yet.
const MAX_PENDING_CANCELS: usize = 64;

struct InFlight {
    request_id: Option<Value>,
    tool: String,
    cancel: Arc<AtomicBool>,
    /// The cancellation came as `notifications/cancelled`, so no response is owed.
    by_notification: bool,
}

#[derive(Default)]
struct HubState {
    current: Option<InFlight>,
    /// Request ids cancelled before their request started running.
    pending: Vec<Value>,
}

/// Shared between the thread that runs tools and the thread that reads input: which
/// cancellable call is running, and its cancellation flag.
#[derive(Default)]
pub struct CancelHub {
    state: Mutex<HubState>,
}

impl CancelHub {
    fn lock(&self) -> MutexGuard<'_, HubState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Register the call that is about to run. If its request was already cancelled, the
    /// returned flag is already set.
    fn begin(&self, request_id: Option<&Value>, tool: &str) -> Arc<AtomicBool> {
        let mut st = self.lock();
        let pre = match request_id {
            Some(id) => match st.pending.iter().position(|p| p == id) {
                Some(i) => {
                    st.pending.remove(i);
                    true
                }
                None => false,
            },
            None => false,
        };
        let cancel = Arc::new(AtomicBool::new(pre));
        st.current = Some(InFlight {
            request_id: request_id.cloned(),
            tool: tool.to_string(),
            cancel: Arc::clone(&cancel),
            by_notification: pre,
        });
        cancel
    }

    /// Unregister the running call; returns whether it was cancelled by notification.
    fn end(&self) -> bool {
        self.lock()
            .current
            .take()
            .is_some_and(|c| c.by_notification && c.cancel.load(Ordering::SeqCst))
    }

    /// `notifications/cancelled` for `request_id`: stop it if it is running, otherwise remember
    /// the id in case the request has been read but not started.
    pub fn cancel_request(&self, request_id: &Value) {
        let mut st = self.lock();
        if let Some(cur) = st.current.as_mut()
            && cur.request_id.as_ref() == Some(request_id)
        {
            cur.by_notification = true;
            cur.cancel.store(true, Ordering::SeqCst);
            return;
        }
        if st.pending.len() >= MAX_PENDING_CANCELS {
            st.pending.remove(0);
        }
        st.pending.push(request_id.clone());
    }

    /// `blocks_cancel`: stop whatever cancellable call is running. Returns its tool name.
    pub fn cancel_current(&self) -> Option<String> {
        let st = self.lock();
        st.current.as_ref().map(|cur| {
            cur.cancel.store(true, Ordering::SeqCst);
            cur.tool.clone()
        })
    }
}

/// Per-call context: who asked, whether they want progress, and where notifications go.
pub struct CallContext<'a> {
    /// JSON-RPC id of the `tools/call` request (cancellation by notification names it).
    pub request_id: Option<Value>,
    /// `_meta.progressToken` of the request; progress is only sent when it is present.
    pub progress_token: Option<Value>,
    /// Sends one server-to-client notification.
    pub notify: &'a mut dyn FnMut(Value),
}

impl CallContext<'_> {
    /// Send one `notifications/progress`. `progress` is the whole seconds elapsed (so it never
    /// decreases) and no `total` is sent. `reported` is what the solver itself said (a daemon
    /// job's `progress` object: phase, iteration, max_iterations, residual, fraction), passed
    /// on untouched in `_meta.blocks_progress` and spelled out in the message; values the
    /// solver did not report stay `null` and are left out of the message.
    fn progress(&mut self, elapsed: Duration, message: String, reported: Option<&Value>) {
        if let Some(token) = &self.progress_token {
            let reported = reported.filter(|r| r.is_object());
            let message = match reported.map(describe_progress) {
                Some(detail) if !detail.is_empty() => format!("{message}; {detail}"),
                _ => message,
            };
            let mut params = json!({
                "progressToken": token,
                "progress": elapsed.as_secs(),
                "message": message,
            });
            if let Some(r) = reported {
                params["_meta"] = json!({ "blocks_progress": r });
            }
            (self.notify)(json!({
                "jsonrpc": "2.0",
                "method": "notifications/progress",
                "params": params,
            }));
        }
    }
}

/// Words for a job `progress` object, using only the members that are numbers.
fn describe_progress(p: &Value) -> String {
    let mut parts = Vec::new();
    if let Some(phase) = p.get("phase").and_then(Value::as_str) {
        parts.push(format!("phase {phase}"));
    }
    match (
        p.get("iteration").and_then(Value::as_u64),
        p.get("max_iterations").and_then(Value::as_u64),
    ) {
        (Some(i), Some(max)) => parts.push(format!("iteration {i} of at most {max}")),
        (Some(i), None) => parts.push(format!("iteration {i}")),
        _ => {}
    }
    if let Some(r) = p.get("residual").and_then(Value::as_f64) {
        parts.push(format!("residual {r:.3e}"));
    }
    if let Some(f) = p.get("fraction").and_then(Value::as_f64) {
        parts.push(format!("{:.0}% done", f * 100.0));
    }
    parts.join(", ")
}

/// Connection to a `blocksd` socket that re-establishes itself when the daemon has gone away.
struct RemoteDaemon {
    socket_path: PathBuf,
    client: Option<IpcClient>,
    /// Model / study ids handed out on the current connection.
    known_ids: HashSet<String>,
    /// Ids handed out before a reconnect. A restarted daemon numbers its models and studies
    /// from 1 again, so an old id could silently name a *different* model; calls that use one
    /// are refused here until the daemon issues that id again.
    stale_ids: HashSet<String>,
    /// How many times the connection was lost and had to be re-established.
    reconnects: u64,
}

/// Top-level RPC parameter keys that carry a model or study id.
const ID_PARAM_KEYS: &[&str] = &["model_id", "study_id", "study_a", "study_b"];

impl RemoteDaemon {
    fn new(socket_path: PathBuf, client: IpcClient) -> Self {
        Self {
            socket_path,
            client: Some(client),
            known_ids: HashSet::new(),
            stale_ids: HashSet::new(),
            reconnects: 0,
        }
    }

    fn mark_reconnected(&mut self) {
        self.reconnects += 1;
        let known = std::mem::take(&mut self.known_ids);
        self.stale_ids.extend(known);
    }

    /// A stale id among the id parameters of a call, including those of the method wrapped
    /// by `job_submit` (`{ method, params: { study_id, .. } }`).
    fn stale_id_in<'a>(&self, params: &'a Value) -> Option<&'a str> {
        let direct = ID_PARAM_KEYS
            .iter()
            .filter_map(|k| params.get(*k).and_then(Value::as_str))
            .find(|id| self.stale_ids.contains(*id));
        direct.or_else(|| {
            params
                .get("params")
                .filter(|inner| inner.is_object())
                .and_then(|inner| self.stale_id_in(inner))
        })
    }

    fn stale_error(id: &str) -> ToolError {
        ToolError::new(
            "not_found",
            format!(
                "'{id}' was issued before blocksd was restarted or reconnected; the daemon no longer has it (and may reuse the same id for something else). Load the geometry and configure the study again"
            ),
        )
    }

    fn remember_issued_ids(&mut self, result: &Value) {
        for key in ["model_id", "study_id"] {
            if let Some(id) = result.get(key).and_then(Value::as_str) {
                self.stale_ids.remove(id);
                self.known_ids.insert(id.to_string());
            }
        }
    }

    /// Run a solve as a daemon job so it can be watched and cancelled: submit, then poll,
    /// reporting progress and forwarding a cancellation as `job_cancel`.
    fn solve_as_job(
        &mut self,
        params: Value,
        cancel: &AtomicBool,
        every: Duration,
        ctx: &mut CallContext<'_>,
    ) -> ToolResult {
        let submitted = self.call("job_submit", json!({ "method": "solve", "params": params }))?;
        let job_id = submitted
            .get("job_id")
            .and_then(Value::as_str)
            .ok_or_else(|| ToolError::new("internal_error", "blocksd returned no job_id"))?
            .to_string();
        let started = Instant::now();
        let mut last_progress = Instant::now();
        let mut cancel_sent = false;
        let connection = self.reconnects;
        // A job lives in one daemon process. If the connection had to be re-established while
        // waiting, that process is gone (or was replaced) and the job with it: say exactly
        // that, instead of passing on the new daemon's "unknown job_id".
        let lost = |job_id: &str| {
            ToolError::new(
                "daemon_restarted",
                format!(
                    "blocksd went away while solve job {job_id} was running, so the solve was lost and no result exists. Models and studies loaded before the restart are gone too: load the geometry, configure the study and solve again"
                ),
            )
        };
        loop {
            if cancel.load(Ordering::SeqCst) && !cancel_sent {
                let sent = self.call("job_cancel", json!({ "job_id": job_id }));
                if self.reconnects != connection {
                    return Err(lost(&job_id));
                }
                sent?;
                cancel_sent = true;
            }
            let polled = self.call(
                "job_result",
                json!({ "job_id": job_id, "wait_ms": REMOTE_POLL_MS }),
            );
            if self.reconnects != connection {
                return Err(lost(&job_id));
            }
            let status = polled?;
            let state = status.get("state").and_then(Value::as_str).unwrap_or("");
            match state {
                "succeeded" => {
                    let result = status.get("result").cloned().unwrap_or(Value::Null);
                    self.remember_issued_ids(&result);
                    return Ok(result);
                }
                "failed" | "cancelled" => {
                    let code =
                        status["error"]["error_code"]
                            .as_str()
                            .unwrap_or(if state == "cancelled" {
                                "cancelled"
                            } else {
                                "solver_failure"
                            });
                    let message = status["error"]["message"]
                        .as_str()
                        .unwrap_or("the daemon job ended without a message");
                    return Err(ToolError::new(code, message));
                }
                _ => {}
            }
            if last_progress.elapsed() >= every {
                last_progress = Instant::now();
                let elapsed = started.elapsed();
                ctx.progress(
                    elapsed,
                    format!(
                        "blocksd job {job_id} is {state}; {} s elapsed",
                        elapsed.as_secs()
                    ),
                    status.get("progress"),
                );
            }
        }
    }

    fn call(&mut self, method: &str, params: Value) -> ToolResult {
        // At most one reconnect-and-retry per call.
        for _attempt in 0..2 {
            if self.client.is_none() {
                match IpcClient::connect(&self.socket_path) {
                    Ok(c) => self.client = Some(c),
                    Err(e) => {
                        return Err(ToolError::new(
                            "daemon_unavailable",
                            format!(
                                "cannot reach blocksd at {}: {e}. Start blocksd (it exits after its idle timeout); this server will reconnect on the next call",
                                self.socket_path.display()
                            ),
                        ));
                    }
                }
            }
            if let Some(id) = self.stale_id_in(&params) {
                return Err(Self::stale_error(id));
            }
            let Some(client) = self.client.as_mut() else {
                continue;
            };
            match client.call_raw(method, params.clone()) {
                Ok(v) => {
                    self.remember_issued_ids(&v);
                    return Ok(v);
                }
                Err(IpcCallError::Rpc(e)) => return Err(ToolError::new(&e.error_code, e.message)),
                Err(IpcCallError::Transport(_)) => {
                    // The daemon went away mid-session: drop the dead connection, treat every
                    // id it issued as stale, and retry once on a fresh connection.
                    self.client = None;
                    self.mark_reconnected();
                }
            }
        }
        Err(ToolError::new(
            "daemon_unavailable",
            format!(
                "lost the connection to blocksd at {} and the retry failed too",
                self.socket_path.display()
            ),
        ))
    }
}

enum Backend {
    Local(Box<Session>),
    Remote(RemoteDaemon),
}

/// Stateful MCP server speaking newline-delimited JSON-RPC 2.0 over stdio (or in-memory for tests).
pub struct McpServer {
    backend: Backend,
    roots: WorkspaceRoots,
    hub: Arc<CancelHub>,
    progress_interval: Duration,
}

impl McpServer {
    /// Start an in-process MCP server with its own persistent `blocks_engine::Session`.
    /// No workspace roots: call [`Self::with_workspace_roots`] to allow file paths.
    pub fn local(memory_budget_bytes: usize) -> Self {
        Self {
            backend: Backend::Local(Box::new(Session::new(memory_budget_bytes))),
            roots: WorkspaceRoots::none(),
            hub: Arc::new(CancelHub::default()),
            progress_interval: PROGRESS_INTERVAL,
        }
    }

    /// Connect the MCP server to an existing `blocksd` Unix domain socket.
    /// No workspace roots: call [`Self::with_workspace_roots`] to allow file paths (the daemon
    /// additionally enforces its own roots).
    pub fn remote_socket(socket_path: impl AsRef<Path>) -> Result<Self> {
        let socket_path = socket_path.as_ref().to_path_buf();
        let client = IpcClient::connect(&socket_path)?;
        Ok(Self {
            backend: Backend::Remote(RemoteDaemon::new(socket_path, client)),
            roots: WorkspaceRoots::none(),
            hub: Arc::new(CancelHub::default()),
            progress_interval: PROGRESS_INTERVAL,
        })
    }

    /// Set the allow-list that agent-supplied file-system paths must stay inside.
    pub fn with_workspace_roots(mut self, roots: WorkspaceRoots) -> Self {
        self.roots = roots;
        self
    }

    pub fn workspace_roots(&self) -> &WorkspaceRoots {
        &self.roots
    }

    /// Change how often progress is reported during a solve (default [`PROGRESS_INTERVAL`]).
    pub fn with_progress_interval(mut self, interval: Duration) -> Self {
        self.progress_interval = interval;
        self
    }

    /// The hub through which a running solve is cancelled (shared with the input thread).
    pub fn cancel_hub(&self) -> Arc<CancelHub> {
        Arc::clone(&self.hub)
    }

    fn remote_socket_path(&self) -> Option<PathBuf> {
        match &self.backend {
            Backend::Remote(r) => Some(r.socket_path.clone()),
            Backend::Local(_) => None,
        }
    }

    /// Run the blocking stdio MCP event loop until EOF.
    ///
    /// Input is read on a second thread so that `notifications/cancelled` and `blocks_cancel`
    /// are acted on while a solve is running; everything else is handled in arrival order on
    /// the calling thread.
    pub fn run_stdio<R, W>(&mut self, reader: R, writer: W) -> std::io::Result<()>
    where
        R: BufRead + Send + 'static,
        W: Write + Send + 'static,
    {
        let writer = Arc::new(Mutex::new(writer));
        let (tx, rx) = mpsc::channel::<String>();
        let hub = self.cancel_hub();
        let socket = self.remote_socket_path();
        let reader_writer = Arc::clone(&writer);
        let reader_thread = std::thread::Builder::new()
            .name("blocks-mcp-input".into())
            .spawn(move || -> std::io::Result<()> {
                for line in reader.lines() {
                    let line = line?;
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    match out_of_band(&hub, socket.as_deref(), trimmed) {
                        Some(Some(resp)) => write_message(&reader_writer, &resp)?,
                        Some(None) => {}
                        None => {
                            if tx.send(line).is_err() {
                                break;
                            }
                        }
                    }
                }
                Ok(())
            })?;

        let mut write_error = None;
        for line in rx {
            let mut notify = |v: Value| {
                let _ = write_message(&writer, &v);
            };
            if let Some(resp) = self.handle_json_line_with(line.trim(), &mut notify)
                && let Err(e) = write_message(&writer, &resp)
            {
                write_error = Some(e);
                break;
            }
        }
        if let Some(e) = write_error {
            // The input thread is blocked on a read we cannot interrupt; it ends with the process.
            return Err(e);
        }
        match reader_thread.join() {
            Ok(r) => r,
            Err(_) => Err(std::io::Error::other("the MCP input thread panicked")),
        }
    }

    /// Process one JSON-RPC 2.0 message; returns `None` for notifications (no `id`).
    /// Progress notifications are discarded; use [`Self::handle_json_line_with`] to receive them.
    pub fn handle_json_line(&mut self, line: &str) -> Option<Value> {
        self.handle_json_line_with(line, &mut |_| {})
    }

    /// Process one JSON-RPC 2.0 message, sending server-to-client notifications to `notify`.
    /// Returns `None` when no response is owed: for notifications, and for a request that was
    /// cancelled by `notifications/cancelled`.
    pub fn handle_json_line_with(
        &mut self,
        line: &str,
        notify: &mut dyn FnMut(Value),
    ) -> Option<Value> {
        let req: Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(e) => {
                return Some(json!({
                    "jsonrpc": "2.0",
                    "id": null,
                    "error": { "code": -32700, "message": format!("parse error: {e}") }
                }));
            }
        };

        let id = req.get("id").cloned();
        let method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");
        let params = req.get("params").cloned().unwrap_or(Value::Null);

        // Notifications have no id and expect no reply.
        if id.is_none() && method == "notifications/cancelled" {
            if let Some(rid) = params.get("requestId") {
                self.hub.cancel_request(rid);
            }
            return None;
        }
        let id = id?;

        // `Err((code, message))` is a JSON-RPC protocol error; tool failures are tool results.
        let result: std::result::Result<Value, (i32, String)> = match method {
            "initialize" => Ok(json!({
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {
                    "tools": { "listChanged": false }
                },
                "serverInfo": {
                    "name": "blocks-mcp",
                    "version": env!("CARGO_PKG_VERSION")
                }
            })),
            "ping" => Ok(json!({})),
            "tools/list" => Ok(json!({ "tools": tool_definitions() })),
            "tools/call" => match params.get("name").and_then(|v| v.as_str()) {
                None => Err((-32602, "tools/call requires a string 'name'".to_string())),
                Some(name) if !TOOL_NAMES.contains(&name) => {
                    Err((-32602, format!("unknown tool '{name}'")))
                }
                Some(name) => {
                    let args = params
                        .get("arguments")
                        .cloned()
                        .unwrap_or_else(|| json!({}));
                    let mut ctx = CallContext {
                        request_id: Some(id.clone()),
                        progress_token: params
                            .get("_meta")
                            .and_then(|m| m.get("progressToken"))
                            .filter(|t| t.is_string() || t.is_number())
                            .cloned(),
                        notify,
                    };
                    let outcome = self.call_tool_with(name, args, &mut ctx);
                    // A call cancelled by notification clears its request id: no response is
                    // owed, so stop here.
                    ctx.request_id.as_ref()?;
                    Ok(tool_result_json(outcome))
                }
            },
            other => Err((-32601, format!("unsupported MCP method '{other}'"))),
        };

        Some(match result {
            Ok(res) => json!({ "jsonrpc": "2.0", "id": id, "result": res }),
            Err((code, message)) => json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": code, "message": message }
            }),
        })
    }

    /// Execute one Blocks MCP tool and return compact structured JSON. No progress is
    /// reported and the call cannot be cancelled by request id; see [`Self::call_tool_with`].
    pub fn call_tool(&mut self, name: &str, args: Value) -> ToolResult {
        let mut ctx = CallContext {
            request_id: None,
            progress_token: None,
            notify: &mut |_| {},
        };
        self.call_tool_with(name, args, &mut ctx)
    }

    /// Execute one Blocks MCP tool. `blocks_solve` registers itself with the cancel hub, sends
    /// progress through `ctx` and, when it was cancelled by `notifications/cancelled`, clears
    /// `ctx.request_id` to tell the caller that no response is owed.
    pub fn call_tool_with(
        &mut self,
        name: &str,
        args: Value,
        ctx: &mut CallContext<'_>,
    ) -> ToolResult {
        match name {
            "blocks_capabilities" => {
                no_args("blocks_capabilities", args)?;
                match &mut self.backend {
                    Backend::Local(_) => Ok(blocksd::capabilities_document()),
                    Backend::Remote(cli) => cli.call("capabilities", Value::Null),
                }
            }
            "blocks_cancel" => {
                let socket = self.remote_socket_path();
                cancel_tool(&self.hub, socket.as_deref(), args)
            }
            "blocks_drop_study" => {
                let a: StudyArgs = serde_json::from_value(args)
                    .map_err(|e| ToolError::invalid_args("blocks_drop_study", e))?;
                match &mut self.backend {
                    Backend::Local(sess) => {
                        sess.drop_study(&a.study_id)?;
                        Ok(json!({ "dropped": true, "study_id": a.study_id }))
                    }
                    Backend::Remote(cli) => {
                        cli.call("drop_study", json!({ "study_id": a.study_id }))
                    }
                }
            }
            "blocks_load_geometry" => {
                let mut req: LoadGeometryRequest = serde_json::from_value(args)
                    .map_err(|e| ToolError::invalid_args("blocks_load_geometry", e))?;
                contain_geometry_source(&self.roots, &mut req.source)?;
                match &mut self.backend {
                    Backend::Local(sess) => to_val(sess.load_geometry(req)?),
                    Backend::Remote(cli) => cli.call("load_geometry", to_val(req)?),
                }
            }
            "blocks_configure_study" => {
                #[derive(Deserialize)]
                #[serde(deny_unknown_fields)]
                struct Args {
                    model_id: String,
                    name: String,
                    physics: Physics,
                    #[serde(default)]
                    solid_material: Option<Value>,
                    #[serde(default)]
                    fluid_material: Option<Value>,
                    #[serde(default)]
                    features: Vec<Feature>,
                    #[serde(default)]
                    settings: SolverSettings,
                    #[serde(default)]
                    fluid_domain_min_m: Option<[f32; 3]>,
                    #[serde(default)]
                    fluid_domain_max_m: Option<[f32; 3]>,
                }
                let a: Args = serde_json::from_value(args)
                    .map_err(|e| ToolError::invalid_args("blocks_configure_study", e))?;
                let solid_material = a
                    .solid_material
                    .as_ref()
                    .map(resolve_material_arg)
                    .transpose()?;
                let fluid_material = a
                    .fluid_material
                    .as_ref()
                    .map(resolve_material_arg)
                    .transpose()?;
                let spec = StudySpec {
                    name: a.name,
                    physics: a.physics,
                    solid_material,
                    fluid_material,
                    features: a.features,
                    settings: a.settings,
                };
                let dom = match (a.fluid_domain_min_m, a.fluid_domain_max_m) {
                    (Some(mn), Some(mx)) => Some(Aabb::new(mn, mx)),
                    (None, None) => None,
                    _ => {
                        return Err(ToolError::new(
                            "invalid_params",
                            "fluid_domain_min_m and fluid_domain_max_m must be given together",
                        ));
                    }
                };
                match &mut self.backend {
                    Backend::Local(sess) => to_val(sess.configure_study(&a.model_id, spec, dom)?),
                    Backend::Remote(cli) => {
                        let mut params = json!({ "model_id": a.model_id, "spec": spec });
                        if let (Some(mn), Some(mx)) = (a.fluid_domain_min_m, a.fluid_domain_max_m) {
                            params["fluid_domain_min_m"] = json!(mn);
                            params["fluid_domain_max_m"] = json!(mx);
                        }
                        cli.call("configure_study", params)
                    }
                }
            }
            "blocks_solve" => {
                let a: SolveArgs = serde_json::from_value(args)
                    .map_err(|e| ToolError::invalid_args("blocks_solve", e))?;
                let opts = SolveOptions {
                    voxel_size_m: a.voxel_size_m,
                    modal_modes: a.modal_modes,
                    fluid_max_steps: a.fluid_max_steps,
                    fluid_sequenced: a.fluid_sequenced,
                    enable_sbm: a.enable_sbm,
                    enable_agfem: a.enable_agfem,
                    refine_hotspots: a.refine_hotspots,
                };
                let cancel = self.hub.begin(ctx.request_id.as_ref(), "blocks_solve");
                let every = self.progress_interval;
                let outcome = match &mut self.backend {
                    Backend::Local(sess) => {
                        solve_local(sess, &a.study_id, opts, &cancel, every, ctx)
                    }
                    Backend::Remote(cli) => cli.solve_as_job(
                        json!({ "study_id": a.study_id, "options": opts }),
                        &cancel,
                        every,
                        ctx,
                    ),
                };
                let by_notification = self.hub.end();
                if by_notification && matches!(&outcome, Err(e) if e.error_code == "cancelled") {
                    ctx.request_id = None;
                }
                outcome
            }
            "blocks_probe" => {
                let a: ProbeArgs = serde_json::from_value(args)
                    .map_err(|e| ToolError::invalid_args("blocks_probe", e))?;
                let query = ProbeQuery {
                    points_m: a.points_m,
                    regions: a.regions,
                    top_k_hotspots: a.top_k_hotspots,
                };
                match &mut self.backend {
                    Backend::Local(sess) => to_val(sess.probe(&a.study_id, query)?),
                    Backend::Remote(cli) => {
                        cli.call("probe", json!({ "study_id": a.study_id, "query": query }))
                    }
                }
            }
            "blocks_list_fields" => {
                let a: StudyArgs = serde_json::from_value(args)
                    .map_err(|e| ToolError::invalid_args("blocks_list_fields", e))?;
                match &mut self.backend {
                    Backend::Local(sess) => to_val(list_study_fields(sess, &a.study_id)?),
                    Backend::Remote(cli) => {
                        cli.call("list_fields", json!({ "study_id": a.study_id }))
                    }
                }
            }
            "blocks_export_results" => {
                let a: ExportResultsArgs = serde_json::from_value(args)
                    .map_err(|e| ToolError::invalid_args("blocks_export_results", e))?;
                let dest = contain_results_export(&self.roots, &a.out_dir, a.overwrite)?;
                match &mut self.backend {
                    Backend::Local(sess) => to_val(export_results(sess, &a.study_id, &dest)?),
                    Backend::Remote(cli) => cli.call(
                        "export_results",
                        json!({
                            "study_id": a.study_id,
                            "out_dir": dest.out_dir,
                            "overwrite": a.overwrite,
                        }),
                    ),
                }
            }
            "blocks_compare" => {
                let a: CompareArgs = serde_json::from_value(args)
                    .map_err(|e| ToolError::invalid_args("blocks_compare", e))?;
                match &mut self.backend {
                    Backend::Local(sess) => to_val(sess.compare(&a.study_a, &a.study_b)?),
                    Backend::Remote(cli) => cli.call(
                        "compare",
                        json!({ "study_a": a.study_a, "study_b": a.study_b }),
                    ),
                }
            }
            "blocks_export_study_bundle" => {
                let a: ExportStudyBundleArgs = serde_json::from_value(args)
                    .map_err(|e| ToolError::invalid_args("blocks_export_study_bundle", e))?;
                let dest = contain_export(&self.roots, &a.out_dir, a.overwrite)?;
                match &mut self.backend {
                    Backend::Local(sess) => to_val(export_contained(
                        sess,
                        &dest,
                        &a.study_id,
                        a.design_name.as_deref(),
                        a.write_vti,
                    )?),
                    Backend::Remote(cli) => cli.call(
                        "export_study_bundle",
                        json!({
                            "study_id": a.study_id,
                            "out_dir": dest.out_dir,
                            "design_name": a.design_name,
                            "write_vti": a.write_vti,
                            "overwrite": a.overwrite,
                        }),
                    ),
                }
            }
            other => Err(ToolError::new(
                "unknown_tool",
                format!("unknown MCP tool '{other}'"),
            )),
        }
    }
}

/// Run a solve on the in-process session while reporting progress from the calling thread.
/// A panic inside the solver fails this call only; the session, whose state can no longer be
/// trusted, is replaced by an empty one.
fn solve_local(
    sess: &mut Session,
    study_id: &str,
    opts: SolveOptions,
    cancel: &AtomicBool,
    every: Duration,
    ctx: &mut CallContext<'_>,
) -> ToolResult {
    let started = Instant::now();
    // Latest report from the engine, in the shape of the daemon's job `progress` object.
    let latest: Mutex<Option<Value>> = Mutex::new(None);
    let joined = std::thread::scope(|scope| {
        let session: &mut Session = sess;
        let latest = &latest;
        let worker = scope.spawn(move || {
            let report = |p: &blocks_engine::SolveProgress| {
                let v = serde_json::to_value(blocksd::rpc::job_progress_from_engine(p)).ok();
                *latest.lock().unwrap_or_else(|e| e.into_inner()) = v;
            };
            session.solve_with_progress(study_id, opts, Some(cancel), Some(&report))
        });
        let mut last_progress = Instant::now();
        while !worker.is_finished() {
            std::thread::sleep(Duration::from_millis(20).min(every));
            if last_progress.elapsed() >= every {
                last_progress = Instant::now();
                let elapsed = started.elapsed();
                let reported = latest.lock().unwrap_or_else(|e| e.into_inner()).clone();
                ctx.progress(
                    elapsed,
                    format!("solving {study_id}; {} s elapsed", elapsed.as_secs()),
                    reported.as_ref(),
                );
            }
        }
        worker.join()
    });
    match joined {
        Ok(result) => to_val(result?),
        Err(_) => {
            let budget = sess.memory_budget_bytes();
            *sess = Session::new(budget);
            Err(ToolError::new(
                "internal_panic",
                "the solver panicked while running this solve; the engine session was rebuilt, so all previously loaded models and studies are gone",
            ))
        }
    }
}

fn no_args(tool: &str, args: Value) -> std::result::Result<(), ToolError> {
    match args {
        Value::Null => Ok(()),
        Value::Object(m) if m.is_empty() => Ok(()),
        _ => Err(ToolError::invalid_args(
            tool,
            "this tool takes no arguments",
        )),
    }
}

/// `blocks_cancel`: stop the solve this server is running, or (remote mode, with `job_id`)
/// cancel a `blocksd` job by id over a fresh connection.
fn cancel_tool(hub: &CancelHub, socket: Option<&Path>, args: Value) -> ToolResult {
    let args = if args.is_null() { json!({}) } else { args };
    let a: CancelArgs =
        serde_json::from_value(args).map_err(|e| ToolError::invalid_args("blocks_cancel", e))?;
    if let Some(job_id) = a.job_id {
        let Some(socket) = socket else {
            return Err(ToolError::new(
                "invalid_params",
                "job_id names a blocksd job, but this server runs its own in-process engine (no --socket); call blocks_cancel without arguments to stop the solve in progress",
            ));
        };
        let mut client = IpcClient::connect(socket).map_err(|e| {
            ToolError::new(
                "daemon_unavailable",
                format!("cannot reach blocksd at {}: {e}", socket.display()),
            )
        })?;
        return match client.call_raw("job_cancel", json!({ "job_id": job_id })) {
            Ok(v) => Ok(v),
            Err(IpcCallError::Rpc(e)) => Err(ToolError::new(&e.error_code, e.message)),
            Err(IpcCallError::Transport(e)) => Err(ToolError::new(
                "daemon_unavailable",
                format!("lost the connection to blocksd: {e}"),
            )),
        };
    }
    let tool = hub.cancel_current();
    Ok(json!({
        "cancel_requested": tool.is_some(),
        "in_flight_tool": tool,
        "note": if tool.is_some() {
            "the solve stops at its next cancellation check and returns a 'cancelled' error"
        } else {
            "nothing cancellable is running in this server"
        },
    }))
}

/// Messages the input thread answers itself, so they work while a solve is running:
/// `notifications/cancelled` and `tools/call` of `blocks_cancel`. Returns `None` for
/// everything else, `Some(None)` when handled without a response, `Some(Some(response))`
/// otherwise.
fn out_of_band(hub: &CancelHub, socket: Option<&Path>, line: &str) -> Option<Option<Value>> {
    // Cheap pre-filter: do not parse (possibly very large) ordinary requests twice.
    if !line.contains("notifications/cancelled") && !line.contains("blocks_cancel") {
        return None;
    }
    let req: Value = serde_json::from_str(line).ok()?;
    let method = req.get("method").and_then(Value::as_str)?;
    let params = req.get("params").cloned().unwrap_or(Value::Null);
    match (method, req.get("id")) {
        ("notifications/cancelled", None) => {
            if let Some(rid) = params.get("requestId") {
                hub.cancel_request(rid);
            }
            Some(None)
        }
        ("tools/call", Some(id))
            if params.get("name").and_then(Value::as_str) == Some("blocks_cancel") =>
        {
            let args = params.get("arguments").cloned().unwrap_or(Value::Null);
            Some(Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": tool_result_json(cancel_tool(hub, socket, args)),
            })))
        }
        _ => None,
    }
}

/// The MCP `tools/call` result object for a tool outcome.
fn tool_result_json(outcome: ToolResult) -> Value {
    match outcome {
        Ok(payload) => {
            let text = serde_json::to_string_pretty(&payload).unwrap_or_default();
            json!({
                "content": [{ "type": "text", "text": text }],
                "structuredContent": payload,
                "isError": false
            })
        }
        Err(e) => {
            let err_obj = json!({ "error_code": e.error_code, "message": e.message });
            json!({
                "content": [{ "type": "text", "text": serde_json::to_string_pretty(&err_obj).unwrap_or_default() }],
                "structuredContent": err_obj,
                "isError": true
            })
        }
    }
}

fn write_message<W: Write>(writer: &Mutex<W>, msg: &Value) -> std::io::Result<()> {
    let s = serde_json::to_string(msg).unwrap_or_else(|_| "{}".into());
    let mut w = writer.lock().unwrap_or_else(|e| e.into_inner());
    writeln!(w, "{s}")?;
    w.flush()
}

/// Names of the tools this server exposes.
pub const TOOL_NAMES: &[&str] = &[
    "blocks_capabilities",
    "blocks_load_geometry",
    "blocks_configure_study",
    "blocks_solve",
    "blocks_cancel",
    "blocks_probe",
    "blocks_list_fields",
    "blocks_compare",
    "blocks_drop_study",
    "blocks_export_study_bundle",
    "blocks_export_results",
];

/// Summarise the units of a capabilities document as text for tool descriptions: one clause per
/// entry that has a `values: [{ key, unit, .. }]` list, grouped under the nearest enclosing
/// entry that names a physics. Reads only the member names the cross-application contract
/// fixes (`values`, `key`, `unit`, `type`, `physics`), so it follows the table as it grows.
pub fn units_from_capabilities(caps: &Value) -> String {
    fn label(obj: &serde_json::Map<String, Value>) -> Option<&str> {
        ["type", "feature_type", "kind", "name", "id"]
            .iter()
            .find_map(|k| obj.get(*k).and_then(Value::as_str))
    }
    fn walk(v: &Value, physics: Option<&str>, out: &mut Vec<(String, String)>) {
        match v {
            Value::Array(items) => items.iter().for_each(|i| walk(i, physics, out)),
            Value::Object(obj) => {
                let physics = obj.get("physics").and_then(Value::as_str).or(physics);
                if let (Some(Value::Array(values)), Some(name)) = (obj.get("values"), label(obj)) {
                    let pairs: Vec<String> = values
                        .iter()
                        .filter_map(|x| {
                            Some(format!(
                                "{} [{}]",
                                x.get("key")?.as_str()?,
                                x.get("unit")?.as_str()?
                            ))
                        })
                        .collect();
                    let clause = if pairs.is_empty() {
                        format!("{name}: no values")
                    } else {
                        format!("{name}: {}", pairs.join(", "))
                    };
                    out.push((physics.unwrap_or("any physics").to_string(), clause));
                }
                // A standalone `{ key, unit }` entry outside a `values` list is a solver option.
                if let (Some(k), Some(u)) = (
                    obj.get("key").and_then(Value::as_str),
                    obj.get("unit").and_then(Value::as_str),
                ) {
                    out.push(("solver options".to_string(), format!("{k} [{u}]")));
                }
                for (k, child) in obj {
                    if k != "values" {
                        walk(child, physics, out);
                    }
                }
            }
            _ => {}
        }
    }
    let mut found = Vec::new();
    walk(caps, None, &mut found);
    let mut groups: Vec<(String, Vec<String>)> = Vec::new();
    for (physics, clause) in found {
        match groups.iter_mut().find(|(p, _)| *p == physics) {
            Some((_, clauses)) => clauses.push(clause),
            None => groups.push((physics, vec![clause])),
        }
    }
    groups
        .into_iter()
        .map(|(p, c)| format!("{p} -> {}", c.join("; ")))
        .collect::<Vec<_>>()
        .join(". ")
}

/// The unit summary of the engine's own capability table (what `blocks_capabilities` returns
/// from an in-process engine).
fn engine_units() -> String {
    units_from_capabilities(
        &serde_json::to_value(blocks_core::capabilities()).unwrap_or(Value::Null),
    )
}

/// Built-in material preset names accepted wherever a material is expected.
pub const MATERIAL_PRESETS: &[&str] = &[
    "structural_steel",
    "aluminum_6061_t6",
    "titanium_ti6al4v",
    "copper",
    "air_20c",
    "water_20c",
];

/// Resolve either a built-in material preset name (e.g. `"aluminum_6061_t6"`, `"structural_steel"`,
/// `"copper"`, `"air_20c"`, `"water_20c"`) or an explicit SI `Material` JSON object.
pub fn resolve_material_arg(val: &Value) -> Result<Material> {
    if let Some(name) = val.as_str() {
        return match name.to_ascii_lowercase().as_str() {
            "steel" | "structural_steel" | "structural steel" => Ok(Material::structural_steel()),
            "aluminum" | "aluminium" | "aluminum_6061_t6" | "6061-t6" | "6061-t6 aluminum" => {
                Ok(Material::aluminum_6061_t6())
            }
            "titanium" | "ti6al4v" | "titanium_ti6al4v" => Ok(Material::titanium_ti6al4v()),
            "copper" | "cu" => Ok(Material::copper()),
            "air" | "air_20c" => Ok(Material::air_20c()),
            "water" | "water_20c" => Ok(Material::water_20c()),
            other => Err(BlocksError::InvalidParameter(format!(
                "unknown material preset '{other}' (expected structural_steel, aluminum_6061_t6, titanium_ti6al4v, copper, air_20c, water_20c, or a Material JSON object)"
            ))),
        };
    }
    serde_json::from_value(val.clone())
        .map_err(|e| BlocksError::InvalidParameter(format!("invalid material object: {e}")))
}

fn to_val<T: serde::Serialize>(v: T) -> ToolResult {
    serde_json::to_value(v)
        .map_err(|e| ToolError::new("internal_error", format!("JSON serialization error: {e}")))
}

fn vec3_schema(description: &str) -> Value {
    json!({
        "type": "array",
        "items": { "type": "number" },
        "minItems": 3,
        "maxItems": 3,
        "description": description
    })
}

/// JSON Schema of the `source` tagged union (`blocks_engine::GeometrySourceSpec`).
pub fn source_schema() -> Value {
    let variant = |kind: &str, description: &str, required: &[&str], props: Value| {
        let mut properties = serde_json::Map::new();
        properties.insert("kind".into(), json!({ "const": kind }));
        if let Value::Object(p) = props {
            properties.extend(p);
        }
        let mut req = vec!["kind".to_string()];
        req.extend(required.iter().map(|s| s.to_string()));
        json!({
            "type": "object",
            "description": description,
            "required": req,
            "properties": properties
        })
    };
    json!({
        "description": "Geometry source, a tagged union on 'kind'. File-system paths must be inside this server's workspace root.",
        "oneOf": [
            variant(
                "rhai",
                "Fidget/Clay Rhai signed-distance script (negative inside).",
                &["script", "bounds_min_m", "bounds_max_m"],
                json!({
                    "script": { "type": "string", "description": "Rhai SDF expression in model units over x, y, z" },
                    "bounds_min_m": vec3_schema("Bounding box minimum in metres"),
                    "bounds_max_m": vec3_schema("Bounding box maximum in metres"),
                    "world_to_model_scale": { "type": "number", "exclusiveMinimum": 0, "default": 1.0, "description": "World metres to model units: 1000 for scripts written in mm, 1 for metres" },
                    "features": {
                        "type": "array",
                        "description": "Named regions: voxels where |script| < voxel size are tagged with the name",
                        "items": {
                            "type": "object",
                            "required": ["name", "script"],
                            "properties": {
                                "name": { "type": "string" },
                                "entity_ref": { "type": "string" },
                                "script": { "type": "string", "description": "Rhai SDF expression in the same units as the parent script" }
                            }
                        }
                    }
                }),
            ),
            variant(
                "stl_file",
                "Closed triangle mesh in an STL file.",
                &["path"],
                json!({
                    "path": { "type": "string", "description": "Path inside the workspace root; '..' is not allowed" },
                    "unit_scale": { "type": "number", "exclusiveMinimum": 0, "default": 1.0, "description": "Multiplier from file units to metres (0.001 for mm)" }
                }),
            ),
            variant(
                "three_mf_file",
                "Closed triangle mesh in a 3MF file.",
                &["path"],
                json!({ "path": { "type": "string", "description": "Path inside the workspace root; '..' is not allowed" } }),
            ),
            variant(
                "design_package",
                "Design-package folder (design.json + STL/3MF geometry + optional names.json), e.g. a Blocks study bundle or a Clay experiment export. The length unit is the manifest's 'units'.",
                &["dir"],
                json!({ "dir": { "type": "string", "description": "Directory inside the workspace root; '..' is not allowed" } }),
            ),
            variant(
                "sprint_mesh",
                "Sprint face-tagged indexed triangle mesh.",
                &["payload"],
                json!({
                    "payload": {
                        "type": "object",
                        "required": ["vertices", "indices", "face_pick_ids", "face_id_to_entity_ref"],
                        "additionalProperties": false,
                        "properties": {
                            "vertices": { "type": "array", "items": vec3_schema("Vertex position") },
                            "indices": { "type": "array", "items": { "type": "array", "items": { "type": "integer", "minimum": 0 }, "minItems": 3, "maxItems": 3 } },
                            "face_pick_ids": { "type": "array", "items": { "type": "integer", "minimum": 0, "maximum": 4294967295u32 }, "description": "One id per triangle; 0 = untagged, any other id must be a key of face_id_to_entity_ref" },
                            "face_id_to_entity_ref": { "type": "object", "additionalProperties": { "type": "string" }, "description": "face_pick_id -> Sprint EntityRef" },
                            "vertices_in_mm": { "type": "boolean", "default": true, "description": "true: vertices are in mm; false: metres" }
                        }
                    }
                }),
            ),
            variant(
                "box",
                "Axis-aligned box; regions x_min, x_max, y_min, y_max, z_min, z_max.",
                &["min_m", "max_m"],
                json!({ "min_m": vec3_schema("Minimum corner in metres"), "max_m": vec3_schema("Maximum corner in metres") }),
            ),
            variant(
                "sphere",
                "Sphere.",
                &["center_m", "radius_m"],
                json!({ "center_m": vec3_schema("Centre in metres"), "radius_m": { "type": "number", "exclusiveMinimum": 0 } }),
            ),
            variant(
                "cylinder",
                "Cylinder.",
                &["center_m", "radius_m", "half_height_m"],
                json!({
                    "center_m": vec3_schema("Centre in metres"),
                    "radius_m": { "type": "number", "exclusiveMinimum": 0 },
                    "half_height_m": { "type": "number", "exclusiveMinimum": 0 }
                }),
            )
        ]
    })
}

/// Feature type names accepted in `features[].type` (`blocks_core::FeatureType`).
pub const FEATURE_TYPES: &[&str] = &[
    "fixed",
    "displacement",
    "symmetry",
    "antisymmetry",
    "force",
    "pressure",
    "traction",
    "gravity",
    "acceleration",
    "rotation",
    "body_force",
    "body_temperature",
    "temperature",
    "heat_flux",
    "convection",
    "heat_generation",
    "velocity_inlet",
    "mass_flow_inlet",
    "pressure_outlet",
    "wall",
];

/// JSON Schema of one boundary condition / load (`blocks_core::Feature`).
pub fn feature_schema() -> Value {
    json!({
        "type": "object",
        "required": ["id", "type"],
        "properties": {
            "id": { "type": "string", "description": "Unique name of this boundary condition or load" },
            "type": {
                "type": "string",
                "enum": FEATURE_TYPES,
                "description": "Feature kind. A kind the chosen physics does not implement is rejected at solve time with unsupported_feature; it is never ignored."
            },
            "targets": {
                "type": "array",
                "items": { "type": "string" },
                "description": "Region names or EntityRefs from blocks_load_geometry's 'regions'"
            },
            "values": {
                "type": "object",
                "additionalProperties": { "type": "number" },
                "description": format!("SI values by key; an unknown key is rejected. Keys and units per physics and feature type, from the capabilities table: {}. A force is the total over its targets; a displacement constrains only the axes given.", engine_units())
            }
        }
    })
}

/// JSON Schema of `settings` (`blocks_core::SolverSettings`).
pub fn settings_schema() -> Value {
    json!({
        "type": "object",
        "description": "Solver settings; omitted keys keep their defaults.",
        "properties": {
            "voxel_size_m": { "type": ["number", "null"], "exclusiveMinimum": 0, "description": "Voxel spacing in metres; null/omitted = chosen from target_active_voxels" },
            "target_active_voxels": { "type": "integer", "minimum": 1, "default": 250000 },
            "relative_tolerance": { "type": "number", "exclusiveMinimum": 0, "default": 1e-3 },
            "max_iterations": { "type": "integer", "minimum": 1, "default": 40 },
            "warm_start": { "type": "boolean", "default": true },
            "backend": { "type": "string", "enum": ["auto", "gpu", "cpu"], "default": "auto" }
        }
    })
}

/// JSON Schema of a material argument: a preset name or a full SI material object.
pub fn material_schema() -> Value {
    json!({
        "description": "A preset name or an explicit SI material object.",
        "oneOf": [
            { "type": "string", "enum": MATERIAL_PRESETS },
            {
                "type": "object",
                "required": ["name", "density_kg_m3"],
                "properties": {
                    "name": { "type": "string" },
                    "youngs_modulus_pa": { "type": ["number", "null"] },
                    "poissons_ratio": { "type": ["number", "null"] },
                    "density_kg_m3": { "type": "number" },
                    "yield_strength_pa": { "type": ["number", "null"] },
                    "thermal_conductivity_w_mk": { "type": ["number", "null"] },
                    "specific_heat_j_kgk": { "type": ["number", "null"] },
                    "thermal_expansion_1_k": { "type": ["number", "null"] },
                    "dynamic_viscosity_pa_s": { "type": ["number", "null"] }
                }
            }
        ]
    })
}

/// JSON Schema declarations for every Blocks MCP tool (same order as [`TOOL_NAMES`]).
pub fn tool_definitions() -> Vec<Value> {
    let units = engine_units();
    let mut defs = vec![
        json!({
            "name": "blocks_capabilities",
            "description": "List what this Blocks build can solve: for each physics the accepted feature types with their value keys, SI units and whether a key is required, how a feature is targeted (region, domain face or none), solver options, geometry sources and whether they carry named regions, and what the Sprint verify route accepts. Call this before configuring a study instead of guessing keys or units."
        }),
        json!({
            "name": "blocks_load_geometry",
            "description": "Load a Fidget/Clay Rhai SDF script, STL/3MF file, Sprint face-tagged mesh, design-package folder, or primitive into Blocks. Returns model_id, bounds [m], named regions, and a recommended voxel size [m]. All lengths are metres unless a source field says otherwise (unit_scale, vertices_in_mm, world_to_model_scale). File paths must be inside the server's workspace root.",
            "inputSchema": {
                "type": "object",
                "required": ["name", "source"],
                "properties": {
                    "name": { "type": "string" },
                    "source": source_schema(),
                    "target_voxels": { "type": "integer", "minimum": 1000 }
                }
            }
        }),
        json!({
            "name": "blocks_configure_study",
            "description": format!("Configure a structural, thermal, fluid, or CHT study on a loaded model. Every value is SI. Feature value keys and units, from the capabilities table (blocks_capabilities returns it in full): {units}. Materials accept preset strings (structural_steel, aluminum_6061_t6, titanium_ti6al4v, copper, air_20c, water_20c) or SI Material objects (moduli and strengths in Pa, density in kg/m^3, conductivity in W/(m*K), specific heat in J/(kg*K), expansion in 1/K, viscosity in Pa*s)."),
            "inputSchema": {
                "type": "object",
                "required": ["model_id", "name", "physics"],
                "additionalProperties": false,
                "properties": {
                    "model_id": { "type": "string" },
                    "name": { "type": "string" },
                    "physics": { "type": "string", "enum": ["solid_mechanics", "heat_transfer", "fluid_flow", "conjugate_heat_transfer"] },
                    "solid_material": material_schema(),
                    "fluid_material": material_schema(),
                    "features": { "type": "array", "items": feature_schema() },
                    "settings": settings_schema(),
                    "fluid_domain_min_m": vec3_schema("Fluid domain minimum in metres (give together with fluid_domain_max_m)"),
                    "fluid_domain_max_m": vec3_schema("Fluid domain maximum in metres (give together with fluid_domain_min_m)")
                }
            }
        }),
        json!({
            "name": "blocks_solve",
            "description": "Run (or warm-start re-solve) a configured Blocks study. Returns scalar estimates whose names carry their SI unit (_m, _pa, _k, _w, _n, _kg, _hz, _m_s, _ms), top-K hotspots (value_si in the unit named by quantity, position_m in metres) and a confidence report; confidence.escalation.recommended means a full-fidelity solve is advised. The call blocks until the solve finishes. While it runs the server sends notifications/progress if the request carried _meta.progressToken: 'progress' is the elapsed seconds and there is no 'total'; the message names the phase and gives iteration, residual and completed fraction only when the solver reported them (nothing is estimated), and _meta.blocks_progress carries the same values as numbers or null. The solve can be stopped with notifications/cancelled or the blocks_cancel tool."
        }),
        json!({
            "name": "blocks_cancel",
            "description": "Stop the solve this server is running. With no arguments it cancels the blocks_solve in progress (which then returns a 'cancelled' error) and reports whether anything was running. When the server is connected to blocksd, job_id cancels that daemon job instead (for example a Sprint verify's client_job_id)."
        }),
        json!({
            "name": "blocks_probe",
            "description": "Probe solved fields at world-space points [m], named regions, or top-K hotspots. Each point returns 'fields': one row {name, unit, kind, value} for every result field that has a value there (a field with no value at the point has no row; nothing is zero-filled). The same quantities also appear as named members that carry their SI unit: displacement_m [m], von_mises_pa [Pa], safety_factor [1], temperature_k [K], velocity_m_s [m/s], pressure_pa [Pa]."
        }),
        json!({
            "name": "blocks_compare",
            "description": "Compare two solved design iterations of the same physics (mass, displacement, peak stress, safety factor, temperature, heat flow, pressure drop, drag). Each delta carries its unit, both values, the absolute difference and the percentage change."
        }),
        json!({
            "name": "blocks_drop_study",
            "description": "Remove a study and free the memory its solved fields hold. The study id is invalid afterwards. Use it when iterating over many variants so old results do not crowd the memory budget."
        }),
        json!({
            "name": "blocks_export_study_bundle",
            "description": "Write a study bundle for a solved study: a folder for inspection holding bundle.json (what each file is), blocks_estimate.json (study, estimates, confidence report, hotspots, suggested refinement regions; SI units), the fields as blocks_fields.vti (ParaView) and blocks_fields.csv (one row per non-empty voxel, units in the first line), and the geometry: a copy of the source file, or a voxel-surface STL proxy labelled kind 'voxel_proxy' when the model has no source file. No solver imports this folder; for a full-fidelity solve export the study to Puzzle from Sprint. out_dir must be inside the server's workspace root and must be empty or absent unless overwrite is true."
        }),
        json!({
            "name": "blocks_list_fields",
            "description": "List the result fields a solved study has: name, SI unit, kind (scalar or vector), label, components per voxel and the minimum and maximum over the voxels that have a value (of the magnitude, for a vector), with the dense grid they are sampled on (dims, origin [m], voxel size [m]). Only fields that exist for this study are listed; for example there is no safety factor when the material has no yield strength. blocks_capabilities lists the fields each physics can have."
        }),
        json!({
            "name": "blocks_export_results",
            "description": "Write every result field of a solved study to out_dir/results.vti (VTK XML ImageData for ParaView: one array per field, vectors as 3-component arrays, each array carrying its SI unit) and out_dir/results.json (field names, units, kinds and value ranges). Returns that index with the absolute paths. out_dir must be inside the server's workspace root; existing results files are only replaced when overwrite is true. This is a results export for inspection and post-processing, not a hand-off to another solver."
        }),
    ];
    // Typed schemas, generated from the argument and result types in `crate::tools` (the two
    // tools above that keep a hand-written `inputSchema` take engine-owned types).
    for def in &mut defs {
        let name = def["name"].as_str().unwrap_or_default().to_string();
        if let Some(schema) = input_schema(&name) {
            def["inputSchema"] = schema;
        }
        if let Some(schema) = output_schema(&name) {
            def["outputSchema"] = schema;
        }
    }
    // Advertise in the order of `TOOL_NAMES`.
    defs.sort_by_key(|d| {
        TOOL_NAMES
            .iter()
            .position(|n| d["name"] == *n)
            .unwrap_or(usize::MAX)
    });
    defs
}

#[cfg(test)]
mod tests {
    use super::*;
    use blocks_puzzle::validate_package;

    #[test]
    fn m3_benchmark_end_to_end_clay_rhai_via_mcp_to_study_bundle() {
        // Exports are only allowed inside a workspace root, so give the server one.
        let workspace =
            std::env::temp_dir().join(format!("blocks_m3_mcp_ws_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&workspace);
        std::fs::create_dir_all(&workspace).unwrap();
        let mut mcp = McpServer::local(512 * 1024 * 1024)
            .with_workspace_roots(WorkspaceRoots::new([&workspace]).unwrap());

        // 1. Handshake & tools/list
        let init = mcp
            .handle_json_line(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#)
            .unwrap();
        assert_eq!(init["result"]["serverInfo"]["name"], "blocks-mcp");
        let list = mcp
            .handle_json_line(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}"#)
            .unwrap();
        assert_eq!(
            list["result"]["tools"].as_array().unwrap().len(),
            TOOL_NAMES.len()
        );

        // 2. Load a Clay-style Fidget Rhai cantilever beam (in mm: 100 x 10 x 10 mm) with tagged fixed & tip features!
        let load_resp = mcp
            .call_tool(
                "blocks_load_geometry",
                json!({
                    "name": "clay_beam_v1",
                    "source": {
                        "kind": "rhai",
                        "script": "max(max(abs(x - 50.0) - 50.0, abs(y - 5.0) - 5.0), abs(z - 5.0) - 5.0)",
                        "bounds_min_m": [0.0, 0.0, 0.0],
                        "bounds_max_m": [0.10, 0.01, 0.01],
                        "world_to_model_scale": 1000.0,
                        "features": [
                            { "name": "root_mount", "entity_ref": "b1:F01", "script": "abs(x)" },
                            { "name": "tip_face",   "entity_ref": "b1:F02", "script": "abs(x - 100.0)" }
                        ]
                    }
                }),
            )
            .unwrap();
        let model_id = load_resp["model_id"].as_str().unwrap().to_string();
        assert_eq!(load_resp["regions"].as_array().unwrap().len(), 2);

        // 3. Configure structural study using feature type names & a material preset string
        let cfg_resp = mcp
            .call_tool(
                "blocks_configure_study",
                json!({
                    "model_id": model_id,
                    "name": "clay_cantilever_check",
                    "physics": "solid_mechanics",
                    "solid_material": "structural_steel",
                    "features": [
                        { "id": "fix_root", "type": "fixed", "targets": ["root_mount"], "values": {} },
                        { "id": "tip_load", "type": "force", "targets": ["tip_face"], "values": { "y": -500.0 } }
                    ],
                    // 200 iterations: the AgFEM+SBM solve does not reach 1e-3 within the default 40.
                    "settings": { "voxel_size_m": 0.0025, "relative_tolerance": 1e-3, "max_iterations": 200 }
                }),
            )
            .unwrap();
        let study_id = cfg_resp["study_id"].as_str().unwrap().to_string();

        // 4. Solve cold & warm via MCP
        let solve_cold = mcp
            .call_tool("blocks_solve", json!({ "study_id": study_id }))
            .unwrap();
        let disp_mm = solve_cold["estimates"]["max_displacement_m"]
            .as_f64()
            .unwrap()
            * 1e3;
        let vm_mpa = solve_cold["estimates"]["peak_von_mises_pa"]
            .as_f64()
            .unwrap()
            * 1e-6;
        let t_cold_ms = solve_cold["estimates"]["solve_time_ms"].as_f64().unwrap();
        // Timoshenko exact for 100x10x10 mm steel beam under F = 500 N:
        // w = F L^3 / (3 E I) + F L / (kappa G A) = 1.0000 + 0.0078 = 1.0078 mm,
        // root bending stress sigma = F L (h/2) / I = 300.0 MPa.
        let disp_err = (disp_mm - 1.0078).abs() / 1.0078 * 100.0;
        let vm_err = (vm_mpa - 300.0).abs() / 300.0 * 100.0;
        assert!(
            disp_err < 10.0,
            "Clay Rhai MCP cantilever disp_mm={disp_mm:.3} (err {disp_err:.1}%)"
        );
        assert!(
            vm_err < 20.0,
            "Clay Rhai MCP cantilever vm_mpa={vm_mpa:.1} (err {vm_err:.1}%)"
        );

        let solve_warm = mcp
            .call_tool("blocks_solve", json!({ "study_id": study_id }))
            .unwrap();
        assert_eq!(solve_warm["warm_started"], true);
        let t_warm_ms = solve_warm["estimates"]["solve_time_ms"].as_f64().unwrap();

        // 4b. Verify M5 V2 options (AgFEM + SBM + 2-level local patch refinement) over MCP!
        let solve_v2 = mcp
            .call_tool(
                "blocks_solve",
                json!({
                    "study_id": study_id,
                    "enable_agfem": true,
                    "enable_sbm": true,
                    "refine_hotspots": 1
                }),
            )
            .unwrap();
        assert_eq!(
            solve_v2["confidence"]["estimated_uncertainty"]["method"],
            "v2_local_patch_refinement_h_over_2"
        );
        let vm_v2_mpa = solve_v2["estimates"]["peak_von_mises_pa"].as_f64().unwrap() * 1e-6;
        assert!(
            vm_v2_mpa > 200.0 && vm_v2_mpa < 360.0,
            "vm_v2_mpa={vm_v2_mpa:.1}"
        );

        // 5. Probe tip point + top hotspots via MCP
        let probe = mcp
            .call_tool(
                "blocks_probe",
                json!({
                    "study_id": study_id,
                    "points_m": [[0.098, 0.005, 0.005]],
                    "regions": ["root_mount"],
                    "top_k_hotspots": 3
                }),
            )
            .unwrap();
        assert!(!probe["hotspots"].as_array().unwrap().is_empty());

        // 6. Export a study bundle for inspection
        let out_dir = workspace.join("blocks_m3_mcp_study_bundle");
        let export = mcp
            .call_tool(
                "blocks_export_study_bundle",
                json!({
                    "study_id": study_id,
                    "out_dir": out_dir,
                    "design_name": "clay_cantilever_handoff",
                    "write_vti": true
                }),
            )
            .unwrap();
        let dm = validate_package(&out_dir).unwrap();
        assert_eq!(dm.format, 1);
        assert_eq!(export["face_signatures_count"], 2);
        assert!(export["mesh_controls_count"].as_u64().unwrap() >= 1);

        // Verify no boundary condition was lost and the mesh-size suggestions are present
        let est_raw = std::fs::read_to_string(out_dir.join("blocks_estimate.json")).unwrap();
        let est: Value = serde_json::from_str(&est_raw).unwrap();
        assert_eq!(est["study_spec"]["features"].as_array().unwrap().len(), 2);
        assert_eq!(est["mesh_controls"][0]["kind"], "ball");

        println!(
            "M3 MCP Clay->Blocks study bundle: disp={disp_mm:.3} mm (err {disp_err:.2}%), peak_vM={vm_mpa:.1} MPa, cold={t_cold_ms:.1} ms, warm={t_warm_ms:.1} ms, controls={}",
            export["mesh_controls_count"]
        );
        let _ = std::fs::remove_dir_all(&workspace);
    }

    fn unique_dir(tag: &str) -> PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static N: AtomicU64 = AtomicU64::new(0);
        let d = std::env::temp_dir().join(format!(
            "blocks_mcp_{tag}_{}_{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn box_args(name: &str) -> Value {
        json!({ "name": name, "source": { "kind": "box", "min_m": [0.0, 0.0, 0.0], "max_m": [0.1, 0.01, 0.01] } })
    }

    /// Load, configure and solve a small cantilever; returns the study id.
    fn solved_study(mcp: &mut McpServer) -> String {
        let model = mcp
            .call_tool("blocks_load_geometry", box_args("beam"))
            .unwrap();
        let cfg = mcp
            .call_tool(
                "blocks_configure_study",
                json!({
                    "model_id": model["model_id"],
                    "name": "s",
                    "physics": "solid_mechanics",
                    "solid_material": "structural_steel",
                    "features": [
                        { "id": "fix", "type": "fixed", "targets": ["x_min"], "values": {} },
                        { "id": "load", "type": "force", "targets": ["x_max"], "values": { "y": -500.0 } }
                    ],
                    "settings": { "voxel_size_m": 0.0025 }
                }),
            )
            .unwrap();
        let study_id = cfg["study_id"].as_str().unwrap().to_string();
        mcp.call_tool("blocks_solve", json!({ "study_id": study_id }))
            .unwrap();
        study_id
    }

    #[test]
    fn path_parameters_are_contained_in_every_tool() {
        let base = unique_dir("contain");
        let ws = base.join("ws");
        std::fs::create_dir_all(ws.join("pkg")).unwrap();
        std::fs::write(base.join("outside.stl"), "solid t\nendsolid t\n").unwrap();
        std::fs::create_dir_all(base.join("outside_pkg")).unwrap();

        let mut mcp = McpServer::local(256 * 1024 * 1024)
            .with_workspace_roots(WorkspaceRoots::new([&ws]).unwrap());
        let study_id = solved_study(&mut mcp);

        let evil_files = [
            base.join("outside.stl").display().to_string(),
            "/etc/passwd".to_string(),
            ws.join("../outside.stl").display().to_string(),
            ws.join("pkg/../../outside.stl").display().to_string(),
            "../outside.stl".to_string(),
            "relative.stl".to_string(),
        ];
        let evil_dirs = [
            base.join("outside_pkg").display().to_string(),
            "/tmp".to_string(),
            ws.join("..").display().to_string(),
            ws.join("pkg/../../outside_pkg").display().to_string(),
            "relative_dir".to_string(),
        ];
        let mut cases: Vec<(&str, Value)> = Vec::new();
        for p in &evil_files {
            cases.push((
                "blocks_load_geometry",
                json!({ "name": "x", "source": { "kind": "stl_file", "path": p } }),
            ));
            cases.push((
                "blocks_load_geometry",
                json!({ "name": "x", "source": { "kind": "three_mf_file", "path": p } }),
            ));
        }
        for d in &evil_dirs {
            cases.push((
                "blocks_load_geometry",
                json!({ "name": "x", "source": { "kind": "design_package", "dir": d } }),
            ));
            cases.push((
                "blocks_export_study_bundle",
                json!({ "study_id": study_id, "out_dir": d }),
            ));
            cases.push((
                "blocks_export_study_bundle",
                json!({ "study_id": study_id, "out_dir": d, "overwrite": true }),
            ));
        }
        for (tool, args) in cases {
            let err = mcp.call_tool(tool, args.clone()).unwrap_err();
            assert_eq!(err.error_code, "path_not_allowed", "{tool} {args}: {err}");
        }
        assert_eq!(
            std::fs::read_dir(base.join("outside_pkg")).unwrap().count(),
            0
        );

        // The refusal reaches the agent as a tool error result, not a protocol error.
        let line = json!({
            "jsonrpc": "2.0", "id": 9, "method": "tools/call",
            "params": { "name": "blocks_export_study_bundle", "arguments": { "study_id": study_id, "out_dir": "/tmp/blocks_mcp_escape" } }
        })
        .to_string();
        let resp = mcp.handle_json_line(&line).unwrap();
        assert_eq!(resp["result"]["isError"], true);
        assert_eq!(
            resp["result"]["structuredContent"]["error_code"],
            "path_not_allowed"
        );
        assert!(!Path::new("/tmp/blocks_mcp_escape").exists());

        // Inside the root: export works, refuses a non-empty directory, honours overwrite.
        let out = ws.join("out");
        mcp.call_tool(
            "blocks_export_study_bundle",
            json!({ "study_id": study_id, "out_dir": out }),
        )
        .unwrap();
        blocks_puzzle::validate_package(&out).unwrap();
        std::fs::write(out.join("notes.txt"), "keep me").unwrap();
        let err = mcp
            .call_tool(
                "blocks_export_study_bundle",
                json!({ "study_id": study_id, "out_dir": out }),
            )
            .unwrap_err();
        assert!(err.message.contains("non-empty directory"), "{err}");
        mcp.call_tool(
            "blocks_export_study_bundle",
            json!({ "study_id": study_id, "out_dir": out, "overwrite": true }),
        )
        .unwrap();
        assert_eq!(
            std::fs::read_to_string(out.join("notes.txt")).unwrap(),
            "keep me"
        );

        // A server with no roots (the library default) refuses every path, but not primitives.
        let mut bare = McpServer::local(64 * 1024 * 1024);
        let err = bare
            .call_tool(
                "blocks_load_geometry",
                json!({ "name": "x", "source": { "kind": "stl_file", "path": ws.join("a.stl") } }),
            )
            .unwrap_err();
        assert_eq!(err.error_code, "path_not_allowed");
        assert!(
            err.message.contains("no workspace root is configured"),
            "{err}"
        );
        bare.call_tool("blocks_load_geometry", box_args("ok"))
            .unwrap();
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn relative_paths_resolve_against_the_configured_base_only() {
        let ws = unique_dir("relative");
        let roots = WorkspaceRoots::new([&ws])
            .unwrap()
            .with_relative_base(&ws)
            .unwrap();
        let mut mcp = McpServer::local(256 * 1024 * 1024).with_workspace_roots(roots);
        let study_id = solved_study(&mut mcp);
        let out = mcp
            .call_tool(
                "blocks_export_study_bundle",
                json!({ "study_id": study_id, "out_dir": "exports/pkg" }),
            )
            .unwrap();
        assert!(ws.join("exports/pkg/design.json").exists());
        assert!(
            out["package_dir"]
                .as_str()
                .unwrap()
                .ends_with("exports/pkg")
        );
        let err = mcp
            .call_tool(
                "blocks_export_study_bundle",
                json!({ "study_id": study_id, "out_dir": "../escape" }),
            )
            .unwrap_err();
        assert_eq!(err.error_code, "path_not_allowed");
        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn tool_schemas_are_typed_and_match_the_engine_types() {
        let defs = tool_definitions();
        assert_eq!(defs.len(), TOOL_NAMES.len());
        for (d, name) in defs.iter().zip(TOOL_NAMES) {
            assert_eq!(d["name"], *name);
        }
        let def = |name: &str| -> &Value {
            defs.iter()
                .find(|d| d["name"] == name)
                .unwrap_or_else(|| panic!("no tool named {name}"))
        };

        // source: one typed variant per GeometrySourceSpec kind, and a minimal instance built
        // from each variant's required list really deserialises into the engine type.
        let variants = def("blocks_load_geometry")["inputSchema"]["properties"]["source"]["oneOf"]
            .as_array()
            .unwrap();
        let kinds: Vec<&str> = variants
            .iter()
            .map(|v| v["properties"]["kind"]["const"].as_str().unwrap())
            .collect();
        assert_eq!(
            kinds,
            [
                "rhai",
                "stl_file",
                "three_mf_file",
                "design_package",
                "sprint_mesh",
                "box",
                "sphere",
                "cylinder"
            ]
        );
        let example = |key: &str| -> Value {
            match key {
                "script" => json!("x"),
                "path" | "dir" => json!("/ws/file"),
                "bounds_min_m" | "bounds_max_m" | "min_m" | "max_m" | "center_m" => {
                    json!([0.0, 0.0, 0.0])
                }
                "radius_m" | "half_height_m" => json!(1.0),
                "payload" => {
                    json!({ "vertices": [], "indices": [], "face_pick_ids": [], "face_id_to_entity_ref": {} })
                }
                other => panic!("schema requires a key the test does not know: {other}"),
            }
        };
        for v in variants {
            let kind = v["properties"]["kind"]["const"].as_str().unwrap();
            let mut inst = serde_json::Map::new();
            inst.insert("kind".into(), json!(kind));
            for req in v["required"].as_array().unwrap() {
                let key = req.as_str().unwrap();
                assert!(
                    v["properties"].get(key).is_some(),
                    "{kind}: required '{key}' has no schema"
                );
                if key != "kind" {
                    assert!(
                        v["properties"][key].get("type").is_some(),
                        "{kind}.{key} is untyped"
                    );
                    inst.insert(key.into(), example(key));
                }
            }
            serde_json::from_value::<blocks_engine::GeometrySourceSpec>(Value::Object(
                inst.clone(),
            ))
            .unwrap_or_else(|e| panic!("schema-minimal '{kind}' does not deserialise: {e}"));
            // Dropping any required key must make the engine type reject it too.
            for req in v["required"].as_array().unwrap() {
                let key = req.as_str().unwrap();
                if key == "kind" {
                    continue;
                }
                let mut missing = inst.clone();
                missing.remove(key);
                assert!(
                    serde_json::from_value::<blocks_engine::GeometrySourceSpec>(Value::Object(
                        missing
                    ))
                    .is_err(),
                    "{kind}: '{key}' is marked required but the engine accepts its absence"
                );
            }
        }

        // features: typed items whose enum is exactly the set of FeatureType names.
        let cfg = &def("blocks_configure_study")["inputSchema"]["properties"];
        let feat = &cfg["features"]["items"];
        assert_eq!(feat["required"], json!(["id", "type"]));
        let types = feat["properties"]["type"]["enum"].as_array().unwrap();
        assert_eq!(types.len(), 20);
        for t in types {
            let f: Feature = serde_json::from_value(json!({ "id": "f", "type": t })).unwrap();
            assert_eq!(serde_json::to_value(f.feature_type).unwrap(), *t);
        }
        assert!(
            serde_json::from_value::<Feature>(json!({ "id": "f", "type": "not_a_feature" }))
                .is_err()
        );
        assert_eq!(
            feat["properties"]["values"]["additionalProperties"]["type"],
            "number"
        );

        // settings: exactly the keys of SolverSettings, each typed.
        let settings = cfg["settings"]["properties"].as_object().unwrap();
        let actual = serde_json::to_value(SolverSettings::default()).unwrap();
        let mut schema_keys: Vec<&String> = settings.keys().collect();
        let mut actual_keys: Vec<&String> = actual.as_object().unwrap().keys().collect();
        schema_keys.sort();
        actual_keys.sort();
        assert_eq!(schema_keys, actual_keys);
        for (k, v) in settings {
            assert!(v.get("type").is_some(), "settings.{k} is untyped");
        }
        for b in settings["backend"]["enum"].as_array().unwrap() {
            serde_json::from_value::<SolverSettings>(json!({ "backend": b })).unwrap();
        }

        // materials: every preset in the schema resolves.
        let presets = cfg["solid_material"]["oneOf"][0]["enum"]
            .as_array()
            .unwrap();
        assert_eq!(presets.len(), MATERIAL_PRESETS.len());
        for p in presets {
            resolve_material_arg(p).unwrap();
        }

        // The export tool describes an inspection folder, not a hand-off to Puzzle.
        let export_desc = def("blocks_export_study_bundle")["description"]
            .as_str()
            .unwrap();
        assert!(
            export_desc.contains("No solver imports this folder"),
            "{export_desc}"
        );
        assert!(export_desc.contains("voxel_proxy"), "{export_desc}");
        assert!(!export_desc.contains("ready for Puzzle"));
        assert!(!export_desc.contains("ADR 0101"));
        assert!(
            def("blocks_export_study_bundle")["inputSchema"]["properties"]
                .get("overwrite")
                .is_some()
        );
    }

    #[test]
    fn protocol_errors_use_distinct_codes_and_unknown_arguments_are_rejected() {
        let mut mcp = McpServer::local(64 * 1024 * 1024);
        let call = |mcp: &mut McpServer, v: Value| mcp.handle_json_line(&v.to_string()).unwrap();
        assert_eq!(
            mcp.handle_json_line("{nope").unwrap()["error"]["code"],
            -32700
        );
        let r = call(
            &mut mcp,
            json!({ "jsonrpc": "2.0", "id": 1, "method": "no/such" }),
        );
        assert_eq!(r["error"]["code"], -32601);
        let r = call(
            &mut mcp,
            json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": { "name": "blocks_nope", "arguments": {} } }),
        );
        assert_eq!(r["error"]["code"], -32602);
        let r = call(
            &mut mcp,
            json!({ "jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {} }),
        );
        assert_eq!(r["error"]["code"], -32602);
        // Notifications get no reply.
        assert!(
            mcp.handle_json_line(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#)
                .is_none()
        );
        // Unknown tool arguments are an error, not silently dropped.
        let err = mcp
            .call_tool(
                "blocks_solve",
                json!({ "study_id": "s", "voxel_size_mm": 2.5 }),
            )
            .unwrap_err();
        assert_eq!(err.error_code, "invalid_params");
        assert!(err.message.contains("voxel_size_mm"), "{err}");
        // Engine errors keep their own code.
        let err = mcp
            .call_tool("blocks_solve", json!({ "study_id": "study_404" }))
            .unwrap_err();
        assert_eq!(err.error_code, "not_found");
    }

    #[test]
    fn remote_mode_reconnects_after_the_daemon_goes_away() {
        use blocksd::{DaemonState, IpcConfig, IpcServerHandle, StateConfig};
        use std::sync::Arc;

        blocksd::log::set_enabled(false);
        let sock = std::env::temp_dir().join(format!("bm_{}.sock", std::process::id()));
        let _ = std::fs::remove_file(&sock);
        let start = || {
            let st = DaemonState::new(
                || Session::new_cpu_only(256 * 1024 * 1024),
                StateConfig::default(),
            )
            .unwrap();
            let srv = IpcServerHandle::spawn(&sock, Arc::clone(&st), IpcConfig::default()).unwrap();
            (st, srv)
        };

        let (st1, srv1) = start();
        let mut mcp = McpServer::remote_socket(&sock).unwrap();
        let model = mcp
            .call_tool("blocks_load_geometry", box_args("first"))
            .unwrap();
        let old_model = model["model_id"].as_str().unwrap().to_string();

        // The daemon goes away (as after its idle timeout).
        drop(srv1);
        st1.shutdown();
        drop(st1);
        let err = mcp
            .call_tool("blocks_load_geometry", box_args("down"))
            .unwrap_err();
        assert_eq!(err.error_code, "daemon_unavailable", "{err}");
        // Still down: still a clear error, not a panic or a hang.
        let err = mcp
            .call_tool("blocks_load_geometry", box_args("down2"))
            .unwrap_err();
        assert_eq!(err.error_code, "daemon_unavailable");

        // A new daemon appears on the same socket: the very next call works without restarting
        // the MCP server.
        let (st2, srv2) = start();
        let model2 = mcp
            .call_tool("blocks_load_geometry", box_args("second"))
            .unwrap();
        assert!(model2["model_id"].is_string());

        // Whatever id the new daemon issued (it may or may not repeat the old string), the
        // freshly issued one is valid...
        let new_model = model2["model_id"].as_str().unwrap().to_string();
        let cfg2 = mcp
            .call_tool(
                "blocks_configure_study",
                json!({ "model_id": new_model, "name": "s", "physics": "solid_mechanics", "solid_material": "copper" }),
            )
            .unwrap();
        let stale_study = cfg2["study_id"].as_str().unwrap().to_string();

        // The daemon's own error codes survive the hop (not flattened to solver_failure).
        let err = mcp
            .call_tool(
                "blocks_export_study_bundle",
                json!({ "study_id": "s", "out_dir": "/tmp/x" }),
            )
            .unwrap_err();
        assert_eq!(err.error_code, "path_not_allowed");

        // A daemon restart while the connection is idle is survived transparently: the first
        // call after it reconnects and succeeds.
        drop(srv2);
        st2.shutdown();
        drop(st2);
        let (st3, srv3) = start();
        // ...but an id issued by the daemon that is now gone must not be silently resolved
        // against the new daemon (which has no such study, or worse, a different one).
        let err = mcp
            .call_tool("blocks_solve", json!({ "study_id": stale_study }))
            .unwrap_err();
        assert_eq!(err.error_code, "not_found");
        assert!(err.message.contains("restarted or reconnected"), "{err}");
        for stale_model in [&old_model, &new_model] {
            let err = mcp
                .call_tool(
                    "blocks_configure_study",
                    json!({ "model_id": stale_model, "name": "s", "physics": "solid_mechanics", "solid_material": "copper" }),
                )
                .unwrap_err();
            assert_eq!(err.error_code, "not_found", "{err}");
        }
        // Loading again issues a usable id, and a solve through the job path works end to end.
        let m3 = mcp
            .call_tool("blocks_load_geometry", box_args("third"))
            .unwrap();
        let study = mcp
            .call_tool(
                "blocks_configure_study",
                json!({
                    "model_id": m3["model_id"], "name": "s", "physics": "solid_mechanics",
                    "solid_material": "copper",
                    "features": [
                        { "id": "fix", "type": "fixed", "targets": ["x_min"], "values": {} },
                        { "id": "load", "type": "force", "targets": ["x_max"], "values": { "y": -5.0 } }
                    ],
                    "settings": { "voxel_size_m": 0.0025 }
                }),
            )
            .unwrap();
        let study_id = study["study_id"].as_str().unwrap().to_string();
        let mut notes = Vec::new();
        let mut mcp = mcp.with_progress_interval(Duration::ZERO);
        let line = json!({
            "jsonrpc": "2.0", "id": 41, "method": "tools/call",
            "params": { "name": "blocks_solve", "arguments": { "study_id": study_id }, "_meta": { "progressToken": "tok-r" } }
        })
        .to_string();
        let resp = mcp
            .handle_json_line_with(&line, &mut |v| notes.push(v))
            .unwrap();
        assert_eq!(resp["result"]["isError"], false, "{resp}");
        assert_eq!(resp["result"]["structuredContent"]["study_id"], study_id);
        // The daemon's capability table, drop and cancel are reachable through the same hop.
        let caps = mcp.call_tool("blocks_capabilities", json!({})).unwrap();
        assert_eq!(caps["sprint_manifest"]["schema_version"], "0.2");
        let dropped = mcp
            .call_tool("blocks_drop_study", json!({ "study_id": study_id }))
            .unwrap();
        assert_eq!(dropped["dropped"], true);
        let err = mcp
            .call_tool("blocks_cancel", json!({ "job_id": "job_does_not_exist" }))
            .unwrap_err();
        assert_eq!(err.error_code, "not_found", "{err}");
        // A solve cancelled before it starts is cancelled in the daemon too, with no response.
        let study2 = mcp
            .call_tool(
                "blocks_configure_study",
                json!({ "model_id": m3["model_id"], "name": "s2", "physics": "solid_mechanics", "solid_material": "copper",
                    "features": [
                        { "id": "fix", "type": "fixed", "targets": ["x_min"], "values": {} },
                        { "id": "load", "type": "force", "targets": ["x_max"], "values": { "y": -5.0 } }
                    ] }),
            )
            .unwrap();
        assert!(
            mcp.handle_json_line(
                r#"{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":42}}"#
            )
            .is_none()
        );
        let line = json!({
            "jsonrpc": "2.0", "id": 42, "method": "tools/call",
            "params": { "name": "blocks_solve", "arguments": { "study_id": study2["study_id"] } }
        })
        .to_string();
        assert!(mcp.handle_json_line(&line).is_none());
        let err = mcp
            .call_tool("blocks_probe", json!({ "study_id": study2["study_id"] }))
            .unwrap_err();
        assert_eq!(err.error_code, "not_solved", "{err}");
        drop(srv3);
        st3.shutdown();
    }

    const BEAM_FEATURES: &str = r#"[
        { "id": "fix", "type": "fixed", "targets": ["x_min"], "values": {} },
        { "id": "load", "type": "force", "targets": ["x_max"], "values": { "y": -500.0 } }
    ]"#;

    fn configured_study(mcp: &mut McpServer, settings: Value) -> String {
        let model = mcp
            .call_tool("blocks_load_geometry", box_args("beam"))
            .unwrap();
        let features: Value = serde_json::from_str(BEAM_FEATURES).unwrap();
        mcp.call_tool(
            "blocks_configure_study",
            json!({
                "model_id": model["model_id"], "name": "s", "physics": "solid_mechanics",
                "solid_material": "structural_steel", "features": features, "settings": settings
            }),
        )
        .unwrap()["study_id"]
            .as_str()
            .unwrap()
            .to_string()
    }

    #[test]
    fn tool_list_is_renamed_extended_and_states_units_from_the_capability_table() {
        let defs = tool_definitions();
        let names: Vec<&str> = defs.iter().map(|d| d["name"].as_str().unwrap()).collect();
        for expected in [
            "blocks_capabilities",
            "blocks_cancel",
            "blocks_drop_study",
            "blocks_export_study_bundle",
        ] {
            assert!(
                names.contains(&expected),
                "{expected} missing from {names:?}"
            );
        }
        assert!(!names.contains(&"blocks_export_puzzle"));
        let all = serde_json::to_string(&defs).unwrap();
        assert!(
            !all.contains("mesh-refinement hints"),
            "old Puzzle wording is back"
        );
        assert!(!all.contains("Puzzle ADR"));

        // Every (key, unit) of the capability table appears in the configure description,
        // so the text cannot drift from the table it is generated from.
        let caps = serde_json::to_value(blocks_core::capabilities()).unwrap();
        let units = units_from_capabilities(&caps);
        assert!(!units.is_empty());
        let describe = defs
            .iter()
            .find(|d| d["name"] == "blocks_configure_study")
            .unwrap()["description"]
            .as_str()
            .unwrap();
        assert!(describe.contains(&units), "{describe}");
        fn pairs(v: &Value, out: &mut Vec<String>) {
            match v {
                Value::Array(a) => a.iter().for_each(|x| pairs(x, out)),
                Value::Object(o) => {
                    if let (Some(k), Some(u)) = (
                        o.get("key").and_then(Value::as_str),
                        o.get("unit").and_then(Value::as_str),
                    ) {
                        out.push(format!("{k} [{u}]"));
                    }
                    o.values().for_each(|x| pairs(x, out));
                }
                _ => {}
            }
        }
        let mut expected = Vec::new();
        pairs(&caps, &mut expected);
        assert!(
            expected.len() > 10,
            "capability table looks empty: {expected:?}"
        );
        for p in &expected {
            assert!(
                units.contains(p),
                "'{p}' missing from the unit summary: {units}"
            );
        }

        // An unknown tool name is still a protocol error, and the old name is unknown.
        let mut mcp = McpServer::local(64 * 1024 * 1024);
        let resp = mcp
            .handle_json_line(
                r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"blocks_export_puzzle","arguments":{}}}"#,
            )
            .unwrap();
        assert_eq!(resp["error"]["code"], -32602);
    }

    #[test]
    fn capabilities_drop_study_and_idle_cancel_tools() {
        let mut mcp = McpServer::local(256 * 1024 * 1024);
        let caps = mcp.call_tool("blocks_capabilities", json!({})).unwrap();
        assert_eq!(caps["schema_version"], "1");
        assert_eq!(caps["sprint_manifest"]["schema_version"], "0.2");
        let err = mcp
            .call_tool("blocks_capabilities", json!({ "physics": "x" }))
            .unwrap_err();
        assert_eq!(err.error_code, "invalid_params");

        let study = solved_study(&mut mcp);
        mcp.call_tool(
            "blocks_probe",
            json!({ "study_id": study, "top_k_hotspots": 1 }),
        )
        .unwrap();
        let d = mcp
            .call_tool("blocks_drop_study", json!({ "study_id": study }))
            .unwrap();
        assert_eq!(d, json!({ "dropped": true, "study_id": study }));
        for tool in ["blocks_probe", "blocks_solve", "blocks_drop_study"] {
            let err = mcp
                .call_tool(tool, json!({ "study_id": study }))
                .unwrap_err();
            assert_eq!(err.error_code, "not_found", "{tool}: {err}");
        }

        // Nothing is running: blocks_cancel says so instead of pretending.
        let c = mcp.call_tool("blocks_cancel", json!({})).unwrap();
        assert_eq!(c["cancel_requested"], false);
        assert!(c["in_flight_tool"].is_null());
        // A daemon job id means nothing to an in-process engine.
        let err = mcp
            .call_tool("blocks_cancel", json!({ "job_id": "job_1" }))
            .unwrap_err();
        assert_eq!(err.error_code, "invalid_params");
        let err = mcp
            .call_tool("blocks_cancel", json!({ "bogus": 1 }))
            .unwrap_err();
        assert_eq!(err.error_code, "invalid_params");
    }

    #[test]
    fn solve_reports_progress_only_when_a_token_was_given() {
        let mut mcp = McpServer::local(256 * 1024 * 1024).with_progress_interval(Duration::ZERO);
        let study = configured_study(&mut mcp, json!({ "voxel_size_m": 0.0025 }));
        let call = |meta: Value| {
            let mut params = json!({ "name": "blocks_solve", "arguments": { "study_id": study } });
            if !meta.is_null() {
                params["_meta"] = meta;
            }
            json!({ "jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": params })
                .to_string()
        };
        let mut notes: Vec<Value> = Vec::new();
        let resp = mcp
            .handle_json_line_with(&call(json!({ "progressToken": "tok-1" })), &mut |v| {
                notes.push(v)
            })
            .unwrap();
        assert_eq!(resp["result"]["isError"], false, "{resp}");
        assert!(
            !notes.is_empty(),
            "expected at least one progress notification"
        );
        let mut last = 0u64;
        for n in &notes {
            assert_eq!(n["method"], "notifications/progress");
            assert!(n.get("id").is_none());
            assert_eq!(n["params"]["progressToken"], "tok-1");
            let p = n["params"]["progress"].as_u64().unwrap();
            assert!(p >= last, "progress must not decrease");
            last = p;
            assert!(n["params"]["message"].as_str().unwrap().contains("elapsed"));
            // No percentage is invented: the engine reports none, so there is no total.
            assert!(n["params"].get("total").is_none());
        }

        let mut silent: Vec<Value> = Vec::new();
        mcp.handle_json_line_with(&call(Value::Null), &mut |v| silent.push(v))
            .unwrap();
        assert!(silent.is_empty(), "no token, no progress: {silent:?}");
    }

    #[test]
    fn a_solve_cancelled_by_notification_before_it_starts_gets_no_response() {
        let mut mcp = McpServer::local(256 * 1024 * 1024);
        let study = configured_study(&mut mcp, json!({ "voxel_size_m": 0.0025 }));
        assert!(
            mcp.handle_json_line(
                r#"{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":"req-9","reason":"user"}}"#
            )
            .is_none()
        );
        let line = json!({
            "jsonrpc": "2.0", "id": "req-9", "method": "tools/call",
            "params": { "name": "blocks_solve", "arguments": { "study_id": study } }
        })
        .to_string();
        assert!(
            mcp.handle_json_line(&line).is_none(),
            "a cancelled request gets no response"
        );
        // Nothing was solved, and the cancellation was consumed: the next solve runs.
        let err = mcp
            .call_tool("blocks_probe", json!({ "study_id": study }))
            .unwrap_err();
        assert_eq!(err.error_code, "not_solved", "{err}");
        let line2 = line.replace("req-9", "req-10");
        let resp = mcp.handle_json_line(&line2).unwrap();
        assert_eq!(resp["result"]["isError"], false, "{resp}");
        // A cancellation that names some other request does not touch this one.
        mcp.handle_json_line(
            r#"{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":"other"}}"#,
        );
        let resp = mcp
            .handle_json_line(&line2.replace("req-10", "req-11"))
            .unwrap();
        assert_eq!(resp["result"]["isError"], false, "{resp}");
    }

    /// A blocking line source fed from a channel, standing in for an agent's stdin.
    struct ChannelReader(std::sync::mpsc::Receiver<Vec<u8>>, Vec<u8>);
    impl std::io::Read for ChannelReader {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            if self.1.is_empty() {
                match self.0.recv() {
                    Ok(bytes) => self.1 = bytes,
                    Err(_) => return Ok(0),
                }
            }
            let n = buf.len().min(self.1.len());
            buf[..n].copy_from_slice(&self.1[..n]);
            self.1.drain(..n);
            Ok(n)
        }
    }
    #[derive(Clone, Default)]
    struct SharedOut(Arc<Mutex<Vec<u8>>>);
    impl Write for SharedOut {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    impl SharedOut {
        fn messages(&self) -> Vec<Value> {
            String::from_utf8_lossy(&self.0.lock().unwrap())
                .lines()
                .filter_map(|l| serde_json::from_str(l).ok())
                .collect()
        }
        fn wait_for(&self, what: &str, f: impl Fn(&Value) -> bool) -> Value {
            let deadline = Instant::now() + Duration::from_secs(120);
            loop {
                if let Some(m) = self.messages().into_iter().find(|m| f(m)) {
                    return m;
                }
                assert!(Instant::now() < deadline, "timed out waiting for {what}");
                std::thread::sleep(Duration::from_millis(5));
            }
        }
    }

    /// A solve that cannot finish quickly: fine voxels, a tolerance it will never reach.
    fn long_study(mcp: &mut McpServer) -> String {
        configured_study(
            mcp,
            json!({ "voxel_size_m": 0.0005, "relative_tolerance": 1e-14, "max_iterations": 100000 }),
        )
    }

    fn run_over_stdio(
        mcp: McpServer,
    ) -> (
        std::sync::mpsc::Sender<Vec<u8>>,
        SharedOut,
        std::thread::JoinHandle<std::io::Result<()>>,
    ) {
        let (tx, rx) = std::sync::mpsc::channel::<Vec<u8>>();
        let out = SharedOut::default();
        let out2 = out.clone();
        let server = std::thread::spawn(move || {
            let mut mcp = mcp;
            mcp.run_stdio(std::io::BufReader::new(ChannelReader(rx, Vec::new())), out2)
        });
        (tx, out, server)
    }

    fn send(tx: &std::sync::mpsc::Sender<Vec<u8>>, v: Value) {
        tx.send(format!("{v}\n").into_bytes()).unwrap();
    }

    #[test]
    fn a_running_solve_is_stopped_by_the_blocks_cancel_tool() {
        let mut mcp =
            McpServer::local(1024 * 1024 * 1024).with_progress_interval(Duration::from_millis(1));
        let study = long_study(&mut mcp);
        let (tx, out, server) = run_over_stdio(mcp);
        send(
            &tx,
            json!({
                "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": { "name": "blocks_solve", "arguments": { "study_id": study }, "_meta": { "progressToken": 77 } }
            }),
        );
        // Progress proves the solve is running and that output flows while it does.
        out.wait_for("a progress notification", |m| {
            m["method"] == "notifications/progress" && m["params"]["progressToken"] == 77
        });
        send(
            &tx,
            json!({
                "jsonrpc": "2.0", "id": 2, "method": "tools/call",
                "params": { "name": "blocks_cancel", "arguments": {} }
            }),
        );
        let cancel = out.wait_for("the blocks_cancel response", |m| m["id"] == 2);
        assert_eq!(
            cancel["result"]["structuredContent"]["cancel_requested"], true,
            "{cancel}"
        );
        assert_eq!(
            cancel["result"]["structuredContent"]["in_flight_tool"],
            "blocks_solve"
        );
        let solve = out.wait_for("the cancelled solve response", |m| m["id"] == 1);
        assert_eq!(solve["result"]["isError"], true, "{solve}");
        assert_eq!(
            solve["result"]["structuredContent"]["error_code"],
            "cancelled"
        );
        // The server is still serving, and nothing was cached for the cancelled solve.
        send(
            &tx,
            json!({
                "jsonrpc": "2.0", "id": 3, "method": "tools/call",
                "params": { "name": "blocks_probe", "arguments": { "study_id": study } }
            }),
        );
        let probe = out.wait_for("the probe response", |m| m["id"] == 3);
        assert_eq!(
            probe["result"]["structuredContent"]["error_code"], "not_solved",
            "{probe}"
        );
        drop(tx);
        server.join().unwrap().unwrap();
    }

    #[test]
    fn a_running_solve_is_stopped_by_a_cancelled_notification_without_a_response() {
        let mut mcp =
            McpServer::local(1024 * 1024 * 1024).with_progress_interval(Duration::from_millis(1));
        let study = long_study(&mut mcp);
        let (tx, out, server) = run_over_stdio(mcp);
        send(
            &tx,
            json!({
                "jsonrpc": "2.0", "id": "solve-1", "method": "tools/call",
                "params": { "name": "blocks_solve", "arguments": { "study_id": study }, "_meta": { "progressToken": "p" } }
            }),
        );
        out.wait_for("a progress notification", |m| {
            m["method"] == "notifications/progress"
        });
        send(
            &tx,
            json!({
                "jsonrpc": "2.0", "method": "notifications/cancelled",
                "params": { "requestId": "solve-1", "reason": "user pressed stop" }
            }),
        );
        // The next request is answered only after the cancelled solve has unwound.
        send(
            &tx,
            json!({ "jsonrpc": "2.0", "id": "ping-1", "method": "ping" }),
        );
        out.wait_for("the ping response", |m| m["id"] == "ping-1");
        drop(tx);
        server.join().unwrap().unwrap();
        assert!(
            out.messages().iter().all(|m| m["id"] != "solve-1"),
            "a request cancelled by notification must get no response"
        );
    }

    fn conforms(schema: &Value, value: &Value) -> std::result::Result<(), String> {
        blocks_puzzle::schema::check_instance(schema, schema, value, "")
    }

    #[test]
    fn every_tool_declares_typed_schemas_and_real_results_conform_to_them() {
        let defs = tool_definitions();
        assert_eq!(defs.len(), TOOL_NAMES.len());
        let def = |name: &str| -> &Value { defs.iter().find(|d| d["name"] == name).unwrap() };
        for (d, name) in defs.iter().zip(TOOL_NAMES) {
            assert_eq!(d["name"], *name, "tools are advertised in TOOL_NAMES order");
            for key in ["inputSchema", "outputSchema"] {
                assert_eq!(
                    d[key]["type"], "object",
                    "{name}.{key} is not an object schema"
                );
                // A tool without arguments has a closed, empty object schema.
                assert!(
                    d[key]["properties"].is_object() || d[key]["additionalProperties"] == false,
                    "{name}.{key} has no properties"
                );
            }
            // No property anywhere in the output schema is left without a description of its
            // shape at the top level.
            for (k, v) in d["outputSchema"]["properties"].as_object().unwrap() {
                assert!(
                    v.get("type").is_some() || v.get("$ref").is_some() || v.get("anyOf").is_some(),
                    "{name}.outputSchema.{k} is untyped: {v}"
                );
            }
        }
        // Generated input schemas are closed and carry exactly the argument struct's members.
        let solve = &def("blocks_solve")["inputSchema"];
        assert_eq!(solve["additionalProperties"], false);
        assert_eq!(solve["required"], json!(["study_id"]));
        let mut keys: Vec<&String> = solve["properties"].as_object().unwrap().keys().collect();
        keys.sort();
        let options = serde_json::to_value(SolveOptions::default()).unwrap();
        let mut expected: Vec<String> = options.as_object().unwrap().keys().cloned().collect();
        expected.push("study_id".into());
        expected.sort();
        assert_eq!(
            keys.iter().map(|k| k.as_str()).collect::<Vec<_>>(),
            expected,
            "blocks_solve arguments must be study_id plus every SolveOptions member"
        );
        assert_eq!(
            def("blocks_export_results")["inputSchema"]["required"],
            json!(["study_id", "out_dir"])
        );
        // The tools that return a daemon wire type declare the published schema itself.
        let published = |file: &str| -> Value {
            let mut s = blocksd::schema::published_schemas()
                .into_iter()
                .find(|(f, _)| *f == file)
                .unwrap()
                .1;
            for k in ["$schema", "$id", "title", "x-blocks-api-version"] {
                s.as_object_mut().unwrap().remove(k);
            }
            s
        };
        assert_eq!(
            def("blocks_list_fields")["outputSchema"],
            published("study-fields.schema.json")
        );
        assert_eq!(
            def("blocks_export_results")["outputSchema"],
            published("exported-results.schema.json")
        );

        // Real results of every tool conform to the schema the tool declares.
        let ws = unique_dir("schemas");
        let mut mcp = McpServer::local(256 * 1024 * 1024)
            .with_workspace_roots(WorkspaceRoots::new([&ws]).unwrap());
        let check = |name: &str, out: &Value| {
            conforms(&def(name)["outputSchema"], out).unwrap_or_else(|e| {
                panic!("{name} result does not match its outputSchema: {e}\n{out}")
            });
        };
        check(
            "blocks_capabilities",
            &mcp.call_tool("blocks_capabilities", json!({})).unwrap(),
        );
        let model = mcp
            .call_tool("blocks_load_geometry", box_args("beam"))
            .unwrap();
        check("blocks_load_geometry", &model);
        let features: Value = serde_json::from_str(BEAM_FEATURES).unwrap();
        let mut study_ids = Vec::new();
        for load in [1.0, 2.0] {
            let mut f = features.clone();
            f[1]["values"]["y"] = json!(-500.0 * load);
            let study = mcp
                .call_tool(
                    "blocks_configure_study",
                    json!({
                        "model_id": model["model_id"], "name": "s", "physics": "solid_mechanics",
                        "solid_material": "structural_steel", "features": f,
                        "settings": { "voxel_size_m": 0.0025 }
                    }),
                )
                .unwrap();
            check("blocks_configure_study", &study);
            let id = study["study_id"].as_str().unwrap().to_string();
            let solved = mcp
                .call_tool("blocks_solve", json!({ "study_id": id }))
                .unwrap();
            check("blocks_solve", &solved);
            study_ids.push(id);
        }
        let probe = mcp
            .call_tool(
                "blocks_probe",
                json!({ "study_id": study_ids[0], "points_m": [[0.05, 0.005, 0.005]], "top_k_hotspots": 2 }),
            )
            .unwrap();
        check("blocks_probe", &probe);
        let rows = probe["points"][0]["fields"].as_array().unwrap();
        assert!(
            rows.iter()
                .any(|r| r["name"] == "von_mises_pa" && r["unit"] == "Pa")
        );
        assert!(
            rows.iter()
                .any(|r| r["name"] == "displacement" && r["kind"] == "vector")
        );
        let listed = mcp
            .call_tool("blocks_list_fields", json!({ "study_id": study_ids[0] }))
            .unwrap();
        check("blocks_list_fields", &listed);
        check(
            "blocks_compare",
            &mcp.call_tool(
                "blocks_compare",
                json!({ "study_a": study_ids[0], "study_b": study_ids[1] }),
            )
            .unwrap(),
        );
        check(
            "blocks_export_study_bundle",
            &mcp.call_tool(
                "blocks_export_study_bundle",
                json!({ "study_id": study_ids[0], "out_dir": ws.join("bundle") }),
            )
            .unwrap(),
        );
        let exported = mcp
            .call_tool(
                "blocks_export_results",
                json!({ "study_id": study_ids[0], "out_dir": ws.join("results") }),
            )
            .unwrap();
        check("blocks_export_results", &exported);
        check(
            "blocks_cancel",
            &mcp.call_tool("blocks_cancel", json!({})).unwrap(),
        );
        check(
            "blocks_drop_study",
            &mcp.call_tool("blocks_drop_study", json!({ "study_id": study_ids[1] }))
                .unwrap(),
        );

        // The exported file reads back with the fields the listing named, units included.
        let vti =
            blocksd::fields::read_results_vti(&ws.join("results").join("results.vti")).unwrap();
        let listed_fields = listed["fields"].as_array().unwrap();
        assert_eq!(vti.arrays.len(), listed_fields.len());
        for (a, f) in vti.arrays.iter().zip(listed_fields) {
            assert_eq!(a.name, f["name"].as_str().unwrap());
            assert_eq!(a.unit, f["unit"].as_str().unwrap());
        }
        // The export is confined to the workspace and does not replace files silently.
        let outside = mcp
            .call_tool(
                "blocks_export_results",
                json!({ "study_id": study_ids[0], "out_dir": ws.join("../escape") }),
            )
            .unwrap_err();
        assert_eq!(outside.error_code, "path_not_allowed");
        let again = mcp
            .call_tool(
                "blocks_export_results",
                json!({ "study_id": study_ids[0], "out_dir": ws.join("results") }),
            )
            .unwrap_err();
        assert_eq!(again.error_code, "invalid_parameter");
        // A schema violation is detected by the checker used above (it is not vacuous).
        let mut broken = listed.clone();
        broken["fields"][0]["kind"] = json!("tensor");
        assert!(conforms(&def("blocks_list_fields")["outputSchema"], &broken).is_err());
        let _ = std::fs::remove_dir_all(&ws);
    }

    fn start_daemon(
        sock: &Path,
    ) -> (
        std::sync::Arc<blocksd::DaemonState>,
        blocksd::IpcServerHandle,
    ) {
        blocksd::log::set_enabled(false);
        let st = blocksd::DaemonState::new(
            || Session::new_cpu_only(512 * 1024 * 1024),
            blocksd::StateConfig::default(),
        )
        .unwrap();
        let srv = blocksd::IpcServerHandle::spawn(
            sock,
            std::sync::Arc::clone(&st),
            blocksd::IpcConfig::default(),
        )
        .unwrap();
        (st, srv)
    }

    #[test]
    fn remote_progress_passes_on_what_the_daemon_job_reported_and_nothing_more() {
        let sock = std::env::temp_dir().join(format!("bmp_{}.sock", std::process::id()));
        let _ = std::fs::remove_file(&sock);
        let (st, srv) = start_daemon(&sock);
        let mut mcp = McpServer::remote_socket(&sock)
            .unwrap()
            .with_progress_interval(Duration::ZERO);
        let study = configured_study(&mut mcp, json!({ "voxel_size_m": 0.001 }));
        let line = json!({
            "jsonrpc": "2.0", "id": 9, "method": "tools/call",
            "params": { "name": "blocks_solve", "arguments": { "study_id": study },
                        "_meta": { "progressToken": 77 } }
        })
        .to_string();
        let mut notes: Vec<Value> = Vec::new();
        let resp = mcp
            .handle_json_line_with(&line, &mut |v| notes.push(v))
            .unwrap();
        assert_eq!(resp["result"]["isError"], false, "{resp}");
        let with_progress: Vec<&Value> = notes
            .iter()
            .filter(|n| n["params"]["_meta"]["blocks_progress"].is_object())
            .collect();
        assert!(
            !with_progress.is_empty(),
            "no notification carried the daemon's progress: {notes:?}"
        );
        for n in &notes {
            assert_eq!(n["params"]["progressToken"], 77);
            assert!(n["params"].get("total").is_none(), "no total is invented");
        }
        for n in with_progress {
            let p = &n["params"]["_meta"]["blocks_progress"];
            let phase = p["phase"].as_str().unwrap();
            let message = n["params"]["message"].as_str().unwrap();
            assert!(message.contains(&format!("phase {phase}")), "{message}");
            for key in ["iteration", "max_iterations", "residual", "fraction"] {
                assert!(p.as_object().unwrap().contains_key(key), "{key} missing");
                // A value the solver did not report is null and is not put into words.
                if p[key].is_null() {
                    let word = match key {
                        "fraction" => "% done",
                        "residual" => "residual",
                        _ => "iteration",
                    };
                    if key != "max_iterations" {
                        assert!(!message.contains(word), "{key} is null but: {message}");
                    }
                } else {
                    assert!(p[key].is_number());
                }
            }
        }
        drop(srv);
        st.shutdown();
    }

    #[test]
    fn progress_words_use_only_reported_numbers() {
        assert_eq!(
            describe_progress(&json!({ "phase": "solving", "iteration": null,
                "max_iterations": null, "residual": null, "fraction": null })),
            "phase solving"
        );
        assert_eq!(
            describe_progress(
                &json!({ "phase": "pcg", "iteration": 12, "max_iterations": 40,
                "residual": 3.1e-4, "fraction": 0.3 })
            ),
            "phase pcg, iteration 12 of at most 40, residual 3.100e-4, 30% done"
        );
    }

    #[test]
    fn a_daemon_restart_during_a_solve_is_reported_as_such() {
        let sock = std::env::temp_dir().join(format!("bmr_{}.sock", std::process::id()));
        let _ = std::fs::remove_file(&sock);
        let (st1, srv1) = start_daemon(&sock);
        let mut mcp = McpServer::remote_socket(&sock).unwrap();
        let study = long_study(&mut mcp);

        // Restart the daemon once the solve job is running.
        let sock2 = sock.clone();
        let st_watch = std::sync::Arc::clone(&st1);
        let restarter = std::thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(60);
            while st_watch.jobs().load().1 == 0 {
                assert!(Instant::now() < deadline, "the solve job never started");
                std::thread::sleep(Duration::from_millis(5));
            }
            drop(st_watch);
            drop(srv1);
            st1.shutdown();
            drop(st1);
            start_daemon(&sock2)
        });
        let err = mcp
            .call_tool("blocks_solve", json!({ "study_id": study }))
            .unwrap_err();
        let (st2, srv2) = restarter.join().unwrap();
        assert_eq!(err.error_code, "daemon_restarted", "{err}");
        assert!(err.message.contains("solve was lost"), "{err}");
        assert!(err.message.contains("load the geometry"), "{err}");

        // The session is still usable: old ids are refused clearly, new work succeeds.
        let stale = mcp
            .call_tool("blocks_solve", json!({ "study_id": study }))
            .unwrap_err();
        assert_eq!(stale.error_code, "not_found", "{stale}");
        assert!(stale.message.contains("restarted"), "{stale}");
        let fresh = solved_study(&mut mcp);
        let listed = mcp
            .call_tool("blocks_list_fields", json!({ "study_id": fresh }))
            .unwrap();
        assert!(!listed["fields"].as_array().unwrap().is_empty());
        drop(srv2);
        st2.shutdown();
    }
}
