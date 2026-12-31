//! Local HTTP/1.1 JSON + binary field server (Sprint's `sprint_verify(mode="blocks")`, field
//! overlays, and the asynchronous job API).
//!
//! # Defences
//! - **Bearer token.** Every route except `GET /v1/live` requires
//!   `Authorization: Bearer <token>`; the comparison is constant-time. `/v1/live` returns only
//!   the program name and version.
//! - **Host allow-list.** `Host` must be `127.0.0.1:<port>`, `localhost:<port>` or
//!   `[::1]:<port>` (plus any explicitly configured extra hosts). This defeats DNS rebinding.
//! - **No browsers.** Any request carrying an `Origin` header is refused, and a `POST` with a
//!   body requires `Content-Type: application/json`, so a web page cannot drive the daemon.
//!   (The one bodiless `POST`, `/v1/jobs/<id>/cancel`, needs no content type; it still needs
//!   the token, an allowed `Host` and no `Origin`.)
//! - **Bounded parsing.** Request line, header lines, header count and body size are capped;
//!   the body buffer grows only as bytes actually arrive (a declared `Content-Length` is never
//!   allocated up front); the whole request must arrive within one deadline (not per read);
//!   writes time out; concurrent connections are capped.
//! - **Loopback only** unless `allow_remote` is set.
//!
//! # Routes
//! | Route | Purpose |
//! |---|---|
//! | `GET /v1/live` | unauthenticated liveness: `{name, version}` |
//! | `GET /v1/health` | health: `status`, `name`, `version`, `api_version`, `backend`, `session_generation`, `capabilities_hash` (503 if the solver worker is down) |
//! | `GET /v1/capabilities` | what the engine and the Sprint verify route accept, with units |
//! | `GET /v1/metrics` | counters |
//! | `POST /v1/rpc` | JSON-RPC 2.0 (HTTP status mirrors the outcome) |
//! | `POST /v1/sprint/verify` | synchronous Sprint verify; an optional `client_job_id` makes it cancellable through the job routes while the call is open |
//! | `DELETE /v1/studies/<id>`, `DELETE /v1/models/<id>` | free a study, or a model and its studies |
//! | `GET /v1/fields/<study_id>` | which result fields exist for a solved study, with unit, kind and grid |
//! | `GET /v1/fields/<study_id>/<field>` | binary little-endian `f32` field (x fastest; vectors interleaved xyz; `X-Blocks-*` headers carry unit, kind, components, dims, origin, voxel size) |
//! | `POST /v1/jobs` | submit `{method, params}` -> `202 {job_id}` |
//! | `GET /v1/jobs` | list jobs |
//! | `GET /v1/jobs/<id>` | job status |
//! | `GET /v1/jobs/<id>/result[?wait_ms=N]` | `202` while pending, `200` with `result`, or the job's error status |
//! | `POST /v1/jobs/<id>/cancel`, `DELETE /v1/jobs/<id>` | cancel that job |
//!
//! Error bodies are always `{"error_code": "...", "message": "...", ...}` (see
//! `schemas/error-body.schema.json`). `POST /solve`, the pre-v3 alias of the verify route, is
//! gone and answers 404 like any unknown route.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use blocks_core::{BlocksError, Result};
use serde_json::{Value, json};

use crate::jobs::JobState;
use crate::log;
use crate::rpc::{DaemonState, RpcFailure, job_result_json};
use crate::runtime::constant_time_eq;

/// Longest accepted request line or single header line, in bytes.
pub const MAX_LINE_BYTES: usize = 8 * 1024;
/// Most header lines accepted in one request.
pub const MAX_HEADERS: usize = 64;
/// Default request body cap: 256 MiB.
pub const DEFAULT_MAX_BODY_BYTES: u64 = 256 * 1024 * 1024;

/// HTTP server options.
#[derive(Clone, Debug)]
pub struct HttpConfig {
    /// Bearer token every authenticated route requires. Must not be empty.
    pub token: String,
    /// Largest accepted request body in bytes (default 256 MiB).
    pub max_body_bytes: u64,
    /// Deadline for receiving one complete request, measured from accept (default 30 s).
    pub request_timeout: Duration,
    /// Timeout for each socket write of the response (default 30 s).
    pub write_timeout: Duration,
    /// Most connections served at once; further connections get `503` (default 64).
    pub max_connections: usize,
    /// Permit binding a non-loopback address (default false).
    pub allow_remote: bool,
    /// Extra accepted `Host` header values (`host:port`), for `allow_remote` deployments.
    pub extra_allowed_hosts: Vec<String>,
}

impl HttpConfig {
    pub fn new(token: impl Into<String>) -> Self {
        Self {
            token: token.into(),
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            request_timeout: Duration::from_secs(30),
            write_timeout: Duration::from_secs(30),
            max_connections: 64,
            allow_remote: false,
            extra_allowed_hosts: Vec::new(),
        }
    }
}

struct ServerCtx {
    state: Arc<DaemonState>,
    config: HttpConfig,
    allowed_hosts: Vec<String>,
    next_request_id: AtomicU64,
}

pub struct HttpServerHandle {
    addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl HttpServerHandle {
    /// Bind and spawn the HTTP server on `bind_addr` (`"127.0.0.1:0"` picks an ephemeral port).
    /// Refuses a non-loopback address unless `config.allow_remote` is set, and refuses an
    /// empty token.
    pub fn spawn(bind_addr: &str, state: Arc<DaemonState>, config: HttpConfig) -> Result<Self> {
        if config.token.is_empty() {
            return Err(BlocksError::InvalidParameter(
                "HTTP bearer token must not be empty".into(),
            ));
        }
        let resolved: Vec<SocketAddr> = bind_addr
            .to_socket_addrs()
            .map_err(|e| {
                BlocksError::InvalidParameter(format!(
                    "invalid HTTP bind address '{bind_addr}': {e}"
                ))
            })?
            .collect();
        if resolved.is_empty() {
            return Err(BlocksError::InvalidParameter(format!(
                "HTTP bind address '{bind_addr}' did not resolve"
            )));
        }
        if !config.allow_remote
            && let Some(bad) = resolved.iter().find(|a| !a.ip().is_loopback())
        {
            return Err(BlocksError::InvalidParameter(format!(
                "refusing to bind HTTP to non-loopback address {bad} (from '{bind_addr}') without --allow-remote"
            )));
        }
        let listener = TcpListener::bind(&resolved[..])?;
        let addr = listener.local_addr()?;
        listener.set_nonblocking(true)?;
        let port = addr.port();
        let mut allowed_hosts = vec![
            format!("127.0.0.1:{port}"),
            format!("localhost:{port}"),
            format!("[::1]:{port}"),
        ];
        allowed_hosts.extend(
            config
                .extra_allowed_hosts
                .iter()
                .map(|h| h.to_ascii_lowercase()),
        );

        let ctx = Arc::new(ServerCtx {
            state,
            config,
            allowed_hosts,
            next_request_id: AtomicU64::new(1),
        });
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);

        let join = thread::Builder::new()
            .name("blocksd-http-accept".into())
            .spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((stream, peer)) => accept_connection(&ctx, stream, peer),
                        Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(5));
                        }
                        Err(e) => {
                            log::warn("http_accept_error", json!({ "error": e.to_string() }));
                            thread::sleep(Duration::from_millis(50));
                        }
                    }
                }
            })?;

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
        self.stop_inner();
    }

    fn stop_inner(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

impl Drop for HttpServerHandle {
    fn drop(&mut self) {
        self.stop_inner();
    }
}

/// Decrements the open-connection gauge when a connection thread ends, however it ends.
struct ConnGuard(Arc<ServerCtx>);

impl Drop for ConnGuard {
    fn drop(&mut self) {
        self.0
            .state
            .metrics
            .connections_open
            .fetch_sub(1, Ordering::SeqCst);
    }
}

fn accept_connection(ctx: &Arc<ServerCtx>, stream: TcpStream, peer: SocketAddr) {
    let m = &ctx.state.metrics;
    let open = m.connections_open.fetch_add(1, Ordering::SeqCst) + 1;
    let guard = ConnGuard(Arc::clone(ctx));
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_write_timeout(Some(ctx.config.write_timeout));
    if open > ctx.config.max_connections as u64 {
        m.http_connections_rejected.fetch_add(1, Ordering::Relaxed);
        // Answer on the accept thread with a short write timeout, then drop.
        let _ = stream.set_write_timeout(Some(Duration::from_millis(250)));
        let mut s = stream;
        write_error(
            &mut s,
            503,
            "too_many_connections",
            "blocksd is serving its maximum number of connections; retry shortly",
            &[],
        );
        // Short, bounded drain on the accept thread so the refusal is actually delivered.
        if let Ok(d) = s.try_clone() {
            graceful_close(&mut s, d, Duration::from_millis(100));
        }
        drop(guard);
        return;
    }
    let ctx2 = Arc::clone(ctx);
    let spawned = thread::Builder::new()
        .name("blocksd-http-conn".into())
        .spawn(move || {
            let _guard = guard;
            handle_http(&ctx2, stream, peer);
        });
    if let Err(e) = spawned {
        // The closure (and with it the guard) was dropped by the failed spawn.
        log::error(
            "http_thread_spawn_failed",
            json!({ "error": e.to_string() }),
        );
    }
}

/// A `Read` over the socket that enforces one absolute deadline for the whole request.
struct DeadlineReader {
    stream: TcpStream,
    deadline: Instant,
}

impl Read for DeadlineReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let now = Instant::now();
        if now >= self.deadline {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "request deadline exceeded",
            ));
        }
        self.stream.set_read_timeout(Some(self.deadline - now))?;
        match self.stream.read(buf) {
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "request deadline exceeded",
            )),
            other => other,
        }
    }
}

enum LineError {
    Eof,
    TooLong,
    Timeout,
    Io,
}

/// Read one CRLF/LF-terminated line of at most `max` bytes without ever buffering more.
fn read_line_capped<R: BufRead>(
    reader: &mut R,
    max: usize,
) -> std::result::Result<String, LineError> {
    let mut buf = Vec::new();
    let n = reader
        .take(max as u64 + 1)
        .read_until(b'\n', &mut buf)
        .map_err(|e| {
            if e.kind() == io::ErrorKind::TimedOut {
                LineError::Timeout
            } else {
                LineError::Io
            }
        })?;
    if n == 0 {
        return Err(LineError::Eof);
    }
    if buf.last() != Some(&b'\n') {
        // Either the cap was hit or the peer closed mid-line.
        return Err(if buf.len() > max {
            LineError::TooLong
        } else {
            LineError::Eof
        });
    }
    buf.pop();
    if buf.last() == Some(&b'\r') {
        buf.pop();
    }
    String::from_utf8(buf).map_err(|_| LineError::Io)
}

struct Request {
    method: String,
    path: String,
    query: String,
    host: Option<String>,
    has_origin: bool,
    authorization: Option<String>,
    content_type: Option<String>,
    content_length: Option<u64>,
    expect_continue: bool,
}

/// An HTTP-layer refusal produced before any route runs.
struct Refusal {
    status: u16,
    error_code: &'static str,
    message: String,
}

fn refuse(status: u16, error_code: &'static str, message: impl Into<String>) -> Refusal {
    Refusal {
        status,
        error_code,
        message: message.into(),
    }
}

fn parse_head<R: BufRead>(reader: &mut R) -> std::result::Result<Option<Request>, Refusal> {
    let line_err = |e: LineError, what: &str| match e {
        LineError::TooLong => refuse(
            431,
            "header_too_large",
            format!("{what} exceeds {MAX_LINE_BYTES} bytes"),
        ),
        LineError::Timeout => refuse(
            408,
            "request_timeout",
            "the request was not received in time",
        ),
        LineError::Eof | LineError::Io => refuse(
            400,
            "malformed_request",
            format!("incomplete or unreadable {what}"),
        ),
    };
    let req_line = match read_line_capped(reader, MAX_LINE_BYTES) {
        Ok(l) => l,
        // A connection opened and closed without a byte is not an error worth answering.
        Err(LineError::Eof) => return Ok(None),
        Err(e) => return Err(line_err(e, "request line")),
    };
    let mut parts = req_line.split(' ');
    let (Some(method), Some(target), Some(version), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err(refuse(
            400,
            "malformed_request",
            "malformed HTTP request line",
        ));
    };
    if version != "HTTP/1.1" && version != "HTTP/1.0" {
        return Err(refuse(
            505,
            "http_version_not_supported",
            "only HTTP/1.0 and HTTP/1.1 are supported",
        ));
    }
    if !target.starts_with('/') || !target.bytes().all(|b| b.is_ascii_graphic()) {
        return Err(refuse(
            400,
            "malformed_request",
            "request target must be an origin-form path",
        ));
    }
    let (path, query) = match target.split_once('?') {
        Some((p, q)) => (p.to_string(), q.to_string()),
        None => (target.to_string(), String::new()),
    };
    let mut req = Request {
        method: method.to_string(),
        path,
        query,
        host: None,
        has_origin: false,
        authorization: None,
        content_type: None,
        content_length: None,
        expect_continue: false,
    };
    let mut count = 0usize;
    loop {
        let line =
            read_line_capped(reader, MAX_LINE_BYTES).map_err(|e| line_err(e, "header line"))?;
        if line.is_empty() {
            break;
        }
        count += 1;
        if count > MAX_HEADERS {
            return Err(refuse(
                431,
                "header_too_large",
                format!("more than {MAX_HEADERS} header lines"),
            ));
        }
        let Some((name, value)) = line.split_once(':') else {
            return Err(refuse(400, "malformed_request", "malformed header line"));
        };
        if name.is_empty() || name.bytes().any(|b| b.is_ascii_whitespace()) {
            return Err(refuse(400, "malformed_request", "malformed header name"));
        }
        let value = value.trim();
        match name.to_ascii_lowercase().as_str() {
            "host" => {
                if req.host.is_some() {
                    return Err(refuse(400, "malformed_request", "duplicate Host header"));
                }
                req.host = Some(value.to_ascii_lowercase());
            }
            "origin" => req.has_origin = true,
            "authorization" => {
                if req.authorization.is_some() {
                    return Err(refuse(
                        400,
                        "malformed_request",
                        "duplicate Authorization header",
                    ));
                }
                req.authorization = Some(value.to_string());
            }
            "content-type" => req.content_type = Some(value.to_ascii_lowercase()),
            "content-length" => {
                // Strictly digits: no sign, no whitespace, no silent fallback to zero.
                if value.is_empty() || !value.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(refuse(
                        400,
                        "malformed_request",
                        "Content-Length is not a non-negative integer",
                    ));
                }
                let n: u64 = value
                    .parse()
                    .map_err(|_| refuse(413, "payload_too_large", "Content-Length is too large"))?;
                if req.content_length.is_some_and(|prev| prev != n) {
                    return Err(refuse(
                        400,
                        "malformed_request",
                        "conflicting Content-Length headers",
                    ));
                }
                req.content_length = Some(n);
            }
            "transfer-encoding" => {
                return Err(refuse(
                    501,
                    "transfer_encoding_unsupported",
                    "Transfer-Encoding is not supported; send Content-Length",
                ));
            }
            "expect" => {
                if value.eq_ignore_ascii_case("100-continue") {
                    req.expect_continue = true;
                } else {
                    return Err(refuse(
                        417,
                        "expectation_failed",
                        "unsupported Expect header",
                    ));
                }
            }
            _ => {}
        }
    }
    Ok(Some(req))
}

fn handle_http(ctx: &Arc<ServerCtx>, stream: TcpStream, peer: SocketAddr) {
    let started = Instant::now();
    let request_id = format!(
        "req_{}",
        ctx.next_request_id.fetch_add(1, Ordering::Relaxed)
    );
    let m = &ctx.state.metrics;
    let Ok(mut writer) = stream.try_clone() else {
        return;
    };
    let drain = stream.try_clone().ok();
    let mut reader = BufReader::new(DeadlineReader {
        stream,
        deadline: started + ctx.config.request_timeout,
    });

    let mut method = String::new();
    let mut path = String::new();
    let status = match parse_head(&mut reader) {
        Ok(None) => return,
        Err(r) => {
            write_error(&mut writer, r.status, r.error_code, &r.message, &[]);
            r.status
        }
        Ok(Some(req)) => {
            method = req.method.clone();
            path = req.path.clone();
            match serve(ctx, &req, &mut reader, &mut writer) {
                Ok(status) => status,
                Err(r) => {
                    let extra: &[(&str, &str)] = if r.status == 401 {
                        &[("WWW-Authenticate", "Bearer realm=\"blocksd\"")]
                    } else {
                        &[]
                    };
                    write_error(&mut writer, r.status, r.error_code, &r.message, extra);
                    r.status
                }
            }
        }
    };

    m.http_requests.fetch_add(1, Ordering::Relaxed);
    match status {
        200..=299 => m.http_2xx.fetch_add(1, Ordering::Relaxed),
        400..=499 => m.http_4xx.fetch_add(1, Ordering::Relaxed),
        _ => m.http_5xx.fetch_add(1, Ordering::Relaxed),
    };
    match status {
        401 => {
            m.http_auth_failures.fetch_add(1, Ordering::Relaxed);
        }
        408 => {
            m.http_timeouts.fetch_add(1, Ordering::Relaxed);
        }
        413 => {
            m.http_oversize.fetch_add(1, Ordering::Relaxed);
        }
        _ => {}
    }
    log::info(
        "http_request",
        json!({
            "request_id": request_id,
            "peer": peer.to_string(),
            "method": method,
            "path": path,
            "status": status,
            "duration_ms": started.elapsed().as_millis() as u64,
        }),
    );

    if let Some(d) = drain {
        graceful_close(&mut writer, d, Duration::from_millis(500));
    }
}

/// Close gracefully: finish our side, then briefly drain what the peer is still sending, so the
/// response is not destroyed by a TCP reset when a request was refused without reading its body.
/// Bounded by `budget` and by 1 MiB.
fn graceful_close(writer: &mut TcpStream, mut drain: TcpStream, budget: Duration) {
    let _ = writer.shutdown(Shutdown::Write);
    let until = Instant::now() + budget;
    let mut sink = [0u8; 8192];
    let mut total = 0usize;
    while total < 1024 * 1024 {
        let now = Instant::now();
        if now >= until {
            break;
        }
        let _ = drain.set_read_timeout(Some((until - now).min(Duration::from_millis(200))));
        match drain.read(&mut sink) {
            Ok(0) | Err(_) => break,
            Ok(n) => total += n,
        }
    }
}

/// Run the checks and the route. Returns the status written, or a refusal still to be written.
fn serve<R: BufRead>(
    ctx: &Arc<ServerCtx>,
    req: &Request,
    reader: &mut R,
    writer: &mut TcpStream,
) -> std::result::Result<u16, Refusal> {
    let state = &ctx.state;
    let m = &state.metrics;

    // 1. Host allow-list (DNS-rebinding defence) and Origin (browser) refusal: every route.
    match &req.host {
        Some(h) if ctx.allowed_hosts.iter().any(|a| a == h) => {}
        _ => {
            m.http_host_rejections.fetch_add(1, Ordering::Relaxed);
            return Err(refuse(
                403,
                "forbidden_host",
                "the Host header does not name this daemon's loopback address and port",
            ));
        }
    }
    if req.has_origin {
        m.http_origin_rejections.fetch_add(1, Ordering::Relaxed);
        return Err(refuse(
            403,
            "forbidden_origin",
            "requests carrying an Origin header (browsers) are not accepted",
        ));
    }

    // 2. The one unauthenticated route.
    if req.path == "/v1/live" {
        if req.method != "GET" {
            return Err(refuse(405, "method_not_allowed", "use GET"));
        }
        return Ok(write_json(writer, 200, &DaemonState::liveness()));
    }

    // 3. Bearer token for everything else, before any route detail is revealed.
    let presented = req
        .authorization
        .as_deref()
        .and_then(|v| v.split_once(' '))
        .filter(|(scheme, _)| scheme.eq_ignore_ascii_case("bearer"))
        .map(|(_, t)| t.trim());
    match presented {
        Some(t) if constant_time_eq(t.as_bytes(), ctx.config.token.as_bytes()) => {}
        Some(_) => return Err(refuse(401, "unauthorized", "invalid bearer token")),
        None => {
            return Err(refuse(
                401,
                "unauthorized",
                "missing 'Authorization: Bearer <token>' header",
            ));
        }
    }
    state.touch();

    // 4. Body: only POST carries one; it must be JSON and within the cap.
    // The cancel route takes no parameters, so a POST to it may come without a body (and then
    // without a Content-Type); every other POST must carry JSON.
    let bodiless_cancel = req.method == "POST"
        && req.path.starts_with("/v1/jobs/")
        && req.path.ends_with("/cancel")
        && req.content_length.unwrap_or(0) == 0;
    let body = match req.method.as_str() {
        "POST" if bodiless_cancel => Vec::new(),
        "POST" => {
            let is_json = req
                .content_type
                .as_deref()
                .map(|ct| ct.split(';').next().unwrap_or("").trim() == "application/json")
                .unwrap_or(false);
            if !is_json {
                return Err(refuse(
                    415,
                    "unsupported_media_type",
                    "POST requires Content-Type: application/json",
                ));
            }
            let Some(len) = req.content_length else {
                return Err(refuse(
                    411,
                    "length_required",
                    "POST requires Content-Length",
                ));
            };
            if len > ctx.config.max_body_bytes {
                return Err(refuse(
                    413,
                    "payload_too_large",
                    format!(
                        "request body of {len} bytes exceeds the {} byte limit",
                        ctx.config.max_body_bytes
                    ),
                ));
            }
            if req.expect_continue {
                let _ = writer.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
                let _ = writer.flush();
            }
            // Grow the buffer only as bytes arrive; never allocate from the declared length.
            let mut body = Vec::new();
            match reader.take(len).read_to_end(&mut body) {
                Ok(n) if n as u64 == len => body,
                Ok(_) => {
                    return Err(refuse(
                        400,
                        "malformed_request",
                        "request body is shorter than Content-Length",
                    ));
                }
                Err(e) if e.kind() == io::ErrorKind::TimedOut => {
                    return Err(refuse(
                        408,
                        "request_timeout",
                        "the request body was not received in time",
                    ));
                }
                Err(_) => {
                    return Err(refuse(
                        400,
                        "malformed_request",
                        "failed reading the request body",
                    ));
                }
            }
        }
        "GET" | "DELETE" => {
            if req.content_length.is_some_and(|n| n > 0) {
                return Err(refuse(
                    400,
                    "malformed_request",
                    "this method does not accept a request body",
                ));
            }
            Vec::new()
        }
        _ => {
            return Err(refuse(
                405,
                "method_not_allowed",
                "supported methods are GET, POST and DELETE",
            ));
        }
    };

    // 5. Routes.
    let method = req.method.as_str();
    let path = req.path.as_str();
    match (method, path) {
        ("GET", "/v1/health") => Ok(match state.health() {
            Ok(v) => write_json(writer, 200, &v),
            Err(f) => write_failure(writer, &f),
        }),
        ("GET", "/v1/capabilities") => Ok(match state.call("capabilities", Value::Null) {
            Ok(v) => write_json(writer, 200, &v),
            Err(f) => write_failure(writer, &f),
        }),
        ("GET", "/v1/metrics") => Ok(write_json(writer, 200, &state.metrics_json())),
        ("POST", "/v1/rpc") => {
            let (resp, status) = state.dispatch_bytes(&body);
            let v = serde_json::to_value(resp).unwrap_or_else(|_| json!({}));
            Ok(write_json(writer, status, &v))
        }
        ("POST", "/v1/sprint/verify") => {
            let params = parse_json_body(&body)?;
            Ok(match state.call("sprint_verify", params) {
                Ok(v) => write_json(writer, 200, &v),
                Err(f) => write_failure(writer, &f),
            })
        }
        ("POST", "/v1/jobs") => {
            let params = parse_json_body(&body)?;
            Ok(match state.call("job_submit", params) {
                Ok(v) => write_json(writer, 202, &v),
                Err(f) => write_failure(writer, &f),
            })
        }
        ("GET", "/v1/jobs") => Ok(write_json(
            writer,
            200,
            &json!({ "jobs": state.jobs().list() }),
        )),
        (_, p) if p.starts_with("/v1/jobs/") => {
            let rest = &p["/v1/jobs/".len()..];
            let (id_raw, action) = match rest.split_once('/') {
                Some((id, a)) => (id, a),
                None => (rest, ""),
            };
            let Some(id) = percent_decode(id_raw) else {
                return Err(refuse(400, "malformed_request", "malformed job id"));
            };
            let unknown = || RpcFailure::not_found(format!("unknown job_id '{id}'"));
            Ok(match (method, action) {
                ("GET", "") => match state.jobs().status(&id) {
                    Some(s) => write_json(
                        writer,
                        200,
                        &serde_json::to_value(s).unwrap_or_else(|_| json!({})),
                    ),
                    None => write_failure(writer, &unknown()),
                },
                ("GET", "result") => {
                    let wait_ms = match query_param(&req.query, "wait_ms") {
                        None => 0,
                        Some(v) => v.parse::<u64>().map_err(|_| {
                            refuse(
                                400,
                                "malformed_request",
                                "wait_ms must be a non-negative integer",
                            )
                        })?,
                    };
                    match state.job_result(&id, wait_ms) {
                        Err(f) => write_failure(writer, &f),
                        Ok((status, result)) => {
                            let code = match status.state {
                                JobState::Queued | JobState::Running => 202,
                                JobState::Succeeded => 200,
                                JobState::Failed | JobState::Cancelled => {
                                    status.error_http_status.unwrap_or(500)
                                }
                            };
                            write_json(writer, code, &job_result_json(&status, result))
                        }
                    }
                }
                ("POST", "cancel") | ("DELETE", "") => match state.jobs().cancel(&id) {
                    Some(s) => write_json(
                        writer,
                        200,
                        &serde_json::to_value(s).unwrap_or_else(|_| json!({})),
                    ),
                    None => write_failure(writer, &unknown()),
                },
                _ => return Err(refuse(404, "route_not_found", "unknown job route")),
            })
        }
        (_, p) if p.starts_with("/v1/studies/") || p.starts_with("/v1/models/") => {
            let (prefix, rpc_method, key) = if p.starts_with("/v1/studies/") {
                ("/v1/studies/", "drop_study", "study_id")
            } else {
                ("/v1/models/", "drop_model", "model_id")
            };
            let raw = &p[prefix.len()..];
            if raw.contains('/') {
                return Err(refuse(404, "route_not_found", "unknown route"));
            }
            let Some(id) = percent_decode(raw) else {
                return Err(refuse(400, "malformed_request", "malformed id"));
            };
            if method != "DELETE" {
                return Err(refuse(
                    405,
                    "method_not_allowed",
                    "method not allowed for this route; use DELETE",
                ));
            }
            Ok(match state.call(rpc_method, json!({ key: id })) {
                Ok(v) => write_json(writer, 200, &v),
                Err(f) => write_failure(writer, &f),
            })
        }
        ("GET", p) if p.starts_with("/v1/fields/") => {
            let rest = &p["/v1/fields/".len()..];
            let Some((study_raw, field_raw)) = rest.split_once('/') else {
                // `/v1/fields/<study_id>`: which fields exist for the study.
                let Some(study_id) = percent_decode(rest).filter(|s| !s.is_empty()) else {
                    return Err(refuse(
                        404,
                        "route_not_found",
                        "use /v1/fields/<study_id> or /v1/fields/<study_id>/<field_name>",
                    ));
                };
                return Ok(
                    match state.call("list_fields", json!({ "study_id": study_id })) {
                        Ok(v) => write_json(writer, 200, &v),
                        Err(f) => write_failure(writer, &f),
                    },
                );
            };
            let (Some(study_id), Some(field_name)) =
                (percent_decode(study_raw), percent_decode(field_raw))
            else {
                return Err(refuse(
                    400,
                    "malformed_request",
                    "malformed study id or field name",
                ));
            };
            Ok(match state.extract_field(&study_id, &field_name) {
                Ok(fb) => {
                    // Only scalars and 3-vectors have a defined layout on this route.
                    let Some(kind) = crate::fields::FieldKind::of_components(fb.components) else {
                        return Ok(write_failure(
                            writer,
                            &RpcFailure::internal(format!(
                                "field '{}' has {} components per voxel; only 1 and 3 can be served",
                                fb.field_name, fb.components
                            )),
                        ));
                    };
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
                         X-Blocks-Kind: {}\r\n\
                         X-Blocks-Encoding: {}\r\n\
                         X-Content-Type-Options: nosniff\r\n\
                         Cache-Control: no-store\r\n\
                         Connection: close\r\n\r\n",
                        raw.len(),
                        header_safe(&fb.field_name),
                        header_safe(&fb.unit),
                        fb.dims[0],
                        fb.dims[1],
                        fb.dims[2],
                        fb.origin_m[0],
                        fb.origin_m[1],
                        fb.origin_m[2],
                        fb.voxel_size_m,
                        fb.components,
                        kind.as_str(),
                        crate::fields::FIELD_ENCODING
                    );
                    let _ = writer.write_all(header.as_bytes());
                    let _ = writer.write_all(raw);
                    let _ = writer.flush();
                    200
                }
                Err(f) => write_failure(writer, &f),
            })
        }
        (
            _,
            "/v1/health" | "/v1/capabilities" | "/v1/metrics" | "/v1/rpc" | "/v1/sprint/verify"
            | "/v1/jobs",
        ) => Err(refuse(
            405,
            "method_not_allowed",
            "method not allowed for this route",
        )),
        _ => Err(refuse(404, "route_not_found", "unknown route")),
    }
}

fn parse_json_body(body: &[u8]) -> std::result::Result<Value, Refusal> {
    serde_json::from_slice::<Value>(body).map_err(|e| {
        refuse(
            400,
            "parse_error",
            format!("request body is not valid JSON: {e}"),
        )
    })
}

/// Keep header values to visible ASCII so engine-provided strings cannot inject header lines.
fn header_safe(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_graphic() || c == ' ' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// Decode `%XX` escapes; `None` on malformed escapes, non-UTF-8 output or control characters.
fn percent_decode(s: &str) -> Option<String> {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let hex = bytes.get(i + 1..i + 3)?;
            let hex = std::str::from_utf8(hex).ok()?;
            out.push(u8::from_str_radix(hex, 16).ok()?);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    let s = String::from_utf8(out).ok()?;
    if s.is_empty() || s.chars().any(|c| c.is_control()) {
        return None;
    }
    Some(s)
}

fn query_param<'a>(query: &'a str, key: &str) -> Option<&'a str> {
    query
        .split('&')
        .filter_map(|kv| kv.split_once('='))
        .find(|(k, _)| *k == key)
        .map(|(_, v)| v)
}

fn reason_phrase(status: u16) -> &'static str {
    match status {
        200 => "OK",
        202 => "Accepted",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        409 => "Conflict",
        410 => "Gone",
        411 => "Length Required",
        413 => "Payload Too Large",
        415 => "Unsupported Media Type",
        417 => "Expectation Failed",
        422 => "Unprocessable Content",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        505 => "HTTP Version Not Supported",
        _ => "Error",
    }
}

fn write_response(
    writer: &mut TcpStream,
    status: u16,
    body: &Value,
    extra_headers: &[(&str, &str)],
) -> u16 {
    let payload = serde_json::to_vec(body).unwrap_or_else(|_| b"{}".to_vec());
    let mut header = format!(
        "HTTP/1.1 {status} {}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         X-Content-Type-Options: nosniff\r\n\
         Cache-Control: no-store\r\n",
        reason_phrase(status),
        payload.len()
    );
    for (k, v) in extra_headers {
        header.push_str(&format!("{k}: {v}\r\n"));
    }
    header.push_str("Connection: close\r\n\r\n");
    let _ = writer.write_all(header.as_bytes());
    let _ = writer.write_all(&payload);
    let _ = writer.flush();
    status
}

fn write_json(writer: &mut TcpStream, status: u16, body: &Value) -> u16 {
    write_response(writer, status, body, &[])
}

fn write_error(
    writer: &mut TcpStream,
    status: u16,
    error_code: &str,
    message: &str,
    extra_headers: &[(&str, &str)],
) -> u16 {
    write_response(
        writer,
        status,
        &json!({ "error_code": error_code, "message": message }),
        extra_headers,
    )
}

/// Write a classified RPC failure with its own HTTP status; the body is the wire error
/// (`code`, `error_code`, `message`, optional `data`).
fn write_failure(writer: &mut TcpStream, failure: &RpcFailure) -> u16 {
    let body = serde_json::to_value(failure.to_wire()).unwrap_or_else(|_| json!({}));
    write_json(writer, failure.http_status, &body)
}
