//! Newline-delimited JSON-RPC 2.0 Unix domain socket server & client.
//!
//! The socket is the same-user control plane: it is created with mode 0600 (inside the 0700
//! per-user runtime directory by default) and every accepted connection's peer uid is checked
//! against the daemon's own uid, so file permissions are not the only barrier. Request lines
//! are length-capped and connections are counted against a limit.
//!
//! A socket that another live process is serving is never unlinked: `spawn` first tries to
//! connect, and only removes the path if nothing answers.

use std::collections::HashMap;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::os::unix::fs::{FileTypeExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use blocks_core::{BlocksError, Result};
use serde_json::{Value, json};

use crate::log;
use crate::rpc::{DaemonState, RpcError, RpcFailure, RpcRequest, RpcResponse};
use crate::runtime::{current_uid, peer_uid};

pub use crate::runtime::default_socket_path;

/// IPC server options.
#[derive(Clone, Debug)]
pub struct IpcConfig {
    /// Longest accepted request line in bytes (default 256 MiB, matching the HTTP body cap).
    pub max_line_bytes: u64,
    /// Most IPC connections served at once (default 64).
    pub max_connections: usize,
}

impl Default for IpcConfig {
    fn default() -> Self {
        Self {
            max_line_bytes: crate::http::DEFAULT_MAX_BODY_BYTES,
            max_connections: 64,
        }
    }
}

/// Live client connections, so stopping the server also disconnects its clients instead of
/// leaving handler threads serving a daemon that is shutting down.
type LiveConns = Arc<Mutex<HashMap<u64, UnixStream>>>;

fn lock_conns(c: &LiveConns) -> std::sync::MutexGuard<'_, HashMap<u64, UnixStream>> {
    c.lock().unwrap_or_else(|e| e.into_inner())
}

pub struct IpcServerHandle {
    path: PathBuf,
    shutdown: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
    conns: LiveConns,
}

impl IpcServerHandle {
    /// Start listening on Unix domain socket `path` in a background thread.
    ///
    /// Fails if a live server already answers on `path` (the path is then left untouched), or
    /// if `path` exists and is not a socket.
    pub fn spawn(
        path: impl AsRef<Path>,
        state: Arc<DaemonState>,
        config: IpcConfig,
    ) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        match std::fs::symlink_metadata(&path) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
            Ok(md) => {
                if !md.file_type().is_socket() {
                    return Err(BlocksError::InvalidParameter(format!(
                        "socket path {} exists and is not a socket; refusing to replace it",
                        path.display()
                    )));
                }
                if UnixStream::connect(&path).is_ok() {
                    return Err(BlocksError::InvalidParameter(format!(
                        "another process is already serving {}; refusing to unlink a live socket",
                        path.display()
                    )));
                }
                // Stale socket left by a dead process.
                std::fs::remove_file(&path)?;
                log::info(
                    "stale_socket_removed",
                    json!({ "path": path.display().to_string() }),
                );
            }
        }
        let listener = UnixListener::bind(&path)?;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))?;
        listener.set_nonblocking(true)?;
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);
        let my_uid = current_uid();
        let open = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let conns: LiveConns = Arc::new(Mutex::new(HashMap::new()));
        let accept_conns = Arc::clone(&conns);
        let next_conn_id = AtomicU64::new(1);

        let join = thread::Builder::new()
            .name("blocksd-ipc-accept".into())
            .spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((stream, _)) => {
                            let m = &state.metrics;
                            match peer_uid(&stream) {
                                Ok(uid) if uid == my_uid => {}
                                Ok(uid) => {
                                    m.ipc_peer_rejections.fetch_add(1, Ordering::Relaxed);
                                    log::warn("ipc_peer_rejected", json!({ "peer_uid": uid }));
                                    continue;
                                }
                                Err(e) => {
                                    m.ipc_peer_rejections.fetch_add(1, Ordering::Relaxed);
                                    log::warn(
                                        "ipc_peer_unverifiable",
                                        json!({ "error": e.to_string() }),
                                    );
                                    continue;
                                }
                            }
                            if open.load(Ordering::SeqCst) >= config.max_connections {
                                m.ipc_connections_rejected.fetch_add(1, Ordering::Relaxed);
                                let mut s = stream;
                                let _ = s.set_nonblocking(false);
                                let _ = s.set_write_timeout(Some(Duration::from_millis(250)));
                                let f = RpcFailure::busy("too many IPC connections; retry shortly");
                                write_response(&mut s, &RpcResponse::failure(Value::Null, &f));
                                continue;
                            }
                            m.ipc_connections.fetch_add(1, Ordering::Relaxed);
                            open.fetch_add(1, Ordering::SeqCst);
                            let st = Arc::clone(&state);
                            let open2 = Arc::clone(&open);
                            let max_line = config.max_line_bytes;
                            let conn_id = next_conn_id.fetch_add(1, Ordering::Relaxed);
                            if let Ok(clone) = stream.try_clone() {
                                lock_conns(&accept_conns).insert(conn_id, clone);
                            }
                            let conns2 = Arc::clone(&accept_conns);
                            let spawned = thread::Builder::new()
                                .name("blocksd-ipc-conn".into())
                                .spawn(move || {
                                    let _guard = OpenGuard(open2);
                                    handle_client(stream, st, max_line);
                                    lock_conns(&conns2).remove(&conn_id);
                                });
                            if let Err(e) = spawned {
                                // The closure (and its guard) was dropped by the failed spawn.
                                lock_conns(&accept_conns).remove(&conn_id);
                                log::error(
                                    "ipc_thread_spawn_failed",
                                    json!({ "error": e.to_string() }),
                                );
                            }
                        }
                        Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(5));
                        }
                        Err(e) => {
                            log::warn("ipc_accept_error", json!({ "error": e.to_string() }));
                            thread::sleep(Duration::from_millis(50));
                        }
                    }
                }
            })?;

        Ok(Self {
            path,
            shutdown,
            join: Some(join),
            conns,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn stop(mut self) {
        self.stop_inner();
    }

    fn stop_inner(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        if let Some(j) = self.join.take() {
            let _ = j.join();
            // Only the instance that bound the socket removes it.
            let _ = std::fs::remove_file(&self.path);
            // Disconnect clients still attached; their handler threads then exit.
            for (_, stream) in lock_conns(&self.conns).drain() {
                let _ = stream.shutdown(std::net::Shutdown::Both);
            }
        }
    }
}

impl Drop for IpcServerHandle {
    fn drop(&mut self) {
        self.stop_inner();
    }
}

struct OpenGuard(Arc<std::sync::atomic::AtomicUsize>);

impl Drop for OpenGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

fn write_response(writer: &mut UnixStream, resp: &RpcResponse) -> bool {
    match serde_json::to_string(resp) {
        Ok(out) => writeln!(writer, "{out}")
            .and_then(|_| writer.flush())
            .is_ok(),
        Err(_) => false,
    }
}

fn handle_client(stream: UnixStream, state: Arc<DaemonState>, max_line_bytes: u64) {
    let _ = stream.set_nonblocking(false);
    let Ok(mut writer) = stream.try_clone() else {
        return;
    };
    let _ = writer.set_write_timeout(Some(Duration::from_secs(30)));
    let mut reader = BufReader::new(stream);
    loop {
        // Read at most one byte more than the cap, so an over-long line is detected without
        // buffering it.
        let mut line = Vec::new();
        let n = match (&mut reader)
            .take(max_line_bytes + 1)
            .read_until(b'\n', &mut line)
        {
            Ok(n) => n,
            Err(_) => break,
        };
        if n == 0 {
            break;
        }
        if line.last() != Some(&b'\n') {
            if line.len() as u64 > max_line_bytes {
                let f = RpcFailure::invalid_request(format!(
                    "request line exceeds the {max_line_bytes} byte limit"
                ));
                write_response(&mut writer, &RpcResponse::failure(Value::Null, &f));
            }
            // Over-long or truncated: the stream can no longer be framed; close it.
            break;
        }
        let trimmed = line.trim_ascii();
        if trimmed.is_empty() {
            continue;
        }
        let (resp, _status) = state.dispatch_bytes(trimmed);
        if !write_response(&mut writer, &resp) {
            break;
        }
    }
}

/// Why an IPC call did not produce a result.
#[derive(Debug)]
pub enum IpcCallError {
    /// The connection failed (daemon gone, socket closed, unreadable reply). Retrying on a
    /// fresh connection is reasonable.
    Transport(io::Error),
    /// The daemon answered with an error.
    Rpc(RpcError),
}

impl std::fmt::Display for IpcCallError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Transport(e) => write!(f, "blocksd connection error: {e}"),
            Self::Rpc(e) => write!(f, "[{}] {}", e.error_code, e.message),
        }
    }
}

/// Persistent Unix domain socket JSON-RPC 2.0 client.
pub struct IpcClient {
    reader: BufReader<UnixStream>,
    writer: UnixStream,
    next_id: u64,
}

impl IpcClient {
    pub fn connect(path: impl AsRef<Path>) -> Result<Self> {
        let stream = UnixStream::connect(path)?;
        let writer = stream.try_clone()?;
        Ok(Self {
            reader: BufReader::new(stream),
            writer,
            next_id: 1,
        })
    }

    /// Call a method, keeping transport failures and daemon-reported errors distinct and the
    /// daemon's `error_code` intact.
    pub fn call_raw(
        &mut self,
        method: &str,
        params: Value,
    ) -> std::result::Result<Value, IpcCallError> {
        let id = self.next_id;
        self.next_id += 1;
        let req = RpcRequest {
            jsonrpc: "2.0".into(),
            id: json!(id),
            method: method.into(),
            params,
        };
        let line = serde_json::to_string(&req).map_err(|e| {
            IpcCallError::Transport(io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))
        })?;
        writeln!(self.writer, "{line}").map_err(IpcCallError::Transport)?;
        self.writer.flush().map_err(IpcCallError::Transport)?;

        let mut resp_line = String::new();
        let n = self
            .reader
            .read_line(&mut resp_line)
            .map_err(IpcCallError::Transport)?;
        if n == 0 {
            return Err(IpcCallError::Transport(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "blocksd closed the connection",
            )));
        }
        let resp: RpcResponse = serde_json::from_str(&resp_line).map_err(|e| {
            IpcCallError::Transport(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid RPC response: {e}"),
            ))
        })?;
        if let Some(err) = resp.error {
            return Err(IpcCallError::Rpc(err));
        }
        Ok(resp.result.unwrap_or(Value::Null))
    }

    /// Call a method, flattening failures into `BlocksError` (`Io` for transport failures,
    /// `SolverFailure("[error_code] message")` for daemon-reported errors).
    pub fn call(&mut self, method: &str, params: Value) -> Result<Value> {
        self.call_raw(method, params).map_err(|e| match e {
            IpcCallError::Transport(io) => BlocksError::Io(io),
            IpcCallError::Rpc(err) => {
                BlocksError::SolverFailure(format!("[{}] {}", err.error_code, err.message))
            }
        })
    }
}
