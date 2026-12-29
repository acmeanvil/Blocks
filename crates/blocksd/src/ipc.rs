//! Newline-delimited JSON-RPC 2.0 Unix domain socket server & client.

use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use blocks_core::{BlocksError, Result};
use serde_json::{Value, json};

use crate::rpc::{DaemonState, RpcRequest, RpcResponse};

/// Default platform Unix domain socket path (`$XDG_RUNTIME_DIR/blocks.sock` or `/tmp/blocks-$USER.sock`).
pub fn default_socket_path() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_RUNTIME_DIR")
        && !xdg.is_empty()
    {
        return PathBuf::from(xdg).join("blocks.sock");
    }
    let user = std::env::var("USER").unwrap_or_else(|_| "user".into());
    PathBuf::from(format!("/tmp/blocks-{user}.sock"))
}

pub struct IpcServerHandle {
    path: PathBuf,
    shutdown: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl IpcServerHandle {
    /// Start listening on Unix domain socket `path` in a background thread.
    pub fn spawn(path: impl AsRef<Path>, state: Arc<DaemonState>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if path.exists() {
            let _ = std::fs::remove_file(&path);
        }
        let listener = UnixListener::bind(&path)?;
        listener.set_nonblocking(true)?;
        let shutdown = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&shutdown);

        let join = thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let st = Arc::clone(&state);
                        thread::spawn(move || handle_client(stream, st));
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        Ok(Self {
            path,
            shutdown,
            join: Some(join),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn stop(mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
        let _ = std::fs::remove_file(&self.path);
    }
}

impl Drop for IpcServerHandle {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
        let _ = std::fs::remove_file(&self.path);
    }
}

fn handle_client(stream: UnixStream, state: Arc<DaemonState>) {
    let _ = stream.set_nonblocking(false);
    let Ok(mut writer) = stream.try_clone() else {
        return;
    };
    let reader = BufReader::new(stream);
    for line in reader.lines() {
        let Ok(line) = line else {
            break;
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let resp = match serde_json::from_str::<RpcRequest>(trimmed) {
            Ok(req) => state.dispatch(req),
            Err(e) => RpcResponse::err_msg(
                Value::Null,
                -32700,
                "parse_error",
                format!("invalid JSON-RPC request: {e}"),
            ),
        };
        if let Ok(out) = serde_json::to_string(&resp) {
            let _ = writeln!(writer, "{out}");
            let _ = writer.flush();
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

    pub fn call(&mut self, method: &str, params: Value) -> Result<Value> {
        let id = self.next_id;
        self.next_id += 1;
        let req = RpcRequest {
            jsonrpc: "2.0".into(),
            id: json!(id),
            method: method.into(),
            params,
        };
        let line = serde_json::to_string(&req)
            .map_err(|e| BlocksError::InvalidParameter(format!("serialize req: {e}")))?;
        writeln!(self.writer, "{line}")?;
        self.writer.flush()?;

        let mut resp_line = String::new();
        self.reader.read_line(&mut resp_line)?;
        let resp: RpcResponse = serde_json::from_str(&resp_line)
            .map_err(|e| BlocksError::SolverFailure(format!("invalid RPC response: {e}")))?;
        if let Some(err) = resp.error {
            return Err(BlocksError::SolverFailure(format!(
                "[{}] {}",
                err.error_code, err.message
            )));
        }
        Ok(resp.result.unwrap_or(Value::Null))
    }
}
