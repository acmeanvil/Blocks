//! `blocksd` daemon binary: persistent GPU/CPU analysis service exposing Unix domain socket
//! JSON-RPC 2.0, local HTTP/1.1 (for Sprint), and `mmap` shared-memory field transport.

use std::path::PathBuf;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use blocks_engine::Session;
use blocksd::{DaemonState, HttpServerHandle, IpcServerHandle, ShmPool, default_socket_path};

fn main() {
    let mut socket_path = default_socket_path();
    let mut http_addr: Option<String> = Some("127.0.0.1:27184".into());
    let mut memory_mb: usize = 1024;
    let mut shm_mb: usize = 64;
    let mut idle_timeout_s: u64 = 900; // 15 min default

    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--socket" if i + 1 < args.len() => {
                socket_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--http" if i + 1 < args.len() => {
                http_addr = if args[i + 1] == "none" {
                    None
                } else {
                    Some(args[i + 1].clone())
                };
                i += 2;
            }
            "--memory-mb" if i + 1 < args.len() => {
                memory_mb = args[i + 1].parse().unwrap_or(1024);
                i += 2;
            }
            "--shm-mb" if i + 1 < args.len() => {
                shm_mb = args[i + 1].parse().unwrap_or(64);
                i += 2;
            }
            "--idle-timeout-s" if i + 1 < args.len() => {
                idle_timeout_s = args[i + 1].parse().unwrap_or(900);
                i += 2;
            }
            "--help" | "-h" => {
                eprintln!(
                    "blocksd: Blocks inline engineering analysis daemon\n\
                     Usage: blocksd [--socket PATH] [--http HOST:PORT|none] [--memory-mb N] [--shm-mb N] [--idle-timeout-s N]"
                );
                return;
            }
            other => {
                eprintln!("unknown flag: {other}");
                std::process::exit(2);
            }
        }
    }

    let shm_path = std::env::temp_dir().join(format!("blocks-shm-{}.bin", std::process::id()));
    let session = Session::new(memory_mb * 1024 * 1024);
    let backend = session.backend_name();
    let shm = ShmPool::create(&shm_path, shm_mb * 1024 * 1024).unwrap_or_else(|e| {
        eprintln!("failed to create shm pool: {e}");
        std::process::exit(1);
    });
    let state = DaemonState::new(session, shm);

    let _ipc = IpcServerHandle::spawn(&socket_path, Arc::clone(&state)).unwrap_or_else(|e| {
        eprintln!("failed to bind Unix socket {}: {e}", socket_path.display());
        std::process::exit(1);
    });
    let _http = http_addr.as_deref().map(|addr| {
        HttpServerHandle::spawn(addr, Arc::clone(&state)).unwrap_or_else(|e| {
            eprintln!("failed to bind HTTP {addr}: {e}");
            std::process::exit(1);
        })
    });

    eprintln!(
        "blocksd ready (backend: {backend}, socket: {}, http: {}, shm: {} MB)",
        socket_path.display(),
        _http
            .as_ref()
            .map(|h| h.addr().to_string())
            .unwrap_or_else(|| "disabled".into()),
        shm_mb
    );

    loop {
        thread::sleep(Duration::from_secs(1));
        if idle_timeout_s > 0 && state.idle_seconds() >= idle_timeout_s {
            eprintln!("blocksd idle timeout ({idle_timeout_s}s) reached; shutting down cleanly.");
            break;
        }
    }
}
