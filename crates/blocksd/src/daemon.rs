//! The one daemon implementation, shared by the `blocksd` binary and `blocks serve`:
//! command-line parsing, single-instance locking, runtime-file hygiene, signal handling,
//! the idle timeout and orderly shutdown.

use std::net::ToSocketAddrs;
use std::os::unix::fs::{FileTypeExt, MetadataExt};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use blocks_engine::Session;
use serde_json::json;

use crate::http::{DEFAULT_MAX_BODY_BYTES, HttpConfig, HttpServerHandle};
use crate::ipc::{IpcConfig, IpcServerHandle};
use crate::log;
use crate::paths::{ENV_WORKSPACE_ROOTS, WorkspaceRoots};
use crate::rpc::{DaemonState, StateConfig};
use crate::runtime::{
    ENV_RUNTIME_DIR, ENV_TOKEN_FILE, InstanceLock, current_uid, default_runtime_dir,
    default_socket_path, default_token_path, ensure_private_dir, generate_token,
    install_termination_handlers, pending_termination_signal, pid_is_alive, write_token_file,
};

/// Default loopback HTTP address.
pub const DEFAULT_HTTP_ADDR: &str = "127.0.0.1:27184";

/// Everything the daemon needs to start. Built by [`parse_args`].
#[derive(Clone, Debug, PartialEq)]
pub struct DaemonConfig {
    /// Unix socket path (default `<runtime dir>/blocks.sock`).
    pub socket_path: PathBuf,
    /// HTTP bind address, or `None` when HTTP is disabled (`--http none`).
    pub http_addr: Option<String>,
    /// Permit a non-loopback HTTP bind (`--allow-remote`).
    pub allow_remote: bool,
    /// Extra accepted `Host` values (`--allowed-host HOST:PORT`).
    pub allowed_hosts: Vec<String>,
    /// Where the per-launch bearer token is written (default `<runtime dir>/http-token`).
    pub token_file: PathBuf,
    pub memory_mb: usize,
    /// Exit after this many idle seconds; `0` disables the idle timeout.
    pub idle_timeout_s: u64,
    pub max_body_bytes: u64,
    pub request_timeout_s: u64,
    pub max_connections: usize,
    pub max_queued_jobs: usize,
    /// `--workspace-root` values (combined with `BLOCKS_WORKSPACE_ROOTS` at start-up).
    pub workspace_roots: Vec<PathBuf>,
}

impl Default for DaemonConfig {
    fn default() -> Self {
        Self {
            socket_path: default_socket_path(),
            http_addr: Some(DEFAULT_HTTP_ADDR.into()),
            allow_remote: false,
            allowed_hosts: Vec::new(),
            token_file: default_token_path(),
            memory_mb: 1024,
            idle_timeout_s: 900,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            request_timeout_s: 30,
            max_connections: 64,
            max_queued_jobs: 32,
            workspace_roots: Vec::new(),
        }
    }
}

/// Result of parsing the command line.
#[derive(Clone, Debug, PartialEq)]
pub enum ParsedArgs {
    Run(Box<DaemonConfig>),
    Help,
}

/// Usage text for `program` (`"blocksd"` or `"blocks serve"`).
pub fn usage(program: &str) -> String {
    format!(
        "{program}: Blocks inline engineering analysis daemon\n\
         \n\
         Usage: {program} [options]\n\
         \n\
         \x20 --socket PATH            Unix socket path (default: <runtime dir>/blocks.sock)\n\
         \x20 --http HOST:PORT|none    HTTP bind address (default: {DEFAULT_HTTP_ADDR}); 'none' disables HTTP\n\
         \x20 --allow-remote           permit a non-loopback --http address (refused otherwise)\n\
         \x20 --allowed-host HOST:PORT extra accepted Host header value (repeatable; for --allow-remote)\n\
         \x20 --token-file PATH        where to write the per-launch HTTP bearer token, mode 0600\n\
         \x20                          (default: ${ENV_TOKEN_FILE}, else <runtime dir>/http-token)\n\
         \x20 --workspace-root DIR     allow client file paths inside DIR (repeatable; also\n\
         \x20                          ${ENV_WORKSPACE_ROOTS}, ':'-separated). Default: none, so STL/3MF/\n\
         \x20                          design-package sources and exports are refused\n\
         \x20 --memory-mb N            engine memory budget in MiB (default: 1024)\n\
         \x20 --idle-timeout-s N       exit after N idle seconds, 0 = never (default: 900)\n\
         \x20 --max-body-mb N          largest HTTP body / IPC line in MiB (default: 256)\n\
         \x20 --request-timeout-s N    deadline to receive one whole HTTP request (default: 30)\n\
         \x20 --max-connections N      concurrent connections per transport (default: 64)\n\
         \x20 --max-queued-jobs N      jobs allowed to wait behind the running one (default: 32)\n\
         \x20 -h, --help               show this help\n\
         \n\
         The runtime dir is ${ENV_RUNTIME_DIR}, else $XDG_RUNTIME_DIR/blocks, else /tmp/blocks-<uid>\n\
         (created 0700). Every HTTP route except GET /v1/live requires\n\
         'Authorization: Bearer <contents of the token file>'."
    )
}

fn parse_num<T: std::str::FromStr>(flag: &str, value: &str) -> Result<T, String> {
    value
        .parse::<T>()
        .map_err(|_| format!("invalid value '{value}' for {flag}: expected a non-negative integer"))
}

fn parse_positive<T>(flag: &str, value: &str) -> Result<T, String>
where
    T: std::str::FromStr + PartialEq + Default,
{
    let n: T = parse_num(flag, value)?;
    if n == T::default() {
        return Err(format!(
            "invalid value '{value}' for {flag}: must be greater than zero"
        ));
    }
    Ok(n)
}

/// Parse daemon flags. Unknown flags, missing values and unparsable numbers are errors; nothing
/// falls back to a default silently. A non-loopback `--http` address is refused unless
/// `--allow-remote` is also given.
pub fn parse_args(args: &[String]) -> Result<ParsedArgs, String> {
    let mut cfg = DaemonConfig::default();
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        if flag == "--help" || flag == "-h" {
            return Ok(ParsedArgs::Help);
        }
        if flag == "--allow-remote" {
            cfg.allow_remote = true;
            i += 1;
            continue;
        }
        let takes_value = matches!(
            flag,
            "--socket"
                | "--http"
                | "--allowed-host"
                | "--token-file"
                | "--workspace-root"
                | "--memory-mb"
                | "--idle-timeout-s"
                | "--max-body-mb"
                | "--request-timeout-s"
                | "--max-connections"
                | "--max-queued-jobs"
                | "--shm-mb"
        );
        if !takes_value {
            return Err(format!("unknown flag: {flag}"));
        }
        let Some(value) = args.get(i + 1) else {
            return Err(format!("flag {flag} requires a value"));
        };
        if value.is_empty() {
            return Err(format!("flag {flag} requires a non-empty value"));
        }
        match flag {
            "--socket" => cfg.socket_path = PathBuf::from(value),
            "--http" => {
                cfg.http_addr = if value == "none" {
                    None
                } else {
                    Some(value.clone())
                };
            }
            "--allowed-host" => cfg.allowed_hosts.push(value.clone()),
            "--token-file" => cfg.token_file = PathBuf::from(value),
            "--workspace-root" => cfg.workspace_roots.push(PathBuf::from(value)),
            "--memory-mb" => {
                cfg.memory_mb = parse_positive(flag, value)?;
                if cfg.memory_mb.checked_mul(1024 * 1024).is_none() {
                    return Err(format!("invalid value '{value}' for {flag}: too large"));
                }
            }
            "--idle-timeout-s" => cfg.idle_timeout_s = parse_num(flag, value)?,
            "--max-body-mb" => {
                let mb: u64 = parse_positive(flag, value)?;
                cfg.max_body_bytes = mb
                    .checked_mul(1024 * 1024)
                    .ok_or_else(|| format!("invalid value '{value}' for {flag}: too large"))?;
            }
            "--request-timeout-s" => cfg.request_timeout_s = parse_positive(flag, value)?,
            "--max-connections" => cfg.max_connections = parse_positive(flag, value)?,
            "--max-queued-jobs" => cfg.max_queued_jobs = parse_positive(flag, value)?,
            "--shm-mb" => {
                return Err(
                    "flag --shm-mb was removed together with the shared-memory data plane; drop it from the command line".into(),
                );
            }
            _ => unreachable!("flag list and match arms are kept in sync"),
        }
        i += 2;
    }

    if let Some(addr) = &cfg.http_addr {
        let resolved: Vec<_> = addr
            .to_socket_addrs()
            .map_err(|e| {
                format!("invalid --http address '{addr}': {e} (expected HOST:PORT or 'none')")
            })?
            .collect();
        if resolved.is_empty() {
            return Err(format!("--http address '{addr}' did not resolve"));
        }
        if !cfg.allow_remote
            && let Some(bad) = resolved.iter().find(|a| !a.ip().is_loopback())
        {
            return Err(format!(
                "refusing --http {addr}: {bad} is not a loopback address. blocksd is a local service; pass --allow-remote (and --allowed-host) only if you really intend to expose it"
            ));
        }
    }
    if !cfg.allowed_hosts.is_empty() && !cfg.allow_remote {
        return Err("--allowed-host is only meaningful together with --allow-remote".into());
    }
    Ok(ParsedArgs::Run(Box::new(cfg)))
}

/// The pidfile that guards a given socket: `<socket path>.pid`.
pub fn pidfile_path(socket_path: &Path) -> PathBuf {
    let mut s = socket_path.as_os_str().to_os_string();
    s.push(".pid");
    PathBuf::from(s)
}

/// Remove files left behind by dead predecessors. Called only while holding the instance lock.
/// Never touches anything owned by another user or backed by a live process.
fn sweep_stale_files(config: &DaemonConfig) {
    let uid = current_uid();
    let owned_by_us = |p: &Path| {
        std::fs::symlink_metadata(p)
            .map(|md| md.uid() == uid)
            .unwrap_or(false)
    };

    // 1. A token file from a previous run of this instance (we hold its lock, so it is stale).
    if owned_by_us(&config.token_file) && std::fs::remove_file(&config.token_file).is_ok() {
        log::info(
            "stale_file_removed",
            json!({ "kind": "token", "path": config.token_file.display().to_string() }),
        );
    }

    // 2. The pre-hardening default socket `/tmp/blocks-$USER.sock`, if nothing serves it.
    if let Ok(user) = std::env::var("USER") {
        let legacy = PathBuf::from(format!("/tmp/blocks-{user}.sock"));
        if legacy != config.socket_path
            && let Ok(md) = std::fs::symlink_metadata(&legacy)
            && md.file_type().is_socket()
            && md.uid() == uid
            && UnixStream::connect(&legacy).is_err()
            && std::fs::remove_file(&legacy).is_ok()
        {
            log::info(
                "stale_file_removed",
                json!({ "kind": "legacy_socket", "path": legacy.display().to_string() }),
            );
        }
    }

    // 3. Shared-memory ring files (`blocks-shm-<pid>.bin`) leaked by older builds whose
    //    process is gone.
    if let Ok(entries) = std::fs::read_dir(std::env::temp_dir()) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            let Some(pid) = name
                .strip_prefix("blocks-shm-")
                .and_then(|r| r.strip_suffix(".bin"))
                .and_then(|p| p.parse::<u32>().ok())
            else {
                continue;
            };
            let path = entry.path();
            if owned_by_us(&path) && !pid_is_alive(pid) && std::fs::remove_file(&path).is_ok() {
                log::info(
                    "stale_file_removed",
                    json!({ "kind": "legacy_shm", "path": path.display().to_string() }),
                );
            }
        }
    }
}

/// Run the daemon until it is signalled, idles out or loses its solver worker.
/// Returns the process exit code (`0` clean shutdown, `1` runtime failure, `2` bad configuration).
pub fn run(program: &str, config: DaemonConfig) -> i32 {
    log::install_panic_hook();
    let fail = |code: i32, what: &str, detail: String| -> i32 {
        log::error(
            "daemon_start_failed",
            json!({ "step": what, "error": detail }),
        );
        eprintln!("{program}: {what}: {detail}");
        code
    };

    // Private per-user runtime directory, whenever a default path inside it is in use.
    let runtime_dir = default_runtime_dir();
    if (config.socket_path.starts_with(&runtime_dir) || config.token_file.starts_with(&runtime_dir))
        && let Err(e) = ensure_private_dir(&runtime_dir)
    {
        return fail(1, "runtime directory", e.to_string());
    }

    let roots = match WorkspaceRoots::from_env_and_flags(&config.workspace_roots) {
        Ok(r) => r,
        Err(e) => return fail(2, "workspace roots", e),
    };

    // Single instance per socket: take the pidfile lock before touching any shared file.
    let lock = match InstanceLock::acquire(&pidfile_path(&config.socket_path)) {
        Ok(l) => l,
        Err(e) => return fail(1, "single-instance lock", e.to_string()),
    };
    if let Err(e) = install_termination_handlers() {
        return fail(1, "signal handlers", e.to_string());
    }
    sweep_stale_files(&config);

    let memory_bytes = config.memory_mb * 1024 * 1024;
    let state = match DaemonState::new(
        move || Session::new(memory_bytes),
        StateConfig {
            workspace_roots: roots.clone(),
            max_queued_jobs: config.max_queued_jobs,
        },
    ) {
        Ok(s) => s,
        Err(e) => return fail(1, "engine session", e),
    };

    let ipc = match IpcServerHandle::spawn(
        &config.socket_path,
        Arc::clone(&state),
        IpcConfig {
            max_line_bytes: config.max_body_bytes,
            max_connections: config.max_connections,
        },
    ) {
        Ok(h) => h,
        Err(e) => {
            return fail(
                1,
                &format!("unix socket {}", config.socket_path.display()),
                e.to_string(),
            );
        }
    };

    let mut token_written = false;
    let http = match &config.http_addr {
        None => None,
        Some(addr) => {
            let token = match generate_token() {
                Ok(t) => t,
                Err(e) => return fail(1, "bearer token generation", e.to_string()),
            };
            if let Err(e) = write_token_file(&config.token_file, &token) {
                return fail(
                    1,
                    &format!("token file {}", config.token_file.display()),
                    e.to_string(),
                );
            }
            token_written = true;
            let mut http_cfg = HttpConfig::new(token);
            http_cfg.max_body_bytes = config.max_body_bytes;
            http_cfg.request_timeout = Duration::from_secs(config.request_timeout_s);
            http_cfg.max_connections = config.max_connections;
            http_cfg.allow_remote = config.allow_remote;
            http_cfg.extra_allowed_hosts = config.allowed_hosts.clone();
            match HttpServerHandle::spawn(addr, Arc::clone(&state), http_cfg) {
                Ok(h) => Some(h),
                Err(e) => {
                    let _ = std::fs::remove_file(&config.token_file);
                    return fail(1, &format!("HTTP bind {addr}"), e.to_string());
                }
            }
        }
    };
    if config.allow_remote {
        log::warn(
            "remote_http_enabled",
            json!({ "note": "HTTP is plain text; the bearer token is visible to anyone on the network path" }),
        );
    }

    log::info(
        "daemon_ready",
        json!({
            "program": program,
            "pid": std::process::id(),
            "version": env!("CARGO_PKG_VERSION"),
            "backend": state.backend_name(),
            "socket": config.socket_path.display().to_string(),
            "pidfile": lock.path().display().to_string(),
            "http": http.as_ref().map(|h| h.addr().to_string()),
            "token_file": token_written.then(|| config.token_file.display().to_string()),
            "workspace_roots": roots.roots().iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
            "idle_timeout_s": config.idle_timeout_s,
            "max_body_bytes": config.max_body_bytes,
        }),
    );

    let (reason, code) = loop {
        thread::sleep(Duration::from_millis(100));
        if let Some(sig) = pending_termination_signal() {
            break (format!("signal {sig}"), 0);
        }
        if !state.jobs().worker_alive() {
            break ("solver worker stopped".to_string(), 1);
        }
        if config.idle_timeout_s > 0 && state.idle_seconds() >= config.idle_timeout_s {
            break (format!("idle for {}s", config.idle_timeout_s), 0);
        }
    };
    log::info("daemon_stopping", json!({ "reason": reason }));

    // Stop accepting, then remove every runtime file we created.
    drop(http);
    drop(ipc); // removes the socket
    if token_written {
        let _ = std::fs::remove_file(&config.token_file);
    }

    // Give in-flight work a moment to notice cancellation; never hang shutdown on a solve.
    state.jobs().cancel_all();
    let grace_until = Instant::now() + Duration::from_secs(5);
    while state.jobs().has_active_jobs() && Instant::now() < grace_until {
        thread::sleep(Duration::from_millis(50));
    }
    if state.jobs().has_active_jobs() {
        log::warn("daemon_exit_with_running_job", json!({}));
        // Dropping the state would join the worker; the process is exiting, so leak it instead.
        std::mem::forget(state);
    } else {
        state.shutdown();
    }
    lock.release();
    log::info("daemon_stopped", json!({ "exit_code": code }));
    code
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    fn cfg(v: &[&str]) -> DaemonConfig {
        match parse_args(&args(v)).unwrap() {
            ParsedArgs::Run(c) => *c,
            ParsedArgs::Help => panic!("unexpected help"),
        }
    }

    #[test]
    fn defaults_are_loopback_with_no_workspace_roots() {
        let c = cfg(&[]);
        assert_eq!(c.http_addr.as_deref(), Some("127.0.0.1:27184"));
        assert!(!c.allow_remote);
        assert!(c.workspace_roots.is_empty());
        assert_eq!(c.max_body_bytes, 256 * 1024 * 1024);
        assert_eq!(c.idle_timeout_s, 900);
        assert!(c.socket_path.ends_with("blocks.sock"));
    }

    #[test]
    fn non_loopback_bind_is_refused_without_allow_remote() {
        for addr in ["0.0.0.0:27184", "192.0.2.10:27184", "[::]:27184"] {
            let err = parse_args(&args(&["--http", addr])).unwrap_err();
            assert!(err.contains("not a loopback address"), "{addr}: {err}");
        }
        // Flag order must not matter.
        let c = cfg(&["--http", "0.0.0.0:27184", "--allow-remote"]);
        assert!(c.allow_remote);
        let c = cfg(&[
            "--allow-remote",
            "--http",
            "0.0.0.0:27184",
            "--allowed-host",
            "box.lan:27184",
        ]);
        assert_eq!(c.allowed_hosts, vec!["box.lan:27184".to_string()]);
        // Loopback forms are fine.
        cfg(&["--http", "127.0.0.1:0"]);
        cfg(&["--http", "[::1]:0"]);
        assert_eq!(cfg(&["--http", "none"]).http_addr, None);
    }

    #[test]
    fn unparsable_numbers_are_errors_not_silent_defaults() {
        for flag in [
            "--memory-mb",
            "--idle-timeout-s",
            "--max-body-mb",
            "--request-timeout-s",
            "--max-connections",
            "--max-queued-jobs",
        ] {
            for bad in ["abc", "-1", "1.5", "", "10mb"] {
                assert!(
                    parse_args(&args(&[flag, bad])).is_err(),
                    "{flag} {bad:?} must be rejected"
                );
            }
        }
        // Zero is meaningful only for the idle timeout.
        assert_eq!(cfg(&["--idle-timeout-s", "0"]).idle_timeout_s, 0);
        for flag in [
            "--memory-mb",
            "--max-body-mb",
            "--request-timeout-s",
            "--max-connections",
            "--max-queued-jobs",
        ] {
            assert!(parse_args(&args(&[flag, "0"])).is_err(), "{flag} 0");
        }
        assert_eq!(cfg(&["--max-body-mb", "8"]).max_body_bytes, 8 * 1024 * 1024);
    }

    #[test]
    fn unknown_flags_missing_values_and_bad_addresses_are_errors() {
        assert!(
            parse_args(&args(&["--bogus"]))
                .unwrap_err()
                .contains("unknown flag")
        );
        assert!(
            parse_args(&args(&["--socket"]))
                .unwrap_err()
                .contains("requires a value")
        );
        assert!(parse_args(&args(&["--http", "not-an-address"])).is_err());
        assert!(parse_args(&args(&["--allowed-host", "x:1"])).is_err());
        assert!(
            parse_args(&args(&["--shm-mb", "64"]))
                .unwrap_err()
                .contains("removed")
        );
        assert_eq!(parse_args(&args(&["--help"])).unwrap(), ParsedArgs::Help);
    }

    #[test]
    fn workspace_roots_and_token_file_flags_are_collected() {
        let c = cfg(&[
            "--workspace-root",
            "/a",
            "--workspace-root",
            "/b",
            "--token-file",
            "/t/tok",
        ]);
        assert_eq!(
            c.workspace_roots,
            vec![PathBuf::from("/a"), PathBuf::from("/b")]
        );
        assert_eq!(c.token_file, PathBuf::from("/t/tok"));
    }

    #[test]
    fn pidfile_sits_next_to_the_socket() {
        assert_eq!(
            pidfile_path(Path::new("/x/blocks.sock")),
            PathBuf::from("/x/blocks.sock.pid")
        );
    }
}
