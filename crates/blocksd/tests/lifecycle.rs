//! S-7 / S-11 / S-1: the real `blocksd` binary. Single instance, private runtime files, token
//! file, signal-driven cleanup and the idle timeout.

mod common;

use std::io::{BufRead, BufReader};
use std::net::SocketAddr;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use blocksd::IpcClient;
use common::{request_with, unique_dir};
use serde_json::Value;

struct Daemon {
    child: Child,
    ready: Value,
}

impl Daemon {
    fn http(&self) -> SocketAddr {
        self.ready["http"].as_str().unwrap().parse().unwrap()
    }
    fn wait_exit(&mut self, within: Duration) -> std::process::ExitStatus {
        let deadline = Instant::now() + within;
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                return status;
            }
            assert!(Instant::now() < deadline, "blocksd did not exit in time");
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}

impl Drop for Daemon {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn spawn(runtime: &Path, extra: &[&str]) -> Child {
    Command::new(env!("CARGO_BIN_EXE_blocksd"))
        .args(["--http", "127.0.0.1:0", "--memory-mb", "256"])
        .args(extra)
        .env("BLOCKS_RUNTIME_DIR", runtime)
        .env_remove("BLOCKS_TOKEN_FILE")
        .env_remove("BLOCKS_WORKSPACE_ROOTS")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap()
}

/// Start blocksd and wait for its structured `daemon_ready` line.
fn start(runtime: &Path, extra: &[&str]) -> Daemon {
    let mut child = spawn(runtime, extra);
    let stderr = child.stderr.take().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
            if let Ok(v) = serde_json::from_str::<Value>(&line)
                && v["event"] == "daemon_ready"
            {
                let _ = tx.send(v);
            }
            // Keep draining so the daemon never blocks on a full pipe.
        }
    });
    let ready = rx
        .recv_timeout(Duration::from_secs(60))
        .expect("blocksd did not report daemon_ready");
    Daemon { child, ready }
}

fn mode(p: &Path) -> u32 {
    std::fs::metadata(p).unwrap().permissions().mode() & 0o777
}

/// A short runtime dir (the socket path must fit in sun_path).
fn runtime_dir(tag: &str) -> PathBuf {
    let d = unique_dir(tag);
    std::fs::remove_dir_all(&d).unwrap();
    d
}

#[test]
fn runtime_files_are_private_token_works_and_sigterm_cleans_up() {
    let rt = runtime_dir("lc");
    let mut d = start(&rt, &[]);
    let sock = rt.join("blocks.sock");
    let token_file = rt.join("http-token");
    let pidfile = rt.join("blocks.sock.pid");

    // Reported paths are the documented defaults inside the runtime dir.
    assert_eq!(d.ready["socket"], sock.display().to_string());
    assert_eq!(d.ready["token_file"], token_file.display().to_string());
    assert_eq!(d.ready["workspace_roots"], serde_json::json!([]));

    // 0700 directory, 0600 socket / token / pidfile.
    assert_eq!(mode(&rt), 0o700);
    assert_eq!(mode(&sock), 0o600);
    assert_eq!(mode(&token_file), 0o600);
    assert_eq!(mode(&pidfile), 0o600);
    assert_eq!(
        std::fs::read_to_string(&pidfile).unwrap().trim(),
        d.child.id().to_string()
    );

    // The token in the file is what the HTTP server requires.
    let token = blocksd::runtime::read_token_file(&token_file).unwrap();
    assert_eq!(token.len(), 64);
    let addr = d.http();
    assert_eq!(
        request_with(addr, "GET", "/v1/health", None, &[]).status,
        401
    );
    let ok = request_with(
        addr,
        "GET",
        "/v1/health",
        None,
        &[("Authorization", &format!("Bearer {token}"))],
    );
    assert_eq!(ok.status, 200);
    assert_eq!(ok.json()["workspace_roots_configured"], false);
    // IPC works for the same user without a token.
    let mut ipc = IpcClient::connect(&sock).unwrap();
    assert_eq!(ipc.call("health", Value::Null).unwrap()["status"], "ok");

    // A second instance on the same runtime dir refuses to start and does not disturb the first.
    let second = spawn(&rt, &[]).wait_with_output().unwrap();
    assert_eq!(second.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&second.stderr);
    assert!(stderr.contains("already running"), "{stderr}");
    assert!(
        sock.exists(),
        "the live socket must not be unlinked by the second instance"
    );
    assert_eq!(
        blocksd::runtime::read_token_file(&token_file).unwrap(),
        token,
        "token must be untouched"
    );
    assert_eq!(ipc.call("health", Value::Null).unwrap()["status"], "ok");
    assert_eq!(
        request_with(
            addr,
            "GET",
            "/v1/health",
            None,
            &[("Authorization", &format!("Bearer {token}"))]
        )
        .status,
        200
    );

    // SIGTERM: clean exit, and socket, token and pidfile are removed.
    // SAFETY: sending SIGTERM to a child process we own.
    assert_eq!(unsafe { libc::kill(d.child.id() as i32, libc::SIGTERM) }, 0);
    let status = d.wait_exit(Duration::from_secs(20));
    assert_eq!(status.code(), Some(0), "{status:?}");
    assert!(!sock.exists(), "socket left behind");
    assert!(!token_file.exists(), "token file left behind");
    assert!(!pidfile.exists(), "pidfile left behind");

    // A fresh launch gets a fresh token.
    let d2 = start(&rt, &[]);
    let token2 = blocksd::runtime::read_token_file(&token_file).unwrap();
    assert_ne!(token2, token, "the token must be per-launch");
    drop(d2);
    let _ = std::fs::remove_dir_all(&rt);
}

#[test]
fn restart_after_a_hard_kill_sweeps_stale_files() {
    let rt = runtime_dir("kill");
    let mut d = start(&rt, &[]);
    let sock = rt.join("blocks.sock");
    let token_file = rt.join("http-token");
    let old_token = blocksd::runtime::read_token_file(&token_file).unwrap();
    // SIGKILL: no handler runs, so the files are left behind.
    d.child.kill().unwrap();
    d.child.wait().unwrap();
    assert!(sock.exists() && token_file.exists());

    // The next launch takes the (kernel-released) lock, replaces the stale socket and token.
    let d2 = start(&rt, &[]);
    let token = blocksd::runtime::read_token_file(&token_file).unwrap();
    assert_ne!(token, old_token);
    let mut ipc = IpcClient::connect(&sock).unwrap();
    assert_eq!(ipc.call("health", Value::Null).unwrap()["status"], "ok");
    assert_eq!(
        request_with(
            d2.http(),
            "GET",
            "/v1/health",
            None,
            &[("Authorization", &format!("Bearer {token}"))]
        )
        .status,
        200
    );
    // The old token no longer works.
    assert_eq!(
        request_with(
            d2.http(),
            "GET",
            "/v1/health",
            None,
            &[("Authorization", &format!("Bearer {old_token}"))]
        )
        .status,
        401
    );
    drop(d2);
    let _ = std::fs::remove_dir_all(&rt);
}

#[test]
fn idle_timeout_exits_cleanly_and_sigint_is_handled() {
    let rt = runtime_dir("idle");
    let mut d = start(&rt, &["--idle-timeout-s", "1"]);
    let status = d.wait_exit(Duration::from_secs(20));
    assert_eq!(status.code(), Some(0));
    assert!(!rt.join("blocks.sock").exists());
    assert!(!rt.join("http-token").exists());

    let mut d = start(
        &rt,
        &[
            "--http",
            "none",
            "--token-file",
            rt.join("custom-token").to_str().unwrap(),
        ],
    );
    // HTTP disabled: no token is written at all.
    assert!(d.ready["http"].is_null());
    assert!(d.ready["token_file"].is_null());
    assert!(!rt.join("custom-token").exists());
    // SAFETY: sending SIGINT to a child process we own.
    assert_eq!(unsafe { libc::kill(d.child.id() as i32, libc::SIGINT) }, 0);
    assert_eq!(d.wait_exit(Duration::from_secs(20)).code(), Some(0));
    assert!(!rt.join("blocks.sock").exists());
    let _ = std::fs::remove_dir_all(&rt);
}

#[test]
fn bad_configuration_exits_2_without_creating_anything() {
    let rt = runtime_dir("badcfg");
    for args in [
        vec!["--http", "0.0.0.0:27184"],
        vec!["--memory-mb", "lots"],
        vec!["--idle-timeout-s", "-5"],
        vec!["--bogus"],
        vec!["--socket"],
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_blocksd"))
            .args(&args)
            .env("BLOCKS_RUNTIME_DIR", &rt)
            .output()
            .unwrap();
        assert_eq!(
            out.status.code(),
            Some(2),
            "{args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    // A workspace root that does not exist is a configuration error too.
    let out = Command::new(env!("CARGO_BIN_EXE_blocksd"))
        .args(["--http", "none", "--workspace-root", "/definitely/not/here"])
        .env("BLOCKS_RUNTIME_DIR", &rt)
        .output()
        .unwrap();
    assert_eq!(
        out.status.code(),
        Some(2),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(!rt.join("blocks.sock").exists());
    let _ = std::fs::remove_dir_all(&rt);
}
