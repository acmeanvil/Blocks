//! Per-user runtime files: the private runtime directory, the HTTP bearer token, the
//! single-instance pidfile lock, Unix-socket peer credentials and termination signals.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::os::unix::io::AsRawFd;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI32, Ordering};

/// Environment variable overriding the per-user runtime directory.
pub const ENV_RUNTIME_DIR: &str = "BLOCKS_RUNTIME_DIR";
/// Environment variable overriding where the HTTP bearer token is written / read.
pub const ENV_TOKEN_FILE: &str = "BLOCKS_TOKEN_FILE";

/// Real uid of this process.
pub fn current_uid() -> u32 {
    // SAFETY: getuid has no preconditions and cannot fail.
    unsafe { libc::getuid() }
}

fn env_path(name: &str) -> Option<PathBuf> {
    match std::env::var_os(name) {
        Some(v) if !v.is_empty() => Some(PathBuf::from(v)),
        _ => None,
    }
}

/// The per-user runtime directory holding `blocks.sock`, `http-token` and `blocksd.pid`:
/// `$BLOCKS_RUNTIME_DIR`, else `$XDG_RUNTIME_DIR/blocks`, else `/tmp/blocks-<uid>`.
/// The daemon creates it with mode 0700 and refuses to use it if it is not a real directory
/// owned by the current user (see [`ensure_private_dir`]).
pub fn default_runtime_dir() -> PathBuf {
    if let Some(d) = env_path(ENV_RUNTIME_DIR) {
        return d;
    }
    if let Some(xdg) = env_path("XDG_RUNTIME_DIR") {
        return xdg.join("blocks");
    }
    PathBuf::from(format!("/tmp/blocks-{}", current_uid()))
}

/// Default Unix domain socket path: `<runtime dir>/blocks.sock`.
pub fn default_socket_path() -> PathBuf {
    default_runtime_dir().join("blocks.sock")
}

/// Default bearer-token file: `$BLOCKS_TOKEN_FILE`, else `<runtime dir>/http-token`.
pub fn default_token_path() -> PathBuf {
    env_path(ENV_TOKEN_FILE).unwrap_or_else(|| default_runtime_dir().join("http-token"))
}

/// Create `dir` (mode 0700) if needed and verify it is a real directory (not a symlink) owned
/// by the current user; tighten its mode to 0700 if it is group/world accessible.
/// A directory pre-created by another user is refused rather than trusted.
pub fn ensure_private_dir(dir: &Path) -> io::Result<()> {
    match fs::symlink_metadata(dir) {
        Ok(_) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            fs::DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(dir)?;
        }
        Err(e) => return Err(e),
    }
    let md = fs::symlink_metadata(dir)?;
    if md.file_type().is_symlink() || !md.is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "runtime directory {} is not a real directory",
                dir.display()
            ),
        ));
    }
    if md.uid() != current_uid() {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "runtime directory {} is owned by uid {}, not the current user (uid {}); refusing to use it",
                dir.display(),
                md.uid(),
                current_uid()
            ),
        ));
    }
    if md.mode() & 0o077 != 0 {
        fs::set_permissions(dir, fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

/// Generate a fresh 256-bit bearer token (64 lowercase hex characters) from the OS CSPRNG.
/// Fails rather than fall back to a weaker source.
pub fn generate_token() -> io::Result<String> {
    let mut bytes = [0u8; 32];
    File::open("/dev/urandom")?.read_exact(&mut bytes)?;
    let mut out = String::with_capacity(64);
    for b in bytes {
        out.push_str(&format!("{b:02x}"));
    }
    Ok(out)
}

/// Write `token` to `path` with mode 0600, atomically (temp file in the same directory, then
/// rename), replacing any previous token file. The temp file is created with `O_EXCL` and
/// `O_NOFOLLOW` so a planted symlink cannot redirect the write.
pub fn write_token_file(path: &Path, token: &str) -> io::Result<()> {
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "token file path has no parent directory",
            )
        })?;
    let name = path.file_name().and_then(|n| n.to_str()).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "token file path has no file name",
        )
    })?;
    let tmp = dir.join(format!(".{name}.tmp-{}", std::process::id()));
    let _ = fs::remove_file(&tmp);
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(&tmp)?;
    let res = (|| {
        f.set_permissions(fs::Permissions::from_mode(0o600))?;
        f.write_all(token.as_bytes())?;
        f.write_all(b"\n")?;
        f.sync_all()?;
        fs::rename(&tmp, path)
    })();
    if res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    res
}

/// Read a bearer token written by [`write_token_file`] (trailing whitespace trimmed).
pub fn read_token_file(path: &Path) -> io::Result<String> {
    Ok(fs::read_to_string(path)?.trim().to_string())
}

/// Constant-time byte-string equality: the running time depends only on the lengths, never on
/// where the first difference is.
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff: u8 = if a.len() == b.len() { 0 } else { 1 };
    let n = a.len().max(b.len());
    for i in 0..n {
        let x = a.get(i).copied().unwrap_or(0);
        let y = b.get(i).copied().unwrap_or(0);
        diff |= std::hint::black_box(x ^ y);
    }
    std::hint::black_box(diff) == 0
}

/// Why the single-instance lock could not be taken.
#[derive(Debug)]
pub enum InstanceLockError {
    /// Another live process holds the lock (its pid, when the pidfile was readable).
    AlreadyRunning(Option<u32>),
    Io(io::Error),
}

impl std::fmt::Display for InstanceLockError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AlreadyRunning(Some(pid)) => {
                write!(f, "another blocksd instance (pid {pid}) is already running")
            }
            Self::AlreadyRunning(None) => write!(f, "another blocksd instance is already running"),
            Self::Io(e) => write!(f, "pidfile error: {e}"),
        }
    }
}

/// Single-instance guard: an advisory `flock` on a pidfile. The lock is released by the kernel
/// when the process exits for any reason, so a stale pidfile never blocks a restart.
pub struct InstanceLock {
    path: PathBuf,
    file: File,
}

impl InstanceLock {
    /// Take the lock at `path` (created 0600) and record this process's pid in it.
    pub fn acquire(path: &Path) -> Result<Self, InstanceLockError> {
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(path)
            .map_err(InstanceLockError::Io)?;
        match file.try_lock() {
            Ok(()) => {}
            Err(std::fs::TryLockError::WouldBlock) => {
                let mut s = String::new();
                let _ = file.read_to_string(&mut s);
                return Err(InstanceLockError::AlreadyRunning(s.trim().parse().ok()));
            }
            Err(std::fs::TryLockError::Error(e)) => return Err(InstanceLockError::Io(e)),
        }
        file.set_len(0).map_err(InstanceLockError::Io)?;
        writeln!(file, "{}", std::process::id()).map_err(InstanceLockError::Io)?;
        file.flush().map_err(InstanceLockError::Io)?;
        Ok(Self {
            path: path.to_path_buf(),
            file,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Remove the pidfile and release the lock (clean shutdown).
    pub fn release(self) {
        let _ = fs::remove_file(&self.path);
        let _ = self.file.unlock();
    }
}

/// Effective uid of the process on the other end of a Unix domain socket.
pub fn peer_uid(stream: &UnixStream) -> io::Result<u32> {
    let fd = stream.as_raw_fd();
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let mut cred = libc::ucred {
            pid: 0,
            uid: 0,
            gid: 0,
        };
        let mut len = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
        // SAFETY: `fd` is a live socket owned by `stream`; `cred` and `len` are valid for writes
        // of the sizes passed.
        let rc = unsafe {
            libc::getsockopt(
                fd,
                libc::SOL_SOCKET,
                libc::SO_PEERCRED,
                (&mut cred as *mut libc::ucred).cast(),
                &mut len,
            )
        };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(cred.uid)
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    {
        let mut uid: libc::uid_t = 0;
        let mut gid: libc::gid_t = 0;
        // SAFETY: `fd` is a live socket owned by `stream`; both out-pointers are valid.
        let rc = unsafe { libc::getpeereid(fd, &mut uid, &mut gid) };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(uid)
    }
}

/// True if a process with this pid exists (signal 0 probe).
pub fn pid_is_alive(pid: u32) -> bool {
    let Ok(pid) = i32::try_from(pid) else {
        return false;
    };
    if pid <= 0 {
        return false;
    }
    // SAFETY: signal 0 performs only the existence/permission check and delivers nothing.
    let rc = unsafe { libc::kill(pid, 0) };
    rc == 0 || io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

static PENDING_SIGNAL: AtomicI32 = AtomicI32::new(0);

extern "C" fn on_termination_signal(sig: libc::c_int) {
    // Async-signal-safe: a single atomic store.
    PENDING_SIGNAL.store(sig, Ordering::SeqCst);
}

/// Install SIGTERM and SIGINT handlers that only record the signal; the daemon main loop polls
/// [`pending_termination_signal`] and performs the cleanup on a normal thread.
pub fn install_termination_handlers() -> io::Result<()> {
    for sig in [libc::SIGTERM, libc::SIGINT] {
        // SAFETY: the handler is an `extern "C"` function that performs one atomic store, which
        // is async-signal-safe; `sigaction` is given fully initialised structures.
        unsafe {
            let mut action: libc::sigaction = std::mem::zeroed();
            action.sa_sigaction = on_termination_signal as extern "C" fn(libc::c_int) as usize;
            libc::sigemptyset(&mut action.sa_mask);
            action.sa_flags = libc::SA_RESTART;
            if libc::sigaction(sig, &action, std::ptr::null_mut()) != 0 {
                return Err(io::Error::last_os_error());
            }
        }
    }
    Ok(())
}

/// The termination signal received since startup, if any.
pub fn pending_termination_signal() -> Option<i32> {
    match PENDING_SIGNAL.load(Ordering::SeqCst) {
        0 => None,
        s => Some(s),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!("blocksd_rt_{tag}_{}", std::process::id()))
    }

    #[test]
    fn token_is_random_hex_and_file_is_0600() {
        let a = generate_token().unwrap();
        let b = generate_token().unwrap();
        assert_eq!(a.len(), 64);
        assert!(a.bytes().all(|c| c.is_ascii_hexdigit()));
        assert_ne!(a, b);

        let dir = tmp("token");
        let _ = fs::remove_dir_all(&dir);
        ensure_private_dir(&dir).unwrap();
        assert_eq!(fs::metadata(&dir).unwrap().mode() & 0o777, 0o700);
        let path = dir.join("http-token");
        write_token_file(&path, &a).unwrap();
        assert_eq!(fs::metadata(&path).unwrap().mode() & 0o777, 0o600);
        assert_eq!(read_token_file(&path).unwrap(), a);
        // Rewriting replaces the old token and keeps the mode.
        write_token_file(&path, &b).unwrap();
        assert_eq!(read_token_file(&path).unwrap(), b);
        assert_eq!(fs::metadata(&path).unwrap().mode() & 0o777, 0o600);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ensure_private_dir_tightens_loose_modes_and_rejects_symlinks() {
        let dir = tmp("loose");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o755)).unwrap();
        ensure_private_dir(&dir).unwrap();
        assert_eq!(fs::metadata(&dir).unwrap().mode() & 0o777, 0o700);

        let link = tmp("link");
        let _ = fs::remove_file(&link);
        std::os::unix::fs::symlink(&dir, &link).unwrap();
        assert!(ensure_private_dir(&link).is_err());
        let _ = fs::remove_file(&link);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn constant_time_eq_is_correct() {
        assert!(constant_time_eq(b"", b""));
        assert!(constant_time_eq(b"abc", b"abc"));
        assert!(!constant_time_eq(b"abc", b"abd"));
        assert!(!constant_time_eq(b"abc", b"abcd"));
        assert!(!constant_time_eq(b"abc", b""));
    }

    #[test]
    fn instance_lock_is_exclusive_and_reports_the_holder() {
        let path = tmp("pid");
        let _ = fs::remove_file(&path);
        let first = InstanceLock::acquire(&path).unwrap();
        match InstanceLock::acquire(&path) {
            Err(InstanceLockError::AlreadyRunning(pid)) => {
                assert_eq!(pid, Some(std::process::id()));
            }
            Err(other) => panic!("expected AlreadyRunning, got {other}"),
            Ok(_) => panic!("second lock must not succeed"),
        }
        first.release();
        assert!(!path.exists());
        // After release the lock can be taken again.
        InstanceLock::acquire(&path).unwrap().release();
    }

    #[test]
    fn peer_uid_of_a_local_socket_pair_is_ours() {
        let (a, _b) = UnixStream::pair().unwrap();
        assert_eq!(peer_uid(&a).unwrap(), current_uid());
    }

    #[test]
    fn pid_liveness_probe() {
        assert!(pid_is_alive(std::process::id()));
        assert!(!pid_is_alive(0));
    }
}
