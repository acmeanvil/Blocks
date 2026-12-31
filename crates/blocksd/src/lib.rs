//! `blocksd` (M3): out-of-process `Blocks` compute daemon exposing
//! - JSON-RPC 2.0 over a same-user Unix domain socket (control plane), and
//! - an authenticated loopback HTTP/1.1 JSON + binary field server (Sprint's
//!   `sprint_verify(mode="blocks")`, field overlays, asynchronous jobs).
//!
//! The file-backed shared-memory field ring that used to live here was removed: no client used
//! it and it was unsafe (see `rpc::RpcFailure::removed`). Fields are served over HTTP.

// The daemon is Unix-only today. This is a deliberate refusal rather than a silent degradation:
// the bearer-token file, the runtime directory and the instance lock are protected with POSIX
// owner-only modes, `O_NOFOLLOW`, uid checks and `flock`; token bytes come from `/dev/urandom`;
// shutdown uses `sigaction`; the control plane is a peer-uid-checked Unix socket. An HTTP-only
// Windows build would need ACL-protected token storage, `BCryptGenRandom`, a named mutex and a
// console control handler. None of that exists, and a token file written with default ACLs would
// be a security regression. See `docs/06-architecture-specification.md`, "Not implemented".
#[cfg(not(unix))]
compile_error!(
    "blocksd supports Unix targets only (macOS, Linux): its token file, runtime directory, \
     instance lock, signal handling and IPC socket rely on POSIX primitives. An HTTP-only Windows \
     port is not implemented; see docs/06-architecture-specification.md (Not implemented / roadmap)."
);

pub mod daemon;
pub mod fields;
pub mod http;
pub mod ipc;
pub mod jobs;
pub mod log;
pub mod paths;
pub mod rpc;
pub mod runtime;
pub mod schema;

pub use daemon::{DaemonConfig, ParsedArgs, parse_args, run};
pub use http::{HttpConfig, HttpServerHandle};
pub use ipc::{IpcCallError, IpcClient, IpcConfig, IpcServerHandle, default_socket_path};
pub use paths::{PathDenied, WorkspaceRoots};
pub use rpc::{
    API_VERSION, DaemonState, ErrorBody, RpcError, RpcFailure, RpcRequest, RpcResponse,
    SprintVerifyRequest, StateConfig, capabilities_document, capabilities_hash,
};
pub use runtime::{default_runtime_dir, default_token_path};
