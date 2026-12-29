//! `blocksd` (M3): Out-of-process `Blocks` compute daemon exposing:
//! - JSON-RPC 2.0 over Unix domain socket (control plane)
//! - Local HTTP/1.1 JSON + binary field server (for Sprint's `sprint_verify(mode="blocks")` & WebGPU viewport)
//! - File-backed `mmap` shared-memory ring buffer (zero-copy volumetric field data plane)

pub mod http;
pub mod ipc;
pub mod rpc;
pub mod shm;

pub use http::HttpServerHandle;
pub use ipc::{IpcClient, IpcServerHandle, default_socket_path};
pub use rpc::{DaemonState, RpcError, RpcRequest, RpcResponse};
pub use shm::{ShmFieldDescriptor, ShmPool, read_field_f32};
