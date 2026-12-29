//! `blocks-mcp` (M3): Model Context Protocol (MCP) JSON-RPC 2.0 stdio server exposing
//! Blocks' 6 compact engineering tools to AI agents alongside Clay, Sprint, and Puzzle:
//! - `blocks_load_geometry`
//! - `blocks_configure_study`
//! - `blocks_solve`
//! - `blocks_probe`
//! - `blocks_compare`
//! - `blocks_export_puzzle`

pub mod server;

pub use server::{McpServer, resolve_material_arg, tool_definitions};
