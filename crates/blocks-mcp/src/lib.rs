//! `blocks-mcp`: Model Context Protocol (MCP) JSON-RPC 2.0 stdio server exposing Blocks'
//! engineering tools to AI agents:
//! - `blocks_capabilities` (what can be solved, with value keys and units)
//! - `blocks_load_geometry`
//! - `blocks_configure_study`
//! - `blocks_solve` (reports progress, can be cancelled)
//! - `blocks_cancel`
//! - `blocks_probe`
//! - `blocks_compare`
//! - `blocks_drop_study`
//! - `blocks_export_study_bundle` (an inspection folder; nothing imports it)
//!
//! Agent-supplied file paths are confined to the server's workspace roots (see `server`).

pub mod cli;
pub mod server;

pub use server::{
    CallContext, CancelHub, FEATURE_TYPES, MATERIAL_PRESETS, McpServer, TOOL_NAMES, ToolError,
    ToolResult, resolve_material_arg, tool_definitions, units_from_capabilities,
};
