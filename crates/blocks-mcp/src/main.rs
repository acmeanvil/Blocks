//! `blocks-mcp` stdio binary: runs the Blocks MCP server for AI agents.

use std::io;
use std::path::PathBuf;

use blocks_mcp::McpServer;

fn main() {
    let mut socket_path: Option<PathBuf> = None;
    let mut memory_mb: usize = 1024;

    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--socket" if i + 1 < args.len() => {
                socket_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--memory-mb" if i + 1 < args.len() => {
                memory_mb = args[i + 1].parse().unwrap_or(1024);
                i += 2;
            }
            "--help" | "-h" => {
                eprintln!(
                    "blocks-mcp: Model Context Protocol stdio server for Blocks\n\
                     Usage: blocks-mcp [--socket PATH] [--memory-mb N]"
                );
                return;
            }
            other => {
                eprintln!("unknown flag: {other}");
                std::process::exit(2);
            }
        }
    }

    let mut server = match socket_path {
        Some(p) => McpServer::remote_socket(&p).unwrap_or_else(|e| {
            eprintln!("failed connecting to blocksd at {}: {e}", p.display());
            std::process::exit(1);
        }),
        None => McpServer::local(memory_mb * 1024 * 1024),
    };

    let stdin = io::stdin();
    let stdout = io::stdout();
    if let Err(e) = server.run_stdio(stdin.lock(), stdout.lock()) {
        eprintln!("blocks-mcp stdio error: {e}");
        std::process::exit(1);
    }
}
