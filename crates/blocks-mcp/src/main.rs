//! `blocks-mcp` stdio binary: runs the Blocks MCP server for AI agents.

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    std::process::exit(blocks_mcp::cli::run("blocks-mcp", &args));
}
