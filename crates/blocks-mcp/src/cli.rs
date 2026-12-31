//! Command-line handling shared by the `blocks-mcp` binary and `blocks mcp`.

use std::path::PathBuf;

use blocksd::paths::{ENV_WORKSPACE_ROOTS, WorkspaceRoots};

use crate::McpServer;

/// Parsed `blocks-mcp` / `blocks mcp` options.
#[derive(Clone, Debug, PartialEq)]
pub struct McpArgs {
    /// Connect to a running `blocksd` on this socket instead of using an in-process session.
    pub socket_path: Option<PathBuf>,
    pub memory_mb: usize,
    /// `--workspace-root` values (combined with `BLOCKS_WORKSPACE_ROOTS`).
    pub workspace_roots: Vec<PathBuf>,
}

/// Result of parsing the command line.
#[derive(Clone, Debug, PartialEq)]
pub enum ParsedMcpArgs {
    Run(McpArgs),
    Help,
}

pub fn usage(program: &str) -> String {
    format!(
        "{program}: Model Context Protocol stdio server for Blocks\n\
         \n\
         Usage: {program} [--socket PATH] [--memory-mb N] [--workspace-root DIR]...\n\
         \n\
         \x20 --socket PATH         use a running blocksd on this Unix socket (default: in-process engine)\n\
         \x20 --memory-mb N         in-process engine memory budget in MiB (default: 1024)\n\
         \x20 --workspace-root DIR  allow tool file paths inside DIR (repeatable; also\n\
         \x20                       ${ENV_WORKSPACE_ROOTS}, ':'-separated).\n\
         \x20                       Default when neither is given: the current working directory.\n\
         \n\
         File paths in tool calls (source.path, source.dir, out_dir) must be inside a workspace\n\
         root and may not contain '..'. Relative paths resolve against the working directory."
    )
}

/// Parse MCP server flags. Unknown flags, missing values and unparsable numbers are errors.
pub fn parse_args(args: &[String]) -> Result<ParsedMcpArgs, String> {
    let mut out = McpArgs {
        socket_path: None,
        memory_mb: 1024,
        workspace_roots: Vec::new(),
    };
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--help" | "-h" => return Ok(ParsedMcpArgs::Help),
            "--socket" | "--memory-mb" | "--workspace-root" => {}
            other => return Err(format!("unknown flag: {other}")),
        }
        let value = args
            .get(i + 1)
            .filter(|v| !v.is_empty())
            .ok_or_else(|| format!("flag {flag} requires a value"))?;
        match flag {
            "--socket" => out.socket_path = Some(PathBuf::from(value)),
            "--workspace-root" => out.workspace_roots.push(PathBuf::from(value)),
            _ => {
                let mb: usize = value.parse().map_err(|_| {
                    format!("invalid value '{value}' for --memory-mb: expected a positive integer")
                })?;
                if mb == 0 || mb.checked_mul(1024 * 1024).is_none() {
                    return Err(format!(
                        "invalid value '{value}' for --memory-mb: must be greater than zero and fit in memory"
                    ));
                }
                out.memory_mb = mb;
            }
        }
        i += 2;
    }
    Ok(ParsedMcpArgs::Run(out))
}

/// Workspace roots for an MCP server process: `BLOCKS_WORKSPACE_ROOTS` plus `--workspace-root`
/// flags; if neither names any directory, the current working directory. Relative tool paths
/// resolve against the working directory when it lies inside a root.
pub fn resolve_workspace_roots(flags: &[PathBuf]) -> Result<WorkspaceRoots, String> {
    let cwd = std::env::current_dir()
        .map_err(|e| format!("cannot determine the working directory: {e}"))?;
    let configured = WorkspaceRoots::from_env_and_flags(flags)?;
    let roots = if configured.is_empty() {
        WorkspaceRoots::new([&cwd])?
    } else {
        configured
    };
    Ok(match roots.clone().with_relative_base(&cwd) {
        Ok(with_base) => with_base,
        // The working directory is outside every root: relative paths stay refused.
        Err(_) => roots,
    })
}

/// Build the server described by `args`.
pub fn build_server(args: &McpArgs) -> Result<McpServer, String> {
    let roots = resolve_workspace_roots(&args.workspace_roots)?;
    let server = match &args.socket_path {
        Some(p) => McpServer::remote_socket(p)
            .map_err(|e| format!("failed connecting to blocksd at {}: {e}", p.display()))?,
        None => McpServer::local(args.memory_mb * 1024 * 1024),
    };
    Ok(server.with_workspace_roots(roots))
}

/// Entry point shared by both binaries: parse, build, serve stdio. Returns the exit code.
pub fn run(program: &str, args: &[String]) -> i32 {
    let parsed = match parse_args(args) {
        Ok(ParsedMcpArgs::Help) => {
            println!("{}", usage(program));
            return 0;
        }
        Ok(ParsedMcpArgs::Run(a)) => a,
        Err(e) => {
            eprintln!("{program}: {e}\n\n{}", usage(program));
            return 2;
        }
    };
    let mut server = match build_server(&parsed) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{program}: {e}");
            return 1;
        }
    };
    // Owned handles (not locks): the server reads input on a second thread.
    let stdin = std::io::BufReader::new(std::io::stdin());
    let stdout = std::io::stdout();
    if let Err(e) = server.run_stdio(stdin, stdout) {
        eprintln!("{program}: stdio error: {e}");
        return 1;
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn flags_are_parsed_strictly() {
        assert_eq!(
            parse_args(&args(&[
                "--socket",
                "/s",
                "--memory-mb",
                "64",
                "--workspace-root",
                "/a"
            ]))
            .unwrap(),
            ParsedMcpArgs::Run(McpArgs {
                socket_path: Some(PathBuf::from("/s")),
                memory_mb: 64,
                workspace_roots: vec![PathBuf::from("/a")],
            })
        );
        assert_eq!(parse_args(&args(&["-h"])).unwrap(), ParsedMcpArgs::Help);
        for bad in [
            vec!["--memory-mb", "abc"],
            vec!["--memory-mb", "0"],
            vec!["--memory-mb", "-3"],
            vec!["--memory-mb"],
            vec!["--socket"],
            vec!["--bogus"],
            vec!["stray"],
        ] {
            assert!(parse_args(&args(&bad)).is_err(), "{bad:?} must be rejected");
        }
    }

    #[test]
    fn explicit_roots_are_validated() {
        assert!(resolve_workspace_roots(&[PathBuf::from("/definitely/not/here")]).is_err());
        let tmp = std::env::temp_dir();
        let roots = resolve_workspace_roots(std::slice::from_ref(&tmp)).unwrap();
        assert!(
            roots
                .roots()
                .contains(&std::fs::canonicalize(&tmp).unwrap())
        );
    }
}
