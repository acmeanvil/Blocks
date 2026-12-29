//! `blocks` CLI: unified command-line interface for inline engineering analysis,
//! Puzzle ADR 0101 validation/export, `blocksd` serving, and `blocks-mcp` agent integration.

use std::fs;
use std::io;
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use blocks_core::{Aabb, Feature, Physics, SolverSettings, StudySpec};
use blocks_engine::{LoadGeometryRequest, Session, SolveOptions};
use blocks_mcp::{McpServer, resolve_material_arg};
use blocks_puzzle::validate_package;
use blocksd::{DaemonState, HttpServerHandle, IpcServerHandle, ShmPool, default_socket_path};
use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize)]
struct StudyBundleFile {
    geometry: LoadGeometryRequest,
    study: StudyFileSpec,
    #[serde(default)]
    solve_options: SolveOptions,
    #[serde(default)]
    export_puzzle_dir: Option<PathBuf>,
    #[serde(default = "default_true")]
    write_vti: bool,
}

#[derive(Deserialize)]
struct StudyFileSpec {
    name: String,
    physics: Physics,
    #[serde(default)]
    solid_material: Option<Value>,
    #[serde(default)]
    fluid_material: Option<Value>,
    #[serde(default)]
    features: Vec<Feature>,
    #[serde(default)]
    settings: SolverSettings,
    #[serde(default)]
    fluid_domain_min_m: Option<[f32; 3]>,
    #[serde(default)]
    fluid_domain_max_m: Option<[f32; 3]>,
}

fn default_true() -> bool {
    true
}

fn print_help() {
    eprintln!(
        "blocks v{} — Fast inline engineering analysis engine (Structural, Thermal, LBM Fluids, CHT)\n\n\
         Usage:\n\
           blocks info                                        Show compute backend & material presets\n\
           blocks solve <study.json>                          Run a declarative JSON study bundle\n\
           blocks check-package <dir>                         Validate a Puzzle ADR 0101 Design Package\n\
           blocks mcp [--socket PATH] [--memory-mb N]         Start MCP stdio server for AI agents\n\
           blocks serve [--socket PATH] [--http HOST:PORT]    Run the persistent blocksd daemon",
        env!("CARGO_PKG_VERSION")
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        print_help();
        return;
    }

    match args[0].as_str() {
        "info" => {
            let sess = Session::new(512 * 1024 * 1024);
            let info = serde_json::json!({
                "version": env!("CARGO_PKG_VERSION"),
                "backend": sess.backend_name(),
                "default_socket": default_socket_path(),
                "material_presets": [
                    "structural_steel",
                    "aluminum_6061_t6",
                    "titanium_ti6al4v",
                    "copper",
                    "air_20c",
                    "water_20c"
                ],
                "physics": [
                    "solid_mechanics",
                    "heat_transfer",
                    "fluid_flow",
                    "conjugate_heat_transfer"
                ]
            });
            println!("{}", serde_json::to_string_pretty(&info).unwrap());
        }
        "solve" => {
            let Some(path) = args.get(1) else {
                eprintln!("Usage: blocks solve <study.json>");
                std::process::exit(2);
            };
            let raw = fs::read_to_string(path).unwrap_or_else(|e| {
                eprintln!("failed to read {path}: {e}");
                std::process::exit(1);
            });
            let bundle: StudyBundleFile = serde_json::from_str(&raw).unwrap_or_else(|e| {
                eprintln!("invalid study JSON {path}: {e}");
                std::process::exit(1);
            });
            let solid_material = bundle
                .study
                .solid_material
                .as_ref()
                .map(resolve_material_arg)
                .transpose()
                .unwrap_or_else(|e| {
                    eprintln!("invalid solid_material: {e}");
                    std::process::exit(1);
                });
            let fluid_material = bundle
                .study
                .fluid_material
                .as_ref()
                .map(resolve_material_arg)
                .transpose()
                .unwrap_or_else(|e| {
                    eprintln!("invalid fluid_material: {e}");
                    std::process::exit(1);
                });
            let spec = StudySpec {
                name: bundle.study.name,
                physics: bundle.study.physics,
                solid_material,
                fluid_material,
                features: bundle.study.features,
                settings: bundle.study.settings,
            };
            let dom = match (
                bundle.study.fluid_domain_min_m,
                bundle.study.fluid_domain_max_m,
            ) {
                (Some(mn), Some(mx)) => Some(Aabb::new(mn, mx)),
                _ => None,
            };

            let mut sess = Session::new(1024 * 1024 * 1024);
            let model = sess.load_geometry(bundle.geometry).unwrap_or_else(|e| {
                eprintln!("geometry load failed: {e}");
                std::process::exit(1);
            });
            let study = sess
                .configure_study(&model.model_id, spec, dom)
                .unwrap_or_else(|e| {
                    eprintln!("study configure failed: {e}");
                    std::process::exit(1);
                });
            let summary = sess
                .solve(&study.study_id, bundle.solve_options, None)
                .unwrap_or_else(|e| {
                    eprintln!("solve failed: {e}");
                    std::process::exit(1);
                });
            let exported = bundle.export_puzzle_dir.as_ref().map(|dir| {
                sess.export_puzzle(&study.study_id, dir, None, bundle.write_vti)
                    .unwrap_or_else(|e| {
                        eprintln!("puzzle export failed: {e}");
                        std::process::exit(1);
                    })
            });
            let out = serde_json::json!({
                "model": model,
                "solve": summary,
                "exported_puzzle": exported
            });
            println!("{}", serde_json::to_string_pretty(&out).unwrap());
        }
        "check-package" => {
            let Some(dir) = args.get(1) else {
                eprintln!("Usage: blocks check-package <dir>");
                std::process::exit(2);
            };
            match validate_package(&PathBuf::from(dir)) {
                Ok(manifest) => {
                    println!("{}", serde_json::to_string_pretty(&manifest).unwrap());
                }
                Err(e) => {
                    eprintln!("invalid ADR 0101 package: {e}");
                    std::process::exit(1);
                }
            }
        }
        "mcp" => {
            let mut socket_path: Option<PathBuf> = None;
            let mut memory_mb: usize = 1024;
            let mut i = 1;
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
                    _ => i += 1,
                }
            }
            let mut server = match socket_path {
                Some(p) => McpServer::remote_socket(&p).unwrap_or_else(|e| {
                    eprintln!("failed connecting to blocksd: {e}");
                    std::process::exit(1);
                }),
                None => McpServer::local(memory_mb * 1024 * 1024),
            };
            let stdin = io::stdin();
            let stdout = io::stdout();
            if let Err(e) = server.run_stdio(stdin.lock(), stdout.lock()) {
                eprintln!("mcp error: {e}");
                std::process::exit(1);
            }
        }
        "serve" => {
            let mut socket_path = default_socket_path();
            let mut http_addr: Option<String> = Some("127.0.0.1:27184".into());
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--socket" if i + 1 < args.len() => {
                        socket_path = PathBuf::from(&args[i + 1]);
                        i += 2;
                    }
                    "--http" if i + 1 < args.len() => {
                        http_addr = if args[i + 1] == "none" {
                            None
                        } else {
                            Some(args[i + 1].clone())
                        };
                        i += 2;
                    }
                    _ => i += 1,
                }
            }
            let shm_path =
                std::env::temp_dir().join(format!("blocks-shm-{}.bin", std::process::id()));
            let sess = Session::new(1024 * 1024 * 1024);
            let backend = sess.backend_name();
            let shm = ShmPool::create(&shm_path, 64 * 1024 * 1024).unwrap();
            let state = DaemonState::new(sess, shm);
            let _ipc = IpcServerHandle::spawn(&socket_path, Arc::clone(&state)).unwrap();
            let _http = http_addr
                .as_deref()
                .map(|a| HttpServerHandle::spawn(a, Arc::clone(&state)).unwrap());
            eprintln!(
                "blocks serve ready (backend: {backend}, socket: {}, http: {})",
                socket_path.display(),
                _http
                    .as_ref()
                    .map(|h| h.addr().to_string())
                    .unwrap_or_else(|| "disabled".into())
            );
            loop {
                thread::sleep(Duration::from_secs(1));
            }
        }
        other => {
            eprintln!("unknown subcommand '{other}'");
            print_help();
            std::process::exit(2);
        }
    }
}
