//! `blocks` CLI: unified command-line interface for inline engineering analysis,
//! design-package validation (geometry input), study-bundle export for inspection, `blocksd`
//! serving, and `blocks-mcp` agent integration.
//!
//! A study bundle is a folder for inspecting a result (ParaView, a spreadsheet, a script). It is
//! not an import format for any other application; the route to high-fidelity analysis is
//! Sprint's native project export.
//!
//! `blocks serve` and `blocks mcp` are thin wrappers over the same implementations the
//! `blocksd` and `blocks-mcp` binaries use, so there is exactly one daemon and one MCP server.

use std::fs;
use std::path::PathBuf;

use blocks_core::{Aabb, Feature, Physics, SolverSettings, StudySpec};
use blocks_engine::{LoadGeometryRequest, Session, SolveOptions};
use blocks_mcp::resolve_material_arg;
use blocks_puzzle::{ExportPolicy, check_export_destination, validate_package};
use blocksd::daemon::{self, ParsedArgs};
use blocksd::fields::{ResultsDestination, export_results, list_study_fields};
use blocksd::paths::{ContainedExport, export_contained};
use blocksd::{default_runtime_dir, default_socket_path, default_token_path};
use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StudyBundleFile {
    geometry: LoadGeometryRequest,
    study: StudyFileSpec,
    #[serde(default)]
    solve_options: SolveOptions,
    /// Folder to write the study bundle (inspection export) into.
    #[serde(default)]
    export_bundle_dir: Option<PathBuf>,
    #[serde(default = "default_true")]
    write_vti: bool,
    /// Folder to write every result field into as `results.vti` + `results.json` (units
    /// recorded in both). `--export-results <dir>` on the command line overrides it.
    #[serde(default)]
    export_results_dir: Option<PathBuf>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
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
           blocks info                                   Show compute backend, runtime paths & material presets\n\
           blocks solve <study.json> [--overwrite-export] [--export-results <dir>]\n\
                                                         Run a declarative JSON study file\n\
           blocks check-package <dir>                    Validate a design package used as geometry input\n\
           blocks mcp [options]                          Start the MCP stdio server (see: blocks mcp --help)\n\
           blocks serve [options]                        Run the blocksd daemon (see: blocks serve --help)\n\n\
         `export_bundle_dir` in a study file writes a study bundle: a folder for inspecting the\n\
         result (ParaView VTI, CSV, JSON). No application imports it; hand a design to a\n\
         high-fidelity solver through Sprint's native project export.\n\n\
         `--export-results <dir>` (or `export_results_dir` in the study file) writes every result\n\
         field of the solved study to <dir>/results.vti (VTK XML ImageData, one array per field,\n\
         each with its SI unit) and <dir>/results.json (field names, units, kinds and ranges).\n\
         Existing results files are only replaced with --overwrite-export.",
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
                "api_version": blocksd::rpc::API_VERSION,
                "capabilities_hash": blocksd::capabilities_hash(),
                "capabilities": blocksd::capabilities_document(),
                "backend": sess.backend_name(),
                "runtime_dir": default_runtime_dir(),
                "default_socket": default_socket_path(),
                "default_token_file": default_token_path(),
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
            let mut path: Option<&String> = None;
            let mut overwrite_export = false;
            let mut results_dir_flag: Option<PathBuf> = None;
            let mut rest = args[1..].iter();
            while let Some(a) = rest.next() {
                match a.as_str() {
                    "--overwrite-export" => overwrite_export = true,
                    "--export-results" => match rest.next() {
                        Some(dir) if !dir.starts_with("--") => {
                            results_dir_flag = Some(PathBuf::from(dir));
                        }
                        _ => {
                            eprintln!("--export-results needs a directory");
                            std::process::exit(2);
                        }
                    },
                    flag if flag.starts_with("--") => {
                        eprintln!("unknown flag for blocks solve: {flag}");
                        std::process::exit(2);
                    }
                    _ if path.is_none() => path = Some(a),
                    extra => {
                        eprintln!("unexpected argument for blocks solve: {extra}");
                        std::process::exit(2);
                    }
                }
            }
            let Some(path) = path else {
                eprintln!(
                    "Usage: blocks solve <study.json> [--overwrite-export] [--export-results <dir>]"
                );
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
                (None, None) => None,
                _ => {
                    eprintln!("fluid_domain_min_m and fluid_domain_max_m must be given together");
                    std::process::exit(1);
                }
            };

            // Resolve and check the export destination before spending time on the solve.
            let export_dest = bundle.export_bundle_dir.as_ref().map(|dir| {
                let abs = std::path::absolute(dir).unwrap_or_else(|e| {
                    eprintln!("invalid export_bundle_dir {}: {e}", dir.display());
                    std::process::exit(1);
                });
                if let Err(e) = check_export_destination(
                    &abs,
                    ExportPolicy {
                        overwrite_existing: overwrite_export,
                    },
                ) {
                    eprintln!(
                        "study bundle export refused: {e} (pass --overwrite-export to allow it)"
                    );
                    std::process::exit(1);
                }
                ContainedExport {
                    out_dir: abs,
                    overwrite: overwrite_export,
                }
            });

            // The same for the results export: refuse an occupied destination up front.
            let results_dest = results_dir_flag
                .or(bundle.export_results_dir.clone())
                .map(|dir| {
                    let abs = std::path::absolute(&dir).unwrap_or_else(|e| {
                        eprintln!("invalid results directory {}: {e}", dir.display());
                        std::process::exit(1);
                    });
                    if !overwrite_export {
                        for file in [blocksd::fields::RESULTS_VTI, blocksd::fields::RESULTS_JSON] {
                            if abs.join(file).exists() {
                                eprintln!(
                                    "results export refused: {} already exists (pass --overwrite-export to replace it)",
                                    abs.join(file).display()
                                );
                                std::process::exit(1);
                            }
                        }
                    }
                    ResultsDestination {
                        out_dir: abs,
                        overwrite: overwrite_export,
                    }
                });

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
            let exported = export_dest.as_ref().map(|dest| {
                export_contained(&sess, dest, &study.study_id, None, bundle.write_vti)
                    .unwrap_or_else(|e| {
                        eprintln!("study bundle export failed: {e}");
                        std::process::exit(1);
                    })
            });
            let fields = list_study_fields(&sess, &study.study_id).unwrap_or_else(|e| {
                eprintln!("listing result fields failed: {e}");
                std::process::exit(1);
            });
            let results = results_dest.as_ref().map(|dest| {
                export_results(&sess, &study.study_id, dest).unwrap_or_else(|e| {
                    let msg = match e {
                        blocksd::paths::ContainedOpError::Denied(d) => d.0,
                        blocksd::paths::ContainedOpError::Engine(b) => b.to_string(),
                    };
                    eprintln!("results export failed: {msg}");
                    std::process::exit(1);
                })
            });
            let out = serde_json::json!({
                "model": model,
                "solve": summary,
                "result_fields": fields.fields,
                "study_bundle": exported,
                "results": results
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
                    eprintln!("invalid design package: {e}");
                    std::process::exit(1);
                }
            }
        }
        "mcp" => std::process::exit(blocks_mcp::cli::run("blocks mcp", &args[1..])),
        "serve" => match daemon::parse_args(&args[1..]) {
            Ok(ParsedArgs::Help) => println!("{}", daemon::usage("blocks serve")),
            Ok(ParsedArgs::Run(config)) => {
                std::process::exit(daemon::run("blocks serve", *config));
            }
            Err(e) => {
                eprintln!("blocks serve: {e}\n\n{}", daemon::usage("blocks serve"));
                std::process::exit(2);
            }
        },
        other => {
            eprintln!("unknown subcommand '{other}'");
            print_help();
            std::process::exit(2);
        }
    }
}
