//! MCP JSON-RPC 2.0 protocol implementation & tool dispatcher.

use std::io::{BufRead, Write};
use std::path::PathBuf;

use blocks_core::{Aabb, BlocksError, Feature, Material, Physics, Result, SolverSettings, StudySpec};
use blocks_engine::{LoadGeometryRequest, ProbeQuery, Session, SolveOptions};
use blocksd::IpcClient;
use serde::Deserialize;
use serde_json::{Value, json};

pub const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

enum Backend {
    Local(Session),
    Remote(IpcClient),
}

/// Stateful MCP server speaking newline-delimited JSON-RPC 2.0 over stdio (or in-memory for tests).
pub struct McpServer {
    backend: Backend,
}

impl McpServer {
    /// Start an in-process MCP server with its own persistent `blocks_engine::Session`.
    pub fn local(memory_budget_bytes: usize) -> Self {
        Self {
            backend: Backend::Local(Session::new(memory_budget_bytes)),
        }
    }

    /// Connect the MCP server to an existing `blocksd` Unix domain socket.
    pub fn remote_socket(socket_path: impl AsRef<std::path::Path>) -> Result<Self> {
        let client = IpcClient::connect(socket_path)?;
        Ok(Self {
            backend: Backend::Remote(client),
        })
    }

    /// Run the blocking stdio MCP event loop until EOF.
    pub fn run_stdio<R: BufRead, W: Write>(&mut self, reader: R, mut writer: W) -> std::io::Result<()> {
        for line in reader.lines() {
            let line = line?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(resp) = self.handle_json_line(trimmed) {
                let s = serde_json::to_string(&resp).unwrap_or_else(|_| "{}".into());
                writeln!(writer, "{s}")?;
                writer.flush()?;
            }
        }
        Ok(())
    }

    /// Process one JSON-RPC 2.0 message; returns `None` for notifications (no `id`).
    pub fn handle_json_line(&mut self, line: &str) -> Option<Value> {
        let req: Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(e) => {
                return Some(json!({
                    "jsonrpc": "2.0",
                    "id": null,
                    "error": { "code": -32700, "message": format!("parse error: {e}") }
                }));
            }
        };

        let id = req.get("id").cloned();
        let method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");
        let params = req.get("params").cloned().unwrap_or(Value::Null);

        // Notifications have no id and expect no reply.
        let id = id?;

        let result = match method {
            "initialize" => Ok(json!({
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {
                    "tools": { "listChanged": false }
                },
                "serverInfo": {
                    "name": "blocks-mcp",
                    "version": env!("CARGO_PKG_VERSION")
                }
            })),
            "ping" => Ok(json!({})),
            "tools/list" => Ok(json!({ "tools": tool_definitions() })),
            "tools/call" => {
                let name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
                match self.call_tool(name, args) {
                    Ok(payload) => {
                        let text = serde_json::to_string_pretty(&payload).unwrap_or_default();
                        Ok(json!({
                            "content": [{ "type": "text", "text": text }],
                            "structuredContent": payload,
                            "isError": false
                        }))
                    }
                    Err(e) => {
                        let err_obj = json!({
                            "error_code": e.code(),
                            "message": e.to_string()
                        });
                        Ok(json!({
                            "content": [{ "type": "text", "text": serde_json::to_string_pretty(&err_obj).unwrap() }],
                            "structuredContent": err_obj,
                            "isError": true
                        }))
                    }
                }
            }
            other => Err(BlocksError::InvalidParameter(format!(
                "unsupported MCP method '{other}'"
            ))),
        };

        Some(match result {
            Ok(res) => json!({ "jsonrpc": "2.0", "id": id, "result": res }),
            Err(e) => json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32601, "message": e.to_string() }
            }),
        })
    }

    /// Execute one of the 6 Blocks MCP tools and return compact structured JSON.
    pub fn call_tool(&mut self, name: &str, args: Value) -> Result<Value> {
        match name {
            "blocks_load_geometry" => {
                let req: LoadGeometryRequest = serde_json::from_value(args).map_err(|e| {
                    BlocksError::InvalidParameter(format!("invalid blocks_load_geometry args: {e}"))
                })?;
                match &mut self.backend {
                    Backend::Local(sess) => to_val(sess.load_geometry(req)?),
                    Backend::Remote(cli) => cli.call("load_geometry", to_val(req)?),
                }
            }
            "blocks_configure_study" => {
                #[derive(Deserialize)]
                struct Args {
                    model_id: String,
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
                let a: Args = serde_json::from_value(args).map_err(|e| {
                    BlocksError::InvalidParameter(format!(
                        "invalid blocks_configure_study args: {e}"
                    ))
                })?;
                let solid_material = a
                    .solid_material
                    .as_ref()
                    .map(resolve_material_arg)
                    .transpose()?;
                let fluid_material = a
                    .fluid_material
                    .as_ref()
                    .map(resolve_material_arg)
                    .transpose()?;
                let spec = StudySpec {
                    name: a.name,
                    physics: a.physics,
                    solid_material,
                    fluid_material,
                    features: a.features,
                    settings: a.settings,
                };
                let dom = match (a.fluid_domain_min_m, a.fluid_domain_max_m) {
                    (Some(mn), Some(mx)) => Some(Aabb::new(mn, mx)),
                    _ => None,
                };
                match &mut self.backend {
                    Backend::Local(sess) => to_val(sess.configure_study(&a.model_id, spec, dom)?),
                    Backend::Remote(cli) => cli.call(
                        "configure_study",
                        json!({
                            "model_id": a.model_id,
                            "spec": spec,
                            "fluid_domain_min_m": a.fluid_domain_min_m,
                            "fluid_domain_max_m": a.fluid_domain_max_m,
                        }),
                    ),
                }
            }
            "blocks_solve" => {
                #[derive(Deserialize)]
                struct Args {
                    study_id: String,
                    #[serde(default)]
                    voxel_size_m: Option<f32>,
                    #[serde(default)]
                    modal_modes: usize,
                    #[serde(default)]
                    fluid_max_steps: Option<usize>,
                    #[serde(default)]
                    fluid_sequenced: bool,
                    #[serde(default)]
                    enable_sbm: bool,
                    #[serde(default)]
                    enable_agfem: bool,
                    #[serde(default)]
                    refine_hotspots: usize,
                }
                let a: Args = serde_json::from_value(args).map_err(|e| {
                    BlocksError::InvalidParameter(format!("invalid blocks_solve args: {e}"))
                })?;
                let opts = SolveOptions {
                    voxel_size_m: a.voxel_size_m,
                    modal_modes: a.modal_modes,
                    fluid_max_steps: a.fluid_max_steps,
                    fluid_sequenced: a.fluid_sequenced,
                    enable_sbm: a.enable_sbm,
                    enable_agfem: a.enable_agfem,
                    refine_hotspots: a.refine_hotspots,
                };
                match &mut self.backend {
                    Backend::Local(sess) => to_val(sess.solve(&a.study_id, opts, None)?),
                    Backend::Remote(cli) => {
                        cli.call("solve", json!({ "study_id": a.study_id, "options": opts }))
                    }
                }
            }
            "blocks_probe" => {
                #[derive(Deserialize)]
                struct Args {
                    study_id: String,
                    #[serde(default)]
                    points_m: Vec<[f32; 3]>,
                    #[serde(default)]
                    regions: Vec<String>,
                    #[serde(default)]
                    top_k_hotspots: usize,
                }
                let a: Args = serde_json::from_value(args).map_err(|e| {
                    BlocksError::InvalidParameter(format!("invalid blocks_probe args: {e}"))
                })?;
                let query = ProbeQuery {
                    points_m: a.points_m,
                    regions: a.regions,
                    top_k_hotspots: a.top_k_hotspots,
                };
                match &mut self.backend {
                    Backend::Local(sess) => to_val(sess.probe(&a.study_id, query)?),
                    Backend::Remote(cli) => {
                        cli.call("probe", json!({ "study_id": a.study_id, "query": query }))
                    }
                }
            }
            "blocks_compare" => {
                #[derive(Deserialize)]
                struct Args {
                    study_a: String,
                    study_b: String,
                }
                let a: Args = serde_json::from_value(args).map_err(|e| {
                    BlocksError::InvalidParameter(format!("invalid blocks_compare args: {e}"))
                })?;
                match &mut self.backend {
                    Backend::Local(sess) => to_val(sess.compare(&a.study_a, &a.study_b)?),
                    Backend::Remote(cli) => cli.call(
                        "compare",
                        json!({ "study_a": a.study_a, "study_b": a.study_b }),
                    ),
                }
            }
            "blocks_export_puzzle" => {
                #[derive(Deserialize)]
                struct Args {
                    study_id: String,
                    out_dir: PathBuf,
                    #[serde(default)]
                    design_name: Option<String>,
                    #[serde(default = "default_true")]
                    write_vti: bool,
                }
                let a: Args = serde_json::from_value(args).map_err(|e| {
                    BlocksError::InvalidParameter(format!("invalid blocks_export_puzzle args: {e}"))
                })?;
                match &mut self.backend {
                    Backend::Local(sess) => to_val(sess.export_puzzle(
                        &a.study_id,
                        &a.out_dir,
                        a.design_name.as_deref(),
                        a.write_vti,
                    )?),
                    Backend::Remote(cli) => cli.call(
                        "export_puzzle",
                        json!({
                            "study_id": a.study_id,
                            "out_dir": a.out_dir,
                            "design_name": a.design_name,
                            "write_vti": a.write_vti,
                        }),
                    ),
                }
            }
            other => Err(BlocksError::InvalidParameter(format!(
                "unknown MCP tool '{other}'"
            ))),
        }
    }
}

/// Resolve either a built-in material preset name (e.g. `"aluminum_6061_t6"`, `"structural_steel"`,
/// `"copper"`, `"air_20c"`, `"water_20c"`) or an explicit SI `Material` JSON object.
pub fn resolve_material_arg(val: &Value) -> Result<Material> {
    if let Some(name) = val.as_str() {
        return match name.to_ascii_lowercase().as_str() {
            "steel" | "structural_steel" | "structural steel" => Ok(Material::structural_steel()),
            "aluminum" | "aluminium" | "aluminum_6061_t6" | "6061-t6" | "6061-t6 aluminum" => {
                Ok(Material::aluminum_6061_t6())
            }
            "titanium" | "ti6al4v" | "titanium_ti6al4v" => Ok(Material::titanium_ti6al4v()),
            "copper" | "cu" => Ok(Material::copper()),
            "air" | "air_20c" => Ok(Material::air_20c()),
            "water" | "water_20c" => Ok(Material::water_20c()),
            other => Err(BlocksError::InvalidParameter(format!(
                "unknown material preset '{other}' (expected structural_steel, aluminum_6061_t6, titanium_ti6al4v, copper, air_20c, water_20c, or a Material JSON object)"
            ))),
        };
    }
    serde_json::from_value(val.clone())
        .map_err(|e| BlocksError::InvalidParameter(format!("invalid material object: {e}")))
}

fn default_true() -> bool {
    true
}

fn to_val<T: serde::Serialize>(v: T) -> Result<Value> {
    serde_json::to_value(v)
        .map_err(|e| BlocksError::InvalidParameter(format!("JSON serialization error: {e}")))
}

/// JSON Schema declarations for all 6 Blocks MCP tools.
pub fn tool_definitions() -> Vec<Value> {
    vec![
        json!({
            "name": "blocks_load_geometry",
            "description": "Load a Fidget/Clay Rhai SDF script, STL/3MF file, Sprint face-tagged mesh, Puzzle ADR 0101 Design Package, or primitive into Blocks. Returns model_id, bounds, named regions, and auto-recommended voxel spacing.",
            "inputSchema": {
                "type": "object",
                "required": ["name", "source"],
                "properties": {
                    "name": { "type": "string" },
                    "source": { "type": "object", "description": "Tagged union on 'kind': rhai | stl_file | three_mf_file | design_package | sprint_mesh | box | sphere | cylinder" },
                    "target_voxels": { "type": "integer", "minimum": 1000 }
                }
            }
        }),
        json!({
            "name": "blocks_configure_study",
            "description": "Configure a structural, thermal, fluid, or CHT study on a loaded model using Puzzle's exact catalog feature names and SI units. Materials accept preset strings (structural_steel, aluminum_6061_t6, titanium_ti6al4v, copper, air_20c, water_20c) or full SI Material objects.",
            "inputSchema": {
                "type": "object",
                "required": ["model_id", "name", "physics"],
                "properties": {
                    "model_id": { "type": "string" },
                    "name": { "type": "string" },
                    "physics": { "type": "string", "enum": ["solid_mechanics", "heat_transfer", "fluid_flow", "conjugate_heat_transfer"] },
                    "solid_material": {},
                    "fluid_material": {},
                    "features": { "type": "array", "items": { "type": "object" } },
                    "settings": { "type": "object" },
                    "fluid_domain_min_m": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                    "fluid_domain_max_m": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 }
                }
            }
        }),
        json!({
            "name": "blocks_solve",
            "description": "Run (or warm-start re-solve) a configured Blocks study. Returns compact engineering scalar estimates, top-K EntityRef-mapped hotspots, solve latency, and an honest +/-20% ConfidenceReport.",
            "inputSchema": {
                "type": "object",
                "required": ["study_id"],
                "properties": {
                    "study_id": { "type": "string" },
                    "voxel_size_m": { "type": "number" },
                    "modal_modes": { "type": "integer", "minimum": 0 },
                    "fluid_max_steps": { "type": "integer", "minimum": 1 },
                    "fluid_sequenced": { "type": "boolean" },
                    "enable_sbm": { "type": "boolean", "description": "V2 Shifted Boundary Method (2nd-order curved Dirichlet shift)" },
                    "enable_agfem": { "type": "boolean", "description": "V2 Cell Aggregation exact cut-cell elasticity" },
                    "refine_hotspots": { "type": "integer", "minimum": 0, "description": "V2 2-level h->h/2 local patch refinement on top-N hotspots" }
                }
            }
        }),
        json!({
            "name": "blocks_probe",
            "description": "Probe solved fields (displacement, von Mises stress, safety factor, temperature, velocity, pressure) at world-space coordinates, named regions, or top-K hotspots.",
            "inputSchema": {
                "type": "object",
                "required": ["study_id"],
                "properties": {
                    "study_id": { "type": "string" },
                    "points_m": { "type": "array", "items": { "type": "array", "items": { "type": "number" } } },
                    "regions": { "type": "array", "items": { "type": "string" } },
                    "top_k_hotspots": { "type": "integer", "minimum": 0 }
                }
            }
        }),
        json!({
            "name": "blocks_compare",
            "description": "Compare two solved design iterations (mass, stiffness/displacement, peak stress, safety factor, temperature, heat flow, pressure drop, drag deltas).",
            "inputSchema": {
                "type": "object",
                "required": ["study_a", "study_b"],
                "properties": {
                    "study_a": { "type": "string" },
                    "study_b": { "type": "string" }
                }
            }
        }),
        json!({
            "name": "blocks_export_puzzle",
            "description": "Emit a complete Puzzle ADR 0101 Design Package (design.json, names.json, geometry, optional blocks_fields.vti, and blocks_estimate.json with Puzzle ADR 0019 BallControl mesh hints) ready for Puzzle design_import.",
            "inputSchema": {
                "type": "object",
                "required": ["study_id", "out_dir"],
                "properties": {
                    "study_id": { "type": "string" },
                    "out_dir": { "type": "string" },
                    "design_name": { "type": "string" },
                    "write_vti": { "type": "boolean" }
                }
            }
        }),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use blocks_puzzle::validate_package;

    #[test]
    fn m3_benchmark_end_to_end_clay_rhai_via_mcp_to_puzzle_adr0101_package() {
        let mut mcp = McpServer::local(512 * 1024 * 1024);

        // 1. Handshake & tools/list
        let init = mcp
            .handle_json_line(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#)
            .unwrap();
        assert_eq!(init["result"]["serverInfo"]["name"], "blocks-mcp");
        let list = mcp
            .handle_json_line(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}"#)
            .unwrap();
        assert_eq!(list["result"]["tools"].as_array().unwrap().len(), 6);

        // 2. Load a Clay-style Fidget Rhai cantilever beam (in mm: 100 x 10 x 10 mm) with tagged fixed & tip features!
        let load_resp = mcp
            .call_tool(
                "blocks_load_geometry",
                json!({
                    "name": "clay_beam_v1",
                    "source": {
                        "kind": "rhai",
                        "script": "max(max(abs(x - 50.0) - 50.0, abs(y - 5.0) - 5.0), abs(z - 5.0) - 5.0)",
                        "bounds_min_m": [0.0, 0.0, 0.0],
                        "bounds_max_m": [0.10, 0.01, 0.01],
                        "world_to_model_scale": 1000.0,
                        "features": [
                            { "name": "root_mount", "entity_ref": "b1:F01", "script": "abs(x)" },
                            { "name": "tip_face",   "entity_ref": "b1:F02", "script": "abs(x - 100.0)" }
                        ]
                    }
                }),
            )
            .unwrap();
        let model_id = load_resp["model_id"].as_str().unwrap().to_string();
        assert_eq!(load_resp["regions"].as_array().unwrap().len(), 2);

        // 3. Configure structural study using Puzzle catalog names & material preset string
        let cfg_resp = mcp
            .call_tool(
                "blocks_configure_study",
                json!({
                    "model_id": model_id,
                    "name": "clay_cantilever_check",
                    "physics": "solid_mechanics",
                    "solid_material": "structural_steel",
                    "features": [
                        { "id": "fix_root", "type": "fixed", "targets": ["root_mount"], "values": {} },
                        { "id": "tip_load", "type": "force", "targets": ["tip_face"], "values": { "y": -500.0 } }
                    ],
                    "settings": { "voxel_size_m": 0.0025, "relative_tolerance": 1e-3 }
                }),
            )
            .unwrap();
        let study_id = cfg_resp["study_id"].as_str().unwrap().to_string();

        // 4. Solve cold & warm via MCP
        let solve_cold = mcp
            .call_tool("blocks_solve", json!({ "study_id": study_id }))
            .unwrap();
        let disp_mm = solve_cold["estimates"]["max_displacement_m"].as_f64().unwrap() * 1e3;
        let vm_mpa = solve_cold["estimates"]["peak_von_mises_pa"].as_f64().unwrap() * 1e-6;
        let t_cold_ms = solve_cold["estimates"]["solve_time_ms"].as_f64().unwrap();
        // Timoshenko exact for 100x10x10 mm steel beam under F = 500 N:
        // w = F L^3 / (3 E I) + F L / (kappa G A) = 1.0000 + 0.0078 = 1.0078 mm,
        // root bending stress sigma = F L (h/2) / I = 300.0 MPa.
        let disp_err = (disp_mm - 1.0078).abs() / 1.0078 * 100.0;
        let vm_err = (vm_mpa - 300.0).abs() / 300.0 * 100.0;
        assert!(disp_err < 10.0, "Clay Rhai MCP cantilever disp_mm={disp_mm:.3} (err {disp_err:.1}%)");
        assert!(vm_err < 20.0, "Clay Rhai MCP cantilever vm_mpa={vm_mpa:.1} (err {vm_err:.1}%)");

        let solve_warm = mcp
            .call_tool("blocks_solve", json!({ "study_id": study_id }))
            .unwrap();
        assert_eq!(solve_warm["warm_started"], true);
        let t_warm_ms = solve_warm["estimates"]["solve_time_ms"].as_f64().unwrap();

        // 4b. Verify M5 V2 options (AgFEM + SBM + 2-level local patch refinement) over MCP!
        let solve_v2 = mcp
            .call_tool(
                "blocks_solve",
                json!({
                    "study_id": study_id,
                    "enable_agfem": true,
                    "enable_sbm": true,
                    "refine_hotspots": 1
                }),
            )
            .unwrap();
        assert_eq!(
            solve_v2["confidence"]["estimated_uncertainty"]["method"],
            "v2_local_patch_refinement_h_over_2"
        );
        let vm_v2_mpa = solve_v2["estimates"]["peak_von_mises_pa"].as_f64().unwrap() * 1e-6;
        assert!(vm_v2_mpa > 200.0 && vm_v2_mpa < 360.0, "vm_v2_mpa={vm_v2_mpa:.1}");

        // 5. Probe tip point + top hotspots via MCP
        let probe = mcp
            .call_tool(
                "blocks_probe",
                json!({
                    "study_id": study_id,
                    "points_m": [[0.098, 0.005, 0.005]],
                    "regions": ["root_mount"],
                    "top_k_hotspots": 3
                }),
            )
            .unwrap();
        assert!(!probe["hotspots"].as_array().unwrap().is_empty());

        // 6. Export ADR 0101 Design Package for Puzzle
        let out_dir = std::env::temp_dir().join("blocks_m3_mcp_puzzle_handoff");
        let _ = std::fs::remove_dir_all(&out_dir);
        let export = mcp
            .call_tool(
                "blocks_export_puzzle",
                json!({
                    "study_id": study_id,
                    "out_dir": out_dir,
                    "design_name": "clay_cantilever_handoff",
                    "write_vti": true
                }),
            )
            .unwrap();
        let dm = validate_package(&out_dir).unwrap();
        assert_eq!(dm.format, 1);
        assert_eq!(export["face_signatures_count"], 2);
        assert!(export["mesh_controls_count"].as_u64().unwrap() >= 1);

        // Verify zero lost BCs and valid Puzzle BallControl mesh hints
        let est_raw = std::fs::read_to_string(out_dir.join("blocks_estimate.json")).unwrap();
        let est: Value = serde_json::from_str(&est_raw).unwrap();
        assert_eq!(est["study_spec"]["features"].as_array().unwrap().len(), 2);
        assert_eq!(est["mesh_controls"][0]["kind"], "ball");

        println!(
            "M3 MCP Clay->Blocks->Puzzle Handoff: disp={disp_mm:.3} mm (err {disp_err:.2}%), peak_vM={vm_mpa:.1} MPa, cold={t_cold_ms:.1} ms, warm={t_warm_ms:.1} ms, controls={}",
            export["mesh_controls_count"]
        );
        let _ = std::fs::remove_dir_all(&out_dir);
    }
}
