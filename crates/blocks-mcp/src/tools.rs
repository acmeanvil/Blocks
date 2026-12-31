//! Typed arguments and results of the MCP tools.
//!
//! The `inputSchema` and `outputSchema` advertised by `tools/list` are generated from the
//! types in this module with the same generator that writes the daemon's published
//! `schemas/*.schema.json` (`blocksd::schema::schema_for`). The argument types are the very
//! structs the server deserialises a call into, so a tool cannot accept something its schema
//! does not describe. Where a tool returns a daemon wire type (`StudyFields`,
//! `ExportedResults`) the type itself is used, so the tool's `outputSchema` is the published
//! schema.
//!
//! Two tools take engine-owned types as arguments (`blocks_load_geometry`: the geometry
//! source; `blocks_configure_study`: features, settings and materials). Those engine types do
//! not derive `JsonSchema`, so their input schemas are written by hand in `server.rs`
//! (`source_schema`, `feature_schema`, `settings_schema`, `material_schema`) and held to the
//! engine types by a test. Results that come straight from the engine are described here by
//! mirror types that name the members a client may rely on and leave the rest open; a test
//! checks real tool results against every `outputSchema`.

use std::path::PathBuf;

use blocksd::fields::{ExportedResults, FieldKind, ResultFieldInfo, StudyFields};
use blocksd::jobs::{JobProgress, JobState};
use blocksd::schema::schema_for;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Map, Value};

/// Arguments of a tool that takes none.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NoArgs {}

/// Arguments of the tools that address one study.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StudyArgs {
    /// A study id returned by blocks_configure_study.
    pub study_id: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SolveArgs {
    /// A study id returned by blocks_configure_study.
    pub study_id: String,
    /// Voxel size in metres for this run (must be positive); omitted = the study's setting.
    #[serde(default)]
    pub voxel_size_m: Option<f32>,
    /// Number of natural frequencies [Hz] to compute after a structural solve; 0 = none.
    #[serde(default)]
    pub modal_modes: usize,
    /// Cap on lattice-Boltzmann steps for fluid and conjugate heat transfer solves.
    #[serde(default)]
    pub fluid_max_steps: Option<usize>,
    /// Coarse-to-fine grid sequencing for fluid solves.
    #[serde(default)]
    pub fluid_sequenced: bool,
    /// V2 Shifted Boundary Method (2nd-order curved Dirichlet shift).
    #[serde(default)]
    pub enable_sbm: bool,
    /// V2 Cell Aggregation exact cut-cell elasticity.
    #[serde(default)]
    pub enable_agfem: bool,
    /// V2 2-level h->h/2 local patch refinement on the top-N hotspots; 0 = off.
    #[serde(default)]
    pub refine_hotspots: usize,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CancelArgs {
    /// A blocksd job id; only valid when the server was started with --socket.
    #[serde(default)]
    pub job_id: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProbeArgs {
    /// A solved study id.
    pub study_id: String,
    /// World-space points in metres, each [x, y, z].
    #[serde(default)]
    pub points_m: Vec<[f32; 3]>,
    /// Region names or EntityRefs to summarise.
    #[serde(default)]
    pub regions: Vec<String>,
    /// How many of the highest hotspots to return; 0 = none.
    #[serde(default)]
    pub top_k_hotspots: usize,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CompareArgs {
    /// Baseline solved study id.
    pub study_a: String,
    /// Solved study id compared against the baseline (same physics).
    pub study_b: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExportStudyBundleArgs {
    /// A solved study id.
    pub study_id: String,
    /// Destination directory inside the workspace root; '..' is not allowed.
    pub out_dir: PathBuf,
    /// Name recorded in the bundle; omitted = the study name.
    #[serde(default)]
    pub design_name: Option<String>,
    /// Write the field files (blocks_fields.vti and blocks_fields.csv). Default true.
    #[serde(default = "default_true")]
    #[schemars(default = "default_true")]
    pub write_vti: bool,
    /// Allow writing into an existing non-empty directory; only the bundle's own files are
    /// replaced. Default false.
    #[serde(default)]
    pub overwrite: bool,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExportResultsArgs {
    /// A solved study id.
    pub study_id: String,
    /// Destination directory inside the workspace root; created if absent.
    pub out_dir: PathBuf,
    /// Replace an existing results.vti / results.json there. Default false.
    #[serde(default)]
    pub overwrite: bool,
}

fn default_true() -> bool {
    true
}

// ---- Results --------------------------------------------------------------------------------

/// One physics of the capability table (other members are described by the table itself).
#[derive(Debug, Deserialize, JsonSchema)]
pub struct PhysicsCapabilityOutput {
    /// `solid_mechanics`, `heat_transfer`, `fluid_flow` or `conjugate_heat_transfer`.
    pub physics: String,
    /// Accepted feature types with their value keys and SI units.
    pub features: Vec<Map<String, Value>>,
    /// Result fields a solved study of this physics can have, with units.
    pub result_fields: Vec<ResultFieldInfo>,
}

/// Result of blocks_capabilities.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct CapabilitiesOutput {
    pub schema_version: String,
    pub api_version: u32,
    pub physics: Vec<PhysicsCapabilityOutput>,
    pub solver_options: Vec<Map<String, Value>>,
    pub geometry_sources: Vec<Map<String, Value>>,
    pub domain_faces: Vec<String>,
    pub materials: Vec<Map<String, Value>>,
    /// Units of every reported quantity, grouped by where it appears.
    pub units: Map<String, Value>,
    /// What the Sprint verify route accepts.
    pub sprint_manifest: Map<String, Value>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct RegionOutput {
    pub id: u16,
    /// Name a feature can target.
    pub name: String,
    /// Persistent Sprint EntityRef, when the source carries one.
    #[serde(default)]
    pub entity_ref: Option<String>,
}

/// Result of blocks_load_geometry.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct ModelOutput {
    pub model_id: String,
    pub name: String,
    pub content_hash: String,
    /// Metres.
    pub bounds_min_m: [f32; 3],
    /// Metres.
    pub bounds_max_m: [f32; 3],
    /// Metres.
    pub recommended_voxel_size_m: f32,
    pub regions: Vec<RegionOutput>,
}

/// Result of blocks_configure_study.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct StudyOutput {
    pub study_id: String,
    pub model_id: String,
    pub name: String,
    pub physics: String,
    pub feature_count: usize,
}

/// Result of blocks_solve. Members not listed (flow numbers, modal summary) are present when
/// the study produces them.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct SolveOutput {
    pub study_id: String,
    pub model_id: String,
    pub physics: String,
    pub backend_used: String,
    pub warm_started: bool,
    /// Metres.
    pub voxel_size_m: f32,
    pub active_bricks: usize,
    pub active_voxels: usize,
    /// Scalar estimates; each name carries its SI unit (`_m`, `_pa`, `_k`, ...). A scalar the
    /// study did not produce is null or absent, never zero.
    pub estimates: Map<String, Value>,
    /// Highest values first: `quantity`, `value_si`, `position_m`, region.
    pub hotspots: Vec<Map<String, Value>>,
    /// Confidence grade, warnings, error estimate and `escalation`.
    pub confidence: Map<String, Value>,
    /// Every boundary condition and load as it was applied.
    #[serde(default)]
    pub interpreted_features: Vec<Map<String, Value>>,
    /// One entry per computed natural frequency (empty unless `modal_modes > 0`): `index`,
    /// `frequency_hz`, the eigen-pair `residual` and whether it `converged`.
    #[serde(default)]
    pub modes: Vec<Map<String, Value>>,
    /// Confidence in the natural frequencies; absent when no modes were requested.
    #[serde(default)]
    pub modal_confidence: Option<Map<String, Value>>,
}

/// One result field at a probed point.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct ProbeFieldOutput {
    pub name: String,
    /// SI unit (`1` = dimensionless).
    pub unit: String,
    pub kind: FieldKind,
    /// A number for a scalar, [x, y, z] for a vector.
    pub value: Value,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct ProbePointOutput {
    /// Metres.
    pub position_m: [f32; 3],
    pub inside_solid: bool,
    /// Signed distance to the surface in metres (negative inside).
    pub sdf_m: f32,
    /// Every result field that has a value at this point, with its unit. A field with no
    /// value here has no row.
    pub fields: Vec<ProbeFieldOutput>,
}

/// Result of blocks_probe.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct ProbeOutput {
    pub study_id: String,
    pub physics: String,
    pub points: Vec<ProbePointOutput>,
    pub regions: Vec<Map<String, Value>>,
    pub hotspots: Vec<Map<String, Value>>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct CompareDeltaOutput {
    pub metric: String,
    pub unit: String,
    pub value_a: f64,
    pub value_b: f64,
    pub delta: f64,
    pub delta_pct: f64,
}

/// Result of blocks_compare.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct CompareOutput {
    pub study_a: String,
    pub study_b: String,
    pub physics: String,
    pub deltas: Vec<CompareDeltaOutput>,
    pub summary: String,
}

/// Result of blocks_drop_study.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct DropStudyOutput {
    pub dropped: bool,
    pub study_id: String,
}

/// Result of blocks_cancel. Without `job_id`: whether a solve of this server was running.
/// With `job_id`: the daemon job's status after the request.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct CancelOutput {
    pub cancel_requested: bool,
    /// The tool that was running, or null (only without `job_id`).
    #[serde(default)]
    pub in_flight_tool: Option<String>,
    #[serde(default)]
    pub note: Option<String>,
    /// Daemon job id (only with `job_id`).
    #[serde(default)]
    pub job_id: Option<String>,
    /// Daemon job state (only with `job_id`).
    #[serde(default)]
    pub state: Option<JobState>,
    /// Daemon job progress (only with `job_id`); null when the job reported none.
    #[serde(default)]
    pub progress: Option<JobProgress>,
}

/// Result of blocks_export_study_bundle: what was written (absolute paths).
#[derive(Debug, Deserialize, JsonSchema)]
pub struct StudyBundleOutput {
    pub package_dir: PathBuf,
    pub bundle_json: PathBuf,
    pub blocks_estimate_json: PathBuf,
    /// null when `write_vti` was false.
    pub vti_file: Option<PathBuf>,
    pub csv_file: Option<PathBuf>,
    pub geometry_file: PathBuf,
    /// `voxel_proxy` when the geometry file is a voxel-surface stand-in, not the design.
    pub geometry_kind: String,
}

/// JSON Schema usable as an MCP `inputSchema` / `outputSchema`: the generated schema without
/// the `$schema` and `title` members.
fn tool_schema<T: JsonSchema>() -> Value {
    let mut s = schema_for::<T>();
    if let Some(obj) = s.as_object_mut() {
        obj.remove("$schema");
        obj.remove("title");
    }
    s
}

/// Generated `inputSchema` of a tool, or `None` for the two tools whose arguments are
/// engine-owned types (see the module documentation).
pub fn input_schema(tool: &str) -> Option<Value> {
    Some(match tool {
        "blocks_capabilities" => tool_schema::<NoArgs>(),
        "blocks_solve" => tool_schema::<SolveArgs>(),
        "blocks_cancel" => tool_schema::<CancelArgs>(),
        "blocks_probe" => tool_schema::<ProbeArgs>(),
        "blocks_compare" => tool_schema::<CompareArgs>(),
        "blocks_drop_study" | "blocks_list_fields" => tool_schema::<StudyArgs>(),
        "blocks_export_study_bundle" => tool_schema::<ExportStudyBundleArgs>(),
        "blocks_export_results" => tool_schema::<ExportResultsArgs>(),
        _ => return None,
    })
}

/// Generated `outputSchema` of a tool (`None` for an unknown tool name).
pub fn output_schema(tool: &str) -> Option<Value> {
    Some(match tool {
        "blocks_capabilities" => tool_schema::<CapabilitiesOutput>(),
        "blocks_load_geometry" => tool_schema::<ModelOutput>(),
        "blocks_configure_study" => tool_schema::<StudyOutput>(),
        "blocks_solve" => tool_schema::<SolveOutput>(),
        "blocks_cancel" => tool_schema::<CancelOutput>(),
        "blocks_probe" => tool_schema::<ProbeOutput>(),
        "blocks_compare" => tool_schema::<CompareOutput>(),
        "blocks_drop_study" => tool_schema::<DropStudyOutput>(),
        "blocks_list_fields" => tool_schema::<StudyFields>(),
        "blocks_export_study_bundle" => tool_schema::<StudyBundleOutput>(),
        "blocks_export_results" => tool_schema::<ExportedResults>(),
        _ => return None,
    })
}
