//! Public request/response data contracts for `blocks-engine::Session`, shared seamlessly
//! across in-process Rust callers (Clay), `blocksd` JSON-RPC / HTTP, `blocks-mcp`, and `blocks-cli`.

use std::path::PathBuf;

use blocks_core::{
    ConfidenceReport, FeatureRegion, Hotspot, InterpretedFeature, Physics, ResultFieldKind,
};
use blocks_puzzle::{EstimateScalars, SprintMeshPayload};
use serde::{Deserialize, Serialize};

/// Optional named feature SDF expression attached to a Fidget/Clay Rhai geometry script.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RhaiFeatureSpec {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entity_ref: Option<String>,
    /// Rhai SDF expression (in the same coordinate units as the parent script). A boundary voxel
    /// within 0.75 voxel of its zero level, on a surface facing the same way, takes the region.
    pub script: String,
}

/// Unified geometry input supporting both implicit SDFs (Clay/Fidget) and explicit meshes
/// (Sprint `face_pick_id`, STL, 3MF, ADR 0101 design-package folders, and built-in primitives).
/// The `kind` tags and what regions each source carries are listed by
/// `blocks_core::capabilities().geometry_sources`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GeometrySourceSpec {
    Rhai {
        script: String,
        bounds_min_m: [f32; 3],
        bounds_max_m: [f32; 3],
        /// Coordinate scale from world metres to model units (`1000.0` for Clay mm scripts, `1.0` for SI m).
        #[serde(default = "default_one")]
        world_to_model_scale: f32,
        #[serde(default)]
        features: Vec<RhaiFeatureSpec>,
    },
    StlFile {
        path: PathBuf,
        #[serde(default = "default_one")]
        unit_scale: f32,
    },
    ThreeMfFile {
        path: PathBuf,
    },
    DesignPackage {
        dir: PathBuf,
    },
    SprintMesh {
        payload: SprintMeshPayload,
    },
    Box {
        min_m: [f32; 3],
        max_m: [f32; 3],
    },
    Sphere {
        center_m: [f32; 3],
        radius_m: f32,
    },
    Cylinder {
        center_m: [f32; 3],
        radius_m: f32,
        half_height_m: f32,
    },
}

fn default_one() -> f32 {
    1.0
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LoadGeometryRequest {
    pub name: String,
    pub source: GeometrySourceSpec,
    /// Optional target voxel budget used to compute `recommended_voxel_size_m` (default 250_000).
    #[serde(default)]
    pub target_voxels: Option<usize>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelSummary {
    pub model_id: String,
    pub name: String,
    pub content_hash: String,
    pub bounds_min_m: [f32; 3],
    pub bounds_max_m: [f32; 3],
    pub recommended_voxel_size_m: f32,
    pub regions: Vec<FeatureRegion>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StudySummary {
    pub study_id: String,
    pub model_id: String,
    pub name: String,
    pub physics: Physics,
    pub feature_count: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SolveOptions {
    /// Override `StudySpec.settings.voxel_size_m` for this run.
    #[serde(default)]
    pub voxel_size_m: Option<f32>,
    /// Number of lowest natural frequencies to compute after a structural solve (`0` = skip modal,
    /// at most `blocks_solid::MAX_MODAL_MODES` = 12; larger requests are rejected).
    #[serde(default)]
    pub modal_modes: usize,
    /// Optional LBM step cap override for fluid/CHT solves.
    #[serde(default)]
    pub fluid_max_steps: Option<usize>,
    /// Use coarse-to-fine `2h -> h` grid sequencing for fluid solves.
    #[serde(default)]
    pub fluid_sequenced: bool,
    /// V2 (M5): Enable Shifted Boundary Method (SBM) 2nd-order curved Dirichlet boundary shift.
    #[serde(default)]
    pub enable_sbm: bool,
    /// V2 (M5): Enable Cell Aggregation (AgFEM) exact cut-cell elasticity (`E^T K_exact E`).
    #[serde(default)]
    pub enable_agfem: bool,
    /// V2 (M5): Automatically run 2-level `h -> h/2` local patch refinement on the top-N hotspots (`0` = off).
    #[serde(default)]
    pub refine_hotspots: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SolveSummary {
    pub study_id: String,
    pub model_id: String,
    pub physics: Physics,
    pub backend_used: String,
    pub warm_started: bool,
    pub voxel_size_m: f32,
    pub active_bricks: usize,
    pub active_voxels: usize,
    pub estimates: EstimateScalars,
    pub hotspots: Vec<Hotspot>,
    pub confidence: ConfidenceReport,
    /// Fluid/CHT: simulated over physical kinematic viscosity (`1.0` = physical viscosity;
    /// above `1.5` the confidence report carries an `artificial_viscosity` warning).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fluid_viscosity_ratio: Option<f64>,
    /// Fluid/CHT: Reynolds number of the physical fluid on the body's cross-stream extent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fluid_physical_reynolds: Option<f64>,
    /// Fluid/CHT: Reynolds number actually simulated (with the effective viscosity).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fluid_effective_reynolds: Option<f64>,
    /// Structural with `modal_modes > 0`: whether the modal subspace iteration converged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modal_converged: Option<bool>,
    /// Every boundary condition and load as it was applied: each value with its SI unit, each
    /// target with what it resolved to and the surface area [m^2] it covers on the solved grid.
    #[serde(default)]
    pub interpreted_features: Vec<InterpretedFeature>,
    /// One entry per computed natural frequency (empty unless `modal_modes > 0`), in
    /// ascending order. `estimates.modal_frequencies_hz` lists the same modes.
    #[serde(default)]
    pub modes: Vec<ModeInfo>,
    /// Confidence in the natural frequencies, from their own evidence: every mode's
    /// eigen-pair residual and the change of each frequency between the `2h` and the `h`
    /// grid. `confidence` covers the static stage (for a modal-only solve, which has no
    /// static stage, `confidence` is this report).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modal_confidence: Option<ConfidenceReport>,
}

/// One natural frequency of a modal solve.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModeInfo {
    /// 1-based, ascending in frequency; the mode shape is the field `mode_shape_<index>`.
    pub index: usize,
    pub frequency_hz: f64,
    /// `true` only when the eigen-pair residual met the solver's tolerance.
    pub converged: bool,
    /// Relative eigen-pair residual (bounds the relative error of the eigenvalue against the
    /// discrete model); `null` if it could not be measured.
    pub residual: Option<f64>,
    /// `100 |f_h - f_2h| / f_h` from the `2h` comparison solve, when one was completed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh_change_pct: Option<f64>,
}

/// A result field that exists for one solved study.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResultFieldInfo {
    /// Name accepted by `Session::extract_field_f32`.
    pub name: String,
    pub unit: String,
    pub kind: ResultFieldKind,
    pub label: String,
    /// Values per voxel (1 or 3).
    pub components: usize,
    /// Smallest and largest value over the voxels that have one (of the magnitude, for a
    /// vector field); `null` when no voxel has a finite value.
    pub min: Option<f64>,
    pub max: Option<f64>,
}

/// A scalar or a 3-vector; serialises as a number or as `[x, y, z]`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum FieldValue {
    Scalar(f64),
    Vector([f64; 3]),
}

/// The value of one result field at a probe point.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProbeFieldValue {
    pub name: String,
    pub unit: String,
    pub kind: ResultFieldKind,
    pub value: FieldValue,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ProbeQuery {
    #[serde(default)]
    pub points_m: Vec<[f32; 3]>,
    #[serde(default)]
    pub regions: Vec<String>,
    #[serde(default)]
    pub top_k_hotspots: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProbePointResult {
    pub position_m: [f32; 3],
    pub inside_solid: bool,
    pub sdf_m: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub displacement_m: Option<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub von_mises_pa: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub safety_factor: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature_k: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub velocity_m_s: Option<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pressure_pa: Option<f64>,
    /// Every result field of the study that has a value at this point, with its unit (the
    /// same names `Session::result_fields` lists). A field with no value here has no row.
    #[serde(default)]
    pub fields: Vec<ProbeFieldValue>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProbeRegionResult {
    pub region_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entity_ref: Option<String>,
    pub voxel_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_von_mises_pa: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub avg_temperature_k: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_temperature_k: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProbeResponse {
    pub study_id: String,
    pub physics: Physics,
    pub points: Vec<ProbePointResult>,
    pub regions: Vec<ProbeRegionResult>,
    pub hotspots: Vec<Hotspot>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompareDelta {
    pub metric: String,
    pub unit: String,
    pub value_a: f64,
    pub value_b: f64,
    pub delta: f64,
    pub delta_pct: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompareReport {
    pub study_a: String,
    pub study_b: String,
    pub physics: Physics,
    pub deltas: Vec<CompareDelta>,
    pub summary: String,
}

/// Dense volumetric field payload returned for `mmap` shared-memory transport & viewport colormaps.
#[derive(Clone, Debug)]
pub struct FieldBuffer {
    pub field_name: String,
    pub unit: String,
    pub origin_m: [f32; 3],
    pub voxel_size_m: f32,
    pub dims: [u32; 3],
    pub components: usize,
    pub data: Vec<f32>,
}
