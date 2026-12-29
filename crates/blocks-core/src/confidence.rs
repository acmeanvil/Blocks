use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfidenceGrade {
    /// Discretization & geometry checks pass within the ±20% inline target.
    BallparkReliable,
    /// Directional trends are valid, but one or more local accuracy warnings fired.
    DirectionalOnly,
    /// Assumptions are violated (under-resolved thin wall, yield/Mach exceeded, unconverged).
    LowConfidenceEscalate,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FlagSeverity {
    Info,
    Warning,
    Error,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PhysicsFlag {
    pub code: String,
    pub severity: FlagSeverity,
    pub message: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EstimatedUncertainty {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub primary_field_pct: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_gradient_pct: Option<f32>,
    pub method: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GeometryResolutionReport {
    pub voxel_size_m: f32,
    pub active_bricks: usize,
    pub active_voxels: usize,
    pub cut_voxels: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_wall_voxels: Option<f32>,
    pub underresolved_regions: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReadyForPuzzle {
    pub recommended: bool,
    pub reason: String,
}

/// Top-K field hotspot mapped back to world space and the nearest named feature / Sprint `EntityRef`.
/// Doubles as a Gmsh mesh-refinement seed in `blocks_estimate.json` for Puzzle (ADR 0019).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Hotspot {
    pub rank: usize,
    pub quantity: String,
    pub value_si: f64,
    pub position_m: [f32; 3],
    pub suggested_refine_radius_m: f32,
    pub region_id: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entity_ref: Option<String>,
}

/// Structured "Honest ±20%" diagnostic payload attached to every `Blocks` solve.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConfidenceReport {
    pub overall_grade: ConfidenceGrade,
    pub estimated_uncertainty: EstimatedUncertainty,
    pub geometry_resolution: GeometryResolutionReport,
    pub physics_flags: Vec<PhysicsFlag>,
    pub omitted_physics: Vec<String>,
    pub ready_for_puzzle: ReadyForPuzzle,
}
