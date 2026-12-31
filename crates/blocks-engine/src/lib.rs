//! `blocks-engine` (M3): Library-core-first orchestration `Session` managing persistent GPU
//! compute state, geometry & brick-grid caching, warm-starting across live CAD edits,
//! cooperative cancellation, field probing, design iteration comparison, and study-bundle export.

mod fields;
pub mod plan;
pub mod session;
pub mod types;

#[cfg(test)]
mod robustness_tests;

/// Progress of a running solve, as handed to the callback of `Session::solve_with_progress`.
pub use blocks_core::{ResultFieldKind, SolveProgress};
pub use plan::{
    NamedRadius, RadiusAtVoxelSize, SectionAtVoxelSize, VoxelPlan, VoxelPlanLimit,
    VoxelPlanRequest, VoxelPlanVerdict,
};
pub use session::{CPU_BACKEND, FLAG_GPU_FALLBACK_CPU, METHOD_PATCH_REFINEMENT, Session};
pub use types::{
    CompareDelta, CompareReport, FieldBuffer, FieldValue, GeometrySourceSpec, LoadGeometryRequest,
    ModeInfo, ModelSummary, ProbeFieldValue, ProbePointResult, ProbeQuery, ProbeRegionResult,
    ProbeResponse, ResultFieldInfo, RhaiFeatureSpec, SolveOptions, SolveSummary, StudySummary,
};
