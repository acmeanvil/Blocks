//! `blocks-engine` (M3): Library-core-first orchestration `Session` managing persistent GPU
//! compute state, geometry & brick-grid caching, warm-starting across live CAD edits,
//! cooperative cancellation, field probing, design iteration comparison, and study-bundle export.

pub mod session;
pub mod types;

#[cfg(test)]
mod robustness_tests;

pub use session::{CPU_BACKEND, FLAG_GPU_FALLBACK_CPU, METHOD_PATCH_REFINEMENT, Session};
pub use types::{
    CompareDelta, CompareReport, FieldBuffer, GeometrySourceSpec, LoadGeometryRequest,
    ModelSummary, ProbePointResult, ProbeQuery, ProbeRegionResult, ProbeResponse, RhaiFeatureSpec,
    SolveOptions, SolveSummary, StudySummary,
};
