//! `blocks-engine` (M3): Library-core-first orchestration `Session` managing persistent GPU
//! compute state, geometry & brick-grid caching, warm-starting across live CAD edits,
//! cooperative cancellation, field probing, design iteration comparison, and Puzzle ADR 0101 export.

pub mod session;
pub mod types;

pub use session::Session;
pub use types::{
    CompareDelta, CompareReport, FieldBuffer, GeometrySourceSpec, LoadGeometryRequest,
    ModelSummary, ProbePointResult, ProbeQuery, ProbeRegionResult, ProbeResponse,
    RhaiFeatureSpec, SolveOptions, SolveSummary, StudySummary,
};
