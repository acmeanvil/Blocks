//! `blocks-core`: Solver-neutral Analysis IR (aligned with Puzzle & Sprint),
//! SI materials, compact geometric math, and the `ConfidenceReport` schema.

pub mod confidence;
pub mod error;
pub mod ir;
pub mod materials;
pub mod math;

pub use confidence::{
    ConfidenceGrade, ConfidenceReport, EstimatedUncertainty, FlagSeverity,
    GeometryResolutionReport, Hotspot, PhysicsFlag, ReadyForPuzzle,
};
pub use error::{BlocksError, Result};
pub use ir::{
    BackendPreference, Feature, FeatureRegion, FeatureType, Physics, SolverSettings, StudySpec,
};
pub use materials::Material;
pub use math::{Aabb, pack_oct_normal, unpack_oct_normal};
