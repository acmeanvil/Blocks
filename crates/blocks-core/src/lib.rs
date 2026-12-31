//! `blocks-core`: Solver-neutral Analysis IR (aligned with Puzzle & Sprint),
//! SI materials, compact geometric math, and the `ConfidenceReport` schema.

pub mod capabilities;
pub mod confidence;
pub mod error;
pub mod ir;
pub mod materials;
pub mod math;
pub mod numeric;
pub mod progress;
pub mod units;

pub use capabilities::{
    CAPABILITIES_SCHEMA_VERSION, Capabilities, FeatureCapability, GeometrySourceCapability,
    MaterialRequirement, PhysicsCapability, QuantityUnit, ResultFieldCapability, ResultFieldKind,
    ResultUnits, SolverOptionCapability, ValueCapability, capabilities, estimate_unit, field_unit,
    hotspot_quantity_unit, mode_shape_index, result_fields,
};
pub use confidence::{
    ConfidenceGrade, ConfidenceReport, EscalationAdvice, EstimatedUncertainty, FLAG_THIN_WALL,
    FlagSeverity, GeometryResolutionReport, Hotspot, METHOD_NOT_ESTIMATED,
    MIN_RESOLVED_WALL_VOXELS, PhysicsFlag, UNCERTAINTY_ENVELOPE_PCT,
};
pub use error::{BlocksError, Result};
pub use ir::{
    BackendPreference, DOMAIN_FACE_NAMES, Feature, FeatureRegion, FeatureTarget, FeatureType,
    InterpretedFeature, InterpretedTarget, InterpretedValue, MAX_MODAL_MODES, Physics,
    SolverSettings, StudySpec,
};
pub use materials::{
    MATERIAL_PROPERTY_UNITS, Material, MaterialEntry, MaterialKind, material_library,
};
pub use math::{Aabb, pack_oct_normal, unpack_oct_normal};
pub use numeric::{
    check_cancelled, ensure_finite_f32, ensure_finite_f64, ensure_finite_scalar,
    ensure_finite_vec3, is_converged, is_unconverged,
};
pub use progress::SolveProgress;
