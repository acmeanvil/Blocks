//! `blocks-puzzle`: file and wire formats around the Blocks engine.
//!
//! - [`estimate`]: the **study bundle** writer, an inspection folder for one solved study
//!   (`bundle.json`, `blocks_estimate.json`, fields as VTI and CSV, geometry or a labelled
//!   voxel proxy).
//! - [`design_package`]: reader for design-package folders used as a geometry *input*
//!   (`validate_package`, `load_design_package_mesh`).
//! - [`sprint`]: the strict Sprint verify request / response types (manifest schema `0.2`).
//! - [`vti`]: field writers.
//!
//! The crate name is historical. Nothing here hands a study to Puzzle: the route from a design
//! to a full-fidelity Puzzle solve is Sprint's native Puzzle-project export.

pub mod design_package;
pub mod estimate;
#[cfg(feature = "schema")]
pub mod schema;
pub mod sprint;
pub mod vti;

pub use design_package::{
    DesignFieldRef, DesignInterface, DesignManifest, DesignParameter, DesignPart, FaceSignature,
    NamesManifest, PartKind, Provenance, extract_face_signatures, load_design_package_mesh,
    resolve_package_path, validate_package,
};
pub use estimate::{
    BlocksEstimate, BundleFieldFile, BundleGeometry, BundleGeometryKind, EstimateScalars,
    ExportOptions, ExportPolicy, HotspotAnnotation, MeshControl, Quantity,
    STUDY_BUNDLE_FORMAT_VERSION, STUDY_BUNDLE_KIND, StudyBundle, StudyBundleManifest,
    check_export_destination, export_study_bundle, export_study_bundle_with_policy,
    merge_study_bundle, mesh_controls_from_hotspots,
};
pub use sprint::{
    InterpretedBc, MAX_SPRINT_TAGGED_FACES, SPRINT_BC_KINDS, SPRINT_MANIFEST_SCHEMA_VERSION,
    SUPPORTED_SPRINT_SCHEMA_VERSIONS, SprintBcKind, SprintBcSpec, SprintFaceAnchor,
    SprintHotspotSummary, SprintInterpretation, SprintMaterialSpec, SprintMaterialUsed,
    SprintMeshPayload, SprintResultUnits, SprintTagManifest, SprintUnits, SprintVerifyResponse,
    hotspots_to_sprint, interpret_sprint_manifest, sprint_manifest_capabilities,
    sprint_manifest_to_study_spec, sprint_mesh_to_geometry, validate_sprint_request,
};
pub use vti::{VtiField, write_fields_csv, write_vti_from_grid};
