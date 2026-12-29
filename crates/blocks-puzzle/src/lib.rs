//! `blocks-puzzle` (M3): Seamless `Blocks -> Puzzle` ADR 0101 Design Package handoff,
//! `blocks_estimate.json` hotspot oracle (`MeshRecipe.controls` for Puzzle ADR 0019),
//! VTK ImageData (`.vti`) volumetric field exporter, and `Sprint <-> Blocks` `EntityRef`
//! semantic tag translator.

pub mod adr0101;
pub mod estimate;
pub mod sprint;
pub mod vti;

pub use adr0101::{
    DesignFieldRef, DesignInterface, DesignManifest, DesignParameter, DesignPart, FaceSignature,
    NamesManifest, PartKind, Provenance, extract_face_signatures, load_design_package_mesh,
    validate_package,
};
pub use estimate::{
    BlocksEstimate, EstimateScalars, ExportOptions, ExportedPackage, HotspotAnnotation,
    PuzzleMeshControl, PuzzleQuantity, export_puzzle_handoff, mesh_controls_from_hotspots,
};
pub use sprint::{
    SprintBcSpec, SprintHotspotSummary, SprintMaterialSpec, SprintMeshPayload, SprintTagManifest,
    SprintVerifyResponse, sprint_manifest_to_study_spec, sprint_mesh_to_geometry,
};
pub use vti::{VtiField, write_vti_from_grid};
