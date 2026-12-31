//! `blocks-solid` (Track A, M2-A): Statically condensed Incompatible-Modes Q1 (`C3D8I`-equivalent)
//! matrix-free Structural Geometric Multigrid (GMG) solver, SDF-surface SPR stress recovery,
//! top-K `EntityRef`-mapped hotspots, and fast GMG-preconditioned modal frequency preview.

pub mod agfem;
pub mod element;
pub mod estimate;
pub mod gmg;
pub mod gpu;
pub mod modal;
pub mod model;
pub mod patch_refine;
pub mod stress;

#[cfg(test)]
mod analytic_tests;
#[cfg(test)]
mod robustness_tests;

pub use agfem::{AgfemStats, AgfemStructuralSolver};
pub use element::C3d8iReferenceElement;
pub use estimate::{
    METHOD_TWO_LEVEL_2H, TwoLevelModalEstimate, TwoLevelStructuralEstimate,
    two_level_modal_estimate, two_level_structural_estimate, two_level_structural_estimate_with,
};
pub use gmg::{StructuralResult, StructuralSolver};
pub use modal::{MAX_MODAL_MODES, ModalResult, ModalSolver, ModeSummary};
pub use model::{StructuralBc, StructuralProblem};
pub use patch_refine::{LocalPatchRefiner, PatchRefinementResult};
pub use stress::{
    ElementStress, HOTSPOT_QUANTITY_VON_MISES, NodalVoxelMap, RecoveredStress, StressRecovery,
};
