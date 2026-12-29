//! `blocks-solid` (Track A, M2-A): Statically condensed Incompatible-Modes Q1 (`C3D8I`-equivalent)
//! matrix-free Structural Geometric Multigrid (GMG) solver, SDF-surface SPR stress recovery,
//! top-K `EntityRef`-mapped hotspots, and fast GMG-preconditioned modal frequency preview.

pub mod agfem;
pub mod element;
pub mod gmg;
pub mod gpu;
pub mod modal;
pub mod model;
pub mod patch_refine;
pub mod stress;

pub use agfem::{AgfemStats, AgfemStructuralSolver};
pub use element::C3d8iReferenceElement;
pub use gmg::{StructuralResult, StructuralSolver};
pub use modal::{ModalResult, ModeSummary};
pub use model::{StructuralBc, StructuralProblem};
pub use patch_refine::{LocalPatchRefiner, PatchRefinementResult};
pub use stress::{ElementStress, StressRecovery};
