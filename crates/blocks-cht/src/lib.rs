//! `blocks-cht` (M4): Shared-Grid Inline Conjugate Heat Transfer (CHT) coupling
//! `blocks-fluid` (D3Q19 TRT+LES LBM on `wgpu` Metal/Vulkan/CPU) with a monolithic
//! conservative Finite-Volume + Exact-Galerkin GMG-preconditioned BiCGSTAB coupled
//! solid-fluid energy solver on the exact same `8³` brick-sparse grid.
//!
//! Handles extreme solid-to-fluid conductivity ratios (`k_s / k_f > 10^4`, e.g. Copper or
//! Aluminum heatsinks in Air) with zero explicit CFL stiffness, zero surface remeshing,
//! and exact global energy conservation.

pub mod energy;
pub mod estimate;
pub mod model;
pub mod solver;

#[cfg(test)]
mod robustness_tests;

pub use estimate::{METHOD_TWO_GRID_CHT, TwoGridChtEstimate, two_grid_cht_estimate};
pub use model::{ChtProblem, ChtThermalBc};
pub use solver::{ChtResult, ChtSolver};
