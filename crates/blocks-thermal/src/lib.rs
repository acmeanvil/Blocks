//! `blocks-thermal` (Track A, M1-A): Matrix-free Thermal Geometric Multigrid (GMG)
//! solver with exact SDF surface-area Robin convection, heat-flux, volumetric generation,
//! and cut-cell Dirichlet boundary conditions on the shared `8³` brick-sparse backbone.

pub mod estimate;
pub mod gmg;
pub mod gpu;
pub mod model;
pub mod operator;
pub mod sbm;

#[cfg(test)]
mod robustness_tests;

pub use estimate::{
    METHOD_TWO_LEVEL_2H, TwoLevelThermalEstimate, boundary_heat_flow_w, two_level_thermal_estimate,
    two_level_thermal_estimate_with,
};
pub use gmg::{ThermalResult, ThermalSolver};
pub use model::{ThermalBc, ThermalProblem};
pub use sbm::SbmThermalSolver;
