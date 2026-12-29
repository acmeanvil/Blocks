//! `blocks-thermal` (Track A, M1-A): Matrix-free Thermal Geometric Multigrid (GMG)
//! solver with exact SDF surface-area Robin convection, heat-flux, volumetric generation,
//! and cut-cell Dirichlet boundary conditions on the shared `8³` brick-sparse backbone.

pub mod gmg;
pub mod gpu;
pub mod model;
pub mod operator;
pub mod sbm;

pub use gmg::{ThermalResult, ThermalSolver};
pub use model::{ThermalBc, ThermalProblem};
pub use sbm::SbmThermalSolver;
