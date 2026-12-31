//! `blocks-fluid` (Track B, M1-B): D3Q19 Lattice Boltzmann Method (LBM) fluid solver
//! with TRT (`Lambda = 3/16`) + Smagorinsky LES collision, exact SDF Bouzidi curved-wall
//! bounce-back, Guo forcing, and open inlet/outlet BCs (any domain face) on the shared `8³` brick-sparse backbone.

pub mod d3q19;
pub mod estimate;
pub mod gpu;
pub mod model;
pub mod solver;
pub mod streaming;

#[cfg(test)]
mod robustness_tests;

pub use estimate::{
    METHOD_TWO_GRID_PRESSURE_DROP, TwoGridPressureDropEstimate, coarse_problem_2h,
    face_band_mean_pressure_pa, pressure_drop_pa, two_grid_pressure_drop_estimate,
};
pub use model::{
    DomainFace, FluidBc, FluidProblem, LbmConfig, OpenBoundaries, VISCOSITY_RATIO_WARN,
};
pub use solver::{FluidResult, LbmSolver};
pub use streaming::{
    FluidFrame, compute_momentum_exchange_force, solve_sequenced, solve_sequenced_on,
};
