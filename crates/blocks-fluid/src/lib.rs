//! `blocks-fluid` (Track B, M1-B): D3Q19 Lattice Boltzmann Method (LBM) fluid solver
//! with TRT (`Lambda = 3/16`) + Smagorinsky LES collision, exact SDF Bouzidi curved-wall
//! bounce-back, Guo forcing, and open inlet/outlet BCs on the shared `8³` brick-sparse backbone.

pub mod d3q19;
pub mod gpu;
pub mod model;
pub mod solver;

pub use model::{FluidBc, FluidProblem, LbmConfig};
pub use solver::{FluidResult, LbmSolver};
