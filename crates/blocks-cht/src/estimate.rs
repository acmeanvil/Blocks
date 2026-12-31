//! Two-grid discretisation-error estimate for a coupled CHT solve: the same problem solved
//! again on the `2h` grid (flow and energy), compared with the `h` result. This is the same
//! evidence the structural, thermal and flow solvers report; nothing is extrapolated.

use std::sync::atomic::AtomicBool;
use std::time::Instant;

use blocks_core::{BlocksError, EstimatedUncertainty, Result, check_cancelled};
use blocks_fluid::coarse_problem_2h;
use blocks_geometry::GeometrySource;
use blocks_gpu::WgpuBackend;
use blocks_grid::{BrickGrid, DomainMode};

use crate::model::ChtProblem;
use crate::solver::{ChtResult, ChtSolver};

/// `EstimatedUncertainty::method` of a CHT two-grid estimate.
pub const METHOD_TWO_GRID_CHT: &str = "two_grid_2h_coupled_flow_and_energy";
/// A solid temperature rise below this [K] is too small to carry a relative error.
const NEGLIGIBLE_TEMPERATURE_RISE_K: f64 = 1e-6;

#[derive(Clone, Debug)]
pub struct TwoGridChtEstimate {
    pub fine_voxel_size_m: f32,
    pub coarse_voxel_size_m: f32,
    /// Hottest solid temperature above the inlet temperature [K], on each grid.
    pub fine_temperature_rise_k: f64,
    pub coarse_temperature_rise_k: f64,
    /// `100 |rise_h - rise_2h| / rise_h`.
    pub temperature_rise_pct: f32,
    /// `100 |dp_h - dp_2h| / |dp_h|`, when both grids report a pressure drop.
    pub pressure_drop_pct: Option<f32>,
    pub solve_time_ms: f64,
}

impl TwoGridChtEstimate {
    /// The temperature-rise change is the primary figure; the pressure-drop change, when
    /// there is one, is carried in `peak_gradient_pct` so that the grade reflects the worse
    /// of the two.
    pub fn uncertainty(&self) -> EstimatedUncertainty {
        EstimatedUncertainty {
            primary_field_pct: Some(self.temperature_rise_pct),
            peak_gradient_pct: self.pressure_drop_pct,
            method: METHOD_TWO_GRID_CHT.into(),
        }
    }
}

/// Run the `2h` comparison for a completed fine CHT result.
///
/// Errors: the fine flow was not steady or its energy solve unconverged (nothing to estimate),
/// the same on the `2h` grid, the `2h` grid cannot carry the model, the solid does not heat up
/// measurably, cancellation.
pub fn two_grid_cht_estimate(
    source: &dyn GeometrySource,
    fine_grid: &BrickGrid,
    problem: &ChtProblem,
    fine: &ChtResult,
    gpu: Option<&WgpuBackend>,
    cancel: Option<&AtomicBool>,
) -> Result<TwoGridChtEstimate> {
    let t0 = Instant::now();
    if !fine.fluid.steady {
        return Err(BlocksError::SolverFailure(
            "two-grid CHT estimate: the fine flow did not reach the steady criterion, there is nothing to estimate".into(),
        ));
    }
    if !fine.energy_converged {
        return Err(BlocksError::SolverFailure(
            "two-grid CHT estimate: the fine energy solve did not converge, there is nothing to estimate".into(),
        ));
    }
    let domain_bounds = match fine_grid.mode {
        DomainMode::SolidAndFluid { domain_bounds } => domain_bounds,
        DomainMode::SolidOnly => {
            return Err(BlocksError::InvalidParameter(
                "a two-grid CHT estimate needs a grid built with DomainMode::SolidAndFluid".into(),
            ));
        }
    };
    let fine_rise = fine.solid_max_temp_k - fine.fluid_inlet_bulk_temp_k;
    if !fine_rise.is_finite() || fine_rise.abs() <= NEGLIGIBLE_TEMPERATURE_RISE_K {
        return Err(BlocksError::SolverFailure(format!(
            "two-grid CHT estimate: the solid is {fine_rise:.3e} K above the inlet, too little to carry a relative error"
        )));
    }
    check_cancelled(cancel, "before the 2h CHT error-estimate solve")?;
    let coarse_h = 2.0 * fine_grid.voxel_size;
    let coarse_grid = BrickGrid::build(
        source,
        coarse_h,
        DomainMode::SolidAndFluid { domain_bounds },
    )?;
    let mut coarse_problem = problem.clone();
    coarse_problem.fluid = coarse_problem_2h(&problem.fluid);
    coarse_problem.fluid_sequenced = false;
    let coarse = ChtSolver::solve(&coarse_grid, source, &coarse_problem, None, gpu, cancel)?;
    if !coarse.fluid.steady {
        return Err(BlocksError::SolverFailure(format!(
            "two-grid CHT estimate: the 2h flow was still changing after {} steps",
            coarse.fluid.steps_executed
        )));
    }
    if !coarse.energy_converged {
        return Err(BlocksError::SolverFailure(format!(
            "two-grid CHT estimate: the 2h energy solve stopped at residual {:.2e}",
            coarse.energy_residual
        )));
    }
    let coarse_rise = coarse.solid_max_temp_k - coarse.fluid_inlet_bulk_temp_k;
    let pct = 100.0 * (fine_rise - coarse_rise).abs() / fine_rise.abs();
    if !pct.is_finite() {
        return Err(BlocksError::NonFiniteResult(format!(
            "two-grid CHT estimate: temperature rises {fine_rise} K (h) and {coarse_rise} K (2h)"
        )));
    }
    let has_dp = |r: &ChtResult| {
        !r.confidence
            .physics_flags
            .iter()
            .any(|f| f.code == "cht_pressure_drop_unavailable")
            && r.pressure_drop_pa.is_finite()
            && r.pressure_drop_pa.abs() > 1e-9
    };
    let pressure_drop_pct = (has_dp(fine) && has_dp(&coarse))
        .then(|| {
            (100.0 * (fine.pressure_drop_pa - coarse.pressure_drop_pa).abs()
                / fine.pressure_drop_pa.abs()) as f32
        })
        .filter(|p| p.is_finite());
    Ok(TwoGridChtEstimate {
        fine_voxel_size_m: fine_grid.voxel_size,
        coarse_voxel_size_m: coarse_h,
        fine_temperature_rise_k: fine_rise,
        coarse_temperature_rise_k: coarse_rise,
        temperature_rise_pct: pct as f32,
        pressure_drop_pct,
        solve_time_ms: t0.elapsed().as_secs_f64() * 1e3,
    })
}
