//! Pressure drop between two open domain faces and its two-grid discretisation-error estimate.
//!
//! The fine (`h`) pressure drop is compared with a **real** solve of the same physical problem
//! on a `2h` grid built from the same geometry (same viscosity, same lattice Mach number via
//! acoustic scaling of `tau`). `estimate_pct = 100 * |dp_h - dp_2h| / |dp_h|`, which bounds the
//! error of `dp_h` for any convergence order >= 1 in the asymptotic range; no extrapolation
//! order is assumed. A fine or `2h` run that did not reach the steady criterion is an error,
//! never an estimate.

use std::sync::atomic::AtomicBool;
use std::time::Instant;

use blocks_core::{BlocksError, EstimatedUncertainty, Result, check_cancelled};
use blocks_geometry::GeometrySource;
use blocks_gpu::WgpuBackend;
use blocks_grid::{BRICK_DIM, BRICK_VOL, BrickGrid, DomainMode};

use crate::model::{DomainFace, FluidProblem};
use crate::solver::{FluidResult, LbmSolver};
use crate::streaming::FluidFrame;

/// `EstimatedUncertainty::method` for an estimate produced by this module.
pub const METHOD_TWO_GRID_PRESSURE_DROP: &str = "two_grid_2h_pressure_drop_conservative";

/// Thickness of the band of fluid voxels averaged next to an open face, in voxels.
pub const PRESSURE_BAND_VOXELS: f32 = 1.5;

/// Fine pressure drops smaller than this [Pa] carry no usable relative error.
const NEGLIGIBLE_PRESSURE_DROP_PA: f64 = 1e-12;

/// Mean gauge pressure [Pa] over the fluid voxels within `PRESSURE_BAND_VOXELS` of the
/// outermost fluid layer on `face`, or `None` when the grid holds no fluid.
pub fn face_band_mean_pressure_pa(
    grid: &BrickGrid,
    res: &FluidResult,
    face: DomainFace,
) -> Option<f64> {
    let axis = face.axis();
    let h = grid.voxel_size;
    let coord = |b: usize, l: [usize; 3]| {
        grid.origin[axis]
            + ((grid.brick_coords[b][axis] as usize * BRICK_DIM + l[axis]) as f32 + 0.5) * h
    };
    let for_each_fluid = |f: &mut dyn FnMut(usize, f32)| {
        for b in 0..grid.num_bricks() {
            for lz in 0..BRICK_DIM {
                for ly in 0..BRICK_DIM {
                    for lx in 0..BRICK_DIM {
                        let idx = b * BRICK_VOL + lx + BRICK_DIM * (ly + BRICK_DIM * lz);
                        if res.is_fluid.get(idx).copied().unwrap_or(false) {
                            f(idx, coord(b, [lx, ly, lz]));
                        }
                    }
                }
            }
        }
    };
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for_each_fluid(&mut |_, c| {
        lo = lo.min(c);
        hi = hi.max(c);
    });
    if !lo.is_finite() {
        return None;
    }
    let band = PRESSURE_BAND_VOXELS * h;
    let (mut sum, mut n) = (0.0f64, 0usize);
    for_each_fluid(&mut |idx, c| {
        let inside = if face.outward_sign() < 0 {
            c <= lo + band
        } else {
            c >= hi - band
        };
        if inside {
            sum += res.pressure_pa[idx] as f64;
            n += 1;
        }
    });
    let mean = (n > 0).then_some(sum / n as f64)?;
    mean.is_finite().then_some(mean)
}

/// Pressure drop [Pa] from the band at the `inlet` face to the band at the `outlet` face
/// (`p_inlet - p_outlet`), or `None` when either band holds no fluid voxel or the two bands
/// coincide. A 0 Pa placeholder is never returned.
pub fn pressure_drop_pa(
    grid: &BrickGrid,
    res: &FluidResult,
    inlet: DomainFace,
    outlet: DomainFace,
) -> Option<f64> {
    if inlet == outlet || res.pressure_pa.len() != grid.total_voxel_slots() {
        return None;
    }
    let dp = face_band_mean_pressure_pa(grid, res, inlet)?
        - face_band_mean_pressure_pa(grid, res, outlet)?;
    dp.is_finite().then_some(dp)
}

#[derive(Clone, Debug, PartialEq)]
pub struct TwoGridPressureDropEstimate {
    pub fine_voxel_size_m: f32,
    pub coarse_voxel_size_m: f32,
    /// Pressure drop on the fine grid [Pa].
    pub fine_pressure_drop_pa: f64,
    /// Pressure drop on the `2h` grid [Pa].
    pub coarse_pressure_drop_pa: f64,
    /// `100 * |dp_h - dp_2h| / |dp_h|` [%].
    pub pressure_drop_pct: f32,
    pub coarse_steps: usize,
    pub solve_time_ms: f64,
}

impl TwoGridPressureDropEstimate {
    pub fn uncertainty(&self) -> EstimatedUncertainty {
        EstimatedUncertainty {
            primary_field_pct: Some(self.pressure_drop_pct),
            peak_gradient_pct: None,
            method: METHOD_TWO_GRID_PRESSURE_DROP.into(),
        }
    }
}

/// The same physical problem on a `2h` grid: `tau - 0.5` is halved so the time step doubles
/// with the spacing and the lattice Mach number is unchanged.
pub fn coarse_problem_2h(fine_problem: &FluidProblem) -> FluidProblem {
    let mut coarse = fine_problem.clone();
    coarse.config.tau_plus = (0.5 + 0.5 * (fine_problem.config.tau_plus - 0.5)).max(0.508);
    coarse
}

/// Run the `2h` comparison for a steady fine result and compare the pressure drops.
///
/// Errors: the fine run was not steady, the `2h` run was not steady within the fine run's step
/// budget (it covers twice the physical time), either pressure drop is unavailable or the fine
/// one is negligible, the `2h` grid cannot carry the model, cancellation.
#[allow(clippy::too_many_arguments)]
pub fn two_grid_pressure_drop_estimate(
    source: &dyn GeometrySource,
    fine_grid: &BrickGrid,
    problem: &FluidProblem,
    fine: &FluidResult,
    inlet: DomainFace,
    outlet: DomainFace,
    gpu: Option<&WgpuBackend>,
    cancel: Option<&AtomicBool>,
) -> Result<TwoGridPressureDropEstimate> {
    let t0 = Instant::now();
    if !fine.steady {
        return Err(BlocksError::SolverFailure(
            "two-grid estimate: the fine flow did not reach the steady criterion, there is nothing to estimate".into(),
        ));
    }
    let domain_bounds = match fine_grid.mode {
        DomainMode::SolidAndFluid { domain_bounds } => domain_bounds,
        DomainMode::SolidOnly => {
            return Err(BlocksError::InvalidParameter(
                "a two-grid fluid estimate needs a grid built with DomainMode::SolidAndFluid"
                    .into(),
            ));
        }
    };
    let fine_dp = pressure_drop_pa(fine_grid, fine, inlet, outlet).ok_or_else(|| {
        BlocksError::SolverFailure(
            "two-grid estimate: no pressure drop is available on the fine grid".into(),
        )
    })?;
    if fine_dp.abs() <= NEGLIGIBLE_PRESSURE_DROP_PA {
        return Err(BlocksError::SolverFailure(format!(
            "two-grid estimate: the fine pressure drop ({fine_dp:.3e} Pa) is too small to carry a relative error"
        )));
    }
    check_cancelled(cancel, "before the 2h error-estimate solve")?;
    let coarse_h = 2.0 * fine_grid.voxel_size;
    let coarse_grid = BrickGrid::build(
        source,
        coarse_h,
        DomainMode::SolidAndFluid { domain_bounds },
    )?;
    let coarse_problem = coarse_problem_2h(problem);
    let coarse = LbmSolver::solve_streaming(
        &coarse_grid,
        source,
        &coarse_problem,
        None,
        gpu,
        cancel,
        &mut |_: &FluidFrame| {},
    )?;
    if !coarse.steady {
        return Err(BlocksError::SolverFailure(format!(
            "two-grid estimate: the 2h flow was still changing after {} steps",
            coarse.steps_executed
        )));
    }
    let coarse_dp = pressure_drop_pa(&coarse_grid, &coarse, inlet, outlet).ok_or_else(|| {
        BlocksError::SolverFailure(
            "two-grid estimate: no pressure drop is available on the 2h grid (an open face holds no fluid voxel there)".into(),
        )
    })?;
    let pct = 100.0 * (fine_dp - coarse_dp).abs() / fine_dp.abs();
    if !pct.is_finite() {
        return Err(BlocksError::NonFiniteResult(format!(
            "two-grid estimate: pressure drops {fine_dp} Pa (h) and {coarse_dp} Pa (2h)"
        )));
    }
    Ok(TwoGridPressureDropEstimate {
        fine_voxel_size_m: fine_grid.voxel_size,
        coarse_voxel_size_m: coarse_h,
        fine_pressure_drop_pa: fine_dp,
        coarse_pressure_drop_pa: coarse_dp,
        pressure_drop_pct: pct as f32,
        coarse_steps: coarse.steps_executed,
        solve_time_ms: t0.elapsed().as_secs_f64() * 1e3,
    })
}
