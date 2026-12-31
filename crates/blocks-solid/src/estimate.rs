//! Two-level discretisation-error estimate for linear static structural results (N-1b / N-2).
//!
//! The fine (`h`) result is compared with a **real** solve of the same boundary-value problem
//! on a `2h` grid built from the same geometry. The `2h` solve is started from the fine
//! solution sampled at the coarse nodes and iterated to the problem tolerance; an unconverged
//! coarse solve is an error, never an estimate. The engineering quantities compared are the
//! maximum displacement and the peak von Mises stress.
//!
//! `estimate_pct = 100 * |Q_h - Q_2h| / |Q_h|`. For a quantity converging at first order this is
//! the error of `Q_h` itself; at second order it over-states it by 3x. No extrapolation order is
//! assumed, so the number is a conservative bound in the asymptotic range and is reported as
//! such (`METHOD_TWO_LEVEL_2H`).

use std::collections::HashMap;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use blocks_core::{BlocksError, EstimatedUncertainty, Result, check_cancelled};
use blocks_geometry::GeometrySource;
use blocks_grid::{BrickGrid, DomainMode};

use crate::gmg::{SolidHierarchy, StructuralResult, StructuralSolver};
use crate::model::StructuralProblem;

/// `EstimatedUncertainty::method` for an estimate produced by this module.
pub const METHOD_TWO_LEVEL_2H: &str = "two_level_2h_resolve_conservative";

/// Evidence from the `h` vs `2h` comparison.
#[derive(Clone, Debug, PartialEq)]
pub struct TwoLevelStructuralEstimate {
    pub fine_voxel_size_m: f32,
    pub coarse_voxel_size_m: f32,
    pub fine_max_displacement_m: f64,
    pub coarse_max_displacement_m: f64,
    pub fine_peak_von_mises_pa: f64,
    pub coarse_peak_von_mises_pa: f64,
    /// `100 * |u_h - u_2h| / |u_h|` on the maximum displacement.
    pub displacement_pct: f32,
    /// `100 * |s_h - s_2h| / |s_h|` on the peak von Mises stress.
    pub peak_stress_pct: f32,
    pub coarse_iterations: usize,
    pub coarse_relative_residual: f64,
    /// `true` when the `2h` solve actually started from the sampled fine solution.
    pub coarse_started_from_fine: bool,
    pub solve_time_ms: f64,
}

impl TwoLevelStructuralEstimate {
    pub fn uncertainty(&self) -> EstimatedUncertainty {
        EstimatedUncertainty {
            primary_field_pct: Some(self.displacement_pct),
            peak_gradient_pct: Some(self.peak_stress_pct),
            method: METHOD_TWO_LEVEL_2H.into(),
        }
    }
}

fn relative_change_pct(what: &str, fine: f64, coarse: f64) -> Result<f32> {
    if !fine.is_finite() || !coarse.is_finite() {
        return Err(BlocksError::NonFiniteResult(format!(
            "two-level estimate: {what} is not finite (h: {fine}, 2h: {coarse})"
        )));
    }
    if fine.abs() <= f64::MIN_POSITIVE {
        return Err(BlocksError::SolverFailure(format!(
            "two-level estimate: fine-grid {what} is zero, a relative error is undefined"
        )));
    }
    Ok((100.0 * (fine - coarse).abs() / fine.abs()) as f32)
}

/// Trilinear sample of the fine nodal displacement field at the nodes of the coarse hierarchy.
/// Fine nodes that do not exist (outside the body) are left out and the weights renormalised.
fn sample_fine_displacement(
    fine_grid: &BrickGrid,
    fine: &StructuralResult,
    coarse_grid: &BrickGrid,
    coarse_nodes: &[[u32; 3]],
) -> Vec<f32> {
    let index: HashMap<[u32; 3], usize> = fine
        .node_grid_coords
        .iter()
        .enumerate()
        .map(|(i, &c)| (c, i))
        .collect();
    let (hf, hc) = (fine_grid.voxel_size as f64, coarse_grid.voxel_size as f64);
    let mut guess = vec![0.0f32; coarse_nodes.len() * 3];
    for (ci, n) in coarse_nodes.iter().enumerate() {
        let mut base = [0i64; 3];
        let mut frac = [0.0f64; 3];
        for a in 0..3 {
            let world = coarse_grid.origin[a] as f64 + n[a] as f64 * hc;
            let g = (world - fine_grid.origin[a] as f64) / hf;
            let f = g.floor();
            base[a] = f as i64;
            frac[a] = g - f;
        }
        let (mut acc, mut wsum) = ([0.0f64; 3], 0.0f64);
        for corner in 0..8usize {
            let mut w = 1.0f64;
            let mut key = [0u32; 3];
            let mut valid = true;
            for a in 0..3 {
                let up = (corner >> a) & 1 == 1;
                w *= if up { frac[a] } else { 1.0 - frac[a] };
                let c = base[a] + up as i64;
                if c < 0 || c > u32::MAX as i64 {
                    valid = false;
                } else {
                    key[a] = c as u32;
                }
            }
            if !valid || w <= 0.0 {
                continue;
            }
            if let Some(&fi) = index.get(&key) {
                for a in 0..3 {
                    acc[a] += w * fine.nodal_displacement_m[fi * 3 + a] as f64;
                }
                wsum += w;
            }
        }
        if wsum > 0.0 {
            for a in 0..3 {
                guess[ci * 3 + a] = (acc[a] / wsum) as f32;
            }
        }
    }
    guess
}

/// Run the `2h` comparison for a converged fine result.
///
/// `solve_coarse(coarse_grid, guess)` must solve `problem` on `coarse_grid`; `guess` is the fine
/// displacement sampled at the coarse nodes (ordering of `SolidHierarchy::build(coarse_grid)`).
/// Errors: fine result unconverged, `2h` grid cannot carry the model (ill-posed there), `2h`
/// solve unconverged, cancellation.
pub fn two_level_structural_estimate_with(
    source: &dyn GeometrySource,
    fine_grid: &BrickGrid,
    problem: &StructuralProblem,
    fine: &StructuralResult,
    cancel: Option<&AtomicBool>,
    solve_coarse: &dyn Fn(&BrickGrid, &[f32]) -> Result<StructuralResult>,
) -> Result<TwoLevelStructuralEstimate> {
    let t0 = Instant::now();
    if !fine.converged {
        return Err(BlocksError::SolverFailure(
            "two-level estimate: the fine solve did not converge, there is nothing to estimate"
                .into(),
        ));
    }
    if fine.nodal_displacement_m.len() != fine.node_grid_coords.len() * 3 {
        return Err(BlocksError::SolverFailure(
            "two-level estimate: fine displacement field does not match its node table".into(),
        ));
    }
    check_cancelled(cancel, "before the 2h error-estimate solve")?;
    let coarse_h = 2.0 * fine_grid.voxel_size;
    let coarse_grid = match fine_grid.mode {
        DomainMode::SolidOnly => BrickGrid::build(source, coarse_h, DomainMode::SolidOnly)?,
        DomainMode::SolidAndFluid { .. } => {
            return Err(BlocksError::InvalidParameter(
                "two-level structural estimate needs a solid-only grid".into(),
            ));
        }
    };
    let coarse_nodes = SolidHierarchy::build(&coarse_grid, problem)?.levels[0]
        .node_coords
        .clone();
    let guess = sample_fine_displacement(fine_grid, fine, &coarse_grid, &coarse_nodes);
    check_cancelled(cancel, "before the 2h error-estimate solve")?;
    let coarse = solve_coarse(&coarse_grid, &guess)?;
    if !coarse.converged {
        return Err(BlocksError::SolverFailure(format!(
            "two-level estimate: the 2h solve stopped at rel_res={:.2e} after {} iterations",
            coarse.relative_residual, coarse.iterations
        )));
    }
    Ok(TwoLevelStructuralEstimate {
        fine_voxel_size_m: fine_grid.voxel_size,
        coarse_voxel_size_m: coarse_h,
        fine_max_displacement_m: fine.max_displacement_m,
        coarse_max_displacement_m: coarse.max_displacement_m,
        fine_peak_von_mises_pa: fine.peak_von_mises_pa,
        coarse_peak_von_mises_pa: coarse.peak_von_mises_pa,
        displacement_pct: relative_change_pct(
            "maximum displacement",
            fine.max_displacement_m,
            coarse.max_displacement_m,
        )?,
        peak_stress_pct: relative_change_pct(
            "peak von Mises stress",
            fine.peak_von_mises_pa,
            coarse.peak_von_mises_pa,
        )?,
        coarse_iterations: coarse.iterations,
        coarse_relative_residual: coarse.relative_residual,
        coarse_started_from_fine: coarse.warm_start_used,
        solve_time_ms: t0.elapsed().as_secs_f64() * 1e3,
    })
}

/// [`two_level_structural_estimate_with`] using the GMG-PCG `StructuralSolver` (CPU) at `2h`.
pub fn two_level_structural_estimate(
    source: &dyn GeometrySource,
    fine_grid: &BrickGrid,
    problem: &StructuralProblem,
    fine: &StructuralResult,
    cancel: Option<&AtomicBool>,
) -> Result<TwoLevelStructuralEstimate> {
    two_level_structural_estimate_with(source, fine_grid, problem, fine, cancel, &|g, guess| {
        StructuralSolver::solve_cancellable(g, problem, Some(guess), None, cancel)
    })
}

/// Mesh-convergence evidence for natural frequencies: the same modal problem solved on the
/// `2h` grid, compared mode by mode (in ascending order) with the `h` result.
#[derive(Clone, Debug)]
pub struct TwoLevelModalEstimate {
    pub fine_voxel_size_m: f32,
    pub coarse_voxel_size_m: f32,
    pub coarse_frequencies_hz: Vec<f64>,
    /// `100 |f_h - f_2h| / f_h` per mode. Modes are paired by rank, so where two modes are
    /// close in frequency and swap order between the grids the figure compares different
    /// shapes; it is then larger than the true change, never smaller than the pairing allows.
    pub frequency_change_pct: Vec<f32>,
    pub solve_time_ms: f64,
}

impl TwoLevelModalEstimate {
    /// Largest per-mode change, as the primary-field uncertainty of a modal result.
    pub fn uncertainty(&self) -> EstimatedUncertainty {
        EstimatedUncertainty {
            primary_field_pct: self
                .frequency_change_pct
                .iter()
                .copied()
                .fold(None, |w: Option<f32>, p| Some(w.map_or(p, |w| w.max(p)))),
            peak_gradient_pct: None,
            method: METHOD_TWO_LEVEL_2H.into(),
        }
    }
}

/// Run the `2h` modal comparison. Errors: a fine mode is unconverged, the `2h` grid cannot
/// carry the model, a `2h` mode is unconverged, cancellation.
pub fn two_level_modal_estimate(
    source: &dyn GeometrySource,
    fine_grid: &BrickGrid,
    problem: &StructuralProblem,
    fine: &crate::modal::ModalResult,
    cancel: Option<&AtomicBool>,
) -> Result<TwoLevelModalEstimate> {
    let t0 = Instant::now();
    if !fine.converged {
        return Err(BlocksError::SolverFailure(
            "two-level modal estimate: not every fine-grid mode converged, there is nothing to estimate".into(),
        ));
    }
    check_cancelled(cancel, "before the 2h modal comparison solve")?;
    let coarse_h = 2.0 * fine_grid.voxel_size;
    let coarse_grid = match fine_grid.mode {
        DomainMode::SolidOnly => BrickGrid::build(source, coarse_h, DomainMode::SolidOnly)?,
        DomainMode::SolidAndFluid { .. } => {
            return Err(BlocksError::InvalidParameter(
                "two-level modal estimate needs a solid-only grid".into(),
            ));
        }
    };
    let coarse = crate::modal::ModalSolver::solve_cancellable(
        &coarse_grid,
        problem,
        fine.modes.len(),
        None,
        cancel,
    )?;
    if !coarse.converged {
        return Err(BlocksError::SolverFailure(
            "two-level modal estimate: the 2h modal solve did not converge".into(),
        ));
    }
    let mut change = Vec::with_capacity(fine.modes.len());
    for (f, c) in fine.modes.iter().zip(&coarse.modes) {
        change.push(relative_change_pct(
            "natural frequency",
            f.frequency_hz,
            c.frequency_hz,
        )?);
    }
    Ok(TwoLevelModalEstimate {
        fine_voxel_size_m: fine_grid.voxel_size,
        coarse_voxel_size_m: coarse_h,
        coarse_frequencies_hz: coarse.modes.iter().map(|m| m.frequency_hz).collect(),
        frequency_change_pct: change,
        solve_time_ms: t0.elapsed().as_secs_f64() * 1e3,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::StructuralBc;
    use blocks_core::Material;
    use blocks_geometry::BoxSdf;

    const L: f64 = 0.08;
    const T: f64 = 0.01;
    const P: f64 = 100.0;

    fn cantilever(h: f32) -> (BoxSdf, BrickGrid, StructuralProblem) {
        let sdf = BoxSdf::new([0.0, 0.0, 0.0], [L as f32, T as f32, T as f32]);
        let grid = BrickGrid::build(&sdf, h, DomainMode::SolidOnly).unwrap();
        let rid = |n: &str| grid.regions.iter().find(|r| r.name == n).unwrap().id;
        let mut prob = StructuralProblem::linear_static(
            &Material::structural_steel(),
            vec![
                StructuralBc::Fixed {
                    region_id: rid("x_min"),
                },
                StructuralBc::Force {
                    region_id: rid("x_max"),
                    force_n: [0.0, -P, 0.0],
                },
            ],
        )
        .unwrap();
        prob.relative_tolerance = 1e-6;
        prob.max_iterations = 2000;
        (sdf, grid, prob)
    }

    /// Timoshenko tip deflection of an end-loaded cantilever (shear coefficient 5/6).
    fn analytic_tip_deflection() -> f64 {
        let m = Material::structural_steel();
        let e = m.youngs_modulus_pa.unwrap();
        let nu = m.poissons_ratio.unwrap();
        let g = e / (2.0 * (1.0 + nu));
        let i = T.powi(4) / 12.0;
        P * L.powi(3) / (3.0 * e * i) + P * L / ((5.0 / 6.0) * g * T * T)
    }

    #[test]
    fn two_level_estimate_tracks_the_true_cantilever_error() {
        let exact = analytic_tip_deflection();
        let mut rows = Vec::new();
        for h in [0.0025f32, 0.00125] {
            let (sdf, grid, prob) = cantilever(h);
            let fine = StructuralSolver::solve(&grid, &prob, None, None).unwrap();
            assert!(fine.converged);
            let est = two_level_structural_estimate(&sdf, &grid, &prob, &fine, None).unwrap();
            let true_pct = 100.0 * (fine.max_displacement_m - exact).abs() / exact;
            println!(
                "h={h}: u_h={:.6e} u_2h={:.6e} exact={exact:.6e} true_err={true_pct:.3}% est={:.3}% stress_est={:.2}% coarse_iters={} warm={}",
                fine.max_displacement_m,
                est.coarse_max_displacement_m,
                est.displacement_pct,
                est.peak_stress_pct,
                est.coarse_iterations,
                est.coarse_started_from_fine,
            );
            assert!(est.coarse_started_from_fine);
            assert!(est.coarse_relative_residual <= prob.relative_tolerance);
            assert_eq!(est.coarse_voxel_size_m, 2.0 * h);
            rows.push((true_pct, est.displacement_pct as f64));
        }
        for (true_pct, est_pct) in &rows {
            assert!(
                est_pct >= true_pct,
                "estimate {est_pct:.2}% must bound the true error {true_pct:.2}%"
            );
            assert!(
                *est_pct <= 3.0 * true_pct,
                "estimate {est_pct:.2}% is not within 3x of the true error {true_pct:.2}%"
            );
        }
        assert!(
            rows[1].0 < rows[0].0 && rows[1].1 < rows[0].1,
            "refinement must shrink both: {rows:?}"
        );
    }

    #[test]
    fn estimate_refuses_unconverged_inputs_cancellation_and_a_2h_grid_that_loses_the_model() {
        let (sdf, grid, prob) = cantilever(0.0025);
        let fine = StructuralSolver::solve(&grid, &prob, None, None).unwrap();

        let mut unconverged = fine.clone();
        unconverged.converged = false;
        let e = two_level_structural_estimate(&sdf, &grid, &prob, &unconverged, None).unwrap_err();
        assert_eq!(e.code(), "solver_failure");

        let cancel = AtomicBool::new(true);
        let e =
            two_level_structural_estimate(&sdf, &grid, &prob, &fine, Some(&cancel)).unwrap_err();
        assert_eq!(e.code(), "cancelled");

        // A coarse solve that does not reach tolerance is an error, not a number.
        let e = two_level_structural_estimate_with(&sdf, &grid, &prob, &fine, None, &|g, guess| {
            let mut loose = prob.clone();
            loose.relative_tolerance = 1e-14;
            loose.max_iterations = 1;
            StructuralSolver::solve_cancellable(g, &loose, Some(guess), None, None)
        })
        .unwrap_err();
        assert_eq!(e.code(), "solver_failure", "{e}");
        assert!(e.to_string().contains("2h solve"), "{e}");
    }
}
