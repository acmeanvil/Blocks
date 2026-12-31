//! Two-level discretisation-error estimate for steady thermal results (N-1b / N-2).
//!
//! The fine (`h`) result is compared with a **real** solve of the same problem on a `2h` grid
//! built from the same geometry, started from the fine temperature field sampled at the coarse
//! cell centres and iterated to the problem tolerance. An unconverged `2h` solve is an error,
//! never an estimate. Compared engineering quantities: the temperature span `T_max - T_min`
//! (absolute temperatures would hide any error behind the ~300 K offset) and the boundary heat
//! flow. `estimate_pct = 100 * |Q_h - Q_2h| / |Q_h|`, which bounds the error of `Q_h` for any
//! convergence order >= 1 in the asymptotic range; no extrapolation order is assumed.

use std::sync::atomic::AtomicBool;
use std::time::Instant;

use blocks_core::{BlocksError, EstimatedUncertainty, Result, check_cancelled};
use blocks_grid::{BRICK_DIM, BRICK_VOL, BrickGrid, DomainMode, GeometrySource};

use crate::gmg::{ThermalResult, ThermalSolver};
use crate::model::ThermalProblem;

/// `EstimatedUncertainty::method` for an estimate produced by this module.
pub const METHOD_TWO_LEVEL_2H: &str = "two_level_2h_resolve_conservative";

/// Temperature spans below this [K] on both grids are treated as "uniform field, no error".
const UNIFORM_SPAN_K: f64 = 1e-6;
/// Heat flows below this [W] on the fine grid carry no usable relative error.
const NEGLIGIBLE_HEAT_FLOW_W: f64 = 1e-12;

#[derive(Clone, Debug, PartialEq)]
pub struct TwoLevelThermalEstimate {
    pub fine_voxel_size_m: f32,
    pub coarse_voxel_size_m: f32,
    pub fine_span_k: f64,
    pub coarse_span_k: f64,
    pub fine_heat_flow_w: f64,
    pub coarse_heat_flow_w: f64,
    /// `100 * |dT_h - dT_2h| / dT_h` on the temperature span.
    pub span_pct: f32,
    /// `100 * |Q_h - Q_2h| / |Q_h|` on the boundary heat flow (`None` when no heat flows).
    pub heat_flow_pct: Option<f32>,
    pub coarse_iterations: usize,
    pub coarse_relative_residual: f64,
    pub coarse_started_from_fine: bool,
    pub solve_time_ms: f64,
}

impl TwoLevelThermalEstimate {
    pub fn uncertainty(&self) -> EstimatedUncertainty {
        EstimatedUncertainty {
            primary_field_pct: Some(self.span_pct),
            peak_gradient_pct: self.heat_flow_pct,
            method: METHOD_TWO_LEVEL_2H.into(),
        }
    }
}

/// Boundary heat flow reported for a thermal result: the larger of the convective loss and the
/// magnitude of the heat entering through fixed-temperature boundaries.
pub fn boundary_heat_flow_w(res: &ThermalResult) -> f64 {
    res.convective_heat_loss_w
        .abs()
        .max(res.dirichlet_heat_in_w.abs())
}

/// Fine temperature sampled at every coarse slot centre. Coarse cells whose centre falls in a
/// fine cell without an unknown start from the mean fine temperature.
fn sample_fine_temperature(
    fine_grid: &BrickGrid,
    fine: &ThermalResult,
    coarse: &BrickGrid,
) -> Vec<f32> {
    let (mut sum, mut cnt) = (0.0f64, 0usize);
    for (i, &t) in fine.temperature_k.iter().enumerate() {
        if fine_grid.vol_frac[i] > 0.0 {
            sum += t as f64;
            cnt += 1;
        }
    }
    let mean = if cnt > 0 {
        (sum / cnt as f64) as f32
    } else {
        0.0
    };
    let hc = coarse.voxel_size;
    let mut guess = vec![0.0f32; coarse.total_voxel_slots()];
    for (b, &[bx, by, bz]) in coarse.brick_coords.iter().enumerate() {
        for lz in 0..BRICK_DIM {
            for ly in 0..BRICK_DIM {
                for lx in 0..BRICK_DIM {
                    let ci = b * BRICK_VOL + lx + BRICK_DIM * (ly + BRICK_DIM * lz);
                    if coarse.vol_frac[ci] <= 0.0 {
                        continue;
                    }
                    let p = [
                        coarse.origin[0] + ((bx as usize * BRICK_DIM + lx) as f32 + 0.5) * hc,
                        coarse.origin[1] + ((by as usize * BRICK_DIM + ly) as f32 + 0.5) * hc,
                        coarse.origin[2] + ((bz as usize * BRICK_DIM + lz) as f32 + 0.5) * hc,
                    ];
                    guess[ci] = match fine_grid.voxel_index_at(p) {
                        Some(fi) if fine_grid.vol_frac[fi] > 0.0 => fine.temperature_k[fi],
                        _ => mean,
                    };
                }
            }
        }
    }
    guess
}

/// Run the `2h` comparison for a converged steady fine result.
///
/// `solve_coarse(coarse_grid, guess)` must solve `problem` on `coarse_grid`.
/// Errors: transient problem, fine result unconverged, the `2h` grid cannot carry the model,
/// `2h` solve unconverged, cancellation.
pub fn two_level_thermal_estimate_with(
    source: &dyn GeometrySource,
    fine_grid: &BrickGrid,
    problem: &ThermalProblem,
    fine: &ThermalResult,
    cancel: Option<&AtomicBool>,
    solve_coarse: &dyn Fn(&BrickGrid, &[f32]) -> Result<ThermalResult>,
) -> Result<TwoLevelThermalEstimate> {
    let t0 = Instant::now();
    if problem.transient_dt_s.is_some() {
        return Err(BlocksError::UnsupportedFeature {
            physics: "heat_transfer".into(),
            feature: "two-level error estimate of a transient step".into(),
        });
    }
    if !fine.converged {
        return Err(BlocksError::SolverFailure(
            "two-level estimate: the fine solve did not converge, there is nothing to estimate"
                .into(),
        ));
    }
    if fine.temperature_k.len() != fine_grid.total_voxel_slots() {
        return Err(BlocksError::SolverFailure(
            "two-level estimate: fine temperature field does not match its grid".into(),
        ));
    }
    if !matches!(fine_grid.mode, DomainMode::SolidOnly) {
        return Err(BlocksError::InvalidParameter(
            "two-level thermal estimate needs a solid-only grid".into(),
        ));
    }
    check_cancelled(cancel, "before the 2h error-estimate solve")?;
    let coarse_h = 2.0 * fine_grid.voxel_size;
    let coarse_grid = BrickGrid::build(source, coarse_h, DomainMode::SolidOnly)?;
    let guess = sample_fine_temperature(fine_grid, fine, &coarse_grid);
    check_cancelled(cancel, "before the 2h error-estimate solve")?;
    let coarse = solve_coarse(&coarse_grid, &guess)?;
    if !coarse.converged {
        return Err(BlocksError::SolverFailure(format!(
            "two-level estimate: the 2h solve stopped at rel_res={:.2e} after {} iterations",
            coarse.relative_residual, coarse.iterations
        )));
    }

    let fine_span = fine.max_temp_k - fine.min_temp_k;
    let coarse_span = coarse.max_temp_k - coarse.min_temp_k;
    let (fine_q, coarse_q) = (boundary_heat_flow_w(fine), boundary_heat_flow_w(&coarse));
    for (what, v) in [
        ("fine temperature span", fine_span),
        ("2h temperature span", coarse_span),
        ("fine heat flow", fine_q),
        ("2h heat flow", coarse_q),
    ] {
        if !v.is_finite() {
            return Err(BlocksError::NonFiniteResult(format!(
                "two-level estimate: {what} is {v}"
            )));
        }
    }
    let span_pct = if fine_span.abs() <= UNIFORM_SPAN_K {
        if coarse_span.abs() <= UNIFORM_SPAN_K {
            0.0
        } else {
            return Err(BlocksError::SolverFailure(format!(
                "two-level estimate: the fine field is uniform but the 2h field spans {coarse_span:.3e} K; the grids disagree qualitatively"
            )));
        }
    } else {
        (100.0 * (fine_span - coarse_span).abs() / fine_span.abs()) as f32
    };
    let heat_flow_pct = (fine_q > NEGLIGIBLE_HEAT_FLOW_W)
        .then(|| (100.0 * (fine_q - coarse_q).abs() / fine_q) as f32);

    Ok(TwoLevelThermalEstimate {
        fine_voxel_size_m: fine_grid.voxel_size,
        coarse_voxel_size_m: coarse_h,
        fine_span_k: fine_span,
        coarse_span_k: coarse_span,
        fine_heat_flow_w: fine_q,
        coarse_heat_flow_w: coarse_q,
        span_pct,
        heat_flow_pct,
        coarse_iterations: coarse.iterations,
        coarse_relative_residual: coarse.relative_residual,
        coarse_started_from_fine: coarse.warm_start_used,
        solve_time_ms: t0.elapsed().as_secs_f64() * 1e3,
    })
}

/// [`two_level_thermal_estimate_with`] using the GMG-PCG `ThermalSolver` (CPU) at `2h`.
pub fn two_level_thermal_estimate(
    source: &dyn GeometrySource,
    fine_grid: &BrickGrid,
    problem: &ThermalProblem,
    fine: &ThermalResult,
    cancel: Option<&AtomicBool>,
) -> Result<TwoLevelThermalEstimate> {
    two_level_thermal_estimate_with(source, fine_grid, problem, fine, cancel, &|g, guess| {
        ThermalSolver::solve_cancellable(g, problem, Some(guess), None, None, cancel)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ThermalBc;
    use blocks_core::Material;
    use blocks_geometry::BoxSdf;

    const L: f64 = 0.04;
    const W: f64 = 0.008;
    const H_CONV: f64 = 400.0;
    const T_BASE: f64 = 400.0;
    const T_INF: f64 = 300.0;

    /// Square pin fin: base (`x_min`) at `T_BASE`, the four sides convect, the tip is adiabatic.
    fn fin(h: f32) -> (BoxSdf, BrickGrid, ThermalProblem) {
        let sdf = BoxSdf::new([0.0, 0.0, 0.0], [L as f32, W as f32, W as f32]);
        let grid = BrickGrid::build(&sdf, h, DomainMode::SolidOnly).unwrap();
        let rid = |n: &str| Some(grid.regions.iter().find(|r| r.name == n).unwrap().id);
        let mut bcs = vec![ThermalBc::Temperature {
            region_id: rid("x_min"),
            temp_k: T_BASE,
        }];
        for side in ["y_min", "y_max", "z_min", "z_max"] {
            bcs.push(ThermalBc::Convection {
                region_id: rid(side),
                h_w_m2k: H_CONV,
                t_inf_k: T_INF,
            });
        }
        let mut prob = ThermalProblem::steady(&Material::aluminum_6061_t6(), bcs).unwrap();
        prob.relative_tolerance = 1e-8;
        prob.max_iterations = 500;
        (sdf, grid, prob)
    }

    /// 1-D fin theory with adiabatic tip: `Q = sqrt(h P k A) * theta_b * tanh(mL)`,
    /// `theta_tip = theta_b / cosh(mL)`.
    fn analytic() -> (f64, f64) {
        let k = Material::aluminum_6061_t6()
            .thermal_conductivity_w_mk
            .unwrap();
        let (p, a) = (4.0 * W, W * W);
        let m = (H_CONV * p / (k * a)).sqrt();
        let theta_b = T_BASE - T_INF;
        let q = (H_CONV * p * k * a).sqrt() * theta_b * (m * L).tanh();
        let span = theta_b * (1.0 - 1.0 / (m * L).cosh());
        (q, span)
    }

    #[test]
    fn two_level_estimate_tracks_the_true_pin_fin_error() {
        let (q_exact, span_exact) = analytic();
        let mut rows = Vec::new();
        for h in [0.002f32, 0.001] {
            let (sdf, grid, prob) = fin(h);
            let fine = ThermalSolver::solve(&grid, &prob, None, None, None).unwrap();
            assert!(fine.converged, "res {}", fine.relative_residual);
            let est = two_level_thermal_estimate(&sdf, &grid, &prob, &fine, None).unwrap();
            let q_true = 100.0 * (boundary_heat_flow_w(&fine) - q_exact).abs() / q_exact;
            let span_true = 100.0 * (est.fine_span_k - span_exact).abs() / span_exact;
            println!(
                "h={h}: Q_h={:.4} Q_2h={:.4} Q_exact={q_exact:.4} true={q_true:.3}% est={:.3}% | span_h={:.3} span_2h={:.3} exact={span_exact:.3} true={span_true:.3}% est={:.3}% | coarse_iters={} warm={}",
                est.fine_heat_flow_w,
                est.coarse_heat_flow_w,
                est.heat_flow_pct.unwrap(),
                est.fine_span_k,
                est.coarse_span_k,
                est.span_pct,
                est.coarse_iterations,
                est.coarse_started_from_fine,
            );
            assert!(est.coarse_started_from_fine);
            assert!(est.coarse_relative_residual <= prob.relative_tolerance);
            rows.push((
                q_true,
                est.heat_flow_pct.unwrap() as f64,
                span_true,
                est.span_pct as f64,
            ));
        }
        // 1-D fin theory is itself only accurate to O(Bi) ~ 0.5 % here, so this case checks
        // the bound (estimate >= true error) and that a few-percent error is not reported as
        // tens of percent; the exact-solution case below checks the tracking.
        for (q_true, q_est, span_true, span_est) in &rows {
            assert!(
                q_est >= q_true,
                "heat-flow estimate {q_est:.2}% < true error {q_true:.2}%"
            );
            assert!(
                span_est >= span_true,
                "span estimate {span_est:.2}% < true error {span_true:.2}%"
            );
            assert!(*q_est < 5.0 && *span_est < 5.0, "{rows:?}");
        }
    }

    const Q_GEN: f64 = 1.0e7;

    /// Bar with uniform heat generation and both ends held at `T_INF`; lateral faces adiabatic.
    /// Exact in 3-D: `T(x) = T0 + q x (L - x) / (2k)`, span `q L^2 / (8k)`, heat out `q V`.
    fn generating_bar(h: f32) -> (BoxSdf, BrickGrid, ThermalProblem) {
        let sdf = BoxSdf::new([0.0, 0.0, 0.0], [L as f32, W as f32, W as f32]);
        let grid = BrickGrid::build(&sdf, h, DomainMode::SolidOnly).unwrap();
        let rid = |n: &str| Some(grid.regions.iter().find(|r| r.name == n).unwrap().id);
        let mut prob = ThermalProblem::steady(
            &Material::aluminum_6061_t6(),
            vec![
                ThermalBc::Temperature {
                    region_id: rid("x_min"),
                    temp_k: T_INF,
                },
                ThermalBc::Temperature {
                    region_id: rid("x_max"),
                    temp_k: T_INF,
                },
                ThermalBc::HeatGeneration { q_w_m3: Q_GEN },
            ],
        )
        .unwrap();
        prob.relative_tolerance = 1e-8;
        prob.max_iterations = 500;
        (sdf, grid, prob)
    }

    #[test]
    fn two_level_estimate_tracks_the_true_error_of_a_heat_generating_bar() {
        let k = Material::aluminum_6061_t6()
            .thermal_conductivity_w_mk
            .unwrap();
        let span_exact = Q_GEN * L * L / (8.0 * k);
        let q_exact = Q_GEN * L * W * W;
        let mut rows = Vec::new();
        for h in [0.002f32, 0.001] {
            let (sdf, grid, prob) = generating_bar(h);
            let fine = ThermalSolver::solve(&grid, &prob, None, None, None).unwrap();
            assert!(fine.converged, "res {}", fine.relative_residual);
            let est = two_level_thermal_estimate(&sdf, &grid, &prob, &fine, None).unwrap();
            let span_true = 100.0 * (est.fine_span_k - span_exact).abs() / span_exact;
            let q_true = 100.0 * (est.fine_heat_flow_w - q_exact).abs() / q_exact;
            println!(
                "bar h={h}: span_h={:.4} span_2h={:.4} exact={span_exact:.4} true={span_true:.3}% est={:.3}% | Q_h={:.4} Q_2h={:.4} exact={q_exact:.4} true={q_true:.3}% est={:.3}%",
                est.fine_span_k,
                est.coarse_span_k,
                est.span_pct,
                est.fine_heat_flow_w,
                est.coarse_heat_flow_w,
                est.heat_flow_pct.unwrap(),
            );
            rows.push((
                span_true,
                est.span_pct as f64,
                q_true,
                est.heat_flow_pct.unwrap() as f64,
            ));
        }
        for (span_true, span_est, q_true, q_est) in &rows {
            assert!(
                span_est >= span_true,
                "span estimate {span_est:.2}% < true error {span_true:.2}%"
            );
            assert!(
                q_est >= q_true,
                "heat-flow estimate {q_est:.2}% < true error {q_true:.2}%"
            );
        }
        // On the resolved grid the estimate is within 4x of the true error ...
        assert!(
            rows[1].1 <= 4.0 * rows[1].0 && rows[1].3 <= 4.0 * rows[1].2,
            "{rows:?}"
        );
        // ... and both the error and its estimate shrink under refinement.
        assert!(rows[1].0 < rows[0].0 && rows[1].1 < rows[0].1, "{rows:?}");
        assert!(rows[1].2 < rows[0].2 && rows[1].3 < rows[0].3, "{rows:?}");
    }

    #[test]
    fn estimate_refuses_transient_unconverged_cancelled_and_unconverged_2h_inputs() {
        let (sdf, grid, prob) = generating_bar(0.002);
        let fine = ThermalSolver::solve(&grid, &prob, None, None, None).unwrap();

        let mut bad = fine.clone();
        bad.converged = false;
        assert_eq!(
            two_level_thermal_estimate(&sdf, &grid, &prob, &bad, None)
                .unwrap_err()
                .code(),
            "solver_failure"
        );
        let mut transient = prob.clone();
        transient.transient_dt_s = Some(1.0);
        assert_eq!(
            two_level_thermal_estimate(&sdf, &grid, &transient, &fine, None)
                .unwrap_err()
                .code(),
            "unsupported_feature"
        );
        let cancel = AtomicBool::new(true);
        assert_eq!(
            two_level_thermal_estimate(&sdf, &grid, &prob, &fine, Some(&cancel))
                .unwrap_err()
                .code(),
            "cancelled"
        );
        let e = two_level_thermal_estimate_with(&sdf, &grid, &prob, &fine, None, &|g, guess| {
            let mut loose = prob.clone();
            loose.relative_tolerance = 1e-14;
            loose.max_iterations = 1;
            ThermalSolver::solve_cancellable(g, &loose, Some(guess), None, None, None)
        })
        .unwrap_err();
        assert!(e.to_string().contains("2h solve"), "{e}");
    }
}
