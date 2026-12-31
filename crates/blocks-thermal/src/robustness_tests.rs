//! Failure-path and boundary-robustness tests for the thermal solvers.

use std::sync::atomic::AtomicBool;

use blocks_core::{ConfidenceGrade, FlagSeverity, METHOD_NOT_ESTIMATED, Material};
use blocks_geometry::BoxSdf;
use blocks_grid::{BRICK_DIM, BrickGrid, DomainMode};

use crate::gmg::ThermalSolver;
use crate::model::{ThermalBc, ThermalProblem};
use crate::operator::{ThermalSystemData, V_MIN};
use crate::sbm::SbmThermalSolver;

const Z_MIN: u16 = 5;
const Z_MAX: u16 = 6;
const T_HOT: f64 = 400.0;
const T_COLD: f64 = 300.0;
const SLAB_WIDTH_M: f32 = 0.024;

fn slab(length_m: f32, h: f32) -> (BoxSdf, BrickGrid) {
    let sdf = BoxSdf::new([0.0, 0.0, 0.0], [SLAB_WIDTH_M, SLAB_WIDTH_M, length_m]);
    let grid = BrickGrid::build(&sdf, h, DomainMode::SolidOnly).unwrap();
    assert_eq!(
        grid.regions.iter().find(|r| r.name == "z_min").unwrap().id,
        Z_MIN
    );
    assert_eq!(
        grid.regions.iter().find(|r| r.name == "z_max").unwrap().id,
        Z_MAX
    );
    (sdf, grid)
}

fn two_temperature_problem() -> ThermalProblem {
    let mut p = ThermalProblem::steady(
        &Material::aluminum_6061_t6(),
        vec![
            ThermalBc::Temperature {
                region_id: Some(Z_MIN),
                temp_k: T_HOT,
            },
            ThermalBc::Temperature {
                region_id: Some(Z_MAX),
                temp_k: T_COLD,
            },
        ],
    )
    .unwrap();
    p.relative_tolerance = 1e-7;
    p.max_iterations = 200;
    p
}

/// N-12: sweep the position of the `z_max` face through a whole voxel. Whenever the face lands
/// just inside a voxel the cut cell is a sliver (`vol_frac < V_MIN`) with no unknown; its
/// Dirichlet area must be carried by the inward neighbour, otherwise that boundary condition
/// vanishes and the slab no longer conducts.
#[test]
fn dirichlet_face_position_sweep_keeps_the_linear_conduction_profile() {
    let h = 0.001f32;
    let mut exercised_sliver = false;
    let mut worst_err = 0.0f64;
    let steps = 40;
    for s in 0..steps {
        let frac = s as f32 / steps as f32;
        let length = (9.0 + frac) * h;
        let (_, grid) = slab(length, h);
        let prob = two_temperature_problem();
        let sys = ThermalSystemData::build(&grid, &prob, None);

        // Geometry bookkeeping: all tagged boundary area is carried by some unknown.
        let total_tagged: f64 = grid.region_surface_area(Z_MAX);
        let carried = sys.carried_area_m2(Some(Z_MAX));
        assert!(
            (carried - total_tagged).abs() <= 1e-6 * total_tagged,
            "frac {frac}: carried {carried} of {total_tagged} m^2 on z_max"
        );
        assert_eq!(sys.orphaned_bc_area_m2, 0.0);
        let has_sliver = (0..grid.total_voxel_slots()).any(|i| {
            grid.surf_area[i] > 0.0
                && grid.vol_frac[i] < V_MIN
                && blocks_grid::unpack_region_id(grid.flags_region[i]) == Z_MAX
        });
        if has_sliver {
            exercised_sliver = true;
            assert!(sys.redistributed_bc_area_m2 > 0.0);
            assert!(
                sys.boundary_patches
                    .iter()
                    .any(|p| p.redistributed && p.region_id == Z_MAX)
            );
        }

        let res = ThermalSolver::solve(&grid, &prob, None, None, None)
            .unwrap_or_else(|e| panic!("frac {frac}: solve failed: {e}"));
        assert!(
            res.converged,
            "frac {frac}: rel_res {}",
            res.relative_residual
        );
        if has_sliver {
            assert!(
                res.confidence
                    .physics_flags
                    .iter()
                    .any(|f| f.code == "sliver_bc_area_redistributed"),
                "frac {frac}: redistribution must be reported"
            );
        }

        // Exact solution: T(z) = T_hot - (T_hot - T_cold) * z / L, checked at every full cell.
        for b in 0..grid.num_bricks() {
            for lz in 0..BRICK_DIM {
                for ly in 0..BRICK_DIM {
                    for lx in 0..BRICK_DIM {
                        let i = b * blocks_grid::BRICK_VOL + lx + BRICK_DIM * (ly + BRICK_DIM * lz);
                        if grid.vol_frac[i] < 0.999 {
                            continue;
                        }
                        let c = grid.voxel_center(b, lx, ly, lz);
                        // Central column only: away from the lateral edges, where single-plane
                        // cut cells make the problem slightly non-1D regardless of N-12.
                        let mid = 0.5 * SLAB_WIDTH_M;
                        if (c[0] - mid).abs() > 3.0 * h || (c[1] - mid).abs() > 3.0 * h {
                            continue;
                        }
                        let z = c[2] as f64;
                        let exact = T_HOT - (T_HOT - T_COLD) * z / length as f64;
                        let err = (res.temperature_k[i] as f64 - exact).abs() / (T_HOT - T_COLD);
                        worst_err = worst_err.max(err);
                        assert!(
                            err < 0.005,
                            "frac {frac} (sliver={has_sliver}): T({z:.5}) = {} vs exact {exact:.3} ({:.1}% of dT)",
                            res.temperature_k[i],
                            err * 100.0
                        );
                    }
                }
            }
        }
        assert!((res.min_temp_k - T_COLD).abs() < 0.2 * (T_HOT - T_COLD));
        assert!((res.max_temp_k - T_HOT).abs() < 0.2 * (T_HOT - T_COLD));
    }
    assert!(
        exercised_sliver,
        "the sweep must hit at least one sliver position"
    );
    println!(
        "N-12 sweep: worst profile error {:.2}% of dT over {steps} face positions",
        worst_err * 100.0
    );
}

#[test]
fn steady_problem_without_a_temperature_reference_is_ill_posed() {
    let (_, grid) = slab(0.008, 0.001);
    let prob = ThermalProblem::steady(
        &Material::aluminum_6061_t6(),
        vec![ThermalBc::HeatFlux {
            region_id: Some(Z_MIN),
            q_w_m2: 1000.0,
        }],
    )
    .unwrap();
    let err = ThermalSolver::solve(&grid, &prob, None, None, None).unwrap_err();
    assert_eq!(err.code(), "ill_posed", "{err}");
    assert!(
        err.to_string().contains("no temperature or convection"),
        "{err}"
    );

    let empty = ThermalProblem::steady(&Material::aluminum_6061_t6(), vec![]).unwrap();
    assert_eq!(
        ThermalSolver::solve(&grid, &empty, None, None, None)
            .unwrap_err()
            .code(),
        "ill_posed"
    );
}

#[test]
fn boundary_condition_on_a_region_with_no_area_is_ill_posed() {
    let (_, grid) = slab(0.008, 0.001);
    let prob = ThermalProblem::steady(
        &Material::aluminum_6061_t6(),
        vec![
            ThermalBc::Temperature {
                region_id: Some(Z_MIN),
                temp_k: T_HOT,
            },
            ThermalBc::Convection {
                region_id: Some(99),
                h_w_m2k: 25.0,
                t_inf_k: 293.15,
            },
        ],
    )
    .unwrap();
    let err = ThermalSolver::solve(&grid, &prob, None, None, None).unwrap_err();
    assert_eq!(err.code(), "ill_posed", "{err}");
    assert!(err.to_string().contains("zero boundary area"), "{err}");
    assert_eq!(
        SbmThermalSolver::solve(&grid, &prob, 2, None)
            .unwrap_err()
            .code(),
        "ill_posed"
    );
}

#[test]
fn unconverged_solves_escalate_in_both_thermal_solvers() {
    let (_, grid) = slab(0.008, 0.001);
    let mut prob = two_temperature_problem();
    prob.relative_tolerance = 1e-13;
    prob.max_iterations = 1;
    let res = ThermalSolver::solve(&grid, &prob, None, None, None).unwrap();
    assert!(!res.converged);
    assert_eq!(
        res.confidence.overall_grade,
        ConfidenceGrade::LowConfidenceEscalate
    );
    assert!(
        res.confidence
            .physics_flags
            .iter()
            .any(|f| { f.code == "thermal_unconverged" && f.severity == FlagSeverity::Error })
    );

    // SBM must look at its own residual: an unreachable tolerance cannot be "converged".
    prob.relative_tolerance = 1e-300;
    let sbm = SbmThermalSolver::solve(&grid, &prob, 1, None).unwrap();
    assert!(!sbm.converged);
    assert!(sbm.relative_residual > 0.0);
    assert_eq!(
        sbm.confidence.overall_grade,
        ConfidenceGrade::LowConfidenceEscalate
    );
    assert!(!sbm.confidence.escalation.reason.contains("converged with"));
}

#[test]
fn converged_solves_report_no_estimate_and_are_capped_at_directional_only() {
    let (_, grid) = slab(0.008, 0.001);
    let prob = two_temperature_problem();
    let res = ThermalSolver::solve(&grid, &prob, None, None, None).unwrap();
    assert!(res.converged && !res.warm_start_used);
    let c = &res.confidence;
    assert_eq!(c.estimated_uncertainty.method, METHOD_NOT_ESTIMATED);
    assert_eq!(c.estimated_uncertainty.primary_field_pct, None);
    assert_eq!(c.overall_grade, ConfidenceGrade::DirectionalOnly);
    assert!(c.geometry_resolution.min_wall_voxels.is_some());

    let sbm = SbmThermalSolver::solve(&grid, &prob, 3, None).unwrap();
    assert!(sbm.converged && !sbm.warm_start_used);
    let c = &sbm.confidence;
    assert_eq!(c.estimated_uncertainty.method, METHOD_NOT_ESTIMATED);
    assert_eq!(
        c.estimated_uncertainty.primary_field_pct, None,
        "no hard-coded 1%"
    );
    assert_eq!(
        c.estimated_uncertainty.peak_gradient_pct, None,
        "no hard-coded 2%"
    );
    assert_eq!(
        c.overall_grade,
        ConfidenceGrade::DirectionalOnly,
        "not unconditional BallparkReliable"
    );
}

#[test]
fn warm_start_is_reported_only_when_the_guess_was_used() {
    let (_, grid) = slab(0.008, 0.001);
    let prob = two_temperature_problem();
    let cold = ThermalSolver::solve(&grid, &prob, None, None, None).unwrap();
    let warm = ThermalSolver::solve(&grid, &prob, Some(&cold.temperature_k), None, None).unwrap();
    assert!(warm.warm_start_used);
    assert!(warm.iterations <= cold.iterations);

    let nan = vec![f32::NAN; cold.temperature_k.len()];
    let r = ThermalSolver::solve(&grid, &prob, Some(&nan), None, None).unwrap();
    assert!(!r.warm_start_used);
    assert!(r.temperature_k.iter().all(|v| v.is_finite()));
    assert!((r.max_temp_k - cold.max_temp_k).abs() < 0.05);

    let short = vec![300.0f32; 7];
    assert!(
        !ThermalSolver::solve(&grid, &prob, Some(&short), None, None)
            .unwrap()
            .warm_start_used
    );
}

#[test]
fn non_finite_and_malformed_inputs_are_errors_not_panics() {
    let (_, grid) = slab(0.008, 0.001);
    let mut prob = two_temperature_problem();
    prob.bcs[0] = ThermalBc::Temperature {
        region_id: Some(Z_MIN),
        temp_k: f64::NAN,
    };
    assert_eq!(
        ThermalSolver::solve(&grid, &prob, None, None, None)
            .unwrap_err()
            .code(),
        "invalid_parameter"
    );
    let mut prob = two_temperature_problem();
    prob.conductivity_w_mk = -1.0;
    assert!(ThermalSolver::solve(&grid, &prob, None, None, None).is_err());

    // Transient step without / with a wrong-length previous field used to index out of bounds.
    let mut tr = two_temperature_problem();
    tr.transient_dt_s = Some(0.1);
    assert_eq!(
        ThermalSolver::solve(&grid, &tr, None, None, None)
            .unwrap_err()
            .code(),
        "invalid_parameter"
    );
    let short = vec![300.0f32; 3];
    assert_eq!(
        ThermalSolver::solve(&grid, &tr, None, Some(&short), None)
            .unwrap_err()
            .code(),
        "invalid_parameter"
    );
    let n = grid.total_voxel_slots();
    let mut prev = vec![300.0f32; n];
    prev[n / 2] = f32::INFINITY;
    assert_eq!(
        ThermalSolver::solve(&grid, &tr, None, Some(&prev), None)
            .unwrap_err()
            .code(),
        "non_finite_result"
    );
}

#[test]
fn cancel_flag_stops_both_thermal_solvers() {
    let (_, grid) = slab(0.008, 0.001);
    let prob = two_temperature_problem();
    let cancel = AtomicBool::new(true);
    let e = ThermalSolver::solve_cancellable(&grid, &prob, None, None, None, Some(&cancel))
        .unwrap_err();
    assert_eq!(e.code(), "cancelled");
    let e = SbmThermalSolver::solve_cancellable(&grid, &prob, 2, None, Some(&cancel)).unwrap_err();
    assert_eq!(e.code(), "cancelled");
}

#[test]
fn sbm_without_a_dirichlet_boundary_is_ill_posed_instead_of_starting_from_300k() {
    let (_, grid) = slab(0.008, 0.001);
    let prob = ThermalProblem::steady(
        &Material::aluminum_6061_t6(),
        vec![
            ThermalBc::Convection {
                region_id: Some(Z_MAX),
                h_w_m2k: 50.0,
                t_inf_k: 293.15,
            },
            ThermalBc::HeatFlux {
                region_id: Some(Z_MIN),
                q_w_m2: 2000.0,
            },
        ],
    )
    .unwrap();
    let err = SbmThermalSolver::solve(&grid, &prob, 2, None).unwrap_err();
    assert_eq!(err.code(), "ill_posed", "{err}");
    // The standard solver handles the same problem and balances heat in = heat out.
    let res = ThermalSolver::solve(
        &grid,
        &{
            let mut p = prob.clone();
            p.relative_tolerance = 1e-7;
            p.max_iterations = 200;
            p
        },
        None,
        None,
        None,
    )
    .unwrap();
    let q_in = 2000.0 * grid.region_surface_area(Z_MIN);
    assert!(
        (res.convective_heat_loss_w - q_in).abs() < 0.01 * q_in,
        "{} vs {q_in}",
        res.convective_heat_loss_w
    );
}

/// N-22: a steady solve must conserve heat (what enters at the fixed-temperature face leaves
/// by convection). With temperatures near 300 K and a 0.02 K difference across the part, the
/// `f32` accumulation cannot resolve the field (one `f32` step at 300 K is 3e-5 K) and the two
/// heat flows disagree, although its recurrence residual claims convergence; the `f64` outer
/// loop balances them.
#[test]
fn n22_small_temperature_difference_conserves_heat_only_with_the_f64_outer_loop() {
    let (_, grid) = slab(0.048, 0.001);
    let mut prob = two_temperature_problem();
    prob.bcs = vec![
        ThermalBc::Temperature {
            region_id: Some(Z_MIN),
            temp_k: 300.02,
        },
        ThermalBc::Convection {
            region_id: Some(Z_MAX),
            h_w_m2k: 2000.0,
            t_inf_k: 300.0,
        },
    ];
    prob.relative_tolerance = 1e-10;
    prob.max_iterations = 300;

    let imbalance = |r: &crate::gmg::ThermalResult| {
        (r.dirichlet_heat_in_w - r.convective_heat_loss_w).abs() / r.dirichlet_heat_in_w.abs()
    };
    let legacy = ThermalSolver::solve_legacy_f32_accumulation(&grid, &prob).unwrap();
    let now = ThermalSolver::solve(&grid, &prob, None, None, None).unwrap();
    // The problem is linear: the same part with a 100 K difference (which f32 resolves) must
    // carry 5000 times the heat.
    let mut big = prob.clone();
    big.bcs[0] = ThermalBc::Temperature {
        region_id: Some(Z_MIN),
        temp_k: 400.0,
    };
    let q_exact = ThermalSolver::solve(&grid, &big, None, None, None)
        .unwrap()
        .convective_heat_loss_w
        * (0.02 / 100.0);
    eprintln!(
        "N-22 f32 accumulation: Q_in={:.6e} W Q_out={:.6e} W imbalance={:.2e} rel_res={:.1e} converged={}; f64 outer loop: Q_in={:.6e} W Q_out={:.6e} W imbalance={:.2e} rel_res={:.1e} converged={}; scaled from the 100 K solve Q={q_exact:.6e} W",
        legacy.dirichlet_heat_in_w,
        legacy.convective_heat_loss_w,
        imbalance(&legacy),
        legacy.relative_residual,
        legacy.converged,
        now.dirichlet_heat_in_w,
        now.convective_heat_loss_w,
        imbalance(&now),
        now.relative_residual,
        now.converged,
    );
    assert!(now.converged && now.relative_residual <= 1e-10);
    assert!(
        imbalance(&now) < 1e-6,
        "f64: imbalance {:.2e}",
        imbalance(&now)
    );
    assert!(
        (now.convective_heat_loss_w - q_exact).abs() < 1e-4 * q_exact,
        "f64: Q {} vs {q_exact}",
        now.convective_heat_loss_w
    );
    assert!(
        imbalance(&legacy) > 1e-3,
        "the f32 accumulation is expected to lose the heat balance (got {:.2e})",
        imbalance(&legacy)
    );
}
