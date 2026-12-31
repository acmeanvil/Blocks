//! Failure-path tests for the coupled CHT solver (CPU path, deterministic).

use std::sync::atomic::AtomicBool;

use blocks_core::{Aabb, ConfidenceGrade, FlagSeverity, METHOD_NOT_ESTIMATED, Material};
use blocks_fluid::{DomainFace, FluidBc, FluidProblem, LbmConfig};
use blocks_geometry::SphereSdf;
use blocks_grid::{BrickGrid, DomainMode};

use crate::energy::{EnergyGmgHierarchy, EnergyLevel};
use crate::model::{ChtProblem, ChtThermalBc};
use crate::solver::ChtSolver;

const H: f32 = 0.002;
const U_IN: f64 = 0.25;
const T_IN: f64 = 293.15;

fn domain() -> Aabb {
    Aabb::new([0.0, -0.016, -0.016], [0.048, 0.016, 0.016])
}

fn sphere() -> SphereSdf {
    SphereSdf::new([0.016, 0.0, 0.0], 0.006)
}

fn grid_for(s: &SphereSdf) -> BrickGrid {
    BrickGrid::build(
        s,
        H,
        DomainMode::SolidAndFluid {
            domain_bounds: domain(),
        },
    )
    .unwrap()
}

fn fluid(max_steps: usize) -> FluidProblem {
    fluid_with(max_steps, None)
}

/// `nu_eff = Some(..)` runs the lattice at a raised (declared) viscosity, as the engine does
/// when the physical cell Reynolds number is beyond what the grid can carry.
fn fluid_with(max_steps: usize, nu_eff: Option<f64>) -> FluidProblem {
    let air = Material::air_20c();
    let nu = air.kinematic_viscosity_m2_s().unwrap();
    let mut cfg =
        LbmConfig::for_characteristic_velocity(nu_eff.unwrap_or(nu), H as f64, U_IN, 0.10);
    cfg.max_steps = max_steps;
    cfg.check_interval = 20;
    let p = FluidProblem::new(
        &air,
        vec![
            FluidBc::VelocityInlet {
                face: DomainFace::XMin,
                velocity_m_s: [U_IN as f32, 0.0, 0.0],
            },
            FluidBc::PressureOutlet {
                face: DomainFace::XMax,
                pressure_pa: 0.0,
            },
        ],
        cfg,
    )
    .unwrap();
    match nu_eff {
        Some(n) => p.with_effective_viscosity(n),
        None => p,
    }
}

fn cht(thermal: Vec<ChtThermalBc>, max_steps: usize) -> ChtProblem {
    let mut bcs = vec![
        ChtThermalBc::InletTemperature {
            face: DomainFace::XMin,
            temp_k: T_IN,
        },
        ChtThermalBc::Outlet {
            face: DomainFace::XMax,
        },
    ];
    bcs.extend(thermal);
    ChtProblem::new(
        &Material::aluminum_6061_t6(),
        &Material::air_20c(),
        fluid(max_steps),
        T_IN,
        bcs,
    )
    .unwrap()
}

fn heated() -> Vec<ChtThermalBc> {
    vec![ChtThermalBc::SolidVolumetricHeat { q_w_m3: 2.0e5 }]
}

#[test]
fn heated_sphere_reports_no_estimate_and_is_never_ballpark() {
    let s = sphere();
    let g = grid_for(&s);
    let res = ChtSolver::solve(&g, &s, &cht(heated(), 60), None, None, None).unwrap();
    assert!(res.energy_converged, "residual {}", res.energy_residual);
    assert!(res.solid_max_temp_k > T_IN);
    assert_eq!(res.temperature_k.len(), g.total_voxel_slots());
    assert!(res.temperature_k.iter().all(|t| t.is_finite()));
    let c = &res.confidence;
    assert_eq!(c.estimated_uncertainty.method, METHOD_NOT_ESTIMATED);
    assert_eq!(
        c.estimated_uncertainty.primary_field_pct, None,
        "no hard-coded 10%"
    );
    assert_eq!(
        c.estimated_uncertainty.peak_gradient_pct, None,
        "no hard-coded 15%"
    );
    assert_ne!(c.overall_grade, ConfidenceGrade::BallparkReliable);
    assert!(c.escalation.recommended);
    // The unsteady 60-step flow feeding the energy equation is a Warning, not Info.
    let f = c
        .physics_flags
        .iter()
        .find(|f| f.code == "lbm_not_steady")
        .unwrap();
    assert_eq!(f.severity, FlagSeverity::Warning);
    assert!(
        c.physics_flags
            .iter()
            .filter(|f| f.code == blocks_core::FLAG_THIN_WALL)
            .count()
            <= 1
    );
}

#[test]
fn zero_heat_input_is_solved_exactly_and_not_flagged_unconverged() {
    let s = sphere();
    let g = grid_for(&s);
    let res = ChtSolver::solve(&g, &s, &cht(vec![], 40), None, None, None).unwrap();
    assert!(res.energy_converged);
    assert_eq!(res.energy_residual, 0.0);
    assert_eq!(res.energy_iterations, 0);
    assert!(
        !res.confidence
            .physics_flags
            .iter()
            .any(|f| f.code == "cht_energy_unconverged")
    );
    assert!((res.solid_max_temp_k - T_IN).abs() < 1e-9);
    assert!((res.solid_min_temp_k - T_IN).abs() < 1e-9);
}

#[test]
fn unconverged_energy_solve_escalates() {
    let s = sphere();
    let g = grid_for(&s);
    let mut prob = cht(heated(), 40);
    prob.energy_tolerance = 1e-15;
    prob.energy_max_iterations = 1;
    let res = ChtSolver::solve(&g, &s, &prob, None, None, None).unwrap();
    assert!(!res.energy_converged);
    assert_eq!(
        res.confidence.overall_grade,
        ConfidenceGrade::LowConfidenceEscalate
    );
    assert!(
        res.confidence
            .physics_flags
            .iter()
            .any(|f| { f.code == "cht_energy_unconverged" && f.severity == FlagSeverity::Error })
    );
}

#[test]
fn domain_without_solid_is_ill_posed_instead_of_reporting_ambient_as_the_solid_temperature() {
    // Sphere far outside the analysis box: the grid holds fluid only.
    let s = SphereSdf::new([1.0, 1.0, 1.0], 0.006);
    let g = grid_for(&s);
    let err = ChtSolver::solve(&g, &s, &cht(heated(), 20), None, None, None).unwrap_err();
    assert_eq!(err.code(), "ill_posed", "{err}");
    assert!(err.to_string().contains("solid voxels"), "{err}");
}

#[test]
fn malformed_problems_are_rejected_before_any_stepping() {
    let s = sphere();
    let g = grid_for(&s);

    let bad = cht(
        vec![ChtThermalBc::SolidVolumetricHeat { q_w_m3: f64::NAN }],
        20,
    );
    assert_eq!(
        ChtSolver::solve(&g, &s, &bad, None, None, None)
            .unwrap_err()
            .code(),
        "invalid_parameter"
    );

    let dup = cht(
        vec![ChtThermalBc::InletTemperature {
            face: DomainFace::XMin,
            temp_k: 350.0,
        }],
        20,
    );
    let e = ChtSolver::solve(&g, &s, &dup, None, None, None).unwrap_err();
    assert_eq!(e.code(), "invalid_parameter", "{e}");

    let mut no_inlet = cht(heated(), 20);
    no_inlet
        .thermal_bcs
        .retain(|b| !matches!(b, ChtThermalBc::InletTemperature { .. }));
    assert_eq!(
        ChtSolver::solve(&g, &s, &no_inlet, None, None, None)
            .unwrap_err()
            .code(),
        "ill_posed"
    );

    let solid_only = BrickGrid::build(&s, H, DomainMode::SolidOnly).unwrap();
    assert!(ChtSolver::solve(&solid_only, &s, &cht(heated(), 20), None, None, None).is_err());
}

#[test]
fn cancel_returns_cancelled_from_fluid_phase_and_from_the_energy_loop() {
    let s = sphere();
    let g = grid_for(&s);
    let prob = cht(heated(), 40);
    let cancel = AtomicBool::new(true);
    let e = ChtSolver::solve(&g, &s, &prob, None, None, Some(&cancel)).unwrap_err();
    assert_eq!(e.code(), "cancelled");

    let mut seq = prob.clone();
    seq.fluid_sequenced = true;
    let e = ChtSolver::solve(&g, &s, &seq, None, None, Some(&cancel)).unwrap_err();
    assert_eq!(e.code(), "cancelled");

    // Energy BiCGSTAB polls the flag itself.
    let fluid_res = blocks_fluid::LbmSolver::solve(&g, &s, &prob.fluid, None, None).unwrap();
    let (fine, rhs, _) = EnergyLevel::build_fine(&g, &fluid_res, &prob).unwrap();
    let hier = EnergyGmgHierarchy::build(fine, &g);
    let e = hier
        .solve_bicgstab(&g, &rhs, 0.0, 1e-12, 50, Some(&cancel))
        .unwrap_err();
    assert_eq!(e.code(), "cancelled");

    // And a NaN right-hand side is an error, not a NaN field.
    let mut bad = rhs.clone();
    bad[rhs.len() / 2] = f64::NAN;
    let e = hier
        .solve_bicgstab(&g, &bad, 0.0, 1e-6, 50, None)
        .unwrap_err();
    assert_eq!(e.code(), "non_finite_result");
}

#[test]
fn sequenced_cht_fields_are_indexed_by_the_callers_grid() {
    let s = sphere();
    let g = grid_for(&s);
    let mut prob = cht(heated(), 60);
    prob.fluid_sequenced = true;
    // At the physical viscosity the 2h washout stage of this under-resolved case goes
    // unstable; that must surface as a divergence error, never as a prolongated field.
    let e = ChtSolver::solve(&g, &s, &prob, None, None, None).unwrap_err();
    assert_eq!(e.code(), "solver_failure", "{e}");
    assert!(e.to_string().contains("LBM diverged"), "{e}");

    prob.fluid = fluid_with(60, Some(4.0e-4));
    prob.fluid.validate().unwrap();
    let res = ChtSolver::solve(&g, &s, &prob, None, None, None).unwrap();
    let n = g.total_voxel_slots();
    assert_eq!(res.temperature_k.len(), n);
    assert_eq!(res.fluid.velocity_m_s.len(), n);
    assert_eq!(res.fluid.pressure_pa.len(), n);
    assert_eq!(res.fluid.is_fluid.len(), n);
}

/// Item 6: a steady, converged CHT solve gets a real two-grid estimate (the coupled problem
/// solved again at `2h`); an unsteady one is refused, never given a number.
#[test]
fn two_grid_estimate_compares_a_real_2h_solve_and_refuses_an_unsteady_flow() {
    use crate::estimate::{METHOD_TWO_GRID_CHT, two_grid_cht_estimate};
    let s = sphere();
    let g = grid_for(&s);

    let unsteady_problem = cht(heated(), 60);
    let unsteady = ChtSolver::solve(&g, &s, &unsteady_problem, None, None, None).unwrap();
    assert!(!unsteady.fluid.steady);
    let e = two_grid_cht_estimate(&s, &g, &unsteady_problem, &unsteady, None, None).unwrap_err();
    assert!(e.to_string().contains("steady"), "{e}");

    // A raised (declared) viscosity lets this small case settle within the step budget.
    let mut problem = cht(heated(), 6000);
    let nu = Material::air_20c().kinematic_viscosity_m2_s().unwrap();
    problem.fluid = fluid_with(6000, Some(8.0 * nu));
    problem.fluid.config.steady_tolerance = 1e-4;
    let fine = ChtSolver::solve(&g, &s, &problem, None, None, None).unwrap();
    assert!(
        fine.fluid.steady && fine.energy_converged,
        "steps {} steady {} energy residual {}",
        fine.fluid.steps_executed,
        fine.fluid.steady,
        fine.energy_residual
    );
    let est = two_grid_cht_estimate(&s, &g, &problem, &fine, None, None).unwrap();
    eprintln!(
        "CHT two-grid: rise h={:.3} K, 2h={:.3} K ({:.1}%), pressure drop change {:?}%, {:.0} ms",
        est.fine_temperature_rise_k,
        est.coarse_temperature_rise_k,
        est.temperature_rise_pct,
        est.pressure_drop_pct,
        est.solve_time_ms
    );
    assert_eq!(est.coarse_voxel_size_m, 2.0 * H);
    assert_eq!(
        est.fine_temperature_rise_k,
        fine.solid_max_temp_k - fine.fluid_inlet_bulk_temp_k
    );
    // The 2h solve is a different discretisation: the two rises differ, by a finite amount.
    assert!(est.temperature_rise_pct.is_finite() && est.temperature_rise_pct > 0.0);
    let u = est.uncertainty();
    assert_eq!(u.method, METHOD_TWO_GRID_CHT);
    assert_eq!(u.primary_field_pct, Some(est.temperature_rise_pct));
    assert!(u.is_estimated());

    let cancel = AtomicBool::new(true);
    let e = two_grid_cht_estimate(&s, &g, &problem, &fine, None, Some(&cancel)).unwrap_err();
    assert_eq!(e.code(), "cancelled");
}
