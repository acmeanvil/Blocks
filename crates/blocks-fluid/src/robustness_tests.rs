//! Failure-path tests for the LBM solver: unsupported boundaries, divergence, cancellation,
//! honest steadiness / viscosity reporting. All run on the CPU path so they are deterministic
//! on GPU-less machines.

use std::sync::atomic::{AtomicBool, Ordering};

use blocks_core::{Aabb, ConfidenceGrade, FlagSeverity, METHOD_NOT_ESTIMATED, Material};
use blocks_geometry::SphereSdf;
use blocks_grid::{BrickGrid, DomainMode};

use crate::d3q19::Q;
use crate::model::{DomainFace, FluidBc, FluidProblem, LbmConfig};
use crate::solver::LbmSolver;
use crate::streaming::{FluidFrame, solve_sequenced, solve_sequenced_on};

const H: f32 = 0.002;
const U_IN: f64 = 0.005;

fn domain() -> Aabb {
    Aabb::new([0.0, -0.016, -0.016], [0.048, 0.016, 0.016])
}

fn sphere() -> SphereSdf {
    SphereSdf::new([0.016, 0.0, 0.0], 0.004)
}

fn grid() -> BrickGrid {
    BrickGrid::build(
        &sphere(),
        H,
        DomainMode::SolidAndFluid {
            domain_bounds: domain(),
        },
    )
    .unwrap()
}

fn config(max_steps: usize, check: usize) -> LbmConfig {
    let nu = Material::water_20c().kinematic_viscosity_m2_s().unwrap();
    let mut cfg = LbmConfig::for_characteristic_velocity(nu, H as f64, U_IN, 0.09);
    cfg.max_steps = max_steps;
    cfg.check_interval = check;
    cfg
}

fn open_bcs() -> Vec<FluidBc> {
    vec![
        FluidBc::VelocityInlet {
            face: DomainFace::XMin,
            velocity_m_s: [U_IN as f32, 0.0, 0.0],
        },
        FluidBc::PressureOutlet {
            face: DomainFace::XMax,
            pressure_pa: 0.0,
        },
        FluidBc::Periodic { axis: 1 },
        FluidBc::Periodic { axis: 2 },
    ]
}

fn problem(bcs: Vec<FluidBc>, max_steps: usize, check: usize) -> FluidProblem {
    FluidProblem::new(&Material::water_20c(), bcs, config(max_steps, check)).unwrap()
}

#[test]
fn symmetry_is_refused_and_open_faces_must_be_distinct_inward_and_not_periodic() {
    let g = grid();
    let s = sphere();

    let mut bcs = open_bcs();
    bcs.push(FluidBc::Symmetry {
        face: DomainFace::YMin,
    });
    let e = LbmSolver::solve(&g, &s, &problem(bcs, 10, 10), None, None).unwrap_err();
    assert_eq!(e.code(), "unsupported_feature", "{e}");
    assert!(e.to_string().contains("symmetry"), "{e}");

    // An inlet whose velocity does not point into the domain through its face is refused on
    // every face (the closure would otherwise solve for a meaningless density).
    for face in DomainFace::ALL {
        let mut tangential = [0.0f32; 3];
        tangential[(face.axis() + 1) % 3] = U_IN as f32;
        let mut outward = [0.0f32; 3];
        outward[face.axis()] = face.outward_sign() as f32 * U_IN as f32;
        let outlet = DomainFace::ALL[(face.code() as usize + 2) % 6];
        for velocity_m_s in [tangential, outward] {
            let bcs = vec![
                FluidBc::VelocityInlet { face, velocity_m_s },
                FluidBc::PressureOutlet {
                    face: outlet,
                    pressure_pa: 0.0,
                },
            ];
            let e = LbmSolver::solve(&g, &s, &problem(bcs, 10, 10), None, None).unwrap_err();
            assert_eq!(e.code(), "invalid_parameter", "inlet on {face:?}: {e}");
            assert!(e.to_string().contains("point into the domain"), "{e}");
        }
    }

    // Inlet and outlet on the same face.
    let bcs = vec![
        FluidBc::VelocityInlet {
            face: DomainFace::XMin,
            velocity_m_s: [U_IN as f32, 0.0, 0.0],
        },
        FluidBc::PressureOutlet {
            face: DomainFace::XMin,
            pressure_pa: 0.0,
        },
    ];
    let e = LbmSolver::solve(&g, &s, &problem(bcs, 10, 10), None, None).unwrap_err();
    assert_eq!(e.code(), "invalid_parameter", "{e}");
    assert!(e.to_string().contains("different domain faces"), "{e}");

    // An open face on a periodic axis (inlet axis and outlet axis are both checked).
    for (periodic_axis, outlet) in [(0u8, DomainFace::XMax), (1, DomainFace::YMax)] {
        let bcs = vec![
            FluidBc::VelocityInlet {
                face: DomainFace::XMin,
                velocity_m_s: [U_IN as f32, 0.0, 0.0],
            },
            FluidBc::PressureOutlet {
                face: outlet,
                pressure_pa: 0.0,
            },
            FluidBc::Periodic {
                axis: periodic_axis,
            },
        ];
        let e = LbmSolver::solve(&g, &s, &problem(bcs, 10, 10), None, None).unwrap_err();
        assert_eq!(e.code(), "invalid_parameter", "{e}");
        assert!(e.to_string().contains("cannot be periodic"), "{e}");
    }
}

/// A round duct of radius `R` along `axis` through the middle of the domain (solid outside).
struct Duct {
    axis: usize,
    centre: [f32; 3],
    radius: f32,
    bounds: Aabb,
}

impl blocks_geometry::GeometrySource for Duct {
    fn bounds(&self) -> Aabb {
        self.bounds
    }
    fn content_hash(&self) -> u64 {
        0xD0C7 + self.axis as u64
    }
    fn classify_aabb(&self, _: Aabb, _: f32) -> blocks_geometry::IntervalClass {
        blocks_geometry::IntervalClass::Intersecting
    }
    fn eval_sdf_batch(&self, points: &[[f32; 3]], out_phi: &mut [f32]) {
        let (a, b) = ((self.axis + 1) % 3, (self.axis + 2) % 3);
        for (p, o) in points.iter().zip(out_phi.iter_mut()) {
            let r = ((p[a] - self.centre[a]).powi(2) + (p[b] - self.centre[b]).powi(2)).sqrt();
            *o = self.radius - r;
        }
    }
    fn feature_regions(&self) -> &[blocks_core::FeatureRegion] {
        &[]
    }
    fn tag_boundary_voxels(&self, _: &[[f32; 3]], _: &[[f32; 3]], _: f32, out: &mut [u16]) {
        out.fill(0);
    }
}

const DUCT_H: f32 = 0.001;
const DUCT_LEN: f32 = 0.032;
const DUCT_HALF: f32 = 0.008;
const DUCT_R: f32 = 0.006;
const DUCT_U: f64 = 0.004;

/// Duct flow entering through `inlet` and leaving through the opposite face.
fn duct_case(inlet: DomainFace, steps: usize) -> (BrickGrid, Duct, FluidProblem, DomainFace) {
    duct_case_with(inlet, steps, 1.0)
}

/// `duct_case` with the fluid's viscosity multiplied by `viscosity_scale`.
fn duct_case_with(
    inlet: DomainFace,
    steps: usize,
    viscosity_scale: f64,
) -> (BrickGrid, Duct, FluidProblem, DomainFace) {
    let axis = inlet.axis();
    let (mut lo, mut hi) = ([-DUCT_HALF; 3], [DUCT_HALF; 3]);
    lo[axis] = 0.0;
    hi[axis] = DUCT_LEN;
    let bounds = Aabb::new(lo, hi);
    let duct = Duct {
        axis,
        centre: [0.0; 3],
        radius: DUCT_R,
        bounds,
    };
    let grid = BrickGrid::build(
        &duct,
        DUCT_H,
        DomainMode::SolidAndFluid {
            domain_bounds: bounds,
        },
    )
    .unwrap();
    let outlet = DomainFace::ALL[(inlet.code() ^ 1) as usize];
    let mut velocity_m_s = [0.0f32; 3];
    velocity_m_s[axis] = -(inlet.outward_sign() as f32) * DUCT_U as f32;
    let mut fluid = Material::water_20c();
    fluid.dynamic_viscosity_pa_s = fluid.dynamic_viscosity_pa_s.map(|mu| mu * viscosity_scale);
    let nu = fluid.kinematic_viscosity_m2_s().unwrap();
    let mut cfg = LbmConfig::for_characteristic_velocity(nu, DUCT_H as f64, DUCT_U, 0.09);
    cfg.smagorinsky_cs = 0.0;
    cfg.max_steps = steps;
    cfg.check_interval = steps;
    let prob = FluidProblem::new(
        &fluid,
        vec![
            FluidBc::VelocityInlet {
                face: inlet,
                velocity_m_s,
            },
            FluidBc::PressureOutlet {
                face: outlet,
                pressure_pa: 0.0,
            },
        ],
        cfg,
    )
    .unwrap();
    (grid, duct, prob, outlet)
}

#[test]
fn duct_flow_through_every_face_pair_matches_the_x_axis_result() {
    // The lattice and the grid are invariant under axis permutations and reflections, so the
    // same duct driven through any face must reproduce the x_min -> x_max flow.
    let steps = 600;
    let (g_ref, d_ref, p_ref, out_ref) = duct_case(DomainFace::XMin, steps);
    let reference = LbmSolver::solve(&g_ref, &d_ref, &p_ref, None, None).unwrap();
    let dp_ref = crate::pressure_drop_pa(&g_ref, &reference, DomainFace::XMin, out_ref).unwrap();
    assert!(
        dp_ref > 0.0,
        "the reference duct must lose pressure: {dp_ref}"
    );
    assert!(
        reference.max_velocity_m_s > 1.2 * DUCT_U,
        "{}",
        reference.max_velocity_m_s
    );

    // Axial velocity along the duct axis, from the inlet end to the outlet end.
    let centreline = |grid: &BrickGrid, res: &crate::FluidResult, inlet: DomainFace| {
        let axis = inlet.axis();
        (0..(DUCT_LEN / DUCT_H) as usize)
            .map(|k| {
                let s = (k as f32 + 0.5) * DUCT_H;
                let mut p = [0.5 * DUCT_H; 3];
                p[axis] = if inlet.outward_sign() < 0 {
                    s
                } else {
                    DUCT_LEN - s
                };
                let i = grid.voxel_index_at(p).unwrap();
                -(inlet.outward_sign() as f32) * res.velocity_m_s[i][axis]
            })
            .collect::<Vec<f32>>()
    };
    let line_ref = centreline(&g_ref, &reference, DomainFace::XMin);

    let gpu = blocks_gpu::WgpuBackend::new().ok();
    for inlet in [
        DomainFace::XMax,
        DomainFace::YMin,
        DomainFace::YMax,
        DomainFace::ZMin,
        DomainFace::ZMax,
    ] {
        let (grid, duct, prob, outlet) = duct_case(inlet, steps);
        let res = LbmSolver::solve(&grid, &duct, &prob, None, None).unwrap();
        let dp = crate::pressure_drop_pa(&grid, &res, inlet, outlet).unwrap();
        let line = centreline(&grid, &res, inlet);
        let worst = line
            .iter()
            .zip(&line_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "duct inlet {:?}: dp={dp:.6e} Pa (x: {dp_ref:.6e}), max_u={:.6e} (x: {:.6e}), centreline diff={worst:.2e}",
            inlet, res.max_velocity_m_s, reference.max_velocity_m_s
        );
        assert!(
            (dp - dp_ref).abs() < 1e-3 * dp_ref.abs(),
            "{inlet:?}: pressure drop {dp} vs x-axis {dp_ref}"
        );
        assert!(
            (res.max_velocity_m_s - reference.max_velocity_m_s).abs()
                < 1e-3 * reference.max_velocity_m_s,
            "{inlet:?}: max velocity {} vs {}",
            res.max_velocity_m_s,
            reference.max_velocity_m_s
        );
        assert!(
            worst < 1e-3 * DUCT_U as f32,
            "{inlet:?}: centreline profile differs by {worst}"
        );
        // Drag on the wall points downstream with the same magnitude.
        let downstream = -(inlet.outward_sign() as f64) * res.drag_force_n[inlet.axis()];
        assert!(
            (downstream - reference.drag_force_n[0]).abs() < 1e-3 * reference.drag_force_n[0].abs(),
            "{inlet:?}: wall force {downstream} vs {}",
            reference.drag_force_n[0]
        );

        // The WGSL kernel applies the same closure on that face.
        if let Some(gpu_be) = &gpu {
            let r_gpu = LbmSolver::solve(&grid, &duct, &prob, None, Some(gpu_be)).unwrap();
            let dp_gpu = crate::pressure_drop_pa(&grid, &r_gpu, inlet, outlet).unwrap();
            assert!(
                (dp_gpu - dp).abs() < 1e-3 * dp.abs(),
                "{inlet:?}: GPU pressure drop {dp_gpu} vs CPU {dp}"
            );
            assert!(
                (r_gpu.max_velocity_m_s - res.max_velocity_m_s).abs() < 1e-4 * res.max_velocity_m_s,
                "{inlet:?}: GPU max velocity {} vs CPU {}",
                r_gpu.max_velocity_m_s,
                res.max_velocity_m_s
            );
        }
    }
}

#[test]
fn two_grid_pressure_drop_estimate_compares_a_real_2h_solve_and_refuses_unsteady_runs() {
    use crate::estimate::{METHOD_TWO_GRID_PRESSURE_DROP, two_grid_pressure_drop_estimate};

    // Not steady: nothing to estimate.
    let (grid, duct, prob, outlet) = duct_case(DomainFace::YMin, 40);
    let res = LbmSolver::solve(&grid, &duct, &prob, None, None).unwrap();
    assert!(!res.steady);
    let e = two_grid_pressure_drop_estimate(
        &duct,
        &grid,
        &prob,
        &res,
        DomainFace::YMin,
        outlet,
        None,
        None,
    )
    .unwrap_err();
    assert_eq!(e.code(), "solver_failure", "{e}");
    assert!(e.to_string().contains("steady"), "{e}");

    // Steady creeping duct flow (10x water's viscosity keeps the 2h lattice, where the duct
    // is only 3 voxels in radius, well inside its stable range): the estimate is the measured
    // h-vs-2h difference.
    let (grid, duct, mut prob, outlet) = duct_case_with(DomainFace::YMin, 6000, 10.0);
    prob.config.check_interval = 200;
    prob.config.steady_tolerance = 1e-4;
    let res = LbmSolver::solve(&grid, &duct, &prob, None, None).unwrap();
    assert!(res.steady, "duct flow should reach the steady criterion");
    let est = two_grid_pressure_drop_estimate(
        &duct,
        &grid,
        &prob,
        &res,
        DomainFace::YMin,
        outlet,
        None,
        None,
    )
    .unwrap();
    eprintln!("two-grid duct estimate: {est:?}");
    assert_eq!(est.coarse_voxel_size_m, 2.0 * DUCT_H);
    assert!(est.fine_pressure_drop_pa > 0.0 && est.coarse_pressure_drop_pa > 0.0);
    let want = 100.0 * (est.fine_pressure_drop_pa - est.coarse_pressure_drop_pa).abs()
        / est.fine_pressure_drop_pa;
    assert!((est.pressure_drop_pct as f64 - want).abs() < 1e-3);
    assert!(est.pressure_drop_pct > 0.0 && est.pressure_drop_pct < 100.0);
    let u = est.uncertainty();
    assert_eq!(u.method, METHOD_TWO_GRID_PRESSURE_DROP);
    assert_eq!(u.primary_field_pct, Some(est.pressure_drop_pct));

    // Cancellation is an error, never a partial estimate.
    let cancel = AtomicBool::new(true);
    let e = two_grid_pressure_drop_estimate(
        &duct,
        &grid,
        &prob,
        &res,
        DomainFace::YMin,
        outlet,
        None,
        Some(&cancel),
    )
    .unwrap_err();
    assert_eq!(e.code(), "cancelled", "{e}");
}

#[test]
fn duplicate_or_unpaired_open_boundaries_and_undriven_flow_are_errors() {
    let g = grid();
    let s = sphere();

    let mut bcs = open_bcs();
    bcs.push(FluidBc::VelocityInlet {
        face: DomainFace::XMin,
        velocity_m_s: [0.01, 0.0, 0.0],
    });
    let e = LbmSolver::solve(&g, &s, &problem(bcs, 10, 10), None, None).unwrap_err();
    assert_eq!(e.code(), "invalid_parameter", "{e}");
    assert!(
        e.to_string().contains("more than one velocity inlet"),
        "{e}"
    );

    let mut bcs = open_bcs();
    bcs.push(FluidBc::PressureOutlet {
        face: DomainFace::XMax,
        pressure_pa: 5.0,
    });
    let e = LbmSolver::solve(&g, &s, &problem(bcs, 10, 10), None, None).unwrap_err();
    assert!(
        e.to_string().contains("more than one pressure outlet"),
        "{e}"
    );

    let bcs = vec![FluidBc::VelocityInlet {
        face: DomainFace::XMin,
        velocity_m_s: [0.005, 0.0, 0.0],
    }];
    let e = LbmSolver::solve(&g, &s, &problem(bcs, 10, 10), None, None).unwrap_err();
    assert_eq!(e.code(), "ill_posed", "{e}");

    let bcs = vec![FluidBc::Periodic { axis: 1 }];
    let e = LbmSolver::solve(&g, &s, &problem(bcs, 10, 10), None, None).unwrap_err();
    assert_eq!(e.code(), "ill_posed", "{e}");
    assert!(e.to_string().contains("nothing drives the flow"), "{e}");

    let mut bcs = open_bcs();
    bcs.push(FluidBc::Periodic { axis: 0 });
    assert!(LbmSolver::solve(&g, &s, &problem(bcs, 10, 10), None, None).is_err());

    let mut p = problem(open_bcs(), 10, 10);
    p.bcs[0] = FluidBc::VelocityInlet {
        face: DomainFace::XMin,
        velocity_m_s: [f32::NAN, 0.0, 0.0],
    };
    assert_eq!(
        LbmSolver::solve(&g, &s, &p, None, None).unwrap_err().code(),
        "invalid_parameter"
    );
}

/// A fully periodic box under an absurd body acceleration accelerates without bound. The
/// kernels clamp `rho` at 0.1 so the fields stay bounded-looking; the solver must report the
/// blow-up as an error at a check interval instead of returning a "result".
#[test]
fn diverging_run_is_an_error_not_a_bounded_looking_result() {
    let g = grid();
    let s = sphere();
    let mut cfg = config(4000, 50);
    cfg.tau_plus = 0.51;
    cfg.smagorinsky_cs = 0.0;
    let prob = FluidProblem::new(
        &Material::water_20c(),
        vec![
            FluidBc::Periodic { axis: 0 },
            FluidBc::Periodic { axis: 1 },
            FluidBc::Periodic { axis: 2 },
        ],
        cfg,
    )
    .unwrap();
    // Lattice acceleration of 0.02 per step: reaches the lattice sound speed within ~30 steps.
    let scales = prob.lattice_scales(H as f64);
    let prob = prob.with_body_accel([0.02 * scales.accel_scale, 0.0, 0.0]);
    let e = LbmSolver::solve(&g, &s, &prob, None, None).unwrap_err();
    assert!(
        e.code() == "solver_failure" || e.code() == "non_finite_result",
        "expected a divergence error, got {}: {e}",
        e.code()
    );
    assert!(e.to_string().contains("diverged"), "{e}");
}

#[test]
fn divergence_detector_catches_nan_supersonic_and_clamped_density() {
    use crate::solver::{NODE_FLUID, NODE_SOLID, ensure_lbm_stable};
    let types = [NODE_FLUID, NODE_SOLID, NODE_FLUID];
    assert!(ensure_lbm_stable(&[[0.01, 0.0, 0.0, 0.001]; 3], &types, 10).is_ok());
    // Garbage in a solid slot is irrelevant.
    let mut m = [[0.01f32, 0.0, 0.0, 0.0]; 3];
    m[1] = [f32::NAN; 4];
    assert!(ensure_lbm_stable(&m, &types, 10).is_ok());
    m[2][1] = f32::NAN;
    assert_eq!(
        ensure_lbm_stable(&m, &types, 10).unwrap_err().code(),
        "non_finite_result"
    );
    let fast = [[0.7f32, 0.0, 0.0, 0.0]; 3];
    assert_eq!(
        ensure_lbm_stable(&fast, &types, 10).unwrap_err().code(),
        "solver_failure"
    );
    let rarefied = [[0.0f32, 0.0, 0.0, -0.95]; 3];
    assert_eq!(
        ensure_lbm_stable(&rarefied, &types, 10).unwrap_err().code(),
        "solver_failure"
    );
}

#[test]
fn cancel_before_during_and_between_stages_returns_cancelled_never_a_partial_field() {
    let g = grid();
    let s = sphere();
    let prob = problem(open_bcs(), 400, 20);

    let pre = AtomicBool::new(true);
    let e = LbmSolver::solve_streaming(
        &g,
        &s,
        &prob,
        None,
        None,
        Some(&pre),
        &mut |_: &FluidFrame| {},
    )
    .unwrap_err();
    assert_eq!(e.code(), "cancelled");

    // Cancel raised from the first progress frame: the solve must stop within one check
    // interval and must NOT return the truncated field as success.
    let mid = AtomicBool::new(false);
    let mut frames = 0usize;
    let e = LbmSolver::solve_streaming(
        &g,
        &s,
        &prob,
        None,
        None,
        Some(&mid),
        &mut |f: &FluidFrame| {
            frames += 1;
            assert!(f.step <= 40, "kept stepping after cancel: step {}", f.step);
            mid.store(true, Ordering::Relaxed);
        },
    )
    .unwrap_err();
    assert_eq!(e.code(), "cancelled");
    assert_eq!(frames, 1);

    // Grid-sequenced: cancelled during the coarse stage => error, not the coarse result
    // (which would be indexed against the wrong grid).
    let e = solve_sequenced(
        domain(),
        H,
        &s,
        &prob,
        100,
        None,
        Some(&pre),
        |_: &FluidFrame| {},
    )
    .unwrap_err();
    assert_eq!(e.code(), "cancelled");
    let e =
        solve_sequenced_on(&g, &s, &prob, 100, None, Some(&pre), |_: &FluidFrame| {}).unwrap_err();
    assert_eq!(e.code(), "cancelled");
}

#[test]
fn sequenced_solve_on_a_caller_grid_returns_fields_sized_for_that_grid() {
    let g = grid();
    let s = sphere();
    let prob = problem(open_bcs(), 60, 20);
    let res = solve_sequenced_on(&g, &s, &prob, 40, None, None, |_: &FluidFrame| {}).unwrap();
    let n = g.total_voxel_slots();
    assert_eq!(res.velocity_m_s.len(), n);
    assert_eq!(res.pressure_pa.len(), n);
    assert_eq!(res.is_fluid.len(), n);
    assert_eq!(res.populations.len(), Q * n);

    let solid_only = BrickGrid::build(&s, H, DomainMode::SolidOnly).unwrap();
    assert!(
        solve_sequenced_on(&solid_only, &s, &prob, 40, None, None, |_: &FluidFrame| {}).is_err()
    );
}

#[test]
fn not_steady_is_a_warning_and_no_fluid_run_is_ballpark_without_an_estimate() {
    let g = grid();
    let s = sphere();
    let prob = problem(open_bcs(), 40, 20);
    let res = LbmSolver::solve(&g, &s, &prob, None, None).unwrap();
    assert!(!res.steady);
    assert_eq!(res.steps_executed, 40);
    let flag = res
        .confidence
        .physics_flags
        .iter()
        .find(|f| f.code == "lbm_not_steady")
        .unwrap();
    assert_eq!(flag.severity, FlagSeverity::Warning);
    assert_eq!(
        res.confidence.estimated_uncertainty.method,
        METHOD_NOT_ESTIMATED
    );
    assert_eq!(
        res.confidence.overall_grade,
        ConfidenceGrade::DirectionalOnly
    );
    assert!(res.max_mach > 0.0 && res.max_mach.is_finite());
    assert!(
        res.velocity_m_s
            .iter()
            .all(|v| v.iter().all(|c| c.is_finite()))
    );
}

#[test]
fn artificial_viscosity_is_reported_with_ratio_and_effective_reynolds_and_downgrades() {
    let g = grid();
    let s = sphere();
    let water = Material::water_20c();
    let nu = water.kinematic_viscosity_m2_s().unwrap();
    let diameter = 0.008;

    let honest = problem(open_bcs(), 40, 20).with_reynolds_scales(U_IN, diameter);
    let r = LbmSolver::solve(&g, &s, &honest, None, None).unwrap();
    assert!((r.viscosity_ratio - 1.0).abs() < 1e-12);
    assert!(
        !r.confidence
            .physics_flags
            .iter()
            .any(|f| f.code == "artificial_viscosity")
    );
    let re = U_IN * diameter / nu;
    assert!((r.physical_reynolds.unwrap() - re).abs() < 1e-9 * re);
    assert!((r.effective_reynolds.unwrap() - re).abs() < 1e-9 * re);

    // 3x the real viscosity, as a stabilising floor would apply.
    let nu_eff = 3.0 * nu;
    let cfg = {
        let mut c = LbmConfig::for_characteristic_velocity(nu_eff, H as f64, U_IN, 0.09);
        c.max_steps = 40;
        c.check_interval = 20;
        c
    };
    let floored = FluidProblem::new(&water, open_bcs(), cfg)
        .unwrap()
        .with_effective_viscosity(nu_eff)
        .with_reynolds_scales(U_IN, diameter);
    let r = LbmSolver::solve(&g, &s, &floored, None, None).unwrap();
    assert!((r.viscosity_ratio - 3.0).abs() < 1e-9);
    assert!((r.effective_kinematic_viscosity_m2_s - nu_eff).abs() < 1e-15);
    assert!((r.effective_reynolds.unwrap() - re / 3.0).abs() < 1e-9 * re);
    assert!((r.physical_reynolds.unwrap() - re).abs() < 1e-9 * re);
    let flag = r
        .confidence
        .physics_flags
        .iter()
        .find(|f| f.code == "artificial_viscosity")
        .unwrap();
    assert_eq!(flag.severity, FlagSeverity::Warning);
    assert!(flag.message.contains("3.00x"), "{}", flag.message);
    assert_ne!(
        r.confidence.overall_grade,
        ConfidenceGrade::BallparkReliable
    );
}

#[test]
fn warm_start_is_reported_only_when_populations_were_used() {
    let g = grid();
    let s = sphere();
    let prob = problem(open_bcs(), 20, 20);
    let cold = LbmSolver::solve(&g, &s, &prob, None, None).unwrap();
    assert!(!cold.warm_start_used);
    let warm = LbmSolver::solve(&g, &s, &prob, Some(&cold.populations), None).unwrap();
    assert!(warm.warm_start_used);
    let nan = vec![f32::NAN; cold.populations.len()];
    let r = LbmSolver::solve(&g, &s, &prob, Some(&nan), None).unwrap();
    assert!(
        !r.warm_start_used,
        "non-finite populations must be discarded, not stepped"
    );
    let short = vec![0.0f32; 19];
    assert!(
        !LbmSolver::solve(&g, &s, &prob, Some(&short), None)
            .unwrap()
            .warm_start_used
    );
}

#[test]
fn flow_through_step_budget_scales_with_domain_length_and_speed() {
    let prob = problem(open_bcs(), 10, 10);
    let dx = H as f64;
    let dt = prob.lattice_scales(dx).dt;
    let one = prob.flow_through_steps(dx, 0.048, U_IN, 1.0);
    assert_eq!(one, (0.048 / U_IN / dt).ceil() as usize);
    let three = prob.flow_through_steps(dx, 0.048, U_IN, 3.0);
    assert!((three as f64 - 3.0 * one as f64).abs() <= 3.0);
    let longer = prob.flow_through_steps(dx, 0.096, U_IN, 1.0);
    assert!((longer as f64 - 2.0 * one as f64).abs() <= 2.0);
    assert!(prob.flow_through_steps(dx, 0.048, 2.0 * U_IN, 1.0) < one);
}
