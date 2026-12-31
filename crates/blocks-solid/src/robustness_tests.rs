//! Failure-path tests for the structural solvers: ill-posed input, non-convergence, NaN,
//! cancellation, strict feature translation and evidence-derived confidence.

use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;

use blocks_core::{
    ConfidenceGrade, Feature, FeatureType, FlagSeverity, METHOD_NOT_ESTIMATED, Material,
};
use blocks_geometry::BoxSdf;
use blocks_grid::{BrickGrid, DomainMode};

use crate::agfem::AgfemStructuralSolver;
use crate::gmg::{SolidHierarchy, StructuralSolver};
use crate::modal::{MAX_MODAL_MODES, ModalSolver};
use crate::model::{StructuralBc, StructuralProblem};

const X_MIN: u16 = 1;
const X_MAX: u16 = 2;

fn beam() -> (BoxSdf, BrickGrid) {
    let sdf = BoxSdf::new([0.0, 0.0, 0.0], [0.04, 0.01, 0.01]);
    let grid = BrickGrid::build(&sdf, 0.0025, DomainMode::SolidOnly).unwrap();
    assert_eq!(
        grid.regions.iter().find(|r| r.name == "x_min").unwrap().id,
        X_MIN
    );
    assert_eq!(
        grid.regions.iter().find(|r| r.name == "x_max").unwrap().id,
        X_MAX
    );
    (sdf, grid)
}

fn cantilever_bcs() -> Vec<StructuralBc> {
    vec![
        StructuralBc::Fixed { region_id: X_MIN },
        StructuralBc::Force {
            region_id: X_MAX,
            force_n: [0.0, -100.0, 0.0],
        },
    ]
}

fn problem(bcs: Vec<StructuralBc>) -> StructuralProblem {
    StructuralProblem::linear_static(&Material::structural_steel(), bcs).unwrap()
}

fn feature(t: FeatureType, targets: &[&str], vals: &[(&str, f64)]) -> Feature {
    Feature {
        id: format!("{t:?}"),
        feature_type: t,
        targets: targets.iter().map(|s| s.to_string()).collect(),
        values: vals
            .iter()
            .map(|(k, v)| (k.to_string(), *v))
            .collect::<BTreeMap<_, _>>(),
    }
}

#[test]
fn unconstrained_body_is_ill_posed_not_a_forty_iteration_answer() {
    let (_, grid) = beam();
    let prob = problem(vec![StructuralBc::Force {
        region_id: X_MAX,
        force_n: [0.0, -100.0, 0.0],
    }]);
    let err = StructuralSolver::solve(&grid, &prob, None, None).unwrap_err();
    assert_eq!(err.code(), "ill_posed", "{err}");
    assert!(
        err.to_string().contains("no displacement constraint"),
        "{err}"
    );
    let err = AgfemStructuralSolver::solve(&grid, &prob, None, 0).unwrap_err();
    assert_eq!(err.code(), "ill_posed", "{err}");
}

#[test]
fn partially_restrained_body_names_the_free_rigid_mode() {
    let (_, grid) = beam();
    // Symmetry on x_min restrains X translation and rotations about Y/Z only.
    let prob = problem(vec![
        StructuralBc::Symmetry {
            region_id: X_MIN,
            normal_axis: 0,
        },
        StructuralBc::Force {
            region_id: X_MAX,
            force_n: [0.0, -100.0, 0.0],
        },
    ]);
    let err = StructuralSolver::solve(&grid, &prob, None, None).unwrap_err();
    assert_eq!(err.code(), "ill_posed", "{err}");
    assert!(err.to_string().contains("rigid-body mode"), "{err}");
}

#[test]
fn load_on_a_region_with_no_tagged_voxels_is_ill_posed_not_zero_displacement() {
    let (_, grid) = beam();
    let prob = problem(vec![
        StructuralBc::Fixed { region_id: X_MIN },
        StructuralBc::Force {
            region_id: 99,
            force_n: [0.0, -100.0, 0.0],
        },
    ]);
    let err = StructuralSolver::solve(&grid, &prob, None, None).unwrap_err();
    assert_eq!(err.code(), "ill_posed", "{err}");
    assert!(
        err.to_string().contains("zero tagged surface voxels"),
        "{err}"
    );

    // Same for a constraint that resolves to nothing.
    let prob = problem(vec![
        StructuralBc::Fixed { region_id: 77 },
        StructuralBc::Force {
            region_id: X_MAX,
            force_n: [0.0, -100.0, 0.0],
        },
    ]);
    assert_eq!(
        StructuralSolver::solve(&grid, &prob, None, None)
            .unwrap_err()
            .code(),
        "ill_posed"
    );
}

#[test]
fn model_without_any_load_is_ill_posed() {
    let (_, grid) = beam();
    let prob = problem(vec![StructuralBc::Fixed { region_id: X_MIN }]);
    let err = StructuralSolver::solve(&grid, &prob, None, None).unwrap_err();
    assert_eq!(err.code(), "ill_posed", "{err}");
    assert!(err.to_string().contains("load vector is zero"), "{err}");
}

#[test]
fn unconverged_solve_escalates_and_never_claims_the_envelope() {
    let (_, grid) = beam();
    let mut prob = problem(cantilever_bcs());
    prob.relative_tolerance = 1e-12;
    prob.max_iterations = 1;
    let res = StructuralSolver::solve(&grid, &prob, None, None).unwrap();
    assert!(!res.converged);
    assert!(res.relative_residual > prob.relative_tolerance);
    assert_eq!(
        res.confidence.overall_grade,
        ConfidenceGrade::LowConfidenceEscalate
    );
    assert!(
        res.confidence
            .physics_flags
            .iter()
            .any(|f| { f.code == "structural_unconverged" && f.severity == FlagSeverity::Error })
    );
    assert!(res.confidence.escalation.recommended);
    assert!(!res.confidence.escalation.reason.contains("well within"));

    let (ag, _) = AgfemStructuralSolver::solve(&grid, &prob, None, 0).unwrap();
    assert!(!ag.converged, "AgFEM must check its real residual");
    assert_eq!(
        ag.confidence.overall_grade,
        ConfidenceGrade::LowConfidenceEscalate
    );
}

#[test]
fn converged_single_grid_solve_reports_no_estimate_and_is_capped_at_directional_only() {
    let (sdf, grid) = beam();
    let prob = problem(cantilever_bcs());
    let res = StructuralSolver::solve(&grid, &prob, None, None).unwrap();
    assert!(res.converged);
    let c = &res.confidence;
    assert_eq!(c.estimated_uncertainty.method, METHOD_NOT_ESTIMATED);
    assert_eq!(c.estimated_uncertainty.primary_field_pct, None);
    assert_eq!(
        c.estimated_uncertainty.peak_gradient_pct, None,
        "no hard-coded 15%"
    );
    assert_eq!(c.overall_grade, ConfidenceGrade::DirectionalOnly);
    assert!(!c.escalation.reason.contains("well within"));
    // 10 mm / 2.5 mm = 4 voxels through the thickness, measured rather than omitted.
    let wall = c
        .geometry_resolution
        .min_wall_voxels
        .expect("wall thickness wired in");
    assert!((wall - 4.0).abs() < 0.2, "wall = {wall}");

    for sbm in [None, Some(&sdf as &dyn blocks_geometry::GeometrySource)] {
        let (ag, _) = AgfemStructuralSolver::solve(&grid, &prob, sbm, 2).unwrap();
        assert!(ag.converged);
        assert_eq!(
            ag.confidence.estimated_uncertainty.method,
            METHOD_NOT_ESTIMATED
        );
        assert_eq!(
            ag.confidence.estimated_uncertainty.primary_field_pct, None,
            "no hard-coded 4%"
        );
        assert_eq!(
            ag.confidence.estimated_uncertainty.peak_gradient_pct, None,
            "no hard-coded 10%"
        );
        assert_eq!(
            ag.confidence.overall_grade,
            ConfidenceGrade::DirectionalOnly
        );
        assert!(!ag.warm_start_used);
    }
}

#[test]
fn one_voxel_thick_wall_is_flagged_thin_wall_underresolved() {
    let sdf = BoxSdf::new([0.0, 0.0, 0.0], [0.04, 0.01, 0.0025]);
    let grid = BrickGrid::build(&sdf, 0.0025, DomainMode::SolidOnly).unwrap();
    let res = StructuralSolver::solve(&grid, &problem(cantilever_bcs()), None, None).unwrap();
    let c = &res.confidence;
    assert!(c.geometry_resolution.min_wall_voxels.unwrap() < 1.5);
    assert!(
        c.physics_flags
            .iter()
            .any(|f| f.code == blocks_core::FLAG_THIN_WALL)
    );
    assert!(!c.geometry_resolution.underresolved_regions.is_empty());
    assert_ne!(c.overall_grade, ConfidenceGrade::BallparkReliable);
}

#[test]
fn non_finite_inputs_are_rejected_and_a_nan_guess_is_not_reported_as_a_warm_start() {
    let (_, grid) = beam();
    let prob = problem(vec![
        StructuralBc::Fixed { region_id: X_MIN },
        StructuralBc::Force {
            region_id: X_MAX,
            force_n: [0.0, f64::NAN, 0.0],
        },
    ]);
    assert_eq!(
        StructuralSolver::solve(&grid, &prob, None, None)
            .unwrap_err()
            .code(),
        "invalid_parameter"
    );
    let mut bad = problem(cantilever_bcs());
    bad.youngs_modulus_pa = f64::INFINITY;
    assert!(StructuralSolver::solve(&grid, &bad, None, None).is_err());

    let prob = problem(cantilever_bcs());
    let cold = StructuralSolver::solve(&grid, &prob, None, None).unwrap();
    assert!(!cold.warm_start_used);
    let n = cold.nodal_displacement_m.len();

    let nan_guess = vec![f32::NAN; n];
    let r = StructuralSolver::solve(&grid, &prob, Some(&nan_guess), None).unwrap();
    assert!(!r.warm_start_used, "a discarded guess is not a warm start");
    assert!(r.nodal_displacement_m.iter().all(|v| v.is_finite()));
    assert!(
        (r.max_displacement_m - cold.max_displacement_m).abs() < 1e-3 * cold.max_displacement_m
    );

    let wrong_len = vec![0.0f32; n + 3];
    let r = StructuralSolver::solve(&grid, &prob, Some(&wrong_len), None).unwrap();
    assert!(!r.warm_start_used);

    let warm =
        StructuralSolver::solve(&grid, &prob, Some(&cold.nodal_displacement_m), None).unwrap();
    assert!(warm.warm_start_used);
    assert!(warm.iterations <= cold.iterations);
}

#[test]
fn a_nan_right_hand_side_fails_loudly_inside_the_pcg() {
    let (_, grid) = beam();
    let prob = problem(cantilever_bcs());
    let hier = SolidHierarchy::build(&grid, &prob).unwrap();
    let mut rhs = hier.rhs.clone();
    rhs[5] = f32::NAN;
    let err = hier
        .solve_pcg(&rhs, None, 1e-3, 40, None, None)
        .unwrap_err();
    assert_eq!(err.code(), "non_finite_result", "{err}");
}

#[test]
fn cancel_flag_stops_every_structural_loop_with_the_cancelled_error() {
    let (sdf, grid) = beam();
    let prob = problem(cantilever_bcs());
    let cancel = AtomicBool::new(true);
    let e =
        StructuralSolver::solve_cancellable(&grid, &prob, None, None, Some(&cancel)).unwrap_err();
    assert_eq!(e.code(), "cancelled");
    let e =
        AgfemStructuralSolver::solve_cancellable(&grid, &prob, None, 0, Some(&cancel)).unwrap_err();
    assert_eq!(e.code(), "cancelled");
    let e = ModalSolver::solve_cancellable(&grid, &prob, 1, None, Some(&cancel)).unwrap_err();
    assert_eq!(e.code(), "cancelled");

    // The flag is polled inside the PCG loop itself, not only at entry.
    let hier = SolidHierarchy::build(&grid, &prob).unwrap();
    let e = hier
        .solve_pcg(&hier.rhs, None, 1e-12, 40, None, Some(&cancel))
        .unwrap_err();
    assert_eq!(e.code(), "cancelled");

    let res = StructuralSolver::solve(&grid, &prob, None, None).unwrap();
    let e = crate::LocalPatchRefiner::refine_hotspot_cancellable(
        &grid,
        &sdf,
        &prob,
        &res,
        0,
        6.0,
        None,
        Some(&cancel),
    )
    .unwrap_err();
    assert_eq!(e.code(), "cancelled");
}

#[test]
fn coarse_solver_fallback_is_surfaced_as_a_flag() {
    let (_, grid) = beam();
    let prob = problem(cantilever_bcs());
    let hier = SolidHierarchy::build(&grid, &prob).unwrap();
    assert!(hier.coarse_chol.is_some());
    assert!(hier.coarse_fallback_flag().is_none());
    hier.coarse_solve_failed
        .store(true, std::sync::atomic::Ordering::Relaxed);
    assert_eq!(
        hier.coarse_fallback_flag().unwrap().code,
        "coarse_solver_fallback"
    );

    let mut hier = SolidHierarchy::build(&grid, &prob).unwrap();
    hier.coarse_chol = None;
    hier.coarse_fallback_reason = Some("test: no factorisation".into());
    let f = hier.coarse_fallback_flag().unwrap();
    assert_eq!(f.severity, FlagSeverity::Warning);
    assert!(f.message.contains("test: no factorisation"));
    // The Jacobi fallback path must still produce a finite preconditioned vector.
    let z = hier.v_cycle(0, &hier.rhs);
    assert!(z.iter().all(|v| v.is_finite()));
}

#[test]
fn feature_translation_never_invents_values() {
    let (_, grid) = beam();
    let steel = Material::structural_steel();
    let fixed = feature(FeatureType::Fixed, &["x_min"], &[]);
    let build = |f: Feature| StructuralProblem::from_features(&grid, &steel, &[fixed.clone(), f]);

    for f in [
        feature(FeatureType::Force, &["x_max"], &[]),
        feature(FeatureType::Pressure, &["x_max"], &[]),
        feature(FeatureType::Traction, &["x_max"], &[]),
        feature(FeatureType::Gravity, &[], &[]),
        feature(FeatureType::Displacement, &["x_max"], &[]),
        feature(FeatureType::Force, &[], &[("y", 1.0)]),
        feature(FeatureType::Force, &["no_such_face"], &[("y", 1.0)]),
    ] {
        let label = format!("{:?} {:?} {:?}", f.feature_type, f.targets, f.values);
        let err = build(f).unwrap_err();
        assert_eq!(err.code(), "invalid_parameter", "{label}: {err}");
    }

    // Gravity given only along X is gravity along X: no -9.81 appears on Z.
    let p = build(feature(FeatureType::Gravity, &[], &[("gx", 3.0)])).unwrap();
    let g = p
        .bcs
        .iter()
        .find_map(|bc| match bc {
            StructuralBc::Gravity { accel_m_s2 } => Some(*accel_m_s2),
            _ => None,
        })
        .unwrap();
    assert_eq!(g, [3.0, 0.0, 0.0]);
}

#[test]
fn modal_solver_caps_modes_rejects_free_free_and_reports_convergence() {
    let (_, grid) = beam();
    let prob = problem(vec![StructuralBc::Fixed { region_id: X_MIN }]);
    let err = ModalSolver::solve(&grid, &prob, MAX_MODAL_MODES + 1, None).unwrap_err();
    assert_eq!(err.code(), "invalid_parameter");
    assert_eq!(
        ModalSolver::solve(&grid, &prob, 0, None)
            .unwrap_err()
            .code(),
        "invalid_parameter"
    );

    let free = problem(vec![]);
    assert_eq!(
        ModalSolver::solve(&grid, &free, 2, None)
            .unwrap_err()
            .code(),
        "ill_posed"
    );

    let modal = ModalSolver::solve(&grid, &prob, 2, None).unwrap();
    assert!(
        modal.converged,
        "rel change {} inner {}",
        modal.max_eigen_rel_change, modal.max_inner_residual
    );
    assert!(modal.max_inner_residual <= crate::modal::MODAL_INNER_TOLERANCE);
    assert!(
        modal
            .modes
            .iter()
            .all(|m| m.frequency_hz.is_finite() && m.frequency_hz > 0.0)
    );
    assert!(modal.modes[0].frequency_hz <= modal.modes[1].frequency_hz);
}

// ---------------------------------------------------------------------------------------------
// N-11: pressure and traction are area-conservative on oblique and curved faces.

/// Implicit test body with two tagged regions: `load` (id 1) and `support` (id 2), each tagged
/// where its own SDF is within 0.75 voxel of zero (the rule `FidgetSource` uses).
struct TaggedBody {
    bounds: blocks_core::Aabb,
    sdf: fn([f32; 3]) -> f32,
    load: fn([f32; 3]) -> f32,
    support: fn([f32; 3]) -> f32,
    regions: Vec<blocks_core::FeatureRegion>,
}

impl TaggedBody {
    fn new(
        bounds: blocks_core::Aabb,
        sdf: fn([f32; 3]) -> f32,
        load: fn([f32; 3]) -> f32,
        support: fn([f32; 3]) -> f32,
    ) -> Self {
        let region = |id: u16, name: &str| blocks_core::FeatureRegion {
            id,
            name: name.into(),
            entity_ref: None,
        };
        Self {
            bounds,
            sdf,
            load,
            support,
            regions: vec![region(1, "load"), region(2, "support")],
        }
    }
}

impl blocks_grid::GeometrySource for TaggedBody {
    fn bounds(&self) -> blocks_core::Aabb {
        self.bounds
    }
    fn content_hash(&self) -> u64 {
        0x11
    }
    fn classify_aabb(&self, _: blocks_core::Aabb, _: f32) -> blocks_geometry::IntervalClass {
        blocks_geometry::IntervalClass::Intersecting
    }
    fn eval_sdf_batch(&self, points: &[[f32; 3]], out_phi: &mut [f32]) {
        for (o, &p) in out_phi.iter_mut().zip(points) {
            *o = (self.sdf)(p);
        }
    }
    fn feature_regions(&self) -> &[blocks_core::FeatureRegion] {
        &self.regions
    }
    fn tag_boundary_voxels(
        &self,
        points: &[[f32; 3]],
        normals: &[[f32; 3]],
        h: f32,
        out: &mut [u16],
    ) {
        // The `FidgetSource` rule: within 0.75 voxel of the feature's zero level, on a surface
        // whose normal is within about 45 degrees of the feature's gradient.
        let aligned = |f: fn([f32; 3]) -> f32, p: [f32; 3], n: [f32; 3]| {
            let e = 0.1 * h;
            let g = [
                f([p[0] + e, p[1], p[2]]) - f([p[0] - e, p[1], p[2]]),
                f([p[0], p[1] + e, p[2]]) - f([p[0], p[1] - e, p[2]]),
                f([p[0], p[1], p[2] + e]) - f([p[0], p[1], p[2] - e]),
            ];
            let len = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt().max(1e-20);
            ((g[0] * n[0] + g[1] * n[1] + g[2] * n[2]) / len).abs() >= 0.7
        };
        for ((o, &p), &n) in out.iter_mut().zip(points).zip(normals) {
            let (dl, ds) = ((self.load)(p).abs(), (self.support)(p).abs());
            *o = if dl < 0.75 * h && aligned(self.load, p, n) {
                1
            } else if ds < 0.75 * h && aligned(self.support, p, n) {
                2
            } else {
                0
            };
        }
    }
}

const WEDGE_L: f32 = 0.04;
const WEDGE_W: f32 = 0.02;
const WEDGE_THETA_DEG: f32 = 30.0;

fn wedge_plane(p: [f32; 3]) -> f32 {
    let t = WEDGE_THETA_DEG.to_radians();
    t.sin() * (p[0] - 0.5 * WEDGE_L) + t.cos() * (p[2] - 0.02)
}

fn wedge_sdf(p: [f32; 3]) -> f32 {
    let b = (-p[0])
        .max(p[0] - WEDGE_L)
        .max(-p[1])
        .max(p[1] - WEDGE_W)
        .max(-p[2]);
    b.max(wedge_plane(p))
}

fn total_load(hier: &SolidHierarchy) -> [f64; 3] {
    let mut f = [0.0f64; 3];
    for (i, &v) in hier.rhs.iter().enumerate() {
        f[i % 3] += v as f64;
    }
    f
}

#[test]
fn pressure_and_traction_on_an_inclined_plane_apply_exactly_p_times_area() {
    let body = TaggedBody::new(
        blocks_core::Aabb::new([0.0, 0.0, 0.0], [WEDGE_L, WEDGE_W, 0.04]),
        wedge_sdf,
        wedge_plane,
        |p| p[2],
    );
    let t = (WEDGE_THETA_DEG as f64).to_radians();
    let area = WEDGE_L as f64 * WEDGE_W as f64 / t.cos();
    let n = [t.sin(), 0.0, t.cos()];
    // The exposed-face sum is exact for the voxel body; what is left is the rim of the face,
    // an error of order h * perimeter / area. 2% needs the face about 25 voxels across; the
    // coarsest grid here (10 voxels across) is held to 4% to pin the first-order behaviour.
    for (h, tol) in [
        (0.0005f32, 0.02),
        (0.001, 0.02),
        (0.00125, 0.02),
        (0.002, 0.04),
    ] {
        let grid = BrickGrid::build(&body, h, DomainMode::SolidOnly).unwrap();
        let p = 2.0e5f64;
        let hier = SolidHierarchy::build(
            &grid,
            &problem(vec![
                StructuralBc::Fixed { region_id: 2 },
                StructuralBc::Pressure {
                    region_id: 1,
                    pressure_pa: p,
                },
            ]),
        )
        .unwrap();
        hier.ensure_well_posed(
            &grid,
            &problem(vec![StructuralBc::Fixed { region_id: 2 }]),
            false,
        )
        .unwrap();
        let f = total_load(&hier);
        let expect = [-p * area * n[0], 0.0, -p * area * n[2]];
        let err =
            ((f[0] - expect[0]).powi(2) + (f[1] - expect[1]).powi(2) + (f[2] - expect[2]).powi(2))
                .sqrt()
                / (p * area);
        eprintln!(
            "N-11 incline h={h}: F={f:?} expected={expect:?} rel_err={:.3}%",
            err * 100.0
        );
        assert!(
            err < tol,
            "h={h}: pressure force {f:?} vs p*A*n {expect:?} ({:.2}%)",
            err * 100.0
        );
        let applied = hier.load_areas[&1];
        assert!(
            (applied - area).abs() / area < tol,
            "h={h}: applied area {applied} vs {area}"
        );

        // Traction: total force is t * A whatever the face orientation.
        let tr = [3.0e4f64, -1.0e4, 2.0e4];
        let hier = SolidHierarchy::build(
            &grid,
            &problem(vec![
                StructuralBc::Fixed { region_id: 2 },
                StructuralBc::Traction {
                    region_id: 1,
                    traction_pa: tr,
                },
            ]),
        )
        .unwrap();
        let f = total_load(&hier);
        for a in 0..3 {
            let want = tr[a] * area;
            assert!(
                (f[a] - want).abs() < tol * (tr[0] * area).abs(),
                "h={h}: traction component {a}: {} vs {want}",
                f[a]
            );
        }
    }
}

const BORE_R: f32 = 0.008;
const BORE_HALF: f32 = 0.016;
const BORE_T: f32 = 0.012;

fn bore_feature(p: [f32; 3]) -> f32 {
    BORE_R - (p[0] * p[0] + p[1] * p[1]).sqrt()
}

fn bore_sdf(p: [f32; 3]) -> f32 {
    let b = (p[0].abs() - BORE_HALF)
        .max(p[1].abs() - BORE_HALF)
        .max(-p[2])
        .max(p[2] - BORE_T);
    b.max(bore_feature(p))
}

#[test]
fn pressure_in_a_bore_applies_p_times_the_bore_area_radially_and_no_net_force() {
    let body = TaggedBody::new(
        blocks_core::Aabb::new(
            [-BORE_HALF, -BORE_HALF, 0.0],
            [BORE_HALF, BORE_HALF, BORE_T],
        ),
        bore_sdf,
        bore_feature,
        |p| p[0] + BORE_HALF,
    );
    let area = 2.0 * std::f64::consts::PI * BORE_R as f64 * BORE_T as f64;
    // As on the incline the residual is the voxel body's own rim/staircase error: 2% needs the
    // bore radius about 8 voxels; 5 voxels is held to 4%. The spacings divide the plate
    // thickness: the loaded bore is as long as the voxel body is thick, so a thickness of
    // 7.5 voxels (h = 0.0016) is represented by 8 layers and carries 5% more force than the
    // CAD bore. That is the half-voxel surface location limit, not a load-assembly error.
    for (h, tol) in [(0.0005f32, 0.02), (0.001, 0.02), (0.0015, 0.04)] {
        let grid = BrickGrid::build(&body, h, DomainMode::SolidOnly).unwrap();
        let p = 5.0e5f64;
        let hier = SolidHierarchy::build(
            &grid,
            &problem(vec![
                StructuralBc::Fixed { region_id: 2 },
                StructuralBc::Pressure {
                    region_id: 1,
                    pressure_pa: p,
                },
            ]),
        )
        .unwrap();
        let fine = &hier.levels[0];
        let (mut radial, mut net) = (0.0f64, [0.0f64; 3]);
        for (nid, nc) in fine.node_coords.iter().enumerate() {
            let x = grid.origin[0] as f64 + nc[0] as f64 * h as f64;
            let y = grid.origin[1] as f64 + nc[1] as f64 * h as f64;
            let r = (x * x + y * y).sqrt().max(1e-12);
            let f = [
                hier.rhs[nid * 3] as f64,
                hier.rhs[nid * 3 + 1] as f64,
                hier.rhs[nid * 3 + 2] as f64,
            ];
            // Pressure in a bore pushes the wall outward, away from the axis.
            radial += (f[0] * x + f[1] * y) / r;
            for a in 0..3 {
                net[a] += f[a];
            }
        }
        let err = (radial - p * area).abs() / (p * area);
        eprintln!(
            "N-11 bore h={h}: radial={radial:.3} N expected={:.3} N rel_err={:.3}% net={net:?}",
            p * area,
            err * 100.0
        );
        assert!(
            err < tol,
            "h={h}: radial force {radial} vs p*A {} ({:.2}%)",
            p * area,
            err * 100.0
        );
        let applied = hier.load_areas[&1];
        // The scalar area (what a traction would use) samples the normal half a voxel off the
        // face, a bias of about h / 4r on a curved face.
        assert!(
            (applied - area).abs() / area < 2.0 * tol,
            "h={h}: scalar area {applied} vs {area}"
        );
        let net_mag = (net[0] * net[0] + net[1] * net[1]).sqrt();
        assert!(
            net_mag < 0.01 * p * area,
            "net in-plane force {net_mag} should vanish"
        );
    }
}
