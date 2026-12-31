//! Session-level failure-path tests (public API only, CPU sessions so they are deterministic).

use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;

use blocks_core::{
    Aabb, BackendPreference, ConfidenceGrade, Feature, FeatureType, FlagSeverity, Material,
    Physics, SolverSettings, StudySpec,
};

use crate::{
    CPU_BACKEND, GeometrySourceSpec, LoadGeometryRequest, METHOD_PATCH_REFINEMENT, ProbeQuery,
    Session, SolveOptions,
};

const MIB: usize = 1024 * 1024;

fn feat(id: &str, t: FeatureType, targets: &[&str], vals: &[(&str, f64)]) -> Feature {
    Feature {
        id: id.into(),
        feature_type: t,
        targets: targets.iter().map(|s| s.to_string()).collect(),
        values: vals
            .iter()
            .map(|(k, v)| (k.to_string(), *v))
            .collect::<BTreeMap<_, _>>(),
    }
}

fn load_box(s: &mut Session, name: &str, max: [f32; 3]) -> String {
    s.load_geometry(LoadGeometryRequest {
        name: name.into(),
        source: GeometrySourceSpec::Box {
            min_m: [0.0; 3],
            max_m: max,
        },
        target_voxels: None,
    })
    .unwrap()
    .model_id
}

fn cantilever_spec(h: f32) -> StudySpec {
    StudySpec {
        name: "cantilever".into(),
        physics: Physics::SolidMechanics,
        solid_material: Some(Material::structural_steel()),
        fluid_material: None,
        features: vec![
            feat("fix", FeatureType::Fixed, &["x_min"], &[]),
            feat("load", FeatureType::Force, &["x_max"], &[("y", -200.0)]),
        ],
        settings: SolverSettings {
            voxel_size_m: Some(h),
            relative_tolerance: 1e-5,
            max_iterations: 2000,
            ..Default::default()
        },
    }
}

fn thermal_spec(h: f32) -> StudySpec {
    StudySpec {
        name: "bar".into(),
        physics: Physics::HeatTransfer,
        solid_material: Some(Material::aluminum_6061_t6()),
        fluid_material: None,
        features: vec![
            feat("hot", FeatureType::Temperature, &["x_min"], &[("T", 400.0)]),
            feat(
                "cool",
                FeatureType::Convection,
                &["x_max"],
                &[("h", 500.0), ("T_inf", 300.0)],
            ),
        ],
        settings: SolverSettings {
            voxel_size_m: Some(h),
            relative_tolerance: 1e-6,
            max_iterations: 500,
            ..Default::default()
        },
    }
}

const FLUID_DOMAIN: ([f32; 3], [f32; 3]) = ([0.0, 0.0, 0.0], [0.064, 0.032, 0.032]);

fn load_sphere(s: &mut Session) -> String {
    s.load_geometry(LoadGeometryRequest {
        name: "sphere".into(),
        source: GeometrySourceSpec::Sphere {
            center_m: [0.020, 0.016, 0.016],
            radius_m: 0.005,
        },
        target_voxels: None,
    })
    .unwrap()
    .model_id
}

fn fluid_spec(inlet_target: &str) -> StudySpec {
    StudySpec {
        name: "flow".into(),
        physics: Physics::FluidFlow,
        solid_material: None,
        fluid_material: Some(Material::air_20c()),
        features: vec![
            feat(
                "in",
                FeatureType::VelocityInlet,
                &[inlet_target],
                &[("U", 0.25)],
            ),
            feat(
                "out",
                FeatureType::PressureOutlet,
                &["x_max"],
                &[("p", 0.0)],
            ),
        ],
        settings: SolverSettings {
            voxel_size_m: Some(0.002),
            ..Default::default()
        },
    }
}

fn fluid_domain() -> Option<Aabb> {
    Some(Aabb::new(FLUID_DOMAIN.0, FLUID_DOMAIN.1))
}

#[test]
fn cancelled_and_failed_solves_cache_nothing_and_keep_previous_results() {
    let mut s = Session::new_cpu_only(512 * MIB);
    let m = load_box(&mut s, "beam", [0.04, 0.01, 0.01]);
    let st = s
        .configure_study(&m, cantilever_spec(0.0025), None)
        .unwrap()
        .study_id;

    let cancel = AtomicBool::new(true);
    let e = s
        .solve(&st, SolveOptions::default(), Some(&cancel))
        .unwrap_err();
    assert_eq!(e.code(), "cancelled", "{e}");
    assert_eq!(
        s.cached_bytes(),
        0,
        "a cancelled solve must not cache a grid or a field"
    );
    let e = s.probe(&st, ProbeQuery::default()).unwrap_err();
    assert!(e.to_string().contains("has not been solved"), "{e}");
    assert_eq!(e.code(), "not_solved", "{e}");

    // A solve that fails after the grid was built caches nothing either.
    let mut free = cantilever_spec(0.0025);
    free.features.remove(0);
    let free_st = s.configure_study(&m, free, None).unwrap().study_id;
    let e = s
        .solve(&free_st, SolveOptions::default(), None)
        .unwrap_err();
    assert_eq!(e.code(), "ill_posed", "{e}");
    assert_eq!(s.cached_bytes(), 0);

    // After a good solve, a cancelled re-solve at another spacing leaves it untouched.
    let ok = s.solve(&st, SolveOptions::default(), None).unwrap();
    let bytes = s.cached_bytes();
    assert!(bytes > 0);
    let opts = SolveOptions {
        voxel_size_m: Some(0.00125),
        ..Default::default()
    };
    assert_eq!(
        s.solve(&st, opts, Some(&cancel)).unwrap_err().code(),
        "cancelled"
    );
    assert_eq!(s.cached_bytes(), bytes);
    let pr = s
        .probe(
            &st,
            ProbeQuery {
                points_m: vec![[0.02, 0.005, 0.005]],
                ..Default::default()
            },
        )
        .unwrap();
    assert!(pr.points[0].von_mises_pa.is_some());
    assert_eq!(
        s.extract_field_f32(&st, "von_mises_pa")
            .unwrap()
            .voxel_size_m,
        ok.voxel_size_m
    );
}

#[test]
fn structural_summary_reports_real_estimate_backend_and_warm_start() {
    // Auto backend: the structural GMG still runs on the CPU and must say so, GPU or not.
    let mut s = Session::new(512 * MIB);
    let m = load_box(&mut s, "beam", [0.08, 0.01, 0.01]);
    let st = s
        .configure_study(&m, cantilever_spec(0.00125), None)
        .unwrap()
        .study_id;
    let r = s.solve(&st, SolveOptions::default(), None).unwrap();
    assert_eq!(r.backend_used, CPU_BACKEND);
    assert!(!r.warm_started);
    let u = &r.confidence.estimated_uncertainty;
    assert_eq!(u.method, blocks_solid::METHOD_TWO_LEVEL_2H);
    let (disp_pct, peak_pct) = (u.primary_field_pct.unwrap(), u.peak_gradient_pct.unwrap());
    assert!(
        disp_pct > 0.0 && disp_pct < 20.0,
        "displacement estimate {disp_pct}%"
    );
    assert!(peak_pct.is_finite() && peak_pct >= 0.0);
    // The grade follows the evidence: inside the envelope only if both estimates are.
    let expect_ballpark = peak_pct <= 20.0
        && !r
            .confidence
            .physics_flags
            .iter()
            .any(|f| f.severity != FlagSeverity::Info);
    assert_eq!(
        r.confidence.overall_grade == ConfidenceGrade::BallparkReliable,
        expect_ballpark,
        "{:?}",
        r.confidence
    );
    assert!(
        r.confidence.geometry_resolution.min_wall_voxels.is_some(),
        "wall thickness is measured for every report"
    );

    assert!(
        s.solve(&st, SolveOptions::default(), None)
            .unwrap()
            .warm_started
    );

    // warm_start disabled in the settings: never reported as warm.
    let mut cold = cantilever_spec(0.00125);
    cold.settings.warm_start = false;
    let cold_st = s.configure_study(&m, cold, None).unwrap().study_id;
    s.solve(&cold_st, SolveOptions::default(), None).unwrap();
    assert!(
        !s.solve(&cold_st, SolveOptions::default(), None)
            .unwrap()
            .warm_started
    );

    // AgFEM cannot take a guess: a re-solve of a solved study is not a warm start.
    let ag = SolveOptions {
        enable_agfem: true,
        ..Default::default()
    };
    let r = s.solve(&st, ag, None).unwrap();
    assert!(!r.warm_started);
    assert_eq!(r.backend_used, CPU_BACKEND);
}

#[test]
fn thin_wall_is_flagged_and_caps_the_grade() {
    let mut s = Session::new_cpu_only(512 * MIB);
    // 1.2 voxels thick at h = 2.5 mm.
    let m = load_box(&mut s, "plate", [0.04, 0.02, 0.003]);
    let st = s
        .configure_study(&m, cantilever_spec(0.0025), None)
        .unwrap()
        .study_id;
    let r = s.solve(&st, SolveOptions::default(), None).unwrap();
    assert!(
        r.confidence.geometry_resolution.thin_wall_underresolved(),
        "{:?}",
        r.confidence.geometry_resolution
    );
    assert!(
        r.confidence
            .physics_flags
            .iter()
            .any(|f| f.code == blocks_core::FLAG_THIN_WALL)
    );
    assert_ne!(
        r.confidence.overall_grade,
        ConfidenceGrade::BallparkReliable
    );
    assert!(r.confidence.escalation.recommended);
}

#[test]
fn hotspot_refinement_is_either_applied_or_reported_never_silently_dropped() {
    let mut s = Session::new_cpu_only(512 * MIB);
    let m = load_box(&mut s, "beam", [0.04, 0.01, 0.01]);
    let st = s
        .configure_study(&m, cantilever_spec(0.0025), None)
        .unwrap()
        .study_id;
    let r = s
        .solve(
            &st,
            SolveOptions {
                refine_hotspots: 2,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    let refined = r.confidence.estimated_uncertainty.method == METHOD_PATCH_REFINEMENT;
    let failed = r
        .confidence
        .physics_flags
        .iter()
        .find(|f| f.code == "patch_refinement_failed");
    println!("refined={refined} failed={failed:?}");
    assert!(refined || failed.is_some());
    if let Some(f) = failed {
        assert_eq!(f.severity, FlagSeverity::Warning);
        assert_ne!(
            r.confidence.overall_grade,
            ConfidenceGrade::BallparkReliable
        );
    }
    if !refined {
        assert_ne!(
            r.confidence.estimated_uncertainty.method,
            METHOD_PATCH_REFINEMENT
        );
    }
}

#[test]
fn modal_mode_count_is_capped_and_convergence_is_reported() {
    let mut s = Session::new_cpu_only(512 * MIB);
    let m = load_box(&mut s, "beam", [0.04, 0.01, 0.01]);
    let st = s
        .configure_study(&m, cantilever_spec(0.0025), None)
        .unwrap()
        .study_id;
    let e = s
        .solve(
            &st,
            SolveOptions {
                modal_modes: blocks_solid::MAX_MODAL_MODES + 1,
                ..Default::default()
            },
            None,
        )
        .unwrap_err();
    assert_eq!(e.code(), "invalid_parameter", "{e}");
    assert_eq!(s.cached_bytes(), 0);

    let r = s
        .solve(
            &st,
            SolveOptions {
                modal_modes: 2,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    assert_eq!(r.estimates.modal_frequencies_hz.len(), 2);
    let converged = r.modal_converged.unwrap();
    assert_eq!(
        r.confidence
            .physics_flags
            .iter()
            .any(|f| f.code == "modal_unconverged"),
        !converged
    );
    assert_eq!(
        s.solve(&st, SolveOptions::default(), None)
            .unwrap()
            .modal_converged,
        None
    );
}

#[test]
fn thermal_summary_carries_a_two_level_estimate() {
    let mut s = Session::new_cpu_only(512 * MIB);
    let m = load_box(&mut s, "bar", [0.04, 0.008, 0.008]);
    let st = s
        .configure_study(&m, thermal_spec(0.001), None)
        .unwrap()
        .study_id;
    let r = s.solve(&st, SolveOptions::default(), None).unwrap();
    assert_eq!(r.backend_used, CPU_BACKEND);
    let u = &r.confidence.estimated_uncertainty;
    assert_eq!(u.method, blocks_thermal::METHOD_TWO_LEVEL_2H);
    assert!(u.primary_field_pct.unwrap().is_finite());
    assert!(r.estimates.total_heat_flow_w.unwrap() > 0.0);
    assert!(
        s.solve(&st, SolveOptions::default(), None)
            .unwrap()
            .warm_started
    );
    // SBM has no warm start.
    assert!(
        !s.solve(
            &st,
            SolveOptions {
                enable_sbm: true,
                ..Default::default()
            },
            None
        )
        .unwrap()
        .warm_started
    );
}

#[test]
fn unknown_face_and_target_names_are_errors_not_x_min() {
    let mut s = Session::new_cpu_only(512 * MIB);
    let m = load_sphere(&mut s);
    let st = s
        .configure_study(&m, fluid_spec("left_side"), fluid_domain())
        .unwrap()
        .study_id;
    let e = s
        .solve(
            &st,
            SolveOptions {
                fluid_max_steps: Some(40),
                ..Default::default()
            },
            None,
        )
        .unwrap_err();
    assert_eq!(e.code(), "invalid_parameter", "{e}");
    assert!(e.to_string().contains("left_side"), "{e}");

    assert_eq!(s.cached_bytes(), 0, "a refused solve caches nothing");

    // A y-face inlet is solved like any other face, and the summary says how the two faces
    // were applied (the flow turns from +y to +x here).
    let st = s
        .configure_study(&m, fluid_spec("y_min"), fluid_domain())
        .unwrap()
        .study_id;
    let r = s
        .solve(
            &st,
            SolveOptions {
                fluid_max_steps: Some(40),
                ..Default::default()
            },
            None,
        )
        .unwrap();
    let inlet = &r.interpreted_features[0];
    assert_eq!(inlet.id, "in");
    assert_eq!(
        inlet.targets[0].kind,
        blocks_core::FeatureTarget::DomainFace
    );
    assert_eq!(inlet.values[0].key, "U");
    assert_eq!(inlet.values[0].unit, "m/s");
    let d = Aabb::new(FLUID_DOMAIN.0, FLUID_DOMAIN.1).size();
    let y_face = (d[0] * d[2]) as f64;
    let got = inlet.resolved_area_m2.unwrap();
    assert!(
        (got - y_face).abs() < 0.15 * y_face,
        "inlet open area {got} vs domain y-face {y_face}"
    );
    assert_eq!(r.interpreted_features[1].values[0].unit, "Pa");
    assert!(r.estimates.pressure_drop_pa.unwrap().is_finite());
    let cached_after_the_good_solve = s.cached_bytes();
    assert!(cached_after_the_good_solve > 0);

    // An inlet on the outlet's own face is refused.
    let st = s
        .configure_study(&m, fluid_spec("x_max"), fluid_domain())
        .unwrap()
        .study_id;
    let e = s
        .solve(
            &st,
            SolveOptions {
                fluid_max_steps: Some(40),
                ..Default::default()
            },
            None,
        )
        .unwrap_err();
    assert_eq!(e.code(), "invalid_parameter", "{e}");
    assert!(e.to_string().contains("different domain faces"), "{e}");

    // CHT: a thermal target that is neither a region nor a face.
    let mut cht = fluid_spec("x_min");
    cht.physics = Physics::ConjugateHeatTransfer;
    cht.solid_material = Some(Material::aluminum_6061_t6());
    cht.features[0].values.insert("T".into(), 293.15);
    cht.features.push(feat(
        "hot",
        FeatureType::Temperature,
        &["no_such_face"],
        &[("T", 350.0)],
    ));
    let st = s
        .configure_study(&m, cht.clone(), fluid_domain())
        .unwrap()
        .study_id;
    let e = s
        .solve(
            &st,
            SolveOptions {
                fluid_max_steps: Some(40),
                ..Default::default()
            },
            None,
        )
        .unwrap_err();
    assert_eq!(e.code(), "invalid_parameter", "{e}");
    assert!(e.to_string().contains("matches neither"), "{e}");

    // CHT without an inlet temperature: nothing is assumed.
    cht.features.pop();
    cht.features.push(feat(
        "gen",
        FeatureType::HeatGeneration,
        &[],
        &[("q", 1.0e5)],
    ));
    cht.features[0].values.remove("T");
    // The capability table lists `T` as required for a CHT inlet, so the study is refused
    // when it is configured, before any grid is built.
    let e = s.configure_study(&m, cht, fluid_domain()).unwrap_err();
    assert_eq!(e.code(), "invalid_parameter", "{e}");
    assert!(e.to_string().contains("'T'"), "{e}");
    assert_eq!(
        s.cached_bytes(),
        cached_after_the_good_solve,
        "the refused solves cached nothing"
    );
}

#[test]
fn studies_with_missing_values_are_rejected_at_configure_time() {
    let mut s = Session::new_cpu_only(512 * MIB);
    let m = load_sphere(&mut s);
    let mut no_speed = fluid_spec("x_min");
    no_speed.features[0].values.clear();
    assert_eq!(
        s.configure_study(&m, no_speed, fluid_domain())
            .unwrap_err()
            .code(),
        "invalid_parameter"
    );

    let mut two_inlets = fluid_spec("x_min");
    two_inlets.features.push(feat(
        "in2",
        FeatureType::VelocityInlet,
        &["x_min"],
        &[("U", 0.1)],
    ));
    assert_eq!(
        s.configure_study(&m, two_inlets, fluid_domain())
            .unwrap_err()
            .code(),
        "invalid_parameter"
    );

    let mut sym = fluid_spec("x_min");
    sym.features
        .push(feat("sym", FeatureType::Symmetry, &["y_min"], &[]));
    assert_eq!(
        s.configure_study(&m, sym, fluid_domain())
            .unwrap_err()
            .code(),
        "unsupported_feature"
    );

    let mut gravity = cantilever_spec(0.0025);
    gravity.features[1] = feat("g", FeatureType::Gravity, &[], &[]);
    let b = load_box(&mut s, "beam", [0.04, 0.01, 0.01]);
    assert_eq!(
        s.configure_study(&b, gravity, None).unwrap_err().code(),
        "invalid_parameter"
    );
    assert!(s.study_ids().is_empty());
}

#[test]
fn fluid_summary_reports_viscosity_ratio_reynolds_and_grid_matched_fields() {
    let mut s = Session::new_cpu_only(512 * MIB);
    let m = load_sphere(&mut s);
    let st = s
        .configure_study(&m, fluid_spec("x_min"), fluid_domain())
        .unwrap()
        .study_id;
    for sequenced in [false, true] {
        let opts = SolveOptions {
            fluid_max_steps: Some(120),
            fluid_sequenced: sequenced,
            ..Default::default()
        };
        let r = s.solve(&st, opts, None).unwrap();
        assert_eq!(r.backend_used, CPU_BACKEND);
        assert!(
            !r.warm_started || !sequenced,
            "a sequenced solve never warm-starts"
        );
        // Air at 0.25 m/s on 2 mm cells needs the viscosity floor: it must be declared.
        let ratio = r.fluid_viscosity_ratio.unwrap();
        assert!(ratio > 1.5, "ratio {ratio}");
        let (re_phys, re_eff) = (
            r.fluid_physical_reynolds.unwrap(),
            r.fluid_effective_reynolds.unwrap(),
        );
        assert!(
            (re_phys / re_eff - ratio).abs() < 1e-6 * ratio,
            "{re_phys} {re_eff} {ratio}"
        );
        let flag = r
            .confidence
            .physics_flags
            .iter()
            .find(|f| f.code == "artificial_viscosity")
            .unwrap();
        assert_eq!(flag.severity, FlagSeverity::Warning);
        assert_ne!(
            r.confidence.overall_grade,
            ConfidenceGrade::BallparkReliable
        );
        assert_eq!(r.confidence.estimated_uncertainty.primary_field_pct, None);

        // Fields are indexed by the stored grid in both paths.
        let fb = s.extract_field_f32(&st, "velocity_mag_m_s").unwrap();
        assert_eq!(fb.voxel_size_m, 0.002);
        assert_eq!(fb.dims, [32, 16, 16]);
        assert_eq!(fb.data.len(), 32 * 16 * 16);
        let pr = s
            .probe(
                &st,
                ProbeQuery {
                    points_m: vec![[0.050, 0.016, 0.016], [0.020, 0.016, 0.016]],
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(pr.points[0].velocity_m_s.unwrap()[0] > 0.0);
        assert!(pr.points[1].inside_solid);
    }
    // 120 steps is far less than three flow-through times: declared, and not steady is a warning.
    let r = s
        .solve(
            &st,
            SolveOptions {
                fluid_max_steps: Some(120),
                ..Default::default()
            },
            None,
        )
        .unwrap();
    assert!(r.warm_started, "populations of the same grid are reused");
    assert!(
        r.confidence
            .physics_flags
            .iter()
            .any(|f| f.code == "lbm_step_budget_user_limited")
    );
    assert_eq!(
        s.solve(
            &st,
            SolveOptions {
                fluid_max_steps: Some(0),
                ..Default::default()
            },
            None
        )
        .unwrap_err()
        .code(),
        "invalid_parameter"
    );
}

#[test]
fn memory_budget_is_enforced_at_one_times_the_real_footprint() {
    let mut s = Session::new_cpu_only(64 * MIB);
    let m = load_sphere(&mut s);
    // 128 x 64 x 64 slots x 359 B = 180 MiB: inside the old 4x allowance, outside the budget.
    let mut spec = fluid_spec("x_min");
    spec.settings.voxel_size_m = Some(0.0005);
    let st = s
        .configure_study(&m, spec, fluid_domain())
        .unwrap()
        .study_id;
    let e = s.solve(&st, SolveOptions::default(), None).unwrap_err();
    assert_eq!(e.code(), "memory_budget_exceeded", "{e}");
    assert_eq!(s.cached_bytes(), 0);

    // Solid: the exact post-build count decides (16 x 16 x 16 mm cube at 0.25 mm = 262k voxels).
    let b = load_box(&mut s, "cube", [0.016, 0.016, 0.016]);
    let st = s
        .configure_study(&b, cantilever_spec(0.00025), None)
        .unwrap()
        .study_id;
    let e = s.solve(&st, SolveOptions::default(), None).unwrap_err();
    assert_eq!(e.code(), "memory_budget_exceeded", "{e}");
    assert_eq!(s.cached_bytes(), 0);

    // An absurd request fails before anything is allocated.
    let st = s
        .configure_study(&b, cantilever_spec(1.0e-7), None)
        .unwrap()
        .study_id;
    assert_eq!(
        s.solve(&st, SolveOptions::default(), None)
            .unwrap_err()
            .code(),
        "memory_budget_exceeded"
    );
}

#[test]
fn drop_and_lru_eviction_release_cached_results() {
    let mut s = Session::new_cpu_only(512 * MIB);
    let m1 = load_box(&mut s, "bar1", [0.04, 0.008, 0.008]);
    let m2 = load_box(&mut s, "bar2", [0.04, 0.008, 0.010]);
    let a = s
        .configure_study(&m1, thermal_spec(0.001), None)
        .unwrap()
        .study_id;
    let b = s
        .configure_study(&m2, thermal_spec(0.001), None)
        .unwrap()
        .study_id;
    s.solve(&a, SolveOptions::default(), None).unwrap();
    let one = s.cached_bytes();
    s.solve(&b, SolveOptions::default(), None).unwrap();
    let two = s.cached_bytes();
    assert!(one > 0 && two > one);

    // Touch `a` so `b` is the least recently used, then shrink the budget to hold one result.
    s.probe(&a, ProbeQuery::default()).unwrap();
    let evicted = s.set_memory_budget_bytes(two - 1);
    assert_eq!(evicted, vec![b.clone()]);
    assert!(s.cached_bytes() < two);
    let e = s.probe(&b, ProbeQuery::default()).unwrap_err();
    assert!(e.to_string().contains("evicted"), "{e}");
    assert_eq!(e.code(), "not_solved", "{e}");
    assert!(s.extract_field_f32(&b, "temperature_k").is_err());
    s.probe(&a, ProbeQuery::default()).unwrap();
    // Summaries survive eviction, so iteration comparison still works.
    s.compare(&a, &b).unwrap();

    // Re-solving `b` needs ~2.15 MB of grid + working memory (the f64 outer loop of the thermal
    // solver holds its Krylov vectors in f64); with 2.3 MB available the cached results of `a`
    // are evicted to make room instead of growing past the budget.
    assert!(s.set_memory_budget_bytes(2_300_000).is_empty());
    let r = s.solve(&b, SolveOptions::default(), None).unwrap();
    assert!(!r.warm_started, "evicted fields cannot warm-start");
    s.probe(&b, ProbeQuery::default()).unwrap();
    assert!(
        s.probe(&a, ProbeQuery::default())
            .unwrap_err()
            .to_string()
            .contains("evicted")
    );
    assert!(s.cached_bytes() <= 1_400_000);
    // Below the footprint of a single solve the request is refused outright.
    s.set_memory_budget_bytes(1_000_000);
    assert_eq!(
        s.solve(&a, SolveOptions::default(), None)
            .unwrap_err()
            .code(),
        "memory_budget_exceeded"
    );

    s.drop_study(&a).unwrap();
    assert_eq!(s.drop_study(&a).unwrap_err().code(), "not_found");
    assert_eq!(s.study_ids(), vec![b.clone()]);
    assert_eq!(s.drop_model(&m2).unwrap(), vec![b.clone()]);
    assert!(s.study_ids().is_empty());
    assert_eq!(s.model_ids(), vec![m1.clone()]);
    s.drop_model(&m1).unwrap();
    assert_eq!(s.cached_bytes(), 0);
    assert_eq!(s.drop_model(&m1).unwrap_err().code(), "not_found");
}

#[test]
fn gpu_backend_request_without_adapter_is_an_error_not_a_cpu_run() {
    let mut s = Session::new_cpu_only(512 * MIB);
    let m = load_box(&mut s, "bar", [0.04, 0.008, 0.008]);
    let mut spec = thermal_spec(0.002);
    spec.settings.backend = BackendPreference::Gpu;
    let st = s.configure_study(&m, spec, None).unwrap().study_id;
    assert_eq!(
        s.solve(&st, SolveOptions::default(), None)
            .unwrap_err()
            .code(),
        "gpu_unavailable"
    );
}

/// The Clay/MCP benchmark beam with the V2 options. With the default 40-iteration budget the
/// AgFEM+SBM PCG does not reach tolerance: that used to be labelled "refined, 4 %"; it is now an
/// Error flag, the refinement is reported as not done, and no estimate is claimed. With an
/// adequate budget the same request converges and is refined for real.
#[test]
fn unconverged_agfem_is_escalated_and_its_refinement_reported_as_failed() {
    use crate::RhaiFeatureSpec;
    let mut s = Session::new_cpu_only(512 * MIB);
    let m = s
        .load_geometry(LoadGeometryRequest {
            name: "clay_beam".into(),
            source: GeometrySourceSpec::Rhai {
                script: "max(max(abs(x - 50.0) - 50.0, abs(y - 5.0) - 5.0), abs(z - 5.0) - 5.0)"
                    .into(),
                bounds_min_m: [0.0, 0.0, 0.0],
                bounds_max_m: [0.10, 0.01, 0.01],
                world_to_model_scale: 1000.0,
                features: vec![
                    RhaiFeatureSpec {
                        name: "root_mount".into(),
                        entity_ref: Some("b1:F01".into()),
                        script: "abs(x)".into(),
                    },
                    RhaiFeatureSpec {
                        name: "tip_face".into(),
                        entity_ref: Some("b1:F02".into()),
                        script: "abs(x - 100.0)".into(),
                    },
                ],
            },
            target_voxels: None,
        })
        .unwrap()
        .model_id;
    let v2 = || SolveOptions {
        enable_agfem: true,
        enable_sbm: true,
        refine_hotspots: 1,
        ..Default::default()
    };
    let spec_with = |max_iterations: usize| {
        let mut spec = cantilever_spec(0.0025);
        spec.features[0].targets = vec!["root_mount".into()];
        spec.features[1] = feat("load", FeatureType::Force, &["tip_face"], &[("y", -500.0)]);
        spec.settings.relative_tolerance = 1e-3;
        spec.settings.max_iterations = max_iterations;
        spec
    };

    let st = s.configure_study(&m, spec_with(40), None).unwrap().study_id;
    let r = s.solve(&st, v2(), None).unwrap();
    let code = |c: &str| {
        r.confidence
            .physics_flags
            .iter()
            .find(|f| f.code == c)
            .map(|f| f.severity)
    };
    assert_eq!(
        code("structural_unconverged"),
        Some(FlagSeverity::Error),
        "{:?}",
        r.confidence
    );
    assert_eq!(code("patch_refinement_failed"), Some(FlagSeverity::Warning));
    assert_eq!(
        r.confidence.overall_grade,
        ConfidenceGrade::LowConfidenceEscalate
    );
    assert_eq!(
        r.confidence.estimated_uncertainty.method,
        blocks_core::METHOD_NOT_ESTIMATED
    );
    assert_eq!(r.confidence.estimated_uncertainty.primary_field_pct, None);

    let st = s
        .configure_study(&m, spec_with(200), None)
        .unwrap()
        .study_id;
    let r = s.solve(&st, v2(), None).unwrap();
    assert!(
        r.confidence
            .physics_flags
            .iter()
            .all(|f| f.code != "structural_unconverged" && f.code != "patch_refinement_failed"),
        "{:?}",
        r.confidence
    );
    assert_eq!(
        r.confidence.estimated_uncertainty.method,
        METHOD_PATCH_REFINEMENT
    );
    assert!(
        r.confidence
            .estimated_uncertainty
            .primary_field_pct
            .is_some(),
        "2h AgFEM comparison"
    );
    assert!(
        r.confidence
            .estimated_uncertainty
            .peak_gradient_pct
            .is_some()
    );
    assert_eq!(r.backend_used, CPU_BACKEND);
}

fn is_session_id(id: &str, prefix: &str) -> bool {
    let mut parts = id.split('_');
    parts.next() == Some(prefix)
        && parts.next().is_some_and(|n| {
            n.len() == 8
                && n.chars()
                    .all(|c| c.is_ascii_digit() || ('a'..='f').contains(&c))
        })
        && parts.next().is_some_and(|n| n.parse::<u64>().is_ok())
        && parts.next().is_none()
}

#[test]
fn ids_carry_a_session_nonce_and_unknown_ids_are_not_found_everywhere() {
    let mut s = Session::new_cpu_only(512 * MIB);
    let m = load_box(&mut s, "bar", [0.04, 0.008, 0.008]);
    let st = s
        .configure_study(&m, thermal_spec(0.002), None)
        .unwrap()
        .study_id;
    assert!(is_session_id(&m, "model"), "{m}");
    assert!(is_session_id(&st, "study"), "{st}");
    let nonce = m.split('_').nth(1).unwrap().to_string();
    assert_eq!(
        st.split('_').nth(1).unwrap(),
        nonce,
        "one nonce per session"
    );

    // A second session draws its own nonce, so the first session's ids name nothing in it
    // even though its counters start from the same value.
    let mut other = Session::new_cpu_only(512 * MIB);
    let m2 = load_box(&mut other, "bar", [0.04, 0.008, 0.008]);
    let st2 = other
        .configure_study(&m2, thermal_spec(0.002), None)
        .unwrap()
        .study_id;
    assert_ne!(m2.split('_').nth(1).unwrap(), nonce);
    assert_eq!(m.split('_').nth(2), m2.split('_').nth(2));
    assert_eq!(
        other
            .solve(&st, SolveOptions::default(), None)
            .unwrap_err()
            .code(),
        "not_found"
    );
    assert_eq!(
        other
            .configure_study(&m, thermal_spec(0.002), None)
            .unwrap_err()
            .code(),
        "not_found"
    );
    other.solve(&st2, SolveOptions::default(), None).unwrap();

    // Unknown ids are `not_found` on every entry point; a known but unsolved study is
    // `not_solved`.
    let tmp = std::env::temp_dir().join(format!("blocks_ids_{}", std::process::id()));
    let unknown = "study_00000000_999";
    assert_eq!(
        s.solve(unknown, SolveOptions::default(), None)
            .unwrap_err()
            .code(),
        "not_found"
    );
    assert_eq!(
        s.probe(unknown, ProbeQuery::default()).unwrap_err().code(),
        "not_found"
    );
    assert_eq!(
        s.extract_field_f32(unknown, "default").unwrap_err().code(),
        "not_found"
    );
    assert_eq!(s.compare(unknown, &st).unwrap_err().code(), "not_found");
    assert_eq!(
        s.export_study_bundle(unknown, &tmp, None, false, false)
            .unwrap_err()
            .code(),
        "not_found"
    );
    assert_eq!(s.drop_study(unknown).unwrap_err().code(), "not_found");
    assert_eq!(
        s.drop_model("model_00000000_999").unwrap_err().code(),
        "not_found"
    );
    assert_eq!(
        s.update_geometry(
            "model_00000000_999",
            &GeometrySourceSpec::Box {
                min_m: [0.0; 3],
                max_m: [0.01; 3],
            },
            None,
        )
        .unwrap_err()
        .code(),
        "not_found"
    );
    assert_eq!(
        s.probe(&st, ProbeQuery::default()).unwrap_err().code(),
        "not_solved"
    );
    assert_eq!(s.compare(&st, &st).unwrap_err().code(), "not_solved");
    assert_eq!(
        s.export_study_bundle(&st, &tmp, None, false, false)
            .unwrap_err()
            .code(),
        "not_solved"
    );
    assert!(!tmp.exists(), "a refused export must not create the folder");
}

#[test]
fn study_bundle_export_refuses_an_existing_folder_unless_overwrite_is_set() {
    let mut s = Session::new_cpu_only(512 * MIB);
    let m = load_box(&mut s, "bar", [0.04, 0.008, 0.008]);
    let st = s
        .configure_study(&m, thermal_spec(0.002), None)
        .unwrap()
        .study_id;
    s.solve(&st, SolveOptions::default(), None).unwrap();
    let tmp = std::env::temp_dir().join(format!("blocks_bundle_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let first = s
        .export_study_bundle(&st, &tmp, Some("bar"), false, false)
        .unwrap();
    assert!(first.blocks_estimate_json.exists());
    std::fs::write(tmp.join("notes.txt"), b"mine").unwrap();

    let e = s
        .export_study_bundle(&st, &tmp, Some("bar"), false, false)
        .unwrap_err();
    assert_eq!(e.code(), "invalid_parameter", "{e}");
    s.export_study_bundle(&st, &tmp, Some("bar"), false, true)
        .unwrap();
    assert_eq!(std::fs::read(tmp.join("notes.txt")).unwrap(), b"mine");
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn solve_options_geometry_kinds_and_result_units_match_the_capabilities_table() {
    let caps = blocks_core::capabilities();
    let keys = |v: &serde_json::Value| -> Vec<String> {
        let mut k: Vec<String> = v.as_object().unwrap().keys().cloned().collect();
        k.sort();
        k
    };

    // Solver options: exactly the fields of `SolveOptions`.
    let mut listed: Vec<String> = caps.solver_options.iter().map(|o| o.key.clone()).collect();
    listed.sort();
    assert_eq!(
        keys(&serde_json::to_value(SolveOptions::default()).unwrap()),
        listed
    );
    let modal = caps
        .solver_options
        .iter()
        .find(|o| o.key == "modal_modes")
        .unwrap();
    assert_eq!(modal.max, Some(blocks_core::MAX_MODAL_MODES as u64));

    // Geometry sources: exactly the `kind` tags of `GeometrySourceSpec`, each listed kind
    // deserialises, and an unlisted one does not.
    let samples = [
        serde_json::json!({"kind": "rhai", "script": "sphere(1)", "bounds_min_m": [0, 0, 0], "bounds_max_m": [1, 1, 1]}),
        serde_json::json!({"kind": "stl_file", "path": "a.stl"}),
        serde_json::json!({"kind": "three_mf_file", "path": "a.3mf"}),
        serde_json::json!({"kind": "design_package", "dir": "d"}),
        serde_json::json!({"kind": "box", "min_m": [0, 0, 0], "max_m": [1, 1, 1]}),
        serde_json::json!({"kind": "sphere", "center_m": [0, 0, 0], "radius_m": 1}),
        serde_json::json!({"kind": "cylinder", "center_m": [0, 0, 0], "radius_m": 1, "half_height_m": 1}),
    ];
    let mut seen: Vec<String> = vec!["sprint_mesh".into()];
    for v in samples {
        let spec: GeometrySourceSpec = serde_json::from_value(v.clone()).unwrap();
        let back = serde_json::to_value(&spec).unwrap();
        seen.push(back["kind"].as_str().unwrap().to_string());
    }
    seen.sort();
    let mut listed: Vec<String> = caps
        .geometry_sources
        .iter()
        .map(|g| g.kind.clone())
        .collect();
    listed.sort();
    assert_eq!(seen, listed);
    // `sprint_mesh` is a real tag too (its payload is validated by the Sprint importer).
    let e =
        serde_json::from_value::<GeometrySourceSpec>(serde_json::json!({"kind": "sprint_mesh"}))
            .unwrap_err()
            .to_string();
    assert!(e.contains("payload"), "{e}");
    assert!(
        serde_json::from_value::<GeometrySourceSpec>(
            serde_json::json!({"kind": "step_file", "path": "a.step"})
        )
        .is_err()
    );
    // STL and 3MF carry the bounding-box selectors, and the table says so.
    for kind in ["stl_file", "three_mf_file", "box"] {
        let g = caps
            .geometry_sources
            .iter()
            .find(|g| g.kind == kind)
            .unwrap();
        assert!(g.named_regions, "{kind}");
    }

    // Every estimate scalar has a unit, and every listed one is a real field.
    let listed: Vec<&str> = caps
        .units
        .estimates
        .iter()
        .map(|q| q.field.as_str())
        .collect();
    let mut all = serde_json::Map::new();
    for q in &caps.units.estimates {
        let v = if q.field == "modal_frequencies_hz" {
            serde_json::json!([1.0])
        } else {
            serde_json::json!(1.0)
        };
        all.insert(q.field.clone(), v);
    }
    let est: blocks_puzzle::EstimateScalars =
        serde_json::from_value(serde_json::Value::Object(all)).unwrap();
    let mut round_trip = keys(&serde_json::to_value(&est).unwrap());
    let mut want: Vec<String> = listed.iter().map(|s| s.to_string()).collect();
    want.sort();
    round_trip.sort();
    assert_eq!(
        round_trip, want,
        "an estimate field has no unit or a unit names no field"
    );

    // Every numeric probe field has a unit.
    let probe_units: Vec<&str> = caps.units.probe.iter().map(|q| q.field.as_str()).collect();
    let point = crate::ProbePointResult {
        position_m: [0.0; 3],
        inside_solid: true,
        sdf_m: 0.0,
        displacement_m: Some([0.0; 3]),
        von_mises_pa: Some(0.0),
        safety_factor: Some(0.0),
        temperature_k: Some(0.0),
        velocity_m_s: Some([0.0; 3]),
        pressure_pa: Some(0.0),
        fields: vec![crate::ProbeFieldValue {
            name: "von_mises_pa".into(),
            unit: "Pa".into(),
            kind: crate::ResultFieldKind::Scalar,
            value: crate::FieldValue::Scalar(0.0),
        }],
    };
    let region = crate::ProbeRegionResult {
        region_name: "r".into(),
        entity_ref: None,
        voxel_count: 0,
        max_von_mises_pa: Some(0.0),
        avg_temperature_k: Some(0.0),
        max_temperature_k: Some(0.0),
    };
    for v in [
        serde_json::to_value(&point).unwrap(),
        serde_json::to_value(&region).unwrap(),
    ] {
        for (k, val) in v.as_object().unwrap() {
            // `fields` is a list of rows, each carrying its own unit.
            if k == "fields" {
                assert!(probe_units.contains(&"fields.value"));
                for row in val.as_array().unwrap() {
                    assert!(row["unit"].is_string());
                }
                continue;
            }
            if val.is_number() || val.is_array() {
                assert!(
                    probe_units.contains(&k.as_str()),
                    "probe field '{k}' has no unit"
                );
            }
        }
    }
}

/// Binary STL of an axis-aligned box in millimetres, wound outward.
fn write_box_stl_mm(path: &std::path::Path, size_mm: [f32; 3]) {
    let [x, y, z] = size_mm;
    let v = [
        [0.0, 0.0, 0.0],
        [x, 0.0, 0.0],
        [x, y, 0.0],
        [0.0, y, 0.0],
        [0.0, 0.0, z],
        [x, 0.0, z],
        [x, y, z],
        [0.0, y, z],
    ];
    let tris: [[usize; 3]; 12] = [
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [3, 6, 2],
        [3, 7, 6],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ];
    let mut bytes = vec![0u8; 80];
    bytes.extend_from_slice(&(tris.len() as u32).to_le_bytes());
    for t in tris {
        let (a, b, c) = (v[t[0]], v[t[1]], v[t[2]]);
        let (e1, e2) = (
            [b[0] - a[0], b[1] - a[1], b[2] - a[2]],
            [c[0] - a[0], c[1] - a[1], c[2] - a[2]],
        );
        let n = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        for f in [n[0] / len, n[1] / len, n[2] / len]
            .into_iter()
            .chain(a)
            .chain(b)
            .chain(c)
        {
            bytes.extend_from_slice(&f.to_le_bytes());
        }
        bytes.extend_from_slice(&0u16.to_le_bytes());
    }
    std::fs::write(path, bytes).unwrap();
}

#[test]
fn box_stl_cantilever_on_bbox_face_selectors_matches_timoshenko_deflection() {
    // The M2-A benchmark beam (200 x 10 x 10 mm steel, 100 N tip load, 4 voxels thick), but
    // read from an STL file in millimetres and supported/loaded through the bounding-box
    // face selectors `x_min` / `x_max`.
    let dir = std::env::temp_dir().join(format!("blocks_stl_beam_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("beam.stl");
    write_box_stl_mm(&path, [200.0, 10.0, 10.0]);

    let mut s = Session::new_cpu_only(512 * MIB);
    let model = s
        .load_geometry(LoadGeometryRequest {
            name: "beam".into(),
            source: GeometrySourceSpec::StlFile {
                path: path.clone(),
                unit_scale: 0.001,
            },
            target_voxels: None,
        })
        .unwrap();
    let names: Vec<&str> = model.regions.iter().map(|r| r.name.as_str()).collect();
    assert_eq!(
        names,
        ["x_min", "x_max", "y_min", "y_max", "z_min", "z_max"]
    );

    let mat = Material::structural_steel();
    let (e, nu) = (mat.youngs_modulus_pa.unwrap(), mat.poissons_ratio.unwrap());
    let (l, b, f_tip) = (0.200f64, 0.010f64, 100.0f64);
    let (area, iz, g) = (b * b, b.powi(4) / 12.0, e / (2.0 * (1.0 + nu)));
    let w_timoshenko = f_tip * l.powi(3) / (3.0 * e * iz) + f_tip * l / ((5.0 / 6.0) * g * area);

    let mut spec = cantilever_spec(0.0025);
    spec.features[1].values.insert("y".into(), -f_tip);
    let st = s
        .configure_study(&model.model_id, spec, None)
        .unwrap()
        .study_id;
    let r = s.solve(&st, SolveOptions::default(), None).unwrap();
    let w = r.estimates.max_displacement_m.unwrap();
    let err = (w - w_timoshenko).abs() / w_timoshenko;
    eprintln!(
        "STL cantilever: w={:.4} mm (Timoshenko {:.4} mm, err {:.2}%)",
        w * 1e3,
        w_timoshenko * 1e3,
        err * 100.0
    );
    // Same tolerance as the M2-A 4-voxel benchmark in blocks-solid.
    assert!(
        err < 0.08,
        "deflection {w} vs {w_timoshenko} ({:.2}%)",
        err * 100.0
    );

    // The summary states how the support and the load were applied, with units and areas.
    let fix = &r.interpreted_features[0];
    let load = &r.interpreted_features[1];
    assert_eq!(fix.targets[0].kind, blocks_core::FeatureTarget::Region);
    assert_eq!(fix.targets[0].region_id, Some(1));
    for f in [fix, load] {
        let a = f.resolved_area_m2.unwrap();
        assert!(
            (a - area).abs() < 0.25 * area,
            "feature '{}' resolved area {a} vs end face {area}",
            f.id
        );
    }
    assert_eq!(load.values.len(), 1);
    assert_eq!(
        (load.values[0].key.as_str(), load.values[0].unit.as_str()),
        ("y", "N")
    );
    assert_eq!(load.values[0].value, -f_tip);

    // An inward-wound copy of the same file is refused with the reason.
    let mut flipped = std::fs::read(&path).unwrap();
    for t in 0..12 {
        let base = 84 + t * 50 + 12;
        let (v1, v2) = (base + 12, base + 24);
        for k in 0..12 {
            flipped.swap(v1 + k, v2 + k);
        }
    }
    let bad = dir.join("inward.stl");
    std::fs::write(&bad, flipped).unwrap();
    let e = s
        .load_geometry(LoadGeometryRequest {
            name: "inward".into(),
            source: GeometrySourceSpec::StlFile {
                path: bad,
                unit_scale: 0.001,
            },
            target_voxels: None,
        })
        .unwrap_err();
    assert_eq!(e.code(), "invalid_mesh", "{e}");
    assert!(e.to_string().contains("inward"), "{e}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mesh_ingestion_warnings_reach_the_confidence_report() {
    // A box STL with one triangle missing is not watertight: the solve still runs, and the
    // report carries the warning instead of presenting the result as clean.
    let dir = std::env::temp_dir().join(format!("blocks_stl_open_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("open.stl");
    write_box_stl_mm(&path, [40.0, 8.0, 8.0]);
    let mut bytes = std::fs::read(&path).unwrap();
    bytes.truncate(84 + 11 * 50);
    bytes[80..84].copy_from_slice(&11u32.to_le_bytes());
    std::fs::write(&path, bytes).unwrap();

    let mut s = Session::new_cpu_only(512 * MIB);
    let m = s
        .load_geometry(LoadGeometryRequest {
            name: "open".into(),
            source: GeometrySourceSpec::StlFile {
                path,
                unit_scale: 0.001,
            },
            target_voxels: None,
        })
        .unwrap()
        .model_id;
    let st = s
        .configure_study(&m, thermal_spec(0.002), None)
        .unwrap()
        .study_id;
    let r = s.solve(&st, SolveOptions::default(), None).unwrap();
    let flag = r
        .confidence
        .physics_flags
        .iter()
        .find(|f| f.code == "mesh_not_watertight")
        .expect("open-edge warning");
    assert_eq!(flag.severity, FlagSeverity::Warning);
    assert_ne!(
        r.confidence.overall_grade,
        ConfidenceGrade::BallparkReliable
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn rhai_feature_scripts_are_budgeted_and_hashed_with_the_model() {
    let rhai = |feature: &str| GeometrySourceSpec::Rhai {
        script: "box([0, 0, 0], [40, 10, 10])".into(),
        bounds_min_m: [0.0, 0.0, 0.0],
        bounds_max_m: [0.04, 0.01, 0.01],
        world_to_model_scale: 1000.0,
        features: vec![crate::RhaiFeatureSpec {
            name: "end".into(),
            entity_ref: None,
            script: feature.into(),
        }],
    };
    let mut s = Session::new_cpu_only(512 * MIB);
    let load = |s: &mut Session, f: &str| {
        s.load_geometry(LoadGeometryRequest {
            name: "bar".into(),
            source: rhai(f),
            target_voxels: None,
        })
    };
    let a = load(&mut s, "x - 40").unwrap();
    let b = load(&mut s, "x - 39").unwrap();
    assert_ne!(
        a.content_hash, b.content_hash,
        "feature scripts are part of the hash"
    );
    assert_eq!(a.content_hash, load(&mut s, "x - 40").unwrap().content_hash);

    // A feature script that never terminates is stopped by the operation budget.
    let e = load(&mut s, "let i = 0; while true { i += 1; } x").unwrap_err();
    assert_eq!(e.code(), "invalid_geometry", "{e}");
}

#[test]
fn steady_fluid_solve_carries_a_two_grid_pressure_drop_estimate() {
    // Slow, viscous flow past the sphere settles well inside the automatic step budget; the
    // summary then carries the measured h-vs-2h difference of the pressure drop.
    let mut s = Session::new_cpu_only(512 * MIB);
    let m = load_sphere(&mut s);
    let mut spec = fluid_spec("x_min");
    let mut oil = Material::water_20c();
    oil.dynamic_viscosity_pa_s = oil.dynamic_viscosity_pa_s.map(|mu| 100.0 * mu);
    spec.fluid_material = Some(oil);
    spec.features[0].values.insert("U".into(), 0.02);
    let st = s
        .configure_study(&m, spec, fluid_domain())
        .unwrap()
        .study_id;
    let r = s.solve(&st, SolveOptions::default(), None).unwrap();
    let c = &r.confidence;
    eprintln!(
        "steady fluid: dp={:?} Pa, uncertainty={:?}, flags={:?}",
        r.estimates.pressure_drop_pa,
        c.estimated_uncertainty,
        c.physics_flags.iter().map(|f| &f.code).collect::<Vec<_>>()
    );
    assert!(!c.physics_flags.iter().any(|f| f.code == "lbm_not_steady"));
    assert_eq!(
        c.estimated_uncertainty.method,
        blocks_fluid::METHOD_TWO_GRID_PRESSURE_DROP
    );
    let pct = c.estimated_uncertainty.primary_field_pct.unwrap();
    assert!(pct.is_finite() && pct >= 0.0, "{pct}");
    assert!(r.estimates.pressure_drop_pa.unwrap() > 0.0);
}

// ---------------------------------------------------------------------------------------------
// Phase 3: result fields, probe rows, progress, modal evidence.
// ---------------------------------------------------------------------------------------------

fn field_names(s: &Session, study: &str) -> Vec<String> {
    s.result_fields(study)
        .unwrap()
        .into_iter()
        .map(|f| f.name)
        .collect()
}

#[test]
fn solid_study_lists_extracts_and_probes_every_field_with_units() {
    use crate::{FieldValue, ResultFieldKind};
    let mut s = Session::new_cpu_only(512 * MIB);
    let m = load_box(&mut s, "beam", [0.04, 0.01, 0.01]);
    let st = s
        .configure_study(&m, cantilever_spec(0.0025), None)
        .unwrap()
        .study_id;
    let sum = s
        .solve(
            &st,
            SolveOptions {
                modal_modes: 2,
                ..Default::default()
            },
            None,
        )
        .unwrap();

    // Steel has a yield strength, two modes were computed.
    assert_eq!(
        field_names(&s, &st),
        [
            "von_mises_pa",
            "displacement",
            "displacement_magnitude",
            "safety_factor",
            "mode_shape_1",
            "mode_shape_2"
        ]
    );
    let caps = blocks_core::result_fields(Physics::SolidMechanics);
    for f in s.result_fields(&st).unwrap() {
        let listed = caps
            .iter()
            .find(|c| {
                c.name == f.name || (c.name.contains("<n>") && f.name.starts_with("mode_shape_"))
            })
            .unwrap();
        assert_eq!(
            (f.unit.as_str(), f.kind),
            (listed.unit.as_str(), listed.kind)
        );
        assert_eq!(blocks_core::field_unit(&f.name), Some(f.unit.as_str()));
        assert!(
            f.min.is_some() && f.max.is_some() && f.min <= f.max,
            "{f:?}"
        );
        let fb = s.extract_field_f32(&st, &f.name).unwrap();
        assert_eq!(fb.components, f.components);
        assert_eq!(fb.unit, f.unit);
        let voxels = (fb.dims[0] * fb.dims[1] * fb.dims[2]) as usize;
        assert_eq!(fb.data.len(), voxels * f.components);
        assert!(fb.data.iter().all(|v| v.is_finite()));
    }
    // The stress field is the recovered field the summary's peak comes from.
    let vm = s.result_fields(&st).unwrap().remove(0);
    let peak = sum.estimates.peak_von_mises_pa.unwrap();
    assert!(vm.max.unwrap() <= peak * 1.0001 && vm.max.unwrap() > 0.5 * peak);
    // The mode shape is scaled so its largest nodal displacement is 1.
    let shape = s
        .result_fields(&st)
        .unwrap()
        .into_iter()
        .find(|f| f.name == "mode_shape_1")
        .unwrap();
    assert!(shape.max.unwrap() <= 1.0 + 1e-6 && shape.max.unwrap() > 0.5);
    // The largest displacement on the voxels agrees with the summary's nodal maximum.
    let disp = s.extract_field_f32(&st, "displacement_magnitude").unwrap();
    let max_u = disp.data.iter().copied().fold(0.0f32, f32::max) as f64;
    let want = sum.estimates.max_displacement_m.unwrap();
    assert!(
        max_u <= want * 1.0001 && max_u > 0.9 * want,
        "{max_u} vs {want}"
    );

    // Unknown or absent fields are `invalid_parameter` with the reason.
    for bad in ["mode_shape_3", "temperature_k", "nonsense"] {
        let e = s.extract_field_f32(&st, bad).unwrap_err();
        assert_eq!(e.code(), "invalid_parameter", "{bad}: {e}");
    }

    // Probe: one row per field, each with its unit; typed members agree with the rows.
    let probe = s
        .probe(
            &st,
            ProbeQuery {
                points_m: vec![[0.03, 0.005, 0.005]],
                ..Default::default()
            },
        )
        .unwrap();
    let p = &probe.points[0];
    let names: Vec<&str> = p.fields.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(names, field_names(&s, &st));
    for row in &p.fields {
        assert_eq!(blocks_core::field_unit(&row.name), Some(row.unit.as_str()));
        match (row.kind, row.value) {
            (ResultFieldKind::Scalar, FieldValue::Scalar(v)) => assert!(v.is_finite()),
            (ResultFieldKind::Vector, FieldValue::Vector(v)) => {
                assert!(v.iter().all(|c| c.is_finite()))
            }
            other => panic!("kind and value disagree: {other:?}"),
        }
    }
    let row = |n: &str| p.fields.iter().find(|f| f.name == n).unwrap().value;
    assert_eq!(
        row("von_mises_pa"),
        FieldValue::Scalar(p.von_mises_pa.unwrap())
    );
    assert_eq!(
        row("safety_factor"),
        FieldValue::Scalar(p.safety_factor.unwrap())
    );
    let u = p.displacement_m.unwrap();
    assert_eq!(
        row("displacement"),
        FieldValue::Vector([u[0] as f64, u[1] as f64, u[2] as f64])
    );
    // A vector serialises as [x, y, z] and a scalar as a number.
    let json = serde_json::to_value(p).unwrap();
    assert!(json["fields"][0]["value"].is_number());
    assert!(
        json["fields"][1]["value"]
            .as_array()
            .is_some_and(|a| a.len() == 3)
    );
    assert_eq!(json["fields"][1]["kind"], "vector");
}

#[test]
fn safety_factor_is_absent_without_a_yield_strength_never_filled() {
    let mut s = Session::new_cpu_only(512 * MIB);
    let m = load_box(&mut s, "beam", [0.04, 0.01, 0.01]);
    let mut spec = cantilever_spec(0.0025);
    spec.solid_material.as_mut().unwrap().yield_strength_pa = None;
    let st = s.configure_study(&m, spec, None).unwrap().study_id;
    let sum = s.solve(&st, SolveOptions::default(), None).unwrap();
    assert!(sum.estimates.min_safety_factor.is_none());
    assert!(sum.modes.is_empty() && sum.modal_confidence.is_none());
    assert_eq!(
        field_names(&s, &st),
        ["von_mises_pa", "displacement", "displacement_magnitude"]
    );
    let e = s.extract_field_f32(&st, "safety_factor").unwrap_err();
    assert_eq!(e.code(), "invalid_parameter");
    assert!(e.to_string().contains("yield strength"), "{e}");
    let probe = s
        .probe(
            &st,
            ProbeQuery {
                points_m: vec![[0.02, 0.005, 0.005]],
                ..Default::default()
            },
        )
        .unwrap();
    assert!(probe.points[0].safety_factor.is_none());
    assert!(
        probe.points[0]
            .fields
            .iter()
            .all(|f| f.name != "safety_factor")
    );
}

#[test]
fn solve_reports_progress_from_every_stage_without_inventing_a_fraction() {
    use std::cell::RefCell;
    let mut s = Session::new_cpu_only(512 * MIB);
    let m = load_box(&mut s, "beam", [0.04, 0.01, 0.01]);
    let st = s
        .configure_study(&m, cantilever_spec(0.0025), None)
        .unwrap()
        .study_id;
    let seen: RefCell<Vec<crate::SolveProgress>> = RefCell::new(Vec::new());
    let sink = |p: &crate::SolveProgress| seen.borrow_mut().push(p.clone());
    s.solve_with_progress(
        &st,
        SolveOptions {
            modal_modes: 1,
            ..Default::default()
        },
        None,
        Some(&sink),
    )
    .unwrap();
    let seen = seen.into_inner();
    let phases: std::collections::BTreeSet<&str> = seen.iter().map(|p| p.phase.as_str()).collect();
    for want in [
        "grid_build",
        "structural_pcg",
        "error_estimate/structural_pcg",
        "modal/modal_subspace",
        "modal/structural_pcg",
        "modal_error_estimate/modal_subspace",
    ] {
        assert!(
            phases.contains(want),
            "missing phase {want}; saw {phases:?}"
        );
    }
    let pcg: Vec<_> = seen
        .iter()
        .filter(|p| p.phase == "structural_pcg")
        .collect();
    assert!(pcg.iter().all(|p| p.max_iterations == Some(2000)));
    assert!(
        pcg.iter()
            .any(|p| p.iteration >= 1 && p.residual.is_some_and(|r| r.is_finite()))
    );
    // A residual-driven loop does not know how much is left.
    assert!(seen.iter().all(|p| p.fraction.is_none()));

    // The LBM time stepping has a step budget, so it does report a fraction of it.
    let ms = load_sphere(&mut s);
    let fl = s
        .configure_study(&ms, fluid_spec("x_min"), fluid_domain())
        .unwrap()
        .study_id;
    let seen: RefCell<Vec<crate::SolveProgress>> = RefCell::new(Vec::new());
    let sink = |p: &crate::SolveProgress| seen.borrow_mut().push(p.clone());
    s.solve_with_progress(
        &fl,
        SolveOptions {
            fluid_max_steps: Some(400),
            ..Default::default()
        },
        None,
        Some(&sink),
    )
    .unwrap();
    let seen = seen.into_inner();
    let lbm: Vec<_> = seen
        .iter()
        .filter(|p| p.phase == "lbm_time_stepping")
        .collect();
    assert!(!lbm.is_empty());
    for p in &lbm {
        let f = p.fraction.unwrap();
        assert!(f > 0.0 && f <= 1.0);
        assert_eq!(f, p.iteration as f64 / p.max_iterations.unwrap() as f64);
    }
    assert_eq!(
        field_names(&s, &fl),
        ["velocity", "velocity_mag_m_s", "pressure_pa"]
    );
    let v = s.extract_field_f32(&fl, "velocity").unwrap();
    let mag = s.extract_field_f32(&fl, "velocity_mag_m_s").unwrap();
    assert_eq!(v.components, 3);
    assert_eq!(v.data.len(), 3 * mag.data.len());
    for (i, m) in mag.data.iter().enumerate() {
        let c = &v.data[i * 3..i * 3 + 3];
        let want = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
        assert!((m - want).abs() <= 1e-6 * want.max(1.0));
    }
}

#[test]
fn modal_study_needs_no_load_and_carries_its_own_confidence_evidence() {
    let mut s = Session::new_cpu_only(512 * MIB);
    let m = load_box(&mut s, "beam", [0.08, 0.008, 0.016]);
    let mut spec = cantilever_spec(0.002);
    spec.features
        .retain(|f| f.feature_type == FeatureType::Fixed);
    let st = s.configure_study(&m, spec, None).unwrap().study_id;

    // Without modal modes an unloaded model is still refused: there is nothing to solve.
    let e = s.solve(&st, SolveOptions::default(), None).unwrap_err();
    assert_eq!(e.code(), "ill_posed", "{e}");

    let sum = s
        .solve(
            &st,
            SolveOptions {
                modal_modes: 2,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    assert_eq!(sum.modes.len(), 2);
    assert_eq!(sum.estimates.modal_frequencies_hz.len(), 2);
    assert!(sum.estimates.peak_von_mises_pa.is_none());
    assert!(sum.estimates.max_displacement_m.is_none());
    assert!(sum.hotspots.is_empty());
    for (k, mode) in sum.modes.iter().enumerate() {
        assert_eq!(mode.index, k + 1);
        assert!(mode.converged && mode.residual.unwrap() < 1e-2, "{mode:?}");
        assert_eq!(mode.frequency_hz, sum.estimates.modal_frequencies_hz[k]);
        // The 2h comparison was really run: 4 voxels through the thickness against 2.
        let change = mode.mesh_change_pct.unwrap();
        assert!(
            change.is_finite() && change > 0.0 && change < 20.0,
            "{mode:?}"
        );
    }
    // Euler-Bernoulli, weak axis: (1.8751)^2 / (2 pi L^2) * t * sqrt(E / (12 rho)).
    let steel = Material::structural_steel();
    let f1 = 1.875_104f64.powi(2) / (std::f64::consts::TAU * 0.08 * 0.08)
        * 0.008
        * (steel.youngs_modulus_pa.unwrap() / (12.0 * steel.density_kg_m3)).sqrt();
    let got = sum.modes[0].frequency_hz;
    assert!(
        (got - f1).abs() < 0.05 * f1,
        "f1 {got} Hz vs beam theory {f1} Hz"
    );

    // The frequencies' own evidence: the estimate is the worst two-grid change.
    let conf = sum.modal_confidence.as_ref().unwrap();
    assert_eq!(&sum.confidence, conf);
    let worst = sum
        .modes
        .iter()
        .map(|m| m.mesh_change_pct.unwrap())
        .fold(0.0, f64::max);
    assert_eq!(
        conf.estimated_uncertainty.primary_field_pct,
        Some(worst as f32)
    );
    assert!(
        conf.physics_flags
            .iter()
            .all(|f| f.code != "modal_unconverged")
    );

    // Mode shapes are served; static fields are absent, not zero.
    assert_eq!(field_names(&s, &st), ["mode_shape_1", "mode_shape_2"]);
    let e = s.extract_field_f32(&st, "von_mises_pa").unwrap_err();
    assert_eq!(e.code(), "invalid_parameter");
    let probe = s
        .probe(
            &st,
            ProbeQuery {
                points_m: vec![[0.07, 0.004, 0.008]],
                ..Default::default()
            },
        )
        .unwrap();
    assert!(probe.points[0].von_mises_pa.is_none());
    assert_eq!(probe.points[0].fields.len(), 2);

    // With a load as well, the static stage keeps its own grade and the modal one is separate.
    let st2 = s
        .configure_study(&m, cantilever_spec(0.002), None)
        .unwrap()
        .study_id;
    let both = s
        .solve(
            &st2,
            SolveOptions {
                modal_modes: 2,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    assert!(both.estimates.peak_von_mises_pa.is_some());
    assert!(both.modal_confidence.is_some());
    for (a, b) in both.modes.iter().zip(&sum.modes) {
        assert!((a.frequency_hz - b.frequency_hz).abs() < 1e-6 * b.frequency_hz);
    }
}

#[test]
fn thermal_study_serves_heat_flux_that_matches_one_dimensional_conduction() {
    let mut s = Session::new_cpu_only(512 * MIB);
    let m = load_box(&mut s, "bar", [0.04, 0.01, 0.01]);
    let mut spec = thermal_spec(0.00125);
    spec.features = vec![
        feat("hot", FeatureType::Temperature, &["x_min"], &[("T", 400.0)]),
        feat(
            "cold",
            FeatureType::Temperature,
            &["x_max"],
            &[("T", 300.0)],
        ),
    ];
    let k = spec
        .solid_material
        .as_ref()
        .unwrap()
        .thermal_conductivity_w_mk
        .unwrap();
    let st = s.configure_study(&m, spec, None).unwrap().study_id;
    s.solve(&st, SolveOptions::default(), None).unwrap();
    assert_eq!(
        field_names(&s, &st),
        ["temperature_k", "heat_flux_magnitude"]
    );
    let info = s.result_fields(&st).unwrap().remove(1);
    assert_eq!(info.unit, "W/m^2");
    // q = k dT / L everywhere in a bar with insulated sides.
    let q = k * 100.0 / 0.04;
    let probe = s
        .probe(
            &st,
            ProbeQuery {
                points_m: vec![[0.02, 0.005, 0.005], [0.01, 0.003, 0.006]],
                ..Default::default()
            },
        )
        .unwrap();
    for p in &probe.points {
        let row = p
            .fields
            .iter()
            .find(|f| f.name == "heat_flux_magnitude")
            .unwrap();
        let crate::FieldValue::Scalar(got) = row.value else {
            panic!("heat flux is a scalar")
        };
        assert!((got - q).abs() < 0.02 * q, "q {got} vs {q} W/m^2");
        assert_eq!(row.unit, "W/m^2");
    }
}

/// The JSON-RPC route: `sprint_mesh` is one arm of an internally tagged enum, so its fields
/// are buffered before they are deserialised and the integer keys of the face map arrive as
/// JSON strings. They must parse, and a key that is not an integer must be refused.
#[test]
fn tagged_sprint_mesh_with_face_map_deserialises_from_json() {
    let json = serde_json::json!({
        "name": "plate",
        "source": {
            "kind": "sprint_mesh",
            "payload": {
                "vertices": [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
                "indices": [[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]],
                "face_pick_ids": [1, 2, 2, 12],
                "face_id_to_entity_ref": { "1": "b1:F01", "2": "b1:F02", "12": "b1:F12" }
            }
        }
    });
    let text = serde_json::to_string(&json).unwrap();
    let req: LoadGeometryRequest = serde_json::from_str(&text).unwrap();
    let GeometrySourceSpec::SprintMesh { payload } = &req.source else {
        panic!("expected a sprint_mesh source")
    };
    assert_eq!(payload.face_id_to_entity_ref.len(), 3);
    assert_eq!(payload.face_id_to_entity_ref[&12], "b1:F12");
    assert!(payload.vertices_in_mm);
    // Also through `serde_json::Value`, the way the daemon dispatches RPC parameters.
    let again: LoadGeometryRequest = serde_json::from_value(json.clone()).unwrap();
    assert_eq!(again, req);
    // And it round-trips.
    let back: LoadGeometryRequest =
        serde_json::from_str(&serde_json::to_string(&req).unwrap()).unwrap();
    assert_eq!(back, req);

    let mut bad = json;
    bad["source"]["payload"]["face_id_to_entity_ref"] = serde_json::json!({ "one": "b1:F01" });
    let e = serde_json::from_value::<LoadGeometryRequest>(bad).unwrap_err();
    assert!(e.to_string().contains("one"), "{e}");
}
