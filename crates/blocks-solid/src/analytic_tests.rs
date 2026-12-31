//! Analytic checks of the recovered stress field (N-17) and of load conservation
//! (N-11 / N-12): cantilever bending stress, plate with a hole, thick cylinder under internal
//! pressure, and total reaction against applied load across resolutions.

use blocks_core::{Aabb, FeatureRegion, Material};
use blocks_geometry::{BoxSdf, GeometrySource, IntervalClass};
use blocks_grid::{BrickGrid, DomainMode};

use crate::gmg::{StructuralResult, StructuralSolver};
use crate::model::{StructuralBc, StructuralProblem};

/// Implicit body with regions tagged by the nearest of several feature distance functions
/// (within 0.75 voxel of the feature's zero level).
pub(crate) struct Body {
    pub bounds: Aabb,
    pub sdf: Box<dyn Fn([f32; 3]) -> f32 + Send + Sync>,
    pub features: Vec<Box<dyn Fn([f32; 3]) -> f32 + Send + Sync>>,
    pub regions: Vec<FeatureRegion>,
    pub hash: u64,
}

impl Body {
    pub fn new(
        bounds: Aabb,
        sdf: impl Fn([f32; 3]) -> f32 + Send + Sync + 'static,
        features: Vec<(&str, Box<dyn Fn([f32; 3]) -> f32 + Send + Sync>)>,
    ) -> Self {
        let mut regions = Vec::new();
        let mut fs = Vec::new();
        for (i, (name, f)) in features.into_iter().enumerate() {
            regions.push(FeatureRegion {
                id: (i + 1) as u16,
                name: name.into(),
                entity_ref: None,
            });
            fs.push(f);
        }
        Self {
            bounds,
            sdf: Box::new(sdf),
            features: fs,
            regions,
            hash: 0x5712_e550,
        }
    }
}

impl GeometrySource for Body {
    fn bounds(&self) -> Aabb {
        self.bounds
    }
    fn content_hash(&self) -> u64 {
        self.hash
    }
    fn classify_aabb(&self, _: Aabb, _: f32) -> IntervalClass {
        IntervalClass::Intersecting
    }
    fn eval_sdf_batch(&self, points: &[[f32; 3]], out_phi: &mut [f32]) {
        for (o, &p) in out_phi.iter_mut().zip(points) {
            *o = (self.sdf)(p);
        }
    }
    fn feature_regions(&self) -> &[FeatureRegion] {
        &self.regions
    }
    fn tag_boundary_voxels(
        &self,
        points: &[[f32; 3]],
        normals: &[[f32; 3]],
        h: f32,
        out: &mut [u16],
    ) {
        // The `FidgetSource` rule: a voxel takes the feature whose zero level is within 0.75
        // voxel and whose gradient is best aligned with the surface normal (at least 0.7).
        for ((o, &p), &n) in out.iter_mut().zip(points).zip(normals) {
            let mut best = (0.7f32, 0u16);
            for (i, f) in self.features.iter().enumerate() {
                if f(p).abs() >= 0.75 * h {
                    continue;
                }
                let e = 0.1 * h;
                let g = [
                    f([p[0] + e, p[1], p[2]]) - f([p[0] - e, p[1], p[2]]),
                    f([p[0], p[1] + e, p[2]]) - f([p[0], p[1] - e, p[2]]),
                    f([p[0], p[1], p[2] + e]) - f([p[0], p[1], p[2] - e]),
                ];
                let len = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt().max(1e-20);
                let align = ((g[0] * n[0] + g[1] * n[1] + g[2] * n[2]) / len).abs();
                if align > best.0 {
                    best = (align, (i + 1) as u16);
                }
            }
            *o = best.1;
        }
    }
}

fn solve(grid: &BrickGrid, mat: &Material, bcs: Vec<StructuralBc>, tol: f64) -> StructuralResult {
    let mut prob = StructuralProblem::linear_static(mat, bcs).unwrap();
    prob.relative_tolerance = tol;
    prob.max_iterations = 600;
    let res = StructuralSolver::solve(grid, &prob, None, None).unwrap();
    assert!(res.converged, "rel_res {}", res.relative_residual);
    res
}

fn node_pos(grid: &BrickGrid, res: &StructuralResult, n: usize) -> [f64; 3] {
    let c = res.node_grid_coords[n];
    [
        grid.origin[0] as f64 + c[0] as f64 * grid.voxel_size as f64,
        grid.origin[1] as f64 + c[1] as f64 * grid.voxel_size as f64,
        grid.origin[2] as f64 + c[2] as f64 * grid.voxel_size as f64,
    ]
}

/// End-loaded cantilever: the recovered `sigma_xx` on the top fibre must follow `M c / I`.
/// Measured away from the clamp and the loaded end (Saint-Venant), where beam theory holds.
#[test]
fn n17_cantilever_outer_fibre_bending_stress_matches_beam_theory() {
    let (l, t, f) = (0.12f64, 0.01f64, 100.0f64);
    let mat = Material::structural_steel();
    for (h, tol_pct) in [(0.0025f32, 4.0f64), (0.00125, 2.0)] {
        let bar = BoxSdf::new([0.0, 0.0, 0.0], [l as f32, t as f32, t as f32]);
        let grid = BrickGrid::build(&bar, h, DomainMode::SolidOnly).unwrap();
        let rid = |n: &str| grid.regions.iter().find(|r| r.name == n).unwrap().id;
        let res = solve(
            &grid,
            &mat,
            vec![
                StructuralBc::Fixed {
                    region_id: rid("x_min"),
                },
                StructuralBc::Force {
                    region_id: rid("x_max"),
                    force_n: [0.0, -f, 0.0],
                },
            ],
            1e-7,
        );
        // Top-fibre nodes on the mid-width line, between 25% and 75% of the span.
        let (mut worst, mut worst_raw, mut count) = (0.0f64, 0.0f64, 0usize);
        // The voxel body's own section (the grid is not aligned with the bar, so its faces sit
        // within half a voxel of the true ones); beam theory is applied to that section.
        let ext = |axis: usize| {
            let it = (0..res.node_grid_coords.len()).map(|n| node_pos(&grid, &res, n)[axis]);
            (
                it.clone().fold(f64::MAX, f64::min),
                it.fold(f64::MIN, f64::max),
            )
        };
        let ((y_bot, y_top), (z_lo, z_hi)) = (ext(1), ext(2));
        let (y_mid, z_mid) = (0.5 * (y_bot + y_top), 0.5 * (z_lo + z_hi));
        let iz = (z_hi - z_lo) * (y_top - y_bot).powi(3) / 12.0;
        let x_load = ext(0).1;
        for n in 0..res.node_grid_coords.len() {
            let p = node_pos(&grid, &res, n);
            if (p[1] - y_top).abs() > 1e-9
                || (p[2] - z_mid).abs() > 0.51 * h as f64
                || p[0] < 0.25 * l
                || p[0] > 0.75 * l
            {
                continue;
            }
            // Load is -y, so the top fibre is in tension: sigma_xx = F (L - x) (y_top - t/2) / I
            // with the discrete body's own top surface position.
            let exact = f * (x_load - p[0]) * (y_top - y_mid) / iz;
            let got = res.nodal_stress_pa[n][0] as f64;
            worst = worst.max((got - exact).abs() / exact);
            count += 1;
        }
        // The raw element-centre stress of the top layer, for comparison: it sits h/2 below
        // the surface and misses the outer fibre by h / t.
        for es in &res.element_stresses {
            let c = es.center_m;
            if (c[1] as f64) > y_top - h as f64
                && (c[0] as f64) > 0.25 * l
                && (c[0] as f64) < 0.75 * l
            {
                let exact = f * (x_load - c[0] as f64) * (y_top - y_mid) / iz;
                worst_raw = worst_raw.max((es.cauchy_pa[0] as f64 - exact).abs() / exact);
            }
        }
        eprintln!(
            "N-17 cantilever h={h}: recovered top-fibre sigma_xx worst error {:.2}% over {count} nodes (raw element-centre: {:.1}%), ZZ={:.2}%",
            worst * 100.0,
            worst_raw * 100.0,
            res.stress_recovery_error_pct
        );
        assert!(count >= 10);
        assert!(
            worst * 100.0 < tol_pct,
            "h={h}: outer-fibre stress error {:.2}% exceeds {tol_pct}%",
            worst * 100.0
        );
        assert!(
            worst < 0.5 * worst_raw,
            "recovery must beat the raw centre stress"
        );
        // The peak and the first hotspot are the same quantity.
        assert_eq!(res.hotspots[0].value_si, res.peak_von_mises_pa);
        assert_eq!(res.hotspots[0].quantity, "von_mises_pa");
    }
}

fn plate_with_hole(len: f32, width: f32, thick: f32, r: f32) -> Body {
    let (hl, hw, ht) = (0.5 * len, 0.5 * width, 0.5 * thick);
    Body::new(
        Aabb::new([-hl, -hw, -ht], [hl, hw, ht]),
        move |p| {
            let b = (p[0].abs() - hl).max(p[1].abs() - hw).max(p[2].abs() - ht);
            b.max(r - (p[0] * p[0] + p[1] * p[1]).sqrt())
        },
        vec![
            ("x_min", Box::new(move |p: [f32; 3]| p[0] + hl)),
            ("x_max", Box::new(move |p: [f32; 3]| hl - p[0])),
            (
                "hole",
                Box::new(move |p: [f32; 3]| (p[0] * p[0] + p[1] * p[1]).sqrt() - r),
            ),
        ],
    )
}

/// Plate with a central hole in tension. Finite width `d / w = 0.2`: Howland's `Kt` on the
/// gross section is 3.14.
#[test]
fn n17_plate_with_hole_stress_concentration_factor() {
    let sigma_0 = 50e6f64;
    // Howland's factor for d / w = 0.2 (a tabulated value, not pi).
    #[allow(clippy::approx_constant)]
    let kt_exact = 3.14f64;
    let mat = Material::aluminum_6061_t6();
    let mut rows = Vec::new();
    for h in [0.0015f32, 0.001] {
        let plate = plate_with_hole(0.120, 0.060, 0.006, 0.006);
        let grid = BrickGrid::build(&plate, h, DomainMode::SolidOnly).unwrap();
        let res = solve(
            &grid,
            &mat,
            vec![
                StructuralBc::Fixed { region_id: 1 },
                StructuralBc::Traction {
                    region_id: 2,
                    traction_pa: [sigma_0, 0.0, 0.0],
                },
            ],
            1e-5,
        );
        // The traction on the grid-aligned end face is assembled exactly.
        let applied = sigma_0 * 0.06 * 0.006;
        assert!((res.applied_force_n[0] - applied).abs() < 1e-3 * applied);
        // Peak recovered von Mises near the hole (the clamp has its own singular corner).
        let mut peak = 0.0f64;
        for n in 0..res.node_grid_coords.len() {
            let p = node_pos(&grid, &res, n);
            if p[0].abs() < 0.012 && p[1].abs() < 0.012 {
                peak = peak.max(res.nodal_von_mises_pa[n] as f64);
            }
        }
        let raw_peak = res
            .element_stresses
            .iter()
            .filter(|e| e.center_m[0].abs() < 0.012 && e.center_m[1].abs() < 0.012)
            .map(|e| e.von_mises_pa as f64)
            .fold(0.0, f64::max);
        let kt = peak / sigma_0;
        let err = (kt - kt_exact).abs() / kt_exact * 100.0;
        eprintln!(
            "N-17 plate with hole h={h} (R/h={:.0}): Kt={kt:.3} (exact {kt_exact}), error {err:.1}%; raw element-centre Kt={:.3}; ZZ={:.1}%",
            0.006 / h,
            raw_peak / sigma_0,
            res.stress_recovery_error_pct
        );
        rows.push((
            h,
            err,
            (raw_peak / sigma_0 - kt_exact).abs() / kt_exact * 100.0,
        ));
    }
    // Measured: 14.9% low with the hole radius 4 voxels, 6.8% low at 6 voxels. The bounds pin
    // that behaviour with a little slack, and refinement must improve the answer.
    for ((h, err, _), tol) in rows.iter().zip([18.0, 9.0]) {
        assert!(*err < tol, "h={h}: Kt error {err:.1}% exceeds {tol}%");
    }
    assert!(rows[1].1 < rows[0].1, "Kt must improve with refinement");
}

/// Thick-walled cylinder (quarter model, plane strain) under internal pressure: Lame.
#[test]
fn n17_thick_cylinder_under_internal_pressure_matches_lame() {
    let (ri, ro, len, p) = (0.020f32, 0.040f32, 0.016f32, 10e6f64);
    let mat = Material::structural_steel();
    let nu = mat.poissons_ratio.unwrap();
    let (a, b) = (ri as f64, ro as f64);
    let s_theta = p * (b * b + a * a) / (b * b - a * a);
    let s_r = -p;
    let s_z = nu * (s_theta + s_r);
    let vm_exact =
        (0.5 * ((s_theta - s_r).powi(2) + (s_r - s_z).powi(2) + (s_z - s_theta).powi(2))).sqrt();
    // Measured peak error: 3.5% low with the wall 10 voxels thick, 4.6% high at 20 (and 16.8%
    // high at 40, not run here for time): the staircased bore leaves re-entrant voxel corners
    // whose stress grows with refinement, so the error is bounded by the surface filter but
    // does not converge to zero.
    for (h, tol_pct) in [(0.002f32, 8.0f64), (0.001, 8.0)] {
        let body = Body::new(
            Aabb::new([0.0, 0.0, 0.0], [ro, ro, len]),
            move |q| {
                let r = (q[0] * q[0] + q[1] * q[1]).sqrt();
                (r - ro)
                    .max(ri - r)
                    .max(-q[0])
                    .max(-q[1])
                    .max(-q[2])
                    .max(q[2] - len)
            },
            vec![
                (
                    "bore",
                    Box::new(move |q: [f32; 3]| (q[0] * q[0] + q[1] * q[1]).sqrt() - ri),
                ),
                ("x0", Box::new(|q: [f32; 3]| q[0])),
                ("y0", Box::new(|q: [f32; 3]| q[1])),
                ("z0", Box::new(|q: [f32; 3]| q[2])),
                ("z1", Box::new(move |q: [f32; 3]| len - q[2])),
            ],
        );
        let grid = BrickGrid::build(&body, h, DomainMode::SolidOnly).unwrap();
        let res = solve(
            &grid,
            &mat,
            vec![
                StructuralBc::Pressure {
                    region_id: 1,
                    pressure_pa: p,
                },
                StructuralBc::Symmetry {
                    region_id: 2,
                    normal_axis: 0,
                },
                StructuralBc::Symmetry {
                    region_id: 3,
                    normal_axis: 1,
                },
                StructuralBc::Symmetry {
                    region_id: 4,
                    normal_axis: 2,
                },
                StructuralBc::Symmetry {
                    region_id: 5,
                    normal_axis: 2,
                },
            ],
            1e-6,
        );
        // Bore-wall nodes away from the symmetry planes: mean and worst recovered von Mises.
        let (mut sum, mut cnt, mut worst, mut peak) = (0.0f64, 0usize, 0.0f64, 0.0f64);
        for n in 0..res.node_grid_coords.len() {
            let q = node_pos(&grid, &res, n);
            let r = (q[0] * q[0] + q[1] * q[1]).sqrt();
            let ang = q[1].atan2(q[0]).to_degrees();
            if r < a + 0.75 * h as f64 && (10.0..80.0).contains(&ang) {
                let vm = res.nodal_von_mises_pa[n] as f64;
                // Compare with Lame at the node's own radius.
                let st = p * a * a / (b * b - a * a) * (1.0 + b * b / (r * r));
                let sr = p * a * a / (b * b - a * a) * (1.0 - b * b / (r * r));
                let sz = nu * (st + sr);
                let ex = (0.5 * ((st - sr).powi(2) + (sr - sz).powi(2) + (sz - st).powi(2))).sqrt();
                worst = worst.max((vm - ex).abs() / ex);
                sum += vm / ex;
                cnt += 1;
                peak = peak.max(vm);
            }
        }
        let mean_ratio = sum / cnt as f64;
        let peak_err = (peak - vm_exact).abs() / vm_exact * 100.0;
        eprintln!(
            "N-17 thick cylinder h={h} (wall {:.0} voxels): bore-wall von Mises mean ratio {mean_ratio:.3}, worst node {:.1}%, peak {:.1} MPa vs Lame {:.1} MPa ({peak_err:.1}%), overall peak {:.1} MPa, ZZ={:.1}%",
            (ro - ri) / h,
            worst * 100.0,
            peak * 1e-6,
            vm_exact * 1e-6,
            res.peak_von_mises_pa * 1e-6,
            res.stress_recovery_error_pct
        );
        assert!(cnt > 8);
        assert!(
            peak_err < tol_pct,
            "h={h}: bore-wall peak von Mises off by {peak_err:.1}%"
        );
        // The pressure resultant on the quarter bore is p * a * len in x and in y.
        let expect = p * a * len as f64;
        assert!((res.applied_force_n[0] - expect).abs() < 0.015 * expect);
        assert!(res.applied_force_n[2].abs() < 1e-6 * expect);
    }
}

/// N-20: cantilever natural frequencies against Euler-Bernoulli beam theory, with the beam
/// along `x` and along `z` (the start vectors must not favour an axis), every mode carrying
/// its own residual and verdict.
#[test]
fn n20_cantilever_frequencies_match_beam_theory_along_any_axis() {
    use crate::modal::{MODAL_RESIDUAL_TOLERANCE, ModalSolver};
    let (l, t_weak, t_strong, h) = (0.16f64, 0.008f64, 0.016f64, 0.002f32);
    let mat = Material::structural_steel();
    let (e, rho) = (mat.youngs_modulus_pa.unwrap(), mat.density_kg_m3);
    // f = (beta L)^2 / (2 pi L^2) * t * sqrt(E / (12 rho)) for a rectangular section.
    let beam = |beta_l: f64, t: f64| {
        beta_l * beta_l / (std::f64::consts::TAU * l * l) * t * (e / (12.0 * rho)).sqrt()
    };
    let exact = [beam(1.875_104, t_weak), beam(1.875_104, t_strong)];
    let mut found = Vec::new();
    for (max, clamp) in [
        ([l as f32, t_weak as f32, t_strong as f32], "x_min"),
        ([t_strong as f32, t_weak as f32, l as f32], "z_min"),
    ] {
        let bar = BoxSdf::new([0.0, 0.0, 0.0], max);
        let grid = BrickGrid::build(&bar, h, DomainMode::SolidOnly).unwrap();
        let rid = grid.regions.iter().find(|r| r.name == clamp).unwrap().id;
        let prob =
            StructuralProblem::linear_static(&mat, vec![StructuralBc::Fixed { region_id: rid }])
                .unwrap();
        let modal = ModalSolver::solve(&grid, &prob, 3, None).unwrap();
        for m in &modal.modes {
            eprintln!(
                "N-20 clamp {clamp}: mode {} f={:.1} Hz residual={:.2e} converged={}",
                m.mode_number, m.frequency_hz, m.residual, m.converged
            );
            assert!(m.converged && m.residual < MODAL_RESIDUAL_TOLERANCE);
        }
        assert!(modal.converged);
        for (k, want) in exact.iter().enumerate() {
            let got = modal.modes[k].frequency_hz;
            let err = (got - want).abs() / want * 100.0;
            eprintln!(
                "N-20 clamp {clamp}: mode {} {got:.1} Hz vs beam theory {want:.1} Hz ({err:.2}%)",
                k + 1
            );
            // Beam theory ignores shear and rotary inertia (about 1% here at L/t = 10).
            assert!(err < 3.0, "mode {} off by {err:.2}%", k + 1);
        }
        found.push([
            modal.modes[0].frequency_hz,
            modal.modes[1].frequency_hz,
            modal.modes[2].frequency_hz,
        ]);
    }
    for k in 0..3 {
        let d = (found[0][k] - found[1][k]).abs() / found[0][k];
        // Measured 1.3%: the two clamps are not held identically, because which face owns the
        // cut voxels along an edge depends on the order of the faces (one tag per voxel).
        assert!(
            d < 2e-2,
            "mode {} differs between orientations by {:.3}%",
            k + 1,
            d * 100.0
        );
    }
}

/// N-11 / N-12: the total reaction equals the applied load within 1% at every resolution, for
/// pressure, traction, a total force and self-weight, including spacings that do not divide
/// the part (where sliver cut cells appear on every face).
#[test]
fn n12_total_reaction_equals_applied_load_within_one_percent_across_resolutions() {
    let (lx, ly, lz) = (0.04f64, 0.02f64, 0.02f64);
    let mat = Material::structural_steel();
    let (p, g) = (2.0e6f64, 9.81f64);
    let area = ly * lz;
    let weight = mat.density_kg_m3 * lx * ly * lz * g;
    // (spacing, divides the part exactly)
    for (h, aligned) in [
        (0.004f32, true),
        (0.002, true),
        (0.001, true),
        (0.0023, false),
        (0.0017, false),
        (0.0013, false),
    ] {
        let bar = BoxSdf::new([0.0, 0.0, 0.0], [lx as f32, ly as f32, lz as f32]);
        let grid = BrickGrid::build(&bar, h, DomainMode::SolidOnly).unwrap();
        let rid = |n: &str| grid.regions.iter().find(|r| r.name == n).unwrap().id;
        let fixed = StructuralBc::Fixed {
            region_id: rid("x_min"),
        };
        let grid_volume: f64 = grid
            .vol_frac
            .iter()
            .filter(|v| v.is_finite() && **v > 0.0)
            .map(|&v| v as f64)
            .sum::<f64>()
            * (h as f64).powi(3);
        let grid_weight = mat.density_kg_m3 * grid_volume * g;
        eprintln!(
            "N-12 h={h}: grid volume is {:+.2}% from the CAD volume",
            (grid_weight / weight - 1.0) * 100.0
        );
        let cases: Vec<(&str, StructuralBc, [f64; 3], bool)> = vec![
            (
                "pressure",
                StructuralBc::Pressure {
                    region_id: rid("x_max"),
                    pressure_pa: p,
                },
                [-p * area, 0.0, 0.0],
                // The loaded face is the voxel body's own end face: it matches the CAD area
                // only when the spacing divides the section (half-voxel surface location).
                aligned,
            ),
            (
                "traction",
                StructuralBc::Traction {
                    region_id: rid("x_max"),
                    traction_pa: [0.3 * p, -p, 0.5 * p],
                },
                [0.3 * p * area, -p * area, 0.5 * p * area],
                aligned,
            ),
            (
                "force",
                StructuralBc::Force {
                    region_id: rid("x_max"),
                    force_n: [120.0, -340.0, 75.0],
                },
                [120.0, -340.0, 75.0],
                true,
            ),
            (
                "gravity",
                StructuralBc::Gravity {
                    accel_m_s2: [0.0, -g, 0.0],
                },
                // Sliver cut cells hand their volume to a neighbour, so the weight is that of
                // the whole grid volume (the volume the reported mass uses) at any spacing.
                [0.0, -grid_weight, 0.0],
                true,
            ),
        ];
        for (name, load, expect, check_cad) in cases {
            let res = solve(&grid, &mat, vec![fixed.clone(), load], 1e-6);
            let applied = res.applied_force_n;
            let reaction = res
                .reaction_force_n
                .expect("the GMG solver reports a reaction");
            let scale = expect.iter().map(|v| v.abs()).fold(0.0, f64::max);
            let mut worst_balance = 0.0f64;
            let mut worst_cad = 0.0f64;
            for a in 0..3 {
                worst_balance = worst_balance.max((reaction[a] + applied[a]).abs() / scale);
                worst_cad = worst_cad.max((applied[a] - expect[a]).abs() / scale);
            }
            eprintln!(
                "N-12 h={h} {name}: applied {applied:?} N, reaction {reaction:?} N, imbalance {:.4}%, applied vs CAD {:.3}%",
                worst_balance * 100.0,
                worst_cad * 100.0
            );
            assert!(
                worst_balance < 0.01,
                "h={h} {name}: reaction does not balance the applied load ({:.3}%)",
                worst_balance * 100.0
            );
            if check_cad {
                assert!(
                    worst_cad < 0.01,
                    "h={h} {name}: applied load is {:.3}% from the analytic total",
                    worst_cad * 100.0
                );
            }
        }
    }
}
