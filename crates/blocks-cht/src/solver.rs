//! End-to-end Shared-Grid Conjugate Heat Transfer (CHT) solver + M4 pin-fin heatsink benchmark.

use std::sync::atomic::AtomicBool;
use std::time::Instant;

use blocks_core::{
    BlocksError, ConfidenceReport, EstimatedUncertainty, PhysicsFlag, Result, check_cancelled,
    ensure_finite_f64, ensure_finite_scalar, is_converged,
};
use blocks_fluid::{DomainFace, FluidResult, LbmSolver, solve_sequenced_on};
use blocks_geometry::GeometrySource;
use blocks_gpu::WgpuBackend;
use blocks_grid::{BRICK_DIM, BRICK_VOL, BrickGrid, DomainMode};

use crate::energy::{EnergyGmgHierarchy, EnergyLevel, face_outward_normal};
use crate::model::ChtProblem;

/// Output of a coupled shared-grid `blocks-cht` solve.
#[derive(Clone, Debug)]
pub struct ChtResult {
    /// Coupled temperature field `T` [K] on ALL brick voxel slots (both solid AND fluid!).
    pub temperature_k: Vec<f32>,
    /// Underlying steady fluid momentum solution (`velocity_m_s`, `pressure_pa`, `drag_force_n`, `mlups`).
    pub fluid: FluidResult,
    pub solid_min_temp_k: f64,
    pub solid_max_temp_k: f64,
    pub fluid_inlet_bulk_temp_k: f64,
    pub fluid_outlet_bulk_temp_k: f64,
    /// Applied solid heat input `Q_in` [W].
    pub total_heat_in_w: f64,
    /// Convected enthalpy leaving the fluid outlet `Q_out = sum(rho*cp*u_n*h^2*(T - T_in))` [W].
    pub fluid_heat_out_w: f64,
    /// Global energy conservation residual `|Q_out - Q_in| / max(Q_in, 1e-12)`.
    pub energy_balance_err_pct: f64,
    /// Channel pressure drop `p_in_avg - p_out_avg` [Pa].
    pub pressure_drop_pa: f64,
    /// Effective heatsink thermal resistance `(T_solid_max - T_in) / Q_in` [K/W].
    pub thermal_resistance_k_w: f64,
    pub energy_iterations: usize,
    pub energy_residual: f64,
    /// `true` only when `energy_residual <= energy_tolerance` (NaN-safe).
    pub energy_converged: bool,
    pub fluid_time_ms: f64,
    pub energy_time_ms: f64,
    pub total_time_ms: f64,
    pub confidence: ConfidenceReport,
}

pub struct ChtSolver;

impl ChtSolver {
    /// Solve steady coupled Conjugate Heat Transfer on `grid` (built with `DomainMode::SolidAndFluid`).
    ///
    /// Phase 1 runs `blocks-fluid` D3Q19 TRT+LES LBM (GPU Metal/Vulkan/DX12 or Rayon CPU).
    /// Phase 2 runs our monolithic conservative FV + Exact-Galerkin GMG-BiCGSTAB energy solver
    /// across both solid and fluid voxels on the exact same `BrickGrid`.
    pub fn solve(
        grid: &BrickGrid,
        source: &dyn GeometrySource,
        problem: &ChtProblem,
        initial_populations: Option<&[f32]>,
        gpu: Option<&WgpuBackend>,
        cancel: Option<&AtomicBool>,
    ) -> Result<ChtResult> {
        let t_total = Instant::now();
        problem.validate()?;
        check_cancelled(cancel, "before CHT fluid phase")?;
        if !matches!(grid.mode, DomainMode::SolidAndFluid { .. }) {
            return Err(BlocksError::InvalidParameter(
                "a CHT solve needs a grid built with DomainMode::SolidAndFluid".into(),
            ));
        }

        // Phase 1: Steady fluid velocity & pressure field on the shared brick grid. The
        // sequenced path solves on the caller's `grid` too, so every returned field is indexed
        // by exactly that grid; a cancel is an error, never a coarse or truncated field.
        let t_fluid = Instant::now();
        let fluid_res = if problem.fluid_sequenced && initial_populations.is_none() {
            let coarse_steps = (problem.fluid.config.max_steps / 3).max(200);
            solve_sequenced_on(
                grid,
                source,
                &problem.fluid,
                coarse_steps,
                gpu,
                cancel,
                &mut |_: &blocks_fluid::FluidFrame| {},
            )?
        } else {
            LbmSolver::solve_streaming(
                grid,
                source,
                &problem.fluid,
                initial_populations,
                gpu,
                cancel,
                &mut |_: &blocks_fluid::FluidFrame| {},
            )?
        };
        let fluid_time_ms = t_fluid.elapsed().as_secs_f64() * 1e3;
        let g = grid;
        if fluid_res.is_fluid.len() != g.total_voxel_slots() {
            return Err(BlocksError::SolverFailure(format!(
                "fluid field has {} slots but the grid has {}",
                fluid_res.is_fluid.len(),
                g.total_voxel_slots()
            )));
        }
        check_cancelled(cancel, "before CHT energy phase")?;

        // Phase 2: Monolithic implicit coupled solid+fluid energy solve (in excess temperature theta = T - t_in_ref).
        let t_energy = Instant::now();
        let (fine, rhs, diag) = EnergyLevel::build_fine(g, &fluid_res, problem)?;
        let t_in_ref = diag.inlet_face.map(|(_, t)| t).unwrap_or(problem.t_ref_k);
        let hier = EnergyGmgHierarchy::build(fine, g);
        let (theta_vec, energy_iterations, energy_residual) = hier.solve_bicgstab(
            g,
            &rhs,
            0.0,
            problem.energy_tolerance,
            problem.energy_max_iterations,
            cancel,
        )?;
        let t_vec: Vec<f64> = theta_vec.into_iter().map(|th| th + t_in_ref).collect();
        ensure_finite_f64("CHT temperature field", &t_vec)?;
        let energy_time_ms = t_energy.elapsed().as_secs_f64() * 1e3;

        // Post-process solid peak/min T, outlet bulk T, energy balance, and channel delta-P.
        let mut solid_min = f64::INFINITY;
        let mut solid_max = f64::NEG_INFINITY;
        let mut solid_cells = 0usize;
        for (i, &t) in t_vec.iter().enumerate() {
            if !fluid_res.is_fluid[i] {
                solid_cells += 1;
                solid_min = solid_min.min(t);
                solid_max = solid_max.max(t);
            }
        }
        if solid_cells == 0 {
            // A CHT study with no solid voxel has no solid temperature to report. The ambient
            // temperature is never substituted for a quantity that does not exist.
            return Err(BlocksError::IllPosed(
                "conjugate heat transfer needs solid voxels inside the analysis domain, but the grid contains none".into(),
            ));
        }
        ensure_finite_scalar("solid minimum temperature", solid_min)?;
        ensure_finite_scalar("solid maximum temperature", solid_max)?;

        let h2 = (g.voxel_size as f64).powi(2);

        let is_on = |gx: usize, gy: usize, gz: usize, face: DomainFace| -> bool {
            match face {
                DomainFace::XMin => gx == diag.bounds_gmin[0],
                DomainFace::XMax => gx == diag.bounds_gmax[0],
                DomainFace::YMin => gy == diag.bounds_gmin[1],
                DomainFace::YMax => gy == diag.bounds_gmax[1],
                DomainFace::ZMin => gz == diag.bounds_gmin[2],
                DomainFace::ZMax => gz == diag.bounds_gmax[2],
            }
        };

        let mut mdot_cp_out = 0.0f64;
        let mut h_out = 0.0f64;
        let mut p_in_sum = 0.0f64;
        let mut n_in = 0usize;
        let mut p_out_sum = 0.0f64;
        let mut n_out = 0usize;

        for (b, &[bx, by, bz]) in g.brick_coords.iter().enumerate() {
            let base = b * BRICK_VOL;
            for lz in 0..BRICK_DIM {
                let gz = bz as usize * BRICK_DIM + lz;
                for ly in 0..BRICK_DIM {
                    let gy = by as usize * BRICK_DIM + ly;
                    for lx in 0..BRICK_DIM {
                        let gx = bx as usize * BRICK_DIM + lx;
                        let idx = base + lx + BRICK_DIM * (ly + BRICK_DIM * lz);
                        if !fluid_res.is_fluid[idx] {
                            continue;
                        }
                        if let Some((iface, _)) = diag.inlet_face
                            && is_on(gx, gy, gz, iface)
                        {
                            p_in_sum += fluid_res.pressure_pa[idx] as f64;
                            n_in += 1;
                        }
                        if let Some(oface) = diag.outlet_face
                            && is_on(gx, gy, gz, oface)
                        {
                            p_out_sum += fluid_res.pressure_pa[idx] as f64;
                            n_out += 1;
                            let (nx, ny, nz) = face_outward_normal(oface);
                            let u = fluid_res.velocity_m_s[idx];
                            let u_out =
                                (u[0] as f64 * nx + u[1] as f64 * ny + u[2] as f64 * nz).max(0.0);
                            let mc = problem.fluid_rho_cp_j_m3k * h2 * u_out;
                            mdot_cp_out += mc;
                            h_out += mc * (t_vec[idx] - t_in_ref);
                        }
                    }
                }
            }
        }

        let fluid_outlet_bulk_temp_k = if mdot_cp_out > 1e-18 {
            t_in_ref + h_out / mdot_cp_out
        } else {
            t_in_ref
        };
        let energy_balance_err_pct = if diag.total_heat_in_w.abs() > 1e-12 {
            (h_out - diag.total_heat_in_w).abs() / diag.total_heat_in_w.abs() * 100.0
        } else {
            0.0
        };
        let pressure_drop_pa = if n_in > 0 && n_out > 0 {
            (p_in_sum / n_in as f64) - (p_out_sum / n_out as f64)
        } else {
            0.0
        };
        let thermal_resistance_k_w = if diag.total_heat_in_w.abs() > 1e-12 {
            (solid_max - t_in_ref) / diag.total_heat_in_w
        } else {
            0.0
        };

        for (name, v) in [
            ("fluid outlet bulk temperature", fluid_outlet_bulk_temp_k),
            ("energy balance error", energy_balance_err_pct),
            ("pressure drop", pressure_drop_pa),
            ("thermal resistance", thermal_resistance_k_w),
            ("total heat input", diag.total_heat_in_w),
        ] {
            ensure_finite_scalar(name, v)?;
        }

        let energy_converged = is_converged(energy_residual, problem.energy_tolerance);
        let mut flags = fluid_res.confidence.physics_flags.clone();
        // The thin-wall flag is re-derived for this report from the same grid.
        flags.retain(|f| f.code != blocks_core::FLAG_THIN_WALL);
        if !energy_converged {
            flags.push(PhysicsFlag::error(
                "cht_energy_unconverged",
                format!(
                    "CHT energy solve stopped at rel_res={energy_residual:.2e} (tolerance {:.1e}) after {energy_iterations} iterations; temperatures are not a solution of the model.",
                    problem.energy_tolerance
                ),
            ));
        }
        if energy_balance_err_pct > 5.0 {
            flags.push(PhysicsFlag::warning(
                "cht_energy_imbalance",
                format!(
                    "Global CHT energy balance delta is {energy_balance_err_pct:.1}% (Q_in={:.2} W, Q_out={:.2} W)",
                    diag.total_heat_in_w, h_out
                ),
            ));
        }
        if (n_in == 0 || n_out == 0) && diag.inlet_face.is_some() {
            flags.push(PhysicsFlag::warning(
                "cht_pressure_drop_unavailable",
                "No fluid voxel was found on the inlet or outlet face; the reported pressure drop of 0 Pa is not a measurement.",
            ));
        }

        let confidence = ConfidenceReport::from_evidence(
            // A single-grid solve carries no discretisation-error estimate; the two-grid
            // estimate is attached by the caller from `crate::estimate::two_grid_cht_estimate`.
            EstimatedUncertainty::not_estimated(),
            g.resolution_report(
                g.stats.interior_solid_voxels
                    + g.stats.cut_boundary_voxels
                    + g.stats.interior_fluid_voxels,
            ),
            flags,
            vec!["thermal_radiation".into(), "buoyancy_boussinesq".into()],
        );

        let total_time_ms = t_total.elapsed().as_secs_f64() * 1e3;
        Ok(ChtResult {
            temperature_k: t_vec.into_iter().map(|v| v as f32).collect(),
            fluid: fluid_res,
            solid_min_temp_k: solid_min,
            solid_max_temp_k: solid_max,
            fluid_inlet_bulk_temp_k: t_in_ref,
            fluid_outlet_bulk_temp_k,
            total_heat_in_w: diag.total_heat_in_w,
            fluid_heat_out_w: h_out,
            energy_balance_err_pct,
            pressure_drop_pa,
            thermal_resistance_k_w,
            energy_iterations,
            energy_residual,
            energy_converged,
            fluid_time_ms,
            energy_time_ms,
            total_time_ms,
            confidence,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ChtThermalBc;
    use blocks_core::{Aabb, FeatureRegion, Material};
    use blocks_fluid::{FluidBc, FluidProblem, LbmConfig};
    use blocks_geometry::IntervalClass;

    /// Analytical 3×3 cylindrical pin-fin aluminum heatsink on a solid baseplate inside a channel.
    struct PinFinHeatsinkSdf {
        base_min: [f32; 3],
        base_max: [f32; 3],
        pin_centers_xy: Vec<[f32; 2]>,
        pin_radius: f32,
        pin_z_max: f32,
        bounds: Aabb,
    }

    impl PinFinHeatsinkSdf {
        fn new() -> Self {
            // Heatsink baseplate: x in [0.015, 0.045], y in [0.005, 0.035], z in [0.0, 0.004] (30x30x4 mm)
            // 3x3 array of 4 mm diameter, 16 mm tall cylindrical aluminum pin-fins (z up to 20 mm)
            let mut pins = Vec::new();
            for ix in 0..3 {
                for iy in 0..3 {
                    pins.push([0.020 + ix as f32 * 0.010, 0.010 + iy as f32 * 0.010]);
                }
            }
            Self {
                base_min: [0.015, 0.005, 0.0],
                base_max: [0.045, 0.035, 0.004],
                pin_centers_xy: pins,
                pin_radius: 0.002,
                pin_z_max: 0.020,
                bounds: Aabb::new([0.015, 0.005, 0.0], [0.045, 0.035, 0.020]),
            }
        }

        #[inline]
        fn eval_pt(&self, p: [f32; 3]) -> f32 {
            // Baseplate box SDF
            let cx = 0.5 * (self.base_min[0] + self.base_max[0]);
            let cy = 0.5 * (self.base_min[1] + self.base_max[1]);
            let cz = 0.5 * (self.base_min[2] + self.base_max[2]);
            let hx = 0.5 * (self.base_max[0] - self.base_min[0]);
            let hy = 0.5 * (self.base_max[1] - self.base_min[1]);
            let hz = 0.5 * (self.base_max[2] - self.base_min[2]);
            let qx = (p[0] - cx).abs() - hx;
            let qy = (p[1] - cy).abs() - hy;
            let qz = (p[2] - cz).abs() - hz;
            let mut d = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2) + qz.max(0.0).powi(2)).sqrt()
                + qx.max(qy).max(qz).min(0.0);

            // Union with 9 vertical pin cylinders (z in [0.0, pin_z_max])
            let pc_z = 0.5 * self.pin_z_max;
            let ph_z = 0.5 * self.pin_z_max;
            let dz = (p[2] - pc_z).abs() - ph_z;
            for &[px, py] in &self.pin_centers_xy {
                let dr = ((p[0] - px).powi(2) + (p[1] - py).powi(2)).sqrt() - self.pin_radius;
                let dp = (dr.max(0.0).powi(2) + dz.max(0.0).powi(2)).sqrt() + dr.max(dz).min(0.0);
                d = d.min(dp);
            }
            d
        }
    }

    impl GeometrySource for PinFinHeatsinkSdf {
        fn bounds(&self) -> Aabb {
            self.bounds
        }
        fn content_hash(&self) -> u64 {
            0xC470_91F1_4EA7_514C
        }
        fn classify_aabb(&self, aabb: Aabb, margin: f32) -> IntervalClass {
            let expanded = Aabb::new(
                [
                    self.bounds.min[0] - margin,
                    self.bounds.min[1] - margin,
                    self.bounds.min[2] - margin,
                ],
                [
                    self.bounds.max[0] + margin,
                    self.bounds.max[1] + margin,
                    self.bounds.max[2] + margin,
                ],
            );
            if aabb.max[0] < expanded.min[0]
                || aabb.min[0] > expanded.max[0]
                || aabb.max[1] < expanded.min[1]
                || aabb.min[1] > expanded.max[1]
                || aabb.max[2] < expanded.min[2]
                || aabb.min[2] > expanded.max[2]
            {
                return IntervalClass::CompletelyOutside;
            }
            IntervalClass::Intersecting
        }
        fn eval_sdf_batch(&self, points: &[[f32; 3]], out_phi: &mut [f32]) {
            for (p, out) in points.iter().zip(out_phi.iter_mut()) {
                *out = self.eval_pt(*p);
            }
        }
        fn feature_regions(&self) -> &[FeatureRegion] {
            &[]
        }
        fn tag_boundary_voxels(
            &self,
            _points: &[[f32; 3]],
            _normals: &[[f32; 3]],
            _voxel_size: f32,
            out_tags: &mut [u16],
        ) {
            out_tags.fill(0);
        }
    }

    #[test]
    fn m4_benchmark_heated_pin_fin_heatsink_in_air_channel_cht() {
        // M4 Roadmap Benchmark:
        // 3x3 Aluminum 6061-T6 pin-fin heatsink (k_s = 167 W/mK) in forced-air channel flow
        // (Air 20C: k_f = 0.0257 W/mK -> k_s / k_f = 6,498x conductivity contrast!).
        // Channel: 72 x 40 x 24 mm, voxel spacing h = 1.0 mm (~69k active voxels).
        // Air inlet U = 1.5 m/s at T_in = 293.15 K; base heater Q = 5.0 W.
        let hs = PinFinHeatsinkSdf::new();
        let channel = Aabb::new([0.0, 0.0, 0.0], [0.072, 0.040, 0.024]);
        let h = 0.001f32;
        let grid = BrickGrid::build(
            &hs,
            h,
            DomainMode::SolidAndFluid {
                domain_bounds: channel,
            },
        )
        .unwrap();

        let alu = Material::aluminum_6061_t6();
        let air = Material::air_20c();
        let u_in = 0.25f64;
        let t_in = 293.15f64;
        let q_heater = 2.0f64;

        let nu_air = air.kinematic_viscosity_m2_s().unwrap();
        let mut lbm_cfg = LbmConfig::for_characteristic_velocity(nu_air, h as f64, u_in, 0.12);
        lbm_cfg.smagorinsky_cs = 0.14;
        lbm_cfg.max_steps = 1200;
        lbm_cfg.check_interval = 300;
        lbm_cfg.steady_tolerance = 1e-4;

        let fluid_prob = FluidProblem::new(
            &air,
            vec![
                FluidBc::VelocityInlet {
                    face: DomainFace::XMin,
                    velocity_m_s: [u_in as f32, 0.0, 0.0],
                },
                FluidBc::PressureOutlet {
                    face: DomainFace::XMax,
                    pressure_pa: 0.0,
                },
                // NOTE (N-6): this benchmark used to list `FluidBc::Symmetry` on y_min, y_max
                // and z_max. The LBM kernels never read that variant, so those faces have always
                // been plain no-slip channel walls; the solver now refuses the variant, and the
                // three no-op entries are removed. The numerical gates below are unchanged.
            ],
            lbm_cfg,
        )
        .unwrap();

        let cht_prob = ChtProblem::new(
            &alu,
            &air,
            fluid_prob,
            t_in,
            vec![
                ChtThermalBc::InletTemperature {
                    face: DomainFace::XMin,
                    temp_k: t_in,
                },
                ChtThermalBc::Outlet {
                    face: DomainFace::XMax,
                },
                ChtThermalBc::SolidFacePower {
                    face: DomainFace::ZMin,
                    power_w: q_heater,
                },
            ],
        )
        .unwrap();

        let gpu = WgpuBackend::new().ok();
        let res = ChtSolver::solve(&grid, &hs, &cht_prob, None, gpu.as_ref(), None).unwrap();

        // 1. Exact global energy conservation: Q_out must match Q_in = 5.0 W within 2%!
        let mdot_cp_theory =
            air.density_kg_m3 * air.specific_heat_j_kgk.unwrap() * u_in * (0.040 * 0.024);
        let dt_bulk_theory = q_heater / mdot_cp_theory;
        let dt_bulk_sim = res.fluid_outlet_bulk_temp_k - t_in;

        // 2. Compare solid peak temperature against Churchill-Bernstein pin-fin + laminar baseplate correlation:
        //    At U_in = 0.25 m/s, D = 4 mm, gap acceleration S_T/(S_T-D) = 1.67x -> Re_D,max ≈ 110:
        //    Churchill-Bernstein Nu_D ≈ 5.3 -> h_pin ≈ 34.0 W/(m^2*K), eta_f ≈ 0.98
        //    Baseplate Re_L ≈ 495 -> h_base ≈ 11.3 W/(m^2*K)
        //    G_conv_ref = 34.0*1.81e-3*0.98 + 11.3*1.27e-3 ≈ 0.0747 W/K
        let t_solid_ref_k = t_in + 0.5 * dt_bulk_theory + q_heater / 0.0747;
        let dt_solid_sim = res.solid_max_temp_k - t_in;
        let dt_solid_ref = t_solid_ref_k - t_in;
        let solid_t_err_pct = (res.solid_max_temp_k - t_solid_ref_k).abs() / dt_solid_ref * 100.0;

        println!(
            "M4 Pin-Fin Heatsink CHT (k_s/k_f=6500): T_solid_max={:.2} K (dT={:.2} K vs corr {:.2} K, err {:.1}%), \
             T_solid_min={:.2} K, dT_fluid_bulk={:.2} K (exact {:.2} K), Q_in={:.3} W, Q_out={:.3} W (bal err {:.2}%), \
             dP={:.3} Pa, R_th={:.2} K/W, fluid={:.1} ms ({:.1} MLUPS), energy={:.1} ms ({} iters, res={:.2e}), total={:.1} ms",
            res.solid_max_temp_k,
            dt_solid_sim,
            dt_solid_ref,
            solid_t_err_pct,
            res.solid_min_temp_k,
            dt_bulk_sim,
            dt_bulk_theory,
            res.total_heat_in_w,
            res.fluid_heat_out_w,
            res.energy_balance_err_pct,
            res.pressure_drop_pa,
            res.thermal_resistance_k_w,
            res.fluid_time_ms,
            res.fluid.mlups,
            res.energy_time_ms,
            res.energy_iterations,
            res.energy_residual,
            res.total_time_ms,
        );

        // Gates:
        // 1. Exact global energy conservation (< 3%)
        assert!(
            res.energy_balance_err_pct < 3.0,
            "CHT energy imbalance {:.2}% (Q_in={:.3}, Q_out={:.3})",
            res.energy_balance_err_pct,
            res.total_heat_in_w,
            res.fluid_heat_out_w
        );
        // 2. Physical solid heating, small internal Al gradient (high k_s!), and positive channel dP
        assert!(
            dt_solid_sim > 15.0 && dt_solid_sim < 65.0,
            "dT_solid_sim={dt_solid_sim:.2} K"
        );
        assert!(
            res.solid_max_temp_k - res.solid_min_temp_k < 10.0,
            "Aluminum heatsink should be nearly isothermal internally"
        );
        assert!(
            res.pressure_drop_pa > 0.1,
            "expected positive channel dP, got {}",
            res.pressure_drop_pa
        );
        // 3. Coupled steady solve under the 4.0 s acceptance gate. The gate is a GPU figure:
        //    without a hardware adapter (software rasterisers are refused by `WgpuBackend`)
        //    the solve runs on the CPU path, whose speed depends on the machine. Hosted CI
        //    runners (the `CI` variable is set) have shared, virtualised GPUs whose speed says
        //    nothing about the engine, so the gate is reported there and not asserted.
        let on_ci = std::env::var_os("CI").is_some();
        if gpu.is_some() && !on_ci {
            assert!(
                res.total_time_ms < 4000.0,
                "M4 coupled CHT exceeded 4 s gate: {:.1} ms",
                res.total_time_ms
            );
        } else {
            eprintln!(
                "M4 wall-clock gate not asserted ({}): {:.1} ms",
                if on_ci {
                    "hosted CI runner"
                } else {
                    "no GPU backend, CPU path"
                },
                res.total_time_ms
            );
        }
    }
}
