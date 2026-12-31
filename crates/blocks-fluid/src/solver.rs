//! D3Q19 LBM fluid solver (CPU Rayon + `wgpu` Metal/Vulkan/DX12) with exact SDF Bouzidi
//! curved-wall distances, TRT (`Lambda = 3/16`), Smagorinsky LES, and ConfidenceReport checks.

use std::sync::atomic::AtomicBool;
use std::time::Instant;

use blocks_core::{
    BlocksError, ConfidenceReport, EstimatedUncertainty, PhysicsFlag, Result, check_cancelled,
    ensure_finite_f32, ensure_finite_scalar, ensure_finite_vec3,
};
use blocks_geometry::GeometrySource;
use blocks_gpu::WgpuBackend;
use blocks_grid::{BRICK_DIM, BRICK_VOL, BrickGrid, EMPTY_BRICK};
use rayon::prelude::*;

use crate::d3q19::{CX, CY, CZ, OPP, Q, W, eq_shifted};
use crate::gpu::{LbmGpuParams, LbmGpuState};
use crate::model::{DomainFace, FluidProblem, VISCOSITY_RATIO_WARN};
use crate::streaming::{FluidFrame, compute_momentum_exchange_force};

pub const NODE_SOLID: u32 = 0;
pub const NODE_FLUID: u32 = 1;
pub const NODE_VEL_INLET: u32 = 2;
pub const NODE_PRES_OUTLET: u32 = 3;

#[inline]
fn local_idx(lx: usize, ly: usize, lz: usize) -> usize {
    lx + BRICK_DIM * (ly + BRICK_DIM * lz)
}

#[derive(Clone, Debug)]
pub struct FluidResult {
    /// Physical velocity `[ux, uy, uz]` [m/s] per voxel slot (`[0; 3]` in solid).
    pub velocity_m_s: Vec<[f32; 3]>,
    /// Physical gauge pressure `p` [Pa] per voxel slot.
    pub pressure_pa: Vec<f32>,
    /// Fluid node mask (`true` if fluid).
    pub is_fluid: Vec<bool>,
    pub max_velocity_m_s: f64,
    pub max_mach: f64,
    /// Hydrodynamic force `[Fx, Fy, Fz]` [N] acting on immersed solid bodies via Momentum Exchange.
    pub drag_force_n: [f64; 3],
    pub steps_executed: usize,
    pub solve_time_ms: f64,
    /// Throughput in MLUPS (Million Lattice Updates Per Second).
    pub mlups: f64,
    /// Final shifted populations (can be passed back into `solve` for warm-starting!).
    pub populations: Vec<f32>,
    /// `true` only when the steady-state criterion was met before `max_steps`.
    pub steady: bool,
    /// `true` only when the supplied initial populations were actually used.
    pub warm_start_used: bool,
    /// `nu_eff / nu_phys`: how much more viscous than the real fluid the simulated one is.
    pub viscosity_ratio: f64,
    /// Kinematic viscosity actually simulated [m^2/s].
    pub effective_kinematic_viscosity_m2_s: f64,
    /// `U L / nu_phys` for the problem's characteristic scales, when they were supplied.
    pub physical_reynolds: Option<f64>,
    /// `U L / nu_eff`: the Reynolds number the returned flow field actually corresponds to.
    pub effective_reynolds: Option<f64>,
    pub confidence: ConfidenceReport,
}

/// Lattice speed above which a run is declared diverged (`|u| = c_s`, i.e. lattice Mach 1).
const LBM_DIVERGED_SPEED: f64 = 0.577_350_269;
/// Lattice density perturbation at/below which the kernels' `rho.max(0.1)` guard engages.
const LBM_DIVERGED_DRHO: f32 = -0.9;

/// Divergence check run at every check interval (N-3). The kernels guard their divisions with
/// `rho.max(0.1)`, which would otherwise let a blown-up run report a bounded "Mach 0" field.
pub(crate) fn ensure_lbm_stable(
    macro_lat: &[[f32; 4]],
    node_type: &[u32],
    step: usize,
) -> Result<()> {
    for (i, m) in macro_lat.iter().enumerate() {
        if node_type[i] == NODE_SOLID {
            continue;
        }
        if m.iter().any(|v| !v.is_finite()) {
            return Err(BlocksError::NonFiniteResult(format!(
                "LBM diverged by step {step}: macroscopic state of voxel {i} is {m:?}"
            )));
        }
        let speed = ((m[0] as f64).powi(2) + (m[1] as f64).powi(2) + (m[2] as f64).powi(2)).sqrt();
        if speed > LBM_DIVERGED_SPEED || m[3] <= LBM_DIVERGED_DRHO {
            return Err(BlocksError::SolverFailure(format!(
                "LBM diverged by step {step}: voxel {i} reached lattice speed {speed:.3} (limit {LBM_DIVERGED_SPEED:.3}) and density perturbation {:.3}; reduce the inlet speed or refine the grid",
                m[3]
            )));
        }
    }
    Ok(())
}

pub struct LbmSolver;

impl LbmSolver {
    /// Run D3Q19 TRT+LES LBM with SDF Bouzidi curved walls on `grid` (which should be built with
    /// `DomainMode::SolidAndFluid`).
    ///
    /// Pass `gpu = Some(&wgpu_backend)` to run 100% resident in GPU VRAM, or `None` for Rayon CPU.
    pub fn solve(
        grid: &BrickGrid,
        source: &dyn GeometrySource,
        problem: &FluidProblem,
        initial_populations: Option<&[f32]>,
        gpu: Option<&WgpuBackend>,
    ) -> Result<FluidResult> {
        Self::solve_streaming(
            grid,
            source,
            problem,
            initial_populations,
            gpu,
            None,
            &mut |_| {},
        )
    }

    /// Run D3Q19 LBM with progressive `FluidFrame` callbacks every `check_interval` steps and
    /// cooperative `AtomicBool` cancellation (for live viewport streaming & instant preemption).
    pub fn solve_streaming<F>(
        grid: &BrickGrid,
        source: &dyn GeometrySource,
        problem: &FluidProblem,
        initial_populations: Option<&[f32]>,
        gpu: Option<&WgpuBackend>,
        cancel: Option<&AtomicBool>,
        on_frame: &mut F,
    ) -> Result<FluidResult>
    where
        F: FnMut(&FluidFrame),
    {
        let t0 = Instant::now();
        problem.validate()?;
        check_cancelled(cancel, "before LBM setup")?;
        let n_bricks = grid.num_bricks();
        let n_vox = grid.total_voxel_slots();
        if n_bricks == 0 {
            return Err(BlocksError::EmptyDomain);
        }

        let scales = problem.lattice_scales(grid.voxel_size as f64);

        // Resolve periodic axes and open BCs strictly: duplicates and symmetry are errors,
        // never "last one wins"; the inlet/outlet closures work on any domain face.
        let open = problem.open_boundaries()?;
        let periodic = open.periodic;
        let vel_inlet_face: Option<(DomainFace, [f32; 3])> = open.inlet.map(|(face, v)| {
            (
                face,
                [
                    (v[0] as f64 / scales.u_scale) as f32,
                    (v[1] as f64 / scales.u_scale) as f32,
                    (v[2] as f64 / scales.u_scale) as f32,
                ],
            )
        });
        let pres_outlet_face: Option<(DomainFace, f32)> = open
            .outlet
            .map(|(face, p)| (face, (3.0 * p as f64 / scales.p_scale) as f32));
        if let Some((_, u)) = vel_inlet_face {
            let u_in =
                ((u[0] as f64).powi(2) + (u[1] as f64).powi(2) + (u[2] as f64).powi(2)).sqrt();
            if u_in.is_nan() || u_in >= 0.3 {
                return Err(BlocksError::InvalidParameter(format!(
                    "inlet lattice speed {u_in:.3} (Mach {:.2}) is outside the weakly-compressible LBM range; raise tau_plus/viscosity or coarsen the time step",
                    u_in * 3.0f64.sqrt()
                )));
            }
        }

        // Build adjacency table with periodic wrap-around on requested axes.
        let adj = build_periodic_adjacency(grid, periodic);

        // Classify fluid vs solid nodes (`phi > 0` = fluid, `phi <= 0` = solid) + open BC faces.
        let gx_max = grid.brick_dims[0] as usize * BRICK_DIM;
        let gy_max = grid.brick_dims[1] as usize * BRICK_DIM;
        let gz_max = grid.brick_dims[2] as usize * BRICK_DIM;

        let mut node_type = vec![NODE_SOLID; n_vox];
        let mut fluid_count = 0usize;
        for b in 0..n_bricks {
            let [bx, by, bz] = grid.brick_coords[b];
            let base = b * BRICK_VOL;
            for lz in 0..BRICK_DIM {
                let gz = bz as usize * BRICK_DIM + lz;
                for ly in 0..BRICK_DIM {
                    let gy = by as usize * BRICK_DIM + ly;
                    for lx in 0..BRICK_DIM {
                        let gx = bx as usize * BRICK_DIM + lx;
                        let gi = base + local_idx(lx, ly, lz);
                        if grid.phi[gi] <= 0.0 {
                            node_type[gi] = NODE_SOLID;
                            continue;
                        }
                        let mut nt = NODE_FLUID;
                        if let Some((face, _)) = vel_inlet_face
                            && on_domain_face(face, gx, gy, gz, gx_max, gy_max, gz_max)
                        {
                            nt = NODE_VEL_INLET;
                        } else if let Some((face, _)) = pres_outlet_face
                            && on_domain_face(face, gx, gy, gz, gx_max, gy_max, gz_max)
                        {
                            nt = NODE_PRES_OUTLET;
                        }
                        node_type[gi] = nt;
                        fluid_count += 1;
                    }
                }
            }
        }
        if fluid_count == 0 {
            return Err(BlocksError::EmptyDomain);
        }

        // Precompute exact SDF Bouzidi wall link fractions `q_wall in (0, 1]` on fluid->solid links.
        let mut wall_q = vec![0.0f32; (Q - 1) * n_vox];
        if problem.config.bouzidi_curved_walls {
            compute_bouzidi_wall_q(grid, source, &adj, &node_type, &mut wall_q);
        }

        let inlet_u = vel_inlet_face.map_or([0.0; 3], |(_, u)| u);
        let outlet_drho = pres_outlet_face.map_or(0.0, |(_, d)| d);

        // Initialize shifted populations: warm-start if provided, else free-stream equilibrium
        // matching `inlet_u` (eliminates stagnant start-up transient in external/duct flows!).
        let usable_init = initial_populations
            .filter(|init| init.len() == Q * n_vox && init.iter().all(|v| v.is_finite()));
        let warm_start_used = usable_init.is_some();
        let mut f_src = match usable_init {
            Some(init) => init.to_vec(),
            None => {
                let mut f = vec![0.0f32; Q * n_vox];
                if vel_inlet_face.is_some() {
                    let eq_init: [f32; Q] =
                        std::array::from_fn(|q| eq_shifted(q, outlet_drho, inlet_u));
                    for q in 0..Q {
                        let plane = &mut f[q * n_vox..(q + 1) * n_vox];
                        let val = eq_init[q];
                        for (i, dst) in plane.iter_mut().enumerate() {
                            if node_type[i] != NODE_SOLID {
                                *dst = val;
                            }
                        }
                    }
                }
                f
            }
        };

        let force_lat = [
            (problem.body_accel_m_s2[0] / scales.accel_scale) as f32,
            (problem.body_accel_m_s2[1] / scales.accel_scale) as f32,
            (problem.body_accel_m_s2[2] / scales.accel_scale) as f32,
        ];
        let periodic_mask =
            (periodic[0] as u32) | ((periodic[1] as u32) << 1) | ((periodic[2] as u32) << 2);

        let gpu_params = LbmGpuParams {
            num_bricks: n_bricks as u32,
            total_voxels: n_vox as u32,
            tau_plus: problem.config.tau_plus,
            smag_cs2: problem.config.smagorinsky_cs * problem.config.smagorinsky_cs,
            force_x: force_lat[0],
            force_y: force_lat[1],
            force_z: force_lat[2],
            inlet_ux: inlet_u[0],
            inlet_uy: inlet_u[1],
            inlet_uz: inlet_u[2],
            outlet_drho,
            periodic_mask,
            brick_nx: grid.brick_dims[0],
            brick_ny: grid.brick_dims[1],
            brick_nz: grid.brick_dims[2],
            open_faces: crate::gpu::pack_open_faces(
                vel_inlet_face.map_or(DomainFace::XMin, |(f, _)| f),
                pres_outlet_face.map_or(DomainFace::XMax, |(f, _)| f),
            ),
        };

        let max_steps = problem.config.max_steps;
        let check_every = problem.config.check_interval.max(1);
        let mut steps_done = 0usize;
        let mut prev_rms_u = 0.0f64;
        let mut converged = false;

        let (macro_lat, final_pops) = if let Some(wgpu_be) = gpu {
            let mut state =
                LbmGpuState::new(wgpu_be, grid, &adj, &node_type, &wall_q, &f_src, gpu_params)?;
            let mut latest_macro = Vec::new();
            while steps_done < max_steps {
                check_cancelled(cancel, "LBM time stepping")?;
                let batch = check_every.min(max_steps - steps_done);
                state.step_batch(batch)?;
                steps_done += batch;
                latest_macro = state.readback_macro()?;
                ensure_lbm_stable(&latest_macro, &node_type, steps_done)?;
                let rms_u = rms_velocity(&latest_macro, &node_type);
                let max_u_now = max_velocity_lat(&latest_macro, &node_type) * scales.u_scale;
                let is_steady = steps_done > check_every
                    && rms_u > 1e-12
                    && ((rms_u - prev_rms_u).abs() / rms_u) < problem.config.steady_tolerance;
                // The residual is the steady-state measure the loop stops on; the fraction is
                // of the step budget (the run ends sooner when the flow turns steady).
                blocks_core::progress::report_budgeted(
                    "lbm_time_stepping",
                    steps_done,
                    max_steps,
                    (steps_done > check_every && rms_u > 1e-12)
                        .then(|| (rms_u - prev_rms_u).abs() / rms_u),
                );
                on_frame(&FluidFrame {
                    step: steps_done,
                    max_velocity_m_s: max_u_now,
                    rms_u_lat: rms_u,
                    drag_force_n: [0.0; 3],
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
                    converged: is_steady,
                });
                if is_steady {
                    converged = true;
                    break;
                }
                prev_rms_u = rms_u;
            }
            let pops = state.readback_populations()?;
            (latest_macro, pops)
        } else {
            let mut f_dst = vec![0.0f32; Q * n_vox];
            let mut macro_buf = vec![[0.0f32; 4]; n_vox];
            while steps_done < max_steps {
                check_cancelled(cancel, "LBM time stepping")?;
                let batch = check_every.min(max_steps - steps_done);
                for _ in 0..batch {
                    cpu_lbm_step(
                        n_bricks,
                        n_vox,
                        &adj,
                        &node_type,
                        &wall_q,
                        &f_src,
                        &mut f_dst,
                        &mut macro_buf,
                        &gpu_params,
                    );
                    std::mem::swap(&mut f_src, &mut f_dst);
                }
                steps_done += batch;
                ensure_lbm_stable(&macro_buf, &node_type, steps_done)?;
                let rms_u = rms_velocity(&macro_buf, &node_type);
                let max_u_now = max_velocity_lat(&macro_buf, &node_type) * scales.u_scale;
                let is_steady = steps_done > check_every
                    && rms_u > 1e-12
                    && ((rms_u - prev_rms_u).abs() / rms_u) < problem.config.steady_tolerance;
                // The residual is the steady-state measure the loop stops on; the fraction is
                // of the step budget (the run ends sooner when the flow turns steady).
                blocks_core::progress::report_budgeted(
                    "lbm_time_stepping",
                    steps_done,
                    max_steps,
                    (steps_done > check_every && rms_u > 1e-12)
                        .then(|| (rms_u - prev_rms_u).abs() / rms_u),
                );
                on_frame(&FluidFrame {
                    step: steps_done,
                    max_velocity_m_s: max_u_now,
                    rms_u_lat: rms_u,
                    drag_force_n: [0.0; 3],
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
                    converged: is_steady,
                });
                if is_steady {
                    converged = true;
                    break;
                }
                prev_rms_u = rms_u;
            }
            (macro_buf, f_src)
        };

        // A cancel that arrives during the last batch must not be returned as a result.
        check_cancelled(cancel, "LBM time stepping")?;
        ensure_finite_f32("LBM populations", &final_pops)?;

        // Compute exact hydrodynamic force via Momentum Exchange Method over Bouzidi wall links!
        let drag_force_n = compute_momentum_exchange_force(
            grid,
            &adj,
            &node_type,
            &wall_q,
            &final_pops,
            &scales,
            problem.density_kg_m3,
        );
        for (axis, f) in drag_force_n.iter().enumerate() {
            ensure_finite_scalar(&format!("hydrodynamic force component {axis}"), *f)?;
        }

        // Convert macroscopic fields to physical SI units + check Mach number & stability!
        let mut velocity_m_s = vec![[0.0f32; 3]; n_vox];
        let mut pressure_pa = vec![0.0f32; n_vox];
        let mut is_fluid = vec![false; n_vox];
        let mut max_u_lat = 0.0f64;

        for i in 0..n_vox {
            if node_type[i] == NODE_SOLID {
                continue;
            }
            is_fluid[i] = true;
            let [ux, uy, uz, drho] = macro_lat[i];
            let u_mag = ((ux as f64).powi(2) + (uy as f64).powi(2) + (uz as f64).powi(2)).sqrt();
            max_u_lat = max_u_lat.max(u_mag);
            velocity_m_s[i] = [
                (ux as f64 * scales.u_scale) as f32,
                (uy as f64 * scales.u_scale) as f32,
                (uz as f64 * scales.u_scale) as f32,
            ];
            pressure_pa[i] = ((drho as f64 / 3.0) * scales.p_scale) as f32;
        }
        ensure_finite_vec3("fluid velocity field", &velocity_m_s)?;
        ensure_finite_f32("fluid pressure field", &pressure_pa)?;

        let max_velocity_m_s = ensure_finite_scalar("max velocity", max_u_lat * scales.u_scale)?;
        // Ma = |u_lat| / c_s = sqrt(3) * |u_lat|
        let max_mach = ensure_finite_scalar("max Mach number", max_u_lat * 3.0f64.sqrt())?;
        let elapsed_s = t0.elapsed().as_secs_f64();
        let mlups = (fluid_count as f64 * steps_done as f64) / (elapsed_s * 1e6).max(1e-9);

        let viscosity_ratio = ensure_finite_scalar("viscosity ratio", problem.viscosity_ratio())?;
        let reynolds = |nu: f64| -> Option<f64> {
            match (
                problem.characteristic_velocity_m_s,
                problem.characteristic_length_m,
            ) {
                (Some(u), Some(l)) if u.is_finite() && l.is_finite() && l > 0.0 => {
                    Some(u.abs() * l / nu)
                }
                _ => None,
            }
        };
        let physical_reynolds = reynolds(problem.physical_kinematic_viscosity_m2_s);
        let effective_reynolds = reynolds(problem.kinematic_viscosity_m2_s);

        let mut flags = Vec::new();
        if max_mach > 0.35 {
            flags.push(PhysicsFlag::error(
                "high_mach",
                format!(
                    "Peak lattice Mach number {max_mach:.3} exceeds 0.35; compressibility error dominates (escalate to a compressible / finer solver)."
                ),
            ));
        } else if max_mach > 0.25 {
            flags.push(PhysicsFlag::warning(
                "high_mach",
                format!(
                    "Peak lattice Mach number {max_mach:.3} exceeds weakly-compressible 0.25 limit."
                ),
            ));
        }
        if !converged {
            flags.push(PhysicsFlag::warning(
                "lbm_not_steady",
                format!(
                    "Stopped after {steps_done} of max_steps={max_steps} steps before meeting the steady tolerance {:.1e}; forces, pressure drop and any dependent heat transfer are still changing.",
                    problem.config.steady_tolerance
                ),
            ));
        }
        if viscosity_ratio > VISCOSITY_RATIO_WARN || viscosity_ratio < 1.0 / VISCOSITY_RATIO_WARN {
            let re_txt = match (physical_reynolds, effective_reynolds) {
                (Some(rp), Some(re)) => {
                    format!(" Reynolds number simulated: {re:.3e} instead of {rp:.3e}.")
                }
                _ => String::new(),
            };
            flags.push(PhysicsFlag::warning(
                "artificial_viscosity",
                format!(
                    "The flow was simulated with a viscosity {viscosity_ratio:.2}x the fluid's ({:.3e} instead of {:.3e} m^2/s) to keep the coarse lattice stable.{re_txt} Viscous pressure drop and drag scale with this ratio in laminar flow.",
                    problem.kinematic_viscosity_m2_s, problem.physical_kinematic_viscosity_m2_s
                ),
            ));
        }

        let confidence = ConfidenceReport::from_evidence(
            // No discretisation-error estimate is computed for LBM flow.
            EstimatedUncertainty::not_estimated(),
            grid.resolution_report(fluid_count),
            flags,
            vec![
                "compressibility".into(),
                "resolved_turbulence".into(),
                "buoyancy".into(),
            ],
        );

        Ok(FluidResult {
            velocity_m_s,
            pressure_pa,
            is_fluid,
            max_velocity_m_s,
            max_mach,
            drag_force_n,
            steps_executed: steps_done,
            solve_time_ms: elapsed_s * 1e3,
            mlups,
            populations: final_pops,
            steady: converged,
            warm_start_used,
            viscosity_ratio,
            effective_kinematic_viscosity_m2_s: problem.kinematic_viscosity_m2_s,
            physical_reynolds,
            effective_reynolds,
            confidence,
        })
    }
}

/// Axis and outward-normal sign of an open face from its `DomainFace::code()`.
#[inline]
fn open_face_axis(code: u32) -> (usize, i32) {
    (
        (code / 2).min(2) as usize,
        if code.is_multiple_of(2) { -1 } else { 1 },
    )
}

/// Sums of the shifted populations tangential to a face (`c . n == 0`) and of those leaving the
/// domain through it (`c . n_outward > 0`).
#[inline]
fn face_population_sums(f: &[f32; Q], axis: usize, outward: i32) -> (f32, f32) {
    let c = match axis {
        0 => &CX,
        1 => &CY,
        _ => &CZ,
    };
    let (mut tangential, mut leaving) = (0.0f32, 0.0f32);
    for q in 0..Q {
        let cn = c[q] * outward;
        if cn == 0 {
            tangential += f[q];
        } else if cn > 0 {
            leaving += f[q];
        }
    }
    (tangential, leaving)
}

fn on_domain_face(
    face: DomainFace,
    gx: usize,
    gy: usize,
    gz: usize,
    nx: usize,
    ny: usize,
    nz: usize,
) -> bool {
    match face {
        DomainFace::XMin => gx == 0,
        DomainFace::XMax => gx + 1 == nx,
        DomainFace::YMin => gy == 0,
        DomainFace::YMax => gy + 1 == ny,
        DomainFace::ZMin => gz == 0,
        DomainFace::ZMax => gz + 1 == nz,
    }
}

fn build_periodic_adjacency(grid: &BrickGrid, periodic: [bool; 3]) -> Vec<[u32; 27]> {
    let [nx, ny, nz] = [
        grid.brick_dims[0] as i32,
        grid.brick_dims[1] as i32,
        grid.brick_dims[2] as i32,
    ];
    grid.brick_coords
        .par_iter()
        .map(|&[bx, by, bz]| {
            let mut adj = [EMPTY_BRICK; 27];
            let mut idx = 0;
            for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let mut cx = bx as i32 + dx;
                        let mut cy = by as i32 + dy;
                        let mut cz = bz as i32 + dz;
                        if periodic[0] {
                            cx = cx.rem_euclid(nx);
                        }
                        if periodic[1] {
                            cy = cy.rem_euclid(ny);
                        }
                        if periodic[2] {
                            cz = cz.rem_euclid(nz);
                        }
                        if cx >= 0 && cx < nx && cy >= 0 && cy < ny && cz >= 0 && cz < nz {
                            adj[idx] = grid.brick_at(cx as u32, cy as u32, cz as u32);
                        }
                        idx += 1;
                    }
                }
            }
            adj
        })
        .collect()
}

#[inline]
fn neighbor_voxel_cpu(
    adj: &[[u32; 27]],
    bid: usize,
    lx: i32,
    ly: i32,
    lz: i32,
    ox: i32,
    oy: i32,
    oz: i32,
) -> Option<usize> {
    let mut nx = lx + ox;
    let mut ny = ly + oy;
    let mut nz = lz + oz;
    let mut dx = 1usize;
    let mut dy = 1usize;
    let mut dz = 1usize;
    if nx < 0 {
        dx = 0;
        nx += 8;
    } else if nx >= 8 {
        dx = 2;
        nx -= 8;
    }
    if ny < 0 {
        dy = 0;
        ny += 8;
    } else if ny >= 8 {
        dy = 2;
        ny -= 8;
    }
    if nz < 0 {
        dz = 0;
        nz += 8;
    } else if nz >= 8 {
        dz = 2;
        nz -= 8;
    }
    let nb = adj[bid][dz * 9 + dy * 3 + dx];
    if nb == EMPTY_BRICK {
        None
    } else {
        Some(nb as usize * BRICK_VOL + local_idx(nx as usize, ny as usize, nz as usize))
    }
}

/// Computes exact sub-voxel wall distance fractions `q_wall in [0.02, 1.0]` along every link
/// from a fluid voxel (`phi > 0`) into a solid voxel (`phi <= 0`) using exact SDF bisection!
fn compute_bouzidi_wall_q(
    grid: &BrickGrid,
    source: &dyn GeometrySource,
    adj: &[[u32; 27]],
    node_type: &[u32],
    wall_q: &mut [f32],
) {
    let n_vox = grid.total_voxel_slots();
    let h = grid.voxel_size;
    // Collect all fluid->solid links to batch-evaluate SDF bisection efficiently.
    let mut links: Vec<(usize, usize, [f32; 3], [f32; 3])> = Vec::new();
    for b in 0..grid.num_bricks() {
        let base = b * BRICK_VOL;
        for lz in 0..BRICK_DIM {
            for ly in 0..BRICK_DIM {
                for lx in 0..BRICK_DIM {
                    let gi = base + local_idx(lx, ly, lz);
                    if node_type[gi] == NODE_SOLID {
                        continue;
                    }
                    let p0 = grid.voxel_center(b, lx, ly, lz);
                    for q in 1..Q {
                        if let Some(nb) = neighbor_voxel_cpu(
                            adj, b, lx as i32, ly as i32, lz as i32, CX[q], CY[q], CZ[q],
                        ) && node_type[nb] == NODE_SOLID
                        {
                            let p1 = [
                                p0[0] + CX[q] as f32 * h,
                                p0[1] + CY[q] as f32 * h,
                                p0[2] + CZ[q] as f32 * h,
                            ];
                            links.push((gi, q, p0, p1));
                        }
                    }
                }
            }
        }
    }
    if links.is_empty() {
        return;
    }

    // 4-step parallel bisection on exact SDF -> wall distance accurate to ~0.03 voxels!
    let mut lo = vec![0.0f32; links.len()];
    let mut hi = vec![1.0f32; links.len()];
    let mut mid_pts = vec![[0.0f32; 3]; links.len()];
    let mut mid_phi = vec![0.0f32; links.len()];

    for _ in 0..5 {
        for (idx, &(_, _, p0, p1)) in links.iter().enumerate() {
            let t = 0.5 * (lo[idx] + hi[idx]);
            mid_pts[idx] = [
                p0[0] + t * (p1[0] - p0[0]),
                p0[1] + t * (p1[1] - p0[1]),
                p0[2] + t * (p1[2] - p0[2]),
            ];
        }
        source.eval_sdf_batch(&mid_pts, &mut mid_phi);
        for idx in 0..links.len() {
            let t = 0.5 * (lo[idx] + hi[idx]);
            if mid_phi[idx] > 0.0 {
                lo[idx] = t;
            } else {
                hi[idx] = t;
            }
        }
    }

    for (idx, &(gi, q, _, _)) in links.iter().enumerate() {
        let qw = (0.5 * (lo[idx] + hi[idx])).clamp(0.02, 1.0);
        wall_q[(q - 1) * n_vox + gi] = qw;
    }
}

#[allow(clippy::too_many_arguments)]
fn cpu_lbm_step(
    n_bricks: usize,
    n_vox: usize,
    adj: &[[u32; 27]],
    node_type: &[u32],
    wall_q: &[f32],
    f_src: &[f32],
    f_dst: &mut [f32],
    macro_out: &mut [[f32; 4]],
    params: &LbmGpuParams,
) {
    // Compute per-brick into a temporary per-brick slice or direct parallel over voxels via split_at?
    // Since SoA `f_dst` has 19 strided planes, compute per-brick outputs in parallel then write back
    // cleanly without unsafe!
    let brick_results: Vec<([f32; Q * BRICK_VOL], [[f32; 4]; BRICK_VOL])> = (0..n_bricks)
        .into_par_iter()
        .map(|bid| {
            let mut local_f_dst = [0.0f32; Q * BRICK_VOL];
            let mut local_macro = [[0.0f32; 4]; BRICK_VOL];
            let base = bid * BRICK_VOL;

            for k in 0..BRICK_VOL {
                let gi = base + k;
                let nt = node_type[gi];
                if nt == NODE_SOLID {
                    continue;
                }
                let lx = (k & 7) as i32;
                let ly = ((k >> 3) & 7) as i32;
                let lz = (k >> 6) as i32;

                let mut f = [0.0f32; Q];
                f[0] = f_src[gi];
                for q in 1..Q {
                    let opp_q = OPP[q];
                    let qw = wall_q[(opp_q - 1) * n_vox + gi];
                    if qw > 0.0 {
                        let f_self_wall = f_src[opp_q * n_vox + gi];
                        if qw < 0.5 {
                            let f_back =
                                match neighbor_voxel_cpu(adj, bid, lx, ly, lz, CX[q], CY[q], CZ[q])
                                {
                                    Some(nb) if node_type[nb] != NODE_SOLID => {
                                        f_src[opp_q * n_vox + nb]
                                    }
                                    _ => f_self_wall,
                                };
                            f[q] = 2.0 * qw * f_self_wall + (1.0 - 2.0 * qw) * f_back;
                        } else {
                            let f_self_opp = f_src[q * n_vox + gi];
                            let inv_2q = 0.5 / qw;
                            f[q] = inv_2q * f_self_wall + (1.0 - inv_2q) * f_self_opp;
                        }
                    } else if let Some(nb) =
                        neighbor_voxel_cpu(adj, bid, lx, ly, lz, -CX[q], -CY[q], -CZ[q])
                        && node_type[nb] != NODE_SOLID
                    {
                        f[q] = f_src[q * n_vox + nb];
                    } else {
                        f[q] = f_src[opp_q * n_vox + gi];
                    }
                }

                let mut drho = 0.0f32;
                let mut mx = 0.0f32;
                let mut my = 0.0f32;
                let mut mz = 0.0f32;
                for q in 0..Q {
                    let fq = f[q];
                    drho += fq;
                    mx += CX[q] as f32 * fq;
                    my += CY[q] as f32 * fq;
                    mz += CZ[q] as f32 * fq;
                }
                let mut rho = (1.0 + drho).max(0.1);
                let mut ux = (mx + 0.5 * params.force_x) / rho;
                let mut uy = (my + 0.5 * params.force_y) / rho;
                let mut uz = (mz + 0.5 * params.force_z) / rho;

                if nt == NODE_VEL_INLET {
                    ux = params.inlet_ux;
                    uy = params.inlet_uy;
                    uz = params.inlet_uz;
                    // Density from the populations tangential to the face plus those leaving
                    // through it; `u_in` is the speed along the inward normal.
                    let (axis, outward) = open_face_axis(params.open_faces & 0xFF);
                    let (sum_0, sum_leaving) = face_population_sums(&f, axis, outward);
                    let u_in = -(outward as f32) * [ux, uy, uz][axis];
                    drho = (sum_0 + 2.0 * sum_leaving + u_in) / (1.0 - u_in).max(0.1);
                    rho = (1.0 + drho).max(0.1);
                    for q in 0..Q {
                        f[q] = eq_shifted(q, drho, [ux, uy, uz]);
                    }
                } else if nt == NODE_PRES_OUTLET {
                    drho = params.outlet_drho;
                    rho = (1.0 + drho).max(0.1);
                    // Outflow speed along the outward normal from the same two sums; the
                    // tangential components keep their streamed values.
                    let (axis, outward) = open_face_axis((params.open_faces >> 8) & 0xFF);
                    let (sum_0, sum_leaving) = face_population_sums(&f, axis, outward);
                    let u_out = (sum_0 + 2.0 * sum_leaving - drho) / rho;
                    match axis {
                        0 => ux = outward as f32 * u_out,
                        1 => uy = outward as f32 * u_out,
                        _ => uz = outward as f32 * u_out,
                    }
                    for q in 0..Q {
                        f[q] = eq_shifted(q, drho, [ux, uy, uz]);
                    }
                }

                let mut feq = [0.0f32; Q];
                for q in 0..Q {
                    feq[q] = eq_shifted(q, drho, [ux, uy, uz]);
                }

                let (mut pxx, mut pyy, mut pzz) = (0.0f32, 0.0f32, 0.0f32);
                let (mut pxy, mut pxz, mut pyz) = (0.0f32, 0.0f32, 0.0f32);
                for pair in 0..9 {
                    let p = pair * 2 + 1;
                    let m = p + 1;
                    let neq_sym = (f[p] + f[m]) - (feq[p] + feq[m]);
                    let (cx, cy, cz) = (CX[p] as f32, CY[p] as f32, CZ[p] as f32);
                    pxx += neq_sym * cx * cx;
                    pyy += neq_sym * cy * cy;
                    pzz += neq_sym * cz * cz;
                    pxy += neq_sym * cx * cy;
                    pxz += neq_sym * cx * cz;
                    pyz += neq_sym * cy * cz;
                }

                let mut tau_eff = params.tau_plus;
                if params.smag_cs2 > 0.0 {
                    let pi_norm = (pxx * pxx
                        + pyy * pyy
                        + pzz * pzz
                        + 2.0 * (pxy * pxy + pxz * pxz + pyz * pyz))
                        .sqrt();
                    tau_eff = 0.5
                        * (params.tau_plus
                            + (params.tau_plus * params.tau_plus
                                + 18.0 * params.smag_cs2 * pi_norm / rho)
                                .sqrt());
                }

                let omega_p = 1.0 / tau_eff;
                let mut tau_m = 0.1875 / (tau_eff - 0.5).max(1e-4) + 0.5;
                if params.smag_cs2 > 0.0 {
                    tau_m = tau_m.min(1.0);
                }
                let omega_m = 1.0 / tau_m;
                let trace_pi = pxx + pyy + pzz;
                let bulk_corr = if params.smag_cs2 > 0.0 {
                    (omega_p - 1.0) * trace_pi * 0.5
                } else {
                    0.0
                };
                let guo_p = 1.0 - 0.5 * omega_p;
                let guo_m = 1.0 - 0.5 * omega_m;

                let uf = ux * params.force_x + uy * params.force_y + uz * params.force_z;
                local_f_dst[k] = f[0] - omega_p * (f[0] - feq[0]) - bulk_corr * (3.0 * W[0])
                    + guo_p * W[0] * (-3.0 * uf);

                for pair in 0..9 {
                    let p = pair * 2 + 1;
                    let m = p + 1;
                    let fp_neq = 0.5 * ((f[p] + f[m]) - (feq[p] + feq[m]));
                    let fm_neq = 0.5 * ((f[p] - f[m]) - (feq[p] - feq[m]));

                    let (cx, cy, cz) = (CX[p] as f32, CY[p] as f32, CZ[p] as f32);
                    let c2 = cx * cx + cy * cy + cz * cz;
                    let cu = cx * ux + cy * uy + cz * uz;
                    let cf = cx * params.force_x + cy * params.force_y + cz * params.force_z;

                    let b_iso = bulk_corr * W[p] * (3.0 * c2 - 3.0);
                    let g_sym = guo_p * W[p] * (9.0 * cu * cf - 3.0 * uf);
                    let g_anti = guo_m * W[p] * (3.0 * cf);

                    local_f_dst[p * BRICK_VOL + k] =
                        f[p] - omega_p * fp_neq - omega_m * fm_neq + b_iso + g_sym + g_anti;
                    local_f_dst[m * BRICK_VOL + k] =
                        f[m] - omega_p * fp_neq + omega_m * fm_neq + b_iso + g_sym - g_anti;
                }
                local_macro[k] = [ux, uy, uz, drho];
            }
            (local_f_dst, local_macro)
        })
        .collect();

    for (bid, (lf, lm)) in brick_results.iter().enumerate() {
        let base = bid * BRICK_VOL;
        macro_out[base..base + BRICK_VOL].copy_from_slice(lm);
        for q in 0..Q {
            let dst_off = q * n_vox + base;
            let src_off = q * BRICK_VOL;
            f_dst[dst_off..dst_off + BRICK_VOL].copy_from_slice(&lf[src_off..src_off + BRICK_VOL]);
        }
    }
}

fn max_velocity_lat(macro_lat: &[[f32; 4]], node_type: &[u32]) -> f64 {
    let mut max_sq = 0.0f64;
    for (i, m) in macro_lat.iter().enumerate() {
        if node_type[i] != NODE_SOLID {
            let sq = (m[0] as f64).powi(2) + (m[1] as f64).powi(2) + (m[2] as f64).powi(2);
            max_sq = max_sq.max(sq);
        }
    }
    max_sq.sqrt()
}

fn rms_velocity(macro_lat: &[[f32; 4]], node_type: &[u32]) -> f64 {
    let mut sum_sq = 0.0f64;
    let mut cnt = 0usize;
    for (i, m) in macro_lat.iter().enumerate() {
        if node_type[i] != NODE_SOLID {
            sum_sq += (m[0] as f64).powi(2) + (m[1] as f64).powi(2) + (m[2] as f64).powi(2);
            cnt += 1;
        }
    }
    if cnt > 0 {
        (sum_sq / cnt as f64).sqrt()
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{FluidBc, LbmConfig};
    use blocks_core::{Aabb, FeatureRegion, Material};
    use blocks_geometry::{GeometrySource, IntervalClass};
    use blocks_gpu::ComputeBackend;
    use blocks_grid::DomainMode;

    /// Circular pipe fluid channel along X: fluid (`phi > 0`) for `r < radius`, solid wall (`phi <= 0`) for `r >= radius`.
    struct CircularPipeSdf {
        radius: f32,
        length: f32,
    }

    impl GeometrySource for CircularPipeSdf {
        fn bounds(&self) -> Aabb {
            let pad = self.radius * 1.25;
            Aabb::new([0.0, -pad, -pad], [self.length, pad, pad])
        }
        fn content_hash(&self) -> u64 {
            0x0F10_0001
        }
        fn classify_aabb(&self, _aabb: Aabb, _margin: f32) -> IntervalClass {
            IntervalClass::Intersecting
        }
        fn eval_sdf_batch(&self, points: &[[f32; 3]], out_phi: &mut [f32]) {
            for (i, &p) in points.iter().enumerate() {
                let r = (p[1] * p[1] + p[2] * p[2]).sqrt();
                // phi > 0 inside pipe (fluid), phi <= 0 outside pipe (solid wall)
                out_phi[i] = self.radius - r;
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
    fn m1b_benchmark_3d_circular_hagen_poiseuille_pipe_bouzidi_and_gpu_parity() {
        // 3D circular pipe: R = 10 mm, L = 16 mm (periodic along X), water at 20 C
        // Driven by uniform pressure gradient dP/dx -> body acceleration a_x = (dP/dx) / rho
        // Exact Hagen-Poiseuille:
        //   u(r) = u_max * (1 - (r/R)^2),  u_max = (dP/dx) * R^2 / (4 * mu)
        //   u_mean = u_max / 2,            dP/dx = 8 * mu * u_mean / R^2
        let radius = 0.010f64; // 10 mm
        let dx = 0.001f64; // 1 mm voxels -> diameter = 20 voxels (curved SDF wall!)
        let length = 0.016f64; // 16 mm = 2 bricks along X
        let mat = Material::water_20c();
        let mu = mat.dynamic_viscosity_pa_s.unwrap();
        let rho = mat.density_kg_m3;

        // Pick target u_max = 0.0025 m/s (Re = 2*R*u_mean/nu = 25, laminar pipe flow)
        // Auto-select tau_plus for low Mach (target Ma = 0.08 -> tau ≈ 0.555, spins up in ~4k steps)!
        let u_max_exact = 0.0025f64;
        let dp_dx_exact = 4.0 * mu * u_max_exact / (radius * radius);
        let body_accel_x = dp_dx_exact / rho;

        let pipe = CircularPipeSdf {
            radius: radius as f32,
            length: length as f32,
        };
        let domain = Aabb::new([0.0, -0.012, -0.012], [length as f32, 0.012, 0.012]);
        let grid = BrickGrid::build(
            &pipe,
            dx as f32,
            DomainMode::SolidAndFluid {
                domain_bounds: domain,
            },
        )
        .unwrap();

        let mut cfg = LbmConfig::for_characteristic_velocity(mu / rho, dx, u_max_exact, 0.08);
        cfg.smagorinsky_cs = 0.0; // pure laminar TRT (Lambda = 3/16) for exact Poiseuille check
        cfg.max_steps = 6000;
        cfg.check_interval = 400;
        cfg.steady_tolerance = 1e-4;
        cfg.bouzidi_curved_walls = true;
        let prob = FluidProblem::new(&mat, vec![FluidBc::Periodic { axis: 0 }], cfg)
            .unwrap()
            .with_body_accel([body_accel_x, 0.0, 0.0]);

        // Run on GPU (Apple Silicon Metal via wgpu) if available, and also cross-check CPU parity!
        let gpu = WgpuBackend::new().ok();
        let res = LbmSolver::solve(&grid, &pipe, &prob, None, gpu.as_ref()).unwrap();
        assert!(
            res.max_mach < 0.15,
            "expected low Mach < 0.15, got {}",
            res.max_mach
        );

        let u_max_err = (res.max_velocity_m_s - u_max_exact).abs() / u_max_exact;

        // Compute mean velocity over fluid cross-section -> implied dP/dx error!
        let mut sum_ux = 0.0f64;
        let mut cnt = 0usize;
        for i in 0..res.velocity_m_s.len() {
            if res.is_fluid[i] {
                sum_ux += res.velocity_m_s[i][0] as f64;
                cnt += 1;
            }
        }
        let u_mean_num = sum_ux / cnt as f64;
        let u_mean_exact = 0.5 * u_max_exact;
        let mean_err = (u_mean_num - u_mean_exact).abs() / u_mean_exact;

        eprintln!(
            "M1-B Hagen-Poiseuille Pipe ({}): tau={:.4}, u_max={:.5} m/s (exact {:.5}, err {:.2}%), u_mean={:.5} (exact {:.5}, err {:.2}%), Ma={:.4}, steps={}, time={:.1} ms, {:.1} MLUPS",
            gpu.as_ref().map_or("CPU", |g| g.name()),
            prob.config.tau_plus,
            res.max_velocity_m_s,
            u_max_exact,
            u_max_err * 100.0,
            u_mean_num,
            u_mean_exact,
            mean_err * 100.0,
            res.max_mach,
            res.steps_executed,
            res.solve_time_ms,
            res.mlups
        );
        assert!(
            u_max_err < 0.05,
            "Poiseuille centerline u_max err {:.2}% > 5%",
            u_max_err * 100.0
        );
        assert!(
            mean_err < 0.05,
            "Poiseuille mean velocity / dP err {:.2}% > 5%",
            mean_err * 100.0
        );

        // Also test open VelocityInlet -> PressureOutlet in the same pipe (with LES enabled)!
        let mut cfg_open = LbmConfig::for_characteristic_velocity(mu / rho, dx, u_max_exact, 0.08);
        cfg_open.smagorinsky_cs = 0.12;
        cfg_open.max_steps = 400;
        cfg_open.check_interval = 200;
        let prob_open = FluidProblem::new(
            &mat,
            vec![
                FluidBc::VelocityInlet {
                    face: DomainFace::XMin,
                    velocity_m_s: [0.00125, 0.0, 0.0],
                },
                FluidBc::PressureOutlet {
                    face: DomainFace::XMax,
                    pressure_pa: 0.0,
                },
            ],
            cfg_open,
        )
        .unwrap();
        let res_open = LbmSolver::solve(&grid, &pipe, &prob_open, None, gpu.as_ref()).unwrap();
        assert!(res_open.max_velocity_m_s > 0.001 && res_open.max_velocity_m_s < 0.005);
        assert!(res_open.max_mach < 0.25);

        // Verify exact GPU vs CPU parity (short 40-step run with Smagorinsky LES enabled!)
        if let Some(gpu_be) = &gpu {
            let mut prob_les = prob.clone();
            prob_les.config.smagorinsky_cs = 0.12;
            prob_les.config.max_steps = 40;
            prob_les.config.check_interval = 40;
            let r_cpu = LbmSolver::solve(&grid, &pipe, &prob_les, None, None).unwrap();
            let r_gpu = LbmSolver::solve(&grid, &pipe, &prob_les, None, Some(gpu_be)).unwrap();
            let diff = (r_cpu.max_velocity_m_s - r_gpu.max_velocity_m_s).abs()
                / r_cpu.max_velocity_m_s.max(1e-12);
            eprintln!(
                "M1-B LBM LES+Bouzidi GPU vs CPU parity (40 steps): rel_diff={:.2e}",
                diff
            );
            assert!(diff < 1e-4, "LBM GPU vs CPU mismatch {diff}");
        }
    }

    #[test]
    fn m2b_benchmark_sphere_drag_re100_grid_sequenced_and_streaming() {
        // 3D external flow past a sphere of diameter D = 16 mm (R = 8 mm) at Re = 100 in water:
        // Schiller-Naumann empirical drag correlation: C_d(100) = (24/100)*(1 + 0.15*100^0.687) = 1.09
        // Uses coarse-to-fine grid sequencing (2h = 2mm -> h = 1mm, D = 16 voxels), Bouzidi SDF wall,
        // Smagorinsky LES, progressive FluidFrame streaming, and Momentum Exchange C_d on Metal GPU!
        let radius = 0.008f64;
        let diameter = 2.0 * radius;
        let mat = Material::water_20c();
        let rho = mat.density_kg_m3;
        let nu = mat.kinematic_viscosity_m2_s().unwrap();
        let re = 100.0f64;
        let u_inf = re * nu / diameter; // ≈ 0.00627 m/s
        let cd_exact = (24.0 / re) * (1.0 + 0.15 * re.powf(0.687)); // ≈ 1.09

        let sphere = blocks_geometry::SphereSdf::new([0.032, 0.0, 0.0], radius as f32);
        // Domain: 96 x 64 x 64 mm (6D long x 4D wide x 4D tall, periodic Y/Z free-stream)
        let domain = Aabb::new([0.0, -0.032, -0.032], [0.096, 0.032, 0.032]);
        let fine_h = 0.001f32; // 1 mm -> 96 x 64 x 64 = 393k voxels!

        let mut cfg = LbmConfig::for_characteristic_velocity(nu, fine_h as f64, u_inf, 0.09);
        cfg.smagorinsky_cs = 0.12;
        cfg.max_steps = 1800;
        cfg.check_interval = 450;
        cfg.steady_tolerance = 1e-4;
        cfg.bouzidi_curved_walls = true;

        let prob = FluidProblem::new(
            &mat,
            vec![
                FluidBc::VelocityInlet {
                    face: DomainFace::XMin,
                    velocity_m_s: [u_inf as f32, 0.0, 0.0],
                },
                FluidBc::PressureOutlet {
                    face: DomainFace::XMax,
                    pressure_pa: 0.0,
                },
                FluidBc::Periodic { axis: 1 },
                FluidBc::Periodic { axis: 2 },
            ],
            cfg,
        )
        .unwrap();

        let gpu = WgpuBackend::new().ok();
        let mut frames_seen = 0usize;
        let (_fine_grid, res) = crate::streaming::solve_sequenced(
            domain,
            fine_h,
            &sphere,
            &prob,
            400, // fast 2h coarse washout!
            gpu.as_ref(),
            None,
            |frame| {
                frames_seen += 1;
                eprintln!(
                    "  [stream] step={} max_u={:.5} m/s rms={:.5} elapsed={:.0} ms",
                    frame.step, frame.max_velocity_m_s, frame.rms_u_lat, frame.elapsed_ms
                );
            },
        )
        .unwrap();

        let area_ref = std::f64::consts::PI * radius * radius;

        let f_drag = res.drag_force_n[0];
        let cd_num = 2.0 * f_drag / (rho * u_inf * u_inf * area_ref);
        let cd_err = (cd_num - cd_exact).abs() / cd_exact;

        eprintln!(
            "M2-B Sphere Drag Re=100 ({}): F_x={:.4e} N, C_d={:.3} (Schiller-Naumann {:.3}, err {:.1}%), frames={}, Ma={:.4}, fine_time={:.1} ms, {:.1} MLUPS",
            gpu.as_ref().map_or("CPU", |g| g.name()),
            f_drag,
            cd_num,
            cd_exact,
            cd_err * 100.0,
            frames_seen,
            res.max_mach,
            res.solve_time_ms,
            res.mlups
        );
        assert!(frames_seen >= 2, "expected progressive streaming callbacks");
        assert!(
            cd_err < 0.25,
            "Sphere C_d={cd_num:.3} vs {cd_exact:.3} (err {:.1}%)",
            cd_err * 100.0
        );
    }
}
