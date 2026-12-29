//! D3Q19 LBM fluid solver (CPU Rayon + `wgpu` Metal/Vulkan/DX12) with exact SDF Bouzidi
//! curved-wall distances, TRT (`Lambda = 3/16`), Smagorinsky LES, and ConfidenceReport checks.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use blocks_core::{
    BlocksError, ConfidenceGrade, ConfidenceReport, EstimatedUncertainty, FlagSeverity,
    GeometryResolutionReport, PhysicsFlag, ReadyForPuzzle, Result,
};
use blocks_geometry::GeometrySource;
use blocks_gpu::WgpuBackend;
use blocks_grid::{BRICK_DIM, BRICK_VOL, BrickGrid, EMPTY_BRICK};
use rayon::prelude::*;

use crate::d3q19::{CX, CY, CZ, OPP, Q, W, eq_shifted};
use crate::gpu::{LbmGpuParams, LbmGpuState};
use crate::model::{DomainFace, FluidBc, FluidProblem};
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
    pub confidence: ConfidenceReport,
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
        let n_bricks = grid.num_bricks();
        let n_vox = grid.total_voxel_slots();
        if n_bricks == 0 {
            return Err(BlocksError::EmptyDomain);
        }

        let scales = problem.lattice_scales(grid.voxel_size as f64);

        // Parse periodic flags and open BCs
        let mut periodic = [false; 3];
        let mut vel_inlet_face: Option<(DomainFace, [f32; 3])> = None;
        let mut pres_outlet_face: Option<(DomainFace, f32)> = None;
        for bc in &problem.bcs {
            match *bc {
                FluidBc::Periodic { axis } if axis < 3 => periodic[axis as usize] = true,
                FluidBc::VelocityInlet { face, velocity_m_s } => {
                    vel_inlet_face = Some((
                        face,
                        [
                            (velocity_m_s[0] as f64 / scales.u_scale) as f32,
                            (velocity_m_s[1] as f64 / scales.u_scale) as f32,
                            (velocity_m_s[2] as f64 / scales.u_scale) as f32,
                        ],
                    ));
                }
                FluidBc::PressureOutlet { face, pressure_pa } => {
                    let drho = (3.0 * pressure_pa as f64 / scales.p_scale) as f32;
                    pres_outlet_face = Some((face, drho));
                }
                _ => {}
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
        let mut f_src = match initial_populations {
            Some(init) if init.len() == Q * n_vox => init.to_vec(),
            _ => {
                let mut f = vec![0.0f32; Q * n_vox];
                if vel_inlet_face.is_some() {
                    let eq_init: [f32; Q] = std::array::from_fn(|q| eq_shifted(q, outlet_drho, inlet_u));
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
            _pad: 0,
        };

        let max_steps = problem.config.max_steps;
        let check_every = problem.config.check_interval.max(1);
        let mut steps_done = 0usize;
        let mut prev_rms_u = 0.0f64;
        let mut converged = false;

        let (macro_lat, final_pops) = if let Some(wgpu_be) = gpu {
            let mut state = LbmGpuState::new(
                wgpu_be,
                grid,
                &adj,
                &node_type,
                &wall_q,
                &f_src,
                gpu_params,
            );
            let mut latest_macro = Vec::new();
            while steps_done < max_steps {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    break;
                }
                let batch = check_every.min(max_steps - steps_done);
                state.step_batch(batch);
                steps_done += batch;
                latest_macro = state.readback_macro()?;
                let rms_u = rms_velocity(&latest_macro, &node_type);
                let max_u_now = max_velocity_lat(&latest_macro, &node_type) * scales.u_scale;
                let is_steady = steps_done > check_every
                    && rms_u > 1e-12
                    && ((rms_u - prev_rms_u).abs() / rms_u) < problem.config.steady_tolerance;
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
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    break;
                }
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
                let rms_u = rms_velocity(&macro_buf, &node_type);
                let max_u_now = max_velocity_lat(&macro_buf, &node_type) * scales.u_scale;
                let is_steady = steps_done > check_every
                    && rms_u > 1e-12
                    && ((rms_u - prev_rms_u).abs() / rms_u) < problem.config.steady_tolerance;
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

        let max_velocity_m_s = max_u_lat * scales.u_scale;
        let max_mach = max_u_lat * 3.0f64.sqrt(); // Ma = |u_lat| / c_s = sqrt(3) * |u_lat|
        let elapsed_s = t0.elapsed().as_secs_f64();
        let mlups = (fluid_count as f64 * steps_done as f64) / (elapsed_s * 1e6).max(1e-9);

        let mut flags = Vec::new();
        if max_mach > 0.25 {
            flags.push(PhysicsFlag {
                code: "high_mach".into(),
                severity: FlagSeverity::Warning,
                message: format!(
                    "Peak lattice Mach number {max_mach:.3} exceeds weakly-compressible 0.25 limit."
                ),
            });
        }
        if !converged {
            flags.push(PhysicsFlag {
                code: "lbm_not_steady".into(),
                severity: FlagSeverity::Info,
                message: format!(
                    "Reached max_steps={max_steps} before steady tolerance {:.1e}.",
                    problem.config.steady_tolerance
                ),
            });
        }
        let grade = if max_mach <= 0.25 && converged {
            ConfidenceGrade::BallparkReliable
        } else if max_mach <= 0.35 {
            ConfidenceGrade::DirectionalOnly
        } else {
            ConfidenceGrade::LowConfidenceEscalate
        };

        let confidence = ConfidenceReport {
            overall_grade: grade,
            estimated_uncertainty: EstimatedUncertainty {
                primary_field_pct: None,
                peak_gradient_pct: None,
                method: "lbm_steady_residual".into(),
            },
            geometry_resolution: GeometryResolutionReport {
                voxel_size_m: grid.voxel_size,
                active_bricks: n_bricks,
                active_voxels: fluid_count,
                cut_voxels: grid.stats.cut_boundary_voxels,
                min_wall_voxels: None,
                underresolved_regions: Vec::new(),
            },
            physics_flags: flags,
            omitted_physics: Vec::new(),
            ready_for_puzzle: ReadyForPuzzle {
                recommended: max_mach > 0.25,
                reason: if max_mach > 0.25 {
                    "Mach > 0.25 — escalate to Puzzle OpenFOAM/Code_Saturne for compressible/high-Re verification.".into()
                } else {
                    "Incompressible LBM flow within Blocks inline envelope.".into()
                },
            },
        };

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
            confidence,
        })
    }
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
                            adj,
                            b,
                            lx as i32,
                            ly as i32,
                            lz as i32,
                            CX[q],
                            CY[q],
                            CZ[q],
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
                            let f_back = match neighbor_voxel_cpu(
                                adj, bid, lx, ly, lz, CX[q], CY[q], CZ[q],
                            ) {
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
                    let sum_0 = f[0] + f[3] + f[4] + f[5] + f[6] + f[15] + f[16] + f[17] + f[18];
                    let sum_m = f[2] + f[8] + f[10] + f[12] + f[14];
                    drho = (sum_0 + 2.0 * sum_m + ux) / (1.0 - ux).max(0.1);
                    rho = (1.0 + drho).max(0.1);
                    for q in 0..Q {
                        f[q] = eq_shifted(q, drho, [ux, uy, uz]);
                    }
                } else if nt == NODE_PRES_OUTLET {
                    drho = params.outlet_drho;
                    rho = (1.0 + drho).max(0.1);
                    let sum_0 = f[0] + f[3] + f[4] + f[5] + f[6] + f[15] + f[16] + f[17] + f[18];
                    let sum_p = f[1] + f[7] + f[9] + f[11] + f[13];
                    ux = (sum_0 + 2.0 * sum_p - drho) / rho;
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
    use crate::model::LbmConfig;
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
        assert!(res.max_mach < 0.15, "expected low Mach < 0.15, got {}", res.max_mach);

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
