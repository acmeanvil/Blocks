//! M2-B: Coarse-to-fine grid sequencing (`2h -> h`), Momentum-Exchange hydrodynamic drag/lift,
//! and progressive live-streaming callbacks with cooperative cancellation.

use std::sync::atomic::AtomicBool;

use blocks_core::{Aabb, BlocksError, Result, check_cancelled};
use blocks_geometry::GeometrySource;
use blocks_gpu::WgpuBackend;
use blocks_grid::{BRICK_DIM, BRICK_VOL, BrickGrid, DomainMode};

use crate::d3q19::{CX, CY, CZ, OPP, Q, W, eq_shifted};
use crate::model::{FluidProblem, LatticeScales};
use crate::solver::{FluidResult, LbmSolver};

/// Progressive convergence frame streamed during an LBM solve (every `check_interval` steps)
/// so Sprint/Clay viewports can show live converging flow and cancel immediately on a CAD edit.
#[derive(Clone, Debug)]
pub struct FluidFrame {
    pub step: usize,
    pub max_velocity_m_s: f64,
    pub rms_u_lat: f64,
    pub drag_force_n: [f64; 3],
    pub elapsed_ms: f64,
    pub converged: bool,
}

/// Exact LBM Momentum-Exchange Method (MEM) hydrodynamic force `[Fx, Fy, Fz]` [N] acting on
/// immersed solid bodies over all fluid->solid Bouzidi wall links.
///
/// Using post-collision `populations = f*`, for every fluid voxel `i` with a wall link along `q`
/// (`wall_q[(q-1)*n_vox + i] > 0`), the population striking the wall is `f*_q(i)` and the
/// bounced-back population returning along `opp(q)` is `f_bounced` (exact Bouzidi interpolation).
/// Momentum transferred to the solid body on link `q`:
/// `F_link = c_q * (f*_q(i) + f_bounced + 2 * w_q)`.
pub fn compute_momentum_exchange_force(
    grid: &BrickGrid,
    adj: &[[u32; 27]],
    node_type: &[u32],
    wall_q: &[f32],
    populations: &[f32],
    scales: &LatticeScales,
    density_kg_m3: f64,
) -> [f64; 3] {
    let n_vox = grid.total_voxel_slots();
    let mut fx_lat = 0.0f64;
    let mut fy_lat = 0.0f64;
    let mut fz_lat = 0.0f64;

    for b in 0..grid.num_bricks() {
        let base = b * BRICK_VOL;
        for k in 0..BRICK_VOL {
            let i = base + k;
            if node_type[i] == 0 {
                continue;
            }
            let lx = (k & 7) as i32;
            let ly = ((k >> 3) & 7) as i32;
            let lz = (k >> 6) as i32;
            for q in 1..Q {
                let qw = wall_q[(q - 1) * n_vox + i];
                if qw <= 0.0 {
                    continue;
                }
                let opp_q = OPP[q];
                let f_out = populations[q * n_vox + i] as f64;
                // Reconstruct exact Bouzidi bounced-back population returning from wall along opp_q:
                let f_bounced = if qw < 0.5 {
                    let mut nx = lx - CX[q];
                    let mut ny = ly - CY[q];
                    let mut nz = lz - CZ[q];
                    let (mut dx, mut dy, mut dz) = (1usize, 1usize, 1usize);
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
                    let nb = adj[b][dz * 9 + dy * 3 + dx];
                    let f_back = if nb != blocks_grid::EMPTY_BRICK {
                        let nbi = nb as usize * BRICK_VOL
                            + (nx as usize)
                            + 8 * ((ny as usize) + 8 * (nz as usize));
                        if node_type[nbi] != 0 {
                            populations[q * n_vox + nbi] as f64
                        } else {
                            f_out
                        }
                    } else {
                        f_out
                    };
                    let qd = qw as f64;
                    2.0 * qd * f_out + (1.0 - 2.0 * qd) * f_back
                } else {
                    let f_opp = populations[opp_q * n_vox + i] as f64;
                    let inv_2q = 0.5 / (qw as f64);
                    inv_2q * f_out + (1.0 - inv_2q) * f_opp
                };

                let mom = f_out + f_bounced + 2.0 * W[q] as f64;
                fx_lat += CX[q] as f64 * mom;
                fy_lat += CY[q] as f64 * mom;
                fz_lat += CZ[q] as f64 * mom;
            }
        }
    }

    // Physical force scale: F_phys = F_lat * rho * dx^2 * u_scale^2
    let f_scale = density_kg_m3 * scales.dx * scales.dx * scales.u_scale * scales.u_scale;
    [fx_lat * f_scale, fy_lat * f_scale, fz_lat * f_scale]
}

/// Prolongate macroscopic velocity & gauge pressure from a coarse `2h` `FluidResult` onto a fine
/// `h` `BrickGrid` as shifted D3Q19 equilibrium populations (for coarse-to-fine grid sequencing!).
pub fn prolongate_macro_to_fine_populations(
    coarse_grid: &BrickGrid,
    coarse_res: &FluidResult,
    fine_grid: &BrickGrid,
    fine_problem: &FluidProblem,
) -> Vec<f32> {
    let fine_scales = fine_problem.lattice_scales(fine_grid.voxel_size as f64);
    let n_fine = fine_grid.total_voxel_slots();
    let mut fine_pops = vec![0.0f32; Q * n_fine];

    let inv_ch = 1.0 / coarse_grid.voxel_size;
    let c_origin = coarse_grid.origin;
    let [cnx, cny, cnz] = [
        coarse_grid.brick_dims[0] as i32 * BRICK_DIM as i32,
        coarse_grid.brick_dims[1] as i32 * BRICK_DIM as i32,
        coarse_grid.brick_dims[2] as i32 * BRICK_DIM as i32,
    ];

    let sample_coarse = |p: [f32; 3]| -> ([f32; 3], f32) {
        let gx = ((p[0] - c_origin[0]) * inv_ch).floor() as i32;
        let gy = ((p[1] - c_origin[1]) * inv_ch).floor() as i32;
        let gz = ((p[2] - c_origin[2]) * inv_ch).floor() as i32;
        let cx = gx.clamp(0, cnx - 1) as usize;
        let cy = gy.clamp(0, cny - 1) as usize;
        let cz = gz.clamp(0, cnz - 1) as usize;
        let bx = (cx / BRICK_DIM) as u32;
        let by = (cy / BRICK_DIM) as u32;
        let bz = (cz / BRICK_DIM) as u32;
        let bid = coarse_grid.brick_at(bx, by, bz);
        if bid == blocks_grid::EMPTY_BRICK {
            return ([0.0; 3], 0.0);
        }
        let li = (cx % BRICK_DIM) + BRICK_DIM * ((cy % BRICK_DIM) + BRICK_DIM * (cz % BRICK_DIM));
        let gi = bid as usize * BRICK_VOL + li;
        if !coarse_res.is_fluid[gi] {
            return ([0.0; 3], 0.0);
        }
        (coarse_res.velocity_m_s[gi], coarse_res.pressure_pa[gi])
    };

    for b in 0..fine_grid.num_bricks() {
        let base = b * BRICK_VOL;
        for lz in 0..BRICK_DIM {
            for ly in 0..BRICK_DIM {
                for lx in 0..BRICK_DIM {
                    let gi = base + lx + BRICK_DIM * (ly + BRICK_DIM * lz);
                    if fine_grid.phi[gi] <= 0.0 {
                        continue;
                    }
                    let p = fine_grid.voxel_center(b, lx, ly, lz);
                    let (u_phys, p_phys) = sample_coarse(p);
                    let u_lat = [
                        (u_phys[0] as f64 / fine_scales.u_scale) as f32,
                        (u_phys[1] as f64 / fine_scales.u_scale) as f32,
                        (u_phys[2] as f64 / fine_scales.u_scale) as f32,
                    ];
                    let drho = (3.0 * p_phys as f64 / fine_scales.p_scale) as f32;
                    for q in 0..Q {
                        fine_pops[q * n_fine + gi] = eq_shifted(q, drho, u_lat);
                    }
                }
            }
        }
    }

    fine_pops
}

/// Coarse-to-fine grid-sequenced LBM solve (`2h` washout -> prolongate -> `h` polish) with
/// optional progressive live-streaming callback and cooperative cancellation.
///
/// Builds the fine grid itself and returns it. A cancelled solve returns
/// `BlocksError::Cancelled`; it never returns the coarse result in place of the fine one.
#[allow(clippy::too_many_arguments)]
pub fn solve_sequenced<F>(
    domain_bounds: Aabb,
    fine_voxel_size: f32,
    source: &dyn GeometrySource,
    fine_problem: &FluidProblem,
    coarse_steps: usize,
    gpu: Option<&WgpuBackend>,
    cancel: Option<&AtomicBool>,
    on_frame: F,
) -> Result<(BrickGrid, FluidResult)>
where
    F: FnMut(&FluidFrame),
{
    check_cancelled(cancel, "before sequenced LBM grid build")?;
    let fine_grid = BrickGrid::build(
        source,
        fine_voxel_size,
        DomainMode::SolidAndFluid { domain_bounds },
    )?;
    let fine_res = solve_sequenced_on(
        &fine_grid,
        source,
        fine_problem,
        coarse_steps,
        gpu,
        cancel,
        on_frame,
    )?;
    Ok((fine_grid, fine_res))
}

/// Grid-sequenced solve on a caller-owned fine grid, so the returned field is always indexed
/// by exactly the grid the caller holds (N-7). The result is the fine-grid solution or an error.
pub fn solve_sequenced_on<F>(
    fine_grid: &BrickGrid,
    source: &dyn GeometrySource,
    fine_problem: &FluidProblem,
    coarse_steps: usize,
    gpu: Option<&WgpuBackend>,
    cancel: Option<&AtomicBool>,
    mut on_frame: F,
) -> Result<FluidResult>
where
    F: FnMut(&FluidFrame),
{
    let domain_bounds = match fine_grid.mode {
        DomainMode::SolidAndFluid { domain_bounds } => domain_bounds,
        DomainMode::SolidOnly => {
            return Err(BlocksError::InvalidParameter(
                "a fluid solve needs a grid built with DomainMode::SolidAndFluid".into(),
            ));
        }
    };
    // Stage 1: Coarse 2h washout (8x fewer cells, 2x larger dt -> ~16x faster establishment!)
    let coarse_h = fine_grid.voxel_size * 2.0;
    let coarse_grid = BrickGrid::build(
        source,
        coarse_h,
        DomainMode::SolidAndFluid { domain_bounds },
    )?;
    // Acoustic scaling: keep Mach identical on 2h grid by halving (tau - 0.5)
    let mut coarse_prob = crate::estimate::coarse_problem_2h(fine_problem);
    coarse_prob.config.max_steps = coarse_steps.max(1);
    coarse_prob.config.check_interval =
        coarse_steps.clamp(1, fine_problem.config.check_interval.max(1));
    // The coarse stage is a washout, not a result: it honours the cancel flag and its
    // divergence check, and a cancel here is an error like anywhere else.
    let coarse_res = LbmSolver::solve_streaming(
        &coarse_grid,
        source,
        &coarse_prob,
        None,
        gpu,
        cancel,
        &mut |_: &FluidFrame| {},
    )?;
    check_cancelled(cancel, "between sequenced LBM stages")?;

    // Stage 2: prolongate the coarse macroscopic field and polish on the fine grid.
    let init_pops =
        prolongate_macro_to_fine_populations(&coarse_grid, &coarse_res, fine_grid, fine_problem);
    LbmSolver::solve_streaming(
        fine_grid,
        source,
        fine_problem,
        Some(&init_pops),
        gpu,
        cancel,
        &mut on_frame,
    )
}
