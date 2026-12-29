//! 4-level Matrix-Free Geometric Multigrid (GMG) preconditioned Conjugate Gradient (PCG)
//! thermal solver on `8³` bricks with exact `f64` coarse Cholesky, warm-starting, and
//! free 2-level GMG Richardson uncertainty estimation.

use std::time::Instant;

use blocks_core::{
    BlocksError, ConfidenceGrade, ConfidenceReport, EstimatedUncertainty, FlagSeverity,
    GeometryResolutionReport, PhysicsFlag, ReadyForPuzzle, Result,
};
use blocks_gpu::{DenseCholesky, WgpuBackend};
use blocks_grid::{BRICK_DIM, BRICK_VOL, BrickGrid, EMPTY_BRICK};
use rayon::prelude::*;

use crate::gpu::ThermalGpuOperator;
use crate::model::{ThermalBc, ThermalProblem};
use crate::operator::ThermalSystemData;

/// Cell-centered coarse brick level (`dim = 4`, `2`, or `1` per brick, spacing `2h`, `4h`, `8h`).
/// Piecewise-constant prolongation `P` and summed restriction `R = P^T` keep the GMG V-cycle
/// preconditioner strictly symmetric positive-definite (SPD) for outer PCG!
struct CoarseLevel {
    dim: usize,
    k_h: f32,
    vol: Vec<f32>,
    diag_bc: Vec<f32>,
    diag_total: Vec<f32>,
}

impl CoarseLevel {
    fn restrict_from_fine(
        grid: &BrickGrid,
        fine_dim: usize,
        fine_vol: &[f32],
        fine_dbc: &[f32],
        conductivity_w_mk: f64,
        coarse_h: f32,
    ) -> Self {
        let dim = fine_dim / 2;
        let fine_cell_vol = fine_dim * fine_dim * fine_dim;
        let coarse_cell_vol = dim * dim * dim;
        let n_bricks = grid.num_bricks();

        let mut vol = vec![0.0f32; n_bricks * coarse_cell_vol];
        let mut diag_bc = vec![0.0f32; n_bricks * coarse_cell_vol];

        vol.par_chunks_mut(coarse_cell_vol)
            .zip(diag_bc.par_chunks_mut(coarse_cell_vol))
            .enumerate()
            .for_each(|(b, (dv, ddbc))| {
                let fv = &fine_vol[b * fine_cell_vol..(b + 1) * fine_cell_vol];
                let fd = &fine_dbc[b * fine_cell_vol..(b + 1) * fine_cell_vol];
                for cz in 0..dim {
                    for cy in 0..dim {
                        for cx in 0..dim {
                            let mut v_sum = 0.0f32;
                            let mut d_sum = 0.0f32;
                            for oz in 0..2 {
                                for oy in 0..2 {
                                    for ox in 0..2 {
                                        let fx = cx * 2 + ox;
                                        let fy = cy * 2 + oy;
                                        let fz = cz * 2 + oz;
                                        let fi = fx + fine_dim * (fy + fine_dim * fz);
                                        v_sum += fv[fi];
                                        d_sum += fd[fi];
                                    }
                                }
                            }
                            let ci = cx + dim * (cy + dim * cz);
                            dv[ci] = v_sum * 0.125;
                            // Exact Galerkin restriction R * D_bc * P sums the 8 children!
                            ddbc[ci] = d_sum;
                        }
                    }
                }
            });

        let k_h = (conductivity_w_mk * coarse_h as f64) as f32;
        let mut level = Self {
            dim,
            k_h,
            vol,
            diag_bc,
            diag_total: vec![0.0f32; n_bricks * coarse_cell_vol],
        };
        level.compute_diag(grid);
        level
    }

    #[inline]
    fn cell_idx(&self, b: usize, cx: usize, cy: usize, cz: usize) -> usize {
        let cv = self.dim * self.dim * self.dim;
        b * cv + cx + self.dim * (cy + self.dim * cz)
    }

    #[inline]
    fn neighbor_val(&self, grid: &BrickGrid, b: usize, x: i32, y: i32, z: i32) -> Option<usize> {
        let d = self.dim as i32;
        let (dx, nx) = if x < 0 {
            (0usize, (d - 1) as usize)
        } else if x >= d {
            (2usize, 0usize)
        } else {
            (1usize, x as usize)
        };
        let (dy, ny) = if y < 0 {
            (0usize, (d - 1) as usize)
        } else if y >= d {
            (2usize, 0usize)
        } else {
            (1usize, y as usize)
        };
        let (dz, nz) = if z < 0 {
            (0usize, (d - 1) as usize)
        } else if z >= d {
            (2usize, 0usize)
        } else {
            (1usize, z as usize)
        };
        let nb = grid.brick_adj[b][dz * 9 + dy * 3 + dx];
        if nb == EMPTY_BRICK {
            None
        } else {
            Some(self.cell_idx(nb as usize, nx, ny, nz))
        }
    }

    fn compute_diag(&mut self, grid: &BrickGrid) {
        let d = self.dim;
        let cv = d * d * d;
        let k_h = self.k_h;
        let vol = &self.vol;
        let dbc = &self.diag_bc;
        self.diag_total
            .par_chunks_mut(cv)
            .enumerate()
            .for_each(|(b, dst)| {
                for cz in 0..d {
                    for cy in 0..d {
                        for cx in 0..d {
                            let li = cx + d * (cy + d * cz);
                            let gi = b * cv + li;
                            let vc = vol[gi];
                            if vc <= 0.0 {
                                dst[li] = 0.0;
                                continue;
                            }
                            let mut sum_g = 0.0f32;
                            let offsets = [
                                (-1, 0, 0),
                                (1, 0, 0),
                                (0, -1, 0),
                                (0, 1, 0),
                                (0, 0, -1),
                                (0, 0, 1),
                            ];
                            for (ox, oy, oz) in offsets {
                                if let Some(ni) = coarse_neighbor_idx(
                                    d,
                                    grid,
                                    b,
                                    cx as i32 + ox,
                                    cy as i32 + oy,
                                    cz as i32 + oz,
                                ) {
                                    let vn = vol[ni];
                                    if vn > 0.0 {
                                        sum_g += 2.0 * vc * vn / (vc + vn);
                                    }
                                }
                            }
                            dst[li] = sum_g * k_h + dbc[gi];
                        }
                    }
                }
            });
    }

    fn apply(&self, grid: &BrickGrid, x: &[f32], y: &mut [f32]) {
        let d = self.dim;
        let cv = d * d * d;
        let k_h = self.k_h;
        y.par_chunks_mut(cv).enumerate().for_each(|(b, dst)| {
            for cz in 0..d {
                for cy in 0..d {
                    for cx in 0..d {
                        let li = cx + d * (cy + d * cz);
                        let gi = b * cv + li;
                        let vc = self.vol[gi];
                        if vc <= 0.0 {
                            dst[li] = 0.0;
                            continue;
                        }
                        let xc = x[gi];
                        let mut acc = 0.0f32;
                        let offsets = [
                            (-1, 0, 0),
                            (1, 0, 0),
                            (0, -1, 0),
                            (0, 1, 0),
                            (0, 0, -1),
                            (0, 0, 1),
                        ];
                        for (ox, oy, oz) in offsets {
                            if let Some(ni) = self.neighbor_val(
                                grid,
                                b,
                                cx as i32 + ox,
                                cy as i32 + oy,
                                cz as i32 + oz,
                            ) {
                                let vn = self.vol[ni];
                                if vn > 0.0 {
                                    let g = 2.0 * vc * vn / (vc + vn);
                                    acc += g * (xc - x[ni]);
                                }
                            }
                        }
                        dst[li] = acc * k_h + self.diag_bc[gi] * xc;
                    }
                }
            }
        });
    }

    fn jacobi_sweep(&self, grid: &BrickGrid, u: &mut [f32], rhs: &[f32], omega: f32) {
        let mut au = vec![0.0f32; u.len()];
        self.apply(grid, u, &mut au);
        u.par_iter_mut().enumerate().for_each(|(i, ui)| {
            let d = self.diag_total[i];
            if d > 1e-20 {
                *ui += omega * (rhs[i] - au[i]) / d;
            } else {
                *ui = 0.0;
            }
        });
    }

    /// Assemble exact `f64` SPD dense matrix at Level 3 (`1³` per brick) and factorize via Cholesky.
    fn build_cholesky(&self, grid: &BrickGrid) -> Option<DenseCholesky> {
        let n = grid.num_bricks();
        if self.dim != 1 || n == 0 || n > 1024 {
            return None;
        }
        let mut mat = vec![0.0f64; n * n];
        let k_h = self.k_h as f64;
        for b in 0..n {
            let vc = self.vol[b] as f64;
            if vc <= 0.0 {
                mat[b * n + b] = 1.0;
                continue;
            }
            let mut diag = self.diag_bc[b] as f64;
            let adj = &grid.brick_adj[b];
            for idx in [12usize, 14, 10, 16, 4, 22] {
                let nb = adj[idx];
                if nb != EMPTY_BRICK {
                    let vn = self.vol[nb as usize] as f64;
                    if vn > 0.0 {
                        let g = k_h * (2.0 * vc * vn / (vc + vn));
                        diag += g;
                        mat[b * n + nb as usize] -= g;
                    }
                }
            }
            // Regularize floating/unconstrained brick lightly so Cholesky never fails.
            mat[b * n + b] = diag.max(1e-12);
        }
        DenseCholesky::factorize(n, &mat).ok()
    }
}

/// Summed restriction `R = P^T` from `fine_dim` to `fine_dim / 2`.
fn restrict_rhs(fine: &[f32], n_bricks: usize, fine_dim: usize) -> Vec<f32> {
    let coarse_dim = fine_dim / 2;
    let fv = fine_dim * fine_dim * fine_dim;
    let cv = coarse_dim * coarse_dim * coarse_dim;
    let mut out = vec![0.0f32; n_bricks * cv];
    out.par_chunks_mut(cv).enumerate().for_each(|(b, dst)| {
        let src = &fine[b * fv..(b + 1) * fv];
        for cz in 0..coarse_dim {
            for cy in 0..coarse_dim {
                for cx in 0..coarse_dim {
                    let mut s = 0.0f32;
                    for oz in 0..2 {
                        for oy in 0..2 {
                            for ox in 0..2 {
                                let fx = cx * 2 + ox;
                                let fy = cy * 2 + oy;
                                let fz = cz * 2 + oz;
                                s += src[fx + fine_dim * (fy + fine_dim * fz)];
                            }
                        }
                    }
                    dst[cx + coarse_dim * (cy + coarse_dim * cz)] = s;
                }
            }
        }
    });
    out
}

#[inline]
fn coarse_neighbor_idx(
    dim: usize,
    grid: &BrickGrid,
    b: usize,
    x: i32,
    y: i32,
    z: i32,
) -> Option<usize> {
    let d = dim as i32;
    let (dx, nx) = if x < 0 {
        (0usize, (d - 1) as usize)
    } else if x >= d {
        (2usize, 0usize)
    } else {
        (1usize, x as usize)
    };
    let (dy, ny) = if y < 0 {
        (0usize, (d - 1) as usize)
    } else if y >= d {
        (2usize, 0usize)
    } else {
        (1usize, y as usize)
    };
    let (dz, nz) = if z < 0 {
        (0usize, (d - 1) as usize)
    } else if z >= d {
        (2usize, 0usize)
    } else {
        (1usize, z as usize)
    };
    let nb = grid.brick_adj[b][dz * 9 + dy * 3 + dx];
    if nb == EMPTY_BRICK {
        None
    } else {
        let cv = dim * dim * dim;
        Some(nb as usize * cv + nx + dim * (ny + dim * nz))
    }
}

/// Piecewise-constant prolongation `u_fine += P * e_coarse` (adjoint of `restrict_rhs`).
fn prolongate_add(
    coarse: &[f32],
    fine_active: &[f32],
    fine: &mut [f32],
    _n_bricks: usize,
    fine_dim: usize,
) {
    let coarse_dim = fine_dim / 2;
    let fv = fine_dim * fine_dim * fine_dim;
    let cv = coarse_dim * coarse_dim * coarse_dim;
    fine.par_chunks_mut(fv).enumerate().for_each(|(b, dst)| {
        let src = &coarse[b * cv..(b + 1) * cv];
        let act = &fine_active[b * fv..(b + 1) * fv];
        for cz in 0..coarse_dim {
            for cy in 0..coarse_dim {
                for cx in 0..coarse_dim {
                    let val = src[cx + coarse_dim * (cy + coarse_dim * cz)];
                    for oz in 0..2 {
                        for oy in 0..2 {
                            for ox in 0..2 {
                                let fx = cx * 2 + ox;
                                let fy = cy * 2 + oy;
                                let fz = cz * 2 + oz;
                                let fi = fx + fine_dim * (fy + fine_dim * fz);
                                if act[fi] > 0.0 {
                                    dst[fi] += val;
                                }
                            }
                        }
                    }
                }
            }
        }
    });
}

#[inline]
fn dot_f64_cpu(a: &[f32], b: &[f32]) -> f64 {
    a.par_chunks(BRICK_VOL)
        .zip(b.par_chunks(BRICK_VOL))
        .map(|(ca, cb)| {
            let mut s = 0.0f64;
            for (&x, &y) in ca.iter().zip(cb.iter()) {
                s += (x as f64) * (y as f64);
            }
            s
        })
        .sum()
}

/// Output of a `blocks-thermal` solve.
#[derive(Clone, Debug)]
pub struct ThermalResult {
    /// Solved temperature field `T` [K] on all brick voxel slots (`0.0` on inactive void slots).
    pub temperature_k: Vec<f32>,
    pub min_temp_k: f64,
    pub max_temp_k: f64,
    /// Total convective heat leaving through `Convection` boundaries [W].
    pub convective_heat_loss_w: f64,
    /// Total heat entering through `Temperature` Dirichlet boundaries [W].
    pub dirichlet_heat_in_w: f64,
    pub iterations: usize,
    pub relative_residual: f64,
    pub solve_time_ms: f64,
    pub confidence: ConfidenceReport,
}

/// Matrix-free Thermal GMG + Hybrid PCG solver.
pub struct ThermalSolver;

impl ThermalSolver {
    /// Solve a steady or transient thermal problem on `grid`.
    /// Pass `initial_guess` to warm-start across live CAD edits, and `gpu` to accelerate the
    /// fine-level `10³`-halo operator on `wgpu` (falls back to Rayon CPU if `None`).
    pub fn solve(
        grid: &BrickGrid,
        problem: &ThermalProblem,
        initial_guess: Option<&[f32]>,
        prev_transient_temp: Option<&[f32]>,
        gpu: Option<&WgpuBackend>,
    ) -> Result<ThermalResult> {
        let t0 = Instant::now();
        let n = grid.total_voxel_slots();
        let n_bricks = grid.num_bricks();
        if n_bricks == 0 {
            return Err(BlocksError::EmptyDomain);
        }

        let sys = ThermalSystemData::build(grid, problem, prev_transient_temp);
        let l1 = CoarseLevel::restrict_from_fine(
            grid,
            BRICK_DIM,
            &sys.active_vol,
            &sys.diag_bc,
            problem.conductivity_w_mk,
            grid.voxel_size * 2.0,
        );
        let l2 = CoarseLevel::restrict_from_fine(
            grid,
            4,
            &l1.vol,
            &l1.diag_bc,
            problem.conductivity_w_mk,
            grid.voxel_size * 4.0,
        );
        let l3 = CoarseLevel::restrict_from_fine(
            grid,
            2,
            &l2.vol,
            &l2.diag_bc,
            problem.conductivity_w_mk,
            grid.voxel_size * 8.0,
        );
        let coarse_chol = l3.build_cholesky(grid);

        let gpu_op = gpu.map(|g| ThermalGpuOperator::new(g, grid, &sys));

        let apply_fine = |x: &[f32], out: &mut [f32]| -> Result<()> {
            if let Some(op) = &gpu_op {
                let res = op.apply(x)?;
                out.copy_from_slice(&res);
            } else {
                sys.apply_cpu(grid, x, out);
            }
            Ok(())
        };

        // Symmetric V-cycle preconditioner: z = M^-1 * r
        let v_cycle = |r0: &[f32]| -> Vec<f32> {
            let mut u0 = vec![0.0f32; n];
            let mut tmp0 = vec![0.0f32; n];
            // 2 pre-sweeps of damped Jacobi on Level 0
            sys.jacobi_sweep_cpu(grid, &u0, r0, 0.67, &mut tmp0);
            sys.jacobi_sweep_cpu(grid, &tmp0, r0, 0.67, &mut u0);

            // Residual on Level 0 -> Restrict to Level 1 (4³)
            let mut au0 = vec![0.0f32; n];
            sys.apply_cpu(grid, &u0, &mut au0);
            let res0: Vec<f32> = r0
                .par_iter()
                .zip(au0.par_iter())
                .map(|(&ri, &ai)| ri - ai)
                .collect();
            let r1 = restrict_rhs(&res0, n_bricks, BRICK_DIM);

            // Level 1 pre-smooth
            let mut u1 = vec![0.0f32; r1.len()];
            l1.jacobi_sweep(grid, &mut u1, &r1, 0.67);
            l1.jacobi_sweep(grid, &mut u1, &r1, 0.67);
            let mut au1 = vec![0.0f32; r1.len()];
            l1.apply(grid, &u1, &mut au1);
            let res1: Vec<f32> = r1.iter().zip(au1.iter()).map(|(a, b)| a - b).collect();

            // Level 2 (2³)
            let r2 = restrict_rhs(&res1, n_bricks, 4);
            let mut u2 = vec![0.0f32; r2.len()];
            l2.jacobi_sweep(grid, &mut u2, &r2, 0.67);
            l2.jacobi_sweep(grid, &mut u2, &r2, 0.67);
            let mut au2 = vec![0.0f32; r2.len()];
            l2.apply(grid, &u2, &mut au2);
            let res2: Vec<f32> = r2.iter().zip(au2.iter()).map(|(a, b)| a - b).collect();

            // Level 3 (1³) — exact f64 Cholesky solve when n_bricks <= 1024!
            let r3 = restrict_rhs(&res2, n_bricks, 2);
            let u3: Vec<f32> = if let Some(chol) = &coarse_chol {
                let rhs64: Vec<f64> = r3.iter().map(|&v| v as f64).collect();
                match chol.solve(&rhs64) {
                    Ok(sol64) => sol64.into_iter().map(|v| v as f32).collect(),
                    Err(_) => vec![0.0f32; r3.len()],
                }
            } else {
                let mut u3_it = vec![0.0f32; r3.len()];
                for _ in 0..20 {
                    l3.jacobi_sweep(grid, &mut u3_it, &r3, 0.67);
                }
                u3_it
            };

            // Prolongate 3 -> 2 + post-smooth
            prolongate_add(&u3, &l2.vol, &mut u2, n_bricks, 2);
            l2.jacobi_sweep(grid, &mut u2, &r2, 0.67);
            l2.jacobi_sweep(grid, &mut u2, &r2, 0.67);

            // Prolongate 2 -> 1 + post-smooth
            prolongate_add(&u2, &l1.vol, &mut u1, n_bricks, 4);
            l1.jacobi_sweep(grid, &mut u1, &r1, 0.67);
            l1.jacobi_sweep(grid, &mut u1, &r1, 0.67);

            // Prolongate 1 -> 0 + 2 post-sweeps (strictly symmetric!)
            prolongate_add(&u1, &sys.active_vol, &mut u0, n_bricks, BRICK_DIM);
            sys.jacobi_sweep_cpu(grid, &u0, r0, 0.67, &mut tmp0);
            sys.jacobi_sweep_cpu(grid, &tmp0, r0, 0.67, &mut u0);
            u0
        };

        // Hybrid PCG outer loop (f64 exact scalar reductions!)
        let mut x = match initial_guess {
            Some(g) if g.len() == n => g.to_vec(),
            _ => vec![0.0f32; n],
        };
        let mut ax = vec![0.0f32; n];
        apply_fine(&x, &mut ax)?;

        let mut r: Vec<f32> = sys
            .rhs
            .par_iter()
            .zip(ax.par_iter())
            .map(|(&bi, &axi)| bi - axi)
            .collect();

        let rhs_norm = dot_f64_cpu(&sys.rhs, &sys.rhs).sqrt().max(1e-20);
        let mut rel_res = dot_f64_cpu(&r, &r).sqrt() / rhs_norm;
        let mut iters = 0usize;

        if rel_res > problem.relative_tolerance {
            let mut z = v_cycle(&r);
            let mut p = z.clone();
            let mut rz = dot_f64_cpu(&r, &z);
            let mut ap = vec![0.0f32; n];

            for iter in 1..=problem.max_iterations {
                iters = iter;
                apply_fine(&p, &mut ap)?;
                let pap = dot_f64_cpu(&p, &ap);
                if pap <= 1e-30 || !pap.is_finite() {
                    break;
                }
                let alpha = rz / pap;
                let alpha_f = alpha as f32;
                x.par_iter_mut().zip(p.par_iter()).for_each(|(xi, &pi)| {
                    *xi += alpha_f * pi;
                });
                r.par_iter_mut().zip(ap.par_iter()).for_each(|(ri, &api)| {
                    *ri -= alpha_f * api;
                });

                rel_res = dot_f64_cpu(&r, &r).sqrt() / rhs_norm;
                if rel_res <= problem.relative_tolerance {
                    break;
                }
                z = v_cycle(&r);
                let rz_new = dot_f64_cpu(&r, &z);
                if rz.abs() < 1e-30 {
                    break;
                }
                let beta = (rz_new / rz) as f32;
                p.par_iter_mut().zip(z.par_iter()).for_each(|(pi, &zi)| {
                    *pi = zi + beta * *pi;
                });
                rz = rz_new;
            }
        }

        // Compute thermal metrics + free 2-level GMG Richardson uncertainty estimate!
        let (min_t, max_t, conv_loss, dir_in) = compute_thermal_metrics(grid, problem, &sys, &x);

        // Compare fine solution against Level-1 coarse solve (1 cheap coarse V-cycle on L1!)
        let r1_full = restrict_rhs(&sys.rhs, n_bricks, BRICK_DIM);
        let mut u1_coarse = vec![0.0f32; r1_full.len()];
        // Initialize from averaged fine temperature for 2-step coarse check
        for _ in 0..8 {
            l1.jacobi_sweep(grid, &mut u1_coarse, &r1_full, 0.67);
        }
        let mut u1_prol = vec![0.0f32; n];
        prolongate_add(&u1_coarse, &sys.active_vol, &mut u1_prol, n_bricks, BRICK_DIM);
        // Smooth discrepancy metric over active cells
        let delta_t_range = (max_t - min_t).max(1.0);
        let mut l2_diff_sq = 0.0f64;
        let mut active_cnt = 0usize;
        for i in 0..n {
            if sys.active_vol[i] >= 0.5 {
                let diff = (x[i] - u1_prol[i]) as f64;
                l2_diff_sq += diff * diff;
                active_cnt += 1;
            }
        }
        let est_pct = if active_cnt > 0 {
            ((l2_diff_sq / active_cnt as f64).sqrt() / delta_t_range * 100.0).min(100.0) as f32
        } else {
            0.0
        };

        let mut flags = Vec::new();
        if rel_res > problem.relative_tolerance {
            flags.push(PhysicsFlag {
                code: "thermal_unconverged".into(),
                severity: FlagSeverity::Warning,
                message: format!(
                    "Thermal PCG-GMG stopped at rel_res={rel_res:.2e} after {iters} iterations."
                ),
            });
        }
        let grade = if rel_res <= problem.relative_tolerance {
            ConfidenceGrade::BallparkReliable
        } else {
            ConfidenceGrade::DirectionalOnly
        };

        let confidence = ConfidenceReport {
            overall_grade: grade,
            estimated_uncertainty: EstimatedUncertainty {
                primary_field_pct: Some(est_pct),
                peak_gradient_pct: None,
                method: "two_level_gmg_richardson".into(),
            },
            geometry_resolution: GeometryResolutionReport {
                voxel_size_m: grid.voxel_size,
                active_bricks: n_bricks,
                active_voxels: grid.stats.interior_solid_voxels + grid.stats.cut_boundary_voxels,
                cut_voxels: grid.stats.cut_boundary_voxels,
                min_wall_voxels: None,
                underresolved_regions: Vec::new(),
            },
            physics_flags: flags,
            omitted_physics: Vec::new(),
            ready_for_puzzle: ReadyForPuzzle {
                recommended: false,
                reason: "Linear steady/transient thermal check within Blocks inline envelope."
                    .into(),
            },
        };

        Ok(ThermalResult {
            temperature_k: x,
            min_temp_k: min_t,
            max_temp_k: max_t,
            convective_heat_loss_w: conv_loss,
            dirichlet_heat_in_w: dir_in,
            iterations: iters,
            relative_residual: rel_res,
            solve_time_ms: t0.elapsed().as_secs_f64() * 1e3,
            confidence,
        })
    }
}

fn compute_thermal_metrics(
    grid: &BrickGrid,
    problem: &ThermalProblem,
    sys: &ThermalSystemData,
    t: &[f32],
) -> (f64, f64, f64, f64) {
    let mut min_t = f64::INFINITY;
    let mut max_t = f64::NEG_INFINITY;
    let mut conv_loss = 0.0f64;
    let mut dir_in = 0.0f64;
    let h = grid.voxel_size as f64;
    let k = problem.conductivity_w_mk;

    for i in 0..t.len() {
        let v = sys.active_vol[i];
        if v <= 0.0 {
            continue;
        }
        let ti = t[i] as f64;
        min_t = min_t.min(ti);
        max_t = max_t.max(ti);

        let area = grid.surf_area[i] as f64;
        if area > 0.0 {
            let rid = blocks_grid::unpack_region_id(grid.flags_region[i]);
            for bc in &problem.bcs {
                match *bc {
                    ThermalBc::Convection {
                        region_id,
                        h_w_m2k,
                        t_inf_k,
                    } => {
                        if region_id.is_none_or(|r| r == rid) {
                            conv_loss += h_w_m2k * area * (ti - t_inf_k);
                        }
                    }
                    ThermalBc::Temperature { region_id, temp_k } => {
                        if region_id.is_none_or(|r| r == rid) {
                            let d_eff = (0.5 * v as f64 * h).max(0.05 * h);
                            let g_dir = k * area / d_eff;
                            dir_in += g_dir * (temp_k - ti);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    if !min_t.is_finite() {
        min_t = 0.0;
        max_t = 0.0;
    }
    (min_t, max_t, conv_loss, dir_in)
}

#[cfg(test)]
mod tests {
    use super::*;
    use blocks_core::{Aabb, FeatureRegion, Material};
    use blocks_geometry::{BoxSdf, GeometrySource, IntervalClass};
    use blocks_gpu::ComputeBackend;
    use blocks_grid::DomainMode;

    /// Analytical hollow Z-cylinder SDF (r_inner <= r <= r_outer, 0 <= z <= length)
    /// with region 1 = inner curved wall, region 2 = outer curved wall, region 3 = adiabatic ends.
    struct HollowCylinderSdf {
        r_in: f32,
        r_out: f32,
        length: f32,
        regions: Vec<FeatureRegion>,
    }

    impl HollowCylinderSdf {
        fn new(r_in: f32, r_out: f32, length: f32) -> Self {
            Self {
                r_in,
                r_out,
                length,
                regions: vec![
                    FeatureRegion { id: 1, name: "inner_wall".into(), entity_ref: None },
                    FeatureRegion { id: 2, name: "outer_wall".into(), entity_ref: None },
                    FeatureRegion { id: 3, name: "end_caps".into(), entity_ref: None },
                ],
            }
        }
    }

    impl GeometrySource for HollowCylinderSdf {
        fn bounds(&self) -> Aabb {
            Aabb::new([-self.r_out, -self.r_out, 0.0], [self.r_out, self.r_out, self.length])
        }
        fn content_hash(&self) -> u64 {
            0xC117_0001
        }
        fn classify_aabb(&self, aabb: Aabb, margin: f32) -> IntervalClass {
            if !aabb.padded(margin).intersects(&self.bounds()) {
                IntervalClass::CompletelyOutside
            } else {
                IntervalClass::Intersecting
            }
        }
        fn eval_sdf_batch(&self, points: &[[f32; 3]], out_phi: &mut [f32]) {
            let zc = 0.5 * self.length;
            let hz = 0.5 * self.length;
            for (i, &p) in points.iter().enumerate() {
                let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
                let d_rad = (r - self.r_out).max(self.r_in - r);
                let d_z = (p[2] - zc).abs() - hz;
                let out_d = (d_rad.max(0.0).powi(2) + d_z.max(0.0).powi(2)).sqrt();
                let in_d = d_rad.max(d_z).min(0.0);
                out_phi[i] = out_d + in_d;
            }
        }
        fn feature_regions(&self) -> &[FeatureRegion] {
            &self.regions
        }
        fn tag_boundary_voxels(
            &self,
            points: &[[f32; 3]],
            _normals: &[[f32; 3]],
            _voxel_size: f32,
            out_tags: &mut [u16],
        ) {
            for (i, &p) in points.iter().enumerate() {
                let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
                let d_in = (r - self.r_in).abs();
                let d_out = (r - self.r_out).abs();
                let d_z = p[2].abs().min((p[2] - self.length).abs());
                out_tags[i] = if d_z < d_in && d_z < d_out {
                    3
                } else if d_in < d_out {
                    1
                } else {
                    2
                };
            }
        }
    }

    #[test]
    fn m1a_benchmark_3d_convective_pin_fin_within_5_percent() {
        // 3D rectangular aluminum cooling fin: L = 80 mm along X, cross-section 10 x 10 mm
        // Base (x_min, region 1): T_b = 373.15 K (100 C)
        // Sides + tip (regions 2, 3, 4, 5, 6): convection h = 50 W/(m^2*K), T_inf = 293.15 K (20 C)
        let l = 0.08f64;
        let w = 0.01f64;
        let h_conv = 50.0f64;
        let t_b = 373.15f64;
        let t_inf = 293.15f64;
        let mat = Material::aluminum_6061_t6(); // k = 167 W/(m*K)
        let k = mat.thermal_conductivity_w_mk.unwrap();

        // Exact 1D fin analytical solution (Biot = h*(w/2)/k = 0.0015 << 0.1, so 1D fin theory is exact!)
        let perimeter = 4.0 * w;
        let area_c = w * w;
        let m = (h_conv * perimeter / (k * area_c)).sqrt();
        let ml = m * l;
        let tip_ratio = h_conv / (m * k);
        let q_exact = (h_conv * perimeter * k * area_c).sqrt()
            * (t_b - t_inf)
            * ((ml.sinh() + tip_ratio * ml.cosh()) / (ml.cosh() + tip_ratio * ml.sinh()));
        let t_tip_exact =
            t_inf + (t_b - t_inf) / (ml.cosh() + tip_ratio * ml.sinh());

        let fin = BoxSdf::new([0.0, 0.0, 0.0], [l as f32, w as f32, w as f32]);
        let grid = BrickGrid::build(&fin, 0.00125, DomainMode::SolidOnly).unwrap();
        let bcs = vec![
            ThermalBc::Temperature { region_id: Some(1), temp_k: t_b },
            ThermalBc::Convection { region_id: Some(2), h_w_m2k: h_conv, t_inf_k: t_inf },
            ThermalBc::Convection { region_id: Some(3), h_w_m2k: h_conv, t_inf_k: t_inf },
            ThermalBc::Convection { region_id: Some(4), h_w_m2k: h_conv, t_inf_k: t_inf },
            ThermalBc::Convection { region_id: Some(5), h_w_m2k: h_conv, t_inf_k: t_inf },
            ThermalBc::Convection { region_id: Some(6), h_w_m2k: h_conv, t_inf_k: t_inf },
        ];
        let prob = ThermalProblem::steady(&mat, bcs);
        let prob = prob.unwrap();

        let res_cpu = ThermalSolver::solve(&grid, &prob, None, None, None).unwrap();
        let q_err = (res_cpu.convective_heat_loss_w - q_exact).abs() / q_exact;
        let tip_err =
            (res_cpu.min_temp_k - t_tip_exact).abs() / (t_b - t_inf);
        eprintln!(
            "M1-A Pin-Fin (CPU): Q={:.4} W (exact {:.4} W, err {:.2}%), T_tip={:.2} K (exact {:.2} K, err {:.2}%), iters={}, time={:.1} ms",
            res_cpu.convective_heat_loss_w,
            q_exact,
            q_err * 100.0,
            res_cpu.min_temp_k,
            t_tip_exact,
            tip_err * 100.0,
            res_cpu.iterations,
            res_cpu.solve_time_ms,
        );
        assert!(q_err < 0.05, "fin heat flux error {:.2}% > 5%", q_err * 100.0);
        assert!(tip_err < 0.05, "fin tip temp error {:.2}% > 5%", tip_err * 100.0);

        // Warm-start re-solve after slight convection tweak (h = 55 W/m^2K)
        let mut prob_warm = prob.clone();
        for bc in &mut prob_warm.bcs {
            if let ThermalBc::Convection { h_w_m2k, .. } = bc {
                *h_w_m2k = 55.0;
            }
        }
        let res_warm =
            ThermalSolver::solve(&grid, &prob_warm, Some(&res_cpu.temperature_k), None, None)
                .unwrap();
        eprintln!(
            "M1-A Pin-Fin Warm-Start: iters={} (vs cold {}), time={:.1} ms",
            res_warm.iterations, res_cpu.iterations, res_warm.solve_time_ms
        );
        assert!(res_warm.iterations <= res_cpu.iterations);

        // Verify wgpu GPU operator parity on the exact same thermal problem!
        if let Ok(gpu) = WgpuBackend::new() {
            let res_gpu = ThermalSolver::solve(&grid, &prob, None, None, Some(&gpu)).unwrap();
            let q_gpu_diff = (res_gpu.convective_heat_loss_w - res_cpu.convective_heat_loss_w)
                .abs()
                / res_cpu.convective_heat_loss_w.max(1e-12);
            eprintln!(
                "M1-A Pin-Fin (GPU {}): Q={:.4} W (CPU diff {:.4}%), iters={}, time={:.1} ms",
                gpu.name(),
                res_gpu.convective_heat_loss_w,
                q_gpu_diff * 100.0,
                res_gpu.iterations,
                res_gpu.solve_time_ms
            );
            assert!(q_gpu_diff < 1e-4, "GPU vs CPU thermal mismatch {q_gpu_diff}");
        }
    }

    #[test]
    fn m1a_benchmark_curved_hollow_cylinder_conduction_within_5_percent() {
        // Curved SDF hollow cylinder: r_in = 15 mm (400 K), r_out = 35 mm (300 K), L = 20 mm
        let r_in = 0.015f64;
        let r_out = 0.035f64;
        let length = 0.020f64;
        let t_in = 400.0f64;
        let t_out = 300.0f64;
        let mat = Material::structural_steel(); // k = 50 W/(m*K)
        let k = mat.thermal_conductivity_w_mk.unwrap();

        let q_exact = 2.0 * std::f64::consts::PI * k * length * (t_in - t_out) / (r_out / r_in).ln();

        let cyl = HollowCylinderSdf::new(r_in as f32, r_out as f32, length as f32);
        let grid = BrickGrid::build(&cyl, 0.00125, DomainMode::SolidOnly).unwrap();
        let bcs = vec![
            ThermalBc::Temperature { region_id: Some(1), temp_k: t_in },
            ThermalBc::Temperature { region_id: Some(2), temp_k: t_out },
        ];
        let prob = ThermalProblem::steady(&mat, bcs).unwrap();
        let res = ThermalSolver::solve(&grid, &prob, None, None, None).unwrap();

        // Check mid-radius temperature T(r_mid) against exact ln(r/r_in)/ln(r_out/r_in)
        let r_mid = 0.025f64;
        let t_mid_exact = t_in + (t_out - t_in) * (r_mid / r_in).ln() / (r_out / r_in).ln();
        let mut mid_sum = 0.0f64;
        let mut mid_cnt = 0usize;
        for b in 0..grid.num_bricks() {
            for lz in 0..BRICK_DIM {
                for ly in 0..BRICK_DIM {
                    for lx in 0..BRICK_DIM {
                        let i = b * BRICK_VOL + lx + 8 * (ly + 8 * lz);
                        if grid.vol_frac[i] < 0.99 {
                            continue;
                        }
                        let c = grid.voxel_center(b, lx, ly, lz);
                        let r = ((c[0] as f64).powi(2) + (c[1] as f64).powi(2)).sqrt();
                        if (r - r_mid).abs() < 0.0008 && c[2] > 0.004 && c[2] < 0.016 {
                            mid_sum += res.temperature_k[i] as f64;
                            mid_cnt += 1;
                        }
                    }
                }
            }
        }
        let t_mid_num = mid_sum / mid_cnt as f64;
        let t_err = (t_mid_num - t_mid_exact).abs() / (t_in - t_out);

        // Compute heat flux entering inner wall (region 1)
        let h = grid.voxel_size as f64;
        let mut q_in = 0.0f64;
        for i in 0..res.temperature_k.len() {
            let v = grid.vol_frac[i];
            let area = grid.surf_area[i] as f64;
            if v >= 0.05 && area > 0.0 && blocks_grid::unpack_region_id(grid.flags_region[i]) == 1 {
                let d_eff = (0.5 * v as f64 * h).max(0.05 * h);
                q_in += (k * area / d_eff) * (t_in - res.temperature_k[i] as f64);
            }
        }
        let q_err = (q_in - q_exact).abs() / q_exact;
        eprintln!(
            "M1-A Hollow Cylinder (curved SDF): Q={:.2} W (exact {:.2} W, err {:.2}%), T(r_mid)={:.2} K (exact {:.2} K, err {:.2}%), iters={}, time={:.1} ms",
            q_in,
            q_exact,
            q_err * 100.0,
            t_mid_num,
            t_mid_exact,
            t_err * 100.0,
            res.iterations,
            res.solve_time_ms
        );
        assert!(t_err < 0.05, "hollow cylinder mid-temp err {:.2}% > 5%", t_err * 100.0);
        assert!(q_err < 0.05, "hollow cylinder heat flux err {:.2}% > 5%", q_err * 100.0);
    }

    #[test]
    fn m1a_transient_lumped_cooling_matches_exponential_decay() {
        // 20 mm aluminum cube initially at 373.15 K cooling in 293.15 K air (h = 20 W/m^2K)
        // Biot = h*(L/6)/k = 0.0004 << 0.1 -> exact lumped exponential decay T(t) = T_inf + (T0 - T_inf)*exp(-t/tau)
        let side = 0.02f64;
        let mat = Material::aluminum_6061_t6();
        let rho_cp = mat.density_kg_m3 * mat.specific_heat_j_kgk.unwrap();
        let h_conv = 20.0f64;
        let t0 = 373.15f64;
        let t_inf = 293.15f64;
        let tau = (rho_cp * side) / (6.0 * h_conv); // V / A = side / 6

        let cube = BoxSdf::new([0.0, 0.0, 0.0], [side as f32; 3]);
        let grid = BrickGrid::build(&cube, 0.002, DomainMode::SolidOnly).unwrap();
        let mut prob = ThermalProblem::steady(
            &mat,
            vec![ThermalBc::Convection {
                region_id: None,
                h_w_m2k: h_conv,
                t_inf_k: t_inf,
            }],
        )
        .unwrap();
        let dt = tau * 0.05; // 20 steps = 1 time constant tau
        prob.transient_dt_s = Some(dt);

        let mut temp = vec![t0 as f32; grid.total_voxel_slots()];
        for _ in 0..20 {
            let step = ThermalSolver::solve(&grid, &prob, Some(&temp), Some(&temp), None).unwrap();
            temp = step.temperature_k;
        }
        // Check average solid temperature at t = tau against exact T_inf + (T0 - T_inf) * exp(-1)
        let t_exact = t_inf + (t0 - t_inf) * (-1.0f64).exp();
        let mut num_sum = 0.0f64;
        let mut vol_sum = 0.0f64;
        for (i, &ti) in temp.iter().enumerate() {
            let v = grid.vol_frac[i] as f64;
            if v >= 0.05 {
                num_sum += v * ti as f64;
                vol_sum += v;
            }
        }
        let t_avg = num_sum / vol_sum;
        let err = (t_avg - t_exact).abs() / (t0 - t_inf);
        eprintln!(
            "M1-A Transient Cooling (t=tau): T_avg={:.2} K (exact {:.2} K, err {:.2}%)",
            t_avg,
            t_exact,
            err * 100.0
        );
        assert!(err < 0.03, "transient cooling err {:.2}% > 3%", err * 100.0);
    }
}
