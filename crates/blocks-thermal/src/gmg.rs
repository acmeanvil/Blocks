//! 4-level Matrix-Free Geometric Multigrid (GMG) preconditioned Conjugate Gradient (PCG)
//! thermal solver on `8³` bricks with exact `f64` coarse Cholesky, warm-starting, and
//! free 2-level GMG Richardson uncertainty estimation.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use blocks_core::{
    BlocksError, ConfidenceReport, EstimatedUncertainty, PhysicsFlag, Result, check_cancelled,
    ensure_finite_f32, ensure_finite_scalar, is_converged, is_unconverged,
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
        if self.dim != 1 || n == 0 || n > COARSE_CHOLESKY_MAX_BRICKS {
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

/// Largest brick count whose coarsest (one cell per brick) level is solved by dense Cholesky.
pub const COARSE_CHOLESKY_MAX_BRICKS: usize = 1024;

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
    /// `true` only when `relative_residual <= relative_tolerance` (NaN-safe).
    pub converged: bool,
    /// `true` only when the caller's initial guess was actually used to start the iteration.
    pub warm_start_used: bool,
    /// `true` when the coarsest multigrid level could not be solved exactly.
    pub coarse_solver_fallback: bool,
    pub solve_time_ms: f64,
    pub confidence: ConfidenceReport,
}

/// Pre-solve well-posedness checks shared by the GMG and SBM thermal solvers (N-4):
/// every surface BC must resolve to carried boundary area at this `h`, and a steady problem
/// needs a temperature reference (a `Temperature` or `Convection` BC), otherwise the operator
/// is singular and any constant can be added to the answer.
pub(crate) fn ensure_thermal_well_posed(
    grid: &BrickGrid,
    problem: &ThermalProblem,
    carried_area_m2: &dyn Fn(Option<u16>) -> f64,
) -> Result<()> {
    let region_name = |rid: Option<u16>| -> String {
        match rid {
            None => "the whole boundary".to_string(),
            Some(id) => grid
                .regions
                .iter()
                .find(|r| r.id == id)
                .map(|r| format!("region '{}' (id {id})", r.name))
                .unwrap_or_else(|| format!("region id {id}")),
        }
    };
    let mut has_reference = false;
    for bc in &problem.bcs {
        let (kind, rid, is_reference) = match *bc {
            ThermalBc::Temperature { region_id, .. } => ("temperature", region_id, true),
            ThermalBc::Convection { region_id, .. } => ("convection", region_id, true),
            ThermalBc::HeatFlux { region_id, .. } => ("heat_flux", region_id, false),
            ThermalBc::HeatGeneration { .. } => continue,
        };
        let area = carried_area_m2(rid);
        if area.is_nan() || area <= 0.0 {
            return Err(BlocksError::IllPosed(format!(
                "{kind} boundary condition targets {} which resolves to zero boundary area at voxel size {:.4e} m; refine the grid or fix the selection",
                region_name(rid),
                grid.voxel_size
            )));
        }
        has_reference |= is_reference;
    }
    if problem.transient_dt_s.is_none() && !has_reference {
        return Err(BlocksError::IllPosed(
            "steady thermal problem has no temperature or convection boundary condition; the temperature level is undetermined (singular system)".into(),
        ));
    }
    Ok(())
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
        Self::solve_cancellable(grid, problem, initial_guess, prev_transient_temp, gpu, None)
    }

    /// The solver as it was before N-22, with the Krylov vectors stored and the operator
    /// applied in `f32`. Kept only so that a test can show what the `f64` outer loop fixes.
    #[doc(hidden)]
    pub fn solve_legacy_f32_accumulation(
        grid: &BrickGrid,
        problem: &ThermalProblem,
    ) -> Result<ThermalResult> {
        Self::solve_impl(grid, problem, None, None, None, None, true)
    }

    /// [`Self::solve`] with cooperative cancellation, polled once per PCG iteration.
    pub fn solve_cancellable(
        grid: &BrickGrid,
        problem: &ThermalProblem,
        initial_guess: Option<&[f32]>,
        prev_transient_temp: Option<&[f32]>,
        gpu: Option<&WgpuBackend>,
        cancel: Option<&AtomicBool>,
    ) -> Result<ThermalResult> {
        Self::solve_impl(
            grid,
            problem,
            initial_guess,
            prev_transient_temp,
            gpu,
            cancel,
            false,
        )
    }

    fn solve_impl(
        grid: &BrickGrid,
        problem: &ThermalProblem,
        initial_guess: Option<&[f32]>,
        prev_transient_temp: Option<&[f32]>,
        gpu: Option<&WgpuBackend>,
        cancel: Option<&AtomicBool>,
        legacy_f32: bool,
    ) -> Result<ThermalResult> {
        let t0 = Instant::now();
        problem.validate()?;
        check_cancelled(cancel, "before thermal assembly")?;
        let n = grid.total_voxel_slots();
        let n_bricks = grid.num_bricks();
        if n_bricks == 0 {
            return Err(BlocksError::EmptyDomain);
        }
        match (problem.transient_dt_s, prev_transient_temp) {
            (Some(_), None) => {
                return Err(BlocksError::InvalidParameter(
                    "transient thermal step needs the previous temperature field".into(),
                ));
            }
            (_, Some(prev)) => {
                if prev.len() != n {
                    return Err(BlocksError::InvalidParameter(format!(
                        "previous temperature field has {} entries, grid has {n} voxel slots",
                        prev.len()
                    )));
                }
                ensure_finite_f32("previous temperature field", prev)?;
            }
            _ => {}
        }

        let sys = ThermalSystemData::build(grid, problem, prev_transient_temp);
        ensure_thermal_well_posed(grid, problem, &|rid| sys.carried_area_m2(rid))?;
        ensure_finite_f32("thermal right-hand side", &sys.rhs)?;
        ensure_finite_f32("thermal operator diagonal", &sys.diag_total)?;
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
        let coarse_fallback_reason: Option<String> = if coarse_chol.is_some() {
            None
        } else if n_bricks > COARSE_CHOLESKY_MAX_BRICKS {
            Some(format!(
                "{n_bricks} bricks exceed the {COARSE_CHOLESKY_MAX_BRICKS}-brick dense Cholesky limit"
            ))
        } else {
            Some("dense Cholesky factorisation of the coarsest level failed".into())
        };
        let coarse_solve_failed = AtomicBool::new(false);

        let gpu_op = gpu
            .map(|g| ThermalGpuOperator::new(g, grid, &sys))
            .transpose()?;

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
                    Ok(sol64) if sol64.iter().all(|v| v.is_finite()) => {
                        sol64.into_iter().map(|v| v as f32).collect()
                    }
                    _ => {
                        // Never swallow this: fall back to smoothing and record it.
                        coarse_solve_failed.store(true, Ordering::Relaxed);
                        let mut u3_it = vec![0.0f32; r3.len()];
                        for _ in 0..20 {
                            l3.jacobi_sweep(grid, &mut u3_it, &r3, 0.67);
                        }
                        u3_it
                    }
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

        // PCG outer loop in f64 (N-22): iterate, residual, search direction and every
        // reduction are f64; only the V-cycle preconditioner runs in f32. With `legacy_f32`
        // (kept to demonstrate the defect in a test) the vectors are stored and the operator
        // applied in f32 as before, and the recurrence residual is believed.
        let usable_guess =
            initial_guess.filter(|g| g.len() == n && g.iter().all(|v| v.is_finite()));
        let warm_start_used = usable_guess.is_some();
        let to64 = |v: &[f32]| -> Vec<f64> { v.par_iter().map(|&a| a as f64).collect() };
        let to32 = |v: &[f64]| -> Vec<f32> { v.par_iter().map(|&a| a as f32).collect() };
        let dot = |a: &[f64], b: &[f64]| -> f64 {
            a.par_chunks(BRICK_VOL)
                .zip(b.par_chunks(BRICK_VOL))
                .map(|(ca, cb)| ca.iter().zip(cb).map(|(&x, &y)| x * y).sum::<f64>())
                .sum()
        };
        // `A v`: exact f64 on the CPU; through the f32 operator on the GPU or in legacy mode.
        let apply_any = |v: &[f64], out: &mut [f64]| -> Result<()> {
            if legacy_f32 || gpu_op.is_some() {
                let mut o32 = vec![0.0f32; n];
                apply_fine(&to32(v), &mut o32)?;
                out.par_iter_mut()
                    .zip(o32.par_iter())
                    .for_each(|(o, &a)| *o = a as f64);
            } else {
                sys.apply_cpu_f64(grid, v, out);
            }
            Ok(())
        };
        let store = |v: &mut [f64]| {
            if legacy_f32 {
                v.par_iter_mut().for_each(|a| *a = (*a as f32) as f64);
            }
        };
        let rhs_legacy;
        let rhs64: &[f64] = if legacy_f32 {
            rhs_legacy = to64(&sys.rhs);
            &rhs_legacy
        } else {
            &sys.rhs_f64
        };
        let true_residual = |x: &[f64], r: &mut [f64]| -> Result<()> {
            if legacy_f32 {
                apply_any(x, r)?;
            } else {
                sys.apply_cpu_f64(grid, x, r);
            }
            r.par_iter_mut()
                .zip(rhs64.par_iter())
                .for_each(|(ri, &bi)| *ri = bi - *ri);
            Ok(())
        };
        let mut x: Vec<f64> = match usable_guess {
            Some(g) => to64(g),
            None => vec![0.0f64; n],
        };
        let mut r = vec![0.0f64; n];
        true_residual(&x, &mut r)?;
        store(&mut r);

        let rhs_norm = dot(rhs64, rhs64).sqrt().max(1e-20);
        let mut rel_res = dot(&r, &r).sqrt() / rhs_norm;
        let mut iters = 0usize;

        if is_unconverged(rel_res, problem.relative_tolerance) {
            let mut z = to64(&v_cycle(&to32(&r)));
            let mut p = z.clone();
            let mut rz = dot(&r, &z);
            let mut ap = vec![0.0f64; n];
            // Residual replacements done because the recurrence residual had drifted from the
            // true one; a few are normal with the f32 GPU operator, many mean it has stalled.
            let mut replacements = 0usize;

            for iter in 1..=problem.max_iterations {
                check_cancelled(cancel, "thermal PCG iteration")?;
                blocks_core::progress::report(
                    "thermal_pcg",
                    iter - 1,
                    Some(problem.max_iterations),
                    Some(rel_res),
                );
                iters = iter;
                apply_any(&p, &mut ap)?;
                let pap = dot(&p, &ap);
                if !pap.is_finite() || !rz.is_finite() {
                    return Err(BlocksError::NonFiniteResult(format!(
                        "thermal PCG broke down at iteration {iter}: p'Ap = {pap}, r'z = {rz}"
                    )));
                }
                if pap <= 1e-30 {
                    break;
                }
                let alpha = rz / pap;
                x.par_iter_mut()
                    .zip(p.par_iter())
                    .for_each(|(xi, &pi)| *xi += alpha * pi);
                r.par_iter_mut()
                    .zip(ap.par_iter())
                    .for_each(|(ri, &api)| *ri -= alpha * api);
                store(&mut x);
                store(&mut r);

                rel_res = dot(&r, &r).sqrt() / rhs_norm;
                if !rel_res.is_finite() {
                    return Err(BlocksError::NonFiniteResult(format!(
                        "thermal PCG residual became {rel_res} at iteration {iter}"
                    )));
                }
                let mut restarted = false;
                if is_converged(rel_res, problem.relative_tolerance) {
                    if legacy_f32 {
                        break;
                    }
                    // Believe only the true residual `b - A x`.
                    true_residual(&x, &mut r)?;
                    rel_res = dot(&r, &r).sqrt() / rhs_norm;
                    if is_converged(rel_res, problem.relative_tolerance) || replacements >= 8 {
                        break;
                    }
                    replacements += 1;
                    restarted = true;
                }
                z = to64(&v_cycle(&to32(&r)));
                let rz_new = dot(&r, &z);
                if rz.abs() < 1e-30 {
                    break;
                }
                let beta = if restarted { 0.0 } else { rz_new / rz };
                p.par_iter_mut().zip(z.par_iter()).for_each(|(pi, &zi)| {
                    *pi = zi + beta * *pi;
                });
                store(&mut p);
                rz = rz_new;
            }
            if !legacy_f32 {
                // The reported residual is always the true one.
                true_residual(&x, &mut r)?;
                rel_res = dot(&r, &r).sqrt() / rhs_norm;
            }
        }
        // Heat flows are differences of temperatures; they are taken from the f64 iterate,
        // before it is rounded to the f32 field that is stored.
        let x64 = x;
        let x = to32(&x64);
        ensure_finite_f32("temperature field", &x)?;
        ensure_finite_scalar("thermal relative residual", rel_res)?;

        let (min_t, max_t, conv_loss, dir_in) = compute_thermal_metrics(problem, &sys, &x64)?;

        let converged = is_converged(rel_res, problem.relative_tolerance);
        let mut flags = Vec::new();
        if !converged {
            flags.push(PhysicsFlag::error(
                "thermal_unconverged",
                format!(
                    "Thermal PCG-GMG stopped at rel_res={rel_res:.2e} (tolerance {:.1e}) after {iters} iterations; the temperature field is not a solution of the model.",
                    problem.relative_tolerance
                ),
            ));
        }
        let coarse_solver_fallback =
            coarse_fallback_reason.is_some() || coarse_solve_failed.load(Ordering::Relaxed);
        if coarse_solver_fallback {
            flags.push(PhysicsFlag::warning(
                "coarse_solver_fallback",
                format!(
                    "Coarsest thermal multigrid level is smoothed with 20 Jacobi sweeps instead of an exact solve: {}. Convergence is slower and may stall.",
                    coarse_fallback_reason
                        .clone()
                        .unwrap_or_else(|| "coarse Cholesky back-substitution failed at run time".into())
                ),
            ));
        }
        flags.extend(boundary_area_flags(&sys));

        let confidence = ConfidenceReport::from_evidence(
            // A single-grid solve carries no discretisation-error estimate; the two-level
            // estimate is attached by `crate::estimate::attach_two_level_estimate`.
            EstimatedUncertainty::not_estimated(),
            grid.resolution_report(
                grid.stats.interior_solid_voxels + grid.stats.cut_boundary_voxels,
            ),
            flags,
            vec![
                "radiation".into(),
                "temperature_dependent_properties".into(),
            ],
        );

        Ok(ThermalResult {
            temperature_k: x,
            min_temp_k: min_t,
            max_temp_k: max_t,
            convective_heat_loss_w: conv_loss,
            dirichlet_heat_in_w: dir_in,
            iterations: iters,
            relative_residual: rel_res,
            converged,
            warm_start_used,
            coarse_solver_fallback,
            solve_time_ms: t0.elapsed().as_secs_f64() * 1e3,
            confidence,
        })
    }
}

/// Flags describing what happened to boundary area on sliver cut cells.
pub(crate) fn boundary_area_flags(sys: &ThermalSystemData) -> Vec<PhysicsFlag> {
    let mut flags = Vec::new();
    let carried: f64 = sys.boundary_patches.iter().map(|p| p.area_m2).sum();
    if sys.redistributed_bc_area_m2 > 0.0 {
        flags.push(PhysicsFlag::info(
            "sliver_bc_area_redistributed",
            format!(
                "{:.3e} m² of boundary area on cut cells below {:.0}% volume fraction was carried by the inward neighbour ({:.1}% of the surface).",
                sys.redistributed_bc_area_m2,
                crate::operator::V_MIN * 100.0,
                100.0 * sys.redistributed_bc_area_m2 / carried.max(1e-300)
            ),
        ));
    }
    if sys.orphaned_bc_area_m2 > 1e-3 * (carried + sys.orphaned_bc_area_m2) {
        flags.push(PhysicsFlag::warning(
            "bc_area_dropped",
            format!(
                "{:.3e} m² of boundary area ({:.1}% of the surface) sits on isolated sliver cells with no active neighbour and carries no boundary condition.",
                sys.orphaned_bc_area_m2,
                100.0 * sys.orphaned_bc_area_m2 / (carried + sys.orphaned_bc_area_m2)
            ),
        ));
    }
    flags
}

/// Temperature extrema and boundary heat flows. Fails rather than reporting `0.0` when there is
/// no active voxel or a value is non-finite.
fn compute_thermal_metrics(
    problem: &ThermalProblem,
    sys: &ThermalSystemData,
    t: &[f64],
) -> Result<(f64, f64, f64, f64)> {
    let mut min_t = f64::INFINITY;
    let mut max_t = f64::NEG_INFINITY;
    let mut active = 0usize;
    for (i, &ti) in t.iter().enumerate() {
        if sys.active_vol[i] <= 0.0 {
            continue;
        }
        if !ti.is_finite() {
            return Err(BlocksError::NonFiniteResult(format!(
                "temperature of voxel {i} is {ti}"
            )));
        }
        active += 1;
        min_t = min_t.min(ti);
        max_t = max_t.max(ti);
    }
    if active == 0 {
        return Err(BlocksError::EmptyDomain);
    }

    let k = problem.conductivity_w_mk;
    let mut conv_loss = 0.0f64;
    let mut dir_in = 0.0f64;
    for patch in &sys.boundary_patches {
        let ti = t[patch.voxel];
        for bc in &problem.bcs {
            match *bc {
                ThermalBc::Convection {
                    region_id,
                    h_w_m2k,
                    t_inf_k,
                } => {
                    if region_id.is_none_or(|r| r == patch.region_id) {
                        conv_loss += h_w_m2k * patch.area_m2 * (ti - t_inf_k);
                    }
                }
                ThermalBc::Temperature { region_id, temp_k }
                    if region_id.is_none_or(|r| r == patch.region_id) =>
                {
                    dir_in += k * patch.area_m2 / patch.d_eff_m * (temp_k - ti);
                }
                _ => {}
            }
        }
    }
    Ok((
        ensure_finite_scalar("minimum temperature", min_t)?,
        ensure_finite_scalar("maximum temperature", max_t)?,
        ensure_finite_scalar("convective heat loss", conv_loss)?,
        ensure_finite_scalar("Dirichlet heat inflow", dir_in)?,
    ))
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
                    FeatureRegion {
                        id: 1,
                        name: "inner_wall".into(),
                        entity_ref: None,
                    },
                    FeatureRegion {
                        id: 2,
                        name: "outer_wall".into(),
                        entity_ref: None,
                    },
                    FeatureRegion {
                        id: 3,
                        name: "end_caps".into(),
                        entity_ref: None,
                    },
                ],
            }
        }
    }

    impl GeometrySource for HollowCylinderSdf {
        fn bounds(&self) -> Aabb {
            Aabb::new(
                [-self.r_out, -self.r_out, 0.0],
                [self.r_out, self.r_out, self.length],
            )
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
        let t_tip_exact = t_inf + (t_b - t_inf) / (ml.cosh() + tip_ratio * ml.sinh());

        let fin = BoxSdf::new([0.0, 0.0, 0.0], [l as f32, w as f32, w as f32]);
        let grid = BrickGrid::build(&fin, 0.00125, DomainMode::SolidOnly).unwrap();
        let bcs = vec![
            ThermalBc::Temperature {
                region_id: Some(1),
                temp_k: t_b,
            },
            ThermalBc::Convection {
                region_id: Some(2),
                h_w_m2k: h_conv,
                t_inf_k: t_inf,
            },
            ThermalBc::Convection {
                region_id: Some(3),
                h_w_m2k: h_conv,
                t_inf_k: t_inf,
            },
            ThermalBc::Convection {
                region_id: Some(4),
                h_w_m2k: h_conv,
                t_inf_k: t_inf,
            },
            ThermalBc::Convection {
                region_id: Some(5),
                h_w_m2k: h_conv,
                t_inf_k: t_inf,
            },
            ThermalBc::Convection {
                region_id: Some(6),
                h_w_m2k: h_conv,
                t_inf_k: t_inf,
            },
        ];
        let prob = ThermalProblem::steady(&mat, bcs);
        let prob = prob.unwrap();

        let res_cpu = ThermalSolver::solve(&grid, &prob, None, None, None).unwrap();
        let q_err = (res_cpu.convective_heat_loss_w - q_exact).abs() / q_exact;
        let tip_err = (res_cpu.min_temp_k - t_tip_exact).abs() / (t_b - t_inf);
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
        assert!(
            q_err < 0.05,
            "fin heat flux error {:.2}% > 5%",
            q_err * 100.0
        );
        assert!(
            tip_err < 0.05,
            "fin tip temp error {:.2}% > 5%",
            tip_err * 100.0
        );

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
            assert!(
                q_gpu_diff < 1e-4,
                "GPU vs CPU thermal mismatch {q_gpu_diff}"
            );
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

        let q_exact =
            2.0 * std::f64::consts::PI * k * length * (t_in - t_out) / (r_out / r_in).ln();

        let cyl = HollowCylinderSdf::new(r_in as f32, r_out as f32, length as f32);
        let grid = BrickGrid::build(&cyl, 0.00125, DomainMode::SolidOnly).unwrap();
        let bcs = vec![
            ThermalBc::Temperature {
                region_id: Some(1),
                temp_k: t_in,
            },
            ThermalBc::Temperature {
                region_id: Some(2),
                temp_k: t_out,
            },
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
        assert!(
            t_err < 0.05,
            "hollow cylinder mid-temp err {:.2}% > 5%",
            t_err * 100.0
        );
        assert!(
            q_err < 0.05,
            "hollow cylinder heat flux err {:.2}% > 5%",
            q_err * 100.0
        );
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
