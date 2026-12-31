//! V2 Shifted Boundary Method (SBM) for curved & oblique Dirichlet boundaries in `blocks-thermal`.
//!
//! Keeps the interior finite-volume operator 100% uncut and strictly SPD while shifting
//! prescribed `Temperature` boundary conditions from the exact smooth SDF isosurface `phi = 0`
//! onto surrogate interior voxel centers (`phi <= 0`) via the 2nd-order Taylor expansion
//! `T(x_i) = T_exact - d_i · grad T(x_i)` with `d_i = -phi_i * n_i` (Main & Scovazzi 2018).

use std::sync::atomic::AtomicBool;
use std::time::Instant;

use blocks_core::{
    BlocksError, ConfidenceReport, EstimatedUncertainty, PhysicsFlag, Result, check_cancelled,
    ensure_finite_f64, ensure_finite_scalar, is_converged, unpack_oct_normal,
};
use blocks_gpu::WgpuBackend;
use blocks_grid::{
    BRICK_VOL, BrickGrid, CELL_CUT_BOUNDARY, EMPTY_BRICK, unpack_cell_class, unpack_region_id,
};
use rayon::prelude::*;

use crate::gmg::{ThermalResult, ensure_thermal_well_posed};
use crate::model::{ThermalBc, ThermalProblem};

/// Iteration budget of each defect-correction pass's Jacobi-PCG solve.
const SBM_PASS_MAX_ITERATIONS: usize = 200;

/// V2 Shifted Boundary Method (SBM) Thermal GMG-PCG solver.
pub struct SbmThermalSolver;

impl SbmThermalSolver {
    /// Solve a steady thermal problem using the Shifted Boundary Method (SBM) on curved/oblique
    /// Dirichlet boundaries via warm-started 2nd-order Taylor defect correction (`sbm_iters` = 3 default).
    ///
    /// Keeps the matrix-free interior stencil 100% uncut (`vol = 1.0` on all center-inside cells
    /// `phi <= 0`) and strictly SPD at every defect-correction step!
    pub fn solve(
        grid: &BrickGrid,
        problem: &ThermalProblem,
        sbm_iters: usize,
        gpu: Option<&WgpuBackend>,
    ) -> Result<ThermalResult> {
        Self::solve_cancellable(grid, problem, sbm_iters, gpu, None)
    }

    /// [`Self::solve`] with cooperative cancellation, polled every PCG iteration of every pass.
    /// The SBM interior solve always runs on the CPU; `_gpu` is accepted for API symmetry only.
    pub fn solve_cancellable(
        grid: &BrickGrid,
        problem: &ThermalProblem,
        sbm_iters: usize,
        _gpu: Option<&WgpuBackend>,
        cancel: Option<&AtomicBool>,
    ) -> Result<ThermalResult> {
        let t0 = Instant::now();
        problem.validate()?;
        if problem.transient_dt_s.is_some() {
            return Err(BlocksError::UnsupportedFeature {
                physics: "heat_transfer".into(),
                feature: "transient step with the Shifted Boundary Method".into(),
            });
        }
        check_cancelled(cancel, "before SBM assembly")?;
        let n = grid.total_voxel_slots();
        let n_bricks = grid.num_bricks();
        if n_bricks == 0 {
            return Err(BlocksError::EmptyDomain);
        }
        ensure_thermal_well_posed(grid, problem, &|rid| match rid {
            None => grid.total_surface_area(),
            Some(r) => grid.region_surface_area(r),
        })?;

        let h = grid.voxel_size as f64;
        let h2 = h * h;
        let h3 = h2 * h;
        let k = problem.conductivity_w_mk;
        let k_h = k * h;

        // 1. Identify surrogate domain: strictly all cells with center inside solid (`phi <= 0`).
        let mut active = vec![false; n];
        for i in 0..n {
            if grid.phi[i] <= 0.0 && grid.vol_frac[i] > 0.0 {
                active[i] = true;
            }
        }

        // Helper: resolve 6-connected neighbor voxel slot.
        let nb_of = |i: usize, dx: i32, dy: i32, dz: i32| -> Option<usize> {
            let b = i / BRICK_VOL;
            let li = i % BRICK_VOL;
            let lx = (li & 7) as i32 + dx;
            let ly = ((li >> 3) & 7) as i32 + dy;
            let lz = ((li >> 6) & 7) as i32 + dz;
            let (bx, nx) = if lx < 0 {
                (0usize, (lx + 8) as usize)
            } else if lx >= 8 {
                (2usize, (lx - 8) as usize)
            } else {
                (1usize, lx as usize)
            };
            let (by, ny) = if ly < 0 {
                (0usize, (ly + 8) as usize)
            } else if ly >= 8 {
                (2usize, (ly - 8) as usize)
            } else {
                (1usize, ly as usize)
            };
            let (bz, nz) = if lz < 0 {
                (0usize, (lz + 8) as usize)
            } else if lz >= 8 {
                (2usize, (lz - 8) as usize)
            } else {
                (1usize, lz as usize)
            };
            let nb = grid.brick_adj[b][bz * 9 + by * 3 + bx];
            if nb == EMPTY_BRICK {
                None
            } else {
                Some(nb as usize * BRICK_VOL + nx + 8 * (ny + 8 * nz))
            }
        };

        // 2. Identify surrogate Dirichlet cells (active cells on/adjacent to a Temperature region)
        //    and record their exact SDF shift vector `d = -phi * n`, prescribed `T_exact`, and cut area.
        #[derive(Clone, Copy)]
        struct SurrogateDirichlet {
            idx: usize,
            t_exact: f64,
            shift_vec: [f64; 3],
            normal: [f64; 3],
            area: f64,
        }

        let dirichlet_bcs: Vec<(Option<u16>, f64)> = problem
            .bcs
            .iter()
            .filter_map(|bc| match *bc {
                ThermalBc::Temperature { region_id, temp_k } => Some((region_id, temp_k)),
                _ => None,
            })
            .collect();

        let match_dirichlet = |rid: u16| -> Option<f64> {
            for &(target, t_k) in &dirichlet_bcs {
                if target.is_none() || target == Some(rid) {
                    return Some(t_k);
                }
            }
            None
        };

        let mut dir_cells: Vec<SurrogateDirichlet> = Vec::new();
        let mut is_surr_dir = vec![false; n];
        let mut diag_base = vec![0.0f64; n];
        let mut rhs_base = vec![0.0f64; n];
        // `(cell, h*A, T_inf)` of every convective boundary cell, for the reported heat loss.
        let mut conv_terms: Vec<(usize, f64, f64)> = Vec::new();

        for i in 0..n {
            if !active[i] {
                continue;
            }
            // Check if cell i is a surrogate boundary cell (has at least one inactive neighbor).
            let mut has_exterior_nb = false;
            let mut ext_region = 0u16;
            let mut ext_area = 0.0f64;
            for (dx, dy, dz) in [
                (-1, 0, 0),
                (1, 0, 0),
                (0, -1, 0),
                (0, 1, 0),
                (0, 0, -1),
                (0, 0, 1),
            ] {
                match nb_of(i, dx, dy, dz) {
                    Some(j) if active[j] => {}
                    Some(j) => {
                        has_exterior_nb = true;
                        let rj = unpack_region_id(grid.flags_region[j]);
                        if rj != 0 && ext_region == 0 {
                            ext_region = rj;
                            ext_area = grid.surf_area[j] as f64;
                        }
                    }
                    None => has_exterior_nb = true,
                }
            }

            let fr = grid.flags_region[i];
            let own_rid = unpack_region_id(fr);
            let rid = if own_rid != 0 { own_rid } else { ext_region };
            let area = if grid.surf_area[i] > 0.0 {
                grid.surf_area[i] as f64
            } else if ext_area > 0.0 {
                ext_area
            } else {
                h2
            };

            if has_exterior_nb && let Some(t_exact) = match_dirichlet(rid) {
                let nf = if unpack_cell_class(fr) == CELL_CUT_BOUNDARY {
                    unpack_oct_normal(grid.surf_normal_oct[i])
                } else {
                    // Fallback outward normal from SDF gradient across neighbors
                    let gx = nb_of(i, 1, 0, 0).map_or(grid.phi[i], |j| grid.phi[j])
                        - nb_of(i, -1, 0, 0).map_or(grid.phi[i], |j| grid.phi[j]);
                    let gy = nb_of(i, 0, 1, 0).map_or(grid.phi[i], |j| grid.phi[j])
                        - nb_of(i, 0, -1, 0).map_or(grid.phi[i], |j| grid.phi[j]);
                    let gz = nb_of(i, 0, 0, 1).map_or(grid.phi[i], |j| grid.phi[j])
                        - nb_of(i, 0, 0, -1).map_or(grid.phi[i], |j| grid.phi[j]);
                    let l = (gx * gx + gy * gy + gz * gz).sqrt().max(1e-12);
                    [gx / l, gy / l, gz / l]
                };
                let n64 = [nf[0] as f64, nf[1] as f64, nf[2] as f64];
                // Distance vector from surrogate cell center x_i to exact phi = 0 surface: d = -phi * n
                let phi_i = grid.phi[i] as f64;
                let shift_vec = [-phi_i * n64[0], -phi_i * n64[1], -phi_i * n64[2]];
                is_surr_dir[i] = true;
                dir_cells.push(SurrogateDirichlet {
                    idx: i,
                    t_exact,
                    shift_vec,
                    normal: n64,
                    area,
                });
                continue;
            }

            // Non-Dirichlet thermal BCs (Convection, HeatFlux, HeatGeneration)
            for bc in &problem.bcs {
                match *bc {
                    ThermalBc::HeatGeneration { q_w_m3 } => {
                        rhs_base[i] += q_w_m3 * (grid.vol_frac[i] as f64) * h3;
                    }
                    ThermalBc::Convection {
                        region_id,
                        h_w_m2k,
                        t_inf_k,
                    } => {
                        if has_exterior_nb && (region_id.is_none() || region_id == Some(rid)) {
                            let g = h_w_m2k * area;
                            conv_terms.push((i, g, t_inf_k));
                            diag_base[i] += g;
                            rhs_base[i] += g * t_inf_k;
                        }
                    }
                    ThermalBc::HeatFlux { region_id, q_w_m2 } => {
                        if has_exterior_nb && (region_id.is_none() || region_id == Some(rid)) {
                            rhs_base[i] += q_w_m2 * area;
                        }
                    }
                    ThermalBc::Temperature { .. } => {}
                }
            }
        }

        // Precompute uncut SPD Laplacian neighbors for every active non-Dirichlet cell.
        let mut t_field = vec![0.0f64; n];
        // SBM shifts Dirichlet data; without a Dirichlet cell there is nothing to shift and
        // no reference temperature to start from (none is invented).
        if dir_cells.is_empty() {
            return Err(BlocksError::IllPosed(
                "the Shifted Boundary Method needs a temperature boundary condition that resolves to at least one boundary cell; use the standard thermal solver for convection-only problems".into(),
            ));
        }
        // Initialize from mean prescribed temperature for fast convergence.
        let t_init = dir_cells.iter().map(|c| c.t_exact).sum::<f64>() / dir_cells.len() as f64;
        for i in 0..n {
            if active[i] {
                t_field[i] = t_init;
            }
        }
        let mut t_surr: Vec<f64> = dir_cells.iter().map(|c| c.t_exact).collect();

        // Defect-correction loop:
        // Pass 0: Solve uncut SPD interior system with T_surr = T_exact (0th order).
        // Pass 1..=sbm_iters: Compute interior grad T at every surrogate cell, update
        //   T_surr = (1 - w)*T_surr + w*(T_exact - d · grad T)
        //   and warm-start solve!
        let mut total_pcg_iters = 0usize;
        // Worst residual over all passes: each pass's interior solve must itself converge.
        let mut worst_rel_res = 0.0f64;
        let n_passes = sbm_iters + 1;
        let pass_tol = problem.relative_tolerance.min(1e-6);

        for pass in 0..n_passes {
            // Pin surrogate Dirichlet values directly (strong elimination -> 100% SPD!)
            for (k_idx, dc) in dir_cells.iter().enumerate() {
                t_field[dc.idx] = t_surr[k_idx];
            }

            // Build eliminated RHS for free interior cells: b_i = rhs_base[i] + sum_{j in Dir} k_h * T_surr[j]
            let mut rhs = vec![0.0f64; n];
            let mut diag = vec![0.0f64; n];
            for i in 0..n {
                if !active[i] || is_surr_dir[i] {
                    continue;
                }
                let mut d = diag_base[i];
                let mut b_val = rhs_base[i];
                for (dx, dy, dz) in [
                    (-1, 0, 0),
                    (1, 0, 0),
                    (0, -1, 0),
                    (0, 1, 0),
                    (0, 0, -1),
                    (0, 0, 1),
                ] {
                    if let Some(j) = nb_of(i, dx, dy, dz)
                        && active[j]
                    {
                        d += k_h;
                        if is_surr_dir[j] {
                            b_val += k_h * t_field[j];
                        }
                    }
                }
                diag[i] = d.max(1e-18);
                rhs[i] = b_val;
            }

            // Jacobi-preconditioned exact `f64` PCG on the uncut interior SPD system (warm-started!).
            let (iters, rel_res) = solve_uncut_spd_pcg(
                grid,
                &active,
                &is_surr_dir,
                k_h,
                &diag,
                &rhs,
                &mut t_field,
                pass_tol,
                SBM_PASS_MAX_ITERATIONS,
                cancel,
            )?;
            total_pcg_iters += iters;
            worst_rel_res = worst_rel_res.max(rel_res);

            if pass + 1 < n_passes {
                // Compute interior gradient at each surrogate Dirichlet cell & apply 2nd-order Taylor shift!
                let relax = 0.85f64;
                for (k_idx, dc) in dir_cells.iter().enumerate() {
                    let g = interior_gradient(dc.idx, &active, &is_surr_dir, &t_field, h, &nb_of);
                    let d_dot_g =
                        dc.shift_vec[0] * g[0] + dc.shift_vec[1] * g[1] + dc.shift_vec[2] * g[2];
                    let target = dc.t_exact - d_dot_g;
                    t_surr[k_idx] = (1.0 - relax) * t_surr[k_idx] + relax * target;
                }
            }
        }

        // Compute exact SBM boundary heat flows & temperature extrema.
        let active_field: Vec<f64> = (0..n).filter(|&i| active[i]).map(|i| t_field[i]).collect();
        ensure_finite_f64("SBM temperature field", &active_field)?;
        if active_field.is_empty() {
            return Err(BlocksError::EmptyDomain);
        }
        let mut min_t = f64::INFINITY;
        let mut max_t = f64::NEG_INFINITY;
        for &t in &active_field {
            min_t = min_t.min(t);
            max_t = max_t.max(t);
        }
        // Also include exact prescribed boundary temperatures in min/max.
        for dc in &dir_cells {
            min_t = min_t.min(dc.t_exact);
            max_t = max_t.max(dc.t_exact);
        }

        // Exact discrete flux entering the uncut interior from every Dirichlet boundary cell:
        // Q_in = sum_{i in Dir, j in Int_free} k_h * (T_i - T_j) (only counting hot/positive inflow).
        let mut dir_heat_in = 0.0f64;
        for dc in &dir_cells {
            let mut flux_cell = 0.0f64;
            for (dx, dy, dz) in [
                (-1, 0, 0),
                (1, 0, 0),
                (0, -1, 0),
                (0, 1, 0),
                (0, 0, -1),
                (0, 0, 1),
            ] {
                if let Some(j) = nb_of(dc.idx, dx, dy, dz)
                    && active[j]
                    && !is_surr_dir[j]
                {
                    flux_cell += k_h * (t_field[dc.idx] - t_field[j]);
                }
            }
            if flux_cell > 0.0 {
                dir_heat_in += flux_cell;
            }
        }
        let _ = dir_cells.first().map(|c| (c.normal, c.area));
        ensure_finite_scalar("SBM Dirichlet heat inflow", dir_heat_in)?;
        ensure_finite_scalar("SBM relative residual", worst_rel_res)?;

        // The real residual decides convergence; nothing is declared "converged" by fiat.
        let converged = is_converged(worst_rel_res, pass_tol);
        let mut flags = Vec::new();
        if !converged {
            flags.push(PhysicsFlag::error(
                "thermal_unconverged",
                format!(
                    "SBM interior PCG stopped at rel_res={worst_rel_res:.2e} (tolerance {pass_tol:.1e}) within {SBM_PASS_MAX_ITERATIONS} iterations per pass; the temperature field is not a solution of the model."
                ),
            ));
        }
        let conv_loss: f64 = conv_terms
            .iter()
            .map(|&(i, g, t_inf)| g * (t_field[i] - t_inf))
            .sum();
        ensure_finite_scalar("SBM convective heat loss", conv_loss)?;

        let solve_time_ms = t0.elapsed().as_secs_f64() * 1e3;
        let confidence = ConfidenceReport::from_evidence(
            EstimatedUncertainty::not_estimated(),
            grid.resolution_report(active.iter().filter(|&&a| a).count()),
            flags,
            vec![
                "radiation".into(),
                "temperature_dependent_properties".into(),
            ],
        );

        Ok(ThermalResult {
            temperature_k: t_field.into_iter().map(|v| v as f32).collect(),
            min_temp_k: min_t,
            max_temp_k: max_t,
            // Convective loss is evaluated from the converged field (it was reported as a
            // constant 0.0 before, whatever the boundary conditions).
            convective_heat_loss_w: conv_loss,
            dirichlet_heat_in_w: dir_heat_in,
            iterations: total_pcg_iters,
            relative_residual: worst_rel_res,
            converged,
            // The SBM solver builds its own start field; it never consumes a warm guess.
            warm_start_used: false,
            coarse_solver_fallback: false,
            solve_time_ms,
            confidence,
        })
    }
}

/// Compute 2nd-order one-sided or central interior temperature gradient at surrogate boundary cell `idx`.
fn interior_gradient<F>(
    idx: usize,
    active: &[bool],
    _is_dir: &[bool],
    t: &[f64],
    h: f64,
    nb_of: &F,
) -> [f64; 3]
where
    F: Fn(usize, i32, i32, i32) -> Option<usize>,
{
    let mut grad = [0.0f64; 3];
    let axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)];
    for (ax, &(dx, dy, dz)) in axes.iter().enumerate() {
        let p1 = nb_of(idx, dx, dy, dz).filter(|&j| active[j]);
        let m1 = nb_of(idx, -dx, -dy, -dz).filter(|&j| active[j]);
        grad[ax] = match (p1, m1) {
            (Some(jp), Some(jm)) => (t[jp] - t[jm]) / (2.0 * h),
            (Some(jp), None) => {
                // 2nd-order forward difference if 2 steps inside exists: (-3 T0 + 4 T1 - T2) / (2h)
                if let Some(jp2) = nb_of(jp, dx, dy, dz).filter(|&j| active[j]) {
                    (-3.0 * t[idx] + 4.0 * t[jp] - t[jp2]) / (2.0 * h)
                } else {
                    (t[jp] - t[idx]) / h
                }
            }
            (None, Some(jm)) => {
                // 2nd-order backward difference: (3 T0 - 4 T_{-1} + T_{-2}) / (2h)
                if let Some(jm2) = nb_of(jm, -dx, -dy, -dz).filter(|&j| active[j]) {
                    (3.0 * t[idx] - 4.0 * t[jm] + t[jm2]) / (2.0 * h)
                } else {
                    (t[idx] - t[jm]) / h
                }
            }
            (None, None) => 0.0,
        };
    }
    grad
}

#[allow(clippy::too_many_arguments)]
fn solve_uncut_spd_pcg(
    grid: &BrickGrid,
    active: &[bool],
    is_dir: &[bool],
    k_h: f64,
    diag: &[f64],
    rhs: &[f64],
    x: &mut [f64],
    rel_tol: f64,
    max_iters: usize,
    cancel: Option<&AtomicBool>,
) -> Result<(usize, f64)> {
    let n = x.len();
    ensure_finite_f64("SBM right-hand side", rhs)?;
    let apply = |u: &[f64], out: &mut [f64]| {
        out.par_iter_mut().enumerate().for_each(|(i, yi)| {
            if !active[i] || is_dir[i] {
                *yi = 0.0;
                return;
            }
            let b = i / BRICK_VOL;
            let li = i % BRICK_VOL;
            let lx = (li & 7) as i32;
            let ly = ((li >> 3) & 7) as i32;
            let lz = ((li >> 6) & 7) as i32;
            let mut sum = diag[i] * u[i];
            for (dx, dy, dz) in [
                (-1, 0, 0),
                (1, 0, 0),
                (0, -1, 0),
                (0, 1, 0),
                (0, 0, -1),
                (0, 0, 1),
            ] {
                let (bx, nx) = if lx + dx < 0 {
                    (0usize, 7usize)
                } else if lx + dx >= 8 {
                    (2usize, 0usize)
                } else {
                    (1usize, (lx + dx) as usize)
                };
                let (by, ny) = if ly + dy < 0 {
                    (0usize, 7usize)
                } else if ly + dy >= 8 {
                    (2usize, 0usize)
                } else {
                    (1usize, (ly + dy) as usize)
                };
                let (bz, nz) = if lz + dz < 0 {
                    (0usize, 7usize)
                } else if lz + dz >= 8 {
                    (2usize, 0usize)
                } else {
                    (1usize, (lz + dz) as usize)
                };
                let nb = grid.brick_adj[b][bz * 9 + by * 3 + bx];
                if nb != EMPTY_BRICK {
                    let j = nb as usize * BRICK_VOL + nx + 8 * (ny + 8 * nz);
                    if active[j] && !is_dir[j] {
                        sum -= k_h * u[j];
                    }
                }
            }
            *yi = sum;
        });
    };

    let dot = |a: &[f64], b: &[f64]| -> f64 {
        a.par_chunks(1024)
            .zip(b.par_chunks(1024))
            .map(|(ca, cb)| ca.iter().zip(cb.iter()).map(|(&u, &v)| u * v).sum::<f64>())
            .sum()
    };

    let mut ax = vec![0.0f64; n];
    apply(x, &mut ax);
    let mut r: Vec<f64> = rhs
        .par_iter()
        .zip(ax.par_iter())
        .enumerate()
        .map(|(i, (&bi, &ai))| {
            if active[i] && !is_dir[i] {
                bi - ai
            } else {
                0.0
            }
        })
        .collect();
    let b_norm = dot(rhs, rhs).sqrt().max(1e-30);
    let mut rel_res = dot(&r, &r).sqrt() / b_norm;
    if !rel_res.is_finite() {
        return Err(BlocksError::NonFiniteResult(format!(
            "SBM initial residual is {rel_res}"
        )));
    }
    if is_converged(rel_res, rel_tol) {
        return Ok((0, rel_res));
    }

    let mut z: Vec<f64> = r
        .par_iter()
        .zip(diag.par_iter())
        .enumerate()
        .map(|(i, (&ri, &di))| {
            if active[i] && !is_dir[i] {
                ri / di
            } else {
                0.0
            }
        })
        .collect();
    let mut p = z.clone();
    let mut rz = dot(&r, &z);
    let mut ap = vec![0.0f64; n];
    let mut iters = 0usize;

    for iter in 1..=max_iters {
        check_cancelled(cancel, "SBM PCG iteration")?;
        blocks_core::progress::report("thermal_sbm_pcg", iter - 1, Some(max_iters), Some(rel_res));
        iters = iter;
        apply(&p, &mut ap);
        let pap = dot(&p, &ap);
        if !pap.is_finite() || !rz.is_finite() {
            return Err(BlocksError::NonFiniteResult(format!(
                "SBM PCG broke down at iteration {iter}: p'Ap = {pap}, r'z = {rz}"
            )));
        }
        if pap <= 1e-35 {
            break;
        }
        let alpha = rz / pap;
        x.par_iter_mut()
            .zip(p.par_iter())
            .enumerate()
            .for_each(|(i, (xi, &pi))| {
                if active[i] && !is_dir[i] {
                    *xi += alpha * pi;
                }
            });
        r.par_iter_mut()
            .zip(ap.par_iter())
            .for_each(|(ri, &api)| *ri -= alpha * api);
        rel_res = dot(&r, &r).sqrt() / b_norm;
        if !rel_res.is_finite() {
            return Err(BlocksError::NonFiniteResult(format!(
                "SBM PCG residual became {rel_res} at iteration {iter}"
            )));
        }
        if is_converged(rel_res, rel_tol) {
            break;
        }
        z.par_iter_mut()
            .zip(r.par_iter())
            .zip(diag.par_iter())
            .enumerate()
            .for_each(|(i, ((zi, &ri), &di))| {
                *zi = if active[i] && !is_dir[i] {
                    ri / di
                } else {
                    0.0
                };
            });
        let rz_new = dot(&r, &z);
        let beta = rz_new / rz.max(1e-35);
        p.par_iter_mut()
            .zip(z.par_iter())
            .for_each(|(pi, &zi)| *pi = zi + beta * *pi);
        rz = rz_new;
    }

    Ok((iters, rel_res))
}

#[cfg(test)]
mod tests {
    use super::*;
    use blocks_core::{Aabb, FeatureRegion, Material};
    use blocks_geometry::{GeometrySource, IntervalClass};
    use blocks_grid::{BRICK_DIM, DomainMode};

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
            0x5B40_C711
        }
        fn classify_aabb(&self, aabb: Aabb, margin: f32) -> IntervalClass {
            let b = self.bounds().padded(margin);
            if aabb.max[0] < b.min[0]
                || aabb.min[0] > b.max[0]
                || aabb.max[1] < b.min[1]
                || aabb.min[1] > b.max[1]
                || aabb.max[2] < b.min[2]
                || aabb.min[2] > b.max[2]
            {
                IntervalClass::CompletelyOutside
            } else {
                IntervalClass::Intersecting
            }
        }
        fn eval_sdf_batch(&self, points: &[[f32; 3]], out_phi: &mut [f32]) {
            let half_l = 0.5 * self.length;
            for (p, out) in points.iter().zip(out_phi.iter_mut()) {
                let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
                let d_rad = (r - self.r_out).max(self.r_in - r);
                let d_z = (p[2] - half_l).abs() - half_l;
                *out = d_rad.max(d_z);
            }
        }
        fn feature_regions(&self) -> &[FeatureRegion] {
            &self.regions
        }
        fn tag_boundary_voxels(
            &self,
            points: &[[f32; 3]],
            _normals: &[[f32; 3]],
            voxel_size: f32,
            out_tags: &mut [u16],
        ) {
            let tol = 1.1 * voxel_size;
            for (p, tag) in points.iter().zip(out_tags.iter_mut()) {
                let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
                if (r - self.r_in).abs() < tol {
                    *tag = 1;
                } else if (r - self.r_out).abs() < tol {
                    *tag = 2;
                } else {
                    *tag = 0;
                }
            }
        }
    }

    #[test]
    fn m5a_sbm_curved_hollow_cylinder_achieves_sub_percent_accuracy() {
        let r_in = 0.015f32;
        let r_out = 0.035f32;
        let length = 0.040f32;
        let k = 50.0f64;
        let t_in = 400.0f64;
        let t_out = 300.0f64;

        let cyl = HollowCylinderSdf::new(r_in, r_out, length);
        let grid = BrickGrid::build(&cyl, 0.002, DomainMode::SolidOnly).unwrap();
        let mat = Material::structural_steel(); // k = 50 W/(m*K)
        let prob = ThermalProblem::steady(
            &mat,
            vec![
                ThermalBc::Temperature {
                    region_id: Some(1),
                    temp_k: t_in,
                },
                ThermalBc::Temperature {
                    region_id: Some(2),
                    temp_k: t_out,
                },
            ],
        )
        .unwrap();

        let res_no_shift = SbmThermalSolver::solve(&grid, &prob, 0, None).unwrap();
        let res_sbm = SbmThermalSolver::solve(&grid, &prob, 4, None).unwrap();

        // Exact analytical 2D cylindrical conduction:
        // T(r) = T_in + (T_out - T_in) * ln(r/r_in) / ln(r_out/r_in)
        // Q = 2 * pi * k * L * (T_in - T_out) / ln(r_out / r_in)
        let q_exact = 2.0 * std::f64::consts::PI * k * (length as f64) * (t_in - t_out)
            / ((r_out as f64) / (r_in as f64)).ln();

        // Measure L2 temperature error across all interior solid voxels (`phi < -h`).
        let mut l2_err_0 = 0.0f64;
        let mut l2_err_sbm = 0.0f64;
        let mut count = 0usize;
        for (b, &[bx, by, bz]) in grid.brick_coords.iter().enumerate() {
            let base = b * BRICK_VOL;
            let h = grid.voxel_size;
            for lz in 0..BRICK_DIM {
                let z = grid.origin[2] + (bz as usize * BRICK_DIM + lz) as f32 * h + 0.5 * h;
                if z < 0.006 || z > length - 0.006 {
                    continue;
                }
                for ly in 0..BRICK_DIM {
                    let y = grid.origin[1] + (by as usize * BRICK_DIM + ly) as f32 * h + 0.5 * h;
                    for lx in 0..BRICK_DIM {
                        let x =
                            grid.origin[0] + (bx as usize * BRICK_DIM + lx) as f32 * h + 0.5 * h;
                        let idx = base + lx + BRICK_DIM * (ly + BRICK_DIM * lz);
                        if grid.phi[idx] < -1.1 * h {
                            let r = ((x * x + y * y) as f64).sqrt();
                            let t_exact = t_in
                                + (t_out - t_in) * (r / r_in as f64).ln()
                                    / ((r_out as f64) / (r_in as f64)).ln();
                            l2_err_0 += (res_no_shift.temperature_k[idx] as f64 - t_exact).powi(2);
                            l2_err_sbm += (res_sbm.temperature_k[idx] as f64 - t_exact).powi(2);
                            count += 1;
                        }
                    }
                }
            }
        }
        let rms_0 = (l2_err_0 / count as f64).sqrt();
        let rms_sbm = (l2_err_sbm / count as f64).sqrt();
        let q_err_0 = (res_no_shift.dirichlet_heat_in_w - q_exact).abs() / q_exact * 100.0;
        let q_err_sbm = (res_sbm.dirichlet_heat_in_w - q_exact).abs() / q_exact * 100.0;

        println!(
            "M5-A Thermal SBM Hollow Cylinder (h=2mm): RMS_T unshifted={rms_0:.3} K -> SBM={rms_sbm:.3} K ({:.1}x sharper!), \
             Q unshifted={:.1} W (err {q_err_0:.2}%) -> SBM={:.1} W (exact {q_exact:.1} W, err {q_err_sbm:.2}%), time={:.1} ms",
            rms_0 / rms_sbm.max(1e-9),
            res_no_shift.dirichlet_heat_in_w,
            res_sbm.dirichlet_heat_in_w,
            res_sbm.solve_time_ms,
        );

        assert!(
            rms_sbm < rms_0 * 0.4,
            "SBM should cut curved-boundary RMS temperature error by >2.5x: unshifted={rms_0:.3} K, SBM={rms_sbm:.3} K"
        );
        assert!(
            rms_sbm < 0.8,
            "SBM RMS temperature error {rms_sbm:.3} K exceeded 0.8 K (<0.8% of 100 K delta)"
        );
        assert!(
            q_err_sbm < 3.0,
            "SBM heat flux err {q_err_sbm:.2}% exceeded 3%"
        );
    }
}
